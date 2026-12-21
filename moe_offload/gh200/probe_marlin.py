#!/usr/bin/env python3
"""Does expert placement itself shift a backend's numerics? One process, eager mode.

--mode on:  ppl N times with experts as placed (A), then every placed expert tensor
            is cloned into plain GPU memory (B, the placed memory must be released:
            nothing else holds it), ppl N times, then re-placed with the same masks
            from the GPU copies (A2, the direct GPU-copy fill, no CPU staging), ppl N
            times. Expert weight digests must be equal in every phase.
--mode off: ppl 3N times (the backend's in-process spread).
A vs B separates memory location (and the timing it brings) from everything that
differs between processes; A2 vs A checks the CPU-staged fill against a GPU fill.
"""

import argparse
import gc
import json
import os
import statistics
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from e2e_check import expert_digest, perplexity  # noqa: E402
from spread import perm_p  # noqa: E402


def _experts(model):
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.utils import kernel_parameters

    for _, m in model.named_modules():
        if isinstance(m, RoutedExperts):
            yield m, kernel_parameters(m)


def to_gpu(model):
    import torch

    from vllm.model_executor.offloader import numa_memory

    moved = 0
    for _, params in _experts(model):
        for p in params.values():
            if numa_memory.is_mapped(p.data):
                p.data = p.data.clone()
                moved += p.data.nbytes
    gc.collect()
    torch.accelerator.synchronize()
    numa_memory.flush_deferred_releases()
    return {"moved_bytes": moved, "live_bytes": numa_memory.live_bytes()}


def re_place(model):
    import torch

    from vllm.model_executor.offloader import get_offloader, numa_memory

    by_module = get_offloader()._by_module
    placed_bytes = 0
    for m, params in _experts(model):
        placed = by_module[m]
        for p in params.values():
            if numa_memory.expert_slab(p.data) and p.nbytes >= len(placed.on_gpu) * numa_memory.PAGE_SIZE:
                p.data = numa_memory.place_experts(p.data, placed.on_gpu, placed.nodes)
                placed_bytes += p.nbytes
    gc.collect()
    torch.accelerator.synchronize()
    r = numa_memory.residency()
    return {"placed_bytes": placed_bytes, "live_bytes": numa_memory.live_bytes(),
            "misplaced": r.misplaced, "not_present": r.not_present, "unbound_vmas": r.unbound_vmas}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["off", "on"], required=True)
    ap.add_argument("--counts")
    ap.add_argument("--cpu-offload-gb", type=float, default=0)
    ap.add_argument("--engine-args", default="{}")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--wikitext", default=os.path.join(os.path.dirname(__file__), "../data/wikitext2_test.txt"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vllm import LLM

    kwargs = dict(model=args.model, seed=0, enforce_eager=True, gpu_memory_utilization=0.7,
                  **json.loads(args.engine_args))
    if args.mode == "on":
        kwargs.update(cpu_offload_gb=args.cpu_offload_gb, cpu_offload_moe_counts=args.counts)
    llm = LLM(**kwargs)
    text = open(args.wikitext).read()
    ppl = lambda: round(perplexity(llm, text, 16, 1024)[0], 6)  # noqa: E731
    digest = lambda: llm.apply_model(expert_digest)[0]  # noqa: E731
    res = {"args": vars(args), "phases": {}}
    d0 = digest()
    phases = ["A", "B", "A2"] if args.mode == "on" else ["off"]
    for ph in phases:
        if ph == "B":
            res["to_gpu"] = llm.apply_model(to_gpu)[0]
        elif ph == "A2":
            res["re_place"] = llm.apply_model(re_place)[0]
        n = args.n * (3 if ph == "off" else 1)
        res["phases"][ph] = {"ppl": [ppl() for _ in range(n)], "digest_equal": digest() == d0}
        print(ph, json.dumps(res["phases"][ph]), flush=True)
    if args.mode == "on":
        a, b, a2 = (res["phases"][k]["ppl"] for k in ("A", "B", "A2"))
        res["p_A_vs_B"], res["p_A2_vs_B"], res["p_A_vs_A2"] = perm_p(a, b), perm_p(a2, b), perm_p(a, a2)
    for k, v in res["phases"].items():
        print(f"PROBE {k}: mean {statistics.mean(v['ppl']):.6f} sd {statistics.stdev(v['ppl']):.6f} "
              f"{v['ppl']} digest_equal={v['digest_equal']}", flush=True)
    print("PROBE " + json.dumps({k: v for k, v in res.items() if k not in ("args", "phases")}), flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    os._exit(0)


if __name__ == "__main__":
    main()
