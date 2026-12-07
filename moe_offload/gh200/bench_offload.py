#!/usr/bin/env python3
"""Decode speed of one model with MoE offload off or on (one config per
process). Prompts: a tatsu-lab/alpaca slice disjoint from collect_counts.py's
default calibration slice. Greedy, ignore_eos, fixed output length.

Measures batch-1 time per output token (TPOT) and batch-N output tokens/s,
each after a warm-up run, plus HBM in use and KV cache blocks.
usage: bench_offload.py MODEL OUT.json [--counts C.json --gpu-fraction F
                                        --policy global --memory auto]
"""
import argparse
import json
import os
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch  # noqa: E402

import vllm_triton_kernels_fix  # noqa: E402,F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--counts")
    ap.add_argument("--gpu-fraction", type=float)
    ap.add_argument("--policy", default="global")
    ap.add_argument("--memory", default="auto")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--prompt-offset", type=int, default=20000)
    ap.add_argument("--max-model-len", type=int, default=4096)
    a = ap.parse_args()

    from datasets import load_dataset

    from vllm import LLM, SamplingParams
    from vllm.model_executor.offloader import placed_experts

    kwargs, n_gpu = {}, None
    if a.counts:
        counts = json.load(open(a.counts))
        pairs = sum(len(v) for v in counts.values())
        n_gpu = round(pairs * a.gpu_fraction)
        kwargs = dict(moe_offload_counts=a.counts, moe_offload_gpu_experts=n_gpu,
                      moe_offload_policy=a.policy, moe_offload_memory=a.memory)
    ds = load_dataset("tatsu-lab/alpaca",
                      split=f"train[{a.prompt_offset}:{a.prompt_offset + a.batch + 1}]")
    prompts = [r["instruction"] + ("\n" + r["input"] if r["input"] else "") for r in ds]

    llm = LLM(model=a.model, max_model_len=a.max_model_len, seed=0, **kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=a.output_len, ignore_eos=True)
    dev = torch.accelerator.current_device_index()
    free, total = torch.cuda.mem_get_info(dev)

    def timed(ps):
        llm.generate(ps, sp, use_tqdm=False)  # warm-up (same shapes)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = llm.generate(ps, sp, use_tqdm=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return dt, sum(len(o.outputs[0].token_ids) for o in outs)

    dt1, n1 = timed(prompts[:1])
    dtn, nn = timed(prompts[1:a.batch + 1])
    snap = placed_experts.expert_placement_snapshot(check_residency=False)
    rec = {
        "model": a.model, "counts": a.counts, "gpu_fraction": a.gpu_fraction,
        "gpu_pairs": n_gpu, "policy": a.policy, "memory": a.memory,
        "tpot_ms_batch1": 1000 * dt1 / n1, "tok_s_batch1": n1 / dt1,
        f"tok_s_batch{a.batch}": nn / dtn, "batch": a.batch,
        "hbm_used_gib": (total - free) / 2**30,
        "num_gpu_blocks": llm.llm_engine.vllm_config.cache_config.num_gpu_blocks,
        "report": snap.get("report"),
    }
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    hit = [ln for ln in (rec["report"] or "").splitlines() if "hit rate" in ln and "total" in ln]
    print(f"RESULT {os.path.basename(a.model)} counts={os.path.basename(a.counts or 'off')} "
          f"frac={a.gpu_fraction} tpot_b1={rec['tpot_ms_batch1']:.2f}ms "
          f"tok/s_b1={rec['tok_s_batch1']:.1f} tok/s_b{a.batch}={rec[f'tok_s_batch{a.batch}']:.0f} "
          f"KVblocks={rec['num_gpu_blocks']} {hit[0].strip() if hit else ''}")


if __name__ == "__main__":
    main()
