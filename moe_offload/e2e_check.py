#!/usr/bin/env python3
"""One end-to-end run of vLLM with MoE expert offload off or on (GH200).

Runs in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) so it can query the
offloader and the placed memory directly. Writes a JSON with load time and
memory peaks, placement vs the oracle, page residency after load and after
serving, greedy outputs with logprobs, wikitext perplexity, serving speed, and
placed-memory counters after teardown (optionally over several load cycles).
"""

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
HERE = Path(__file__).resolve().parent


def node_used_bytes(node):
    text = open(f"/sys/devices/system/node/node{node}/meminfo").read()
    return int(text.split("MemUsed:")[1].split()[0]) * 1024


class MemPoller:
    """Peak NVML-used and HBM-node bytes while active."""

    def __init__(self, hbm_node=1):
        import pynvml

        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.nvml = pynvml
        self.hbm_node = hbm_node
        self.peak_nvml = self.peak_node = 0
        self.stop = threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)

    def sample(self):
        return (self.nvml.nvmlDeviceGetMemoryInfo(self.h).used, node_used_bytes(self.hbm_node))

    def run(self):
        while not self.stop.is_set():
            a, b = self.sample()
            self.peak_nvml, self.peak_node = max(self.peak_nvml, a), max(self.peak_node, b)
            time.sleep(0.1)

    def __enter__(self):
        self.base = self.sample()
        self.t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.t.join()


def chat_prompts(path, n):
    return [[{"role": "user", "content": json.loads(line)["prompt"]}]
            for line in open(path)][:n]


def oracle_placement(counts, num_experts, n_gpu, policy):
    with tempfile.NamedTemporaryFile(suffix=".json") as out:
        subprocess.run([sys.executable, HERE / "plan_placement.py", counts, "--num-experts",
                        str(num_experts), "--gpu-experts", str(n_gpu), "--policy", policy,
                        "-o", out.name], check=True, capture_output=True)
        return {l: v["gpu"] for l, v in json.load(open(out.name))["layers"].items()}


def perplexity(llm, text, chunks, length):
    from vllm import SamplingParams, TokensPrompt

    ids = llm.get_tokenizer()(text)["input_ids"]
    prompts = [TokensPrompt(prompt_token_ids=ids[i * length:(i + 1) * length])
               for i in range(min(chunks, len(ids) // length))]
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, prompt_logprobs=0))
    nll, n = 0.0, 0
    for p, o in zip(prompts, outs):
        for tok, lp in zip(p["prompt_token_ids"][1:], o.prompt_logprobs[1:]):
            nll -= lp[tok].logprob
            n += 1
    return math.exp(nll / n), n


def expert_digest(model):
    """sha1 per kernel parameter name over all MoE layers: the bytes kernels read."""
    import hashlib

    import torch

    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.utils import kernel_parameters

    h = {}
    for _, m in model.named_modules():
        if isinstance(m, RoutedExperts):
            for n, p in kernel_parameters(m).items():
                b = p.data.contiguous().view(-1).view(torch.uint8).cpu().numpy()
                h.setdefault(n, hashlib.sha1()).update(b.tobytes())
    return {n: d.hexdigest() for n, d in sorted(h.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["off", "on"], required=True)
    ap.add_argument("--counts")
    ap.add_argument("--cpu-offload-gb", type=float, default=0)
    ap.add_argument("--policy", default="global")
    ap.add_argument("--heldout", default=str(HERE / "data/sharegpt_heldout.jsonl"))
    ap.add_argument("--wikitext", default=str(HERE / "data/wikitext2_test.txt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-greedy", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--ppl-chunks", type=int, default=16)
    ap.add_argument("--ppl-len", type=int, default=1024)
    ap.add_argument("--serve-prompts", type=int, default=64)
    ap.add_argument("--serve-tokens", type=int, default=256)
    ap.add_argument("--load-cycles", type=int, default=1)
    ap.add_argument("--expect-error", help="the load must fail with this text")
    ap.add_argument("--engine-args", default="{}")
    args = ap.parse_args()

    import torch

    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    from vllm.model_executor.offloader import get_offloader, numa_memory

    kwargs = dict(model=args.model, seed=0, **json.loads(args.engine_args))
    if "cpu_offload_params" in kwargs:
        kwargs["cpu_offload_params"] = set(kwargs["cpu_offload_params"])
    if args.mode == "on":
        kwargs.update(cpu_offload_gb=args.cpu_offload_gb, cpu_offload_moe_counts=args.counts,
                      cpu_offload_moe_policy=args.policy)
    res = {"args": vars(args), "cycles": []}

    if args.expect_error:
        try:
            LLM(**kwargs)
            res["expect_error"] = "FAIL: loaded without error"
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            res["expect_error"] = ("PASS: " if args.expect_error in msg else "FAIL: ") + msg[:500]
        json.dump(res, open(args.out, "w"), indent=1)
        print(res["expect_error"])
        return

    for cycle in range(args.load_cycles):
        cyc = {}
        t0 = time.time()
        with MemPoller() as mem:
            llm = LLM(**kwargs)
        cyc.update(load_s=round(time.time() - t0, 1), base_nvml=mem.base[0], base_hbm_node=mem.base[1],
                   peak_nvml_load=mem.peak_nvml, peak_hbm_node_load=mem.peak_node,
                   after_load=mem.sample())
        if cycle == 0:
            res["expert_digest"] = llm.apply_model(expert_digest)[0]
        if args.mode == "on":
            off = get_offloader()
            cyc["offloader"] = type(off).__name__
            placement = off.placement()
            cyc["placement"] = {str(k): v for k, v in placement.items()}
            cyc["expert_bytes"] = off.plan.expert_bytes
            cyc["residency_load"] = asdict(numa_memory.residency())
            E = llm.llm_engine.model_config.get_num_experts()
            pairs = len(placement) * E
            n_gpu = pairs - min(pairs, math.ceil(args.cpu_offload_gb * 2**30 / off.plan.expert_bytes))
            expected = oracle_placement(args.counts, E, n_gpu, args.policy)
            cyc["oracle_equal"] = expected == cyc["placement"]
            cyc["oracle_diff_layers"] = [l for l in expected if expected[l] != cyc["placement"].get(l)]
            cyc["n_gpu_pairs"] = n_gpu
        if cycle == 0:
            outs = llm.chat(chat_prompts(args.heldout, args.n_greedy),
                            SamplingParams(temperature=0, max_tokens=args.max_tokens, logprobs=1))
            res["greedy"] = [{"text": o.outputs[0].text, "ids": list(o.outputs[0].token_ids),
                              "logprobs": [lp[t].logprob for t, lp in zip(o.outputs[0].token_ids,
                                                                          o.outputs[0].logprobs)]}
                             for o in outs]
            res["ppl"], res["ppl_tokens"] = perplexity(llm, open(args.wikitext).read(),
                                                       args.ppl_chunks, args.ppl_len)
            t1 = time.time()
            outs = llm.chat(chat_prompts(args.heldout, args.serve_prompts),
                            SamplingParams(temperature=0, max_tokens=args.serve_tokens))
            dt = time.time() - t1
            gen = sum(len(o.outputs[0].token_ids) for o in outs)
            res["serve"] = {"prompts": len(outs), "gen_tokens": gen, "seconds": round(dt, 2),
                            "gen_tok_s": round(gen / dt, 1)}
            if args.mode == "on":
                cyc["residency_after_serving"] = asdict(numa_memory.residency())
        else:
            llm.generate(["Hello"], SamplingParams(max_tokens=8))
        del llm
        gc.collect()
        cleanup_dist_env_and_memory()
        gc.collect()
        torch.accelerator.empty_cache()
        numa_memory.flush_deferred_releases()
        cyc.update(live_bytes_after_teardown=numa_memory.live_bytes(),
                   counters=dict(numa_memory.COUNTERS), after_teardown=MemPoller().sample())
        res["cycles"].append(cyc)
        print(f"cycle {cycle}: " + json.dumps({k: v for k, v in cyc.items() if k != "placement"})[:2000],
              flush=True)

    json.dump(res, open(args.out, "w"), indent=1)
    print(f"ppl={res['ppl']:.6f} serve={res['serve']} -> {args.out}")


if __name__ == "__main__":
    main()
