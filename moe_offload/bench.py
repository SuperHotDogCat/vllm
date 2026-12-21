#!/usr/bin/env python3
"""Throughput of one vLLM config: no offload, count-based expert placement, or
whole-tensor UVA offload of the expert weights at the same CPU bytes.

Decode at batch 1/8/64 (256 output tokens, EOS ignored), prefill of 2048-token
prompts, KV cache capacity, load time. One config per process.
Usage: bench.py --model M --mode base|place|uva [--cpu-offload-gb X --counts C
       --policy global|per-layer] --out result.json
"""

import argparse
import json
import os
import statistics
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["base", "place", "uva"], required=True)
    ap.add_argument("--cpu-offload-gb", type=float, default=0)
    ap.add_argument("--counts")
    ap.add_argument("--policy", default="global")
    ap.add_argument("--label", default="")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-decode", action="store_true")
    ap.add_argument("--engine-args", default="{}", help="extra LLM kwargs as JSON")
    ap.add_argument("--uva-params", default="w13_weight,w2_weight", help="cpu_offload_params for --mode uva")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    kwargs = dict(model=args.model, max_model_len=8192, seed=0, **json.loads(args.engine_args))
    if args.mode == "place":
        kwargs.update(cpu_offload_gb=args.cpu_offload_gb, cpu_offload_moe_counts=args.counts,
                      cpu_offload_moe_policy=args.policy)
    elif args.mode == "uva":
        kwargs.update(cpu_offload_gb=args.cpu_offload_gb, cpu_offload_params=set(args.uva_params.split(",")))
    t0 = time.time()
    llm = LLM(**kwargs)
    res = {"args": vars(args), "load_s": round(time.time() - t0, 1)}
    cache = llm.llm_engine.vllm_config.cache_config
    res["kv_tokens"] = (cache.num_gpu_blocks or 0) * cache.block_size

    prompts = [json.loads(l)["prompt"] for l in open(os.path.join(HERE, "data/sharegpt_heldout.jsonl"))]
    chats = [[{"role": "user", "content": p}] for p in prompts]
    tok = llm.get_tokenizer()
    ids = tok(open(os.path.join(HERE, "data/wikitext2_test.txt")).read()[:2_000_000])["input_ids"]
    prefill = [TokensPrompt(prompt_token_ids=ids[i * 2048:(i + 1) * 2048]) for i in range(32)]

    def timed(fn):
        fn()  # warm-up
        runs = []
        for _ in range(args.repeats):
            t = time.time()
            n = fn()
            runs.append(n / (time.time() - t))
        return {"tok_s": round(statistics.median(runs), 1), "runs": [round(r, 1) for r in runs]}

    def decode(bs):
        sp = SamplingParams(temperature=0, max_tokens=256, ignore_eos=True)
        def run():
            outs = llm.chat(chats[:bs], sp, use_tqdm=False)
            if bs == 8:
                res["greedy_bs8"] = [list(o.outputs[0].token_ids) for o in outs]
            return sum(len(o.outputs[0].token_ids) for o in outs)

        return run

    def prefill_run():
        llm.reset_prefix_cache()  # otherwise every run after the warm-up is a cache hit
        llm.generate(prefill, SamplingParams(max_tokens=1), use_tqdm=False)
        return 2048 * len(prefill)

    if not args.skip_decode:
        res["decode"] = {str(bs): timed(decode(bs)) for bs in (1, 8, 64)}
    res["prefill_2048x32"] = timed(prefill_run)
    if args.mode == "place":
        from dataclasses import asdict

        from vllm.model_executor.offloader import numa_memory
        from vllm.model_executor.offloader.base import get_offloader

        res["residency"] = {k: v for k, v in asdict(numa_memory.residency()).items() if k != "samples"}
        res["placement"] = {str(k): v for k, v in get_offloader().placement().items()}
    print("BENCH", json.dumps({k: v for k, v in res.items() if k not in ("placement", "greedy_bs8")}), flush=True)
    json.dump(res, open(args.out, "w"))


if __name__ == "__main__":
    main()
