#!/usr/bin/env python3
"""One vLLM run (in-process engine) for the MoE offload end-to-end check.

Writes JSON: generated texts, prompt-logprob perplexity of a fixed passage,
peak GPU memory during load, NUMA pages of this process per node, throughput.
"""

import argparse
import json
import os
import re
import threading
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # model in this process

import torch  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "List three prime numbers greater than 100:",
]


def numa_pages() -> dict[str, int]:
    nodes: dict[str, int] = {}
    with open("/proc/self/numa_maps") as f:
        for line in f:
            for node, n in re.findall(r"\bN(\d+)=(\d+)", line):
                nodes[node] = nodes.get(node, 0) + int(n)
    return nodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passage", required=True, help="text file for perplexity")
    ap.add_argument("--engine-args", default="{}", help="JSON kwargs for LLM()")
    args = ap.parse_args()
    from vllm import LLM, SamplingParams

    free_min = [torch.cuda.mem_get_info()[0]]
    total = torch.cuda.mem_get_info()[1]
    done = threading.Event()

    def sample():
        while not done.is_set():
            free_min[0] = min(free_min[0], torch.cuda.mem_get_info()[0])
            time.sleep(0.05)

    threading.Thread(target=sample, daemon=True).start()
    t0 = time.perf_counter()
    llm = LLM(model=args.model, seed=0, max_model_len=4096,
              **json.loads(args.engine_args))
    load_s = time.perf_counter() - t0
    done.set()
    res = {
        "engine_args": json.loads(args.engine_args),
        "load_seconds": round(load_s, 1),
        "peak_gpu_used_during_load_gib": round((total - free_min[0]) / 2**30, 2),
        "numa_pages_after_load": numa_pages(),
    }
    greedy = SamplingParams(temperature=0, max_tokens=64, logprobs=1)
    outs = llm.generate(PROMPTS, greedy)
    res["texts"] = [o.outputs[0].text for o in outs]
    res["gen_logprobs"] = [
        [next(iter(d.values())).logprob for d in o.outputs[0].logprobs] for o in outs
    ]
    passage = open(args.passage).read()
    ppl_out = llm.generate([passage], SamplingParams(max_tokens=1, prompt_logprobs=0))
    lps = [next(iter(d.values())).logprob for d in ppl_out[0].prompt_logprobs[1:]]
    res["ppl_tokens"] = len(lps)
    res["prompt_logprobs"] = lps
    res["perplexity"] = float(torch.tensor(lps).neg().mean().exp())
    for bs in (1, 32):
        sp = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True)
        llm.generate(PROMPTS[:1] * bs, sp)  # warm-up
        t0 = time.perf_counter()
        o = llm.generate([f"{p} ({i})" for i, p in enumerate(PROMPTS * 8)][:bs], sp)
        dt = time.perf_counter() - t0
        res[f"decode_tok_per_s_bs{bs}"] = round(
            sum(len(x.outputs[0].token_ids) for x in o) / dt, 1
        )
    res["numa_pages_after_warmup"] = numa_pages()
    json.dump(res, open(args.out, "w"), indent=1)
    print("WROTE", args.out, {k: v for k, v in res.items() if "logprobs" not in k})


if __name__ == "__main__":
    main()
