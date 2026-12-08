#!/usr/bin/env python3
"""Collect MoE routing counts with vLLM's routed-experts capture.

Writes `{layer: {expert: count}}` (absolute decoder block index, global expert
id), counting every prompt and generated token of greedy chat completions.
Usage: collect_counts.py --model M --prompts P.jsonl --out counts.json
"""

import argparse
import json
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True, help="jsonl with {'prompt': ...}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-prompts", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--engine-args", default="{}", help="extra LLM kwargs as JSON")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    prompts = [json.loads(line)["prompt"] for line in open(args.prompts)][: args.num_prompts]
    llm = LLM(
        model=args.model,
        enable_return_routed_experts=True,
        max_model_len=8192,
        seed=0,
        **json.loads(args.engine_args),
    )
    num_experts = llm.llm_engine.model_config.get_num_experts()
    t0 = time.time()
    outs = llm.chat(
        [[{"role": "user", "content": p}] for p in prompts],
        SamplingParams(temperature=0, max_tokens=args.max_tokens),
    )
    counts = None
    tokens = short = 0
    for o in outs:
        routed = o.outputs[0].routed_experts
        if routed is None:
            raise SystemExit("no routed_experts returned: capture unsupported by this MoE kernel")
        routed = np.asarray(routed)
        if counts is None:
            counts = np.zeros((routed.shape[1], num_experts), dtype=np.int64)
        tokens += routed.shape[0]
        short += routed.shape[0] < len(o.prompt_token_ids) + len(o.outputs[0].token_ids) - 1
        for layer in range(routed.shape[1]):
            ids = routed[:, layer, :].ravel().astype(np.int64)
            np.add.at(counts[layer], ids[ids < num_experts], 1)  # drop fused shared
    result = {
        str(layer): {str(e): int(c) for e, c in enumerate(row) if c}
        for layer, row in enumerate(counts)
        if row.any()
    }
    json.dump(result, open(args.out, "w"))
    per_layer = counts.sum(1)
    print(f"collected {tokens} tokens from {len(outs)} prompts in {time.time() - t0:.1f}s; "
          f"{len(result)} layers with counts (of {counts.shape[0]}), {num_experts} experts, "
          f"routed per layer min/max {per_layer.min()}/{per_layer.max()}, "
          f"{short} requests with fewer routed tokens than prompt+output-1 -> {args.out}")


if __name__ == "__main__":
    main()
