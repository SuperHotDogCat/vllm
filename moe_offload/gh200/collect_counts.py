#!/usr/bin/env python3
"""Real routing counts via --enable-return-routed-experts, and held-out GPU hit rates.

Corpus: the repo's docs/**/*.md cut into chunks; even chunks calibrate, odd chunks
evaluate. A third set is exactly what e2e_run.py times (PROMPTS x 8, 128 decode
tokens, ignore_eos). Every token (prompt and generated) counts once per layer.
Writes counts_{calib,eval,e2e}.json ({layer: {expert: count}}) and prints the GPU hit
rate the calibration placement gets on each set, for several GPU expert fractions.
Layer ids are block indices; all Qwen3-MoE blocks are MoE (dense blocks of other
models would show up as spurious rows).
"""

import argparse
import glob
import json
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from e2e_run import PROMPTS  # noqa: E402


def doc_chunks(num: int = 512, chars: int = 3000) -> list[str]:
    """The first `num` chunks of the repo docs; even ones calibrate, odd ones evaluate."""
    chunks = []
    for path in sorted(glob.glob(f"{REPO}/docs/**/*.md", recursive=True)):
        text = open(path, errors="replace").read()
        chunks += [
            text[i : i + chars]
            for i in range(0, len(text), chars)
            if len(text[i : i + chars]) > 500
        ]
    return chunks[:num]


def add(counts: np.ndarray, outs) -> int:
    """Count routed expert ids; returns how many ids were >= the routed expert
    count (fused shared-expert slots), which are dropped."""
    dropped = 0
    for o in outs:
        r = o.outputs[0].routed_experts  # [seq_len, num_layers, topk]
        assert r is not None, "no routed_experts: is the option on?"
        for layer in range(r.shape[1]):
            ids = r[:, layer].ravel().astype(np.int64)
            keep = ids < counts.shape[1]
            dropped += int((~keep).sum())
            counts[layer] += np.bincount(ids[keep], minlength=counts.shape[1])
    return dropped


def to_json(counts: np.ndarray) -> dict:
    return {
        str(layer): {str(e): int(c) for e, c in enumerate(row)}
        for layer, row in enumerate(counts)
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-chunks", type=int, default=512)
    ap.add_argument("--chunk-chars", type=int, default=3000)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--engine-args", default="{}", help="extra JSON kwargs for LLM()")
    ap.add_argument("--prefix", default="", help="output names counts_<prefix><set>.json")
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.model_executor.offloader.moe_placement import (
        gpu_hit_rate,
        select_gpu_experts,
    )

    chunks = doc_chunks(args.num_chunks, args.chunk_chars)
    print(f"{len(chunks)} doc chunks from {REPO}/docs")

    engine = {"max_model_len": 4096, "gpu_memory_utilization": 0.85}
    engine |= json.loads(args.engine_args)
    llm = LLM(model=args.model, seed=0, enable_return_routed_experts=True, **engine)
    num_layers = llm.llm_engine.model_config.get_total_num_hidden_layers()
    num_experts = llm.llm_engine.model_config.get_num_experts()
    greedy = SamplingParams(temperature=0, max_tokens=args.max_tokens)
    timed = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True)
    sets = {
        "calib": (chunks[0::2], greedy),
        "eval": (chunks[1::2], greedy),
        "e2e": ([f"{p} ({i})" for i, p in enumerate(PROMPTS * 8)], timed),
    }
    counts = {}
    for name, (prompts, sp) in sets.items():
        c = np.zeros((num_layers, num_experts), dtype=np.int64)
        if dropped := add(c, llm.generate(prompts, sp)):
            print(f"{name}: dropped {dropped} ids >= {num_experts} (fused shared expert)")
        counts[name] = {
            layer: {e: float(n) for e, n in enumerate(row)} for layer, row in enumerate(c)
        }
        path = os.path.join(args.out_dir, f"counts_{args.prefix}{name}.json")
        json.dump(to_json(c), open(path, "w"))
        top = np.sort(c, axis=1)[:, ::-1].cumsum(axis=1) / c.sum(axis=1, keepdims=True)
        print(
            f"wrote {path}: {len(prompts)} prompts, {c.sum() // num_layers} token-layer "
            f"visits/layer; mean share of top 25/50/75% experts "
            f"{top[:, num_experts // 4 - 1].mean():.3f}/"
            f"{top[:, num_experts // 2 - 1].mean():.3f}/"
            f"{top[:, 3 * num_experts // 4 - 1].mean():.3f}"
        )

    pairs = num_layers * num_experts
    print("GPU hit rate of the placement from counts_calib (rows: policy, GPU fraction)")
    print("policy     frac  calib  eval   e2e    | e2e oracle (own counts)")
    for policy in ("global", "per-layer"):
        for frac in (0.25, 0.5, 0.75):
            sel = select_gpu_experts(
                counts["calib"], range(num_experts), round(frac * pairs), policy
            )
            own = select_gpu_experts(
                counts["e2e"], range(num_experts), round(frac * pairs), policy
            )
            hr = [gpu_hit_rate(counts[n], sel) for n in ("calib", "eval", "e2e")]
            print(
                f"{policy:10} {frac:.2f}  "
                + "  ".join(f"{h:.3f}" for h in hr)
                + f"  | {gpu_hit_rate(counts['e2e'], own):.3f}"
            )


if __name__ == "__main__":
    main()
