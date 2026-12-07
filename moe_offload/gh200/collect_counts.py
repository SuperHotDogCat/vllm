#!/usr/bin/env python3
"""Collect real routing counts for --moe-offload-counts from a calibration
set: runs vLLM with --enable-return-routed-experts (offload off) and counts,
over prompt and generated tokens, how often each (layer, expert) is routed.

Layer ids are absolute decoder block indices, expert ids global ids (the
--moe-offload-counts convention). Calibration prompts come from a text/jsonl
file (one prompt per line, or {"prompt"/"instruction"/"text": ...}) or, by
default, a slice of the tatsu-lab/alpaca instructions; benchmarks should use
a different slice.

usage: collect_counts.py MODEL OUT.json [--prompts FILE] [--num-prompts 512]
                         [--offset 0] [--max-tokens 128]
"""
import argparse
import json
import os

import numpy as np

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


def load_prompts(path, n, offset):
    if path:
        out = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    d = json.loads(line)
                    line = next(d[k] for k in ("prompt", "instruction", "text") if d.get(k))
                out.append(line)
        return out[offset:offset + n]
    from datasets import load_dataset

    ds = load_dataset("tatsu-lab/alpaca", split=f"train[{offset}:{offset + n}]")
    return [(r["instruction"] + ("\n" + r["input"] if r["input"] else "")) for r in ds]


def moe_layer_ids(model):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model)
    cfg = getattr(cfg, "text_config", cfg)
    L = cfg.num_hidden_layers
    dense = set(getattr(cfg, "mlp_only_layers", None) or [])
    dense |= set(range(getattr(cfg, "first_k_dense_replace", 0) or 0))
    step = getattr(cfg, "decoder_sparse_step", 1) or 1
    return L, [i for i in range(L) if i not in dense and (i + 1) % step == 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--prompts")
    ap.add_argument("--num-prompts", type=int, default=512)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--moe-backend", help="e.g. triton_unfused for gpt-oss: routed-"
                    "experts capture needs a non-monolithic MoE kernel; routing "
                    "itself does not depend on the expert kernel")
    a = ap.parse_args()

    import vllm_triton_kernels_fix  # noqa: F401  (see e2e_check.py)
    from vllm import LLM, SamplingParams

    prompts = load_prompts(a.prompts, a.num_prompts, a.offset)
    extra = {"moe_backend": a.moe_backend} if a.moe_backend else {}
    llm = LLM(model=a.model, max_model_len=a.max_model_len, seed=0,
              enable_return_routed_experts=True, **extra)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=a.max_tokens))
    L, moe_layers = moe_layer_ids(a.model)
    counts: dict[int, dict[int, int]] = {}
    tokens = 0
    for o in outs:
        r = o.outputs[0].routed_experts  # [seq_len, layer_num, topk]
        if r is None:
            raise SystemExit("no routed_experts in the output; is "
                             "--enable-return-routed-experts supported here?")
        if r.shape[1] == L:
            ids = list(range(L))
        elif r.shape[1] == len(moe_layers):
            ids = moe_layers
        else:
            raise SystemExit(f"routed_experts has {r.shape[1]} layers; the model has "
                             f"{L} decoder layers, {len(moe_layers)} MoE layers")
        tokens += r.shape[0]
        for i, layer in enumerate(ids):
            if layer not in moe_layers:
                continue
            experts, n = np.unique(r[:, i, :], return_counts=True)
            d = counts.setdefault(layer, {})
            for e, c in zip(experts.tolist(), n.tolist()):
                if e >= 0:
                    d[e] = d.get(e, 0) + c
    with open(a.out, "w") as f:
        json.dump({str(k): {str(e): c for e, c in sorted(v.items())}
                   for k, v in sorted(counts.items())}, f)
    seen = sum(len(v) for v in counts.values())
    print(f"wrote {a.out}: {len(prompts)} prompts, {tokens} tokens, {len(counts)} MoE layers, "
          f"{seen} (layer, expert) pairs seen")


if __name__ == "__main__":
    main()
