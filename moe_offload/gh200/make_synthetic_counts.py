#!/usr/bin/env python3
"""Write a SYNTHETIC routing-count file for functional tests only (never for
performance conclusions). Layer/expert ids follow --moe-offload-counts:
absolute decoder block index, global expert id. MoE layers and expert count
are read from the model's HF config.json.

usage: make_synthetic_counts.py MODEL_OR_CONFIG_DIR OUT.json [--seed 0]
"""
import argparse, json, os, random

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
path = os.path.join(a.model, "config.json") if os.path.isdir(a.model) else None
if path is None:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(a.model, "config.json")
cfg = json.load(open(path))
cfg = cfg.get("text_config", cfg)
E = next(cfg[k] for k in ("num_experts", "num_local_experts", "n_routed_experts") if cfg.get(k))
L = cfg["num_hidden_layers"]
dense = set(cfg.get("mlp_only_layers") or []) | set(range(cfg.get("first_k_dense_replace", 0)))
step = cfg.get("decoder_sparse_step", 1) or 1
moe_layers = [l for l in range(L) if l not in dense and (l + 1) % step == 0]
rng = random.Random(a.seed)
counts = {}
for l in moe_layers:
    order = list(range(E)); rng.shuffle(order)
    counts[str(l)] = {str(e): int(1e6 / (r + 1) ** 1.1) for r, e in enumerate(order)}  # Zipf-like
assert "SYNTHETIC" in os.path.basename(a.out), "output file name must contain SYNTHETIC"
json.dump(counts, open(a.out, "w"))
print(f"wrote {a.out}: {len(moe_layers)} MoE layers x {E} experts (SYNTHETIC, seed {a.seed})")
