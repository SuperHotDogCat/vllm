#!/usr/bin/env python3
"""Table of bench_offload.py results for one model, with each placement's hit
rate re-evaluated on the REAL calibration counts (a random placement's own
report rates it against its synthetic counts, which says nothing).
usage: summarize_bench.py REAL_COUNTS.json BENCH.json...
"""
import json
import os
import sys

from vllm.model_executor.offloader.expert_placement import (
    load_expert_counts, select_gpu_experts)

real = load_expert_counts(sys.argv[1])
E = 1 + max(e for v in real.values() for e in v)
cands = {layer: range(E) for layer in real}
total = sum(sum(v.values()) for v in real.values())
rows = []
for path in sys.argv[2:]:
    r = json.load(open(path))
    if r.get("counts"):
        gpu = select_gpu_experts(load_expert_counts(r["counts"]), cands, r["gpu_pairs"], r["policy"])
        hit = sum(real[layer].get(e, 0) for layer, es in gpu.items() for e in es) / total
        name = f"{'real' if 'SYNTHETIC' not in r['counts'] else 'random'} {r['gpu_fraction']:.2f} {r['memory']}"
    else:
        hit, name = 1.0, "off"
    rows.append((name, hit, r["tpot_ms_batch1"], r[f"tok_s_batch{r['batch']}"], r["batch"], r["num_gpu_blocks"]))
off = next((x for x in rows if x[0] == "off"), None)
print(f"{'config':<22}{'hit(real)':>10}{'TPOT b1 ms':>12}{'x off':>7}{'tok/s bN':>10}{'x off':>7}{'KV blocks':>11}")
for name, hit, tpot, toks, b, kv in rows:
    rt = f"{tpot / off[2]:.2f}" if off else ""
    rs = f"{toks / off[3]:.2f}" if off else ""
    print(f"{name:<22}{hit:>10.3f}{tpot:>12.2f}{rt:>7}{toks:>10.0f}{rs:>7}{kv:>11}")
