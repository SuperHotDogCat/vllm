#!/usr/bin/env python3
"""Compare vLLM's select_gpu_experts with the reference plan_placement.py on
one count file over several budgets and both policies.
usage: compare_with_oracle.py COUNTS.json NUM_EXPERTS"""
import json, os, subprocess, sys, tempfile
from vllm.model_executor.offloader.expert_placement import load_expert_counts, select_gpu_experts

counts_path, E = sys.argv[1], int(sys.argv[2])
here = os.path.dirname(os.path.abspath(__file__))
counts = load_expert_counts(counts_path)
cands = {l: range(E) for l in counts}
fails = 0
for policy, flag, values in (("global", "--gpu-experts", [0, 1, 37, len(counts) * E // 3, len(counts) * E]),
                             ("per-layer", "--gpu-experts-per-layer", [0, 1, 5, E // 2, E])):
    for v in values:
        with tempfile.NamedTemporaryFile(suffix=".json") as f:
            subprocess.run([sys.executable, f"{here}/plan_placement.py", counts_path, "--num-experts", str(E),
                            flag, str(v), "--policy", policy, "-o", f.name], check=True, capture_output=True)
            oracle = {int(l): set(x["gpu"]) for l, x in json.load(open(f.name))["layers"].items()}
        n = v * len(counts) if policy == "per-layer" else v
        mine = {l: set(s) for l, s in select_gpu_experts(counts, cands, n, policy).items()}
        ok = mine == oracle
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} oracle {policy} {flag} {v}")
sys.exit(1 if fails else 0)
