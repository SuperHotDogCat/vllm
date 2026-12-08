#!/usr/bin/env python3
"""Compare vLLM's `select_gpu_experts` with the reference `plan_placement.py`
on synthetic count files (CPU only). Usage: python3 test_against_oracle.py"""

import importlib.util
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "moe_placement", HERE.parent / "vllm/model_executor/offloader/moe_placement.py"
)
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)


def oracle(counts_path, E, budget_args, policy):
    with tempfile.NamedTemporaryFile(suffix=".json") as out:
        subprocess.run(
            [sys.executable, HERE / "plan_placement.py", counts_path, "--num-experts", str(E),
             "--policy", policy, "-o", out.name, *budget_args],
            check=True, capture_output=True)
        res = json.load(open(out.name))
    return {int(l): frozenset(v["gpu"]) for l, v in res["layers"].items()}


def main():
    rng = random.Random(1)
    cases = 0
    for trial in range(40):
        L, E = rng.randint(1, 6), rng.choice([4, 8, 32, 128])
        layers = rng.sample(range(L + 3), L)
        counts = {l: {e: rng.choice([0, 1, 2, 3, rng.randint(0, 10**6)])
                      for e in range(E) if rng.random() < 0.8} for l in layers}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({str(l): {str(e): c for e, c in d.items()} for l, d in counts.items()}, f)
        parsed = mp.load_expert_counts(f.name)
        lay = sorted(parsed)
        n = rng.randint(0, L * E)
        expert_bytes = rng.choice([65536, 3 * 2**20, 8294400])
        for policy in ["global", "per-layer"]:
            got = mp.select_gpu_experts(parsed, lay, range(E), n, policy)
            assert got == oracle(f.name, E, ["--gpu-experts", str(n)], policy), (trial, policy)
            cases += 1
        k = rng.randint(0, E)
        got = mp.select_gpu_experts(parsed, lay, range(E), k * L, "per-layer")
        assert got == oracle(f.name, E, ["--gpu-experts-per-layer", str(k)], "per-layer")
        # byte budget: the oracle takes a GPU budget; vLLM a CPU budget
        n_gpu = mp.num_gpu_experts(L * E, expert_bytes, rng.randint(0, L * E * expert_bytes))
        got = mp.select_gpu_experts(parsed, lay, range(E), n_gpu, "global")
        gib = n_gpu * expert_bytes / 2**30
        assert got == oracle(f.name, E, ["--gpu-budget-gib", repr(gib), "--expert-bytes",
                                         str(expert_bytes)], "global"), trial
        cases += 2
    print(f"oracle comparison: {cases} cases PASS")


if __name__ == "__main__":
    main()
