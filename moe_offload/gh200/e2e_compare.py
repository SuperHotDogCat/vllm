#!/usr/bin/env python3
"""Compare the e2e runs and check the logged placement against plan_placement.py."""

import argparse
import json
import math
import re
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", required=True)
    ap.add_argument("--on-log", required=True)
    ap.add_argument("--counts", required=True)
    ap.add_argument("--num-experts", type=int, required=True)
    ap.add_argument("--cpu-offload-gb", type=float, required=True)
    ap.add_argument("--policy", default="global")
    ap.add_argument("--oracle", required=True, help="path to plan_placement.py")
    args = ap.parse_args()
    off, on = json.load(open(args.off)), json.load(open(args.on))
    fails = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what)
        if not ok:
            fails.append(what)

    check(off["texts"] == on["texts"], "greedy texts identical (offload off vs on)")
    d_gen = max(abs(a - b) for x, y in zip(off["gen_logprobs"], on["gen_logprobs"])
                for a, b in zip(x, y))
    d_ppl = max(abs(a - b) for a, b in zip(off["prompt_logprobs"], on["prompt_logprobs"]))
    print(f"perplexity off {off['perplexity']:.6f} on {on['perplexity']:.6f} "
          f"({off['ppl_tokens']} tokens); max |dlogprob| gen {d_gen:.3g} prompt {d_ppl:.3g}")
    check(off["perplexity"] == on["perplexity"], "perplexity identical")

    log = open(args.on_log).read()
    m = re.search(r"keeps (\d+) of (\d+) \(layer, expert\) pairs.*?; (\d+) B per expert", log)
    check(m is not None, "placement plan line found in log")
    if m:
        n_gpu, pairs, expert_bytes = map(int, m.groups())
        want = max(0, pairs - math.ceil(args.cpu_offload_gb * 2**30 / expert_bytes))
        check(n_gpu == want, f"n_gpu {n_gpu} == pairs - ceil(budget / expert_bytes) = {want}")
        subprocess.run([sys.executable, args.oracle, args.counts, "--num-experts",
                        str(args.num_experts), "--gpu-experts", str(n_gpu), "--policy",
                        args.policy, "--expert-bytes", str(expert_bytes), "-o",
                        "expected_placement.json"], check=True)
        exp = json.load(open("expected_placement.json"))
        got = {int(l): json.loads(s) for l, s in
               re.findall(r"MoE expert offload layer (\d+) GPU experts: (\[[^\]]*\])", log)}
        check(len(got) == len(exp["layers"]), f"per-layer GPU sets logged for {len(got)} layers")
        diff = [l for l, v in exp["layers"].items() if sorted(v["gpu"]) != got.get(int(l))]
        check(not diff, f"GPU expert sets equal plan_placement.py in every layer (diff: {diff[:5]})")
        hr = re.search(r"weighted GPU hit rate ([0-9.]+)", log)
        print("hit rate logged", hr and hr.group(1), "oracle",
              exp["summary"]["weighted_gpu_hit_rate"])
    check("all expert memory verified" in log, "page-residency check passed at load")
    for k in ["load_seconds", "peak_gpu_used_during_load_gib", "decode_tok_per_s_bs1",
              "decode_tok_per_s_bs32", "numa_pages_after_load", "numa_pages_after_warmup"]:
        print(f"{k}: off {off.get(k)}  on {on.get(k)}")
    print("RESULT:", "ALL PASS" if not fails else f"{len(fails)} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
