#!/usr/bin/env python3
"""Summarize e2e_check.py results: offload on vs off per format.
Usage: compare_e2e.py RESULTS_DIR FMT [FMT ...]  (reads e2e_<fmt>_{off,on}.json)"""

import json
import sys
from pathlib import Path

GiB = 2**30


def main():
    d = Path(sys.argv[1])
    for fmt in sys.argv[2:]:
        try:
            off = json.load(open(d / f"e2e_{fmt}_off.json"))
            on = json.load(open(d / f"e2e_{fmt}_on.json"))
        except FileNotFoundError as e:
            print(f"== {fmt}: MISSING {e.filename}")
            continue
        off2_path = d / f"e2e_{fmt}_off2.json"
        off2 = json.load(open(off2_path)) if off2_path.exists() else None
        c0, c = off["cycles"][0], on["cycles"][0]
        same = sum(a["ids"] == b["ids"] for a, b in zip(off["greedy"], on["greedy"]))
        # A nondeterministic backend (Humming) is judged against its own off-vs-off spread.
        exact = off2 is None or (off2["ppl"] == off["ppl"]
                                 and all(a["ids"] == b["ids"] for a, b in zip(off["greedy"], off2["greedy"])))
        deltas = [abs(x - y) for a, b in zip(off["greedy"], on["greedy"])
                  for x, y in zip(a["logprobs"], b["logprobs"])]
        first_div = [next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), None)
                     for a, b in zip(off["greedy"], on["greedy"])]
        rl, rs = c["residency_load"], c["residency_after_serving"]
        live = [cy["live_bytes_after_teardown"] for cy in on["cycles"]]
        checks = {
            "placement == oracle": c["oracle_equal"],
            "residency after load": rl["misplaced"] == rl["not_present"] == rl.get("unbound_vmas", 0) == 0,
            "residency after serving": rs["misplaced"] == rs["not_present"] == rs.get("unbound_vmas", 0) == 0,
            "greedy ids identical": same == len(off["greedy"]) if exact else None,
            "ppl identical": off["ppl"] == on["ppl"] if exact else None,
            "no leak (live bytes 0)": all(v == 0 for v in live),
            "expert weight bytes identical (sha1)": (off.get("expert_digest") == on.get("expert_digest")
                                                     if "expert_digest" in on else None),
        }
        print(f"== {fmt}: {on['args']['model']}")
        for k, v in checks.items():
            print(f"  {'n/a ' if v is None else 'PASS' if v else 'FAIL'}  {k}")
        if off2 is not None:
            same2 = sum(a["ids"] == b["ids"] for a, b in zip(off["greedy"], off2["greedy"]))
            print(f"  off vs off2 (backend spread): greedy {same2}/{len(off['greedy'])} identical, "
                  f"ppl {off['ppl']:.6f} vs {off2['ppl']:.6f} (|d|={abs(off['ppl'] - off2['ppl']):.3g}); "
                  f"on vs off |dppl|={abs(off['ppl'] - on['ppl']):.3g}")
        print(f"  greedy: {same}/{len(off['greedy'])} identical, first divergence {first_div}, "
              f"max |dlogprob| over common prefix {max(deltas, default=0):.3g}")
        print(f"  ppl off={off['ppl']:.6f} on={on['ppl']:.6f} ({on['ppl_tokens']} tokens)")
        print(f"  residency load={rl['misplaced']}/{rl['not_present']}/{rl.get('unbound_vmas')}/{rl['pages']} "
              f"serving={rs['misplaced']}/{rs['not_present']}/{rs.get('unbound_vmas')}/{rs['pages']} "
              f"(misplaced/not present/unbound VMAs/pages), "
              f"GPU-node placed {rl['gpu_bytes'] / GiB:.2f} GiB, samples {rs['samples'][:3]}")
        print(f"  oracle diff layers: {c['oracle_diff_layers'][:10]}; GPU pairs {c['n_gpu_pairs']}, "
              f"expert bytes {c['expert_bytes']}")
        for name, x in (("off", c0), ("on", c)):
            print(f"  {name}: load {x['load_s']}s, peak NVML used during load "
                  f"{x['peak_nvml_load'] / GiB:.1f} GiB, peak HBM-node used {x['peak_hbm_node_load'] / GiB:.1f} GiB, "
                  f"after load NVML {x['after_load'][0] / GiB:.1f} GiB")
        print(f"  serve off={off['serve']} on={on['serve']}")
        print(f"  live bytes after teardown per cycle {live}; NVML/HBM-node after teardown "
              f"{[[round(v / GiB, 1) for v in cy['after_teardown']] for cy in on['cycles']]}")


if __name__ == "__main__":
    main()
