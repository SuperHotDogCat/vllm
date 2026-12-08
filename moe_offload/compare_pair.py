#!/usr/bin/env python3
"""Compare two e2e_check results: greedy ids, logprobs up to divergence, perplexity;
plus placement checks of any placed run.  Usage: compare_pair.py REF.json OTHER.json"""

import json
import sys

ref, other = (json.load(open(p)) for p in sys.argv[1:3])
same, dlp, notes = 0, 0.0, []
for i, (a, b) in enumerate(zip(ref["greedy"], other["greedy"])):
    same += a["ids"] == b["ids"]
    k = next((j for j, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), len(a["ids"]))
    dlp = max([dlp] + [abs(x - y) for x, y in zip(a["logprobs"][:k], b["logprobs"][:k])])
    if k < len(a["ids"]):
        notes.append(f"seq {i} diverges at {k}: lp {a['logprobs'][k]:.4f} vs {b['logprobs'][k]:.4f}")
print(f"{sys.argv[1]} vs {sys.argv[2]}: greedy identical {same}/{len(ref['greedy'])}, "
      f"max |dlogprob| before divergence {dlp:.3g}, ppl {ref['ppl']:.6f} vs {other['ppl']:.6f}")
for n in notes:
    print("  " + n)
for name, r in zip(sys.argv[1:3], (ref, other)):
    for c, cyc in enumerate(r["cycles"]):
        res = cyc.get("residency_load")
        print(f"  {name} cycle {c}: load {cyc['load_s']}s, peak HBM node during load "
              f"{cyc['peak_hbm_node_load'] / 2**30:.1f} GiB, live bytes after teardown "
              f"{cyc.get('live_bytes_after_teardown')}"
              + ("" if res is None else
                 f", residency {[res[k] for k in ('misplaced', 'not_present', 'unbound_vmas')]}"
                 f", oracle_equal {cyc['oracle_equal']}"))
