#!/usr/bin/env python3
"""Is offload on within a nondeterministic backend's run-to-run spread?

    spread.py DIR TAG...   reads DIR/e2e_{TAG}_off{1..}.json and DIR/e2e_{TAG}_on{1..}.json

Per tag: every run's perplexity, the off and on groups' mean / std / range, an
exact two-sided permutation test of mean(on) - mean(off), greedy runs identical
within off, within on and across off/on, and whether every run's expert weight
digest is equal. Verdict "within spread" when the permutation p >= 0.05 and the
digests are equal.
"""

import itertools
import json
import statistics
import sys
from pathlib import Path


def load(d, tag, mode):
    runs = sorted(Path(d).glob(f"e2e_{tag}_{mode}[0-9]*.json"))
    return [json.load(open(p)) for p in runs]


def greedy_same(a, b):
    return sum(x["ids"] == y["ids"] for x, y in zip(a["greedy"], b["greedy"]))  # noqa: B905


def pairs_same(xs, ys=None):
    ps = itertools.combinations(xs, 2) if ys is None else itertools.product(xs, ys)
    vals = [greedy_same(a, b) for a, b in ps]
    return f"{min(vals)}-{max(vals)}/{len(xs[0]['greedy'])} (mean {statistics.mean(vals):.1f})"


def perm_p(a, b):
    obs = abs(statistics.mean(b) - statistics.mean(a))
    allv, n, hits, total = a + b, len(a), 0, 0
    for idx in itertools.combinations(range(len(allv)), n):
        ga = [allv[i] for i in idx]
        gb = [allv[i] for i in range(len(allv)) if i not in idx]
        hits += abs(statistics.mean(gb) - statistics.mean(ga)) >= obs - 1e-12
        total += 1
    return hits / total


def main():
    d, tags = sys.argv[1], sys.argv[2:]
    for tag in tags:
        off, on = load(d, tag, "off"), load(d, tag, "on")
        if len(off) < 2 or len(on) < 2:
            print(f"== {tag}: need >= 2 off and on runs, have {len(off)}/{len(on)}")
            continue
        po, pn = [r["ppl"] for r in off], [r["ppl"] for r in on]
        digests = {json.dumps(r["expert_digest"], sort_keys=True) for r in off + on}
        p = perm_p(po, pn)
        sd = lambda v: statistics.stdev(v)  # noqa: E731
        print(f"== {tag}: {len(off)} off, {len(on)} on")
        print("  ppl off " + " ".join(f"{v:.6f}" for v in po))
        print("  ppl on  " + " ".join(f"{v:.6f}" for v in pn))
        print(f"  off mean {statistics.mean(po):.6f} sd {sd(po):.6f} range {max(po) - min(po):.6f}")
        print(f"  on  mean {statistics.mean(pn):.6f} sd {sd(pn):.6f} range {max(pn) - min(pn):.6f}")
        print(f"  mean(on) - mean(off) {statistics.mean(pn) - statistics.mean(po):+.6f}, "
              f"permutation p {p:.3f}")
        print(f"  greedy identical: off/off {pairs_same(off)}, on/on {pairs_same(on)}, "
              f"off/on {pairs_same(off, on)}")
        print(f"  expert weight digests: {'all equal' if len(digests) == 1 else 'DIFFER'}")
        ok = p >= 0.05 and len(digests) == 1
        print(f"  {'PASS' if ok else 'FAIL'}  offload on within the backend's run-to-run spread")


if __name__ == "__main__":
    main()
