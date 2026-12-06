#!/usr/bin/env python3
"""SYNTHETIC routing counts for functional testing only (Zipf-like, seeded).
Not real routing statistics: hit rates and speeds measured with it mean nothing."""
import argparse, json, random
ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, required=True)
ap.add_argument("--experts", type=int, required=True)
ap.add_argument("--first-layer", type=int, default=0)
ap.add_argument("-o", required=True)
a = ap.parse_args()
rng = random.Random(0)
out = {}
for l in range(a.first_layer, a.first_layer + a.layers):
    order = list(range(a.experts)); rng.shuffle(order)
    out[str(l)] = {str(e): int(100000 / (rank + 1)) for rank, e in enumerate(order) if rank < a.experts - 8}
json.dump(out, open(a.o, "w"))
print("wrote", a.o)
