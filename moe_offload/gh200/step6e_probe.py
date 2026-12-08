#!/usr/bin/env python3
"""RT6e: which operation moves placed pages off their node?

Repeats the unit test's sequence (alloc, H2D, D2D in, D2H out, GPU matmul, pin,
Triton read, unpin, free) and checks residency after every step, then once more
after a pause (asynchronous migration). Prints, per step, how often and how many
pages were misplaced, with the expected/actual node of the first ones.
"""

import collections
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from vllm.model_executor.offloader import numa_memory as nm  # noqa: E402
from step3_unit_test import triton_reads  # noqa: E402

ITERS = int(os.environ.get("ITERS", 10))
CASES = [((8, 2048, 768), torch.bfloat16), ((8, 5760, 1440), torch.uint8)]
ON_GPU = [True, False, False, True, True, False, True, False]


def main():
    nodes = nm.detect_numa_nodes(0)
    hits: dict[str, list] = collections.defaultdict(list)
    for it in range(ITERS):
        for shape, dtype in CASES:
            tag = f"{dtype} {shape}"

            def check(step, t):
                r = nm.residency(t)
                if r.misplaced:
                    hits[f"{tag} | {step}"].append((it, r.misplaced, r.samples[:3]))

            stride = torch.empty(shape, device="meta").stride()
            t = nm.alloc_placed(shape, stride, dtype, ON_GPU, nodes, 0)
            check("1 alloc", t)
            src = (torch.randn(shape, dtype=dtype) if dtype.is_floating_point
                   else torch.randint(0, 255, shape, dtype=dtype))
            t.copy_(src)
            torch.cuda.synchronize()
            check("2 H2D copy into placed", t)
            torch.equal(t.cpu(), src)
            check("3 D2H copy out (t.cpu())", t)
            g = src.cuda()
            t.zero_()
            t.copy_(g)
            torch.cuda.synchronize()
            check("4 GPU zero_ + D2D copy in", t)
            back = torch.empty_like(g)
            back.copy_(t)
            torch.cuda.synchronize()
            check("5 D2D copy out", t)
            if dtype.is_floating_point:
                x = torch.randn(16, shape[2], dtype=dtype, device="cuda")
                for e in range(shape[0]):
                    _ = x @ t[e].T
                torch.cuda.synchronize()
                check("6 GPU matmul", t)
            nm.pin(t)
            check("7 pin", t)
            triton_reads(t)
            check("8 Triton read", t)
            time.sleep(2)
            check("9 after 2 s pinned", t)
            del t, g, back
            torch.cuda.synchronize()
    print(f"{ITERS} iterations x {len(CASES)} tensors; steps with misplaced pages:")
    if not hits:
        print("  none")
    for step, v in sorted(hits.items()):
        print(f"  {step}: {len(v)}/{ITERS} iterations, e.g. {v[:2]}")
    print("live bytes:", nm.live_bytes())


if __name__ == "__main__":
    main()
