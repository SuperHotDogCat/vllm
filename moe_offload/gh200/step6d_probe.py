#!/usr/bin/env python3
"""RT6d: does pinning (cudaHostRegister) migrate placed pages off their node?

Long-term pins may not stay in ZONE_MOVABLE: the kernel migrates such pages to a
non-movable zone first, and that zone may be on another node. Prints NUMA
balancing, the zone layout of the nodes, and the zone free-page deltas and
residency when GPU-node and CPU-node mappings of a few GiB are pinned.
"""

import glob
import os
import re
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from vllm.model_executor.offloader import numa_memory as nm  # noqa: E402


def zones() -> dict[tuple[int, str], dict[str, int]]:
    out, key = {}, None
    for line in open("/proc/zoneinfo"):
        if m := re.match(r"Node (\d+), zone\s+(\w+)", line):
            key = (int(m[1]), m[2])
            out[key] = {}
        elif key and (m := re.match(r"\s+(pages free|managed|present)\s+(\d+)", line)):
            out[key][m[1].replace("pages ", "")] = int(m[2])
    return out


def show_zones(z, nodes):
    for (n, name), v in sorted(z.items()):
        if n in nodes and v.get("present"):
            gib = {k: round(x * nm.PAGE_SIZE / 2**30, 2) for k, x in v.items()}
            print(f"  node {n} {name:8} GiB {gib}")


def main():
    print("numa_balancing:", open("/proc/sys/kernel/numa_balancing").read().strip())
    nodes = nm.detect_numa_nodes(0)
    print("nodes", nodes)
    for n in (nodes.cpu, nodes.gpu):
        blocks = glob.glob(f"/sys/devices/system/node/node{n}/memory[0-9]*")
        kinds = {}
        for b in blocks:
            try:
                z = open(f"{b}/valid_zones").read().split()[0]
            except OSError:
                z = "?"
            kinds[z] = kinds.get(z, 0) + 1
        print(f"node {n} memory blocks by current zone: {kinds}")
    z0 = zones()
    show_zones(z0, {nodes.cpu, nodes.gpu})
    shape = (64, 4096, 8192)  # 2 GiB uint8, 64 experts of 32 MiB
    stride = torch.empty(shape, device="meta").stride()
    for label, on_gpu in [("all GPU", [True] * 64), ("all CPU", [False] * 64),
                          ("mixed", [i % 2 == 0 for i in range(64)])]:
        t = nm.alloc_placed(shape, stride, torch.uint8, on_gpu, nodes, 0)
        t.fill_(1)
        torch.cuda.synchronize()
        before = zones()
        r0 = nm.residency(t)
        nm.pin(t)
        after = zones()
        r1 = nm.residency(t)
        print(f"{label}: misplaced before pin {r0.misplaced}, after pin {r1.misplaced} of "
              f"{r1.pages} {r1.samples[:3]}")
        for k in sorted(before):
            d = after[k].get("free", 0) - before[k].get("free", 0)
            if k[0] in (nodes.cpu, nodes.gpu) and abs(d) > 16:
                print(f"    free-page delta node {k[0]} {k[1]}: {d:+d} pages "
                      f"({d * nm.PAGE_SIZE / 2**30:+.2f} GiB)")
        del t
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
