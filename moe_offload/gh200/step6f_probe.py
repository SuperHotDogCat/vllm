#!/usr/bin/env python3
"""RT6f: stop the UVM driver from migrating placed pages.

RT6e: a Triton read of pinned placed memory moves the same 17 GPU-node pages to
the CPU node in 8/10 runs (UVM SAM migration is enabled, uvm_disable_sam_migration=N).
Variants, each repeating the RT6e sequence on the uint8 (8, 5760, 1440) tensor:
  A  as now (bind, populate, pin)
  B  + cuMemAdvise SET_PREFERRED_LOCATION per run: device 0 (HBM) / HOST_NUMA cpu node
  C  B + SET_ACCESSED_BY device 0
Also prints VmPin (whether cudaHostRegister pins at all on this ATS system).
"""

import ctypes
import os
import re
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from vllm.model_executor.offloader import numa_memory as nm  # noqa: E402
from step3_unit_test import triton_reads  # noqa: E402

ITERS = int(os.environ.get("ITERS", 10))
SHAPE, DTYPE = (8, 5760, 1440), torch.uint8
ON_GPU = [True, False, False, True, True, False, True, False]
cuda = ctypes.CDLL("libcuda.so.1")


class CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


_DEVICE, _HOST_NUMA = 1, 3
_SET_PREFERRED_LOCATION, _SET_ACCESSED_BY = 3, 5
cuda.cuMemAdvise_v2.argtypes = [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_int, CUmemLocation]


def advise(t, nodes, accessed_by):
    m = nm._mapping_of(t)
    base = t.untyped_storage().data_ptr()
    for r in m.runs:
        # HBM is a device location, not a host NUMA node (HOST_NUMA 1 -> invalid value).
        loc = CUmemLocation(_DEVICE, 0) if r.on_gpu else CUmemLocation(_HOST_NUMA, nodes.cpu)
        err = cuda.cuMemAdvise_v2(base + r.begin, r.end - r.begin, _SET_PREFERRED_LOCATION, loc)
        if err:
            return f"SET_PREFERRED_LOCATION(type {loc.type} id {loc.id}) -> CUresult {err}"
    if accessed_by:
        err = cuda.cuMemAdvise_v2(base, m.nbytes, _SET_ACCESSED_BY, CUmemLocation(_DEVICE, 0))
        if err:
            return f"SET_ACCESSED_BY(device 0) -> CUresult {err}"
    return None


def vm_pin():
    return re.search(r"VmPin:\s+(\d+ kB)", open("/proc/self/status").read())[1]


def main():
    nodes = nm.detect_numa_nodes(0)
    stride = torch.empty(SHAPE, device="meta").stride()
    for variant in ("A", "B", "C"):
        bad, err, pins = [], None, set()
        for it in range(ITERS):
            t = nm.alloc_placed(SHAPE, stride, DTYPE, ON_GPU, nodes, 0)
            if variant != "A":
                err = advise(t, nodes, accessed_by=variant == "C")
                if err:
                    del t
                    break
            src = torch.randint(0, 255, SHAPE, dtype=DTYPE)
            t.copy_(src)
            g = src.cuda()
            t.zero_()
            t.copy_(g)
            torch.empty_like(g).copy_(t)
            torch.cuda.synchronize()
            before = vm_pin()
            nm.pin(t)
            pins.add(f"{before} -> {vm_pin()}")
            ok = triton_reads(t)
            r = nm.residency(t)
            if r.misplaced or not ok:
                bad.append((it, r.misplaced, ok, r.samples[:2]))
            del t, g
            torch.cuda.synchronize()
        print(f"variant {variant}: " + (f"advise failed: {err}" if err else
              f"{len(bad)}/{ITERS} iterations misplaced after Triton read {bad[:2]}; "
              f"VmPin around pin {sorted(pins)[:2]}"))
    print("live bytes:", nm.live_bytes())


if __name__ == "__main__":
    main()
