#!/usr/bin/env python3
"""RT6b: can Triton read placed (mmap + mbind) memory, and does registering it with
CUDA (cudaHostRegister) keep every page on its NUMA node?

Triton's launcher asks the driver about each pointer (cuPointerGetAttribute) and
rejects memory CUDA does not know. Pinned whole-tensor UVA memory is known; plain
mmap memory is not. Registering pins the pages; if the HBM node is ZONE_MOVABLE,
the kernel may migrate long-term-pinned pages off it, which the residency check shows.
"""

import ctypes
import os
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from vllm.model_executor.offloader import numa_memory as nm  # noqa: E402


@triton.jit
def _copy(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + offs, tl.load(src + offs, mask=offs < n), mask=offs < n)


def triton_reads(t: torch.Tensor) -> str:
    out = torch.empty(t.numel(), dtype=t.dtype, device="cuda")
    try:
        _copy[(triton.cdiv(t.numel(), 1024),)](t.view(-1), out, t.numel(), BLOCK=1024)
        torch.cuda.synchronize()
        return "ok, exact" if torch.equal(out, t.view(-1)) else "ran, WRONG DATA"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def driver_knows(t: torch.Tensor) -> int:
    cuda = ctypes.CDLL("libcuda.so.1")
    dev_ptr = ctypes.c_uint64()
    # CU_POINTER_ATTRIBUTE_DEVICE_POINTER = 3; 0 = CUDA_SUCCESS
    return cuda.cuPointerGetAttribute(ctypes.byref(dev_ptr), 3, ctypes.c_uint64(t.data_ptr()))


def main():
    print("torch", torch.__version__, "triton", triton.__version__)
    for line in open("/proc/zoneinfo"):
        if line.startswith("Node"):
            print("zoneinfo:", line.strip())
    nodes = nm.detect_numa_nodes(0)
    shape = (8, 2048, 768)
    on_gpu = [True, False, False, True, True, False, True, False]
    t = nm.alloc_placed(shape, torch.empty(shape, device="meta").stride(), torch.bfloat16,
                        on_gpu, nodes, 0)
    t.copy_(torch.randn(shape, dtype=torch.bfloat16))
    torch.cuda.synchronize()
    print("unregistered: cuPointerGetAttribute =", driver_knows(t))
    print("unregistered: triton read ->", triton_reads(t))
    nbytes = t.numel() * t.element_size()
    for flags, what in [(0, "default"), (2, "mapped")]:
        err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), nbytes, flags)
        print(f"cudaHostRegister({what}) ->", err)
        if int(err) != 0:
            continue
        r = nm.residency(t)
        print(f"  registered: residency {r.pages} pages, misplaced {r.misplaced} {r.samples}")
        print("  registered: cuPointerGetAttribute =", driver_knows(t))
        print("  registered: triton read ->", triton_reads(t))
        x = torch.randn(16, 768, dtype=torch.bfloat16, device="cuda")
        print("  registered: matmul equals HBM copy:",
              all(torch.equal(x @ t[e].T, x @ t[e].cuda().clone().T) for e in range(8)))
        print("  cudaHostUnregister ->", torch.cuda.cudart().cudaHostUnregister(t.data_ptr()))
        r = nm.residency(t)
        print(f"  after unregister: misplaced {r.misplaced}")
        break
    del t
    torch.cuda.synchronize()
    print("live bytes after free:", nm.live_bytes())


if __name__ == "__main__":
    main()
