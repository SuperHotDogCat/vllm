#!/usr/bin/env python3
"""RT7: feasibility of a VMM-backed placed tensor (D13).

RT6e/f: the UVM driver migrates GPU-accessed mmap pages regardless of mbind,
cudaHostRegister (VmPin stays 0) or cuMemAdvise. CUDA-owned physical memory is
not migrated: one allocation per run of experts (cuMemCreate on DEVICE 0 for
GPU runs, on HOST_NUMA <cpu node> for CPU runs), mapped back to back into one
reserved VA range (cuMemMap) with read/write access for device 0.
Checks: granularity, alloc + map, every access pattern of the unit test incl.
Triton, physical location per run (allocation properties and read bandwidth),
cudaMemGetInfo accounting, release.
"""

import ctypes
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from vllm.model_executor.offloader.moe_placement import page_aligned_runs  # noqa: E402
from step3_unit_test import triton_reads  # noqa: E402

cu = ctypes.CDLL("libcuda.so.1")
DEVICE, HOST_NUMA = 1, 3
CPU_NODE = int(os.environ.get("CPU_NODE", 0))
FAILS = []


class Loc(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class AllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class Prop(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int),
                ("location", Loc), ("win32HandleMetaData", ctypes.c_void_p),
                ("allocFlags", AllocFlags)]


class AccessDesc(ctypes.Structure):
    _fields_ = [("location", Loc), ("flags", ctypes.c_int)]


def ck(err, what):
    if err:
        name = ctypes.c_char_p()
        cu.cuGetErrorName(err, ctypes.byref(name))
        raise RuntimeError(f"{what} -> {err} {name.value}")


def prop(loc_type, loc_id):
    p = Prop()
    p.type = 1  # CU_MEM_ALLOCATION_TYPE_PINNED
    p.location = Loc(loc_type, loc_id)
    return p


def granularity(p, option):
    g = ctypes.c_size_t()
    ck(cu.cuMemGetAllocationGranularity(ctypes.byref(g), ctypes.byref(p), option), "granularity")
    return g.value


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


class Placed:
    """__cuda_array_interface__ over a VMM range; frees itself in release()."""

    def __init__(self, shape, dtype, on_gpu, gran):
        n = 1
        for s in shape:
            n *= s
        esize = torch.empty((), dtype=dtype).element_size()
        slab = n // shape[0] * esize
        self.runs = page_aligned_runs(on_gpu, slab, gran)
        self.size = self.runs[-1].end
        self.base = ctypes.c_uint64()
        ck(cu.cuMemAddressReserve(ctypes.byref(self.base), ctypes.c_size_t(self.size),
                                  ctypes.c_size_t(gran), ctypes.c_uint64(0), ctypes.c_uint64(0)),
           "cuMemAddressReserve")
        self.handles = []
        for r in self.runs:
            h = ctypes.c_uint64()
            p = prop(DEVICE, 0) if r.on_gpu else prop(HOST_NUMA, CPU_NODE)
            ck(cu.cuMemCreate(ctypes.byref(h), ctypes.c_size_t(r.end - r.begin), ctypes.byref(p),
                              ctypes.c_uint64(0)), f"cuMemCreate({r})")
            ck(cu.cuMemMap(ctypes.c_uint64(self.base.value + r.begin), ctypes.c_size_t(r.end - r.begin),
                           ctypes.c_size_t(0), h, ctypes.c_uint64(0)), "cuMemMap")
            self.handles.append(h)
        desc = AccessDesc(Loc(DEVICE, 0), 3)  # READWRITE
        ck(cu.cuMemSetAccess(ctypes.c_uint64(self.base.value), ctypes.c_size_t(self.size),
                             ctypes.byref(desc), ctypes.c_size_t(1)), "cuMemSetAccess")
        typestr = {torch.bfloat16: "<f2", torch.uint8: "|u1"}[dtype]  # bf16 viewed via f2 bits
        self.__cuda_array_interface__ = {"shape": (self.size // esize,), "typestr": typestr,
                                         "data": (self.base.value, False), "version": 3}
        flat = torch.as_tensor(self, device="cuda")
        if dtype == torch.bfloat16:
            flat = flat.view(torch.bfloat16)
        self.t = flat[:n].view(shape)

    def location_of(self, offset):
        h = ctypes.c_uint64()
        ck(cu.cuMemRetainAllocationHandle(ctypes.byref(h), ctypes.c_void_p(self.base.value + offset)),
           "cuMemRetainAllocationHandle")
        p = Prop()
        ck(cu.cuMemGetAllocationPropertiesFromHandle(ctypes.byref(p), h), "props")
        cu.cuMemRelease(h)
        return p.location.type, p.location.id

    def release(self):
        torch.cuda.synchronize()
        del self.t
        ck(cu.cuMemUnmap(ctypes.c_uint64(self.base.value), ctypes.c_size_t(self.size)), "cuMemUnmap")
        for h in self.handles:
            ck(cu.cuMemRelease(h), "cuMemRelease")
        ck(cu.cuMemAddressFree(ctypes.c_uint64(self.base.value), ctypes.c_size_t(self.size)),
           "cuMemAddressFree")


def read_bw(t):
    x = t.view(-1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        x.sum(dtype=torch.float32) if x.dtype.is_floating_point else x.view(torch.int8).sum()
    torch.cuda.synchronize()
    return 5 * x.numel() * x.element_size() / (time.perf_counter() - t0) / 1e9


def main():
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    for name, p in [("DEVICE 0", prop(DEVICE, 0)), (f"HOST_NUMA {CPU_NODE}", prop(HOST_NUMA, CPU_NODE))]:
        print(f"granularity {name}: min {granularity(p, 0)} recommended {granularity(p, 1)}")
    gran = max(granularity(prop(DEVICE, 0), 0), granularity(prop(HOST_NUMA, CPU_NODE), 0))
    on_gpu = [True, False, False, True, True, False, True, False]
    for shape, dtype in [((8, 2048, 768), torch.bfloat16), ((8, 5760, 1440), torch.uint8)]:
        tag = f"{dtype} {shape}"
        free0 = torch.cuda.mem_get_info()[0]
        P = Placed(shape, dtype, on_gpu, gran)
        t = P.t
        gpu_bytes = sum(r.end - r.begin for r in P.runs if r.on_gpu)
        check(abs((free0 - torch.cuda.mem_get_info()[0]) - gpu_bytes) < (2 << 20),
              f"{tag}: cudaMemGetInfo dropped by the GPU runs ({gpu_bytes} B, {len(P.runs)} runs)")
        locs = [P.location_of(r.begin) for r in P.runs]
        want = [(DEVICE, 0) if r.on_gpu else (HOST_NUMA, CPU_NODE) for r in P.runs]
        check(locs == want, f"{tag}: allocation location per run {locs}")
        src = (torch.randn(shape, dtype=dtype) if dtype.is_floating_point
               else torch.randint(0, 255, shape, dtype=dtype))
        t.zero_()
        t.copy_(src)
        torch.cuda.synchronize()
        check(torch.equal(t.cpu(), src), f"{tag}: H2D copy_ in, D2H out exact")
        g = src.cuda()
        t.zero_()
        t.copy_(g)
        back = torch.empty_like(g)
        back.copy_(t)
        torch.cuda.synchronize()
        check(torch.equal(back, g), f"{tag}: D2D in and out exact")
        if dtype.is_floating_point:
            x = torch.randn(16, shape[2], dtype=dtype, device="cuda")
            check(all(torch.equal(x @ t[e].T, x @ g[e].T) for e in range(shape[0])),
                  f"{tag}: matmul on every expert equals HBM copy")
        check(triton_reads(t), f"{tag}: Triton reads it exactly")
        e_gpu, e_cpu = on_gpu.index(True), on_gpu.index(False)
        print(f"   read GB/s expert {e_gpu} (GPU run) {read_bw(t[e_gpu]):.0f}, "
              f"expert {e_cpu} (CPU run) {read_bw(t[e_cpu]):.0f}")
        check([P.location_of(r.begin) for r in P.runs] == want, f"{tag}: locations unchanged")
        del t, g, back
        P.release()
        torch.cuda.synchronize()
        check(abs(torch.cuda.mem_get_info()[0] - free0) < (2 << 20), f"{tag}: GPU memory returned")
    print("RESULT:", "ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")


if __name__ == "__main__":
    main()
