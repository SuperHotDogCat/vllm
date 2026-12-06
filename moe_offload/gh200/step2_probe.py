#!/usr/bin/env python3
"""RT2 probe: can the numa-placed expert tensor be built in pure Python (no csrc op)?

mmap -> madvise(NOHUGEPAGE) -> mbind per run -> MADV_POPULATE_WRITE (ctypes syscalls),
then wrap the pointer as a CUDA tensor through a DLPack capsule. Checks: wrap accepted,
GPU read/write correct, CPU->placed copy_, page nodes via move_pages, cudaMemGetInfo delta,
read bandwidth per node, munmap on tensor death.
"""

import ctypes
import gc
import itertools
import math
import os
import platform
import sys
import time

import torch

PAGE = os.sysconf("SC_PAGESIZE")
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.syscall.restype = ctypes.c_long

SYS = {"aarch64": {"mbind": 235, "move_pages": 239},
       "x86_64": {"mbind": 237, "move_pages": 279}}[platform.machine()]
PROT_RW, MAP_PRIVATE_ANON = 0x3, 0x22
MADV_NOHUGEPAGE, MADV_POPULATE_WRITE = 15, 23
MPOL_BIND, MPOL_MF_STRICT, MPOL_MF_MOVE = 2, 1, 2


def check(ok, what):
    if not ok:
        e = ctypes.get_errno()
        raise OSError(e, f"{what}: {os.strerror(e)}")


def mmap_bound(nbytes, runs):
    """runs: [(begin, end, node)] page-aligned, contiguous, covering [0, nbytes)."""
    p = libc.mmap(None, nbytes, PROT_RW, MAP_PRIVATE_ANON, -1, 0)
    check(p not in (None, ctypes.c_void_p(-1).value), f"mmap({nbytes})")
    check(libc.madvise(p, nbytes, MADV_NOHUGEPAGE) == 0, "madvise(NOHUGEPAGE)")
    for b, e, node in runs:
        assert b % PAGE == 0 and e % PAGE == 0 and e > b
        mask = ctypes.c_ulong(1 << node)
        r = libc.syscall(SYS["mbind"], ctypes.c_void_p(p + b), ctypes.c_size_t(e - b),
                         MPOL_BIND, ctypes.byref(mask), ctypes.c_ulong(65),
                         MPOL_MF_STRICT | MPOL_MF_MOVE)
        check(r == 0, f"mbind(off={b}, len={e - b}, node={node})")
    check(libc.madvise(p, nbytes, MADV_POPULATE_WRITE) == 0, "madvise(POPULATE_WRITE)")
    return p


def page_nodes(p, nbytes):
    n = nbytes // PAGE
    pages = (ctypes.c_void_p * n)(*[p + i * PAGE for i in range(n)])
    status = (ctypes.c_int * n)()
    r = libc.syscall(SYS["move_pages"], 0, ctypes.c_ulong(n), pages, None, status, 0)
    check(r == 0, "move_pages(query)")
    return list(status)


# ---- DLPack wrap -------------------------------------------------------------
class DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", DLDevice), ("ndim", ctypes.c_int32),
                ("dtype", DLDataType), ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]


class DLManagedTensor(ctypes.Structure):
    pass


DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensor))
DLManagedTensor._fields_ = [("dl_tensor", DLTensor), ("manager_ctx", ctypes.c_void_p),
                            ("deleter", DELETER)]
_live = {}  # id -> (managed, shape, strides, ptr, nbytes)
_ids = itertools.count(1)
UNMAPPED = []


@DELETER
def _deleter(mt):
    key = mt.contents.manager_ctx
    _, _, _, p, n = _live.pop(key)
    check(libc.munmap(p, n) == 0, "munmap")
    UNMAPPED.append(n)


_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


def wrap_cuda(p, nbytes, shape, dtype_code, bits, dev):
    nd = len(shape)
    sh = (ctypes.c_int64 * nd)(*shape)
    st = (ctypes.c_int64 * nd)(*[math.prod(shape[i + 1:]) for i in range(nd)])
    mt = DLManagedTensor()
    mt.dl_tensor = DLTensor(p, DLDevice(2, dev), nd, DLDataType(dtype_code, bits, 1), sh, st, 0)
    key = next(_ids)
    mt.manager_ctx = key
    mt.deleter = _deleter
    _live[key] = (mt, sh, st, p, nbytes)
    cap = _PyCapsule_New(ctypes.addressof(mt), b"dltensor", None)
    return torch.utils.dlpack.from_dlpack(cap)


def main():
    print("python", sys.version.split()[0], "torch", torch.__version__, "page", PAGE)
    try:
        import vllm
        print("vllm imported from", os.path.dirname(vllm.__file__))
        try:
            import vllm._C  # noqa: F401
            print("vllm._C: importable")
        except Exception as e:
            print("vllm._C: NOT importable:", e)
    except Exception as e:
        print("vllm import failed:", e)

    dev = torch.cuda.current_device()
    gpu_node, cpu_node = int(os.environ.get("GPU_NODE", 1)), int(os.environ.get("CPU_NODE", 0))

    # Mixed tensor: E=8 experts, slab 3 MiB (bf16 2048x768), experts 0,3,4 on GPU.
    E, R, C = 8, 2048, 768
    slab = R * C * 2
    gpu = {0, 3, 4}
    runs, off = [], 0
    for e in range(E):
        node = gpu_node if e in gpu else cpu_node
        if runs and runs[-1][2] == node:
            runs[-1] = (runs[-1][0], off + slab, node)
        else:
            runs.append((off, off + slab, node))
        off += slab
    nbytes = E * slab
    free0 = torch.cuda.mem_get_info()[0]
    p = mmap_bound(nbytes, runs)
    free1 = torch.cuda.mem_get_info()[0]
    try:
        t = wrap_cuda(p, nbytes, (E, R, C), 4, 16, dev)  # kDLBfloat=4
        print("WRAP: ok", t.device, t.dtype, tuple(t.shape), "is_cuda", t.is_cuda)
    except Exception as e:
        print("WRAP: FAILED", type(e).__name__, e)
        return
    src = torch.randn(E, R, C, dtype=torch.bfloat16)
    t.copy_(src)  # weight-loader path: CPU -> placed
    torch.cuda.synchronize()
    print("CPU->placed copy_ exact:", torch.equal(t.cpu(), src))
    ref = src.cuda()
    print("GPU read exact (sum per expert):",
          torch.equal(t.float().sum((1, 2)), ref.float().sum((1, 2))))
    t.mul_(2)
    torch.cuda.synchronize()
    print("GPU write exact:", torch.equal(t.cpu(), src * 2))
    x = torch.randn(4, C, dtype=torch.bfloat16, device="cuda")
    print("matmul vs HBM copy exact:", torch.equal(x @ t[3].T, x @ (ref[3] * 2).T))
    nodes = page_nodes(p, nbytes)
    bad = 0
    for e in range(E):
        want = gpu_node if e in gpu else cpu_node
        got = nodes[e * slab // PAGE:(e + 1) * slab // PAGE]
        bad += sum(g != want for g in got)
    print(f"page residency: {len(nodes)} pages, misplaced={bad}, sample={nodes[::len(nodes)//8]}")
    print(f"cudaMemGetInfo free delta after binding {len(gpu) * slab} B to node {gpu_node}:",
          free0 - free1)
    del t, ref
    gc.collect()
    print("deleter ran (munmap):", UNMAPPED == [nbytes], "live:", len(_live))

    # Bandwidth sanity: 2 GiB on each node, GPU reads.
    for node in (gpu_node, cpu_node):
        n = 2 << 30
        q = mmap_bound(n, [(0, n, node)])
        big = wrap_cuda(q, n, (n // 2,), 4, 16, dev)
        big.sum(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            big.sum()
        torch.cuda.synchronize()
        print(f"GPU read bandwidth node {node}: {5 * n / (time.perf_counter() - t0) / 1e9:.0f} GB/s")
        del big
        gc.collect()
    print("leak check: live mappings", len(_live), "unmapped calls", len(UNMAPPED))


if __name__ == "__main__":
    main()
