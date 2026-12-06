#!/usr/bin/env python3
"""Round-1 GH200 probe: can a mixed HBM/LPDDR range be built and read by a GPU
kernel from Python alone (ctypes + DLPack, no C++ build)?

Read-only with respect to the system: allocates a few hundred MiB in this
process, tests, frees. Every test is independent; failures are reported and
the probe continues. Needs only the standard library and torch.

Tests:
  A. numa backend: mmap + MADV_NOHUGEPAGE + mbind(alternating GPU/CPU node
     runs) + CPU first touch, move_pages residency check, torch CUDA tensor
     over the same pointer (DLPack), GPU checksum vs CPU checksum,
     cudaMemGetInfo delta (does KV-cache sizing see the HBM-node pages?),
     GPU read bandwidth per node, and residency again after GPU access.
  B. egm backend: cuMemAddressReserve + cuMemCreate(DEVICE / HOST_NUMA) +
     cuMemMap + cuMemSetAccess, GPU checksum, cudaMemGetInfo delta.
"""

import ctypes
import os
import platform
import sys
import time
import traceback

import torch

MiB = 1 << 20
PAGE = os.sysconf("SC_PAGESIZE")
ARCH = platform.machine()
SYS_MBIND = {"aarch64": 235, "x86_64": 237}[ARCH]
SYS_MOVE_PAGES = {"aarch64": 239, "x86_64": 279}[ARCH]
MPOL_BIND, MPOL_MF_STRICT, MPOL_MF_MOVE = 2, 1, 2
MADV_NOHUGEPAGE = 15
PROT_RW, MAP_PRIVATE_ANON = 0x1 | 0x2, 0x02 | 0x20

libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                      ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.syscall.restype = ctypes.c_long


def errno_str():
    e = ctypes.get_errno()
    return f"errno={e} ({os.strerror(e)})"


# ---------------------------------------------------------------- DLPack wrap
class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8),
                ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice),
                ("ndim", ctypes.c_int), ("dtype", _DLDataType),
                ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)),
                ("byte_offset", ctypes.c_uint64)]


class _DLManaged(ctypes.Structure):
    pass


_DLManaged._fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p),
                       ("deleter", ctypes.c_void_p)]
_PyCapsule_New = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p,
                                   ctypes.c_char_p, ctypes.c_void_p)(
    ("PyCapsule_New", ctypes.pythonapi))
_keep = []


def cuda_u8_view(ptr, nbytes, dev):
    m = _DLManaged()
    shape = (ctypes.c_int64 * 1)(nbytes)
    _keep.extend([m, shape])
    m.dl_tensor.data = ptr
    m.dl_tensor.device = _DLDevice(2, dev)  # kDLCUDA
    m.dl_tensor.ndim = 1
    m.dl_tensor.dtype = _DLDataType(1, 8, 1)  # uint8
    m.dl_tensor.shape = shape
    return torch.from_dlpack(_PyCapsule_New(ctypes.addressof(m), b"dltensor", None))


def cpu_u8_view(ptr, nbytes):
    return torch.frombuffer((ctypes.c_uint8 * nbytes).from_address(ptr), dtype=torch.uint8)


# ---------------------------------------------------------------- helpers
def node_of_pages(ptr, nbytes):
    n = nbytes // PAGE
    pages = (ctypes.c_void_p * n)(*[ptr + i * PAGE for i in range(n)])
    status = (ctypes.c_int * n)()
    r = libc.syscall(ctypes.c_long(SYS_MOVE_PAGES), ctypes.c_long(0), ctypes.c_ulong(n),
                     pages, None, status, ctypes.c_int(0))
    if r != 0:
        raise OSError(f"move_pages(n={n}) -> {r}, {errno_str()}")
    return list(status)


def summarize_nodes(st):
    out = {}
    for s in st:
        out[s] = out.get(s, 0) + 1
    return out


def gpu_read_gbps(t, reps=5):
    t.sum(dtype=torch.int64)  # warm
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        t.view(torch.int64).sum()
    torch.cuda.synchronize()
    return reps * t.numel() / (time.perf_counter() - t0) / 1e9


def nodes_with_memory():
    res = {}
    base = "/sys/devices/system/node"
    for d in sorted(os.listdir(base)):
        if not d.startswith("node"):
            continue
        cpus = open(f"{base}/{d}/cpulist").read().strip()
        mem_kb = 0
        for line in open(f"{base}/{d}/meminfo"):
            if "MemTotal" in line:
                mem_kb = int(line.split()[3])
        res[int(d[4:])] = (cpus, mem_kb)
    return res


# ---------------------------------------------------------------- tests
def test_numa(dev, cpu_node, gpu_node):
    print(f"\n==== A. numa backend: cpu_node={cpu_node} gpu_node={gpu_node} page={PAGE}")
    run = 64 * MiB
    layout = [gpu_node, cpu_node, gpu_node, cpu_node]  # alternating runs
    total = run * len(layout)
    free0, _ = torch.cuda.mem_get_info(dev)
    p = libc.mmap(None, total, PROT_RW, MAP_PRIVATE_ANON, -1, 0)
    if p in (None, ctypes.c_void_p(-1).value):
        print("mmap FAILED", errno_str())
        return
    try:
        if libc.madvise(ctypes.c_void_p(p), total, MADV_NOHUGEPAGE) != 0:
            print("madvise(NOHUGEPAGE) failed", errno_str())
        for i, node in enumerate(layout):
            mask = ctypes.c_ulong(1 << node)
            r = libc.syscall(ctypes.c_long(SYS_MBIND), ctypes.c_void_p(p + i * run),
                             ctypes.c_ulong(run), ctypes.c_long(MPOL_BIND),
                             ctypes.byref(mask), ctypes.c_ulong(65),
                             ctypes.c_ulong(MPOL_MF_STRICT | MPOL_MF_MOVE))
            print(f"mbind run {i} node {node}: rc={r}" + ("" if r == 0 else " " + errno_str()))
        cpu = cpu_u8_view(p, total)
        g = torch.Generator().manual_seed(0)
        cpu.copy_(torch.randint(0, 256, (total,), dtype=torch.uint8, generator=g))  # first touch from CPU
        for i, node in enumerate(layout):
            st = node_of_pages(p + i * run, run)
            print(f"residency run {i} (want node {node}): {summarize_nodes(st)}")
        free1, _ = torch.cuda.mem_get_info(dev)
        print(f"cudaMemGetInfo free delta after populating {layout.count(gpu_node) * run // MiB} MiB "
              f"on GPU node: {(free0 - free1) / MiB:.1f} MiB")
        gt = cuda_u8_view(p, total, dev)
        ok = int(gt.sum(dtype=torch.int64)) == int(cpu.sum(dtype=torch.int64))
        print(f"GPU checksum == CPU checksum: {ok}  (tensor device={gt.device})")
        for i, node in enumerate(layout[:2]):
            bw = gpu_read_gbps(gt[i * run:(i + 1) * run])
            print(f"GPU read bandwidth from node {node}: {bw:.0f} GB/s (64 MiB, rough)")
        gt.add_(0)  # GPU write
        torch.cuda.synchronize()
        for i, node in enumerate(layout):
            st = node_of_pages(p + i * run, run)
            print(f"residency after GPU access run {i} (want node {node}): {summarize_nodes(st)}")
        del gt, cpu
    finally:
        libc.munmap(ctypes.c_void_p(p), total)


def test_egm(dev):
    print("\n==== B. egm backend (cuMemCreate HOST_NUMA)")
    cu = ctypes.CDLL("libcuda.so.1")

    class Loc(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]

    class Flags(ctypes.Structure):
        _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                    ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]

    class Prop(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int),
                    ("location", Loc), ("win32HandleMetaData", ctypes.c_void_p),
                    ("allocFlags", Flags)]

    class Access(ctypes.Structure):
        _fields_ = [("location", Loc), ("flags", ctypes.c_int)]

    def chk(name, r):
        if r != 0:
            s = ctypes.c_char_p()
            cu.cuGetErrorString(r, ctypes.byref(s))
            raise RuntimeError(f"{name} -> {r} {s.value}")

    cudev = ctypes.c_int()
    chk("cuDeviceGet", cu.cuDeviceGet(ctypes.byref(cudev), dev))
    numa_id = ctypes.c_int(-99)
    r = cu.cuDeviceGetAttribute(ctypes.byref(numa_id), 134, cudev)  # HOST_NUMA_ID
    print(f"CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID(134) rc={r} value={numa_id.value}")
    props = {}
    for name, ltype, lid in (("gpu", 1, dev), ("cpu", 3, numa_id.value)):
        pr = Prop()
        pr.type, pr.location.type, pr.location.id = 1, ltype, lid
        props[name] = pr
    gran = 0
    for name, pr in props.items():
        g = ctypes.c_size_t()
        chk(f"cuMemGetAllocationGranularity({name})",
            cu.cuMemGetAllocationGranularity(ctypes.byref(g), ctypes.byref(pr), 0))
        print(f"min granularity {name}: {g.value}")
        gran = max(gran, g.value)
    run = 64 * MiB
    layout = ["gpu", "cpu", "gpu", "cpu"]
    total = run * len(layout)
    base = ctypes.c_ulonglong()
    free0, _ = torch.cuda.mem_get_info(dev)
    chk("cuMemAddressReserve", cu.cuMemAddressReserve(ctypes.byref(base), ctypes.c_size_t(total),
                                                      ctypes.c_size_t(gran), ctypes.c_ulonglong(0),
                                                      ctypes.c_ulonglong(0)))
    mapped = []
    try:
        for i, name in enumerate(layout):
            h = ctypes.c_ulonglong()
            chk(f"cuMemCreate({name})", cu.cuMemCreate(ctypes.byref(h), ctypes.c_size_t(run),
                                                     ctypes.byref(props[name]), ctypes.c_ulonglong(0)))
            chk("cuMemMap", cu.cuMemMap(ctypes.c_ulonglong(base.value + i * run), ctypes.c_size_t(run),
                                        ctypes.c_size_t(0), h, ctypes.c_ulonglong(0)))
            mapped.append(i)
            chk("cuMemRelease", cu.cuMemRelease(h))
        acc = Access()
        acc.location.type, acc.location.id, acc.flags = 1, dev, 3
        chk("cuMemSetAccess", cu.cuMemSetAccess(ctypes.c_ulonglong(base.value), ctypes.c_size_t(total),
                                                ctypes.byref(acc), ctypes.c_size_t(1)))
        free1, _ = torch.cuda.mem_get_info(dev)
        print(f"cudaMemGetInfo free delta: {(free0 - free1) / MiB:.1f} MiB (expect ~{2 * run // MiB})")
        gt = cuda_u8_view(base.value, total, dev)
        src = torch.randint(0, 256, (total,), dtype=torch.uint8)
        gt.copy_(src)
        ok = int(gt.sum(dtype=torch.int64)) == int(src.sum(dtype=torch.int64))
        print(f"GPU checksum == CPU checksum: {ok}")
        for i, name in enumerate(layout[:2]):
            print(f"GPU read bandwidth {name}: {gpu_read_gbps(gt[i * run:(i + 1) * run]):.0f} GB/s")
        del gt
        torch.cuda.synchronize()
    finally:
        for i in mapped:
            cu.cuMemUnmap(ctypes.c_ulonglong(base.value + i * run), ctypes.c_size_t(run))
        cu.cuMemAddressFree(ctypes.c_ulonglong(base.value), ctypes.c_size_t(total))


def main():
    dev = int(os.environ.get("PROBE_DEVICE", "0"))
    torch.cuda.set_device(dev)
    torch.zeros(1, device="cuda")
    print(f"torch {torch.__version__} cuda {torch.version.cuda} arch {ARCH} page {PAGE}")
    nodes = nodes_with_memory()
    for n, (cpus, kb) in nodes.items():
        print(f"node {n}: cpus='{cpus}' MemTotal={kb / 2**20:.1f} GiB")
    cpu_nodes = [n for n, (c, kb) in nodes.items() if c and kb]
    gpu_nodes = [n for n, (c, kb) in nodes.items() if not c and kb > 32 * 2**20]
    print(f"CPU nodes with memory: {cpu_nodes}; CPU-less nodes > 32 GiB (HBM candidates): {gpu_nodes}")
    cpu_node = int(os.environ.get("PROBE_CPU_NODE", cpu_nodes[0] if cpu_nodes else 0))
    if gpu_nodes or "PROBE_GPU_NODE" in os.environ:
        gpu_node = int(os.environ.get("PROBE_GPU_NODE", gpu_nodes[0] if gpu_nodes else -1))
        try:
            test_numa(dev, cpu_node, gpu_node)
        except Exception:
            traceback.print_exc(file=sys.stdout)
    else:
        print("\n==== A. numa backend: SKIPPED (no CPU-less node with memory: driver in CDMM?)")
    try:
        test_egm(dev)
    except Exception:
        traceback.print_exc(file=sys.stdout)


if __name__ == "__main__":
    main()
