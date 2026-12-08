#!/usr/bin/env python3
"""Round-1 mechanism probe for the `numa` backend on GH200 (standalone, not vLLM code).

Questions answered (each printed as PROBE <name>: PASS/FAIL/INFO ...):
  nodes        which NUMA node is this GPU's HBM, which is its nearest CPU node; ATS attributes
  alloc        mmap + MADV_NOHUGEPAGE + per-run mbind(MPOL_BIND) + populate works
  residency    every page sits on the node its run was bound to (move_pages, per page)
  dlpack       the range can be wrapped as a CUDA torch tensor via a kDLCUDA DLPack capsule
  triton_unreg a Triton kernel launch on unregistered mmap memory (expected to be rejected)
  triton       after cudaHostRegister, a Triton kernel reads the exact bytes, 10x, residency each
  load_copy    copy_ from a CPU tensor and from a GPU tensor into the placed tensor (vLLM's loader
               path) is exact and keeps every page on its node
  matmul       cuBLAS bf16 matmul on a GPU-run slice and a CPU-run slice equals the HBM reference
  bandwidth    kernel-read GB/s (Triton and torch.sum) per node, plus copy_ for contrast
  meminfo      cudaMemGetInfo free-memory drop vs. bytes bound to the GPU node
  release      alloc/free loop ending with queued kernels; counters return to zero; no crash

Usage: python3 probe_numa.py [--gib 2] [--run-mib 256]
"""
import argparse
import ctypes
import ctypes.util
import os
import platform
import time

import torch

PAGE = os.sysconf("SC_PAGESIZE")
MPOL_BIND, MPOL_MF_STRICT, MPOL_MF_MOVE = 2, 1, 2
MADV_NOHUGEPAGE, MADV_POPULATE_WRITE = 15, 23
PROT_RW, MAP_PRIVATE_ANON = 0x1 | 0x2, 0x02 | 0x20
SYS = {"aarch64": {"mbind": 235, "move_pages": 239},
       "x86_64": {"mbind": 237, "move_pages": 279}}[platform.machine()]

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.syscall.restype = ctypes.c_long

COUNTERS = {"mapped": 0, "released": 0}


def report(name, status, msg=""):
    print(f"PROBE {name}: {status} {msg}", flush=True)


def check(rc, what):
    if rc != 0:
        e = ctypes.get_errno()
        raise OSError(e, f"{what} failed: errno={e} ({os.strerror(e)})")


def mbind(addr, length, node):
    mask = (ctypes.c_ulong * 4)()
    mask[node // 64] |= 1 << (node % 64)
    rc = libc.syscall(SYS["mbind"], ctypes.c_void_p(addr), ctypes.c_size_t(length), MPOL_BIND,
                      mask, ctypes.c_ulong(256 + 1), MPOL_MF_STRICT | MPOL_MF_MOVE)
    check(rc, f"mbind(addr=0x{addr:x}, len={length}, node={node})")


def page_nodes(addr, length):
    n = (length + PAGE - 1) // PAGE
    pages = (ctypes.c_void_p * n)(*[addr + i * PAGE for i in range(n)])
    status = (ctypes.c_int * n)()
    rc = libc.syscall(SYS["move_pages"], 0, ctypes.c_ulong(n), pages, None, status, 0)
    check(rc, f"move_pages(addr=0x{addr:x}, n={n})")
    return list(status)


# ---------------- DLPack capsule (pure ctypes) ----------------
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
DLManagedTensor._fields_ = [("dl_tensor", DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", DELETER)]
_LIVE = {}
ctypes.pythonapi.PyCapsule_New.restype = ctypes.py_object
ctypes.pythonapi.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


class Mapping:
    """One mmap'd range with per-run NUMA binding. Released only via the DLPack deleter."""

    def __init__(self, runs, gpu_node, cpu_node):
        self.size = sum(r[1] for r in runs)
        self.addr = libc.mmap(None, self.size, PROT_RW, MAP_PRIVATE_ANON, -1, 0)
        if self.addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap failed")
        check(libc.madvise(self.addr, self.size, MADV_NOHUGEPAGE), "madvise(NOHUGEPAGE)")
        self.runs, off = [], 0
        for is_gpu, length in runs:
            node = gpu_node if is_gpu else cpu_node
            mbind(self.addr + off, length, node)
            self.runs.append((off, length, node))
            off += length
        if libc.madvise(self.addr, self.size, MADV_POPULATE_WRITE) != 0:
            report("alloc", "INFO", f"MADV_POPULATE_WRITE errno={ctypes.get_errno()}; touching from CPU")
            self.cpu_view().zero_()
        COUNTERS["mapped"] += self.size
        self.registered = False

    def cpu_view(self):
        buf = (ctypes.c_uint8 * self.size).from_address(self.addr)
        return torch.frombuffer(buf, dtype=torch.uint8)

    def misplaced(self):
        bad, samples = 0, []
        for off, length, node in self.runs:
            for i, s in enumerate(page_nodes(self.addr + off, length)):
                if s != node:
                    bad += 1
                    if len(samples) < 5:
                        samples.append((off + i * PAGE, node, s))
        return bad, samples

    def to_cuda_tensor(self, device):
        shape = (ctypes.c_int64 * 1)(self.size)
        mt = DLManagedTensor()
        mt.dl_tensor = DLTensor(self.addr, DLDevice(2, device), 1, DLDataType(1, 8, 1), shape, None, 0)
        me = self

        def _deleter(_p):
            me.release()
            _LIVE.pop(key, None)

        mt.deleter = DELETER(_deleter)
        key = ctypes.addressof(mt)
        _LIVE[key] = (mt, shape, mt.deleter)
        cap = ctypes.pythonapi.PyCapsule_New(key, b"dltensor", None)
        return torch.utils.dlpack.from_dlpack(cap)

    def register(self):
        err = torch.cuda.cudart().cudaHostRegister(self.addr, self.size, 0)
        if int(err) != 0:
            raise RuntimeError(f"cudaHostRegister(0x{self.addr:x}, {self.size}) -> {err}")
        self.registered = True

    def release(self):
        torch.cuda.synchronize()  # queued kernels still read the range through ATS
        if self.registered:
            err = torch.cuda.cudart().cudaHostUnregister(self.addr)
            if int(err) != 0:
                print(f"cudaHostUnregister(0x{self.addr:x}) -> {err}")
        check(libc.munmap(self.addr, self.size), f"munmap(0x{self.addr:x}, {self.size})")
        COUNTERS["released"] += self.size


# ---------------- Triton kernels ----------------
import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def _copy_kernel(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + offs, tl.load(src + offs, mask=offs < n), mask=offs < n)


@triton.jit
def _sum_kernel(src, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + pid, tl.sum(tl.load(src + offs, mask=offs < n, other=0), axis=0))


def triton_copy(x):
    out = torch.empty_like(x)
    _copy_kernel[(triton.cdiv(x.numel(), 8192),)](x, out, x.numel(), BLOCK=8192)
    return out


def triton_sum(x):
    out = torch.empty(triton.cdiv(x.numel(), 8192), dtype=x.dtype, device=x.device)
    _sum_kernel[(out.numel(),)](x, out, x.numel(), BLOCK=8192)
    return out


def bw(fn, nbytes, iters=10):
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return nbytes * iters / (s.elapsed_time(e) / 1e3) / 1e9


def find_nodes(dev):
    gpu_node = cpu_node = None
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(dev)
        gpu_node = pynvml.nvmlDeviceGetNumaNodeId(h)
        report("nodes", "INFO", f"NVML nvmlDeviceGetNumaNodeId={gpu_node}")
    except Exception as ex:  # noqa: BLE001 - probe reports and continues
        report("nodes", "INFO", f"NVML numa id unavailable: {ex!r}")
    cuda = ctypes.CDLL("libcuda.so.1")
    v = ctypes.c_int(-1)
    for name, attr in [("PAGEABLE_MEMORY_ACCESS", 88), ("PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES", 100),
                       ("HOST_NUMA_ID", 134)]:
        rc = cuda.cuDeviceGetAttribute(ctypes.byref(v), attr, dev)
        report("nodes", "INFO", f"CU_DEVICE_ATTRIBUTE_{name}({attr}) rc={rc} value={v.value}")
        if name == "HOST_NUMA_ID" and rc == 0:
            cpu_node = v.value
    sysnodes = {}
    for d in sorted(os.listdir("/sys/devices/system/node")):
        if d.startswith("node"):
            p = f"/sys/devices/system/node/{d}"
            cpus = open(f"{p}/cpulist").read().strip()
            mem = int(open(f"{p}/meminfo").read().split("MemTotal:")[1].split()[0])
            sysnodes[int(d[4:])] = (cpus, mem)
    report("nodes", "INFO", "sysfs " + ", ".join(f"node{n}: cpus='{c}' MemTotal={m // 2**20}GiB"
                                                 for n, (c, m) in sysnodes.items()))
    if gpu_node is None or gpu_node < 0:
        cand = [n for n, (c, m) in sysnodes.items() if not c and m > 0]
        gpu_node = cand[0] if len(cand) == 1 else None
        report("nodes", "INFO", f"sysfs CPU-less nodes with memory: {cand}")
    return gpu_node, cpu_node


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gib", type=float, default=2.0)
    ap.add_argument("--run-mib", type=int, default=256)
    args = ap.parse_args()
    dev = torch.cuda.current_device()
    torch.cuda.init()
    report("env", "INFO", f"page={PAGE} torch={torch.__version__} triton={triton.__version__} "
                          f"gpu={torch.cuda.get_device_name(dev)} count={torch.cuda.device_count()}")
    gpu_node, cpu_node = find_nodes(dev)
    report("nodes", "PASS" if gpu_node is not None and cpu_node is not None else "FAIL",
           f"gpu_node={gpu_node} cpu_node={cpu_node}")
    if gpu_node is None or cpu_node is None:
        return

    run = args.run_mib << 20
    nruns = max(2, int(args.gib * 1024) // args.run_mib)
    runs = [(i % 2 == 0, run) for i in range(nruns)]  # alternating GPU/CPU runs
    free0, _ = torch.cuda.mem_get_info()
    try:
        m = Mapping(runs, gpu_node, cpu_node)
    except OSError as ex:
        report("alloc", "FAIL", repr(ex))
        return
    report("alloc", "PASS", f"{m.size >> 20} MiB in {nruns} runs of {args.run_mib} MiB")
    free1, _ = torch.cuda.mem_get_info()
    gpu_bytes = sum(r[1] for r in m.runs if r[2] == gpu_node)
    report("meminfo", "INFO", f"cudaMemGetInfo free drop={(free0 - free1) >> 20} MiB, bound to GPU node={gpu_bytes >> 20} MiB")

    pattern = (torch.arange(m.size, dtype=torch.int64) % 251).to(torch.uint8)
    m.cpu_view().copy_(pattern)
    bad, samples = m.misplaced()
    report("residency", "PASS" if bad == 0 else "FAIL", f"after CPU write: misplaced={bad} samples={samples}")

    try:
        t = m.to_cuda_tensor(dev)
        report("dlpack", "PASS" if t.is_cuda else "FAIL", f"device={t.device} ptr=0x{t.data_ptr():x}")
    except Exception as ex:  # noqa: BLE001
        report("dlpack", "FAIL", repr(ex))
        return
    expected = pattern.to(f"cuda:{dev}")

    try:
        triton_copy(t[: 1 << 20])
        torch.cuda.synchronize()
        report("triton_unreg", "INFO", "Triton accepted unregistered mmap memory")
    except Exception as ex:  # noqa: BLE001
        report("triton_unreg", "INFO", f"rejected as expected: {str(ex)[:160]!r}")

    m.register()
    ok_all, bad_all = True, 0
    for it in range(10):
        ok = torch.equal(triton_copy(t), expected)
        torch.cuda.synchronize()
        bad, samples = m.misplaced()
        ok_all &= ok
        bad_all += bad
        if not ok or bad:
            print(f"  iter {it}: equal={ok} misplaced={bad} samples={samples}")
    report("triton", "PASS" if ok_all and bad_all == 0 else "FAIL", f"10 reads equal={ok_all} misplaced_total={bad_all}")

    # vLLM loader path: param.data[...].copy_(cpu or gpu tensor)
    newpat = (pattern.to(torch.int16) * 7 % 256).to(torch.uint8)
    t.copy_(newpat)                      # H2D into placed memory
    ok1 = torch.equal(t, newpat.to(t.device))
    t.copy_(expected)                    # D2D into placed memory
    ok2 = torch.equal(triton_copy(t), expected)
    torch.cuda.synchronize()
    bad, samples = m.misplaced()
    report("load_copy", "PASS" if ok1 and ok2 and bad == 0 else "FAIL",
           f"h2d_equal={ok1} d2d_equal={ok2} misplaced={bad} samples={samples}")

    n = 4096
    gpu_slice = t[0: n * n * 2].view(torch.bfloat16).view(n, n)
    cpu_slice = t[run: run + n * n * 2].view(torch.bfloat16).view(n, n)
    a = torch.randn(64, n, device=t.device, dtype=torch.bfloat16)
    okm = all(torch.equal(a @ s, a @ s.clone()) for s in (gpu_slice, cpu_slice))
    report("matmul", "PASS" if okm else "FAIL", "cuBLAS on GPU-run and CPU-run slices equals HBM copy")

    for label, idx in (("gpu_node", 0), ("cpu_node", 1)):
        sl = t[idx * run:(idx + 1) * run].view(torch.int32)
        g_tr = bw(lambda: triton_sum(sl), run)
        g_ts = bw(lambda: sl.sum(), run)
        g_cp = bw(lambda: sl.clone(), run)
        report("bandwidth", "INFO", f"{label}: triton_read={g_tr:.0f} GB/s torch_sum={g_ts:.0f} GB/s clone(copy)={g_cp:.0f} GB/s")
    hbm = torch.empty(run, dtype=torch.uint8, device=t.device).view(torch.int32)
    report("bandwidth", "INFO", f"cudaMalloc HBM: triton_read={bw(lambda: triton_sum(hbm), run):.0f} GB/s")
    bad, samples = m.misplaced()
    report("residency", "PASS" if bad == 0 else "FAIL", f"after all GPU work: misplaced={bad} samples={samples}")
    vmpin = [line.strip() for line in open("/proc/self/status") if line.startswith("VmPin")]
    report("residency", "INFO", f"{vmpin}")

    del t, gpu_slice, cpu_slice, sl
    report("release", "INFO", f"after first free: {COUNTERS}")
    try:
        for i in range(5):
            m2 = Mapping([(True, run), (False, run)], gpu_node, cpu_node)
            t2 = m2.to_cuda_tensor(dev)
            m2.register()
            for _ in range(20):
                triton_sum(t2.view(torch.int32))
                t2.fill_(i)          # queued kernels still running when the last ref dies
            del t2, m2
        torch.cuda.synchronize()
        live = COUNTERS["mapped"] - COUNTERS["released"]
        report("release", "PASS" if live == 0 else "FAIL", f"counters={COUNTERS} live={live}")
    except Exception as ex:  # noqa: BLE001
        report("release", "FAIL", repr(ex))
    time.sleep(1)
    free2, _ = torch.cuda.mem_get_info()
    report("meminfo", "INFO", f"free at end vs start: {(free2 - free0) >> 20} MiB (may lag)")


if __name__ == "__main__":
    main()
