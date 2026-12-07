#!/usr/bin/env python3
"""Hybrid placement probe: one virtual range whose GPU ranges are CUDA VMM
device memory (2 MiB pages, like cudaMalloc) and whose CPU ranges are system
pages bound to the Grace node (read over C2C through ATS, ~360 GB/s), versus
today's backends. Question: does it remove the numa backend's overhead on
HBM-resident experts (15% at batch 64 in the BF16 benchmark) while keeping
numa's Grace bandwidth?

Constructions:
  hybrid-reserve  cuMemAddressReserve(all) -> cuMemMap device memory into GPU
                  ranges, mmap(MAP_FIXED) + mbind into CPU ranges
  hybrid-holes    mmap(all) + mbind CPU ranges; GPU ranges munmap'ed and
                  re-reserved at the same address with cuMemAddressReserve
Baselines: cudamalloc (torch), numa (current backend, registered), egm.

Workload: vLLM's Triton fused_experts, Qwen3-30B-A3B shapes (E=128, H=2048,
I=768, BF16, top-8), 4 layers, uniform random routing, batch 1 and 64 tokens;
GPU fraction 1.0 and 0.5 (first half of the experts on GPU). Output is
checked against the cudamalloc run.
usage: probe_hybrid.py [VARIANT FRACTION]   (no args: all, one process each)
"""
import ctypes
import json
import os
import subprocess
import sys

E, H, I, TOPK = 128, 2048, 768, 8
LAYERS = int(os.environ.get("PROBE_LAYERS", "4"))
GRAN = 2 << 20
VARIANTS = os.environ.get(
    "PROBE_VARIANTS", "cudamalloc numa egm hybrid-reserve hybrid-holes").split()
FRACTIONS = [float(f) for f in os.environ.get("PROBE_FRACTIONS", "1.0 0.5").split()]


# ------------------------------------------------------------------ ctypes
libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.syscall.restype = ctypes.c_long
PROT_RW, MAP_PRIVATE, MAP_ANON, MAP_FIXED, MAP_NORESERVE = 3, 0x02, 0x20, 0x10, 0x4000
MADV_HUGEPAGE, MADV_NOHUGEPAGE, MADV_POPULATE_WRITE, SYS_MBIND = 14, 15, 23, 235


def errno_str():
    e = ctypes.get_errno()
    return f"errno {e} ({os.strerror(e)})"


def mbind(addr, length, node):
    mask = ctypes.c_ulong(1 << node)
    rc = libc.syscall(ctypes.c_long(SYS_MBIND), ctypes.c_void_p(addr), ctypes.c_ulong(length),
                      ctypes.c_int(2), ctypes.byref(mask), ctypes.c_ulong(64 + 1),
                      ctypes.c_uint(3))
    if rc != 0:
        raise OSError(f"mbind({addr:#x}, {length}) -> {errno_str()}")


def system_pages(addr, length, node, huge=False):
    """Bind [addr, addr+length) (already mapped RW anon) to `node`, populate.
    huge: allow (m)THP folios instead of forcing base pages."""
    adv = MADV_HUGEPAGE if huge else MADV_NOHUGEPAGE
    if libc.madvise(ctypes.c_void_p(addr), length, adv) != 0:
        raise OSError(f"madvise {adv} -> {errno_str()}")
    mbind(addr, length, node)
    if libc.madvise(ctypes.c_void_p(addr), length, MADV_POPULATE_WRITE) != 0:
        raise OSError(f"madvise POPULATE_WRITE -> {errno_str()}")


cuda = ctypes.CDLL("libcuda.so.1")


class CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class CUmemAllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class CUmemAllocationProp(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int),
                ("location", CUmemLocation), ("win32HandleMetaData", ctypes.c_void_p),
                ("allocFlags", CUmemAllocFlags)]


class CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", CUmemLocation), ("flags", ctypes.c_int)]


def cu(name, *args):
    rc = getattr(cuda, name)(*args)
    if rc != 0:
        msg = ctypes.c_char_p()
        cuda.cuGetErrorString(rc, ctypes.byref(msg))
        raise RuntimeError(f"{name} -> {rc} ({msg.value.decode() if msg.value else '?'})")


def device_map(addr, length, dev):
    """Map `length` bytes of device memory at `addr` (already reserved)."""
    prop = CUmemAllocationProp()
    prop.type = 1  # PINNED
    prop.location = CUmemLocation(1, dev)  # DEVICE
    h = ctypes.c_ulonglong()
    cu("cuMemCreate", ctypes.byref(h), ctypes.c_size_t(length), ctypes.byref(prop),
       ctypes.c_ulonglong(0))
    cu("cuMemMap", ctypes.c_ulonglong(addr), ctypes.c_size_t(length), ctypes.c_size_t(0),
       h, ctypes.c_ulonglong(0))
    desc = CUmemAccessDesc(CUmemLocation(1, dev), 3)
    cu("cuMemSetAccess", ctypes.c_ulonglong(addr), ctypes.c_size_t(length),
       ctypes.byref(desc), ctypes.c_size_t(1))
    cu("cuMemRelease", h)  # the mapping keeps the memory


def reserve(length, addr=0):
    p = ctypes.c_ulonglong()
    cu("cuMemAddressReserve", ctypes.byref(p), ctypes.c_size_t(length), ctypes.c_size_t(GRAN),
       ctypes.c_ulonglong(addr), ctypes.c_ulonglong(0))
    return p.value


# DLPack view of raw memory (device = CUDA), kept alive for the process
class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int),
                ("dtype", _DLDataType), ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]


class _DLManaged(ctypes.Structure):
    _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p),
                ("deleter", ctypes.c_void_p)]


_PyCapsule_New = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p,
                                   ctypes.c_void_p)(("PyCapsule_New", ctypes.pythonapi))
_keep = []


def u8_view(torch, ptr, nbytes, dev):
    m = _DLManaged()
    shape = (ctypes.c_int64 * 1)(nbytes)
    _keep.extend([m, shape])
    m.dl_tensor.data, m.dl_tensor.device = ptr, _DLDevice(2, dev)
    m.dl_tensor.ndim, m.dl_tensor.dtype, m.dl_tensor.shape = 1, _DLDataType(1, 8, 1), shape
    return torch.from_dlpack(_PyCapsule_New(ctypes.addressof(m), b"dltensor", None))


# ------------------------------------------------------------------ run
def alloc(torch, variant, nbytes, gpu_bytes, dev, gpu_node, cpu_node, cudart):
    """uint8 CUDA tensor of nbytes; [0, gpu_bytes) on GPU, rest on Grace."""
    if variant == "cudamalloc":
        return torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    if variant == "numa-thp":
        # numa as today, but the kernel may back ranges with large folios
        # (mTHP / THP); bind before populate so folios come from the node
        raw = libc.mmap(None, nbytes + GRAN, PROT_RW, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0)
        base = (raw + GRAN - 1) // GRAN * GRAN
        for b, e, node in ((0, gpu_bytes, gpu_node), (gpu_bytes, nbytes, cpu_node)):
            if e > b:
                system_pages(base + b, e - b, node, huge=True)
        rc = cudart.cudaHostRegister(base, nbytes, 1)
        if int(rc) != 0:
            raise RuntimeError(f"cudaHostRegister -> {rc}")
        return u8_view(torch, base, nbytes, dev)
    if variant in ("numa", "egm"):
        from vllm.model_executor.offloader.expert_placement import PlacedRange
        from vllm.model_executor.offloader.placed_experts import alloc_placed_tensor

        r = [PlacedRange(0, gpu_bytes, True)] if gpu_bytes else []
        if gpu_bytes < nbytes:
            r.append(PlacedRange(gpu_bytes, nbytes, False))
        return alloc_placed_tensor(r, dev, 0 if variant == "numa" else 1, cpu_node, gpu_node)
    cpu = (gpu_bytes, nbytes) if gpu_bytes < nbytes else None
    if variant == "hybrid-reserve":
        base = reserve(nbytes)
        if gpu_bytes:
            device_map(base, gpu_bytes, dev)
        if cpu:
            p = libc.mmap(ctypes.c_void_p(base + cpu[0]), cpu[1] - cpu[0], PROT_RW,
                          MAP_PRIVATE | MAP_ANON | MAP_FIXED | MAP_NORESERVE, -1, 0)
            if p != base + cpu[0]:
                raise OSError(f"mmap(MAP_FIXED) inside the CUDA reservation -> {p}, {errno_str()}")
    else:  # hybrid-holes
        raw = libc.mmap(None, nbytes + GRAN, PROT_RW, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0)
        base = (raw + GRAN - 1) // GRAN * GRAN
        if gpu_bytes:
            if libc.munmap(ctypes.c_void_p(base), gpu_bytes) != 0:
                raise OSError(f"munmap hole -> {errno_str()}")
            got = reserve(gpu_bytes, addr=base)
            if got != base:
                raise RuntimeError(f"cuMemAddressReserve at {base:#x} returned {got:#x}")
            device_map(base, gpu_bytes, dev)
    if cpu:
        system_pages(base + cpu[0], cpu[1] - cpu[0], cpu_node)
        rc = cudart.cudaHostRegister(base + cpu[0], cpu[1] - cpu[0], 1)
        print(f"INFO {variant}: cudaHostRegister(CPU range) -> {rc}")
    return u8_view(torch, base, nbytes, dev)


def run(variant, frac):
    import torch

    import vllm._custom_ops  # noqa: F401
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import fused_experts
    from vllm.model_executor.offloader.placed_experts import _PageResidency

    dev = torch.accelerator.current_device_index()
    torch.zeros(1, device="cuda")  # context for the driver API
    gpu_node, cpu_node, *_ = torch.ops._C.placed_device_numa(dev)
    cudart = torch.cuda.cudart()
    g = torch.Generator(device="cuda").manual_seed(0)
    shapes = {"w1": (E, 2 * I, H), "w2": (E, H, I)}
    layers, ok_place = [], True
    for _ in range(LAYERS):
        ws = {}
        for name, shape in shapes.items():
            src = (torch.randn(shape, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
            nbytes = src.numel() * 2
            slab = nbytes // E
            gpu_bytes = int(E * frac) * slab
            buf = alloc(torch, variant, nbytes, gpu_bytes, dev, gpu_node, cpu_node, cudart)
            w = buf[:nbytes].view(torch.bfloat16).view(shape)
            w.copy_(src)
            del src
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # keep the HBM node free for placed pages
            ws[name] = (w, buf, gpu_bytes, nbytes)
        layers.append(ws)
    torch.cuda.synchronize()
    # residency of the system-page part (CPU ranges must be on the Grace node)
    if variant not in ("cudamalloc", "egm"):
        res = _PageResidency()
        bad = 0
        for ws in layers:
            for w, buf, gb, nb in ws.values():
                if variant.startswith("hybrid"):
                    gb_check = [(gb, nb, cpu_node)]
                else:
                    gb_check = [(0, gb, gpu_node), (gb, nb, cpu_node)]
                for b, e_, node in gb_check:
                    if e_ > b:
                        nodes = res.nodes(buf.data_ptr() + b, buf.data_ptr() + e_)
                        bad += int((nodes != node).sum())
        ok_place = bad == 0
        print(f"RESULT {variant} {frac} pages off their node: {bad}")
    out = {}
    gx = torch.Generator(device="cuda").manual_seed(1)
    with set_current_vllm_config(VllmConfig()):
        for M in (1, 64):
            x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16, generator=gx)
            ids = torch.stack([torch.randperm(E, device="cuda", generator=gx)[:TOPK]
                               for _ in range(M)]).to(torch.int32)
            wts = torch.softmax(torch.randn(M, TOPK, device="cuda", generator=gx), -1)

            def step():
                y = x
                for ws in layers:
                    y = fused_experts(y, ws["w1"][0], ws["w2"][0], wts, ids)
                return y

            y = step()
            for _ in range(3):
                step()
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            iters = 50
            s.record()
            for _ in range(iters):
                step()
            e.record()
            torch.cuda.synchronize()
            out[M] = {"us_per_layer": s.elapsed_time(e) * 1000 / iters / LAYERS,
                      "checksum": y.float().sum().item(), "y": y.float().cpu().tolist()[0][:8]}
            print(f"RESULT {variant} {frac} batch {M}: {out[M]['us_per_layer']:.1f} us/layer")
    with open(os.environ["PROBE_OUT"], "w") as f:
        json.dump({"variant": variant, "frac": frac, "placed_ok": ok_place, "out": out}, f)


def main():
    if len(sys.argv) > 2:
        return run(sys.argv[1], float(sys.argv[2]))
    import tempfile

    res = {}
    for frac in FRACTIONS:
        for v in VARIANTS:
            if v == "cudamalloc" and frac < 1.0:
                continue
            with tempfile.NamedTemporaryFile(suffix=".json") as t:
                p = subprocess.run([sys.executable, __file__, v, str(frac)], capture_output=True,
                                   text=True, env={**os.environ, "PROBE_OUT": t.name})
                lines = [ln for ln in (p.stdout + p.stderr).splitlines()
                         if ln.startswith(("RESULT", "INFO"))]
                print("\n".join(lines))
                if p.returncode != 0:
                    tail = [ln for ln in (p.stdout + p.stderr).splitlines()
                            if not ln.startswith("W12") and "Enum subclass" not in ln][-12:]
                    print(f"FAIL {v} {frac} exit {p.returncode}"
                          + (" (SIGKILL: likely the OOM killer)" if p.returncode == -9 else "")
                          + ":\n    " + "\n    ".join(ln[:250] for ln in tail))
                    continue
                res[(v, frac)] = json.load(open(t.name))
    ref = res.get(("cudamalloc", 1.0))
    print("\nSUMMARY (us per layer; x = vs cudamalloc; output = matches cudamalloc run)")
    for (v, frac), r in res.items():
        cells = []
        for M in ("1", "64"):
            o = r["out"][M]
            rel = f" x{o['us_per_layer'] / ref['out'][M]['us_per_layer']:.2f}" if ref else ""
            same = ref is not None and abs(o["checksum"] - ref["out"][M]["checksum"]) <= 1e-3 * (
                1 + abs(ref["out"][M]["checksum"]))
            cells.append(f"b{M} {o['us_per_layer']:7.1f}{rel} output {'same' if same else 'DIFF'}")
        print(f"{v:<15} {frac:<4} " + " | ".join(cells) + ("" if r["placed_ok"] else " PLACEMENT BAD"))


if __name__ == "__main__":
    main()
