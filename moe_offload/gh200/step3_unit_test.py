#!/usr/bin/env python3
"""RT3a: GH200 unit test of vllm/model_executor/offloader/numa_memory.py.

Loads the two new modules by path (no vLLM install or _C needed) and checks:
placement per expert (page residency, GPU memory accounting, read bandwidth),
H2D / D2D / D2H copies, GPU matmul, repeated Triton reads (which made UVM move
pages of mixed 2 MiB blocks, RT6e), `rebind` after an in-place repack,
`place_like` for a grown replacement, NUMA-node detection, and leaks.
"""

import gc
import importlib.util
import logging
import os
import sys
import time
import types

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OFF = os.path.join(REPO, "vllm", "model_executor", "offloader")


def _load():
    try:  # the real package, if this environment can import vLLM
        sys.path.insert(0, REPO)
        from vllm.model_executor.offloader import moe_placement, numa_memory

        return moe_placement, numa_memory, True
    except Exception as e:  # noqa: BLE001
        print("vllm package import failed, loading modules by path:", repr(e))
        for k in [k for k in sys.modules if k == "vllm" or k.startswith("vllm.")]:
            del sys.modules[k]
    for name in ["vllm", "vllm.model_executor", "vllm.model_executor.offloader"]:
        sys.modules[name] = types.ModuleType(name)
    log = types.ModuleType("vllm.logger")
    log.init_logger = logging.getLogger
    sys.modules["vllm.logger"] = log
    mods = []
    for name in ["moe_placement", "numa_memory"]:
        full = f"vllm.model_executor.offloader.{name}"
        spec = importlib.util.spec_from_file_location(full, os.path.join(OFF, f"{name}.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[full] = m
        spec.loader.exec_module(m)
        mods.append(m)
    return mods[0], mods[1], False


FAILS = []


def triton_reads(t):
    import triton
    import triton.language as tl

    @triton.jit
    def copy(src, dst, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst + offs, tl.load(src + offs, mask=offs < n), mask=offs < n)

    flat = t.view(-1)
    out = torch.empty_like(flat, memory_format=torch.contiguous_format)
    try:
        copy[(triton.cdiv(flat.numel(), 1024),)](flat, out, flat.numel(), BLOCK=1024)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print("   triton:", e)
        return False
    return torch.equal(out, flat)


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def read_gbps(src):
    """Kernel read bandwidth of `src` after warm-up (a copy_ of pageable memory
    goes through the copy engine at sysmem speed whatever node holds it)."""
    x = src.view(torch.float32)
    x.sum()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        x.sum()
    torch.cuda.synchronize()
    return 10 * src.numel() * src.element_size() / (time.perf_counter() - t0) / 1e9


def main():
    moe_placement, nm, have_vllm = _load()
    torch.zeros(1, device="cuda")
    nodes = nm.NumaNodes(gpu=int(os.environ.get("GPU_NODE", 1)),
                         cpu=int(os.environ.get("CPU_NODE", 0)))
    if have_vllm:
        try:
            det = nm.detect_numa_nodes(0)
            check(det == nodes, f"detect_numa_nodes(0) = {det}")
        except Exception as e:  # noqa: BLE001
            check(False, f"detect_numa_nodes raised {e!r}")
    gran = nm.GRANULARITY
    print("torch", torch.__version__, "page", nm.PAGE_SIZE, "placement granularity", gran)

    # Slabs: bf16 3 MiB and uint8 8,294,400 B (MXFP4-like): neither a granule multiple.
    on_gpu = [True, False, False, True, True, False, True, False]
    for shape, dtype in [((8, 2048, 768), torch.bfloat16), ((8, 5760, 1440), torch.uint8)]:
        tag = f"{dtype} {shape}"
        stride = torch.empty(shape, device="meta").stride()
        torch.cuda.empty_cache()
        free0 = torch.cuda.mem_get_info()[0]
        t = nm.alloc_placed(shape, stride, dtype, on_gpu, nodes, 0)
        check(t.is_cuda and t.shape == shape and nm.is_placed(t)
              and t.data_ptr() % gran == 0, f"{tag}: alloc, base aligned to {gran}")
        runs = moe_placement.page_aligned_runs(on_gpu, t.stride(0) * t.element_size(), gran)
        gpu_alloc = sum(r.end - r.begin for r in runs if r.on_gpu)
        drop = free0 - torch.cuda.mem_get_info()[0]
        # Informational: freed HBM-node pages reach cudaMemGetInfo with a delay.
        print(f"   {tag}: GPU free memory dropped {drop} B, GPU runs {gpu_alloc} B")
        check(not t.any(), f"{tag}: zero-filled")
        r = nm.residency(t)
        check(r.misplaced == 0, f"{tag}: residency {r.pages} pages, misplaced {r.misplaced} {r.samples}")
        if dtype.is_floating_point:
            src = torch.randn(shape, dtype=dtype)
        else:
            src = torch.randint(0, 255, shape, dtype=dtype)
        t.copy_(src)
        torch.cuda.synchronize()
        check(torch.equal(t.cpu(), src), f"{tag}: H2D copy_ (CPU -> placed) and D2H exact")
        g = src.cuda()
        t.zero_()
        t.copy_(g)
        torch.cuda.synchronize()
        check(torch.equal(t.cpu(), src), f"{tag}: D2D copy_ (GPU -> placed) exact")
        back = torch.empty_like(g)
        back.copy_(t)
        torch.cuda.synchronize()
        check(torch.equal(back, g), f"{tag}: D2D copy_ (placed -> GPU) exact")
        if dtype.is_floating_point:
            x = torch.randn(16, shape[2], dtype=dtype, device="cuda")
            check(all(torch.equal(x @ t[e].T, x @ g[e].T) for e in range(8)),
                  f"{tag}: GPU matmul on every expert equals HBM copy")
        nm.register(t)
        # RT6e: Triton reads made UVM move GPU pages of mixed 2 MiB blocks.
        ok = all(triton_reads(t) for _ in range(10))
        check(ok, f"{tag}: Triton reads registered placed memory exactly (10x)")
        r = nm.residency(t)
        check(r.misplaced == 0, f"{tag}: residency after all accesses, misplaced {r.misplaced} {r.samples}")
        del t, g, back
        gc.collect()

    # Bandwidth: 16 experts of 64 MiB, alternating; GPU experts must read like HBM.
    shape = (16, 64 << 20)
    t = nm.alloc_placed(shape, (64 << 20, 1), torch.uint8, [e % 2 == 0 for e in range(16)],
                        nodes, 0)
    gpu_bw = min(read_gbps(t[e]) for e in range(0, 16, 2))
    cpu_bw = max(read_gbps(t[e]) for e in range(1, 16, 2))
    hbm_bw = read_gbps(torch.zeros(64 << 20, dtype=torch.uint8, device="cuda"))
    print(f"   read GB/s: GPU experts min {gpu_bw:.0f}, CPU experts max {cpu_bw:.0f}, "
          f"plain HBM {hbm_bw:.0f}")
    check(gpu_bw > 0.7 * hbm_bw and cpu_bw < 0.5 * hbm_bw,
          "bandwidth: GPU experts read at HBM speed, CPU experts well below")
    del t

    # In-place repack to a smaller expert slab: rebind must move the pages.
    shape = (8, 2048, 768)
    t = nm.alloc_placed(shape, torch.empty(shape, device="meta").stride(),
                        torch.bfloat16, on_gpu, nodes, 0)
    check(nm.rebind(t) == 0, "rebind is a no-op for an unchanged layout")
    repacked = t.view(-1)[: 8 * 1500 * 768].view(8, 1500, 768)
    moved = nm.rebind(repacked)
    r = nm.residency(repacked)
    check(moved > 0 and r.misplaced == 0,
          f"rebind after smaller in-place repack: {moved} runs, misplaced {r.misplaced}")
    # Grown replacement (e.g. padding): place_like must return a placed copy.
    grown = torch.randn(8, 2048, 1024, dtype=torch.bfloat16, device="cuda")
    placed = nm.place_like(repacked, grown)
    torch.cuda.synchronize()
    r = nm.residency(placed)
    check(nm.is_placed(placed) and torch.equal(placed, grown) and r.misplaced == 0,
          f"place_like grown tensor: placed, exact, misplaced {r.misplaced}")
    check(nm.place_like(grown, repacked) is repacked, "place_like is a no-op for unplaced old")
    try:
        nm.place_like(repacked, torch.empty(2048, 8, 768, device="cuda").transpose(0, 1))
        check(False, "place_like rejects a non-expert-major replacement")
    except ValueError:
        check(True, "place_like rejects a non-expert-major replacement")
    del t, repacked, placed, grown
    gc.collect()
    check(nm.live_bytes() == 0, f"live bytes after frees: {nm.live_bytes()}")

    # Leak loop.
    torch.cuda.empty_cache()
    free1 = torch.cuda.mem_get_info()[0]
    for _ in range(20):
        t = nm.alloc_placed((8, 2048, 768), torch.empty(8, 2048, 768, device="meta").stride(),
                            torch.bfloat16, on_gpu, nodes, 0)
        t.fill_(1)
        nm.register(t)
        del t
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free2 = torch.cuda.mem_get_info()[0]
    check(nm.live_bytes() == 0, f"leak loop: live bytes {nm.live_bytes()}")
    check(abs(free2 - free1) < gran, f"leak loop: GPU free memory delta {free1 - free2} B")
    print("RESULT:", "ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
