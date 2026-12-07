#!/usr/bin/env python3
"""GH200 test of the placed-memory helper (torch.ops._C.placed_*) on its own:
build a mixed HBM/CPU expert tensor from a fake placement, write it, read it
in GPU kernels, check page residency, and check that every byte mapped is
released (repeated allocate/free in one process).

Prints PASS/FAIL lines and exits non-zero on any failure.
"""

import os
import subprocess
import sys

import torch

import vllm._custom_ops  # noqa: F401  (loads torch.ops._C)
from vllm.model_executor.offloader.expert_placement import (
    PlacedRange, align_runs, expert_runs, gpu_bytes)
from torch.multiprocessing.reductions import StorageWeakRef
from vllm.model_executor.offloader.placed_experts import (
    _PageResidency, alloc_placed_tensor, placed_memory_stats)

failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        failures.append(name)


def numastat_self():
    try:
        out = subprocess.run(["numastat", "-p", str(os.getpid())], capture_output=True, text=True).stdout
        return [ln for ln in out.splitlines() if ln.startswith("Total") or ln.startswith("Node")][:2]
    except FileNotFoundError:
        return ["numastat not found"]


def proc_node_mib(node):
    """MiB this process holds on NUMA `node` (numastat -p Total row), or None."""
    for line in numastat_self():
        if line.startswith("Total"):
            fields = line.split()
            return float(fields[1 + node]) if len(fields) > 1 + node else None
    return None


def main():
    dev = torch.accelerator.current_device_index()
    gpu_node, cpu_node, pageable, ats = torch.ops._C.placed_device_numa(dev)
    print(f"placed_device_numa(dev={dev}): gpu_node={gpu_node} cpu_node={cpu_node} pageable={pageable} ats={ats}")
    check("device numa info", gpu_node >= 0 and cpu_node >= 0 and pageable == 1 and ats == 1)
    backends = {"numa": 0, "egm": 1}
    res = _PageResidency()
    E = 64
    on_gpu = [(i * 7) % 5 < 2 for i in range(E)]  # arbitrary, non-contiguous
    shapes = {"bf16 (E, 2*768, 2048)": ((E, 1536, 2048), torch.bfloat16),
              "uint8 unaligned (E, 5760, 1440+7)": ((E, 577, 1447), torch.uint8)}
    for backend, bid in backends.items():
        gran = torch.ops._C.placed_granularity(bid, dev, cpu_node)
        for label, (shape, dtype) in shapes.items():
            for rounding in ("gpu-up", "gpu-down"):
                elem = torch.empty((), dtype=dtype).element_size()
                slab = elem * shape[1] * shape[2]
                runs = expert_runs(on_gpu, slab)
                ranges = align_runs(runs, gran, rounding)
                nbytes = E * slab
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                free0 = torch.cuda.mem_get_info(dev)[0]
                buf = alloc_placed_tensor(ranges, dev, bid, cpu_node, gpu_node)
                t = buf[:nbytes].view(dtype).view(shape)
                src = (torch.randint(0, 120, shape, dtype=torch.uint8)
                       if dtype == torch.uint8 else torch.randn(shape, dtype=dtype))
                t.copy_(src)  # H2D copy into the mixed range
                torch.cuda.synchronize()
                hbm = (free0 - torch.cuda.mem_get_info(dev)[0]) / 2**20  # before any temporaries
                # exact checks: bytes read back by a copy, per-expert byte sums by
                # a GPU kernel, float64 GEMM (no TF32) on a CPU and a GPU expert
                bytes_ok = torch.equal(t.cpu().view(torch.uint8), src.view(torch.uint8))
                gpu_sum = buf[:nbytes].view(E, slab).to(torch.int64).sum(dim=1).cpu()
                sum_ok = torch.equal(gpu_sum, src.view(torch.uint8).reshape(E, slab).to(torch.int64).sum(dim=1))
                x = torch.randn(4, shape[2], dtype=torch.float64)
                e_cpu, e_gpu = on_gpu.index(False), on_gpu.index(True)
                mm_err = max(((t[e].double() @ x.cuda().T).cpu() - src[e].double() @ x.T).abs().max().item()
                             for e in (e_cpu, e_gpu))
                mm_ok = mm_err < 1e-6
                eff, req = gpu_bytes(ranges, nbytes), sum(on_gpu) * slab
                detail = (f"bytes={bytes_ok} sums={sum_ok} gemm_err={mm_err:.2e} "
                          f"slab={slab} gran={gran} ranges={len(ranges)} GPU eff-req={eff - req:+d}B "
                          f"cudaMemGetInfo delta={hbm:.1f}MiB (effective GPU {eff / 2**20:.1f}MiB)")
                check(f"{backend} {label} {rounding} data", bytes_ok and sum_ok and mm_ok, detail)
                if backend == "numa":
                    bad = 0
                    for r in ranges:
                        nodes = res.nodes(buf.data_ptr() + r.begin, buf.data_ptr() + r.end)
                        bad += int((nodes != (gpu_node if r.on_gpu else cpu_node)).sum())
                    check(f"numa {label} {rounding} residency", bad == 0, f"misplaced pages={bad}")
                del t, buf, src
    torch.cuda.synchronize()
    stats = placed_memory_stats()
    check("all bytes released after tests", stats["numa_live"] == 0 and stats["egm_live"] == 0, str(stats))
    # a view alone keeps the mapping alive; the storage weakref (used by the
    # placer to tell live placements) follows the mapping, not the tensor object
    for bid in (0, 1):
        gran = torch.ops._C.placed_granularity(bid, dev, cpu_node)
        ranges = align_runs(expert_runs(on_gpu, 1 << 20), gran, "gpu-up")
        b = alloc_placed_tensor(ranges, dev, bid, cpu_node, gpu_node)
        ref = StorageWeakRef(b.untyped_storage())
        view = b[: 1 << 20].view(torch.bfloat16)
        del b
        live_with_view = not ref.expired() and placed_memory_stats()["numa_live" if bid == 0 else "egm_live"] > 0
        del view
        torch.cuda.synchronize()
        freed = ref.expired() and placed_memory_stats()["numa_live" if bid == 0 else "egm_live"] == 0
        check(f"backend {bid} lifetime follows views", live_with_view and freed,
              f"live_with_view={live_with_view} freed={freed}")
    # leak loop, per backend. Counters must return to zero. EGM physical
    # allocations go back to the driver, so cudaMemGetInfo must not drift. For
    # numa, freed HBM-node pages may sit in kernel per-CPU free lists for a
    # while (cudaMemGetInfo drift is reported only); the process must hold no
    # HBM-node pages afterwards (numastat -p).
    for name, bid in backends.items():
        torch.cuda.synchronize()
        free_before = torch.cuda.mem_get_info(dev)[0]
        node_before = proc_node_mib(gpu_node)
        gran = torch.ops._C.placed_granularity(bid, dev, cpu_node)
        ranges = align_runs(expert_runs(on_gpu, 3 << 20), gran, "gpu-up")
        for _ in range(20):
            b = alloc_placed_tensor(ranges, dev, bid, cpu_node, gpu_node)
            b.view(-1)[::4096].fill_(1)
            del b
        torch.cuda.synchronize()
        stats = placed_memory_stats()
        drift = (free_before - torch.cuda.mem_get_info(dev)[0]) / 2**20
        node_after = proc_node_mib(gpu_node)
        check(f"{name} leak loop counters", stats[f"{name}_live"] == 0, str(stats))
        detail = (f"cudaMemGetInfo drift={drift:.1f} MiB, process pages on GPU node "
                  f"{node_before} -> {node_after} MiB")
        if name == "egm":
            check("egm leak loop HBM drift", abs(drift) < 64, detail)
        else:
            check("numa leak loop GPU-node pages", node_after is None or node_after < 64, detail)
    torch.cuda.empty_cache()
    torch._C._cuda_clearCublasWorkspaces()
    # errors are loud: unaligned range must be rejected before any syscall
    try:
        alloc_placed_tensor([PlacedRange(0, 12345, True), PlacedRange(12345, 1 << 20, False)],
                            dev, 0, cpu_node, gpu_node)
        check("unaligned range rejected", False)
    except RuntimeError as e:
        check("unaligned range rejected", "not aligned" in str(e), str(e).splitlines()[0][:160])
    print(f"\n{len(failures)} failure(s): {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
