#!/usr/bin/env python3
"""GPU unit test of vllm.model_executor.offloader.numa_memory on GH200.

Prints `HELPER <check>: PASS|FAIL ...`; exit code 1 if any check fails.
`--quick` runs a small subset (for compute-sanitizer).
"""

import argparse
import random
import sys

import torch
import triton
import triton.language as tl

from vllm.model_executor.offloader import moe_placement, numa_memory
from vllm.model_executor.utils import replace_parameter

FAILED = []


def report(name, ok, msg=""):
    print(f"HELPER {name}: {'PASS' if ok else 'FAIL'} {msg}", flush=True)
    if not ok:
        FAILED.append(name)


@triton.jit
def _copy(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + offs, tl.load(src + offs, mask=offs < n), mask=offs < n)


@triton.jit
def _sum(src, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + tl.program_id(0), tl.sum(tl.load(src + offs, mask=offs < n, other=0), 0))


def triton_flat_copy(t):
    """Triton read of the whole placed storage (bytes), returned in HBM."""
    n = t.untyped_storage().nbytes() // t.element_size()
    flat = t.as_strided((n,), (1,), 0).view(torch.uint8)
    out = torch.empty_like(flat)
    _copy[(triton.cdiv(flat.numel(), 8192),)](flat, out, flat.numel(), BLOCK=8192)
    return out


def residency_ok(tag):
    r = numa_memory.residency()
    if not r.ok:
        report(f"residency[{tag}]", False, str(r))
    return r.ok


def kernel_bw(t, iters=10):
    x = t.view(-1).view(torch.int32)
    out = torch.empty(triton.cdiv(x.numel(), 8192), dtype=torch.int32, device=x.device)
    run = lambda: _sum[(out.numel(),)](x, out, x.numel(), BLOCK=8192)  # noqa: E731
    run()
    torch.accelerator.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        run()
    e.record()
    torch.accelerator.synchronize()
    return x.numel() * 4 * iters / (s.elapsed_time(e) / 1e3) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    dev = torch.accelerator.current_device_index()
    nodes = numa_memory.device_numa_nodes(dev)
    report("nodes", True, f"{nodes} page={numa_memory.PAGE_SIZE}")
    rng = random.Random(0)

    # MXFP4-like: (E, N, K) uint8 stored transposed per expert, slab 8294400 B
    # (not a page multiple); BF16-like (E, 2I, H) with page-multiple slabs.
    E = 8 if args.quick else 32
    layouts = {
        "mxfp4_like": torch.randint(0, 255, (E, 1440, 5760), dtype=torch.uint8,
                                    device=dev).transpose(1, 2),
        "bf16_like": torch.randn(E, 2 * 768, 2048 if not args.quick else 256,
                                 dtype=torch.bfloat16, device=dev),
    }
    for name, src in layouts.items():
        on_gpu = [rng.random() < 0.5 for _ in range(E)]
        placed = numa_memory.place_experts(src, on_gpu, nodes)
        ok = placed.stride() == src.stride() and torch.equal(placed, src)
        slab = src[0].numel() * src.element_size()
        ranges = moe_placement.page_ranges(slab, on_gpu, numa_memory.PAGE_SIZE)
        eff = numa_memory.effective_gpu_bytes(placed)
        req = slab * sum(on_gpu)
        report(f"place[{name}]", ok and residency_ok(name),
               f"slab={slab} ranges={len(ranges)} gpu bytes requested={req} effective={eff}")
        expected = triton_flat_copy(placed).clone()
        reads_ok = True
        for i in range(3 if args.quick else 10):
            reads_ok &= torch.equal(triton_flat_copy(placed), expected) and residency_ok(f"{name} read {i}")
        report(f"triton_reads[{name}]", reads_ok)
        del placed

    # replace_parameter paths (PR #73994 rule: only a result in new storage goes
    # through the hook). Same slab: copied into the placed storage, still placed.
    # Smaller slab: copied into the placed storage with another expert layout, so
    # NOT placed until the offloader's sweep re-places it (done here by hand).
    # Larger: new storage, placed by the hook; the old mapping is released.
    on_gpu = [i % 3 == 0 for i in range(E)]
    for case, shape in {"equal": (E, 512, 1024), "smaller": (E, 512, 1000),
                        "larger": (E, 512, 1100)}.items():
        layer = torch.nn.Module()
        p = torch.nn.Parameter(
            numa_memory.place_experts(torch.zeros(E, 512, 1024, dtype=torch.bfloat16, device=dev),
                                      on_gpu, nodes), requires_grad=False)
        p._vllm_reoffload = lambda t: numa_memory.place_experts(t, on_gpu, nodes)
        layer.register_parameter("w", p)
        old_ptr = p.data_ptr()
        new = torch.randn(shape, dtype=torch.bfloat16, device=dev)
        replace_parameter(layer, "w", new)
        torch.accelerator.synchronize()
        placed = numa_memory.is_placed(layer.w.data, on_gpu, nodes)
        kept = layer.w.data_ptr() == old_ptr
        swept = numa_memory.place_experts(layer.w.data, on_gpu, nodes)
        ok = (placed == (case != "smaller") and kept == (case != "larger")
              and numa_memory.is_placed(swept, on_gpu, nodes)
              and torch.equal(swept, new) and torch.equal(layer.w.data, new))
        layer.w.data = swept
        del swept
        ok = ok and residency_ok(case)
        report(f"replace_parameter[{case}]", ok,
               f"placed_after_replace={placed} kept_storage={kept} live={numa_memory.live_bytes()}")
        del layer, p, new
    numa_memory.flush_deferred_releases()
    report("replace_parameter[released]", numa_memory.live_bytes() == 0,
           f"live={numa_memory.live_bytes()}")

    # Placement is per mask: the same tensor with another mask is not placed.
    t = numa_memory.place_experts(torch.ones(4, 1 << 16, device=dev), [True, False] * 2, nodes)
    report("is_placed[mask]", numa_memory.is_placed(t, [True, False] * 2, nodes)
           and not numa_memory.is_placed(t, [False, True] * 2, nodes)
           and numa_memory.expert_slab(t.transpose(0, 1)) is None)
    del t

    if not args.quick:
        size = 1 << 30
        for label, flag in (("gpu_node", True), ("cpu_node", False)):
            t = numa_memory.place_experts(torch.zeros(16, size // 16, dtype=torch.uint8, device=dev),
                                          [flag] * 16, nodes)
            report(f"bandwidth[{label}]", True, f"triton kernel read {kernel_bw(t):.0f} GB/s")
            del t

    # Release with queued kernels still reading/writing the mapping.
    for i in range(5 if args.quick else 20):
        t = numa_memory.place_experts(torch.zeros(4, 1 << 22, dtype=torch.uint8, device=dev),
                                      [True, False, True, False], nodes)
        for _ in range(10):
            triton_flat_copy(t)
            t.fill_(i)
        del t
    torch.accelerator.synchronize()
    numa_memory.flush_deferred_releases()
    live = numa_memory.live_bytes()
    report("release", live == 0, f"counters={numa_memory.COUNTERS} live={live}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
