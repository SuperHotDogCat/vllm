#!/usr/bin/env python3
"""Which GPU access type makes placed pages leave their bound node and changes their
mempolicy (step3 saw `prefer (many):0` VMAs and moved pages only for MXFP4 tensors).

Each case places a fresh mixed tensor, accesses it ITERS times one way, then reports
moved pages and the numa_maps policies of the mapping. Prints `POLICY <case>: ...`.
"""

import sys
import time

import torch
import triton
import triton.language as tl

from vllm.model_executor.offloader import numa_memory

ITERS = 20


@triton.jit
def _copy(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + offs, tl.load(src + offs, mask=offs < n), mask=offs < n)


@triton.jit
def _tma_copy(desc, out, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    x = desc.load([pm * BM, pn * BN])
    rm = pm * BM + tl.arange(0, BM)[:, None]
    rn = pn * BN + tl.arange(0, BN)[None, :]
    tl.store(out + rm * N + rn, x, mask=(rm < M) & (rn < N))


def policies(m):
    """numa_maps policy -> (VMAs, pages per node) within mapping `m`."""
    lines = [l.split() for l in open("/proc/self/numa_maps")]
    starts = [int(l[0], 16) for l in lines]
    out = {}
    for i, l in enumerate(lines):
        if m.addr <= starts[i] < m.addr + m.size:
            pol = l[1]
            vmas, nodes = out.get(pol, (0, {}))
            for f in l[2:]:
                if f.startswith("N") and "=" in f:
                    k, v = f.split("=")
                    nodes[k] = nodes.get(k, 0) + int(v)
            out[pol] = (vmas + 1, nodes)
    return out


def check(case, t, t0):
    torch.accelerator.synchronize()
    m = numa_memory._mapping_of(t)
    r = numa_memory.residency()
    pol = policies(m)
    bad_policy = [p for p in pol if not p.startswith("bind:")]
    ok = r.ok and not bad_policy
    print(f"POLICY {case}: {'PASS' if ok else 'FAIL'} {time.time() - t0:.1f}s misplaced={r.misplaced} "
          f"absent={r.not_present} pages={r.pages} policies={pol}", flush=True)
    return ok


def main():
    dev = torch.accelerator.current_device_index()
    nodes = numa_memory.device_numa_nodes(dev)
    E = 16
    on_gpu = [i % 2 == 0 for i in range(E)]

    def placed(shape=(E, 1024, 1024), dtype=torch.bfloat16):
        src = torch.randn(shape, device=dev).to(dtype) if dtype.is_floating_point else \
            torch.randint(0, 255, shape, dtype=dtype, device=dev)
        return numa_memory.place_experts(src, on_gpu, nodes)

    def tma_read(t):
        from triton.tools.tensor_descriptor import TensorDescriptor
        x = t.view(-1, t.shape[-1])
        M, N = x.shape
        out = torch.empty_like(x)
        desc = TensorDescriptor.from_tensor(x, block_shape=[64, 64])
        _tma_copy[(triton.cdiv(M, 64), triton.cdiv(N, 64))](desc, out, M, N, BM=64, BN=64)
        return out

    def ptr_read(t):
        flat = t.view(-1)
        out = torch.empty_like(flat)
        _copy[(triton.cdiv(flat.numel(), 8192),)](flat, out, flat.numel(), BLOCK=8192)
        return out

    w = torch.randn(1024, 256, device=dev, dtype=torch.bfloat16)
    cases = {
        "idle": lambda t: None,
        "triton_ptr": ptr_read,
        "triton_tma": tma_read,
        "ce_clone": lambda t: t.clone(),
        "ce_to_cpu": lambda t: t.cpu(),
        "cublas_bmm": lambda t: torch.matmul(t, w),
    }
    only = sys.argv[1:] or list(cases)
    fails = 0
    for case in only:
        t0 = time.time()
        t = placed()
        fails += not check(f"{case}[placed]", t, t0)
        ref = t.clone()
        for _ in range(ITERS):
            cases[case](t)
        if case == "idle":
            time.sleep(5)
        fails += not check(case, t, t0)
        fails += not torch.equal(t, ref)
        del t, ref
    # the real MXFP4 path's TMA descriptors use uint8 weights with a 16-byte-aligned inner dim
    t0 = time.time()
    t = placed((E, 2880, 1440), torch.uint8)
    for _ in range(ITERS):
        tma_read(t)
    check("triton_tma_uint8", t, t0)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
