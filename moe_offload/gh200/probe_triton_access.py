#!/usr/bin/env python3
"""Can Triton kernels read a placed (mixed HBM / Grace) buffer, and at what
cost? One variant per process (an illegal address poisons the context).

Variants:
  numa            mmap + mbind, as placed today
  numa-reg-base   + cudaHostRegister of the first granule only (Triton's
                  launcher checks only the base pointer)
  numa-reg-full   + cudaHostRegister of the whole buffer
  egm             cuMemCreate (DEVICE / HOST_NUMA) + cuMemMap

Per variant: Triton pointer-load kernel, Triton TMA (host TensorDescriptor)
kernel, torch read bandwidth of the GPU half and the CPU half, page residency.
usage: probe_triton_access.py VARIANT    (or no argument: run all variants)
"""
import subprocess
import sys
import time

VARIANTS = ["numa", "numa-reg-base", "numa-reg-full", "egm"]


def run(variant):
    import torch
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor

    import vllm._custom_ops  # noqa: F401
    from vllm.model_executor.offloader.expert_placement import align_runs, expert_runs
    from vllm.model_executor.offloader.placed_experts import (
        _PageResidency, alloc_placed_tensor)

    @triton.jit
    def ptr_sum(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + offs, mask=offs < n, other=0).to(tl.int32)
        tl.store(out_ptr + pid, tl.sum(v, axis=0))

    @triton.jit
    def tma_sum(desc, out_ptr, BM: tl.constexpr, BN: tl.constexpr):
        pid = tl.program_id(0)
        v = desc.load([pid * BM, 0]).to(tl.int32)
        tl.store(out_ptr + pid, tl.sum(tl.sum(v, axis=1), axis=0))

    dev = torch.accelerator.current_device_index()
    gpu_node, cpu_node, *_ = torch.ops._C.placed_device_numa(dev)
    bid = 1 if variant == "egm" else 0
    gran = torch.ops._C.placed_granularity(bid, dev, cpu_node)
    E, slab = 64, 4 << 20
    on_gpu = [True] * (E // 2) + [False] * (E // 2)  # base page on the GPU side
    ranges = align_runs(expert_runs(on_gpu, slab), gran, "gpu-up")
    buf = alloc_placed_tensor(ranges, dev, bid, cpu_node, gpu_node)
    n = E * slab
    cudart = torch.cuda.cudart()
    registered = None
    if variant.startswith("numa-reg"):
        size = gran if variant == "numa-reg-base" else n
        rc = cudart.cudaHostRegister(buf.data_ptr(), size, 0)
        print(f"cudaHostRegister({size} bytes) -> {rc}")
        if int(rc) != 0:
            print(f"RESULT {variant} register FAILED")
            return
        registered = buf.data_ptr()
    src = torch.randint(0, 256, (n,), dtype=torch.uint8)
    buf[:n].copy_(src)
    torch.cuda.synchronize()
    ref_blocks = src.view(-1, 1 << 16).to(torch.int64).sum(dim=1)

    def attempt(name, fn):
        try:
            got = fn()
            torch.cuda.synchronize()
            ok = torch.equal(got.cpu().to(torch.int64), ref_blocks)
            print(f"RESULT {variant} {name} {'PASS' if ok else 'WRONG DATA'}")
        except Exception as e:  # noqa: BLE001
            print(f"RESULT {variant} {name} FAIL {type(e).__name__}: {str(e).splitlines()[0][:160]}")
            if "illegal" in str(e).lower():
                sys.exit(3)

    def via_ptr():
        out = torch.empty(n // (1 << 16), dtype=torch.int32, device="cuda")
        ptr_sum[(out.numel(),)](buf, out, n, BLOCK=1 << 16)
        return out

    def via_tma():
        x2d = buf[:n].view(-1, 256)
        BM = 256  # 256 rows x 256 bytes = one 64 KiB block per program
        desc = TensorDescriptor.from_tensor(x2d, [BM, 256])
        out = torch.empty(x2d.shape[0] // BM, dtype=torch.int32, device="cuda")
        tma_sum[(out.numel(),)](desc, out, BM=BM, BN=256)
        return out

    attempt("triton-pointer-load", via_ptr)
    attempt("triton-tma-load", via_tma)

    def gbps(t, reps=10):
        t.view(torch.int64).sum()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            t.view(torch.int64).sum()
        torch.cuda.synchronize()
        return reps * t.numel() / (time.perf_counter() - t0) / 1e9

    half = n // 2
    print(f"RESULT {variant} read-bw GPU-half {gbps(buf[:half]):.0f} GB/s, "
          f"CPU-half {gbps(buf[half:n]):.0f} GB/s")
    if bid == 0:
        res = _PageResidency()
        nodes = res.nodes(buf.data_ptr(), buf.data_ptr() + n)
        page = gran
        gpu_bad = int((nodes[: half // page] != gpu_node).sum())
        cpu_bad = int((nodes[half // page:] != cpu_node).sum())
        print(f"RESULT {variant} residency misplaced GPU-half {gpu_bad} CPU-half {cpu_bad}")
    if registered is not None:
        cudart.cudaHostUnregister(registered)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:
        for v in VARIANTS:
            p = subprocess.run([sys.executable, __file__, v], capture_output=True, text=True)
            lines = [ln for ln in (p.stdout + p.stderr).splitlines()
                     if ln.startswith(("RESULT", "cudaHostRegister"))]
            print("\n".join(lines) or f"RESULT {v} no output (exit {p.returncode}): "
                  + " | ".join((p.stderr or "").strip().splitlines()[-3:]))
            if p.returncode not in (0,) and lines:
                print(f"  ({v} exit {p.returncode})")
