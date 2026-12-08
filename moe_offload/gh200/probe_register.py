#!/usr/bin/env python3
"""cudaHostRegister replaces placed ranges' mbind policy with `prefer (many):<cpu>`,
after which uint8 TMA reads let the driver move GPU-node pages to the CPU node (step4).
Try orders/flags that keep the bind policy and the pages. Prints `REG <variant>: ...`.
"""

import traceback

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


def tma_read(t):
    from triton.tools.tensor_descriptor import TensorDescriptor
    x = t.view(-1, t.shape[-1])
    M, N = x.shape
    out = torch.empty_like(x)
    desc = TensorDescriptor.from_tensor(x, block_shape=[64, 64])
    _tma_copy[(triton.cdiv(M, 64), triton.cdiv(N, 64))](desc, out, M, N, BM=64, BN=64)
    return out.view(t.shape)


def ptr_read(t):
    flat = t.reshape(-1)
    out = torch.empty_like(flat)
    _copy[(triton.cdiv(flat.numel(), 8192),)](flat, out, flat.numel(), BLOCK=8192)
    return out.view(t.shape)


def policies(m):
    """Full numa_maps policy string -> pages per node, within mapping `m`."""
    out = {}
    for line in open("/proc/self/numa_maps"):
        f = line.split()
        if not m.addr <= int(f[0], 16) < m.addr + m.size:
            continue
        i = next(i for i, x in enumerate(f) if "=" in x)
        pol = " ".join(f[1:i])
        nodes = out.setdefault(pol, {})
        for x in f[i:]:
            if x.startswith("N") and x[1].isdigit():
                k, v = x.split("=")
                nodes[k] = nodes.get(k, 0) + int(v)
    return out


def residency_of(m):
    bad = 0
    for r in m.ranges:
        want = m.nodes.gpu if r.on_gpu else m.nodes.cpu
        bad += sum(n != want for n in numa_memory._page_nodes(m.addr + r.begin, r.end - r.begin))
    return bad


def say(variant, msg):
    print(f"REG {variant}: {msg}", flush=True)


def main():
    dev = torch.accelerator.current_device_index()
    nodes = numa_memory.device_numa_nodes(dev)
    E = 16
    on_gpu = [i % 2 == 0 for i in range(E)]
    cudart = torch.cuda.cudart()

    def fresh():
        src = torch.randint(0, 255, (E, 2880, 1440), dtype=torch.uint8, device=dev)
        t = numa_memory.place_experts(src, on_gpu, nodes)
        return t, numa_memory._mapping_of(t), src

    def register(m, flags):
        with torch.accelerator.device_index(dev):
            err = cudart.cudaHostRegister(m.addr, m.size, flags)
        m.registered = int(err) == 0
        return int(err)

    def unregister(m):
        with torch.accelerator.device_index(dev):
            err = cudart.cudaHostUnregister(m.addr)
        m.registered = False
        return int(err)

    def exercise(variant, t, m, src):
        say(variant, f"before access: misplaced={residency_of(m)} policies={policies(m)}")
        for name, fn in (("tma_uint8", tma_read), ("triton_ptr", ptr_read)):
            try:
                ok = True
                for _ in range(ITERS):
                    ok &= torch.equal(fn(t), src)
                torch.accelerator.synchronize()
                say(variant, f"after {ITERS}x {name}: data_ok={ok} misplaced={residency_of(m)} "
                             f"policies={policies(m)}")
            except Exception as e:  # noqa: BLE001
                say(variant, f"{name} raised {type(e).__name__}: {str(e)[:300]}")

    variants = {}

    def v(fn):
        variants[fn.__name__] = fn
        return fn

    @v
    def baseline(t, m):
        pass

    @v
    def unregister_shows_policy(t, m):
        say("unregister_shows_policy", f"unregister err={unregister(m)} policies={policies(m)}")
        m.bind()
        say("unregister_shows_policy", f"re-bound (unregistered) policies={policies(m)}")
        say("unregister_shows_policy", f"register err={register(m, 0)} policies={policies(m)}")

    @v
    def rebind_after_register(t, m):
        try:
            m.bind()
            say("rebind_after_register", "mbind on registered range OK")
        except OSError as e:
            say("rebind_after_register", f"mbind raised {e}")

    @v
    def no_register(t, m):
        say("no_register", f"unregister err={unregister(m)}")
        m.bind()

    for flags, label in ((8, "readonly"), (2, "mapped"), (1, "portable")):
        def flagged(t, m, flags=flags, label=label):
            unregister(m)
            m.bind()
            say(f"register_{label}", f"register(flags={flags}) err={register(m, flags)}")
        flagged.__name__ = f"register_{label}"
        variants[flagged.__name__] = flagged

    for name, prepare in variants.items():
        try:
            t, m, src = fresh()
            prepare(t, m)
            exercise(name, t, m, src)
            if not m.registered:
                register(m, 0)  # the release path unregisters
            del t, m
            numa_memory.flush_deferred_releases()
        except Exception:  # noqa: BLE001
            say(name, "FAILED " + traceback.format_exc().replace("\n", " | ")[-800:])
    torch.accelerator.synchronize()
    say("release", f"live_bytes={numa_memory.live_bytes()}")


if __name__ == "__main__":
    main()
