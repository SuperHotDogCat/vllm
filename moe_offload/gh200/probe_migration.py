#!/usr/bin/env python3
"""Find when and which placed expert pages leave their bound node during engine startup
and serving, and what the kernel counted meanwhile.

Usage: probe_migration.py --model M --counts C --cpu-offload-gb X [--gpu-mem-util U]
       [--enforce-eager] [--out result.json]
"""

import argparse
import json
import os
import re
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

VMSTAT_KEYS = re.compile(r"^(pgmigrate|pgdemote|pgpromote|numa_|compact_|thp_migration|pgsteal|pgscan|"
                         r"kswapd|nr_isolated|pswp|allocstall|pgalloc_movable|pgfree)")


def vmstat():
    out = {}
    for line in open("/proc/vmstat"):
        k, v = line.split()
        if VMSTAT_KEYS.match(k):
            out[k] = int(v)
    return out


def node_meminfo(node):
    out = {}
    for line in open(f"/sys/devices/system/node/node{node}/meminfo"):
        parts = line.split()
        if parts[2] in ("MemFree:", "MemUsed:", "AnonPages:", "FilePages:", "Unevictable:", "Mlocked:"):
            out[parts[2][:-1]] = int(parts[3]) // 1024  # MiB
    return out


def zone_watermarks(node):
    text = open("/proc/zoneinfo").read()
    out = {}
    for block in text.split("Node ")[1:]:
        head = block.split("\n", 1)[0]
        n, zone = head.split(", zone")
        if int(n) != node:
            continue
        zone = zone.strip()
        vals = dict(re.findall(r"^\s+(free|min|low|high|managed)\s+(\d+)", block, re.M)[:5])
        if vals.get("managed", "0") != "0":
            out[zone] = {k: int(v) * 64 // 1024 for k, v in vals.items()}  # MiB at 64 KiB pages
    return out


def attribute(numa_memory, owners):
    """Every misplaced/absent page with its tensor, expert and whether it is a boundary page."""
    nm = numa_memory
    pages = []
    for m in nm._live.values():
        for r in m.ranges:
            want = m.nodes.gpu if r.on_gpu else m.nodes.cpu
            for i, node in enumerate(nm._page_nodes(m.addr + r.begin, r.end - r.begin)):
                if node == want:
                    continue
                off = r.begin + i * nm.PAGE_SIZE
                first, last = off // m.slab, min(len(m.on_gpu) - 1, (off + nm.PAGE_SIZE - 1) // m.slab)
                pages.append({
                    "tensor": owners.get(m.addr, hex(m.addr)), "offset": off, "want": want, "got": node,
                    "experts": [first, last], "boundary": len({m.on_gpu[e] for e in range(first, last + 1)}) > 1,
                    "range_on_gpu": r.on_gpu, "tail": off + nm.PAGE_SIZE >= m.nbytes,
                })
    return pages


def policy_tally(mappings):
    """numa_maps policy -> number of VMAs, over all placed mappings."""
    spans = [(m.addr, m.addr + m.size) for m in mappings]
    out = {}
    for line in open("/proc/self/numa_maps"):
        start, pol = line.split()[:2]
        if any(lo <= int(start, 16) < hi for lo, hi in spans):
            out[pol] = out.get(pol, 0) + 1
    return out


def numa_maps_lines(addrs):
    """/proc/self/numa_maps lines of the VMAs containing `addrs` (policy and pages per node)."""
    lines = [l.rstrip() for l in open("/proc/self/numa_maps")]
    starts = [int(l.split()[0], 16) for l in lines]
    ends = starts[1:] + [1 << 64]
    return [l for l, lo, hi in zip(lines, starts, ends) if any(lo <= a < hi for a in addrs)][:20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--counts", required=True)
    ap.add_argument("--cpu-offload-gb", type=float, required=True)
    ap.add_argument("--gpu-mem-util", type=float, default=0.9)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--prompts", default="moe_offload/data/sharegpt_heldout.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.model_executor.offloader import numa_memory
    from vllm.model_executor.offloader.base import get_offloader
    from vllm.v1.worker import gpu_worker

    steps = []
    owners = {}

    def snapshot(name):
        torch.accelerator.synchronize()
        off = get_offloader()
        if not owners and hasattr(off, "layers"):
            for placed in off.layers.values():
                for n, ref in placed.params.items():
                    p = ref()
                    if p is not None:
                        owners[p.data.untyped_storage().data_ptr()] = f"L{placed.layer}.{n}"
        bad = attribute(numa_memory, owners) if numa_memory._live else []
        step = {
            "step": name, "t": round(time.time() - t0, 1), "wall": time.strftime("%H:%M:%S"),
            "policies": policy_tally(list(numa_memory._live.values())), "misplaced_or_absent": len(bad),
            "by_tensor": {}, "boundary": sum(p["boundary"] for p in bad), "tail": sum(p["tail"] for p in bad),
            "want_gpu": sum(p["want"] == numa_memory.device_numa_nodes(0).gpu for p in bad) if bad else 0,
            "node1": node_meminfo(1), "zones1": zone_watermarks(1), "vmstat": vmstat(),
            "live_bytes": numa_memory.live_bytes(), "mappings": len(numa_memory._live),
        }
        for p in bad:
            step["by_tensor"][p["tensor"]] = step["by_tensor"].get(p["tensor"], 0) + 1
        step["first_pages"] = bad[:12]
        if bad:
            step["numa_maps"] = numa_maps_lines(
                [a for a, n in owners.items() if n in step["by_tensor"]][:4])
        prev = steps[-1]["vmstat"] if steps else base_vm
        step["vmstat_delta"] = {k: v - prev.get(k, 0) for k, v in step["vmstat"].items() if v != prev.get(k, 0)}
        steps.append(step)
        print(f"[probe] {name}: t={step['t']}s wall={step['wall']} policies={step['policies']} misplaced/absent={len(bad)} boundary={step['boundary']} "
              f"tail={step['tail']} node1={step['node1']} by_tensor={dict(list(step['by_tensor'].items())[:8])} "
              f"vmstat_delta={step['vmstat_delta']}", flush=True)

    import torch

    def wrap(cls, name):
        orig = getattr(cls, name)

        def inner(self, *a, **kw):
            r = orig(self, *a, **kw)
            snapshot(f"after {name}")
            return r

        setattr(cls, name, inner)

    for name in ("load_model", "determine_available_memory", "initialize_from_config", "compile_or_warm_up_model"):
        wrap(gpu_worker.Worker, name)

    base_vm = vmstat()
    t0 = time.time()
    llm = LLM(model=args.model, cpu_offload_gb=args.cpu_offload_gb, cpu_offload_moe_counts=args.counts,
              gpu_memory_utilization=args.gpu_mem_util, enforce_eager=args.enforce_eager,
              max_model_len=8192, seed=0)
    snapshot("engine ready")
    prompts = [[{"role": "user", "content": json.loads(l)["prompt"]}] for l in open(args.prompts)][:64]
    for i in range(3):
        llm.chat(prompts, SamplingParams(temperature=0, max_tokens=256))
        snapshot(f"serve {i}")
    for s in steps:
        s.pop("vmstat")
    json.dump({"args": vars(args), "steps": steps}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
