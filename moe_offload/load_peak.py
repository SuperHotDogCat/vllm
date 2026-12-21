#!/usr/bin/env python3
"""HBM used while vLLM builds the model and processes its weights (GH200, NUMA mode).

In-process. The HBM NUMA node's MemUsed (which counts cudaMalloc and placed pages
alike) is sampled every ~2 ms inside BaseModelLoader.load_model, split into
two phases: construction + checkpoint load, and process_weights_after_loading.
After load_model returns, the run stops before the profile run and the KV cache
allocation, so the numbers are the weights only. A load that fails (out of memory
with offload off) is recorded with its peak.
"""

import argparse
import json
import os
import threading
import time
import traceback

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


class NodePoller(threading.Thread):
    def __init__(self, node):
        super().__init__(daemon=True)
        self.fd = os.open(f"/sys/devices/system/node/node{node}/meminfo", os.O_RDONLY)
        self.phase = None
        self.peak = {}
        self.done = threading.Event()

    def used(self):
        text = os.pread(self.fd, 8192, 0).decode()
        return int(text.split("MemUsed:")[1].split()[0]) * 1024

    def run(self):
        while not self.done.is_set():
            if self.phase is not None:
                u = self.used()
                if u > self.peak.get(self.phase, 0):
                    self.peak[self.phase] = u
            time.sleep(0.002)


class LoadDone(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["off", "on"], required=True)
    ap.add_argument("--counts")
    ap.add_argument("--cpu-offload-gb", type=float, default=0)
    ap.add_argument("--engine-args", default="{}")
    ap.add_argument("--hbm-node", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    from vllm import LLM
    from vllm.model_executor.model_loader import base_loader
    from vllm.model_executor.offloader import numa_memory

    kwargs = dict(model=args.model, seed=0, **json.loads(args.engine_args))
    if args.mode == "on":
        kwargs.update(cpu_offload_gb=args.cpu_offload_gb, cpu_offload_moe_counts=args.counts)
    poll = NodePoller(args.hbm_node)
    gib = lambda b: round(b / 2**30, 3)  # noqa: E731
    res = {"args": vars(args), "base_hbm_node_gib": gib(poll.used())}

    def mark(name):
        torch.accelerator.synchronize()
        res[f"{name}_hbm_node_gib"] = gib(poll.used())
        res[f"{name}_torch_reserved_gib"] = gib(torch.accelerator.memory_reserved())
        res[f"{name}_placed_gpu_gib"] = gib(
            numa_memory.residency().gpu_bytes if numa_memory.live_bytes() else 0)

    load_model = base_loader.BaseModelLoader.load_model
    process = base_loader.process_weights_after_loading

    def load_model_measured(self, *a, **kw):
        torch.accelerator.reset_peak_memory_stats()
        poll.phase = "load"
        try:
            model = load_model(self, *a, **kw)
        finally:
            poll.phase = None
            res["torch_max_reserved_gib"] = gib(torch.accelerator.max_memory_reserved())
        mark("after")
        raise LoadDone(model)

    def process_measured(*a, **kw):
        mark("before_process")
        poll.phase = "process"
        return process(*a, **kw)

    base_loader.BaseModelLoader.load_model = load_model_measured
    base_loader.process_weights_after_loading = process_measured
    poll.start()
    t0 = time.time()
    try:
        LLM(**kwargs)
        res["error"] = "LLM() returned: load_model was not called"
    except Exception as e:  # noqa: BLE001
        x, done = e, False
        while x is not None and not done:
            done = isinstance(x, LoadDone) or "LoadDone" in repr(x)
            x = x.__cause__ or x.__context__
        if not done:
            res["error"] = f"{type(e).__name__}: {e}"[:600]
            traceback.print_exc()
    poll.done.set()
    res["seconds"] = round(time.time() - t0, 1)
    res["peak_hbm_node_gib"] = {k: gib(v) for k, v in poll.peak.items()}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("PEAK", json.dumps(res), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
