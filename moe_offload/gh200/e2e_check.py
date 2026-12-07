#!/usr/bin/env python3
"""One end-to-end run of a model with MoE offload off or on, in one process
(engine in-process so the placement state is readable here). Writes a JSON
record that compare_e2e.py checks against the other mode and the oracle.

usage: e2e_check.py MODEL OUT.json [--counts C.json --gpu-experts N
                                    --memory auto|numa|egm --policy global]
Offload is on when --counts is given.
"""
import argparse
import gc
import json
import math
import os
import sys
import threading
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch  # noqa: E402

# The NGC container ships a newer triton_kernels in site-packages whose API
# this vLLM does not speak (gpt-oss fails with offload off too). Use the copy
# vLLM vendors, as vLLM itself does when site-packages has none.
if os.environ.get("E2E_SITE_TRITON_KERNELS") != "1":
    import vllm.third_party.triton_kernels as _tk  # noqa: E402

    sys.modules["triton_kernels"] = _tk

PROMPTS = [
    "The capital of France is",
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "List three prime numbers greater than 100.",
    "Translate to Japanese: The weather is nice today.",
    "What is 17 multiplied by 23? Answer:",
    "A short poem about the sea:",
    "Summarize the plot of a heist movie in one paragraph.",
]
PPL_TEXT = (
    "The history of computing is a story of steadily shrinking machines and "
    "steadily growing ambitions. Early electronic computers filled entire rooms, "
    "consumed enormous amounts of power, and were programmed by rewiring panels "
    "or feeding in punched cards. Engineers spent much of their time replacing "
    "vacuum tubes that burned out, and a single calculation could take hours. "
    "The invention of the transistor changed this picture completely. Transistors "
    "were smaller, cheaper, and far more reliable than tubes, and they made it "
    "possible to build computers that could fit in an office. Integrated circuits "
    "followed, placing many transistors on a single piece of silicon, and the "
    "microprocessor eventually put an entire central processing unit on one chip. "
    "Each step made computers more accessible, and each step created new uses that "
    "the previous generation had not imagined. Today, the same basic ideas power "
    "everything from tiny sensors to large data centers, where thousands of "
    "processors and accelerators work together on problems such as weather "
    "prediction, drug discovery, and the training of language models. Memory has "
    "become one of the central constraints in these systems: moving data between "
    "processors and memory often costs more time and energy than the arithmetic "
    "itself, so designers spend great effort deciding which data should live close "
    "to the processor and which can be kept farther away."
)


class PeakUsed(threading.Thread):
    """Peak device memory in use (cudaMemGetInfo) while running."""

    def __init__(self, dev):
        super().__init__(daemon=True)
        self.dev, self.peak, self.stop = dev, 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            free, total = torch.cuda.mem_get_info(self.dev)
            self.peak = max(self.peak, total - free)
            time.sleep(0.05)


class AtWeightsLoaded:
    """HBM in use (and peak so far) right after the model runner loaded the
    weights, before the KV cache is allocated. Wraps `load_model` of both
    GPU model runners (vLLM re-applies its logging config, so a log handler
    would be dropped)."""

    def __init__(self, dev, sampler):
        self.dev, self.sampler, self.used, self.peak = dev, sampler, None, None
        import importlib

        for mod in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
            cls = importlib.import_module(mod).GPUModelRunner
            cls.load_model = self._wrap(cls.load_model)

    def _wrap(self, load_model):
        def wrapped(runner, *args, **kwargs):
            out = load_model(runner, *args, **kwargs)
            if self.used is None:
                torch.cuda.synchronize(self.dev)
                free, total = torch.cuda.mem_get_info(self.dev)
                self.used = total - free
                self.peak = max(self.sampler.peak, self.used)
            return out

        return wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--counts")
    ap.add_argument("--gpu-experts", type=int)
    ap.add_argument("--memory", default="auto")
    ap.add_argument("--policy", default="global")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.model_executor.offloader import placed_experts

    kwargs = {}
    if a.counts:
        kwargs = dict(
            moe_offload_counts=a.counts,
            moe_offload_gpu_experts=a.gpu_experts,
            moe_offload_memory=a.memory,
            moe_offload_policy=a.policy,
        )
    dev = torch.accelerator.current_device_index()
    torch.cuda.init()
    free0, total = torch.cuda.mem_get_info(dev)
    rec = {"model": a.model, "offload": kwargs, "used_before_load": total - free0}
    sampler = PeakUsed(dev)
    sampler.start()
    at_loaded = AtWeightsLoaded(dev, sampler)
    t0 = time.time()
    llm = LLM(
        model=a.model,
        max_model_len=a.max_model_len,
        gpu_memory_utilization=a.gpu_memory_utilization,
        seed=0,
        **kwargs,
    )
    rec["load_s"] = time.time() - t0
    sampler.stop.set()
    sampler.join()
    free1, _ = torch.cuda.mem_get_info(dev)
    rec["peak_used_during_load"] = sampler.peak  # includes the KV cache
    rec["used_at_weights_loaded"] = at_loaded.used
    rec["peak_used_until_weights_loaded"] = at_loaded.peak
    import triton_kernels

    rec["triton_kernels"] = triton_kernels.__file__
    rec["used_after_load"] = total - free1
    cache = llm.llm_engine.vllm_config.cache_config
    rec["num_gpu_blocks"] = cache.num_gpu_blocks
    rec["snapshot_after_load"] = placed_experts.expert_placement_snapshot(
        check_residency=False
    )

    greedy = SamplingParams(temperature=0.0, max_tokens=64)
    t0 = time.time()
    outs = llm.generate(PROMPTS, greedy)
    rec["generate_s"] = time.time() - t0
    rec["outputs"] = [
        {"prompt": o.prompt, "token_ids": list(o.outputs[0].token_ids),
         "text": o.outputs[0].text}
        for o in outs
    ]
    ppl_out = llm.generate(
        [PPL_TEXT], SamplingParams(max_tokens=1, prompt_logprobs=0)
    )[0]
    lps = [
        next(iter(d.values())).logprob
        for d in ppl_out.prompt_logprobs[1:]
        if d
    ]
    rec["ppl_tokens"] = len(lps)
    rec["ppl"] = math.exp(-sum(lps) / len(lps))
    rec["snapshot_after_generate"] = placed_experts.expert_placement_snapshot(
        check_residency=True
    )

    del llm, outs, ppl_out
    gc.collect()
    torch.cuda.synchronize()
    rec["memory_stats_after_del"] = placed_experts.placed_memory_stats()
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    snap = rec["snapshot_after_generate"]
    print(
        f"wrote {a.out}: load {rec['load_s']:.0f}s, peak used during load "
        f"{rec['peak_used_during_load'] / 2**30:.1f} GiB, at weights loaded "
        f"{(rec['used_at_weights_loaded'] or 0) / 2**30:.1f} GiB (peak "
        f"{(rec['peak_used_until_weights_loaded'] or 0) / 2**30:.1f}), KV blocks "
        f"{rec['num_gpu_blocks']}, ppl {rec['ppl']:.4f}, offload active "
        f"{snap.get('active')}"
    )
    if snap.get("active"):
        print(snap["report"])


if __name__ == "__main__":
    main()
