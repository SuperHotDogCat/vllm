# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which MoE experts stay in GPU memory, chosen from routing counts.

Pure functions: no torch, no I/O besides reading the counts file.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

PlacementPolicy = Literal["global", "per-layer"]
ExpertCounts = dict[int, dict[int, float]]
"""`{layer_id: {global_expert_id: count}}`; absent experts count as 0."""


def _parse_id(key: str, what: str, path: str) -> int:
    if not key.strip().isdigit():
        raise ValueError(f"{path}: {what} {key!r} is not a non-negative integer")
    return int(key)


def parse_expert_counts(path: str) -> ExpertCounts:
    """Read `{layer_id: {expert_id: count}}` JSON, rejecting malformed entries."""
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            f"{path}: expected a non-empty object {{layer: {{expert: n}}}}"
        )
    counts: ExpertCounts = {}
    for layer_key, experts in raw.items():
        layer = _parse_id(layer_key, "layer id", path)
        if not isinstance(experts, dict):
            raise ValueError(f"{path}: layer {layer_key}: expected {{expert: count}}")
        counts[layer] = {}
        for expert_key, count in experts.items():
            expert = _parse_id(expert_key, f"layer {layer} expert id", path)
            if (
                isinstance(count, bool)
                or not isinstance(count, (int, float))
                or not math.isfinite(count)
                or count < 0
            ):
                raise ValueError(
                    f"{path}: layer {layer} expert {expert}: count {count!r} is "
                    "not a finite non-negative number"
                )
            counts[layer][expert] = float(count)
    return counts


def num_gpu_experts(num_pairs: int, expert_bytes: int, cpu_bytes: int) -> int:
    """(layer, expert) pairs left in GPU memory when at least `cpu_bytes` of
    experts, `expert_bytes` each, move to CPU memory."""
    return max(0, num_pairs - math.ceil(cpu_bytes / expert_bytes))


def select_gpu_experts(
    counts: ExpertCounts,
    candidates: Sequence[int],
    num_gpu: int,
    policy: PlacementPolicy,
) -> dict[int, frozenset[int]]:
    """The experts of each counted layer that stay in GPU memory.

    `candidates` are the global expert ids this rank holds. `global` keeps the
    `num_gpu` most-routed (layer, expert) pairs; `per-layer` keeps the
    `num_gpu // num_layers` most-routed experts of every layer. Ties go to the
    lower layer id, then the lower expert id.
    """
    layers = sorted(counts)
    if policy == "per-layer":
        k = num_gpu // len(layers)
        return {
            layer: frozenset(
                sorted(candidates, key=lambda e: (-counts[layer].get(e, 0.0), e))[:k]
            )
            for layer in layers
        }
    pairs = sorted(
        ((counts[layer].get(e, 0.0), layer, e) for layer in layers for e in candidates),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    gpu: dict[int, set[int]] = {layer: set() for layer in layers}
    for _, layer, expert in pairs[:num_gpu]:
        gpu[layer].add(expert)
    return {layer: frozenset(experts) for layer, experts in gpu.items()}


def gpu_hit_rate(
    counts: ExpertCounts, gpu: Mapping[int, frozenset[int]]
) -> float | None:
    """Fraction of counted expert accesses served from GPU memory."""
    total = sum(sum(c.values()) for c in counts.values())
    hits = sum(counts[layer].get(e, 0.0) for layer, es in gpu.items() for e in es)
    return hits / total if total else None


@dataclass(frozen=True)
class Run:
    """Byte range `[begin, end)` of a mapping bound to GPU or CPU memory."""

    begin: int
    end: int
    on_gpu: bool


def page_aligned_runs(
    on_gpu: Sequence[bool], slab_bytes: int, page_size: int
) -> list[Run]:
    """Page-aligned runs placing expert `i` (bytes `[i, i + 1) * slab_bytes`)
    on the GPU iff `on_gpu[i]`.

    A page shared by a GPU expert and a CPU expert goes to the GPU, so every
    GPU expert is served from GPU memory entirely. The runs are contiguous,
    non-overlapping, alternate in placement, and cover
    `[0, round_up(len(on_gpu) * slab_bytes, page_size))`.
    """
    mapped = -(-len(on_gpu) * slab_bytes // page_size) * page_size
    runs: list[Run] = []
    begin = 0
    for i, gpu in enumerate(on_gpu):
        last = i == len(on_gpu) - 1
        if not last and on_gpu[i + 1] == gpu:
            continue
        end = (i + 1) * slab_bytes
        end = -(-end // page_size) if gpu else end // page_size
        end = mapped if last else max(begin, end * page_size)
        if end == begin:
            continue
        if runs and runs[-1].on_gpu == gpu:
            begin = runs.pop().begin
        runs.append(Run(begin, end, gpu))
        begin = end
    return runs
