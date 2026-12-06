# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure placement logic for count-based MoE expert offloading: which experts
stay in GPU memory, and how per-expert byte runs snap to the mapping
granularity. No I/O besides reading the count file; no torch."""

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

ExpertPlacementPolicy = Literal["global", "per-layer"]
NumaRounding = Literal["gpu-up", "gpu-down"]
# {layer id: {global expert id: routed count}}
ExpertCounts = Mapping[int, Mapping[int, float]]


def _parse_id(key: object, what: str) -> int:
    if isinstance(key, str) and key.strip().lstrip("-").isdigit():
        return int(key)
    if isinstance(key, int) and not isinstance(key, bool):
        return key
    raise ValueError(f"{what} {key!r} is not an integer id")


def parse_expert_counts(raw: object, source: str) -> dict[int, dict[int, float]]:
    """Validate `{layer_id: {expert_id: count}}` (ids as ints or int strings)."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            f"{source}: expected a non-empty JSON object "
            "{layer_id: {expert_id: count}}"
        )
    counts: dict[int, dict[int, float]] = {}
    for layer_key, experts in raw.items():
        layer = _parse_id(layer_key, f"{source}: layer")
        if layer < 0 or layer in counts:
            raise ValueError(f"{source}: layer {layer_key!r} is negative or repeated")
        if not isinstance(experts, dict):
            raise ValueError(f"{source}: layer {layer}: expected {{expert_id: count}}")
        layer_counts: dict[int, float] = {}
        for expert_key, count in experts.items():
            expert = _parse_id(expert_key, f"{source}: layer {layer}: expert")
            if (
                expert < 0
                or expert in layer_counts
                or isinstance(count, bool)
                or not isinstance(count, (int, float))
                or not math.isfinite(count)
                or count < 0
            ):
                raise ValueError(
                    f"{source}: layer {layer}, expert {expert_key!r}: id must be "
                    f"unique and >= 0, count a finite number >= 0 (got {count!r})"
                )
            layer_counts[expert] = float(count)
        counts[layer] = layer_counts
    return counts


def load_expert_counts(path: str) -> dict[int, dict[int, float]]:
    with open(path) as f:
        return parse_expert_counts(json.load(f), path)


def select_gpu_experts(
    counts: ExpertCounts,
    candidates: Mapping[int, Iterable[int]],
    num_gpu: int,
    policy: ExpertPlacementPolicy,
) -> dict[int, frozenset[int]]:
    """Choose the (layer, expert) pairs kept in GPU memory.

    `candidates` maps each layer to the experts this rank holds; experts
    missing from `counts` count 0. `global` takes the `num_gpu` hottest pairs
    over all layers, `per-layer` the `num_gpu // len(candidates)` hottest of
    each layer. Ties: higher count, then lower layer id, then lower expert id.
    """
    if num_gpu < 0:
        raise ValueError(f"num_gpu must be >= 0, got {num_gpu}")
    layers = sorted(candidates)
    pairs = {layer: sorted(set(candidates[layer])) for layer in layers}

    def count(layer: int, expert: int) -> float:
        return counts.get(layer, {}).get(expert, 0.0)

    gpu: dict[int, set[int]] = {layer: set() for layer in layers}
    if policy == "global":
        ranked = sorted(
            ((layer, e) for layer in layers for e in pairs[layer]),
            key=lambda le: (-count(*le), le[0], le[1]),
        )
        for layer, expert in ranked[:num_gpu]:
            gpu[layer].add(expert)
    elif policy == "per-layer":
        k = num_gpu // len(layers) if layers else 0
        for layer in layers:
            ranked_e = sorted(pairs[layer], key=lambda e: (-count(layer, e), e))
            gpu[layer].update(ranked_e[:k])
    else:
        raise ValueError(f"unknown placement policy {policy!r}")
    return {layer: frozenset(experts) for layer, experts in gpu.items()}


@dataclass(frozen=True)
class PlacedRange:
    """Byte range `[begin, end)` of a mapping and where it lives."""

    begin: int
    end: int
    on_gpu: bool


def expert_runs(on_gpu: Iterable[bool], slab_bytes: int) -> list[PlacedRange]:
    """Maximal runs of consecutive experts with the same placement, in bytes."""
    runs: list[PlacedRange] = []
    for i, gpu in enumerate(on_gpu):
        begin, end = i * slab_bytes, (i + 1) * slab_bytes
        if runs and runs[-1].on_gpu == gpu:
            runs[-1] = PlacedRange(runs[-1].begin, end, gpu)
        else:
            runs.append(PlacedRange(begin, end, gpu))
    return runs


def align_runs(
    runs: list[PlacedRange], granularity: int, rounding: NumaRounding
) -> list[PlacedRange]:
    """Snap every placement boundary to `granularity`.

    `gpu-up` gives a straddling granule to the GPU side (every GPU byte is
    served from HBM; GPU use may exceed the request by one granule per
    boundary), `gpu-down` to the CPU side (GPU use never exceeds it). The
    result is contiguous, non-overlapping, granule-aligned, covers
    `[0, align_up(runs[-1].end))`, has no empty ranges and merges neighbours
    with the same placement (a run shorter than a granule may vanish).
    """
    if not runs or runs[0].begin != 0 or granularity <= 0:
        raise ValueError("runs must be non-empty and start at 0")
    if rounding not in ("gpu-up", "gpu-down"):
        raise ValueError(f"unknown rounding {rounding!r}")
    out: list[PlacedRange] = []
    begin = 0
    for i, run in enumerate(runs):
        if i > 0 and run.begin != runs[i - 1].end:
            raise ValueError("runs must be contiguous")
        if i == len(runs) - 1:
            end = -(-run.end // granularity) * granularity
        elif run.on_gpu == (rounding == "gpu-up"):
            end = -(-run.end // granularity) * granularity
        else:
            end = run.end // granularity * granularity
        end = max(end, begin)
        if end == begin:
            continue
        if out and out[-1].on_gpu == run.on_gpu:
            out[-1] = PlacedRange(out[-1].begin, end, run.on_gpu)
        else:
            out.append(PlacedRange(begin, end, run.on_gpu))
        begin = end
    return out


def gpu_bytes(ranges: Iterable[PlacedRange], limit: int) -> int:
    """GPU-resident bytes of `ranges` within `[0, limit)`."""
    return sum(
        max(0, min(r.end, limit) - r.begin) for r in ranges if r.on_gpu
    )
