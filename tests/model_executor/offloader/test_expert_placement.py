# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Count-based MoE expert placement: which experts stay in GPU memory, and how
expert byte runs snap to the mapping granularity (mbind needs page-aligned
ranges; a boundary page must go to the side the rounding rule names)."""

import random

import pytest

from vllm.model_executor.offloader.expert_placement import (
    PlacedRange,
    align_runs,
    expert_runs,
    gpu_bytes,
    parse_expert_counts,
    select_gpu_experts,
)

pytestmark = pytest.mark.skip_global_cleanup

COUNTS = {1: {0: 5.0, 1: 9.0, 2: 9.0}, 3: {0: 9.0, 3: 1.0}}
CANDIDATES = {1: range(4), 3: range(4)}


def test_global_policy_takes_hottest_pairs_with_deterministic_ties():
    # (9, layer 1, e1), (9, layer 1, e2), (9, layer 3, e0), (5, layer 1, e0)
    gpu = select_gpu_experts(COUNTS, CANDIDATES, 4, "global")
    assert gpu == {1: frozenset({0, 1, 2}), 3: frozenset({0})}


def test_per_layer_policy_takes_top_k_of_every_layer_and_unseen_count_zero():
    # k = 7 // 2 = 3; layer 3 fills its third slot with the lowest unseen id
    gpu = select_gpu_experts(COUNTS, CANDIDATES, 7, "per-layer")
    assert gpu == {1: frozenset({0, 1, 2}), 3: frozenset({0, 1, 3})}


def test_selection_is_limited_to_candidates_of_this_rank():
    gpu = select_gpu_experts(COUNTS, {1: [0, 3], 3: [3]}, 2, "global")
    assert gpu == {1: frozenset({0}), 3: frozenset({3})}


def test_parse_accepts_string_ids():
    assert parse_expert_counts({"2": {"7": 3}}, "f") == {2: {7: 3.0}}


@pytest.mark.parametrize(
    "raw",
    [
        {},
        [],
        {"x": {"0": 1}},
        {"0": {"0": -1}},
        {"0": {"0": float("nan")}},
        {"0": {"0": True}},
        {"0": {"1.5": 1}},
        {"0": [1, 2]},
    ],
)
def test_parse_rejects_malformed_counts(raw):
    with pytest.raises(ValueError):
        parse_expert_counts(raw, "counts.json")


@pytest.mark.parametrize("page", [4096, 65536])
@pytest.mark.parametrize("rounding", ["gpu-up", "gpu-down"])
def test_align_runs_unaligned_slabs(page, rounding):
    slab = 3 * page // 2 + 64  # never a page multiple
    on_gpu = [True, False, False, True, True, False, True]
    runs = expert_runs(on_gpu, slab)
    ranges = align_runs(runs, page, rounding)
    total = len(on_gpu) * slab
    assert ranges[0].begin == 0 and ranges[-1].end == -(-total // page) * page
    for a, b in zip(ranges, ranges[1:]):
        assert a.end == b.begin and a.on_gpu != b.on_gpu
    assert all(r.begin % page == 0 and r.end % page == 0 for r in ranges)
    requested = sum(on_gpu) * slab
    deviation = gpu_bytes(ranges, total) - requested
    boundaries = len(runs) - 1
    if rounding == "gpu-up":
        assert 0 <= deviation <= boundaries * page
        # every byte of a GPU expert is in a GPU range
        for i, gpu in enumerate(on_gpu):
            if gpu:
                assert gpu_bytes(ranges, (i + 1) * slab) - gpu_bytes(
                    ranges, i * slab
                ) == slab
    else:
        assert -boundaries * page <= deviation <= 0


@pytest.mark.parametrize("rounding", ["gpu-up", "gpu-down"])
def test_align_runs_run_shorter_than_a_page_collapses(rounding):
    page, slab = 65536, 1024
    runs = expert_runs([False] * 10 + [True] + [False] * 100, slab)
    ranges = align_runs(runs, page, rounding)
    if rounding == "gpu-up":
        assert ranges == [
            PlacedRange(0, page, True),
            PlacedRange(page, 2 * page, False),
        ]
    else:
        assert ranges == [PlacedRange(0, 2 * page, False)]


def test_align_runs_page_multiple_slabs_are_exact():
    page = 65536
    on_gpu = [True, False, True, True]
    for rounding in ("gpu-up", "gpu-down"):
        ranges = align_runs(expert_runs(on_gpu, 2 * page), page, rounding)
        assert ranges == [
            PlacedRange(0, 2 * page, True),
            PlacedRange(2 * page, 4 * page, False),
            PlacedRange(4 * page, 8 * page, True),
        ]


def test_align_runs_random_invariants():
    rng = random.Random(0)
    for _ in range(500):
        page = rng.choice([4096, 65536, 2 << 20])
        slab = rng.randint(1, 3 * page)
        on_gpu = [rng.random() < 0.3 for _ in range(rng.randint(1, 64))]
        for rounding in ("gpu-up", "gpu-down"):
            ranges = align_runs(expert_runs(on_gpu, slab), page, rounding)
            assert ranges[0].begin == 0
            assert all(a.end == b.begin for a, b in zip(ranges, ranges[1:]))
            assert all(r.end > r.begin and r.end % page == 0 for r in ranges)
            delta = gpu_bytes(ranges, len(on_gpu) * slab) - sum(on_gpu) * slab
            assert delta >= 0 if rounding == "gpu-up" else delta <= 0


def test_dense_check_accepts_expert_major_layouts_only():
    # placement copies a tensor into one expert-major block, keeping strides
    import torch

    from vllm.model_executor.offloader.placed_experts import _is_dense

    t = torch.empty(4, 6, 8)
    assert _is_dense(t)
    assert _is_dense(t.mT)  # swizzled kernels hand back transposed views
    assert not _is_dense(t[:, :3])  # strided slice leaves gaps
    assert not _is_dense(torch.empty(6, 8).expand(4, 6, 8))  # aliases
