# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Count-based MoE expert placement: which experts stay in GPU memory and how
expert boundaries snap to pages."""

import json

import pytest

from vllm.model_executor.offloader.moe_placement import (
    Run,
    gpu_hit_rate,
    num_gpu_experts,
    page_aligned_runs,
    parse_expert_counts,
    select_gpu_experts,
)

pytestmark = pytest.mark.skip_global_cleanup

COUNTS = {0: {0: 5.0, 1: 9.0, 3: 1.0}, 2: {1: 9.0, 2: 7.0}, 5: {}}


def _write(tmp_path, obj) -> str:
    path = tmp_path / "counts.json"
    path.write_text(json.dumps(obj))
    return str(path)


def test_parse_accepts_string_ids_and_absent_experts(tmp_path):
    path = _write(tmp_path, {"0": {"0": 5, "1": 9, "3": 1}, "2": {"1": 9, "2": 7.0}})
    assert parse_expert_counts(path) == {0: COUNTS[0], 2: COUNTS[2]}


@pytest.mark.parametrize(
    ("obj", "match"),
    [
        ({}, "non-empty"),
        ([1], "non-empty"),
        ({"x": {}}, "layer id 'x'"),
        ({"-1": {}}, "layer id '-1'"),
        ({"0": [1]}, "layer 0"),
        ({"0": {"a": 1}}, "expert id 'a'"),
        ({"0": {"1": -2}}, "count -2"),
        ({"0": {"1": True}}, "count True"),
        ({"0": {"1": "3"}}, "count '3'"),
    ],
)
def test_parse_rejects_malformed_counts_naming_the_entry(tmp_path, obj, match):
    with pytest.raises(ValueError, match=match):
        parse_expert_counts(_write(tmp_path, obj))


def test_budget_offloads_at_least_the_requested_bytes():
    assert num_gpu_experts(num_pairs=12, expert_bytes=10, cpu_bytes=25) == 9
    assert num_gpu_experts(num_pairs=12, expert_bytes=10, cpu_bytes=30) == 9
    assert num_gpu_experts(num_pairs=2, expert_bytes=10, cpu_bytes=1000) == 0


def test_global_policy_takes_hottest_pairs_ties_to_lower_layer_then_expert():
    # Pairs by count: (0,1)=9 (2,1)=9 (2,2)=7 (0,0)=5 (0,3)=1, then zeros in
    # (layer, expert) order: (0,2) (2,0) (2,3) (5,0) ...
    gpu = select_gpu_experts(COUNTS, range(4), num_gpu=7, policy="global")
    assert gpu == {0: {0, 1, 2, 3}, 2: {0, 1, 2}, 5: set()}
    assert gpu_hit_rate(COUNTS, gpu) == 1.0


def test_per_layer_policy_keeps_k_per_layer_and_leaves_remainder_unused():
    gpu = select_gpu_experts(COUNTS, range(4), num_gpu=7, policy="per-layer")
    assert gpu == {0: {0, 1}, 2: {1, 2}, 5: {0, 1}}
    assert gpu_hit_rate(COUNTS, gpu) == pytest.approx(30 / 31)


def test_selection_is_limited_to_this_ranks_experts():
    gpu = select_gpu_experts(COUNTS, [2, 3], num_gpu=2, policy="global")
    assert gpu == {0: {3}, 2: {2}, 5: set()}


def _check_invariants(runs, num_experts, slab, page):
    mapped = -(-num_experts * slab // page) * page
    assert runs[0].begin == 0 and runs[-1].end == mapped
    for a, b in zip(runs, runs[1:]):
        assert a.end == b.begin and a.on_gpu != b.on_gpu
    for r in runs:
        assert r.begin % page == 0 and r.end % page == 0 and r.end > r.begin


@pytest.mark.parametrize("page", [4096, 65536])
@pytest.mark.parametrize("slab", [3 * 2**20, 6_291_456 + 4096, 8_294_400, 1000])
def test_runs_are_page_aligned_and_cover_gpu_experts(page, slab):
    on_gpu = [True, False, False, True, True, False, True, False]
    runs = page_aligned_runs(on_gpu, slab, page)
    _check_invariants(runs, len(on_gpu), slab, page)
    for i, gpu in enumerate(on_gpu):
        if gpu:  # shared pages go to the GPU: every GPU expert is fully covered
            assert any(
                r.on_gpu and r.begin <= i * slab and (i + 1) * slab <= r.end
                for r in runs
            )


def test_page_multiple_slabs_place_exactly():
    page = 65536
    assert page_aligned_runs([True, False, True], 2 * page, page) == [
        Run(0, 2 * page, True),
        Run(2 * page, 4 * page, False),
        Run(4 * page, 6 * page, True),
    ]


def test_cpu_expert_shorter_than_a_page_collapses_into_gpu_neighbours():
    page = 65536
    runs = page_aligned_runs([True, False, True], 1000, page)
    assert runs == [Run(0, page, True)]


def test_uniform_placement_is_one_run():
    assert page_aligned_runs([False] * 5, 3000, 4096) == [Run(0, 16384, False)]
