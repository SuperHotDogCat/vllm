# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Placement of routed MoE experts selected by routing counts.

Per GPU, the most-routed experts within the budget are served from GPU memory
and the rest from CPU memory in place, inside each expert tensor
(`numa_memory`), so MoE kernels run unchanged.
"""

import weakref
from collections.abc import Generator
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn

from vllm.config import get_current_vllm_config
from vllm.config.offload import MoEPlacementOffloadConfig
from vllm.logger import init_logger
from vllm.model_executor.offloader import moe_placement, numa_memory
from vllm.model_executor.offloader.base import BaseOffloader
from vllm.utils.mem_utils import format_gib

logger = init_logger(__name__)


@dataclass(frozen=True)
class _Plan:
    """Placement for the MoE layers of this rank, fixed at the first one."""

    gpu_experts: dict[int, frozenset[int]]
    experts: tuple[int, ...]  # global ids of the routed experts on this rank
    expert_bytes: int


@dataclass
class _PlacedLayer:
    layer: int
    module: weakref.ref
    params: dict[str, weakref.ref]
    on_gpu: tuple[bool, ...]
    nodes: numa_memory.NumaNodes
    gpu_bytes: int = 0  # requested
    cpu_bytes: int = 0
    effective_gpu_bytes: int = 0  # after page rounding
    boundaries: int = 0  # GPU/CPU boundaries not on a page boundary


class ExpertPlacementOffloader(BaseOffloader):
    """Places routed expert weights per expert, from routing counts."""

    def __init__(self, config: MoEPlacementOffloadConfig):
        assert config.counts is not None
        self.counts_path = config.counts
        self.counts = moe_placement.load_expert_counts(self.counts_path)
        self.policy = config.policy
        self.cpu_bytes = int(config.cpu_offload_gb * 1024**3)
        self.gpu_experts = config.gpu_experts
        self.plan: _Plan | None = None
        self.layers: dict[int, _PlacedLayer] = {}

    def wrap_modules(
        self,
        modules_generator: Generator[nn.Module, None, None],
        prefix: str = "",
    ) -> list[nn.Module]:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

        modules = []
        for module in modules_generator:
            for sub in module.modules():
                if isinstance(sub, RoutedExperts):
                    self._place(sub)
            modules.append(module)
        torch.accelerator.empty_cache()  # return the pre-placement blocks
        return modules

    def _make_plan(self, local_experts: list[int], expert_bytes: int) -> _Plan:
        vllm_config = get_current_vllm_config()
        start, end = vllm_config.model_config.get_layers_start_end_indices(
            vllm_config.parallel_config
        )
        layers = sorted(layer for layer in self.counts if start <= layer < end)
        pairs = len(layers) * len(local_experts)
        num_gpu = (
            moe_placement.num_gpu_experts(pairs, expert_bytes, self.cpu_bytes)
            if self.gpu_experts is None
            else min(self.gpu_experts, pairs)
        )
        gpu_experts = moe_placement.select_gpu_experts(
            self.counts, layers, local_experts, num_gpu, self.policy
        )
        return _Plan(gpu_experts, tuple(local_experts), expert_bytes)

    def _place(self, routed) -> None:
        from vllm.model_executor.layers.fused_moe.expert_substitution import (
            SubstitutedRoutedExperts,
        )
        from vllm.model_executor.models.utils import extract_layer_index

        name = routed.layer_name
        if isinstance(routed, SubstitutedRoutedExperts):
            raise NotImplementedError(
                f"{name}: --cpu-offload-moe-counts does not support models with "
                "substituted experts"
            )
        if routed.moe_config.moe_parallel_config.enable_eplb:
            raise NotImplementedError(
                "--cpu-offload-moe-counts cannot be combined with --enable-eplb: "
                "EPLB moves expert weights between slots at runtime"
            )
        layer = extract_layer_index(name)
        num_layers = (
            get_current_vllm_config().model_config.get_total_num_hidden_layers()
        )
        if layer in self.layers or layer >= num_layers:
            logger.warning(
                "%s is not a decoder layer of the target model (e.g. a draft or MTP "
                "layer): its experts stay in GPU memory",
                name,
            )
            return
        num_logical = routed.moe_config.num_logical_experts
        local_to_global = list(range(routed.local_num_experts))
        if routed.expert_map is not None:
            for g, local in enumerate(routed.expert_map.tolist()):
                if local >= 0:
                    local_to_global[local] = g
        params = {
            n: p
            for n, p in routed.named_parameters(recurse=False)
            if p.dim() >= 2
            and p.shape[0] == routed.local_num_experts
            and p[0].numel() * p.element_size() >= numa_memory.PAGE_SIZE
        }
        if not params:
            raise NotImplementedError(f"{name}: no expert tensor of at least a page")
        meta = [n for n, p in params.items() if p.is_meta]
        if meta:
            raise NotImplementedError(
                f"{name}: --cpu-offload-moe-counts does not support online "
                f"quantization (meta weights {meta})"
            )
        expert_bytes = sum(p[0].numel() * p.element_size() for p in params.values())
        routed_ids = [g for g in local_to_global if g < num_logical]
        if self.plan is None:
            moe_placement.check_expert_ids(self.counts, num_logical, self.counts_path)
            self.plan = self._make_plan(routed_ids, expert_bytes)
        if layer not in self.plan.gpu_experts:
            raise ValueError(
                f"{self.counts_path}: MoE layer {layer} ({name}) has no counts; "
                "layer ids must be absolute decoder block indices"
            )
        if (tuple(routed_ids), expert_bytes) != (
            self.plan.experts,
            self.plan.expert_bytes,
        ):
            raise NotImplementedError(
                f"{name}: --cpu-offload-moe-counts needs the same experts and expert "
                "size in every MoE layer"
            )
        gpu = self.plan.gpu_experts[layer]
        # Fused shared experts (ids >= num_logical) serve every token.
        on_gpu = tuple(g >= num_logical or g in gpu for g in local_to_global)
        device = next(iter(params.values())).device.index
        nodes = numa_memory.device_numa_nodes(device)
        placed = _PlacedLayer(layer, weakref.ref(routed), {}, on_gpu, nodes)
        for n, p in params.items():
            p.data = numa_memory.place_experts(p.data, on_gpu, nodes)
            # Read by `replace_parameter` (a grown result keeps the placement)
            # and by the Triton MoE kernels (group tokens per expert).
            p._vllm_reoffload = partial(
                numa_memory.place_experts, on_gpu=on_gpu, nodes=nodes
            )
            p._vllm_is_uva_offloaded = True
            placed.params[n] = weakref.ref(p)
        self.layers[layer] = placed

    def post_init(self):
        if self.plan is None:
            raise ValueError(
                "--cpu-offload-moe-counts is set but the model has no routed MoE "
                "layers built through the offloader"
            )
        missing = sorted(set(self.plan.gpu_experts) - set(self.layers))
        if missing:
            raise ValueError(
                f"{self.counts_path}: layers {missing} are not MoE layers of this "
                f"model (MoE layers: {sorted(self.layers)})"
            )
        for placed in self.layers.values():
            module = placed.module()
            assert module is not None
            for n, ref in placed.params.items():
                p = ref()
                if p is None or getattr(module, n, None) is not p:
                    raise RuntimeError(
                        f"layer {placed.layer}: {type(module.quant_method).__name__} "
                        f"replaced expert weight {n!r} with a new parameter, which "
                        "--cpu-offload-moe-counts cannot keep placed"
                    )
                if not numa_memory.is_placed(p.data, placed.on_gpu, placed.nodes):
                    raise RuntimeError(
                        f"layer {placed.layer}: {type(module.quant_method).__name__} "
                        f"moved expert weight {n!r} out of its placed memory layout"
                    )
                slab = p.data[0].numel() * p.data.element_size()
                gpu = sum(placed.on_gpu)
                placed.gpu_bytes += gpu * slab
                placed.cpu_bytes += (len(placed.on_gpu) - gpu) * slab
                placed.effective_gpu_bytes += numa_memory.effective_gpu_bytes(
                    p.data, placed.nodes
                )
                if slab % numa_memory.PAGE_SIZE:
                    placed.boundaries += sum(
                        a != b for a, b in zip(placed.on_gpu, placed.on_gpu[1:])
                    )
            self._check_unplaced(placed, module)
        report = self.residency()
        self._log_placement(report)
        if not report.ok:
            raise RuntimeError(
                f"placed expert memory is not where it was bound: {report}"
            )

    @staticmethod
    def _check_unplaced(placed: _PlacedLayer, module: nn.Module) -> None:
        """Fail on expert-major kernel weights a quant method kept in GPU memory."""
        tensors = dict(module.named_parameters(recurse=False))
        tensors.update(module.named_buffers(recurse=False))
        tensors.update(
            (n, v.storage.data)
            for n, v in vars(module).items()
            if isinstance(
                getattr(getattr(v, "storage", None), "data", None), torch.Tensor
            )
        )
        for n, t in tensors.items():
            if (
                t is not None
                and t.dim() >= 2
                and t.shape[0] == module.local_num_experts
                and t[0].numel() * t.element_size() >= numa_memory.PAGE_SIZE
                and not numa_memory.is_placed(t, placed.on_gpu, placed.nodes)
            ):
                raise RuntimeError(
                    f"layer {placed.layer}: {type(module.quant_method).__name__} keeps "
                    f"expert-major tensor {n!r} {tuple(t.shape)} in GPU memory, "
                    "which --cpu-offload-moe-counts cannot place"
                )

    def _log_placement(self, report: numa_memory.ResidencyReport) -> None:
        assert self.plan is not None
        layers = sorted(self.layers.items())
        hits = total = 0.0
        per_layer = []
        for layer, placed in layers:
            counts = self.counts.get(layer, {})
            gpu = self.plan.gpu_experts[layer]
            hits += sum(counts.get(e, 0.0) for e in gpu)
            total += sum(counts.values())
            rate = moe_placement.gpu_hit_rate(counts, gpu)
            per_layer.append(
                f"{layer}:{len(gpu)}/{len(placed.on_gpu)}"
                + ("" if rate is None else f"@{rate:.3f}")
            )
            logger.debug("MoE placement layer %d GPU experts: %s", layer, sorted(gpu))
        requested = sum(p.gpu_bytes for _, p in layers)
        effective = sum(p.effective_gpu_bytes for _, p in layers)
        logger.info(
            "MoE expert placement from %s (%s policy, %s): "
            "%s GiB of experts on GPU, %s GiB on CPU, weighted GPU hit rate %s. "
            "Backend numa (driver NUMA mode, ATS): page %d KiB, boundary pages to "
            "GPU, %d unaligned boundaries, effective GPU bytes %+d vs requested, "
            "%s GiB resident on the GPU node. Per layer GPU/all@hit rate: %s",
            self.counts_path,
            self.policy,
            f"cpu_offload_gb={format_gib(self.cpu_bytes)} GiB"
            if self.gpu_experts is None
            else f"gpu_experts={self.gpu_experts}",
            format_gib(requested),
            format_gib(sum(p.cpu_bytes for _, p in layers)),
            "n/a" if not total else f"{hits / total:.4f}",
            numa_memory.PAGE_SIZE // 1024,
            sum(p.boundaries for _, p in layers),
            effective - requested,
            format_gib(report.gpu_node_bytes),
            " ".join(per_layer),
        )

    def residency(self) -> numa_memory.ResidencyReport:
        """Check every page of the placed expert weights against its binding;
        also callable after serving, when the driver may have moved pages."""
        tensors = [
            p.data
            for placed in self.layers.values()
            for ref in placed.params.values()
            if (p := ref()) is not None
        ]
        gpu = {placed.nodes.gpu for placed in self.layers.values()}
        assert len(gpu) <= 1
        return numa_memory.residency(tensors, gpu.pop() if gpu else -1)
