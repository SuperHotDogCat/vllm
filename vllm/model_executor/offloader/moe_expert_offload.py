# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Count-based MoE expert offload for UVA offloading.

Keeps the most-routed experts of every MoE layer in GPU memory and the rest in
CPU memory, both in one tensor per weight that the GPU reads in place.
"""

from collections.abc import Callable

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.model_executor.offloader import numa_memory
from vllm.model_executor.offloader.moe_placement import (
    ExpertCounts,
    PlacementPolicy,
    gpu_hit_rate,
    num_gpu_experts,
    parse_expert_counts,
    select_gpu_experts,
)
from vllm.utils.mem_utils import format_gib

logger = init_logger(__name__)


class MoeExpertOffload:
    """Places expert weights at model construction, before checkpoint load:
    `place` per decoder layer, then `finalize` once weights are processed."""

    def __init__(
        self,
        counts_path: str,
        policy: PlacementPolicy,
        cpu_offload_bytes: int,
        targets: Callable[[str], bool],
    ):
        self.counts_path = counts_path
        self.counts: ExpertCounts = parse_expert_counts(counts_path)
        self.policy = policy
        self.cpu_offload_bytes = cpu_offload_bytes
        self.targets = targets
        self.gpu_experts: dict[int, frozenset[int]] | None = None
        self.layout: tuple | None = None
        self.nodes: numa_memory.NumaNodes | None = None
        self.layers: dict[int, tuple[nn.Module, str, list[bool]]] = {}

    def place(self, module: nn.Module, prefix: str = "") -> None:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

        for name, m in module.named_modules():
            if isinstance(m, RoutedExperts):
                self._place_layer(m, f"{prefix}{name}")

    def _expert_params(self, experts: nn.Module, path: str) -> dict[str, nn.Parameter]:
        """Expert-major weights large enough to place per expert (scales and
        biases smaller than a page stay in GPU memory)."""
        from vllm.model_executor.utils import kernel_parameters

        local = experts.local_num_experts
        slots = (local, local + experts.expert_map_manager.num_fused_shared_experts)
        return {
            name: p
            for name, p in kernel_parameters(experts).items()
            if p.dim() > 0
            and p.shape[0] in slots
            and (slab := numa_memory.expert_slab_bytes(p)) is not None
            and slab >= numa_memory.PAGE_SIZE
            and self.targets(f"{path}.{name}")
        }

    def _slot_expert_ids(self, experts: nn.Module, num_slots: int) -> list[int | None]:
        """Global expert id of each local slot; None for fused shared experts,
        which every token uses and which therefore stay in GPU memory."""
        expert_map = experts.expert_map
        ids: list[int | None] = list(range(experts.local_num_experts))
        if expert_map is not None:
            for global_id, local_id in enumerate(expert_map.tolist()):
                if local_id >= 0:
                    ids[local_id] = global_id
        return ids + [None] * (num_slots - len(ids))

    def _plan(self, experts: nn.Module, params: dict[str, nn.Parameter]) -> None:
        num_experts = experts.moe_config.num_logical_experts
        for layer, layer_counts in self.counts.items():
            if bad := [e for e in layer_counts if e >= num_experts]:
                raise ValueError(
                    f"{self.counts_path}: layer {layer} expert ids {bad} >= "
                    f"the model's {num_experts} experts"
                )
        num_slots = max(p.shape[0] for p in params.values())
        local_ids = [
            e for e in self._slot_expert_ids(experts, num_slots) if e is not None
        ]
        expert_bytes = sum(
            numa_memory.expert_slab_bytes(p) or 0 for p in params.values()
        )
        num_gpu = num_gpu_experts(
            len(self.counts) * len(local_ids), expert_bytes, self.cpu_offload_bytes
        )
        self.gpu_experts = select_gpu_experts(
            self.counts, local_ids, num_gpu, self.policy
        )
        assert self.nodes is not None
        logger.info(
            "MoE expert offload: %s policy keeps %d of %d (layer, expert) pairs "
            "in GPU memory (NUMA node %d), the rest on NUMA node %d; %s B per "
            "expert over %s",
            self.policy,
            num_gpu,
            len(self.counts) * len(local_ids),
            self.nodes.gpu,
            self.nodes.cpu,
            expert_bytes,
            sorted(params),
        )

    def _place_layer(self, experts: nn.Module, path: str) -> None:
        from vllm.model_executor.models.utils import extract_layer_index

        layer = extract_layer_index(experts.layer_name)
        if layer not in self.counts:
            raise ValueError(
                f"{self.counts_path} has no layer {layer} ({experts.layer_name}). "
                "Layer ids are transformer block indices, as in "
                "--enable-return-routed-experts, not indices among MoE layers."
            )
        if self.nodes is None:
            device = torch.accelerator.current_device_index()
            self.nodes = numa_memory.detect_numa_nodes(device)
        params = self._expert_params(experts, path)
        if not params:
            raise ValueError(
                f"{experts.layer_name}: no expert weight to place: each is smaller "
                f"than a page ({numa_memory.PAGE_SIZE} B) or not selected by "
                "--cpu-offload-params"
            )
        if meta := [name for name, p in params.items() if p.is_meta]:
            raise ValueError(
                f"{experts.layer_name}: MoE expert offload does not support "
                f"online quantization (weights {meta} are created after loading)"
            )
        layout = tuple(
            (name, tuple(p.shape), p.stride(), p.dtype) for name, p in params.items()
        )
        if self.gpu_experts is None:
            self._plan(experts, params)
            self.layout = layout
        elif layout != self.layout:
            raise ValueError(
                f"{experts.layer_name}: MoE expert offload needs every MoE layer "
                f"to have the same expert weights, got {layout} != {self.layout}"
            )
        assert self.gpu_experts is not None and self.nodes is not None
        gpu = self.gpu_experts[layer]
        num_slots = max(p.shape[0] for p in params.values())
        slot_ids = self._slot_expert_ids(experts, num_slots)
        on_gpu = [e is None or e in gpu for e in slot_ids]
        for p in params.values():
            # Uninitialized like `p` (zero-filled); loading writes every expert.
            p.data = numa_memory.alloc_placed(
                p.shape, p.stride(), p.dtype, on_gpu, self.nodes, p.device.index
            )
            p._vllm_is_uva_offloaded = True
        self.layers[layer] = (experts, path, on_gpu)

    def finalize(self) -> None:
        """Check, after weight processing, that every layer of the counts file
        was placed and all expert memory is where the placement says."""
        if missing := sorted(set(self.counts) - set(self.layers)):
            raise ValueError(
                f"{self.counts_path} counts layers {missing} that are not MoE "
                f"layers of this model (MoE layers: {sorted(self.layers)}). Layer "
                "ids are transformer block indices."
            )
        assert self.gpu_experts is not None
        totals = {"gpu": 0, "cpu": 0, "moved": 0, "requested": 0}
        lines = []
        for layer, (experts, path, on_gpu) in sorted(self.layers.items()):
            gpu_bytes = cpu_bytes = 0
            for name, p in self._expert_params(experts, path).items():
                if not numa_memory.is_placed(p):
                    method = type(experts.quant_method).__name__
                    raise RuntimeError(
                        f"{experts.layer_name}.{name} is not in placed memory "
                        f"after weight processing: {method} allocated it anew, so "
                        "the expert placement does not apply to it. MoE expert "
                        "offload does not support this quantization method or MoE "
                        "backend; try another --moe-backend or drop "
                        "--cpu-offload-moe-counts."
                    )
                totals["moved"] += numa_memory.rebind(p)
                numa_memory.register(p)
                res = numa_memory.residency(p)
                if res.misplaced:
                    raise RuntimeError(
                        f"{experts.layer_name}.{name}: {res.misplaced} of "
                        f"{res.pages} pages are not on their placed NUMA node "
                        f"(byte offset, expected, actual): {res.samples}"
                    )
                nbytes = p.numel() * p.element_size()
                gpu_bytes += res.gpu_bytes
                cpu_bytes += nbytes - res.gpu_bytes
                slab = numa_memory.expert_slab_bytes(p) or 0
                totals["requested"] += slab * sum(on_gpu)
            totals["gpu"] += gpu_bytes
            totals["cpu"] += cpu_bytes
            logger.debug(
                "MoE expert offload layer %d GPU experts: %s",
                layer,
                sorted(self.gpu_experts[layer]),
            )
            lines.append(
                f"  layer {layer}: {len(self.gpu_experts[layer])} experts in GPU "
                f"memory, {format_gib(gpu_bytes)} GiB GPU / "
                f"{format_gib(cpu_bytes)} GiB CPU"
            )
        hit_rate = gpu_hit_rate(self.counts, self.gpu_experts)
        logger.info(
            "MoE expert offload placed %s GiB in GPU memory and %s GiB in CPU "
            "memory; weighted GPU hit rate %s; placement granularity %d B (UVM "
            "block), shared blocks go to the GPU (GPU bytes %+d vs. requested); %d "
            "runs re-bound after weight processing; all expert memory verified.\n%s",
            format_gib(totals["gpu"]),
            format_gib(totals["cpu"]),
            "n/a" if hit_rate is None else f"{hit_rate:.4f}",
            numa_memory.GRANULARITY,
            totals["gpu"] - totals["requested"],
            totals["moved"],
            "\n".join(lines),
        )
