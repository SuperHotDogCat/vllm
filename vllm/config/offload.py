# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for model weight offloading."""

import os
import warnings
from typing import Literal

from pydantic import Field, model_validator

from vllm.config.utils import config

OffloadBackend = Literal["auto", "uva", "prefetch"]


@config
class UVAOffloadConfig:
    """Configuration for UVA (Unified Virtual Addressing) CPU offloading.

    Uses zero-copy access from CPU-pinned memory. Simple but requires
    fast CPU-GPU interconnect.
    """

    cpu_offload_gb: float = Field(default=0, ge=0)
    """The space in GiB to offload to CPU, per GPU. Default is 0, which means
    no offloading. Intuitively, this argument can be seen as a virtual way to
    increase the GPU memory size. For example, if you have one 24 GB GPU and
    set this to 10, virtually you can think of it as a 34 GB GPU. Then you can
    load a 13B model with BF16 weight, which requires at least 26GB GPU memory.
    Note that this requires fast CPU-GPU interconnect, as part of the model is
    loaded from CPU memory to GPU memory on the fly in each model forward pass.
    This uses UVA (Unified Virtual Addressing) for zero-copy access.
    """

    cpu_offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for CPU offloading.
    Unmatched parameters are not offloaded. If this set is empty, parameters
    are offloaded non-selectively until the memory limit defined by
    `cpu_offload_gb` is reached.
    Examples:
        - For parameter name "mlp.experts.w2_weight":
            - "experts" or "experts.w2_weight" will match.
            - "expert" or "w2" will NOT match (must be exact segments).
    This allows distinguishing parameters like "w2_weight" and "w2_weight_scale".
    """


@config
class PrefetchOffloadConfig:
    """Configuration for prefetch-based CPU offloading.

    Groups layers and uses async H2D prefetch to hide transfer latency.
    """

    offload_group_size: int = Field(default=0, ge=0)
    """Group every N layers together. Offload last `offload_num_in_group`
    layers of each group. Default is 0 (disabled).
    Example: group_size=8, num_in_group=2 offloads layers 6,7,14,15,22,23,...
    Unlike cpu_offload_gb, this uses explicit async prefetching to hide transfer
    latency.
    """

    offload_num_in_group: int = Field(default=1, ge=1)
    """Number of layers to offload per group.
    Must be <= offload_group_size. Default is 1."""

    offload_prefetch_step: int = Field(default=1, ge=0)
    """Number of layers to prefetch ahead.
    Higher values hide more latency but use more GPU memory. Default is 1."""

    offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for prefetch offloading.
    Unmatched parameters are not offloaded. If this set is empty, ALL
    parameters of each offloaded layer are offloaded.
    Uses segment matching: "w13_weight" matches "mlp.experts.w13_weight"
    but not "mlp.experts.w13_weight_scale".
    """


@config
class MoEOffloadConfig:
    """Configuration for count-based MoE expert offloading on coherent CPU+GPU
    systems (e.g. GH200). The hottest experts stay in GPU memory; the rest are
    read by the GPU kernels in place from CPU memory, without copies.
    """

    moe_offload_counts: str | None = None
    """Path to routing statistics JSON `{layer_id: {expert_id: count}}`. Its
    presence enables MoE expert offloading. `layer_id` is the absolute decoder
    block index (N in `model.layers.N`), `expert_id` the global expert id of
    the checkpoint, as reported by `--enable-return-routed-experts`. Experts
    missing from a layer count 0; every MoE layer must be present."""

    moe_offload_gpu_experts: int | None = Field(default=None, ge=0)
    """Number of (layer, expert) pairs kept in GPU memory, per GPU."""

    moe_offload_gpu_experts_per_layer: int | None = Field(default=None, ge=0)
    """Number of experts kept in GPU memory in every MoE layer, per GPU.
    Implies `moe_offload_policy=per-layer`."""

    moe_offload_gpu_budget_gib: float | None = Field(default=None, ge=0)
    """GPU memory budget for expert weights in GiB, per GPU, converted to a
    number of experts with the real per-expert size."""

    moe_offload_policy: Literal["global", "per-layer"] = "global"
    """`global`: the hottest (layer, expert) pairs over all layers.
    `per-layer`: the same number of hottest experts in every layer."""

    moe_offload_memory: Literal["auto", "numa", "egm"] = "auto"
    """How mixed GPU/CPU expert tensors are built. `numa`: mmap + mbind to the
    GPU and CPU NUMA nodes (page granularity; needs the driver's NUMA mode and
    ATS). `egm`: CUDA VMM with host-NUMA allocations (2 MiB granularity).
    `auto`: `numa` when available, else `egm`."""

    moe_offload_numa_rounding: Literal["gpu-up", "gpu-down"] = "gpu-up"
    """Which side gets a memory page shared by a GPU and a CPU expert:
    `gpu-up` the GPU (hot experts fully in HBM, may exceed the budget by one
    page per boundary), `gpu-down` the CPU (the budget is a hard bound)."""

    @model_validator(mode="after")
    def validate_moe_offload_config(self) -> "MoEOffloadConfig":
        budgets = [
            self.moe_offload_gpu_experts,
            self.moe_offload_gpu_experts_per_layer,
            self.moe_offload_gpu_budget_gib,
        ]
        num_budgets = sum(b is not None for b in budgets)
        if self.moe_offload_counts is None:
            if num_budgets:
                raise ValueError("MoE offload budgets need --moe-offload-counts")
            return self
        if num_budgets != 1:
            raise ValueError(
                "--moe-offload-counts needs exactly one of "
                "--moe-offload-gpu-experts, --moe-offload-gpu-experts-per-layer "
                "and --moe-offload-gpu-budget-gib"
            )
        if not os.path.isfile(self.moe_offload_counts):
            raise ValueError(
                f"--moe-offload-counts {self.moe_offload_counts!r} is not a file"
            )
        return self

    @property
    def enabled(self) -> bool:
        return self.moe_offload_counts is not None


@config
class OffloadConfig:
    """Configuration for model weight offloading to reduce GPU memory usage."""

    offload_backend: OffloadBackend = "auto"
    """The backend for weight offloading. Options:
    - "auto": Selects based on which sub-config has non-default values
      (prefetch if offload_group_size > 0, uva if cpu_offload_gb > 0).
    - "uva": UVA (Unified Virtual Addressing) zero-copy offloading.
    - "prefetch": Async prefetch with group-based layer offloading.
    """

    uva: UVAOffloadConfig = Field(default_factory=UVAOffloadConfig)
    """Parameters for UVA offloading backend."""

    prefetch: PrefetchOffloadConfig = Field(default_factory=PrefetchOffloadConfig)
    """Parameters for prefetch offloading backend."""

    moe: MoEOffloadConfig = Field(default_factory=MoEOffloadConfig)
    """Parameters for count-based MoE expert offloading."""

    @model_validator(mode="after")
    def validate_offload_config(self) -> "OffloadConfig":
        """Validate offload configuration constraints."""
        if self.offload_backend == "prefetch" or self.prefetch.offload_group_size > 0:
            if self.prefetch.offload_num_in_group > self.prefetch.offload_group_size:
                raise ValueError(
                    f"offload_num_in_group ({self.prefetch.offload_num_in_group})"
                    f" must be <= offload_group_size"
                    f" ({self.prefetch.offload_group_size})"
                )
            if self.prefetch.offload_prefetch_step < 1:
                raise ValueError(
                    f"offload_prefetch_step"
                    f" ({self.prefetch.offload_prefetch_step})"
                    f" must be >= 1 when prefetch offloading is enabled"
                    f" (offload_group_size > 0)"
                )

        if self.moe.enabled and (
            self.offload_backend == "prefetch" or self.prefetch.offload_group_size > 0
        ):
            raise ValueError(
                "--moe-offload-counts cannot be combined with prefetch offloading "
                "(--offload-group-size / --offload-backend prefetch)"
            )

        # Warn if both backends have non-default values
        uva_active = self.uva.cpu_offload_gb > 0
        prefetch_active = self.prefetch.offload_group_size > 0
        if self.offload_backend == "uva" and prefetch_active:
            warnings.warn(
                "Prefetch offload fields are set but offload_backend='uva'. "
                "Prefetch settings will be ignored.",
                stacklevel=2,
            )
        elif self.offload_backend == "prefetch" and uva_active:
            warnings.warn(
                "UVA offload fields are set but offload_backend='prefetch'. "
                "UVA settings will be ignored.",
                stacklevel=2,
            )
        elif self.offload_backend == "auto" and uva_active and prefetch_active:
            warnings.warn(
                "Both UVA and prefetch offload fields are set with "
                "offload_backend='auto'. Prefetch backend will be selected. "
                "Set offload_backend explicitly to suppress this warning.",
                stacklevel=2,
            )
        return self

    def compute_hash(self) -> str:
        """Provide a hash that uniquely identifies all the offload configs.

        All fields are included because PrefetchOffloader patches module
        forwards and inserts custom ops (wait_prefetch, start_prefetch)
        into the computation graph. Changing any offload setting can
        alter which layers are hooked and how prefetch indices are
        computed, so the compilation cache must distinguish them.
        """
        from vllm.config.utils import get_hash_factors, hash_factors

        factors = get_hash_factors(self, ignored_factors=set())
        hash_str = hash_factors(factors)
        return hash_str
