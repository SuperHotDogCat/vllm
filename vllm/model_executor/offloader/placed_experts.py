# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Count-based MoE expert offloading for coherent CPU+GPU systems (GH200).

Each expert weight tensor `(E, ...)` stays one contiguous CUDA tensor, but
every expert slab is backed by GPU HBM or CPU memory according to routing
counts (`--moe-offload-counts`). GPU kernels read CPU-resident experts in
place over NVLink-C2C. Placement happens when `RoutedExperts` creates its
weights, before checkpoint loading, and again for tensors a quantization
method converts after loading.

Public interface: `place_routed_experts`, `expert_placement_context`,
`finalize_expert_placement`, `expert_placement_report`,
`expert_placement_snapshot`, `placed_memory_stats`.
"""

import ctypes
import os
import platform
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from vllm.config import MoEOffloadConfig, VllmConfig, get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.offloader.expert_placement import (
    PlacedRange,
    align_runs,
    expert_runs,
    gpu_bytes,
    load_expert_counts,
    select_gpu_experts,
)
from vllm.utils.mem_utils import format_gib

logger = init_logger(__name__)

_BACKEND_IDS = {"numa": 0, "egm": 1}
# A kernel that keeps its own GPU copy of the experts grows the allocator by
# about the layer's placed bytes; tolerate small scale/workspace buffers.
_HIDDEN_COPY_FRACTION = 0.25
_HIDDEN_COPY_MIN_BYTES = 64 << 20


@dataclass(frozen=True)
class _System:
    device: int
    cpu_node: int
    gpu_node: int  # -1 when GPU memory is not a usable NUMA node
    numa_reason: str  # why numa is (not) usable


@dataclass
class _PlacedTensor:
    layer_id: int
    name: str
    storage: StorageWeakRef
    data_ptr: int
    ranges: tuple[PlacedRange, ...]
    nbytes: int  # tensor bytes, without the tail padding to the granularity
    backend: str
    granularity: int
    requested_gpu_bytes: int
    boundaries_rounded: int

    @property
    def alive(self) -> bool:
        return not self.storage.expired()

    @property
    def effective_gpu_bytes(self) -> int:
        return gpu_bytes(self.ranges, self.nbytes)


def _is_dense(t: torch.Tensor) -> bool:
    """Elements cover `[0, numel)` of the storage exactly once (any order)."""
    expected = 1
    for stride, size in sorted(
        (st, sz) for sz, st in zip(t.shape, t.stride()) if sz != 1
    ):
        if stride != expected:
            return False
        expected *= size
    return t.numel() > 0


class _DlpManagedTensorHead(ctypes.Structure):
    # Only the layout up to `deleter` matters: DLTensor (48 bytes on LP64),
    # manager_ctx, deleter.
    _fields_ = [
        ("dl_tensor", ctypes.c_byte * 48),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


_PyCapsule_New = ctypes.PYFUNCTYPE(
    ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p
)(("PyCapsule_New", ctypes.pythonapi))


def alloc_placed_tensor(
    ranges: tuple[PlacedRange, ...] | list[PlacedRange],
    device: int,
    backend: int,
    cpu_node: int,
    gpu_node: int,
) -> torch.Tensor:
    """uint8 CUDA tensor over `ranges` (see `_C.placed_alloc`), freed with its
    last reference.

    The op hands out a legacy DLPack handle: torch's DLPack import takes the
    device from the descriptor, whereas `from_blob` asks the CUDA runtime,
    which rejects pageable (mmap) memory.
    """
    handle = torch.ops._C.placed_alloc(
        ranges[-1].end,
        device,
        [r.end for r in ranges],
        [int(r.on_gpu) for r in ranges],
        backend,
        cpu_node,
        gpu_node,
    )
    try:
        capsule = _PyCapsule_New(handle, b"dltensor", None)
    except BaseException:
        _DlpManagedTensorHead.from_address(handle).deleter(handle)
        raise
    return torch.from_dlpack(capsule)


def _node_has_memory_and_no_cpus(node: int) -> bool:
    base = f"/sys/devices/system/node/node{node}"
    try:
        with open(f"{base}/cpulist") as f:
            cpus = f.read().strip()
        with open(f"{base}/meminfo") as f:
            mem_kb = next(int(ln.split()[3]) for ln in f if "MemTotal" in ln)
    except (OSError, StopIteration, ValueError):
        return False
    return not cpus and mem_kb > 0


def _detect_system(device: int) -> _System:
    gpu_node, cpu_node, pageable, ats = torch.ops._C.placed_device_numa(device)
    if cpu_node < 0:
        raise RuntimeError(
            f"MoE offload: CUDA reports no host NUMA node for GPU {device}; "
            "expert offloading needs a coherent CPU+GPU system (e.g. GH200)"
        )
    if not (pageable and ats):
        reason = f"no ATS (pageableMemoryAccess={pageable}, usesHostPageTables={ats})"
        gpu_node = -1
    elif gpu_node < 0:
        reason = "GPU memory is not a NUMA node (driver not in NUMA mode)"
    elif not _node_has_memory_and_no_cpus(gpu_node):
        reason = f"NUMA node {gpu_node} holds no GPU memory (driver in CDMM mode?)"
        gpu_node = -1
    else:
        reason = f"GPU memory is NUMA node {gpu_node}, CPU node {cpu_node}, ATS"
    return _System(device, cpu_node, gpu_node, reason)


class _PageResidency:
    """Per-page NUMA node of this process's memory, via move_pages(2)."""

    _SYSCALL = {"aarch64": 239, "x86_64": 279}

    def __init__(self) -> None:
        self._nr = self._SYSCALL.get(platform.machine())
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.syscall.restype = ctypes.c_long
        self.page = os.sysconf("SC_PAGESIZE")

    def nodes(self, begin: int, end: int) -> torch.Tensor:
        if self._nr is None:
            raise RuntimeError(f"move_pages: unsupported arch {platform.machine()}")
        out = []
        chunk = 1 << 20
        for start in range(begin, end, chunk * self.page):
            stop = min(end, start + chunk * self.page)
            pages = torch.arange(start, stop, self.page, dtype=torch.int64)
            status = torch.empty(pages.numel(), dtype=torch.int32)
            rc = self._libc.syscall(
                ctypes.c_long(self._nr),
                ctypes.c_long(0),
                ctypes.c_ulong(pages.numel()),
                ctypes.c_void_p(pages.data_ptr()),
                None,
                ctypes.c_void_p(status.data_ptr()),
                ctypes.c_int(0),
            )
            if rc != 0:
                e = ctypes.get_errno()
                raise OSError(
                    e, f"move_pages(addr=0x{start:x}, n={pages.numel()}): "
                    f"{os.strerror(e)}"
                )
            out.append(status)
        return torch.cat(out)


class _ExpertPlacer:
    """Per-process placement state: the selection (computed once, at the
    first MoE layer) and the placed tensors (weakly referenced)."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        from vllm.distributed.parallel_state import get_pp_group
        from vllm.distributed.utils import get_pp_indices

        self.cfg: MoEOffloadConfig = vllm_config.offload_config.moe
        _check_conflicts(vllm_config)
        assert self.cfg.moe_offload_counts is not None
        self.counts = load_expert_counts(self.cfg.moe_offload_counts)
        self.num_hidden_layers = (
            vllm_config.model_config.get_total_num_hidden_layers()
        )
        unknown = sorted(
            layer for layer in self.counts if layer >= self.num_hidden_layers
        )
        if unknown:
            raise ValueError(
                f"--moe-offload-counts: layer ids {unknown} >= number of decoder "
                f"layers ({self.num_hidden_layers}). Layer ids are absolute "
                "decoder block indices (N in model.layers.N)."
            )
        pp = get_pp_group()
        self.layer_range = get_pp_indices(
            self.num_hidden_layers, pp.rank_in_group, pp.world_size
        )
        self.policy = (
            "per-layer"
            if self.cfg.moe_offload_gpu_experts_per_layer is not None
            else self.cfg.moe_offload_policy
        )
        self.gpu: dict[int, frozenset[int]] | None = None
        self.layers: dict[int, tuple[str, list[int], list[bool]]] = {}
        self.placed: list[_PlacedTensor] = []
        self.kept_on_gpu: dict[tuple[int, str], int] = {}
        self.system: _System | None = None
        self._granularity: dict[str, int] = {}
        self._expert_bytes: int | None = None

    # ------------------------------------------------------------ selection
    def _local_to_global(self, layer: torch.nn.Module) -> list[int]:
        expert_map = layer.expert_map
        if expert_map is None:
            return list(range(layer.local_num_experts))
        local_to_global = [-1] * layer.local_num_experts
        for global_id, local_id in enumerate(expert_map.tolist()):
            if local_id >= 0:
                local_to_global[local_id] = global_id
        return local_to_global

    def _num_gpu_pairs(self, num_layers: int, expert_bytes: int) -> int:
        cfg = self.cfg
        if cfg.moe_offload_gpu_experts is not None:
            return cfg.moe_offload_gpu_experts
        if cfg.moe_offload_gpu_experts_per_layer is not None:
            return cfg.moe_offload_gpu_experts_per_layer * num_layers
        assert cfg.moe_offload_gpu_budget_gib is not None
        return int(cfg.moe_offload_gpu_budget_gib * 2**30 // expert_bytes)

    def _expert_param_bytes(self, layer: torch.nn.Module, num: int) -> int:
        return sum(
            p.numel() // num * p.element_size()
            for _, p in self._expert_params(layer, num)
            if self._placeable(p, num)
        )

    # ------------------------------------------------------------ placement
    @staticmethod
    def _expert_params(layer: torch.nn.Module, num: int):
        for name, p in layer.named_parameters(recurse=False):
            if p.dim() >= 2 and p.shape[0] == num and not p.is_meta:
                yield name, p

    @staticmethod
    def _expert_kernel_tensors(layer: torch.nn.Module, num: int):
        """Expert weights a kernel keeps outside `nn.Parameter`s: triton_kernels
        `Tensor`s (`.storage.data`, e.g. the SM90 MXFP4 swizzled layout)."""
        for name, v in vars(layer).items():
            data = getattr(getattr(v, "storage", None), "data", None)
            if (
                isinstance(data, torch.Tensor)
                and data.dim() >= 2
                and data.shape[0] == num
            ):
                yield name, v.storage

    def _backend(self) -> tuple[str, int]:
        """The memory backend for this process and its granularity."""
        assert self.system is not None
        memory, reason = self.cfg.moe_offload_memory, self.system.numa_reason
        numa_ok = self.system.gpu_node >= 0
        if memory == "numa" and not numa_ok:
            raise RuntimeError(f"--moe-offload-memory numa is unavailable: {reason}")
        use_numa = memory == "numa" or (memory == "auto" and numa_ok)
        backend = "numa" if use_numa else "egm"
        if backend not in self._granularity:
            self._granularity[backend] = torch.ops._C.placed_granularity(
                _BACKEND_IDS[backend], self.system.device, self.system.cpu_node
            )
            logger.info(
                "MoE offload: %s backend (--moe-offload-memory %s; %s), "
                "granularity %d bytes",
                backend, memory, reason, self._granularity[backend],
            )
        return backend, self._granularity[backend]

    def _placeable(self, p: torch.Tensor, num: int) -> bool:
        """CUDA, dense, and each expert one block of at least a granule."""
        if not (p.is_cuda and _is_dense(p)):
            return False
        if p.stride(0) * num != p.numel():  # experts not the outermost layout dim
            return False
        return p.numel() // num * p.element_size() >= self._backend()[1]

    def place_layer(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.models.utils import extract_layer_index

        if self.system is None:
            self.system = _detect_system(torch.accelerator.current_device_index())
        layer_id = extract_layer_index(layer.layer_name)
        if layer_id not in self.counts:
            if layer_id < self.num_hidden_layers:
                raise ValueError(
                    f"--moe-offload-counts has no entry for MoE layer {layer_id} "
                    f"({layer.layer_name}); every MoE layer must be listed"
                )
            logger.warning_once(
                "MoE offload: layer %s is outside the model's decoder layers "
                "(e.g. a draft/MTP layer); its experts stay in GPU memory",
                layer.layer_name,
            )
            return
        num_logical = layer.moe_config.num_logical_experts
        too_big = sorted(e for e in self.counts[layer_id] if e >= num_logical)
        if too_big:
            raise ValueError(
                f"--moe-offload-counts: layer {layer_id} has expert ids {too_big} "
                f">= number of experts ({num_logical})"
            )
        local_to_global = self._local_to_global(layer)
        num = len(local_to_global)
        if self.gpu is None:
            candidates = {
                lid: [g for g in local_to_global if g < num_logical]
                for lid in self.counts
                if self.layer_range[0] <= lid < self.layer_range[1]
            }
            self._expert_bytes = self._expert_param_bytes(layer, num)
            n = self._num_gpu_pairs(len(candidates), self._expert_bytes)
            self.gpu = select_gpu_experts(self.counts, candidates, n, self.policy)
        elif self.cfg.moe_offload_gpu_budget_gib is not None and (
            self._expert_param_bytes(layer, num) != self._expert_bytes
        ):
            raise ValueError(
                f"MoE offload: layer {layer_id} has a different per-expert size "
                f"than the first MoE layer ({self._expert_bytes} bytes); use "
                "--moe-offload-gpu-experts instead of a GiB budget"
            )
        on_gpu = [g >= num_logical or g in self.gpu[layer_id] for g in local_to_global]
        self.layers[layer_id] = (layer.layer_name, local_to_global, on_gpu)
        layer._vllm_placed_layer_id = layer_id
        self.place_params(layer)

    def place_params(self, layer: torch.nn.Module) -> list[str]:
        """Place every unplaced expert parameter of `layer`; returns names."""
        layer_id = layer._vllm_placed_layer_id
        on_gpu = self.layers[layer_id][2]
        live = {t.data_ptr for t in self.placed if t.alive}
        done = []
        for name, p in self._expert_params(layer, len(on_gpu)):
            if p.untyped_storage().data_ptr() in live:
                continue
            if not self._placeable(p, len(on_gpu)):
                self.kept_on_gpu[(layer_id, name)] = p.numel() * p.element_size()
                continue
            p.data = self._place_tensor(layer_id, name, p.data, on_gpu)
            p._vllm_expert_placed = True
            p._vllm_host_resident = not all(on_gpu)
            done.append(name)
        for name, storage in self._expert_kernel_tensors(layer, len(on_gpu)):
            t = storage.data
            if t.untyped_storage().data_ptr() in live:
                continue
            if self._backend()[0] == "egm":
                # GH200: gpt-oss MXFP4 (triton_kernels matmul_ogs) on egm
                # memory returned garbage or faulted even with every expert
                # in HBM, while numa memory is exact.
                method = type(getattr(layer, "quant_method", layer)).__name__
                raise RuntimeError(
                    f"MoE offload: {method} keeps "
                    "experts in triton_kernels tensors, which are not supported "
                    "on --moe-offload-memory egm; use numa (needs GPU memory "
                    "exposed as a NUMA node)"
                )
            if not self._placeable(t, len(on_gpu)):
                self.kept_on_gpu[(layer_id, name)] = t.numel() * t.element_size()
                continue
            logger.info_once(
                "MoE offload: placing kernel-owned expert tensors (%s, layout %s) "
                "through the triton_kernels storage hook; first: %s shape %s "
                "stride %s offset %d, storage %d bytes for a %d-byte view",
                type(storage).__module__,
                type(getattr(storage, "layout", None)).__name__,
                name,
                tuple(t.shape),
                t.stride(),
                t.storage_offset(),
                t.untyped_storage().nbytes(),
                t.numel() * t.element_size(),
            )
            placed = self._place_tensor(layer_id, name, t, on_gpu)
            if not torch.equal(placed, t):
                raise RuntimeError(
                    f"MoE offload: placed copy of {name} (layer {layer_id}) "
                    "differs from the kernel's tensor"
                )
            storage.data = placed
            done.append(name)
        return done

    def _place_tensor(
        self, layer_id: int, name: str, t: torch.Tensor, on_gpu: list[bool]
    ) -> torch.Tensor:
        """A placed copy of `t` with the same shape and strides."""
        assert self.system is not None
        slab = t.numel() // len(on_gpu) * t.element_size()
        nbytes = slab * len(on_gpu)
        backend, gran = self._backend()
        runs = expert_runs(on_gpu, slab)
        ranges = tuple(align_runs(runs, gran, self.cfg.moe_offload_numa_rounding))
        buffer = alloc_placed_tensor(
            ranges,
            self.system.device,
            _BACKEND_IDS[backend],
            self.system.cpu_node,
            self.system.gpu_node,
        )
        placed = buffer[:nbytes].view(t.dtype).as_strided(t.shape, t.stride())
        placed.copy_(t)
        self.placed.append(
            _PlacedTensor(
                layer_id, name, StorageWeakRef(buffer.untyped_storage()),
                buffer.data_ptr(), ranges,
                nbytes, backend, gran, sum(on_gpu) * slab,
                sum(r.end % gran != 0 for r in runs[:-1]),
            )
        )
        return placed

    # ------------------------------------------------------------- finalize
    def check_residency(self) -> tuple[int, int, list[str]]:
        """Pages of GPU ranges off the GPU node and of CPU ranges off the CPU
        node, over every live numa-placed range, with sample offsets."""
        assert self.system is not None
        residency = _PageResidency()
        off_gpu = off_cpu = 0
        samples: list[str] = []
        for t in self.placed:
            if t.backend != "numa" or not t.alive:
                continue
            for r in t.ranges:
                nodes = residency.nodes(t.data_ptr + r.begin, t.data_ptr + r.end)
                want = self.system.gpu_node if r.on_gpu else self.system.cpu_node
                bad = (nodes != want).nonzero().flatten()
                if bad.numel():
                    off_gpu += bad.numel() if r.on_gpu else 0
                    off_cpu += 0 if r.on_gpu else bad.numel()
                    i = int(bad[0])
                    samples.append(
                        f"layer {t.layer_id} {t.name} offset "
                        f"{r.begin + i * residency.page} on node {int(nodes[i])} "
                        f"(want {want}, {bad.numel()} pages in this range)"
                    )
        return off_gpu, off_cpu, samples[:8]

    def finalize(self) -> None:
        if self.system is None:
            raise ValueError(
                "--moe-offload-counts was given but the model has no MoE layers "
                "using RoutedExperts"
            )
        lo, hi = self.layer_range
        not_moe = sorted(
            lid for lid in self.counts if lo <= lid < hi and lid not in self.layers
        )
        if not_moe:
            raise ValueError(
                f"--moe-offload-counts lists layers {not_moe}, which are not MoE "
                f"layers of this model (MoE layers: {sorted(self.layers)}). Layer "
                "ids are absolute decoder block indices."
            )
        self.placed = [t for t in self.placed if t.alive]
        off_gpu, off_cpu, samples = self.check_residency()
        logger.info(expert_placement_report())
        if off_gpu or off_cpu:
            raise RuntimeError(
                f"MoE offload: {off_gpu} GPU-range pages are not on NUMA node "
                f"{self.system.gpu_node} and {off_cpu} CPU-range pages are not on "
                f"node {self.system.cpu_node}: " + "; ".join(samples)
            )


def _check_conflicts(vllm_config: VllmConfig) -> None:
    from vllm.model_executor.utils import is_weights_pre_processed

    parallel = vllm_config.parallel_config
    conflicts = {
        "--enable-eplb (moves experts between slots at runtime)": (
            parallel.enable_eplb
        ),
        "--enable-elastic-ep (re-shards experts at runtime)": (
            parallel.enable_elastic_ep
        ),
        "--enable-sleep-mode (placed experts are outside the sleep allocator)": (
            vllm_config.model_config.enable_sleep_mode
        ),
        "pre-processed (IPC weight cache) loading": is_weights_pre_processed(),
    }
    active = [name for name, on in conflicts.items() if on]
    if active:
        raise ValueError(
            "--moe-offload-counts is not supported together with "
            + ", ".join(active)
        )


_placer: _ExpertPlacer | None = None


def _get_placer() -> _ExpertPlacer | None:
    global _placer
    vllm_config = get_current_vllm_config()
    if not vllm_config.offload_config.moe.enabled:
        return None
    if _placer is None or _placer.cfg != vllm_config.offload_config.moe:
        _placer = _ExpertPlacer(vllm_config)
    return _placer


def place_routed_experts(layer: torch.nn.Module) -> None:
    """Replace the expert weights `layer` just created with placed tensors.
    No-op unless `--moe-offload-counts` is set."""
    if (placer := _get_placer()) is not None:
        placer.place_layer(layer)


@contextmanager
def expert_placement_context(module: torch.nn.Module) -> Iterator[None]:
    """Wrap a quant method's `process_weights_after_loading` of `module`:
    re-place expert tensors it converted, and fail if the kernel kept a GPU
    copy of the experts that the placement cannot see."""
    layer_id = getattr(module, "_vllm_placed_layer_id", None)
    if _placer is None or layer_id is None:
        yield
        return
    before = torch.accelerator.memory_allocated()
    yield
    replaced = _placer.place_params(module)
    if replaced:
        logger.info_once(
            "MoE offload: re-placed %s after %s converted them to its kernel "
            "format",
            ", ".join(replaced),
            type(module.quant_method).__name__,
        )
    placed = sum(
        t.nbytes
        for t in _placer.placed
        if t.layer_id == layer_id and t.alive
    )
    grown = torch.accelerator.memory_allocated() - before
    if grown > max(_HIDDEN_COPY_MIN_BYTES, _HIDDEN_COPY_FRACTION * placed):
        raise RuntimeError(
            f"MoE offload: {type(module.quant_method).__name__} on "
            f"{module.layer_name} kept {format_gib(grown)} GiB of new GPU tensors "
            f"after converting its weights (placed experts: {format_gib(placed)} "
            "GiB); its kernel buffers are not placed. This kernel needs a "
            "placement hook."
        )


def finalize_expert_placement() -> None:
    """Validate the count file against the built model, verify page
    residency and log the effective placement. Call once after loading."""
    if _placer is not None:
        _placer.finalize()


def expert_placement_report() -> str:
    """Effective placement per layer and per backend, plus residency."""
    p = _placer
    if p is None or p.gpu is None:
        return "MoE offload: inactive"
    lines = [
        f"MoE offload: policy={p.policy}, memory={p.cfg.moe_offload_memory}, "
        f"rounding={p.cfg.moe_offload_numa_rounding}, counts="
        f"{p.cfg.moe_offload_counts}"
    ]
    hits = total = 0.0
    for layer_id in sorted(p.layers):
        _, local_to_global, on_gpu = p.layers[layer_id]
        counts = p.counts.get(layer_id, {})
        layer_hits = sum(
            counts.get(g, 0.0) for g, x in zip(local_to_global, on_gpu) if x
        )
        layer_total = sum(counts.get(g, 0.0) for g in local_to_global)
        hits, total = hits + layer_hits, total + layer_total
        tensors = [t for t in p.placed if t.layer_id == layer_id and t.alive]
        gpu = sum(t.effective_gpu_bytes for t in tensors)
        cpu = sum(t.nbytes for t in tensors) - gpu
        lines.append(
            f"  layer {layer_id}: {sum(on_gpu)}/{len(on_gpu)} experts on GPU, "
            f"{format_gib(gpu)} GiB GPU / {format_gib(cpu)} GiB CPU, hit rate "
            f"{layer_hits / layer_total if layer_total else float('nan'):.3f}"
        )
    live = [t for t in p.placed if t.alive]
    for backend in sorted({t.backend for t in live}):
        ts = [t for t in live if t.backend == backend]
        req = sum(t.requested_gpu_bytes for t in ts)
        eff = sum(t.effective_gpu_bytes for t in ts)
        rounded = sum(t.boundaries_rounded for t in ts)
        lines.append(
            f"  {backend}: {len(ts)} tensors, granularity {ts[0].granularity}, "
            f"GPU {format_gib(eff)} GiB effective vs {format_gib(req)} GiB "
            f"requested ({eff - req:+d} bytes, {rounded} boundaries rounded)"
        )
    lines.append(
        f"  total: weighted GPU hit rate "
        f"{hits / total if total else float('nan'):.4f}; unplaced per-expert "
        f"tensors kept on GPU: {format_gib(sum(p.kept_on_gpu.values()))} GiB"
    )
    return "\n".join(lines)


def placed_memory_stats() -> dict[str, int]:
    """Bytes mapped and released by the placement helper in this process."""
    numa_mapped, numa_released, egm_mapped, egm_released = (
        torch.ops._C.placed_memory_stats()
    )
    return {
        "numa_live": numa_mapped - numa_released,
        "egm_live": egm_mapped - egm_released,
        "numa_mapped": numa_mapped,
        "egm_mapped": egm_mapped,
    }


def expert_placement_snapshot(check_residency: bool = True) -> dict:
    """The effective placement of this process for verification tools:
    GPU expert ids per layer (global ids), page residency, helper counters."""
    p = _placer
    if p is None or p.gpu is None:
        return {"active": False, "memory_stats": placed_memory_stats()}
    snapshot: dict = {
        "active": True,
        "policy": p.policy,
        "layers": {
            layer_id: sorted(g for g, x in zip(l2g, on_gpu) if x)
            for layer_id, (_, l2g, on_gpu) in p.layers.items()
        },
        "tensors": [
            {
                "layer": t.layer_id, "name": t.name, "backend": t.backend,
                "nbytes": t.nbytes, "granularity": t.granularity,
                "requested_gpu_bytes": t.requested_gpu_bytes,
                "effective_gpu_bytes": t.effective_gpu_bytes,
                "boundaries_rounded": t.boundaries_rounded,
            }
            for t in p.placed
            if t.alive
        ],
        "gpu_node": p.system.gpu_node if p.system else None,
        "cpu_node": p.system.cpu_node if p.system else None,
        "memory_stats": placed_memory_stats(),
        "report": expert_placement_report(),
    }
    if check_residency:
        off_gpu, off_cpu, samples = p.check_residency()
        snapshot["residency"] = {
            "gpu_pages_off_gpu_node": off_gpu,
            "cpu_pages_off_cpu_node": off_cpu,
            "samples": samples,
        }
    return snapshot
