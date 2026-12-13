# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert-major CUDA tensors whose expert slabs live in GPU or CPU memory.

On coherent CPU-GPU systems whose driver exposes GPU memory as a NUMA node
(GH200 with `NVreg_CoherentGPUMemoryMode=numa`), one mapping can bind some
pages to the GPU's node and the rest to the nearest CPU node, and the GPU reads
both in place. The mappings are made, owned and released by the
`torch.ops._C.numa_placed_*` ops (`csrc/numa_placed_memory.cu`); this module
decides their page ranges and checks them.
"""

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache

import torch

from vllm.model_executor.offloader.moe_placement import (
    PageRange,
    gpu_bytes,
    page_ranges,
)

PAGE_SIZE = os.sysconf("SC_PAGESIZE")


@dataclass(frozen=True)
class NumaNodes:
    """NUMA nodes of a GPU's own memory and of its nearest CPU memory."""

    gpu: int
    cpu: int


def is_available() -> bool:
    return hasattr(torch.ops._C, "numa_placed_empty")


@cache
def device_numa_nodes(device: int) -> NumaNodes:
    """NUMA nodes for `device`, failing with what to change if this build or
    system cannot place GPU-read memory per page."""
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import import_pynvml

    if not is_available():
        raise RuntimeError(
            "--cpu-offload-moe-counts needs vLLM built for CUDA on aarch64 with "
            "numa.h and numaif.h (libnuma-dev or numactl-devel) installed"
        )
    cpu = torch.ops._C.numa_cuda_host_node(device)
    pynvml = import_pynvml()
    pynvml.nvmlInit()
    try:
        physical = current_platform.visible_device_id_to_physical_device_id(device)
        handle = pynvml.nvmlDeviceGetHandleByIndex(physical)
        gpu = pynvml.nvmlDeviceGetNumaNodeId(handle)
    finally:
        pynvml.nvmlShutdown()
    if gpu < 0:
        raise RuntimeError(
            f"GPU {device} memory is not a NUMA node: load the NVIDIA driver with "
            "NVreg_CoherentGPUMemoryMode=numa (the CDMM default does not expose it)"
        )
    return NumaNodes(gpu=gpu, cpu=cpu)


def _expert_slab(t: torch.Tensor) -> int:
    """Bytes of one expert if `t` stores its experts as consecutive dense slabs."""
    per_expert = t[0] if t.shape[0] else t
    extent = 1 + sum(
        (s - 1) * st for s, st in zip(per_expert.shape, per_expert.stride())
    )
    slab = t.stride(0) * t.element_size()
    if (
        t.dim() < 2
        or extent != per_expert.numel()
        or slab != per_expert.numel() * t.element_size()
    ):
        raise ValueError(
            f"tensor of shape {tuple(t.shape)} and strides {t.stride()} is not "
            "expert-major with dense expert slabs"
        )
    return slab


def _ranges(t: torch.Tensor) -> list[tuple[int, int, int]]:
    """(begin, end, node) of each range of the placed mapping starting at `t`."""
    flat = torch.ops._C.numa_placed_ranges(t) if is_available() else []
    ends = flat[::2]
    return list(zip([0, *ends[:-1]], ends, flat[1::2]))


def _wanted(
    slab: int, on_gpu: Sequence[bool], nodes: NumaNodes
) -> list[tuple[int, int, int]]:
    return [
        (r.begin, r.end, nodes.gpu if r.on_gpu else nodes.cpu)
        for r in page_ranges(slab, on_gpu, PAGE_SIZE)
    ]


def is_placed(t: torch.Tensor, on_gpu: Sequence[bool], nodes: NumaNodes) -> bool:
    """Whether `t` spans a placed mapping with expert `i` on the GPU iff
    `on_gpu[i]`."""
    if t.dim() < 2 or t.shape[0] != len(on_gpu) or not t.is_cuda:
        return False
    try:
        slab = _expert_slab(t)
    except ValueError:
        return False
    return _ranges(t) == _wanted(slab, on_gpu, nodes)


def place_experts(
    src: torch.Tensor, on_gpu: Sequence[bool], nodes: NumaNodes
) -> torch.Tensor:
    """A copy of expert-major `src` whose expert `i` lives in GPU memory iff
    `on_gpu[i]`, with the same shape and strides; `src` if already so."""
    if is_placed(src, on_gpu, nodes):
        return src
    if src.shape[0] != len(on_gpu):
        raise ValueError(f"{len(on_gpu)} placements for {src.shape[0]} experts")
    slab = _expert_slab(src)
    _, ends, node_ids = zip(*_wanted(slab, on_gpu, nodes))
    flat = torch.ops._C.numa_placed_empty(
        slab * len(on_gpu), list(ends), list(node_ids), src.device.index
    )
    dst = flat.view(src.dtype).as_strided(src.shape, src.stride())
    return dst.copy_(src)


def effective_gpu_bytes(t: torch.Tensor, nodes: NumaNodes) -> int:
    """Bytes of placed `t` bound to GPU memory, after page rounding."""
    ranges = [PageRange(b, e, node == nodes.gpu) for b, e, node in _ranges(t)]
    return gpu_bytes(ranges, t.numel() * t.element_size())


@dataclass
class ResidencyReport:
    """Pages of placed tensors by where they are versus where they are bound,
    and pages whose policy no longer binds them there (the driver may move
    those)."""

    pages: int = 0
    misplaced: int = 0
    not_present: int = 0
    unbound: int = 0
    gpu_node_bytes: int = 0
    samples: list[tuple[int, int, int]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.misplaced == self.not_present == self.unbound == 0


def residency(tensors: Iterable[torch.Tensor], gpu_node: int) -> ResidencyReport:
    """Check every page of each placed tensor against its binding."""
    report = ResidencyReport()
    for t in tensors:
        ranges = _ranges(t)
        if not ranges:
            raise ValueError(f"tensor at 0x{t.data_ptr():x} is not placed")
        pages = torch.ops._C.numa_page_nodes(t)
        want = torch.tensor([n for _, _, n in ranges], dtype=torch.int32)
        lengths = torch.tensor([(e - b) // PAGE_SIZE for b, e, _ in ranges])
        want = want.repeat_interleave(lengths)
        node, bound = pages[:, 0], pages[:, 1]
        absent, wrong = node < 0, (node >= 0) & (node != want)
        report.pages += len(pages)
        report.not_present += int(absent.sum())
        report.misplaced += int(wrong.sum())
        report.unbound += int((bound != want).sum())
        report.gpu_node_bytes += int((node == gpu_node).sum()) * PAGE_SIZE
        for i in (absent | wrong).nonzero().flatten()[:8].tolist():
            if len(report.samples) < 8:
                report.samples.append(
                    (t.data_ptr() + i * PAGE_SIZE, int(want[i]), int(node[i]))
                )
    return report


def live_bytes() -> int:
    """Bytes of placed memory mapped and not yet released."""
    return torch.ops._C.numa_placed_live_bytes() if is_available() else 0
