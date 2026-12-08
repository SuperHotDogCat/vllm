# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert-major tensors whose expert slabs live on chosen NUMA nodes.

On coherent CPU-GPU systems with GPU memory onlined as a NUMA node (GH200 with
`NVreg_CoherentGPUMemoryMode=numa`), the GPU reads CPU memory in place through
ATS. One anonymous mapping is bound, range by range, to the GPU's node or its
nearest CPU node and handed to kernels as a CUDA tensor, so a fused MoE kernel
reads hot experts from HBM and cold ones from CPU memory unchanged.

The NVIDIA UVM driver manages pageable memory in 2 MiB blocks and moves the
pages of a block that sits on two nodes onto one, ignoring the memory policy.
Placement boundaries therefore fall on block boundaries: no block is mixed.
"""

import ctypes
import errno
import itertools
import os
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.model_executor.offloader.moe_placement import Run, page_aligned_runs

logger = init_logger(__name__)

PAGE_SIZE = os.sysconf("SC_PAGESIZE")
GRANULARITY = max(PAGE_SIZE, 2 << 20)
"""Placement unit: a UVM block. Experts sharing one stay on the GPU."""

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.syscall.restype = ctypes.c_long

_SYSCALLS = {"aarch64": (235, 239), "x86_64": (237, 279)}  # (mbind, move_pages)
_PROT_READ_WRITE, _MAP_PRIVATE_ANONYMOUS = 0x3, 0x22
_MADV_NOHUGEPAGE, _MADV_POPULATE_WRITE = 15, 23
_MPOL_BIND, _MPOL_MF_STRICT, _MPOL_MF_MOVE = 2, 1, 2


@dataclass(frozen=True)
class NumaNodes:
    gpu: int
    """CPU-less node holding the GPU's memory."""
    cpu: int
    """CPU node nearest to the GPU."""


def _os_error(call: str) -> OSError:
    code = ctypes.get_errno()
    name = errno.errorcode.get(code, str(code))
    return OSError(code, f"{call} failed: {name} ({os.strerror(code)})")


def _node_has_cpus(node: int) -> bool:
    return bool(
        Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip()
    )


def _node_mem_bytes(node: int) -> int:
    meminfo = Path(f"/sys/devices/system/node/node{node}/meminfo").read_text()
    kib = next(line.split()[3] for line in meminfo.splitlines() if "MemTotal" in line)
    return int(kib) * 1024


def detect_numa_nodes(device: int) -> NumaNodes:
    """The GPU memory node and nearest CPU node of CUDA device `device`, or an
    error naming the requirement the system does not meet."""
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import import_pynvml

    need = (
        "MoE expert offload needs GPU memory onlined as a NUMA node: a coherent "
        "CPU-GPU system (e.g. GH200) with the NVIDIA driver option "
        "NVreg_CoherentGPUMemoryMode=numa."
    )
    if platform.machine() not in _SYSCALLS:
        raise RuntimeError(f"{need} Unsupported architecture {platform.machine()}.")
    pynvml = import_pynvml()
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(
            current_platform.device_id_to_physical_device_id(device)
        )
        gpu = pynvml.nvmlDeviceGetNumaNodeId(handle)
    except pynvml.NVMLError as e:
        raise RuntimeError(
            f"{need} NVML reports no NUMA node for GPU {device}: {e}"
        ) from e
    finally:
        pynvml.nvmlShutdown()
    if _node_has_cpus(gpu) or _node_mem_bytes(gpu) == 0:
        raise RuntimeError(
            f"{need} NUMA node {gpu} of GPU {device} has CPUs or no memory "
            "(driver in CDMM mode?)."
        )
    cpu = current_platform.get_device_numa_node(device)
    if cpu is None or not _node_has_cpus(cpu):
        raise RuntimeError(f"{need} No CPU NUMA node found for GPU {device}.")
    return NumaNodes(gpu=gpu, cpu=cpu)


def expert_slab_bytes(t: torch.Tensor) -> int | None:
    """Bytes per expert if `t` is expert-major and dense (expert `i` occupies
    `[i, i + 1) * slab` from its first byte), else None."""
    if t.dim() == 0 or t.shape[0] == 0:
        return None
    extent = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    if extent != t.numel() or t.stride(0) * t.shape[0] != t.numel():
        return None
    return t.stride(0) * t.element_size()


@dataclass
class _Mapping:
    nbytes: int
    on_gpu: tuple[bool, ...]
    nodes: NumaNodes
    runs: list[Run]
    registered: bool = False


# One entry per live mapping, keyed by its base address. Entries are removed by
# the DLPack deleter, the only release path.
_mappings: dict[int, _Mapping] = {}
_live_bytes = 0


def live_bytes() -> int:
    """Bytes currently mapped by `alloc_placed`; 0 once every tensor is freed
    (outside CUDA graph capture)."""
    return _live_bytes


def _bind(base: int, runs: Sequence[Run], nodes: NumaNodes) -> None:
    mbind = _SYSCALLS[platform.machine()][0]
    for run in runs:
        assert run.begin % PAGE_SIZE == 0 and run.end % PAGE_SIZE == 0, run
        node = nodes.gpu if run.on_gpu else nodes.cpu
        mask = ctypes.c_ulong(1 << node)
        if _libc.syscall(
            mbind,
            ctypes.c_void_p(base + run.begin),
            ctypes.c_size_t(run.end - run.begin),
            _MPOL_BIND,
            ctypes.byref(mask),
            ctypes.c_ulong(ctypes.sizeof(mask) * 8 + 1),
            _MPOL_MF_STRICT | _MPOL_MF_MOVE,
        ):
            raise _os_error(
                f"mbind(addr={base + run.begin:#x}, len={run.end - run.begin}, "
                f"node={node})"
            )


def _mmap_aligned(nbytes: int) -> int:
    """An anonymous mapping of `nbytes` starting on a `GRANULARITY` boundary."""
    size = nbytes + GRANULARITY
    raw = _libc.mmap(None, size, _PROT_READ_WRITE, _MAP_PRIVATE_ANONYMOUS, -1, 0)
    if raw in (None, ctypes.c_void_p(-1).value):
        raise _os_error(f"mmap(len={size})")
    base = -(-raw // GRANULARITY) * GRANULARITY
    for begin, end in ((raw, base), (base + nbytes, raw + size)):
        if end > begin:
            _libc.munmap(ctypes.c_void_p(begin), end - begin)
    return base


# ---- DLPack: a CUDA tensor over the mapping, released by munmap -------------
class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DLDeleter = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DLDeleter),
]
_KDL_CUDA, _KDL_UINT = 2, 1
_capsules: dict[int, tuple[_DLManagedTensor, ctypes.Array, int, int]] = {}
_capsule_ids = itertools.count(1)
_capsule_new = ctypes.pythonapi.PyCapsule_New
_capsule_new.restype = ctypes.py_object
_capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

# Released mappings not unmapped yet: (base, device, mapping).
_unmap_pending: list[tuple[int, int, _Mapping]] = []


@_DLDeleter
def _release(managed) -> None:
    _, _, base, device = _capsules.pop(managed.contents.manager_ctx)
    _unmap_pending.append((base, device, _mappings.pop(base)))
    # Synchronizing is illegal while a CUDA graph is being captured: unmap at
    # the next allocation instead.
    if not torch.cuda.is_current_stream_capturing():
        _unmap_released()


def _unmap_released() -> None:
    global _live_bytes
    # Kernels still queued may read or write a released mapping through ATS;
    # unmapping it under them faults the GPU, so wait for them first.
    for device in {device for _, device, _ in _unmap_pending}:
        torch.accelerator.synchronize(device)
    while _unmap_pending:
        base, _, mapping = _unmap_pending.pop()
        if mapping.registered and int(
            err := torch.cuda.cudart().cudaHostUnregister(base)
        ):
            logger.error("cudaHostUnregister(%#x) failed: %s", base, err)
        if _libc.munmap(ctypes.c_void_p(base), mapping.nbytes):
            logger.error("%s", _os_error(f"munmap({base:#x}, {mapping.nbytes})"))
            continue
        _live_bytes -= mapping.nbytes


def _cuda_bytes(base: int, nbytes: int, device: int) -> torch.Tensor:
    shape = (ctypes.c_int64 * 1)(nbytes)
    managed = _DLManagedTensor()
    managed.dl_tensor = _DLTensor(
        base, _DLDevice(_KDL_CUDA, device), 1, _DLDataType(_KDL_UINT, 8, 1), shape
    )
    key = next(_capsule_ids)
    managed.manager_ctx = key
    managed.deleter = _release
    _capsules[key] = (managed, shape, base, device)
    return torch.utils.dlpack.from_dlpack(
        _capsule_new(ctypes.addressof(managed), b"dltensor", None)
    )


def alloc_placed(
    shape: Sequence[int],
    stride: Sequence[int],
    dtype: torch.dtype,
    on_gpu: Sequence[bool],
    nodes: NumaNodes,
    device: int | None,
) -> torch.Tensor:
    """A zero-filled expert-major CUDA tensor whose expert `i` lives on
    `nodes.gpu` if `on_gpu[i]`, else on `nodes.cpu` (see `page_aligned_runs`
    for experts sharing a `GRANULARITY` block). Freed with its last reference."""
    global _live_bytes
    if _unmap_pending and not torch.cuda.is_current_stream_capturing():
        _unmap_released()
    probe = torch.empty_strided(shape, stride, dtype=dtype, device="meta")
    slab = expert_slab_bytes(probe)
    if slab is None or len(on_gpu) != shape[0]:
        raise ValueError(
            f"shape {tuple(shape)} stride {tuple(stride)} is not expert-major "
            f"with {len(on_gpu)} experts"
        )
    runs = page_aligned_runs(on_gpu, slab, GRANULARITY)
    nbytes = runs[-1].end
    base = _mmap_aligned(nbytes)
    try:
        # Before anything touches the range: a transparent huge page faulted in
        # early keeps all of its pages on one node whatever mbind says later.
        if _libc.madvise(base, nbytes, _MADV_NOHUGEPAGE):
            raise _os_error(f"madvise({base:#x}, {nbytes}, MADV_NOHUGEPAGE)")
        _bind(base, runs, nodes)
        if _libc.madvise(base, nbytes, _MADV_POPULATE_WRITE):
            raise _os_error(
                f"madvise({base:#x}, {nbytes}, MADV_POPULATE_WRITE) (ENOMEM: "
                f"not enough free memory on NUMA node {nodes.gpu} or {nodes.cpu})"
            )
    except BaseException:
        _libc.munmap(ctypes.c_void_p(base), nbytes)
        raise
    _mappings[base] = _Mapping(nbytes, tuple(on_gpu), nodes, runs)
    _live_bytes += nbytes
    if device is None:
        device = torch.accelerator.current_device_index()
    return _cuda_bytes(base, nbytes, device).view(dtype).as_strided(shape, stride)


def _mapping_of(t: torch.Tensor) -> _Mapping | None:
    return _mappings.get(t.untyped_storage().data_ptr())


def is_placed(t: torch.Tensor) -> bool:
    """Whether `t` lives in memory from `alloc_placed`."""
    return _mapping_of(t) is not None


def place_like(old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """`new` itself, or, if it replaces the placed tensor `old` with other
    storage, a copy of `new` with `old`'s expert placement."""
    mapping = _mapping_of(old)
    if mapping is None or new.untyped_storage().data_ptr() in _mappings:
        return new
    if expert_slab_bytes(new) is None or new.shape[0] != len(mapping.on_gpu):
        raise ValueError(
            "Post-load weight processing replaced a placed MoE expert weight "
            f"with a tensor of shape {tuple(new.shape)}, stride {new.stride()}, "
            f"which is not expert-major with {len(mapping.on_gpu)} experts: this "
            "quantization method or MoE backend does not support "
            "--cpu-offload-moe-counts."
        )
    placed = alloc_placed(
        new.shape,
        new.stride(),
        new.dtype,
        mapping.on_gpu,
        mapping.nodes,
        new.device.index,
    )
    return placed.copy_(new)


def rebind(t: torch.Tensor) -> int:
    """Re-apply `t`'s expert placement to its current layout (post-load
    processing may repack a placed tensor in place with another expert slab
    size). Returns how many runs moved."""
    mapping = _mapping_of(t)
    slab = expert_slab_bytes(t)
    if (
        mapping is None
        or slab is None
        or t.data_ptr() != t.untyped_storage().data_ptr()
        or t.shape[0] != len(mapping.on_gpu)
    ):
        raise ValueError(
            f"tensor of shape {tuple(t.shape)} stride {tuple(t.stride())} is not "
            "an expert-major view of a placed mapping"
        )
    runs = page_aligned_runs(mapping.on_gpu, slab, GRANULARITY)
    if runs == mapping.runs[: len(runs)]:
        return 0
    assert not mapping.registered, "rebind before register"
    _bind(t.data_ptr(), runs, mapping.nodes)
    mapping.runs = runs + [r for r in mapping.runs if r.begin >= runs[-1].end]
    return len(runs)


def register(t: torch.Tensor) -> None:
    """Make `t`'s mapping known to CUDA (`cudaHostRegister`), as kernels that
    validate pointers with the driver (Triton) require. Call after the last
    `rebind`."""
    mapping = _mapping_of(t)
    assert mapping is not None
    if mapping.registered:
        return
    base = t.untyped_storage().data_ptr()
    # The pybind enum is truthy even for cudaSuccess: compare as int.
    if int(err := torch.cuda.cudart().cudaHostRegister(base, mapping.nbytes, 0)):
        raise RuntimeError(f"cudaHostRegister({base:#x}, {mapping.nbytes}): {err}")
    mapping.registered = True


@dataclass(frozen=True)
class Residency:
    pages: int
    misplaced: int
    gpu_bytes: int
    """Bytes of `t` on the GPU node."""
    samples: tuple[tuple[int, int, int], ...]
    """Up to 8 misplaced `(byte offset, expected node, actual node)`."""


def residency(t: torch.Tensor) -> Residency:
    """Where the pages of placed tensor `t` actually are, page by page."""
    mapping = _mapping_of(t)
    slab = expert_slab_bytes(t)
    assert mapping is not None and slab is not None
    base = t.data_ptr()
    runs = page_aligned_runs(mapping.on_gpu, slab, GRANULARITY)
    expected = [
        mapping.nodes.gpu if r.on_gpu else mapping.nodes.cpu
        for r in runs
        for _ in range(r.begin, r.end, PAGE_SIZE)
    ]
    n = len(expected)
    pages = (ctypes.c_void_p * n)(*range(base, base + n * PAGE_SIZE, PAGE_SIZE))
    status = (ctypes.c_int * n)()
    move_pages = _SYSCALLS[platform.machine()][1]
    if _libc.syscall(move_pages, 0, ctypes.c_ulong(n), pages, None, status, 0):
        raise _os_error(f"move_pages(query, addr={base:#x}, pages={n})")
    bad = [i for i in range(n) if status[i] != expected[i]]
    end = t.numel() * t.element_size()
    gpu_bytes = sum(
        max(0, min(end, (i + 1) * PAGE_SIZE) - i * PAGE_SIZE)
        for i in range(n)
        if status[i] == mapping.nodes.gpu
    )
    return Residency(
        pages=n,
        misplaced=len(bad),
        gpu_bytes=gpu_bytes,
        samples=tuple((i * PAGE_SIZE, expected[i], status[i]) for i in bad[:8]),
    )
