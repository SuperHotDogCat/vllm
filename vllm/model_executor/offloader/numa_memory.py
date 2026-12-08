# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert-major CUDA tensors whose expert slabs live in GPU or CPU memory.

On coherent CPU-GPU systems whose driver exposes GPU memory as a NUMA node
(GH200 with `NVreg_CoherentGPUMemoryMode=numa`), one anonymous mapping can bind
some pages to the GPU's node and the rest to the nearest CPU node; the GPU reads
both in place through ATS. The mapping is handed to torch as a CUDA tensor via
DLPack, registered with CUDA (Triton validates pointers), and released by the
DLPack deleter only, after the device is idle.
"""

import ctypes
import errno
import os
import platform
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache

import torch

from vllm.logger import init_logger
from vllm.model_executor.offloader.moe_placement import (
    PageRange,
    gpu_bytes,
    page_ranges,
)

logger = init_logger(__name__)

PAGE_SIZE = os.sysconf("SC_PAGESIZE")
_PROT_RW = 0x1 | 0x2
_MAP_PRIVATE_ANONYMOUS = 0x02 | 0x20
_MADV_NOHUGEPAGE, _MADV_POPULATE_WRITE = 15, 23
_MPOL_BIND, _MPOL_MF_STRICT = 2, 1
_SYSCALLS = {
    "aarch64": {"mbind": 235, "move_pages": 239},
    "x86_64": {"mbind": 237, "move_pages": 279},
}
_CU_ATTR = {"pageable_access": 88, "host_page_tables": 100, "host_numa_id": 134}
_MAX_NODES = 1024
_KDL_CUDA, _KDL_UINT = 2, 1


@dataclass(frozen=True)
class NumaNodes:
    """NUMA nodes of a GPU's own memory and of its nearest CPU memory."""

    gpu: int
    cpu: int


@cache
def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.syscall.restype = ctypes.c_long
    return libc


def _os_error(call: str) -> OSError:
    err = ctypes.get_errno()
    return OSError(
        err, f"{call} failed: {errno.errorcode.get(err, err)} ({os.strerror(err)})"
    )


def _syscall(name: str) -> int:
    machine = platform.machine()
    if machine not in _SYSCALLS:
        raise RuntimeError(f"NUMA expert placement does not support {machine}")
    return _SYSCALLS[machine][name]


def _mbind(addr: int, length: int, node: int, flags: int) -> None:
    assert addr % PAGE_SIZE == 0 and length % PAGE_SIZE == 0 and length > 0
    mask = (ctypes.c_ulong * (_MAX_NODES // 64))()
    mask[node // 64] |= 1 << (node % 64)
    call = f"mbind(addr=0x{addr:x}, len={length}, MPOL_BIND, node={node})"
    if _libc().syscall(
        _syscall("mbind"),
        ctypes.c_void_p(addr),
        ctypes.c_size_t(length),
        _MPOL_BIND,
        mask,
        ctypes.c_ulong(_MAX_NODES + 1),
        flags,
    ):
        raise _os_error(call)


def _page_nodes(addr: int, length: int) -> list[int]:
    """Node of each page, or a negative errno (-ENOENT: not present)."""
    nodes: list[int] = []
    chunk = 1 << 16
    for first in range(0, length // PAGE_SIZE, chunk):
        n = min(chunk, length // PAGE_SIZE - first)
        base = addr + first * PAGE_SIZE
        pages = (ctypes.c_void_p * n)(*range(base, base + n * PAGE_SIZE, PAGE_SIZE))
        status = (ctypes.c_int * n)()
        if _libc().syscall(
            _syscall("move_pages"), 0, ctypes.c_ulong(n), pages, None, status, 0
        ):
            raise _os_error(f"move_pages(addr=0x{base:x}, pages={n})")
        nodes.extend(status)
    return nodes


def _cuda_attr(device: int, name: str) -> int:
    value = ctypes.c_int()
    rc = ctypes.CDLL("libcuda.so.1").cuDeviceGetAttribute(
        ctypes.byref(value), _CU_ATTR[name], device
    )
    if rc:
        raise RuntimeError(
            f"cuDeviceGetAttribute({name}, device={device}) -> CUresult {rc}"
        )
    return value.value


@cache
def device_numa_nodes(device: int) -> NumaNodes:
    """NUMA nodes for `device`, failing with what to change if the system
    cannot place GPU-read memory per page."""
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import import_pynvml

    pynvml = import_pynvml()

    if not (
        _cuda_attr(device, "pageable_access") and _cuda_attr(device, "host_page_tables")
    ):
        raise RuntimeError(
            "--cpu-offload-moe-counts needs a GPU that reads pageable CPU memory "
            "through ATS (e.g. GH200); this device does not."
        )
    pynvml.nvmlInit()
    try:
        physical = current_platform.visible_device_id_to_physical_device_id(device)
        handle = pynvml.nvmlDeviceGetHandleByIndex(physical)
        gpu = pynvml.nvmlDeviceGetNumaNodeId(handle)
    finally:
        pynvml.nvmlShutdown()
    cpu = _cuda_attr(device, "host_numa_id")
    node_dir = f"/sys/devices/system/node/node{gpu}"
    has_memory = gpu >= 0 and os.path.isdir(node_dir)
    if has_memory:
        with open(f"{node_dir}/meminfo") as f:
            has_memory = int(f.read().split("MemTotal:")[1].split()[0]) > 0
    if not has_memory or cpu < 0:
        raise RuntimeError(
            f"--cpu-offload-moe-counts needs the GPU memory onlined as a NUMA node "
            f"(GPU node {gpu}, CPU node {cpu}): load the NVIDIA driver with "
            "NVreg_CoherentGPUMemoryMode=numa (the CDMM default does not expose it)."
        )
    return NumaNodes(gpu=gpu, cpu=cpu)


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


_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DELETER),
]
_pycapsule_new = ctypes.pythonapi.PyCapsule_New
_pycapsule_new.restype = ctypes.py_object
_pycapsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


@dataclass
class _Mapping:
    """One mmap'd range; owned by the DLPack capsule of its tensor."""

    addr: int
    size: int  # page-rounded mapped bytes
    nbytes: int  # tensor bytes
    device: int
    nodes: NumaNodes
    on_gpu: tuple[bool, ...]
    slab: int
    ranges: list[PageRange] = field(default_factory=list)
    registered: bool = False

    def bind(self) -> None:
        for r in self.ranges:
            node = self.nodes.gpu if r.on_gpu else self.nodes.cpu
            _mbind(self.addr + r.begin, r.end - r.begin, node, _MPOL_MF_STRICT)

    def register(self, register: bool) -> None:
        cudart = torch.cuda.cudart()
        with torch.accelerator.device_index(self.device):
            if register:
                err = cudart.cudaHostRegister(self.addr, self.size, 0)
            else:
                err = cudart.cudaHostUnregister(self.addr)
        call = "cudaHostRegister" if register else "cudaHostUnregister"
        if int(err) != 0:
            raise RuntimeError(f"{call}(0x{self.addr:x}, {self.size}) -> {err}")
        self.registered = register


@dataclass
class ResidencyReport:
    """Pages of all live mappings by where they are versus where bound, and
    their VMAs whose policy no longer binds them (the driver may move those)."""

    pages: int = 0
    misplaced: int = 0
    not_present: int = 0
    unbound_vmas: int = 0
    gpu_bytes: int = 0
    samples: list[tuple[int, int, int]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.misplaced == self.not_present == self.unbound_vmas == 0


_live: dict[int, _Mapping] = {}
_capsules: dict[int, tuple] = {}
_deferred: list[_Mapping] = []
_retired: list[tuple] = []  # deleter callbacks must outlive their own call
COUNTERS = {"mapped": 0, "released": 0}


def live_bytes() -> int:
    return COUNTERS["mapped"] - COUNTERS["released"]


def _unmap(m: _Mapping) -> None:
    torch.accelerator.synchronize(m.device)  # queued kernels may still read it
    if m.registered:
        m.register(False)
    if _libc().munmap(m.addr, m.size):
        raise _os_error(f"munmap(0x{m.addr:x}, {m.size})")
    COUNTERS["released"] += m.size


def _release(key: int) -> None:
    _retired.append(_capsules.pop(key))
    m = _live.pop(_retired[-1][0])
    if torch.cuda.is_current_stream_capturing():
        _deferred.append(m)  # synchronizing would invalidate the capture
    else:
        _unmap(m)


def flush_deferred_releases() -> None:
    while _deferred:
        _unmap(_deferred.pop())
    _retired.clear()


def _as_cuda_tensor(m: _Mapping) -> torch.Tensor:
    shape = (ctypes.c_int64 * 1)(m.nbytes)
    managed = _DLManagedTensor()
    managed.dl_tensor = _DLTensor(
        m.addr,
        _DLDevice(_KDL_CUDA, m.device),
        1,
        _DLDataType(_KDL_UINT, 8, 1),
        shape,
        None,
        0,
    )
    key = ctypes.addressof(managed)
    managed.deleter = _DELETER(lambda _: _release(key))
    _capsules[key] = (m.addr, managed, shape, managed.deleter)
    return torch.utils.dlpack.from_dlpack(_pycapsule_new(key, b"dltensor", None))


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
        or slab != t[0].numel() * t.element_size()
    ):
        raise ValueError(
            f"tensor of shape {tuple(t.shape)} and strides {t.stride()} is not "
            "expert-major with dense expert slabs"
        )
    return slab


def place_experts(
    src: torch.Tensor, on_gpu: Sequence[bool], nodes: NumaNodes
) -> torch.Tensor:
    """A copy of expert-major `src` whose expert `i` lives in GPU memory iff
    `on_gpu[i]`, with the same shape and strides; `src` if already so."""
    m = _placement(src)
    if m is not None and m.on_gpu == tuple(on_gpu) and m.nodes == nodes:
        return src
    flush_deferred_releases()
    if src.shape[0] != len(on_gpu):
        raise ValueError(f"{len(on_gpu)} placements for {src.shape[0]} experts")
    slab = _expert_slab(src)
    nbytes = slab * len(on_gpu)
    ranges = page_ranges(slab, on_gpu, PAGE_SIZE)
    size = ranges[-1].end
    addr = _libc().mmap(None, size, _PROT_RW, _MAP_PRIVATE_ANONYMOUS, -1, 0)
    if addr in (None, ctypes.c_void_p(-1).value):
        raise _os_error(f"mmap(len={size})")
    m = _Mapping(
        addr, size, nbytes, src.device.index, nodes, tuple(on_gpu), slab, ranges
    )
    COUNTERS["mapped"] += size
    try:
        # Huge pages would be faulted whole onto one node before binding.
        if _libc().madvise(addr, size, _MADV_NOHUGEPAGE):
            raise _os_error(f"madvise(0x{addr:x}, {size}, MADV_NOHUGEPAGE)")
        m.bind()
        if _libc().madvise(addr, size, _MADV_POPULATE_WRITE):
            raise _os_error(
                f"madvise(0x{addr:x}, {size}, MADV_POPULATE_WRITE) on nodes {nodes}"
            )
        m.register(True)
        m.bind()  # cudaHostRegister replaced the policy with one preferring the CPU
        _live[addr] = m
        flat = _as_cuda_tensor(m)
    except BaseException:
        _live.pop(addr, None)
        _unmap(m)
        raise
    dst = flat.view(src.dtype).as_strided(src.shape, src.stride())
    return dst.copy_(src)


def _mapping_of(t: torch.Tensor) -> _Mapping | None:
    ptr = t.untyped_storage().data_ptr()
    return next((m for m in _live.values() if m.addr <= ptr < m.addr + m.size), None)


def _placement(t: torch.Tensor) -> _Mapping | None:
    """The mapping `t` spans with the expert slabs it was placed for."""
    m = _mapping_of(t)
    if m is None or t.data_ptr() != m.addr or t.shape[0] != len(m.on_gpu):
        return None
    try:
        return m if _expert_slab(t) == m.slab else None
    except ValueError:
        return None


def is_placed(t: torch.Tensor) -> bool:
    return _placement(t) is not None


def effective_gpu_bytes(t: torch.Tensor) -> int:
    """Bytes of placed `t` bound to GPU memory, after page rounding."""
    m = _mapping_of(t)
    assert m is not None
    return gpu_bytes(m.ranges, m.nbytes)


def residency() -> ResidencyReport:
    """Check every page of every live mapping against its binding."""
    report = ResidencyReport()
    for m in _live.values():
        for r in m.ranges:
            want = m.nodes.gpu if r.on_gpu else m.nodes.cpu
            for i, node in enumerate(_page_nodes(m.addr + r.begin, r.end - r.begin)):
                report.pages += 1
                report.gpu_bytes += PAGE_SIZE if node == m.nodes.gpu else 0
                if node == want:
                    continue
                if node == -errno.ENOENT:
                    report.not_present += 1
                else:
                    report.misplaced += 1
                if len(report.samples) < 8:
                    report.samples.append(
                        (m.addr + r.begin + i * PAGE_SIZE, want, node)
                    )
    spans = [(m.addr, m.addr + m.size) for m in _live.values()]
    with open("/proc/self/numa_maps") as f:
        for line in f:
            start, policy = line.split(maxsplit=2)[:2]
            if not policy.startswith("bind:") and any(
                lo <= int(start, 16) < hi for lo, hi in spans
            ):
                report.unbound_vmas += 1
    return report
