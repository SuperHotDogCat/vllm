// Mixed-placement memory for coherent CPU+GPU systems (GH200): one virtual
// range whose page-aligned byte ranges are backed by GPU HBM or CPU memory,
// handed out as a legacy DLPack DLManagedTensor (uint8, CUDA). Its deleter is
// the only release path; byte counters make leaks visible (placed_memory_stats).
// DLPack instead of torch::stable::from_blob: from_blob resolves the device from
// the pointer (cudaPointerGetAttributes), which rejects pageable mmap memory;
// torch's DLPack import takes the device from the descriptor.
//
// Backends: 0 = numa (mmap + mbind, GPU access through ATS), 1 = egm (CUDA
// VMM with DEVICE / HOST_NUMA physical allocations).

#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/c/shim.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/version.h>

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef USE_ROCM
  #include <cuda.h>
  #include <cuda_runtime.h>
#endif

namespace {

// DLPack v0.x ABI (legacy "dltensor" capsule), defined here to keep the
// extension free of non-stable torch headers.
struct DlpDevice {
  int32_t device_type;
  int32_t device_id;
};
struct DlpDataType {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
};
struct DlpTensor {
  void* data;
  DlpDevice device;
  int32_t ndim;
  DlpDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
};
struct DlpManagedTensor {
  DlpTensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(DlpManagedTensor*);
};
constexpr int32_t kDLCUDA = 2;
constexpr uint8_t kDLUInt = 1;

struct PlacedDLPack {
  DlpManagedTensor managed;
  int64_t shape[1];
  std::shared_ptr<void> owner;
};

void placed_dlpack_deleter(DlpManagedTensor* t) {
  delete static_cast<PlacedDLPack*>(t->manager_ctx);
}

constexpr int64_t kNuma = 0;
constexpr int64_t kEgm = 1;
constexpr int kMpolBind = 2;
constexpr unsigned kMpolMfStrict = 1u << 0;
constexpr unsigned kMpolMfMove = 1u << 1;
#ifndef MADV_POPULATE_WRITE
constexpr int MADV_POPULATE_WRITE = 23;
#endif

std::atomic<int64_t> g_mapped[2];
std::atomic<int64_t> g_released[2];

std::string errno_str(int e) {
  return "errno " + std::to_string(e) + " (" + std::strerror(e) + ")";
}

std::string range_str(const void* base, size_t off, size_t len) {
  char buf[96];
  std::snprintf(buf, sizeof(buf), "addr=%p+%zu len=%zu",
                static_cast<const void*>(base), off, len);
  return buf;
}

struct Range {
  size_t begin, end;
  bool on_gpu;
};

// Ranges must be contiguous, non-empty, granularity-aligned and cover
// [0, nbytes): the caller (vllm/model_executor/offloader/expert_placement.py
// align_runs) establishes this; it is re-checked here before any syscall.
std::vector<Range> check_ranges(int64_t nbytes,
                                const std::vector<int64_t>& range_ends,
                                const std::vector<int64_t>& range_on_gpu,
                                size_t gran) {
  STD_TORCH_CHECK(nbytes > 0 && nbytes % static_cast<int64_t>(gran) == 0,
                  "placed_alloc: nbytes=", nbytes,
                  " must be a positive multiple of the granularity ", gran);
  STD_TORCH_CHECK(!range_ends.empty() &&
                      range_ends.size() == range_on_gpu.size(),
                  "placed_alloc: got ", range_ends.size(), " range ends and ",
                  range_on_gpu.size(), " placement flags");
  std::vector<Range> ranges;
  size_t begin = 0;
  for (size_t i = 0; i < range_ends.size(); ++i) {
    size_t end = static_cast<size_t>(range_ends[i]);
    STD_TORCH_CHECK(end > begin && begin % gran == 0 && end % gran == 0,
                    "placed_alloc: range ", i, " [", begin, ", ", end,
                    ") is empty or not aligned to ", gran);
    ranges.push_back({begin, end, range_on_gpu[i] != 0});
    begin = end;
  }
  STD_TORCH_CHECK(begin == static_cast<size_t>(nbytes),
                  "placed_alloc: ranges cover ", begin, " of ", nbytes,
                  " bytes");
  return ranges;
}

// ------------------------------------------------------------------ numa
struct NumaMapping {
  void* base = nullptr;
  size_t len = 0;
  bool registered = false;
  ~NumaMapping() {
    if (base == nullptr) return;
#ifndef USE_ROCM
    if (registered) {
      cudaError_t e = cudaHostUnregister(base);
      if (e != cudaSuccess) {
        std::fprintf(stderr,
                     "[vllm placed_memory] cudaHostUnregister(%p) failed: %s\n",
                     base, cudaGetErrorString(e));
      }
    }
#endif
    if (munmap(base, len) != 0) {
      std::fprintf(stderr, "[vllm placed_memory] munmap(%p, %zu) failed: %s\n",
                   base, len, errno_str(errno).c_str());
      return;
    }
    g_released[kNuma] += static_cast<int64_t>(len);
  }
};

void mbind_range(void* base, const Range& r, int64_t node) {
  std::vector<unsigned long> mask(static_cast<size_t>(node) / 64 + 1, 0);
  mask[node / 64] = 1ul << (node % 64);
  unsigned long maxnode = mask.size() * 64 + 1;
  char* addr = static_cast<char*>(base) + r.begin;
  long rc = syscall(SYS_mbind, addr, r.end - r.begin, kMpolBind, mask.data(),
                    maxnode, kMpolMfStrict | kMpolMfMove);
  int e = errno;
  STD_TORCH_CHECK(rc == 0, "mbind(", range_str(base, r.begin, r.end - r.begin),
                  ", MPOL_BIND, node=", node, ") failed: ", errno_str(e),
                  e == EINVAL ? " [unaligned range or invalid node]"
                  : e == EIO  ? " [existing pages could not be moved]"
                  : e == EPERM ? " [MPOL_MF_MOVE_ALL needs CAP_SYS_NICE]"
                               : "");
}

std::shared_ptr<NumaMapping> numa_alloc(const std::vector<Range>& ranges,
                                        size_t len, int64_t cpu_node,
                                        int64_t gpu_node) {
  auto m = std::make_shared<NumaMapping>();
  void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  STD_TORCH_CHECK(p != MAP_FAILED, "mmap(len=", len,
                  ", PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS) failed: ",
                  errno_str(errno));
  m->base = p;
  m->len = len;
  g_mapped[kNuma] += static_cast<int64_t>(len);
  // A transparent huge page faulted before its ranges are bound keeps them on
  // its node, and mbind still succeeds: disable THP before any bind or touch.
  STD_TORCH_CHECK(madvise(p, len, MADV_NOHUGEPAGE) == 0,
                  "madvise(", range_str(p, 0, len),
                  ", MADV_NOHUGEPAGE) failed: ", errno_str(errno));
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  std::vector<unsigned char> resident(len / page);
  STD_TORCH_CHECK(mincore(p, len, resident.data()) == 0, "mincore(",
                  range_str(p, 0, len), ") failed: ", errno_str(errno));
  for (size_t i = 0; i < resident.size(); ++i) {
    STD_TORCH_CHECK(!(resident[i] & 1), "placed_alloc: page at offset ",
                    i * page, " is resident before mbind");
  }
  for (const Range& r : ranges) {
    mbind_range(p, r, r.on_gpu ? gpu_node : cpu_node);
  }
  // Fault every page in now, under its range's policy, before any weight is
  // written (by CPU or GPU) or any kernel reads it.
  if (madvise(p, len, MADV_POPULATE_WRITE) != 0) {
    int e = errno;
    STD_TORCH_CHECK(e == EINVAL, "madvise(", range_str(p, 0, len),
                    ", MADV_POPULATE_WRITE) failed: ", errno_str(e),
                    e == ENOMEM ? " [a bound NUMA node is out of memory]" : "");
    // Kernel without MADV_POPULATE_WRITE (< 5.14): touch every page.
    for (size_t off = 0; off < len; off += page) {
      static_cast<volatile char*>(p)[off] = 0;
    }
  }
#ifndef USE_ROCM
  // ATS already lets kernels read the range; registering makes CUDA know the
  // pointer, which Triton's launcher requires (cuPointerGetAttribute). Pages
  // are populated and bound first, so pinning keeps them on their nodes;
  // GH200 measurements showed no read-bandwidth change on either node.
  cudaError_t e = cudaHostRegister(p, len, cudaHostRegisterPortable);
  STD_TORCH_CHECK(e == cudaSuccess, "cudaHostRegister(", range_str(p, 0, len),
                  ") failed: ", cudaGetErrorString(e));
  m->registered = true;
#endif
  return m;
}

#ifndef USE_ROCM
// ------------------------------------------------------------------- egm
template <typename Fn>
Fn driver_fn(const char* name) {
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult status;
  cudaError_t err = cudaGetDriverEntryPointByVersion(
      name, &fn, 12000, cudaEnableDefault, &status);
  STD_TORCH_CHECK(
      err == cudaSuccess && status == cudaDriverEntryPointSuccess && fn,
      "cudaGetDriverEntryPointByVersion(", name,
      ") failed: ", cudaGetErrorString(err), " status=", int(status));
  return reinterpret_cast<Fn>(fn);
}

struct Driver {
  CUresult (*reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr,
                      unsigned long long);
  CUresult (*addr_free)(CUdeviceptr, size_t);
  CUresult (*create)(CUmemGenericAllocationHandle*, size_t,
                     const CUmemAllocationProp*, unsigned long long);
  CUresult (*map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle,
                  unsigned long long);
  CUresult (*unmap)(CUdeviceptr, size_t);
  CUresult (*release)(CUmemGenericAllocationHandle);
  CUresult (*set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
  CUresult (*granularity)(size_t*, const CUmemAllocationProp*,
                          CUmemAllocationGranularity_flags);
  CUresult (*error_string)(CUresult, const char**);
};

const Driver& driver() {
  static const Driver d{
      driver_fn<decltype(Driver::reserve)>("cuMemAddressReserve"),
      driver_fn<decltype(Driver::addr_free)>("cuMemAddressFree"),
      driver_fn<decltype(Driver::create)>("cuMemCreate"),
      driver_fn<decltype(Driver::map)>("cuMemMap"),
      driver_fn<decltype(Driver::unmap)>("cuMemUnmap"),
      driver_fn<decltype(Driver::release)>("cuMemRelease"),
      driver_fn<decltype(Driver::set_access)>("cuMemSetAccess"),
      driver_fn<decltype(Driver::granularity)>(
          "cuMemGetAllocationGranularity"),
      driver_fn<decltype(Driver::error_string)>("cuGetErrorString"),
  };
  return d;
}

std::string cu_str(CUresult r) {
  const char* s = nullptr;
  driver().error_string(r, &s);
  return std::to_string(int(r)) + " (" + (s ? s : "unknown") + ")";
}

  #define PLACED_CU_CHECK(call, ...)                                    \
    do {                                                                \
      CUresult _r = (call);                                             \
      STD_TORCH_CHECK(_r == CUDA_SUCCESS, #call, " [", __VA_ARGS__,     \
                      "] failed: ", cu_str(_r));                        \
    } while (0)

CUmemAllocationProp egm_prop(bool on_gpu, int64_t device, int64_t cpu_node) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type =
      on_gpu ? CU_MEM_LOCATION_TYPE_DEVICE : CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = static_cast<int>(on_gpu ? device : cpu_node);
  return prop;
}

size_t egm_granularity(int64_t device, int64_t cpu_node) {
  size_t gran = 0;
  for (bool on_gpu : {true, false}) {
    CUmemAllocationProp prop = egm_prop(on_gpu, device, cpu_node);
    size_t g = 0;
    PLACED_CU_CHECK(driver().granularity(&g, &prop,
                                         CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                    "device=", device, " cpu_node=", cpu_node);
    gran = std::max(gran, g);
  }
  return gran;
}

struct EgmMapping {
  CUdeviceptr base = 0;
  size_t len = 0;
  std::vector<std::pair<size_t, size_t>> mapped;  // (offset, length)
  ~EgmMapping() {
    if (base == 0) return;
    for (auto [off, n] : mapped) {
      CUresult r = driver().unmap(base + off, n);
      if (r != CUDA_SUCCESS) {
        std::fprintf(stderr,
                     "[vllm placed_memory] cuMemUnmap(0x%llx+%zu, %zu) failed: "
                     "%s\n",
                     static_cast<unsigned long long>(base), off, n,
                     cu_str(r).c_str());
      }
    }
    CUresult r = driver().addr_free(base, len);
    if (r != CUDA_SUCCESS) {
      std::fprintf(stderr,
                   "[vllm placed_memory] cuMemAddressFree(0x%llx, %zu) "
                   "failed: %s\n",
                   static_cast<unsigned long long>(base), len,
                   cu_str(r).c_str());
      return;
    }
    g_released[kEgm] += static_cast<int64_t>(len);
  }
};

std::shared_ptr<EgmMapping> egm_alloc(const std::vector<Range>& ranges,
                                      size_t len, int64_t device,
                                      int64_t cpu_node) {
  const Driver& d = driver();
  const size_t gran = egm_granularity(device, cpu_node);
  auto m = std::make_shared<EgmMapping>();
  PLACED_CU_CHECK(d.reserve(&m->base, len, gran, 0, 0), "len=", len,
                  " align=", gran);
  m->len = len;
  g_mapped[kEgm] += static_cast<int64_t>(len);
  for (const Range& r : ranges) {
    const size_t n = r.end - r.begin;
    CUmemAllocationProp prop = egm_prop(r.on_gpu, device, cpu_node);
    CUmemGenericAllocationHandle h;
    PLACED_CU_CHECK(d.create(&h, n, &prop, 0), "len=", n,
                    r.on_gpu ? " DEVICE " : " HOST_NUMA ",
                    r.on_gpu ? device : cpu_node);
    CUresult mr = d.map(m->base + r.begin, n, 0, h, 0);
    CUresult rr = d.release(h);  // the mapping keeps the memory alive
    PLACED_CU_CHECK(mr, "offset=", r.begin, " len=", n);
    m->mapped.emplace_back(r.begin, n);
    PLACED_CU_CHECK(rr, "offset=", r.begin);
  }
  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = static_cast<int>(device);
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  PLACED_CU_CHECK(d.set_access(m->base, len, &access, 1), "len=", len,
                  " device=", device);
  return m;
}
#endif  // USE_ROCM

}  // namespace

int64_t placed_granularity(int64_t backend, int64_t device, int64_t cpu_node) {
  if (backend == kNuma) return sysconf(_SC_PAGESIZE);
#ifndef USE_ROCM
  if (backend == kEgm) return static_cast<int64_t>(egm_granularity(device, cpu_node));
#endif
  STD_TORCH_CHECK(false, "placed_granularity: unsupported backend ", backend);
  return 0;
}

int64_t placed_alloc(int64_t nbytes, int64_t device,
                                   std::vector<int64_t> range_ends,
                                   std::vector<int64_t> range_on_gpu,
                                   int64_t backend, int64_t cpu_node,
                                   int64_t gpu_node) {
  const size_t gran =
      static_cast<size_t>(placed_granularity(backend, device, cpu_node));
  std::vector<Range> ranges =
      check_ranges(nbytes, range_ends, range_on_gpu, gran);
  const size_t len = static_cast<size_t>(nbytes);
  void* ptr = nullptr;
  std::shared_ptr<void> owner;
  if (backend == kNuma) {
    auto m = numa_alloc(ranges, len, cpu_node, gpu_node);
    ptr = m->base;
    owner = m;
  } else {
#ifndef USE_ROCM
    struct DeviceGuard {
      int prev = 0;
      explicit DeviceGuard(int64_t dev) {
        STD_TORCH_CHECK(cudaGetDevice(&prev) == cudaSuccess, "cudaGetDevice");
        STD_TORCH_CHECK(cudaSetDevice(static_cast<int>(dev)) == cudaSuccess,
                        "cudaSetDevice(", dev, ")");
      }
      ~DeviceGuard() { cudaSetDevice(prev); }
    } guard(device);
    auto m = egm_alloc(ranges, len, device, cpu_node);
    ptr = reinterpret_cast<void*>(m->base);
    owner = m;
#endif
  }
  auto* pack = new PlacedDLPack{};
  pack->shape[0] = nbytes;
  pack->owner = std::move(owner);
  DlpTensor& t = pack->managed.dl_tensor;
  t.data = ptr;
  t.device = {kDLCUDA, static_cast<int32_t>(device)};
  t.ndim = 1;
  t.dtype = {kDLUInt, 8, 1};
  t.shape = pack->shape;
  t.strides = nullptr;  // compact
  t.byte_offset = 0;
  pack->managed.manager_ctx = pack;
  pack->managed.deleter = placed_dlpack_deleter;
  return static_cast<int64_t>(reinterpret_cast<intptr_t>(&pack->managed));
}

std::vector<int64_t> placed_memory_stats() {
  return {g_mapped[kNuma].load(), g_released[kNuma].load(),
          g_mapped[kEgm].load(), g_released[kEgm].load()};
}

// [GPU memory NUMA node, nearest CPU NUMA node, pageableMemoryAccess,
//  pageableMemoryAccessUsesHostPageTables] of `device`; ids are -1 if absent.
std::vector<int64_t> placed_device_numa(int64_t device) {
#ifndef USE_ROCM
  const int dev = static_cast<int>(device);
  auto attr = [dev](cudaDeviceAttr a, const char* name) {
    int v = -1;
    cudaError_t e = cudaDeviceGetAttribute(&v, a, dev);
    STD_TORCH_CHECK(e == cudaSuccess, "cudaDeviceGetAttribute(", name,
                    ", device=", dev, ") failed: ", cudaGetErrorString(e));
    return static_cast<int64_t>(v);
  };
  int64_t gpu_node = attr(cudaDevAttrNumaConfig, "NumaConfig") ==
                             cudaDeviceNumaConfigNumaNode
                         ? attr(cudaDevAttrNumaId, "NumaId")
                         : -1;
  return {gpu_node, attr(cudaDevAttrHostNumaId, "HostNumaId"),
          attr(cudaDevAttrPageableMemoryAccess, "PageableMemoryAccess"),
          attr(cudaDevAttrPageableMemoryAccessUsesHostPageTables,
               "PageableMemoryAccessUsesHostPageTables")};
#else
  return {-1, -1, 0, 0};
#endif
}
