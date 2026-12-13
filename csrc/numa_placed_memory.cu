// CUDA tensors whose memory is one anonymous mapping with each page range
// bound to a chosen NUMA node. On coherent CPU-GPU systems whose driver
// exposes GPU memory as a NUMA node (GH200 with
// NVreg_CoherentGPUMemoryMode=numa), the GPU reads every page in place through
// ATS, so one tensor can keep some slabs in GPU memory and the rest in CPU
// memory. Built only where numa.h and numaif.h exist; libnuma is loaded on
// first use, so the extension gains no run-time dependency.

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "torch_utils.h"

#ifndef MADV_POPULATE_WRITE
  #define MADV_POPULATE_WRITE 23  // Linux 5.14; older libc headers lack it
#endif

namespace {

struct LibNuma {
  decltype(&::numa_available) available;
  decltype(&::numa_num_possible_nodes) num_possible_nodes;
  decltype(&::numa_node_size64) node_size64;
  decltype(&::mbind) mbind;
  decltype(&::move_pages) move_pages;
  decltype(&::get_mempolicy) get_mempolicy;
};

template <class F>
F symbol(void* lib, const char* name) {
  void* fn = dlsym(lib, name);
  STD_TORCH_CHECK(fn != nullptr, "libnuma.so.1 has no symbol ", name);
  return reinterpret_cast<F>(fn);
}

const LibNuma& libnuma() {
  static const LibNuma lib = [] {
    void* h = dlopen("libnuma.so.1", RTLD_NOW | RTLD_LOCAL);
    STD_TORCH_CHECK(h != nullptr,
                    "NUMA placed memory needs libnuma (install numactl-libs "
                    "or libnuma1): ",
                    dlerror());
    LibNuma l{
        symbol<decltype(&::numa_available)>(h, "numa_available"),
        symbol<decltype(&::numa_num_possible_nodes)>(h,
                                                     "numa_num_possible_nodes"),
        symbol<decltype(&::numa_node_size64)>(h, "numa_node_size64"),
        symbol<decltype(&::mbind)>(h, "mbind"),
        symbol<decltype(&::move_pages)>(h, "move_pages"),
        symbol<decltype(&::get_mempolicy)>(h, "get_mempolicy"),
    };
    STD_TORCH_CHECK(l.available() >= 0,
                    "numa_available() < 0: the kernel has no NUMA support");
    return l;
  }();
  return lib;
}

size_t page_size() { return static_cast<size_t>(sysconf(_SC_PAGESIZE)); }

// A node mask as mbind and get_mempolicy take it: maxnode bits, the extra one
// for the kernel's historical off-by-one, as libnuma passes it.
struct NodeMask {
  explicit NodeMask(int node = -1)
      : maxnode(libnuma().num_possible_nodes() + 1),
        words((maxnode + 8 * sizeof(unsigned long) - 1) /
              (8 * sizeof(unsigned long))) {
    if (node >= 0) {
      words[node / (8 * sizeof(unsigned long))] |=
          1UL << (node % (8 * sizeof(unsigned long)));
    }
  }
  // The only node set, or -1.
  int single_node() const {
    int found = -1;
    for (unsigned long n = 0; n < maxnode; ++n) {
      if (words[n / (8 * sizeof(unsigned long))] >>
              (n % (8 * sizeof(unsigned long))) &
          1UL) {
        if (found >= 0) return -1;
        found = static_cast<int>(n);
      }
    }
    return found;
  }
  unsigned long maxnode;
  std::vector<unsigned long> words;
};

struct Range {
  size_t end;  // byte offset in the mapping; the range starts at the previous
  int node;
};

struct Mapping {
  char* base;
  size_t size;  // page-rounded
  int device;
  std::vector<Range> ranges;
  bool registered = false;
};

std::mutex registry_mutex;
std::map<uintptr_t, Mapping> live;  // by base address
std::vector<Mapping> deferred;      // freed while the stream was capturing
std::atomic<int64_t> mapped_bytes{0};
std::atomic<int64_t> released_bytes{0};

void check_errno(bool ok, const std::string& call, const char* hint = "") {
  const int err = errno;
  STD_TORCH_CHECK(ok, call, " failed: errno ", err, " (", std::strerror(err),
                  ")", hint);
}

void check_cuda(cudaError_t err, const std::string& call) {
  STD_TORCH_CHECK(err == cudaSuccess, call,
                  " failed: ", cudaGetErrorString(err));
}

std::string hex(const void* p) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%p", p);
  return buf;
}

void check_ats(int device) {
  int pageable = 0, host_tables = 0;
  check_cuda(cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess,
                                    device),
             "cudaDeviceGetAttribute(PageableMemoryAccess)");
  check_cuda(cudaDeviceGetAttribute(
                 &host_tables,
                 cudaDevAttrPageableMemoryAccessUsesHostPageTables, device),
             "cudaDeviceGetAttribute(PageableMemoryAccessUsesHostPageTables)");
  STD_TORCH_CHECK(
      pageable && host_tables, "CUDA device ", device,
      " does not read pageable CPU memory through ATS "
      "(pageableMemoryAccess=",
      pageable, ", usesHostPageTables=", host_tables,
      "); NUMA placed memory needs a coherent system such as GH200");
}

// MPOL_MF_STRICT without MPOL_MF_MOVE also verifies pages that already exist.
void bind(const Mapping& m) {
  size_t begin = 0;
  for (const Range& r : m.ranges) {
    NodeMask mask(r.node);
    check_errno(
        libnuma().mbind(m.base + begin, r.end - begin, MPOL_BIND,
                        mask.words.data(), mask.maxnode, MPOL_MF_STRICT) == 0,
        "mbind(" + hex(m.base + begin) + ", " + std::to_string(r.end - begin) +
            ", MPOL_BIND, node " + std::to_string(r.node) + ")",
        "; EIO: pages already exist on another node");
    begin = r.end;
  }
}

// The only release path: wait for queued kernels that read the mapping, then
// unregister and unmap. Never throws, as it runs from a storage deleter; a
// failure leaves the bytes counted as live.
void unmap(Mapping& m) noexcept {
  try {
    torch::stable::accelerator::DeviceGuard guard(m.device);
    const cudaError_t synced = cudaDeviceSynchronize();
    if (synced == cudaErrorCudartUnloading) return;  // the process is exiting
    check_cuda(synced, "cudaDeviceSynchronize");
    if (m.registered) {
      check_cuda(cudaHostUnregister(m.base),
                 "cudaHostUnregister(" + hex(m.base) + ")");
    }
    check_errno(munmap(m.base, m.size) == 0,
                "munmap(" + hex(m.base) + ", " + std::to_string(m.size) + ")");
    released_bytes += static_cast<int64_t>(m.size);
  } catch (const std::exception& e) {
    std::fprintf(stderr,
                 "vLLM NUMA placed memory: leaking %zu bytes at %p: %s\n",
                 m.size, static_cast<void*>(m.base), e.what());
  }
}

// Synchronizing during CUDA graph capture would invalidate the capture.
bool capturing(int device) noexcept {
  try {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(get_current_cuda_stream(device), &status) !=
               cudaSuccess ||
           status != cudaStreamCaptureStatusNone;
  } catch (const std::exception&) {
    return true;
  }
}

void release(void* base) noexcept {
  Mapping m;
  {
    std::lock_guard<std::mutex> lock(registry_mutex);
    auto it = live.find(reinterpret_cast<uintptr_t>(base));
    if (it == live.end()) return;
    m = std::move(it->second);
    live.erase(it);
    if (capturing(m.device)) {
      deferred.push_back(std::move(m));
      return;
    }
  }
  unmap(m);
}

void flush_deferred() {
  std::vector<Mapping> ready;
  {
    std::lock_guard<std::mutex> lock(registry_mutex);
    for (auto it = deferred.begin(); it != deferred.end();) {
      if (capturing(it->device)) {
        ++it;
      } else {
        ready.push_back(std::move(*it));
        it = deferred.erase(it);
      }
    }
  }
  for (Mapping& m : ready) unmap(m);
}

}  // namespace

// The NUMA node of the CPU memory nearest to `device`, after checking that the
// device reads pageable CPU memory through ATS.
int64_t numa_cuda_host_node(int64_t device) {
  check_ats(static_cast<int>(device));
  int node = -1;
  check_cuda(cudaDeviceGetAttribute(&node, cudaDevAttrHostNumaId,
                                    static_cast<int>(device)),
             "cudaDeviceGetAttribute(HostNumaId)");
  STD_TORCH_CHECK(node >= 0, "CUDA device ", device, " has no host NUMA node");
  return node;
}

// A uint8 CUDA tensor of `nbytes` on `device` whose page-rounded mapping is
// bound range by range: range i ends at byte range_ends[i] (the previous range
// ends where it starts) and lives on NUMA node range_nodes[i]. Every page is
// resident before it returns.
torch::stable::Tensor numa_placed_empty(int64_t nbytes,
                                        const std::vector<int64_t>& range_ends,
                                        const std::vector<int64_t>& range_nodes,
                                        int64_t device) {
  const size_t page = page_size();
  STD_TORCH_CHECK(nbytes > 0, "numa_placed_empty: nbytes must be > 0");
  const size_t size = (static_cast<size_t>(nbytes) + page - 1) / page * page;
  STD_TORCH_CHECK(
      !range_ends.empty() && range_ends.size() == range_nodes.size(),
      "numa_placed_empty: need one node per range end, got ", range_ends.size(),
      " ends and ", range_nodes.size(), " nodes");
  Mapping m{nullptr, size, static_cast<int>(device), {}};
  const int possible = libnuma().num_possible_nodes();
  size_t begin = 0;
  for (size_t i = 0; i < range_ends.size(); ++i) {
    const size_t end = static_cast<size_t>(range_ends[i]);
    const int node = static_cast<int>(range_nodes[i]);
    STD_TORCH_CHECK(range_ends[i] > 0 && end > begin && end % page == 0,
                    "numa_placed_empty: range ", i, " [", begin, ", ",
                    range_ends[i], ") is empty or not a multiple of the ", page,
                    "-byte page");
    STD_TORCH_CHECK(node >= 0 && node < possible &&
                        libnuma().node_size64(node, nullptr) > 0,
                    "numa_placed_empty: NUMA node ", node,
                    " has no memory; GPU memory is a NUMA node only when the "
                    "NVIDIA driver runs with NVreg_CoherentGPUMemoryMode=numa");
    m.ranges.push_back({end, node});
    begin = end;
  }
  STD_TORCH_CHECK(begin == size, "numa_placed_empty: ranges cover ", begin,
                  " bytes, the mapping of ", nbytes, " bytes has ", size);
  check_ats(m.device);
  flush_deferred();

  void* base = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  check_errno(base != MAP_FAILED, "mmap(len=" + std::to_string(size) + ")");
  m.base = static_cast<char*>(base);
  mapped_bytes += static_cast<int64_t>(size);
  try {
    // A transparent huge page would fault whole onto one node before binding.
    check_errno(madvise(base, size, MADV_NOHUGEPAGE) == 0,
                "madvise(" + hex(base) + ", " + std::to_string(size) +
                    ", MADV_NOHUGEPAGE)");
    bind(m);
    check_errno(
        madvise(base, size, MADV_POPULATE_WRITE) == 0,
        "madvise(" + hex(base) + ", " + std::to_string(size) +
            ", MADV_POPULATE_WRITE)",
        "; ENOMEM: a bound node is out of memory, EINVAL: Linux < 5.14");
    {
      // Triton validates kernel pointers with the driver, which rejects
      // unregistered pageable memory.
      torch::stable::accelerator::DeviceGuard guard(m.device);
      check_cuda(
          cudaHostRegister(base, size, cudaHostRegisterDefault),
          "cudaHostRegister(" + hex(base) + ", " + std::to_string(size) + ")");
      m.registered = true;
      void* device_ptr = nullptr;
      check_cuda(cudaHostGetDevicePointer(&device_ptr, base, 0),
                 "cudaHostGetDevicePointer(" + hex(base) + ")");
      STD_TORCH_CHECK(device_ptr == base, "cudaHostGetDevicePointer(",
                      hex(base), ") returned another address ",
                      hex(device_ptr));
    }
    // cudaHostRegister replaces the policy with one preferring the CPU node,
    // under which the driver migrates GPU-node pages; bind again.
    bind(m);
  } catch (...) {
    unmap(m);
    throw;
  }

  {
    std::lock_guard<std::mutex> lock(registry_mutex);
    live.emplace(reinterpret_cast<uintptr_t>(base), m);
  }
  try {
    return torch::stable::from_blob(
        base, {nbytes}, {1},
        torch::stable::Device(torch::headeronly::DeviceType::CUDA, m.device),
        torch::headeronly::ScalarType::Byte, [](void* p) { release(p); });
  } catch (...) {
    release(base);
    throw;
  }
}

// The ranges of the placed mapping that starts at `t`'s data pointer, as
// [end_0, node_0, end_1, node_1, ...], or [] if no live mapping starts there.
std::vector<int64_t> numa_placed_ranges(const torch::stable::Tensor& t) {
  std::lock_guard<std::mutex> lock(registry_mutex);
  auto it = live.find(reinterpret_cast<uintptr_t>(t.data_ptr()));
  std::vector<int64_t> out;
  if (it == live.end()) return out;
  for (const Range& r : it->second.ranges) {
    out.push_back(static_cast<int64_t>(r.end));
    out.push_back(r.node);
  }
  return out;
}

// For each page of `t`'s page-aligned bytes, an int32 pair on the CPU: the
// node the page is on (a negative errno such as -ENOENT if not present) and
// the node its policy binds it to (-1 if the policy is not MPOL_BIND to one
// node).
torch::stable::Tensor numa_page_nodes(const torch::stable::Tensor& t) {
  const size_t page = page_size();
  char* base = static_cast<char*>(t.data_ptr());
  STD_TORCH_CHECK(reinterpret_cast<uintptr_t>(base) % page == 0,
                  "numa_page_nodes: data pointer ", hex(base),
                  " is not page-aligned");
  const size_t nbytes = static_cast<size_t>(t.numel()) * t.element_size();
  const int64_t pages = static_cast<int64_t>((nbytes + page - 1) / page);
  torch::stable::Tensor out = torch::stable::empty(
      {pages, 2}, torch::headeronly::ScalarType::Int, std::nullopt,
      torch::stable::Device(torch::headeronly::DeviceType::CPU));
  int32_t* nodes = static_cast<int32_t*>(out.mutable_data_ptr());
  constexpr int64_t chunk = 1 << 16;
  std::vector<void*> addrs(chunk);
  std::vector<int> status(chunk);
  NodeMask mask;
  for (int64_t first = 0; first < pages; first += chunk) {
    const int64_t n = std::min(chunk, pages - first);
    for (int64_t i = 0; i < n; ++i) addrs[i] = base + (first + i) * page;
    check_errno(
        libnuma().move_pages(0, n, addrs.data(), nullptr, status.data(), 0) ==
            0,
        "move_pages(" + hex(addrs[0]) + ", " + std::to_string(n) + " pages)");
    for (int64_t i = 0; i < n; ++i) {
      int mode = 0;
      std::fill(mask.words.begin(), mask.words.end(), 0UL);
      check_errno(
          libnuma().get_mempolicy(&mode, mask.words.data(), mask.maxnode,
                                  addrs[i], MPOL_F_ADDR) == 0,
          "get_mempolicy(" + hex(addrs[i]) + ", MPOL_F_ADDR)");
      nodes[2 * (first + i)] = status[i];
      nodes[2 * (first + i) + 1] = mode == MPOL_BIND ? mask.single_node() : -1;
    }
  }
  return out;
}

// Bytes mapped and not yet released, after releasing those deferred by graph
// capture.
int64_t numa_placed_live_bytes() {
  flush_deferred();
  return mapped_bytes - released_bytes;
}

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def("numa_cuda_host_node(int device) -> int");
  ops.def(
      "numa_placed_empty(int nbytes, int[] range_ends, int[] range_nodes, "
      "int device) -> Tensor");
  ops.def("numa_placed_ranges(Tensor t) -> int[]");
  ops.def("numa_page_nodes(Tensor t) -> Tensor");
  ops.def("numa_placed_live_bytes() -> int");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CompositeExplicitAutograd, ops) {
  ops.impl("numa_cuda_host_node", TORCH_BOX(&numa_cuda_host_node));
  ops.impl("numa_placed_empty", TORCH_BOX(&numa_placed_empty));
  ops.impl("numa_placed_live_bytes", TORCH_BOX(&numa_placed_live_bytes));
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("numa_placed_ranges", TORCH_BOX(&numa_placed_ranges));
  ops.impl("numa_page_nodes", TORCH_BOX(&numa_page_nodes));
}
