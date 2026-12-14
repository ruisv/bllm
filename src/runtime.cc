#include "bllm/runtime.h"

#include "bllm/native_graph.h"

#include <dlfcn.h>

#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include <hobot/dnn/hb_dnn.h>
#include <hobot/hb_ucp.h>
#include <hobot/hb_ucp_sys.h>

namespace bllm {

namespace {
std::string orEmpty(const char* s) { return s ? s : ""; }

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGranularity = 16 * kMiB;
// Totals are taken in blocks this large, then the gaps with smaller ones. Each block is a
// buffer the process holds open, so blocks of kGranularity alone could run into the
// open-file limit on a board with a lot of ION before the memory runs out.
constexpr uint64_t kChunk = 64 * kMiB;
constexpr uint64_t kCeiling = 64ull << 30;  // more than any S-series board reserves
// The ION regions are carved out of system memory and do not show in MemAvailable, so on
// the boards measured this never triggers. It guards an image whose allocator falls back to
// system memory, where taking every free block would end in the OOM killer.
constexpr uint64_t kMinAvailable = 1ull << 30;

uint64_t memAvailable() {
  std::FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return std::numeric_limits<uint64_t>::max();
  char line[256];
  unsigned long long kb = 0;
  bool found = false;
  while (std::fgets(line, sizeof line, f))
    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { found = true; break; }
  std::fclose(f);
  return found ? kb * 1024 : std::numeric_limits<uint64_t>::max();
}

using AllocFn = int32_t (*)(hbUCPSysMem*, uint64_t, int32_t);

// Allocate `size` and free it again. A block that leaves the system short of memory counts
// as not fitting (see kMinAvailable).
bool fits(AllocFn alloc, uint64_t size) {
  hbUCPSysMem m{};
  if (alloc(&m, size, 0) != 0) return false;
  const bool starved = memAvailable() < kMinAvailable;
  hbUCPFree(&m);
  return !starved;
}

uint64_t largestBlock(AllocFn alloc) {
  // Double until an allocation fails, then bisect between the last size that fit and the
  // first that did not. Both bounds stay multiples of kGranularity.
  uint64_t ok = 0, bad = 0;
  for (uint64_t s = kGranularity; s <= kCeiling; s *= 2) {
    if (!fits(alloc, s)) { bad = s; break; }
    ok = s;
  }
  if (bad == 0) return ok;
  while (bad - ok > kGranularity) {
    const uint64_t mid = ok + (bad - ok) / 2 / kGranularity * kGranularity;
    if (fits(alloc, mid)) ok = mid; else bad = mid;
  }
  return ok;
}

// Allocate until nothing more fits; the blocks stay in `held` for the caller to free.
uint64_t takeAll(AllocFn alloc, std::vector<hbUCPSysMem>& held) {
  uint64_t got = 0;
  for (uint64_t chunk = kChunk; chunk >= kGranularity; chunk /= 2) {
    while (got + chunk <= kCeiling && memAvailable() >= kMinAvailable) {
      hbUCPSysMem m{};
      if (alloc(&m, chunk, 0) != 0) break;
      held.push_back(m);
      got += chunk;
    }
  }
  return got;
}
}  // namespace

RuntimeInfo runtimeInfo() {
  RuntimeInfo info;
  info.dnn_version = orEmpty(hbDNNGetVersion());
  info.ucp_version = orEmpty(hbUCPGetVersion());
  info.soc_name = orEmpty(hbUCPGetSocName());
  // Ask the dynamic linker which file provided the libdnn symbol we call.
  Dl_info dl{};
  if (dladdr(reinterpret_cast<void*>(&hbDNNGetVersion), &dl) != 0) {
    info.dnn_library = orEmpty(dl.dli_fname);
  }
  info.cpu_ops = native_detail::cpuOpsStatus();
  return info;
}

BpuMemory probeBpuMemory(bool total) {
  BpuMemory r;
  r.granularity = kGranularity;
  r.largest_cached = largestBlock(&hbUCPMallocCached);
  r.largest_uncached = largestBlock(&hbUCPMalloc);
  if (total) {
    // Cached first, then uncached on top: where both come out of the same regions the
    // second finds them already taken, so nothing is counted twice.
    std::vector<hbUCPSysMem> held;
    r.total_cached = takeAll(&hbUCPMallocCached, held);
    r.total_uncached = takeAll(&hbUCPMalloc, held);
    for (auto& m : held) hbUCPFree(&m);
  }
  return r;
}

}  // namespace bllm
