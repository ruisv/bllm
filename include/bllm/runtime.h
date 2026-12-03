#pragma once

#include <cstdint>
#include <string>

namespace bllm {

/// The hobot runtime this process actually loaded.
///
/// BLLM does not ship the hobot SDK: it links against the copy that came with the
/// board's OS image, so the runtime always matches the board's firmware and BPU. When
/// results look wrong on one board but not another, these four fields say which runtime
/// was in play — in particular `dnn_library`, the file libdnn was resolved from (normally
/// under /usr/hobot/lib; anything else means another copy is shadowing the board's).
struct RuntimeInfo {
  std::string dnn_version;  ///< hbDNNGetVersion()
  std::string ucp_version;  ///< hbUCPGetVersion()
  std::string soc_name;     ///< hbUCPGetSocName(), e.g. "D-Robotics RDK S100P V1P0"
  std::string dnn_library;  ///< path libdnn was loaded from ("" if unknown)
};

/// Query the loaded hobot runtime. Cheap; safe to call before any model is loaded.
RuntimeInfo runtimeInfo();

/// BPU memory that is free right now, found by allocating it.
///
/// A graph's weights are loaded as ONE allocation, so two numbers decide whether a model
/// fits: the largest single block (no .hbm bigger than that loads, however much is free in
/// total) and the total. Both live in the ION regions the board's device tree reserves —
/// `hb_switch_ion.sh` resizes them — and the rest of system memory is out of the BPU's
/// reach. They are measured rather than read from the device tree because what other
/// processes hold, and how the regions are split, decide what is actually allocatable.
///
/// Weights and BLLM's own buffers are cached allocations; the runtime also takes some
/// uncached memory, which on some boards (S600) is a separate region.
struct BpuMemory {
  uint64_t largest_cached = 0;    ///< largest single cached block that can be allocated
  uint64_t largest_uncached = 0;  ///< largest single uncached block
  uint64_t total_cached = 0;      ///< cached memory allocatable at once (0 if not measured)
  uint64_t total_uncached = 0;    ///< uncached memory allocatable on top of that
  uint64_t granularity = 0;       ///< resolution of the numbers above, in bytes
};

/// Measure free BPU memory: the largest blocks by allocating and freeing one block at a time,
/// then with `total` every free block at once, freed again before returning. Either way it
/// briefly takes up to all the free BPU memory — on a board where one block can span the ION
/// regions (S100P), the largest block is nearly all of it — so a model another process loads
/// at that moment can fail to allocate. Takes 0.3 s with 7 GiB of ION (S600) to 3 s with
/// 15 GiB (S100P). The runtime logs each failed allocation to stderr. Board only.
BpuMemory probeBpuMemory(bool total = true);

}  // namespace bllm
