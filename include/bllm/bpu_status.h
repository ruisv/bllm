#pragma once

// BPU memory and BPU load, read from files only: nothing is allocated, nothing is submitted.
//
// This header depends on the C++ standard library alone, so tools that only watch the BPU
// (bputop) build without the hobot SDK.

#include <cstdint>
#include <string>
#include <vector>

namespace bllm {

/// One ION region the board's device tree reserves.
struct IonRegion {
  std::string name;  ///< node name without the address: "ion_carveout", "ion_cma", ...
  uint64_t size = 0;
};

/// A process that holds BPU memory or has the BPU open.
struct BpuMemoryUser {
  int pid = 0;
  std::string name;      ///< the command name (/proc/<pid>/comm)
  std::string user;      ///< the owner's login name, or the uid as a number
  uint64_t bytes = 0;    ///< ION buffers this process holds; shared ones count here in full
  uint32_t buffers = 0;  ///< how many
  bool uses_bpu = false; ///< has a BPU device open: it submits work, not just holds memory
};

/// BPU memory: the ION regions the device tree reserves, and what processes hold of them.
///
/// Every BPU buffer — a model's weights, a runtime's inputs, outputs and scratch — is an ION
/// buffer, and the kernel shows each one a process holds as a dma-buf in /proc/<pid>/fdinfo
/// (size, exporter "ion") and, while mapped, in /proc/<pid>/maps. Summing those, each buffer
/// once, gives what is in use without allocating anything. The alternative, allocating until
/// nothing is left, makes other processes' allocations fail meanwhile, and ION's error path for
/// a failed multi-region allocation can crash the kernel.
///
/// Not seen: buffers a kernel driver holds for itself (camera and codec pipelines allocate some
/// inside the kernel), and — unless running as root — processes of other users. `free` is
/// therefore an upper bound; `complete` says whether every process could be inspected.
struct BpuMemory {
  std::vector<IonRegion> regions;  ///< every ION region, in device-tree order
  uint64_t capacity = 0;           ///< the regions BPU memory comes from (on-chip SRAM excluded)
  /// The largest region cached memory (weights, BLLM's buffers) comes from. Where one allocation
  /// cannot span regions (RDK S600), no graph larger than this can load at all.
  uint64_t largest_region = 0;
  /// One allocation may be pieced together from several regions (RDK S100 / S100P), so a graph
  /// is limited by the total free memory rather than by one region.
  bool spans_regions = false;
  uint64_t used = 0;                 ///< held by the processes in `users`, each buffer once
  uint64_t free = 0;                 ///< capacity - used (an upper bound, see above)
  std::vector<BpuMemoryUser> users;  ///< processes holding BPU memory, largest first
  bool complete = false;             ///< every process was inspected (true when run as root)
};

/// Read BPU memory use. Cheap (a few ms with a few hundred processes); safe to call any time,
/// from any process, without the BPU runtime. `proc` and `device_tree` are for tests.
BpuMemory bpuMemory(const std::string& proc = "/proc",
                    const std::string& device_tree = "/proc/device-tree");

/// The ION buffers one process holds, in bytes (shared buffers count in full). The process's
/// own figure is exact: what a model took is the difference before and after loading it.
uint64_t bpuMemoryOf(int pid, const std::string& proc = "/proc");

/// One BPU core.
struct BpuCore {
  int index = 0;
  int load = -1;         ///< percent busy, averaged by the driver over about the last second
  int queue_free = -1;   ///< free slots in the core's hardware queue
  std::string power;     ///< "active" or "suspended" (runtime power management)
  uint64_t freq = 0;     ///< the frequency the governor last set, Hz
  uint64_t min_freq = 0, max_freq = 0;
  std::string governor;  ///< devfreq governor: "performance", "simple_ondemand", ...
};

/// BPU load, frequency and temperature. -1 / 0 / "" / NaN where the board does not say.
struct BpuStatus {
  std::string board;  ///< /proc/device-tree/model, e.g. "D-Robotics RDK S100P V1P0"
  int load = -1;      ///< all cores, percent
  std::vector<BpuCore> cores;
  double temp_c;      ///< the BPU's thermal sensor, degrees Celsius (NaN if none)
  BpuStatus();
};

/// Read the BPU's load and clocks from sysfs. Only attributes that read a counter under the
/// driver's lock are used: the ones that walk the driver's task or user lists, query the
/// firmware, or wake the BPU to read its clock are left alone. `sys` and `device_tree` are for
/// tests.
BpuStatus bpuStatus(const std::string& sys = "/sys",
                    const std::string& device_tree = "/proc/device-tree");

}  // namespace bllm
