#pragma once

#include <bpurt/status.h>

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
  std::string cpu_ops;      ///< BLLM's CPU kernels: "on", or "off: <why>" (enableCpuOps())
};

/// Query the loaded hobot runtime. Cheap; safe to call before any model is loaded.
RuntimeInfo runtimeInfo();

/// Use BLLM's own kernel for the matrix products a graph leaves on the CPU.
///
/// The Qwen3.5 prefill graphs carry hundreds of them per chunk and the runtime does them on
/// one core; with these the time to first token is 1.5–1.9x shorter. BLLM calls this before
/// it loads its first model, so there is normally nothing to do. The runtime picks its
/// kernels up once per process, at the first model load, so in a program where another
/// library loads a model first, call this before that (in Python, `import bllm` does).
///
/// Without effect — the runtime's kernels stay — when the library is not installed, on a
/// hobot runtime it was not tested with, or with BLLM_CPU_OPS=0 in the environment.
/// runtimeInfo().cpu_ops says which. BLLM_CPU_OPS_THREADS sets the cores used (default 2, or
/// 4 on a board with 12 cores or more).
void enableCpuOps();

/// BPU memory in use and free, and the BPU's load: bpurt's, read from /proc and sysfs,
/// nothing allocated (bpurt/status.h). The names stay available here.
using bpurt::BpuCore;
using bpurt::BpuMemory;
using bpurt::BpuMemoryUser;
using bpurt::BpuStatus;
using bpurt::IonRegion;
using bpurt::bpuMemory;
using bpurt::bpuMemoryOf;
using bpurt::bpuStatus;

}  // namespace bllm
