#pragma once

#include <bpurt/status.h>

#include <cstdint>
#include <string>
#include <vector>

namespace bllm {

/// One .hbm loaded right now, and the runtime that runs it.
struct ModelRuntime {
  std::string path;
  std::string runtime;  ///< "bpurt" or "dnn" (libdnn)
  std::string reason;   ///< why libdnn: what bpurt refused, or "BLLM_RUNTIME=dnn"; "" on bpurt
};

/// The BPU runtimes this process uses.
///
/// BLLM runs its graphs on bpurt, its own BPU runtime, which reads the .hbm itself and talks
/// only to the board's driver library (libbpu). A file bpurt refuses runs on the vendor
/// runtime, libdnn, instead; BLLM_RUNTIME=dnn puts every model of the process there.
///
/// BLLM does not ship the hobot SDK: it links against the copy that came with the board's OS
/// image, so libdnn always matches the board's firmware and BPU. When results look wrong on
/// one board but not another, these fields say which runtime was in play — in particular
/// `dnn_library`, the file libdnn was resolved from (normally under /usr/hobot/lib; anything
/// else means another copy is shadowing the board's).
struct RuntimeInfo {
  std::string dnn_version;    ///< hbDNNGetVersion()
  std::string ucp_version;    ///< hbUCPGetVersion()
  std::string soc_name;       ///< hbUCPGetSocName(), e.g. "D-Robotics RDK S100P V1P0"
  std::string dnn_library;    ///< path libdnn was loaded from ("" if unknown)
  std::string cpu_ops;        ///< BLLM's CPU kernels in libdnn: "on", or "off: <why>" (enableCpuOps())
  std::string runtime;        ///< where models load from now on: "bpurt", or "dnn" (BLLM_RUNTIME=dnn)
  std::string bpurt_version;  ///< bpurt::version() of the libbpurt loaded, "major.minor.patch"
  std::string bpurt_library;  ///< path libbpurt was loaded from ("" if unknown)
  std::vector<ModelRuntime> models;  ///< every .hbm loaded right now
};

/// Query the runtimes. Cheap; safe to call before any model is loaded.
RuntimeInfo runtimeInfo();

/// One line naming the runtime of every model loaded right now, e.g.
/// "bpurt: model.hbm, visual.hbm" or "dnn: model.hbm (BLLM_RUNTIME=dnn)". For a program's log.
std::string runtimeSummary();

/// Use BLLM's own kernel for the matrix products a graph leaves on the CPU, in libdnn.
///
/// bpurt runs a graph's CPU nodes on kernels of its own, the same arithmetic, so this matters
/// only for models on libdnn. The Qwen3.5 prefill graphs carry hundreds of these products per
/// chunk and libdnn does them on one core; with this kernel the time to first token is
/// 1.5–1.9x shorter. BLLM calls this before it loads its first model on libdnn, so there is
/// normally nothing to do. libdnn picks its kernels up once per process, at the first model
/// load, so in a program where another library loads a model on libdnn first, call this before
/// that (in Python, `import bllm` does).
///
/// Without effect — libdnn's kernels stay — when the library is not installed, on a hobot
/// runtime it was not tested with, or with BLLM_CPU_OPS=0 in the environment.
/// runtimeInfo().cpu_ops says which. BLLM_CPU_OPS_THREADS sets the cores used, on either
/// runtime (default 2, or 4 on a board with 12 cores or more).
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
