// enableCpuOps(): points libdnn at libbllm_cpu_ops.so (src/cpu_ops/plugin.cc). Models on
// bpurt do not need it: bpurt runs the CPU nodes on kernels of its own.
//
// libdnn reads HB_NN_CUSTOM_LIB_PATH (files separated by ':') once, when the first model of
// the process is loaded. So the variable has to be set before that load and can be put back
// after it.
#include <dlfcn.h>
#include <hobot/dnn/hb_dnn.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "bllm/native_graph.h"
#include "bllm/runtime.h"
#include "cpu_ops/runtime_version.h"

namespace bllm {
namespace {

constexpr const char* kEnv = "HB_NN_CUSTOM_LIB_PATH";

struct CpuOps {
  std::mutex m;
  bool asked = false;        // enableCpuOps() has run
  bool pending = false;      // the variable is set, no model has been loaded since
  std::string library;       // what we asked the runtime to load; empty = nothing
  std::string off;           // why the kernels are not in use
};
CpuOps& cpuOps() { static auto* s = new CpuOps; return *s; }

// Next to the library or program this code is in, in the lib/ beside its bin/, or — when
// libbllm_native is linked into the Python extension — up from site-packages/bllm/ in lib/.
std::string findLibrary() {
  if (const char* e = std::getenv("BLLM_CPU_OPS_LIB")) return access(e, R_OK) == 0 ? e : "";
  Dl_info dl{};
  if (dladdr(reinterpret_cast<void*>(&findLibrary), &dl) == 0 || !dl.dli_fname) return {};
  const std::string self = dl.dli_fname;
  const size_t slash = self.rfind('/');
  const std::string dir = slash == std::string::npos ? "." : self.substr(0, slash);
  for (const char* rel : {"/libbllm_cpu_ops.so", "/../lib/libbllm_cpu_ops.so",
                          "/../../../libbllm_cpu_ops.so"}) {
    const std::string path = dir + rel;
    if (access(path.c_str(), R_OK) == 0) return path;
  }
  return {};
}

bool isMapped(const std::string& library) {
  void* h = dlopen(library.c_str(), RTLD_LAZY | RTLD_NOLOAD);
  if (h) dlclose(h);
  return h != nullptr;
}

// Take our entry out of the variable again, and only ours: another library in the process
// may have added its own since (bcdl does the same), and the user's entries stay as they were.
void removeOurEntry(CpuOps& s) {
  s.pending = false;
  const char* cur = std::getenv(kEnv);
  if (!cur) return;
  std::string kept, all = cur;
  bool removed = false;
  for (size_t p = 0; p <= all.size();) {
    size_t q = all.find(':', p);
    if (q == std::string::npos) q = all.size();
    const std::string part = all.substr(p, q - p);
    if (!removed && part == s.library) removed = true;
    else if (!part.empty()) kept += (kept.empty() ? "" : ":") + part;
    p = q + 1;
  }
  if (kept.empty()) unsetenv(kEnv); else setenv(kEnv, kept.c_str(), 1);
}

}  // namespace

void enableCpuOps() {
  CpuOps& s = cpuOps();
  std::lock_guard<std::mutex> l(s.m);
  if (s.asked) return;
  s.asked = true;
  const char* mode = std::getenv("BLLM_CPU_OPS");
  if (mode && (std::strcmp(mode, "0") == 0 || std::strcmp(mode, "off") == 0)) {
    s.off = std::string("BLLM_CPU_OPS=") + mode;
    return;
  }
  if (!cpu_ops::runtimeSupported(hbDNNGetVersion())) {
    s.off = "not tested with this hobot runtime";
    return;
  }
  const std::string lib = findLibrary();
  if (lib.empty()) {
    s.off = "libbllm_cpu_ops.so not installed";
    return;
  }
  const char* old = std::getenv(kEnv);
  setenv(kEnv, (old && *old ? std::string(old) + ":" + lib : lib).c_str(), 1);
  s.library = lib;
  s.pending = true;
}

namespace native_detail {

int32_t loadHbmFiles(hbDNNPackedHandle_t* out, const char** files, int32_t count) {
  enableCpuOps();
  const int32_t rc = hbDNNInitializeFromFiles(out, files, count);
  CpuOps& s = cpuOps();
  std::lock_guard<std::mutex> l(s.m);
  if (s.pending && (rc == 0 || isMapped(s.library))) {
    if (!isMapped(s.library))
      s.off = "another library loaded a model in this process first; call "
              "bllm::enableCpuOps() (Python: import bllm) before it does";
    removeOurEntry(s);
  }
  return rc;
}

std::string cpuOpsStatus() {
  CpuOps& s = cpuOps();
  std::lock_guard<std::mutex> l(s.m);
  if (!s.library.empty() && isMapped(s.library)) return "on";
  if (!s.off.empty()) return "off: " + s.off;
  return "off: no model loaded on libdnn yet";
}

}  // namespace native_detail
}  // namespace bllm
