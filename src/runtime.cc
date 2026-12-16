#include "bllm/runtime.h"

#include "bllm/native_graph.h"

#include <bpurt/runtime.h>
#include <dlfcn.h>

#include <hobot/dnn/hb_dnn.h>
#include <hobot/hb_ucp.h>

#include <map>

namespace bllm {

namespace {
std::string orEmpty(const char* s) { return s ? s : ""; }

// Ask the dynamic linker which file provided a symbol we call.
std::string libraryOf(const void* symbol) {
  Dl_info dl{};
  if (dladdr(symbol, &dl) != 0) return orEmpty(dl.dli_fname);
  return {};
}

std::string baseName(const std::string& p) {
  const size_t s = p.rfind('/');
  return s == std::string::npos ? p : p.substr(s + 1);
}
}  // namespace

RuntimeInfo runtimeInfo() {
  RuntimeInfo info;
  info.dnn_version = orEmpty(hbDNNGetVersion());
  info.ucp_version = orEmpty(hbUCPGetVersion());
  info.soc_name = orEmpty(hbUCPGetSocName());
  info.dnn_library = libraryOf(reinterpret_cast<void*>(&hbDNNGetVersion));
  info.bpurt_version = orEmpty(bpurt::version());
  info.bpurt_library = libraryOf(reinterpret_cast<void*>(&bpurt::priorityFromUcp));
  info.cpu_ops = native_detail::cpuOpsStatus();
  try {
    info.runtime = native_detail::runtimeName(native_detail::defaultRuntime());
  } catch (const std::exception& e) {
    info.runtime = std::string("invalid: ") + e.what();
  }
  for (const auto& m : native_detail::loadedHbms())
    info.models.push_back({m.path, native_detail::runtimeName(m.runtime), m.reason});
  return info;
}

std::string runtimeSummary() {
  // runtime -> its files, each with the reason it is there
  std::map<std::string, std::string> by;
  for (const auto& m : runtimeInfo().models) {
    std::string& s = by[m.runtime];
    s += (s.empty() ? "" : ", ") + baseName(m.path);
    if (!m.reason.empty()) s += " (" + m.reason + ")";
  }
  std::string out;
  for (const auto& kv : by) out += (out.empty() ? "" : "; ") + kv.first + ": " + kv.second;
  return out.empty() ? "no model loaded" : out;
}

}  // namespace bllm
