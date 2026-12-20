// Out-of-line half of include/bllm/native_graph.h — see that header for why this
// layer, and only this layer, is compiled.
#include "bllm/native_graph.h"

#include <bpurt/dnn_compat.h>
#include <bpurt/runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

namespace bllm {
namespace native_detail {

void check(int32_t e, const char* what) {
  if (e != 0) throw std::runtime_error(std::string("[native] hbDNN error: ") + what);
}

size_t elemSize(int t) {
  switch (t) {
    case HB_DNN_TENSOR_TYPE_S8: case HB_DNN_TENSOR_TYPE_U8: case HB_DNN_TENSOR_TYPE_BOOL8: return 1;
    case HB_DNN_TENSOR_TYPE_S16: case HB_DNN_TENSOR_TYPE_U16: case HB_DNN_TENSOR_TYPE_F16: return 2;
    case HB_DNN_TENSOR_TYPE_S32: case HB_DNN_TENSOR_TYPE_U32: case HB_DNN_TENSOR_TYPE_F32: return 4;
    default: return 0;
  }
}

// ---- which runtime ---------------------------------------------------------

const char* runtimeName(Runtime r) { return r == Runtime::Bpurt ? "bpurt" : "dnn"; }

Runtime defaultRuntime() {
  const char* v = std::getenv("BLLM_RUNTIME");
  if (!v || !*v || std::strcmp(v, "bpurt") == 0) return Runtime::Bpurt;
  if (std::strcmp(v, "dnn") == 0) return Runtime::Dnn;
  throw std::runtime_error(std::string("[bllm] BLLM_RUNTIME=") + v +
                           ": expected \"bpurt\" (the default) or \"dnn\"");
}

namespace {

// Every .hbm a PackedHbm holds, for RuntimeInfo::models.
struct Registry {
  std::mutex m;
  std::map<std::pair<std::string, Runtime>, LoadedHbm> files;
};
Registry& registry() { static auto* r = new Registry; return *r; }

void registerFiles(const std::vector<std::string>& files, Runtime rt, const std::string& reason,
                   int delta) {
  Registry& r = registry();
  std::lock_guard<std::mutex> l(r.m);
  for (const auto& f : files) {
    auto key = std::make_pair(f, rt);
    LoadedHbm& e = r.files[key];
    e.path = f;
    e.runtime = rt;
    if (delta > 0) e.reason = reason;
    e.count += delta;
    if (e.count <= 0) r.files.erase(key);
  }
}

std::string baseName(const std::string& p) {
  const size_t s = p.rfind('/');
  return s == std::string::npos ? p : p.substr(s + 1);
}

// The first reason, and how many more: the fallback is one line on stderr.
std::string joined(const std::vector<std::string>& v) {
  if (v.empty()) return {};
  return v[0] + (v.size() > 1 ? " (+" + std::to_string(v.size() - 1) + " more)" : "");
}

// "graph G: why", naming the file too when the set has several.
std::string refusal(const std::vector<std::string>& files, size_t k, const std::string& graph,
                    const std::string& why) {
  return (files.size() > 1 ? baseName(files[k]) + ", " : std::string()) +
         (graph.empty() ? "" : "graph " + graph + ": ") + why;
}

// Why bpurt cannot run these files on this board, from the files alone, nothing loaded
// ("" when it can).
std::string refusalOf(const std::vector<std::string>& files) {
  for (size_t k = 0; k < files.size(); ++k) {
    std::vector<bpurt::GraphInfo> graphs;
    try {
      graphs = bpurt::Model::describe(files[k]);
    } catch (const std::exception& e) {
      return refusal(files, k, "", e.what());
    }
    for (const auto& g : graphs)
      if (!g.unsupported.empty()) return refusal(files, k, g.name, joined(g.unsupported));
  }
  return {};
}

// The BPU cores a graph compiled for `cores` of them runs on: 0..cores-1, or the ones
// BLLM_BPU_CORES names ("2,3"), for a box where core 0 is busy.
uint64_t multiCoreMask(int cores) {
  uint64_t mask = 0;
  for (int i = 0; i < cores && i < 4; ++i) mask |= (1ULL << i);   // HB_UCP_BPU_CORE_i
  if (const char* env = std::getenv("BLLM_BPU_CORES")) {
    uint64_t m = 0;
    for (const char* p = env; *p; ++p)
      if (*p >= '0' && *p <= '3') m |= (1ULL << (*p - '0'));
    if (m) mask = m;
  }
  return mask;
}

// ---- L2 memory for multi-core graphs ----------------------------------------
//
// leap_llm's S600 recipes compile a multi-core graph with an on-chip L2M budget
// (max_l2m_size = 24 MiB, spread over the graph's cores), and libdnn gives a graph no L2
// memory unless HB_DNN_USER_DEFINED_L2M_SIZES says how much each core gets, in MiB
// ("6:6:6:6"). Unset, such a graph loads and then fails on its first run with "L2 memory
// not enough ... user-assigned l2 memspace size: [0, 0, 0, 0]". D-Robotics' own S600 LLM
// demos export 6:6:6:6 for their 4-core graphs; this does the same, before libdnn loads
// the files, when the variable is not set. It is read when a model is loaded, not when the
// process starts: set after the hobot libraries are up, it works (PaddleOCR-VL's 4-core
// build on an S600). bpurt does not place buffers in L2 memory, so only libdnn needs it.
constexpr const char* kL2mEnv = "HB_DNN_USER_DEFINED_L2M_SIZES";
constexpr int kL2mBudgetMiB = 24;

void provideL2m(const std::vector<std::string>& files) {
  const char* set = std::getenv(kL2mEnv);
  if (set && *set) return;
  size_t cores = 1;
  for (const auto& f : files) {
    try {
      for (const auto& g : bpurt::Model::describe(f)) cores = std::max(cores, g.cores);
    } catch (const std::exception&) {
      // a file bpurt cannot read is libdnn's to judge
    }
  }
  if (cores < 2) return;
  const uint64_t mask = multiCoreMask(static_cast<int>(cores));
  int n = 0;
  for (int i = 0; i < 4; ++i) n += static_cast<int>((mask >> i) & 1);
  if (n == 0) return;
  std::string v;
  for (int i = 0; i < 4; ++i)
    v += (i ? ":" : "") + std::to_string(((mask >> i) & 1) ? kL2mBudgetMiB / n : 0);
  setenv(kL2mEnv, v.c_str(), 1);   // unset or empty, checked above
  std::fprintf(stderr, "[bllm] %s: %zu-core graphs on libdnn, %s=%s\n",
               baseName(files[0]).c_str(), cores, kL2mEnv, v.c_str());
}

// BLLM_CPU_OPS_THREADS sets the cores the CPU nodes use on either runtime; unset, bpurt
// decides (BPURT_CPU_THREADS, else by core count — the plugin's own default).
int cpuThreads() {
  const char* v = std::getenv("BLLM_CPU_OPS_THREADS");
  const int n = v ? std::atoi(v) : 0;
  return n > 0 ? n : 0;
}

}  // namespace

std::vector<LoadedHbm> loadedHbms() {
  Registry& r = registry();
  std::lock_guard<std::mutex> l(r.m);
  std::vector<LoadedHbm> v;
  for (const auto& kv : r.files) v.push_back(kv.second);
  return v;
}

// ---- Mem -------------------------------------------------------------------

void Mem::alloc(uint64_t sz, Runtime rt) {
  release();
  if (rt == Runtime::Bpurt) {
    // Zero-filled and cache-clean as created.
    buf_ = bpurt::Buffer::create(sz);
    m_.virAddr = buf_->data();
    m_.memSize = buf_->size();
    m_.phyAddr = 0;
    return;
  }
  BLLM_NATIVE_CK(hbUCPMallocCached(&m_, sz, 0));
  // hbUCPMallocCached hands back whatever the previous tenant left in that ION —
  // freed memory really does come back dirty, at the same physical address. Any
  // graph input that is only partly written therefore reads the board's history,
  // making output depend on what else has run: a heisenbug that reproduces only
  // until you look at it. Zeroing here does not make a partial write correct, but
  // it makes it *deterministic*, which is the difference between a bug you can
  // bisect and one you cannot. It costs one pass over buffers that are allocated
  // once at load; the large caches were already being memset by their owners.
  std::memset(m_.virAddr, 0, sz);
  clean();
}

void Mem::clean() const { flush(0, m_.memSize, HB_SYS_MEM_CACHE_CLEAN); }
void Mem::inval() const { flush(0, m_.memSize, HB_SYS_MEM_CACHE_INVALIDATE); }

void Mem::flush(uint64_t off, uint64_t len, int flag) const {
  if (!m_.virAddr) return;
  if (buf_) {
    if (flag == HB_SYS_MEM_CACHE_INVALIDATE) buf_->invalidate(off, len);
    else buf_->clean(off, len);
    return;
  }
  const hbUCPSysMem s{m_.phyAddr + off, (uint8_t*)m_.virAddr + off, len};
  BLLM_NATIVE_CK(hbUCPMemFlush(&s, flag));
}

void Mem::release() {
  if (m_.virAddr && !buf_) hbUCPFree(&m_);
  buf_.reset();
  m_ = hbUCPSysMem{};
}

Mem::~Mem() { release(); }

Mem::Mem(Mem&& o) noexcept : m_(o.m_), buf_(std::move(o.buf_)) { o.m_ = hbUCPSysMem{}; }

Mem& Mem::operator=(Mem&& o) noexcept {
  if (this != &o) {
    release();
    m_ = o.m_;
    buf_ = std::move(o.buf_);
    o.m_ = hbUCPSysMem{};
  }
  return *this;
}

// ---- PackedHbm -------------------------------------------------------------

PackedHbm::PackedHbm() = default;
PackedHbm::PackedHbm(const std::vector<std::string>& files) { load(files); }
PackedHbm::~PackedHbm() { release(); }

void PackedHbm::release() {
  if (!files_.empty()) registerFiles(files_, rt_, reason_, -1);
  if (h_) hbDNNRelease(h_);
  h_ = nullptr;
  models_.clear();
  files_.clear();
  reason_.clear();
}

void PackedHbm::load(const std::vector<std::string>& files) {
  release();
  if (files.empty()) throw std::runtime_error("[native] no .hbm to load");
  for (const auto& f : files)
    if (access(f.c_str(), R_OK) != 0)
      throw std::runtime_error("[native] cannot read " + f);

  Runtime rt = defaultRuntime();
  std::string why = rt == Runtime::Dnn ? "BLLM_RUNTIME=dnn" : "";
  if (rt == Runtime::Bpurt) {
    why = refusalOf(files);
    if (why.empty()) {
      // A failure to load — memory — is an error, not a reason to try the other runtime,
      // which needs the same memory.
      std::vector<std::shared_ptr<bpurt::Model>> models;
      for (const auto& f : files) models.push_back(bpurt::Model::open(f));
      models_ = std::move(models);
    } else {
      rt = Runtime::Dnn;
      std::string what = baseName(files[0]);
      if (files.size() > 1) what += " (+" + std::to_string(files.size() - 1) + " more)";
      std::fprintf(stderr, "[bllm] %s runs on libdnn: bpurt cannot run it (%s)\n", what.c_str(),
                   why.c_str());
    }
  }
  if (rt == Runtime::Dnn) {
    provideL2m(files);
    std::vector<const char*> c;
    c.reserve(files.size());
    for (const auto& s : files) c.push_back(s.c_str());
    check(loadHbmFiles(&h_, c.data(), (int32_t)c.size()), "hbDNNInitializeFromFiles");
  }
  files_ = files;
  rt_ = rt;
  reason_ = why;
  registerFiles(files_, rt_, reason_, +1);
}

std::vector<std::string> PackedHbm::graphNames() const {
  std::vector<std::string> v;
  if (rt_ == Runtime::Bpurt) {
    for (const auto& m : models_)
      for (auto& n : m->graphNames()) v.push_back(std::move(n));
    return v;
  }
  const char** names = nullptr;
  int32_t count = 0;
  if (h_ && hbDNNGetModelNameList(&names, &count, h_) == 0 && names)
    for (int32_t i = 0; i < count; ++i)
      if (names[i]) v.emplace_back(names[i]);
  return v;
}

bool PackedHbm::hasGraph(const std::string& name) const {
  for (const auto& n : graphNames())
    if (n == name) return true;
  return false;
}

std::shared_ptr<bpurt::Model> PackedHbm::model(const std::string& graph) const {
  // The first file that has it, as hbDNN resolves a name across the files of a pack.
  for (const auto& m : models_)
    for (const auto& n : m->graphNames())
      if (n == graph) return m;
  std::string avail;
  for (const auto& n : graphNames()) avail += (avail.empty() ? "" : ", ") + n;
  throw std::runtime_error("[native] no graph '" + graph + "' in " + baseName(files_.at(0)) +
                           " (found: [" + avail + "])");
}

// ---- scheduling ------------------------------------------------------------

void submitAndWait(hbUCPTaskHandle_t task, const BpuSched& s) {
  submitTask(task, s);
  waitTask(task, s);
}

void submitTask(hbUCPTaskHandle_t task, const BpuSched& s) {
  hbUCPSchedParam sched;
  HB_UCP_INITIALIZE_SCHED_PARAM(&sched);
  sched.priority = s.priority;
  sched.backend = s.core_mask;
  sched.deviceId = s.device_id;
  // A multi-core graph fails here, or at the wait, for a reason the raw hbDNN
  // error does not name: the runtime cannot hand out the on-chip L2 memory the
  // graph was compiled to use (leap_llm's `max_l2m_size`). It fails identically on
  // every core pair, which makes it look like a hardware or driver problem; it is
  // HB_DNN_USER_DEFINED_L2M_SIZES, which provideL2m() sets when it is unset.
  const bool multicore = s.core_mask != HB_UCP_CORE_ANY;
  const int32_t rc = hbUCPSubmitTask(task, &sched);
  if (rc != 0 && multicore)
    throw std::runtime_error(
        "[native] hbUCPSubmitTask failed for a multi-core graph. If the runtime's "
        "message mentions L2 memory or a temporary memspace, the graph was compiled "
        "with an on-chip L2M budget (max_l2m_size) and was given less: check "
        "HB_DNN_USER_DEFINED_L2M_SIZES (BLLM sets 24 MiB over the graph's cores when "
        "it is unset, e.g. 6:6:6:6 for 4 cores).");
  check(rc, "hbUCPSubmitTask");
}

void waitTask(hbUCPTaskHandle_t task, const BpuSched& s) {
  const bool multicore = s.core_mask != HB_UCP_CORE_ANY;
  const int32_t rw = hbUCPWaitTaskDone(task, 0);
  if (rw != 0 && multicore)
    throw std::runtime_error(
        "[native] hbUCPWaitTaskDone failed for a multi-core graph. If the runtime's "
        "message mentions L2 memory, check HB_DNN_USER_DEFINED_L2M_SIZES (BLLM sets "
        "24 MiB over the graph's cores when it is unset, e.g. 6:6:6:6 for 4 cores).");
  check(rw, "hbUCPWaitTaskDone");
}

void TaskSlot::run(hbUCPTaskHandle_t task, const BpuSched& s) {
  try {
    submitTask(task, s);
  } catch (...) {
    hbUCPReleaseTask(task);
    throw;
  }
  drain();                       // the previous step's handle, while the BPU runs this one
  try {
    waitTask(task, s);
  } catch (...) {
    hbUCPReleaseTask(task);
    throw;
  }
  t_ = task;
}

void TaskSlot::drain() {
  if (t_) { hbUCPReleaseTask(t_); t_ = nullptr; }
}

// ---- Graph -----------------------------------------------------------------

namespace {
// The runtime reports a stride of -1 for "dense, compute it yourself". Left raw,
// a reader that trusts it gets a negative pitch and walks backwards off the
// front of the buffer.
void resolveStrides(hbDNNTensorProperties& p) {
  const int nd = p.validShape.numDimensions;
  if (nd > 0 && p.stride[nd - 1] == -1) p.stride[nd - 1] = (int64_t)elemSize(p.tensorType);
  for (int d = nd - 2; d >= 0; --d)
    if (p.stride[d] == -1)
      p.stride[d] = alignUp(p.stride[d + 1] * p.validShape.dimensionSize[d + 1], kAlign);
}

uint64_t wholeBytes(const hbDNNTensorProperties& p) {
  const int nd = p.validShape.numDimensions;
  return nd > 0 ? (uint64_t)(p.stride[0] * p.validShape.dimensionSize[0]) : 0;
}
}  // namespace

Graph::Graph() = default;
Graph::~Graph() = default;
Graph::Graph(Graph&&) noexcept = default;
Graph& Graph::operator=(Graph&&) noexcept = default;

void Graph::init(PackedHbm& model, const char* name) {
  rt_ = model.runtime();
  int ic = 0, oc = 0;
  if (rt_ == Runtime::Bpurt) {
    bpurt::GraphOptions o;
    o.cpu_threads = cpuThreads();
    // BLLM's own MatMul, the one its CPU plugin gives libdnn: the two runtimes then compute
    // the same tokens, and it is the faster kernel.
    o.matmul = bpurt::MatMulKernel::Fused;
    bg_ = std::make_unique<bpurt::Graph>(model.model(name), name, o);
    const bpurt::GraphInfo& info = bg_->info();
    ic = (int)info.inputs.size();
    oc = (int)info.outputs.size();
    in_.assign(ic, hbDNNTensor{});
    out_.assign(oc, hbDNNTensor{});
    inNames_.assign(ic, std::string());
    outNames_.assign(oc, std::string());
    // Scales point into `info`, which lives as long as the bpurt graph.
    for (int i = 0; i < ic; ++i) {
      inNames_[i] = info.inputs[i].name;
      bpurt::fillDnnProperties(info.inputs[i], &in_[i].properties);
      resolveStrides(in_[i].properties);
    }
    for (int i = 0; i < oc; ++i) {
      outNames_[i] = info.outputs[i].name;
      bpurt::fillDnnProperties(info.outputs[i], &out_[i].properties);
      resolveStrides(out_[i].properties);
    }
  } else {
    BLLM_NATIVE_CK(hbDNNGetModelHandle(&h_, model.dnn(), name));

    // A graph compiled for several BPU cores REFUSES to run under
    // HB_UCP_CORE_ANY: "when infer multi-core model task, the backend must be
    // specified to specific cores". The model knows its own core count, so bind
    // here rather than making every caller carry it — one hbm compiled at
    // core_num=4 and one at 1 then behave identically from the outside, which is
    // what the manifest's `bpu_cores` was documenting rather than enforcing.
    // BLLM_BPU_CORES=2,3 pins which cores rather than how many (multiCoreMask).
    int cores = 1;
    if (hbDNNGetCompileBpuCoreNum(&cores, h_) == 0 && cores > 1)
      sched.core_mask = multiCoreMask(cores);

    BLLM_NATIVE_CK(hbDNNGetInputCount(&ic, h_));
    BLLM_NATIVE_CK(hbDNNGetOutputCount(&oc, h_));
    in_.assign(ic, hbDNNTensor{});
    out_.assign(oc, hbDNNTensor{});
    inNames_.assign(ic, std::string());
    outNames_.assign(oc, std::string());
    for (int i = 0; i < ic; ++i) {
      const char* nm = nullptr;
      if (hbDNNGetInputName(&nm, h_, i) == 0 && nm) inNames_[i] = nm;
      BLLM_NATIVE_CK(hbDNNGetInputTensorProperties(&in_[i].properties, h_, i));
      resolveStrides(in_[i].properties);
    }
    for (int i = 0; i < oc; ++i) {
      const char* nm = nullptr;
      if (hbDNNGetOutputName(&nm, h_, i) == 0 && nm) outNames_[i] = nm;
      BLLM_NATIVE_CK(hbDNNGetOutputTensorProperties(&out_[i].properties, h_, i));
      resolveStrides(out_[i].properties);
    }
  }
  inMem_.clear();
  outMem_.clear();
  inMem_.resize(ic);
  outMem_.resize(oc);
  inBound_.assign(ic, false);
  outBound_.assign(oc, false);
  ownOut_.clear();
  for (int i = 0; i < oc; ++i) ownOut_.push_back((size_t)i);
}

uint64_t Graph::inBytes(int i) const { return wholeBytes(in_[i].properties); }
uint64_t Graph::inAllocBytes(int i) const {
  const int64_t a = in_[i].properties.alignedByteSize;
  return std::max<uint64_t>(inBytes(i), a > 0 ? (uint64_t)a : 0);
}
uint64_t Graph::outBytes(int i) const { return (uint64_t)out_[i].properties.alignedByteSize; }

void Graph::ensureIn(int i) const {
  if (in_[i].sysMem.virAddr) return;
  inMem_[i].alloc(inBytes(i), Runtime::Dnn);
  in_[i].sysMem = inMem_[i].view(0);
}

void Graph::ensureOut(int i) const {
  if (out_[i].sysMem.virAddr) return;
  outMem_[i].alloc(outBytes(i), Runtime::Dnn);
  out_[i].sysMem = outMem_[i].view(0);
}

void* Graph::inPtr(int i) {
  if (rt_ == Runtime::Bpurt) return bg_->inputData((size_t)i);
  ensureIn(i);
  return in_[i].sysMem.virAddr;
}

void* Graph::outPtr(int i) const {
  if (rt_ == Runtime::Bpurt) return bg_->outputData((size_t)i);
  ensureOut(i);
  return out_[i].sysMem.virAddr;
}

void Graph::inClean(int i) {
  if (rt_ == Runtime::Bpurt) {
    const auto b = bg_->inputBuffer((size_t)i);
    const auto* p = static_cast<const uint8_t*>(bg_->inputData((size_t)i));
    const auto& t = bg_->input((size_t)i);
    b->clean((uint64_t)(p - static_cast<const uint8_t*>(b->data())),
             std::max<uint64_t>(t.byte_size, inBytes(i)));
    return;
  }
  ensureIn(i);
  hbUCPSysMem s = in_[i].sysMem;
  s.memSize = std::min<uint64_t>(s.memSize, inBytes(i));
  BLLM_NATIVE_CK(hbUCPMemFlush(&s, HB_SYS_MEM_CACHE_CLEAN));
}

void Graph::bindIn(int i, const Mem& m, uint64_t off) {
  if (!m || m.runtime() != rt_)
    throw std::runtime_error(std::string("[native] input ") + inNames_.at(i) + ": a " +
                             (m ? runtimeName(m.runtime()) : "missing") +
                             " buffer cannot be bound to a graph on " + runtimeName(rt_));
  if (rt_ == Runtime::Bpurt) bg_->bindInput((size_t)i, m.buffer(), off);
  else in_[i].sysMem = m.view(off);
  inBound_[i] = true;
}

void Graph::bindOut(int i, const Mem& m, uint64_t off) {
  if (!m || m.runtime() != rt_)
    throw std::runtime_error(std::string("[native] output ") + outNames_.at(i) + ": a " +
                             (m ? runtimeName(m.runtime()) : "missing") +
                             " buffer cannot be bound to a graph on " + runtimeName(rt_));
  if (rt_ == Runtime::Bpurt) bg_->bindOutput((size_t)i, m.buffer(), off);
  else out_[i].sysMem = m.view(off);
  if (!outBound_[i]) {
    outBound_[i] = true;
    ownOut_.erase(std::remove(ownOut_.begin(), ownOut_.end(), (size_t)i), ownOut_.end());
  }
}

void Graph::infer() {
  if (rt_ == Runtime::Bpurt) inferBpurt();
  else inferDnn();
}

void Graph::inferBpurt() {
  bg_->setPriority(bpurt::priorityFromUcp(sched.priority));
  bpurt::RunOptions o;
  o.clean_inputs = false;                     // the writers cleaned what they wrote
  o.invalidate_outputs = !ownOut_.empty();    // bound outputs are the binder's to invalidate
  if (ownOut_.size() < out_.size()) o.invalidate = ownOut_;
  bg_->run(o);
}

void Graph::inferDnn() {
  for (int i = 0; i < inCount(); ++i) ensureIn(i);
  for (int i = 0; i < outCount(); ++i) ensureOut(i);
  if (releaseFirst_) slot_.drain();
  hbUCPTaskHandle_t task = nullptr;
  BLLM_NATIVE_CK(hbDNNInferV2(&task, out_.data(), in_.data(), h_));
  try {
    slot_.run(task, sched);
  } catch (const std::runtime_error&) {
    if (!retryAfterRelease_ || releaseFirst_ || !slot_.held()) throw;
    releaseFirst_ = true;
    slot_.drain();
    task = nullptr;
    BLLM_NATIVE_CK(hbDNNInferV2(&task, out_.data(), in_.data(), h_));
    slot_.run(task, sched);
  }
  for (size_t i : ownOut_) outMem_[i].inval();
}

void Graph::drain() { slot_.drain(); }

int64_t Graph::rowPitch(const hbDNNTensorShape& s, const int64_t* stride, int64_t cols) {
  int64_t below = 1;
  for (int d = s.numDimensions - 1; d >= 0; --d) {
    if (below == cols) return stride[d];
    below *= s.dimensionSize[d];
  }
  return cols * (int64_t)sizeof(float);   // the whole tensor is one row
}

int64_t Graph::outRowPitch(int i, int64_t cols) const {
  return rowPitch(outShape(i), out_[i].properties.stride, cols);
}

void Graph::writeRowsF32(int i, const float* src, int64_t rows, int64_t cols) {
  const int64_t pitch = rowPitch(inShape(i), in_[i].properties.stride, cols);
  auto* dst = (uint8_t*)inPtr(i);
  if (pitch == cols * (int64_t)sizeof(float)) {
    std::memcpy(dst, src, (size_t)rows * cols * sizeof(float));
  } else {
    for (int64_t r = 0; r < rows; ++r)
      std::memcpy(dst + r * pitch, src + r * cols, (size_t)cols * sizeof(float));
  }
  inClean(i);
}

void Graph::writeRowsF32As(int i, const float* src, int64_t rows, int64_t cols) {
  const int64_t pitch = rowPitch(inShape(i), in_[i].properties.stride, cols);
  auto* dst = (uint8_t*)inPtr(i);
  const int type = inType(i);
  for (int64_t r = 0; r < rows; ++r) {
    const float* s = src + r * cols;
    uint8_t* d = dst + r * pitch;
    switch (type) {
      case HB_DNN_TENSOR_TYPE_F32:
        std::memcpy(d, s, (size_t)cols * sizeof(float));
        break;
      case HB_DNN_TENSOR_TYPE_F16: {
        auto* p = (half_t*)d;
        for (int64_t k = 0; k < cols; ++k) p[k] = (half_t)s[k];
        break;
      }
      case HB_DNN_TENSOR_TYPE_S64: {
        auto* p = (int64_t*)d;
        for (int64_t k = 0; k < cols; ++k) p[k] = (int64_t)std::llround(s[k]);
        break;
      }
      case HB_DNN_TENSOR_TYPE_S32: {
        auto* p = (int32_t*)d;
        for (int64_t k = 0; k < cols; ++k) p[k] = (int32_t)std::lround(s[k]);
        break;
      }
      case HB_DNN_TENSOR_TYPE_S16: {           // scaled int16: the official 2.0 towers
        const float scale = scaleOf(in_[i].properties);
        auto* p = (int16_t*)d;
        for (int64_t k = 0; k < cols; ++k) p[k] = quantS16Div(s[k], scale);
        break;
      }
      default:
        throw std::runtime_error("[native] writeRowsF32As: unsupported input type " +
                                 std::to_string(type));
    }
  }
  inClean(i);
}

void Graph::readRowsF32As(int i, float* dst, int64_t rows, int64_t cols) const {
  const int64_t pitch = rowPitch(outShape(i), out_[i].properties.stride, cols);
  const auto* base = (const uint8_t*)outPtr(i);
  const int type = out_[i].properties.tensorType;
  const float scale = scaleOf(out_[i].properties);
  for (int64_t r = 0; r < rows; ++r) {
    const uint8_t* s = base + r * pitch;
    float* d = dst + r * cols;
    switch (type) {
      case HB_DNN_TENSOR_TYPE_F32:
        std::memcpy(d, s, (size_t)cols * sizeof(float));
        break;
      case HB_DNN_TENSOR_TYPE_F16: {
        const auto* p = (const half_t*)s;
        for (int64_t k = 0; k < cols; ++k) d[k] = (float)p[k];
        break;
      }
      case HB_DNN_TENSOR_TYPE_S16: {
        const auto* p = (const int16_t*)s;
        for (int64_t k = 0; k < cols; ++k) d[k] = p[k] * scale;
        break;
      }
      case HB_DNN_TENSOR_TYPE_S8: {
        const auto* p = (const int8_t*)s;
        for (int64_t k = 0; k < cols; ++k) d[k] = p[k] * scale;
        break;
      }
      default:
        throw std::runtime_error("[native] readRowsF32As: unsupported output type " +
                                 std::to_string(type));
    }
  }
}

}  // namespace native_detail

std::string readHbmDesc(const std::string& path, int index) {
  if (index != 0)
    throw std::runtime_error("[native] readHbmDesc: one file has one description (index 0), "
                             "asked for " + std::to_string(index));
  if (access(path.c_str(), R_OK) != 0) throw std::runtime_error("[native] cannot read " + path);
  // Whatever runtime the model itself will run on: this parses the file, loads nothing.
  std::string s = bpurt::Model::fileDescription(path);
  // The JSON never contains a NUL; drop any the file kept at its end.
  while (!s.empty() && s.back() == '\0') s.pop_back();
  return s;
}

namespace native_detail {

// ---- mrope -----------------------------------------------------------------

std::vector<uint8_t> mropeAxisMap(int half, const std::vector<int>& section, bool interleaved) {
  std::vector<uint8_t> sec((size_t)half, 0);
  if (section.empty()) return sec;
  if (interleaved) {
    for (int d = 1; d <= 2 && d < (int)section.size(); ++d)
      for (int i = d; i < section[d] * 3 && i < half; i += 3) sec[i] = (uint8_t)d;
    return sec;
  }
  int d = 0;
  for (int s = 0; s < (int)section.size() && d < half; ++s)
    for (int k = 0; k < section[s] && d < half; ++k) sec[d++] = (uint8_t)s;
  if (d != half) throw std::runtime_error("[native] mrope_section does not cover rot/2");
  return sec;
}

}  // namespace native_detail
}  // namespace bllm
