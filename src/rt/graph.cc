// Graph: task descriptors, buffer bindings and the run loop.
#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>

#include "cpu_ops/matmul.h"
#include "cpu_ops/worker_pool.h"
#include "rt/descriptor.h"
#include "rt/internal.h"

namespace bllm {
namespace rt {

using namespace detail;

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

uint64_t monotonicNs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

int threadsFor(int requested) {
  if (requested > 0) return std::min(requested, 16);
  if (const char* e = std::getenv("BLLM_CPU_OPS_THREADS")) {
    const int v = std::atoi(e);
    if (v >= 1) return std::min(v, 16);
  }
  cpu_set_t set;
  CPU_ZERO(&set);
  const int cores = sched_getaffinity(0, sizeof set, &set) == 0 ? CPU_COUNT(&set) : 1;
  return cores < 3 ? 1 : cores < 12 ? 2 : 4;
}

// One pool per thread count, alive until the process exits (its workers are detached).
cpu_ops::WorkerPool* poolFor(int threads) {
  static std::mutex mu;
  static std::map<int, cpu_ops::WorkerPool*> pools;
  std::lock_guard<std::mutex> l(mu);
  auto& p = pools[threads];
  if (!p) p = new cpu_ops::WorkerPool(threads);
  return p;
}

// The first word of the descriptor's feature list, per target. nash-m is what every
// descriptor observed for that target carried; nash-p likewise. nash-e is refused upstream.
std::array<uint32_t, 6> featuresFor(const std::string& march) {
  std::array<uint32_t, 6> f{};
  f[0] = march == "nash-p" ? 0x16 : 0xe;
  return f;
}

// Below this many multiply-adds in a region, handing batches to a second core does not pay.
// The pool's workers spin between regions, so the bar is low: on the 0.8B prefill, splitting
// the [16, 16, 16] products as well (65536 multiply-adds) saved about 1 ms of 27 per chunk
// over leaving everything below 400000 on one core.
constexpr uint64_t kParallelWork = 32768;

}  // namespace

struct Graph::Impl {
  std::shared_ptr<Model> model;
  Model::Impl* m = nullptr;
  std::shared_ptr<const Plan> plan;
  std::shared_ptr<Scratch> scratch;
  GraphOptions opt;
  cpu_ops::WorkerPool* pool = nullptr;

  struct SlotState {
    std::shared_ptr<Buffer> buf;   // inputs and outputs
    uint64_t off = 0;
    uint64_t va = 0, dev = 0, host = 0;
    bool dirty = true;
    std::vector<std::pair<uint32_t, uint32_t>> uses;   // (descriptor, memory entry)
  };
  std::vector<SlotState> slots;

  struct Desc {
    std::vector<uint8_t> bytes;
    std::vector<MemFieldPos> pos;
    uint64_t slabOff = 0;
    uint64_t task = 0;
    uint32_t node = 0;
  };
  std::vector<Desc> descs;
  DevMem slab;   // every descriptor of this graph, each on its own page

  struct RegionRun {
    const Region* r = nullptr;
    std::vector<std::array<uint8_t*, 3>> ptrs;   // per op: out, a, b
  };
  std::vector<RegionRun> regions;

  uint64_t scratchVersion = UINT64_MAX;
  bool ioDirty = true, configured = false, broken = false;
  uint32_t prio = 0, appliedPrio = 0;
  RunStats stats;

  ~Impl() {
    for (auto& d : descs) taskFree(d.task);
    devFree(slab);
  }

  const HbmFile& file() const { return *m->file; }

  void build();
  void ensureBuffer(int32_t slot);
  void refresh();
  void configure();
  uint8_t* addr(const TensorRef& t) const {
    return t.slot < 0 ? reinterpret_cast<uint8_t*>(m->fileVa + file().rodataFileOffset + t.off)
                      : reinterpret_cast<uint8_t*>(slots[t.slot].va + t.off);
  }
  void runRegion(RegionRun& rr);
  static void job(void* arg, uint32_t b);
};

// ---------------------------------------------------------------- build

DescriptorSpec detail::nodeDescriptorSpec(const HbmFile& f, const Plan& plan, size_t k, uint64_t fileVa,
                                          uint64_t fileDev, uint64_t fileHost,
                                          std::vector<std::pair<int32_t, uint32_t>>* uses) {
  const Node& n = f.nodes[plan.bpuNodes[k]];
  const uint64_t roVa = fileVa + f.rodataFileOffset, roDev = fileDev + f.rodataFileOffset,
                 roHost = fileHost + f.rodataFileOffset;
  DescriptorSpec s;
  s.name = n.name;
  s.estTimeNs = n.latencyNs;
  s.objId = 0x1000 + k;   // only for the firmware's bookkeeping
  s.features = featuresFor(f.marchName);
  s.coreIndex = 0;
  for (const BpuTask& t : n.tasks) {
    if (t.core != 0) continue;   // single-core graphs only (refused otherwise)
    FuncCallSpec fc;
    fc.attr = t.attrPresent;
    fc.instrMem = (uint32_t)s.mems.size();
    s.mems.push_back({fileVa + t.instrFileOffset, t.instrSize, fileDev + t.instrFileOffset, fileHost + t.instrFileOffset});
    for (const RegDemand& r : t.regs) {
      GprSpec g;
      g.reg = (uint16_t)r.reg;
      if (r.kind == kRegMemspace) {
        g.memory = true;
        g.value = r.offset;   // passed on as the file has it
        if (f.memspaces[r.memspace].kind == kMsConstant) {
          s.mems.push_back({roVa, f.rodataSize, roDev, roHost});
        } else {
          const int32_t slot = plan.slotOf[r.memspace];
          uses->push_back({slot, (uint32_t)s.mems.size()});
          s.mems.push_back({0, plan.slots[slot].size, 0, 0});   // the caller fills these in
        }
        g.index = (uint32_t)s.mems.size() - 1;
      } else if (r.kind == kRegConstant) {
        g.value = r.value;
      } else if (r.kind == kRegCoreBase) {
        g.value = r.core + 1;
        fc.coreBaseRegs.push_back(g.reg);
      } else {
        throw Error("node " + n.name + ": register kind " + std::to_string(r.kind) + " cannot be built");
      }
      fc.gprs.push_back(g);
    }
    s.funccalls.push_back(std::move(fc));
  }
  return s;
}

void Graph::Impl::build() {
  const HbmFile& f = file();
  slots.resize(plan->slots.size());
  const uint32_t pid = (uint32_t)getpid();
  const uint64_t now = monotonicNs();
  uint64_t slabBytes = 0;
  for (size_t k = 0; k < plan->bpuNodes.size(); ++k) {
    std::vector<std::pair<int32_t, uint32_t>> uses;
    DescriptorSpec s = nodeDescriptorSpec(f, *plan, k, m->fileVa, m->fileDev, m->fileHost, &uses);
    s.pid = pid;
    s.timeNs = now;
    Descriptor d = buildDescriptor(s);
    Desc rec;
    rec.bytes = std::move(d.bytes);
    rec.pos = std::move(d.pos);
    rec.node = plan->bpuNodes[k];
    rec.slabOff = slabBytes;
    slabBytes += alignUp(rec.bytes.size(), kPage);
    for (const auto& u : uses) slots[u.first].uses.push_back({(uint32_t)descs.size(), u.second});
    descs.push_back(std::move(rec));
  }
  // Descriptors are read by libbpu and the BPU firmware straight from this memory.
  slab = devAlloc(slabBytes, kMemCacheable, "bllm_rt_tasks");
  for (const auto& d : descs) std::memcpy(reinterpret_cast<uint8_t*>(slab.va + d.slabOff), d.bytes.data(), d.bytes.size());
  devClean(slab.va, slab.size);
  for (const auto& r : plan->regions) {
    RegionRun rr;
    rr.r = &r;
    rr.ptrs.resize(r.ops.size());
    regions.push_back(std::move(rr));
  }
}

void Graph::Impl::ensureBuffer(int32_t slot) {
  SlotState& s = slots[slot];
  if (s.buf) return;
  s.buf = Buffer::create(plan->slots[slot].size);
  s.off = 0;
  ioDirty = true;
}

// Bring every descriptor and CPU operand up to date with the current scratch and bindings.
void Graph::Impl::refresh() {
  Scratch::Impl& sc = Access::of(*scratch);
  sc.commit();
  if (sc.version != scratchVersion) {
    for (size_t i = 0; i < slots.size(); ++i) {
      const Slot& p = plan->slots[i];
      if (p.kind != kMsTemporary && p.kind != kMsIntermediate) continue;
      slots[i].va = sc.mem.va + p.scratchOff;
      slots[i].dev = sc.mem.dev + p.scratchOff;
      slots[i].host = sc.mem.host + p.scratchOff;
      slots[i].dirty = true;
    }
    scratchVersion = sc.version;
  }
  if (ioDirty) {
    struct Span { uint64_t lo, hi; bool out; size_t slot; };
    std::vector<Span> spans;
    for (size_t i = 0; i < slots.size(); ++i) {
      const Slot& p = plan->slots[i];
      if (p.kind != kMsInput && p.kind != kMsOutput) continue;
      ensureBuffer((int32_t)i);
      SlotState& s = slots[i];
      const DevMem& mem = Access::of(*s.buf).mem;
      if (p.align > 1 && (mem.dev + s.off) % p.align != 0)
        throw Error("graph " + plan->info.name + ": the buffer of " + file().memspaces[p.ms].name + " is not on the " +
                    std::to_string(p.align) + "-byte boundary the graph needs");
      const uint64_t va = mem.va + s.off;
      if (va != s.va) {
        s.va = va;
        s.dev = mem.dev + s.off;
        s.host = mem.host + s.off;
        s.dirty = true;
      }
      spans.push_back({va, va + p.size, p.kind == kMsOutput, i});
    }
    // An output sharing memory with anything else in the same run would be overwritten
    // while still being read; inputs may share freely.
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.lo < b.lo; });
    for (size_t i = 0; i < spans.size(); ++i)
      for (size_t j = i + 1; j < spans.size() && spans[j].lo < spans[i].hi; ++j)
        if (spans[i].out || spans[j].out)
          throw Error("graph " + plan->info.name + ": memory spaces " + file().memspaces[plan->slots[spans[i].slot].ms].name +
                      " and " + file().memspaces[plan->slots[spans[j].slot].ms].name +
                      " are bound to overlapping memory and one of them is an output");
    ioDirty = false;
  }
  bool patched = false;
  for (auto& s : slots) {
    if (!s.dirty) continue;
    for (const auto& u : s.uses)
      patchMemEntry(reinterpret_cast<uint8_t*>(slab.va + descs[u.first].slabOff), descs[u.first].pos[u.second], s.va,
                    s.dev, s.host);
    s.dirty = false;
    patched = true;
  }
  if (patched) {
    devClean(slab.va, slab.size);
    for (auto& rr : regions)
      for (size_t k = 0; k < rr.r->ops.size(); ++k) {
        const MatMulOp& op = rr.r->ops[k];
        rr.ptrs[k] = {addr(op.out), addr(op.a), addr(op.b)};
      }
  }
}

void Graph::Impl::configure() {
  refresh();
  try {
    for (auto& d : descs) {
      d.task = taskAlloc();
      taskConfigure(d.task, slab.va + d.slabOff, (uint32_t)d.bytes.size());
      taskSetPriority(d.task, prio);
    }
  } catch (...) {
    for (auto& d : descs) {
      taskFree(d.task);
      d.task = 0;
    }
    throw;
  }
  appliedPrio = prio;
  configured = true;
}

// ---------------------------------------------------------------- CPU regions

void Graph::Impl::job(void* arg, uint32_t b) {
  const RegionRun& rr = *static_cast<const RegionRun*>(arg);
  for (size_t k = 0; k < rr.r->ops.size(); ++k) {
    const MatMulOp& m = rr.r->ops[k];
    const auto& p = rr.ptrs[k];
    cpu_ops::matmul(reinterpret_cast<const float*>(p[1] + b * m.a.strides[0]), (size_t)m.a.strides[1],
                    reinterpret_cast<const float*>(p[2] + b * m.b.strides[0]), (size_t)m.b.strides[1],
                    reinterpret_cast<float*>(p[0] + b * m.out.strides[0]), (size_t)m.out.strides[1],
                    (size_t)m.a.dims[1], (size_t)m.a.dims[2], (size_t)m.b.dims[2]);
  }
}

void Graph::Impl::runRegion(RegionRun& rr) {
  const Region& r = *rr.r;
  // The BPU wrote these since the CPU last looked; drop whatever lines the CPU still holds.
  for (const auto& x : r.reads) devInvalidate(slots[x.slot].va + x.off, x.len);
  const uint32_t batches = (uint32_t)r.batch;
  if (!(pool && batches > 1 && r.work > kParallelWork && pool->run(&Impl::job, &rr, batches)))
    for (uint32_t b = 0; b < batches; ++b) job(&rr, b);
  // ...and the BPU reads these next.
  for (const auto& x : r.writes) devClean(slots[x.slot].va + x.off, x.len);
}

// ---------------------------------------------------------------- Graph

Graph::Graph(std::shared_ptr<Model> model, const std::string& name, GraphOptions options)
    : impl_(std::make_unique<Impl>()) {
  if (!model) throw Error("bllm::rt::Graph: no model");
  Impl& d = *impl_;
  d.model = model;
  d.m = &Access::of(*model);
  d.plan = d.m->plan(d.m->graphIndex(name));
  const GraphInfo& info = d.plan->info;
  if (!info.unsupported.empty()) {
    std::string why;
    for (const auto& u : info.unsupported) why += (why.empty() ? "" : "; ") + u;
    throw Error("graph " + name + " of " + model->path() + " cannot run here: " + why);
  }
  d.opt = options;
  d.scratch = options.scratch ? options.scratch : d.m->scratch;
  Access::of(*d.scratch).reserve(d.plan->scratchBytes);
  const int threads = threadsFor(options.cpu_threads);
  d.pool = threads > 1 && !d.plan->regions.empty() ? poolFor(threads) : nullptr;
  d.prio = options.priority;
  d.build();
}

Graph::~Graph() = default;

const GraphInfo& Graph::info() const { return impl_->plan->info; }
size_t Graph::numInputs() const { return impl_->plan->info.inputs.size(); }
size_t Graph::numOutputs() const { return impl_->plan->info.outputs.size(); }

const TensorInfo& Graph::input(size_t i) const {
  if (i >= numInputs()) throw Error("input index out of range");
  return impl_->plan->info.inputs[i];
}
const TensorInfo& Graph::output(size_t i) const {
  if (i >= numOutputs()) throw Error("output index out of range");
  return impl_->plan->info.outputs[i];
}
int Graph::inputIndex(const std::string& name) const {
  const auto& v = impl_->plan->info.inputs;
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i].name == name) return (int)i;
  return -1;
}
int Graph::outputIndex(const std::string& name) const {
  const auto& v = impl_->plan->info.outputs;
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i].name == name) return (int)i;
  return -1;
}

std::shared_ptr<Buffer> Graph::inputBuffer(size_t i) {
  input(i);
  const int32_t s = impl_->plan->inputSlot[i];
  impl_->ensureBuffer(s);
  return impl_->slots[s].buf;
}
std::shared_ptr<Buffer> Graph::outputBuffer(size_t i) {
  output(i);
  const int32_t s = impl_->plan->outputSlot[i];
  impl_->ensureBuffer(s);
  return impl_->slots[s].buf;
}
void* Graph::inputData(size_t i) {
  auto b = inputBuffer(i);
  return static_cast<uint8_t*>(b->data()) + impl_->slots[impl_->plan->inputSlot[i]].off + input(i).offset;
}
void* Graph::outputData(size_t i) {
  auto b = outputBuffer(i);
  return static_cast<uint8_t*>(b->data()) + impl_->slots[impl_->plan->outputSlot[i]].off + output(i).offset;
}

namespace {
void bindSlot(Graph::Impl& d, int32_t slot, std::shared_ptr<Buffer> b, uint64_t off, const std::string& what) {
  if (!b) throw Error(what + ": no buffer");
  const uint64_t need = d.plan->slots[slot].size;
  if (off > b->size() || b->size() - off < need)
    throw Error(what + ": buffer too small (" + std::to_string(b->size()) + " bytes from offset " + std::to_string(off) +
                ", " + std::to_string(need) + " needed)");
  // The compiled code assumes the space starts on this boundary; the BPU does not check.
  const uint64_t align = d.plan->slots[slot].align;
  if (align > 1 && (Access::of(*b).mem.dev + off) % align != 0)
    throw Error(what + ": offset " + std::to_string(off) + " breaks the " + std::to_string(align) + "-byte alignment the graph needs");
  auto& s = d.slots[slot];
  s.buf = std::move(b);
  s.off = off;
  d.ioDirty = true;
}
}  // namespace

void Graph::bindInput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset) {
  const std::string what = "input " + input(i).name;   // throws for a bad index
  bindSlot(*impl_, impl_->plan->inputSlot[i], std::move(buffer), offset, what);
}
void Graph::bindOutput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset) {
  const std::string what = "output " + output(i).name;
  bindSlot(*impl_, impl_->plan->outputSlot[i], std::move(buffer), offset, what);
}

void Graph::prepare() {
  Impl& d = *impl_;
  std::lock_guard<std::mutex> l(Access::of(*d.scratch).run);
  if (!d.configured) d.configure();
}

void Graph::run(const RunOptions& options) {
  Impl& d = *impl_;
  if (d.broken) throw Error("graph " + d.plan->info.name + ": an earlier run failed on the BPU; create the graph again");
  std::lock_guard<std::mutex> l(Access::of(*d.scratch).run);
  if (!d.configured) d.configure();
  else d.refresh();
  if (d.prio != d.appliedPrio) {
    for (auto& x : d.descs) taskSetPriority(x.task, d.prio);
    d.appliedPrio = d.prio;
  }
  RunStats st;
  const auto t0 = Clock::now();
  for (const Step& s : d.plan->steps) {
    const auto t = Clock::now();
    if (s.bpu) {
      const Impl::Desc& x = d.descs[s.index];
      int rc = taskSubmit(x.task);
      if (rc != 0) throw Error("node " + d.file().nodes[x.node].name + ": submitting to the BPU failed (" + std::to_string(rc) + ")");
      rc = taskWait(x.task, d.opt.timeout_ms);
      if (rc != 0) {
        taskCancel(x.task);
        d.broken = true;
        throw Error("node " + d.file().nodes[x.node].name + ": the BPU did not finish (" + std::to_string(rc) + ")");
      }
      st.bpu_ms += msSince(t);
      ++st.bpu_segments;
    } else {
      d.runRegion(d.regions[s.index]);
      st.cpu_ms += msSince(t);
      ++st.cpu_regions;
    }
  }
  if (options.invalidate_outputs)
    for (int32_t s : d.plan->outputSlot) devInvalidate(d.slots[s].va, d.plan->slots[s].size);
  st.total_ms = msSince(t0);
  d.stats = st;
}

const RunStats& Graph::lastRun() const { return impl_->stats; }
void Graph::setPriority(uint32_t p) { impl_->prio = p; }
uint32_t Graph::priority() const { return impl_->prio; }

}  // namespace rt
}  // namespace bllm
