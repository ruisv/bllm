// Model, Buffer, Scratch, and the analysis that decides how a graph runs.
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <set>

#include "rt/internal.h"

namespace bllm {
namespace rt {

using namespace detail;

// ---------------------------------------------------------------- dtypes

size_t dtypeSize(DType t) {
  switch (t) {
    case DType::S4x2: case DType::S8: case DType::U8: case DType::Bool: return 1;
    case DType::S16: case DType::U16: case DType::F16: return 2;
    case DType::S32: case DType::U32: case DType::F32: return 4;
    case DType::S64: case DType::U64: case DType::F64: return 8;
    default: return 0;
  }
}

const char* dtypeName(DType t) {
  switch (t) {
    case DType::S4x2: return "s4x2";
    case DType::S8: return "s8";
    case DType::U8: return "u8";
    case DType::Bool: return "bool";
    case DType::S16: return "s16";
    case DType::U16: return "u16";
    case DType::F16: return "f16";
    case DType::S32: return "s32";
    case DType::U32: return "u32";
    case DType::F32: return "f32";
    case DType::S64: return "s64";
    case DType::U64: return "u64";
    case DType::F64: return "f64";
    default: return "unknown";
  }
}

namespace {

DType dtypeOf(uint8_t tag) {
  switch (tag) {
    case kTagS4x2: return DType::S4x2;
    case kTagS8: return DType::S8;
    case kTagS16: return DType::S16;
    case kTagS32: return DType::S32;
    case kTagS64: return DType::S64;
    case kTagU8: return DType::U8;
    case kTagBool: return DType::Bool;
    case kTagU16: return DType::U16;
    case kTagU32: return DType::U32;
    case kTagU64: return DType::U64;
    case kTagF16: return DType::F16;
    case kTagF32: return DType::F32;
    case kTagF64: return DType::F64;
    default: return DType::Unknown;   // the vector unit's own formats never appear at a graph's edge
  }
}

}  // namespace

// ---------------------------------------------------------------- Buffer

std::shared_ptr<Buffer> Buffer::create(uint64_t size) {
  std::shared_ptr<Buffer> b(new Buffer);
  b->impl_ = std::make_unique<Impl>();
  b->impl_->mem = devAlloc(size, kMemCacheable, "bllm_rt_buffer");
  return b;
}
Buffer::~Buffer() = default;
void* Buffer::data() const { return reinterpret_cast<void*>(impl_->mem.va); }
uint64_t Buffer::size() const { return impl_->mem.size; }
uint64_t Buffer::deviceAddress() const { return impl_->mem.dev; }

void Buffer::clean(uint64_t offset, uint64_t length) const {
  if (offset >= impl_->mem.size) return;
  devClean(impl_->mem.va + offset, std::min(length, impl_->mem.size - offset));
}
void Buffer::invalidate(uint64_t offset, uint64_t length) const {
  if (offset >= impl_->mem.size) return;
  devInvalidate(impl_->mem.va + offset, std::min(length, impl_->mem.size - offset));
}

// ---------------------------------------------------------------- Scratch

Scratch::Scratch() : impl_(std::make_unique<Impl>()) {}
Scratch::~Scratch() = default;
std::shared_ptr<Scratch> Scratch::create() { return std::shared_ptr<Scratch>(new Scratch); }
uint64_t Scratch::size() const {
  std::lock_guard<std::mutex> l(impl_->mu);
  return impl_->mem.size;
}

// ---------------------------------------------------------------- analysis

namespace detail {

namespace {

bool overlaps(const TensorRef& x, const TensorRef& y) {
  return x.slot >= 0 && x.slot == y.slot && x.off < y.off + y.span && y.off < x.off + x.span;
}
bool sameTensor(const TensorRef& x, const TensorRef& y) {
  return x.slot == y.slot && x.off == y.off && std::equal(x.dims, x.dims + 3, y.dims) &&
         std::equal(x.strides, x.strides + 3, y.strides);
}

// May `q` join `r` and run batch-parallel with it? See Region in internal.h.
bool fusable(const Region& r, const MatMulOp& q) {
  for (const auto& p : r.ops) {
    for (const TensorRef* t : {&p.out, &p.a, &p.b})
      if (overlaps(q.out, *t)) return false;
    for (const TensorRef* t : {&q.a, &q.b})
      if (overlaps(*t, p.out) && !sameTensor(*t, p.out)) return false;
  }
  return true;
}

void mergeRanges(std::vector<Range>& v) {
  std::sort(v.begin(), v.end(), [](const Range& a, const Range& b) {
    return a.slot != b.slot ? a.slot < b.slot : a.off < b.off;
  });
  std::vector<Range> out;
  for (const Range& r : v) {
    if (!out.empty() && out.back().slot == r.slot && r.off <= out.back().off + out.back().len) {
      out.back().len = std::max(out.back().len, r.off + r.len - out.back().off);
    } else {
      out.push_back(r);
    }
  }
  v.swap(out);
}

}  // namespace

Plan analyze(const HbmFile& f, uint32_t gi) {
  Plan p;
  p.graph = gi;
  const GraphMeta& g = f.graphs[gi];
  GraphInfo& info = p.info;
  info.name = g.name;
  info.description = g.description;
  auto refuse = [&](const std::string& why) {
    if (std::find(info.unsupported.begin(), info.unsupported.end(), why) == info.unsupported.end())
      info.unsupported.push_back(why);
  };

  // nash-e and nash-p code differ from nash-m in instructions and in the descriptor's
  // feature word; only nash-m has been run through this module so far.
  if (f.marchName != "nash-m") refuse("built for " + f.marchName + "; only nash-m code is supported so far");
  if (g.unknown) refuse("the graph record has fields this reader does not know");

  // ---- memory spaces
  p.slotOf.assign(f.memspaces.size(), -1);
  for (uint32_t ms : g.memspaces) {
    const Memspace& m = f.memspaces[ms];
    if (m.unknown) refuse("memory space " + m.name + " has fields this reader does not know");
    if (m.location == kLocL1m) continue;   // on-chip memory the hardware addresses itself
    if (m.location != kLocDdr) {
      refuse("memory space " + m.name + " is not in DDR");
      continue;
    }
    if (m.kind == kMsConstant) continue;   // the model image
    if (m.kind == kMsInputPyramidY || m.kind == kMsInputPyramidUV) {
      refuse("image (pyramid) input in " + m.name);
      continue;
    }
    if (m.kind != kMsInput && m.kind != kMsOutput && m.kind != kMsTemporary && m.kind != kMsIntermediate) {
      refuse("memory space " + m.name + " of unknown kind " + std::to_string(m.kind));
      continue;
    }
    if (p.slotOf[ms] >= 0) continue;
    p.slotOf[ms] = (int32_t)p.slots.size();
    Slot s;
    s.ms = ms;
    s.kind = m.kind;
    s.size = m.size;
    s.align = m.alignment;
    p.slots.push_back(s);
  }

  // ---- inputs and outputs
  auto tensor = [&](uint32_t vi, bool input) {
    const Variable& v = f.variables[vi];
    TensorInfo t;
    t.name = v.name;
    t.offset = v.offset;
    const Type& ty = f.types[v.type];
    const int32_t slot = p.slotOf[v.memspace];
    (input ? p.inputSlot : p.outputSlot).push_back(slot);
    if (ty.tag != kTagTensor) {
      refuse("graph " + std::string(input ? "input " : "output ") + v.name + " is not a tensor");
      return t;
    }
    t.dtype = dtypeOf(f.elemTag(ty));
    t.dims = ty.dims;
    t.strides = ty.strides;
    t.byte_size = ty.memSize;
    t.buffer_size = f.memspaces[v.memspace].size;
    if (ty.unknown || v.unknown)
      refuse("tensor " + v.name + " carries quantisation or encoding data this reader cannot decode");
    if (t.dtype == DType::Unknown) refuse("tensor " + v.name + " has an element type this module does not know");
    if (v.semantic != 1) refuse("image input " + v.name);
    for (size_t k = 0; k < t.dims.size(); ++k)
      if (t.dims[k] == kDynamic || t.strides[k] == kDynamic) refuse("tensor " + v.name + " has a dynamic shape or stride");
    if (slot < 0 || p.slots[slot].kind != (input ? kMsInput : kMsOutput))
      refuse("tensor " + v.name + " is not in an " + (input ? "input" : "output") + " memory space");
    else if (t.offset + t.byte_size > t.buffer_size)
      refuse("tensor " + v.name + " extends past its memory space");
    return t;
  };
  for (uint32_t vi : g.inputs) info.inputs.push_back(tensor(vi, true));
  for (uint32_t vi : g.outputs) info.outputs.push_back(tensor(vi, false));

  // ---- nodes
  std::set<std::string> ops;
  int32_t open = -1;   // the region still accepting MatMuls (none right after a BPU node)
  auto ref = [&](uint32_t vi, TensorRef* r) -> bool {
    const Variable& v = f.variables[vi];
    const Type& ty = f.types[v.type];
    if (ty.tag != kTagTensor || ty.dims.size() != 3 || f.elemTag(ty) != kTagF32) return false;
    for (int k = 0; k < 3; ++k) {
      if (ty.dims[k] <= 0 || ty.dims[k] == kDynamic || ty.strides[k] == kDynamic) return false;
      r->dims[k] = ty.dims[k];
      r->strides[k] = ty.strides[k];
    }
    if (ty.strides[2] != 4 || ty.strides[1] <= 0 || ty.strides[0] < 0) return false;   // rows of contiguous floats
    const Memspace& m = f.memspaces[v.memspace];
    r->slot = m.kind == kMsConstant ? -1 : p.slotOf[v.memspace];
    if (m.kind != kMsConstant && r->slot < 0) return false;
    r->off = v.offset;
    r->span = ty.memSize;
    // The kernel reads and writes through raw pointers: the operand must lie inside its space.
    const uint64_t room = r->slot < 0 ? f.rodataSize : p.slots[r->slot].size;
    return r->span > 0 && r->off <= room && r->span <= room - r->off;
  };
  for (uint32_t ni : g.nodes) {
    const Node& n = f.nodes[ni];
    if (n.unknown) refuse("node " + n.name + " has fields or register kinds this reader does not know");
    if (n.device == kDevBpu) {
      ++info.bpu_nodes;
      std::set<uint32_t> cores;
      for (const auto& t : n.tasks) {
        cores.insert(t.core);
        for (const auto& r : t.regs) {
          if (r.kind == kRegTensorStride) refuse("node " + n.name + " takes a row stride at run time (image input)");
          if (r.kind == kRegMemspace && f.memspaces[r.memspace].kind != kMsConstant && p.slotOf[r.memspace] < 0)
            refuse("node " + n.name + " uses memory space " + f.memspaces[r.memspace].name + " the graph does not list");
        }
      }
      if (n.tasks.empty()) refuse("BPU node " + n.name + " has no tasks");
      info.cores = std::max(info.cores, cores.size());
      info.bpu_tasks += cores.size();
      p.steps.push_back({true, (uint32_t)p.bpuNodes.size()});
      p.bpuNodes.push_back(ni);
      open = -1;
      continue;
    }
    if (n.device != kDevCpu) {
      refuse("node " + n.name + " runs on device " + std::to_string(n.device));
      continue;
    }
    ++info.cpu_nodes;
    const std::string op = n.op.substr(0, n.op.find('('));
    ops.insert(op);
    size_t nOut = 0;
    for (const auto& v : n.vars) nOut += v.usage == kUseOutput;
    if (op == "native::View" && n.params.size() == 2 && nOut == 1) {
      // A view only re-describes bytes. When the compiler placed its output on its input
      // (same space, same offset, same extent) there is nothing to do.
      const Variable& o = f.variables[n.params[0]];
      const Variable& i = f.variables[n.params[1]];
      const Type& to = f.types[o.type];
      const Type& ti = f.types[i.type];
      if (to.tag == kTagTensor && ti.tag == kTagTensor && o.memspace == i.memspace && o.offset == i.offset &&
          to.memSize == ti.memSize && f.elemTag(to) == f.elemTag(ti))
        continue;
      refuse("native::View " + n.name + " moves data (only views over the same bytes are supported)");
      continue;
    }
    if (op == "native::MatMul" && n.params.size() == 3 && nOut == 1) {
      MatMulOp m;
      const bool ok = ref(n.params[0], &m.out) && ref(n.params[1], &m.a) && ref(n.params[2], &m.b) &&
                      m.out.slot >= 0 && m.a.dims[0] == m.out.dims[0] && m.b.dims[0] == m.out.dims[0] &&
                      m.a.dims[1] == m.out.dims[1] && m.b.dims[2] == m.out.dims[2] && m.a.dims[2] == m.b.dims[1];
      if (!ok) {
        refuse("native::MatMul " + n.name + " is not an f32 [b,m,k] x [b,k,n] product with contiguous rows");
        continue;
      }
      if (overlaps(m.out, m.a) || overlaps(m.out, m.b)) {
        refuse("native::MatMul " + n.name + " writes over its own input");
        continue;
      }
      if (open >= 0 && p.regions[open].batch == m.out.dims[0] && fusable(p.regions[open], m)) {
        p.regions[open].ops.push_back(m);
      } else {
        open = (int32_t)p.regions.size();
        Region r;
        r.batch = m.out.dims[0];
        r.ops.push_back(m);
        p.regions.push_back(std::move(r));
        p.steps.push_back({false, (uint32_t)open});
      }
      continue;
    }
    refuse("CPU operator " + n.op + " (node " + n.name + ") has no kernel here");
  }
  info.cpu_ops.assign(ops.begin(), ops.end());
  if (info.cores > 1)
    refuse("compiled for " + std::to_string(info.cores) + " BPU cores; multi-core graphs are not supported yet");

  // ---- the cache maintenance each CPU region needs
  for (auto& r : p.regions) {
    for (size_t i = 0; i < r.ops.size(); ++i) {
      const MatMulOp& m = r.ops[i];
      r.work += (uint64_t)m.out.dims[0] * m.a.dims[1] * m.a.dims[2] * m.b.dims[2];
      r.writes.push_back({m.out.slot, m.out.off, m.out.span});
      for (const TensorRef* t : {&m.a, &m.b}) {
        if (t->slot < 0) continue;   // constants are never written
        bool produced = false;       // made by an earlier op of this region: still in our cache
        for (size_t j = 0; j < i; ++j) produced = produced || sameTensor(*t, r.ops[j].out);
        if (!produced) r.reads.push_back({t->slot, t->off, t->span});
      }
    }
    mergeRanges(r.reads);
    mergeRanges(r.writes);
  }

  // ---- scratch layout: intermediates side by side, then the temporaries
  // Every space starts on a page of the scratch; no file seen asks for more than that.
  for (const auto& s : p.slots)
    if ((s.kind == kMsIntermediate || s.kind == kMsTemporary) && s.align > kPage)
      refuse("memory space " + f.memspaces[s.ms].name + " needs " + std::to_string(s.align) +
             "-byte alignment; scratch spaces are placed on 4 KiB boundaries");
  uint64_t inter = 0;
  for (auto& s : p.slots)
    if (s.kind == kMsIntermediate) {
      s.scratchOff = inter;
      inter += alignUp(s.size, kPage);
      info.intermediate_bytes += s.size;
    }
  // Temporaries belong to one node each and nodes run one after another, so every node's
  // temporaries start at the same place. Should a temporary space be shared by nodes at
  // different positions, they all get their own room instead.
  std::vector<int64_t> tOff(p.slots.size(), -1);
  bool clash = false;
  uint64_t tMax = 0;
  for (uint32_t ni : p.bpuNodes) {
    uint64_t off = 0;
    for (uint32_t ms : f.nodes[ni].memspaces) {
      const int32_t s = p.slotOf[ms];
      if (s < 0 || p.slots[s].kind != kMsTemporary) continue;
      if (tOff[s] >= 0 && (uint64_t)tOff[s] != off) clash = true;
      if (tOff[s] < 0) tOff[s] = (int64_t)off;
      off += alignUp(p.slots[s].size, kPage);
      tMax = std::max(tMax, off);
    }
  }
  if (clash) tMax = 0;
  for (size_t s = 0; s < p.slots.size(); ++s)
    if (p.slots[s].kind == kMsTemporary && (clash || tOff[s] < 0)) {   // each gets its own room
      tOff[s] = (int64_t)tMax;
      tMax += alignUp(p.slots[s].size, kPage);
    }
  const uint64_t tempBase = alignUp(inter, kPage);
  for (size_t s = 0; s < p.slots.size(); ++s)
    if (p.slots[s].kind == kMsTemporary) p.slots[s].scratchOff = tempBase + (uint64_t)tOff[s];
  info.temporary_bytes = tMax;
  p.scratchBytes = tempBase + tMax;
  return p;
}

}  // namespace detail

// ---------------------------------------------------------------- Model

namespace {

std::mutex& registryMutex() {
  static std::mutex m;
  return m;
}
std::map<std::string, std::weak_ptr<Model>>& registry() {
  static auto* r = new std::map<std::string, std::weak_ptr<Model>>;
  return *r;
}

std::string canonical(const std::string& path) {
  char buf[PATH_MAX];
  if (!::realpath(path.c_str(), buf)) throw Error(path + ": " + std::strerror(errno));
  return buf;
}

// Read the whole file to `dst`. The file can be several GB, so in chunks.
void readFile(const std::string& path, uint8_t* dst, uint64_t size) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw Error(path + ": cannot open: " + std::strerror(errno));
  uint64_t done = 0;
  while (done < size) {
    const size_t want = (size_t)std::min<uint64_t>(size - done, 64ull << 20);
    const ssize_t got = ::pread(fd, dst + done, want, (off_t)done);
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) {
      ::close(fd);
      throw Error(path + ": read failed");
    }
    done += (uint64_t)got;
  }
  ::close(fd);
}

}  // namespace

Model::Model() : impl_(std::make_unique<Impl>()) {}

// The registry entry is left behind: open() replaces an expired one. Taking the registry
// lock here would deadlock when a load fails inside open(), which holds it.
Model::~Model() = default;

std::shared_ptr<Model> Model::open(const std::string& path) {
  const std::string key = canonical(path);
  std::lock_guard<std::mutex> l(registryMutex());
  auto it = registry().find(key);
  if (it != registry().end())
    if (auto m = it->second.lock()) return m;

  std::shared_ptr<Model> m(new Model);
  Impl& d = *m->impl_;
  d.path = key;
  d.file = std::make_unique<HbmFile>(key);
  const HbmFile& f = *d.file;

  // The whole file goes into one BPU buffer, 640 KiB in; instructions, constants and
  // vector-unit tables are used where they lie. Only the relocated words change.
  const uint64_t size = alignUp(f.fileSize + 2 * kImagePad, 64 * 1024);
  d.image = devAlloc(size, kMemCacheable | kMemShared, "bllm_rt_model", /*zero=*/false);
  uint8_t* base = reinterpret_cast<uint8_t*>(d.image.va);
  std::memset(base, 0, kImagePad);
  std::memset(base + kImagePad + f.fileSize, 0, size - kImagePad - f.fileSize);
  readFile(key, base + kImagePad, f.fileSize);
  d.fileVa = d.image.va + kImagePad;
  d.fileDev = d.image.dev + kImagePad;
  d.fileHost = d.image.host + kImagePad;
  for (const Reloc& r : f.relocs) {
    const uint32_t v = (uint32_t)((d.fileDev + r.target + (uint64_t)r.addend) >> r.shift);
    std::memcpy(base + kImagePad + r.writeAt, &v, 4);
  }
  // Descriptors carry addresses computed as buffer base + offset; make sure that is how
  // the driver mapped this buffer.
  const uint64_t probe = d.fileVa + f.rodataFileOffset;
  if (devIovaOf(probe) != d.fileDev + f.rodataFileOffset || hostIovaOf(probe) != d.fileHost + f.rodataFileOffset)
    throw Error(key + ": the BPU mapping of the model buffer is not linear");
  devClean(d.image.va, d.image.size);
  d.scratch = Scratch::create();
  registry()[key] = m;
  return m;
}

const std::string& Model::path() const { return impl_->path; }
const std::string& Model::march() const { return impl_->file->marchName; }
const std::string& Model::toolkit() const { return impl_->file->toolkit; }
uint64_t Model::imageBytes() const { return impl_->image.size; }
std::shared_ptr<Scratch> Model::scratch() const { return impl_->scratch; }

std::vector<std::string> Model::graphNames() const {
  std::vector<std::string> v;
  for (const auto& g : impl_->file->graphs) v.push_back(g.name);
  return v;
}

uint32_t Model::Impl::graphIndex(const std::string& name) const {
  for (uint32_t i = 0; i < file->graphs.size(); ++i)
    if (file->graphs[i].name == name) return i;
  throw Error(path + ": no graph named " + name);
}

std::shared_ptr<const Plan> Model::Impl::plan(uint32_t graph) {
  std::lock_guard<std::mutex> l(mu);
  auto it = plans.find(graph);
  if (it != plans.end()) return it->second;
  auto p = std::make_shared<const Plan>(analyze(*file, graph));
  plans[graph] = p;
  return p;
}

GraphInfo Model::info(const std::string& graph) const {
  return impl_->plan(impl_->graphIndex(graph))->info;
}

std::vector<GraphInfo> Model::describe(const std::string& path) {
  HbmFile f(path);
  std::vector<GraphInfo> out;
  for (uint32_t i = 0; i < f.graphs.size(); ++i) out.push_back(analyze(f, i).info);
  return out;
}

// ---------------------------------------------------------------- priority

uint32_t priorityFromUcp(int ucp) {
  // What libdnn hands libbpu for each UCP priority, observed on the board: 255 -> 2,
  // 254 -> 1, everything below -> 0. The finer UCP levels only order tasks inside UCP's own
  // queue, which this runtime does not have.
  return ucp >= 255 ? 2 : ucp == 254 ? 1 : 0;
}

}  // namespace rt
}  // namespace bllm
