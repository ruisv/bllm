// .hbm reader — see hbm_file.h for what the file holds.
#include "rt/hbm_file.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>
#include <unordered_map>

#include "bllm/rt.h"

namespace bllm {
namespace rt {
namespace detail {

size_t scalarSize(uint8_t tag) {
  switch (tag) {
    case kTagS4x2: case kTagS8: case kTagU8: case kTagBool: return 1;
    case kTagS16: case kTagU16: case kTagF16: case kTagVpuBf16: return 2;
    case kTagS32: case kTagU32: case kTagF32: case kTagVpuF32: return 4;
    case kTagS64: case kTagU64: case kTagF64: return 8;
    default: return 0;
  }
}

namespace {

[[noreturn]] void bad(const std::string& path, const std::string& what) {
  throw Error(path + ": " + what);
}

template <class T>
T rd(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}

// The file, mapped read-only for the duration of parsing.
class Mapping {
 public:
  explicit Mapping(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) bad(path, std::string("cannot open: ") + std::strerror(errno));
    // A throwing constructor runs no destructor: close the descriptor on every way out.
    struct stat st {};
    const char* why = nullptr;
    if (::fstat(fd_, &st) != 0) why = "cannot stat";
    else if ((uint64_t)st.st_size < 64) why = "too small to be an .hbm";
    void* p = MAP_FAILED;
    if (!why) {
      size_ = (uint64_t)st.st_size;
      p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
      if (p == MAP_FAILED) why = "cannot map";
    }
    if (why) {
      ::close(fd_);
      bad(path, why);
    }
    data_ = static_cast<const uint8_t*>(p);
  }
  ~Mapping() {
    if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
    if (fd_ >= 0) ::close(fd_);
  }
  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;
  const uint8_t* data() const { return data_; }
  uint64_t size() const { return size_; }

 private:
  int fd_ = -1;
  const uint8_t* data_ = nullptr;
  uint64_t size_ = 0;
};

// ---------------------------------------------------------------- ELF64 little endian

struct Section {
  std::string name;
  uint32_t type = 0;
  uint64_t addr = 0, offset = 0, size = 0;
  uint32_t link = 0;
};
struct Segment {
  uint32_t type = 0;
  uint64_t offset = 0, vaddr = 0, memsz = 0;
};
struct Sym {
  std::string_view name;
  uint64_t value = 0, size = 0;
  uint16_t shndx = 0;
};

// An ELF image starting `base` bytes into the file and `size` bytes long.
class Elf {
 public:
  Elf(const std::string& path, const uint8_t* file, uint64_t fileSize, uint64_t base, uint64_t size)
      : path_(path), f_(file), base(base), size_(size) {
    if (base > fileSize || size > fileSize - base || size < 64) bad(path_, "ELF image out of range");
    const uint8_t* h = f_ + base;
    if (std::memcmp(h, "\x7f" "ELF", 4) != 0) bad(path_, "no ELF magic");
    if (h[4] != 2 || h[5] != 1) bad(path_, "not a 64-bit little-endian ELF");
    type = rd<uint16_t>(h + 16);
    machine = rd<uint16_t>(h + 18);
    flags = rd<uint32_t>(h + 48);
    const uint64_t phoff = rd<uint64_t>(h + 32), shoff = rd<uint64_t>(h + 40);
    const uint16_t phentsize = rd<uint16_t>(h + 54), phnum = rd<uint16_t>(h + 56);
    const uint16_t shentsize = rd<uint16_t>(h + 58), shnum = rd<uint16_t>(h + 60);
    const uint16_t shstrndx = rd<uint16_t>(h + 62);
    std::vector<uint32_t> nameOff;
    for (uint16_t i = 0; i < shnum; ++i) {
      const uint8_t* s = at(shoff + (uint64_t)i * shentsize, 64);
      Section sec;
      nameOff.push_back(rd<uint32_t>(s));
      sec.type = rd<uint32_t>(s + 4);
      sec.addr = rd<uint64_t>(s + 16);
      sec.offset = rd<uint64_t>(s + 24);
      sec.size = rd<uint64_t>(s + 32);
      sec.link = rd<uint32_t>(s + 40);
      secs_.push_back(sec);
    }
    if (shstrndx >= secs_.size()) bad(path_, "bad section name table");
    for (size_t i = 0; i < secs_.size(); ++i) secs_[i].name = std::string(cstr(secs_[shstrndx].offset + nameOff[i]));
    for (uint16_t i = 0; i < phnum; ++i) {
      const uint8_t* p = at(phoff + (uint64_t)i * phentsize, 56);
      Segment seg;
      seg.type = rd<uint32_t>(p);
      seg.offset = rd<uint64_t>(p + 8);
      seg.vaddr = rd<uint64_t>(p + 16);
      seg.memsz = rd<uint64_t>(p + 40);
      segs_.push_back(seg);
    }
  }

  const Section* find(std::string_view name) const {
    for (const auto& s : secs_)
      if (s.name == name) return &s;
    return nullptr;
  }
  const Section& sectionAt(size_t i) const {
    if (i >= secs_.size()) bad(path_, "section index out of range");
    return secs_[i];
  }
  const uint8_t* bytes(const Section& s) const { return at(s.offset, s.size); }

  // A virtual address to an offset inside this ELF, through its loadable segments.
  uint64_t v2o(uint64_t va) const {
    for (const auto& p : segs_) {
      const uint64_t span = p.memsz ? p.memsz : 1;
      if (p.type == 1 && p.vaddr <= va && va < p.vaddr + span) return va - p.vaddr + p.offset;
    }
    bad(path_, "address outside every loadable segment of an embedded ELF");
  }

  // Index 0 is the null symbol, kept so relocations can index the table directly.
  std::vector<Sym> symbols(const Section& tab) const {
    const Section& strs = sectionAt(tab.link);
    const uint8_t* p = bytes(tab);
    std::vector<Sym> out(tab.size / 24);
    for (size_t i = 0; i < out.size(); ++i) {
      const uint8_t* e = p + 24 * i;
      out[i].name = cstr(strs.offset + rd<uint32_t>(e));
      out[i].shndx = rd<uint16_t>(e + 6);
      out[i].value = rd<uint64_t>(e + 8);
      out[i].size = rd<uint64_t>(e + 16);
    }
    return out;
  }

  const uint64_t base;
  uint16_t type = 0, machine = 0;
  uint32_t flags = 0;

 private:
  const uint8_t* at(uint64_t off, uint64_t n) const {
    if (off > size_ || n > size_ - off) bad(path_, "ELF structure out of range");
    return f_ + base + off;
  }
  std::string_view cstr(uint64_t off) const {
    if (off >= size_) bad(path_, "ELF string out of range");
    const char* s = reinterpret_cast<const char*>(f_ + base + off);
    const size_t n = strnlen(s, size_ - off);
    if (n == size_ - off) bad(path_, "unterminated ELF string");
    return std::string_view(s, n);
  }

  std::string path_;
  const uint8_t* f_;
  uint64_t size_;
  std::vector<Section> secs_;
  std::vector<Segment> segs_;
};

// ---------------------------------------------------------------- FlatBuffers, read side
//
// No generated code: tables are read by slot number. Every read is bounds-checked, so a
// damaged file ends in an Error rather than a crash. `check` records the slots a table
// carries that this reader has no meaning for; callers decide whether that matters.
class Fb {
 public:
  Fb(const std::string& path, const uint8_t* b, uint64_t n, const uint8_t* s, uint64_t sn,
     const uint8_t* bi, uint64_t bin, std::vector<std::string>* unknown)
      : path_(path), b_(b), n_(n), s_(s), sn_(sn), bi_(bi), bin_(bin), unknown_(unknown) {}

  uint8_t u8(uint64_t o) const { return *at(o, 1); }
  uint16_t u16(uint64_t o) const { return rd<uint16_t>(at(o, 2)); }
  uint32_t u32(uint64_t o) const { return rd<uint32_t>(at(o, 4)); }
  int32_t i32(uint64_t o) const { return rd<int32_t>(at(o, 4)); }
  uint64_t u64(uint64_t o) const { return rd<uint64_t>(at(o, 8)); }

  uint64_t root() const { return u32(0); }

  int slots(uint64_t t) const { return (u16(vtable(t)) - 4) / 2; }
  // Absolute position of field `i` of table `t`, or 0 when the field is absent.
  uint64_t pos(uint64_t t, int i) const {
    const uint64_t vt = vtable(t);
    if (i >= (u16(vt) - 4) / 2) return 0;
    const uint16_t o = u16(vt + 4 + 2 * (uint64_t)i);
    return o ? t + o : 0;
  }
  bool has(uint64_t t, int i) const { return pos(t, i) != 0; }

  // Returns true when `t` carries a slot outside `known` (a bit mask of slot numbers).
  bool check(uint64_t t, uint64_t known, const char* name) const {
    bool any = false;
    const int n = slots(t);
    for (int i = 0; i < n; ++i) {
      if (!pos(t, i) || (i < 64 && (known >> i & 1))) continue;
      any = true;
      std::string tag = std::string(name) + ".f" + std::to_string(i);
      bool seen = false;
      for (const auto& u : *unknown_) seen = seen || u == tag;
      if (!seen) unknown_->push_back(tag);
    }
    return any;
  }

  uint8_t getU8(uint64_t t, int i, uint8_t d) const { const uint64_t p = pos(t, i); return p ? u8(p) : d; }
  uint32_t getU32(uint64_t t, int i, uint32_t d) const { const uint64_t p = pos(t, i); return p ? u32(p) : d; }
  int32_t getI32(uint64_t t, int i, int32_t d) const { const uint64_t p = pos(t, i); return p ? i32(p) : d; }
  uint64_t getU64(uint64_t t, int i, uint64_t d) const { const uint64_t p = pos(t, i); return p ? u64(p) : d; }

  // {u64 offset, u64 length incl. NUL} into the string pool.
  std::string sref(uint64_t t, int i) const {
    const uint64_t p = pos(t, i);
    if (!p) return {};
    const uint64_t a = u64(p), n = u64(p + 8);
    if (a > sn_ || n > sn_ - a) bad(path_, "string reference out of range");
    std::string s(reinterpret_cast<const char*>(s_ + a), n);
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
  }
  // {u64 offset, u64 length} into the binary pool, read as i64 values.
  std::vector<int64_t> i64s(uint64_t t, int i) const {
    const uint64_t p = pos(t, i);
    if (!p) return {};
    const uint64_t a = u64(p), n = u64(p + 8);
    if (a > bin_ || n > bin_ - a || n % 8) bad(path_, "binary reference out of range");
    std::vector<int64_t> v(n / 8);
    std::memcpy(v.data(), bi_ + a, n);
    return v;
  }
  uint64_t table(uint64_t t, int i) const {
    const uint64_t p = pos(t, i);
    return p ? p + u32(p) : 0;
  }
  std::vector<uint32_t> vecU32(uint64_t t, int i) const {
    const uint64_t p = pos(t, i);
    if (!p) return {};
    const uint64_t q = p + u32(p);
    const uint32_t n = u32(q);
    std::vector<uint32_t> v(n);
    if (n) std::memcpy(v.data(), at(q + 4, 4ull * n), 4ull * n);
    return v;
  }
  std::vector<uint64_t> vecTables(uint64_t t, int i) const {
    const uint64_t p = pos(t, i);
    if (!p) return {};
    const uint64_t q = p + u32(p);
    const uint32_t n = u32(q);
    std::vector<uint64_t> v(n);
    for (uint32_t j = 0; j < n; ++j) {
      const uint64_t e = q + 4 + 4ull * j;
      v[j] = e + u32(e);
    }
    return v;
  }

 private:
  const uint8_t* at(uint64_t o, uint64_t n) const {
    if (o > n_ || n > n_ - o) bad(path_, "metadata out of range");
    return b_ + o;
  }
  uint64_t vtable(uint64_t t) const {
    const int64_t vt = (int64_t)t - (int64_t)i32(t);
    if (vt < 0) bad(path_, "bad vtable");
    return (uint64_t)vt;
  }

  std::string path_;
  const uint8_t* b_;
  uint64_t n_;
  const uint8_t* s_;
  uint64_t sn_;
  const uint8_t* bi_;
  uint64_t bin_;
  std::vector<std::string>* unknown_;
};

constexpr uint64_t bits(std::initializer_list<int> l) {
  uint64_t m = 0;
  for (int i : l) m |= 1ull << i;
  return m;
}

std::string marchOf(uint32_t code) {
  switch (code) {
    case 0x453342: return "nash-e";   // "B3E" packed little endian
    case 0x4D3342: return "nash-m";
    case 0x503342: return "nash-p";
    case 0x483342: return "nash-h";
    default: {
      char b[32];
      std::snprintf(b, sizeof b, "unknown(%#x)", code);
      return b;
    }
  }
}

}  // namespace

const Type& HbmFile::tensorType(uint32_t var) const {
  if (var >= variables.size() || variables[var].type >= types.size()) throw Error(path + ": bad variable index");
  const Type& t = types[variables[var].type];
  if (t.tag != kTagTensor) throw Error(path + ": variable " + variables[var].name + " is not a tensor");
  return t;
}

uint8_t HbmFile::elemTag(const Type& t) const {
  return t.elem < types.size() ? types[t.elem].tag : 0;
}

HbmFile::HbmFile(const std::string& p) : path(p) {
  Mapping map(path);
  const uint8_t* f = map.data();
  fileSize = map.size();
  Elf outer(path, f, fileSize, 0, fileSize);
  // ET_REL from the hbdk linker, ET_EXEC from the toolchain's release builds
  if (outer.type != 1 && outer.type != 2) bad(path, "the outer ELF is neither ET_REL nor ET_EXEC");
  const Section* info = outer.find(".horizon.hbm_info");
  const Section* strs = outer.find(".horizon.string_info");
  const Section* bins = outer.find(".horizon.binary_info");
  if (!info || !strs || !bins) bad(path, "not an .hbm (metadata sections missing)");
  if (!outer.find(".horizon.hbm_checksum")) bad(path, "an unlinked object (.hbo), not an .hbm");
  const Section* acuSec = outer.find(".horizon.acu_elf");
  if (!acuSec) bad(path, "no BPU code section");

  Fb fb(path, outer.bytes(*info), info->size, outer.bytes(*strs), strs->size, outer.bytes(*bins),
        bins->size, &unknownFields);
  const uint64_t r = fb.root();
  fb.check(r, bits({0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12}), "Hbm");
  marchCode = fb.getU32(r, 0, 0);
  marchName = marchOf(marchCode);

  for (uint64_t t : fb.vecTables(r, 10)) {   // versions
    fb.check(t, bits({0, 1, 2, 3, 4, 5, 6}), "Version");
    if (toolkit.empty()) toolkit = fb.sref(t, 6);
  }
  std::vector<std::string> descriptions;
  for (uint64_t t : fb.vecTables(r, 2)) {
    fb.check(t, bits({0, 1}), "Description");
    const uint64_t v = fb.table(t, 1);
    std::string s;
    if (v && fb.getU8(t, 0, 0) == 1) {
      fb.check(v, bits({0}), "Description.string");
      s = fb.sref(v, 0);
    }
    descriptions.push_back(std::move(s));
  }

  for (uint64_t t : fb.vecTables(r, 8)) {
    Type ty;
    ty.unknown = fb.check(t, bits({0, 1}), "Type");
    ty.tag = fb.getU8(t, 0, 0);
    const uint64_t v = fb.table(t, 1);
    if (ty.tag == kTagTensor) {
      if (!v) bad(path, "tensor type without body");
      // Slots 2, 3 and 5 would hold quantisation / encoding data in this table; no file we
      // have seen carries them, so their meaning is unknown and such a tensor is flagged.
      ty.unknown |= fb.check(v, bits({0, 1, 4, 6}), "TensorType");
      ty.dims = fb.i64s(v, 0);
      ty.strides = fb.i64s(v, 1);
      ty.elem = fb.getU32(v, 4, 0);
      ty.memSize = fb.getU64(v, 6, UINT64_MAX);
      if (ty.dims.size() != ty.strides.size()) bad(path, "tensor with mismatched dims and strides");
    } else if (ty.tag == kTagArray) {
      if (v) {
        ty.unknown |= fb.check(v, bits({0, 1}), "ArrayType");
        ty.elem = fb.getU32(v, 0, 0);
        ty.count = fb.getU32(v, 1, 0);
      }
    } else if (scalarSize(ty.tag) == 0) {
      ty.unknown = true;
    } else if (v) {
      ty.unknown |= fb.check(v, 0, "Scalar");
    }
    types.push_back(std::move(ty));
  }
  // Releases before 4.4 do not store a tensor's byte size; it is the span of the last element.
  for (auto& ty : types) {
    if (ty.tag != kTagTensor || ty.memSize != UINT64_MAX) continue;
    const size_t e = ty.elem < types.size() ? scalarSize(types[ty.elem].tag) : 0;
    bool dynamic = false, empty = false;
    uint64_t span = e;
    for (size_t k = 0; k < ty.dims.size(); ++k) {
      if (ty.dims[k] == kDynamic || ty.strides[k] == kDynamic) dynamic = true;
      else if (ty.dims[k] <= 0) empty = true;
      else span += (uint64_t)(ty.dims[k] - 1) * (uint64_t)ty.strides[k];
    }
    ty.memSize = (dynamic || empty) ? 0 : span;
  }

  for (uint64_t t : fb.vecTables(r, 5)) {
    Memspace m;
    m.unknown = fb.check(t, bits({0, 1, 2, 3, 5}), "Memspace");
    m.kind = fb.getU32(t, 0, 0);
    m.alignment = fb.getU64(t, 1, 0);
    m.size = fb.getU64(t, 2, 0);
    m.name = fb.sref(t, 3);
    m.location = fb.getU8(t, 5, kLocDdr);
    memspaces.push_back(std::move(m));
  }

  for (uint64_t t : fb.vecTables(r, 9)) {
    Variable v;
    v.unknown = fb.check(t, bits({0, 2, 3, 4, 5}), "Variable");
    v.name = fb.sref(t, 0);
    v.memspace = fb.getU32(t, 2, 0);
    v.offset = fb.getU64(t, 3, 0);
    v.type = fb.getU32(t, 4, 0);
    v.semantic = fb.getU32(t, 5, 1);
    if (v.memspace >= memspaces.size() || v.type >= types.size()) bad(path, "variable refers out of range");
    variables.push_back(std::move(v));
  }

  for (uint64_t t : fb.vecTables(r, 6)) {
    Node n;
    n.unknown = fb.check(t, bits({0, 1, 2, 3, 4, 5, 6}), "Node");
    n.name = fb.sref(t, 0);
    n.memspaces = fb.vecU32(t, 2);
    for (uint64_t v : fb.vecTables(t, 3)) {
      n.unknown |= fb.check(v, bits({0, 1, 2, 3}), "NodeVar");
      NodeVar nv;
      nv.var = fb.getU32(v, 0, 0);
      nv.usage = fb.getU32(v, 1, 0);
      if (nv.var >= variables.size()) bad(path, "node variable out of range");
      n.vars.push_back(nv);
    }
    if (const uint64_t lat = fb.table(t, 4)) {
      n.unknown |= fb.check(lat, bits({0}), "Latency");
      n.latencyNs = fb.getU64(lat, 0, 0);
    }
    n.device = fb.getU8(t, 5, 0);
    const uint64_t impl = fb.table(t, 6);
    if (n.device == kDevBpu && impl) {
      n.unknown |= fb.check(impl, bits({0}), "BpuNode");
      for (uint64_t k : fb.vecTables(impl, 0)) {
        BpuTask task;
        n.unknown |= fb.check(k, bits({0, 1, 2, 4}), "BpuTask");
        task.core = fb.getU32(k, 0, 0);
        task.symbol = fb.sref(k, 1);
        task.attrPresent = fb.has(k, 4);
        for (uint64_t g : fb.vecTables(k, 2)) {
          n.unknown |= fb.check(g, bits({0, 1, 2}), "RegDemand");
          RegDemand d;
          d.reg = fb.getU32(g, 0, 0);
          d.kind = fb.getU8(g, 1, 0);
          const uint64_t dv = fb.table(g, 2);
          if (d.kind == kRegMemspace && dv) {
            n.unknown |= fb.check(dv, bits({0, 1, 2}), "MemspaceDemand");
            d.memspace = fb.getU32(dv, 0, 0);
            d.offset = fb.getU64(dv, 1, 0);
            if (d.memspace >= memspaces.size()) bad(path, "register demand names no memspace");
          } else if (d.kind == kRegConstant) {
            if (dv) n.unknown |= fb.check(dv, bits({0}), "ConstantDemand");
            d.value = dv ? fb.getU64(dv, 0, 0) : 0;
          } else if (d.kind == kRegCoreBase) {
            if (dv) n.unknown |= fb.check(dv, bits({0}), "CoreBaseDemand");
            d.core = dv ? fb.getU32(dv, 0, 0) : 0;
          } else if (d.kind == kRegTensorStride && dv) {
            n.unknown |= fb.check(dv, bits({0, 1}), "StrideDemand");
            d.var = fb.getU32(dv, 0, 0);
            d.strideIndex = fb.getI32(dv, 1, 0);
          } else {
            n.unknown = true;   // a register kind never seen: refuse rather than guess
          }
          task.regs.push_back(d);
        }
        n.tasks.push_back(std::move(task));
      }
    } else if (n.device == kDevCpu && impl) {
      n.unknown |= fb.check(impl, bits({0, 1}), "CpuNode");
      n.op = fb.sref(impl, 0);
      n.params = fb.vecU32(impl, 1);
      for (uint32_t v : n.params)
        if (v >= variables.size()) bad(path, "CPU parameter out of range");
    } else {
      n.unknown = true;
    }
    for (uint32_t m : n.memspaces)
      if (m >= memspaces.size()) bad(path, "node memspace out of range");
    nodes.push_back(std::move(n));
  }

  for (uint64_t t : fb.vecTables(r, 4)) {
    GraphMeta g;
    g.unknown = fb.check(t, bits({0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13}), "Graph");
    g.name = fb.sref(t, 0);
    if (fb.has(t, 2)) {
      const uint32_t d = fb.getU32(t, 2, 0);
      if (d < descriptions.size()) g.description = descriptions[d];
    }
    g.nodes = fb.vecU32(t, 3);
    g.inputs = fb.vecU32(t, 4);
    g.outputs = fb.vecU32(t, 5);
    g.memspaces = fb.vecU32(t, 6);
    for (uint32_t i : g.nodes)
      if (i >= nodes.size()) bad(path, "graph node out of range");
    for (uint32_t i : g.inputs)
      if (i >= variables.size()) bad(path, "graph input out of range");
    for (uint32_t i : g.outputs)
      if (i >= variables.size()) bad(path, "graph output out of range");
    for (uint32_t i : g.memspaces)
      if (i >= memspaces.size()) bad(path, "graph memspace out of range");
    if (const uint64_t e = fb.table(t, 11)) fb.check(e, bits({0}), "GraphF11");
    for (uint64_t e : fb.vecTables(t, 10)) fb.check(e, bits({0, 1}), "EnvVar");
    graphs.push_back(std::move(g));
  }

  // ---- tie the metadata to the embedded ELF objects
  Elf acu(path, f, fileSize, acuSec->offset, acuSec->size);
  const Section* ro = acu.find(".rodata");
  const Section* symtab = acu.find(".symtab");
  if (!ro || !symtab) bad(path, "BPU code object without .rodata or .symtab");
  rodataFileOffset = acu.base + ro->offset;
  rodataSize = ro->size;
  acu.bytes(*ro);   // throws unless the constants lie inside the file
  {
    std::unordered_map<std::string_view, std::pair<uint64_t, uint64_t>> syms;
    for (const auto& s : acu.symbols(*symtab))
      if (!s.name.empty()) syms.emplace(s.name, std::make_pair(s.value, s.size));
    for (auto& n : nodes)
      for (auto& task : n.tasks) {
        auto it = syms.find(task.symbol);
        if (it == syms.end()) bad(path, "instruction symbol " + task.symbol + " missing");
        task.instrFileOffset = acu.base + acu.v2o(it->second.first);
        task.instrSize = it->second.second;
        // The BPU fetches these bytes from the loaded copy of the file.
        if (task.instrSize == 0 || task.instrFileOffset > fileSize || task.instrSize > fileSize - task.instrFileOffset)
          bad(path, "instructions of " + task.symbol + " lie outside the file");
      }
    // A constant's offset is not stored: it is where its same-named symbol sits in .rodata.
    for (auto& v : variables) {
      if (memspaces[v.memspace].kind != kMsConstant) continue;
      auto it = syms.find(v.name);
      if (it != syms.end()) v.offset = it->second.first - ro->addr;
    }
  }
  for (auto& m : memspaces)
    if (m.kind == kMsConstant && m.size == 0) m.size = rodataSize;

  // ---- load-time relocations of the embedded ELFs
  //   type 9 (ACU): u32 at P      = (base + S + A) >> 4
  //   type 2 (VPU): u32 at P + 4  = (base + S + A) >> 4   (the value half of a register pair)
  //   type 3 (VPU): u32 at P + 4  = (base + S + A) >> 8
  // S is the symbol's file offset; ACU references to VPU symbols resolve by name.
  std::vector<const Elf*> elfs{&acu};
  std::unique_ptr<Elf> vpu;
  if (const Section* vs = outer.find(".horizon.vpu_elf")) {
    vpu = std::make_unique<Elf>(path, f, fileSize, vs->offset, vs->size);
    elfs.push_back(vpu.get());
  }
  std::unordered_map<std::string_view, uint64_t> exports;
  std::vector<std::vector<Sym>> dyn(elfs.size());
  for (size_t k = 0; k < elfs.size(); ++k) {
    if (const Section* ds = elfs[k]->find(".dynsym")) dyn[k] = elfs[k]->symbols(*ds);
    for (const auto& s : dyn[k])
      if (s.shndx && !s.name.empty()) exports.emplace(s.name, elfs[k]->base + elfs[k]->v2o(s.value));
  }
  for (size_t k = 0; k < elfs.size(); ++k) {
    const Elf& e = *elfs[k];
    const Section* rs = e.find(".rela.dyn");
    if (!rs) continue;
    const uint8_t* p = e.bytes(*rs);
    for (uint64_t j = 0; j < rs->size / 24; ++j) {
      const uint64_t off = rd<uint64_t>(p + 24 * j), rinfo = rd<uint64_t>(p + 24 * j + 8);
      const int64_t add = rd<int64_t>(p + 24 * j + 16);
      const uint32_t type = (uint32_t)(rinfo & 0xffffffffu), si = (uint32_t)(rinfo >> 32);
      Reloc rl;
      rl.addend = add;
      uint64_t where = 0;
      if (type == 9) { where = 0; rl.shift = 4; }
      else if (type == 2) { where = 4; rl.shift = 4; }
      else if (type == 3) { where = 4; rl.shift = 8; }
      else bad(path, "unknown relocation type " + std::to_string(type));
      if (si == 0 || si >= dyn[k].size()) bad(path, "relocation without a symbol");
      const Sym& s = dyn[k][si];
      if (s.shndx) {
        rl.target = e.base + e.v2o(s.value);
      } else {
        auto it = exports.find(s.name);
        if (it == exports.end()) bad(path, "unresolved symbol " + std::string(s.name));
        rl.target = it->second;
      }
      rl.writeAt = e.base + e.v2o(off) + where;
      if (rl.writeAt + 4 > fileSize) bad(path, "relocation outside the file");
      relocs.push_back(rl);
    }
  }
}

}  // namespace detail
}  // namespace rt
}  // namespace bllm
