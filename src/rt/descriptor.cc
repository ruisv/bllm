// Task descriptor builder — see descriptor.h.
#include "rt/descriptor.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

#include "bllm/rt.h"

namespace bllm {
namespace rt {
namespace detail {

namespace {

// A FlatBuffers builder: the buffer grows toward lower addresses, positions are counted
// from the end ("reverse" positions), identical vtables are written once. The order in
// which fields and objects are added decides the bytes, so callers below add them in
// exactly the order that reproduces the reference layout.
class Builder {
 public:
  Builder() : buf_(4096), head_(4096) {}

  size_t used() const { return buf_.size() - head_; }

  void start() {
    fields_.clear();
    tableStart_ = used();
  }
  template <class T>
  size_t add(int slot, T v) {
    const size_t p = push(v);
    fields_.push_back({uint16_t(4 + 2 * slot), p});
    return p;
  }
  size_t addOffset(int slot, size_t target) {
    const size_t p = pushOffset(target);
    fields_.push_back({uint16_t(4 + 2 * slot), p});
    return p;
  }
  size_t end() {
    const size_t obj = push<uint32_t>(0xF0F0F0F0u);   // the vtable offset, patched below
    uint16_t vtLen = 4;
    for (const auto& f : fields_) vtLen = std::max<uint16_t>(vtLen, uint16_t(f.first + 2));
    std::vector<uint8_t> vt(vtLen, 0);
    put<uint16_t>(vt.data(), vtLen);
    put<uint16_t>(vt.data() + 2, uint16_t(obj - tableStart_));
    for (const auto& f : fields_) put<uint16_t>(vt.data() + f.first, uint16_t(obj - f.second));
    size_t found = 0;
    for (size_t rp : vtables_) {
      const size_t a = buf_.size() - rp;
      if (a + vtLen <= buf_.size() && std::memcmp(&buf_[a], vt.data(), vtLen) == 0) {
        found = rp;
        break;
      }
    }
    if (!found) {
      makeSpace(vtLen);
      std::memcpy(&buf_[head_], vt.data(), vtLen);
      found = used();
      vtables_.push_back(found);
    }
    put<int32_t>(&buf_[buf_.size() - obj], int32_t(found - obj));
    fields_.clear();
    return obj;
  }

  size_t vectorOffsets(const std::vector<size_t>& targets) {
    const size_t n = targets.size();
    align(4 * n, 4);
    makeSpace(4 * n);
    const size_t base = used();
    for (size_t i = 0; i < n; ++i) put<uint32_t>(&buf_[head_ + 4 * i], uint32_t(base - 4 * i - targets[i]));
    return push<uint32_t>(uint32_t(n));
  }
  size_t vectorU32(const std::vector<uint32_t>& values) {
    const size_t n = values.size();
    align(4 * n, 4);
    makeSpace(4 * n);
    if (n) std::memcpy(&buf_[head_], values.data(), 4 * n);
    return push<uint32_t>(uint32_t(n));
  }
  size_t string(const std::string& s) {
    align(s.size() + 1, 4);
    makeSpace(1);   // the NUL
    makeSpace(s.size());
    if (!s.empty()) std::memcpy(&buf_[head_], s.data(), s.size());
    return push<uint32_t>(uint32_t(s.size()));
  }
  std::vector<uint8_t> finish(size_t root) {
    vtables_.clear();
    align(4, minAlign_);
    pushOffset(root);
    return std::vector<uint8_t>(buf_.begin() + (ptrdiff_t)head_, buf_.end());
  }

 private:
  template <class T>
  static void put(uint8_t* p, T v) { std::memcpy(p, &v, sizeof v); }

  void makeSpace(size_t n) {
    while (head_ < n) {   // double, keeping the written bytes at the end
      const size_t old = buf_.size();
      std::vector<uint8_t> nb(old * 2, 0);
      std::memcpy(nb.data() + old, buf_.data(), old);
      buf_.swap(nb);
      head_ += old;
    }
    head_ -= n;   // new bytes are still zero: space below head is never written before this
  }
  void align(size_t len, size_t a) {
    if (a > minAlign_) minAlign_ = a;
    makeSpace((a - (used() + len) % a) % a);
  }
  template <class T>
  size_t push(T v) {
    align(sizeof v, sizeof v);
    makeSpace(sizeof v);
    put<T>(&buf_[head_], v);
    return used();
  }
  size_t pushOffset(size_t target) {
    align(4, 4);
    makeSpace(4);
    put<uint32_t>(&buf_[head_], uint32_t(used() - target));
    return used();
  }

  std::vector<uint8_t> buf_;
  size_t head_;
  size_t minAlign_ = 1;
  size_t tableStart_ = 0;
  std::vector<size_t> vtables_;
  std::vector<std::pair<uint16_t, size_t>> fields_;
};

constexpr uint32_t kSmmuHost = 4;   // Addr kind: 0 = device IOVA (the default, so not written), 4 = host

struct RevPos {
  size_t va, dev, host, addrDev, addrHost;
};

std::vector<uint8_t> buildBasic(const DescriptorSpec& s, std::vector<RevPos>* rp) {
  Builder b;
  std::vector<size_t> memOff;
  rp->resize(s.mems.size());
  for (size_t i = 0; i < s.mems.size(); ++i) {
    const MemEntry& m = s.mems[i];
    RevPos& r = (*rp)[i];
    b.start();
    r.addrDev = b.add<uint64_t>(1, m.dev);
    const size_t a0 = b.end();
    b.start();
    r.addrHost = b.add<uint64_t>(1, m.host);
    b.add<uint32_t>(0, kSmmuHost);
    const size_t a4 = b.end();
    const size_t v = b.vectorOffsets({a0, a4});
    b.start();
    r.host = b.add<uint64_t>(6, m.host);
    r.dev = b.add<uint64_t>(5, m.dev);
    b.add<uint64_t>(1, m.size);
    r.va = b.add<uint64_t>(0, m.va);
    b.addOffset(3, v);
    memOff.push_back(b.end());
  }
  const size_t mv = b.vectorOffsets(memOff);
  b.start();
  b.add<uint32_t>(4, s.coreIndex);
  b.add<uint64_t>(2, s.estTimeNs);
  b.addOffset(0, mv);
  b.add<uint8_t>(3, 1);   // addresses already filled in: no pre-submit callback needed
  return b.finish(b.end());
}

size_t gpr(Builder& b, const GprSpec& g) {
  b.start();
  if (g.memory) {
    if (g.value) b.add<uint64_t>(1, g.value);
    if (g.index) b.add<uint32_t>(0, g.index);
  } else if (g.value) {
    b.add<uint64_t>(0, g.value);
  }
  const size_t v = b.end();
  b.start();
  b.addOffset(2, v);
  b.add<uint16_t>(0, g.reg);
  b.add<uint8_t>(1, g.memory ? 1 : 2);
  return b.end();
}

size_t funcCall(Builder& b, const FuncCallSpec& fc, std::vector<size_t>* coreBase) {
  b.start();
  if (fc.instrOffset) b.add<uint64_t>(1, fc.instrOffset);
  if (fc.instrMem) b.add<uint32_t>(0, fc.instrMem);
  const size_t ins = b.end();
  std::vector<size_t> gprs;
  for (const auto& g : fc.gprs) {
    const size_t t = gpr(b, g);
    gprs.push_back(t);
    for (uint16_t r : fc.coreBaseRegs)
      if (r == g.reg) {
        b.start();
        b.addOffset(0, t);
        coreBase->push_back(b.end());
        break;
      }
  }
  size_t attr = 0;
  if (fc.attr) {
    b.start();
    attr = b.end();
  }
  const size_t gv = b.vectorOffsets(gprs);
  const size_t v4 = b.vectorU32({});
  const size_t v5 = b.vectorU32({});
  b.start();
  if (fc.attr) b.addOffset(6, attr);
  b.addOffset(5, v5);
  b.addOffset(4, v4);
  b.addOffset(2, ins);
  b.addOffset(0, gv);
  b.add<uint8_t>(1, 1);
  return b.end();
}

std::vector<uint8_t> buildDetail(const DescriptorSpec& s) {
  Builder b;
  std::vector<size_t> coreBase, fcs;
  for (const auto& fc : s.funccalls) fcs.push_back(funcCall(b, fc, &coreBase));
  // the task entry carries its own copy of the function-call list
  const size_t iv = b.vectorOffsets(fcs);
  b.start();
  b.addOffset(0, iv);
  const size_t inner = b.end();
  b.start();
  b.addOffset(1, inner);
  b.add<uint8_t>(0, 1);
  const size_t te = b.end();
  const size_t tev = b.vectorOffsets({te});
  b.start();
  b.add<uint64_t>(2, s.timeNs);
  b.add<uint64_t>(1, s.uid);
  b.add<uint32_t>(0, s.pid);
  const size_t dbg = b.end();
  const size_t nm = b.string(s.name);
  b.start();
  b.add<uint8_t>(0, 1);
  const size_t f8 = b.end();
  b.start();
  b.add<uint64_t>(7, s.objId);
  b.addOffset(8, f8);
  b.addOffset(6, dbg);
  b.addOffset(4, nm);
  b.addOffset(0, tev);
  const size_t task = b.end();
  // the root's own function-call list
  const size_t iv2 = b.vectorOffsets(fcs);
  b.start();
  b.addOffset(0, iv2);
  const size_t inner2 = b.end();
  const size_t tv = b.vectorOffsets({task});
  for (int i = 0; i < 7; ++i) b.vectorU32({});   // seven empty vectors nothing refers to
  const size_t fv = b.vectorU32(std::vector<uint32_t>(s.features.begin(), s.features.end()));
  b.start();
  b.addOffset(0, fv);
  const size_t feat = b.end();
  size_t cb = 0;
  if (!coreBase.empty()) {
    const size_t cv = b.vectorOffsets(coreBase);
    b.start();
    b.addOffset(1, cv);
    cb = b.end();
  }
  b.start();
  if (cb) b.addOffset(5, cb);
  b.addOffset(3, feat);
  b.addOffset(2, tv);
  b.addOffset(1, inner2);
  b.add<uint8_t>(0, 1);
  return b.finish(b.end());
}

std::vector<uint8_t> buildHeader(uint64_t basicReal, uint64_t detailReal, uint64_t* total) {
  const uint64_t hsz = 0x80, bOff = hsz, bSz = basicReal + 8, dOff = bOff + bSz;
  const uint64_t dSz = detailReal + 0x18, crcOff = dOff + detailReal, totOff = crcOff + 8;
  *total = 8 + dOff + dSz;
  Builder b;
  b.start();
  b.add<uint64_t>(1, bSz);
  b.add<uint64_t>(0, bOff);
  b.add<uint32_t>(4, uint32_t(basicReal));
  const size_t bi = b.end();
  b.start();
  b.add<uint64_t>(1, dSz);
  b.add<uint64_t>(0, dOff);
  b.add<uint32_t>(4, uint32_t(detailReal));
  const size_t di = b.end();
  b.start();
  b.add<uint64_t>(3, *total);
  b.add<uint32_t>(5, uint32_t(crcOff));
  b.add<uint32_t>(4, uint32_t(totOff));
  b.addOffset(1, di);
  b.addOffset(0, bi);
  return b.finish(b.end());
}

uint32_t crcTable(int i) {
  static const auto table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t n = 0; n < 256; ++n) {
      uint32_t c = n;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? (c >> 1) ^ 0x82F63B78u : c >> 1;   // Castagnoli
      t[n] = c;
    }
    return t;
  }();
  return table[i];
}

}  // namespace

uint32_t crc32c(const uint8_t* data, size_t n) {
  uint32_t c = 0xffffffffu;
  for (size_t i = 0; i < n; ++i) c = crcTable((c ^ data[i]) & 0xff) ^ (c >> 8);
  return c ^ 0xffffffffu;
}

Descriptor buildDescriptor(const DescriptorSpec& s) {
  std::vector<RevPos> rp;
  const std::vector<uint8_t> basic = buildBasic(s, &rp);
  const std::vector<uint8_t> detail = buildDetail(s);
  uint64_t total = 0;
  const std::vector<uint8_t> hdr = buildHeader(basic.size(), detail.size(), &total);
  if (hdr.size() != 0x80 || basic.size() % 8) throw Error("descriptor layout: unexpected header or basic size");
  const uint64_t bOff = 0x80, bSz = basic.size() + 8, dOff = bOff + bSz, crcOff = dOff + detail.size();
  Descriptor d;
  d.bytes.assign(total, 0);
  uint8_t* o = d.bytes.data();
  const uint64_t hlen = hdr.size();
  std::memcpy(o, &hlen, 8);
  std::memcpy(o + 8, hdr.data(), hdr.size());
  std::memcpy(o + 8 + bOff, basic.data(), basic.size());
  std::memcpy(o + 8 + bOff + bSz - 8, "BASICEND", 8);
  std::memcpy(o + 8 + dOff, detail.data(), detail.size());
  const uint32_t crc = crc32c(hdr.data(), hdr.size());
  std::memcpy(o + 8 + crcOff, &crc, 4);
  std::memcpy(o + 8 + crcOff + 8, &total, 8);
  std::memcpy(o + total - 8, "HBFW_END", 8);
  // reverse positions inside the basic FlatBuffer -> offsets in the whole descriptor
  const auto fwd = [&](size_t p) { return uint32_t(8 + bOff + basic.size() - p); };
  d.pos.resize(rp.size());
  for (size_t i = 0; i < rp.size(); ++i)
    d.pos[i] = {fwd(rp[i].va), fwd(rp[i].dev), fwd(rp[i].host), fwd(rp[i].addrDev), fwd(rp[i].addrHost)};
  return d;
}

void patchMemEntry(uint8_t* desc, const MemFieldPos& p, uint64_t va, uint64_t dev, uint64_t host) {
  std::memcpy(desc + p.va, &va, 8);
  std::memcpy(desc + p.dev, &dev, 8);
  std::memcpy(desc + p.host, &host, 8);
  std::memcpy(desc + p.addrDev, &dev, 8);
  std::memcpy(desc + p.addrHost, &host, 8);
}

}  // namespace detail
}  // namespace rt
}  // namespace bllm
