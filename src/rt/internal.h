// Shared between model.cc and graph.cc: the private halves of the public classes and the
// plan a graph is built from.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "bllm/rt.h"
#include "rt/bpu.h"
#include "rt/descriptor.h"
#include "rt/hbm_file.h"

namespace bllm {
namespace rt {

struct Buffer::Impl {
  detail::DevMem mem;
  ~Impl() { detail::devFree(mem); }
};

struct Scratch::Impl {
  std::mutex run;        // held by the graph that is running on this scratch
  std::mutex mu;         // guards the fields below
  uint64_t want = 0;     // the largest need of any graph attached so far
  detail::DevMem mem;
  uint64_t version = 0;  // bumped whenever `mem` moves
  ~Impl() { detail::devFree(mem); }
  void reserve(uint64_t n) {
    std::lock_guard<std::mutex> l(mu);
    if (n > want) want = n;
  }
  // Call with `run` held: no graph is using the old memory while it is replaced.
  void commit() {
    std::lock_guard<std::mutex> l(mu);
    if (want <= mem.size && mem.va) return;
    detail::devFree(mem);
    mem = detail::devAlloc(want, detail::kMemCacheable, "bllm_rt_scratch");
    ++version;
  }
};

namespace detail {

// hbrt4 leaves 640 KiB of slack on either side of the file copy. Whether the BPU needs it
// was never tested (a fault on a shared board is not worth it), so we keep it.
constexpr uint64_t kImagePad = 0xa0000;
constexpr uint64_t kPage = 4096;
inline uint64_t alignUp(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// A non-constant memory space a graph binds: an input, an output, or a piece of scratch.
struct Slot {
  uint32_t ms = 0;          // memspace index in the file
  uint32_t kind = 0;        // MsKind
  uint64_t size = 0;
  uint64_t align = 0;       // the file's alignment for the space (0: none given)
  uint64_t scratchOff = 0;  // temporaries and intermediates: where in the scratch
};

// A rank-3 f32 tensor operand of a CPU node. slot -1 = a constant inside the model image.
struct TensorRef {
  int32_t slot = -1;
  uint64_t off = 0;         // from the slot's (or the image constants') start
  int64_t dims[3] = {0, 0, 0};
  int64_t strides[3] = {0, 0, 0};
  uint64_t span = 0;        // bytes from the first element to the end of the last
};

// out[b] = a[b] x b[b] for every b < dims[0]
struct MatMulOp {
  TensorRef out, a, b;
};

// Consecutive MatMuls run batch-parallel: job i runs batch i of every op, in order. Built so
// that no op writes what an earlier op of the region reads or writes, and an op reads an
// earlier op's output only as exactly that tensor (batch i needs batch i alone).
struct Range {
  int32_t slot;
  uint64_t off, len;
};
struct Region {
  std::vector<MatMulOp> ops;
  int64_t batch = 0;
  uint64_t work = 0;              // multiply-adds, to decide whether threads pay off
  std::vector<Range> reads, writes;
};

struct Step {
  bool bpu = false;
  uint32_t index = 0;   // BPU: node index in Plan::bpuNodes; CPU: region index
};

struct Plan {
  GraphInfo info;
  uint32_t graph = 0;
  std::vector<Slot> slots;
  std::vector<int32_t> slotOf;     // by memspace index; -1 for constants and on-chip spaces
  std::vector<int32_t> inputSlot, outputSlot;
  std::vector<uint32_t> bpuNodes;  // node indices, in run order
  std::vector<Region> regions;
  std::vector<Step> steps;
  uint64_t scratchBytes = 0;
};

Plan analyze(const HbmFile& f, uint32_t graph);

// The descriptor of BPU node `k` of a plan. Memory entries of the graph's own spaces are left
// at address 0 and listed in `uses` as (slot, entry) for the caller to fill in.
DescriptorSpec nodeDescriptorSpec(const HbmFile& f, const Plan& plan, size_t k, uint64_t fileVa, uint64_t fileDev,
                                  uint64_t fileHost, std::vector<std::pair<int32_t, uint32_t>>* uses);

}  // namespace detail

struct Model::Impl {
  std::string path;
  std::unique_ptr<detail::HbmFile> file;
  detail::DevMem image;
  // where byte 0 of the file sits: CPU address, device IOVA, host IOVA
  uint64_t fileVa = 0, fileDev = 0, fileHost = 0;
  std::shared_ptr<Scratch> scratch;
  std::mutex mu;
  std::map<uint32_t, std::shared_ptr<const detail::Plan>> plans;

  uint32_t graphIndex(const std::string& name) const;
  std::shared_ptr<const detail::Plan> plan(uint32_t graph);
  ~Impl() { detail::devFree(image); }
};

namespace detail {
struct Access {
  static Model::Impl& of(const Model& m) { return *m.impl_; }
  static Buffer::Impl& of(const Buffer& b) { return *b.impl_; }
  static Scratch::Impl& of(const Scratch& s) { return *s.impl_; }
};
}  // namespace detail

}  // namespace rt
}  // namespace bllm
