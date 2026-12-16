// bllm::native_detail — the layer everything else in this library sits on: the .hbm files
// of a model, a BPU buffer, and one compiled graph with its bound inputs and outputs.
//
// Two runtimes can sit underneath, chosen per model (see Runtime):
//   * bpurt, the default: BLLM's own BPU graph runtime. It parses the .hbm itself, runs the
//     CPU nodes between BPU segments on its own kernels and talks only to libbpu, the board's
//     driver library.
//   * libdnn, the vendor runtime (hbDNN / hbUCP), with BLLM's CPU kernels plugged into it
//     (libbllm_cpu_ops.so). Used where bpurt refuses a file, or for the whole process with
//     BLLM_RUNTIME=dnn.
// The model classes above see one interface: tensors described in libdnn's terms
// (hbDNNTensorProperties, which bpurt fills the same way), buffers from whichever runtime runs
// the graph, bind / infer. Both runtimes coexist in a process, so the choice is per model file.
//
// This is the ONE piece of BLLM that is compiled rather than header-only. It earns that: it is
// a thin, stable wrapper over the runtimes with no templates and nothing worth inlining across
// a call boundary (every function that is not a field accessor either talks to the driver or
// copies whole rows), while the model classes above it — NativeEngine, VisionTower,
// BeingHStack — stay in headers so the CLI, the Python module and bllm-serve share one
// implementation with no ABI to keep.
//
// Split out of native_engine.h so that a class needing only a graph (the vision and audio
// towers, pi0.5, Being-H) does not drag in the whole autoregressive engine and the sampler
// behind it.
#pragma once

#include <hobot/dnn/hb_dnn.h>
#include <hobot/hb_ucp.h>
#include <hobot/hb_ucp_sys.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bpurt {
class Buffer;
class Graph;
class Model;
}  // namespace bpurt

namespace bllm {
namespace native_detail {

void check(int32_t e, const char* what);
#define BLLM_NATIVE_CK(expr) ::bllm::native_detail::check((expr), #expr)

// Row alignment for a stride the runtime leaves to us (-1, "dense, compute it yourself").
// The S600 runtime requires 64 bytes, and S100/S100P accept 32; 64 satisfies both, so
// there is no per-SoC branch. Every graph we ship has compiled-in strides, which the
// runtime reports as-is and which this never touches; it only decides a -1.
constexpr int64_t kAlign = 64;
inline int64_t alignUp(int64_t v, int64_t a) { return (v + (a - 1)) & ~(a - 1); }

// Graphs from the OpenExplorer pi0 pipeline carry fp16 at every boundary. The
// board is aarch64, where `__fp16` is a storage-and-arithmetic type the compiler
// converts in one instruction; nothing else here needs a software half, so there
// is no fallback path to keep correct.
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
using half_t = __fp16;
#else
#error "native_graph: fp16 tensor I/O needs __fp16 (aarch64); this header is board-only"
#endif

size_t elemSize(int t);

// Inline on purpose: this one runs per element of a quantized row.
inline int16_t quantS16(float v, float inv_scale) {
  const float q = std::rint(v * inv_scale);
  if (q <= -32768.0f) return -32768;
  if (q >= 32767.0f) return 32767;
  return (int16_t)q;
}

// The same, DIVIDING by the scale — which is what the official LLM 2.0 runtime does, and
// it is not the same number. fp16 embedding values land a hair under .5 often enough:
// Qwen3-4B's 0.0294189453125 / 4.16256762e-06 = 7067.4997 rounds to 7067, but times
// the float reciprocal it is 7067.5000 and rounds to 7068. 54 such elements in a
// 19-token prompt were enough to send greedy decoding down a different reply.
inline int16_t quantS16Div(float v, float scale) {
  const float q = std::rint(v / scale);
  if (q <= -32768.0f) return -32768;
  if (q >= 32767.0f) return 32767;
  return (int16_t)q;
}

// ---- which runtime ---------------------------------------------------------
//
// Decided per PackedHbm, i.e. per set of files a model loads together:
//   * BLLM_RUNTIME=dnn in the environment: libdnn, for every model of the process;
//   * otherwise bpurt, unless it refuses one of the files (bpurt::Model::describe lists why,
//     the board's march and core count included, before anything is loaded); then all of
//     that set run on libdnn, with one line on stderr giving the reason. Graphs that hand
//     buffers to each other — a text model's decode and prefill, which share their caches —
//     are always in one set, because neither runtime can use the other's buffers.
enum class Runtime { Dnn, Bpurt };
const char* runtimeName(Runtime r);   // "dnn" / "bpurt"

// The process default: Dnn when BLLM_RUNTIME=dnn, else Bpurt. Throws on any other value.
Runtime defaultRuntime();

// hbDNNInitializeFromFiles, with BLLM's CPU kernels switched on first (enableCpuOps()). Every
// model BLLM loads on libdnn goes through here.
int32_t loadHbmFiles(hbDNNPackedHandle_t* out, const char** files, int32_t count);
std::string cpuOpsStatus();   // RuntimeInfo::cpu_ops

// One .hbm loaded right now: RuntimeInfo::models.
struct LoadedHbm {
  std::string path;
  Runtime runtime = Runtime::Bpurt;
  std::string reason;   // why libdnn ("" on bpurt, "BLLM_RUNTIME=dnn" when forced)
  int count = 0;        // how many PackedHbm hold it
};
std::vector<LoadedHbm> loadedHbms();

// A BPU buffer: cached memory both the CPU and the BPU address, allocated by the runtime that
// binds it — hbUCPMallocCached for libdnn, a bpurt::Buffer for bpurt; neither can bind the
// other's. Zero-filled and cache-clean when allocated. Caches are not kept coherent for you:
// clean() after the CPU writes, before the BPU reads; inval() after the BPU writes, before
// the CPU reads.
class Mem {
 public:
  Mem() = default;
  ~Mem();
  Mem(const Mem&) = delete;
  Mem& operator=(const Mem&) = delete;
  Mem(Mem&& o) noexcept;
  Mem& operator=(Mem&& o) noexcept;

  void alloc(uint64_t sz, Runtime rt = Runtime::Dnn);
  void clean() const;
  void inval() const;
  // `flag` is HB_SYS_MEM_CACHE_CLEAN or HB_SYS_MEM_CACHE_INVALIDATE, for `len` bytes at `off`.
  void flush(uint64_t off, uint64_t len, int flag) const;
  void* p() const { return m_.virAddr; }
  uint64_t size() const { return m_.memSize; }
  Runtime runtime() const { return buf_ ? Runtime::Bpurt : Runtime::Dnn; }
  explicit operator bool() const { return m_.virAddr != nullptr; }

  // libdnn: a view into this allocation at `off` bytes. hbDNN only needs {phyAddr, virAddr},
  // so a sub-view of a registered allocation binds like any other tensor buffer.
  hbUCPSysMem view(uint64_t off) const {
    return {m_.phyAddr + off, (uint8_t*)m_.virAddr + off, m_.memSize - off};
  }
  // bpurt: the buffer itself (bound with an offset).
  const std::shared_ptr<bpurt::Buffer>& buffer() const { return buf_; }

 private:
  void release();
  hbUCPSysMem m_{};                       // CPU address and size; libdnn: the device's too
  std::shared_ptr<bpurt::Buffer> buf_;    // bpurt only
};

// The .hbm files of one model, loaded on one runtime, for the lifetime of whoever holds it.
//
// Every model class here loads its files in the constructor and then keeps validating —
// graph shapes, tensor types, a KV window that can `bad_alloc`. A throw from any of those
// means the object was never constructed, so its own destructor never runs and a raw handle
// leaks the whole (GB-scale) mapping on every failed load. Declared ahead of the Graph
// members, it is also released *after* their buffers rather than before, which is the
// correct order.
class PackedHbm {
 public:
  PackedHbm();
  explicit PackedHbm(const std::vector<std::string>& files);
  ~PackedHbm();
  PackedHbm(const PackedHbm&) = delete;
  PackedHbm& operator=(const PackedHbm&) = delete;

  void load(const std::vector<std::string>& files);
  explicit operator bool() const { return !files_.empty(); }

  Runtime runtime() const { return rt_; }
  // Why these files run on libdnn ("" on bpurt).
  const std::string& reason() const { return reason_; }
  const std::vector<std::string>& files() const { return files_; }
  std::vector<std::string> graphNames() const;
  bool hasGraph(const std::string& name) const;

  hbDNNPackedHandle_t dnn() const { return h_; }                 // libdnn only
  std::shared_ptr<bpurt::Model> model(const std::string& graph) const;   // bpurt only

 private:
  void release();
  hbDNNPackedHandle_t h_ = nullptr;
  std::vector<std::shared_ptr<bpurt::Model>> models_;   // one per file
  std::vector<std::string> files_;
  Runtime rt_ = Runtime::Bpurt;
  std::string reason_;
};

// How BPU tasks are submitted. Shared by every graph a session owns (text tower,
// vision/audio towers), because they contend for the same accelerator.
//
// `priority` (0..255) is RELATIVE, and it only bites where the running graph offers
// preemption points. Sharing a board with a vision pipeline needs BOTH halves:
//   * the LLM `.hbm` compiled with `--max_time_per_fc` (µs), which caps each function
//     call so the scheduler can switch inside a big graph, and
//   * the LLM submitting BELOW the vision pipeline (the default here is LOWEST).
// Measured on S100P with yolo26s alongside Qwen2.5-1.5B decode — CV p99 latency:
//   unbounded fc, equal priority   41.3 ms      (CV waits out a whole decode step)
//   unbounded fc, CV at 255        13.5 ms
//   1 ms fc,      equal priority   41.0 ms
//   1 ms fc,      CV at 255         2.95 ms     (idle CV is 2.06 ms)
// The bound is nearly free on an idle BPU (24.00 vs 24.36 tok/s); the LLM only pays
// when it actually yields (23.9 -> 17.1 tok/s under a CV saturating the core).
//
// The values are hobot UCP priorities. libdnn hands the driver three levels of them (255,
// 254, everything below), and bpurt maps them the same way (bpurt::priorityFromUcp), so a
// graph on either runtime queues against the other's exactly as two libdnn graphs would.
//
// `core_mask` picks BPU cores (HB_UCP_BPU_CORE_0, …), for libdnn only. S100/S100P expose
// exactly ONE BPU core, so it is a no-op there; it matters on multi-core parts (nash-p /
// J6P), where `Graph::init` sets it from the model's own compiled core count — a multi-core
// hbm is *rejected* under HB_UCP_CORE_ANY rather than falling back. bpurt places a graph on
// the cores it was compiled for by itself.
struct BpuSched {
  int priority = HB_UCP_PRIORITY_LOWEST;   // yield the queue to latency-critical work
  uint64_t core_mask = HB_UCP_CORE_ANY;
  uint32_t device_id = 0;
};

void submitAndWait(hbUCPTaskHandle_t task, const BpuSched& s);
void submitTask(hbUCPTaskHandle_t task, const BpuSched& s);
void waitTask(hbUCPTaskHandle_t task, const BpuSched& s);

// libdnn: a finished task's handle, released one step LATE — during the next task's BPU time
// instead of on the critical path. hbUCPReleaseTask is not cheap: measured on S100P
// per decode step, 1.245 ms for an official LLM 2.0 graph and 0.578 ms for a 1.0 one,
// i.e. ~5% of a 24 ms step spent freeing a handle that is already dead once its wait
// returns. run() = submit this task, release the previous one, wait, keep this one.
// (bpurt configures a graph's tasks once and only resubmits them: nothing to release.)
//
// Whoever owns a raw model handle must drain() before releasing it; the slot's own
// destructor covers owners that hold a PackedHbm declared ahead of their graphs.
class TaskSlot {
 public:
  TaskSlot() = default;
  ~TaskSlot() { drain(); }
  TaskSlot(TaskSlot&& o) noexcept : t_(o.t_) { o.t_ = nullptr; }
  TaskSlot& operator=(TaskSlot&& o) noexcept {
    if (this != &o) { drain(); t_ = o.t_; o.t_ = nullptr; }
    return *this;
  }
  TaskSlot(const TaskSlot&) = delete;
  TaskSlot& operator=(const TaskSlot&) = delete;

  void run(hbUCPTaskHandle_t task, const BpuSched& s);
  void drain();
  bool held() const { return t_ != nullptr; }   // a finished task not yet released

 private:
  hbUCPTaskHandle_t t_ = nullptr;
};

// One compiled graph of a PackedHbm, on that model's runtime.
//
// Each input and output has a buffer: the graph's own, allocated (zeroed) the first time it
// is used — inPtr()/outPtr() or a run — or memory bound with bindIn()/bindOut(), which must
// come from the same runtime (Mem::alloc with runtime()). Binding is how graphs share memory
// without copying: one graph's output buffer bound as another's input, or a window into a
// longer buffer by offset. Binding before the first run means the graph never allocates that
// tensor at all.
//
// Cache discipline: write an input through inPtr(), then inClean(i) (writeRows* do both).
// infer() invalidates the outputs that are the graph's own; outputs bound elsewhere are the
// binder's to invalidate if the CPU reads them (caches passed from one graph to the next
// never are).
class Graph {
 public:
  Graph();
  ~Graph();
  Graph(Graph&&) noexcept;
  Graph& operator=(Graph&&) noexcept;
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  void init(PackedHbm& model, const char* name);

  Runtime runtime() const { return rt_; }
  int inCount() const { return (int)in_.size(); }
  int outCount() const { return (int)out_.size(); }
  // Tensor names as compiled. Older toolchains emit placeholders (`_input_0`, …);
  // the official LLM 2.0 graphs name their I/O (`input_embeddings`, …), and that
  // name is the only thing telling a 2.0 graph from a 1.0 one with the same count.
  const std::string& inName(int i) const { return inNames_[i]; }
  const std::string& outName(int i) const { return outNames_[i]; }
  const hbDNNTensorProperties& inProps(int i) const { return in_[i].properties; }
  const hbDNNTensorProperties& outProps(int i) const { return out_[i].properties; }
  const hbDNNTensorShape& inShape(int i) const { return in_[i].properties.validShape; }
  const hbDNNTensorShape& outShape(int i) const { return out_[i].properties.validShape; }
  int inType(int i) const { return in_[i].properties.tensorType; }
  int outType(int i) const { return out_[i].properties.tensorType; }
  // Bytes to advance index `dim` by one. Dtype- and padding-agnostic, unlike a hand
  // computed stride.
  int64_t outStride(int i, int dim) const { return out_[i].properties.stride[dim]; }
  int64_t inStride(int i, int dim) const { return in_[i].properties.stride[dim]; }
  // Bytes of the whole tensor (stride[0] * dim[0]).
  uint64_t inBytes(int i) const;
  // What a buffer bound to input i must hold: inBytes, or more where the runtime rounds the
  // tensor up (a [1, 1] int32 position takes 4 bytes and a 128-byte buffer). Allocate
  // memory for bindIn() with this.
  uint64_t inAllocBytes(int i) const;
  uint64_t outBytes(int i) const;   // the output's aligned size, what a bound buffer holds

  // The compiler pads rows (to 32 bytes in our S100/S100P graphs), so a dense
  // [rows, cols] buffer is only safe to memcpy when cols*sizeof(float) already
  // lands on that boundary. It usually
  // does (Qwen2.5-Omni's 1176-float patch row is 4704 bytes), which is exactly
  // why writing dense and hoping goes unnoticed until a tower whose row is not —
  // InternViT's 588 floats are 2352 bytes, 16 short of the next multiple of 32,
  // and every row after the first lands askew with no error anywhere.
  // Byte pitch between consecutive dense rows of `cols` elements, for a tensor of
  // any rank. Callers flatten trailing dimensions freely — a [512, 8, 128] cache
  // is naturally written as 512 rows of 1024, and a [1, N, W] mask as N rows of
  // W — so the padded axis is whichever one has exactly `cols` elements below it,
  // not a fixed dimension index.
  static int64_t rowPitch(const hbDNNTensorShape& s, const int64_t* stride, int64_t cols);
  int64_t outRowPitch(int i, int64_t cols) const;

  void writeRowsF32(int i, const float* src, int64_t rows, int64_t cols);
  // `writeRowsF32` is a raw copy and assumes the graph takes float32, which our
  // own graphs do. Graphs built by the OpenExplorer pi0 pipeline are **fp16 in
  // and out**, with int64 position ids, so feeding them needs conversion. These
  // two speak f32 to the caller and whatever the tensor declares to the board.
  void writeRowsF32As(int i, const float* src, int64_t rows, int64_t cols);
  void readRowsF32As(int i, float* dst, int64_t rows, int64_t cols) const;

  static float scaleOf(const hbDNNTensorProperties& p) {
    const auto& s = p.scale;
    return (s.scaleData && s.scaleLen > 0) ? s.scaleData[0] : 1.0f;
  }
  float inScale(int i) const { return scaleOf(in_[i].properties); }
  float outScale(int i) const { return scaleOf(out_[i].properties); }

  // The first element of the tensor, in whatever buffer it is bound to.
  void* inPtr(int i);
  void* outPtr(int i) const;
  void inClean(int i);   // after the CPU wrote input i

  // Bind `m` from `off` on. Takes effect at the next infer().
  void bindIn(int i, const Mem& m, uint64_t off = 0);
  void bindOut(int i, const Mem& m, uint64_t off = 0);

  // Run once and return when done.
  void infer();
  // libdnn: release the task kept from the last run (TaskSlot). Owners holding a raw model
  // handle call it before releasing that.
  void drain();
  // libdnn: when a run fails to submit while the previous run's task is still held, release
  // that task and submit again — and from then on always release it first. While the task
  // lives, the runtime cannot hand its engine to the next run and copies it, intermediate
  // memory and all, and where the copy does not fit the submit fails.
  void setRetryAfterRelease(bool on) { retryAfterRelease_ = on; }

  BpuSched sched;

 private:
  void ensureIn(int i) const;
  void ensureOut(int i) const;
  void inferDnn();
  void inferBpurt();

  Runtime rt_ = Runtime::Dnn;
  std::vector<std::string> inNames_, outNames_;
  // libdnn: properties and the bound memory, as hbDNNInferV2 takes them. bpurt: properties
  // only (filled as libdnn fills them), the binding lives in the bpurt::Graph.
  mutable std::vector<hbDNNTensor> in_, out_;
  mutable std::vector<Mem> inMem_, outMem_;      // libdnn: the graph's own buffers
  std::vector<bool> inBound_, outBound_;         // bound to memory the graph does not own
  hbDNNHandle_t h_ = nullptr;                    // libdnn
  std::unique_ptr<bpurt::Graph> bg_;             // bpurt
  std::vector<size_t> ownOut_;                   // bpurt: outputs to invalidate after a run
  bool retryAfterRelease_ = false, releaseFirst_ = false;
  TaskSlot slot_;                                // last, so it is released before the buffers
};

// Inline on purpose: one pass over a 250k-row logit vector, called per token.
inline int argmaxS16(const int16_t* row, int n) {
  int best = 0; int16_t bv = row[0];
  for (int i = 1; i < n; ++i) if (row[i] > bv) { bv = row[i]; best = i; }
  return best;
}

// Which of the three mrope axes (0=t, 1=h, 2=w) each rope frequency reads, for
// `half` = rot/2 frequencies.
//
// Two families, and they are NOT interchangeable:
//   * CONTIGUOUS (Qwen2.5-Omni, section {16,24,24}) — a run of t, then h, then w.
//   * INTERLEAVED (Qwen3.5, section {11,11,10}) — [THWTHWTHW...TT]. Upstream builds
//     it by starting from all-t and overwriting strided slices: h takes
//     range(1, sec[1]*3, 3) and w takes range(2, sec[2]*3, 3), so anything past
//     those strided runs stays t. Reproduced exactly, not approximated by i%3 —
//     that shortcut happens to agree for {11,11,10} but not in general.
// For text tokens t==h==w, so both collapse to plain 1-D rope; the layout only
// starts to matter once an image supplies differing h/w.
std::vector<uint8_t> mropeAxisMap(int half, const std::vector<int>& section, bool interleaved);

}  // namespace native_detail

// The description JSON a toolchain embedded in an `.hbm` (official LLM 2.0 language
// graphs carry every HF config file plus a `horizon` section there; most other
// `.hbm` carry none, which comes back as ""), exactly what libdnn's hbDNNGetHBMDesc returns.
// Read from the file by bpurt, without loading it into BPU memory. `index` is the file's
// place in a set loaded together, which for one file is 0.
std::string readHbmDesc(const std::string& path, int index = 0);

// An mrope position: (temporal, height, width). Plain-rope tokens set all three
// equal; image tokens vary h/w across the patch grid. Lives beside
// `mropeAxisMap` because the two only make sense together.
struct Pos3 {
  int32_t t = 0, h = 0, w = 0;
  static Pos3 scalar(int32_t p) { return {p, p, p}; }
  int32_t max() const { return std::max(t, std::max(h, w)); }
};

}  // namespace bllm
