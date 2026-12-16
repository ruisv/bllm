// bllm::rt — runs compiled Nash BPU graphs (`.hbm`) without the vendor graph runtime.
//
// The vendor stack runs a model through libdnn, which uses libhbrt4 to parse the file and
// libbpu to talk to the driver. This module replaces the first two with our own code and
// keeps only libbpu, the user-space driver library, through its public header:
//
//   * the .hbm is parsed here (graphs, tensors, nodes, memory spaces, relocations);
//   * the whole file is copied once into BPU memory and relocated, shared by every graph
//     of that file (a decode and a prefill graph linked into one file share their weights);
//   * every BPU node becomes one libbpu task whose descriptor is built here from the file
//     at load time, configured once and then only resubmitted;
//   * the CPU nodes between BPU segments run in-process on our own kernels.
//
// Because it never creates a libhbrt4 instance, it can live in a process that also uses
// libdnn: both keep working.
//
// Limits (the graph's GraphInfo::unsupported says which applies):
//   * single-core graphs (S100 / S100P); multi-core graphs (S600) are refused;
//   * nash-m code; nash-e and nash-p files are refused for now;
//   * CPU nodes: f32 rank-3 native::MatMul and same-bytes native::View only; anything else
//     is refused at load — there is no fallback to the vendor's kernels;
//   * no image (NV12 / pyramid) inputs and no dynamic strides.
//
// Memory: a model's file is copied into one block of BPU memory, so it loads only if a
// block that large is free. Graph inputs and outputs live in Buffers allocated through
// libbpu (memory from the vendor UCP allocator cannot be used, nor can a Buffer be handed
// to libdnn). Caches are not kept coherent for you: write a
// buffer, then clean() it before running; outputs are invalidated by run() unless asked
// not to. The same Buffer can be bound to an input of one graph and an output of another,
// which is how decode and prefill pass their caches back and forth.
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bllm {
namespace rt {

namespace detail {
struct Access;   // how the implementation reaches the private halves below
}

class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class DType : uint8_t { Unknown, S4x2, S8, U8, Bool, S16, U16, F16, S32, U32, F32, S64, U64, F64 };
size_t dtypeSize(DType t);       // bytes per element (S4x2: one byte holds two)
const char* dtypeName(DType t);  // "f32", "s16", ...

struct TensorInfo {
  std::string name;
  DType dtype = DType::Unknown;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;   ///< bytes from one index to the next, per dimension
  uint64_t byte_size = 0;         ///< bytes from the first element to the end of the last
  uint64_t buffer_size = 0;       ///< bytes a buffer bound to this tensor must hold
  uint64_t offset = 0;            ///< where the tensor starts inside that buffer
  /// Quantisation of the stored values. Empty when the values are stored as they are, which
  /// is the case for every file seen so far; a file whose tensors carry quantisation data
  /// this reader cannot decode is refused instead of described wrongly.
  std::vector<float> scales;
  std::vector<int32_t> zero_points;
  int quant_axis = -1;
};

struct GraphInfo {
  std::string name;
  std::vector<TensorInfo> inputs, outputs;
  size_t bpu_nodes = 0, cpu_nodes = 0, bpu_tasks = 0, cores = 1;
  uint64_t temporary_bytes = 0;      ///< node-private scratch (shared between nodes)
  uint64_t intermediate_bytes = 0;   ///< tensors passed between BPU and CPU nodes
  std::vector<std::string> cpu_ops;  ///< distinct CPU operators, e.g. "native::MatMul"
  std::vector<std::string> unsupported;   ///< why this module cannot run it; empty: it can
  std::string description;           ///< JSON the toolchain embedded, often empty
};

/// BPU memory, mapped for the device. Zero-filled and cache-clean when created.
class Buffer {
 public:
  static std::shared_ptr<Buffer> create(uint64_t size);
  ~Buffer();
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void* data() const;
  uint64_t size() const;
  /// Write CPU caches back to memory (after the CPU wrote, before the BPU reads).
  void clean(uint64_t offset = 0, uint64_t length = UINT64_MAX) const;
  /// Drop CPU cache lines (after the BPU wrote, before the CPU reads).
  void invalidate(uint64_t offset = 0, uint64_t length = UINT64_MAX) const;
  uint64_t deviceAddress() const;   ///< the BPU's view of data(), for diagnostics

  struct Impl;   // opaque

 private:
  Buffer() = default;
  friend struct detail::Access;
  std::unique_ptr<Impl> impl_;
};

/// Memory for the intermediate and temporary data of graphs that never run at the same
/// time. A model's graphs share one by default; pass the same Scratch to graphs of
/// different models to share across them. It grows to the largest graph attached to it;
/// graphs using one Scratch take turns (run() holds its lock).
class Scratch {
 public:
  static std::shared_ptr<Scratch> create();
  ~Scratch();
  uint64_t size() const;   ///< bytes allocated so far (0 before the first run)

  struct Impl;   // opaque

 private:
  Scratch();
  friend struct detail::Access;
  std::unique_ptr<Impl> impl_;
};

/// One .hbm file: parsed, copied into BPU memory and relocated. Loaded once per process:
/// open() on a path already open returns the same Model.
class Model {
 public:
  static std::shared_ptr<Model> open(const std::string& path);
  /// Describe every graph of a file without loading it into BPU memory.
  static std::vector<GraphInfo> describe(const std::string& path);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  const std::string& path() const;
  const std::string& march() const;     ///< "nash-m", ...
  const std::string& toolkit() const;   ///< compiler version that produced the file
  std::vector<std::string> graphNames() const;
  /// Description of a graph, including whether this module can run it. Throws Error for a
  /// name the file does not have.
  GraphInfo info(const std::string& graph) const;
  std::shared_ptr<Scratch> scratch() const;   ///< the scratch this model's graphs share
  uint64_t imageBytes() const;                ///< BPU memory holding the file

  struct Impl;   // opaque

 private:
  Model();
  friend struct detail::Access;
  std::unique_ptr<Impl> impl_;
};

struct GraphOptions {
  std::shared_ptr<Scratch> scratch;   ///< nullptr: the model's own
  int cpu_threads = 0;    ///< threads for CPU nodes, the caller included. 0: BLLM_CPU_OPS_THREADS
                          ///< if set, else by core count (1 below 3, 2 below 12, else 4)
  uint32_t priority = 0;  ///< libbpu task priority, see setPriority()
  int timeout_ms = 60000; ///< per BPU segment
};

struct RunOptions {
  bool invalidate_outputs = true;   ///< drop CPU cache lines of every output after the run
};

struct RunStats {
  double total_ms = 0, bpu_ms = 0, cpu_ms = 0;
  size_t bpu_segments = 0, cpu_regions = 0;
};

/// One graph of a Model, ready to run: its task descriptors are built in the constructor,
/// the libbpu tasks are configured at prepare() or the first run(). Not thread-safe: use
/// one Graph from one thread at a time.
class Graph {
 public:
  /// Throws Error listing the reasons when info().unsupported is not empty.
  Graph(std::shared_ptr<Model> model, const std::string& name, GraphOptions options = {});
  ~Graph();
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  const GraphInfo& info() const;
  size_t numInputs() const;
  size_t numOutputs() const;
  const TensorInfo& input(size_t i) const;
  const TensorInfo& output(size_t i) const;
  int inputIndex(const std::string& name) const;    ///< -1 when absent
  int outputIndex(const std::string& name) const;

  /// The buffer bound to a tensor. Until one is bound the graph allocates its own, on the
  /// first call to these or to run().
  std::shared_ptr<Buffer> inputBuffer(size_t i);
  std::shared_ptr<Buffer> outputBuffer(size_t i);
  /// Address of the tensor's first element (buffer + binding offset + tensor offset).
  void* inputData(size_t i);
  void* outputData(size_t i);

  /// Bind `buffer` (from `offset` on, at least info().buffer_size bytes) to a tensor. Takes
  /// effect at the next run(), which only rewrites the affected task descriptors. Outputs
  /// must not overlap any other binding of this graph; inputs may share memory.
  void bindInput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset = 0);
  void bindOutput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset = 0);

  /// Configure the libbpu tasks now rather than in the first run().
  void prepare();
  /// Run the graph once and return when it is done. Inputs must have been cleaned.
  void run(const RunOptions& options = {});
  const RunStats& lastRun() const;

  /// libbpu task priority, applied from the next run(): 0 is the lowest, larger values
  /// are taken from the queue first. The driver keeps 8 levels and the hardware 3, so
  /// values above 2 do not overtake 2 inside the BPU.
  void setPriority(uint32_t priority);
  uint32_t priority() const;

  struct Impl;   // opaque

 private:
  std::unique_ptr<Impl> impl_;
};

/// A libbpu priority for a hobot UCP priority (0..255, what bllm's set_bpu_priority takes).
uint32_t priorityFromUcp(int ucp_priority);

/// BPU memory this module holds right now (models, buffers, scratch, descriptors).
uint64_t allocatedBytes();

/// Release every libbpu resource this module holds: tasks, memory, the core handle. Runs
/// by itself at process exit (std::atexit), so the driver never has to clean up after us;
/// objects still alive afterwards must not be used. A process killed by a signal skips
/// atexit and leaves the release to the driver; where that can happen, turn the signal
/// into a normal exit (e.g. a SIGTERM handler that sets a flag the main loop checks).
void shutdown();

}  // namespace rt
}  // namespace bllm
