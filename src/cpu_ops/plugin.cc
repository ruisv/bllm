// libbllm_cpu_ops.so — a faster CPU kernel for the hobot runtime.
//
// A compiled graph is mostly BPU segments, but the operators the BPU cannot take run on the
// CPU in between. In the Qwen3.5 prefill graph that is 540 small f32 matrix products per
// 32-token chunk, and the runtime's own kernel does them on one core, about as long as all
// the BPU segments together. The runtime loads extra kernels from the libraries named in
// HB_NN_CUSTOM_LIB_PATH and prefers them over its own, so this library is that: it replaces
// native::MatMul for the layout it handles and passes everything else to the stock kernel.
//
// bllm::enableCpuOps() (include/bllm/runtime.h) switches it on; nothing links against it.
//
//   BLLM_CPU_OPS_THREADS=n   cores used per product, the calling thread included
//                            (default: 2, or 4 on a board with 12 cores or more)
#include <hobot/dnn/hb_dnn.h>
#include <sched.h>

#include <cstdlib>
#include <cstring>
#include <vector>

#include "cpu_ops/matmul.h"
#include "cpu_ops/runtime_version.h"
#include "cpu_ops/worker_pool.h"
#include "hbtl/internal/Dispatch/SliverC.h"
#include "hbtl/internal/Dispatch/Ucp.h"
#include "ude/public/Library.h"
#include "ude/public/Status.h"
#include "ude/public/Types.h"

namespace {

int threadCount() {
  static const int n = [] {
    if (const char* e = std::getenv("BLLM_CPU_OPS_THREADS")) {
      const int v = std::atoi(e);
      if (v >= 1) return v < 16 ? v : 16;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    const int cores = sched_getaffinity(0, sizeof set, &set) == 0 ? CPU_COUNT(&set) : 1;
    return cores < 3 ? 1 : cores < 12 ? 2 : 4;
  }();
  return n;
}

struct Product {
  char *out, *a, *b;
  int64_t outBatch, aBatch, bBatch;   // bytes from one batch to the next
  size_t outRow, aRow, bRow;          // bytes from one row to the next
  size_t m, k, n;
};

void runBatch(void* arg, uint32_t i) {
  const Product& p = *static_cast<const Product*>(arg);
  bllm::cpu_ops::matmul(reinterpret_cast<const float*>(p.a + i * p.aBatch), p.aRow,
                        reinterpret_cast<const float*>(p.b + i * p.bBatch), p.bRow,
                        reinterpret_cast<float*>(p.out + i * p.outBatch), p.outRow, p.m, p.k, p.n);
}

// [batch, rows, cols] of f32 with contiguous columns.
bool handled(const ude::TensorRef& t) {
  return t.rank == 3 && t.dtype == ude::Type::f32 && t.stride[2] == int64_t(sizeof(float)) &&
         t.stride[1] > 0;
}

// The runtime's own MatMul: its UCP kernel, else its reference one — the order the runtime
// picks them in without us. Looked up in the kernel libraries themselves: the runtime keeps
// its dispatcher out of a plugin's reach (the process-wide one is empty).
const ude::Kernel* findStockMatMul() {
  const ude::Kernel* reference = nullptr;
  for (const ude::UdeLibrary* lib : {hbtl::getUcpHandle(), hbtl::getSliverCHandle()}) {
    if (lib == nullptr) continue;
    for (const auto& k : *lib->getKernels()) {
      if (!k->name || std::strcmp(k->name, "native::MatMul") != 0 || k->outs != 1 || k->ins != 2 ||
          k->outTypes[0] != ude::Type::tensor || k->inTypes[0] != ude::Type::tensor ||
          k->inTypes[1] != ude::Type::tensor)
        continue;
      if (k->key == ude::DispatchKey::UCP) return k.get();
      if (k->key == ude::DispatchKey::REFERENCE) reference = k.get();
    }
  }
  return reference;
}

ude::Status stockMatMul(ude::TensorRef& out, const ude::TensorRef& a, const ude::TensorRef& b) {
  static const ude::Kernel* const stock = findStockMatMul();
  if (!stock) return ude::Status::failure(true, "bllm_cpu_ops: the runtime has no MatMul kernel");
  ude::Variable vo(out), va(a), vb(b);
  std::vector<ude::Variable*> stack{&vo, &va, &vb};
  return stock->invoke(stack);
}

ude::Status matMul(ude::TensorRef& out, const ude::TensorRef& a, const ude::TensorRef& b) {
  if (!handled(out) || !handled(a) || !handled(b) || a.shape[0] != out.shape[0] ||
      b.shape[0] != out.shape[0] || a.shape[1] != out.shape[1] || b.shape[2] != out.shape[2] ||
      a.shape[2] != b.shape[1])
    return stockMatMul(out, a, b);

  Product p{static_cast<char*>(out.data), static_cast<char*>(a.data), static_cast<char*>(b.data),
            out.stride[0], a.stride[0], b.stride[0],
            size_t(out.stride[1]), size_t(a.stride[1]), size_t(b.stride[1]),
            size_t(a.shape[1]), size_t(a.shape[2]), size_t(b.shape[2])};
  const uint32_t batches = uint32_t(out.shape[0]);
  // Below this many multiplications the hand-off costs more than a second core brings.
  const bool worthIt = batches > 1 && batches * p.m * p.k * p.n > 400000;
  if (worthIt && threadCount() > 1) {
    static auto* pool = new bllm::cpu_ops::WorkerPool(threadCount());
    if (pool->run(runBatch, &p, batches)) return ude::Status::success();
  }
  for (uint32_t i = 0; i < batches; ++i) runBatch(&p, i);
  return ude::Status::success();
}

}  // namespace

UDE_LIBRARY(bllm_cpu_ops, CUSTOM) {
  // The kernel interface is the runtime's own and has changed between releases: on one
  // it was not built for, this library registers nothing and the stock kernels stay. The
  // check is here and not only in enableCpuOps() because the variable is inherited by child
  // processes, which may run on another copy of the runtime.
  if (!bllm::cpu_ops::runtimeSupported(hbDNNGetVersion())) return;
  m.def<1>("native::MatMul", matMul);
}
