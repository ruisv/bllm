// The MatMul in libbllm_cpu_ops.so against the hobot runtime's own, on the board.
//
//   build/cpu_ops_vs_stock build/lib/libbllm_cpu_ops.so
//
// Calls both kernels the way the runtime does — the same argument stack. On the layouts the
// Qwen3.5 prefill graphs hand it, ours must agree with the runtime's to float rounding (the
// sums are taken in another order). On every other layout it must hand the call to the
// runtime's kernel, so the output must equal the runtime's bit for bit: 0.11.0 looked for that
// kernel where a plugin cannot see it and failed such a call instead.
//
// Prints one line per case and exits non-zero on any failure. tests/test_cpu_ops.py runs it.
#include <dlfcn.h>
#include <hobot/dnn/hb_dnn.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "hbtl/internal/Dispatch/SliverC.h"
#include "hbtl/internal/Dispatch/Ucp.h"
#include "ude/public/Library.h"
#include "ude/public/Types.h"

using ude::Type;

namespace {

int failures = 0;

// A tensor with explicit byte strides over its own buffer. `order` lists the dimensions from
// the innermost in memory to the outermost, so {1, 0} on a matrix is column-major.
struct Tensor {
  Type dt;
  size_t elem;
  std::vector<int64_t> shape, stride;
  std::vector<uint8_t> buf;

  Tensor(Type t, std::vector<int64_t> s, std::vector<int> order = {}, int64_t padRows = 0)
      : dt(t), elem(t == Type::f16 ? 2 : 4), shape(std::move(s)) {
    const int n = int(shape.size());
    if (order.empty())
      for (int d = n - 1; d >= 0; --d) order.push_back(d);
    stride.assign(shape.size(), 0);
    int64_t e = int64_t(elem);
    for (size_t i = 0; i < order.size(); ++i) {
      stride[order[i]] = e;
      e *= shape[order[i]] + (i == 0 ? padRows : 0);
    }
    buf.assign(size_t(e), 0);
  }
  ude::TensorRef ref() {
    ude::TensorRef r{};
    r.init(buf.data(), dt, shape.data(), stride.data(), int64_t(shape.size()), buf.size());
    return r;
  }
  // Visit every element's byte offset, in index order.
  template <class F> void each(F f) const {
    std::vector<int64_t> i(shape.size(), 0);
    for (;;) {
      int64_t off = 0;
      for (size_t d = 0; d < shape.size(); ++d) off += i[d] * stride[d];
      f(off);
      size_t d = shape.size();
      while (d-- > 0) {
        if (++i[d] < shape[d]) break;
        i[d] = 0;
      }
      if (d == size_t(-1)) return;
    }
  }
  void fill(std::mt19937& rng) {
    std::normal_distribution<float> v(0.0f, 1.0f);
    each([&](int64_t off) {
      const float x = v(rng);
      if (dt == Type::f16) {
        const __fp16 h = __fp16(x);
        std::memcpy(&buf[size_t(off)], &h, 2);
      } else {
        std::memcpy(&buf[size_t(off)], &x, 4);
      }
    });
  }
  float at(int64_t off) const {
    if (dt == Type::f16) {
      __fp16 h;
      std::memcpy(&h, &buf[size_t(off)], 2);
      return float(h);
    }
    float x;
    std::memcpy(&x, &buf[size_t(off)], 4);
    return x;
  }
};

const ude::UdeLibrary* ours = nullptr;

const ude::Kernel* find(const ude::UdeLibrary* lib, ude::DispatchKey key) {
  for (const auto& k : *lib->getKernels())
    if (k->name && std::strcmp(k->name, "native::MatMul") == 0 && k->key == key && k->ins == 2)
      return k.get();
  return nullptr;
}

const ude::Kernel* stockKernel() {
  const ude::Kernel* reference = nullptr;
  for (const ude::UdeLibrary* lib : {hbtl::getUcpHandle(), hbtl::getSliverCHandle()}) {
    if (!lib) continue;
    if (const ude::Kernel* k = find(lib, ude::DispatchKey::UCP)) return k;
    if (!reference) reference = find(lib, ude::DispatchKey::REFERENCE);
  }
  return reference;
}

bool run(const ude::Kernel* k, Tensor& out, Tensor& a, Tensor& b, std::string* err) {
  ude::Variable vo(out.ref()), va(a.ref()), vb(b.ref());
  std::vector<ude::Variable*> stack{&vo, &va, &vb};
  const ude::Status st = k->invoke(stack);
  if (ude::failed(st)) {
    *err = st.getMsg();
    return false;
  }
  return true;
}

// `exact`: the layout goes back to the runtime's kernel, so the bytes must be the same.
void matmulCase(const char* name, Type t, std::vector<int64_t> as, std::vector<int64_t> bs,
                std::vector<int64_t> os, bool exact, std::vector<int> aOrder = {},
                int64_t padRows = 0) {
  std::mt19937 rng(7);
  Tensor a(t, as, aOrder), b(t, bs), mine(t, os, {}, padRows), ref(t, os, {}, padRows);
  a.fill(rng);
  b.fill(rng);
  std::string e1, e2;
  static const ude::Kernel* const stock = stockKernel();
  const ude::Kernel* custom = find(ours, ude::DispatchKey::CUSTOM);
  const bool okRef = stock && run(stock, ref, a, b, &e1);
  const bool okMine = run(custom, mine, a, b, &e2);
  if (!okRef) {
    // The runtime cannot do it either: then ours must fail too, not invent a result.
    const bool pass = !okMine;
    std::printf("%s %-58s stock refuses it (%s); ours %s\n", pass ? "ok  " : "FAIL", name,
                stock ? e1.c_str() : "no stock kernel", okMine ? "ran" : "refuses too");
    failures += !pass;
    return;
  }
  if (!okMine) {
    std::printf("FAIL %-58s ours failed: %s\n", name, e2.c_str());
    ++failures;
    return;
  }
  // Relative L2 error over the whole output: an element near zero is a cancelling sum, and
  // its own relative error says nothing about the kernel.
  double num = 0, den = 0;
  bool same = true;
  ref.each([&](int64_t off) {
    const double x = mine.at(off), y = ref.at(off);
    same &= std::memcmp(&mine.buf[size_t(off)], &ref.buf[size_t(off)], ref.elem) == 0;
    num += (x - y) * (x - y);
    den += y * y;
  });
  const double rel = std::sqrt(num / (den + 1e-300));
  const bool pass = exact ? same : rel < 1e-6;
  char msg[64];
  std::snprintf(msg, sizeof msg, "relative L2 difference %.2g", rel);
  std::printf("%s %-58s %s\n", pass ? "ok  " : "FAIL", name, same ? "identical" : msg);
  failures += !pass;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <libbllm_cpu_ops.so>\n", argv[0]);
    return 2;
  }
  std::printf("%s\n", hbDNNGetVersion());
  void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    std::printf("FAIL dlopen: %s\n", dlerror());
    return 1;
  }
  using Main = const ude::UdeLibrary* (*)(uint64_t&, uint64_t&);
  const auto main_ = reinterpret_cast<Main>(dlsym(h, "UDE_LIBRARY_MAIN"));
  uint64_t major = 0, minor = 0;
  ours = main_ ? main_(major, minor) : nullptr;
  if (!ours || !find(ours, ude::DispatchKey::CUSTOM)) {
    std::printf("FAIL the library registered no MatMul (unsupported runtime?)\n");
    return 1;
  }
  if (!stockKernel()) {
    std::printf("FAIL the runtime's own MatMul was not found\n");
    return 1;
  }

  // The Qwen3.5 prefill shapes (0.8B; 4B has 32 batches instead of 16).
  matmulCase("prefill [16,128,16] x [16,16,128]", Type::f32, {16, 128, 16}, {16, 16, 128}, {16, 128, 128}, false);
  matmulCase("prefill [16,16,128] x [16,128,128]", Type::f32, {16, 16, 128}, {16, 128, 128}, {16, 16, 128}, false);
  matmulCase("prefill [32,16,16] x [32,16,128]", Type::f32, {32, 16, 16}, {32, 16, 128}, {32, 16, 128}, false);
  matmulCase("odd sizes [3,7,13] x [3,13,21]", Type::f32, {3, 7, 13}, {3, 13, 21}, {3, 7, 21}, false);
  matmulCase("padded output rows [4,9,5] x [4,5,33]", Type::f32, {4, 9, 5}, {4, 5, 33}, {4, 9, 33}, false, {}, 3);

  // Everything else goes back to the runtime's kernel.
  matmulCase("rank 2 [64,48] x [48,40] (stock)", Type::f32, {64, 48}, {48, 40}, {64, 40}, true);
  matmulCase("rank 4 [2,3,16,8] x [2,3,8,24] (stock)", Type::f32, {2, 3, 16, 8}, {2, 3, 8, 24}, {2, 3, 16, 24}, true);
  matmulCase("broadcast batch [1,16,8] x [4,8,24] (stock)", Type::f32, {1, 16, 8}, {4, 8, 24}, {4, 16, 24}, true);
  matmulCase("column-major A [4,16,8] (stock)", Type::f32, {4, 16, 8}, {4, 8, 24}, {4, 16, 24}, true, {1, 2, 0});
  matmulCase("f16 [4,16,8] x [4,8,24] (stock)", Type::f16, {4, 16, 8}, {4, 8, 24}, {4, 16, 24}, true);

  std::printf("%s\n", failures ? "FAILED" : "all ok");
  return failures ? 1 : 0;
}
