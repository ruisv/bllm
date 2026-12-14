// The arithmetic and the threading under libbllm_cpu_ops.so, without the hobot SDK (any
// aarch64 host):
//
//   c++ -O2 -std=c++17 -pthread -I src tests/test_cpu_ops.cc -o /tmp/t && /tmp/t
//   c++ -O1 -g -fsanitize=thread -std=c++17 -pthread -I src tests/test_cpu_ops.cc -o /tmp/t && /tmp/t
//
// The pool is the part that can go wrong quietly: a worker that wakes up late must not
// claim an index of a round that is over, or of the next one with the old arguments. The
// result would be a matrix that is wrong once in a million chunks. So the rounds here
// change their size and their buffers every time and count every index.
#include "cpu_ops/matmul.h"
#include "cpu_ops/runtime_version.h"
#include "cpu_ops/worker_pool.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int failures = 0;
#define CHECK(cond, ...)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);          \
      std::printf(__VA_ARGS__);                                 \
      std::printf("\n");                                        \
      ++failures;                                               \
    }                                                           \
  } while (0)

static void testMatmul() {
  std::mt19937 rng(1);
  std::normal_distribution<float> val(0.0f, 1.0f);
  double worst = 0;
  const size_t dims[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 20, 31, 33, 128};
  for (size_t m : dims) for (size_t k : dims) for (size_t n : dims) {
    if (m * k * n > 128 * 128 * 33) continue;
    // Rows padded by a different number of elements each, filled with a value that must
    // neither be read into the product nor be overwritten.
    const size_t pa = k + 3, pb = n + 5, pc = n + 2;
    std::vector<float> a(m * pa, 1e30f), b(k * pb, 1e30f), c(m * pc, 7.0f);
    for (size_t i = 0; i < m; ++i) for (size_t p = 0; p < k; ++p) a[i * pa + p] = val(rng);
    for (size_t p = 0; p < k; ++p) for (size_t j = 0; j < n; ++j) b[p * pb + j] = val(rng);
    bllm::cpu_ops::matmul(a.data(), pa * 4, b.data(), pb * 4, c.data(), pc * 4, m, k, n);
    for (size_t i = 0; i < m; ++i) {
      for (size_t j = 0; j < n; ++j) {
        double want = 0, scale = 0;
        for (size_t p = 0; p < k; ++p) {
          const double t = double(a[i * pa + p]) * b[p * pb + j];
          want += t; scale += std::fabs(t);
        }
        const double err = std::fabs(c[i * pc + j] - want);
        if (scale > 0) worst = std::max(worst, err / scale);
        CHECK(err <= 1e-6 * scale, "[%zu,%zu,%zu] at %zu,%zu: %g, want %g", m, k, n, i, j,
              double(c[i * pc + j]), want);
      }
      for (size_t j = n; j < pc; ++j)
        CHECK(c[i * pc + j] == 7.0f, "[%zu,%zu,%zu] wrote past row %zu", m, k, n, i);
    }
  }
  std::printf("matmul: worst error %.2g of the sum of magnitudes\n", worst);
}

struct Round {
  std::vector<std::atomic<int>> hits;
  uint32_t tag;
  std::atomic<uint32_t> wrongTag{0};
  Round(uint32_t count, uint32_t tag) : hits(count), tag(tag) {}
};

static void testPool(int threads, int rounds) {
  auto* pool = new bllm::cpu_ops::WorkerPool(threads);   // lives until exit, as in the plugin
  std::mt19937 rng(2);
  for (int r = 0; r < rounds; ++r) {
    const uint32_t count = 1 + rng() % (r % 50 == 0 ? 2000 : 40);
    Round round(count, uint32_t(r));
    const bool ran = pool->run([](void* arg, uint32_t i) {
      auto& x = *static_cast<Round*>(arg);
      if (i < x.hits.size()) x.hits[i].fetch_add(1, std::memory_order_relaxed);
      else x.wrongTag.fetch_add(1);
    }, &round, count);
    CHECK(ran, "round %d refused", r);
    CHECK(round.wrongTag == 0, "round %d: an index out of range", r);
    for (uint32_t i = 0; i < count; ++i)
      CHECK(round.hits[i] == 1, "round %d: index %u ran %d times", r, i, round.hits[i].load());
    // sometimes long enough for the workers to go to sleep
    if (r % 1000 == 999) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (failures > 20) return;
  }
  CHECK(pool->run([](void*, uint32_t) {}, nullptr, 0), "an empty round");
  CHECK(!pool->run([](void*, uint32_t) {}, nullptr, 0x10000), "a count that does not fit");
}

static void testBusyPool() {
  // Two callers at once: the second is told no at once rather than made to wait, and the
  // first is not disturbed.
  auto* pool = new bllm::cpu_ops::WorkerPool(3);
  std::atomic<int> ran{0}, refused{0};
  const auto caller = [&] {
    for (int r = 0; r < 20000; ++r) {
      std::atomic<int> n{0};
      if (pool->run([](void* a, uint32_t) { static_cast<std::atomic<int>*>(a)->fetch_add(1); }, &n, 16)) {
        CHECK(n == 16, "%d of 16 ran", n.load());
        ++ran;
      } else {
        CHECK(n == 0, "refused, but %d ran", n.load());
        ++refused;
      }
    }
  };
  std::thread a(caller), b(caller);
  a.join(); b.join();
  CHECK(ran + refused == 40000, "%d + %d", ran.load(), refused.load());
  std::printf("busy pool: %d ran, %d refused\n", ran.load(), refused.load());
}

int main() {
  testMatmul();
  for (int t : {1, 2, 3, 6}) testPool(t, 200000);
  testBusyPool();
  using bllm::cpu_ops::runtimeSupported;
  CHECK(runtimeSupported("3.13.6_(4.7.5 HBRT)"), "the runtime on the board images");
  CHECK(!runtimeSupported("3.7.3_(4.2.11 HBRT)"), "fails every graph there");
  CHECK(!runtimeSupported("3.16.0_(4.12.3 HBRT)"), "4.12");
  CHECK(!runtimeSupported(nullptr) && !runtimeSupported(""), "no version");
  std::printf("%s\n", failures ? "FAILED" : "ok");
  return failures != 0;
}
