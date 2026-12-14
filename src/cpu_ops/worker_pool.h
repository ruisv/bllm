// A small fork-join pool for the CPU kernels in plugin.cc.
//
// A prefill chunk calls the matrix kernel hundreds of times, 0.05–1 ms each with a short
// BPU segment in between, so waking a sleeping thread every time would cost as much as it
// saves. A worker therefore spins for a moment after a job before it goes to sleep.
#pragma once

#include <sched.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace bllm {
namespace cpu_ops {

class WorkerPool {
 public:
  using Fn = void (*)(void* arg, uint32_t index);
  static constexpr uint32_t kMaxCount = 0xffff;

  // `threads` includes the caller. The workers are detached and the pool is meant to live
  // until the process exits: create it with `new` and never delete it.
  explicit WorkerPool(int threads) {
    for (int i = 1; i < threads; ++i) std::thread([this] { work(); }).detach();
  }
  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;

  // Run fn(arg, i) for every i in [0, count), on the workers and the calling thread, and
  // return when all of them are done. Returns false without running anything when another
  // thread is already using the pool (two models at once): the caller does the work itself
  // instead of waiting.
  bool run(Fn fn, void* arg, uint32_t count) {
    if (count == 0) return true;
    if (count > kMaxCount) return false;
    std::unique_lock<std::mutex> only(user_, std::try_to_lock);
    if (!only) return false;
    fn_ = fn;
    arg_ = arg;
    left_.store(count, std::memory_order_relaxed);
    {
      // Under the lock a worker checks before it sleeps, so the wake-up cannot be missed.
      std::lock_guard<std::mutex> l(sleep_);
      const uint64_t round = (state_.load(std::memory_order_relaxed) >> 32) + 1;
      state_.store(round << 32 | uint64_t(count) << 16, std::memory_order_release);
    }
    wake_.notify_all();
    drain();
    for (int spins = 0; left_.load(std::memory_order_acquire) != 0; ++spins) {
      if (spins < 2000) pause(); else sched_yield();
    }
    return true;
  }

 private:
  static void pause() {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
  }

  // Claim indices until the round has none left. Round, count and the next index live in one
  // word, so a claim can only succeed against the round it was read from; and run() does not
  // return while a claimed index is unfinished, so fn_ and arg_ are the claimed round's.
  void drain() {
    uint64_t s = state_.load(std::memory_order_acquire);
    while (uint32_t(s & 0xffff) < uint32_t(s >> 16 & 0xffff)) {
      if (!state_.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel,
                                        std::memory_order_acquire))
        continue;
      fn_(arg_, uint32_t(s & 0xffff));
      left_.fetch_sub(1, std::memory_order_release);
      s = state_.load(std::memory_order_acquire);
    }
  }

  void work() {
    uint64_t seen = 0;
    for (;;) {
      const auto round = [this] { return state_.load(std::memory_order_acquire) >> 32; };
      const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(800);
      while (round() == seen && std::chrono::steady_clock::now() < until)
        for (int i = 0; i < 64; ++i) pause();
      if (round() == seen) {
        std::unique_lock<std::mutex> l(sleep_);
        wake_.wait(l, [&] { return round() != seen; });
      }
      seen = round();
      drain();
    }
  }

  std::mutex user_;    // held by the one caller using the pool
  std::mutex sleep_;   // pairs with wake_
  std::condition_variable wake_;
  Fn fn_ = nullptr;
  void* arg_ = nullptr;
  // round << 32 | count << 16 | next index. next stops at count <= 0xffff, so it never
  // carries into count.
  std::atomic<uint64_t> state_{0};
  std::atomic<uint32_t> left_{0};
};

}  // namespace cpu_ops
}  // namespace bllm
