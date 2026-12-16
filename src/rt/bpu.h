// The libbpu calls this module makes, and a registry of everything it holds.
//
// libbpu is the vendor's user-space driver library (public header hb_bpu.h). Memory from
// it is mapped for the BPU when allocated; the UCP allocator's memory cannot be used here.
//
// Why a registry: the driver releases a process's BPU mappings when its file descriptors
// close at exit, and in that path it can unmap a buffer twice or use an ION handle that is
// already gone, depending on the order the descriptors close in. Freeing everything
// ourselves first avoids that path. The registry frees whatever is still alive from an
// atexit handler — tasks first, then memory, then the core handles — and objects destroyed
// after that find their resources already released and do nothing.
#pragma once

#include <cstdint>

namespace bllm {
namespace rt {
namespace detail {

struct DevMem {
  uint64_t va = 0;     // CPU address (libbpu's bpu_addr_t)
  uint64_t size = 0;
  uint64_t dev = 0;    // device-side IOVA (what BPU instructions and registers use)
  uint64_t host = 0;   // host-side IOVA (what the BPU's task manager uses)
};

constexpr uint32_t kMemCacheable = 1;      // BPU_CACHEABLE
constexpr uint32_t kMemShared = 0x200;     // BPU_SHARED: one IOVA on every core

// Allocate and, unless `zero` is false, zero-fill and clean. Throws Error on failure.
DevMem devAlloc(uint64_t size, uint32_t flags, const char* label, bool zero = true);
void devFree(DevMem& m);   // no-op on an empty or already released allocation
void devClean(uint64_t va, uint64_t size);
void devInvalidate(uint64_t va, uint64_t size);
uint64_t devIovaOf(uint64_t va);   // libbpu's own lookup, used to cross-check
uint64_t hostIovaOf(uint64_t va);

// The core handle tasks are submitted through (core 0; this module runs single-core graphs).
uint64_t coreHandle();
uint32_t coreCount();

// libbpu tasks. A task is configured once and then submitted any number of times.
uint64_t taskAlloc();
void taskFree(uint64_t task);    // cancels it first if it may still be queued
void taskConfigure(uint64_t task, uint64_t descVa, uint32_t descSize);
void taskSetPriority(uint64_t task, uint32_t prio);
int taskSubmit(uint64_t task);   // 0 or a libbpu error code
int taskWait(uint64_t task, int timeoutMs);
void taskCancel(uint64_t task);

uint64_t liveBytes();      // memory currently allocated through devAlloc
uint64_t liveTasks();

// Test hooks for the error paths: the n-th devAlloc / taskAlloc from now on (1: the next
// one) fails the way an exhausted driver would make it fail, without asking the driver;
// 0 disarms. Running the board out of memory for real is not an option: when the kernel's
// scatter-gather ION allocator fails with nothing left, it has been seen to oops.
void failMemAllocation(uint32_t n);
void failTaskAllocation(uint32_t n);
bool released();           // shutdown() has run
void releaseAll();         // shutdown()

}  // namespace detail
}  // namespace rt
}  // namespace bllm
