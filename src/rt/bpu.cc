// libbpu wrappers and the resource registry — see bpu.h.
#include "rt/bpu.h"

#include <hb_bpu.h>
#include <hb_bpu_mem.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "bllm/rt.h"

namespace bllm {
namespace rt {
namespace detail {

namespace {

struct Registry {
  std::mutex mu;
  std::unordered_map<uint64_t, uint64_t> mem;   // va -> size
  std::unordered_set<uint64_t> tasks;
  uint64_t bytes = 0;
  bool coreOpen = false;
  hb_bpu_core_t core{};
  bool atexitSet = false;
  bool released = false;
  uint32_t failMemIn = 0, failTaskIn = 0;   // test hooks, see bpu.h
};

Registry& reg() {
  static Registry* r = new Registry;   // never destroyed: the atexit handler still needs it
  return *r;
}

void atExit() { releaseAll(); }

// Call with the lock held.
void ensureAtexit(Registry& r) {
  if (!r.atexitSet) {
    std::atexit(atExit);
    r.atexitSet = true;
  }
}

void ensureLive(Registry& r) {
  if (r.released) throw Error("bllm::rt: used after shutdown()");
}

}  // namespace

DevMem devAlloc(uint64_t size, uint32_t flags, const char* label, bool zero) {
  Registry& r = reg();
  // Rounded to 4 KiB as libbpu maps whole pages; at least one page so nothing is empty.
  uint64_t n = ((size ? size : 1) + 0xfff) & ~uint64_t(0xfff);
  // libbpu refuses a block that is an exact multiple of 4 GiB ("invalid map size 0", seen
  // on the board with libbpu 2.2.15: its check looks at the low 32 bits only). One page
  // more keeps those bits non-zero; 4095 and 4400 MiB were both accepted.
  if ((n & 0xffffffffull) == 0) n += 0x1000;
  bool fail = false;
  {
    std::lock_guard<std::mutex> l(r.mu);
    ensureLive(r);
    ensureAtexit(r);
    fail = r.failMemIn && --r.failMemIn == 0;
  }
  const bpu_addr_t va = fail ? 0 : hb_bpu_mem_alloc_with_label(n, flags, label);
  if (!va) throw Error("BPU memory allocation of " + std::to_string(n) + " bytes failed");
  DevMem m;
  m.va = va;
  m.size = n;
  m.dev = hb_bpu_mem_device_iova(va, 0);
  m.host = hb_bpu_mem_host_iova(va, 0);
  // Freed ION comes back with its previous tenant's bytes. Zero it so that nothing this
  // module computes can depend on what ran before.
  if (zero) {
    std::memset(reinterpret_cast<void*>(va), 0, n);
    hb_bpu_mem_cache_flush(va, n, BPU_MEM_CLEAN);
  }
  std::lock_guard<std::mutex> l(r.mu);
  r.mem.emplace(va, n);
  r.bytes += n;
  return m;
}

void devFree(DevMem& m) {
  if (!m.va) return;
  Registry& r = reg();
  {
    std::lock_guard<std::mutex> l(r.mu);
    auto it = r.mem.find(m.va);
    if (it == r.mem.end()) {   // already released by shutdown()
      m = DevMem{};
      return;
    }
    r.bytes -= it->second;
    r.mem.erase(it);
  }
  hb_bpu_mem_free(m.va);
  m = DevMem{};
}

void devClean(uint64_t va, uint64_t size) {
  if (size) hb_bpu_mem_cache_flush(va, size, BPU_MEM_CLEAN);
}
void devInvalidate(uint64_t va, uint64_t size) {
  if (size) hb_bpu_mem_cache_flush(va, size, BPU_MEM_INVALIDATE);
}
uint64_t devIovaOf(uint64_t va) { return hb_bpu_mem_device_iova(va, 0); }
uint64_t hostIovaOf(uint64_t va) { return hb_bpu_mem_host_iova(va, 0); }

uint64_t coreHandle() {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  ensureLive(r);
  if (!r.coreOpen) {
    ensureAtexit(r);
    const int rc = hb_bpu_core_open(&r.core, 1u, CHOOSE_BY_CAP);
    if (rc != BPU_OK) throw Error("hb_bpu_core_open failed: " + std::to_string(rc));
    r.coreOpen = true;
  }
  return r.core.opaque;
}

uint32_t coreCount() { return hb_bpu_core_num(); }

uint64_t taskAlloc() {
  Registry& r = reg();
  bool fail = false;
  {
    std::lock_guard<std::mutex> l(r.mu);
    ensureLive(r);
    ensureAtexit(r);
    fail = r.failTaskIn && --r.failTaskIn == 0;
  }
  hb_bpu_task_t t{};
  const int rc = fail ? BPU_NOMEM : hb_bpu_task_alloc(&t, TASK_TYPE_TRIG_TASK);
  // The task ids behind this are shared by every process on the board (about a thousand).
  if (rc != BPU_OK) throw Error("hb_bpu_task_alloc failed (" + std::to_string(rc) + "): the board may be out of BPU task ids");
  std::lock_guard<std::mutex> l(r.mu);
  r.tasks.insert(t.opaque);
  return t.opaque;
}

void taskFree(uint64_t task) {
  if (!task) return;
  Registry& r = reg();
  {
    std::lock_guard<std::mutex> l(r.mu);
    if (!r.tasks.erase(task)) return;
  }
  const hb_bpu_task_t t{task};
  if (hb_bpu_task_status(t) == TASK_PROCESS) hb_bpu_task_cancel(t);
  hb_bpu_task_free(t);
}

void taskConfigure(uint64_t task, uint64_t descVa, uint32_t descSize) {
  const int rc = hb_bpu_task_pt_config(hb_bpu_task_t{task}, reinterpret_cast<void*>(descVa), descSize);
  if (rc != BPU_OK) throw Error("hb_bpu_task_pt_config rejected a task descriptor: " + std::to_string(rc));
}

void taskSetPriority(uint64_t task, uint32_t prio) {
  const int rc = hb_bpu_task_set_prio(hb_bpu_task_t{task}, prio);
  if (rc != BPU_OK) throw Error("hb_bpu_task_set_prio failed: " + std::to_string(rc));
}

int taskSubmit(uint64_t task) { return hb_bpu_core_process(hb_bpu_core_t{coreHandle()}, hb_bpu_task_t{task}); }
int taskWait(uint64_t task, int timeoutMs) { return hb_bpu_task_wait(hb_bpu_task_t{task}, timeoutMs); }
void taskCancel(uint64_t task) { hb_bpu_task_cancel(hb_bpu_task_t{task}); }

uint64_t liveBytes() {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  return r.bytes;
}
uint64_t liveTasks() {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  return r.tasks.size();
}
void failMemAllocation(uint32_t n) {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  r.failMemIn = n;
}
void failTaskAllocation(uint32_t n) {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  r.failTaskIn = n;
}

bool released() {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  return r.released;
}

void releaseAll() {
  Registry& r = reg();
  std::unordered_set<uint64_t> tasks;
  std::unordered_map<uint64_t, uint64_t> mem;
  bool closeCore = false;
  hb_bpu_core_t core{};
  {
    std::lock_guard<std::mutex> l(r.mu);
    if (r.released) return;
    r.released = true;
    tasks.swap(r.tasks);
    mem.swap(r.mem);
    r.bytes = 0;
    closeCore = r.coreOpen;
    core = r.core;
    r.coreOpen = false;
  }
  for (uint64_t t : tasks) {
    const hb_bpu_task_t h{t};
    if (hb_bpu_task_status(h) == TASK_PROCESS) hb_bpu_task_cancel(h);
    hb_bpu_task_free(h);
  }
  for (const auto& m : mem) hb_bpu_mem_free(m.first);
  if (closeCore) hb_bpu_core_close(core);
}

}  // namespace detail

void shutdown() { detail::releaseAll(); }
uint64_t allocatedBytes() { return detail::liveBytes(); }

}  // namespace rt
}  // namespace bllm
