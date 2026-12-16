// The task descriptor libbpu's hb_bpu_task_pt_config() takes, built from .hbm metadata.
//
// One descriptor per (BPU node, core). Layout:
//   u64 header size | header FlatBuffer | basic FlatBuffer | "BASICEND" |
//   detail FlatBuffer | u32 crc32c(header) | u32 0 | u64 total size | "HBFW_END"
// The basic part lists every memory range the task touches (instructions, constants and
// the bound buffers) with the CPU address and both device-side addresses; libbpu checks
// it. The detail part, read by the BPU firmware, lists the function calls and what goes
// into each general-purpose register: a memory range plus an offset, or a constant.
//
// The three FlatBuffers are written with the plain back-to-front algorithm and the field
// order the vendor runtime uses, so the bytes match what it would produce for the same
// task. The crc covers only the header, so buffer addresses can be rewritten in place
// later without touching anything else: buildDescriptor() reports where each one sits.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bllm {
namespace rt {
namespace detail {

struct MemEntry {
  uint64_t va = 0, size = 0, dev = 0, host = 0;   // CPU address, length, device / host IOVA
};

struct GprSpec {
  uint16_t reg = 0;
  bool memory = false;   // true: memory entry `index` + `value` (offset); false: constant `value`
  uint32_t index = 0;
  uint64_t value = 0;
};

struct FuncCallSpec {
  std::vector<GprSpec> gprs;
  std::vector<uint16_t> coreBaseRegs;   // registers listed again for multi-core binding
  bool attr = false;                    // the file's task carries field 4
  uint32_t instrMem = 0;                // memory entry holding the instructions
  uint64_t instrOffset = 0;
};

struct DescriptorSpec {
  std::vector<MemEntry> mems;
  std::vector<FuncCallSpec> funccalls;
  std::string name;
  uint64_t estTimeNs = 0;
  uint64_t objId = 0;
  uint32_t pid = 0;
  uint64_t uid = 1000;
  uint64_t timeNs = 0;
  std::array<uint32_t, 6> features{};
  uint32_t coreIndex = 0;
};

// Byte offsets, inside the finished descriptor, of the address fields of one memory entry.
struct MemFieldPos {
  uint32_t va = 0, dev = 0, host = 0, addrDev = 0, addrHost = 0;
};

struct Descriptor {
  std::vector<uint8_t> bytes;
  std::vector<MemFieldPos> pos;   // one per DescriptorSpec::mems entry
};

Descriptor buildDescriptor(const DescriptorSpec& spec);

// Rewrite the addresses of one memory entry in a finished descriptor.
void patchMemEntry(uint8_t* desc, const MemFieldPos& pos, uint64_t va, uint64_t dev, uint64_t host);

uint32_t crc32c(const uint8_t* data, size_t n);

}  // namespace detail
}  // namespace rt
}  // namespace bllm
