// Reader for the Nash BPU model container (`.hbm`), our own code.
//
// An .hbm is an ELF file whose sections hold
//   * a FlatBuffers table describing graphs, nodes, variables, types and memory spaces
//     (no schema ships with the toolchain, so the field numbers below are the ones we
//     worked out from many files),
//   * a string pool and a binary pool that table refers into,
//   * an embedded "ACU" ELF with the BPU instructions (.text) and the constants (.rodata),
//   * for most targets an embedded "VPU" ELF with vector-unit code and command tables.
// Both outer variants seen so far are read: ET_REL (hbdk linker output) and ET_EXEC (the
// toolchain's release builds).
//
// Everything here is parsed once and copied into plain structures; the file itself is
// unmapped when the constructor returns. Nothing in this file talks to the device.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bllm {
namespace rt {
namespace detail {

// Memory space kinds as stored in the file.
enum MsKind : uint32_t {
  kMsInput = 2,
  kMsInputPyramidY = 3,
  kMsInputPyramidUV = 4,
  kMsOutput = 5,
  kMsConstant = 6,
  kMsTemporary = 7,
  kMsIntermediate = 8,
};
enum MsLocation : uint8_t { kLocDdr = 1, kLocL1m = 2, kLocL2m = 3 };
enum Device : uint8_t { kDevBpu = 1, kDevCpu = 2, kDevDsp = 3 };
enum VarUsage : uint32_t { kUseInput = 1, kUseOutput = 2, kUseConstant = 3, kUseTemporary = 4, kUseCache = 6 };
enum RegKind : uint8_t { kRegTensorStride = 1, kRegMemspace = 3, kRegConstant = 4, kRegCoreBase = 6 };

// Type tags: 1..15 are scalars, 16 a tensor, 20 a fixed-size array (CPU-op attributes).
enum TypeTag : uint8_t {
  kTagS4x2 = 1, kTagS8 = 2, kTagS16 = 3, kTagS32 = 4, kTagS64 = 5, kTagU8 = 6, kTagBool = 7,
  kTagU16 = 8, kTagU32 = 9, kTagU64 = 10, kTagF16 = 11, kTagF32 = 12, kTagF64 = 13,
  kTagVpuBf16 = 14, kTagVpuF32 = 15, kTagTensor = 16, kTagArray = 20,
};
size_t scalarSize(uint8_t tag);   // 0 when not a known scalar

// A dimension or stride the file marks as "given at run time" (e.g. an NV12 row pitch).
constexpr int64_t kDynamic = INT64_MIN;

struct Memspace {
  std::string name;
  uint32_t kind = 0;
  uint64_t alignment = 0;
  uint64_t size = 0;          // for the constant space: the size of the ACU .rodata
  uint8_t location = kLocDdr;
  bool unknown = false;       // carries fields this reader does not know
};

struct Type {
  uint8_t tag = 0;
  std::vector<int64_t> dims, strides;   // tensor
  uint32_t elem = 0;                    // tensor / array: index of the element type
  uint64_t memSize = 0;                 // tensor: bytes spanned (computed for old files)
  uint32_t count = 0;                   // array: element count
  bool unknown = false;
};

struct Variable {
  std::string name;
  uint32_t memspace = 0;
  uint64_t offset = 0;        // inside its memspace (constants: inside .rodata)
  uint32_t type = 0;
  uint32_t semantic = 1;      // 1 normal, 4 image Y, 5 image UV
  bool unknown = false;
};

struct RegDemand {
  uint32_t reg = 0;
  uint8_t kind = 0;
  uint32_t memspace = 0;      // kRegMemspace
  uint64_t offset = 0;        // kRegMemspace: copied into the descriptor as is
  uint64_t value = 0;         // kRegConstant
  uint32_t core = 0;          // kRegCoreBase
  uint32_t var = 0;           // kRegTensorStride
  int32_t strideIndex = 0;    // kRegTensorStride
};

struct BpuTask {
  uint32_t core = 0;
  std::string symbol;         // the function in the ACU .text holding this task's instructions
  bool attrPresent = false;   // the file stores field 4; the descriptor then gets one extra table
  std::vector<RegDemand> regs;
  uint64_t instrFileOffset = 0, instrSize = 0;
};

struct NodeVar {
  uint32_t var = 0;
  uint32_t usage = 0;
};

struct Node {
  std::string name;
  uint8_t device = 0;
  std::vector<uint32_t> memspaces;   // the non-constant spaces the node binds
  std::vector<NodeVar> vars;
  uint64_t latencyNs = 0;
  std::vector<BpuTask> tasks;        // BPU
  std::string op;                    // CPU: operator signature
  std::vector<uint32_t> params;      // CPU: outputs, then inputs, then attributes
  bool unknown = false;
};

struct GraphMeta {
  std::string name;
  std::string description;           // toolchain-embedded JSON, often empty
  std::vector<uint32_t> nodes, inputs, outputs, memspaces;
  bool unknown = false;
};

// One load-time patch: the u32 at file offset `writeAt` becomes
// (load address + target + addend) >> shift, where the load address is the device address
// of the file's first byte.
struct Reloc {
  uint64_t writeAt = 0;
  uint64_t target = 0;
  int64_t addend = 0;
  uint8_t shift = 0;
};

class HbmFile {
 public:
  explicit HbmFile(const std::string& path);

  std::string path;
  uint64_t fileSize = 0;
  uint32_t marchCode = 0;
  std::string marchName;             // "nash-e", "nash-m", "nash-p" or "unknown(...)"
  std::string toolkit;               // version string of the first Version entry

  std::vector<GraphMeta> graphs;
  std::vector<Memspace> memspaces;
  std::vector<Type> types;
  std::vector<Variable> variables;
  std::vector<Node> nodes;

  // The ACU constants and instructions, as file offsets.
  uint64_t rodataFileOffset = 0, rodataSize = 0;
  std::vector<Reloc> relocs;
  std::vector<std::string> unknownFields;   // "Table.fN" for every field this reader skipped

  const Type& tensorType(uint32_t var) const;   // throws if the variable is not a tensor
  uint8_t elemTag(const Type& t) const;
};

}  // namespace detail
}  // namespace rt
}  // namespace bllm
