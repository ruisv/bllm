// rt_desc_dump — write the task descriptors bllm::rt builds for a graph, with made-up
// addresses, so they can be compared byte for byte with another implementation of the
// format. Needs no BPU: it only parses the file and builds.
//
//   rt_desc_dump <model.hbm> <graph> <out dir>
//
// Addresses: the file's byte 0 sits at CPU address kFile; memory space i at kSpace + i *
// kSpaceStep; every device IOVA is its CPU address + kDev, every host IOVA + kHost. Fixed
// pid 4242, uid 1000, timestamp 123456789, object id 0x1000 + node index.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "rt/internal.h"

using namespace bllm::rt;
using namespace bllm::rt::detail;

namespace {
constexpr uint64_t kFile = 0x1000000000ull, kSpace = 0x4000000000ull, kSpaceStep = 0x10000000ull;
constexpr uint64_t kDev = 0x700000000ull, kHost = 0x300000000ull;
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: rt_desc_dump <model.hbm> <graph> <out dir>\n");
    return 2;
  }
  try {
    HbmFile f(argv[1]);
    uint32_t gi = UINT32_MAX;
    for (uint32_t i = 0; i < f.graphs.size(); ++i)
      if (f.graphs[i].name == argv[2]) gi = i;
    if (gi == UINT32_MAX) throw Error(std::string("no graph ") + argv[2]);
    const Plan p = analyze(f, gi);
    for (const auto& u : p.info.unsupported) std::printf("note: unsupported here: %s\n", u.c_str());
    size_t patchedSame = 0;
    for (size_t k = 0; k < p.bpuNodes.size(); ++k) {
      std::vector<std::pair<int32_t, uint32_t>> uses;
      DescriptorSpec s = nodeDescriptorSpec(f, p, k, kFile, kFile + kDev, kFile + kHost, &uses);
      s.pid = 4242;
      s.uid = 1000;
      s.timeNs = 123456789;
      const Descriptor blank = buildDescriptor(s);   // what the runtime builds before binding
      for (const auto& u : uses) {
        MemEntry& m = s.mems[u.second];
        m.va = kSpace + p.slots[u.first].ms * kSpaceStep;
        m.dev = m.va + kDev;
        m.host = m.va + kHost;
      }
      const Descriptor d = buildDescriptor(s);
      std::vector<uint8_t> patched = blank.bytes;
      for (const auto& u : uses) {
        const MemEntry& m = s.mems[u.second];
        patchMemEntry(patched.data(), blank.pos[u.second], m.va, m.dev, m.host);
      }
      patchedSame += patched == d.bytes;
      const std::string out = std::string(argv[3]) + "/" + argv[2] + "." + std::to_string(k) + ".bin";
      FILE* o = std::fopen(out.c_str(), "wb");
      if (!o) throw Error("cannot write " + out);
      std::fwrite(d.bytes.data(), 1, d.bytes.size(), o);
      std::fclose(o);
    }
    std::printf("%s: %zu descriptors written; patching a blank one in place gave the same bytes for %zu\n", argv[2],
                p.bpuNodes.size(), patchedSame);
    return patchedSame == p.bpuNodes.size() ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rt_desc_dump: %s\n", e.what());
    return 2;
  }
}
