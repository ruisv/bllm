#include "bllm/bpu_status.h"

#include <dirent.h>
#include <pwd.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

namespace bllm {

namespace {

bool readFile(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

// The first line of a sysfs / procfs text file, without the newline ("" if unreadable).
std::string readLine(const std::string& path) {
  std::string s;
  if (!readFile(path, s)) return "";
  const size_t nl = s.find_first_of("\n\0", 0, 2);
  if (nl != std::string::npos) s.resize(nl);
  return s;
}

bool readInt(const std::string& path, long long& v) {
  const std::string s = readLine(path);
  if (s.empty()) return false;
  char* end = nullptr;
  errno = 0;
  v = std::strtoll(s.c_str(), &end, 10);
  return errno == 0 && end != s.c_str();
}

bool readU64(const std::string& path, uint64_t& v) {
  long long x = 0;
  if (!readInt(path, x) || x < 0) return false;
  v = (uint64_t)x;
  return true;
}

bool isNumber(const char* s) {
  if (!*s) return false;
  for (; *s; ++s)
    if (*s < '0' || *s > '9') return false;
  return true;
}

std::vector<std::string> listDir(const std::string& path, int* err = nullptr) {
  std::vector<std::string> out;
  DIR* d = opendir(path.c_str());
  if (!d) {
    if (err) *err = errno;
    return out;
  }
  while (dirent* e = readdir(d))
    if (std::strcmp(e->d_name, ".") != 0 && std::strcmp(e->d_name, "..") != 0)
      out.emplace_back(e->d_name);
  closedir(d);
  if (err) *err = 0;
  return out;
}

uint32_t be32(const unsigned char* p) {
  return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | (uint32_t)p[3];
}

uint32_t cells(const std::string& path, uint32_t fallback) {
  std::string s;
  if (!readFile(path, s) || s.size() < 4) return fallback;
  return be32(reinterpret_cast<const unsigned char*>(s.data()));
}

std::vector<IonRegion> ionRegions(const std::string& device_tree) {
  const std::string root = device_tree + "/reserved-memory";
  const uint32_t ac = cells(root + "/#address-cells", 2), sc = cells(root + "/#size-cells", 2);
  std::vector<IonRegion> out;
  std::vector<std::string> nodes = listDir(root);
  std::sort(nodes.begin(), nodes.end());
  for (const std::string& node : nodes) {
    const std::string name = node.substr(0, node.find('@'));
    if (name.compare(0, 3, "ion") != 0) continue;
    std::string reg;
    if (!readFile(root + "/" + node + "/reg", reg) || reg.size() < 4u * (ac + sc)) continue;
    const auto* p = reinterpret_cast<const unsigned char*>(reg.data()) + 4u * ac;
    uint64_t size = 0;
    for (uint32_t i = 0; i < sc; ++i) size = size << 32 | be32(p + 4u * i);
    out.push_back({name, size});
  }
  return out;
}

// What one process holds: dma-bufs it has open (inode -> size, ION only) and dma-bufs it has
// mapped (inodes; their size comes from whoever has them open).
struct ProcBufs {
  std::map<uint64_t, uint64_t> open;
  std::set<uint64_t> mapped;
  bool uses_bpu = false;
};

// Parse /proc/<pid>/fdinfo/<fd> of a dma-buf: inode, size and exporter.
bool dmabufInfo(const std::string& path, uint64_t& ino, uint64_t& size, std::string& exporter) {
  std::string s;
  if (!readFile(path, s)) return false;
  bool have_ino = false, have_size = false;
  std::istringstream in(s);
  std::string line;
  while (std::getline(in, line)) {
    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    const std::string key = line.substr(0, colon);
    size_t v = colon + 1;
    while (v < line.size() && (line[v] == ' ' || line[v] == '\t')) ++v;
    const std::string val = line.substr(v);
    if (key == "ino") {
      ino = std::strtoull(val.c_str(), nullptr, 10);
      have_ino = true;
    } else if (key == "size") {
      size = std::strtoull(val.c_str(), nullptr, 10);
      have_size = true;
    } else if (key == "exp_name") {
      exporter = val;
    }
  }
  return have_ino && have_size;
}

bool isDmabufLink(const char* link) {
  return std::strncmp(link, "/dmabuf:", 8) == 0 || std::strncmp(link, "anon_inode:dmabuf", 17) == 0;
}

// Returns false when the process's fds cannot be listed (another user's, without root).
bool scanProcess(const std::string& base, ProcBufs& out, bool& denied) {
  int err = 0;
  const std::vector<std::string> fds = listDir(base + "/fd", &err);
  if (err != 0) {
    denied = err == EACCES || err == EPERM;
    return false;
  }
  char link[256];
  for (const std::string& fd : fds) {
    const ssize_t n = readlink((base + "/fd/" + fd).c_str(), link, sizeof link - 1);
    if (n <= 0) continue;
    link[n] = '\0';
    if (std::strncmp(link, "/dev/bpu", 8) == 0) {
      out.uses_bpu = true;
    } else if (isDmabufLink(link)) {
      uint64_t ino = 0, size = 0;
      std::string exporter;
      if (dmabufInfo(base + "/fdinfo/" + fd, ino, size, exporter) && exporter == "ion")
        out.open[ino] = size;
    }
  }
  // A buffer can stay mapped after its fd is closed. maps lines read
  // "start-end perms offset dev inode path"; the path of a dma-buf is "/dmabuf:".
  std::ifstream maps(base + "/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (line.find("/dmabuf:") == std::string::npos) continue;
    std::istringstream f(line);
    std::string range, perms, offset, dev;
    uint64_t inode = 0;
    if (f >> range >> perms >> offset >> dev >> inode) out.mapped.insert(inode);
  }
  return true;
}

std::string userName(uid_t uid) {
  passwd pw{};
  passwd* found = nullptr;
  char buf[1024];
  if (getpwuid_r(uid, &pw, buf, sizeof buf, &found) == 0 && found) return found->pw_name;
  return std::to_string(uid);
}

}  // namespace

BpuMemory bpuMemory(const std::string& proc, const std::string& device_tree) {
  BpuMemory r;
  r.regions = ionRegions(device_tree);
  bool uncache_region = false;
  for (const IonRegion& g : r.regions) {
    if (g.name.find("sram") != std::string::npos) continue;  // on-chip SRAM, not BPU memory
    r.capacity += g.size;
    if (g.name.find("uncache") != std::string::npos) {
      uncache_region = true;  // only the RDK S600 has one; it serves uncached memory only
      continue;
    }
    r.largest_region = std::max(r.largest_region, g.size);
  }
  // The S600's ION allocates every buffer inside one region; the S100's pieces a large buffer
  // together from several. The uncached region is how the device tree tells them apart.
  r.spans_regions = !r.regions.empty() && !uncache_region;

  std::map<int, ProcBufs> procs;
  std::unordered_map<uint64_t, uint64_t> sizes;  // every ION dma-buf any process has open
  bool denied_any = false;
  for (const std::string& e : listDir(proc)) {
    if (!isNumber(e.c_str())) continue;
    ProcBufs b;
    bool denied = false;
    if (!scanProcess(proc + "/" + e, b, denied)) {
      denied_any = denied_any || denied;
      continue;
    }
    for (const auto& [ino, size] : b.open) sizes[ino] = size;
    if (b.uses_bpu || !b.open.empty() || !b.mapped.empty()) procs.emplace(std::atoi(e.c_str()), std::move(b));
  }
  r.complete = !denied_any;

  std::set<uint64_t> counted;
  for (auto& [pid, b] : procs) {
    BpuMemoryUser u;
    u.pid = pid;
    u.uses_bpu = b.uses_bpu;
    std::set<uint64_t> mine;
    for (const auto& kv : b.open) mine.insert(kv.first);
    // Mapped-only buffers count when some process has them open as ION: a mapping alone does
    // not say who exported the buffer or how large it is.
    for (uint64_t ino : b.mapped)
      if (sizes.count(ino)) mine.insert(ino);
    for (uint64_t ino : mine) {
      u.bytes += sizes[ino];
      ++u.buffers;
      if (counted.insert(ino).second) r.used += sizes[ino];
    }
    if (u.bytes == 0 && !u.uses_bpu) continue;
    const std::string base = proc + "/" + std::to_string(pid);
    u.name = readLine(base + "/comm");
    struct stat st{};
    u.user = ::stat(base.c_str(), &st) == 0 ? userName(st.st_uid) : "?";
    r.users.push_back(std::move(u));
  }
  std::sort(r.users.begin(), r.users.end(), [](const BpuMemoryUser& a, const BpuMemoryUser& b) {
    return a.bytes != b.bytes ? a.bytes > b.bytes : a.pid < b.pid;
  });
  r.free = r.capacity > r.used ? r.capacity - r.used : 0;
  return r;
}

uint64_t bpuMemoryOf(int pid, const std::string& proc) {
  ProcBufs b;
  bool denied = false;
  if (!scanProcess(proc + "/" + std::to_string(pid), b, denied)) return 0;
  uint64_t bytes = 0;
  for (const auto& kv : b.open) bytes += kv.second;
  return bytes;
}

BpuStatus::BpuStatus() : temp_c(std::nan("")) {}

BpuStatus bpuStatus(const std::string& sys, const std::string& device_tree) {
  BpuStatus r;
  r.board = readLine(device_tree + "/model");
  const std::string bpu = sys + "/devices/system/bpu";
  long long v = 0;
  if (readInt(bpu + "/ratio", v)) r.load = (int)v;

  std::vector<std::string> entries = listDir(bpu);
  std::vector<int> indexes;
  for (const std::string& e : entries)
    if (e.size() > 3 && e.compare(0, 3, "bpu") == 0 && isNumber(e.c_str() + 3))
      indexes.push_back(std::atoi(e.c_str() + 3));
  std::sort(indexes.begin(), indexes.end());
  for (int i : indexes) {
    BpuCore c;
    c.index = i;
    const std::string dir = bpu + "/bpu" + std::to_string(i);
    // ratio and queue read a counter under the driver's spinlock. Not read: users,
    // task_running and task_time walk lists without the lock or can overrun the page;
    // fw_version sends the firmware a command.
    if (readInt(dir + "/ratio", v)) c.load = (int)v;
    if (readInt(dir + "/queue", v)) c.queue_free = (int)v;
    c.power = readLine(dir + "/power/runtime_status");
    // devfreq: target_freq is the frequency last set, kept by the devfreq core. cur_freq
    // would call the driver, which resumes the BPU to read its clock.
    for (const std::string& df : listDir(dir + "/devfreq")) {
      const std::string d = dir + "/devfreq/" + df;
      readU64(d + "/target_freq", c.freq);
      readU64(d + "/min_freq", c.min_freq);
      readU64(d + "/max_freq", c.max_freq);
      c.governor = readLine(d + "/governor");
      break;
    }
    r.cores.push_back(std::move(c));
  }

  const std::string thermal = sys + "/class/thermal";
  std::vector<std::string> zones = listDir(thermal);
  std::sort(zones.begin(), zones.end());
  for (const std::string& z : zones) {
    if (z.compare(0, 12, "thermal_zone") != 0) continue;
    if (readLine(thermal + "/" + z + "/type").find("bpu") == std::string::npos) continue;
    if (readInt(thermal + "/" + z + "/temp", v)) {
      r.temp_c = v / 1000.0;
      break;
    }
  }
  return r;
}

}  // namespace bllm
