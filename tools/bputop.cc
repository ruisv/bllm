// bputop — watch the BPU: load, clock, temperature, memory, and the processes holding it.
//
// Reads /proc and sysfs only (see bllm/bpu_status.h for which files and why), so it needs no
// hobot library and never touches the BPU itself. Run it with sudo to see every process's
// BPU memory; as a regular user only your own processes can be inspected.

#include "bllm/bpu_status.h"

#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <langinfo.h>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

#ifndef BPUTOP_VERSION
#define BPUTOP_VERSION "dev"
#endif
constexpr const char* kVersion = BPUTOP_VERSION;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr size_t kHistory = 1024;

// ── options ─────────────────────────────────────────────────────────────────
struct Options {
  double delay = 1.0;
  bool once = false;
  bool json = false;
  bool ascii = false;
  bool color = true;
};

void usage(FILE* f) {
  std::fprintf(f,
               "usage: bputop [-d SECONDS] [--once | --json] [--ascii] [--no-color]\n"
               "\n"
               "Watch the BPU: load per core, clock, temperature, BPU memory, and the\n"
               "processes holding it. Run with sudo to see every process's memory.\n"
               "\n"
               "  -d, --delay SECONDS  refresh interval (default 1; the load the driver\n"
               "                       reports is itself an average over about a second)\n"
               "      --once           print one snapshot as text and exit\n"
               "      --json           print one snapshot as JSON and exit\n"
               "      --ascii          draw with ASCII only\n"
               "      --no-color       no colours\n"
               "  -v, --version\n"
               "\n"
               "keys: q quit   s sort (memory / CPU / pid)   + - interval   h help\n");
}

bool parseArgs(int argc, char** argv, Options& o) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if ((a == "-d" || a == "--delay") && i + 1 < argc) {
      o.delay = std::atof(argv[++i]);
      if (!(o.delay >= 0.1 && o.delay <= 60)) {
        std::fprintf(stderr, "bputop: the delay must be 0.1 to 60 seconds\n");
        return false;
      }
    } else if (a == "--once") {
      o.once = true;
    } else if (a == "--json") {
      o.json = true;
    } else if (a == "--ascii") {
      o.ascii = true;
    } else if (a == "--no-color") {
      o.color = false;
    } else if (a == "-v" || a == "--version") {
      std::printf("bputop %s\n", kVersion);
      std::exit(0);
    } else if (a == "-h" || a == "--help") {
      usage(stdout);
      std::exit(0);
    } else {
      usage(stderr);
      return false;
    }
  }
  return true;
}

// ── per-process extras: CPU time, resident memory, command line ─────────────
struct ProcExtra {
  uint64_t ticks = 0;  // utime + stime
  uint64_t rss = 0;    // bytes
  std::string cmd;
};

std::string printable(std::string s) {
  for (char& c : s)
    if ((unsigned char)c < 0x20 || (unsigned char)c > 0x7e) c = c == '\0' ? ' ' : '?';
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s;
}

ProcExtra procExtra(int pid) {
  ProcExtra e;
  const std::string base = "/proc/" + std::to_string(pid);
  std::ifstream stat(base + "/stat");
  std::string line;
  if (std::getline(stat, line)) {
    // the command name is in parentheses and may contain spaces: fields resume after ") "
    const size_t rp = line.rfind(')');
    if (rp != std::string::npos) {
      std::istringstream f(line.substr(rp + 2));
      std::string field;
      // fields from 3 (state); utime and stime are 14 and 15
      for (int i = 3; i <= 15 && (f >> field); ++i) {
        if (i == 14) e.ticks = std::strtoull(field.c_str(), nullptr, 10);
        if (i == 15) e.ticks += std::strtoull(field.c_str(), nullptr, 10);
      }
    }
  }
  std::ifstream statm(base + "/statm");
  uint64_t size = 0, resident = 0;
  if (statm >> size >> resident) e.rss = resident * (uint64_t)sysconf(_SC_PAGESIZE);
  std::ifstream cmd(base + "/cmdline", std::ios::binary);
  std::ostringstream ss;
  ss << cmd.rdbuf();
  e.cmd = printable(ss.str());
  return e;
}

// ── one sample ──────────────────────────────────────────────────────────────
struct Row {
  bllm::BpuMemoryUser user;
  ProcExtra extra;
  double cpu = -1;  // percent of one core; -1 before the second sample
};

struct Sample {
  bllm::BpuStatus status;
  bllm::BpuMemory memory;
  std::vector<Row> rows;
  std::chrono::steady_clock::time_point when;
};

Sample takeSample(const std::map<int, uint64_t>& prev_ticks, double dt) {
  Sample s;
  s.when = std::chrono::steady_clock::now();
  s.status = bllm::bpuStatus();
  s.memory = bllm::bpuMemory();
  const double hz = (double)sysconf(_SC_CLK_TCK);
  for (const auto& u : s.memory.users) {
    Row r;
    r.user = u;
    r.extra = procExtra(u.pid);
    auto it = prev_ticks.find(u.pid);
    if (it != prev_ticks.end() && dt > 0 && r.extra.ticks >= it->second)
      r.cpu = (double)(r.extra.ticks - it->second) / hz / dt * 100.0;
    s.rows.push_back(std::move(r));
  }
  return s;
}

std::string gib(uint64_t b) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.2f GiB", b / kGiB);
  return buf;
}

std::string mib(uint64_t b) {
  char buf[32];
  if (b >= (uint64_t)10 * 1024 * 1024 * 1024)
    std::snprintf(buf, sizeof buf, "%.1fG", b / kGiB);
  else
    std::snprintf(buf, sizeof buf, "%.0fM", b / 1048576.0);
  return buf;
}

std::string mhz(uint64_t hz) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%llu MHz", (unsigned long long)(hz / 1000000));
  return buf;
}

std::string jsonStr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      default:
        if ((unsigned char)c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          o += b;
        } else {
          o += c;
        }
    }
  }
  return o + "\"";
}

// ── non-interactive output ──────────────────────────────────────────────────
void printJson(const Sample& s) {
  const auto& st = s.status;
  const auto& m = s.memory;
  std::printf("{\n  \"board\": %s,\n  \"load\": %d,\n", jsonStr(st.board).c_str(), st.load);
  std::printf("  \"temp_c\": %s,\n",
              std::isnan(st.temp_c) ? "null" : std::to_string(st.temp_c).c_str());
  std::printf("  \"cores\": [");
  for (size_t i = 0; i < st.cores.size(); ++i) {
    const auto& c = st.cores[i];
    std::printf("%s\n    {\"index\": %d, \"load\": %d, \"queue_free\": %d, \"power\": %s, "
                "\"freq\": %llu, \"min_freq\": %llu, \"max_freq\": %llu, \"governor\": %s}",
                i ? "," : "", c.index, c.load, c.queue_free, jsonStr(c.power).c_str(),
                (unsigned long long)c.freq, (unsigned long long)c.min_freq,
                (unsigned long long)c.max_freq, jsonStr(c.governor).c_str());
  }
  std::printf("\n  ],\n  \"memory\": {\n    \"regions\": {");
  for (size_t i = 0; i < m.regions.size(); ++i)
    std::printf("%s%s: %llu", i ? ", " : "", jsonStr(m.regions[i].name).c_str(),
                (unsigned long long)m.regions[i].size);
  std::printf("},\n    \"capacity\": %llu, \"used\": %llu, \"free\": %llu,\n",
              (unsigned long long)m.capacity, (unsigned long long)m.used,
              (unsigned long long)m.free);
  std::printf("    \"largest_region\": %llu, \"spans_regions\": %s, \"complete\": %s\n  },\n",
              (unsigned long long)m.largest_region, m.spans_regions ? "true" : "false",
              m.complete ? "true" : "false");
  std::printf("  \"processes\": [");
  for (size_t i = 0; i < s.rows.size(); ++i) {
    const auto& r = s.rows[i];
    std::printf("%s\n    {\"pid\": %d, \"user\": %s, \"name\": %s, \"bpu_memory\": %llu, "
                "\"buffers\": %u, \"uses_bpu\": %s, \"host_memory\": %llu, \"command\": %s}",
                i ? "," : "", r.user.pid, jsonStr(r.user.user).c_str(),
                jsonStr(r.user.name).c_str(), (unsigned long long)r.user.bytes, r.user.buffers,
                r.user.uses_bpu ? "true" : "false", (unsigned long long)r.extra.rss,
                jsonStr(r.extra.cmd).c_str());
  }
  std::printf("\n  ]\n}\n");
}

void printText(const Sample& s) {
  const auto& st = s.status;
  const auto& m = s.memory;
  std::printf("%s\n", st.board.empty() ? "BPU" : st.board.c_str());
  if (st.cores.empty()) std::printf("  no BPU found under /sys/devices/system/bpu\n");
  for (const auto& c : st.cores) {
    std::printf("  BPU%d  load %3d%%", c.index, c.load);
    if (c.freq) std::printf("  %s", mhz(c.freq).c_str());
    if (!c.governor.empty()) std::printf(" (%s)", c.governor.c_str());
    if (c.queue_free >= 0) std::printf("  queue %d free", c.queue_free);
    if (!c.power.empty()) std::printf("  %s", c.power.c_str());
    std::printf("\n");
  }
  if (!std::isnan(st.temp_c)) std::printf("  temperature %.1f C\n", st.temp_c);
  std::printf("  memory  %s used of %s, %s free\n", gib(m.used).c_str(), gib(m.capacity).c_str(),
              gib(m.free).c_str());
  if (!m.complete)
    std::printf("  (only your own processes were inspected: run with sudo to see all)\n");
  if (!s.rows.empty()) {
    std::printf("\n      PID USER         BPU MEM  BUFS  HOST MEM  BPU  COMMAND\n");
    for (const auto& r : s.rows)
      std::printf("  %7d %-10.10s %10s %5u %9s  %3s  %s\n", r.user.pid, r.user.user.c_str(),
                  gib(r.user.bytes).c_str(), r.user.buffers, mib(r.extra.rss).c_str(),
                  r.user.uses_bpu ? "yes" : "-",
                  r.extra.cmd.empty() ? r.user.name.c_str() : r.extra.cmd.c_str());
  }
}

// ── terminal ────────────────────────────────────────────────────────────────
volatile sig_atomic_t g_quit = 0;
volatile sig_atomic_t g_resized = 1;
termios g_saved{};
bool g_raw = false;

void restoreTerminal() {
  if (!g_raw) return;
  const char* leave = "\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l";
  (void)!write(STDOUT_FILENO, leave, std::strlen(leave));
  tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_saved);
  g_raw = false;
}

void onSignal(int sig) {
  if (sig == SIGWINCH)
    g_resized = 1;
  else
    g_quit = 1;
}

bool enterTerminal() {
  if (tcgetattr(STDIN_FILENO, &g_saved) != 0) return false;
  termios raw = g_saved;
  raw.c_lflag &= ~(ICANON | ECHO);
  raw.c_cc[VMIN] = 0;
  raw.c_cc[VTIME] = 0;
  if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) return false;
  g_raw = true;
  std::atexit(restoreTerminal);
  struct sigaction sa{};
  sa.sa_handler = onSignal;
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGHUP, &sa, nullptr);
  sigaction(SIGWINCH, &sa, nullptr);
  const char* enter = "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[2J";
  (void)!write(STDOUT_FILENO, enter, std::strlen(enter));
  return true;
}

void termSize(int& w, int& h) {
  winsize ws{};
  if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
    w = ws.ws_col;
    h = ws.ws_row;
  } else {
    w = 80;
    h = 24;
  }
}

// A line of output that knows how many columns it fills (colour codes and multi-byte block
// characters do not count as their bytes) and cuts itself at the terminal's width: with
// auto-wrap off, a longer line would overwrite its own last column.
// Columns a UTF-8 string takes when every character is one column wide.
int columns(const std::string& s) {
  int n = 0;
  for (unsigned char c : s) n += (c & 0xC0) != 0x80;
  return n;
}

struct Line {
  std::string bytes;
  int cols = 0;
  int limit;
  const Options* o;
  Line(const Options& opt, int width) : limit(width), o(&opt) {}
  int room() const { return std::max(0, limit - cols); }
  // UTF-8 text whose characters are one column each (ASCII, the degree sign, blocks)
  Line& text(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
      size_t n = 1;
      while (i + n < s.size() && ((unsigned char)s[i + n] & 0xC0) == 0x80) ++n;
      if (room() == 0) break;
      bytes.append(s, i, n);
      ++cols;
      i += n;
    }
    return *this;
  }
  Line& glyph(const char* g, int n = 1) {
    for (int i = 0; i < n; ++i) text(g);
    return *this;
  }
  Line& color(const char* code) {
    if (o->color) bytes += code;
    return *this;
  }
  Line& reset() { return color("\x1b[0m"); }
  Line& pad(int to) {
    if (cols < to) text(std::string(to - cols, ' '));
    return *this;
  }
};

const char* kReset = "\x1b[0m";
const char* kBold = "\x1b[1m";
const char* kDim = "\x1b[2m";
const char* kInverse = "\x1b[7m";
const char* kGreen = "\x1b[32m";
const char* kYellow = "\x1b[33m";
const char* kRed = "\x1b[31m";
const char* kCyan = "\x1b[36m";
const char* kMagenta = "\x1b[35m";

const char* loadColor(double pct) { return pct >= 90 ? kRed : pct >= 60 ? kYellow : kGreen; }

// "[||||||||        42%]" filling `width` columns.
void bar(Line& l, double pct, int width, const char* col, const std::string& label,
         const Options& o) {
  pct = std::max(0.0, std::min(100.0, pct));
  const int inner = std::max(1, width - 2);
  const int fill = (int)std::lround(pct / 100.0 * inner);
  const int label_at = inner - (int)label.size();
  l.text("[");
  for (int i = 0; i < inner; ++i) {
    if (i >= label_at && i - label_at < (int)label.size()) {
      if (i == label_at) l.reset().color(kBold);
      l.text(std::string(1, label[i - label_at]));
      continue;
    }
    if (i < fill) {
      l.color(col);
      if (o.ascii)
        l.text("|");
      else
        l.glyph("█");
    } else {
      l.reset().text(" ");
    }
  }
  l.reset().text("]");
}

const char* kEighths[9] = {" ", "▁", "▂", "▃", "▄",
                           "▅", "▆", "▇", "█"};

// One row of a column chart: row `r` of `rows` (0 = top), values 0..100.
void chartRow(Line& l, const std::deque<double>& hist, int width, int r, int rows,
              const char* col, const Options& o) {
  const int n = (int)std::min<size_t>(hist.size(), (size_t)width);
  l.text(std::string(width - n, ' '));
  l.color(col);
  for (int i = (int)hist.size() - n; i < (int)hist.size(); ++i) {
    const int eighths = (int)std::lround(std::max(0.0, std::min(100.0, hist[i])) / 100.0 * rows * 8);
    const int cell = std::max(0, std::min(8, eighths - (rows - 1 - r) * 8));
    if (o.ascii)
      l.text(cell >= 4 ? "#" : cell > 0 ? "." : " ");
    else
      l.glyph(kEighths[cell]);
  }
  l.reset();
}

enum class Sort { Memory, Cpu, Pid };

struct View {
  Sort sort = Sort::Memory;
  bool help = false;
  std::deque<double> load;  // overall BPU load, one entry per sample
  std::deque<double> mem;   // memory used, percent of capacity
};

std::string clock() {
  char buf[32];
  const std::time_t t = std::time(nullptr);
  std::strftime(buf, sizeof buf, "%H:%M:%S", std::localtime(&t));
  return buf;
}

void render(const Sample& s, View& v, const Options& o) {
  int W = 80, H = 24;
  termSize(W, H);
  std::vector<Line> out;
  auto line = [&]() -> Line& {
    out.emplace_back(o, W);
    return out.back();
  };

  // title
  {
    char iv[32];
    std::snprintf(iv, sizeof iv, "every %.2gs", o.delay);
    Line& l = line();
    const std::string right = std::string(iv) + "  " + clock() + " ";
    const std::string board = s.status.board.empty() ? "BPU" : s.status.board;
    l.color(kInverse).text(" bputop ").text(board.substr(0, std::max(0, W - 9 - (int)right.size())));
    l.pad(W - (int)right.size()).text(right).reset();
  }

  // cores
  const auto& st = s.status;
  if (st.cores.empty()) line().color(kRed).text(" no BPU found under /sys/devices/system/bpu").reset();
  for (const auto& c : st.cores) {
    Line& l = line();
    char name[16];
    std::snprintf(name, sizeof name, " BPU%d ", c.index);
    l.color(kBold).color(kCyan).text(name).reset();
    // details by importance; the bar gets what is left (at least 12 columns), and details
    // that do not fit are dropped from the end
    std::vector<std::string> details;
    if (c.freq) details.push_back("  " + mhz(c.freq));
    if (&c == &st.cores.front() && !std::isnan(st.temp_c)) {
      char t[24];
      std::snprintf(t, sizeof t, o.ascii ? "  %.1f C" : "  %.1f\u00b0C", st.temp_c);
      details.push_back(t);
    }
    if (!c.power.empty()) details.push_back("  " + c.power);
    if (!c.governor.empty()) details.push_back("  " + c.governor);
    if (c.queue_free >= 0) details.push_back("  queue " + std::to_string(c.queue_free) + " free");
    std::string info;
    for (const std::string& d : details)
      if (W - l.cols - 12 >= columns(info) + columns(d)) info += d;
    const int bar_w = std::max(12, std::min(60, W - l.cols - columns(info)));
    char pct[16];
    std::snprintf(pct, sizeof pct, "%d%%", std::max(0, c.load));
    bar(l, c.load, bar_w, loadColor(c.load), pct, o);
    l.text(info);
  }

  // memory
  const auto& m = s.memory;
  {
    Line& l = line();
    l.color(kBold).color(kMagenta).text(" MEM  ").reset();
    const double pct = m.capacity ? 100.0 * m.used / m.capacity : 0;
    const std::string label = gib(m.used) + " / " + gib(m.capacity);
    const std::string info = "  free " + gib(m.free);
    const int bar_w = std::max(12, std::min(60, W - l.cols - (int)info.size() - 1));
    bar(l, pct, bar_w, kMagenta, label, o);
    l.text(info);
  }
  {
    Line& l = line();
    std::string regions = "      ";
    for (const auto& g : m.regions) regions += g.name + " " + gib(g.size) + "   ";
    if (!m.spans_regions && m.largest_region)
      regions += "(one allocation stays in one region)";
    l.color(kDim).text(regions.substr(0, std::max(0, W))).reset();
  }
  if (!m.complete)
    line().color(kYellow).text(" only your own processes are inspected: run with sudo to see "
                               "every process's BPU memory").reset();
  if (v.help)
    line().color(kDim).text(" q quit   s sort (memory / CPU / pid)   + - interval   h help").reset();

  // charts: BPU load, then memory
  const int procs_min = std::min<int>(4, (int)s.rows.size() + 1);
  const int room = H - (int)out.size() - 3 - procs_min;
  const int rows = std::max(0, std::min(10, room));
  if (rows >= 3) {
    const int cw = std::max(10, W - 6);
    line();
    for (int r = 0; r < rows; ++r) {
      Line& l = line();
      const char* axis = r == 0 ? "100% " : r == rows - 1 ? "  0% " : r == rows / 2 ? " 50% " : "     ";
      l.color(kDim).text(axis).reset();
      chartRow(l, v.load, cw, r, rows, kGreen, o);
    }
    Line& l = line();
    l.color(kDim).text(" mem ").reset();
    chartRow(l, v.mem, cw, 0, 1, kMagenta, o);
  }

  // processes
  std::vector<const Row*> rows_sorted;
  for (const auto& r : s.rows) rows_sorted.push_back(&r);
  std::stable_sort(rows_sorted.begin(), rows_sorted.end(), [&](const Row* a, const Row* b) {
    switch (v.sort) {
      case Sort::Cpu: return a->cpu > b->cpu;
      case Sort::Pid: return a->user.pid < b->user.pid;
      default: return a->user.bytes > b->user.bytes;
    }
  });
  line();
  {
    Line& l = line();
    const char* hdr[3] = {"    PID USER       BPU MEM*  BUFS   CPU%  HOST MEM  BPU  COMMAND",
                          "    PID USER       BPU MEM   BUFS   CPU%* HOST MEM  BPU  COMMAND",
                          "    PID*USER       BPU MEM   BUFS   CPU%  HOST MEM  BPU  COMMAND"};
    l.color(kInverse).text(hdr[(int)v.sort]).pad(W).reset();
  }
  if (rows_sorted.empty())
    line().color(kDim).text(m.complete ? "    no process holds BPU memory"
                                       : "    none of your processes holds BPU memory").reset();
  for (const Row* r : rows_sorted) {
    if ((int)out.size() >= H) break;
    char buf[160];
    char cpu[16];
    if (r->cpu < 0)
      std::snprintf(cpu, sizeof cpu, "%6s", "-");
    else
      std::snprintf(cpu, sizeof cpu, "%6.1f", r->cpu);
    std::snprintf(buf, sizeof buf, " %6d %-10.10s %9s %5u %s %9s  %3s  ", r->user.pid,
                  r->user.user.c_str(), gib(r->user.bytes).c_str(), r->user.buffers, cpu,
                  mib(r->extra.rss).c_str(), r->user.uses_bpu ? "yes" : "-");
    Line& l = line();
    l.text(buf);
    const std::string cmd = r->extra.cmd.empty() ? "[" + r->user.name + "]" : r->extra.cmd;
    l.color(r->user.uses_bpu ? kBold : kDim)
        .text(cmd.substr(0, std::max(0, W - l.cols)))
        .reset();
  }

  std::string frame = "\x1b[H";
  for (size_t i = 0; i < out.size() && (int)i < H; ++i) {
    frame += out[i].bytes;
    frame += kReset;
    frame += "\x1b[K";
    if ((int)i + 1 < H && i + 1 < out.size()) frame += "\r\n";
  }
  frame += "\x1b[J";
  (void)!write(STDOUT_FILENO, frame.data(), frame.size());
}

void push(std::deque<double>& d, double v) {
  d.push_back(v);
  while (d.size() > kHistory) d.pop_front();
}

int interactive(Options& o) {
  if (!enterTerminal()) {
    std::fprintf(stderr, "bputop: stdin is not a terminal (use --once or --json)\n");
    return 2;
  }
  View v;
  Sample s;
  bool have = false;
  std::map<int, uint64_t> prev;
  auto next = std::chrono::steady_clock::now();
  while (!g_quit) {
    if (!have || std::chrono::steady_clock::now() >= next) {
      const double dt = have ? std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - s.when).count()
                             : 0;
      s = takeSample(prev, dt);
      have = true;
      prev.clear();
      for (const auto& r : s.rows) prev[r.user.pid] = r.extra.ticks;
      push(v.load, std::max(0, s.status.load));
      push(v.mem, s.memory.capacity ? 100.0 * s.memory.used / s.memory.capacity : 0);
      render(s, v, o);
    }
    next = s.when + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(o.delay));
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
        next - std::chrono::steady_clock::now()).count();
    pollfd p{STDIN_FILENO, POLLIN, 0};
    bool redraw = false;
    if (poll(&p, 1, (int)std::max<long long>(0, left)) > 0 && (p.revents & POLLIN)) {
      char k[16];
      const ssize_t n = read(STDIN_FILENO, k, sizeof k);
      for (ssize_t i = 0; i < n; ++i) {
        switch (k[i]) {
          case 'q': case 'Q': g_quit = 1; break;
          case 0x1b: if (n == 1) g_quit = 1; break;  // a lone Esc, not an arrow key
          case 's': case 'S': v.sort = (Sort)(((int)v.sort + 1) % 3); redraw = true; break;
          case '+': case '=': o.delay = std::min(60.0, o.delay * 2); redraw = true; break;
          case '-': case '_': o.delay = std::max(0.25, o.delay / 2); redraw = true; break;
          case 'h': case 'H': case '?': v.help = !v.help; redraw = true; break;
          default: break;
        }
      }
    }
    if (g_resized) {
      g_resized = 0;
      redraw = true;
    }
    if (redraw && !g_quit) render(s, v, o);
  }
  restoreTerminal();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!parseArgs(argc, argv, o)) return 2;
  std::setlocale(LC_ALL, "");
  if (!o.ascii) {
    const char* cs = nl_langinfo(CODESET);
    if (!cs || std::strcmp(cs, "UTF-8") != 0) o.ascii = true;
  }
  if (getenv("NO_COLOR")) o.color = false;
  if (o.json) {
    printJson(takeSample({}, 0));
    return 0;
  }
  if (o.once || !isatty(STDOUT_FILENO) || !isatty(STDIN_FILENO)) {
    printText(takeSample({}, 0));
    return 0;
  }
  return interactive(o);
}
