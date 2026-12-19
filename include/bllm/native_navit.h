// bllm::NavitTower — PaddleOCR-VL's vision encoder: a SigLIP-400M ViT that sees each image
// at its own aspect ratio (NaViT), plus the 2x2-merge projector into the text hidden size.
//
// A document crop can be a single text line or a whole table, so squashing it into one
// square (what VisionTower does for Qwen) would wreck the text. The image keeps its shape
// instead, exactly as HF's PaddleOCRVLImageProcessor gives it:
//
//   smart_resize -> both sides multiples of 28, min_pixels <= h*w <= max_pixels
//   Pillow bicubic (8-bit, fixed point) -> rescale 1/255 -> (x - 0.5) / 0.5
//   -> 14x14 patches, gh x gw of them, gh*gw = P
//
// The graph cannot follow the shape, so it is compiled for a few patch-count buckets N
// and the smallest N >= P runs, padded. A bucket is one graph "visual_<N>", or a chain of
// parts "visual_<N>_p0", "_p1", ... of a few layers each (the compiler is mostly
// single-threaded and takes hours over 27 layers in one graph; parts compile in parallel).
// Part 0 takes the inputs below and returns the residual stream x [N, vision hidden]; each
// later part takes (x, cos, sin, mask); the last returns the rows. x stays in BPU memory,
// one part's output buffer bound as the next one's input. Everything that depends on the
// image's grid is computed here and handed to the graph per row:
//
//   in 0  patches [N, 3*14*14]  rows in MERGE order (each 2x2 block contiguous), 0 = pad
//   in 1  pos     [N, hidden]   the 27x27 learned position embedding, bilinearly resized
//                               to gh x gw (torch interpolate, align_corners=False)
//   in 2  cos     [N, head_dim] 2-D rope of the row's (row, col), as PaddleOCREncoder
//   in 3  sin     [N, head_dim]
//   in 4  mask    [1, N]        0 for a real row, -128 for padding (keys only; the graph's
//                               int16 score range is sized for it)
//   out 0 rows    [N/4, text_hidden]   the first P/4 are the image, in raster order of
//                               the merged (gh/2 x gw/2) grid
//
// The ViT is full attention, so the merge-order permutation changes nothing but the
// order of the outputs, and padding rows masked out of every key change nothing at all
// (checked in float: cosine 1.0000000 against HF at P=4920 in a 5120 bucket).
#pragma once

#include "bllm/native_graph.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace bllm {
namespace navit_detail {

// Pillow's Resample.c for 8-bit images: double filter taps normalised to 1, rounded to
// 22-bit fixed point, a horizontal then a vertical pass, each rounding and clipping to
// 8 bits. Bit-exact against PIL.Image.resize(BICUBIC) (checked on random images).
constexpr int kPrecisionBits = 32 - 8 - 2;

inline double bicubic(double x) {
  constexpr double a = -0.5;
  x = std::fabs(x);
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  return 0.0;
}

struct Taps {
  int ksize = 0;
  std::vector<int> xmin, count;
  std::vector<int32_t> k;  // out x ksize
};

inline Taps taps(int inSize, int outSize) {
  const double scale = (double)inSize / (double)outSize;
  const double filterscale = std::max(1.0, scale);
  const double support = 2.0 * filterscale;
  Taps t;
  t.ksize = (int)std::ceil(support) * 2 + 1;
  t.xmin.resize(outSize);
  t.count.resize(outSize);
  t.k.assign((size_t)outSize * t.ksize, 0);
  std::vector<double> w(t.ksize);
  for (int xx = 0; xx < outSize; ++xx) {
    const double center = (xx + 0.5) * scale;
    const double ss = 1.0 / filterscale;
    int xmin = (int)(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = (int)(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) { w[x] = bicubic((x + xmin - center + 0.5) * ss); ww += w[x]; }
    for (int x = 0; x < xmax; ++x) {
      const double v = ww != 0.0 ? w[x] / ww : w[x];
      t.k[(size_t)xx * t.ksize + x] =
          v < 0 ? (int32_t)(-0.5 + v * (1 << kPrecisionBits)) : (int32_t)(0.5 + v * (1 << kPrecisionBits));
    }
    t.xmin[xx] = xmin;
    t.count[xx] = xmax;
  }
  return t;
}

inline uint8_t clip8(int64_t v) {
  v >>= kPrecisionBits;
  return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// Interleaved C-channel 8-bit image (sw x sh) -> (dw x dh).
inline void resizePil(const uint8_t* src, int sw, int sh, int C, std::vector<uint8_t>& dst, int dw,
                      int dh) {
  std::vector<uint8_t> tmp;
  const uint8_t* cur = src;
  int cw = sw;
  if (dw != sw) {
    const Taps tx = taps(sw, dw);
    tmp.resize((size_t)sh * dw * C);
    for (int y = 0; y < sh; ++y)
      for (int x = 0; x < dw; ++x)
        for (int c = 0; c < C; ++c) {
          int64_t acc = (int64_t)1 << (kPrecisionBits - 1);
          const int32_t* k = &tx.k[(size_t)x * tx.ksize];
          for (int i = 0; i < tx.count[x]; ++i)
            acc += (int64_t)src[((size_t)y * sw + tx.xmin[x] + i) * C + c] * k[i];
          tmp[((size_t)y * dw + x) * C + c] = clip8(acc);
        }
    cur = tmp.data();
    cw = dw;
  }
  dst.resize((size_t)dh * cw * C);
  if (dh == sh) {
    std::memcpy(dst.data(), cur, dst.size());
    return;
  }
  const Taps ty = taps(sh, dh);
  for (int y = 0; y < dh; ++y) {
    const int32_t* k = &ty.k[(size_t)y * ty.ksize];
    for (int x = 0; x < cw * C; ++x) {
      int64_t acc = (int64_t)1 << (kPrecisionBits - 1);
      for (int i = 0; i < ty.count[y]; ++i)
        acc += (int64_t)cur[(size_t)(ty.xmin[y] + i) * cw * C + x] * k[i];
      dst[(size_t)y * cw * C + x] = clip8(acc);
    }
  }
}

// HF's smart_resize (Python round() is half-to-even, as nearbyint under the default mode).
inline void smartResize(int height, int width, int minPixels, int maxPixels, int factor, int& outH,
                        int& outW) {
  double h = height, w = width;
  if (h < factor) { w = std::nearbyint(w * factor / h); h = factor; }
  if (w < factor) { h = std::nearbyint(h * factor / w); w = factor; }
  if (std::max(h, w) / std::min(h, w) > 200.0)
    throw std::runtime_error("[vision] image aspect ratio must be below 200");
  double hb = std::nearbyint(h / factor) * factor;
  double wb = std::nearbyint(w / factor) * factor;
  if (hb * wb > maxPixels) {
    const double beta = std::sqrt(h * w / maxPixels);
    hb = std::floor(h / beta / factor) * factor;
    wb = std::floor(w / beta / factor) * factor;
  } else if (hb * wb < minPixels) {
    const double beta = std::sqrt(minPixels / (h * w));
    hb = std::ceil(h * beta / factor) * factor;
    wb = std::ceil(w * beta / factor) * factor;
  }
  outH = (int)hb;
  outW = (int)wb;
}

}  // namespace navit_detail

struct NavitSpec {
  int patch = 14, merge = 2;
  float mean[3] = {0.5f, 0.5f, 0.5f};
  float std[3] = {0.5f, 0.5f, 0.5f};
  int min_pixels = 112896;    // 144 merged tokens
  int max_pixels = 1003520;   // 1280 merged tokens; lowered to what the largest bucket holds
  std::string pos_table;      // [side*side, hidden] f32, the learned position embedding
  float rope_theta = 10000.0f;
};

class NavitTower {
 public:
  NavitTower(const std::string& hbm, const NavitSpec& spec) : spec_(spec) {
    packed_.load({hbm});
    // visual_<N> or visual_<N>_p<k>, grouped by N and ordered by k.
    std::vector<std::pair<std::pair<int, int>, std::string>> names;
    for (const std::string& n : packed_.graphNames()) {
      static const std::string kPre = "visual_";
      if (n.compare(0, kPre.size(), kPre) != 0) continue;
      const int N = std::atoi(n.c_str() + kPre.size());
      const size_t pp = n.find("_p", kPre.size());
      const int k = pp == std::string::npos ? -1 : std::atoi(n.c_str() + pp + 2);
      names.push_back({{N, k}, n});
    }
    std::sort(names.begin(), names.end());
    for (const auto& e : names) {
      if (buckets_.empty() || buckets_.back().n != e.first.first) buckets_.emplace_back();
      Bucket& b = buckets_.back();
      b.n = e.first.first;
      if ((int)b.parts.size() != std::max(0, e.first.second) || (e.first.second < 0 && !b.parts.empty()))
        throw std::runtime_error("[vision] graph " + e.second + " is out of sequence");
      b.parts.push_back(std::make_unique<native_detail::Graph>());
      b.parts.back()->init(packed_, e.second.c_str());
    }
    if (buckets_.empty()) throw std::runtime_error("[vision] no visual_<N> graphs in " + hbm);
    const int P = spec_.patch, row = 3 * P * P;
    auto dim = [](const hbDNNTensorShape& s, int fromEnd) {
      return s.dimensionSize[s.numDimensions - 1 - fromEnd];
    };
    for (Bucket& b : buckets_) {
      const native_detail::Graph& g0 = *b.parts.front();
      const native_detail::Graph& gl = *b.parts.back();
      if (g0.inCount() != 5)
        throw std::runtime_error("[vision] visual_" + std::to_string(b.n) + ": the first graph takes 5 inputs");
      const int hid = dim(g0.inShape(1), 0), hd = dim(g0.inShape(2), 0), out = dim(gl.outShape(0), 0);
      if (dim(g0.inShape(0), 1) != b.n || dim(g0.inShape(0), 0) != row || dim(g0.inShape(1), 1) != b.n ||
          dim(g0.inShape(4), 0) != b.n || dim(gl.outShape(0), 1) != b.n / (spec_.merge * spec_.merge))
        throw std::runtime_error("[vision] bucket visual_" + std::to_string(b.n) + " has unexpected shapes");
      for (size_t k = 1; k < b.parts.size(); ++k) {
        const native_detail::Graph& g = *b.parts[k];
        if (g.inCount() != 4 || g.outCount() != 1 || dim(g.inShape(0), 0) != hid || dim(g.inShape(0), 1) != b.n)
          throw std::runtime_error("[vision] visual_" + std::to_string(b.n) + "_p" + std::to_string(k) +
                                   " does not take (x, cos, sin, mask)");
      }
      if (vh_ && (hid != vh_ || hd != hd_ || out != hidden_))
        throw std::runtime_error("[vision] buckets disagree on their widths");
      vh_ = hid; hd_ = hd; hidden_ = out;
      bindBucket(b);
    }
    // The largest bucket bounds the image: smart_resize's floor keeps h*w under max_pixels.
    spec_.max_pixels = std::min(spec_.max_pixels, buckets_.back().n * P * P);
    if (spec_.min_pixels > buckets_.front().n * P * P && buckets_.size() == 1)
      throw std::runtime_error("[vision] the bucket is smaller than min_pixels");
    loadPos();
    if (hd_ % 4 != 0) throw std::runtime_error("[vision] rope head dim must be a multiple of 4");
    const int half = hd_ / 4;  // per axis: dim = head_dim/2 rotary, inv_freq has dim/2 entries
    invFreq_.resize(half);
    for (int j = 0; j < half; ++j)
      invFreq_[j] = 1.0f / std::pow(spec_.rope_theta, (float)(2 * j) / (float)(hd_ / 2));
  }
  NavitTower(const NavitTower&) = delete;
  NavitTower& operator=(const NavitTower&) = delete;

  void set_sched(const native_detail::BpuSched& s) {
    for (Bucket& b : buckets_)
      for (auto& g : b.parts) g->sched = s;
  }
  int hidden() const { return hidden_; }
  // The merged grid of the last encode (tokens = grid_h * grid_w).
  int grid_h() const { return gh_ / spec_.merge; }
  int grid_w() const { return gw_ / spec_.merge; }
  int n_token() const { return grid_h() * grid_w(); }
  int last_bucket() const { return lastN_; }
  std::vector<int> buckets() const {
    std::vector<int> v;
    for (const Bucket& b : buckets_) v.push_back(b.n);
    return v;
  }
  const NavitSpec& spec() const { return spec_; }

  // The size smart_resize gives an image of w x h (height, width).
  std::pair<int, int> resized(int w, int h) const {
    int rh = 0, rw = 0;
    navit_detail::smartResize(h, w, spec_.min_pixels, spec_.max_pixels, spec_.patch * spec_.merge, rh, rw);
    return {rh, rw};
  }

  // An interleaved RGB8 image -> n_token() rows of hidden() floats, valid until the next call.
  const float* encode(const uint8_t* rgb, int w, int h) {
    int rh = 0, rw = 0;
    std::tie(rh, rw) = resized(w, h);
    navit_detail::resizePil(rgb, w, h, 3, px_, rw, rh);
    const int P = spec_.patch;
    gh_ = rh / P;
    gw_ = rw / P;
    const int np = gh_ * gw_, row = 3 * P * P;
    Bucket* b = nullptr;
    for (Bucket& c : buckets_)
      if (c.n >= np) { b = &c; break; }
    if (!b) throw std::runtime_error("[vision] image needs " + std::to_string(np) + " patches");
    const int N = b->n;
    lastN_ = N;
    patches_.assign((size_t)N * row, 0.0f);
    pos_.assign((size_t)N * vh_, 0.0f);
    cos_.assign((size_t)N * hd_, 1.0f);
    sin_.assign((size_t)N * hd_, 0.0f);
    mask_.assign((size_t)N, -128.0f);
    float lut[3][256];
    for (int c = 0; c < 3; ++c)
      for (int v = 0; v < 256; ++v)
        lut[c][v] = ((float)v * (1.0f / 255.0f) - spec_.mean[c]) / spec_.std[c];
    interpPos(gh_, gw_, posGrid_);
    const int M = spec_.merge, half = hd_ / 4;
    int r = 0;
    for (int bh = 0; bh < gh_ / M; ++bh)
      for (int bw = 0; bw < gw_ / M; ++bw)
        for (int dy = 0; dy < M; ++dy)
          for (int dx = 0; dx < M; ++dx, ++r) {
            const int gy = bh * M + dy, gx = bw * M + dx;
            float* pr = patches_.data() + (size_t)r * row;
            for (int c = 0, k = 0; c < 3; ++c)
              for (int py = 0; py < P; ++py)
                for (int pxx = 0; pxx < P; ++pxx, ++k)
                  pr[k] = lut[c][px_[((size_t)(gy * P + py) * rw + gx * P + pxx) * 3 + c]];
            std::memcpy(pos_.data() + (size_t)r * vh_, posGrid_.data() + ((size_t)gy * gw_ + gx) * vh_,
                        (size_t)vh_ * sizeof(float));
            float* cr = cos_.data() + (size_t)r * hd_;
            float* sr = sin_.data() + (size_t)r * hd_;
            for (int j = 0; j < half; ++j) {
              const float fh = (float)gy * invFreq_[j], fw = (float)gx * invFreq_[j];
              for (int rep = 0; rep < 2; ++rep) {
                const int o = rep * 2 * half;
                cr[o + j] = std::cos(fh); sr[o + j] = std::sin(fh);
                cr[o + half + j] = std::cos(fw); sr[o + half + j] = std::sin(fw);
              }
            }
            mask_[r] = 0.0f;
          }
    native_detail::Graph& g0 = *b->parts.front();
    g0.writeRowsF32As(0, patches_.data(), N, row);
    g0.writeRowsF32As(1, pos_.data(), N, vh_);
    writeShared(b->cos, cos_.data(), N, hd_);   // bound to every part's cos/sin/mask
    writeShared(b->sin, sin_.data(), N, hd_);
    writeShared(b->mask, mask_.data(), 1, N);
    for (auto& g : b->parts) g->infer();          // x stays in BPU memory between parts
    out_.resize((size_t)n_token() * hidden_);
    b->parts.back()->readRowsF32As(0, out_.data(), n_token(), hidden_);
    return out_.data();
  }

 private:
  // A shared input: one buffer bound to the same input of every part, with the row pitch
  // those inputs all have.
  struct Shared {
    native_detail::Mem m;
    int64_t pitch = 0;
  };
  struct Bucket {
    int n = 0;
    std::vector<std::unique_ptr<native_detail::Graph>> parts;
    Shared cos, sin, mask;
    native_detail::Mem x[2];                    // ping-pong residual stream between parts
  };

  static bool sameLayout(const hbDNNTensorProperties& a, const hbDNNTensorProperties& b) {
    if (a.validShape.numDimensions != b.validShape.numDimensions || a.tensorType != b.tensorType)
      return false;
    for (int d = 0; d < a.validShape.numDimensions; ++d)
      if (a.validShape.dimensionSize[d] != b.validShape.dimensionSize[d] || a.stride[d] != b.stride[d])
        return false;
    return true;
  }

  // Input `i0` of part 0 and `i0 - 1` of every later part hold the same tensor: one buffer.
  void bindShared(Bucket& b, Shared& s, int i0, int cols) {
    const native_detail::Runtime rt = packed_.runtime();
    native_detail::Graph& g0 = *b.parts.front();
    if (g0.inType(i0) != HB_DNN_TENSOR_TYPE_F32)
      throw std::runtime_error("[vision] NaViT rope/mask inputs must be f32");
    uint64_t bytes = g0.inAllocBytes(i0);
    for (size_t k = 1; k < b.parts.size(); ++k) {
      if (!sameLayout(g0.inProps(i0), b.parts[k]->inProps(i0 - 1)))
        throw std::runtime_error("[vision] the parts of visual_" + std::to_string(b.n) +
                                 " lay out a shared input differently");
      bytes = std::max(bytes, b.parts[k]->inAllocBytes(i0 - 1));
    }
    s.m.alloc(bytes, rt);
    s.pitch = native_detail::Graph::rowPitch(g0.inShape(i0), g0.inProps(i0).stride, cols);
    g0.bindIn(i0, s.m);
    for (size_t k = 1; k < b.parts.size(); ++k) b.parts[k]->bindIn(i0 - 1, s.m);
  }

  void bindBucket(Bucket& b) {
    bindShared(b, b.cos, 2, hd_);
    bindShared(b, b.sin, 3, hd_);
    bindShared(b, b.mask, 4, b.n);
    const native_detail::Runtime rt = packed_.runtime();
    for (size_t k = 0; k + 1 < b.parts.size(); ++k) {
      native_detail::Graph& a = *b.parts[k];
      native_detail::Graph& c = *b.parts[k + 1];
      if (!sameLayout(a.outProps(0), c.inProps(0)))
        throw std::runtime_error("[vision] visual_" + std::to_string(b.n) + "_p" + std::to_string(k) +
                                 "'s output and the next part's input are laid out differently");
      native_detail::Mem& m = b.x[k % 2];
      const uint64_t need = std::max(a.outBytes(0), c.inAllocBytes(0));
      if (!m || m.size() < need) {
        if (m) throw std::runtime_error("[vision] residual buffers of differing sizes");
        m.alloc(need, rt);
      }
      a.bindOut(0, m);
      c.bindIn(0, m);
    }
  }

  static void writeShared(Shared& s, const float* src, int64_t rows, int64_t cols) {
    auto* dst = (uint8_t*)s.m.p();
    for (int64_t r = 0; r < rows; ++r)
      std::memcpy(dst + r * s.pitch, src + r * cols, (size_t)cols * sizeof(float));
    s.m.clean();
  }

  void loadPos() {
    if (spec_.pos_table.empty()) throw std::runtime_error("[vision] NaViT tower needs vision.pos_table");
    FILE* f = std::fopen(spec_.pos_table.c_str(), "rb");
    if (!f) throw std::runtime_error("[vision] cannot open " + spec_.pos_table);
    std::fseek(f, 0, SEEK_END);
    const long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    const long n = bytes / (long)sizeof(float) / vh_;
    side_ = (int)std::lround(std::sqrt((double)n));
    if (side_ * side_ * vh_ * (long)sizeof(float) != bytes) {
      std::fclose(f);
      throw std::runtime_error("[vision] pos_table is not side*side x hidden f32");
    }
    posTable_.resize((size_t)n * vh_);
    const size_t got = std::fread(posTable_.data(), sizeof(float), posTable_.size(), f);
    std::fclose(f);
    if (got != posTable_.size()) throw std::runtime_error("[vision] short read on pos_table");
  }

  // torch.nn.functional.interpolate(mode="bilinear", align_corners=False) of the
  // side x side table to gh x gw, raster order.
  void interpPos(int gh, int gw, std::vector<float>& out) const {
    struct Tap { int i0, i1; float l0, l1; };
    auto axis = [this](int nOut) {
      std::vector<Tap> t(nOut);
      const float s = (float)side_ / (float)nOut;
      for (int i = 0; i < nOut; ++i) {
        float src = ((float)i + 0.5f) * s - 0.5f;
        if (src < 0.0f) src = 0.0f;
        int i0 = std::min((int)std::floor(src), side_ - 1);
        const int i1 = std::min(i0 + 1, side_ - 1);
        const float l1 = src - (float)i0;
        t[i] = {i0, i1, 1.0f - l1, l1};
      }
      return t;
    };
    const std::vector<Tap> ty = axis(gh), tx = axis(gw);
    out.resize((size_t)gh * gw * vh_);
    for (int y = 0; y < gh; ++y)
      for (int x = 0; x < gw; ++x) {
        const float* a = posTable_.data() + ((size_t)ty[y].i0 * side_ + tx[x].i0) * vh_;
        const float* b = posTable_.data() + ((size_t)ty[y].i0 * side_ + tx[x].i1) * vh_;
        const float* c = posTable_.data() + ((size_t)ty[y].i1 * side_ + tx[x].i0) * vh_;
        const float* d = posTable_.data() + ((size_t)ty[y].i1 * side_ + tx[x].i1) * vh_;
        float* o = out.data() + ((size_t)y * gw + x) * vh_;
        for (int k = 0; k < vh_; ++k) {
          const float top = a[k] * tx[x].l0 + b[k] * tx[x].l1;
          const float bot = c[k] * tx[x].l0 + d[k] * tx[x].l1;
          o[k] = top * ty[y].l0 + bot * ty[y].l1;
        }
      }
  }

  NavitSpec spec_;
  native_detail::PackedHbm packed_;
  std::vector<Bucket> buckets_;
  std::vector<float> posTable_, posGrid_, invFreq_;
  std::vector<uint8_t> px_;
  std::vector<float> patches_, pos_, cos_, sin_, mask_, out_;
  int side_ = 0, vh_ = 0, hd_ = 0, hidden_ = 0;
  int gh_ = 0, gw_ = 0, lastN_ = 0;
};

}  // namespace bllm
