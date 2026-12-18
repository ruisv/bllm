// bllm::NativeHybridEngine — the self-built autoregressive engine for HYBRID
// (Gated-DeltaNet + attention) models like Qwen3.5, driving a single-graph
// `.hbm` directly on a BPU graph runtime (bpurt, or libdnn where bpurt refuses the file; see
// native_detail::Runtime), WITHOUT libxlm. Unlike NativeEngine (KV-only
// dual-graph), this drives ONE seq_len==1 decode graph whose I/O is:
//   inputs : x[1,H] (host-embedded), cos[ROT], sin[ROT], mask[nH,CL], then N
//            mixed per-layer caches (GDN: state+conv; attn: K+V) as graph tensors
//   outputs: logits[1,vocab], then the N updated caches (the graph rolls/overwrites
//            internally, so cache update is a uniform output->input hand-off)
//
// Perf design (to match/beat libxlm):
//   * Zero-copy cache ping-pong: every cache is double-buffered; each step binds
//     one buffer set as inputs and the other as outputs, then swaps. No per-token
//     memcpy of the (large) mixed caches.
//   * BLLM's own code never reads or writes the caches, so they mostly need no cache
//     maintenance. Only the small CPU-written inputs (x/cos/sin/mask) are cleaned and
//     the logits output invalidated. Two exceptions: a padded prefill chunk, whose pad
//     rows the host moves out of the K/V windows (dropPadRows), maintaining exactly the
//     rows it touches; and a prefill graph on libdnn, whose CPU nodes read the
//     recurrent caches the BPU wrote, so those are invalidated before every chunk
//     (see prefillChunk).
//   * Embedding lookup is host-side from an fp16 table (aarch64 native __fp16).
//
#pragma once

#include "bllm/attn_mask.h"       // maskRow / replicateHeadPlanes
#include "bllm/native_graph.h"    // native_detail::{Graph, Mem, elemSize, alignUp, kAlign}
#include "bllm/native_sampler.h"  // bllm::Sampler (temperature/top-k/top-p/rep-pen)

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace bllm {

struct HybridStats {
  double decode_tps = 0, prefill_tps = 0, ttft_ms = 0;
  int ntok = 0;
  // Per-token host/BPU split over the last generate(), in ms. The BPU graph time is
  // measurable independently (hrt_model_exec), so knowing where the REST goes is the
  // only way to tell a host-side cost from a graph-side one instead of guessing.
  double prep_ms = 0;     // embed lookup + rope + mask + cache clean
  double infer_ms = 0;    // submit + wait  (should track the profiler's number)
  double sample_ms = 0;   // scanning/sorting the vocab to pick a token
};

class NativeHybridEngine {
  using Mem = native_detail::Mem;

 public:
  // hbm: the hybrid model; embed_fp16: raw fp16 embedding table [vocab*hidden];
  // model_name: the graph name inside the .hbm (default "qwen35").
  // `hbm_prefill` is optional: the seq_len=N prefill graph, either already linked
  // into `hbm` as a second graph or shipped as its own file. Both runtimes load several
  // files as one model, so loading it separately means an existing decode .hbm never has
  // to be relinked to gain a prefill graph. The two files are one PackedHbm, and so on one
  // runtime: the graphs hand the same cache buffers back and forth.
  NativeHybridEngine(const std::string& hbm, const std::string& embed_fp16,
                     const std::string& model_name = "qwen35", double rope_theta = 1e7,
                     const std::string& hbm_prefill = "")
      : theta_(rope_theta), decodeName_(model_name) {
    std::vector<std::string> files{hbm};
    if (!hbm_prefill.empty()) files.push_back(hbm_prefill);
    packed_.load(files);
    g_.init(packed_, model_name.c_str());
    const int ic = g_.inCount(), oc = g_.outCount();
    if (ic < 5) throw std::runtime_error("[hybrid] unexpected input count");
    nCache_ = ic - kFixedIn;                 // caches after x,cos,sin,mask
    if (oc != 1 + nCache_) throw std::runtime_error("[hybrid] output count != 1 + nCache");
    const native_detail::Runtime rt = g_.runtime();

    // --- inputs ---
    for (int i = 0; i < ic; ++i) inBytes_.push_back(g_.inBytes(i));
    H_   = dim(g_.inProps(0), g_.inShape(0).numDimensions - 1);
    ROT_ = dim(g_.inProps(1), g_.inShape(1).numDimensions - 1);
    { const auto& ms = g_.inShape(3);
      nHead_ = ms.dimensionSize[0]; CL_ = ms.dimensionSize[1]; }
    // fixed CPU-written inputs get one buffer each
    for (int i = 0; i < kFixedIn; ++i) {
      fixedMem_.emplace_back();
      fixedMem_[i].alloc(g_.inAllocBytes(i), rt);
      g_.bindIn(i, fixedMem_[i]);
    }
    // caches: two buffers each (ping-pong), zero-initialised
    bufA_.resize(nCache_); bufB_.resize(nCache_);
    for (int c = 0; c < nCache_; ++c) {
      const uint64_t b = inBytes_[kFixedIn + c], room = g_.inAllocBytes(kFixedIn + c);
      bufA_[c].alloc(room, rt); bufB_[c].alloc(room, rt);
      std::memset(bufA_[c].p(), 0, b); bufA_[c].clean();
      std::memset(bufB_[c].p(), 0, b); bufB_[c].clean();
    }

    // Classify each cache for snapshotting. This model is a MIX: the GDN layers hold a
    // fixed-size recurrent state (state + conv) that summarises all history and cannot
    // be trimmed, while the attention layers hold a K/V window whose leading dimension
    // IS the cache window — so only the occupied slots are worth saving. Measured on
    // Qwen3.5: attention is 70% of the cache set at ctx2048 and 83% at ctx4096, so
    // trimming it takes a short conversation's snapshot from ~122 MB to ~27 MB.
    //
    // inBytes() is stride[0] * dim[0], so stride[0] is exactly the bytes per
    // position — no padding to reason about. Anything whose leading dimension is not
    // the window is dumped whole.
    kvRow_.assign(nCache_, 0);
    for (int c = 0; c < nCache_; ++c) {
      const auto& p = g_.inProps(kFixedIn + c);
      const auto& vs = p.validShape;
      if (vs.numDimensions >= 2 && vs.dimensionSize[0] == CL_ &&
          (uint64_t)p.stride[0] * CL_ == inBytes_[kFixedIn + c])
        kvRow_[c] = (uint64_t)p.stride[0];
    }

    // --- outputs ---
    logitBytes_ = g_.outBytes(0);
    logitMem_.alloc(logitBytes_, rt);
    g_.bindOut(0, logitMem_);
    const auto& ls = g_.outShape(0);
    vocab_ = ls.dimensionSize[ls.numDimensions - 1];
    logitType_ = g_.outType(0);
    logitScale_ = g_.outScale(0);

    // rope inv-freq: inv[i] = theta^(-2i/ROT)
    inv_.resize(ROT_ / 2);
    for (int i = 0; i < ROT_ / 2; ++i) inv_[i] = std::pow(theta_, -(double)(2 * i) / ROT_);

    // embedding table (fp16)
    std::ifstream f(embed_fp16, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("[hybrid] cannot open embed file: " + embed_fp16);
    size_t sz = f.tellg(); f.seekg(0);
    emb_.resize(sz / 2);
    f.read(reinterpret_cast<char*>(emb_.data()), sz);
    if (emb_.size() < (size_t)vocab_ * H_) throw std::runtime_error("[hybrid] embed table too small");

    attachPrefill(model_name + "_prefill");
    reset();
  }
  ~NativeHybridEngine() {
    // The graphs keep their last task handle (libdnn's TaskSlot); release those before
    // the buffers they ran on — the body runs before members die.
    pg_.drain();
    g_.drain();
  }
  NativeHybridEngine(const NativeHybridEngine&) = delete;
  NativeHybridEngine& operator=(const NativeHybridEngine&) = delete;

  void set_sched(const native_detail::BpuSched& s) { g_.sched = s; pg_.sched = s; }
  const native_detail::BpuSched& sched() const { return g_.sched; }
  // The runtime the decode and prefill graphs run on (always the same one).
  native_detail::Runtime runtime() const { return g_.runtime(); }

  // mrope split across (t,h,w). Text-only models leave this empty and get plain
  // 1-D rope; a VLM build passes the checkpoint's section. Qwen3.5 is INTERLEAVED
  // ({11,11,10}, [THWTHW...]), which is a different layout from Omni's contiguous
  // {16,24,24} — see native_detail::mropeAxisMap. Nothing here touches the compiled
  // graph: cos/sin are host-computed vectors fed in per step.
  void set_mrope(const std::vector<int>& section, bool interleaved) {
    sec_ = native_detail::mropeAxisMap(ROT_ / 2, section, interleaved);
  }

  // Start the clock for time-to-first-token. Call before feeding a turn so TTFT
  // includes the prefill (and, for a VLM, the vision encode) rather than just the
  // first decode step.
  void mark_turn_start() { tTurn_ = std::chrono::steady_clock::now(); turnMarked_ = true; }

  // Look a token id up in the engine's own fp16 embedding table. Exposed so a VLM
  // session can build text rows from the SAME table the engine decodes against,
  // instead of mapping a second 500 MB copy.
  void embed_row(int id, float* dst) const {
    if (id < 0 || id >= vocab_) throw std::runtime_error("[hybrid] embed id out of range");
    const __fp16* row = emb_.data() + (size_t)id * H_;
    for (int i = 0; i < H_; ++i) dst[i] = (float)row[i];
  }

  int hidden() const { return H_; }
  int vocab() const { return vocab_; }
  int n_cache() const { return nCache_; }
  int cache_len() const { return CL_; }
  int position() const { return P_; }
  // Tokens that still fit. The attention layers hold a cache_len window (the GDN
  // layers are O(1) in length), and rolling past it evicts the earliest tokens —
  // which turns a full-attention model into gibberish. Refuse rather than degrade.
  int context_left() const { return CL_ - P_; }
  const HybridStats& last_stats() const { return stats_; }

  // Per-token logprobs for the last generate(), in order; empty unless it ran with
  // params.logprobs >= 0. Same contract as NativeEngine::last_logprobs().
  const std::vector<TokenLogprobs>& last_logprobs() const { return logprobs_; }

  void reset() {
    for (int c = 0; c < nCache_; ++c) {
      std::memset(bufA_[c].p(), 0, inBytes_[kFixedIn + c]); bufA_[c].clean();
      std::memset(bufB_[c].p(), 0, inBytes_[kFixedIn + c]); bufB_[c].clean();
    }
    P_ = 0; maxPos_ = -1; phase_ = false; curLogits_ = nullptr;
  }

  // Save/restore the mixed SSM+KV state — libxlm's path_prompt_cache for the hybrid engine.
  // The current cache set (GDN state+conv and attention KV, all layers) plus the last logits
  // are saved, so generate() resumes bit-identically. Bound to this model's cache layout
  // (rejected on load if it differs). File variants wrap the stream/in-memory core; the
  // in-memory snapshot()/restore() back the cheap prefix-reuse path (no temp file).
  //
  // The attention K/V is saved only for the OCCUPIED part of the window, which is most of
  // the payload — a serving prefix cache holds many of these, and a blob that ignored how
  // little context is actually used would bound the cache by the window rather than by the
  // conversation. The GDN state is fixed-size by nature and always saved whole.
  void save_state(const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("[hybrid] cannot write state: " + path);
    writeState(f);
    if (!f) throw std::runtime_error("[hybrid] failed writing state: " + path);
  }
  void load_state(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("[hybrid] cannot read state: " + path);
    readState(f);
  }
  // In-memory snapshot of the current context — same payload as save_state, as a byte blob.
  // For prefix reuse: snapshot() a prefilled prefix once, restore() it before each query so
  // the shared prefix is never re-prefilled. Cheap (a memcpy of the caches), no file I/O.
  std::string snapshot() const {
    std::ostringstream os(std::ios::binary);
    writeState(os);
    return os.str();
  }
  void restore(const std::string& blob) {
    std::istringstream is(blob, std::ios::binary);
    readState(is);
  }

 private:
  void writeState(std::ostream& f) const {
    if (!curLogits_valid_) throw std::runtime_error("[hybrid] no state to save — feed a prompt first");
    const int32_t logitBytes = (int32_t)logitBytes_;
    // CL_ goes in the header so a blob carries the window it was trimmed against.
    const int32_t hdr[] = {kStateMagic, nCache_, vocab_, P_, logitBytes, CL_, maxPos_};
    f.write((const char*)hdr, sizeof(hdr));
    for (int c = 0; c < nCache_; ++c) {
      const int32_t b = (int32_t)inBytes_[kFixedIn + c];
      f.write((const char*)&b, sizeof(b));
    }
    // Attention K/V is right-aligned in the window — step() masks slots [CL_-valid, CL_)
    // — so the occupied part is the LAST D positions. GDN state is written whole.
    const int D = P_ < CL_ ? P_ : CL_;
    const std::vector<Mem>& cur = phase_ ? bufB_ : bufA_;   // holds the latest post-step state
    for (int c = 0; c < nCache_; ++c) {
      const_cast<Mem&>(cur[c]).inval();                     // BPU-written; make the CPU read current
      if (kvRow_[c] && D < CL_)
        f.write((const char*)cur[c].p() + (size_t)(CL_ - D) * kvRow_[c],
                (size_t)D * kvRow_[c]);
      else
        f.write((const char*)cur[c].p(), (size_t)inBytes_[kFixedIn + c]);
    }
    const_cast<Mem&>(logitMem_).inval();
    f.write((const char*)logitMem_.p(), (size_t)logitBytes);
  }
  void readState(std::istream& f) {
    int32_t hdr[7];
    f.read((char*)hdr, sizeof(hdr));
    const int32_t logitBytes = (int32_t)logitBytes_;
    if (!f || hdr[0] != kStateMagic || hdr[1] != nCache_ || hdr[2] != vocab_ ||
        hdr[4] != logitBytes || hdr[5] != CL_)
      throw std::runtime_error("[hybrid] state does not match this model");
    for (int c = 0; c < nCache_; ++c) {
      int32_t b; f.read((char*)&b, sizeof(b));
      if (b != (int32_t)inBytes_[kFixedIn + c])
        throw std::runtime_error("[hybrid] state cache layout mismatch");
    }
    reset();                                            // phase_=false → current set is bufA_
    // reset() zeroed everything, so a trimmed K/V only needs its occupied tail written
    // back at the same right-aligned offset it was taken from.
    const int savedP = hdr[3];
    const int D = savedP < CL_ ? savedP : CL_;
    for (int c = 0; c < nCache_; ++c) {
      if (kvRow_[c] && D < CL_)
        f.read((char*)bufA_[c].p() + (size_t)(CL_ - D) * kvRow_[c], (size_t)D * kvRow_[c]);
      else
        f.read((char*)bufA_[c].p(), (size_t)inBytes_[kFixedIn + c]);
      bufA_[c].clean();                                 // CPU-written; make the BPU read it
    }
    f.read((char*)logitMem_.p(), (size_t)logitBytes);
    logitMem_.clean();          // the decode graph writes here next; see prefillChunk()
    if (!f) throw std::runtime_error("[hybrid] truncated / corrupt state");
    P_ = hdr[3]; maxPos_ = hdr[6]; phase_ = false;
    curLogits_ = logitMem_.p(); curLogits_valid_ = true;
  }

 public:

  // ingest prompt tokens (updates caches; keeps the last logits for sampling).
  void feed(const std::vector<int>& ids) {
    if ((int)ids.size() > context_left())
      throw std::runtime_error("[hybrid] context overflow: " + std::to_string(ids.size()) +
                               " tokens do not fit in the remaining " + std::to_string(context_left()) +
                               " of " + std::to_string(CL_) +
                               " cache slots. reset(), shorten the turn, or use a longer-context build.");
    if (!ph_) { for (int id : ids) step(id); return; }
    // With a prefill graph, embed on the host and go through the chunked path —
    // this is where a long prompt (or an image's vision rows) stops costing one
    // full weight stream per token.
    std::vector<float> rows((size_t)ids.size() * H_);
    for (size_t i = 0; i < ids.size(); ++i) {
      const int id = ids[i];
      if (id < 0 || id >= vocab_) throw std::runtime_error("[hybrid] token id out of range");
      const __fp16* src = emb_.data() + (size_t)id * H_;
      float* dst = rows.data() + i * H_;
      for (int k = 0; k < H_; ++k) dst[k] = (float)src[k];
    }
    feed_embeds(rows.data(), (int)ids.size(), nullptr);
  }

  // greedy-generate up to max_new; stop on any eos; call on_token(id) per token.
  // on_token may return true to stop after that token (session-level stop string).
  std::vector<int> generate(int max_new, const std::vector<int>& eos,
                            const std::function<bool(int)>& on_token = {}) {
    std::vector<int> gen;
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    for (int i = 0; i < max_new && curLogits_valid_ && P_ < CL_; ++i) {
      int tok = argmax();
      bool stop = false; for (int e : eos) if (e == tok) { stop = true; break; }
      if (stop) break;
      gen.push_back(tok);
      if (on_token && on_token(tok)) break;
      step(tok);
    }
    double dt = std::chrono::duration<double>(clk::now() - t0).count();
    stats_.ntok = (int)gen.size();
    stats_.decode_tps = dt > 0 ? gen.size() / dt : 0.0;
    return gen;
  }

  // sample up to p.max_new (temperature/top-k/top-p/rep-pen, seeded); stop on p.eos.
  // on_token may return true to stop after that token (session-level stop string).
  std::vector<int> generate(const NativeSamplingParams& p,
                            const std::function<bool(int)>& on_token = {}) {
    Sampler s(p);
    std::unordered_set<int> eos(p.eos.begin(), p.eos.end());
    auto logit = [this](int i) -> float {
      return logitType_ == HB_DNN_TENSOR_TYPE_F32
                 ? reinterpret_cast<const float*>(curLogits_)[i]
                 : reinterpret_cast<const int16_t*>(curLogits_)[i] * logitScale_;
    };
    std::vector<int> gen;
    logprobs_.clear();
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    accPrep_ = accInfer_ = accSample_ = 0;
    for (int i = 0; i < p.max_new && curLogits_valid_ && P_ < CL_; ++i) {
      const auto tSamp0 = clk::now();
      int tok = s.pick(logit, vocab_);
      accSample_ += std::chrono::duration<double, std::milli>(clk::now() - tSamp0).count();
      if (tok < 0) break;                 // a constraint (grammar) has nothing left to allow
      // TTFT is measured from mark_turn_start(), so it includes the prefill (and a
      // VLM's vision encode) — not just this decode step.
      if (i == 0 && turnMarked_)
        stats_.ttft_ms = std::chrono::duration<double, std::milli>(clk::now() - tTurn_).count();
      if (eos.count(tok)) break;
      gen.push_back(tok);
      // Report against the logits this token came out of, before step() advances them.
      if (p.logprobs >= 0) logprobs_.push_back(computeLogprobs(logit, vocab_, tok, p.logprobs));
      if (on_token && on_token(tok)) break;
      s.record(tok);
      step(tok);
    }
    double dt = std::chrono::duration<double>(clk::now() - t0).count();
    stats_.ntok = (int)gen.size();
    stats_.decode_tps = dt > 0 ? gen.size() / dt : 0.0;
    if (!gen.empty()) {
      const double n = (double)gen.size();
      stats_.prep_ms = accPrep_ / n;
      stats_.infer_ms = accInfer_ / n;
      stats_.sample_ms = accSample_ / n;
    }
    return gen;
  }

  // run one decode step for `token`; leaves logits available for argmax()/generate().
  void step(int token) {
    float* x = reinterpret_cast<float*>(fixedMem_[0].p());
    const __fp16* row = emb_.data() + (size_t)token * H_;   // fp16 table -> f32 input
    for (int i = 0; i < H_; ++i) x[i] = (float)row[i];
    stepRow(nullptr, Pos3::scalar(maxPos_ + 1));
  }

  // Feed one already-embedded row at an explicit 3-D mrope position. This is the
  // whole multimodal seam: the graph's input[0] was always an embedding, so a
  // vision row goes in exactly like a token row does — only the position differs.
  // `x == nullptr` means the caller already wrote into the input buffer.
  void stepRow(const float* x, Pos3 pos) {
    const auto tPrep0 = std::chrono::steady_clock::now();
    if (x) std::memcpy(fixedMem_[0].p(), x, (size_t)H_ * sizeof(float));
    fixedMem_[0].clean();
    // cos/sin for `pos`, per the mrope axis map (plain rope when t==h==w)
    float* cs = reinterpret_cast<float*>(fixedMem_[1].p());
    float* sn = reinterpret_cast<float*>(fixedMem_[2].p());
    const int half = ROT_ / 2;
    const int32_t pv[3] = {pos.t, pos.h, pos.w};
    for (int i = 0; i < half; ++i) {
      double ang = (double)pv[sec_.empty() ? 0 : sec_[i]] * inv_[i];
      float c = (float)std::cos(ang), s = (float)std::sin(ang);
      cs[i] = cs[i + half] = c; sn[i] = sn[i + half] = s;
    }
    fixedMem_[1].clean(); fixedMem_[2].clean();
    // causal mask [nHead_, CL]: valid = last min(P+1,CL) slots. The window does not
    // vary by head — but the graph does NOT broadcast one row over nHead_, it reads
    // every row. Writing only the first left nHead_-1 rows holding whatever the
    // previous tenant of that ION had (hbUCPMallocCached does not zero), so the
    // model's output silently depended on what else the board had been running:
    // clean memory read as an all-zero mask (no causal masking on 7 of 8 heads),
    // dirty memory read as garbage. Same row to every head.
    auto* maskBase = reinterpret_cast<uint8_t*>(fixedMem_[3].p());
    int valid = P_ + 1; if (valid > CL_) valid = CL_;
    maskRow(reinterpret_cast<float*>(maskBase), CL_, CL_ - valid, CL_ - 1);
    replicateHeadPlanes(maskBase, nHead_, g_.inStride(3, 0), 1, 0, CL_);
    fixedMem_[3].clean();
    // bind ping-pong caches: cur -> inputs, next -> outputs
    std::vector<Mem>& cur = phase_ ? bufB_ : bufA_;
    std::vector<Mem>& nxt = phase_ ? bufA_ : bufB_;
    for (int c = 0; c < nCache_; ++c) { g_.bindIn(kFixedIn + c, cur[c]); g_.bindOut(1 + c, nxt[c]); }
    // infer
    const auto tInfer0 = std::chrono::steady_clock::now();
    accPrep_ += std::chrono::duration<double, std::milli>(tInfer0 - tPrep0).count();
    g_.infer();                                 // every output is bound: none invalidated
    logitMem_.inval();                          // logits are CPU-read; the caches never are
    accInfer_ += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tInfer0).count();
    curLogits_ = logitMem_.p(); curLogits_valid_ = true;
    phase_ = !phase_;
    ++P_;
    // P_ counts cache slots consumed; maxPos_ tracks how far rope has advanced.
    // They differ once an image is in the stream: 196 rows share one t but span a
    // 14x14 h/w grid, so the next text token continues from the grid's far corner,
    // not from P_.
    if (pos.max() > maxPos_) maxPos_ = pos.max();
  }

  // Splice a run of already-embedded rows in at explicit positions — vision rows,
  // or text rows the caller embedded itself. `pos == nullptr` continues the plain
  // scalar sequence.
  void feed_embeds(const float* rows, int n, const Pos3* pos) {
    if (n > context_left())
      throw std::runtime_error("[hybrid] context overflow: " + std::to_string(n) +
                               " rows do not fit in the remaining " +
                               std::to_string(context_left()) + " of " +
                               std::to_string(CL_) + " cache slots.");
    std::vector<Pos3> seq;
    if (!pos) {                                  // continue the plain scalar sequence
      seq.resize(n);
      for (int i = 0; i < n; ++i) seq[i] = Pos3::scalar(maxPos_ + 1 + i);
      pos = seq.data();
    }
    int i = 0;
    // Whole chunks through the prefill graph (one weight stream per N_ rows). With no
    // prefill graph N_ is 0 and this is a no-op, leaving exactly today's behaviour.
    for (; ph_ && i + N_ <= n; i += N_)
      prefillChunk(rows + (size_t)i * H_, pos + i, N_);
    // The tail: one padded chunk when the graph takes pads and the tail is long enough
    // to beat stepping it (a 27-token question used to cost 27 decode steps), else one
    // row at a time. The rule looks only at the tail length and the room left, so the
    // same ids are always split the same way — which the prefix cache relies on.
    if (i < n && padsTail(n - i)) {
      prefillChunk(rows + (size_t)i * H_, pos + i, n - i);
      i = n;
    }
    for (; i < n; ++i) stepRow(rows + (size_t)i * H_, pos[i]);
  }

  // Does this model carry a prefill graph, and how wide is it? (0 = chunk=1 only.)
  int prefill_chunk() const { return ph_ ? N_ : 0; }

  // Can the prefill graph take a partly-filled chunk (pads after the real rows)? Nothing
  // in a graph's I/O says so — a graph that takes pads has exactly the I/O of one that
  // does not, which is what lets an older engine run it unchanged — so the package
  // declares it (model.json `prefill_pads`) and the session switches it on here. On a
  // graph that does not gate pads this would be wrong, not merely slow.
  bool prefill_pads() const { return ph_ && pads_; }
  void set_prefill_pads(bool on) { pads_ = on; }
  // Shortest tail sent through the prefill graph as one padded chunk; shorter tails are
  // stepped. A padded chunk costs about one chunk's time whatever it holds, so below a
  // few tokens stepping wins. Setting it above prefill_chunk() turns padding off.
  int prefill_min_tail() const { return minTail_; }
  void set_prefill_min_tail(int n) { minTail_ = n < 1 ? 1 : n; }

  // The next plain-rope position — what a text token following the stream so far
  // should use. Not the same as position() once an image has been fed.
  int next_pos() const { return maxPos_ + 1; }

  int argmax() const {
    if (!curLogits_valid_) return -1;
    if (logitType_ == HB_DNN_TENSOR_TYPE_F32) {
      const float* lg = reinterpret_cast<const float*>(curLogits_);
      int best = 0; float bv = lg[0];
      for (int i = 1; i < vocab_; ++i) if (lg[i] > bv) { bv = lg[i]; best = i; }
      return best;
    } else {  // S16 logits
      const int16_t* lg = reinterpret_cast<const int16_t*>(curLogits_);
      return native_detail::argmaxS16(lg, vocab_);
    }
  }

  // Teacher-forced perplexity of `tokens` on a FRESH context (this reset()s the session):
  // exp( mean over i of -log p(token_i | token_<i) ). libxlm's xlm_ppl equivalent, costing
  // ~N decode steps (per-position log-probs need one token at a time).
  double perplexity(const std::vector<int>& tokens) {
    const int N = (int)tokens.size();
    if (N < 2) throw std::runtime_error("[hybrid] perplexity needs >= 2 tokens");
    reset();
    if (N > CL_)
      throw std::runtime_error("[hybrid] perplexity: " + std::to_string(N) +
                               " tokens exceed cache_len " + std::to_string(CL_));
    double lp = 0.0;
    int count = 0;
    step(tokens[0]);
    for (int i = 1; i < N && curLogits_valid_ && P_ < CL_; ++i) {
      lp += logProbOfNext(tokens[i]);
      ++count;
      if (i + 1 < N) step(tokens[i]);
    }
    return count > 0 ? std::exp(-lp / count) : 0.0;
  }

 private:
  double logProbOfNext(int tok) const {
    auto L = [this](int i) -> double {
      return logitType_ == HB_DNN_TENSOR_TYPE_F32
                 ? reinterpret_cast<const float*>(curLogits_)[i]
                 : reinterpret_cast<const int16_t*>(curLogits_)[i] * (double)logitScale_;
    };
    double m = L(0);
    for (int v = 1; v < vocab_; ++v) { const double x = L(v); if (x > m) m = x; }
    double se = 0.0;
    for (int v = 0; v < vocab_; ++v) se += std::exp(L(v) - m);
    return L(tok) - (m + std::log(se));
  }

  // ── optional prefill graph ────────────────────────────────────────────────
  //
  // A second graph in the same .hbm, identical mathematics but seq_len = N. Decode
  // here is weight-bandwidth-bound, so feeding one token at a time streams the whole
  // model once per token; this consumes N per weight load. Its absence is NOT an
  // error — an older .hbm simply keeps today's chunk=1 behaviour.
  void attachPrefill(const std::string& name) {
    // Ask what graphs the model actually holds first. Asking libdnn for a missing graph
    // works (it returns non-zero) but the DNN layer logs it at ERROR level, so every load
    // of a model without a prefill graph printed a red "Model not exists" line that looks
    // like a fault.
    ph_ = false;
    if (!packed_.hasGraph(name)) return;
    native_detail::Graph pg;
    pg.init(packed_, name.c_str());
    const int ic = pg.inCount(), oc = pg.outCount();
    if (ic != g_.inCount() || oc != g_.outCount()) return;   // shape-incompatible: ignore rather than guess
    // x is [N, H]; every cache must match decode's exactly, since the two graphs
    // hand the same buffers back and forth.
    const auto& xs = pg.inShape(0);
    N_ = xs.numDimensions >= 2 ? xs.dimensionSize[xs.numDimensions - 2] : 0;
    if (N_ < 2 || dim(pg.inProps(0), xs.numDimensions - 1) != H_) return;
    for (int c = 0; c < nCache_; ++c)
      if (pg.inBytes(kFixedIn + c) != inBytes_[kFixedIn + c] ||
          pg.inAllocBytes(kFixedIn + c) > bufA_[c].size())
        return;
    { const auto& ms = pg.inShape(3);   // mask [1, N, CL] (broadcast over heads)
      if (ms.numDimensions != 3 || ms.dimensionSize[0] != nHead_ ||
          ms.dimensionSize[1] != N_ || ms.dimensionSize[2] != CL_) return; }
    // The prefill graph emits only the LAST row's logits ([1, vocab]) — the other
    // N-1 rows are never read, and materialising them would cost 127 MB of ION at
    // N=128 plus N times the 254 MB lm_head matmul. Accept either shape: take the
    // last row whatever the leading dimension is.
    { const auto& ls = pg.outShape(0);
      pLogitRows_ = ls.numDimensions >= 2 ? ls.dimensionSize[ls.numDimensions - 2] : 1;
      pLogitStride_ = pg.outStride(0, ls.numDimensions - 2); }
    // One row of prefill logits must fit the decode logit buffer we copy it into.
    if (pLogitStride_ <= 0 || (uint64_t)pLogitStride_ > logitBytes_ ||
        pg.outType(0) != logitType_)
      return;

    const native_detail::Runtime rt = g_.runtime();
    for (int i = 0; i < kFixedIn; ++i) {
      pFixedMem_.emplace_back();
      pFixedMem_[i].alloc(pg.inAllocBytes(i), rt);
      pg.bindIn(i, pFixedMem_[i]);
    }
    pLogitMem_.alloc(pg.outBytes(0), rt);
    pg.bindOut(0, pLogitMem_);
    // libdnn: the previous chunk's task is released while this one runs (TaskSlot), which
    // hides ~90 ms a chunk on an S600 Qwen3.5-4B prefill (217 BPU segments x 4 cores). But
    // while that task lives the runtime cannot give its engine to the new one and copies
    // it, intermediate memory and all: 2.5 GiB there. Where the copy does not fit (that 4B,
    // text first and then an image) the submit fails; then release first, retry, and keep
    // doing so.
    pg.setRetryAfterRelease(true);
    pg.sched = g_.sched;
    invalRecurrent_ = pg.runtime() == native_detail::Runtime::Dnn;   // see prefillChunk()
    pg_ = std::move(pg);
    ph_ = true;
  }

  bool padsTail(int tail) const {
    return ph_ && pads_ && tail >= minTail_ && tail < N_ && P_ + N_ <= CL_;
  }

  // One chunk through the prefill graph: `v` real, already-embedded rows (v == N_ for a
  // whole chunk; v < N_ only on a graph that takes pads, see padsTail()).
  //
  // Pads go AFTER the real rows, as copies of the last one, and are marked by a zero
  // cos/sin: the graph reads a row's validity off rope frequency 0 (cos^2 + sin^2 is 1
  // at any real position). Causality keeps pads out of every real query on its own; the
  // graph gives them decay 1 and beta 0 so the recurrent state passes through them, and
  // takes the conv state and the logits at the last real row. What it cannot avoid is
  // writing their K/V: it rolls each attention window by the whole chunk. dropPadRows()
  // takes them back out.
  //
  // Why P_ + N_ <= CL_ for a padded chunk: the roll by N_ evicts the window's first N_
  // rows, which are only all empty while that holds.
  void prefillChunk(const float* rows, const Pos3* pos, int v) {
    // These inputs are multi-ROW, unlike decode's [1,H]: hbDNN pads each leading
    // dimension up to its alignment, so index by the tensor's own stride rather
    // than assuming rows are tight. (They usually are at these sizes, which is
    // exactly what makes the assumption dangerous to rely on.)
    const int64_t xStride = rowStride(pg_.inProps(0));
    const int64_t cStride = rowStride(pg_.inProps(1));
    const int64_t sStride = rowStride(pg_.inProps(2));
    auto* xBase = reinterpret_cast<uint8_t*>(pFixedMem_[0].p());
    for (int j = 0; j < N_; ++j)
      std::memcpy(xBase + (size_t)j * xStride, rows + (size_t)(j < v ? j : v - 1) * H_,
                  (size_t)H_ * sizeof(float));
    pFixedMem_[0].clean();

    auto* csBase = reinterpret_cast<uint8_t*>(pFixedMem_[1].p());
    auto* snBase = reinterpret_cast<uint8_t*>(pFixedMem_[2].p());
    const int half = ROT_ / 2;
    for (int j = 0; j < N_; ++j) {
      float* cj = reinterpret_cast<float*>(csBase + (size_t)j * cStride);
      float* sj = reinterpret_cast<float*>(snBase + (size_t)j * sStride);
      if (j >= v) {                                       // a pad: zero rope marks it
        std::memset(cj, 0, (size_t)ROT_ * sizeof(float));
        std::memset(sj, 0, (size_t)ROT_ * sizeof(float));
        continue;
      }
      const int32_t pv[3] = {pos[j].t, pos[j].h, pos[j].w};
      for (int i = 0; i < half; ++i) {
        const double ang = (double)pv[sec_.empty() ? 0 : sec_[i]] * inv_[i];
        const float c = (float)std::cos(ang), sv = (float)std::sin(ang);
        cj[i] = cj[i + half] = c; sj[i] = sj[i + half] = sv;
      }
    }
    pFixedMem_[1].clean(); pFixedMem_[2].clean();

    // mask[1, N, CL] — TWO conditions, not one (see CHUNKED_PREFILL.md):
    //   * the slot holds a real token: the window is right-aligned, so with
    //     T = P_ + N_ tokens after this chunk, index i is occupied iff
    //     i >= CL_ - min(T, CL_);
    //   * causality within the chunk: new token j sits at CL_ - N_ + j, so query j
    //     must not see i > CL_ - N_ + j.
    // Writing only the causal half lets an early chunk attend to zeroed slots.
    // The window doesn't vary by head, but the tensor is [nHead_, N, CL] and the
    // graph reads every head plane rather than broadcasting one — see the decode
    // mask above for what leaving the rest unwritten costs. Fill head 0's plane,
    // then copy it to the others. A padded chunk needs nothing different: the graph
    // still rolls by N_, and the pads come after every real query.
    auto* maskBase = reinterpret_cast<uint8_t*>(pFixedMem_[3].p());
    const auto& mp = pg_.inProps(3);                     // [nHead_, N, CL]
    const int T = P_ + N_;
    const int lo = CL_ - (T < CL_ ? T : CL_);
    for (int j = 0; j < N_; ++j)
      maskRow(reinterpret_cast<float*>(maskBase + (size_t)j * mp.stride[1]), CL_,
              lo, CL_ - N_ + j /* last index query j may see */);
    replicateHeadPlanes(maskBase, nHead_, mp.stride[0], N_, mp.stride[1], CL_);
    pFixedMem_[3].clean();

    std::vector<Mem>& cur = phase_ ? bufB_ : bufA_;
    std::vector<Mem>& nxt = phase_ ? bufA_ : bufB_;
    for (int c = 0; c < nCache_; ++c) {
      pg_.bindIn(kFixedIn + c, cur[c]);
      pg_.bindOut(1 + c, nxt[c]);
    }
    // libdnn: invalidate the recurrent caches this chunk reads. The compiler puts the
    // chunk's MatMuls against the Gated DeltaNet state on the CPU, and they read the state
    // input in place, from our buffer, which the BPU wrote in the previous chunk or step.
    // The caches alternate between two buffers, so the CPU may have read this same buffer
    // two chunks ago, and some of those lines can still be in its caches; without the
    // invalidate it reads part of an old state. bpurt invalidates what its CPU nodes read itself;
    // libdnn leaves a graph input's cache to whoever owns the buffer. On an S600
    // (Qwen3.5-4B, four-core graphs, with or without BLLM's CPU kernels) a 991-token prompt
    // fed in one call, 31 chunks back to back, came out different on 13 of 30 runs, and the
    // first wrong value was always in a layer whose state the CPU reads. The attention K/V
    // windows are left alone: only BPU segments read them. The recurrent caches are about
    // 50 MB on that model and take ~0.9 ms a chunk to invalidate.
    if (invalRecurrent_)
      for (int c = 0; c < nCache_; ++c)
        if (!kvRow_[c]) cur[c].inval();
    pg_.infer();                                         // every output is bound
    pLogitMem_.inval();
    // Only the LAST row's logits matter — they seed the next sampled token. Copy
    // them into the decode graph's logit buffer rather than pointing at the prefill
    // one: save_state()/snapshot() serialize logitMem_ by design, so leaving
    // curLogits_ pointing elsewhere would silently snapshot the previous step's
    // logits and make a restored prefix resume from the wrong distribution.
    std::memcpy(logitMem_.p(),
                (const uint8_t*)pLogitMem_.p() + (size_t)(pLogitRows_ - 1) * pLogitStride_,
                (size_t)pLogitStride_);
    // logitMem_ is also the decode graph's OUTPUT. Left dirty in the CPU cache, these
    // lines can be written back over the logits the next step's BPU run puts there
    // (its inval() does it on an RDK S600), so that step re-reads this chunk's logits
    // and repeats its token: "TheThe image…". Whether the lines are still dirty then
    // depends on what else evicted them, so the duplicate came and went run to run.
    logitMem_.clean();
    curLogits_ = logitMem_.p();
    curLogits_valid_ = true;
    if (v < N_) dropPadRows(nxt, v);
    phase_ = !phase_;
    P_ += v;
    for (int j = 0; j < v; ++j)
      if (pos[j].max() > maxPos_) maxPos_ = pos[j].max();
  }

  // After a chunk of v < N_ real rows, each attention window reads
  //   [ ... | P_ earlier rows | v new rows | N_-v pad rows ]
  // because the graph rolled it by N_. Shift the occupied part right by N_-v so it
  // reads as a roll by v — right-aligned, which is all decode and the next chunk
  // assume. Only the P_+v occupied rows move (the rest are masked), so a short
  // conversation moves little; the window is the BPU's, hence the cache maintenance.
  void dropPadRows(std::vector<Mem>& win, int v) {
    const uint64_t d = (uint64_t)(N_ - v), T = (uint64_t)(P_ + v);
    for (int c = 0; c < nCache_; ++c) {
      const uint64_t row = kvRow_[c];
      if (!row) continue;
      const uint64_t src = ((uint64_t)CL_ - T - d) * row, len = T * row;
      win[c].flush(src, len + d * row, HB_SYS_MEM_CACHE_INVALIDATE);
      auto* base = reinterpret_cast<uint8_t*>(win[c].p());
      std::memmove(base + src + d * row, base + src, len);
      win[c].flush(src + d * row, len, HB_SYS_MEM_CACHE_CLEAN);
    }
  }

  static constexpr int kFixedIn = 4;            // x, cos, sin, mask
  // Bytes between consecutive rows of a [rows, cols] input.
  static int64_t rowStride(const hbDNNTensorProperties& p) {
    return p.stride[p.validShape.numDimensions - 2];
  }
  static int dim(const hbDNNTensorProperties& p, int idx) { return p.validShape.dimensionSize[idx]; }

  native_detail::PackedHbm packed_;              // first: released after the graphs
  native_detail::Graph g_;                       // the decode graph
  std::vector<uint64_t> inBytes_;
  uint64_t logitBytes_ = 0;
  // optional seq_len=N_ prefill graph; !ph_ means chunk=1 as before
  native_detail::Graph pg_;
  bool ph_ = false;
  bool invalRecurrent_ = false;   // libdnn: invalidate the recurrent caches before a chunk
  std::vector<Mem> pFixedMem_;
  Mem pLogitMem_;
  int64_t pLogitStride_ = 0;
  int pLogitRows_ = 1;
  int N_ = 0;
  bool pads_ = false;   // the package declares its prefill graph gates pads (set_prefill_pads)
  // Measured on S100P, Qwen3.5-0.8B ctx4k: a padded chunk costs ~315 ms whatever it holds
  // and a decode step 53 ms, so stepping wins up to 6 tokens (320 ms) and padding from 7.
  // The ratio differs per build (2B/4B: ~5), hence model.json's prefill_min_tail.
  int minTail_ = 7;
  std::string decodeName_;
  std::vector<uint64_t> kvRow_;   // per cache: bytes/position if window-indexed, else 0
  std::vector<Mem> fixedMem_, bufA_, bufB_;
  Mem logitMem_;
  std::vector<__fp16> emb_;
  std::vector<double> inv_;
  int H_ = 0, ROT_ = 0, nHead_ = 0, CL_ = 0, nCache_ = 0, vocab_ = 0, logitType_ = 0;
  float logitScale_ = 1.0f;
  double theta_ = 1e7;
  std::vector<uint8_t> sec_;      // per rope frequency: which of (t,h,w) it reads
  int P_ = 0, maxPos_ = -1;
  std::chrono::steady_clock::time_point tTurn_{};
  bool turnMarked_ = false;
  double accPrep_ = 0, accInfer_ = 0, accSample_ = 0;   // ms, reset per generate()
  bool phase_ = false, curLogits_valid_ = false;
  void* curLogits_ = nullptr;
  static constexpr int32_t kStateMagic = 0x424C4B4A;   // "BLKJ" — hybrid prompt-cache tag
  // Bumped from "BLKH" when K/V trimming changed the payload, then to "BLKJ" when
  // maxPos_ joined the header. A restored VLM context has maxPos_ != P_-1 (an image
  // occupies 196 slots but advances rope by only 14), so deriving it would silently
  // mis-position every token after a restore. Old blobs are rejected, not misread.
  HybridStats stats_;
  std::vector<TokenLogprobs> logprobs_;    // last generate()'s, when asked for
};

}  // namespace bllm
