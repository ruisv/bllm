// bllm::NativeEngine — the self-built autoregressive LLM engine that drives a
// compiled `.hbm` (prefill + decode dual-graph) directly on a BPU graph runtime (bpurt, or
// libdnn where bpurt refuses the file; see native_detail::Runtime), WITHOUT libxlm.
// Header-only so the CLI (examples/selfengine) and the Python binding
// (python/_bllm_native) share one implementation.
//
// Stateful: the KV cache lives in the decode graph's input buffers and persists
// across feed()/generate(), giving multi-turn chat + chunked prefill. Every model
// shape is introspected from the graph (model-agnostic).
//
// Three graph contracts are supported. The official LLM 2.0 one is recognised by its
// tensor NAMES; the two older ones carry placeholder names and are told apart by how
// many non-cache inputs the decode graph has (the cache count follows from the
// output count):
//
//   TokenInput (3): [token_id, position, mask]     — Qwen2.5 / DeepSeek / Qwen3 / …
//                   ids in, the graph embeds and ropes internally.
//   EmbedInput (4): [embedding, mask, cos, sin]    — Qwen2.5-Omni text tower.
//                   the HOST embeds (EmbedTable) and computes rope. That seam is
//                   what makes VLM possible: vision/audio rows are spliced into
//                   the embedding stream, and mrope 3-D positions are ours to pick.
//   EmbedPos   (3): [input_embeddings, position_ids, attention_mask]
//                   — official D-Robotics LLM 2.0 packages. The host embeds (an fp16
//                   `*_embed_tokens.bin`), the graph ropes from int32 positions
//                   ([1,T] text; three mrope rows, [3,1,T] or [1,3,T]). Same count as
//                   TokenInput, which is why the names decide. A VLM prefill graph may
//                   carry extra inputs between the fixed three and the caches (Qwen3-VL's
//                   DeepStack features): a VLM fills them at its image positions
//                   (PrefillExtras), text leaves them zero, i.e. "no injection".
//
// All three share the same KV contract: each layer's whole window goes in, the graph
// shifts it left by the chunk and returns ONLY the new rows — which is what lets the
// ring below stay zero-copy.
//
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "bllm/native_graph.h"     // native_detail: PackedHbm / Mem / Graph / BpuSched
#include "bllm/native_sampler.h"   // bllm::NativeSamplingParams + bllm::Sampler

namespace bllm {

// NativeSamplingParams now lives in native_sampler.h (shared with bllm::Sampler).

struct NativeStats { double ttft_ms = 0, decode_tps = 0; int ntok = 0; };

// Rows a VLM prefill graph adds into its hidden states on top of the embeddings —
// Qwen3-VL's DeepStack features, one row per extra prefill input for each image token.
// `slot[i]` is token i's index into `rows` (n_extra × hidden floats per slot), or -1 for
// a token that adds nothing (text). The decode graph takes no such inputs, so a token
// that carries rows is always prefilled, never decoded.
struct PrefillExtras {
  const float* rows = nullptr;
  const int* slot = nullptr;
};

class NativeEngine {
 public:
  enum class InputMode { Token, Embed, EmbedPos };

  // A prefill/decode graph pair, by name inside the .hbm.
  struct Graphs { const char* prefill; const char* decode; };

  explicit NativeEngine(const std::string& hbm,
                        const char* prefill_name = "prefill",
                        const char* decode_name = "decode")
      : NativeEngine(hbm, std::vector<Graphs>{{prefill_name, decode_name}}) {}

  // Drive the first pair in `pairs` that the .hbm carries both graphs of — for a caller
  // that takes any dense text tower: our own and the official LLM 2.0 graphs are
  // prefill/decode, Qwen2.5-Omni's text tower is text_model_prefill/text_model_decode.
  NativeEngine(const std::string& hbm, const std::vector<Graphs>& pairs) {
    packed_.load({hbm});
    // Fail with a HINT, not a cryptic "Model not exists: prefill". The most common
    // mistake is pointing this DENSE engine at a HYBRID (Qwen3.5 Gated-DeltaNet/SSM)
    // .hbm, whose graph is named "qwen35" (no prefill/decode) and which also needs a
    // host embed table — so the dense prefill/decode lookup below would abort deep in
    // the DNN layer with no guidance. Check the graph names first and say what to use.
    const Graphs* use = nullptr;
    {
      const std::vector<std::string> names = packed_.graphNames();
      auto has = [&names](const char* n) {
        return std::find(names.begin(), names.end(), n) != names.end();
      };
      for (const Graphs& g : pairs)
        if (has(g.prefill) && has(g.decode)) { use = &g; break; }
      if (!use) {
        std::string want, avail;
        for (const Graphs& g : pairs)
          want += (want.empty() ? "'" : " or '") + std::string(g.prefill) + "'/'" + g.decode + "'";
        for (const std::string& n : names) avail += (avail.empty() ? "" : ", ") + n;
        throw std::runtime_error(
            "[native] this .hbm has no dense " + want + " graphs (found: [" + avail + "]).\n"
            "  NativeEngine / bllm_selfengine drives DENSE models only.\n"
            "  For a hybrid Qwen3.5 (Gated-DeltaNet/SSM) model use the hybrid path:\n"
            "    bllm_qwen35 --hbm <model>.hbm --embed <embed_tokens>.bin --ids \"..\"\n"
            "  or, simplest, bllm.load(<model_dir>) which auto-routes by arch.");
      }
    }
    prefill_.init(packed_, use->prefill);
    decode_.init(packed_, use->decode);

    // outputs are [logits] + K[L] + V[L]; inputs are [fixed…] + K[L] + V[L].
    nLayers_ = (decode_.outCount() - 1) / 2;
    const int nFixed = decode_.inCount() - 2 * nLayers_;
    const bool named2 = decode_.inCount() >= 3 && decode_.inName(0) == "input_embeddings" &&
                        decode_.inName(1) == "position_ids" &&
                        decode_.inName(2) == "attention_mask";
    if (named2) {
      if (nFixed != 3)
        throw std::runtime_error("[native] LLM 2.0 decode graph with " + std::to_string(nFixed) +
                                 " non-cache inputs (expected 3)");
      if (prefill_.inName(0) != "input_embeddings" || prefill_.inName(1) != "position_ids" ||
          prefill_.inName(2) != "attention_mask")
        throw std::runtime_error("[native] LLM 2.0 decode graph paired with a prefill graph "
                                 "of a different contract (inputs: " + prefill_.inName(0) +
                                 ", " + prefill_.inName(1) + ", " + prefill_.inName(2) + ")");
      mode_ = InputMode::EmbedPos;
    } else if (nFixed == 3) mode_ = InputMode::Token;
    else if (nFixed == 4) mode_ = InputMode::Embed;
    else throw std::runtime_error("[native] unsupported graph: " + std::to_string(nFixed) +
                                  " non-cache inputs (expected 3 or 4)");
    base_ = nFixed;
    vInBase_ = base_ + nLayers_;
    vOutBase_ = 1 + nLayers_;
    // The prefill graph may carry inputs the decode graph does not (Qwen3-VL's
    // deepstack features sit between the fixed inputs and the caches), so its cache
    // inputs are located from ITS count, not the decode graph's.
    pBase_ = prefill_.inCount() - 2 * nLayers_;
    pvInBase_ = pBase_ + nLayers_;
    if (pBase_ < base_)
      throw std::runtime_error("[native] prefill graph has fewer non-cache inputs (" +
                               std::to_string(pBase_) + ") than decode (" +
                               std::to_string(base_) + ")");
    // Extras zeroed once: text-only use never writes them, and zero is a no-op add.
    for (int i = base_; i < pBase_; ++i) {
      std::memset(prefill_.inPtr(i), 0, (size_t)prefill_.inBytes(i));
      prefill_.inClean(i);
    }

    // KV cache is [.., cache_len, n_kv, head_dim] — dense graphs emit it 3-D,
    // the Omni text graph 4-D (leading batch), so index from the back.
    const auto& ks = decode_.inShape(base_);
    const int knd = ks.numDimensions;
    cacheLen_ = ks.dimensionSize[knd - 3]; nKV_ = ks.dimensionSize[knd - 2]; headDim_ = ks.dimensionSize[knd - 1];
    rowK_ = (size_t)nKV_ * headDim_ * native_detail::elemSize(decode_.inType(base_));
    rowV_ = (size_t)nKV_ * headDim_ * native_detail::elemSize(decode_.inType(vInBase_));
    // Both graphs read the same ring (loadPrefillCaches), so their caches must agree.
    {
      const auto& pk = prefill_.inShape(pBase_);
      if (prefill_.inType(pBase_) != decode_.inType(base_) ||
          prefill_.inType(pvInBase_) != decode_.inType(vInBase_) ||
          pk.dimensionSize[pk.numDimensions - 3] != cacheLen_ ||
          prefill_.inStride(pBase_, pk.numDimensions - 3) != (int64_t)rowK_)
        throw std::runtime_error("[native] prefill and decode KV caches differ in type or layout");
    }

    const auto& ls = decode_.outShape(0);
    vocab_ = ls.dimensionSize[ls.numDimensions - 1];
    // Row pitch of the PREFILL logits [.., chunk, vocab], in int16 elements — read off
    // the tensor (resolved strides) rather than assumed to be vocab padded to kAlign.
    {
      const auto& lp = prefill_.outShape(0);
      logitStride_ = lp.numDimensions >= 2
          ? (int)(prefill_.outStride(0, lp.numDimensions - 2) / 2)
          : (int)(native_detail::alignUp((int64_t)vocab_ * 2, native_detail::kAlign) / 2);
    }
    logitScale_ = decode_.outScale(0);

    const auto& ps = prefill_.inShape(0);
    if (mode_ == InputMode::Token) {
      chunk_ = ps.dimensionSize[ps.numDimensions - 1];
    } else if (mode_ == InputMode::EmbedPos) {
      chunk_ = ps.dimensionSize[ps.numDimensions - 2];
      hidden_ = ps.dimensionSize[ps.numDimensions - 1];
      const auto& ds = decode_.inShape(0);
      if (ds.dimensionSize[ds.numDimensions - 1] != hidden_)
        throw std::runtime_error("[native] prefill/decode embedding widths differ");
      // Each graph quantises its own input; the official packages share one scale,
      // but nothing promises that, so keep both.
      embInvScale_ = 1.0f / decode_.inScale(0);
      pEmbInvScale_ = 1.0f / prefill_.inScale(0);
      embScale_ = decode_.inScale(0);              // EmbedPos quantises by DIVISION
      pEmbScale_ = prefill_.inScale(0);            // (see native_detail::quantS16Div)
      // position_ids: [1,T] for plain rope; three (t,h,w) rows for mrope, laid out
      // [3,1,T] by Qwen3-VL and [1,3,T] by Qwen2.5-VL — so count rows, not dim 0. Each
      // graph has its own: Qwen2.5-VL's decode graph takes a single row, which is enough
      // for text (t = h = w) but cannot place an image token (see feedEmbedsNoMark).
      posRows_ = posRowsOf(decode_);
      pPosRows_ = posRowsOf(prefill_);
      if (pPosRows_ < posRows_)
        throw std::runtime_error("[native] prefill position_ids have fewer rows than decode's");
      if (decode_.inType(1) != HB_DNN_TENSOR_TYPE_S32 || prefill_.inType(1) != HB_DNN_TENSOR_TYPE_S32)
        throw std::runtime_error("[native] LLM 2.0 position_ids must be int32");
      if (decode_.inType(0) != HB_DNN_TENSOR_TYPE_S16 || decode_.inType(2) != HB_DNN_TENSOR_TYPE_S16)
        throw std::runtime_error("[native] LLM 2.0 embeddings/mask must be int16 (an S600 "
                                 "float-I/O package needs its own path)");
      // The masked value is the description's mask_pad_value (-32768) quantised through
      // the mask's own scale, as the official runtime writes it: -32760 at a scale of
      // 1.00026, saturated -32768 at the usual tiny ones. Both are -inf to the softmax;
      // matching it keeps our input byte-identical to theirs.
      maskOff_ = native_detail::quantS16Div(-32768.0f, decode_.inScale(2));
      pMaskOff_ = native_detail::quantS16Div(-32768.0f, prefill_.inScale(2));
      for (int i = base_; i < pBase_; ++i) {             // DeepStack: [1, chunk, hidden] s16
        const auto& xs = prefill_.inShape(i);
        if (prefill_.inType(i) != HB_DNN_TENSOR_TYPE_S16 || xs.numDimensions < 2 ||
            xs.dimensionSize[xs.numDimensions - 2] != chunk_ ||
            xs.dimensionSize[xs.numDimensions - 1] != hidden_)
          throw std::runtime_error("[native] extra prefill input '" + prefill_.inName(i) +
                                   "' is not an int16 [chunk, hidden] map");
        xScale_.push_back(prefill_.inScale(i));
      }
      rowBuf_.resize(hidden_);
    } else {
      chunk_ = ps.dimensionSize[ps.numDimensions - 2];
      hidden_ = ps.dimensionSize[ps.numDimensions - 1];
      rot_ = decode_.inShape(3).dimensionSize[decode_.inShape(3).numDimensions - 1];
      embInvScale_ = 1.0f / decode_.inScale(0);
      ropeInvScale_ = 1.0f / decode_.inScale(2);
      rowBuf_.resize(hidden_);
      set_rope(1e6, {16, 24, 24});  // Qwen2.5-Omni defaults; override via set_rope()
    }

    // Zero-copy KV: hold each layer's cache in a ring longer than the window, so a
    // decode step just slides the window one row and lets the BPU write the new row
    // into the freed slot. No per-token memmove, and no flush at all — the caches are
    // BPU-write then BPU-read. Compaction happens once every `slack_` tokens.
    // The ring is bound to the graphs' cache tensors before their first run, so the
    // graphs never allocate buffers of their own for them.
    slack_ = std::max(512, chunk_ + 2);
    ringRows_ = cacheLen_ + slack_;
    kRing_.resize(nLayers_); vRing_.resize(nLayers_);
    for (int l = 0; l < nLayers_; ++l) {   // +1 row of slop for tensor padding
      kRing_[l].alloc((uint64_t)(ringRows_ + 1) * rowK_, decode_.runtime());
      vRing_[l].alloc((uint64_t)(ringRows_ + 1) * rowV_, decode_.runtime());
    }
    reset();
  }
  ~NativeEngine() {
    // The graphs keep their last task handle (libdnn's TaskSlot); release those before
    // the ring they ran on — the body runs before members die.
    prefill_.drain();
    decode_.drain();
  }
  NativeEngine(const NativeEngine&) = delete;
  NativeEngine& operator=(const NativeEngine&) = delete;

  InputMode input_mode() const { return mode_; }
  // The Omni contract specifically (host rope via cos/sin) — what DenseTextEngine drives.
  bool embed_input() const { return mode_ == InputMode::Embed; }
  // Any contract where the HOST turns ids into rows: set_embedder() before feed().
  bool needs_embedder() const { return mode_ != InputMode::Token; }
  int n_layers() const { return nLayers_; }
  int n_kv() const { return nKV_; }
  int head_dim() const { return headDim_; }
  int cache_len() const { return cacheLen_; }
  int vocab() const { return vocab_; }
  int chunk() const { return chunk_; }
  int hidden() const { return hidden_; }
  int position() const { return P_; }
  // EmbedPos: rows of the prefill graph's position_ids — 1 (rope) or 3 (mrope t,h,w).
  int pos_rows() const { return pPosRows_; }
  // Inputs the prefill graph takes besides the decode graph's (Qwen3-VL: 3 DeepStack maps).
  int prefill_extras() const { return pBase_ - base_; }
  // EmbedPos: the scales the prefill graph quantises its embeddings / extra maps with.
  float prefill_embed_scale() const { return pEmbScale_; }
  const std::vector<float>& prefill_extra_scales() const { return xScale_; }
  // Next plain-rope position (one past the largest mrope coordinate seen).
  int next_pos() const { return maxPos_ + 1; }
  // Tokens that still fit. The KV window IS the context: these graphs are compiled
  // for full attention over cache_len slots, and rolling past it — evicting the
  // earliest tokens, which act as attention sinks — collapses the model into
  // gibberish. Measured on both the prefill and the decode-step path, byte for byte.
  // So the engine refuses to overflow rather than degrade silently.
  int context_left() const { return cacheLen_ - P_; }
  const NativeStats& last_stats() const { return stats_; }

  // Per-token logprobs for the last generate(), one entry per generated token, in order.
  // Empty unless that generate() ran with params.logprobs >= 0.
  const std::vector<TokenLogprobs>& last_logprobs() const { return logprobs_; }

  // How this engine's BPU tasks are queued. Default: lowest priority, any core, so a
  // co-resident vision pipeline wins the queue. See native_detail::BpuSched — priority
  // orders the queue but does not preempt a running graph.
  void set_sched(const native_detail::BpuSched& s) { prefill_.sched = s; decode_.sched = s; }
  const native_detail::BpuSched& sched() const { return decode_.sched; }
  // The runtime both graphs run on (they share the KV ring, so always the same one).
  native_detail::Runtime runtime() const { return decode_.runtime(); }

  // Embed / EmbedPos only: how the engine turns a sampled token id back into a hidden
  // row (normally EmbedTable::lookup). Required before feed()/generate().
  void set_embedder(std::function<void(int, float*)> fn) { embedder_ = std::move(fn); }

  // Embed-mode only: rope base + mrope section split (sums to rot/2; empty = plain).
  // `interleaved` picks Qwen3.5's [THWTHW...] layout over Omni's contiguous runs —
  // see native_detail::mropeAxisMap.
  void set_rope(double theta, std::vector<int> mrope_section, bool interleaved = false) {
    inv_.resize(rot_ / 2);
    for (int i = 0; i < rot_ / 2; ++i) inv_[i] = std::pow(theta, -(double)(2 * i) / rot_);
    sec_ = native_detail::mropeAxisMap(rot_ / 2, mrope_section, interleaved);
  }

  void reset() {
    W_ = 0;
    for (int l = 0; l < nLayers_; ++l) {
      std::memset(kRing_[l].p(), 0, (size_t)cacheLen_ * rowK_);
      kRing_[l].flush(0, (uint64_t)cacheLen_ * rowK_, HB_SYS_MEM_CACHE_CLEAN);
      std::memset(vRing_[l].p(), 0, (size_t)cacheLen_ * rowV_);
      vRing_[l].flush(0, (uint64_t)cacheLen_ * rowV_, HB_SYS_MEM_CACHE_CLEAN);
    }
    P_ = 0; maxPos_ = -1; curLogits_ = nullptr;
  }

  // Save/restore the conversation's KV state to a file — libxlm's path_prompt_cache. A long
  // shared prefix can be fed once, saved, and reloaded to skip re-prefill. The exact last
  // logits are saved too, so generate() resumes bit-identically. Bound to this model's
  // shape (rejected on load if it differs) and to a context within the window (P_ <=
  // cache_len). Not for the sliding-window regime.
  void save_state(const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("[native] cannot write state: " + path);
    writeState(f);
    if (!f) throw std::runtime_error("[native] failed writing state: " + path);
  }
  void load_state(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("[native] cannot read state: " + path);
    readState(f);
  }
  // In-memory snapshot of the current context — same payload as save_state, as a byte blob.
  // Backs the cheap prefix-reuse path (snapshot a prefilled prefix once, restore before each
  // query) without a temp file.
  std::string snapshot() const {
    std::ostringstream os(std::ios::binary);
    const_cast<NativeEngine*>(this)->writeState(os);
    return os.str();
  }
  void restore(const std::string& blob) {
    std::istringstream is(blob, std::ios::binary);
    readState(is);
  }

 private:
  void writeState(std::ostream& f) {
    if (!curLogits_) throw std::runtime_error("[native] no state to save — feed a prompt first");
    // Either embed contract is fine: the only position state is maxPos_, which travels in
    // the header — EmbedPos hands positions to the graph, Embed (Omni) recomputes its
    // host rope from them.
    if (P_ > cacheLen_) throw std::runtime_error("[native] cannot snapshot a context past cache_len");
    const int32_t hdr[] = {kStateMagic, nLayers_, (int32_t)rowK_, (int32_t)rowV_, vocab_,
                           cacheLen_, P_, maxPos_};
    f.write((const char*)hdr, sizeof(hdr));
    const int D = filled();
    for (int l = 0; l < nLayers_; ++l) {
      kRing_[l].flush((uint64_t)(W_ + cacheLen_ - D) * rowK_, (uint64_t)D * rowK_, HB_SYS_MEM_CACHE_INVALIDATE);
      f.write((const char*)kRow(l, W_ + cacheLen_ - D), (size_t)D * rowK_);
      vRing_[l].flush((uint64_t)(W_ + cacheLen_ - D) * rowV_, (uint64_t)D * rowV_, HB_SYS_MEM_CACHE_INVALIDATE);
      f.write((const char*)vRow(l, W_ + cacheLen_ - D), (size_t)D * rowV_);
    }
    f.write((const char*)curLogits_, (size_t)vocab_ * sizeof(int16_t));
  }
  void readState(std::istream& f) {
    int32_t hdr[8];
    f.read((char*)hdr, sizeof(hdr));
    if (!f || hdr[0] != kStateMagic || hdr[1] != nLayers_ || hdr[2] != (int32_t)rowK_ ||
        hdr[3] != (int32_t)rowV_ || hdr[4] != vocab_ || hdr[5] != cacheLen_)
      throw std::runtime_error("[native] state does not match this model");
    const int savedP = hdr[6], savedMax = hdr[7], D = savedP;   // P_ <= cache_len at save
    reset();
    for (int l = 0; l < nLayers_; ++l) {
      f.read((char*)kRow(l, cacheLen_ - D), (size_t)D * rowK_);
      kRing_[l].flush((uint64_t)(cacheLen_ - D) * rowK_, (uint64_t)D * rowK_, HB_SYS_MEM_CACHE_CLEAN);
      f.read((char*)vRow(l, cacheLen_ - D), (size_t)D * rowV_);
      vRing_[l].flush((uint64_t)(cacheLen_ - D) * rowV_, (uint64_t)D * rowV_, HB_SYS_MEM_CACHE_CLEAN);
    }
    savedLogits_.resize(vocab_);
    f.read((char*)savedLogits_.data(), (size_t)vocab_ * sizeof(int16_t));
    if (!f) throw std::runtime_error("[native] truncated / corrupt state");
    P_ = savedP; maxPos_ = savedMax; W_ = 0;
    curLogits_ = savedLogits_.data();      // generate() reads this until the first decode step
  }

 public:

  // Start the clock for the next reply's TTFT. feed() does this automatically;
  // call it earlier when work precedes the feed (e.g. a VLM's vision encode).
  void mark_turn_start() { tTurn_ = std::chrono::steady_clock::now(); }

  // ingest tokens (prompt or a new conversation turn) into the cache.
  void feed(const std::vector<int>& ids) {
    mark_turn_start();
    checkRoom((int)ids.size());
    if (mode_ != InputMode::Token) {
      if (!embedder_) throw std::runtime_error("[native] embed-mode feed() needs set_embedder()");
      std::vector<float> rows((size_t)ids.size() * hidden_);
      for (size_t i = 0; i < ids.size(); ++i) embedder_((int)ids[i], rows.data() + i * hidden_);
      feedEmbedsNoMark(rows.data(), (int)ids.size(), nullptr);
      return;
    }
    int i = 0, n = (int)ids.size();
    while (i < n) {
      const int left = n - i;
      if (!prefillWorthwhile(left)) break;
      const int cl = std::min(left, chunk_);
      prefillTokens(ids.data() + i, cl);
      i += cl;
    }
    for (; i < n; ++i) decodeStepToken(ids[i]);
  }

  // Embed-mode: ingest `n` hidden rows (n*hidden floats). `pos` may be null, in
  // which case positions continue sequentially from the current maximum. Does NOT
  // reset the TTFT clock — a VLM marks the turn before encoding its media.
  void feed_embeds(const float* rows, int n, const Pos3* pos,
                   const PrefillExtras* extras = nullptr) {
    checkRoom(n);
    feedEmbedsNoMark(rows, n, pos, extras);
  }

  // Teacher-forced perplexity of `tokens` on a FRESH context (this reset()s the session):
  // exp( mean over i of -log p(token_i | token_<i) ). libxlm's xlm_ppl equivalent.
  // Per-position log-probs need the decode graph one token at a time (prefill only yields
  // the last position's logits), so this costs ~N decode steps.
  double perplexity(const std::vector<int>& tokens) {
    const int N = (int)tokens.size();
    if (N < 2) throw std::runtime_error("[native] perplexity needs >= 2 tokens");
    checkRoom(N);
    reset();
    double lp = 0.0;
    int count = 0;
    decodeStepToken(tokens[0]);                      // curLogits_ now predicts token 1
    for (int i = 1; i < N && curLogits_ && P_ < cacheLen_; ++i) {
      lp += logProbOfNext(tokens[i]);
      ++count;
      if (i + 1 < N) decodeStepToken(tokens[i]);
    }
    return count > 0 ? std::exp(-lp / count) : 0.0;
  }

  // sample up to p.max_new tokens; stop on eos; call on_token(id) per token. on_token may
  // return true to stop after that token (e.g. a session-level stop string matched) —
  // this breaks before the next decode step, so nothing is generated past the stop.
  std::vector<int> generate(const NativeSamplingParams& p,
                            const std::function<bool(int)>& on_token = {}) {
    Sampler s(p);
    // Reads the CURRENT logits each call — decodeStepToken advances curLogits_ per step.
    auto logit = [this](int i) { return curLogits_[i] * logitScale_; };
    std::unordered_set<int> eos(p.eos.begin(), p.eos.end());
    std::vector<int> gen;
    logprobs_.clear();
    using clk = std::chrono::steady_clock;
    // TTFT is measured from the start of the turn (prefill, and any vision encode
    // the caller marked), not from the first sample — the logits already exist here.
    clk::time_point tFirst;
    // Stop at the window rather than evict — see context_left().
    for (int step = 0; step < p.max_new && curLogits_ && P_ < cacheLen_; ++step) {
      int tok = s.pick(logit, vocab_);
      if (tok < 0) break;                 // a constraint (grammar) has nothing left to allow
      if (eos.count(tok)) break;
      if (gen.empty()) { tFirst = clk::now(); stats_.ttft_ms = std::chrono::duration<double>(tFirst - tTurn_).count() * 1000.0; }
      gen.push_back(tok);
      // Report against the logits this token came out of, before the step advances them.
      if (p.logprobs >= 0) logprobs_.push_back(computeLogprobs(logit, vocab_, tok, p.logprobs));
      const bool stop = on_token && on_token(tok);
      if (stop) break;                          // skip the next decode step we won't use
      s.record(tok);
      decodeStepToken(tok);
    }
    stats_.ntok = (int)gen.size();
    const double tail = gen.empty() ? 0.0 : std::chrono::duration<double>(clk::now() - tFirst).count();
    stats_.decode_tps = (stats_.ntok > 1 && tail > 0) ? (stats_.ntok - 1) / tail : 0.0;
    if (gen.empty()) stats_.ttft_ms = 0.0;
    return gen;
  }

 private:
  // log p(tok) under a softmax over the FULL vocab of the current logits (exact
  // normaliser: logit[tok] - logsumexp(all logits)). Both in the dequantised domain.
  double logProbOfNext(int tok) const {
    double m = curLogits_[0] * (double)logitScale_;
    for (int v = 1; v < vocab_; ++v) {
      const double x = curLogits_[v] * (double)logitScale_;
      if (x > m) m = x;
    }
    double se = 0.0;
    for (int v = 0; v < vocab_; ++v) se += std::exp(curLogits_[v] * (double)logitScale_ - m);
    return curLogits_[tok] * (double)logitScale_ - (m + std::log(se));
  }

  using Mem = native_detail::Mem;

  void checkRoom(int n) const {
    if (n > context_left())
      throw std::runtime_error("[native] context overflow: " + std::to_string(n) +
                               " tokens do not fit in the remaining " + std::to_string(context_left()) +
                               " of " + std::to_string(cacheLen_) +
                               " cache slots. reset(), shorten the turn, or use a longer-context build.");
  }

  uint8_t* kRow(int l, int row) { return (uint8_t*)kRing_[l].p() + (size_t)row * rowK_; }
  uint8_t* vRow(int l, int row) { return (uint8_t*)vRing_[l].p() + (size_t)row * rowV_; }
  int filled() const { return std::min(P_, cacheLen_); }   // valid rows inside the window

  // Bind the decode graph at the current window: caches in at row W_, and the step's
  // new KV out straight into row W_+cacheLen_ — which is the last row of the window
  // one slide later. The CPU never touches them, so nothing needs flushing.
  void bindDecodeCaches() {
    for (int l = 0; l < nLayers_; ++l) {
      decode_.bindIn(base_ + l, kRing_[l], (uint64_t)W_ * rowK_);
      decode_.bindIn(vInBase_ + l, vRing_[l], (uint64_t)W_ * rowV_);
      decode_.bindOut(1 + l, kRing_[l], (uint64_t)(W_ + cacheLen_) * rowK_);
      decode_.bindOut(vOutBase_ + l, vRing_[l], (uint64_t)(W_ + cacheLen_) * rowV_);
    }
  }

  // Slide the ring back to the start once it runs out of room (every `slack_` tokens).
  void ensureRingRoom(int rows) {
    if (W_ + cacheLen_ + rows <= ringRows_) return;
    const int D = filled();
    for (int l = 0; l < nLayers_; ++l) {
      kRing_[l].flush((uint64_t)(W_ + cacheLen_ - D) * rowK_, (uint64_t)D * rowK_, HB_SYS_MEM_CACHE_INVALIDATE);
      std::memmove(kRow(l, cacheLen_ - D), kRow(l, W_ + cacheLen_ - D), (size_t)D * rowK_);
      kRing_[l].flush((uint64_t)(cacheLen_ - D) * rowK_, (uint64_t)D * rowK_, HB_SYS_MEM_CACHE_CLEAN);
      vRing_[l].flush((uint64_t)(W_ + cacheLen_ - D) * rowV_, (uint64_t)D * rowV_, HB_SYS_MEM_CACHE_INVALIDATE);
      std::memmove(vRow(l, cacheLen_ - D), vRow(l, W_ + cacheLen_ - D), (size_t)D * rowV_);
      vRing_[l].flush((uint64_t)(cacheLen_ - D) * rowV_, (uint64_t)D * rowV_, HB_SYS_MEM_CACHE_CLEAN);
    }
    W_ = 0;
  }

  // A prefill pass costs a whole static chunk of compute, so it only beats
  // decode-stepping once enough tokens are left to amortize it. The crossover is
  // (prefill pass) / (decode step), which is stable across models because both are a
  // single BPU graph invocation — measured on an S100P:
  //
  //   qwen2.5-1.5b   prefill 135.2 ms   decode 46.1 ms   -> 2.93 tokens
  //   phi-4-mini     prefill 351.6 ms   decode 106.2 ms  -> 3.31 tokens
  //
  // 4 rather than 3, so the widest measured crossover (3.31) still comes out ahead.
  // This was 16, which made a 15-token turn cost 676 ms instead of 134 ms — short
  // follow-ups ("go on", "why?") are exactly the common case it punished.
  //
  // NOTE: changing this changes SEGMENTATION, and prefill and decode are not
  // numerically identical under int8, so it changes replies for runs of 4..15 tokens.
  // It does NOT affect the prefix cache's alignment rule: feed()'s chunk boundaries
  // depend only on how many tokens remain, so they stay at multiples of chunk_.
  static constexpr int kPrefillMinTokens = 4;
  bool prefillWorthwhile(int left) const {
    return left >= kPrefillMinTokens && P_ + chunk_ <= cacheLen_;
  }

  // Like decode (which shifts its window left by one and appends the new row), the
  // prefill graph shifts its input window left by a whole chunk and writes the chunk's
  // KV into the freed tail. So its cache inputs take the SAME right-aligned window the
  // decode graph reads — and are bound to the ring exactly as decode's are, nothing
  // copied. (This used to zero the graph's own 2048-row buffers and copy the cached rows
  // in, every chunk: 226 MB of memset + cache clean for a 36-layer model, ~20 ms of TTFT.)
  // The slots left of the cached rows are masked; they hold zeros (reset) or older KV,
  // as they do for decode.
  void loadPrefillCaches() {
    for (int l = 0; l < nLayers_; ++l) {
      prefill_.bindIn(pBase_ + l, kRing_[l], (uint64_t)W_ * rowK_);
      prefill_.bindIn(pvInBase_ + l, vRing_[l], (uint64_t)W_ * rowV_);
    }
  }

  // Append the chunk's `cl` new KV rows just past the window, then slide by cl — the
  // cached rows keep their addresses, so there is nothing to move.
  void appendPrefill(int cl) {
    curLogits_ = (int16_t*)prefill_.outPtr(0) + (size_t)(cl - 1) * logitStride_;
    for (int l = 0; l < nLayers_; ++l) {
      std::memcpy(kRow(l, W_ + cacheLen_), prefill_.outPtr(1 + l), (size_t)cl * rowK_);
      kRing_[l].flush((uint64_t)(W_ + cacheLen_) * rowK_, (uint64_t)cl * rowK_, HB_SYS_MEM_CACHE_CLEAN);
      std::memcpy(vRow(l, W_ + cacheLen_), prefill_.outPtr(vOutBase_ + l), (size_t)cl * rowV_);
      vRing_[l].flush((uint64_t)(W_ + cacheLen_) * rowV_, (uint64_t)cl * rowV_, HB_SYS_MEM_CACHE_CLEAN);
    }
    W_ += cl;
    P_ += cl;
  }

  // ── token-input graphs ─────────────────────────────────────────────────────
  void decodeStepToken(int token) {
    if (mode_ != InputMode::Token) {
      if (!embedder_) throw std::runtime_error("[native] embed-mode decode needs set_embedder()");
      embedder_(token, rowBuf_.data());
      decodeStepEmbed(rowBuf_.data(), Pos3::scalar(maxPos_ + 1));
      return;
    }
    *(int32_t*)decode_.inPtr(0) = token; decode_.inClean(0);
    *(int32_t*)decode_.inPtr(1) = P_;    decode_.inClean(1);
    writeDecodeMask((int16_t*)decode_.inPtr(2));
    decode_.inClean(2);
    ensureRingRoom(1);
    bindDecodeCaches();
    decode_.infer();
    curLogits_ = (int16_t*)decode_.outPtr(0);
    ++W_; ++P_;
  }

  void prefillTokens(const int* ids, int cl) {
    ensureRingRoom(cl);
    auto* tk = (int32_t*)prefill_.inPtr(0);
    std::memset(tk, 0, chunk_ * sizeof(int32_t));
    for (int i = 0; i < cl; ++i) tk[i] = ids[i];
    prefill_.inClean(0);
    auto* pos = (int32_t*)prefill_.inPtr(1);
    for (int i = 0; i < chunk_; ++i) pos[i] = P_ + i;
    prefill_.inClean(1);
    writePrefillMask((int16_t*)prefill_.inPtr(2));
    prefill_.inClean(2);
    loadPrefillCaches();
    prefill_.infer();
    const int p0 = P_;
    appendPrefill(cl);
    maxPos_ = p0 + cl - 1;
  }

  // ── embed-input graphs (host embedding + host rope) ────────────────────────
  void writeRope(int16_t* cs, int16_t* sn, Pos3 p) const {
    const int half = rot_ / 2;
    const int32_t pv[3] = {p.t, p.h, p.w};
    for (int i = 0; i < half; ++i) {
      const double ang = (double)pv[sec_[i]] * inv_[i];
      const int16_t c = native_detail::quantS16((float)std::cos(ang), ropeInvScale_);
      const int16_t s = native_detail::quantS16((float)std::sin(ang), ropeInvScale_);
      cs[i] = cs[i + half] = c;
      sn[i] = sn[i + half] = s;
    }
  }
  void quantRow(const float* src, int16_t* dst) const {
    if (mode_ == InputMode::EmbedPos) quantRowDiv(src, dst, embScale_);
    else quantRow(src, dst, embInvScale_);
  }
  void quantRow(const float* src, int16_t* dst, float inv) const {
    for (int i = 0; i < hidden_; ++i) dst[i] = native_detail::quantS16(src[i], inv);
  }
  // EmbedPos: bit-identical to the official runtime's input (checked against its own
  // tensor dump), which multiplying by the reciprocal is not.
  void quantRowDiv(const float* src, int16_t* dst, float scale) const {
    for (int i = 0; i < hidden_; ++i) dst[i] = native_detail::quantS16Div(src[i], scale);
  }

  // EmbedPos: positions for `n` tokens into a [1,T], [3,1,T] or [1,3,T] int32 tensor.
  // Rows past `n` (a short prefill chunk) are 0, as the official runtime writes them:
  // masked out anyway, always in range of any rope table, and byte-identical to its input.
  static int posRowsOf(const native_detail::Graph& g) {
    const auto& qs = g.inShape(1);
    int rows = 1;
    for (int d = 0; d + 1 < qs.numDimensions; ++d) rows *= qs.dimensionSize[d];
    if (rows != 1 && rows != 3)
      throw std::runtime_error("[native] position_ids with " + std::to_string(rows) +
                               " rows (expected 1 or 3)");
    return rows;
  }
  void writePositions(native_detail::Graph& g, const Pos3* pos, int n, int width) {
    const int rows = &g == &decode_ ? posRows_ : pPosRows_;
    auto* base = (uint8_t*)g.inPtr(1);
    int64_t rowPitch = 0;                          // stride of the axis holding the 3 rows
    const auto& qs = g.inShape(1);
    for (int d = 0; d + 1 < qs.numDimensions; ++d)
      if (rows > 1 && qs.dimensionSize[d] == rows) rowPitch = g.inStride(1, d);
    for (int r = 0; r < rows; ++r) {
      auto* dst = (int32_t*)(base + r * rowPitch);
      for (int i = 0; i < width; ++i)
        dst[i] = i >= n ? 0 : (rows == 1 || r == 0) ? pos[i].t : (r == 1 ? pos[i].h : pos[i].w);
    }
    g.inClean(1);
  }

  void decodeStepEmbed(const float* row, Pos3 pos) {
    if (mode_ == InputMode::EmbedPos) {
      quantRow(row, (int16_t*)decode_.inPtr(0)); decode_.inClean(0);
      writePositions(decode_, &pos, 1, 1);
      writeDecodeMask((int16_t*)decode_.inPtr(2)); decode_.inClean(2);
    } else {
      quantRow(row, (int16_t*)decode_.inPtr(0)); decode_.inClean(0);
      writeDecodeMask((int16_t*)decode_.inPtr(1)); decode_.inClean(1);
      writeRope((int16_t*)decode_.inPtr(2), (int16_t*)decode_.inPtr(3), pos);
      decode_.inClean(2); decode_.inClean(3);
    }
    ensureRingRoom(1);
    bindDecodeCaches();
    decode_.infer();
    curLogits_ = (int16_t*)decode_.outPtr(0);
    ++W_; ++P_;
    maxPos_ = std::max(maxPos_, pos.max());
  }

  // DeepStack inputs for one chunk: zero but at the tokens that carry rows. A text-only
  // chunk leaves them as they are — already zero unless the previous chunk had an image.
  void writeExtras(const PrefillExtras* ex, int off, int cl) {
    if (!ex && !extrasDirty_) return;
    const int nx = prefill_extras();
    for (int j = 0; j < nx; ++j) {
      const int in = base_ + j;
      const int64_t pitch = prefill_.inStride(in, prefill_.inShape(in).numDimensions - 2);
      auto* x = (uint8_t*)prefill_.inPtr(in);
      std::memset(x, 0, (size_t)chunk_ * pitch);
      if (ex)
        for (int t = 0; t < cl; ++t) {
          const int sl = ex->slot[off + t];
          if (sl >= 0)
            quantRowDiv(ex->rows + ((size_t)sl * nx + j) * hidden_, (int16_t*)(x + t * pitch),
                        xScale_[j]);
        }
      prefill_.inClean(in);
    }
    extrasDirty_ = ex != nullptr;
  }

  void prefillEmbeds(const float* rows, const Pos3* pos, int cl,
                     const PrefillExtras* ex = nullptr, int exOff = 0) {
    ensureRingRoom(cl);
    if (mode_ == InputMode::EmbedPos) {
      writeExtras(ex, exOff, cl);
      // Row pitch from the tensor, not hidden*2 — a width that is not a multiple of
      // 16 elements would otherwise land every row after the first askew.
      const int64_t pitch = prefill_.inStride(0, prefill_.inShape(0).numDimensions - 2);
      auto* x = (uint8_t*)prefill_.inPtr(0);
      std::memset(x, 0, (size_t)chunk_ * pitch);
      for (int i = 0; i < cl; ++i)
        quantRowDiv(rows + (size_t)i * hidden_, (int16_t*)(x + i * pitch), pEmbScale_);
      prefill_.inClean(0);
      writePositions(prefill_, pos, cl, chunk_);
      writePrefillMask((int16_t*)prefill_.inPtr(2));
      prefill_.inClean(2);
      loadPrefillCaches();
      prefill_.infer();
      appendPrefill(cl);
      for (int i = 0; i < cl; ++i) maxPos_ = std::max(maxPos_, pos[i].max());
      return;
    }
    auto* x = (int16_t*)prefill_.inPtr(0);
    std::memset(x, 0, (size_t)chunk_ * hidden_ * sizeof(int16_t));
    for (int i = 0; i < cl; ++i) quantRow(rows + (size_t)i * hidden_, x + (size_t)i * hidden_);
    prefill_.inClean(0);
    writePrefillMask((int16_t*)prefill_.inPtr(1));
    prefill_.inClean(1);
    auto* cs = (int16_t*)prefill_.inPtr(2);
    auto* sn = (int16_t*)prefill_.inPtr(3);
    std::memset(cs, 0, (size_t)chunk_ * rot_ * sizeof(int16_t));
    std::memset(sn, 0, (size_t)chunk_ * rot_ * sizeof(int16_t));
    for (int i = 0; i < cl; ++i) writeRope(cs + (size_t)i * rot_, sn + (size_t)i * rot_, pos[i]);
    prefill_.inClean(2); prefill_.inClean(3);
    loadPrefillCaches();
    prefill_.infer();
    appendPrefill(cl);
    for (int i = 0; i < cl; ++i) maxPos_ = std::max(maxPos_, pos[i].max());
  }

  void feedEmbedsNoMark(const float* rows, int n, const Pos3* pos,
                        const PrefillExtras* ex = nullptr) {
    if (mode_ == InputMode::Token) throw std::runtime_error("[native] feed_embeds() needs an embed-input graph");
    std::vector<Pos3> seq;
    if (!pos) {
      seq.resize(n);
      for (int i = 0; i < n; ++i) seq[i] = Pos3::scalar(maxPos_ + 1 + i);
      pos = seq.data();
    }
    // The last token only the prefill graph can take — one carrying extra rows, or one
    // whose 3-D position a single-row decode graph cannot express: everything up to it
    // goes through prefill.
    int lastEx = -1, lastMust = -1;
    if (ex) {
      if (mode_ != InputMode::EmbedPos || prefill_extras() == 0)
        throw std::runtime_error("[native] this prefill graph takes no extra (DeepStack) inputs");
      for (int k = n - 1; k >= 0 && lastEx < 0; --k) if (ex->slot[k] >= 0) lastEx = k;
    }
    lastMust = lastEx;
    if (mode_ == InputMode::EmbedPos && posRows_ < pPosRows_)
      for (int k = n - 1; k > lastMust; --k)
        if (pos[k].t != pos[k].h || pos[k].t != pos[k].w) { lastMust = k; break; }
    int i = 0;
    while (i < n) {
      const int left = n - i;
      const bool must = i <= lastMust;
      if (must && P_ + chunk_ > cacheLen_)
        throw std::runtime_error("[native] no room to prefill an image here: the prefill graph "
                                 "shifts its window by a whole chunk (" + std::to_string(chunk_) +
                                 ") and the context is at " + std::to_string(P_) + "/" +
                                 std::to_string(cacheLen_));
      if (!must && !prefillWorthwhile(left)) break;
      const int cl = std::min(left, chunk_);
      prefillEmbeds(rows + (size_t)i * hidden_, pos + i, cl, i <= lastEx ? ex : nullptr, i);
      i += cl;
    }
    for (; i < n; ++i) decodeStepEmbed(rows + (size_t)i * hidden_, pos[i]);
  }

  // ── masks (identical for both contracts) ──────────────────────────────────
  // decode: the graph shifts its input window left and appends the new row, so
  // the valid slots are the last (P+1) of the cacheLen-wide window.
  void writeDecodeMask(int16_t* mask) const {
    int lo = cacheLen_ - 1 - P_; if (lo < 0) lo = 0;
    for (int j = 0; j < cacheLen_; ++j) mask[j] = (j >= lo) ? 0 : maskOff_;
  }
  // prefill: token i lands at window slot base+i, and attends everything from the
  // start of the already-cached rows (base-P) up to itself.
  void writePrefillMask(int16_t* m) const {
    const int base = cacheLen_ - chunk_;
    int lo = base - P_; if (lo < 0) lo = 0;
    for (int i = 0; i < chunk_; ++i)
      for (int j = 0; j < cacheLen_; ++j)
        m[(size_t)i * cacheLen_ + j] = (j >= lo && j <= base + i) ? 0 : pMaskOff_;
  }

  native_detail::PackedHbm packed_;              // first: released after the graphs
  native_detail::Graph prefill_, decode_;
  std::vector<Mem> kRing_, vRing_;               // per layer, ringRows_+1 rows each
  int W_ = 0, ringRows_ = 0, slack_ = 0;         // window starts at row W_
  InputMode mode_ = InputMode::Token;
  int nLayers_ = 0, nKV_ = 0, headDim_ = 0, cacheLen_ = 0, chunk_ = 0, vocab_ = 0;
  int hidden_ = 0, rot_ = 0;
  size_t rowK_ = 0, rowV_ = 0;
  int base_ = 3, vInBase_ = 0, vOutBase_ = 0, logitStride_ = 0;
  int pBase_ = 3, pvInBase_ = 0;                 // prefill's own cache-input offsets
  int posRows_ = 1, pPosRows_ = 1;               // EmbedPos: 1 (rope) or 3 (mrope t,h,w)
  float logitScale_ = 1.0f, embInvScale_ = 1.0f, ropeInvScale_ = 1.0f;
  float pEmbInvScale_ = 1.0f;                    // EmbedPos prefill's own input scale
  float embScale_ = 1.0f, pEmbScale_ = 1.0f;     // EmbedPos: the scales themselves
  std::vector<float> xScale_;                    // extra prefill inputs' scales (DeepStack)
  int16_t maskOff_ = -32768, pMaskOff_ = -32768; // a masked slot, decode / prefill
  bool extrasDirty_ = false;                     // last prefill wrote non-zero extras
  int P_ = 0, maxPos_ = -1;
  const int16_t* curLogits_ = nullptr;
  static constexpr int32_t kStateMagic = 0x424C4B31;   // "BLK1" — prompt-cache file tag
  std::vector<int16_t> savedLogits_;                   // holds the restored last logits
  std::chrono::steady_clock::time_point tTurn_ = std::chrono::steady_clock::now();
  NativeStats stats_;
  std::vector<TokenLogprobs> logprobs_;                // last generate()'s, when asked for
  std::function<void(int, float*)> embedder_;
  std::vector<double> inv_;
  std::vector<uint8_t> sec_;
  std::vector<float> rowBuf_;
};

}  // namespace bllm
