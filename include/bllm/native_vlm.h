// bllm::NativeVlm — image+text chat on the self-built native runtime (no libxlm).
//
// This is the multimodal sibling of bllm::NativeLlm. It loads a model directory
// (model.json with a `visual` tower: arch "omni", "hybrid", or "dense" for an official
// LLM 2.0 VLM package) holding a text tower, a vision tower and the host embedding
// table, and answers a turn of text + images:
//
//   bllm::NativeVlm vlm("/models/qwen2.5-omni-3b");
//   std::string a = vlm.chat("这张图里有什么?", {img}, 256, [](auto s){ std::cout << s; });
//
// How multimodality actually works here: the text tower's graph takes an input
// EMBEDDING (not a token id) and host-supplied rope cos/sin. So the session
//   1. tokenizes the ChatML turn and embeds each token on the host (EmbedTable),
//   2. runs the vision tower and splices its rows into that same stream where the
//      image sits — HF's <|IMAGE|> placeholders are never needed,
//   3. assigns 3-D mrope positions — scalar for text, (t, t+row, t+col) for image
//      patches — and feeds the whole stream to prefill/decode.
//   4. Qwen3-VL only: the tower also returns DeepStack maps, which ride along with the
//      image rows and go into the prefill graph's extra inputs at the same positions.
//
#pragma once

#include "bllm/model_config.h"
#include "bllm/native_audio.h"
#include "bllm/native_embed.h"
#include "bllm/native_engine.h"
#include "bllm/native_navit.h"
#include "bllm/native_vision.h"
#include "bllm/text_engine.h"
#include "bllm/stop_match.h"
#include "bllm/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bllm {

// A decoded, interleaved RGB8 image. The caller owns the pixels.
struct ImageRGB {
  const uint8_t* rgb = nullptr;
  int width = 0, height = 0;
};

// Frames already sampled at `fps` (all the same size), optionally with the
// soundtrack. Qwen's vision tower consumes frames in PAIRS (temporal_patch_size=2),
// so K = ceil(frames/2) grid steps of vision_tokens() each. When `audio` is set,
// Qwen2.5-Omni's `use_audio_in_video` layout applies: video and audio tokens are
// interleaved in 2-second chunks so TMRoPE keeps them time-aligned.
struct VideoClip {
  std::vector<ImageRGB> frames;
  double fps = 2.0;
  AudioPCM audio;
};

class NativeVlm {
 public:
  using OnText = std::function<void(const std::string&)>;

  explicit NativeVlm(const std::string& model_dir) : NativeVlm(loadModelConfig(model_dir)) {}
  explicit NativeVlm(ModelConfig cfg)
      : cfg_(std::move(cfg)), tk_(Tokenizer::fromFile(cfg_.tokenizer)) {
    thinking_ = cfg_.chat.thinking_default;
    if (!cfg_.has_vision())
      throw std::runtime_error("[bllm] NativeVlm needs a model.json with a 'visual' tower");
    // Either decoder family can carry a vision tower: "omni" is a dense KV text
    // tower, Qwen3.5 is a hybrid GDN+attention one. The multimodal logic below is
    // identical for both — it only ever feeds rows at positions.
    if (cfg_.is_hybrid())
      text_ = std::make_unique<HybridTextEngine>(cfg_.hbm, cfg_.embed, cfg_.graph,
                                                 cfg_.rope_theta, cfg_.mrope_section,
                                                 cfg_.mrope_interleaved, cfg_.hbm_prefill,
                                                 cfg_.prefill_pads, cfg_.prefill_min_tail);
    else if (cfg_.is_omni())
      text_ = std::make_unique<DenseTextEngine>(cfg_.hbm, cfg_.embed, cfg_.rope_theta,
                                                cfg_.mrope_section, cfg_.mrope_interleaved);
    else if (cfg_.arch == "dense")       // an official LLM 2.0 VLM: rope inside the graph
      text_ = std::make_unique<DenseTextEngine>(cfg_.hbm, cfg_.embed, cfg_.rope_theta,
                                                cfg_.mrope_section, cfg_.mrope_interleaved,
                                                "prefill", "decode");
    else
      throw std::runtime_error("[bllm] NativeVlm needs arch \"omni\", \"hybrid\" or \"dense\", "
                               "got \"" + cfg_.arch + "\"");

    // PaddleOCR-VL: a NaViT tower that keeps each image's aspect ratio (native_navit.h).
    if (cfg_.vision.kind == "navit") {
      NavitSpec ns;
      ns.patch = cfg_.vision.patch;
      ns.merge = cfg_.vision.merge;
      for (int i = 0; i < 3; ++i) { ns.mean[i] = cfg_.vision.mean[i]; ns.std[i] = cfg_.vision.std[i]; }
      ns.min_pixels = cfg_.vision.min_pixels;
      ns.max_pixels = cfg_.vision.max_pixels;
      ns.pos_table = cfg_.vision.pos_table;
      navit_ = std::make_unique<NavitTower>(cfg_.visual, ns);
      if (navit_->hidden() != text_->hidden())
        throw std::runtime_error("[bllm] vision/text hidden size mismatch: " +
                                 std::to_string(navit_->hidden()) + " vs " +
                                 std::to_string(text_->hidden()));
    } else {
      VisionSpec vs;
      vs.patch = cfg_.vision.patch;
      vs.merge = cfg_.vision.merge;
      vs.temporal = cfg_.vision.temporal;
      vs.resize = cfg_.vision.resize == "cv_cubic" ? ResizeKind::CvCubic : ResizeKind::PilBicubic;
      vs.out_window = cfg_.vision.window;
      for (int i = 0; i < 3; ++i) { vs.mean[i] = cfg_.vision.mean[i]; vs.std[i] = cfg_.vision.std[i]; }
      vision_ = std::make_unique<VisionTower>(cfg_.visual, "visual", vs);
      // DeepStack maps out of the tower must land in as many prefill inputs; a tower that
      // emits them for a decoder that cannot take them would silently drop the image detail.
      if (vision_->deepstack() != text_->prefill_extras())
        throw std::runtime_error("[bllm] the vision tower returns " +
                                 std::to_string(vision_->deepstack()) + " DeepStack maps but the "
                                 "text prefill graph takes " +
                                 std::to_string(text_->prefill_extras()));
      {                                    // int16 tower -> int16 decoder: requantise directly
        float es = 0.0f;
        std::vector<float> xs;
        if (text_->input_scales(es, xs)) vision_->set_target_scales(es, xs);
      }

      // Qwen3.5's merger emits exactly the text hidden size (1024), so no adapter is
      // needed — but check, because a mismatch here is a silent garbage splice.
      if (vision_->hidden() != text_->hidden())
        throw std::runtime_error("[bllm] vision/text hidden size mismatch: " +
                                 std::to_string(vision_->hidden()) + " vs " +
                                 std::to_string(text_->hidden()));
    }

    // A multi-core .hbm (nash-p / S600) MUST be submitted to specific BPU cores —
    // the runtime rejects HB_UCP_CORE_ANY for the text decoder there (see NativeLlm,
    // which already does this for the text-only path). The vision/audio towers are
    // NOT multi-core-compiled — they run fine under the default HB_UCP_CORE_ANY, so
    // there is no reason to force them onto the decoder's explicit mask too, and
    // `mediaSched()` (priority only, core_mask left default) avoids doing so.
    //
    // KNOWN ISSUE this does NOT fix: S600 image chat() intermittently (~40-50% of
    // calls, measured on the sandbox, temp=0, fresh process each time) returns
    // empty/whitespace output instead of a real reply. The isolated vision tower
    // alone is 100% deterministic (13/13 runs, even forced onto the decoder's full
    // multi-core mask) and text-only chat is 100% deterministic (8/8) — only the
    // combined vision+text pipeline is flaky, and it stayed flaky whether or not
    // vision shared the decoder's core_mask, which rules out core_mask as the
    // cause (an earlier, smaller test looked like it fixed this; a larger
    // follow-up re-test showed it did not — that was noise, not a fix). Root cause
    // unknown; suspect an SDK/hardware-level race switching BPU graphs across
    // cores. Do not treat S600 VLM chat() as reliable until this is understood.
    // Not seen with PaddleOCR-VL's 4-core build on system software 5.1.0 (libdnn):
    // 145 image calls in one process, and four more processes started fresh, every
    // reply the same as the 1-core build's and none empty.
    if (cfg_.bpu_cores > 1) {
      sched_.core_mask = (static_cast<uint64_t>(1) << cfg_.bpu_cores) - 1;
      text_->set_sched(sched_);
    }

    im_start_ = tk_.token_to_id("<|im_start|>");
    im_end_ = tk_.token_to_id("<|im_end|>");
    // Qwen2.5-Omni spells these <|vision_bos|>/<|vision_eos|>; Qwen3.5 spells the
    // same roles <|vision_start|>/<|vision_end|>. Accept whichever the tokenizer has.
    // PaddleOCR-VL (ERNIE) brackets an image with <|IMAGE_START|>/<|IMAGE_END|>.
    vision_bos_ = firstId({"<|vision_bos|>", "<|vision_start|>", "<|IMAGE_START|>"});
    vision_eos_ = firstId({"<|vision_eos|>", "<|vision_end|>", "<|IMAGE_END|>"});
    audio_bos_ = firstId({"<|audio_bos|>", "<|audio_start|>"});
    audio_eos_ = firstId({"<|audio_eos|>", "<|audio_end|>"});
    if (vision_bos_ < 0 || vision_eos_ < 0)
      throw std::runtime_error("[bllm] tokenizer has no vision start/end token");
    if (cfg_.eos.empty()) cfg_.eos = {im_end_, tk_.token_to_id("<|endoftext|>")};

    // Video below implements Qwen2.5-Omni's TMRoPE: a temporal position of
    // seconds*25 per grid step, and audio interleaved with video in 2 s chunks.
    // Qwen3.5 does NOT lay video out that way — it separates frames with explicit
    // timestamp tokens (`<t1><|vision_start|>frame<|vision_end|><t2>...`), which is
    // a different position assignment entirely. Rather than quietly produce
    // plausible-looking nonsense, only claim video where the scheme is the one
    // implemented. Still images are unaffected: their 3-D layout IS shared, and
    // it is checked against the HF reference.
    video_ok_ = cfg_.is_omni() && !navit_;
    if (ernie() && cfg_.eos.empty())
      throw std::runtime_error("[bllm] chat format \"ernie\" needs model.json 'eos'");
  }

  const ModelConfig& config() const { return cfg_; }
  const Tokenizer& tokenizer() const { return tk_; }
  // A fixed tower's tokens per image; a NaViT tower's depend on the image (0 here).
  int vision_tokens() const { return vision_ ? vision_->n_token() : 0; }
  // The square side this tower was compiled for — sample frames at it to
  // avoid resizing twice.
  int vision_image_size() const { return vision_ ? vision_->image_size() : 0; }
  // NaViT (PaddleOCR-VL): the merged grid (rows, cols) of the last image, and its bucket.
  std::pair<int, int> last_image_grid() const {
    return navit_ ? std::make_pair(navit_->grid_h(), navit_->grid_w()) : std::make_pair(0, 0);
  }
  int last_image_bucket() const { return navit_ ? navit_->last_bucket() : 0; }
  // The text half alone: one turn whose image arrives as rows (gh*gw x hidden, raster order
  // of the merged grid) instead of pixels — e.g. a float reference's image features, which
  // separates what the decoder's quantisation changes from what the tower's does. Positions
  // and the template are exactly chat()'s.
  std::string chat_rows(const std::string& text, const float* rows, int gh, int gw, int max_new = 256,
                        const OnText& on_text = {}) {
    if (streaming_) throw std::runtime_error("[bllm] a stream is open; use stream_ask()");
    if (gh <= 0 || gw <= 0) throw std::runtime_error("[bllm] chat_rows needs a grid");
    text_->mark_turn_start();
    Stream s(text_->hidden(), text_->next_pos());
    openTurn(s);
    appendText(s, {vision_bos_});
    const int st = s.nextPos;
    for (int r = 0; r < gh; ++r)
      for (int c = 0; c < gw; ++c) s.push(rows + (size_t)(r * gw + c) * s.H, Pos3{st, st + r, st + c});
    s.nextPos = st + std::max(gh, gw);
    appendText(s, {vision_eos_});
    appendUserText(s, text);
    feedStream(s);
    return streamDecode(max_new, on_text, {});
  }

  // NaViT tower only: one image's decoder rows (grid_h*grid_w x hidden, raster order),
  // without touching the conversation — what a test compares against the float model.
  std::vector<float> encode_image(const ImageRGB& im) {
    if (!navit_) throw std::runtime_error("[bllm] encode_image needs a NaViT (PaddleOCR-VL) tower");
    const float* r = navit_->encode(im.rgb, im.width, im.height);
    return std::vector<float>(r, r + (size_t)navit_->n_token() * navit_->hidden());
  }
  bool has_audio() const { return !cfg_.audio.empty() && !cfg_.mel_filters.empty(); }
  double last_decode_tps() const { return text_->decode_tps(); }
  // Tokens the last chat()/stream_ask() generated — the engine's count, not a re-encode
  // of the text (which merges tokens and undercounts a reply cut at max_new).
  int last_ntok() const { return lastNtok_; }
  double last_ttft_ms() const { return text_->ttft_ms(); }

  void set_sampling(float temp, float top_p, int top_k, float rep_pen, uint64_t seed,
                    float min_p = 0.0f, float typ_p = 1.0f, int min_keep = 1,
                    int penalty_last_n = 64, float penalty_freq = 0.0f,
                    float penalty_present = 0.0f,
                    std::unordered_map<int, float> logit_bias = {}) {
    sampling_.temp = temp; sampling_.top_p = top_p; sampling_.top_k = top_k;
    sampling_.rep_pen = rep_pen; sampling_.seed = seed;
    sampling_.min_p = min_p; sampling_.typ_p = typ_p; sampling_.min_keep = min_keep;
    sampling_.penalty_last_n = penalty_last_n; sampling_.penalty_freq = penalty_freq;
    sampling_.penalty_present = penalty_present;
    sampling_.logit_bias = std::move(logit_bias);
  }

  // Stop strings: end the answer as soon as any appears, trimmed from stream and return.
  // Persists across turns; the per-call `stop` argument overrides for that call. See
  // NativeLlm::set_stop.
  void set_stop(std::vector<std::string> stops) { stop_ = std::move(stops); }

  // Thinking control (Qwen3.5 reasoning models) — same mechanism as NativeLlm::set_thinking:
  // `enabled=false` prefills a closed empty `<think></think>` after the assistant marker so the
  // model answers directly, no reasoning. See NativeLlm::set_thinking for the full note.
  void set_thinking(bool enabled) { thinking_ = enabled; }
  bool thinking() const { return thinking_; }

  // BPU queue priority for every graph this session owns (text + vision + audio).
  void set_bpu_priority(int priority) {
    sched_.priority = priority;
    text_->set_sched(sched_);
    if (vision_) vision_->set_sched(mediaSched());
    if (navit_) navit_->set_sched(mediaSched());
    if (audio_) audio_->set_sched(mediaSched());
  }

  void reset() {
    text_->reset();
    first_turn_ = true;
    streaming_ = false;
    frames_.clear(); pcm_.clear();
  }

  // One ChatML user turn. Media precedes `text`, as the Qwen chat template does.
  std::string chat(const std::string& text, const std::vector<ImageRGB>& images = {},
                   const std::vector<AudioPCM>& audios = {},
                   const std::vector<VideoClip>& videos = {},
                   int max_new = 256, const OnText& on_text = {},
                   const std::vector<std::string>& stop = {}) {
    if (streaming_) throw std::runtime_error("[bllm] a stream is open; use stream_ask()");
    text_->mark_turn_start();                    // TTFT counts the media encode too
    Stream s(text_->hidden(), text_->next_pos());
    openTurn(s);
    for (const ImageRGB& im : images) appendImage(s, im);
    for (const VideoClip& v : videos) appendVideo(s, v);
    for (const AudioPCM& au : audios) appendAudio(s, au);
    appendUserText(s, text);
    feedStream(s);
    return streamDecode(max_new, on_text, stop);
  }

  // Replay a turn we already know the reply to — prefill only, no decode. For
  // serving a stateless HTTP API: the client resends the full conversation every
  // call, and re-generating a reply the caller already has would waste BPU time
  // and, since sampling is stochastic, might not even reproduce the same text.
  // Leaves context exactly where `chat()` would have after that reply, so the next
  // `chat()`/`append_turn()` closes it the same way either call would.
  void append_turn(const std::string& text, const std::vector<ImageRGB>& images,
                   const std::string& reply) {
    if (streaming_) throw std::runtime_error("[bllm] a stream is open; use stream_ask()");
    Stream s(text_->hidden(), text_->next_pos());
    openTurn(s);
    for (const ImageRGB& im : images) appendImage(s, im);
    appendUserText(s, text);
    appendText(s, tk_.encode(reply));
    feedStream(s);
  }

  // ── live streaming: push camera frames / microphone PCM as they arrive ──────
  //
  //   vlm.stream_begin(2.0);                 // frames will arrive at 2 fps
  //   while (grabbing) { vlm.stream_frame(f); vlm.stream_audio(pcm, n); }
  //   std::string a = vlm.stream_ask("刚才发生了什么？");
  //
  // Media is encoded and pushed into the KV cache as each 2-second chunk completes,
  // so by the time the question arrives most of the prefill is already paid for.
  //
  // BUDGET: the KV window is the whole context (see NativeEngine::context_left).
  // A frame-pair spans temporal_patch_size (2) frames, so at 2 fps video costs
  // vision_tokens() per second of wall-clock and audio costs 25. A 2048-slot model
  // therefore holds 8 s of video with the stock 448px tower (32 s with a 224px
  // re-export), or ~80 s of audio alone. stream_frame/stream_audio throw once the
  // budget is spent rather than evict; context_left() lets a caller see it coming.

  // fps <= 0 means audio only (no video block).
  void stream_begin(double fps = 2.0, bool with_audio = true) {
    if (fps > 0) requireVideo();
    if (streaming_) throw std::runtime_error("[bllm] stream already open");
    if (fps <= 0 && !with_audio) throw std::runtime_error("[bllm] stream needs video, audio, or both");
    fps_ = fps; withVideo_ = fps > 0; withAudio_ = with_audio;
    framesPerChunk_ = withVideo_ ? std::max(2, (int)std::lround(fps * kSecondsPerChunk)) : 0;
    frames_.clear(); pcm_.clear();
    pairIdx_ = 0; audioIdx_ = 0; maxRel_ = -1; frameW_ = frameH_ = 0;

    Stream s(text_->hidden(), text_->next_pos());
    openTurn(s);
    if (withVideo_) appendText(s, {vision_bos_});
    if (withAudio_) appendText(s, {audio_bos_});
    st_ = s.nextPos;
    feedStream(s);
    streaming_ = true;
  }

  // One frame; all frames must share a size. Copied, since encoding is deferred.
  void stream_frame(const ImageRGB& f) {
    requireStream();
    if (!withVideo_) throw std::runtime_error("[bllm] stream opened without video (fps <= 0)");
    if (!f.rgb || f.width <= 0 || f.height <= 0) throw std::runtime_error("[bllm] empty frame");
    if (frames_.empty()) { frameW_ = f.width; frameH_ = f.height; }
    else if (f.width != frameW_ || f.height != frameH_)
      throw std::runtime_error("[bllm] streamed frames must all be the same size");
    frames_.emplace_back(f.rgb, f.rgb + (size_t)f.width * f.height * 3);
    drainChunks();
  }

  void stream_audio(const float* samples, size_t count) {
    requireStream();
    if (!withAudio_) throw std::runtime_error("[bllm] stream opened without audio");
    pcm_.insert(pcm_.end(), samples, samples + count);
    drainChunks();
  }

  // Flush whatever is buffered, close the media block, ask, and generate.
  std::string stream_ask(const std::string& text, int max_new = 256, const OnText& on_text = {},
                         const std::vector<std::string>& stop = {}) {
    requireStream();
    // TTFT is measured from the question, not from stream_begin: everything the
    // capture loop already pushed was encoded while the camera was still running.
    text_->mark_turn_start();
    Stream s(text_->hidden(), text_->next_pos());
    emitChunk(s, /*final=*/true);
    s.nextPos = st_ + std::max(maxRel_, 0) + 1;
    if (withAudio_) appendText(s, {audio_eos_});
    if (withVideo_) appendText(s, {vision_eos_});
    appendText(s, tk_.encode(text));
    closeTurn(s);
    feedStream(s);
    streaming_ = false;
    return streamDecode(max_new, on_text, stop);
  }

  bool streaming() const { return streaming_; }
  int context_left() const { return text_->context_left(); }
  int tokens_used() const { return text_->position(); }
  // Plain tokenizer encode, no ChatML wrapping — for a caller that needs a token
  // count (usage accounting) rather than actually feeding the text.
  std::vector<int> encode(const std::string& text) const { return tk_.encode(text); }
  // How many decoder tokens a second of video/audio costs at the current settings.
  double video_tokens_per_second() const { return withVideo_ ? fps_ * vision_->n_token() / 2.0 : 0.0; }
  static constexpr double kAudioTokensPerSecond = 25.0;

 private:
  // First of `names` the tokenizer knows, or -1. Lets one session class serve
  // checkpoints that spell the same special role differently.
  void requireVideo() const {
    if (!video_ok_)
      throw std::runtime_error(
          "[bllm] this model's video layout is not implemented: the video path here is "
          "Qwen2.5-Omni TMRoPE (temporal position = seconds*25, audio interleaved in 2 s "
          "chunks), and " + cfg_.arch + " models such as Qwen3.5 separate frames with "
          "timestamp tokens instead. Still images are supported.");
  }

  int firstId(std::initializer_list<const char*> names) const {
    for (const char* n : names) { const int id = tk_.token_to_id(n); if (id >= 0) return id; }
    return -1;
  }

  // The turn being assembled: one hidden row + one mrope position per token, and for
  // an image token of a DeepStack model its `nx` extra rows (see PrefillExtras).
  struct Stream {
    Stream(int hidden, int next) : H(hidden), nextPos(next) {}
    void push(const float* row, Pos3 p) {
      rows.insert(rows.end(), row, row + H);
      pos.push_back(p);
      slot.push_back(-1);
      ++n;
    }
    void push(const float* row, Pos3 p, const float* const* extra, int nx) {
      push(row, p);
      slot.back() = slots++;
      for (int j = 0; j < nx; ++j) extraRows.insert(extraRows.end(), extra[j], extra[j] + H);
    }
    int H, nextPos, n = 0, slots = 0;
    std::vector<float> rows, extraRows;
    std::vector<Pos3> pos;
    std::vector<int> slot;
  };

  void appendText(Stream& s, const std::vector<int>& ids) {
    std::vector<float> row(s.H);
    for (int id : ids) {
      text_->embed(id, row.data());
      s.push(row.data(), Pos3::scalar(s.nextPos++));
    }
  }

  // PaddleOCR-VL's template: <|begin_of_sentence|>[system\n]User: <image>text\nAssistant:\n,
  // a reply closed by </s>.
  bool ernie() const { return cfg_.chat.format == "ernie"; }

  void appendUserText(Stream& s, const std::string& text) {
    if (ernie()) {
      // One encode for the text and the marker after it, as the template renders them
      // together (the image's special tokens before it split the string anyway).
      appendText(s, tk_.encode(text + "\nAssistant:\n"));
      return;
    }
    appendText(s, tk_.encode(text));
    closeTurn(s);
  }

  void openTurn(Stream& s) {
    if (ernie()) {
      if (first_turn_) {
        if (cfg_.chat.bos >= 0) appendText(s, {cfg_.chat.bos});
        if (!cfg_.chat.system.empty()) appendText(s, tk_.encode(cfg_.chat.system + "\n"));
        first_turn_ = false;
      } else {
        appendText(s, {cfg_.eos.front()});       // the template closes a reply with </s>
      }
      appendText(s, tk_.encode("User: "));
      return;
    }
    if (first_turn_) {
      if (!cfg_.chat.system.empty()) {               // empty = no system block, as in HF
        appendText(s, {im_start_});
        appendText(s, tk_.encode("system\n" + cfg_.chat.system));
        appendText(s, {im_end_});
        appendText(s, tk_.encode("\n"));
      }
      first_turn_ = false;
    } else {
      appendText(s, {im_end_});                  // close the previous assistant turn
      appendText(s, tk_.encode("\n"));
    }
    appendText(s, {im_start_});
    appendText(s, tk_.encode("user\n"));
  }
  void closeTurn(Stream& s) {
    appendText(s, {im_end_});
    appendText(s, tk_.encode("\n"));
    appendText(s, {im_start_});
    appendText(s, tk_.encode("assistant\n"));
    {                                                   // the template's think prefill
      const std::string& t = thinking_ ? cfg_.chat.think_on : cfg_.chat.think_off;
      if (!t.empty()) appendText(s, tk_.encode(t));
    }
  }
  void feedStream(Stream& s) {
    if (!s.n) return;
    const PrefillExtras ex{s.extraRows.data(), s.slot.data()};
    text_->feed_embeds(s.rows.data(), s.n, s.pos.data(), s.slots ? &ex : nullptr);
  }

  // ── live-stream internals ─────────────────────────────────────────────────
  static constexpr int kSampleRate = 16000;
  void requireStream() const { if (!streaming_) throw std::runtime_error("[bllm] no stream open"); }

  bool chunkReady() const {
    if (withVideo_ && (int)frames_.size() < framesPerChunk_) return false;
    if (withAudio_ && pcm_.size() < (size_t)kSampleRate * kSecondsPerChunk) return false;
    return true;
  }
  void drainChunks() {
    while (chunkReady()) {
      Stream s(text_->hidden(), 0);
      emitChunk(s, /*final=*/false);
      feedStream(s);
    }
  }

  // One 2-second slice: the chunk's video frame-pairs, then its audio tokens — the
  // same order the offline `use_audio_in_video` interleave produces.
  void emitChunk(Stream& s, bool final) {
    if (withVideo_ && !frames_.empty()) {
      int nf = final ? (int)frames_.size() : framesPerChunk_;
      if (final && (nf & 1)) frames_.push_back(frames_.back()), ++nf;   // pad the odd tail
      const int G = vision_->spec().llm_grid(), TOK = vision_->n_token();
      for (int p = 0; p < nf / 2; ++p, ++pairIdx_) {
        const float* e = vision_->encode_pair(frames_[2 * p].data(), frames_[2 * p + 1].data(), frameW_, frameH_);
        const int t = (int)(pairIdx_ * (2.0 / fps_) * kPositionIdPerSecond);
        for (int idx = 0; idx < TOK; ++idx)
          s.push(e + (size_t)idx * s.H, Pos3{st_ + t, st_ + idx / G, st_ + idx % G});
        maxRel_ = std::max(maxRel_, std::max(t, G - 1));
      }
      frames_.erase(frames_.begin(), frames_.begin() + nf);
    }
    if (withAudio_ && !pcm_.empty()) {
      const size_t want = (size_t)kSampleRate * kSecondsPerChunk;
      const size_t ns = final ? pcm_.size() : want;
      if (ns > kSampleRate / 20) {                                       // < 50 ms is not codeable
        const std::vector<float> rows = audioTower().encode({pcm_.data(), ns});
        const int n = (int)(rows.size() / s.H);
        for (int i = 0; i < n; ++i) s.push(rows.data() + (size_t)i * s.H, Pos3::scalar(st_ + audioIdx_++));
        maxRel_ = std::max(maxRel_, audioIdx_ - 1);
      }
      pcm_.erase(pcm_.begin(), pcm_.begin() + std::min(ns, pcm_.size()));
    }
  }

  // <|vision_bos|> <256 vision rows> <|vision_eos|>. The <|IMAGE|> placeholder ids
  // that HF's template expands never reach the graph — since the host owns the
  // embedding stream, the tower's rows go straight in where they would have sat.
  void appendImage(Stream& s, const ImageRGB& im) {
    if (!im.rgb || im.width <= 0 || im.height <= 0)
      throw std::runtime_error("[bllm] empty image");
    appendText(s, {vision_bos_});
    if (navit_) {                                // rows x cols at the image's own shape
      const float* emb = navit_->encode(im.rgb, im.width, im.height);
      const int GH = navit_->grid_h(), GW = navit_->grid_w(), st = s.nextPos;
      for (int r = 0; r < GH; ++r)
        for (int c = 0; c < GW; ++c)
          s.push(emb + (size_t)(r * GW + c) * s.H, Pos3{st, st + r, st + c});
      s.nextPos = st + std::max(GH, GW);         // HF: text resumes at max position + 1
      appendText(s, {vision_eos_});
      return;
    }
    const float* emb = vision_->encode(im.rgb, im.width, im.height);
    const int G = vision_->spec().llm_grid();
    const int st = s.nextPos;
    const int nx = vision_->deepstack();
    std::vector<const float*> extra(nx);
    for (int r = 0; r < G; ++r)
      for (int c = 0; c < G; ++c) {
        const size_t off = (size_t)(r * G + c) * s.H;
        if (!nx) { s.push(emb + off, Pos3{st, st + r, st + c}); continue; }
        for (int j = 0; j < nx; ++j) extra[j] = vision_->deepstack_rows(j) + off;
        s.push(emb + off, Pos3{st, st + r, st + c}, extra.data(), nx);
      }
    s.nextPos = st + G;                          // next text token continues after the block
    appendText(s, {vision_eos_});
  }

  // <|audio_bos|> <one row per 20 ms of audio> <|audio_eos|>. Audio is 1-D, so its
  // tokens take ordinary scalar rope positions.
  void appendAudio(Stream& s, const AudioPCM& au) {
    if (!au.samples || au.count == 0) throw std::runtime_error("[bllm] empty audio");
    appendText(s, {audio_bos_});
    const std::vector<float> emb = audioTower().encode(au);
    const int n = (int)(emb.size() / s.H);
    for (int i = 0; i < n; ++i) s.push(emb.data() + (size_t)i * s.H, Pos3::scalar(s.nextPos++));
    appendText(s, {audio_eos_});
  }

  // Qwen2.5-Omni TMRoPE constants (thinker config): a video grid step advances the
  // temporal position by seconds*25, and audio/video interleave in 2 s chunks.
  static constexpr int kPositionIdPerSecond = 25;
  static constexpr int kSecondsPerChunk = 2;
  static constexpr int kTokensPerChunk = kPositionIdPerSecond * kSecondsPerChunk;

  // HF's get_chunked_index: split a sorted position list into [start, end) runs, one
  // per chunk boundary crossed. Note it advances the boundary by a single chunk per
  // yield even when a value skips several — mirrored here on purpose.
  static std::vector<std::pair<int, int>> chunkRanges(const std::vector<int>& vals, int per) {
    std::vector<std::pair<int, int>> out;
    int start = 0, chunk = 1;
    for (int i = 0; i < (int)vals.size(); ++i)
      if (vals[i] >= chunk * per) { out.emplace_back(start, i); start = i; ++chunk; }
    out.emplace_back(start, (int)vals.size());
    return out;
  }

  // <|vision_bos|>[<|audio_bos|>] <video (+ interleaved audio) tokens> [<|audio_eos|>]<|vision_eos|>
  void appendVideo(Stream& s, const VideoClip& v) {
    requireVideo();
    if (v.frames.empty()) throw std::runtime_error("[bllm] empty video");
    if (v.fps <= 0) throw std::runtime_error("[bllm] video fps must be > 0");
    const bool with_audio = v.audio.samples && v.audio.count > 0;

    appendText(s, {vision_bos_});
    if (with_audio) appendText(s, {audio_bos_});
    const int st = s.nextPos;

    // Frames -> K temporal grid steps of vision_tokens() rows each.
    const int G = vision_->spec().llm_grid(), TOK = vision_->n_token();
    const int T = vision_->spec().temporal;
    const int K = ((int)v.frames.size() + T - 1) / T;
    std::vector<float> vrows((size_t)K * TOK * s.H);
    for (int k = 0; k < K; ++k) {
      const ImageRGB& f0 = v.frames[std::min((size_t)(k * T), v.frames.size() - 1)];
      const ImageRGB& f1 = v.frames[std::min((size_t)(k * T + 1), v.frames.size() - 1)];
      if (f1.width != f0.width || f1.height != f0.height)
        throw std::runtime_error("[bllm] video frames must all be the same size");
      const float* e = vision_->encode_pair(f0.rgb, f1.rgb, f0.width, f0.height);
      std::memcpy(vrows.data() + (size_t)k * TOK * s.H, e, (size_t)TOK * s.H * sizeof(float));
    }
    // Temporal position of grid step k, in rope units.
    const double sec_per_step = (double)T / v.fps;
    std::vector<int> tRel(K);
    for (int k = 0; k < K; ++k) tRel[k] = (int)(k * sec_per_step * kPositionIdPerSecond);

    auto pushVideo = [&](int lo, int hi) {
      for (int j = lo; j < hi; ++j) {
        const int k = j / TOK, idx = j % TOK;
        s.push(vrows.data() + (size_t)j * s.H,
               Pos3{st + tRel[k], st + idx / G, st + idx % G});
      }
    };

    int maxRel = K ? std::max(tRel[K - 1], G - 1) : 0;
    if (!with_audio) {
      pushVideo(0, K * TOK);
    } else {
      const std::vector<float> arows = audioTower().encode(v.audio);
      const int A = (int)(arows.size() / s.H);
      auto pushAudio = [&](int lo, int hi) {
        for (int j = lo; j < hi; ++j)
          s.push(arows.data() + (size_t)j * s.H, Pos3::scalar(st + j));
      };
      std::vector<int> vVals((size_t)K * TOK), aVals(A);
      for (int j = 0; j < K * TOK; ++j) vVals[j] = tRel[j / TOK];
      for (int j = 0; j < A; ++j) aVals[j] = j;
      const auto vc = chunkRanges(vVals, kTokensPerChunk);
      const auto ac = chunkRanges(aVals, kTokensPerChunk);
      for (size_t j = 0; j < std::max(vc.size(), ac.size()); ++j) {
        if (j < vc.size()) pushVideo(vc[j].first, vc[j].second);
        if (j < ac.size()) pushAudio(ac[j].first, ac[j].second);
      }
      maxRel = std::max(maxRel, A - 1);
    }
    s.nextPos = st + maxRel + 1;

    if (with_audio) appendText(s, {audio_eos_});
    appendText(s, {vision_eos_});
  }

  AudioTower& audioTower() {
    if (!audio_) {
      if (!has_audio())
        throw std::runtime_error("[bllm] model.json has no 'audio' + 'mel_filters' — audio unsupported");
      audio_ = std::make_unique<AudioTower>(cfg_.audio, cfg_.mel_filters);
      audio_->set_sched(mediaSched());
      if (audio_->hidden() != text_->hidden())
        throw std::runtime_error("[bllm] audio/text hidden size mismatch");
    }
    return *audio_;
  }

  // See NativeLlm::streamDecode — same stop-string holdback logic.
  std::string streamDecode(int max_new, const OnText& on_text,
                           const std::vector<std::string>& stop = {}) {
    const StopMatcher matcher(stop.empty() ? stop_ : stop);
    std::vector<int> gen;
    size_t emitted = 0;
    size_t cut = std::string::npos;
    std::string full;
    auto on_token = [&](int id) -> bool {
      gen.push_back(id);
      full = tk_.decode(gen);
      const auto sc = matcher.scan(full);
      // A stop-string `cut` is already on a character boundary (it is the start of a
      // literal that matched); `safe` is not, so trim it back rather than handing the
      // client half a character — see utf8SafeEnd.
      const size_t show = sc.cut != std::string::npos ? sc.cut : utf8SafeEnd(full, sc.safe);
      if (on_text && show > emitted) on_text(full.substr(emitted, show - emitted));
      emitted = std::max(emitted, show);
      cut = sc.cut;
      return cut != std::string::npos;
    };
    NativeSamplingParams sp = sampling_;
    sp.max_new = max_new;
    sp.eos = cfg_.eos;
    text_->generate(sp, on_token);
    lastNtok_ = (int)gen.size();
    if (cut != std::string::npos) return full.substr(0, cut);
    if (on_text && full.size() > emitted) on_text(full.substr(emitted));
    return full.empty() ? tk_.decode(gen) : full;
  }

  ModelConfig cfg_;
  Tokenizer tk_;
  std::unique_ptr<TextEngine> text_;
  std::unique_ptr<VisionTower> vision_;
  std::unique_ptr<NavitTower> navit_;
  std::unique_ptr<AudioTower> audio_;           // lazy: only built when audio is fed
  NativeSamplingParams sampling_;
  std::vector<std::string> stop_;
  native_detail::BpuSched sched_;  // text/decoder schedule: core_mask set on multi-core boards
  // vision/audio towers never take an explicit core_mask (see the constructor's
  // multi-core comment) — only priority follows sched_.
  native_detail::BpuSched mediaSched() const {
    native_detail::BpuSched s;
    s.priority = sched_.priority;
    return s;
  }
  bool first_turn_ = true;
  int lastNtok_ = 0;
  bool thinking_ = true;                          // set from chat.thinking_default
  bool video_ok_ = false;         // is this package's video layout the one implemented?
  int im_start_ = -1, im_end_ = -1, vision_bos_ = -1, vision_eos_ = -1;
  int audio_bos_ = -1, audio_eos_ = -1;

  // live stream state
  bool streaming_ = false, withVideo_ = false, withAudio_ = false;
  double fps_ = 2.0;
  int framesPerChunk_ = 0, st_ = 0, pairIdx_ = 0, audioIdx_ = 0, maxRel_ = -1;
  int frameW_ = 0, frameH_ = 0;
  std::vector<std::vector<uint8_t>> frames_;
  std::vector<float> pcm_;
};

}  // namespace bllm
