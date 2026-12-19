// Python bindings for bllm::NativeEngine — the LLM engine that runs a .hbm on the BPU
// WITHOUT libxlm, on bpurt (libdnn for files bpurt refuses). Built as its own module
// `_bllm_native` linking only those runtimes (no OE-LLM SDK), so it is independent of the
// libxlm-based `_bllm` module. Speaks token ids; tokenization stays in Python.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <deque>

#include "bllm/native_engine.h"
#include "bllm/runtime.h"
#ifdef BLLM_HAVE_TOKENIZERS
#include "bllm/audio_io.h"     // dr_wav-backed decode, for wav paths
#include "bllm/image_io.h"     // stb-backed decode, for image paths
#include "bllm/native_llm.h"   // unified string-in/out session (needs the C++ tokenizer)
#include "bllm/native_vlm.h"   // multimodal session (Qwen2.5-Omni)
#include "bllm/native_asr.h"   // speech recognition (official Qwen3-ASR)
#include "bllm/native_pi05_policy.h"  // pi0.5 VLA policy (openpi)
#include "bllm/native_smolvla_policy.h"  // SmolVLA policy (LeRobot)
#endif

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_bllm_native, m) {
  m.doc() = "BLLM native LLM engine on the BPU (no libxlm)";

  m.attr("SEED_RANDOM") = bllm::kSeedRandom;

  // At import and not only at BLLM's first model load: a program that also runs vision
  // models on libdnn may well load those first, and libdnn picks its kernels up only once.
  bllm::enableCpuOps();

  m.def(
      "runtime_info",
      []() {
        const bllm::RuntimeInfo r = bllm::runtimeInfo();
        nb::dict d;
        d["dnn_version"] = r.dnn_version;
        d["ucp_version"] = r.ucp_version;
        d["soc_name"] = r.soc_name;
        d["dnn_library"] = r.dnn_library;
        d["cpu_ops"] = r.cpu_ops;
        d["runtime"] = r.runtime;
        d["bpurt_version"] = r.bpurt_version;
        d["bpurt_library"] = r.bpurt_library;
        nb::list models;
        for (const auto& x : r.models) {
          nb::dict e;
          e["path"] = x.path;
          e["runtime"] = x.runtime;
          e["reason"] = x.reason;
          models.append(e);
        }
        d["models"] = models;
        return d;
      },
      "The BPU runtimes this process uses: runtime (\"bpurt\", or \"dnn\" with "
      "BLLM_RUNTIME=dnn), models (every .hbm loaded now: path, runtime, reason it is on "
      "libdnn), bpurt_version, bpurt_library; and libdnn's: dnn_version, ucp_version, "
      "soc_name, dnn_library (normally under /usr/hobot/lib) and cpu_ops (\"on\", or "
      "\"off: <why>\").");

  m.def(
      "bpu_memory",
      [](const std::string& proc, const std::string& device_tree) {
        bllm::BpuMemory r;
        {
          nb::gil_scoped_release release;
          r = bllm::bpuMemory(proc, device_tree);
        }
        nb::dict regions;
        for (const auto& g : r.regions) regions[g.name.c_str()] = g.size;
        nb::list users;
        for (const auto& u : r.users) {
          nb::dict d;
          d["pid"] = u.pid;
          d["name"] = u.name;
          d["user"] = u.user;
          d["bytes"] = u.bytes;
          d["buffers"] = u.buffers;
          d["uses_bpu"] = u.uses_bpu;
          users.append(d);
        }
        nb::dict d;
        d["regions"] = regions;
        d["capacity"] = r.capacity;
        d["largest_region"] = r.largest_region;
        d["spans_regions"] = r.spans_regions;
        d["used"] = r.used;
        d["free"] = r.free;
        d["users"] = users;
        d["complete"] = r.complete;
        return d;
      },
      nb::arg("proc") = "/proc", nb::arg("device_tree") = "/proc/device-tree",
      "BPU memory, read rather than allocated: the ION regions, what processes hold of them "
      "and the rest. See bpurt::bpuMemory. The paths are for tests.");

  m.def(
      "bpu_memory_of",
      [](int pid, const std::string& proc) { return bllm::bpuMemoryOf(pid, proc); },
      nb::arg("pid"), nb::arg("proc") = "/proc",
      "The ION buffers process `pid` holds, in bytes. See bpurt::bpuMemoryOf.");

  m.def("read_hbm_desc", &bllm::readHbmDesc, "path"_a, "index"_a = 0,
        "The description JSON embedded in an .hbm (\"\" if it has none). Official LLM 2.0 "
        "language graphs carry their HF configs + tokenizer here. Read from the file; the "
        "model is not loaded.");

  m.def(
      "resize_cubic_cv",
      [](nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> img, int width,
         int height) {
        const int h = (int)img.shape(0), w = (int)img.shape(1), c = (int)img.shape(2);
        if (width <= 0 || height <= 0) throw std::runtime_error("[bllm] bad target size");
        auto* out = new uint8_t[(size_t)width * height * c];
        nb::capsule owner(out, [](void* p) noexcept { delete[] (uint8_t*)p; });
        bllm::vision_detail::resizeCubicCv(img.data(), w, h, c, out, width, height);
        return nb::ndarray<nb::numpy, uint8_t, nb::ndim<3>>(
            out, {(size_t)height, (size_t)width, (size_t)c}, owner);
      },
      "image"_a, "width"_a, "height"_a,
      "cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC), bit for bit, without "
      "OpenCV: how an official LLM 2.0 VLM package's image is brought to its tower's side. "
      "Exposed so the equivalence can be checked against cv2.");

  m.def(
      "resize_bicubic_pil",
      [](nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> img, int width,
         int height) {
        const int h = (int)img.shape(0), w = (int)img.shape(1), c = (int)img.shape(2);
        if (width <= 0 || height <= 0) throw std::runtime_error("[bllm] bad target size");
        std::vector<uint8_t> dst;
        bllm::navit_detail::resizePil(img.data(), w, h, c, dst, width, height);
        auto* out = new uint8_t[dst.size()];
        std::memcpy(out, dst.data(), dst.size());
        nb::capsule owner(out, [](void* p) noexcept { delete[] (uint8_t*)p; });
        return nb::ndarray<nb::numpy, uint8_t, nb::ndim<3>>(
            out, {(size_t)height, (size_t)width, (size_t)c}, owner);
      },
      "image"_a, "width"_a, "height"_a,
      "PIL.Image.resize((width, height), BICUBIC) of an 8-bit image, bit for bit, without "
      "Pillow: how PaddleOCR-VL's processor resizes. Exposed so the equivalence can be "
      "checked against PIL.");
  m.def(
      "smart_resize",
      [](int height, int width, int min_pixels, int max_pixels, int factor) {
        int h = 0, w = 0;
        bllm::navit_detail::smartResize(height, width, min_pixels, max_pixels, factor, h, w);
        return std::make_pair(h, w);
      },
      "height"_a, "width"_a, "min_pixels"_a = 112896, "max_pixels"_a = 1003520, "factor"_a = 28,
      "(height, width) HF's PaddleOCR-VL smart_resize gives an image: both multiples of "
      "`factor`, the area within [min_pixels, max_pixels], the aspect ratio kept.");

  nb::class_<bllm::NativeSamplingParams>(m, "SamplingParams")
      .def(nb::init<>())
      .def_rw("temp", &bllm::NativeSamplingParams::temp)
      .def_rw("top_p", &bllm::NativeSamplingParams::top_p)
      .def_rw("top_k", &bllm::NativeSamplingParams::top_k)
      .def_rw("min_p", &bllm::NativeSamplingParams::min_p)
      .def_rw("typ_p", &bllm::NativeSamplingParams::typ_p)
      .def_rw("min_keep", &bllm::NativeSamplingParams::min_keep)
      .def_rw("rep_pen", &bllm::NativeSamplingParams::rep_pen)
      .def_rw("penalty_last_n", &bllm::NativeSamplingParams::penalty_last_n)
      .def_rw("penalty_freq", &bllm::NativeSamplingParams::penalty_freq)
      .def_rw("penalty_present", &bllm::NativeSamplingParams::penalty_present)
      .def_rw("max_new", &bllm::NativeSamplingParams::max_new)
      .def_rw("seed", &bllm::NativeSamplingParams::seed)
      .def_rw("eos", &bllm::NativeSamplingParams::eos)
      .def_rw("logit_bias", &bllm::NativeSamplingParams::logit_bias);

  nb::class_<bllm::NativeStats>(m, "Stats")
      .def_ro("ttft_ms", &bllm::NativeStats::ttft_ms)
      .def_ro("decode_tps", &bllm::NativeStats::decode_tps)
      .def_ro("ntok", &bllm::NativeStats::ntok)
      .def("__repr__", [](const bllm::NativeStats& s) {
        char b[96];
        std::snprintf(b, sizeof(b), "Stats(ttft_ms=%.1f, decode_tps=%.2f, ntok=%d)",
                      s.ttft_ms, s.decode_tps, s.ntok);
        return std::string(b);
      });

  nb::class_<bllm::NativeEngine>(m, "NativeEngine")
      .def(nb::init<const std::string&>(), "hbm"_a,
           "Load a .hbm (prefill+decode) on the BPU. libxlm is never touched.")
      .def("reset", &bllm::NativeEngine::reset, "Clear the conversation KV cache.")
      .def("feed", &bllm::NativeEngine::feed, "ids"_a,
           "Ingest token ids (a prompt or a new turn) into the cache.")
      .def(
          "generate",
          [](bllm::NativeEngine& e, const bllm::NativeSamplingParams& p, nb::object on_token) {
            std::function<bool(int)> cb;
            if (!on_token.is_none())
              cb = [on_token](int t) {   // a truthy return stops after this token
                nb::object r = on_token(t);
                return !r.is_none() && nb::cast<bool>(r);
              };
            return e.generate(p, cb);
          },
          "params"_a, "on_token"_a = nb::none(),
          "Generate up to params.max_new ids; stop on eos; on_token(id) streams. "
          "on_token may return True to stop early.")
      .def("last_stats", &bllm::NativeEngine::last_stats)
      .def_prop_ro("n_layers", &bllm::NativeEngine::n_layers)
      .def_prop_ro("n_kv", &bllm::NativeEngine::n_kv)
      .def_prop_ro("head_dim", &bllm::NativeEngine::head_dim)
      .def_prop_ro("cache_len", &bllm::NativeEngine::cache_len)
      .def_prop_ro("vocab", &bllm::NativeEngine::vocab)
      .def_prop_ro("position", &bllm::NativeEngine::position)
      .def_prop_ro(
          "runtime",
          [](bllm::NativeEngine& e) { return bllm::native_detail::runtimeName(e.runtime()); },
          "The BPU runtime the graphs run on: \"bpurt\" or \"dnn\" (libdnn).");

#ifdef BLLM_HAVE_TOKENIZERS
  // The unified, string-in/out session: load a model DIRECTORY (model.json),
  // auto-pick the hybrid/dense engine + tokenizer + ChatML, chat in one call.
  auto run = [](auto method, auto& llm, const std::string& text, int max_new, nb::object on_text,
                const std::vector<std::string>& stop) {
    std::function<void(const std::string&)> cb;
    if (!on_text.is_none())
      cb = [&on_text](const std::string& s) { nb::gil_scoped_acquire g; on_text(s); };
    std::string out;
    { nb::gil_scoped_release r; out = method(llm, text, max_new, cb, stop); }
    return out;
  };
  nb::class_<bllm::NativeLlm>(m, "NativeLlm")
      .def(nb::init<const std::string&>(), "model_dir"_a,
           "Load a model directory (model.json) — native engine + C++ tokenizer, no libxlm.")
      .def(
          "chat",
          [run](bllm::NativeLlm& llm, const std::string& msg, int max_new, nb::object on_text,
                const std::vector<std::string>& stop) {
            return run([](bllm::NativeLlm& l, const std::string& t, int n,
                          const std::function<void(const std::string&)>& c,
                          const std::vector<std::string>& st) { return l.chat(t, n, c, st); },
                       llm, msg, max_new, on_text, stop);
          },
          "message"_a, "max_new"_a = 400, "on_text"_a = nb::none(), "stop"_a = std::vector<std::string>(),
          "ChatML multi-turn (context persists); on_text(str) streams decoded deltas. "
          "stop=[...] ends the turn on any of those strings (trimmed from the reply).")
      .def(
          "generate",
          [run](bllm::NativeLlm& llm, const std::string& prompt, int max_new, nb::object on_text,
                const std::vector<std::string>& stop) {
            return run([](bllm::NativeLlm& l, const std::string& t, int n,
                          const std::function<void(const std::string&)>& c,
                          const std::vector<std::string>& st) { return l.generate(t, n, c, st); },
                       llm, prompt, max_new, on_text, stop);
          },
          "prompt"_a, "max_new"_a = 256, "on_text"_a = nb::none(), "stop"_a = std::vector<std::string>(),
          "Raw completion; on_text(str) streams decoded deltas. stop=[...] ends generation "
          "on any of those strings (trimmed from the reply).")
      .def("reset", &bllm::NativeLlm::reset, "Start a fresh conversation.")
      .def(
          "last_timing",
          [](bllm::NativeLlm& llm) {
            const auto t = llm.last_timing();
            return nb::make_tuple(t[0], t[1], t[2]);
          },
          "Per-token (prep_ms, infer_ms, sample_ms) of the last turn — host prep, "
          "BPU submit+wait, and vocabulary scan. Hybrid models only.")
      .def(
          "perplexity",
          [](bllm::NativeLlm& llm, const std::string& text) {
            double v; { nb::gil_scoped_release r; v = llm.perplexity(text); }
            return v;
          },
          "text"_a,
          "Teacher-forced perplexity of raw text (no chat template). Resets the "
          "conversation. libxlm's xlm_ppl on the native path.")
      .def("save_state", &bllm::NativeLlm::save_state, "path"_a,
           "Save the conversation KV(+SSM) state to a file (libxlm's path_prompt_cache): "
           "evaluate a shared prefix once, reload it later to skip re-prefill.")
      .def("load_state", &bllm::NativeLlm::load_state, "path"_a,
           "Restore a state saved by save_state(); generate() resumes bit-identically.")
      .def(
          "set_prefix",
          [](bllm::NativeLlm& llm, const std::string& shared_context) {
            nb::gil_scoped_release r; llm.set_prefix(shared_context);
          },
          "shared_context"_a = std::string(),
          "Prefill the system prompt + optional shared_context ONCE and snapshot it in memory. "
          "Then ask() each query against it without re-prefilling the prefix (RAG over a "
          "document, fixed system/tool context, few-shot exemplars). One-time cost here.")
      .def(
          "ask",
          [run](bllm::NativeLlm& llm, const std::string& query, int max_new, nb::object on_text,
                const std::vector<std::string>& stop) {
            return run([](bllm::NativeLlm& l, const std::string& t, int n,
                          const std::function<void(const std::string&)>& c,
                          const std::vector<std::string>& st) { return l.ask(t, n, c, st); },
                       llm, query, max_new, on_text, stop);
          },
          "query"_a, "max_new"_a = 400, "on_text"_a = nb::none(), "stop"_a = std::vector<std::string>(),
          "Answer query against the set_prefix() prefix, INDEPENDENTLY (does not accumulate "
          "across asks). Restores the prefix snapshot, so the prefix is never re-prefilled.")
      .def("clear_prefix", &bllm::NativeLlm::clear_prefix, "Drop the cached prefix.")
      .def_prop_ro("has_prefix", &bllm::NativeLlm::has_prefix)
      .def("set_sampling", &bllm::NativeLlm::set_sampling,
           "temp"_a = 0.0f, "top_p"_a = 1.0f, "top_k"_a = 0, "rep_pen"_a = 1.0f, "seed"_a = bllm::kSeedRandom,
           "min_p"_a = 0.0f, "typ_p"_a = 1.0f, "min_keep"_a = 1, "penalty_last_n"_a = 64,
           "penalty_freq"_a = 0.0f, "penalty_present"_a = 0.0f,
           "logit_bias"_a = std::unordered_map<int, float>{}, "logprobs"_a = -1,
           "Set sampling (temp<=0 => greedy). Full libxlm parity: top_k/top_p/min_p/typ_p "
           "(min_keep floors each filter) + repeat/freq/presence penalties over penalty_last_n. "
           "seed defaults to SEED_RANDOM (a fresh draw per generation); pass a value to make "
           "sampling reproducible. logit_bias={id: bias} forces (+) or bans (-) tokens, "
           "OpenAI's [-100, 100]. logprobs>=0 records per-token log probabilities with that "
           "many alternatives, read back with last_logprobs(). "
           "Applies to the next generate()/chat().")
      .def("token_bytes",
           [](bllm::NativeLlm& l, int id) {
             const std::string b = l.token_bytes(id);
             return nb::bytes(b.data(), b.size());
           },
           "id"_a,
           "The exact bytes token `id` contributes, as bytes (empty for control tokens). "
           "Unlike decode([id]) this survives a token that holds only part of a multi-byte "
           "character — decode() would return U+FFFD there.")
      .def("last_logprobs",
           [](bllm::NativeLlm& l) {
             nb::list out;
             for (const auto& t : l.last_logprobs()) {
               nb::list alts;
               for (const auto& a : t.top) alts.append(nb::make_tuple(a.first, a.second));
               nb::dict d;
               d["id"] = t.id;
               d["logprob"] = t.logprob;
               d["top"] = alts;
               out.append(d);
             }
             return out;
           },
           "Per-token logprobs of the last turn: [{id, logprob, top: [(id, logprob), ...]}], "
           "in generated order. Empty unless set_sampling(logprobs=N) was set for that turn. "
           "These are the RAW model log-probabilities (an exact full-vocab log-softmax), so "
           "temperature/penalties/logit_bias do not move them and the generated token need "
           "not be the top entry.")
      .def("set_grammar", &bllm::NativeLlm::set_grammar, "gbnf"_a, "root"_a = "root",
           "Constrain generation to a GBNF grammar (llama.cpp's format): only tokens that "
           "keep the grammar satisfiable can be sampled, so the reply is structurally "
           "guaranteed. \"\" clears it. Applies from the next turn; the grammar restarts at "
           "its root each turn.")
      .def("clear_grammar", &bllm::NativeLlm::clear_grammar, "Drop the grammar constraint.")
      .def_prop_ro("has_grammar", &bllm::NativeLlm::has_grammar)
      .def("set_stop", &bllm::NativeLlm::set_stop, "stop"_a,
           "Persistent stop strings for every following turn (a per-call stop=[...] overrides).")
      .def("set_thinking", &bllm::NativeLlm::set_thinking, "enabled"_a,
           "Qwen3.5 reasoning: enabled=False prefills an empty <think></think> so the model "
           "answers directly (faster, fewer tokens). enabled=True (default) reasons and shows "
           "the <think>...</think>. (/no_think in-message is unreliable; this prefill is.)")
      .def_prop_ro("thinking", &bllm::NativeLlm::thinking)
      .def("set_bpu_priority", &bllm::NativeLlm::set_bpu_priority, "priority"_a,
           "BPU queue priority 0..255 (default 0 = lowest, yields to a vision pipeline). "
           "Orders the queue; does not preempt a running graph.")
      .def_prop_ro("last_decode_tps", &bllm::NativeLlm::last_decode_tps)
      .def_prop_ro("last_ntok", &bllm::NativeLlm::last_ntok,
                   "Tokens the last turn actually generated (re-encoding the text undercounts).")
      .def_prop_ro("name", [](bllm::NativeLlm& l) { return l.config().name; })
      .def_prop_ro("arch", [](bllm::NativeLlm& l) { return l.config().arch; })
      .def_prop_ro("chat_config", [](bllm::NativeLlm& l) {
        // The manifest's chat block, for a server rendering its own prompts: the format,
        // the default system prompt and the template's think prefill on / off.
        const auto& c = l.config().chat;
        nb::dict d;
        d["format"] = c.format; d["system"] = c.system;
        d["im_start"] = c.im_start; d["im_end"] = c.im_end; d["bos"] = c.bos;
        d["think_on"] = c.think_on; d["think_off"] = c.think_off;
        d["thinking_default"] = c.thinking_default;
        d["dialect"] = c.dialect;
        return d;
      }, "The model's chat block: format, system, im_start/im_end, bos, think_on/off, "
         "thinking_default, dialect.")
      .def_prop_ro("thinking_switchable", &bllm::NativeLlm::thinking_switchable)
      .def_prop_ro("vocab_size", [](bllm::NativeLlm& l) { return l.tokenizer().vocab_size(); })
      .def("encode", [](bllm::NativeLlm& l, const std::string& s) { return l.tokenizer().encode(s); }, "text"_a)
      .def("decode", [](bllm::NativeLlm& l, const std::vector<int>& ids) { return l.tokenizer().decode(ids); }, "ids"_a)
      // ---- serving primitives: many states, one engine (session pool × prefix cache) ----
      // The payload is binary (KV/SSM rows + raw logits), so it crosses as bytes — a str
      // would send it through a UTF-8 decode it cannot survive.
      .def(
          "snapshot",
          [](bllm::NativeLlm& l) {
            std::string b;
            { nb::gil_scoped_release r; b = l.snapshot(); }
            return nb::bytes(b.data(), b.size());
          },
          "In-memory snapshot of the current context (same payload as save_state, no file). "
          "Cache it and restore() later to skip re-prefilling that prefix.")
      .def(
          "restore",
          [](bllm::NativeLlm& l, nb::bytes blob) {
            std::string s(blob.c_str(), blob.size());
            nb::gil_scoped_release r;
            l.restore(s);
          },
          "blob"_a,
          "Restore a snapshot(); generation resumes from it bit-identically. Rejected if the "
          "blob does not match this model's shape.")
      .def(
          "feed_ids",
          [](bllm::NativeLlm& l, const std::vector<int>& ids) {
            nb::gil_scoped_release r;
            l.feed_ids(ids);
          },
          "ids"_a,
          "Ingest token ids into the context WITHOUT decoding (the prefill half of "
          "generate()). Pair with decode_stream(); snapshot() in between to cache the prompt.")
      .def(
          "decode_stream",
          [](bllm::NativeLlm& llm, int max_new, nb::object on_text,
             const std::vector<std::string>& stop) {
            std::function<void(const std::string&)> cb;
            if (!on_text.is_none())
              cb = [&on_text](const std::string& s) { nb::gil_scoped_acquire g; on_text(s); };
            std::string out;
            { nb::gil_scoped_release r; out = llm.decode_stream(max_new, cb, stop); }
            return out;
          },
          "max_new"_a = 256, "on_text"_a = nb::none(), "stop"_a = std::vector<std::string>(),
          "Decode from the current context (the generation half of generate()). Feed the "
          "prompt with feed_ids() first.")
      .def_prop_ro("context_left", &bllm::NativeLlm::context_left,
                   "Tokens still free in the KV/SSM window. The window IS the context: "
                   "overflow raises rather than silently evicting.")
      .def_prop_ro("prefill_chunk", &bllm::NativeLlm::prefill_chunk,
                   "Prefill chunk width, 0 if this engine has no chunked prefill. Cache "
                   "snapshots at multiples of it: the dense engine batch-prefills runs of "
                   "this width and decode-steps the rest, and the two graphs differ "
                   "numerically under int8, so an unaligned split can change the reply.")
      .def_prop_ro("prefill_pads", &bllm::NativeLlm::prefill_pads,
                   "Hybrid engine: the prefill graph takes a padded chunk, so a prompt tail "
                   "shorter than prefill_chunk is one graph run rather than one decode step "
                   "per token.")
      .def_prop_rw("prefill_min_tail", &bllm::NativeLlm::prefill_min_tail,
                   &bllm::NativeLlm::set_prefill_min_tail,
                   "Hybrid engine: shortest tail sent as one padded chunk; shorter ones are "
                   "stepped. Above prefill_chunk, padding is off.")
      .def("request_cancel", &bllm::NativeLlm::request_cancel,
           "Stop the in-flight generation at the next token boundary. Thread-safe — call it "
           "from another thread while a generation runs (a server dropping a disconnected "
           "client). The context stays consistent; nothing is generated past the cancel.")
      .def_prop_ro("canceled", &bllm::NativeLlm::canceled,
                   "Whether the last generation ended on request_cancel().");

  // The multimodal session. Media arrives either as a path (decoded by stb/dr_wav)
  // or as a raw array — an HxWx3 uint8 frame, or 16 kHz mono float PCM — which is
  // what a camera/microphone pipeline already holds. A video is a dict:
  //   {"frames": [...], "fps": 2.0, "audio": pcm|path|None}
  using RgbArray = nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
  using PcmArray = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
  nb::class_<bllm::NativeVlm>(m, "NativeVlm")
      .def(nb::init<const std::string&>(), "model_dir"_a,
           "Load a multimodal model directory (model.json with a visual tower: omni, hybrid, "
           "or an official LLM 2.0 VLM package's synthesized dir).")
      .def(
          "chat",
          [](bllm::NativeVlm& vlm, const std::string& text, nb::list images, nb::list audios,
             nb::list videos, int max_new, nb::object on_text, const std::vector<std::string>& stop) {
            // deques: decoded media must not move, since the *Ref structs point into it.
            std::deque<bllm::OwnedImage> ownedImg;
            std::deque<bllm::OwnedAudio> ownedAu;
            auto asImage = [&](nb::handle h) -> bllm::ImageRGB {
              if (nb::isinstance<nb::str>(h)) {
                ownedImg.push_back(bllm::loadImageRGB(nb::cast<std::string>(h)));
                const auto& o = ownedImg.back();
                return {o.rgb.data(), o.width, o.height};
              }
              RgbArray a = nb::cast<RgbArray>(h);
              if (a.shape(2) != 3) throw std::runtime_error("[bllm] image array must be HxWx3 uint8");
              return {a.data(), (int)a.shape(1), (int)a.shape(0)};
            };
            auto asAudio = [&](nb::handle h) -> bllm::AudioPCM {
              if (nb::isinstance<nb::str>(h)) {
                ownedAu.push_back(bllm::loadAudio16k(nb::cast<std::string>(h)));
                const auto& o = ownedAu.back();
                return {o.samples.data(), o.samples.size()};
              }
              PcmArray a = nb::cast<PcmArray>(h);
              return {a.data(), a.shape(0)};
            };

            std::vector<bllm::ImageRGB> imgs;
            for (nb::handle h : images) imgs.push_back(asImage(h));
            std::vector<bllm::AudioPCM> aus;
            for (nb::handle h : audios) aus.push_back(asAudio(h));
            std::vector<bllm::VideoClip> vids;
            for (nb::handle h : videos) {
              nb::dict d = nb::cast<nb::dict>(h);
              bllm::VideoClip v;
              if (d.contains("fps")) v.fps = nb::cast<double>(d["fps"]);
              if (!d.contains("frames")) throw std::runtime_error("[bllm] video dict needs 'frames'");
              for (nb::handle fh : nb::cast<nb::list>(d["frames"])) v.frames.push_back(asImage(fh));
              if (d.contains("audio") && !d["audio"].is_none()) v.audio = asAudio(d["audio"]);
              vids.push_back(std::move(v));
            }

            std::function<void(const std::string&)> cb;
            if (!on_text.is_none())
              cb = [&on_text](const std::string& s) { nb::gil_scoped_acquire g; on_text(s); };
            std::string out;
            { nb::gil_scoped_release r; out = vlm.chat(text, imgs, aus, vids, max_new, cb, stop); }
            return out;
          },
          "text"_a, "images"_a = nb::list(), "audios"_a = nb::list(), "videos"_a = nb::list(),
          "max_new"_a = 256, "on_text"_a = nb::none(), "stop"_a = std::vector<std::string>(),
          "Answer a turn of text + images (paths or HxWx3 uint8) + audio (wav paths or "
          "16 kHz mono float32) + videos ({'frames':[...], 'fps':2.0, 'audio':pcm|path}); "
          "on_text(str) streams. stop=[...] ends the answer on any of those strings.")
      .def(
          "append_turn",
          [](bllm::NativeVlm& vlm, const std::string& text, nb::list images,
             const std::string& reply) {
            std::deque<bllm::OwnedImage> ownedImg;
            std::vector<bllm::ImageRGB> imgs;
            for (nb::handle h : images) {
              if (nb::isinstance<nb::str>(h)) {
                ownedImg.push_back(bllm::loadImageRGB(nb::cast<std::string>(h)));
                const auto& o = ownedImg.back();
                imgs.push_back({o.rgb.data(), o.width, o.height});
              } else {
                RgbArray a = nb::cast<RgbArray>(h);
                if (a.shape(2) != 3) throw std::runtime_error("[bllm] image array must be HxWx3 uint8");
                imgs.push_back({a.data(), (int)a.shape(1), (int)a.shape(0)});
              }
            }
            nb::gil_scoped_release r;
            vlm.append_turn(text, imgs, reply);
          },
          "text"_a, "images"_a = nb::list(), "reply"_a,
          "Replay a turn (text + images) we already know the reply to — prefill only, "
          "no decode. For a stateless HTTP server replaying history it did not just "
          "generate itself: skips the wasted (and, since sampling is stochastic, "
          "possibly non-reproducing) decode of a reply the caller already has.")
      // Live streaming: push camera frames / mic PCM as they arrive, ask any time.
      .def("stream_begin", &bllm::NativeVlm::stream_begin, "fps"_a = 2.0, "with_audio"_a = true,
           "Open a live media turn. fps<=0 means audio only.")
      .def(
          "stream_frame",
          [](bllm::NativeVlm& vlm, RgbArray a) {
            if (a.shape(2) != 3) throw std::runtime_error("[bllm] frame must be HxWx3 uint8");
            nb::gil_scoped_release r;
            vlm.stream_frame({a.data(), (int)a.shape(1), (int)a.shape(0)});
          },
          "frame"_a, "Push one HxWx3 uint8 frame.")
      .def(
          "stream_audio",
          [](bllm::NativeVlm& vlm, PcmArray a) {
            nb::gil_scoped_release r;
            vlm.stream_audio(a.data(), a.shape(0));
          },
          "pcm"_a, "Push 16 kHz mono float32 samples.")
      .def(
          "stream_ask",
          [](bllm::NativeVlm& vlm, const std::string& text, int max_new, nb::object on_text,
             const std::vector<std::string>& stop) {
            std::function<void(const std::string&)> cb;
            if (!on_text.is_none())
              cb = [&on_text](const std::string& s) { nb::gil_scoped_acquire g; on_text(s); };
            std::string out;
            { nb::gil_scoped_release r; out = vlm.stream_ask(text, max_new, cb, stop); }
            return out;
          },
          "text"_a, "max_new"_a = 256, "on_text"_a = nb::none(), "stop"_a = std::vector<std::string>(),
          "Close the live media block, ask, and generate. stop=[...] ends on any of those strings.")
      .def_prop_ro("streaming", &bllm::NativeVlm::streaming)
      .def_prop_ro("context_left", &bllm::NativeVlm::context_left)
      .def_prop_ro("tokens_used", &bllm::NativeVlm::tokens_used)
      .def_prop_ro("video_tokens_per_second", &bllm::NativeVlm::video_tokens_per_second)
      .def("reset", &bllm::NativeVlm::reset, "Start a fresh conversation.")
      .def("set_sampling", &bllm::NativeVlm::set_sampling,
           "temp"_a = 0.0f, "top_p"_a = 1.0f, "top_k"_a = 0, "rep_pen"_a = 1.0f, "seed"_a = bllm::kSeedRandom,
           "min_p"_a = 0.0f, "typ_p"_a = 1.0f, "min_keep"_a = 1, "penalty_last_n"_a = 64,
           "penalty_freq"_a = 0.0f, "penalty_present"_a = 0.0f,
           "logit_bias"_a = std::unordered_map<int, float>{})
      .def("set_stop", &bllm::NativeVlm::set_stop, "stop"_a,
           "Persistent stop strings for every following turn (a per-call stop=[...] overrides).")
      .def("set_thinking", &bllm::NativeVlm::set_thinking, "enabled"_a,
           "Qwen3.5 reasoning: enabled=False prefills an empty <think></think> so the model "
           "answers directly (faster, fewer tokens). enabled=True (default) reasons and shows "
           "the <think>...</think>. Same mechanism as NativeLlm.set_thinking.")
      .def_prop_ro("thinking", &bllm::NativeVlm::thinking)
      .def("set_bpu_priority", &bllm::NativeVlm::set_bpu_priority, "priority"_a,
           "BPU queue priority 0..255 for the text + vision + audio graphs.")
      .def_prop_ro("vision_tokens", &bllm::NativeVlm::vision_tokens)
      .def_prop_ro("vision_image_size", &bllm::NativeVlm::vision_image_size)
      .def_prop_ro("last_image_grid", &bllm::NativeVlm::last_image_grid,
                   "NaViT tower (PaddleOCR-VL): (rows, cols) of decoder tokens the last image "
                   "took; (0, 0) for a fixed-size tower.")
      .def_prop_ro("last_image_bucket", &bllm::NativeVlm::last_image_bucket,
                   "NaViT tower: the patch-count bucket the last image ran in; 0 otherwise.")
      .def(
          "chat_rows",
          [](bllm::NativeVlm& vlm, const std::string& text,
             nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> rows, int rows_h,
             int rows_w, int max_new) {
            if ((size_t)rows_h * rows_w != rows.shape(0))
              throw std::runtime_error("[bllm] rows must hold rows_h * rows_w image tokens");
            nb::gil_scoped_release nogil;
            return vlm.chat_rows(text, rows.data(), rows_h, rows_w, max_new);
          },
          "text"_a, "rows"_a, "rows_h"_a, "rows_w"_a, "max_new"_a = 256,
          "One turn whose image is given as decoder rows ([rows_h*rows_w, hidden], raster order) "
          "instead of pixels — e.g. a float reference's image features, to measure the decoder "
          "apart from the vision tower.")
      .def(
          "encode_image",
          [](bllm::NativeVlm& vlm, nb::handle h) {
            bllm::OwnedImage owned;
            bllm::ImageRGB im;
            if (nb::isinstance<nb::str>(h)) {
              owned = bllm::loadImageRGB(nb::cast<std::string>(h));
              im = {owned.rgb.data(), owned.width, owned.height};
            } else {
              RgbArray a = nb::cast<RgbArray>(h);
              if (a.shape(2) != 3) throw std::runtime_error("[bllm] image array must be HxWx3 uint8");
              im = {a.data(), (int)a.shape(1), (int)a.shape(0)};
            }
            std::vector<float> rows = vlm.encode_image(im);
            const auto grid = vlm.last_image_grid();
            const size_t n = (size_t)grid.first * grid.second, H = rows.size() / std::max<size_t>(n, 1);
            float* out = new float[rows.size()];
            std::memcpy(out, rows.data(), rows.size() * sizeof(float));
            nb::capsule owner(out, [](void* p) noexcept { delete[] (float*)p; });
            return nb::ndarray<nb::numpy, float>(out, {n, H}, owner);
          },
          "image"_a,
          "NaViT tower (PaddleOCR-VL) only: one image's decoder rows, [rows*cols, hidden], "
          "without touching the conversation.")
      .def_prop_ro("has_audio", &bllm::NativeVlm::has_audio)
      .def_prop_ro("last_decode_tps", &bllm::NativeVlm::last_decode_tps)
      .def_prop_ro("last_ntok", &bllm::NativeVlm::last_ntok,
                   "Tokens the last turn generated (the engine's count).")
      .def_prop_ro("last_ttft_ms", &bllm::NativeVlm::last_ttft_ms)
      .def("encode", &bllm::NativeVlm::encode, "text"_a,
           "Plain tokenizer encode (no ChatML wrapping) — a token count for usage "
           "accounting, not a way to feed text.")
      .def_prop_ro("name", [](bllm::NativeVlm& v) { return v.config().name; });

  // ── speech recognition (official Qwen3-ASR packages) ───────────────────────
  nb::class_<bllm::NativeAsr>(m, "NativeAsr")
      .def(nb::init<const std::string&>(), "model_dir"_a,
           "Load an arch=\"asr\" model dir (an official Qwen3-ASR package's synthesized dir).")
      .def(
          "transcribe",
          [](bllm::NativeAsr& asr, nb::handle audio, const std::string& language,
             const std::string& context, int max_new, double chunk_seconds, nb::object on_text,
             bool rescue_empty) {
            bllm::OwnedAudio owned;
            if (nb::isinstance<nb::str>(audio)) {
              owned = bllm::loadAudio16k(nb::cast<std::string>(audio));
            } else {
              PcmArray a = nb::cast<PcmArray>(audio);
              owned.samples.assign(a.data(), a.data() + a.shape(0));   // owned: GIL is released
            }
            bllm::AsrOptions o;
            o.language = language;
            o.context = context;
            o.max_new = max_new;
            o.chunk_seconds = chunk_seconds;
            o.rescue_empty = rescue_empty;
            std::function<void(const std::string&)> cb;
            if (!on_text.is_none())
              cb = [&on_text](const std::string& s) { nb::gil_scoped_acquire g; on_text(s); };
            bllm::AsrResult r;
            {
              nb::gil_scoped_release rel;
              r = asr.transcribe(owned.samples.data(), owned.samples.size(), o, cb);
            }
            nb::dict d;
            d["text"] = r.text;
            d["language"] = r.language;
            d["raw"] = r.raw;
            d["chunks"] = r.chunks;
            d["ntok"] = r.ntok;
            d["audio_seconds"] = r.audio_seconds;
            d["e2e_ms"] = r.e2e_ms;
            d["ttft_ms"] = r.ttft_ms;
            d["decode_tps"] = r.decode_tps;
            d["rtf"] = r.rtf();
            return d;
          },
          "audio"_a, "language"_a = "", "context"_a = "", "max_new"_a = 0,
          "chunk_seconds"_a = 0.0, "on_text"_a = nb::none(), "rescue_empty"_a = true,
          "Transcribe a wav path or 16 kHz mono float32 PCM. language='' lets the model "
          "name it; on_text(str) streams the transcript; rescue_empty=False takes an empty "
          "reply as given. Returns a dict (text, language, chunks, ntok, audio_seconds, "
          "e2e_ms, ttft_ms, decode_tps, rtf).")
      .def_prop_ro("default_chunk_seconds", &bllm::NativeAsr::default_chunk_seconds)
      .def_prop_ro("name", [](bllm::NativeAsr& a) { return a.config().name; });
#endif

#ifdef BLLM_HAVE_TOKENIZERS
  // ── pi0.5 (openpi VLA) ─────────────────────────────────────────────────────
  // A policy, not a chat session: images and a sentence in, an action chunk out.
  // Images arrive as interleaved RGB8 `uint8[h, w, 3]`, which is what a camera
  // pipeline hands you; actions come back as `float32[horizon, action_dim]` in
  // the dataset's own units, already unnormalised.
  nb::class_<bllm::Pi05Policy>(m, "Pi05Policy")
      .def("__init__",
           [](bllm::Pi05Policy* self, const std::string& dir) {
             auto cfg = bllm::loadModelConfig(dir);
             if (!cfg.is_pi05())
               throw std::runtime_error("[pi05] " + dir + " is arch=" + cfg.arch);
             new (self) bllm::Pi05Policy(cfg);
           },
           "model_dir"_a, "Load a pi05 model package.")
      .def("act",
           [](bllm::Pi05Policy& p,
              nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig> image,
              nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig> wrist,
              const std::string& prompt,
              std::optional<nb::ndarray<const float, nb::c_contig>> noise) {
             if (image.shape(2) != 3 || wrist.shape(2) != 3)
               throw std::runtime_error("[pi05] images must be interleaved RGB8 [h, w, 3]");
             bllm::Pi05Observation obs;
             obs.image = image.data();
             obs.image_h = (int)image.shape(0);
             obs.image_w = (int)image.shape(1);
             obs.wrist_image = wrist.data();
             obs.wrist_h = (int)wrist.shape(0);
             obs.wrist_w = (int)wrist.shape(1);
             obs.prompt = prompt;
             std::vector<float> a;
             {
               nb::gil_scoped_release nogil;
               a = p.act(obs, noise ? noise->data() : nullptr);
             }
             const size_t H = (size_t)p.horizon(), A = (size_t)p.actionDim();
             float* out = new float[H * A];
             std::copy(a.begin(), a.end(), out);
             nb::capsule owner(out, [](void* q) noexcept { delete[] (float*)q; });
             return nb::ndarray<nb::numpy, float>(out, {H, A}, owner);
           },
           "image"_a, "wrist_image"_a, "prompt"_a, "noise"_a = nb::none(),
           "One observation -> [horizon, action_dim] actions. `noise` pins the "
           "flow-matching latent: pi0.5 integrates from a Gaussian, so without it "
           "two runs of the same policy differ by more than a port defect does.")
      .def("seed", &bllm::Pi05Policy::seed, "seed"_a,
           "Seed the latent RNG used when `act(noise=None)`.")
      .def_prop_ro("horizon", &bllm::Pi05Policy::horizon)
      .def_prop_ro("action_dim", &bllm::Pi05Policy::actionDim);

  // SmolVLA (LeRobot). Same shape of API as Pi05Policy, with one difference that
  // is not cosmetic: SmolVLA reads proprioception. `embed_prefix` projects the
  // state into a prefix token, so `state` is part of the observation rather than
  // accepted-and-ignored the way pi05_libero's is.
  nb::class_<bllm::SmolVlaPolicy>(m, "SmolVlaPolicy")
      .def("__init__",
           [](bllm::SmolVlaPolicy* self, const std::string& dir) {
             auto cfg = bllm::loadModelConfig(dir);
             if (!cfg.is_smolvla())
               throw std::runtime_error("[smolvla] " + dir + " is arch=" + cfg.arch);
             new (self) bllm::SmolVlaPolicy(cfg);
           },
           "model_dir"_a, "Load a smolvla model package.")
      .def("act",
           [](bllm::SmolVlaPolicy& p,
              nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig> image,
              nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig> wrist,
              const std::string& prompt,
              std::optional<nb::ndarray<const float, nb::c_contig>> state,
              std::optional<nb::ndarray<const float, nb::c_contig>> noise) {
             if (image.shape(2) != 3 || wrist.shape(2) != 3)
               throw std::runtime_error("[smolvla] images must be interleaved RGB8 [h, w, 3]");
             if (state && (int)state->size() != p.stateDim())
               throw std::runtime_error("[smolvla] state must be " +
                                        std::to_string(p.stateDim()) + " values");
             bllm::SmolVlaObservation obs;
             obs.image = image.data();
             obs.image_h = (int)image.shape(0);
             obs.image_w = (int)image.shape(1);
             obs.wrist_image = wrist.data();
             obs.wrist_h = (int)wrist.shape(0);
             obs.wrist_w = (int)wrist.shape(1);
             obs.state = state ? state->data() : nullptr;
             obs.prompt = prompt;
             std::vector<float> a;
             {
               nb::gil_scoped_release nogil;
               a = p.act(obs, noise ? noise->data() : nullptr);
             }
             const size_t H = (size_t)p.horizon(), A = (size_t)p.actionDim();
             float* out = new float[H * A];
             std::copy(a.begin(), a.end(), out);
             nb::capsule owner(out, [](void* q) noexcept { delete[] (float*)q; });
             return nb::ndarray<nb::numpy, float>(out, {H, A}, owner);
           },
           "image"_a, "wrist_image"_a, "prompt"_a, "state"_a = nb::none(),
           "noise"_a = nb::none(),
           "One observation -> [horizon, action_dim] actions in the dataset's own "
           "units. `state` is the robot's proprioception (the package says how many "
           "values); `noise` pins the flow-matching latent, without which two runs "
           "of the same policy differ by position max|d| ~0.4 — more than this port "
           "differs from the GPU reference.")
      .def("seed", &bllm::SmolVlaPolicy::seed, "seed"_a,
           "Seed the latent RNG used when `act(noise=None)`.")
      .def_prop_ro("horizon", &bllm::SmolVlaPolicy::horizon)
      .def_prop_ro("action_dim", &bllm::SmolVlaPolicy::actionDim)
      .def_prop_ro("state_dim", &bllm::SmolVlaPolicy::stateDim);
#endif
}
