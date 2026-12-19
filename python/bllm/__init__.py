"""BLLM — BPU LLM runtime for RDK S100 (Python API).

One engine: the self-built native one, on the BPU through bpurt (the BPU runtime BLLM and BCDL share; the
vendor's libdnn for any file bpurt refuses). ``bllm.load(path)`` loads any model — a
native ``model.json`` package, or a bare ``.hbm`` + a tokenizer dir (an OE-LLM package,
whose manifest is synthesized on the fly) — and hands back a uniform chat/stream session.

    import bllm
    llm = bllm.load("qwen3.5-0.8b")          # hybrid SSM package
    for chunk in llm.stream_chat("你好"):     # streaming generator
        print(chunk, end="", flush=True)

    llm = bllm.load("Qwen2.5_1.5B.hbm",       # bare .hbm + tokenizer dir
                    tokenizer_dir="Qwen2.5_1.5B_config/")
    print(llm.chat("你好"))

The old libxlm (OE-LLM SDK) backend was removed once the native runtime proved a validated
superset.
"""

from __future__ import annotations

import os
import queue
import threading
from typing import Callable, Iterator, Optional

# The native engine + unified NativeSession need only the BPU runtimes + the C++
# tokenizer. The extension is absent on a dev host, so import it tolerantly.
__version__ = "0.13.0"   # keep in sync with CMakeLists.txt project(... VERSION ...)
try:
    from ._bllm_native import (  # noqa: F401
        NativeEngine,
        NativeLlm as _NativeLlm,
        NativeVlm as _NativeVlm,
    )
    _HAVE_NATIVE = True
except ImportError:
    _HAVE_NATIVE = False
try:
    from ._bllm_native import NativeAsr as _NativeAsr  # noqa: F401
    _HAVE_ASR = True
except ImportError:
    _HAVE_ASR = False

# `seed` sentinel: draw a fresh seed for every generation. Mirrors llama.cpp's
# LLAMA_DEFAULT_SEED, and is the default — a fixed default seed makes temperature
# useless, because the sampler is rebuilt per generation and replays the same random
# stream every turn. Pass any other value for reproducible sampling.
SEED_RANDOM = 0xFFFFFFFF

# JSON Schema -> GBNF. Pure text, no runtime behind it, so it imports even on a dev host
# with no extension built — which is also where its tests run.
from ._grammar import gbnf_literal, json_grammar, json_object_grammar  # noqa: E402

# `__all__` is built from what actually imported: on a dev host the extension is absent
# and `from bllm import *` should still degrade quietly rather than name a missing symbol.
__all__ = ["__version__"]


def _run_async(fn):
    """Run a blocking generate on a background thread and hand back a Future. The native
    call releases the GIL, so this is a real async submission — libxlm's xlm_infer_async
    intent, at the Python level. One generation at a time per session (a session serialises
    on its single BPU handle); use separate sessions for true concurrency."""
    from concurrent.futures import Future
    fut: "Future[str]" = Future()

    def run() -> None:
        if not fut.set_running_or_notify_cancel():
            return
        try:
            fut.set_result(fn())
        except BaseException as e:  # noqa: BLE001 — surfaced through the Future
            fut.set_exception(e)

    threading.Thread(target=run, daemon=True).start()
    return fut


def _stream(generate_call) -> "Iterator[str]":
    """Turn a blocking generate(on_token=...) into a lazy generator: run it on a
    worker thread (the native call releases the GIL) and drain a queue here."""
    q: "queue.Queue[object]" = queue.Queue()
    sentinel = object()
    error: list[BaseException] = []

    def run() -> None:
        try:
            generate_call(q.put)
        except BaseException as e:  # surface on the consumer thread
            error.append(e)
        finally:
            q.put(sentinel)

    threading.Thread(target=run, daemon=True).start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        yield item  # type: ignore[misc]
    if error:
        raise error[0]


if _HAVE_NATIVE:

    class NativeSession:
        """Unified native LLM session — no libxlm, no manual tokenization.

        Load a model DIRECTORY (with a ``model.json`` manifest); the right engine
        (hybrid Gated-DeltaNet for Qwen3.5, or dense KV for Qwen2.5/DeepSeek/…) and
        the tokenizer + ChatML template are all resolved automatically.

            import bllm
            llm = bllm.NativeSession("/path/to/model_dir")
            for chunk in llm.stream_chat("你好"):
                print(chunk, end="", flush=True)
        """

        def __init__(self, model_dir: str) -> None:
            self._llm = _NativeLlm(model_dir)

        @property
        def name(self) -> str:
            return self._llm.name

        @property
        def arch(self) -> str:
            return self._llm.arch

        @property
        def vocab_size(self) -> int:
            return self._llm.vocab_size

        def reset(self) -> None:
            """Start a fresh conversation."""
            self._llm.reset()

        def set_sampling(self, temp: float = 0.0, top_p: float = 1.0, top_k: int = 0,
                         rep_pen: float = 1.0, seed: int = SEED_RANDOM, min_p: float = 0.0,
                         typ_p: float = 1.0, min_keep: int = 1, penalty_last_n: int = 64,
                         penalty_freq: float = 0.0, penalty_present: float = 0.0,
                         logit_bias: "dict[int, float] | None" = None,
                         logprobs: int = -1) -> "NativeSession":
            """Configure sampling (temp<=0 => greedy). Full libxlm parity: top_k / top_p /
            min_p / typ_p (min_keep floors each filter) and repeat / frequency / presence
            penalties over the last penalty_last_n tokens. seed defaults to SEED_RANDOM (a fresh
            draw per generation, so temperature actually varies); pass a value to make
            sampling reproducible. logit_bias={token_id: bias} forces (+) or bans (-) specific
            tokens on OpenAI's [-100, 100] scale. logprobs>=0 records per-token log
            probabilities (with that many alternatives each) for the next turn, read back via
            last_logprobs(). Returns self for chaining."""
            self._llm.set_sampling(temp, top_p, top_k, rep_pen, seed, min_p, typ_p,
                                   min_keep, penalty_last_n, penalty_freq, penalty_present,
                                   dict(logit_bias or {}), int(logprobs))
            return self

        def set_grammar(self, gbnf: str, root: str = "root") -> "NativeSession":
            """Constrain generation to a GBNF grammar (llama.cpp's format).

            Structured output that is guaranteed rather than requested: at every step only
            the tokens that keep the grammar satisfiable can be sampled, so a reply that
            claims to be JSON parses. `""` clears the constraint. The grammar restarts at
            its root for each turn. Returns self for chaining.

                sess.set_grammar('root ::= "yes" | "no"\\n')
                sess.set_grammar(bllm.json_grammar())          # any JSON value
                sess.set_grammar(bllm.json_object_grammar())   # any JSON object
                sess.set_grammar(bllm.json_grammar(schema))    # a specific shape
            """
            self._llm.set_grammar(gbnf, root)
            return self

        def clear_grammar(self) -> "NativeSession":
            """Drop the grammar constraint."""
            self._llm.clear_grammar()
            return self

        @property
        def has_grammar(self) -> bool:
            return self._llm.has_grammar

        def token_bytes(self, token_id: int) -> bytes:
            """The exact bytes a token contributes (empty for control tokens).

            `decode([id])` cannot answer this: a token holding part of a multi-byte
            character decodes to U+FFFD, so per-token byte reporting (OpenAI's logprobs
            `bytes`) would corrupt any CJK the tokenizer split."""
            return self._llm.token_bytes(int(token_id))

        def last_logprobs(self) -> "list[dict]":
            """Per-token logprobs of the last turn: [{id, logprob, top: [(id, logprob), ...]}].

            Empty unless set_sampling(logprobs=N) was in force for that turn. The values are
            the RAW model log-probabilities — an exact full-vocab log-softmax — so they do not
            move with temperature, the penalties or logit_bias, and the generated token is not
            necessarily the top entry (sampling drew it from the adjusted distribution)."""
            return self._llm.last_logprobs()

        def set_thinking(self, enabled: bool) -> "NativeSession":
            """Reasoning toggle. enabled=False prefills the template's "off" tail (Qwen3/3.5:
            an empty <think></think>) so the model answers DIRECTLY; enabled=True prefills its
            "on" tail and the model reasons, the <think>...</think> shown. What each side
            renders, and the default, come from the model's chat block (`chat_config`): a
            checkpoint without a think mode, or one that always thinks, renders the same
            either way (`thinking_switchable` is False). The in-message /no_think soft switch
            is unreliable; this prefill is."""
            self._llm.set_thinking(bool(enabled))
            return self

        @property
        def thinking(self) -> bool:
            return self._llm.thinking

        @property
        def thinking_switchable(self) -> bool:
            """Whether set_thinking() changes anything for this model."""
            return self._llm.thinking_switchable

        @property
        def chat_config(self) -> dict:
            """The model's chat block (format, system, think_on/think_off, thinking_default …),
            for callers rendering their own prompts, e.g. the OpenAI server."""
            return dict(self._llm.chat_config)

        def set_stop(self, stop: "list[str]") -> "NativeSession":
            """Persistent stop strings: end each turn as soon as any appears in the reply,
            trimmed from both the stream and the return value. A per-call ``stop=`` on
            chat()/generate() overrides. Returns self for chaining."""
            self._llm.set_stop(list(stop))
            return self

        def set_bpu_priority(self, priority: int) -> "NativeSession":
            """BPU queue priority 0..255 (default 0 = lowest, so a co-resident vision
            pipeline wins the queue).

            Priority is relative, and it only bites where the running graph offers
            preemption points. Protecting a vision pipeline's latency needs BOTH the
            LLM below it in priority AND an .hbm compiled with `--max_time_per_fc`.
            Measured on S100P (yolo26s p99, LLM decoding): 41.3 ms with neither,
            13.5 ms with priority alone, 2.95 ms with both (2.06 ms when CV runs alone).
            """
            self._llm.set_bpu_priority(priority)
            return self

        @property
        def last_decode_tps(self) -> float:
            return self._llm.last_decode_tps

        @property
        def last_ntok(self) -> int:
            """Tokens the last turn actually generated. Use this, not len(encode(reply)):
            re-encoding merges tokens, so a reply cut at max_new would look finished."""
            return self._llm.last_ntok

        def chat(self, message: str, max_new: int = 400,
                 on_text: "Optional[Callable[[str], None]]" = None,
                 stop: "Optional[list[str]]" = None) -> str:
            """ChatML multi-turn; returns the full reply (and streams to on_text).
            stop=[...] ends the turn on any of those strings (trimmed from the reply)."""
            return self._llm.chat(message, max_new, on_text, list(stop) if stop else [])

        def generate(self, prompt: str, max_new: int = 256,
                     on_text: "Optional[Callable[[str], None]]" = None,
                     stop: "Optional[list[str]]" = None) -> str:
            """Raw completion; returns the full text (and streams to on_text).
            stop=[...] ends generation on any of those strings (trimmed)."""
            return self._llm.generate(prompt, max_new, on_text, list(stop) if stop else [])

        def stream_chat(self, message: str, max_new: int = 400,
                        stop: "Optional[list[str]]" = None) -> "Iterator[str]":
            """Chat as a lazy generator of decoded text chunks."""
            s = list(stop) if stop else []
            return _stream(lambda cb: self._llm.chat(message, max_new, cb, s))

        def stream(self, prompt: str, max_new: int = 256,
                   stop: "Optional[list[str]]" = None) -> "Iterator[str]":
            """Raw completion as a lazy generator of decoded text chunks."""
            s = list(stop) if stop else []
            return _stream(lambda cb: self._llm.generate(prompt, max_new, cb, s))

        def chat_async(self, message: str, max_new: int = 400,
                       on_text: "Optional[Callable[[str], None]]" = None,
                       stop: "Optional[list[str]]" = None):
            """Non-blocking chat → concurrent.futures.Future[str] (libxlm's xlm_infer_async
            intent). One generation at a time per session."""
            s = list(stop) if stop else []
            return _run_async(lambda: self._llm.chat(message, max_new, on_text, s))

        def generate_async(self, prompt: str, max_new: int = 256,
                           on_text: "Optional[Callable[[str], None]]" = None,
                           stop: "Optional[list[str]]" = None):
            """Non-blocking raw completion → concurrent.futures.Future[str]."""
            s = list(stop) if stop else []
            return _run_async(lambda: self._llm.generate(prompt, max_new, on_text, s))

        def last_timing(self) -> "tuple[float, float, float]":
            """Per-token (prep_ms, infer_ms, sample_ms) of the last turn.

            The BPU graph's own time is measurable independently (hrt_model_exec
            perf), so this is what makes the remainder attributable: host prep
            (embed + rope + mask + cache clean), the submit/wait around the graph,
            and the vocabulary scan the sampler does. Hybrid models only.
            """
            return self._llm.last_timing()

        def perplexity(self, text: str) -> float:
            """Teacher-forced perplexity of raw `text` under the model (no chat template).
            Resets the conversation. The native equivalent of libxlm's xlm_ppl."""
            return self._llm.perplexity(text)

        def save_state(self, path: str) -> "NativeSession":
            """Save the conversation's KV(+SSM) state to a file — libxlm's path_prompt_cache.
            Feed a shared prefix once, save, and reload it later to skip re-prefill."""
            self._llm.save_state(path)
            return self

        def load_state(self, path: str) -> "NativeSession":
            """Restore a state written by save_state(); chat()/generate() resume from it
            bit-identically. The state is bound to this model."""
            self._llm.load_state(path)
            return self

        def set_prefix(self, shared_context: str = "") -> "NativeSession":
            """Prefill the system prompt + optional `shared_context` ONCE and snapshot it in
            memory. Then ask() each query against it without re-prefilling the (possibly long)
            prefix — RAG over a document, a fixed system/tool context, few-shot exemplars.
            The one-time prefix prefill runs here; chunked prefill (roadmap) speeds that up."""
            self._llm.set_prefix(shared_context)
            return self

        def ask(self, query: str, max_new: int = 400,
                on_text: "Optional[Callable[[str], None]]" = None,
                stop: "Optional[list[str]]" = None) -> str:
            """Answer `query` against the set_prefix() prefix, INDEPENDENTLY (each ask restores
            the prefix — no accumulation). Returns the full reply (and streams to on_text)."""
            return self._llm.ask(query, max_new, on_text, list(stop) if stop else [])

        def stream_ask(self, query: str, max_new: int = 400,
                       stop: "Optional[list[str]]" = None) -> "Iterator[str]":
            """ask() as a lazy generator of decoded text chunks."""
            s = list(stop) if stop else []
            return _stream(lambda cb: self._llm.ask(query, max_new, cb, s))

        @property
        def has_prefix(self) -> bool:
            """Whether a reusable prefix is set (via set_prefix())."""
            return self._llm.has_prefix

        def clear_prefix(self) -> "NativeSession":
            """Drop the cached prefix set by set_prefix()."""
            self._llm.clear_prefix()
            return self

        def encode(self, text: str) -> "list[int]":
            """Tokenize `text` to token ids with the model's C++ tokenizer."""
            return self._llm.encode(text)

        def decode(self, ids: "list[int]") -> str:
            """Detokenize `ids` back to text with the model's C++ tokenizer."""
            return self._llm.decode(list(ids))

        # ---- serving primitives ------------------------------------------------------
        # set_prefix()/ask() serve ONE fixed prefix. A server juggling many conversations
        # holds many states and picks one per request, so it drives the snapshot itself:
        #
        #     ids = sess.encode(prompt)
        #     blob, n = cache.match(ids)          # longest cached prefix of ids
        #     sess.restore(blob) if blob else sess.reset()
        #     sess.feed_ids(ids[n:])              # prefill only what is new
        #     cache.put(ids, sess.snapshot())     # state == the whole prompt
        #     for piece in sess.stream_decode(max_new): ...

        def snapshot(self) -> bytes:
            """Snapshot the current context as a byte blob (no file, unlike save_state)."""
            return self._llm.snapshot()

        def restore(self, blob: bytes) -> "NativeSession":
            """Restore a snapshot(); generation resumes from it bit-identically. Raises if
            the blob does not match this model."""
            self._llm.restore(blob)
            return self

        def feed_ids(self, ids: "list[int]") -> "NativeSession":
            """Ingest token ids without decoding (the prefill half of generate())."""
            self._llm.feed_ids(list(ids))
            return self

        @property
        def context_left(self) -> int:
            """Tokens still free in the KV/SSM window. The window IS the context — going
            past it raises rather than silently dropping the oldest turns."""
            return self._llm.context_left

        def cache_align(self, n: int) -> int:
            """Largest prefix of `n` tokens that is safe to snapshot, i.e. the largest
            multiple of prefill_chunk that is <= n (just `n` when the engine does not
            chunk). Snapshotting anywhere else can change the reply — see prefill_chunk.

            Measured on an S100P (Qwen2.5-1.5B, chunk=256, greedy): aligned splits
            reproduced the un-cached reply 5/5, unaligned ones 1/18, and one unaligned
            split turned "Venus is the hottest" into "Earth is the hottest".
            """
            c = self.prefill_chunk
            return n if c <= 0 else (n // c) * c

        @property
        def prefill_chunk(self) -> int:
            """Prefill chunk width; 0 when the engine has no chunked prefill.

            Cache snapshots at multiples of this. The dense engine batch-prefills runs of
            `prefill_chunk` tokens and decode-steps the remainder, and those two graphs are
            not numerically identical under int8 — so splitting a prompt at an arbitrary
            point changes which tokens went through which graph, and can change the reply.
            Aligned splits reproduce a straight-through prefill exactly.
            """
            return self._llm.prefill_chunk

        @property
        def prefill_pads(self) -> bool:
            """Hybrid models: the prefill graph takes a padded chunk, so a prompt tail
            shorter than `prefill_chunk` costs one graph run instead of one decode step
            per token. False on older builds (their tail is always stepped)."""
            return self._llm.prefill_pads

        @property
        def prefill_min_tail(self) -> int:
            """Hybrid models: the shortest tail sent as one padded chunk; shorter tails
            are stepped. Set it above `prefill_chunk` to turn padding off."""
            return self._llm.prefill_min_tail

        @prefill_min_tail.setter
        def prefill_min_tail(self, n: int) -> None:
            self._llm.prefill_min_tail = int(n)

        def decode_stream(self, max_new: int = 256,
                          on_text: "Optional[Callable[[str], None]]" = None,
                          stop: "Optional[list[str]]" = None) -> str:
            """Decode from the current context (the generation half of generate())."""
            return self._llm.decode_stream(max_new, on_text, list(stop) if stop else [])

        def stream_decode(self, max_new: int = 256,
                          stop: "Optional[list[str]]" = None) -> "Iterator[str]":
            """decode_stream() as a lazy generator of decoded text chunks."""
            s = list(stop) if stop else []
            return _stream(lambda cb: self._llm.decode_stream(max_new, cb, s))

        def request_cancel(self) -> None:
            """Stop the in-flight generation at the next token boundary. Thread-safe: call
            it from another thread while a generation runs. The context stays consistent."""
            self._llm.request_cancel()

        @property
        def canceled(self) -> bool:
            """Whether the last generation ended on request_cancel()."""
            return self._llm.canceled

    def load_video(path: str, fps: float = 2.0, size: int = 448, max_frames: int = 10,
                   with_audio: bool = True, ffmpeg: str = "ffmpeg") -> dict:
        """Sample a video file into the ``videos=`` argument of NativeVlmSession.chat.

        BLLM itself knows nothing about containers — the runtime takes decoded frames
        and PCM, which a camera + microphone pipeline already has. This helper exists
        so demos can open an .mp4; it shells out to ffmpeg and needs numpy.

        Each PAIR of frames costs ``vision_tokens()`` of context, so ``max_frames``
        is what keeps a long clip from overflowing the decoder window.
        """
        import subprocess
        import numpy as np

        vf = f"fps={fps},scale={size}:{size}"
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", path, "-vf", vf,
               "-frames:v", str(max_frames), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, size, size, 3)
        if len(frames) == 0:
            raise RuntimeError(f"[bllm] no frames decoded from {path}")

        pcm = None
        if with_audio:
            acmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", path, "-vn",
                    "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
            out = subprocess.run(acmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
            if out:
                pcm = np.frombuffer(out, np.float32).copy()
        return {"frames": [np.ascontiguousarray(f) for f in frames], "fps": fps, "audio": pcm}

    def _images(images) -> list:
        """Image paths decoded with Pillow when it is installed — libjpeg's decode, which
        is what HF processors and the official runtime see. The native fallback (stb)
        decodes JPEG a level or two off in ~5% of values, enough to move a quantised
        tower's reply. EXIF orientation is applied, as both of those do. Arrays pass
        through untouched."""
        out = []
        for im in images:
            if isinstance(im, (str, os.PathLike)):
                try:
                    import numpy as np
                    from PIL import Image, ImageOps
                except ImportError:
                    out.append(os.fspath(im))
                    continue
                with Image.open(im) as f:
                    im = np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(f).convert("RGB")))
            out.append(im)
        return out

    class NativeVlmSession:
        """Unified native multimodal session — image + text, no libxlm.

        Load a model directory carrying a ``visual`` tower — ``arch="omni"``
        (Qwen2.5-Omni: dense text tower, vision + audio) or ``arch="hybrid"``
        (Qwen3.5: Gated-DeltaNet text tower, vision). Media may be file paths or raw
        arrays — HxWx3 uint8 frames and 16 kHz mono float32 PCM, what a camera or
        microphone pipeline already has — so no file round-trip is needed.

            import bllm
            vlm = bllm.NativeVlmSession("/path/to/qwen2.5-omni-3b")
            for chunk in vlm.stream_chat("描述这张图片。", ["bus.jpg"]):
                print(chunk, end="", flush=True)
            vlm.reset()
            print(vlm.chat("这段音频里是什么声音？", audios=["clip.wav"]))
            vlm.reset()
            print(vlm.chat("描述这段视频。", videos=[bllm.load_video("clip.mp4")]))
        """

        def __init__(self, model_dir: str) -> None:
            self._vlm = _NativeVlm(model_dir)

        @property
        def name(self) -> str:
            return self._vlm.name

        @property
        def vision_tokens(self) -> int:
            """Decoder tokens one image (or one video frame-pair) occupies."""
            return self._vlm.vision_tokens

        @property
        def vision_image_size(self) -> int:
            """Square side the tower was compiled for; sample frames at it. 0 for a tower
            that keeps each image's aspect ratio (PaddleOCR-VL)."""
            return self._vlm.vision_image_size

        @property
        def last_image_grid(self) -> "tuple[int, int]":
            """PaddleOCR-VL: (rows, cols) of decoder tokens the last image took."""
            return tuple(self._vlm.last_image_grid)

        @property
        def last_image_bucket(self) -> int:
            """PaddleOCR-VL: the patch-count bucket the last image's tower ran in."""
            return self._vlm.last_image_bucket

        def encode_image(self, image):
            """PaddleOCR-VL: one image's decoder rows, ``[rows * cols, hidden]`` float32 (raster
            order; ``last_image_grid`` gives rows, cols), without touching the conversation."""
            return self._vlm.encode_image(_images([image])[0])

        def chat_rows(self, text: str, rows, rows_h: int, rows_w: int, max_new: int = 256) -> str:
            """One turn whose image is given as decoder rows instead of pixels (``[rows_h *
            rows_w, hidden]``, raster order) — e.g. a float reference's image features, which
            measures the decoder apart from the vision tower."""
            import numpy as np
            return self._vlm.chat_rows(text, np.ascontiguousarray(rows, dtype=np.float32),
                                       rows_h, rows_w, max_new)

        @property
        def last_decode_tps(self) -> float:
            return self._vlm.last_decode_tps

        @property
        def last_ttft_ms(self) -> float:
            """Time to first token, including the vision encode."""
            return self._vlm.last_ttft_ms

        @property
        def last_ntok(self) -> int:
            """Tokens the last turn generated — the engine's count, which a re-encode of
            the reply text undercounts when generation was cut at max_new."""
            return self._vlm.last_ntok

        def reset(self) -> None:
            """Start a fresh conversation."""
            self._vlm.reset()

        def set_sampling(self, temp: float = 0.0, top_p: float = 1.0, top_k: int = 0,
                         rep_pen: float = 1.0, seed: int = SEED_RANDOM, min_p: float = 0.0,
                         typ_p: float = 1.0, min_keep: int = 1, penalty_last_n: int = 64,
                         penalty_freq: float = 0.0, penalty_present: float = 0.0,
                         logit_bias: "dict[int, float] | None" = None) -> "NativeVlmSession":
            self._vlm.set_sampling(temp, top_p, top_k, rep_pen, seed, min_p, typ_p,
                                   min_keep, penalty_last_n, penalty_freq, penalty_present,
                                   dict(logit_bias or {}))
            return self

        def set_stop(self, stop: "list[str]") -> "NativeVlmSession":
            """Persistent stop strings for every following turn (see NativeSession.set_stop)."""
            self._vlm.set_stop(list(stop))
            return self

        def set_thinking(self, enabled: bool) -> "NativeVlmSession":
            """Qwen3.5 reasoning toggle, same mechanism as NativeSession.set_thinking.
            enabled=False prefills an empty <think></think> so the model answers DIRECTLY
            (faster, fewer tokens). enabled=True (default) reasons and shows the block."""
            self._vlm.set_thinking(bool(enabled))
            return self

        @property
        def thinking(self) -> bool:
            return self._vlm.thinking

        def set_bpu_priority(self, priority: int) -> "NativeVlmSession":
            """BPU queue priority 0..255 for the text + vision + audio graphs."""
            self._vlm.set_bpu_priority(priority)
            return self

        @property
        def has_audio(self) -> bool:
            """Whether this model directory ships an audio tower + mel filters."""
            return self._vlm.has_audio

        def encode(self, text: str) -> "list[int]":
            """Plain tokenizer encode, no ChatML wrapping — a token count for usage
            accounting, not a way to feed text (use chat()/append_turn() for that)."""
            return self._vlm.encode(text)

        def chat(self, text: str, images=(), audios=(), videos=(), max_new: int = 256,
                 on_text: "Optional[Callable[[str], None]]" = None,
                 stop: "Optional[list[str]]" = None) -> str:
            """Answer a turn of text + images + audio + videos; returns the full reply.
            stop=[...] ends the answer on any of those strings (trimmed)."""
            return self._vlm.chat(text, _images(images), list(audios), list(videos), max_new,
                                  on_text, list(stop) if stop else [])

        def stream_chat(self, text: str, images=(), audios=(), videos=(),
                        max_new: int = 256, stop: "Optional[list[str]]" = None) -> "Iterator[str]":
            """The same turn as a lazy generator of decoded text chunks."""
            imgs, aus, vids = _images(images), list(audios), list(videos)
            s = list(stop) if stop else []
            return _stream(lambda cb: self._vlm.chat(text, imgs, aus, vids, max_new, cb, s))

        def append_turn(self, text: str, images=(), reply: str = "") -> None:
            """Replay a turn (text + images) whose reply is already known — prefill
            only, no decode. Serving use: a stateless HTTP client resends the whole
            conversation every call, so replaying history it already generated
            itself only needs the media/text fed back into context, not regenerated
            (regenerating would also risk not reproducing the same text, since
            sampling is stochastic)."""
            self._vlm.append_turn(text, _images(images), reply)

        # ── live capture: push frames / mic PCM as they arrive, ask any time ──
        #
        # The KV window IS the context, so budget matters: a frame-pair costs
        # `vision_tokens` (256) and a second of audio costs 25. At 2 fps a
        # frame-pair spans 2 frames, so at 2 fps video costs `vision_tokens` per
        # second: a 2048-slot model holds 8 s of 448px video (32 s at 224px), or
        # ~80 s of audio alone.
        # Pushing past that raises rather than silently evicting — evicting the
        # earliest tokens collapses these full-attention models into gibberish.

        def stream_begin(self, fps: float = 2.0, with_audio: bool = True) -> None:
            """Open a live media turn. fps<=0 means audio only."""
            self._vlm.stream_begin(fps, with_audio)

        def stream_frame(self, frame) -> None:
            """Push one HxWx3 uint8 frame."""
            self._vlm.stream_frame(frame)

        def stream_audio(self, pcm) -> None:
            """Push 16 kHz mono float32 samples."""
            self._vlm.stream_audio(pcm)

        def stream_ask(self, text: str, max_new: int = 256,
                       on_text: "Optional[Callable[[str], None]]" = None) -> str:
            """Close the live media block, ask, and generate."""
            return self._vlm.stream_ask(text, max_new, on_text)

        @property
        def streaming(self) -> bool:
            return self._vlm.streaming

        @property
        def tokens_used(self) -> int:
            return self._vlm.tokens_used

        @property
        def context_left(self) -> int:
            """KV slots still free in this conversation."""
            return self._vlm.context_left

        @property
        def video_tokens_per_second(self) -> float:
            return self._vlm.video_tokens_per_second


if _HAVE_ASR:

    def _asr_audio(audio, sample_rate: int = 16000, ffmpeg: str = "ffmpeg"):
        """What NativeAsr takes: a .wav path as is, any other file decoded by ffmpeg, an
        array as 16 kHz mono float32 (int16 rescaled, channels averaged, resampled)."""
        import numpy as np
        if isinstance(audio, (str, os.PathLike)):
            path = os.fspath(audio)
            if path.lower().endswith(".wav"):
                return path
            import subprocess
            out = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-ac", "1", "-ar", "16000",
                                  "-f", "f32le", "-"], check=True, capture_output=True).stdout
            return np.frombuffer(out, dtype=np.float32).copy()
        a = np.asarray(audio)
        if a.dtype == np.int16:
            a = a.astype(np.float32) / 32768.0
        a = a.astype(np.float32, copy=False)
        if a.ndim == 2:                                   # [n, channels] or [channels, n]
            a = a.mean(axis=1 if a.shape[0] > a.shape[1] else 0)
        if a.ndim != 1:
            raise ValueError("audio array must be 1-D (mono) or 2-D (channels)")
        if sample_rate != 16000:
            n = int(round(len(a) * 16000 / sample_rate))
            a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
        return np.ascontiguousarray(a)

    class NativeAsrSession:
        """Speech recognition with an official D-Robotics Qwen3-ASR package.

            import bllm
            asr = bllm.load("Qwen3-ASR-0.6B_w8/")          # the unzipped official package
            r = asr.transcribe("meeting.wav")              # {'text': ..., 'language': ...}
            r = asr.transcribe(pcm, language="Chinese")    # 16 kHz float32, language forced
            for piece in asr.stream_transcribe("clip.flac"):
                print(piece, end="", flush=True)

        With no language the model names it (``r["language"]``); forcing one skips that.
        ``context`` is text the model may lean on — names, terms. A clip longer than the
        decoder's cache allows (about 40 s) is cut at quiet points and transcribed piece by
        piece. Files other than .wav are decoded with ffmpeg.

        Now and then the model stops before the first word of plain speech. An empty reply
        is therefore decoded once more past that stop, and the result kept only if it is a
        sentence the model is sure of — silence and noise stay empty. ``rescue_empty=False``
        takes every empty reply as given, as the official runtime does.
        """

        def __init__(self, model_dir: str) -> None:
            self._asr = _NativeAsr(model_dir)
            self.last_result: "Optional[dict]" = None

        @property
        def name(self) -> str:
            return self._asr.name

        @property
        def default_chunk_seconds(self) -> float:
            """Longest piece a long clip is cut into, set by the decoder's cache."""
            return self._asr.default_chunk_seconds

        def transcribe(self, audio, language: "Optional[str]" = None, context: str = "",
                       *, sample_rate: int = 16000, max_new: int = 0,
                       chunk_seconds: float = 0.0,
                       on_text: "Optional[Callable[[str], None]]" = None,
                       rescue_empty: bool = True) -> dict:
            """Transcribe a file path or an array (16 kHz unless ``sample_rate`` says
            otherwise). Returns ``{'text', 'language', 'chunks', 'ntok', 'audio_seconds',
            'e2e_ms', 'ttft_ms', 'decode_tps', 'rtf'}``; ``on_text`` streams the text."""
            r = self._asr.transcribe(_asr_audio(audio, sample_rate), language or "", context,
                                     max_new, chunk_seconds, on_text, rescue_empty)
            self.last_result = r
            return r

        def stream_transcribe(self, audio, language: "Optional[str]" = None, context: str = "",
                              *, sample_rate: int = 16000, max_new: int = 0,
                              chunk_seconds: float = 0.0,
                              rescue_empty: bool = True) -> "Iterator[str]":
            """The transcript as it is decoded; the full result lands in ``last_result``."""
            pcm = _asr_audio(audio, sample_rate)

            def run(cb):
                self.last_result = self._asr.transcribe(pcm, language or "", context, max_new,
                                                        chunk_seconds, cb, rescue_empty)
                return self.last_result["text"]
            return _stream(run)


def _reject_libxlm(backend_field: str) -> None:
    """The libxlm backend is gone (tag v-libxlm-final); everything runs
    native. A leftover backend="libxlm" pin — in a call or a model.json — is a hard error
    so it's noticed, not silently reinterpreted."""
    if backend_field == "libxlm":
        raise ValueError("the libxlm backend was removed — everything runs on the native "
                         "runtime now (recover it at tag v-libxlm-final). Drop backend='libxlm'.")


def _read_manifest(path: str) -> "Optional[dict]":
    """Return the parsed model.json if `path` is a native model package (a directory with
    one, or the manifest file itself); None if it looks like a bare .hbm / OE-LLM package."""
    import json
    import os
    if os.path.isdir(path):
        mj = os.path.join(path, "model.json")
        if os.path.isfile(mj):
            with open(mj) as f:
                return json.load(f)
        return None
    if path.endswith(".json") and os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return None


def load(path: str, *, backend: str = "auto", vision: bool = True, **kwargs):
    """Load a model and return a native session.

    Routing:
      * a native package (a directory with model.json) → NativeSession (dense/hybrid) or
        NativeVlmSession (anything carrying a `visual` tower), by its `arch`;
      * an official D-Robotics LLM 2.0 package directory (`*_language_*.hbm` +
        `*_embed_tokens.bin`) → NativeSession, NativeVlmSession when it also carries a
        `*_vision_*.hbm`, or NativeAsrSession when it carries an `*_audio_*.hbm` (Qwen3-ASR),
        by synthesizing model.json + tokenizer.json from the description embedded in the
        .hbm (cached; bllm._modelmeta);
      * a bare `.hbm` + tokenizer_dir (an OE-LLM 1.0 package) → NativeSession, by synthesizing a
        dense model.json from the `.hbm` + tokenizer dir (bllm._modelmeta).
    Extra kwargs go to the chosen session's constructor.

        s = bllm.load("qwen3.5-0.8b")      # -> NativeSession (hybrid SSM)
        s = bllm.load("Qwen3-1.7B_w4/")     # official LLM 2.0 package dir -> dense
        v = bllm.load("Qwen3-VL-2B_w4/")    # official VLM package -> NativeVlmSession
        a = bllm.load("Qwen3-ASR-0.6B_w8/") # official ASR package -> NativeAsrSession
        s = bllm.load("Qwen2.5_1.5B.hbm", tokenizer_dir="Qwen2.5_1.5B_config/")  # -> dense
        s.chat("你好")

    `vision=False` on a VLM/omni package forces a text-only NativeSession instead:
    the vision/audio tower is never instantiated (not just skipped per-call — its
    weights never touch BPU/ION), for a caller that only wants text and wants to spend
    that memory budget elsewhere. Per-call, `NativeVlmSession.chat(images=[...])` already
    skips the vision tower's compute whenever you don't pass images — `vision=False` is
    for when you don't want the tower LOADED at all, not just unused on a given call.

    The libxlm backend was removed; `backend="libxlm"` is a hard error.
    """
    _reject_libxlm(backend)
    if not _HAVE_NATIVE:
        raise RuntimeError("this install has no native backend built (dev host?).")

    manifest = _read_manifest(path)
    if manifest is not None:
        _reject_libxlm(manifest.get("backend", "auto"))
        arch = manifest.get("arch", "dense")
        # Multimodality is a property of the package, not of the decoder family: an
        # "omni" package is a dense text tower with vision+audio, a Qwen3.5 VLM
        # package is a hybrid one with vision. Route on the vision tower's presence.
        # Policies are routed FIRST: they carry a `visual` tower too, so the
        # multimodal branch below would happily build a chat session out of one
        # and fail somewhere much less informative.
        if arch in ("pi05", "smolvla"):
            raise ValueError(f"arch={arch!r} is a robot policy, not a chat session — "
                             "use bllm.load_policy(path)")
        if arch == "omni" or manifest.get("visual"):
            if not vision:
                from ._modelmeta import text_only_dir_for
                return NativeSession(str(text_only_dir_for(path)), **kwargs)
            return NativeVlmSession(path, **kwargs)
        if arch == "embed":
            raise ValueError("arch='embed' is an encoder, not a chat session; use the "
                             "NativeEmbedder C++ API (no Python binding yet)")
        if arch == "asr":
            return NativeAsrSession(path, **kwargs)
        return NativeSession(path, **kwargs)   # dense or hybrid

    # An official D-Robotics LLM 2.0 package dir: everything is inside the language .hbm, so
    # the dir alone is enough — synthesize (once, cached) and load as a dense model.
    import os
    from ._modelmeta import find_official_package
    if os.path.isdir(path) and find_official_package(path) is not None:
        from ._modelmeta import official_dir_for
        system = kwargs.pop("system_prompt", None) or kwargs.pop("system", None)
        # No system given = the template's own default (none for Qwen3, a fixed one for
        # Qwen2.5), which is what the official runtime renders too.
        d = official_dir_for(path, vision=vision, name=kwargs.pop("name", None),
                             eos=kwargs.pop("eos", None), system=system)
        if (d / "audio.hbm").exists():
            return NativeAsrSession(str(d), **kwargs)
        if (d / "visual.hbm").exists():
            return NativeVlmSession(str(d), **kwargs)
        return NativeSession(str(d), **kwargs)

    # Not a native package → a bare `.hbm` / OE-LLM 1.0 package (a `.hbm` + a tokenizer dir).
    # Native consumes it directly: synthesize a dense model.json from the `.hbm` + tokenizer
    # dir (bllm._modelmeta) and load that.
    tokenizer_dir = kwargs.pop("tokenizer_dir", "") or kwargs.pop("tokenizer", "")
    if not tokenizer_dir:
        raise ValueError(
            "loading a bare .hbm needs tokenizer_dir=<dir> (a directory with tokenizer.json, "
            "ideally generation_config.json too). A hybrid (Qwen3.5) or omni package instead "
            "needs a model.json built with scripts/make_model_dir.py — its host embed table "
            "isn't inside the .hbm.")
    from ._modelmeta import native_dir_for
    system = kwargs.pop("system_prompt", None) or kwargs.pop("system", None)
    d = native_dir_for(path, tokenizer_dir, name=kwargs.pop("name", None),
                       eos=kwargs.pop("eos", None),
                       system=system or "You are a helpful assistant.")
    return NativeSession(str(d), **kwargs)



def load_policy(path: str):
    """Load a VLA package (π0.5 or SmolVLA) and return a policy.

    A policy is not a chat session: it takes an observation and returns an action
    chunk, so it gets its own entry point rather than a mode of ``load``.

        import bllm, numpy as np
        p = bllm.load_policy("pi05-libero-224-s100p")
        actions = p.act(scene_rgb, wrist_rgb,
                        "pick up the black bowl and place it on the plate")
        # actions: float32[horizon, 7], end-effector deltas in the dataset's units

    Images are interleaved RGB8 ``uint8[h, w, 3]`` at any resolution — the policy
    resizes with aspect-preserving padding. Pass ``noise=`` (``float32[horizon,
    action_dim]``) to pin the flow-matching latent when you need two runs to be
    comparable; both are flow models integrated from a Gaussian, so an unpinned
    pair differs by more than most implementation defects do.

    SmolVLA additionally takes ``state=`` — it projects proprioception into a
    prefix token, so leaving it out is a different observation, not a missing
    convenience::

        p = bllm.load_policy("smolvla-libero-512-s100p")
        actions = p.act(scene_rgb, wrist_rgb, "put the bowl on the plate",
                        state=eef_pose)          # float32[p.state_dim]
    """
    if not _HAVE_NATIVE:
        raise RuntimeError("this install has no native backend built (dev host?).")
    manifest = _read_manifest(path)
    if manifest is None:
        raise ValueError(f"{path} has no model.json — a VLA package is built with "
                         "`bllm-make-model-dir pi05 ...` or `... smolvla ...`")
    arch = manifest.get("arch", "dense")
    if arch not in ("pi05", "smolvla"):
        raise ValueError(f"{path} is arch={arch!r}; load_policy handles 'pi05' and "
                         "'smolvla'")
    if arch == "smolvla":
        from ._bllm_native import SmolVlaPolicy
        return SmolVlaPolicy(str(path))
    from ._bllm_native import Pi05Policy
    return Pi05Policy(path)


# ── public surface ───────────────────────────────────────────────────────────
__all__ += ["load", "load_policy", "available_backends", "runtime_info", "bpu_memory",
            "json_grammar", "json_object_grammar", "gbnf_literal"]
if _HAVE_NATIVE:
    __all__ += ["NativeSession", "NativeVlmSession", "load_video"]
if _HAVE_ASR:
    __all__ += ["NativeAsrSession"]


def available_backends() -> "tuple[str, ...]":
    """Which runtimes this install can drive. Native-only now (libxlm was removed)."""
    return ("native",) if _HAVE_NATIVE else ()


def runtime_info() -> dict:
    """The BPU runtimes this process uses.

    BLLM runs its graphs on bpurt, its own BPU runtime, which reads the ``.hbm`` itself and
    talks only to the board's driver library. A file bpurt refuses runs on the vendor
    runtime, libdnn, instead (one line on stderr says why); ``BLLM_RUNTIME=dnn`` in the
    environment puts every model of the process on libdnn. Keys:

    - ``runtime``: where models load from now on, ``"bpurt"`` or ``"dnn"``.
    - ``models``: every ``.hbm`` loaded right now, ``[{path, runtime, reason}]``; ``reason``
      says why a file is on libdnn (``""`` on bpurt).
    - ``bpurt_version``, ``bpurt_library``: the libbpurt loaded and the file it came from.
    - libdnn's: ``dnn_version``, ``ucp_version``, ``soc_name``, ``dnn_library`` -- the file
      libdnn was resolved from, normally under ``/usr/hobot/lib``. BLLM links against the
      hobot SDK that ships with the board's OS image rather than bundling one; a path
      anywhere else means another copy of the SDK is shadowing the board's.
    - ``cpu_ops``: BLLM's CPU kernels inside libdnn, ``"on"`` once a model is loaded there
      with them in use, else ``"off: <why>"``. bpurt has kernels of its own.

    Include this dict in bug reports.
    """
    if not _HAVE_NATIVE:
        raise RuntimeError("bllm: the native extension is not built here, so no BPU "
                           "runtime is loaded (build on the board)")
    from ._bllm_native import runtime_info as _runtime_info
    return dict(_runtime_info())


def bpu_memory(total: "bool | None" = None) -> dict:
    """BPU memory in use and free, in bytes, read from the kernel -- nothing is allocated.

    Every BPU buffer is an ION buffer, and the kernel lists the ones each process holds
    (``/proc/<pid>/fdinfo``). Keys:

    - ``regions``: the ION regions the device tree reserves, ``{name: bytes}``;
      ``capacity``: the ones BPU memory comes from (on-chip SRAM left out).
    - ``used``: what the processes in ``users`` hold, each buffer once; ``free``:
      ``capacity - used``.
    - ``users``: ``[{pid, name, user, bytes, buffers, uses_bpu}]``, largest first.
      ``uses_bpu`` means the process has the BPU open, not just memory.
    - ``spans_regions``: one allocation may be pieced together from several regions (RDK S100 /
      S100P), so a graph is limited by ``free``; where it cannot (RDK S600), no graph larger
      than ``largest_region`` loads at all.
    - ``complete``: every process was inspected. Without root only the caller's user's
      processes are, so ``free`` can be too high; buffers a kernel driver keeps for itself
      (camera, codecs) are never seen.

    ``bllm-bpu-mem`` wraps this and checks a model directory against it. (``total`` is
    accepted for older callers and ignored.)
    """
    if total is not None:
        import warnings
        warnings.warn("bllm.bpu_memory(total=...) is ignored: the memory is read now, not "
                      "allocated, so there is no slower total to skip", DeprecationWarning,
                      stacklevel=2)
    if not _HAVE_NATIVE:
        raise RuntimeError("bllm: the native extension is not built here (build on the board)")
    from ._bllm_native import bpu_memory as _bpu_memory
    return dict(_bpu_memory())
