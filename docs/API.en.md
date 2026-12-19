<!-- English API docs; 中文: API.zh.md -->

# BLLM API Reference (English)

Python package `bllm`. The matching C++ type is noted at the end of each section.
中文: [API.zh.md](API.zh.md).

## Top-level functions

### `bllm.load(path, *, backend="auto", **kwargs)`

Load a model and return the right session object.

- `path` is a **model directory** (with `model.json`) → routed on whether it carries a
  **vision tower**, not on `arch`: a dir with a `visual` (Qwen2.5-Omni or **Qwen3.5
  image+text**) returns `NativeVlmSession`, otherwise (text-only dense/hybrid) `NativeSession`.
- `path` is an **official LLM 2.0 package directory** (`*_language_*.hbm` +
  `*_embed_tokens.bin`, plus `*_vision_*.hbm` for an image model) → the manifest is synthesized
  from the description embedded in the `.hbm` (cached under `$BLLM_CACHE`); a text package
  returns `NativeSession`, an image package `NativeVlmSession`, a **Qwen3-ASR** package (with
  an `*_audio_*.hbm`) `NativeAsrSession`. `vision=False` loads the text tower alone;
  `system="..."` overrides the template's default system prompt.
- `path` is a **bare `.hbm`** and you pass `tokenizer_dir=<dir>` → the runtime synthesizes the
  manifest and returns a `NativeSession`.
- Extra keyword args are forwarded to the session constructor.

```python
llm = bllm.load("/models/qwen2.5-1.5b")
llm = bllm.load("Qwen3-1.7B_w4/")                      # official 2.0 package, as unzipped
vlm = bllm.load("Qwen3-VL-2B_w4/")                     # official 2.0 image package
asr = bllm.load("Qwen3-ASR-0.6B_w8/")                  # official 2.0 speech recognition package
llm = bllm.load("Qwen2.5_1.5B.hbm", tokenizer_dir="Qwen2.5_1.5B_config/")
```

### `bllm.available_backends() -> tuple[str, ...]`

Which runtimes are available — `("native",)` in a normal build (`()` on a dev host with no
extension).

### `bllm.runtime_info() -> dict`

Which BPU runtimes this process uses. BLLM runs every graph on **bpurt**, its own BPU runtime:
it reads the `.hbm` itself, runs the CPU nodes between BPU segments on its own kernels and talks
only to the board's driver library. A file bpurt does not support runs on the vendor runtime,
libdnn, instead, with one line on stderr saying why; a model's graphs that pass buffers to each
other (a text model's decode and prefill) always share one runtime. The two give the same tokens.

- `runtime`: where models load from now on — `"bpurt"`, or `"dnn"` with `BLLM_RUNTIME=dnn`.
- `models`: every `.hbm` loaded right now, `[{path, runtime, reason}]`; `reason` says why a file
  is on libdnn (`""` on bpurt).
- `bpurt_version`, `bpurt_library`: the version of libbpurt loaded and the file it came from.
- `dnn_version`, `ucp_version`, `soc_name` and `dnn_library` — the file libdnn was resolved
  from. BLLM links against the SDK that ships with the board's OS image, so that path is
  normally under `/usr/hobot/lib`; anywhere else means another copy of the SDK is shadowing the
  board's, which is invisible from the results alone.
- `cpu_ops`: whether BLLM's own CPU kernels are in use inside libdnn: `"on"` after a model is
  loaded there, or `"off: <why>"`. The Qwen3.5 prefill graphs leave hundreds of small matrix
  products on the CPU; libdnn computes them on one core, BLLM's kernel is faster and uses two
  (four on an S600). bpurt runs them on its own kernels, which give the same results.

Include it in bug reports. Raises `RuntimeError` on a dev host with no extension. Environment
variables, read when a model is loaded (the `BLLM_CPU_OPS*` ones when `bllm` is imported):

| variable | effect |
|---|---|
| `BLLM_RUNTIME=dnn` | run every model of the process on libdnn (default `bpurt`) |
| `BLLM_CPU_OPS=0` | libdnn: use its own kernels |
| `BLLM_CPU_OPS_THREADS=n` | CPU cores per matrix product, either runtime (default 2, or 4 with 12 cores or more; `1` uses the least CPU time) |

libdnn picks its kernels up once per process, at its first model load. In a program that also
loads vision models on libdnn, `import bllm` before loading any of them.

```python
>>> llm = bllm.load("bllm-qwen3.5-2b/s100p/ctx512")
>>> bllm.runtime_info()["models"]
[{'path': '/models/bllm-qwen3.5-2b/s100p/ctx512/model.hbm', 'runtime': 'bpurt', 'reason': ''}]
>>> bllm.runtime_info()["dnn_library"]
'/usr/hobot/lib/libdnn.so'
```

### `bllm.bpu_memory() -> dict`

BPU memory in use and free, in bytes, read from the kernel; nothing is allocated. Every BPU
buffer is an ION buffer, and the kernel lists the ones each process holds
(`/proc/<pid>/fdinfo`), so summing them, each buffer once, gives what is in use:

- `regions`: the ION regions the device tree reserves, `{name: bytes}`; `capacity`: the ones
  BPU memory comes from (on-chip SRAM left out).
- `used`: what the processes in `users` hold; `free`: `capacity - used`.
- `users`: `[{pid, name, user, bytes, buffers, uses_bpu}]`, largest first; `uses_bpu` means the
  process has the BPU open, not just memory.
- `spans_regions`: one allocation may be pieced together from several regions (RDK S100 /
  S100P), so a graph is limited by `free`. Where it cannot (RDK S600), no graph larger than
  `largest_region` loads at all.
- `complete`: every process was inspected. Without root only your own processes are, so `free`
  can be too high; buffers a kernel driver keeps for itself (camera, codecs) are never seen.

A few milliseconds; safe to call any time, from any process. `bllm-bpu-mem [model dir]` wraps
it and says whether a model fits (see [`MODELS.en.md`](MODELS.en.md)); `bputop` (installed with
bpurt, whose `bpurt::bpuMemory()` this is) shows it live.
Releases before 0.12 measured by allocating every free block, which made other processes'
allocations fail meanwhile and can crash the kernel through ION's error path; the `total`
argument they took is ignored now.

```python
>>> m = bllm.bpu_memory()      # an S100P in bpu_first, a 0.8B model loaded in another process
>>> m["regions"], m["used"], m["free"]
({'ion_carveout': 5368709120, 'ion_cma': 5368709120, 'ion_reserved': 5368709120}, 2565406720, 13540720640)
>>> m["users"]
[{'pid': 26726, 'name': 'python', 'user': 'user', 'bytes': 2565406720, 'buffers': 114, 'uses_bpu': True}]
```

### `bllm.load_video(path, fps=2.0, size=448, max_frames=10, with_audio=True, ffmpeg="ffmpeg") -> dict`

Sample a video file into the dict `NativeVlmSession.chat(videos=...)` expects (shells out to
ffmpeg for frames + audio).

## `bllm.NativeSession` — text chat

```python
llm = bllm.NativeSession(model_dir)          # or bllm.load(...)
```

**Properties**: `name`, `arch` (`"dense"` / `"hybrid"`), `vocab_size`, `last_decode_tps`
(decode tok/s of the last turn).

**Methods** (most return `self`, chainable):

| Method | Description |
|---|---|
| `set_sampling(temp=0.0, top_p=1.0, top_k=0, rep_pen=1.0, seed=SEED_RANDOM, min_p=0.0, typ_p=1.0, min_keep=1, penalty_last_n=64, penalty_freq=0.0, penalty_present=0.0, logit_bias=None, logprobs=-1)` | Configure sampling; `temp<=0` is greedy. `logit_bias={token_id: bias}` forces (+) or bans (-) tokens on OpenAI's [-100, 100]; `logprobs>=0` records per-token log probabilities (plus that many alternatives), read back with `last_logprobs()`. |
| `last_logprobs() -> list[dict]` | Last turn's per-token log probabilities, `[{id, logprob, top: [(id, logprob), ...]}]`. Empty unless `logprobs` was set. These are the **raw** model distribution (an exact full-vocab log-softmax), unmoved by temperature / penalties / `logit_bias` — so the generated token need not be `top[0]`. |
| `token_bytes(token_id) -> bytes` | The exact bytes a token contributes (empty for control tokens). `decode([id])` cannot supply them: a token holding part of a multi-byte character decodes to U+FFFD, which corrupts any per-token reassembly of CJK — the reason OpenAI's `bytes` field exists. |
| `set_grammar(gbnf, root="root")` / `clear_grammar()` / `has_grammar` | **GBNF grammar-constrained decoding** (llama.cpp's format): at every step only tokens that keep the grammar satisfiable may be sampled, so the structure is *guaranteed* rather than requested. `""` clears it; the grammar restarts at its root each turn. First use builds a token->bytes table over the whole vocabulary (~315 ms, once per session); after that it is one grammar test per candidate per step (measured 14.3 -> 13.4 tok/s). |
| `bllm.json_grammar(schema=None) -> str` | JSON Schema -> GBNF. No schema means "any valid JSON". Supports `type`, `enum`, `const`, `properties` + `required`, `items`, `anyOf` / `oneOf`, `$ref` into `$defs`. Two deliberate narrowings: optional properties must appear in schema order, and `additionalProperties` is treated as false. |
| `set_stop(stop: list[str])` | Persistent stop strings: end the turn as soon as any appears, trimmed from stream and return value. |
| `set_bpu_priority(priority: int)` | BPU queue priority 0..255 (default 0 = lowest, so a co-resident vision pipeline preempts). |
| `reset()` | Clear multi-turn history; start fresh. |
| `chat(message, max_new=400, on_text=None, stop=None) -> str` | ChatML multi-turn; returns the full reply, streams deltas to `on_text`. |
| `generate(prompt, max_new=256, on_text=None, stop=None) -> str` | Raw completion (no chat template). |
| `stream_chat(message, max_new=400, stop=None) -> Iterator[str]` | Generator form of `chat`. |
| `stream(prompt, max_new=256, stop=None) -> Iterator[str]` | Generator form of `generate`. |
| `chat_async(...)` / `generate_async(...)` -> `concurrent.futures.Future[str]` | Non-blocking submit (releases the GIL); one generation at a time per session. |
| `perplexity(text) -> float` | Teacher-forced perplexity of raw text (no template); resets the session. |
| `save_state(path)` / `load_state(path)` | Save/restore the session KV(+SSM) state + last logits; resumes bit-identically (skips re-prefill). |
| `set_prefix(shared_context="")` | Prefill the system prompt + optional `shared_context` (a document / fixed tool context / few-shot exemplars) ONCE and snapshot it in memory; each `ask()` reuses it. |
| `ask(query, max_new=400, on_text=None, stop=None) -> str` | Answer `query` against the `set_prefix` prefix, INDEPENDENTLY (each call restores the prefix; never re-prefills it). |
| `stream_ask(query, max_new=400, stop=None) -> Iterator[str]` | Generator form of `ask`. |
| `has_prefix -> bool` / `clear_prefix()` | Whether a prefix is set / drop the cached prefix. |
| `encode(text) -> list[int]` / `decode(ids) -> str` | Tokenize / detokenize with the model's C++ tokenizer. |
| `set_thinking(enabled)` | Qwen3.5 reasoning toggle. `False` prefills an empty `<think></think>` so the model **answers directly** (faster, fewer tokens); `True` (default) reasons and shows the `<think>...</think>`. (The in-message `/no_think` soft switch is unreliable on this checkpoint; this prefill is.) |

```python
llm.set_thinking(False)                 # no reasoning: direct answers (much faster on 4B)
```

**Prefix reuse** (many questions over one shared document; the prefix is prefilled once):

```python
llm = bllm.load("/models/qwen3.5-4b")
llm.set_prefix(open("report.txt").read())     # one-time prefill of the document
print(llm.ask("What are the conclusions?"))
print(llm.ask("Which risks are mentioned?"))  # reuses the prefix, no re-prefill
```

C++: `bllm::NativeLlm` (`bllm/native_llm.h`, see [CPP_API.en.md](CPP_API.en.md)); `set_prefix`/`ask` are backed by the engine
in-memory `snapshot()`/`restore()` (`bllm::NativeHybridEngine` and `bllm::NativeEngine`).


### Serving primitives (rolling your own session pool / prefix cache)

`set_prefix()`/`ask()` serve ONE fixed prefix. To hold many conversation states and pick
one per request — an OpenAI-compatible server, say — drive the snapshot yourself:

| Method | Meaning |
|---|---|
| `snapshot() -> bytes` | Snapshot the current context (same payload as `save_state`, no file). |
| `restore(blob)` | Restore it; generation resumes bit-identically. Raises on a shape mismatch. |
| `feed_ids(ids)` | Ingest tokens without decoding (the prefill half of `generate()`). |
| `decode_stream(max_new=256, on_text=None, stop=None) -> str` | Decode from the current context (the generation half). |
| `stream_decode(max_new=256, stop=None) -> Iterator[str]` | The same, as a lazy generator. |
| `cache_align(n) -> int` | **Largest prefix length that is safe to snapshot** — see the warning. |
| `prefill_chunk -> int` | Prefill chunk width; `0` when the engine does not chunk (a hybrid package without a prefill graph). |
| `prefill_pads -> bool` | Hybrid (Qwen3.5): the package declares that its prefill graph takes a padded chunk (`model.json` `prefill_pads`), so a prompt tail shorter than a chunk is one prefill run instead of one decode step per token. `False` on older packages. |
| `prefill_min_tail -> int` (settable) | Hybrid: the shortest tail sent as one padded chunk; shorter tails are decode-stepped. Set it above `prefill_chunk` to turn padding off. |
| `context_left -> int` | Tokens free in the KV/SSM window. The window IS the context — overflow raises rather than silently dropping turns. |
| `request_cancel()` / `canceled -> bool` | Stop an in-flight generation at a token boundary. **Thread-safe** — call it from another thread (a server dropping a disconnected client). The context stays consistent, so the session is immediately reusable. |

> ⚠️ **Snapshots must be chunk-aligned.** The dense engine batch-prefills long enough runs
> and decode-steps the remainder, and those two graphs are **not numerically identical**
> under int8. Segmentation depends only on how many tokens remain, so the un-cached path's
> chunk boundaries sit at multiples of `prefill_chunk`; snapshot at one of those and the
> tail is segmented exactly as it would have been. Measured on-board (Qwen2.5-1.5B, greedy):
> aligned splits reproduced the original answer **5/5**, unaligned **1/18** — one turning
> "Venus is the hottest" into "Earth is the hottest". Use `cache_align()`; do not compute it
> yourself. A hybrid package with a prefill graph (Qwen3.5, chunk 32) is the same: whether its
> tail is padded through prefill or decode-stepped also depends only on how many tokens
> remain. An engine that does not chunk (`prefill_chunk == 0`) is safe at any point.

```python
ids  = sess.encode(prompt)
blob, n = cache.match(ids)             # your cache: longest ALIGNED prefix hit
sess.restore(blob) if blob else sess.reset()

at = sess.cache_align(len(ids))        # a safe snapshot point
sess.feed_ids(ids[n:at])               # feed up to the boundary
cache.put(ids[:at], sess.snapshot())   # state here == ids[:at]
sess.feed_ids(ids[at:])                # then the rest
for piece in sess.stream_decode(256):
    print(piece, end="", flush=True)
```

A working implementation lives in `docker/serving/` (`cache.py` for the cache,
`engine.py` for the single-worker engine).

## `bllm.NativeVlmSession` — multimodal (Qwen2.5-Omni / Qwen3.5 image+text / official Qwen3-VL, Qwen2.5-VL / PaddleOCR-VL)

```python
vlm = bllm.NativeVlmSession(model_dir)        # or bllm.load(...) on anything with a vision tower
```

`bllm.load()` routes on **whether the package carries a `visual` tower**, not on `arch`. All of
these use this class:

| Package | Text tower | Modalities | Vision tokens |
|---|---|---|---|
| `arch="omni"` (Qwen2.5-Omni) | dense KV, two graphs | image / audio / video | 448px → 256 |
| `arch="hybrid"` + `visual` (Qwen3.5) | Gated-DeltaNet, one graph | **images only** | 448px → 196 |
| official LLM 2.0 image package (Qwen3-VL / Qwen2.5-VL) | dense KV, two graphs (RoPE inside the graph) | **images only** | 448px → 196 / 256 |
| `arch="omni"` + `vision.kind="navit"` (PaddleOCR-VL) | dense KV, two graphs | **images only** | the image's own aspect ratio: 144–512 |

An official LLM 2.0 image package stretches the image to 448×448 (as the official runtime
does; the aspect ratio is not kept), and image paths are decoded with Pillow when it is
installed — the input reaching the BPU is byte-identical to the official runtime's.

Multimodality is a property of the **package**, not of the decoder family: the same hybrid text
`.hbm` plus a vision tower is an image-text model. Both use the **same** still-image layout
(`<vision_start>` + vision rows + `<vision_end>`, the image rows at 3-D mrope positions
`(t, t+row, t+col)`), checked bit-for-bit against the HF reference.

> **Video works on Omni packages only.** The video path here is Qwen2.5-Omni's TMRoPE (a time
> position of `seconds*25` per grid cell, audio and video interleaved in 2-second blocks);
> Qwen3.5 separates frames with **timestamp tokens**, a different position assignment. Passing
> `videos=` / `stream_begin(fps>0)` to a hybrid package **raises a clear error** rather than
> quietly encoding it the Omni way into an answer that reads fluently and has the order wrong.

**PaddleOCR-VL keeps each image's aspect ratio.** The image is resized as HF's
`PaddleOCRVLImageProcessor` does (`smart_resize` to multiples of 28 between `vision.min_pixels`
and `vision.max_pixels`, Pillow's 8-bit bicubic — both bit for bit), and the tower runs at that
grid, padded into the smallest patch-count bucket the package carries. A text line stays a line:
`vision_tokens` and `vision_image_size` are 0 for such a tower, and `last_image_grid` reports what
the last image took. The prompt is the task: `"OCR:"`, `"Table Recognition:"`, `"Formula
Recognition:"`, `"Chart Recognition:"`.

**Properties**: `name`, `vision_tokens`, `vision_image_size`, `has_audio`, `last_decode_tps`,
`last_ttft_ms` (first-token latency, includes media encode), `last_ntok` (tokens the last turn generated), `streaming`, `tokens_used`,
`context_left` (KV-window budget remaining), `last_image_grid` (PaddleOCR-VL: `(rows, cols)` of
decoder tokens the last image took), `last_image_bucket` (PaddleOCR-VL: the patch-count bucket it
ran in).

**Offline Q&A** (media as file paths or raw arrays: `HxWx3` uint8 frames / 16 kHz mono float PCM):

| Method | Description |
|---|---|
| `chat(text, images=(), audios=(), videos=(), max_new=256, on_text=None, stop=None) -> str` | One turn over text + image/audio/video. |
| `stream_chat(text, images=(), audios=(), videos=(), max_new=256, stop=None) -> Iterator[str]` | Streaming form. |
| `append_turn(text, images=(), reply="")` | Replay a turn whose reply is **already known** — prefill only, no decode. For a caller that needs to replay conversation history without regenerating it (an HTTP server handed the client's full resent history, most of which it just generated itself — see the image+text section of `docker/USAGE.en.md`). Leaves context exactly where a real `chat()` call would have. |
| `encode(text) -> list[int]` | Plain tokenizer encode (no ChatML wrapping) — a token count for usage accounting, not a way to feed text. |
| `encode_image(image) -> np.ndarray` | PaddleOCR-VL: one image's decoder rows, `[rows*cols, hidden]` float32, raster order (`last_image_grid` gives rows, cols); the conversation is untouched. |
| `chat_rows(text, rows, rows_h, rows_w, max_new=256) -> str` | PaddleOCR-VL: a turn whose image is given as decoder rows instead of pixels — e.g. a float reference's image features, to measure the decoder apart from the tower. |
| `set_sampling(...)` / `set_stop(...)` / `set_bpu_priority(...)` / `reset()` | Same as `NativeSession`. |

**Live input** (encode as it arrives):

| Method | Description |
|---|---|
| `stream_begin(fps=2.0, with_audio=True)` | Start a live session. |
| `stream_frame(frame)` | Feed one `HxWx3` uint8 frame. |
| `stream_audio(pcm)` | Feed a chunk of 16 kHz mono float PCM. |
| `stream_ask(text, max_new=256, on_text=None) -> str` | Ask about the media encoded so far. |

> **Context is the constraint**: the KV window *is* the context. At 2 fps, video costs about one
> frame-pair's vision tokens per second and audio ~25 tok/s; overflowing `context_left` raises
> rather than silently evicting (evicting the earliest tokens turns these full-attention models
> into gibberish). A vision tower's compiled resolution sets the video budget.

C++: `bllm::NativeVlm` (`bllm/native_vlm.h`, see [CPP_API.en.md](CPP_API.en.md)).

## `bllm.NativeAsrSession` — speech recognition (official Qwen3-ASR)

```python
asr = bllm.load("Qwen3-ASR-0.6B_w8/")         # the unzipped official S100P package
r = asr.transcribe("meeting.wav")             # {'text': '...', 'language': 'Chinese', ...}
r = asr.transcribe(pcm, language="zh")        # 16 kHz float32 array, language forced
for piece in asr.stream_transcribe("clip.flac"):
    print(piece, end="", flush=True)
```

Audio is a file path (WAV is decoded in-process, anything else through `ffmpeg`) or an array:
float32 or int16, mono or `[n, channels]`, at `sample_rate` (default 16000; others are
resampled).

| Method | Description |
|---|---|
| `transcribe(audio, language=None, context="", *, sample_rate=16000, max_new=0, chunk_seconds=0, on_text=None, rescue_empty=True) -> dict` | Transcribe. `language` is a name (`"Chinese"`) or code (`"zh"`); `None` lets the model name it. `context` is text the model may lean on — names, terms. `on_text(str)` streams. `rescue_empty`: see below. |
| `stream_transcribe(audio, language=None, context="", ...) -> Iterator[str]` | The transcript as it is decoded; the full result lands in `last_result`. |

The result: `text`, `language` (forced, detected — `"Chinese,English"` across chunks of a
long clip — or `""` when the model named none), `raw` (what the model wrote, including its
`language X<asr_text>` header), `chunks`, `ntok`, `audio_seconds`, `e2e_ms`, `ttft_ms`,
`decode_tps`, `rtf`. **Properties**: `name`, `default_chunk_seconds`, `last_result`.

A clip longer than the decoder's cache allows in one pass (`default_chunk_seconds`, 40 s on
the 1024-token packages) is cut at quiet points — the quietest 100 ms within ±5 s of each
cut, as upstream qwen-asr does — and the pieces are transcribed independently and joined.

**Empty replies** (`rescue_empty`, on by default): now and then the model stops before the first
word of plain speech and returns nothing. On an empty reply BLLM decodes once more past that stop
and keeps the result only if it is a sentence the model is sure of (6+ distinct tokens, a mean
log-probability of −1 or better, a stop of its own); continued past silence, noise, hum or a tone
the model writes a filler ("嗯。", "The."), which is thrown away and the reply stays empty. A
non-empty reply is never touched, and only an empty one costs the few extra decode steps.
`rescue_empty=False` returns every empty reply as given, as the official runtime does.

C++: `bllm::NativeAsr` (`bllm/native_asr.h`, see [CPP_API.en.md](CPP_API.en.md)).

## Sampling parameters at a glance

`temp<=0` → greedy (argmax). `top_k` (0 = vocab size), `top_p`, `min_p`, `typ_p` are candidate
filters, with `min_keep` a floor per filter. `rep_pen` (repeat), `penalty_freq` (frequency) and
`penalty_present` (presence) act over the last `penalty_last_n` tokens. `seed` defaults to
`bllm.SEED_RANDOM`, which draws a fresh seed for every generation — the sampler is built per
generation, so a fixed seed would replay the same random stream each turn and temperature
would have no visible effect. Pass an explicit `seed` to make sampling reproducible.
