# Changelog

<!-- English; 中文: CHANGELOG.zh.md -->

All notable changes to BLLM are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- **PaddleOCR-VL for the RDK S100 and S600.** `ruisv/bllm-paddleocr-vl-1.8` now also has
  `s100/ctx4k` (`nash-e`) and, for the S600 (`nash-p`), `s600/ctx4k` with 4-core graphs and
  `s600/ctx4k-1core` with 1-core ones; no code change, bllm ≥ 0.13 loads them. Same 145
  elements as the S100P build: the S100 build (run on an S100P, no S100 at hand) reads text at
  NED 0.059 and formulas at 0.182 at the S100P build's speed; on an S600 both builds give the
  same reply on all 145 (text 0.057, formulas 0.185), first token 0.17–0.25 s on 4 cores and
  0.28–0.34 s on 1, decode 143–151 tok/s on 1. The 4-core build's graphs use on-chip L2 memory:
  with bpurt 0.3.1 they run on bpurt, nothing to set, at 189–199 tok/s in 1.79 GiB of BPU memory;
  with bpurt 0.3.0 BLLM falls back to libdnn (162–170 tok/s, 2.01 GiB), which needs
  `HB_DNN_USER_DEFINED_L2M_SIZES=6:6:6:6` (set for you now, see Fixed).

### Fixed
- **A multi-core graph with an L2 memory budget runs without setting anything.** leap_llm's
  S600 recipes compile multi-core graphs with `max_l2m_size`, and libdnn gives them no on-chip
  L2 memory unless `HB_DNN_USER_DEFINED_L2M_SIZES` says how much: the first run failed with
  "L2 memory not enough" (PaddleOCR-VL's `s600/ctx4k`). BLLM now sets it before libdnn loads a
  multi-core file, 24 MiB spread over the graph's cores (`6:6:6:6` for 4), when it is unset, and
  says so on stderr; a value you set is left alone. Measured on an S600: PaddleOCR-VL's 4-core
  build gives the same 145 replies as with the variable set by hand. The error a multi-core
  graph raises no longer tells you to rebuild without `max_l2m_size`.

## [0.13.0] — 2026-12-19

### Added
- **PaddleOCR-VL: document recognition, vision tower and decoder both on the BPU.**
  [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8)'s 0.9B recognizer reads
  one layout element per call — text, a table (OTSL), a formula (LaTeX), a chart — with the task
  as the prompt: `bllm.load(dir).chat("OCR:", images=[crop])`. The package is
  `ruisv/bllm-paddleocr-vl-1.8` on Hugging Face (`s100p/ctx4k/`). On an RDK S100P, 145
  OmniDocBench elements that calibration did not use (80 text, 40 formulas, 25 tables), greedy:
  text NED against ground truth 0.059 (the float model 0.054), formulas 0.175 (0.178); 81% of
  text, 73% of formulas and 56% of tables read exactly as the float model does. bpurt and libdnn
  give identical replies on all 145. First token 0.73–0.90 s (the vision tower ~0.58 s of it),
  decode 62–66 tok/s, BPU memory 4.0 GiB.
  - **Each image keeps its aspect ratio.** The new NaViT tower (`bllm/native_navit.h`) resizes
    as HF's `PaddleOCRVLImageProcessor` does — `smart_resize`, then Pillow's 8-bit bicubic, both
    re-implemented and held to HF and Pillow bit for bit (`tests/test_paddleocr_vl.py`) — and
    hands the graph the per-row inputs that depend on the image's grid (resized position
    embedding, 2-D rope, padding mask), so one compiled graph serves every shape. A bucket may
    be a chain of part graphs; the residual stream stays in BPU memory between them.
  - **PaddleOCR-VL's own template** (`chat.format = "ernie"`): `<|begin_of_sentence|>User: `,
    the image between `<|IMAGE_START|>` and `<|IMAGE_END|>`, the text, `\nAssistant:\n`; a reply
    closes with `</s>`. Image rows take mrope positions over a `rows × cols` grid, the next text
    token at `max(rows, cols)` past the image, as HF places them.
  - `NativeVlmSession.last_image_grid` / `last_image_bucket`, `encode_image(image)` (one image's
    decoder rows) and `chat_rows(text, rows, rows_h, rows_w)` (a turn with the image given as
    rows — what measures the decoder apart from the tower); the same on `bllm::NativeVlm`.
    `bllm._bllm_native.smart_resize` and `resize_bicubic_pil` expose the preprocessing.
- **`bllm-make-model-dir` writes a PaddleOCR-VL manifest.** `--vision-kind navit` with
  `--pos-table` (the tower's position-embedding table), `--min-pixels` / `--max-pixels`, and the
  ERNIE template picked from the tokenizer's markers (`<|begin_of_sentence|>`,
  `<|IMAGE_START|>`), with no system block unless `--system` gives one, as in PaddleOCR-VL's own
  template. A NaViT tower without its position table, patch or normalisation is refused. The
  published package's `model.json` is the tool's output, and reads the 145 evaluation elements
  exactly as before.

### Changed
- **Building the native backend needs bpurt 0.3** (`find_package(bpurt 0.3 REQUIRED)`). bpurt
  0.3 changes its soname to `libbpurt.so.0.3`, so BLLM 0.12.x packages stay on bpurt 0.2 and this
  one takes 0.3.x.

## [0.12.1] — 2026-12-18

### Fixed
- **A long prompt on libdnn comes out the same every time on an S600.** A Qwen3.5 prefill graph
  runs the MatMuls against the recurrent (Gated DeltaNet) state on the CPU, and they read the
  state straight from BLLM's buffer, which the BPU wrote in the previous chunk. BLLM never
  invalidated that buffer. The caches alternate between two buffers, so the CPU could still hold
  lines from reading the same one two chunks earlier, and read part of an old state. On an S600
  (Qwen3.5-4B, four-core graphs) a 991-token prompt fed in one call came out different on 13 of
  30 runs, and one twice as long on 7 of 9, with libdnn as shipped and with BLLM's CPU kernels;
  the first wrong value was always in a layer whose state the CPU reads. Each prefill chunk on
  libdnn now invalidates the recurrent caches first (about 50 MB on that model, 0.9 ms of a 415 ms
  chunk). Then 48 of 48 runs of that prompt, half through `chat()` and half fed in one call,
  matched feeding it one chunk per call bit for bit (the state after a 96-token reply and every
  token's log-probability; for those fed in one call, the state after the prompt too), and with
  BLLM's CPU kernels they matched bpurt. bpurt invalidates what its own CPU nodes read and was
  right in every run. The S100P, whose graphs read the state the same way, never showed it; there
  the output is unchanged token for token and so is the speed.

## [0.12.0] — 2026-12-17

BLLM runs its graphs on bpurt, its own BPU runtime: the same tokens as before, the first token
sooner, less BPU memory.

### Changed
- **bpurt is the default runtime.** bpurt reads the `.hbm` itself, builds the BPU tasks, runs the
  CPU nodes between BPU segments on its own kernels and talks only to the board's driver library
  (libbpu); libdnn, libhbrt4 and libhbtl are not involved. Greedy output is token-identical to
  libdnn with BLLM's CPU kernels; in text sessions so are the log-probabilities of every token
  and the whole cache state after every turn. Checked on an S100P with Qwen3.5 0.8B / 2B / 4B (text and image),
  the official LLM 2.0 Qwen3-0.6B, Qwen3-VL-2B (text and image), MiniCPM5-2B and Qwen3-ASR,
  Qwen2.5-Omni (text and image), the embedder (identical vectors) and π0.5's three graphs.
  Measured on an S100P (median, each run its own process, the three runtimes alternating); each
  cell is libdnn as the vendor ships it → libdnn with BLLM's CPU plugin → bpurt:

  | model | prefill chunk | time to first token | decode | BPU memory |
  |---|---|---|---|---|
  | Qwen3.5-0.8B | 282 → 172 → 155 ms | 2.83 → 1.72 → 1.55 s | 19.11 → 19.12 → 19.28 tok/s | 1370 → 1370 → 1256 MiB |
  | Qwen3.5-2B | 306 → 195 → 179 ms | 3.05 → 1.95 → 1.79 s | 13.49 → 13.50 → 13.64 tok/s | 2478 → 2478 → 2362 MiB |
  | Qwen3.5-4B | 698 → 403 → 375 ms | 6.98 → 4.03 → 3.75 s | 6.28 → 6.29 → 6.33 tok/s | 5637 → 5637 → 5325 MiB |
  | Qwen3-0.6B (LLM 2.0) | 164 → 164 → 163 ms | 0.49 → 0.49 → 0.49 s | 40.5 → 40.4 → 41.6 tok/s | 968 → 968 → 966 MiB |
  | MiniCPM5-2B (LLM 2.0) | 262 → 262 → 261 ms | 0.78 → 0.78 → 0.78 s | 29.0 → 29.1 → 29.9 tok/s | 1454 → 1454 → 1445 MiB |

  (Qwen3.5: a 32-token chunk, a 300-token prompt; LLM 2.0: a 256-token chunk, a 600-token
  prompt.) BLLM's plugin is what makes libdnn's Qwen3.5 prefill fast (its MatMul runs on the CPU);
  the LLM 2.0 graphs have no CPU MatMul. On an S600, Qwen3.5-4B, libdnn with the plugin → bpurt: a
  prefill chunk 415 → 186 ms (2.24x), the first token of a 300-token prompt 4.14 → 1.86 s, decode
  14.3 → 14.8 tok/s, BPU memory 17711 → 13476 MiB, and a 970-token prompt with a 96-token reply
  20.2 → 12.7 s.
- **A file bpurt does not support runs on libdnn**, with one line on stderr giving the reason;
  graphs that pass buffers to each other (a text model's decode and prefill) always share one
  runtime. `BLLM_RUNTIME=dnn` puts every model of the process on libdnn.
- `bllm.runtime_info()` names the runtime of every loaded file (`models`), the default
  (`runtime`), `bpurt_version` and `bpurt_library`; `bllm-bpu-mem --load` and the example
  programs print it too.
- Reading an official LLM 2.0 package's configuration (`read_hbm_desc`, done once when
  `bllm.load()` first sees the package) no longer loads the model into BPU memory: bpurt reads
  the description from the file.
- BLLM's CPU kernels (`libbllm_cpu_ops.so`) serve models on libdnn only; `BLLM_CPU_OPS_THREADS`
  sets the CPU threads on both runtimes. `set_bpu_priority` maps onto the driver's levels as
  libdnn does (255, 254, everything below).
- **Building the native backend needs bpurt 0.2** (`find_package(bpurt 0.2 REQUIRED)`, a shared
  library installed on its own); `bllmConfig.cmake` finds it for downstream projects. bpurt's
  default f32 MatMul is now the vendor's exact one; BLLM asks for its own fused kernel, the one
  its CPU plugin gives libdnn, so the two runtimes still compute the same tokens.
- **`bllm.bpu_memory()` returns a different dict**: `regions`, `capacity`, `used`, `free`,
  `users` (who holds how much), `largest_region`, `spans_regions` and `complete`, instead of
  the largest and total allocatable blocks. Its `total` argument is ignored with a warning;
  `bllm-bpu-mem --quick` is accepted and does nothing.
- C++ `probeBpuMemory()` is removed; use `bpuMemory()`.

### Fixed
- **`bllm-bpu-mem` and `bllm.bpu_memory()` no longer allocate to measure.** They found the free
  BPU memory by allocating every free block, which made any other process's allocation fail
  meanwhile, and ION's error path for a failed allocation that spans regions can crash the
  kernel (it did on an S100P). Now the ION regions come from the device tree and what each
  process holds from the kernel's per-process list of its buffers: nothing is allocated, it takes
  milliseconds, and it also says who holds the memory. As a regular user only your own processes
  are seen; with sudo, every process. `--load` measures exactly what the loading process took.
- **`bllm.load(omni, vision=False)` works.** It gives Qwen2.5-Omni's text tower as a plain text
  session, without the vision and audio towers, but failed on loading: the text session looked
  for graphs named `prefill`/`decode` (the Omni tower's are `text_model_prefill`/
  `text_model_decode`) and refused a tower that takes its rope from the host. It now drives that
  tower with the rope base and mrope split its multimodal session uses, and replies to a text turn
  token for token as the multimodal session does. `snapshot()`/`save_state()` work on it too.

### Added
- **`bputop`**: like `top` for the BPU. Load per core with a history chart, clock and governor,
  temperature, BPU memory, and the processes holding it. Reads /proc and sysfs only, needs no
  hobot library; it comes with bpurt; `--once` / `--json` for one snapshot.
- C++ `bllm::bpuMemory()`, `bpuMemoryOf(pid)` and `bpuStatus()` (`bllm/runtime.h`), the same
  numbers, with no hobot dependency: bpurt's (`bpurt/status.h`).

## [0.11.1] — 2026-12-15

Fixes for 0.11.0's CPU kernels in two uncommon cases; the Qwen3.5 packages on Hugging Face are
one file now and take about a third less BPU memory.

### Fixed
- **CPU kernels: a matrix-product layout the kernel does not handle goes back to the runtime's own
  kernel.** 0.11.0 looked for that kernel where a plugin cannot see it, found nothing, and failed
  the call. No published model package takes that path, but another model in the same process
  doing a different matrix product on the CPU (2-D, 4-D, a broadcast batch, a transposed input,
  f16) would fail. A new on-board test compares each case with the runtime's kernel: those
  layouts now give bit-identical results, the Qwen3.5 ones differ by about 1e-7.
- **CPU kernels: after the model load, only our own entry is taken out of
  `HB_NN_CUSTOM_LIB_PATH`.** 0.11.0 restored the whole variable to what it was before the load,
  which left behind an entry another library in the process had added meanwhile.

### Changed
- **Qwen3.5 packages on Hugging Face (`s100p/`, `s100/`): the decode and prefill graphs are one
  `model.hbm`**, sharing one copy of the weights. An image+text session takes 29–41% less BPU
  memory (4B ctx4k: 6.7 GiB instead of 10.7) and 23–42% less time to load; the output is
  byte-identical. `model_prefill.hbm` is no longer needed, and any bllm that ran the old packages
  runs these. `s600/` is unchanged.
  The Qwen3.5-4B S100P packages therefore run image+text in ION `balanced` (6.75 GiB measured)
  instead of needing `bpu_first`; the ION advice in the docs says so now.

## [0.11.0] — 2026-12-14

Qwen3.5 answers 1.5–1.85x sooner, by upgrading alone: no change to code, model packages or
configuration.

### Added
- **CPU kernels for Qwen3.5 (`libbllm_cpu_ops.so`), in the conda package and on by default.** The
  prefill graphs leave hundreds of small matrix products per 32 tokens on the CPU, and the hobot
  runtime computes them on one core, which takes about as long as all the BPU work. Before it
  loads its first model, BLLM now has the runtime use its own NEON kernel instead, on two cores
  (four on an S600):

  | model | board | time to first token, 400–800 token prompts |
  |---|---|---|
  | Qwen3.5-0.8B | S100P | 6.18 s → **4.00 s** |
  | Qwen3.5-2B | S100P | 6.86 s → **4.58 s** |
  | Qwen3.5-4B | S600 | 14.58 s → **7.88 s** |

  Accuracy is unchanged: over 16 prompts per model every first token is the same, and measured
  against stepping the prompt through the decode graph, the old and new kernels are equally close.
  Of the 48 greedy 48-token replies 41 are identical; the rest take another wording part-way, from
  rounding.
- **`bllm.runtime_info()["cpu_ops"]`** (`RuntimeInfo::cpu_ops` in C++): `"on"`, or `"off: <why>"`.
  They are enabled on the HBRT 4.7 hobot runtime (RDK S100 / S100P OS 4.0.5, S600 OS 5.1); on any
  other the runtime's own kernels stay in use. `BLLM_CPU_OPS=0` switches them off,
  `BLLM_CPU_OPS_THREADS=n` sets the cores.
- **`bllm::enableCpuOps()` in C++.** The runtime picks its kernels up once per process, at the
  first model load, so a program in which another library loads a model first calls this before
  it does. In Python, `import bllm` has done so.

### Fixed
- **Docker: both images pin bllm 0.11.0.** They were still at 0.10.1, without the two
  fixes the S600 Qwen3.5-4B package needs (0.10.2, 0.10.3).
- **Docker: `BLLM_PERF_MODE=1` writes the performance registers on an RDK S100P only.** The
  two writes are what D-Robotics' `set_performance_mode.sh` does, and that script reads the
  board ID and exits on any other board; the entrypoint wrote them on every board, the S600
  image included. On another board it now skips them with a message; `BLLM_PERF_REGS`
  still overrides. The guides say per board how to set performance mode — on an S600, the
  BPU clock governor.

## [0.10.3] — 2026-12-09

Qwen3.5-4B on an RDK S600: a text turn and then an image no longer runs out of BPU memory.
`bllm-bpu-mem --load` measures what a model really takes.

### Added
- **`bllm-bpu-mem --load`: what a model really takes.** It loads the model, runs every graph
  once (a prompt longer than one prefill chunk, an image too when there is a vision tower,
  one decoded token) and reports the BPU memory that took and what is left; a model that
  cannot run fails there, with exit code 1. Tens of seconds for a large model.

### Changed
- **`bllm-bpu-mem` without `--load` says only that the graphs fit.** It adds up the `.hbm`
  sizes, but a graph also takes intermediate memory when it first runs, and BLLM its caches:
  the S600 Qwen3.5-4B package is 8.4 GiB of graphs and 18 GiB running, and the static check
  called it a fit on a board where it could not load. The verdict now says "the graphs fit"
  and points to `--load`. The JSON verdict values are unchanged.

### Fixed
- **Qwen3.5: text and then an image could run a large model out of BPU memory.** A prefill
  chunk's task is released while the next one runs, which hides ~90 ms a chunk on the S600
  Qwen3.5-4B prefill. While it lives, though, the runtime cannot give its engine to the new
  task and copies it, intermediate memory and all (2.5 GiB there). After a text turn that
  copy no longer fit, and the image's first chunk failed with "hbUCPSubmitTask failed".
  A failed submit now releases the previous task and retries, and the session keeps doing
  so. Where the copy fits nothing changes; where it does not, the session runs on one engine
  (16.0 GiB instead of 18.5) — the runtime logs the failed allocation once.
- Three tests depended on the model or the picture they got: the image test asked for the
  main colour (a blue bus is "蓝色" seen or not), the stop-string and multi-turn tests let
  the model think or sample, and the overflow test's prompt fit in a Qwen3.5 4k window.

## [0.10.2] — 2026-12-09

Qwen3.5 on an RDK S600: the token after a prefill chunk or a `restore()` no longer
sometimes comes out twice. And `bllm-bpu-mem`, to see how much BPU memory is free.

### Added
- **`bllm-bpu-mem`: how much BPU memory is free, and whether a model fits.** The BPU can use
  only the ION regions the device tree reserves, and each graph's weights load as one
  allocation, so a model needs its largest `.hbm` to fit the largest free block and all its
  graphs to fit the free total. The tool measures both by allocating (0.3–3 s, everything
  freed again), prints the ION regions next to them, and given a model directory
  lists its graphs and says fits / tight / does not fit (exit code 1), with what to do about
  it. On an S600 whose ION regions have their `cpu_first` sizes it finds no block over
  1.98 GiB, so Qwen3.5-4B cannot load there in any form. `--quick` measures only the largest
  blocks; `--json` prints JSON. Also `bllm.bpu_memory()` and C++ `bllm::probeBpuMemory()`.

### Fixed
- **Qwen3.5 (hybrid): the token after a prefill chunk or a `restore()` could repeat.** The
  engine copied the chunk's last logits (or the restored ones) into the buffer the decode
  graph writes next and left them dirty in the CPU cache. On an RDK S600 the next step's
  cache invalidate wrote them back over the logits the BPU had just produced, so that step
  read the old ones and repeated the token — "TheThe image…", "HelloHello" — in some runs
  and not others, depending on what else had evicted those lines. The buffer is now cleaned
  after every CPU write. An S100P never showed it, and its replies are unchanged. A new test
  in `tests/test_prefill_pads.py` repeats both cases against a reference whose buffer was
  flushed; it fails on an S600 without the fix.
- `native_hybrid_engine.h` includes `<functional>`, so it builds with gcc 13 (Ubuntu 24.04).

## [0.10.1] — 2026-11-27

Speech: a sentence the model skipped no longer comes back empty; silence still does.

### Fixed
- **Speech: an empty reply to plain speech is recovered.** Now and then Qwen3-ASR stops before
  the first word of a clearly spoken sentence and returns nothing (5 of 2400 AISHELL-1 decodes;
  the official runtime does it too). How sure the model was of that stop does not separate it
  from silence, but what comes after it does: decoded past the stop, a skipped sentence comes
  back whole and confident, while silence, noise, hum and tones give only a filler ("嗯。",
  "The."). So an empty reply is decoded once more and kept only if it reads as a confident
  sentence (6+ distinct tokens, mean log-probability −1 or better, a stop of its own). All 5
  came back; the other 2395 transcripts are unchanged; none of 96 decodes of silence, noise,
  room tone, hum and tones gained text. AISHELL-1 CER: clean 4.11% → 3.92% and noisy 7.48% →
  7.41% with Chinese forced, noisy 7.76% → 7.32% with the language detected. On by default;
  `rescue_empty=False` (C++ `AsrOptions::rescue_empty`) returns empty replies as given.
  The other early stops seen on AISHELL-1 — a sentence cut off after a few characters, the same
  in the official runtime and the 1.7B package — turned out to be the test audio: those clips
  hold only that much speech (Paraformer stops at the same place; the rest is room noise or
  low-frequency hum), so there is nothing to recover.

## [0.10.0] — 2026-11-26

Speech in: the official Qwen3-ASR packages load as unzipped, as accurate as the official
runtime and a little faster, and a recording can go straight on to Qwen3.5.

### Added
- **Speech recognition: the official Qwen3-ASR packages load as unzipped.** `bllm.load()` on an
  official LLM 2.0 package with an `*_audio_*.hbm` (Qwen3-ASR-0.6B / 1.7B, S100P) returns a
  `NativeAsrSession` — `transcribe(audio, language=None, context="")` and
  `stream_transcribe(...)`; C++ `bllm::NativeAsr` (`bllm/native_asr.h`). Audio is a file
  (WAV in-process, other formats through ffmpeg) or an array (float32 / int16, any sample
  rate). The language is forced (a name or a code) or named by the model; `context` passes
  names and terms. A recording longer than one pass of the 1024-token cache (about 40 s) is
  cut at quiet points, upstream qwen-asr's rule, and the pieces are transcribed and joined.
  On AISHELL-1 (600 clean + 600 noisy utterances), with Chinese forced, the character error
  rate is 4.11% / 7.48% against the official runtime's 4.63% / 7.62%, and an 11.4 s clip
  takes 1499 ms end to end against its 1537 ms (1.7B: 2658 against 2853). The transcripts
  are not word-for-word the official ones: the package's audio encoder is so sensitive that
  a 1-LSB change in any single input value changes nearly every output value (row cosine
  down to 0.81), and the two front ends differ in the last bit of a handful of values.
- **Detecting the language does not lose the transcript.** Asked to name the language
  itself, this compiled model answers "no speech" for about one Mandarin utterance in six
  and writes nothing (AISHELL-1: 16% CER); the official runtime, which gives it an empty
  name, loses one in ten (10.0% / 15.9%) and never learns the language. BLLM has the model
  pick among the 30 languages it knows, then transcribes as if that one were forced: 4.57% /
  7.76%, Mandarin named for 574 / 588 of 600, silence and noise still empty.
- **Talk to Qwen3.5**: `examples/voice_chat.py` takes a recording (or the microphone),
  transcribes it with Qwen3-ASR, streams Qwen3.5's answer and, with bcdl installed, speaks it
  with bcdl's Matcha-TTS. `examples/asr_native.cc` is the C++ transcription CLI.
- **`/v1/audio/transcriptions` on bllm-serve** (OpenAI's API: `language`, `prompt`,
  `response_format` json / text / verbose_json, `stream`), from an ASR package named by
  `BLLM_ASR_MODEL` — next to the chat model or on its own.

### Changed
- **The log-mel front end is an FFT in double, 9x faster.** The direct 400-term float sum it
  replaces lost the quiet bins to cancellation — against the official Qwen3-ASR runtime's
  features it was off by up to 21 LSB of the encoder's int16 input — and took 199 ms of an
  11.4 s clip; the mixed-radix FFT (400 = 4·4·5·5) over sparse mel bands takes 22 ms.
  Qwen2.5-Omni's audio path shares it.

## [0.9.0] — 2026-11-26

One conda package for the whole S-series: the packages stop bundling the hobot runtime and
use the board's own.

### Changed
- **The conda packages no longer bundle the hobot SDK.** `libbllm` used to depend on
  `hobot-dnn`, which put an S100 SDK build of the runtime (`libdnn`, `libhbucp`, `libhbrt4`,
  `libhbtl`) into the environment, ahead of the board's own in `/usr/hobot/lib` — on an
  S100P too, where `libdnn`, `libhbucp` and `libhbtl` are not the files the board's OS
  image ships. That runtime has to match the board's firmware: on an S600 it is a build for
  another platform, which is how bcdl's packages returned shifted or NaN outputs there
  ([bcdl#1](https://github.com/ruisv/bcdl/issues/1)) while nothing raised. Now `libbllm`
  links against the board's SDK and keeps `/usr/hobot/lib` on its rpath; the SDK headers
  are the same across the S-series and BLLM calls only the stable hbDNN / hbUCP C API, so
  one package serves S100, S100P and S600 and survives an OS upgrade. Upgrading an existing
  environment removes `hobot-dnn` from it. On S100P the published 0.8.0 binary generates the
  same text and perplexity, bit for bit, once `hobot-dnn` is removed from its environment.
- **`bllm-s600` / `libbllm-s600` are discontinued.** They were the `bllm` binaries
  depending on `hobot-dnn-s600` (the S100 `libdnn` / `libhbucp` plus an HBRT 4.10.1
  `libhbrt4`). On an S600, replace them:
  `conda remove bllm-s600 libbllm-s600 hobot-dnn-s600`, then `conda install bllm` as on any
  board. A nash-p `.hbm` now has to come from a toolchain the board's own runtime loads; a
  build that is too new fails at load with "libhbrt4.so needs to be updated".
- The S600 server image (`docker/Dockerfile.s600`) stages the S600 board's runtime, as the
  S100 image always did, instead of installing `bllm-s600`. Both images pin bllm 0.9.0
  (they were still at 0.1.6).
- Strides the runtime leaves to the caller (`-1`) are resolved at 64-byte row alignment,
  which the S600 requires, instead of 32; 64 satisfies the S100/S100P too
  ([bcdl#2](https://github.com/ruisv/bcdl/issues/2) is the same fix). No graph we know of
  has one — across the 33 graphs on our S100P, ours and the official packages alike, every
  stride is compiled in and reported as-is — so nothing changes for them.

### Added
- **`bllm.runtime_info()` / `bllm::runtimeInfo()`** — which hobot runtime the process
  actually loaded: the DNN and UCP versions, the SoC name, and the file libdnn was resolved
  from. Normally that file is under `/usr/hobot/lib`; anywhere else means another copy of
  the SDK is shadowing the board's, which is invisible from the results alone. Include it
  in bug reports.

## [0.8.0] — 2026-11-13

The OpenAI server does tool calls and `reasoning_content` the way each model's own chat
template does, and on the re-released Qwen3.5 packages a short prompt reaches its first
token 4–7x sooner.

### Added
- **The OpenAI server calls tools and returns reasoning on its own.** On a model whose
  manifest names its chat template family (`chat.dialect`), a request's `tools` reach the
  model in that template's own format, and a call comes back as OpenAI `tool_calls` with
  `finish_reason: "tool_calls"`; `role: "tool"` results and an assistant's earlier calls go
  back into the prompt the same way, so the whole call → result → answer loop works,
  streamed or not. Thinking is split into `message.reasoning_content` (and
  `reasoning_content` deltas) and kept out of `content`. Four families: `qwen2.5`, `qwen3`,
  `qwen3-instruct` (Hermes-style `<tool_call>{json}`) and `qwen3.5` (its XML calls, with
  argument types read from the tool's schema). Official 2.0 packages get the family from
  their template — Qwen3, Qwen3-2507, Qwen2.5 and Qwen3-VL; `bllm-make-model-dir --dialect`
  writes it for a package of our own. Checked end to end on official Qwen3-1.7B,
  Qwen3-4B-Instruct-2507 / Thinking-2507 and Qwen2.5-3B, and on a Qwen3.5-0.8B.
  `tool_choice` takes `"auto"` and `"none"`; forcing a call is refused with a 400 for now,
  as are `tools` sent to a model without a family (MiniCPM5, Phi-4-mini, 1.0 packages) —
  they used to be ignored without a word. `/metrics` reports `chat_dialect`,
  `supports_tools` and `thinking`.
- `chat_config` includes the manifest's `dialect`.
- **Qwen3.5: a short prompt's first token no longer waits on one decode step per token.**
  The part of a prompt that does not fill a whole 32-token prefill chunk — all of a
  typical question — used to be stepped through the decode graph, so time to first token
  was a cliff rather than a slope: on 0.8B a 31-token prompt took 1.71 s, a 32-token one
  0.39 s. A prefill graph built to take pads now runs that tail as one padded chunk (the
  pads leave the recurrent state untouched, and the engine takes their K/V back out of the
  attention window): 7–31 tokens now cost ~0.37 s flat, 37–63 tokens ~0.68 s. Tails shorter
  than the package's `prefill_min_tail` (5–8 tokens, measured per package) are still
  stepped, where that is faster; a whole chunk costs ~2% more. Such a graph has the same
  inputs and outputs as before, so older bllm versions run the re-released packages
  exactly as they ran the old ones; the package declares it with `prefill_pads: true` in
  `model.json` (`bllm-make-model-dir --prefill-pads`), and `prefill_min_tail`
  (`--prefill-min-tail`) moves the threshold. Sessions report `prefill_pads` and take `prefill_min_tail`. Needs
  the re-released Qwen3.5 packages; older ones keep stepping the tail.

### Changed
- On those models the server renders the **whole** conversation as the template does —
  byte-identical to the original HF templates, tested with jinja2 on all six (the official
  packages embed the same ones). That is more than tools: Qwen2.5 gets its default system
  prompt when the request has none, and Qwen3 drops the thinking of turns before the last
  question. Models without a family render exactly as before.

## [0.7.0] — 2026-11-12

Official D-Robotics LLM 2.0 packages load as unzipped — the nine S100P text packages
and the five image packages — with greedy output token-identical to the official
runtime and decode at its speed. S600 (`nash-p`) packages, whose I/O is fp16, are
not supported yet and are refused with a clear error.

### Added
- **The native engine drives the official D-Robotics LLM 2.0 graphs.** A 2.0
  language `.hbm` takes `input_embeddings` (int16) + `position_ids` (int32,
  `[1,T]`, or `[3,1,T]` for mrope) + `attention_mask`, with the KV window in and
  only the new rows out — the same window contract as before, with the token id
  replaced by a host embedding from the package's fp16 `*_embed_tokens.bin`. It has
  the same input count as the 1.0 token graphs, so the contract is recognised by
  tensor name; extra prefill-only inputs (Qwen3-VL's deepstack features) are found
  and left at zero for text. Point `model.json`'s `embed` at the table and the
  package loads like any dense model. Checked on S100P against the official
  `chat_demo` on Qwen3-0.6B w8: greedy output **identical, token for token**,
  over 120-token replies in Chinese and English.
- **`bllm.load(<official 2.0 package dir>)` loads it as-is.** The package carries
  no tokenizer or config files: everything is a description JSON embedded in the
  language `.hbm`. BLLM reads it once (`read_hbm_desc`), writes `model.json` +
  `tokenizer.json` into a cache dir of symlinks, and a second load reads nothing
  (2.66 s → 1.35 s for Qwen3-0.6B). Stop tokens come from `generation_config`; the
  chat format is the template's family, ChatML or Phi-style, mapped onto the
  built-in formats (anything else is refused rather than guessed); the name
  carries context, quantization and board. C++ users get the same directory from
  `bllm-make-model-dir official <out_dir> <package_dir>`. A VLM package loads as an
  image session (next entry); `vision=False` (`--text-only`) gives its text tower
  alone.
- **Official VLM packages chat about images: Qwen3-VL and Qwen2.5-VL.**
  `bllm.load("Qwen3-VL-2B_w4/")` returns a `NativeVlmSession`. Every input BLLM
  feeds the graphs — `pixel_values`, the embeddings with the image spliced in, the
  3-D positions, the mask and Qwen3-VL's three DeepStack maps — is **byte-identical
  to the official runtime's**, checked against its own tensor dumps on Qwen3-VL-2B
  and 4B and Qwen2.5-VL-3B, and greedy replies match the official `chat_demo` token
  for token on all five S100P VLM packages. Four cases each — the SDK's own photo
  asked in Chinese and in English, the same photo stretched to 1600×400, a drawn PNG
  with text and shapes:

  | package (S100P) | identical | vision tower | TTFT (BLLM) | decode official / BLLM |
  |---|---:|---:|---:|---:|
  | Qwen3-VL-2B w4 | 4/4 | 180 ms | 404–409 ms | 26.2 / 26.1–26.2 tok/s |
  | Qwen3-VL-4B w4 | 4/4 | 181 ms | 723–728 ms | 14.7 / 14.7 tok/s |
  | Qwen2.5-VL-3B w4 | 4/4 | 302 ms | 902–907 ms | 21.7 / 21.3–21.7 tok/s |
  | Qwen3-VL-8B w4 | 4/4 | 229 ms | 1008–1017 ms | 9.0 / 8.7–9.0 tok/s |
  | Qwen2.5-VL-7B w4 | 4/4 | 304 ms | 1457–1464 ms | 10.4 / 10.2–10.4 tok/s |

  The three graphs take the same BPU time under both runtimes; what TTFT adds on
  top is host work (preprocessing ~8 ms, splicing ~15 ms, against the official
  runtime's ~4 ms for the latter). What that took:
  - the image is stretched to the tower's side with OpenCV `INTER_CUBIC`, as the
    official runtime does, reproduced bit for bit without linking OpenCV (checked
    against cv2 across shrink, enlarge, odd sizes and rounding ties;
    `bllm._bllm_native.resize_cubic_cv` exposes it), then normalised in the float
    form that reproduces their int16 input for every pixel value;
  - Qwen3-VL's DeepStack maps ride with the image rows into the prefill graph's
    extra inputs; any token that carries them is prefilled, never decoded;
  - a quantised tower feeds the quantised decoder as `rint(q · (s_out/s_in))`, the
    official formula — on Qwen3-VL-4B, where the two scales differ, the
    dequantise-then-divide we had disagreed on ~1 value in 600 and changed the
    reply from the first token;
  - Qwen2.5-VL's tower returns its tokens in window-attention order (HF's final
    reverse permutation is not in the exported graph), so they are put back in
    raster order on the host; its positions are `[1,3,T]` for prefill and a single
    row for decode, so a token with a 3-D position is always prefilled.
  The geometry comes from the package's own `preprocessor_config`; `model.json`
  records it under `vision` (`resize: "cv_cubic"`, `window`).
- `NativeVlmSession.last_ntok`, as on `NativeSession`; the server's image path now
  counts `usage` and `finish_reason` with it too.
- **The think switch follows each model's template.** `model.json`'s `chat` takes
  `think_on` / `think_off` — what goes after the assistant marker with thinking on
  or off — and `thinking_default`. Templates differ in exactly this: Qwen3 thinks
  unprompted and closes an empty block when off, MiniCPM5 opens `<think>\n` when
  on, a thinking-only checkpoint opens it either way, and a model without a think
  mode adds nothing. Official packages get all three read off the template, with
  thinking off by default as in the official runtime; manifests without the fields
  behave as before. `thinking_switchable` and `chat_config` say what a session
  will render.
- Official packages also take the template's own default system prompt (none for
  most; Qwen2.5's fixed one), a BOS the template always emits (MiniCPM5), and the
  Phi-style family where the role markers are built by concatenation (Phi-4-mini).
- `bllm_selfengine --embed <table>` for embedding-input graphs, and
  `bllm_chat_native --no-think` (the template's `enable_thinking=False`).

### Changed
- **Each BPU task handle is released one step late,** during the next task's BPU
  time instead of on the critical path. `hbUCPReleaseTask` measured 1.25 ms per
  decode step on an LLM 2.0 graph and 0.58 ms on a 1.0 one. Decode on S100P:

  | model | before | after |
  |---|---:|---:|
  | Qwen3-0.6B w8 (official 2.0), chat path | 37.8 tok/s | **40.3 tok/s** (official runtime: 40.45) |
  | Qwen2.5-1.5B (1.0 dense) | 23.74 tok/s | 24.06 tok/s |
  | Qwen3.5-2B (hybrid), vs the 0.5.2 package | 13.97 tok/s | 14.25 tok/s |

  Output is unchanged — the release was never on the data path.

- A ChatML or Phi session with an empty system prompt sends no system block, as
  the HF templates do when no system message is given (it used to send an empty
  one).
- **Prefill reads the KV window in place.** Its cache inputs are bound to the same
  ring the decode graph reads instead of being zeroed and refilled every chunk —
  226 MB of memset and cache maintenance per chunk on a 36-layer model — and the
  graph's own cache buffers are no longer allocated. About 10 ms off every prefill
  chunk on Qwen3-VL-4B, and that much less ION.
- `NativeVlmSession` decodes image **paths** with Pillow when it is installed
  (libjpeg, as HF processors and the official runtime decode), applying EXIF
  orientation. stb, still the fallback and the C++ examples' decoder, is off by 1–3
  levels in ~5% of a JPEG's values. Arrays are untouched.
- On LLM 2.0 graphs the masked attention value is `mask_pad_value` quantised through
  the mask's scale, as the official runtime writes it (-32760 at Qwen3-VL's scale of
  1.00026); numerically the same -inf, byte-identical input.

### Fixed
- **An LLM 2.0 graph's embedding input is now byte-identical to the official
  runtime's.** It was quantised as `x × (1/scale)`; the official runtime divides,
  and the two disagree whenever `x / scale` sits a hair under .5 — which fp16 table
  values do often: Qwen3-4B's `0.0294189453125 / 4.16256762e-06 = 7067.4997`,
  times the float reciprocal `7067.5000`. 54 such elements in a 19-token prompt,
  found against the official runtime's own tensor dump, sent greedy decoding down
  a different reply from the third token on; padded prefill positions are now 0
  as the official runtime writes them, too. (The Omni path is unchanged.)
- The prefill logits row pitch is read from the tensor's resolved stride instead
  of being assumed to be the vocabulary padded to 32 bytes.
- An official template that writes its default system turn in literal text rather
  than a string (Qwen2.5-VL: "You are a helpful assistant.") had it missed.
- `bllm_graph_probe` released the model before its last task handle.
- **`response_format: {"type": "json_object"}` now means an object**, as OpenAI
  defines it, via the new `bllm.json_object_grammar()` (`json_grammar()` still
  means any JSON value). With any value allowed, Qwen3-1.7B answered with one long
  top-level string.
- **JSON grammars bound their whitespace** — one space, or a newline and up to 20
  indentation characters (llama.cpp's bound) — and no longer allow trailing
  whitespace. Unbounded, a model could satisfy the grammar forever: Qwen2.5-1.5B
  produced `1.1` and then newlines to the token limit.
- **`finish_reason` and `usage.completion_tokens` count the tokens actually
  generated** (`last_ntok`). Re-encoding the reply merges tokens that were generated
  separately, so a reply cut at `max_tokens` undercounted and was reported as
  `stop`.
- **The OpenAI server no longer injects an empty `<think></think>` into models that
  have no think mode** (Qwen2.5, Qwen3-Instruct-2507, Phi): the assistant opener
  now uses the model's own think-off tail. `chat_template_kwargs.enable_thinking`
  is honoured, and wins over the top-level field.

## [0.6.0] — 2026-09-02

### Added
- **Multi-core BPU is usable end to end on S600, and it is per-graph.** The
  engine has bound cores from the model's own compiled count since 0.5.0, but no
  multi-core artifact had ever run: every one was rejected at submit. Both walls
  are now understood.

  The shipped S600 package mixes core counts — the vision tower at **four**
  cores, the prefix and expert at one — because the engine reads each graph's
  count independently and that is where the win actually is:

  | graph | 1 core | multi-core | |
  |---|---:|---:|---|
  | vision, per camera | 59.0 ms | **29.8 ms** (4 cores) | **1.98×** |
  | prefix | 42.6 ms | 40.0 ms (2 cores) | 1.07× |
  | expert, per step | 10.7 ms | — | does not compile |

  **Per 50-action chunk: 220 → 159 ms**, with the output **bit-identical** to the
  single-core package (cosine 1.000000000, max|Δ| 0.00000). Multi-core changes
  scheduling, not arithmetic.

- **A multi-core submit failure now explains itself.** The raw hbDNN error says a
  temporary memory space could not be obtained, which reads as a driver or load
  problem; it is a **compile-time budget**. `submitAndWait` says so.

### Fixed
- **The conversion scripts no longer copy `leap_llm`'s `max_l2m_size`.** That
  24 MB budget is what made every multi-core `.hbm` unloadable: *"Get BPU
  temporary memspace failed"*, identically on cores 0,1 / 2,3 / 1,2 — which is
  why it looked like hardware rather than a build. Leaving the budget to the
  compiler makes the same graph load and run. The default is now 0 (unset).

### Known
- **`core_num=4` still fails to compile** for the prefix at full depth and for
  the expert at any depth, with `TilingConfig.cpp:1489`. Bisection rules out the
  obvious explanations: it is not the L2M budget (it fails without it), not RoPE
  (a single prefix layer has RoPE and compiles), not depth alone (the 12-layer
  vision tower compiles), and not the cross-attention layers (the expert fails
  with only a self-attention layer). Left open rather than explained, since the
  one graph where multi-core pays does compile.

## [0.5.2] — 2026-09-02

**Documentation only** — no code changed since 0.5.1. Recorded as a release
because the numbers it carries are what the READMEs now claim, and a tag makes
the claim attributable to a state of the tree.

### Changed
- **SmolVLA is now validated on all four LIBERO suites, on both boards, against
  the reference through the same harness.** Twelve 100-episode evaluations:

  | | S100P | S600 | reference (RTX 4090) |
  |---|---:|---:|---:|
  | libero_spatial | 68 | 71 | 73 |
  | libero_object | 76 | 75 | 72 |
  | libero_goal | 79 | 81 | 79 |
  | libero_10 | 51 | 54 | 48 |
  | **total / 400** | **274** | **281** | **272** |

  The boards are +2 and +9 over 400 episodes and the **sign flips between
  suites** — behind on `libero_spatial`, ahead on the other three. A systematic
  porting loss would move all four the same way. The per-task profile is shared:
  `libero_goal` task 6 is 5 on all three, `libero_10` task 0 is 1 on all three.

  `libero_10` is why the reference was run on every suite rather than one. The
  board scores 51 there where the other suites give 68–81, and read alone that is
  a collapse on long-horizon tasks. The reference scores **48**.

## [0.5.1] — 2026-09-01

### Changed
- **SmolVLA packages now ship four denoising steps, not ten.** The expert graph
  runs once per step, so this is the one latency knob that costs no rebuild:
  **741 → 562 ms** on S100P and **285 → 220 ms** on S600, per 50-action chunk.

  Scored rather than assumed, and on more than one suite because a single 100-
  episode comparison cannot carry this decision — its interval is about ±9 points:

  | suite / board | 10 steps | 4 steps |
  |---|---:|---:|
  | libero_spatial · S100P | 70 | 68 |
  | libero_spatial · S600 | 71 | **71** |
  | libero_object · S100P | 76 | **76** |
  | **total, 300 episodes** | **217** | **215** |

  Two of the three pairs are identical and the total differs by two episodes.
  `bllm-make-model-dir smolvla --steps 10` restores the reference schedule.

### Added
- **`bllm-make-model-dir` refuses a `cond_table` whose row count disagrees with
  `--steps`.** The table encodes the *schedule*, not per-step constants: row `s`
  holds the time term for `t = 1 + s·(-1/steps)`, so ten steps visit
  1.0, 0.9, 0.8 … where four visit 1.0, 0.75, 0.5, 0.25. Truncating a longer
  table therefore gives a *different* schedule rather than a shorter one, and the
  mismatch is silent at packaging time. (The runtime already rejected it at load;
  this catches it a step earlier, where the fix is obvious.)

## [0.5.0] — 2026-09-01

### Added
- **SmolVLA as a first-class arch (`arch: "smolvla"`), on both S100P and S600.**
  LeRobot's vision-language-action policy as three graphs — the SmolVLM vision
  tower, the first 16 SmolLM2 layers as a prefix pass, and the interleaved action
  expert — packaged so nothing at run time needs lerobot or the checkpoint.
  `bllm.load_policy(dir).act(scene, wrist, prompt, state=...)` returns a 50 × 7
  action chunk in **741 ms** on S100P and **285 ms** on S600.

  The expert is the structurally new piece: even layers self-attend over
  `[prefix KV; their own KV]` with a causal action block at absolute RoPE
  positions, odd layers cross-attend the prefix at 0-based positions against K/V
  the prefix graph already projected through the expert's own k/v. Writing either
  the reasonable way costs cosine 0.32 and 0.58 respectively. The timestep never
  reaches the BPU — `action_time_mlp_in` is linear in its concatenation, so the
  per-step term is a constant table.

  Unlike `pi05_libero`, SmolVLA **reads proprioception**: the state is projected
  into a prefix token, so omitting it is a different observation (2.0 in action
  space, a full gripper unit).

  On `libero_spatial`, scored through the same harness with only the side
  computing the chunk changed: **70/100** (S100P), **71/100** (S600), against
  **73/100** for the same checkpoint on an RTX 4090. Indistinguishable at n = 100,
  and the per-task profile matches — the tasks the boards fail are the tasks the
  reference fails.

- `bllm_smolvla_policy`, `bllm_smolvla_probe` and `bllm_smolvla_server`, and the
  `smolvla` mode of `bllm-make-model-dir`.
- **`BLLM_BPU_CORES`** pins which BPU cores a multi-core graph runs on.

### Fixed
- **`bllm.load()` routed a policy package into the chat-VLM branch.** That branch
  tests for a vision tower and a policy package has one, so the user got an error
  from deep inside a chat session rather than "this is a policy, use
  `load_policy`". Policies are now routed first.
- **`load_policy()` rejected everything that was not `pi05`** — the entry point
  every model card advertises — so a new policy arch could not be loaded through
  the documented API at all.
- **Multi-core `.hbm` could not be submitted.** A graph compiled for several BPU
  cores is *rejected* under `HB_UCP_CORE_ANY` ("the backend must be specified to
  specific cores") rather than falling back, so every caller would have had to
  know its core count. `Graph::init` now reads it from the model
  (`hbDNNGetCompileBpuCoreNum`) and binds accordingly; a single-core and a
  multi-core artifact behave identically from the outside.

## [0.4.2] — 2026-08-20

### Fixed
- **The attention mask was written for one head only, so generation depended on
  what else the board had been running.** The decode mask tensor is
  `[n_heads, cache_len]` and the graph reads every head row; the code wrote the
  first and assumed the graph broadcast it. On the shipped Qwen3.5-0.8B that left
  7 of 8 rows holding whatever `hbUCPMallocCached` returned — and freed BPU memory
  comes back dirty, at the same physical address. Clean memory therefore read as
  an all-zero mask (no causal masking at all on those heads); memory dirtied by an
  unrelated workload read as garbage and the model degenerated into repetition.
  The same binary and the same greedy prompt could answer correctly or ramble for
  400 bytes depending on history, which is what made it look like flakiness rather
  than a bug. Affects every `arch: "hybrid"` model — the whole Qwen3.5 family.
  On the board suite this moves 4 failed / 151 passed to 1 failed / 157 passed,
  and output is now bit-identical across a 2 GB memory poison in three patterns.
  The chunked-prefill mask had the same defect and is fixed identically, though it
  cannot be verified here: no available model carries the optional `_prefill`
  graph, so that path never executes.

### Changed
- **BPU allocations are zeroed.** This does not make a partial write correct, but
  it makes one deterministic — the difference between a bug that can be bisected
  and one that reproduces only until you look at it. It costs a single pass over
  buffers allocated once at load; the large caches were already being zeroed by
  their owners. Decode throughput is unchanged (17.3 tok/s measured before and
  after).
- Mask construction moved to `bllm/attn_mask.h` as two named functions, so it has
  a test seam at all — previously the logic was unreachable from a test without
  exposing engine internals. `tests/test_attn_mask.cc` covers it and needs no
  board.

## [0.4.1] — 2026-08-19

### Fixed
- **A rank-3 vision tower read hundreds of megabytes past its output buffer.**
  `VisionTower` derived `n_token`/`hidden` from the last two dimensions — so a
  `[1, n_token, hidden]` graph was explicitly supported — but took its row pitch
  from the stride of dimension 0, which for that rank is the size of the whole
  tensor. The dense fast path therefore missed and each row was read one whole
  tensor apart. Now uses the rank-aware `outRowPitch`, as every other reader in
  the runtime already did.
- **Output tensor strides are resolved at load, like input strides.** The runtime
  reports `-1` for "dense, compute it yourself"; only the inputs were being
  expanded, so any reader trusting an output stride got a negative pitch and read
  *before* the buffer.
- **A failed model load leaked the entire `.hbm` mapping.** The packed handle was
  released in an explicit destructor, which never runs when the constructor throws
  — and constructors here keep validating after loading (graph shapes, tensor
  types, a KV window that can `bad_alloc`). Every load that failed leaked
  gigabytes, in the Python binding and `bllm-serve` alike. `Pi05Stack` never
  released its handles at all. All owners now hold an RAII `PackedHbm`, which also
  orders the release after the buffers it backs.
- **`bllm_vision_probe` silently ignored an unknown `--patch-order`** and used the
  merged layout. Both layouts yield a correctly shaped tensor differing only in
  its numbers, so a typo presented as a quantization fault in the one tool meant
  to tell those two apart. Unknown values are now rejected.
- Three headers used `std::memset`/`std::memcpy` while relying on `<cstring>`
  arriving transitively.

### Changed
- **The hbDNN/hbUCP graph layer moved to `bllm/native_graph.h` +
  `src/native_graph.cc`.** It is a thin, stable wrapper over the vendor runtime
  with nothing worth inlining, and was being recompiled into every translation
  unit. The model classes above it stay header-only, so the CLI, the Python module
  and `bllm-serve` keep sharing one implementation with no ABI to maintain. Build
  time is unchanged; the gain is one definition per behaviour and a narrower
  include graph — the vision and audio towers, π0.5 and the hybrid engine no
  longer pull in the whole autoregressive engine and sampler just to get a
  `Graph`. `native_engine.h` drops from 963 to 617 lines.

### Added
- **Being-H0.5 replayed as four ordinary shared-KV passes.** The checkpoint looks
  like two entangled transformers, but at inference its understanding and
  generation streams occupy disjoint, contiguous position ranges under a plain
  causal mask, so a chunk decomposes into four single-stream calls into two
  compiled graphs over one KV window per layer — verified exact in fp32 against
  the packed reference. `bllm::BeingHStack` drives the window, mask and cache
  upload memoization; `bllm::BeingHHost` is the flow-matching action head, kept in
  fp32 on the CPU because it is a continuous velocity regression with no softmax
  to hide error. On S100P a 15-action chunk takes 798 ms with two cameras
  (MPG off), final chunk cosine 0.994892 against the reference.

## [0.4.0] — 2026-08-14

### Added
- **π0.5 (openpi) as a first-class model package.** Two camera frames and an
  English instruction in, a chunk of end-effector deltas out, at ~1 s per chunk
  with all three graphs (4.6 GB) resident on the board:

      policy = bllm.load_policy("pi05-libero-224-s100p")
      actions = policy.act(scene_rgb, wrist_rgb, "pick up the black bowl ...")

  On `libero_spatial` the package scores **99/100** through openpi's own
  evaluation harness, matching the x86 reference's 99/100; `libero_goal` 97/100
  and `libero_object` 95/100. The package carries its own tokenizer, embedding
  table, action quantiles and flow-matching conditioning, so nothing at run time
  needs openpi or its 14 GB checkpoint. New: `arch: "pi05"` manifests built by
  `bllm-make-model-dir pi05`, `bllm.load_policy()`, the `bllm_pi05_policy` CLI,
  `bllm::Pi05Policy` in C++, and `docs/PI05.md`. Weights are published at
  [ruisv/bllm-pi05-libero-224-s100p](https://huggingface.co/ruisv/bllm-pi05-libero-224-s100p).

### Fixed
- **A streaming reply could abort mid-sentence** with `'utf-8' codec can't
  decode byte 0x8a in position 0: invalid start byte`. Byte-level BPE spreads a
  multi-byte character over several tokens, and decoding a partial prefix yields
  U+FFFD — three bytes where the finished character is often four. The
  placeholder is itself well-formed UTF-8, so it was emitted, leaving the stream
  offset inside a four-byte character; the next delta then began on a
  continuation byte and failed to decode on its own. Any reply mixing emoji with
  text could hit it, which made it look intermittent. Emit offsets are now
  trimmed back off both incomplete sequences and a trailing U+FFFD, so every
  delta is independently decodable — at the cost of one token of latency on the
  character being assembled, and self-correcting (a genuine U+FFFD still arrives
  on the end-of-stream flush). Affects both `NativeSession` and
  `NativeVlmSession`.

## [0.3.0] — 2026-07-29

### Added
- **VLM thinking toggle.** `NativeVlmSession.set_thinking(False)` / `.thinking`,
  mirroring the text-only `NativeSession` — the VLM session had no way to force
  a direct answer, so a reasoning-heavy reply could exhaust a caller's token
  budget before ever reaching the answer.
- **`bllm.load(path, vision=False)`.** Forces a VLM/omni package through
  `NativeSession` instead of `NativeVlmSession`, so the vision/audio tower's
  weights never touch BPU/ION at all — for a caller that only wants text and
  wants that memory budget back. `chat(images=[...])` already skipped the
  tower's *compute* per call when no images were passed; this is for skipping
  the *load*, not just a given call.
- **C++ API reference, in both languages.** `docs/CPP_API.zh.md` and
  `docs/CPP_API.en.md` document the surface that previously existed only as
  headers: `NativeLlm` (generation, sampling, grammars, stop strings, thinking,
  state and reusable prefixes, the serving primitives), `NativeVlm` (media types,
  live streaming, the KV budget, the Omni-only video path), `NativeEmbedder`
  (which had no documentation at all in either language), `ModelConfig`,
  `Tokenizer`, the sampling parameters, and the engine layer beneath the
  sessions. Includes a C++ ⇄ Python mapping table; the Python references and both
  READMEs now link to it.
- **Image+text now served over HTTP.** `/v1/chat/completions` accepts OpenAI's
  `image_url` content part (inline base64 or an `http(s)://` link) when
  `BLLM_MODEL` points at a VLM package; `/metrics` exposes `is_vlm` so a client
  can tell. A multi-turn conversation about the same image does not re-run the
  vision tower: the engine tracks which `(user, assistant)` turn pairs are
  already live in the session and replays only new turns via the new
  `NativeVlm::append_turn` / `NativeVlmSession.append_turn` (prefill only, no
  decode — the caller already has the reply, so regenerating it would waste BPU
  time and, sampling being stochastic, might not even reproduce the same text).
  History that was edited, or two unrelated conversations interleaving on this
  single-session engine, falls back to a full reset+replay rather than risk
  splicing the wrong context. Also adds `NativeVlm::encode` /
  `NativeVlmSession.encode` for usage-accounting token counts.

### Changed
- **Causal mask deduplication in the hybrid decode/prefill graphs.** The mask
  is head-independent (the causal window doesn't vary by attention head), so
  the fixed mask buffer now carries one row and the graph broadcasts it
  internally, instead of the host writing `nHead_` identical copies every
  step/chunk.

### Fixed
- **S600 (`nash-p`) image chat() crashed on the first request.** `NativeVlm`
  never bound the text decoder to explicit BPU cores the way `NativeLlm`
  (text-only) already did, so every multi-core `.hbm` rejected the default
  `HB_UCP_CORE_ANY` with `hbUCPSubmitTask`: "the backend must be specified to
  specific cores". Fixed — the vision/audio towers are left on the default
  schedule (they are not multi-core-compiled and forcing them onto the
  decoder's mask does not help). **Known remaining issue, not yet understood**:
  with the crash fixed, S600 image `chat()` is intermittently wrong — roughly
  40-50% of calls return empty output instead of a real reply, temp=0, fresh
  process each time. The isolated vision tower alone and text-only chat are
  both 100% deterministic; only the combined pipeline is flaky. Do not treat
  S600 VLM `chat()` as reliable yet — see the constructor comment in
  `include/bllm/native_vlm.h`.

## [0.2.0] — 2026-07-24

The **Qwen3.5 image+text (VLM)** release. A self-built vision tower plus a
chunked-prefill graph bring on-board image understanding to the hybrid Qwen3.5
line, decode gets **1.4–1.7× faster on the same int8 weights**, and structured
output / sampling gain grammar constraints, `logit_bias`, `logprobs` and a batch
of correctness fixes.

### Added

- **Qwen3.5 image+text (VLM) — the headline of this release.** Qwen3.5 is natively
  an image-text-to-text model; BLLM now compiles its vision tower (patch-16 /
  LayerNorm, self-built — not the Omni patch-14 tower) and splices the vision rows
  into the hybrid decoder's embedding stream with interleaved 3-D mrope.
  `bllm.load(<vlm_dir>)` routes to `NativeVlmSession`; `chat(text, images=[...])`
  takes file paths or raw `HxWx3` uint8 arrays. Strictly 100% BPU vision tower.
  On S100P / 0.8B, image TTFT **1.23 s (320px, 100 tok) / 2.30 s (448px, 196 tok)**
  with the prefill graph; the tower output matches HF fp32 at cosine 0.999 / 0.997.
  The four vision settings a hybrid VLM cannot default (patch, mean/std, mrope
  section, interleaved) are forced by `bllm-make-model-dir` — a wrong one yields
  shape-correct garbage only after an image is fed. Video is refused on this family
  (Qwen3.5 separates frames with timestamp tokens, not Omni's TMRoPE).
- **Chunked prefill graph — prompt/image ingestion amortized ~76×.** The hybrid
  engine previously fed a prompt one token at a time (weight-bandwidth-bound,
  ~69 ms/token — a 2048-token document took ~5 minutes). It now drives an optional
  seq_len=N prefill graph carried in its own `.hbm` (`--hbm-prefill`), turning
  ingestion into one weight stream per N-token chunk. The GDN part uses the parallel
  chunked delta-rule (WY/UT transform) verified bit-exact against the sequential
  recurrence. A model without the prefill graph gracefully keeps the old per-token
  path. Prefill↔decode parity is a shipped gate (`scripts/check_prefill_parity.py`),
  asserted non-vacuous (prompt > chunk).
- **GBNF grammar-constrained decoding — structured output that is guaranteed, not
  requested.** `set_grammar("root ::= ...")` on the Python session, and over HTTP
  `response_format: {"type": "json_object"}` / `{"type": "json_schema", ...}` or a raw
  `grammar` field (llama.cpp's). At every step only the tokens that keep the grammar
  satisfiable can be sampled, so a reply that claims to be JSON parses — `json.loads()`
  cannot fail. `bllm.json_grammar(schema)` converts a JSON Schema (`type`, `enum`, `const`,
  `properties`/`required`, `items`, `anyOf`/`oneOf`, `$ref` into `$defs`); optional
  properties must appear in schema order and `additionalProperties` is treated as false.
  Cost on S100P / Qwen3.5-0.8B: ~315 ms once per session to build the token→bytes table,
  then 14.3 → 13.4 tok/s (~6%). A grammar that does not parse is a 400, and an old runtime
  without grammar support is refused rather than answered unconstrained — silently
  downgrading a guarantee to "the prompt says please" is the failure mode this feature
  exists to remove.

- **`logit_bias`** — force or ban specific tokens, on OpenAI's `[-100, 100]` scale.
  `set_sampling(logit_bias={id: bias})` in Python, `logit_bias: {"<id>": bias}` over HTTP
  (out-of-range values are a 400, not a silent clamp). The subtlety is in the sampler: it
  bounds its candidate set to the top 512 logits, and that cut is safe only because the
  penalties can *lower* a token but never raise one. A bias breaks exactly that assumption,
  so biased ids are unioned into the candidate set after the cut — otherwise a `+100` on a
  token buried in the tail would be silently thrown away before it could win.
- **`logprobs` / `top_logprobs`** — per-token log probabilities, in OpenAI's
  `choices[].logprobs.content[]` shape, plus `NativeSession.last_logprobs()` on the Python
  API. The values are an exact full-vocab log-softmax of the **raw** logits (double
  accumulation, no candidate truncation): they describe what the model believes, so
  temperature, the penalties and `logit_bias` do not move them and they stay comparable
  across requests — which does mean the generated token need not be `top_logprobs[0]`.
  Opt-in, because it costs two extra full-vocab passes per token (measured on S100P /
  Qwen3.5-0.8B: 14.3 → 13.6 tok/s with 5 alternatives, 3-5%). When streaming, the array
  arrives whole on the final chunk: a delta is a decoded text slice, not a token, so no
  honest per-chunk alignment exists — a client that concatenates each chunk's
  `logprobs.content` still ends up with exactly the right array. The report is also trimmed
  to the returned text, so a stop string that cuts the reply does not leave logprobs
  describing tokens the client never received.

### Changed

- **Decode 1.4–1.7× faster on the same weights — attention by grouped matmul, not
  `expand_win`.** The old form expanded the KV window from 2 to 8 heads and
  materialised four `[cache_len, n_heads, head_dim]` tensors per layer per token
  (403 MB/token at ctx2k, more than the model's own weights at ctx4k). It now groups
  the queries instead — `q[NKV, REP, HDa]` against `Kᵀ`, one batched matmul, K/V read
  exactly once (201 MB → 25 MB per 1024 slots). Pure memory-traffic reduction, the
  int8 weights are unchanged; re-download the latest `.hbm` to get it. Measured on
  S100P (decode graph latency, tok/s ceiling), same weights:

  | model | cache_len | before (expand_win) | after (matmul) | speedup |
  |---|---|---|---|---|
  | Qwen3.5-0.8B | ctx2k | 15.7 tok/s | **22.5 tok/s** | 1.43× |
  | Qwen3.5-0.8B | ctx4k | 11.3 tok/s | **19.5 tok/s** | 1.73× |
  | Qwen3.5-2B | ctx4k | 9.1 tok/s | **13.7 tok/s** | 1.51× |

  The speedup grows with `cache_len` because the old form's overhead scaled with the
  KV window while the matmul form does not — the longer the context, the bigger the win.
- **Sampler top-k by sequential scan + a k-sized min-heap, not `nth_element`.** The
  candidate-set build over a 248k-token vocabulary was a random-access trap (every
  comparison a cache miss): 4.25 ms/token, 9% of a sampled step. A single ordered pass
  with a heap touches each logit once → 1.00 ms, sampled decode +7%. Greedy is unchanged.
- **Prefill emits only the last row of logits.** For an N-row prefill the previous graph
  materialised `[N, 248320]` f32 (127 MB of ION at N=128) and ran the 254 MB lm_head N
  times, though only the last row seeds the first sampled token.

### Fixed

- **A hybrid `.hbm` fed to the dense engine now says what to use** instead of a cryptic
  `Model not exists: prefill`. `NativeEngine` / `bllm_selfengine` drives the dense
  prefill/decode format; a hybrid Qwen3.5 (Gated-DeltaNet/SSM) `.hbm` (graph named
  `qwen35`, needs a host embed table) is now detected up front and the error names the
  hybrid path (`bllm_qwen35 --hbm .. --embed ..`, or `bllm.load(<dir>)`), exiting cleanly
  rather than aborting.
- **A quantized vision-tower output was being read as float** — the tower can emit
  scaled int16, which as float is shape-correct noise; the VLM path now de-quantizes by
  the graph's declared dtype.
- **Image parts were silently dropped by the server.** An OpenAI `image_url` content part
  on a text-only model was ignored and the model answered from the text alone; it is now
  an explicit error rather than a confident hallucination.
- **A left-recursive grammar crashed the whole server.** `{"grammar": "root ::= root\n"}` —
  or any rule that can reach itself without consuming input, including indirectly, through
  an alternate, or past a nullable prefix — expanded forever inside the matcher and took the
  process down with SIGSEGV, model and all. `grammar` is a request field, so any client
  could send it; the same shape was reachable through `response_format` with a
  self-referential `$ref`. Grammars are now checked for left recursion at construction
  (nullability fixed point + a cycle search over the "can begin with" graph) and rejected
  with a 400, with a depth cap in the matcher as a backstop. Right recursion — what `*`,
  `+` and `?` expand into — is unaffected.
- **`logprobs` reported the wrong `bytes` for split characters.** The payload derived them
  from `decode([id]).encode()`, but a token holding only part of a multi-byte character
  decodes to U+FFFD: token 94 of the Qwen vocabulary contributes the single byte `0xA1`
  while the response claimed `[239, 191, 189]`. A client reassembling text from per-token
  reports corrupted any CJK the tokenizer had split — which is precisely what OpenAI's
  `bytes` field exists to prevent. It now comes from the token's real bytes
  (`NativeSession.token_bytes()`), and `logprobs` is present as an empty array rather than
  absent when a request asked for it but generated nothing.
- **`bllm.Grammar` was copyable but must not be.** Its positions are pointers into its own
  rule storage, so a copy kept pointing at the source and dangled when the source died. The
  copy constructor is now deleted (moving, which is how the session takes ownership, is
  unaffected).

- **`temperature` had no effect.** `seed` defaulted to a fixed `1234`, and the sampler is
  constructed fresh for every generation — so every request replayed the identical random
  stream. Three identical `temperature=0.8` requests came back byte-identical; the knob was
  decorative. The default is now `SEED_RANDOM` (`bllm.SEED_RANDOM`, the same sentinel and
  value as llama.cpp's `LLAMA_DEFAULT_SEED`), which draws a fresh seed per generation. An
  explicit `seed` still reproduces exactly, which is what OpenAI's `seed` promises — so the
  reproducible path is unchanged, only the *unspecified* path stopped being pinned.
- **`presence_penalty` and `frequency_penalty` were ignored over HTTP.** The server read
  only the non-standard `repetition_penalty`, so OpenAI's own penalty fields were dropped
  on the floor while the engine's `penalty_present`/`penalty_freq` sat unused. Both are now
  passed through unscaled (OpenAI and the engine agree on `[-2, 2]`, 0 = off). `min_p` is
  exposed too.
- **An explicit `0` was indistinguishable from an omitted field.** `body.get(k, d) or d`
  folded falsy values back into the default, so `temperature: 0` — which clients send
  deliberately to force greedy decoding — read as "unset", and `top_p: 0` silently became
  `1.0`. Only `null`/absent counts as unset now.
- **Reported TTFT excluded the prefill.** The clock started after the prompt was fed, but
  prefill has already produced the logits the first token is drawn from, so the measurement
  was ~0.3 ms for every request whether it hit the prefix cache or not — the one metric
  that should show the cache working was blind to it. It now starts when the request begins
  being served: a 428-token turn reusing 256 cached tokens reports 138 ms against 274 ms
  for the same prompt uncached, matching the documented 2x.

## [0.1.6] — 2026-07-20

### Added

- **`BLLM_CACHE_MAX_MB` defaults to `auto`.** A fixed default cannot suit both engines —
  snapshot size varies by an order of magnitude between them and with context length — and
  the right value also depends on how much RAM the board has left after loading the model,
  which only the running process can see. The server now sizes the budget from
  `MemAvailable` (a 40% share, floored at 256 MB and capped at 4 GB) and logs the number it
  picked. An explicit value still wins; `0` still disables the cache. Over-committing here
  does not raise an exception on an 8 GB board — it takes the board down — hence the
  deliberately conservative share.

### Changed

- **Hybrid snapshots are ~5x smaller.** The hybrid cache set is a mix: the GDN layers hold a
  fixed-size recurrent state that summarises all history, while the attention layers hold a
  K/V window whose leading dimension *is* the window. Saving the whole window made every
  snapshot a flat size regardless of how short the conversation was — 72 MB for
  Qwen3.5-0.8B (ctx2048), 122 MB for Qwen3.5-2B (ctx4096) — which bounded a serving prefix
  cache by the context window rather than by the conversation. Only the occupied K/V is
  saved now (it is right-aligned in the window, as the attention mask shows), so a blob
  grows with the conversation: **22 MB at 17 tokens, +24.6 KB/token**. A 136-token snapshot
  drops from 122 MB to 25 MB — 80% smaller — so a 2 GB prefix cache holds ~66 conversations
  instead of 16. The GDN state is fixed-size by nature and is still saved whole; dense
  models are unaffected.

  The state format changed, so the magic is bumped `BLKH` → `BLKI` and older hybrid
  `save_state()` files are rejected with a clear error rather than misread. In-memory
  snapshots do not cross versions, so a running server is unaffected.

## [0.1.5] — 2026-07-20

### Added

- **Session-aware serving layer.** `docker/server.py` is now a thin OpenAI-protocol facade
  over `docker/serving/`: an engine that owns the model on one worker thread, and a prefix
  cache of engine snapshots keyed by the token ids they cover. The OpenAI protocol is
  stateless — a client re-sends the whole history every turn — so the server used to
  re-prefill all of it; now a turn prefills only what is new. Matching is exact token-prefix
  comparison, so a wrong reuse is not possible: an edited history or different tokenization
  simply matches a shorter entry or misses and falls back to a full prefill.
  Measured on an S100P — hybrid (Qwen3.5-0.8B) 31.6 s → 1.3 s (~25x), dense
  (Qwen2.5-1.5B) TTFT 274 → 141 ms on turn 10. New knobs: `BLLM_CACHE_MAX_MB`,
  `BLLM_CACHE_TTL_S`, `BLLM_CACHE_MAX_ENTRIES`, `BLLM_MAX_QUEUE`; new `GET /metrics`.
- **Serving primitives on the session** — `snapshot()` / `restore()` (in-memory, no temp
  file), `feed_ids()` / `decode_stream()` (generate() split so a caller can snapshot exactly
  at the prefill/decode boundary), `request_cancel()` / `canceled`, plus `context_left`,
  `prefill_chunk` and `cache_align()`. `set_prefix()`/`ask()` serve ONE fixed prefix; these
  let a server hold many states and pick one per request.
- **`cache_align()` — snapshots must be chunk-aligned.** The dense engine batch-prefills runs
  of `prefill_chunk` tokens and decode-steps the remainder, and the two graphs are not
  numerically identical under int8, so a snapshot taken off a chunk boundary changes the
  reply. Measured: aligned splits reproduced the un-cached answer 5/5, unaligned 1/18 — one
  turning *"Venus is the hottest"* into *"Earth is the hottest"*. The rule lives in the
  library so callers cannot get it wrong.
- **Real token accounting.** `usage` now comes from the model's tokenizer instead of a
  4-characters-per-token estimate, and reports OpenAI's `prompt_tokens_details.cached_tokens`.

### Fixed

- **A mid-stream disconnect could corrupt the next request's answer.** The server held an
  `asyncio.Lock` around the SSE response while generation ran on a per-request thread; a
  client vanishing mid-stream closed the async generator and released the lock, leaving the
  generation thread still driving the engine, so the next request ran concurrently against
  it. Demonstrated against the old server: after a disconnect, *"reply with exactly the word:
  pineapple"* returned `"pineapple1. pineapple1.1. pineapple1. ..."`. The session is now
  owned by a single worker thread and reached only through a queue, so no HTTP-side event
  can release it early.
- **Requests queued silently and without bound** — clients just saw a timeout. Admission
  control now returns 429 past `BLLM_MAX_QUEUE` (default 8).
- **`kPrefillMinTokens` was 16, roughly 5x too high.** A prefill pass costs a padded chunk
  regardless of how few tokens it carries, so the crossover is (prefill pass)/(decode step)
  — measured 2.93 on Qwen2.5-1.5B and 3.31 on Phi-4-mini, stable because both are a single
  BPU graph invocation. It is now 4. A 15-token turn (a short follow-up like *"go on"* —
  exactly the common case the old value punished) drops from **676 ms to 135 ms**. Note this
  changes segmentation, and therefore replies, for runs of 4..15 tokens.

### Note

Two serving-layer bugs were found after the 0.1.5 tag and fixed on `main` (they affect the
container image only — the conda packages do not carry the serving layer, so 0.1.5 as
published is unaffected): the hybrid engine never cached at all (it does not chunk, so
`cache_align(n) == n`, which an over-eager guard read as "nothing to do"), and the snapshot
was taken past the per-request assistant opener, which can never be a prefix of the next
turn's prompt. Only the conversation history is cacheable now. Fixed hybrid A/B on an S100P
(Qwen3.5-2B, 6 turns): TTFT goes from growing 6.3 s → 31.0 s to flat at ~5.9 s.

The Docker image installs `bllm` from the conda channel, so the server can be newer than the
runtime beneath it. When the installed build predates the snapshot primitives the server
degrades to full re-prefill and says so at startup, rather than failing — the concurrency fix
applies either way, and the cache switches itself on under a new enough runtime.
`GET /metrics` reports `supports_prefix_cache`.

## [0.1.4] — 2026-07-16

### Added

- **`bllm-make-model-dir` ships with the package** — the model-dir tool moved into
  `bllm.make_model_dir` and installs to `$PREFIX/bin`, so `conda install bllm` is enough to
  assemble a model directory. It was previously only `scripts/make_model_dir.py` in a source
  tree, which left an installed-from-conda user with no way to turn an official release into
  something `bllm.load()` accepts. `scripts/make_model_dir.py` still works (thin wrapper), and
  `python -m bllm.make_model_dir` is equivalent.
- **[`docs/MODELS.zh.md`](docs/MODELS.zh.md) / [`docs/MODELS.en.md`](docs/MODELS.en.md)** —
  deploying an official release end-to-end: ION sizing, what the package actually contains,
  assembling dense and Omni model directories, the Omni video budget, and the failure modes
  worth knowing. Verified command-by-command on an S100P.

### Fixed

- **The ION carveout prerequisite was missing from the public docs entirely.** On-board LLMs
  need an enlarged carveout (`hb_switch_ion.sh balanced` + reboot) or the runtime segfaults on
  alloc — a first-run failure with no hint that it is a setup step, not a bug. Now in the
  README's install section, where it is a prerequisite rather than a footnote.
- **Documented the official Omni path end-to-end.** Getting from a downloaded Qwen2.5-Omni
  release to a loadable model directory was undocumented: the README's multimodal section began
  at an already-assembled directory, and the only `omni` example lived in a script docstring.
  The README (zh/en) and the new deployment docs now carry the verified command, and "making a
  model directory" is a top-level section rather than a subsection of "build from source" — a
  conda user never reached it, and it is not a build-from-source concern.
- **`embed_tokens.bin` is called out as required for Omni.** It is a separate 1.2 GB download
  in the official list, sits in `model/`, and its name does not mention Omni — so the three
  `*_Omni_3B_*.hbm` files look like a complete set. Missing it now produces an error that says
  where the file comes from, rather than just naming the flag.
- **The Omni video budget is stated instead of implied.** The README said a model directory
  "just points `visual` at the tower you want", but the official release ships only the 448px
  tower: 256 tokens per frame-pair against a 2048-slot window is ~8 s of video at 2 fps. Other
  resolutions require an offline re-export, which is outside this repo.
- **Dropped the obsolete "downgrade `tokenizer.json` to 0.19.1" advice** — that was a libxlm
  limitation. The native runtime reads `tokenizers` 0.20+ pair-format merges (with
  `ignore_merges`) as-is; verified on-board.
- **`__version__` was stuck at 0.1.2** — so the published 0.1.3 package reported the wrong
  version from `bllm.__version__`. It now tracks `CMakeLists.txt`.

## [0.1.3] — 2026-07-15

### Fixed

- **Multi-core `.hbm` binding (nash-p / S600).** An `.hbm` compiled with `core_num > 1` was
  rejected by the runtime when submitted with `HB_UCP_CORE_ANY` (*"When infer multi-core model
  task, the backend must be specified to specific cores"*). `model.json` already carried
  `bpu_cores`, but `ModelConfig` never parsed it, so the engine always submitted `CORE_ANY`.
  It is now parsed, and at load the sched core mask is bound to cores `0..(N-1)`;
  `set_bpu_priority` preserves the mask. Validated on S600: Qwen3.5-4B nash-p 4-core,
  22.6 tok/s.

## [0.1.2] — 2026-07-14

### Added

- **Reusable-prefix path** — `NativeSession.set_prefix()` / `ask()`: prefill a shared prefix
  (a document, a fixed system + tools context, few-shot exemplars) **once**, then answer many
  queries against it without re-prefilling — each `ask()` restores the prefix and is independent.
  ~3–4× per query on repeated asks over a shared context. Backed by in-memory `snapshot()` /
  `restore()` on the engines (the file-based `save_state`/`load_state` share the same core).
- **Thinking toggle** — `NativeSession.set_thinking(False)` prefills an empty `<think></think>`
  (the official template's `enable_thinking=False`) so Qwen3.5 reasoning models answer directly
  — faster, fewer tokens. Default reasons and shows the block. (The in-message `/no_think` soft
  switch is unreliable on the current checkpoints; this prefill is.)
- **`encode()` / `decode()`** on the session (the model's C++ tokenizer).
- **Qwen3.5-2B / 4B** (hybrid Gated-DeltaNet/SSM) validated on-board, 100% on-BPU int8
  (~14.5 / 6.9 tok/s), joining the 0.8B.
- **S600 multi-core BPU** — an `.hbm` compiled for N BPU cores (nash-p, N ∈ {1, 2, 4}) is
  recorded via `make_model_dir.py --bpu-cores N` (`model.json` `bpu_cores`). A large model
  saturates 4 cores (Qwen3.5-4B, 27 tok/s on S600); small models stay single-core.

## [0.1.1] — 2026-07-13

### Added

- **Phi chat template** — a third chat format (`phi`, alongside `chatml` and raw `none`)
  for models that mark roles with `<|user|>` / `<|assistant|>` / `<|system|>` / `<|end|>`
  tokens instead of ChatML. `make_model_dir.py` auto-detects the markers and emits it, so
  **Phi-4-mini** now ships as a first-class multi-turn chat package (previously it only ran
  as raw completion). Existing ChatML models are unaffected.

## [0.1.0] — 2026-07-12

First public release — an on-board LLM / VLM runtime for D-Robotics RDK S100 / S100P / S600,
driving compiled `.hbm` graphs natively on the BPU (hbDNN / hbUCP), no extra LLM SDK.

### Added

- **Native text runtime** — dense models (Qwen2.5-1.5B/7B, DeepSeek-R1-Distill, InternLM2,
  GLM-Edge, Phi-4-mini) and the **Qwen3.5-0.8B hybrid Gated-DeltaNet/SSM** (100% on-BPU,
  ~21 tok/s), with a built-in C++ tokenizer, ChatML templating, streaming and multi-turn.
- **Multimodal** — `NativeVlm` / `NativeVlmSession` for Qwen2.5-Omni: text + image + audio +
  video, from file paths or raw arrays, with live streaming capture.
- **`bllm.load()`** — one entry point that loads a `model.json` package **or** a bare `.hbm`
  + tokenizer dir (manifest synthesized on the fly).
- **Sampling** — greedy / temperature / top-k / top-p / min-p / typical-p, plus repeat,
  frequency and presence penalties; reproducible with a seed.
- **Production features** — perplexity, async submit, prompt-cache save/restore (bit-identical
  resume), stop strings (stops early), and BPU priority / time-slice control to share the BPU
  with a vision pipeline.
- **Packaging** — conda packages (`bllm`, `libbllm`, `tokenizers-cpp`) for linux-aarch64;
  `find_package(bllm)` for C++ consumers.

[Unreleased]: https://github.com/ruisv/bllm/compare/v0.13.0...HEAD
[0.13.0]: https://github.com/ruisv/bllm/compare/v0.12.1...v0.13.0
[0.12.1]: https://github.com/ruisv/bllm/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/ruisv/bllm/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/ruisv/bllm/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/ruisv/bllm/compare/v0.10.3...v0.11.0
[0.10.3]: https://github.com/ruisv/bllm/compare/v0.10.2...v0.10.3
[0.10.2]: https://github.com/ruisv/bllm/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/ruisv/bllm/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/ruisv/bllm/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/ruisv/bllm/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/ruisv/bllm/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/ruisv/bllm/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/ruisv/bllm/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/ruisv/bllm/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/ruisv/bllm/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/ruisv/bllm/compare/v0.4.2...v0.5.0
[0.4.2]: https://github.com/ruisv/bllm/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/ruisv/bllm/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/ruisv/bllm/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ruisv/bllm/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ruisv/bllm/compare/v0.1.6...v0.2.0
[0.1.6]: https://github.com/ruisv/bllm/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/ruisv/bllm/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/ruisv/bllm/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/ruisv/bllm/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/ruisv/bllm/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/ruisv/bllm/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ruisv/bllm/releases/tag/v0.1.0
