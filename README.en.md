<!-- English README; 中文（默认）见 README.md -->

# BLLM — an on-board LLM framework for the RDK BPU

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![C++](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/python-3.9%E2%80%933.14-3776AB.svg)](python/CMakeLists.txt)
[![Platform](https://img.shields.io/badge/platform-RDK%20S100%20%2F%20S100P%20%2F%20S600%20(aarch64)-0A7BBB.svg)](#1-install-one-minute)
[![Version](https://img.shields.io/badge/version-0.13.0-informational.svg)](CHANGELOG.md)

[简体中文](README.md) | **English**

> ### Run an on-device LLM on your board in minutes.
> One session-style C++ / Python API for chat, streaming, multimodal, structured
> output and OpenAI-compatible serving — all on the board's BPU.
> **Runs on the generic official runtime; no extra LLM SDK required.**

```python
import bllm

llm = bllm.load("~/models/qwen3.5-2b")           # one directory = one model
for chunk in llm.stream_chat("Introduce Beijing in one sentence"):
    print(chunk, end="", flush=True)
```

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bllm
```

BLLM is the large-model sibling of [**bcdl**](https://github.com/ruisv/bcdl) (RDK
BPU computer vision) — the two share one BPU and can be scheduled against each other.

<p align="center">
  <img src="docs/demo.gif" width="760" alt="Qwen3.5-2B VLM image+text chat streaming on the RDK S100P BPU, with multi-turn context memory"><br>
  <em>Qwen3.5-2B VLM (image+text, hybrid SSM + self-built vision tower, ctx4k) streaming natively on the RDK S100P BPU, bilingual — the English follow-up counts the remotes correctly without the image being re-attached</em>
</p>

**Jump to:**
[Why BLLM](#why-bllm) ·
[Embodied policies (VLA)](#embodied-policies-π05-on-the-bpu) ·
[Relation to the official runtime](#relation-to-the-official-runtime) ·
[Architecture](#architecture) ·
[Quick start](#quick-start) ·
[What you can build](#what-you-can-build) ·
[Serving](#serving-openai-compatible-api) ·
[Multimodal](#multimodal) ·
[Sharing the BPU](#sharing-the-bpu-with-a-vision-pipeline) ·
[Performance](#performance) ·
[Supported models](#supported-models) ·
[Capabilities](#capabilities) ·
[Build from source](#build-from-source) ·
[Community](#community)

## Why BLLM

The hard part of on-device LLMs is not "run inference once". It is: how to lay out
a model directory, where the stop tokens come from, how to apply the chat template,
how to manage the KV / SSM cache, how not to overflow context across turns, how to
make sampling reproducible, how to guarantee the JSON parses, how to expose an API,
and how to coexist with vision work on the same BPU. BLLM makes all of that the
default.

- **✅ One-line load** — `bllm.load(dir)` detects the model type, finds the chat
  template and resolves stop tokens from the most authoritative source available
  (a guessed eos means a model that **never stops**). A bare `.hbm` works too.
- **✅ One-line install** — prebuilt conda packages (Python 3.9–3.14); no compiler
  on the board.
- **✅ One session API** — chat / streaming / multi-turn / sampling / multimodal
  behind the same interface, with C++ and Python as peers. Swapping model does not
  mean rewriting code.
- **✅ Structured output is a guarantee, not a request** — GBNF grammar constraints
  and JSON Schema → grammar apply *while decoding*, so `json.loads()` cannot fail.
- **✅ Serving out of the box** — OpenAI-compatible HTTP (streaming + non-streaming),
  Docker images, and conversation prefix caching (measured on-board: 31.6 s → 1.3 s,
  ~25×); tool calls (`tool_calls`) and thinking (`reasoning_content`) rendered and parsed
  the way each model's own chat template does.
- **✅ Official packages load as unzipped, and what they don't ship runs too** — the
  official LLM 2.0 S100P packages (Qwen3, Qwen3-VL, Qwen2.5-VL, MiniCPM5, Phi-4-mini)
  load with `bllm.load()`, output **token-identical** to the official runtime; the
  **Qwen3-ASR** speech recognition packages load the same way, with a lower error rate
  (AISHELL-1 CER 3.92% vs 4.63%, [Speech](#speech-talk-to-qwen35)); the official Qwen3.5 is S600-only, while BLLM runs
  the Qwen3.5 hybrid Gated-DeltaNet/SSM
  strictly 100% on the BPU on S100 / S100P, plus GLM-Edge.
- **✅ Coexists with vision** — on a single BPU core, lowering the LLM's priority
  takes a co-resident detector's p99 from 41 ms down to **2.95 ms** — not "run both
  and watch them starve each other".
- **✅ Not just chat: embodied policies run on the BPU too** — π0.5 and SmolVLA,
  two vision-language-action models, load in one line and match their x86
  references on `libero_spatial` (next section).
  **The official 2.0 VLA packages are S600-only.**

## Embodied policies: π0.5 on the BPU

On-device LLMs are not only about chat. BLLM runs a whole **vision-language-action
(VLA)** model — π0.5 — on the BPU. On S100P the official LLM runtime has no such
model (its 2.0 VLA packages are S600-only), and it is what takes a board from "answers
questions" to "moves an arm".

<div align="center">
  <img src="docs/pi05_libero_grid.gif" width="760" alt="π0.5 replaying all ten libero_spatial tasks on an RDK S100P BPU"><br>
  <sub>libero_spatial <b>99/100</b> on-board, matching the x86 reference (99/100); <b>1016 ms per action chunk</b>, entirely on the BPU</sub>
</div>

```python
import bllm

policy = bllm.load_policy("~/models/pi05-libero-224-s100p")
actions = policy.act(scene_rgb, wrist_rgb, "pick up the black bowl")  # 10×7 chunk
```

Two camera frames plus one English instruction produce a 10×7 chunk of end-effector
deltas. All three graphs (4.57 GB) stay resident while the **process RSS is only
16 MB** (weights live in BPU/ION) and inference occupies about **1.3 of the 6 cores**,
leaving the CPU for perception and control. The model package carries its own
tokenizer, embedding table and action quantiles — openpi is not a runtime dependency.

On-board scores across three suites: `libero_spatial` **99/100** (x86 reference
99/100), `libero_goal` 97/100, `libero_object` 95/100. The spatial row was scored
**by the model package itself** — `bllm.load_policy()` driving the openpi harness
directly, through none of its transforms — i.e. the exact path you get after
installing. Replays and measurements for the other two suites are in the
[π0.5 doc](docs/PI05.md).

**📦 [ruisv/bllm-pi05-libero-224-s100p](https://huggingface.co/ruisv/bllm-pi05-libero-224-s100p)** —
download and `bllm.load_policy()` (5.3 GB: three `.hbm` files + embedding table +
tokenizer + manifest).

### SmolVLA — one API, both boards

[LeRobot](https://github.com/huggingface/lerobot)'s SmolVLA is the second VLA
here and the **first model shipped for two boards at once**. It is far smaller
than π0.5 and one chunk carries **50** actions instead of 10.

```python
policy = bllm.load_policy("~/models/smolvla-libero-512-s100p")   # or ...-s600
actions = policy.act(scene_rgb, wrist_rgb, "pick up the black bowl",
                     state=eef_state)                            # 50x7 chunk
```

| | S100P | S600 | reference (RTX 4090) |
|---|---:|---:|---:|
| libero_spatial | 68 | 71 | 73 |
| libero_object | 76 | 75 | 72 |
| libero_goal | 79 | 81 | 79 |
| libero_10 | 51 | 54 | 48 |
| **all four suites / 400** | **274** | **281** | **272** |
| per action chunk | **562 ms** | **159 ms** | 500 ms |
| graphs resident | 1.43 GB | 0.43 GB | — |

Shipped packages default to **four denoising steps** (the reference uses ten) —
the expert graph runs once per step, so this is the one latency lever that costs
no rebuild. Measured across three paired comparisons, 300 episodes:
libero_spatial 70→68 (S100P), 71→**71** (S600), libero_object 76→**76** (S100P);
**217 → 215** in total. `--steps 10` repackages with the reference schedule.

All twelve evaluations ran through the *same* harness — same env, same init
states, same seeds, same wire, with only the side computing the chunk changed.
Over 400 episodes the boards are **+2** and **+9** against the reference, and the
sign **flips between suites** — a systematic porting loss would move all four the
same way. The per-task profile is shared too: `libero_goal` task 6 is 5 on all
three, `libero_10` task 0 is 1 on all three.

`libero_10` sits at 48–54 where the other suites are 68–81, and **the reference is
the lowest of the three** — that is this checkpoint on long-horizon two-stage
tasks, not the board. Scored without the reference column, the 51 would read as
"the port collapses on long tasks".

One substantive difference from π0.5: **SmolVLA reads proprioception.** The state
is projected into a prefix token, so omitting it is a different observation
(measured at 2.0 in action space — a full gripper unit).

The S600 package **mixes BPU core counts per graph**: the vision tower runs on 4 cores (59.0 →
29.8 ms per camera, 1.98×), the prefix and the expert on one. The engine binds each graph to the
core count it was compiled for, so one package can mix them. The output is **bit-identical** to
the all-single-core build — more cores change the schedule, not the arithmetic.

**📦 [ruisv/bllm-smolvla-libero-512](https://huggingface.co/ruisv/bllm-smolvla-libero-512)** —
one repo, both boards (`s100p/` and `s600/`). The whole conversion pipeline is
open in [bllm-model-zoo](https://github.com/ruisv/bllm-model-zoo/tree/main/models/smolvla-libero/convert):
the ~100 SmolVLA finetunes on the Hub share this architecture, so converting your
own is the same scripts with a different `--ckpt`.

## Relation to the official runtime

BLLM runs the same compiled `.hbm` files on the same BPU, through **bpurt**, its own BPU
runtime: it parses the `.hbm`, builds the BPU tasks and runs the CPU nodes between them itself,
and talks only to the board's driver library (`libbpu`). It happily consumes officially released
`.hbm` files — an official LLM 2.0 S100P package loads as unzipped, with output token-identical
to the official runtime's. A file bpurt does not support runs on the official runtime (`hbDNN` /
`hbUCP`) instead, and `BLLM_RUNTIME=dnn` puts everything there; both give the same tokens. The
table below compares **abstraction level and positioning**, not quality (against the official
LLM 2.0.0 S100 SDK):

| | Official OE-LLM 2.0 runtime | BLLM |
|---|---|---|
| Shape | a closed-source runtime library + sample programs | an open-source framework on its own BPU runtime (bpurt), the generic hbDNN / hbUCP as fallback — **no extra LLM SDK** |
| Interface | C++ API | C++17 library + Python bindings, task-style session API |
| Loading a model | paths organised in a JSON config | `bllm.load(dir)`, official 2.0 packages as unzipped; `bllm-make-model-dir` writes manifests |
| Model coverage | the officially released `.hbm`; Qwen3.5 and VLA are S600-only | the official S100P 2.0 packages (Qwen3-ASR included) and 1.0's Qwen2.5-Omni, **plus** Qwen3.5 hybrid SSM and GLM-Edge on S100 / S100P, and our own Qwen3.5-4B image-text package on S600 ([download](#2-get-a-model-one-minute)) |
| Sessions | chat templates, multi-turn history, prefix reuse | built-in C++ tokenizer, ChatML / Phi templating, multi-turn, streaming, prompt-cache snapshots |
| Generation control | sampling parameters (top-k / top-p / temperature / repetition penalty) | full sampling + `logit_bias` + `logprobs` + GBNF grammar constraints / JSON Schema |
| Serving | a sample OpenAI server (with tool calls) | OpenAI-compatible HTTP + tool calls / `reasoning_content` (per the model's own template) + Docker + prefix cache + `/metrics` |
| Coexisting with vision | per-core assignment | BPU priority / time-slice control alongside [bcdl](https://github.com/ruisv/bcdl) |
| Embodied policies (VLA) | S600 only | π0.5 / SmolVLA on both S100P and S600, one line to an action chunk ([above](#embodied-policies-π05-on-the-bpu)) |

In one line: **the official runtime proved the BPU can run LLMs; BLLM turns that
into a product in minutes.**

## Architecture

```
           your application / any OpenAI-compatible client
                              ↓
   ┌────────────────────────────────────────────────────┐
   │  BLLM                                               │
   │  sessions & templating · sampling & grammar          │
   │  KV/SSM cache · vision tower · prefix cache · server  │
   └────────────────────────────────────────────────────┘
                              ↓
        bpurt (the BPU runtime BLLM and BCDL share)  ·  hbDNN / hbUCP (official,
                                       for files bpurt refuses)
                              ↓
          libbpu — the board's BPU driver library
                              ↓
                         BPU "Nash"
```

The inference engine is self-built — decode loop, KV / SSM cache, sampler and
tokenizer all live in BLLM — and so is the graph runtime under it: bpurt reads the `.hbm`
itself and needs nothing from the board but its driver library. That is the same driver the
vision stack uses, which is why the two can share a board and schedule against each other.
`bllm.runtime_info()["models"]` says which runtime runs each loaded file.

## Quick start

### 1. Install (one minute)

On the board (aarch64, a conda env), install from our conda channel:

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bllm
```

This pulls `bllm` (Python bindings), `libbllm` (C++ lib + headers + cmake config),
`tokenizers-cpp` (tokenization) and `bpurt` (the BPU runtime, with `bputop`). The D-Robotics
hobot runtime is **not** in the packages: BLLM links against the copy that ships with the board's
OS image (`/usr/hobot/lib`), so the runtime always matches the board's firmware and BPU, and one
package serves S100, S100P and S600.

> The hobot runtime (`libdnn`, `libhbucp`, `libhbrt4`, …) and the device platform libraries it
> uses (`libbpu`, `libhbmem`, …) come with the RDK OS image and must match the board's firmware,
> so they are deliberately not redistributed. Packages before 0.9.0 depended on `hobot-dnn`,
> which brought an S100 SDK build of the runtime that shadowed the board's; upgrading removes
> `hobot-dnn` from the environment. To see which runtime a process actually loaded, run
> `python -c "import bllm; print(bllm.runtime_info())"` — `dnn_library` should be under
> `/usr/hobot/lib`; `models` lists each loaded `.hbm` with the runtime running it.

You also need a **one-time** ION carveout enlargement plus a reboot — model weights live in ION
rather than process RSS, and the runtime **segfaults** on alloc if the carveout is too small:

```bash
sudo /usr/hobot/bin/hb_switch_ion.sh balanced && sudo reboot   # up to 4B on an S100P (Qwen3.5-4B: the 2026-12 packages); bpu_first for 7B and the S600 4B
```

Not sure a model fits? `bllm-bpu-mem <model dir>` reads the free BPU memory (nothing is
allocated; with sudo it counts every process) and checks each of the model's graphs against it;
`--load` loads the model and runs it once, to measure what it really takes, intermediate memory
included. `bputop` (installed with bpurt) shows the BPU's load, memory and the processes using
it live, like `top` (see [`docs/MODELS.en.md`](docs/MODELS.en.md)).

Performance mode depends on the board: on an S100P write two registers once per boot, on an
S600 check that the BPU clock governor is `performance` (see
[`docs/MODELS.en.md`](docs/MODELS.en.md)).

### 2. Get a model (one minute)

Fastest route: **download a ready-to-`bllm.load()` package**. Qwen3.5 image+text
(VLM) is published on Hugging Face with a full acceptance record on the model card;
each repo has a folder per board (`s100p/` for an RDK S100P, `s100/` for an RDK S100,
`s600/` for an RDK S600), each with a ctx4k and a ctx512 build. 4B has no `s100/`;
`s600/` is so far 4B ctx4k only, and needs bllm ≥ 0.10.3:

**📦 [ruisv/bllm-qwen3.5-0.8b](https://huggingface.co/ruisv/bllm-qwen3.5-0.8b) ·
[ruisv/bllm-qwen3.5-2b](https://huggingface.co/ruisv/bllm-qwen3.5-2b) ·
[ruisv/bllm-qwen3.5-4b](https://huggingface.co/ruisv/bllm-qwen3.5-4b)**

```bash
hf download ruisv/bllm-qwen3.5-2b --include "s100p/ctx512/*" --local-dir bllm-qwen3.5-2b
```

In 2026-12 the `s100p/` and `s100/` packages put the decode and the prefill graph into one
`model.hbm`, sharing one copy of the weights. An image+text session takes **1.8 GiB** of BPU memory
instead of 2.5 (0.8B), **3.6** instead of 5.4 (2B) and **6.7** instead of 10.7 (4B, all ctx4k), and
loads faster; the output is byte-identical. If you have a package already, `hf download` it again
and delete the old `model_prefill.hbm`. An older bllm loads the new packages too.

**PaddleOCR-VL-1.8** (document recognition, RDK S100P / S100 / S600, needs bllm ≥ 0.13; see
[PaddleOCR-VL](#paddleocr-vl-document-recognition)):

**📦 [ruisv/bllm-paddleocr-vl-1.8](https://huggingface.co/ruisv/bllm-paddleocr-vl-1.8)**

```bash
hf download ruisv/bllm-paddleocr-vl-1.8 --include "s100p/ctx4k/*" --local-dir bllm-paddleocr-vl-1.8
# RDK S100: "s100/ctx4k/*"; RDK S600: "s600/ctx4k/*" (4 cores) or "s600/ctx4k-1core/*" (1 core)
```

The S600 4-core build needs one environment variable before it loads; see
[PaddleOCR-VL](#paddleocr-vl-document-recognition).

Conversion methodology, acceptance protocol, and every rejected build are in
[bllm-model-zoo](https://github.com/ruisv/bllm-model-zoo).

**An official LLM 2.0 package** (Qwen3, Qwen3-VL, Qwen2.5-VL, MiniCPM5, Phi-4-mini, Qwen3-ASR — S100P)
loads as unzipped, no configuration: `bllm.load("Qwen3-1.7B_w4/")` — see
[section 2 of the deployment guide](docs/MODELS.en.md#2-official-llm-20-packages-unzip-and-load-s100p).
A 1.0 SDK `.hbm` is assembled into a model directory with `bllm-make-model-dir` — see
[Making a model directory](#making-a-model-directory).

### 3. Run (one minute)

```python
import bllm

llm = bllm.load("bllm-qwen3.5-2b/s100p/ctx512")  # a dir, or a bare .hbm + tokenizer_dir=
llm.set_sampling(temp=0.7, top_p=0.9)           # omit for greedy
for chunk in llm.stream_chat("Introduce Beijing in one sentence"):  # streaming, multi-turn
    print(chunk, end="", flush=True)
print(llm.last_decode_tps)
```

C++:

```cpp
#include "bllm/native_llm.h"
bllm::NativeLlm llm("/path/to/qwen2.5-1.5b");
std::string reply = llm.chat("Hello", 400, [](const std::string& s){ std::cout << s << std::flush; });
```

REPL: `bllm_chat_native --model <dir>` (see [`examples/chat_native.cc`](examples/chat_native.cc)).

> 📖 Full API docs: Python [English](docs/API.en.md) · [中文](docs/API.zh.md) | C++ [English](docs/CPP_API.en.md) · [中文](docs/CPP_API.zh.md)

## What you can build

| Capability | How it looks | Example |
|---|---|---|
| **Chat / streaming** | `llm.chat(...)` · `llm.stream_chat(...)` | [`chat_native.cc`](examples/chat_native.cc) · [`native_session.py`](examples/native_session.py) |
| **Multi-turn & context** | the session owns the history; `llm.context_left` tracks the budget | [`docs/API.en.md`](docs/API.en.md) |
| **Sampling** | `llm.set_sampling(temp=…, top_p=…, …)`, reproducible | [sampling reference](docs/API.en.md) |
| **Structured output** | `llm.set_grammar("root ::= …")` / JSON Schema | [`docs/API.en.md`](docs/API.en.md) |
| **Image + text (VLM)** | `vlm.chat("describe this", images=["a.jpg"])` | [`vlm_native.py`](examples/vlm_native.py) · [`qwen35_native.cc`](examples/qwen35_native.cc) |
| **Text / image / audio / video** | Qwen2.5-Omni, file paths or raw arrays (zero-copy camera/mic) | [`vlm_native.cc`](examples/vlm_native.cc) |
| **Speech recognition** | `asr.transcribe("a.wav")` → text + language (official Qwen3-ASR), and on into Qwen3.5 for a voice conversation | [`voice_chat.py`](examples/voice_chat.py) · [`asr_native.cc`](examples/asr_native.cc) |
| **Text embeddings** | `NativeEmbedder` (Qwen3-VL-Embedding; C++ API, no Python binding yet) | [`embed_native.cc`](examples/embed_native.cc) |
| **Embodied policy (VLA)** | `bllm.load_policy(...).act(scene, wrist, "instruction")` → action chunk | [above](#embodied-policies-π05-on-the-bpu) · [π0.5 doc](docs/PI05.md) · [`pi05_policy.cc`](examples/pi05_policy.cc) · [`smolvla_policy.cc`](examples/smolvla_policy.cc) |
| **Serving** | OpenAI-compatible HTTP + Docker, with tool calls | [`docker/README.md`](docker/README.md) |
| **Sharing the BPU** | `llm.set_bpu_priority(0)` | [Sharing the BPU](#sharing-the-bpu-with-a-vision-pipeline) |

## Making a model directory

A model is a **directory** (`.hbm` + `tokenizer.json` + a `model.json` manifest). An official
release scatters the `.hbm` across `model/` and the tokenizer across `config/`;
`bllm-make-model-dir` assembles them. It ships with the `bllm` package — no need to clone this
repo (equivalently `python -m bllm.make_model_dir`, or `scripts/make_model_dir.py` in a source
tree):

```bash
R=<sdk>/oellm_runtime
bllm-make-model-dir dense ~/models/qwen2.5-1.5b \
    --hbm       $R/model/Qwen2.5_1.5B_Instruct_1024.hbm \
    --tokenizer $R/config/Qwen2.5_1.5B_Instruct_config/tokenizer.json \
    --cache-len 1024
```

**Never hand-write `model.json`.** The tool resolves stop tokens from the most authoritative
source available (`generation_config.json` first, then the tokenizer's declared specials) and
prints which one it used. A guessed eos yields a model that never stops: Qwen2.5's vocabulary
holds a literal `</s>` at id 128247 that is not a stop token.

Three `arch` values: `dense` (above), `hybrid` (Qwen3.5 SSM, also needs `--embed`), and
`omni` ([multimodal](#multimodal), also needs its towers + embed table). Full
deployment steps — official package layout, ION sizing — are in
[`docs/MODELS.en.md`](docs/MODELS.en.md).

## Serving (OpenAI-compatible API)

Package the runtime as an OpenAI-compatible inference server
(`/v1/chat/completions`, streaming + non-streaming) and deploy it on the board in
a container. Full details in [`docker/README.md`](docker/README.md).

**Self-contained image (model baked in)** — `docker run` and chat, no volume:

```bash
cd docker
./bake-model.sh ~/models/qwen3.5-2b bllm-serve:qwen3.5-2b-ctx512-int8-s100p
docker run -d --network host \
  --device /dev/bpu --device /dev/bpu_core0 --device /dev/ion \
  --device /dev/ipcdrv --device /dev/dcore0_rpmsg_bpu \
  bllm-serve:qwen3.5-2b-ctx512-int8-s100p
```

**Model-agnostic image (mount any model)** — via docker compose:

```bash
cd docker && ./stage-libs.sh
MODEL_DIR=~/models/qwen3.5-2b docker compose up -d --build
```

The server listens on `:8866` with CORS enabled — point any OpenAI-compatible
client at `http://<board-ip>:8866/v1`
([chatbox-lite](https://github.com/lfbear/chatbox-lite), desktop Chatbox,
Open WebUI, the OpenAI SDK, …):

```bash
curl localhost:8866/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}]}'
```

The server **caches conversation prefixes**: the OpenAI protocol is stateless, so a client
re-sends its whole history each turn and the server prefills only what is new. Hits appear in
`usage.prompt_tokens_details.cached_tokens`, aggregates on `GET /metrics`. Matching is exact
token-prefix comparison, so an edited history simply misses and falls back to a full prefill
— it cannot return a wrong answer. Measured on-board: hybrid (Qwen3.5) 31.6 s → 1.3 s (~25x),
dense TTFT 274 → 141 ms. One generation runs at a time (single BPU graph); requests beyond
`BLLM_MAX_QUEUE` get a 429. See [`docker/README.md`](docker/README.md).

**Tool calls and thinking** (since 0.8.0): on a model whose manifest names its chat template
family (`chat.dialect`) — the official 2.0 Qwen3, Qwen3-2507, Qwen2.5 and Qwen3-VL packages, and
our Qwen3.5 packages — a request's `tools` reach the model in that template's **own** format
(Hermes-style `<tool_call>{json}`, or Qwen3.5's XML), a call comes back as OpenAI `tool_calls`
with `finish_reason: "tool_calls"`, and `role: "tool"` results go back into the prompt the
same way, so the whole call → result → answer loop works, streamed or not. Thinking is split
into `message.reasoning_content` and kept out of `content`. The whole conversation renders
byte-identical to the original HF template. `tool_choice` takes `"auto"` and `"none"`; `tools`
sent to a model without a family get a 400 instead of being silently ignored.

## Multimodal

Four routes: **the official LLM 2.0 Qwen3-VL / Qwen2.5-VL** (as unzipped), the official
Qwen2.5-Omni (text/image/audio/video), **Qwen3.5 image+text** with a vision tower we
compiled ourselves, and **PaddleOCR-VL** for document recognition, also our own build.

### Official Qwen3-VL / Qwen2.5-VL

```python
vlm = bllm.load("Qwen3-VL-2B_w4/")     # official 2.0 package, as unzipped
print(vlm.chat("Describe this image.", images=["a.jpg"]))
```

Every input that reaches the BPU is byte-identical to the official runtime's (image
preprocessing, splicing, 3-D positions, DeepStack), and replies are token-identical to the
official `chat_demo`. Measured on S100P:

| package | vision tower | first token | decode |
|---|---:|---:|---:|
| Qwen3-VL-2B w4 | 180 ms | 0.41 s | 26.2 tok/s |
| Qwen3-VL-4B w4 | 181 ms | 0.73 s | 14.7 tok/s |
| Qwen3-VL-8B w4 | 229 ms | 1.01 s | 9.0 tok/s |
| Qwen2.5-VL-3B w4 | 302 ms | 0.90 s | 21.7 tok/s |
| Qwen2.5-VL-7B w4 | 304 ms | 1.46 s | 10.4 tok/s |

### Qwen3.5 image + text

Qwen3.5 is natively an image-text-to-text model — the text-only package simply drops
the vision half at compile time. The same hybrid text `.hbm` plus a vision tower is
all it takes (the tower is converted offline; prebuilt packages are ready to use):

```bash
bllm-make-model-dir hybrid ~/models/qwen3.5-0.8b-vlm448-ctx2k \
    --hbm qwen35_0.8b_ctx2k.hbm --embed embed_fp16.bin --tokenizer tokenizer.json \
    --visual qwen35_visual_448.hbm --hbm-prefill qwen35_prefill_n32.hbm \
    --mrope-section 11 11 10 --mrope-interleaved \
    --vision-patch 16 --vision-mean 0.5 --vision-std 0.5 --cache-len 2048
```

```python
vlm = bllm.load("~/models/qwen3.5-0.8b-vlm448-ctx4096-int8-s100p")
print(vlm.chat("Describe this image in one sentence.", images=["bears.jpg"]))
# -> Two brown bears walk across a dusty, arid landscape.

vlm.set_thinking(False)                       # answer directly, skip the <think>...</think> block
m = bllm.load("~/models/qwen3.5-0.8b-vlm448-ctx4096-int8-s100p", vision=False)
print(m.chat("Tell me about yourself"))       # forces a text-only session — the vision tower's weights are never loaded
```

Measured on S100P (0.8B, with the chunked prefill graph):

| bucket | tokens/image | tower cosine vs HF fp32 | first token |
|---|---|---|---|
| 320×320 (faster, recommended) | 100 | 0.9987 | **1.23 s** |
| 448×448 | 196 | 0.99654 | **2.30 s** |

> ⚠️ Those last four settings are **mandatory and must not be copied from Omni**
> (patch 16 vs 14, mean/std 0.5 vs CLIP, rope section `11 11 10` vs `16 24 24`,
> interleaved vs contiguous frequency layout). A compiled `.hbm` does not reveal
> them, and getting one wrong yields **shape-correct garbage**. `--mrope-interleaved`
> especially: when `t==h==w` the two layouts are identical, so text-only looks
> perfect and **positions only go wrong once an image is fed**.
>
> ⚠️ Most of the first-token latency is feeding the vision rows into the text model,
> **not the tower** (the 448 tower encodes in 0.36 s). The chunked delta-rule prefill
> graph (`--hbm-prefill`) amortizes ingestion down to seconds; lower resolution is faster.
>
> Still images only for now: the video path implements Omni's TMRoPE, whereas Qwen3.5
> separates frames with timestamp tokens — passing `videos=` raises explicitly rather
> than quietly producing a mis-ordered answer.

### Qwen2.5-Omni (text / image / audio / video)

The official Omni release is **three towers plus a host embedding table**. Assemble them into
a model directory first (`bllm-make-model-dir` ships with the conda package):

```bash
R=<sdk>/oellm_runtime
bllm-make-model-dir omni ~/models/qwen2.5-omni-3b \
    --hbm         $R/model/Qwen2.5_Omni_3B_Text.hbm \
    --visual      $R/model/Qwen2.5_Omni_3B_Visual.hbm \
    --audio       $R/model/Qwen2.5_Omni_3B_Audio.hbm \
    --embed       $R/model/embed_tokens.bin \
    --mel-filters $R/config/Qwen2.5_Omni_3B_config/mel_filters_t.txt \
    --tokenizer   $R/config/Qwen2.5_Omni_3B_config/tokenizer.json \
    --cache-len 2048
```

> ⚠️ **`embed_tokens.bin` is required by Omni and easy to miss.** It is a separate 1.2 GB
> `wget` line in the official download list, it sits in `model/`, and **its name does not
> mention Omni** — so grabbing the three `*_Omni_3B_*.hbm` files looks like a complete set
> and is not. Omni keeps its embedding table on the host (the BPU graph consumes embeddings,
> not token ids), so the model cannot run without it.

Then text + image + audio + video; media as file paths **or** raw arrays (`HxWx3` uint8 frames,
16 kHz mono float PCM), so a camera/mic pipeline needs no file round-trip:

```python
vlm = bllm.load("/models/qwen2.5-omni-3b")       # model.json with arch="omni"
for chunk in vlm.stream_chat("Describe this image.", ["bus.jpg"]):
    print(chunk, end="", flush=True)

vlm.reset(); vlm.chat("What is said in this audio?", audios=["clip.wav"])
vlm.reset(); vlm.chat("Describe this video.", videos=[bllm.load_video("clip.mp4")])
```

**Live capture** — each 2-second chunk is encoded into the KV cache as it arrives, so the
question at the end answers well under the offline first-token latency:

```python
vlm.stream_begin(fps=2.0)
while capturing:
    vlm.stream_frame(frame_hwc_uint8)     # camera frame
    vlm.stream_audio(pcm_float32)         # mic, 16 kHz mono
print(vlm.stream_ask("What just happened?"))
```

The KV window **is** the context and the binding constraint (`vlm.context_left` tracks the
remaining budget; overflowing raises rather than silently evicting). **The official
`Visual.hbm` is frozen at 448px = 256 tokens per frame-pair, so Omni's 2048-slot window holds
about 8 seconds of video at 2 fps** — before the prompt, and before audio (~25 tokens/s more).
Still images are unaffected: one image is a single 256-token charge. A lower-resolution tower
buys proportionally more video (`(size/14/2)²` tokens per frame-pair: 336→144, 224→64), but the
resolution is baked in at export time, so changing it means re-exporting the tower offline on
an x86 host with `leap_llm` — outside this repo, and the official release ships no alternative.

Full deployment steps are in [`docs/MODELS.en.md`](docs/MODELS.en.md); see the
[API docs](docs/API.en.md) for more.

### PaddleOCR-VL (document recognition)

[PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8), the 0.9B recognizer of
the PaddleOCR-VL document parser: text, tables, formulas and charts, element by element. Both
halves are on the BPU — the SigLIP-400M vision tower and the ERNIE-4.5-0.3B decoder — and the
package is a ready model directory ([download](#2-get-a-model-one-minute)):

```python
ocr = bllm.load("bllm-paddleocr-vl-1.8/s100p/ctx4k")
print(ocr.chat("OCR:", images=["line.png"]))                    # text
print(ocr.chat("Table Recognition:", images=["table.png"], max_new=2048))   # OTSL table
print(ocr.chat("Formula Recognition:", images=["eq.png"]))      # LaTeX
```

The prompts are the model's own task names: `OCR:`, `Table Recognition:`, `Formula
Recognition:`, `Chart Recognition:`. It reads one layout element per call — a paragraph, a
table, a formula — the way PaddleOCR's pipeline feeds it after layout detection; it is not a
whole-page parser.

**Every image keeps its aspect ratio.** A text line is 30 pixels tall and 600 wide; squashing it
into a square, as the Qwen towers do, would wreck it. The image is resized exactly as HF's
processor does (`smart_resize`, Pillow's bicubic — both re-implemented and checked bit for bit)
and the tower runs at the image's own grid, padded to the 1024 patches it is compiled for. A
larger image is scaled down to fit (about 200 k pixels instead of the model's 1.0 M); on the
evaluation set below that changed nothing measurable against ground truth for text and formulas.

The S100P build, measured on 145 held-out OmniDocBench elements (80 text, 40 formulas, 25 tables), greedy:

| | text | formulas | tables |
|---|---|---|---|
| NED against ground truth, this build / float model | 0.059 / 0.054 | 0.175 / 0.178 | — |
| replies identical to the float model's | 81% | 73% | 56% |
| NED against the float model's reply | 0.014 | 0.035 | 0.009 |

(Float model run with the same image cap. Tables come out in OTSL and are compared with the
float model only.) bpurt and libdnn give identical replies on all 145. The S100 build (measured
on an S100P) and the S600 builds pass the same set: NED against ground truth 0.059 / 0.057 for
text and 0.182 / 0.185 for formulas (S100 / S600), and the S600's 4-core and 1-core builds give
the same reply on all 145; the model card has every figure.

Speed: the same four elements (a text line, a paragraph, a formula, a table), best of 3 rounds
each; the table gives the range over the four, vanilla libdnn in brackets:

| board / build | vision tower | first token | decode | BPU memory |
|---|---|---|---|---|
| S100P | 574–593 ms (576–595) | 0.73–0.90 s (0.74–0.90) | 62–66 tok/s (61–64) | 4.00 GiB (4.12) |
| S100 build, on an S100P | 569–588 ms (570–589) | 0.72–0.88 s (0.72–0.88) | 63–66 tok/s (61–64) | 3.95 GiB (3.93) |
| S600, 4 cores | 94–110 ms (98–114) | 0.17–0.25 s (0.17–0.25) | 189–199 tok/s (162–170) | 1.79 GiB (2.01) |
| S600, 1 core | 217–233 ms (218–235) | 0.28–0.34 s (0.28–0.34) | 143–151 tok/s (136–142) | 1.19 GiB (1.17) |

The vision tower takes the same time for every image (it always runs at its compiled size) and
is most of the first token. The S600 4-core build's bpurt figures need bpurt 0.3.1; see below.

**The S600 4-core build's graphs use on-chip L2 memory**: 6 MiB per core, as they were compiled
(the budget D-Robotics' own S600 LLM recipes use). From bpurt 0.3.1 on they run on bpurt with
nothing to set; bllm 0.13.0 needs only that bpurt, not a reinstall. bpurt 0.3.0 does not take such
graphs and BLLM falls back to libdnn, which needs, before the model loads:

```bash
export HB_DNN_USER_DEFINED_L2M_SIZES=6:6:6:6
```

Without it the runtime hands out none, and the first image fails with `L2 memory not enough ...
user-assigned l2 memspace size: [0, 0, 0, 0]`. bllm 0.13.0 needs the variable set by hand; later
versions set it themselves on libdnn when it is unset. The 1-core build needs neither.

## Speech: talk to Qwen3.5

The official LLM 2.0 **Qwen3-ASR** speech recognition packages (S100P) load with `bllm.load()`
as unzipped; put Qwen3.5 behind one and you have a voice conversation running entirely on the
BPU:

```python
import bllm
asr = bllm.load("Qwen3-ASR-0.6B_w8/")                         # official 2.0 package, as unzipped
llm = bllm.load("bllm-qwen3.5-2b/s100p/ctx512", vision=False)  # the text tower only: less ION
r = asr.transcribe("question.wav")       # {'text': '...', 'language': 'Chinese', 'rtf': ...}
for piece in llm.stream_chat(r["text"]):
    print(piece, end="", flush=True)
```

[`examples/voice_chat.py`](examples/voice_chat.py) is that chain as a command line: `--record 5`
takes the question from the microphone, and with [bcdl](https://github.com/ruisv/bcdl) installed
`--tts-dir` speaks the answer with its Matcha-TTS. The server's OpenAI-compatible
`/v1/audio/transcriptions` is in [`docker/USAGE.en.md`](docker/USAGE.en.md).

- **Language**: force it (`language="zh"` / `"Chinese"`) or leave it out and the model names it
  (`r["language"]`). `context` passes names and terms the model may lean on.
- **Long recordings**: the decoder's cache holds about 40 s per pass; anything longer is cut at
  quiet points, as upstream qwen-asr does, and the pieces are transcribed and joined.
- **Input**: a file (WAV decoded in-process, anything else through ffmpeg) or a raw array
  (16 kHz float32 / int16, other rates resampled) — a microphone pipeline need not touch disk.

**Accuracy** — AISHELL-1 test, 600 utterances clean and 600 noisy, character error rate, one
normalisation for every system:

| AISHELL-1 | Official 2.0 runtime | BLLM | For reference: Paraformer (bcdl) |
|---|---|---|---|
| clean, Chinese forced | 4.63% | **3.92%** | 3.78% |
| noisy, Chinese forced | 7.62% | **7.41%** | 5.58% |
| clean, language not given | 10.04% | **4.57%** | — |
| noisy, language not given | 15.90% | **7.32%** | — |

Same official package, yet the transcripts are not identical to the official runtime's, and the
reason is in the package: its audio encoder is extraordinarily sensitive — **a 1-LSB change in
any single input value changes nearly every output value** (row cosine down to 0.81). BLLM's
log-mel is computed in double with the STFT reflected at both ends, and what reaches the encoder
differs from the official runtime's by 1 LSB in a handful of values per ten thousand — already
enough to move a comma or a character. So the comparison that means something is accuracy, and
there they are level — with the language forced, BLLM is slightly ahead.

**No language given** is the default, and where the difference is largest. Asked to name the
language itself, this compiled model answers "no speech" (`language None`) for about one
Mandarin utterance in six and then writes nothing; the official runtime, which fills in an empty
language name, loses one in ten and never learns what was spoken. BLLM has the model pick a
name from the 30 languages it knows ("no speech" is not one of them) and then transcribes in
that language: the error rate is back to the forced-Chinese level, Mandarin is named for
574/600 clean and 591/600 noisy utterances, and silence and noise still come back empty.

**An empty reply to plain speech** is the other way this model fails: now and then it stops
before the first word (5 of the 2400 decodes above; the official runtime does the same — 1 to 3
per 600 with the language forced). Past that stop, a skipped sentence comes back whole and with
confidence, while silence, noise, hum or a tone yield only a filler ("嗯。", "The."). So on an
empty reply BLLM decodes once more and keeps the result only if it is a confident sentence:
all 5 came back, the other 2395 transcripts are unchanged, and of 96 decodes with no speech in
them (silence, noise, room tone, hum, tones) not one gained text (`rescue_empty=False` turns it off).

**Speed** (S100P, an 11.4 s English clip, measured back to back with the official `asr_demo` on
the same board):

| | end to end | first token | decode | RTF |
|---|---|---|---|---|
| 0.6B · official | 1537 ms | 409 ms | 33.7 tok/s | 0.135 |
| 0.6B · BLLM | **1499 ms** | **365 ms** | 32.7 tok/s | **0.131** |
| 1.7B · official | 2853 ms | 580 ms | 18.9 tok/s | 0.250 |
| 1.7B · BLLM | **2658 ms** | **535 ms** | 18.4 tok/s | **0.233** |

Qwen3-ASR is published for the S100P (nash-m) only; there is none for the RDK S100 (nash-e) yet.

## Sharing the BPU with a vision pipeline

S100/S100P have a single BPU core, so an LLM and a vision pipeline (bcdl) contend for it. A
decode step is one big graph and by default blocks a co-resident detector. Letting the detector
jump the queue needs **two** things together: a `max_time_per_fc` compile flag on the `.hbm`
(so the scheduler can switch inside the graph) plus a low LLM priority at runtime:

```python
llm.set_bpu_priority(0)      # lowest — let vision preempt the BPU queue
```

Measured (yolo26s vs Qwen2.5-1.5B decode, detector p99): with both knobs the detector p99 drops
from 41 ms to **2.95 ms** at 383 FPS, LLM 24→17 tok/s; near-free when idle.

## Performance

Measured on the board (int8 weights; decode throughput and first-token latency):

| model | board | context | decode |
|---|---|---|---|
| Qwen3.5-0.8B (hybrid SSM) | S100P | 2048 | **22.5 tok/s** |
| Qwen3.5-0.8B (hybrid SSM) | S100P | 4096 | **19.5 tok/s** |
| Qwen3.5-0.8B (hybrid SSM, VLM) | S100P | 512 | **23.18 tok/s** |
| Qwen3.5-0.8B (hybrid SSM, VLM) | S100P | 4096 | **18.52 tok/s** |
| Qwen3.5-2B (hybrid SSM, VLM) | S100P | 512 | **15.29 tok/s** |
| Qwen3.5-2B (hybrid SSM, VLM) | S100P | 4096 | **13.20 tok/s** |
| Qwen3.5-4B (hybrid SSM, VLM) | S100P | 512 | **7.54 tok/s** |
| Qwen3.5-4B (hybrid SSM, VLM) | S100P | 4096 | **6.14 tok/s** |
| Qwen2.5-1.5B (dense) | S100P | 1024 | **~24 tok/s** |
| Qwen3.5-0.8B (hybrid SSM) | S600 (single core) | — | **42.7 tok/s** |
| Qwen3.5-4B (hybrid SSM, VLM) | S600 (4 cores) | 4096 | **14.3 tok/s** |

Official LLM 2.0 packages (S100P, w4/w8 weights) decode at the official runtime's speed:
Qwen3-0.6B w8 **39.7**, Qwen3-1.7B w4 **28.4**, Qwen3-4B w4 **15.8**, Qwen3-8B w4 **9.4**,
MiniCPM5-2B w4 **28.4** tok/s (official: 40.0 / 28.7 / 15.9 / 9.5 / 28.8); image packages are
under [Multimodal](#official-qwen3-vl--qwen25-vl).

The 2B/4B rows are measured against this release's GQA batched-matmul + mask-dedup
rewrite (4B is nearly 2x faster than the pre-rewrite 3.29 tok/s — mostly DMA saved
by dropping the old `expand_win` broadcast).

First token (including image encode, measured on S100P): Qwen3.5-0.8B VLM **1.23 s**
(320px, ctx2048) / **2.30 s** (448px, ctx2048) / **1.19 s** (320px, ctx512) /
**1.32 s** (320px, ctx4096); Qwen3.5-2B VLM **1.51 s** (ctx512) / **1.65 s**
(ctx4096); Qwen3.5-4B VLM **2.93 s** (ctx512) / **3.29 s** (ctx4096). With a
server-side prefix-cache hit, hybrid goes **31.6 s → 1.3 s** and dense TTFT
**274 → 141 ms**.

**A short prompt's first token (0.8.0 + the Qwen3.5 packages re-released 2026-11).** A Qwen3.5
prompt goes through the prefill graph 32 tokens at a time. The part that does not fill a whole
chunk — all of a typical question — used to be fed to the decode graph **one token per step**,
and every step reads the whole model's weights from memory once. So time to first token was a
cliff, not a slope: on 0.8B a 31-token prompt took 1.65 s and a 32-token one 0.39 s. Now that
tail is padded to a whole chunk and goes through the prefill graph: the pad rows leave the
recurrent state untouched and the runtime takes the K/V they wrote back out of the attention
window, so it is the same computation as stepping; run on two different int8 graphs (prefill
and decode), it moves next-token perplexity by −0.36% to +0.56%, with top-1 agreeing on 63–64
of 64. A 31-token text prompt, fed up to its first token (S100P):

| model | ctx4096 | ctx512 |
|---|---|---|
| Qwen3.5-0.8B | 1.65 s → **0.34 s** (4.9×) | 1.33 s → **0.31 s** (4.3×) |
| Qwen3.5-2B | 2.37 s → **0.36 s** (6.5×) | 2.05 s → **0.34 s** (6.0×) |
| Qwen3.5-4B | 5.09 s → **0.75 s** (6.8×) | 4.24 s → **0.78 s** (5.5×) |

A tail too short for that to pay off (under 5–8 tokens, measured per package) is still
stepped. A whole chunk costs ~2% more (+6–8 ms on 0.8B), and wherever a chunk is full the new
prefill graph's caches and logits are **bit-identical** to the old one's. An older bllm runs the
new packages exactly as it ran the old ones (just without the speed-up), and the new bllm still
steps the tail of an old package. The image TTFTs above were measured before this; the question
text after an image gains the same way.

**Time to first token on long prompts (0.11.0).** The prefill graph leaves hundreds of small
matrix products per chunk on the CPU, which the hobot runtime computes on one core. From 0.11.0
BLLM brings a faster kernel and switches it on by itself, for the packages you already have too;
`bllm.runtime_info()["cpu_ops"]` says whether it is in use. (Since bpurt became the default
runtime that kernel serves only files on libdnn: bpurt runs those nodes on its own kernels, with
the same results, and its prefill is another 7–11% faster, see the CHANGELOG.) Greedy, 48-token
replies, prompts of 400–800 tokens:

| model | board | 0.10.3 | 0.11.0 |
|---|---|---|---|
| Qwen3.5-0.8B ctx4096 | S100P | 6.18 s | **4.00 s** (1.55x) |
| Qwen3.5-2B ctx4096 | S100P | 6.86 s | **4.58 s** (1.50x) |
| Qwen3.5-4B ctx4096 | S100P | 14.94 s | **9.03 s** (1.65x) |
| Qwen3.5-4B ctx4096 | S600 | 14.58 s | **7.88 s** (1.85x) |

### Runtimes compared

The same model files, the same tokens, on three runtimes (S100P, median, each run its own process, the
three alternating; each cell is **libdnn as the vendor ships it / libdnn with BLLM's CPU plugin /
bpurt (the default)**; details in [CHANGELOG.md](CHANGELOG.md), 0.12.0):

| model | prefill chunk | time to first token | BPU memory |
|---|---|---|---|
| Qwen3.5-0.8B | 282 / 172 / **155** ms | 2.83 / 1.72 / **1.55** s | 1370 / 1370 / **1256** MiB |
| Qwen3.5-2B | 306 / 195 / **179** ms | 3.05 / 1.95 / **1.79** s | 2478 / 2478 / **2362** MiB |
| Qwen3.5-4B | 698 / 403 / **375** ms | 6.98 / 4.03 / **3.75** s | 5637 / 5637 / **5325** MiB |
| Qwen3-0.6B (LLM 2.0) | 164 / 164 / **163** ms | 0.49 / 0.49 / 0.49 s | 968 / 968 / **966** MiB |
| MiniCPM5-2B (LLM 2.0) | 262 / 262 / **261** ms | 0.78 / 0.78 / 0.78 s | 1454 / 1454 / **1445** MiB |

Qwen3.5's prefill has a MatMul on the CPU: libdnn as shipped runs the vendor's scalar kernel, BLLM's
plugin and bpurt a NEON one; decode is almost all BPU and the same on all three. On an S600 a Qwen3.5-4B
prefill chunk goes from 415 ms on libdnn (with the plugin) to 186 ms on bpurt.

## Supported models

These run through one config-free path (auto model-type, auto chat template, per-model
quirks like int8 KV handled internally), validated across q8/q4 × context 1024/4096
variants.

**Official D-Robotics LLM 2.0 packages** (S100P, as unzipped; greedy output token-identical
to the official `chat_demo`):

- **Qwen3** 0.6B / 1.7B / 4B / 8B, **Qwen3-4B-Instruct-2507**, **Qwen3-4B-Thinking-2507**
- **Qwen2.5-3B** · **MiniCPM5-2B** · **Phi-4-mini**
- **Qwen3-VL** 2B / 4B / 8B · **Qwen2.5-VL** 3B / 7B (image + text)
- **Qwen3-ASR** 0.6B / 1.7B (speech recognition; transcripts are not compared word for word —
  the error rate is lower than the official runtime's, see [Speech](#speech-talk-to-qwen35))

**Official D-Robotics 1.0 SDK `.hbm`**:

- **Qwen2.5** 1.5B / 7B (Base + Instruct)
- **DeepSeek-R1-Distill-Qwen** 1.5B / 7B
- **InternLM2-1.8B**
- **Qwen2.5-Omni-3B** (multimodal)

**Converted by us** (architectures with no official package for S100 / S100P; converted
offline and validated on the board):

- **Qwen3.5-0.8B / 2B / 4B** (hybrid SSM, strict 100% on-BPU int8; the official 2.0 one is S600-only)
- **GLM-Edge** · **Phi-4-mini** (int8, predating the official 2.0 w8 package)
- **PaddleOCR-VL-1.8** (document recognition: text, tables, formulas; vision tower and decoder on the BPU, S100P / S100 / S600)

Model conversion (how a `.hbm` is produced) is an offline process, out of scope here; this
repo consumes a finished `.hbm` + tokenizer config. Prebuilt packages: see
[Quick start step 2](#2-get-a-model-one-minute).

## Capabilities

- **Native BPU inference** — drives `.hbm` directly on bpurt, the BPU runtime BLLM and BCDL share over the
  board's driver library (the one the vision stack uses), with the generic hbDNN / hbUCP for any
  file bpurt refuses.
- **Dense + hybrid** — Qwen2.5 / DeepSeek-R1-Distill / InternLM2 / GLM-Edge / Phi-4-mini
  dense text models, plus **Qwen3.5 hybrid Gated-DeltaNet/SSM** (strict 100% on the BPU).
- **Multimodal** — Qwen2.5-Omni text + image + audio + video, **Qwen3.5 image+text**
  (self-built vision tower) and **PaddleOCR-VL** document recognition (every image at its own
  aspect ratio), from file paths or raw arrays (zero-copy camera/microphone).
- **Speech recognition** — the official Qwen3-ASR packages: language forced or detected, long
  recordings cut at quiet points, streaming, and an OpenAI-compatible
  `/v1/audio/transcriptions` on the server.
- **One-line sessions** — `bllm.load(...)` / `NativeSession`, with a built-in C++ tokenizer,
  ChatML templating, streaming, multi-turn, sampling.
- **Full sampling** — greedy / temperature / top-k / top-p / min-p / typical-p / repeat,
  frequency and presence penalties; reproducible. Plus `logit_bias` (force or ban tokens)
  and `logprobs` (exact full-vocab log probabilities).
- **Structured output** — GBNF grammar-constrained decoding, and JSON Schema -> grammar.
  The constraint applies *while decoding*, so `json.loads()` on the reply cannot fail —
  a guarantee, not a request made in the prompt.
- **Text embeddings** — `NativeEmbedder` (Qwen3-VL-Embedding, C++ API) for retrieval and
  similarity.
- **Chunked prefill** — hybrid models ingest prompts and images through a seq_len=N prefill
  graph, ~76× faster than token-by-token (a model without one falls back gracefully); the tail
  that does not fill a chunk is padded into one too (Qwen3.5, re-released packages), so a short
  prompt's first token comes 4–7× sooner.
- **Production features** — perplexity, async submit, prompt cache (KV+SSM state save/restore,
  bit-identical), stop strings (stops early), and BPU priority / time-slice control to share
  the BPU with a vision pipeline.

## Build from source

Most users just `conda install bllm` (see [Install](#1-install-one-minute)). To hack on the
source, clone and build **on the board** (the runtime lives only there):

```bash
# on an RDK S100 / S100P / S600 board
git clone https://github.com/ruisv/bllm.git && cd bllm

# build dependencies (example, from our conda channel); the hobot SDK is the one in the
# board's OS image (/usr/include/hobot + /usr/hobot/lib), nothing to install
conda install -c https://mirrors.ruis.ai/conda -c conda-forge \
    cmake ninja cxx-compiler nlohmann_json tokenizers-cpp nanobind numpy bpurt

scripts/build.sh --python          # cmake + ninja; artifacts in build/
export PYTHONPATH="$PWD/python"     # import in-tree; or scripts/build.sh --python --install
```

One CMake target, `bllm::native`, needing bpurt (`find_package(bpurt)`, required) and the
board's generic hobot runtime (plus `tokenizers-cpp` for string I/O):

```cmake
find_package(bllm REQUIRED)
target_link_libraries(app PRIVATE bllm::native)
```

In Python, `import bllm` works whether or not the extension is built;
`bllm.available_backends()` returns `("native",)` or `()`.

The CPU kernels that shorten Qwen3.5's time to first token on libdnn (`libbllm_cpu_ops.so`;
bpurt has its own) come built in the conda package. Building them yourself takes the hobot kernel headers (`ude/`, `hbtl/`), which
the board image does not have; they are in the OpenExplorer toolchain's
`hbdk4_runtime_aarch64_unknown_linux_gnu_nash` wheel. Unpack it and configure with
`-DBLLM_HBTL_INCLUDE_DIR=<.../include>`. Without the headers everything else builds as usual, and
`BLLM_CPU_OPS_LIB=<path>/libbllm_cpu_ops.so` in the environment points a source build at the
conda package's copy.

## Documentation

| Document | What it covers |
|---|---|
| [`docs/API.en.md`](docs/API.en.md) · [`docs/API.zh.md`](docs/API.zh.md) | **Python API reference** — sessions, multimodal, sampling, serving primitives. |
| [`docs/CPP_API.en.md`](docs/CPP_API.en.md) · [`docs/CPP_API.zh.md`](docs/CPP_API.zh.md) | **C++ API reference** — `NativeLlm` / `NativeVlm` / `NativeEmbedder`, grammars, the engine layer. |
| [`docs/MODELS.en.md`](docs/MODELS.en.md) · [`docs/MODELS.zh.md`](docs/MODELS.zh.md) | **Deployment guide** — official package layout, model directories, ION and performance mode. |
| [`docs/PI05.md`](docs/PI05.md) · [`docs/PI05.zh.md`](docs/PI05.zh.md) | **Embodied policy π0.5** — the package, `load_policy` / `act`, LIBERO rollouts and on-board numbers. |
| [`docker/README.md`](docker/README.md) · [`docker/README.zh.md`](docker/README.zh.md) | **Serving** — the OpenAI-compatible server, images, prefix cache and metrics. |
| [`docker/USAGE.en.md`](docker/USAGE.en.md) · [`docker/USAGE.zh.md`](docker/USAGE.zh.md) | **Container usage guide** — running the image, environment variables, troubleshooting. |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md) | How to set up, build (on the board), test, and submit changes. |
| [`CHANGELOG.md`](CHANGELOG.md) · [`CHANGELOG.zh.md`](CHANGELOG.zh.md) | Release notes (Keep a Changelog / SemVer). |

## Community

Join the **BPU tech chat group** to discuss RDK / BPU on-device deployment and this project
(shared community group with [bcdl](https://github.com/ruisv/bcdl)).

<img src="https://ruisv.oss-cn-beijing.aliyuncs.com/public/rdk/images/bllm-qrcode.jpg" alt="BPU tech chat group QR" width="240">

> WeChat group QR codes expire; the image above is refreshed in place at the same link. If
> scanning still fails, open an [Issue](../../issues) — you're also welcome to just discuss there.

## Contributing

Contributions welcome — issues and pull requests alike. See [`CONTRIBUTING.md`](CONTRIBUTING.md);
in brief:

- **Develop anywhere, build & run on the board.** The BPU runtimes exist only on RDK
  hardware, so the C++ library, the Python extension and the board tests must build and run
  on an S100 / S100P / S600; the pure-metadata unit tests (`tests/test_modelmeta.py` etc.) run
  on any host.
- **Conventions** — headers `.h`, impl `.cc`, namespace `bllm`, errors via `BLLM_CHECK(...)`;
  match the surrounding style.
- **Tests** — any behaviour change adds/updates tests: pin logic with the offline metadata/
  routing tests, and add a board end-to-end test that skips cleanly when its model is absent.
- **Commits** — keep them focused; follow the [Conventional Commits](https://www.conventionalcommits.org/)
  style already in the log.

## Acknowledgements

- **D-Robotics** — the RDK S100 / S100P / S600 platform and the hobot runtime (`hbDNN` /
  `hbUCP` / `HBRT`) BLLM builds on.
- **[nanobind](https://github.com/wjakob/nanobind)** — the Python binding layer.
- **[mlc-ai/tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp)** +
  **[HuggingFace tokenizers](https://github.com/huggingface/tokenizers)** — C++ tokenization.
- The upstream authors of the models it runs — **Qwen** (Qwen2.5 / Qwen3.5 / Qwen2.5-Omni,
  Alibaba), **DeepSeek**, **InternLM** (Shanghai AI Lab), **GLM** (Zhipu), **Phi** (Microsoft).
  Each weight is under its own upstream license.

## License

BLLM is licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE). This covers
BLLM's own source only; the `.hbm` model weights are under their own upstream licenses.
