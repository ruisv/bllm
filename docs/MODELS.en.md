<!-- English; 中文（默认）见 MODELS.zh.md -->

# Running an official `.hbm` model on the board

How to run a downloaded D-Robotics release. **An official LLM 2.0 package (Qwen3, Qwen3-VL,
Qwen2.5-VL, MiniCPM5, Phi-4-mini, …) loads as soon as it is unzipped** — section 2. A 1.0 SDK
release (Qwen2.5, DeepSeek-R1-Distill, InternLM2, **Qwen2.5-Omni**) and the community models we
publish the same way are assembled into a model directory first — section 3 on. You download a
finished package; nothing is compiled here.

中文: [MODELS.zh.md](MODELS.zh.md) · API reference: [API.en.md](API.en.md)

## 1. One-time board setup (skip it and you get a segfault)

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bllm

# Enlarge the ION carveout, then reboot. Model weights live in ION rather than process RSS,
# and the runtime segfaults on alloc if the carveout is too small — that is not a BLLM bug.
sudo /usr/hobot/bin/hb_switch_ion.sh balanced && sudo reboot   # up to 4B on an S100P (Qwen3.5-4B: the 2026-12 packages); bpu_first for 7B and the S600 4B
```

`balanced` reserves ~7.5 GiB, so a 24 GB board reports ~15.5 GiB to the OS — that is expected.

Since 2026-12 the Qwen3.5-4B S100P packages hold the decode and prefill graphs in one file, and
run image+text in `balanced`: measured, they take 6.75 GiB, with 0.56 GiB left while a robot stack
that uses BPU memory was running on the same board. Another model on top will not fit; use
`bpu_first` then. The earlier two-file packages do not load in `balanced`.
Reclaim it by switching the carveout back and rebooting.

**Whether a model fits: `bllm-bpu-mem`.** The BPU can use only these ION regions, however much
system memory is free. The tool reads the regions from the device tree and what each process
holds of them from the kernel (every BPU buffer is an ION buffer, listed per process); nothing is
allocated, so it is instant and never gets in another process's way. Run it with sudo to count
every process; as a regular user only your own are seen:

```text
$ sudo bllm-bpu-mem bllm-qwen3.5-2b/s100p/ctx4k
BPU memory on D-Robotics RDK S100P V1P0
  ION regions  ion_carveout 5.00 GiB   ion_cma 5.00 GiB   ion_reserved 5.00 GiB
  capacity     15.00 GiB
  in use       2.39 GiB
      26634  user       python             2.39 GiB   114 buffers
  free         12.61 GiB

Model bllm-qwen3.5-2b/s100p/ctx4k
  model.hbm            1.79 GiB
  model_prefill.hbm    1.93 GiB
  visual.hbm           1.20 GiB
  all graphs           4.92 GiB
  -> the graphs fit
     only the .hbm sizes are counted: running also takes each graph's intermediate memory and BLLM's caches, several GiB for a large model — `--load` measures it
```

A graph's weights load as one allocation. On an S100 / S100P one allocation can be pieced
together from several regions, so a graph is limited only by the free total; on an S600 it
cannot, so no graph larger than the largest region loads at all — with its regions at their
`cpu_first` sizes (2 GiB each) Qwen3.5-4B's ~4 GiB decoder does not, as text or image+text,
and the tool says so. The verdict (fits / tight / does not fit, the last with exit code 1)
compares only the `.hbm` sizes, which is necessary, not sufficient: a graph also takes
intermediate memory when it first runs, and BLLM its caches, several GiB more for a large model
(the S600 Qwen3.5-4B package is 8.4 GiB of graphs and takes 18 GiB running). `--load` loads the
model and runs every graph once, and reports exactly what this process took, what is left and
which BPU runtime (bpurt, or libdnn for a file bpurt refuses) ran each file; a model that does
not fit fails there (exit code 1). It takes tens of seconds for a large model. `--json` prints
JSON.

**Watching it live: `bputop`.** Like `top` for the BPU: load per core with a history chart,
clock and governor, temperature, BPU memory, and the processes holding it (BPU memory, CPU,
host memory, whether they have the BPU open). It reads /proc and sysfs only — no hobot library,
nothing submitted — and is installed with bpurt, the BPU runtime BLLM and BCDL share. `bputop --once` prints one snapshot,
`--json` one as JSON; in the live view `s` changes the sort, `+` / `-` the interval, `q` quits.
The load is the driver's own figure, an average over about the last second.

Performance mode is set differently on each of the three boards:

- **RDK S100P**: write two registers, which is what D-Robotics' official
  `set_performance_mode.sh` does. It does **not** survive a reboot; set it once per boot, and
  read it back before you measure (`devmem 0x2b047000 32` should read `0x00000099`):

  ```bash
  sudo /usr/bin/busybox devmem 0x2b047000 32 0x99
  sudo /usr/bin/busybox devmem 0x2b047004 32 0x99
  ```

  These addresses are for the **S100P only**: the official script reads the board ID first
  and exits on any other board. Do not write them on an S100 or an S600.
- **RDK S600**: check the BPU clock governor, one per core; each should be `performance`.
  BLLM's S600 numbers were measured that way (all four cores at 1.5 GHz), and on the S600 we
  measured on (system software 5.1.0) that is how it comes up after a reboot:

  ```bash
  cat /sys/class/devfreq/*.bpu/governor
  # if any is not performance:
  for g in /sys/class/devfreq/*.bpu/governor; do echo performance | sudo tee $g; done
  ```

- **RDK S100**: the official script does nothing on it, and BLLM has not measured another way.

## 2. Official LLM 2.0 packages: unzip and load (S100P)

The LLM 2.0.0 SDK D-Robotics released in October 2026 ships each model as its own zip: one
`*_language_*.hbm`, one `*_embed_tokens.bin`, and for an image model a `*_vision_*.hbm`. There
are **no** tokenizer or config files — they are embedded in the language `.hbm`'s description,
which BLLM reads, so the unzipped directory loads as it is:

```bash
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/llm/2.0.0/s100_models/Qwen3-1.7B_w4.zip
unzip Qwen3-1.7B_w4.zip
```

```python
import bllm

llm = bllm.load("Qwen3-1.7B_w4/")                  # text package  -> NativeSession
print(llm.chat("Hello"))

vlm = bllm.load("Qwen3-VL-2B_w4/")                 # image package -> NativeVlmSession
print(vlm.chat("Describe this image.", images=["a.jpg"]))

txt = bllm.load("Qwen3-VL-2B_w4/", vision=False)   # its text tower alone
```

The first load reads the description (1–3 s) and writes `model.json`, `tokenizer.json` and
symlinks to the package files under `$BLLM_CACHE` (default `~/.cache/bllm/native/`); later
loads use that. C++ users get the same directory from the same tool (run it on the board — it
reads the `.hbm`):

```bash
bllm-make-model-dir official ~/models/qwen3-1.7b Qwen3-1.7B_w4/
```

The full package list is the SDK's `oellm_runtime_s100/model/resolve_model_s100.md`; downloads
follow `https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/llm/2.0.0/s100_models/<package>.zip`.
BLLM neither redistributes nor mirrors these packages — download them from D-Robotics.

**Verified one by one on S100P**: greedy output token-identical to the official `chat_demo`,
decode at 97% or more of the official speed.

| kind | packages |
|---|---|
| text | Qwen3-0.6B w8 · Qwen3-1.7B w4 · Qwen3-4B w4 · Qwen3-4B-Instruct-2507 w4 · Qwen3-4B-Thinking-2507 w4 · Qwen3-8B w4 · Qwen2.5-3B w4 · MiniCPM5-2B w4 · Phi-4-mini w8 |
| image + text | Qwen3-VL-2B / 4B / 8B w4 · Qwen2.5-VL-3B / 7B w4 |
| speech recognition | Qwen3-ASR-0.6B w8 · Qwen3-ASR-1.7B w8 (`bllm.load()` → `NativeAsrSession`) |

A speech recognition package adds an `*_audio_*.hbm` (the audio encoder). Its transcripts are
**not word-for-word the official runtime's**: the encoder is so sensitive that a 1-LSB change in
any single input value moves nearly every output value, and the two log-mel front ends differ
in the last bit of a handful of values. So its acceptance test is accuracy: on AISHELL-1
BLLM's character error rate is no higher than the official runtime's (3.92% vs 4.63% on
the clean set) — see the README's Speech section.

All of this matches the official runtime, but is worth knowing:

- **Thinking is off by default.** `llm.set_thinking(True)` turns it on (Qwen3, MiniCPM5); a
  thinking-only model (Thinking-2507) always thinks; models without a think mode (Qwen2.5,
  Phi-4, Instruct-2507) ignore the switch.
- **The default system prompt is the template's own** — none for most models, a fixed one for
  Qwen2.5 and Qwen2.5-VL. Override it with `bllm.load(..., system="...")`.
- **Images are stretched** to the vision tower's side (448×448, aspect ratio not kept). Image
  paths are decoded with Pillow when it is installed, pixel-identical to the official runtime;
  HxWx3 uint8 arrays work too.
- **ION `balanced` is enough up to 8B w4** — Qwen3-8B, Qwen3-VL-8B and Qwen2.5-VL-7B were all
  checked on it.
- **Not supported yet**: S600 packages (`nash-p`, fp16 I/O — refused with a clear error),
  speculative-decoding packages (`*_eagle3`, `*_dflash`), the whisper speech-recognition package, and video
  input to the official image models. There are no official S100 (nash-e) packages.

BLLM's own features work on official packages as on any other: GBNF grammars, logprobs,
prompt-cache snapshots, the OpenAI-compatible server.

## 3. What a 1.0 SDK release contains

The OE-LLM SDK splits a model across `model/` and `config/`:

```
oellm_runtime/
  model/
    Qwen2.5_1.5B_Instruct_1024.hbm     # a dense model is a single .hbm
    Qwen2.5_Omni_3B_Text.hbm           # Omni is THREE towers …
    Qwen2.5_Omni_3B_Visual.hbm
    Qwen2.5_Omni_3B_Audio.hbm
    embed_tokens.bin                   # … PLUS this. See the warning below.
  config/
    Qwen2.5_Omni_3B_config/
      tokenizer.json  mel_filters_t.txt  generation_config.json  special_tokens_map.json
```

> ⚠️ **`embed_tokens.bin` is required by Omni and easy to miss.** It is a separate 1.2 GB
> `wget` line in the official `resolve_model_nash-m.txt`, it sits in `model/`, and **its name
> does not mention Omni** — so downloading the three `*_Omni_3B_*.hbm` files looks like a
> complete set, and is not. Omni keeps its token-embedding table on the host (the BPU graph
> consumes embeddings, not token ids), so without this file the model cannot run at all.

## 4. Assemble a model directory

BLLM loads a **directory**: the payload plus a `model.json` manifest. Build it with
`bllm-make-model-dir` (ships with the `bllm` package; also `python -m bllm.make_model_dir`, or
`scripts/make_model_dir.py` in a source tree).

**Never hand-write `model.json`**: the tool resolves the stop tokens from the most
authoritative source in the config dir and prints which one it used. A guessed eos gives you a
model that never stops — Qwen2.5's vocabulary contains a literal `</s>` at id 128247 that is
*not* a stop token.

**Dense** (Qwen2.5 / DeepSeek-R1-Distill / InternLM2 / GLM-Edge / Phi-4-mini):

```bash
R=~/D-Robotics_LLM_S100_1.0.0_SDK/oellm_runtime    # wherever you unpacked the SDK

bllm-make-model-dir dense ~/models/qwen2.5-1.5b \
    --hbm       $R/model/Qwen2.5_1.5B_Instruct_1024.hbm \
    --tokenizer $R/config/Qwen2.5_1.5B_Instruct_config/tokenizer.json \
    --cache-len 1024
```

**Omni** (multimodal — every input below exists in the official release):

```bash
bllm-make-model-dir omni ~/models/qwen2.5-omni-3b \
    --hbm         $R/model/Qwen2.5_Omni_3B_Text.hbm \
    --visual      $R/model/Qwen2.5_Omni_3B_Visual.hbm \
    --audio       $R/model/Qwen2.5_Omni_3B_Audio.hbm \
    --embed       $R/model/embed_tokens.bin \
    --mel-filters $R/config/Qwen2.5_Omni_3B_config/mel_filters_t.txt \
    --tokenizer   $R/config/Qwen2.5_Omni_3B_config/tokenizer.json \
    --cache-len 2048
```

Drop `--audio` + `--mel-filters` for a vision-only Omni (they go together — the audio tower
needs its mel filter bank). The tool symlinks the payload by default, so the directory costs
nothing; pass `--copy` to make it self-contained.

**Qwen3.5 image-text** (hybrid text tower + vision tower): Qwen3.5 is image-text-to-text
upstream; a text-only package is just one compiled without its vision half. The same text
`.hbm` plus a vision tower makes the image-text package:

```bash
bllm-make-model-dir hybrid ~/models/qwen3.5-0.8b-vlm \
    --hbm       qwen35_0.8b_ctx4k.hbm \
    --embed     embed_fp16.bin \
    --tokenizer qwen35_tok/tokenizer.json \
    --visual    qwen35_visual_448.hbm \
    --mrope-section 11 11 10 --mrope-interleaved \
    --vision-patch 16 --vision-mean 0.5 --vision-std 0.5 \
    --cache-len 4096
```

The last four flags are **required and must not be copied from Omni**: none of them can be
read from the compiled `.hbm`, and a wrong value gives **correctly shaped garbage** that no
check catches:

| Flag | Qwen3.5 | Omni | If wrong |
|---|---|---|---|
| `--vision-patch` | **16** | 14 | patch geometry is wrong throughout |
| `--vision-mean/std` | **0.5** | CLIP constants | pixel normalization is off |
| `--mrope-section` | **11 11 10** | 16 24 24 | rope dimensions are split wrongly |
| `--mrope-interleaved` | **required** | absent | frequencies are laid out `[THWTHW…]`, not in contiguous sections |

The last one is the nastiest: with `t==h==w` the two layouts are **identical**, so text alone
works perfectly and positions only go wrong once an image is fed. The tool therefore requires
all four for hybrid + `--visual` and gives them no defaults.

PaddleOCR-VL is an `omni` package with a NaViT tower, which keeps each image's aspect ratio. The
ERNIE template is picked from the tokenizer, and eos from the checkpoint's
`generation_config.json`, so pass the checkpoint's own `tokenizer.json`:

```bash
bllm-make-model-dir omni ~/models/paddleocr-vl-1.8 \
    --hbm text.hbm --visual visual.hbm --embed embed_tokens.bin \
    --tokenizer PaddleOCR-VL-1.8/tokenizer.json \
    --vision-kind navit --pos-table pos_embed.bin \
    --vision-patch 14 --vision-mean 0.5 --vision-std 0.5 \
    --min-pixels 112896 --max-pixels 200704 --rope-theta 5e5 --cache-len 4096
```

`--pos-table`, `--vision-patch` and `--vision-mean/std` are required with `--vision-kind navit`.
`--max-pixels` above what the compiled bucket holds is lowered at load time.

## 5. Run it

```python
import bllm

llm = bllm.load("~/models/qwen2.5-1.5b")
print(llm.chat("Hello"))

vlm = bllm.load("~/models/qwen2.5-omni-3b")          # arch="omni" -> NativeVlmSession
for chunk in vlm.stream_chat("Describe this image.", ["bus.jpg"]):
    print(chunk, end="", flush=True)
```

A bare `.hbm` works too, with the manifest synthesized on the fly — dense models only:

```python
llm = bllm.load("Qwen2.5_1.5B.hbm", tokenizer_dir="Qwen2.5_1.5B_config/")
```

See [`examples/vlm_native.py`](../examples/vlm_native.py) for image / audio / video and live
camera-microphone streaming, and the [API reference](API.en.md).

## 6. Omni: the vision tower fixes your video budget

The official `Visual.hbm` is frozen at **448×448**, which costs **256 decoder tokens per
frame-pair**. Against Omni's 2048-slot KV window that is about **8 seconds of video at 2 fps** —
before the prompt, and before audio (another ~25 tokens/s). The KV window *is* the context:
overrunning it raises rather than silently dropping tokens, because evicting the oldest tokens
makes a full-attention model emit garbage.

`vlm.context_left` tracks the remaining budget. **Still images are unaffected** — one image is a
single 256-token charge.

A lower-resolution tower buys proportionally more video (`(size/14/2)²` tokens per frame-pair:
336→144, 224→64), but the resolution is baked in at export time, so changing it means
re-exporting the tower offline on an x86 host with the `leap_llm` toolchain — outside this
repo's runtime path, and the official release ships no alternative.

## 7. Notes that still bite

1. **eos is per-model.** `bllm-make-model-dir` resolves it (`generation_config.json` wins, then
   the tokenizer's declared specials), but if a model never stops and fills the context, the eos
   is what to check first. Phi-4 ends on `<|end|>`, GLM-Edge on `<|user|>`, Qwen on `<|im_end|>`.
2. **Reasoning models (Qwen3 / Qwen3.5) are verbose.** A single creative prompt can fill a
   1024-slot cache with `<think>…</think>`. Use a 4096 build, or `llm.set_thinking(False)` to
   prefill an empty `<think></think>` and answer directly.
3. **The chat template comes from `model.json`, not a `.jinja`.** The native runtime builds
   ChatML/Phi turns itself from the ids the tokenizer declares; the SDK's `.jinja` files are for
   the old OE-LLM runtime and are ignored here.
4. **Tokenizer format is not a constraint.** The native runtime reads modern `tokenizers` 0.20+
   `tokenizer.json` (pair-format merges + `ignore_merges`) as-is. The old requirement to
   downgrade one to 0.19.1 was a libxlm limitation and no longer applies.

## 8. PaddleOCR-VL: a downloaded package, one layout element per call

[ruisv/bllm-paddleocr-vl-1.8](https://huggingface.co/ruisv/bllm-paddleocr-vl-1.8) holds ready model
directories for the RDK S100P (`s100p/`), S100 (`s100/`) and S600 (`s600/ctx4k` with 4-core graphs,
`s600/ctx4k-1core` with 1-core ones). The S100P and S100 need ION `balanced`:

```bash
hf download ruisv/bllm-paddleocr-vl-1.8 --include "s100p/ctx4k/*" --local-dir bllm-paddleocr-vl-1.8
sudo bllm-bpu-mem bllm-paddleocr-vl-1.8/s100p/ctx4k --load      # 4.0 GiB on bpurt
#  s100/ctx4k: 4.0 GiB    s600/ctx4k: 2.0 GiB    s600/ctx4k-1core: 1.2 GiB
```

**On the S600, the 4-core build's graphs use 6 MiB of each core's on-chip L2 memory.** With
bpurt 0.3.1 or later they run on bpurt with nothing to set (decode 189–199 tok/s against libdnn's
162–170, 1.79 GiB of BPU memory against 2.01). With bpurt 0.3.0 BLLM falls back to libdnn, which
assigns no L2 memory unless told: `export HB_DNN_USER_DEFINED_L2M_SIZES=6:6:6:6` before the model
loads, or the first image fails with `L2 memory not enough`. bllm 0.13.0 needs the variable set by
hand there; later versions set it themselves when it is unset. The 1-core build needs neither,
and is about 0.1 s slower to the first token.

```python
ocr = bllm.load("bllm-paddleocr-vl-1.8/s100p/ctx4k")
ocr.chat("OCR:", images=["paragraph.png"], max_new=1024)
ocr.reset(); ocr.chat("Table Recognition:", images=["table.png"], max_new=2048)
```

- **One element per call.** The model recognises a crop — a paragraph, a table, a formula, a
  chart — with the task as the prompt (`OCR:`, `Table Recognition:`, `Formula Recognition:`,
  `Chart Recognition:`). A whole page needs a layout detector in front, as in PaddleOCR's own
  pipeline. `reset()` between crops: each is its own conversation.
- **The image keeps its aspect ratio** (HF's `smart_resize` and Pillow's bicubic, both exact),
  padded into the tower's 1024-patch size; a larger crop is scaled down to about 200 k pixels.
  `last_image_grid` says how many decoder tokens it took.
- **The tower costs the same per image whatever its size**, since it always runs at its compiled
  size: 0.58 s on an S100P, 0.10 s on an S600 with 4 cores, 0.22 s with 1. Decode is ~65 tok/s on
  an S100P and 150–170 on an S600, so a long table is mostly decode time.
- Tables come out in OTSL (`<fcel>`, `<lcel>`, `<ucel>`, `<xcel>`, `<ecel>`, `<nl>`), formulas in
  LaTeX, as from the original model.
