<!-- 中文；English: MODELS.en.md -->

# 在板上跑官方 `.hbm` 模型

把下载来的 D-Robotics 官方模型跑起来。**官方 LLM 2.0 的包（Qwen3、Qwen3-VL、Qwen2.5-VL、
MiniCPM5、Phi-4-mini 等）解压就能加载**，见第二节；1.0 SDK 的包（Qwen2.5、DeepSeek-R1-Distill、
InternLM2、**Qwen2.5-Omni**）以及我们同样方式发布的社区模型，要先拼成模型目录，见第三节起。
你下载的是成品包，这里不编译任何东西。

English: [MODELS.en.md](MODELS.en.md) · API 文档：[API.zh.md](API.zh.md)

## 一、一次性板上设置（不做会段错误）

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bllm

# 扩大 ION carveout，然后重启。模型权重活在 ION 里而不是进程 RSS,
# carveout 不够时运行时会在 alloc 处直接段错误 —— 这不是 BLLM 的 bug。
sudo /usr/hobot/bin/hb_switch_ion.sh balanced && sudo reboot   # S100P 上到 4B 都够（Qwen3.5-4B 要 2026-12 起的包）；S600 的 4B 和 7B 用 bpu_first
```

`balanced` 会保留约 7.5 GiB，所以 24 GB 的板子对 OS 只显示约 15.5 GiB —— 这是正常的。

Qwen3.5-4B 的 S100P 包从 2026-12 起把 decode 图和 prefill 图合成了一个文件，`balanced` 下能跑图文：
实测占 6.75 GiB，当时板上还跑着一套占用 BPU 内存的机器人软件，剩余 0.56 GiB。再加载别的模型就放不下了，
那种情况用 `bpu_first`。之前的两文件版在 `balanced` 下加载不了。
把 carveout 切回去再重启即可回收。

**放不放得下，用 `bllm-bpu-mem` 看。** BPU 只能用这几块 ION 区域，系统内存剩得再多也用不上。
工具从设备树读出这几块区域，再从内核读出每个进程占了多少（每块 BPU 缓冲都是一块 ION 缓冲，
内核按进程列着）；不做任何分配，所以瞬间完成，也不会妨碍别的进程。用 sudo 运行才能数到所有
进程，普通用户只看得到自己的：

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

一张图的权重是一次性整块分配的。S100 / S100P 上一次分配可以由几块区域拼成，所以一张图只受
空闲总量限制；S600 上不行，大于最大那块区域的图根本加载不了 —— ION 为 `cpu_first` 大小（每块
2 GiB）时，Qwen3.5-4B 约 4 GiB 的 decoder 文本、图文都加载不了，工具会直接这样告诉你。结论
（放得下 / 偏紧 / 放不下，最后一种退出码为 1）只比较了 `.hbm` 的大小，是必要条件、不是充分条件：
图第一次运行时还要分配中间内存，BLLM 还有自己的缓存，大模型会多出好几 GiB（S600 的 Qwen3.5-4B
包各图共 8.4 GiB，跑起来占 18 GiB）。加 `--load` 会真的加载模型、把每张图跑一遍，报告这个进程
实际占了多少、还剩多少，以及每个文件跑在哪个 BPU 运行时上（bpurt，或 bpurt 拒绝的文件用 libdnn）；
放不下就会在这一步失败（退出码 1）。大模型要几十秒。`--json` 输出 JSON。

**实时看：`bputop`。** BPU 版的 `top`：每个核的负载和历史曲线、频率与调频策略、温度、BPU 内存，
以及占着它的进程（BPU 内存、CPU、主机内存、是否打开了 BPU）。只读 /proc 和 sysfs —— 不依赖
hobot 库，也不提交任何任务 —— 随 BLLM 与 BCDL 共用的 BPU 运行时 bpurt 安装。`bputop --once` 打印一次快照，`--json` 输出 JSON；
实时界面里 `s` 切换排序，`+` / `-` 调刷新间隔，`q` 退出。负载是驱动自己统计的，约为最近一秒的平均。

性能模式按板子设，三块板做法不同：

- **RDK S100P**：写两个寄存器，和 D-Robotics 官方的 `set_performance_mode.sh` 做的一样。
  **不跨重启保持**，每次开机后设一遍；测速前读回确认（`devmem 0x2b047000 32` 应读出 `0x00000099`）：

  ```bash
  sudo /usr/bin/busybox devmem 0x2b047000 32 0x99
  sudo /usr/bin/busybox devmem 0x2b047004 32 0x99
  ```

  这两个地址**只适用于 S100P**：官方脚本先读板子 ID，不是 S100P 就直接退出。不要在 S100 或
  S600 上写。
- **RDK S600**：看 BPU 的调频策略，每个核一项，都应是 `performance`。BLLM 在 S600 上的实测数字
  就是在这个状态下测的（4 个核都在 1.5 GHz）；在我们测的那台 S600（系统 5.1.0）上，重启后默认
  就是这样：

  ```bash
  cat /sys/class/devfreq/*.bpu/governor
  # 有不是 performance 的：
  for g in /sys/class/devfreq/*.bpu/governor; do echo performance | sudo tee $g; done
  ```

- **RDK S100**：官方脚本在它上面什么都不做，BLLM 也没有实测过别的做法。

## 二、官方 LLM 2.0 包：解压即用（S100P）

D-Robotics 2026-10 发布的 LLM 2.0.0 SDK 把每个模型做成一个独立的 zip：一个
`*_language_*.hbm`、一张 `*_embed_tokens.bin`，图文模型再加一个 `*_vision_*.hbm`。包里
**没有** tokenizer 和配置文件——它们都嵌在 language `.hbm` 的描述里。BLLM 直接读这份描述，
所以解压出来的目录本身就能加载：

```bash
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/llm/2.0.0/s100_models/Qwen3-1.7B_w4.zip
unzip Qwen3-1.7B_w4.zip
```

```python
import bllm

llm = bllm.load("Qwen3-1.7B_w4/")                  # 文本包 → NativeSession
print(llm.chat("你好"))

vlm = bllm.load("Qwen3-VL-2B_w4/")                 # 图文包 → NativeVlmSession
print(vlm.chat("描述这张图片。", images=["a.jpg"]))

txt = bllm.load("Qwen3-VL-2B_w4/", vision=False)   # 只加载文本塔
```

第一次加载会读一遍描述（1–3 秒），在 `$BLLM_CACHE`（默认 `~/.cache/bllm/native/`）下生成
`model.json`、`tokenizer.json` 和指向原文件的软链；之后再加载直接用缓存。C++ 用户用同一个
工具生成目录（要在板上跑，因为它读 `.hbm`）：

```bash
bllm-make-model-dir official ~/models/qwen3-1.7b Qwen3-1.7B_w4/
```

完整的包列表在 SDK 的 `oellm_runtime_s100/model/resolve_model_s100.md` 里，下载地址的格式是
`https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/llm/2.0.0/s100_models/<包名>.zip`。
BLLM 不转发、也不镜像这些包，请从官方地址下载。

**在 S100P 上逐个验证过**：贪心解码与官方 `chat_demo` 逐 token 相同，解码速度在官方的 97% 以上。

| 类别 | 包 |
|---|---|
| 文本 | Qwen3-0.6B w8 · Qwen3-1.7B w4 · Qwen3-4B w4 · Qwen3-4B-Instruct-2507 w4 · Qwen3-4B-Thinking-2507 w4 · Qwen3-8B w4 · Qwen2.5-3B w4 · MiniCPM5-2B w4 · Phi-4-mini w8 |
| 图文 | Qwen3-VL-2B / 4B / 8B w4 · Qwen2.5-VL-3B / 7B w4 |
| 语音识别 | Qwen3-ASR-0.6B w8 · Qwen3-ASR-1.7B w8（`bllm.load()` → `NativeAsrSession`） |

语音识别包另有一个 `*_audio_*.hbm`（音频编码器）。它的转写**不与官方逐字相同**：这个编码器对输入极其敏感，
任意一个输入值差 1 LSB 几乎所有输出都会变，而送进去的 log-mel 两边只差在个别值的最后一位上。所以它的验收
标准是准确率：AISHELL-1 上 BLLM 的字错率不高于官方运行时（干净集 3.92% 对 4.63%），见 README 的"语音"一节。

这些行为都和官方运行时一致，但值得知道：

- **思考默认关闭。** `llm.set_thinking(True)` 打开（Qwen3、MiniCPM5）；只会思考的模型
  （Thinking-2507）总是思考；没有思考模式的模型（Qwen2.5、Phi-4、Instruct-2507）开关不起作用。
- **默认 system 用模板自带的。** 大多数模型没有，Qwen2.5 和 Qwen2.5-VL 有一句固定的。
  用 `bllm.load(..., system="...")` 覆盖。
- **图片直接拉伸**到视觉塔的边长（448×448，不保持宽高比）。图片路径用 Pillow 解码（装了的话），
  像素与官方逐位一致；也可以直接传 HxWx3 的 uint8 数组。
- **ION 用 `balanced` 就够跑到 8B w4**：Qwen3-8B、Qwen3-VL-8B、Qwen2.5-VL-7B 都在这一档上验证过。
- **还不支持**：S600 的包（`nash-p`，输入输出是 fp16，加载时会明确报错）、投机解码包
  （`*_eagle3`、`*_dflash`）、whisper 语音识别包、官方图文模型的视频输入。官方没有发布 S100（nash-e）的包。

BLLM 自己的功能在官方包上照常可用：GBNF 语法约束、logprobs、提示缓存快照、OpenAI 兼容服务。

## 三、1.0 SDK 的官方包里有什么

OE-LLM SDK 把一个模型拆在 `model/` 和 `config/` 两处：

```
oellm_runtime/
  model/
    Qwen2.5_1.5B_Instruct_1024.hbm     # 稠密模型就是单个 .hbm
    Qwen2.5_Omni_3B_Text.hbm           # Omni 是三个塔 ……
    Qwen2.5_Omni_3B_Visual.hbm
    Qwen2.5_Omni_3B_Audio.hbm
    embed_tokens.bin                   # …… 外加这个。见下方警告。
  config/
    Qwen2.5_Omni_3B_config/
      tokenizer.json  mel_filters_t.txt  generation_config.json  special_tokens_map.json
```

> ⚠️ **`embed_tokens.bin` 是 Omni 必需的，且极易漏下。** 它在官方 `resolve_model_nash-m.txt`
> 里是单独一行 1.2 GB 的 `wget`，躺在 `model/` 下，而且**文件名不带 Omni 字样** —— 只下三个
> `*_Omni_3B_*.hbm` 看着像下全了，其实并没有。Omni 把词嵌入表放在宿主侧（BPU 图吃的是
> embedding 而不是 token id），缺了它模型根本跑不起来。

## 四、拼出模型目录

BLLM 加载的是一个**目录**：模型文件 + 一份 `model.json` 清单。用 `bllm-make-model-dir` 生成
（随 `bllm` 包装好，也可以 `python -m bllm.make_model_dir`；源码树里是 `scripts/make_model_dir.py`）。

**别手写 `model.json`**：该工具会按权威性从 config 目录里解析停止符并打印用了哪个来源。
猜错 eos 的下场是模型永不停 —— Qwen2.5 的词表里就有一个 id 128247 的字面量 `</s>`，它**不是**停止符。

**稠密模型**（Qwen2.5 / DeepSeek-R1-Distill / InternLM2 / GLM-Edge / Phi-4-mini）：

```bash
R=~/D-Robotics_LLM_S100_1.0.0_SDK/oellm_runtime    # 你解压 SDK 的位置

bllm-make-model-dir dense ~/models/qwen2.5-1.5b \
    --hbm       $R/model/Qwen2.5_1.5B_Instruct_1024.hbm \
    --tokenizer $R/config/Qwen2.5_1.5B_Instruct_config/tokenizer.json \
    --cache-len 1024
```

**Omni**（多模态 —— 下面每个输入官方包里都有）：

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

只要视觉不要音频，就同时去掉 `--audio` 和 `--mel-filters`（这俩必须成对 —— 音频塔需要它的
mel 滤波器组）。工具默认用符号链接，所以目录几乎不占空间；想要自包含就加 `--copy`。

**Qwen3.5 图文**（hybrid 文本塔 + 视觉塔）：Qwen3.5 官方就是 image-text-to-text，
纯文本的包只是编译时把视觉半边丢掉了。同一个文本 `.hbm` 配上视觉塔就是图文包：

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

后四个参数**必填、且不能照抄 Omni**，因为编译好的 `.hbm` 里看不出这些，配错只会得到
**形状正确的垃圾**，没有任何检查能拦住：

| 参数 | Qwen3.5 | Omni | 配错的后果 |
|---|---|---|---|
| `--vision-patch` | **16** | 14 | 切块几何全错 |
| `--vision-mean/std` | **0.5** | CLIP 常数 | 像素归一化偏移 |
| `--mrope-section` | **11 11 10** | 16 24 24 | rope 维度分配错 |
| `--mrope-interleaved` | **必须加** | 不加 | 频率布局是 `[THWTHW…]` 而非连续分段 |

最后一条最阴：`t==h==w` 时两种布局**完全等价**，所以纯文本一切正常，只有喂进图像之后
位置才开始错。工具因此对 hybrid + `--visual` 强制要求这四个参数，不给默认值。

PaddleOCR-VL 是带 NaViT 视觉塔的 `omni` 包，每张图保持宽高比。ERNIE 模板按 tokenizer 选出，eos 取自
权重目录里的 `generation_config.json`，所以要传权重目录自带的 `tokenizer.json`：

```bash
bllm-make-model-dir omni ~/models/paddleocr-vl-1.8 \
    --hbm text.hbm --visual visual.hbm --embed embed_tokens.bin \
    --tokenizer PaddleOCR-VL-1.8/tokenizer.json \
    --vision-kind navit --pos-table pos_embed.bin \
    --vision-patch 14 --vision-mean 0.5 --vision-std 0.5 \
    --min-pixels 112896 --max-pixels 200704 --rope-theta 5e5 --cache-len 4096
```

用 `--vision-kind navit` 时 `--pos-table`、`--vision-patch`、`--vision-mean/std` 必填。`--max-pixels`
超过编译分档能容纳的大小时，加载时会自动调低。

## 五、跑起来

```python
import bllm

llm = bllm.load("~/models/qwen2.5-1.5b")
print(llm.chat("你好"))

# load() 按包里有没有 visual 塔路由，omni 与 hybrid 图文包都走 NativeVlmSession
vlm = bllm.load("~/models/qwen2.5-omni-3b")
for chunk in vlm.stream_chat("描述这张图片。", ["bus.jpg"]):
    print(chunk, end="", flush=True)
```

裸 `.hbm` 也能直接吃（清单自动合成），但仅限稠密模型：

```python
llm = bllm.load("Qwen2.5_1.5B.hbm", tokenizer_dir="Qwen2.5_1.5B_config/")
```

图像 / 音频 / 视频与相机-麦克风实时流的完整用法见
[`examples/vlm_native.py`](../examples/vlm_native.py) 与 [API 文档](API.zh.md)。

## 六、Omni：视觉塔决定了你的视频预算

官方 `Visual.hbm` 固定在 **448×448**，代价是**每 frame-pair 256 个解码 token**。对上 Omni
2048 的 KV 窗口，也就是 **2 fps 下约 8 秒视频** —— 这还没算 prompt，也没算音频（另收约 25 token/s）。
KV 窗口**就是**上下文：越界会抛异常而不是静默丢弃，因为丢掉最早的 token 会让这种全注意力模型输出乱码。

`vlm.context_left` 跟踪剩余额度。**单张图片不受影响** —— 一张图就是一次 256 token 的开销。

更低分辨率的塔能换来成比例的视频时长（每 frame-pair `(size/14/2)²` 个 token：336→144、224→64），
但分辨率在导出时就已烤死，换塔意味着要在 x86 上用 `leap_llm` 工具链离线重新导出 —— 不在本仓运行时
范围内，官方也没有发布别的塔。

## 七、仍然会咬人的点

1. **eos 是每个模型不同的。** `bllm-make-model-dir` 会解析它（`generation_config.json` 优先，
   其次是 tokenizer 声明的 special token），但如果某个模型永不停、把上下文填满，第一个该查的就是 eos。
   Phi-4 停在 `<|end|>`，GLM-Edge 停在 `<|user|>`，Qwen 停在 `<|im_end|>`。
2. **推理型模型（Qwen3 / Qwen3.5）很啰嗦。** 一条创意 prompt 就能用 `<think>…</think>` 填满
   1024 的缓存。用 4096 的构建，或 `llm.set_thinking(False)` 预填空 `<think></think>` 直接作答。
3. **对话模板来自 `model.json`，不是 `.jinja`。** 原生运行时按 tokenizer 声明的 id 自己拼
   ChatML / Phi 轮次；SDK 里的 `.jinja` 是给旧 OE-LLM 运行时用的，这里会被忽略。
4. **tokenizer 格式不是约束。** 原生运行时直接读现代 `tokenizers` 0.20+ 的 `tokenizer.json`
   （pair-format merges + `ignore_merges`）。过去那条"必须降级到 0.19.1"是 libxlm 的限制，已不适用。

## 八、PaddleOCR-VL：下载即用，每次识别一个版面元素

[ruisv/bllm-paddleocr-vl-1.8](https://huggingface.co/ruisv/bllm-paddleocr-vl-1.8) 里是现成的模型目录：
RDK S100P 用 `s100p/`，S100 用 `s100/`，S600 用 `s600/ctx4k`（4 核图）或 `s600/ctx4k-1core`（单核图）。
S100P 和 S100 要 ION `balanced`：

```bash
hf download ruisv/bllm-paddleocr-vl-1.8 --include "s100p/ctx4k/*" --local-dir bllm-paddleocr-vl-1.8
sudo bllm-bpu-mem bllm-paddleocr-vl-1.8/s100p/ctx4k --load      # bpurt 上 4.0 GiB
#  s100/ctx4k：4.0 GiB    s600/ctx4k：2.0 GiB    s600/ctx4k-1core：1.2 GiB
```

**S600 的 4 核版的图用了每个核 6 MiB 的片上 L2 内存。**bpurt 0.3.1 起直接在 bpurt 上跑，什么都不用设
（decode 189–199 tok/s，libdnn 是 162–170；BPU 内存 1.79 GiB，libdnn 是 2.01）。bpurt 0.3.0 时 BLLM 退回
libdnn，而 libdnn 不设就不分 L2 内存：加载前要 `export HB_DNN_USER_DEFINED_L2M_SIZES=6:6:6:6`，否则第一张图
就报 `L2 memory not enough`。这种情况下 bllm 0.13.0 要手动设；之后的版本在它没设时会自己设。单核版两样都
不需要，首字慢约 0.1 s。

```python
ocr = bllm.load("bllm-paddleocr-vl-1.8/s100p/ctx4k")
ocr.chat("OCR:", images=["paragraph.png"], max_new=1024)
ocr.reset(); ocr.chat("Table Recognition:", images=["table.png"], max_new=2048)
```

- **每次一个元素。**模型识别的是一块裁图——一段文字、一张表、一个公式、一个图表——任务写在提示词里
  （`OCR:`、`Table Recognition:`、`Formula Recognition:`、`Chart Recognition:`）。整页要在前面接版面检测，
  和 PaddleOCR 自己的流水线一样。裁图之间 `reset()`：每块是一段独立的对话。
- **图片保持宽高比**（HF 的 `smart_resize` 和 Pillow 双三次插值，都逐位一致），补齐到视觉塔的 1024 patch；
  更大的裁图缩小到约 20 万像素。`last_image_grid` 报告它占了多少解码器 token。
- **视觉塔每张图耗时相同，与图大小无关**，因为总是按编译尺寸跑：S100P 上 0.58 s，S600 4 核 0.10 s、单核 0.22 s。
  解码 S100P 约 65 tok/s，S600 150–170 tok/s，所以长表格的时间主要在解码。
- 表格输出为 OTSL（`<fcel>`、`<lcel>`、`<ucel>`、`<xcel>`、`<ecel>`、`<nl>`），公式为 LaTeX，与原模型一致。
