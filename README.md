<!-- 中文为默认文档；English: README.en.md -->

# BLLM — RDK BPU 端侧大模型框架

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![C++](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/python-3.9%E2%80%933.14-3776AB.svg)](python/CMakeLists.txt)
[![Platform](https://img.shields.io/badge/platform-RDK%20S100%20%2F%20S100P%20%2F%20S600%20(aarch64)-0A7BBB.svg)](#快速上手)
[![Version](https://img.shields.io/badge/version-0.13.0-informational.svg)](CHANGELOG.zh.md)

**简体中文** | [English](README.en.md)

> ### 几分钟在板子上跑起一个端侧大模型。
> 统一的 C++ / Python 会话式 API：对话、流式、多模态、结构化输出、OpenAI 服务，
> 全部落在板载 BPU 上。**跑在官方通用运行时之上，不需要额外的大模型 SDK。**

```python
import bllm

llm = bllm.load("~/models/qwen3.5-2b")           # 一个目录 = 一个模型
for chunk in llm.stream_chat("用一句话介绍北京"):
    print(chunk, end="", flush=True)
```

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bllm
```

它是视觉框架 [**bcdl**](https://github.com/ruisv/bcdl)（RDK BPU 视觉推理）的大模型姊妹库，
两者共享同一块 BPU 并可协同调度。

<p align="center">
  <img src="docs/demo.gif" width="760" alt="Qwen3.5-2B VLM 图文对话在 RDK S100P BPU 上流式生成，含多轮上下文记忆"><br>
  <em>Qwen3.5-2B VLM（图文，混合 SSM + 自建视觉塔，ctx4k）在 RDK S100P BPU 上原生流式对话，中英双语，第二轮不重新给图也能准确数出遥控器数量</em>
</p>

**导航：**
[为什么用](#为什么用-bllm) ·
[具身策略（VLA）](#具身策略π05-跑在-bpu-上) ·
[与官方运行时的关系](#与官方运行时的关系) ·
[架构](#架构) ·
[快速上手](#快速上手) ·
[能做什么](#能做什么) ·
[服务化部署](#服务化部署openai-兼容-http) ·
[多模态](#多模态) ·
[与视觉共享 BPU](#与视觉流水线共享-bpu) ·
[性能](#性能) ·
[支持的模型](#支持的模型) ·
[能力清单](#能力清单) ·
[从源码构建](#从源码构建) ·
[社区交流](#社区交流)

## 为什么用 BLLM

端侧跑大模型，难的不是"推理一次"，而是：模型目录怎么组织、停止符从哪来、
ChatML 模板怎么拼、KV / SSM 缓存怎么管、多轮怎么不越界、采样怎么可复现、
输出的 JSON 怎么保证能解析、要对外提供服务怎么办、和视觉任务抢 BPU 怎么办。
BLLM 把这些做成默认行为。

- **✅ 一行加载** —— `bllm.load(dir)`：自动识别模型类型、发现对话模板、按权威性
  解析停止符（猜错 eos 的下场是模型**永不停止**），裸 `.hbm` 也能直接吃。
- **✅ 一行安装** —— 预编译 conda 包（Python 3.9–3.14），板上不需要编译。
- **✅ 统一的会话 API** —— 对话 / 流式 / 多轮 / 采样 / 多模态用同一套接口，
  C++ 与 Python 对等；换模型不换代码。
- **✅ 结构化输出是保证，不是请求** —— GBNF 语法约束 + JSON Schema → 语法，
  **解码期**就只允许仍能满足语法的 token，所以 `json.loads()` 不会失败。
- **✅ 开箱即用的服务化** —— OpenAI 兼容 HTTP（流式 + 非流式）+ Docker 镜像 +
  对话前缀缓存（板上实测 31.6s → 1.3s，约 25×）；工具调用（`tool_calls`）和思考内容
  （`reasoning_content`）按模型自己的对话模板渲染与解析。
- **✅ 官方包解压即用，官方没发的也能跑** —— 官方 LLM 2.0 的 S100P 包（Qwen3、Qwen3-VL、
  Qwen2.5-VL、MiniCPM5、Phi-4-mini）`bllm.load()` 直接加载，输出与官方运行时**逐 token 相同**；
  **Qwen3-ASR 语音识别包**同样解压即用，字错率比官方还低（AISHELL-1 3.92% 对 4.63%，[语音](#语音说给-qwen35-听)）；
  官方只为 S600 发了 Qwen3.5，BLLM 在 S100 / S100P 上把 Qwen3.5 混合 Gated-DeltaNet/SSM
  严格 100% 落 BPU，另有 GLM-Edge。
- **✅ 能和视觉共存** —— 单 BPU 核上把 LLM 优先级压低，同驻检测器的 p99 从 41 ms
  降到 **2.95 ms**，不是"各跑各的然后互相拖死"。
- **✅ 不止于对话：具身策略也在 BPU 上** —— π0.5 与 SmolVLA 两个视觉-语言-动作模型
  一行加载，板上成绩与 x86 参考持平（下一节）。**官方 2.0 的 VLA 包只有 S600 版。**

## 具身策略：π0.5 跑在 BPU 上

端侧大模型不只是聊天。BLLM 把 π0.5 这类**视觉-语言-动作（VLA）模型**整条搬到了
BPU 上——S100P 上的官方大模型运行时没有这一类能力（官方 2.0 只发了 S600 版），而它
正是把板子从"能问答"推到"能动手"的关键一步。

<div align="center">
  <img src="docs/pi05_libero_grid.gif" width="760" alt="π0.5 在 RDK S100P BPU 上完成 libero_spatial 全部十个任务的回放"><br>
  <sub>libero_spatial 板上 <b>99/100</b>，与 x86 参考持平（99/100）；<b>1016 ms/动作块</b>，全程在 BPU</sub>
</div>

```python
import bllm

policy = bllm.load_policy("~/models/pi05-libero-224-s100p")
actions = policy.act(scene_rgb, wrist_rgb, "pick up the black bowl")  # 10×7 动作块
```

两帧相机图 + 一句英文指令 → 10×7 末端 delta 动作块。三张图（4.57 GB）同时常驻，
**进程 RSS 仅 16 MB**（权重在 BPU/ION）、**推理时只占 6 核里约 1.3 核**——CPU 留给
感知与控制。模型包自带 tokenizer / embedding 表 / 动作分位数，运行时不依赖 openpi。

三个 suite 板上成绩：`libero_spatial` **99/100**（x86 参考 99/100）、`libero_goal`
97/100、`libero_object` 95/100。其中 spatial 那一行是**用模型包本身**（`bllm.load_policy()`
直连 openpi harness、不经它的任何 transform）打的分——也就是你装上以后会走的同一条路径。
另两个 suite 的回放与板上实测数据见 [π0.5 文档](docs/PI05.zh.md)。

**📦 [ruisv/bllm-pi05-libero-224-s100p](https://huggingface.co/ruisv/bllm-pi05-libero-224-s100p)** —
下载即可 `bllm.load_policy()`（5.3 GB，三张 `.hbm` + embedding 表 + tokenizer + 清单）。

### SmolVLA —— 同一套 API，S100P 和 S600 都跑

[LeRobot](https://github.com/huggingface/lerobot) 的 SmolVLA 是第二个搬上来的 VLA，
也是**第一个同时给两块板出货**的模型。它比 π0.5 小得多，一个动作块给 **50 步**动作。

```python
policy = bllm.load_policy("~/models/smolvla-libero-512-s100p")   # 或 ...-s600
actions = policy.act(scene_rgb, wrist_rgb, "pick up the black bowl",
                     state=eef_state)                            # 50×7 动作块
```

| | S100P | S600 | 参考（RTX 4090） |
|---|---:|---:|---:|
| libero_spatial | 68 | 71 | 73 |
| libero_object | 76 | 75 | 72 |
| libero_goal | 79 | 81 | 79 |
| libero_10 | 51 | 54 | 48 |
| **四 suite 合计 / 400** | **274** | **281** | **272** |
| 每动作块 | **562 ms** | **159 ms** | 500 ms |
| 三图常驻 | 1.43 GB | 0.43 GB | — |

出货包默认 **4 步去噪**（参考是 10 步）——expert 图按步运行，这是唯一不用重编译的
延迟杠杆。跨三组配对、共 300 集实测：

| suite / 板 | 10 步 | 4 步 |
|---|---:|---:|
| libero_spatial · S100P | 70 | 68 |
| libero_spatial · S600 | 71 | **71** |
| libero_object · S100P | 76 | **76** |
| 合计 | 217 | **215** |

两组逐位相同，合计差 2 集。要参考调度就 `--steps 10` 重新打包。

十二个评测全部用**同一套 harness**（同环境、同初始状态、同种子、同协议，只换算 chunk
的那一侧）。400 集里板子比参考 +2 和 +9，且**方向随 suite 摇摆**——系统性移植损失会让
四个 suite 同向掉。逐任务分布也共享：`libero_goal` 的 task 6 三边都是 5，`libero_10`
的 task 0 三边都是 1。

`libero_10` 整体只有 48–54（其他 suite 是 68–81），**参考也最低**——那是这个
checkpoint 对长程双段任务的性质，不是板子的问题。只跑板子不跑参考的话，这个 51 会
被读成"移植在长程任务上崩了"。

与 π0.5 的一个实质差别：**SmolVLA 真读本体感**，`state` 会被投影成 prefix token，
不传等于换了个观测（实测差 2.0，整整一格夹爪）。

S600 的包**按图混用 BPU 核数**：视觉塔 4 核（59.0 → 29.8 ms/相机，1.98×），
prefix 与 expert 单核。引擎从每张图自己的编译核数绑定，所以一个包里可以混。
输出与全单核**逐位相同**——多核改调度不改算术。

**📦 [ruisv/bllm-smolvla-libero-512](https://huggingface.co/ruisv/bllm-smolvla-libero-512)** —
一个仓两块板（`s100p/` 与 `s600/`）。转换管线完整开源在
[bllm-model-zoo](https://github.com/ruisv/bllm-model-zoo/tree/main/models/smolvla-libero/convert)，
Hub 上约 100 个 SmolVLA 微调架构相同，换个 `--ckpt` 就能转自己的。

## 与官方运行时的关系

BLLM 在同一块 BPU 上跑同样编译好的 `.hbm`，走的是自己的 BPU 运行时 **bpurt**：`.hbm` 自己解析、
BPU 任务自己生成、BPU 段之间的 CPU 节点自己算，只经过板子的驱动库（`libbpu`）。官方发布的 `.hbm`
同样可以直接吃——官方 LLM 2.0 的 S100P 包解压即可加载，输出与官方运行时逐 token 相同。bpurt
不支持的文件改由官方运行时（`hbDNN` / `hbUCP`）跑，`BLLM_RUNTIME=dnn` 则全部交给它；两条路输出的
token 相同。下表比较的是**抽象层次与定位**，不是优劣（对照的是官方 LLM 2.0.0 的 S100 SDK）：

| | 官方 OE-LLM 2.0 运行时 | BLLM |
|---|---|---|
| 形态 | 闭源运行时库 + 示例程序 | 开源框架，跑在自己的 BPU 运行时（bpurt）上，通用 hbDNN / hbUCP 兜底，**无需额外大模型 SDK** |
| 接口 | C++ API | C++17 库 + Python 绑定，任务式会话 API |
| 加载模型 | 按 JSON 配置组织路径 | `bllm.load(dir)` 一行，官方 2.0 包解压即用；`bllm-make-model-dir` 生成清单 |
| 模型覆盖 | 官方发布的 `.hbm`；Qwen3.5 与 VLA 只有 S600 版 | 官方 S100P 的 2.0 包（含 Qwen3-ASR）与 1.0 的 Qwen2.5-Omni，**加上** S100 / S100P 上的 Qwen3.5 混合 SSM、GLM-Edge，以及 S600 上我们自己转换的 Qwen3.5-4B 图文包（[下载](#2-拿一个模型一分钟)） |
| 会话 | 对话模板、多轮历史、前缀复用 | 内置 C++ tokenizer、ChatML / Phi 模板、多轮、流式、提示缓存快照 |
| 生成控制 | 采样参数（top-k / top-p / 温度 / 重复惩罚） | 全套采样 + `logit_bias` + `logprobs` + GBNF 语法约束 / JSON Schema |
| 服务化 | 示例级 OpenAI 服务（含 tool calls） | OpenAI 兼容 HTTP + 工具调用 / `reasoning_content`（按模型自身模板）+ Docker + 前缀缓存 + `/metrics` |
| 与视觉共存 | 按核分配 | BPU 优先级 / 时间片控制，与 [bcdl](https://github.com/ruisv/bcdl) 协同 |
| 具身策略（VLA） | 仅 S600 | S100P 与 S600 都能跑 π0.5 / SmolVLA，一行加载出动作块（[上一节](#具身策略π05-跑在-bpu-上)） |

一句话：**官方运行时证明了 BPU 能跑大模型；BLLM 让你几分钟内把它做成产品。**

## 架构

```
              你的应用 / OpenAI 兼容客户端
                          ↓
   ┌───────────────────────────────────────────────┐
   │  BLLM                                          │
   │  会话与模板 · 采样与语法约束 · KV/SSM 缓存      │
   │  视觉塔与多模态 · 前缀缓存 · HTTP 服务          │
   └───────────────────────────────────────────────┘
                          ↓
     bpurt（BLLM 与 BCDL 共用的 BPU 运行时） · hbDNN / hbUCP（官方，
                                   跑 bpurt 拒绝的文件）
                          ↓
            libbpu —— 板子的 BPU 驱动库
                          ↓
                     BPU "Nash"
```

自建的原生推理引擎：解码循环、KV / SSM 缓存、采样器、tokenizer 都在 BLLM 里，
下面的图运行时也是自己的：bpurt 自己读 `.hbm`，板子上只用到驱动库 —— 和视觉栈用的是同一个驱动，
所以两者可以同板共存、互相调度。每个已加载的文件跑在哪个运行时上，`bllm.runtime_info()["models"]`
会列出来。

## 快速上手

### 1. 装（一分钟）

板上（aarch64，conda 环境）直接从我们的 conda 源安装：

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bllm
```

装上 `bllm`（Python 绑定）、`libbllm`（C++ 库 + 头文件 + cmake 配置）、`tokenizers-cpp`
（分词）和 `bpurt`（BPU 运行时，带 `bputop`）。D-Robotics hobot 运行时**不在包里**：BLLM 链接的是
板子系统镜像自带的那一份（`/usr/hobot/lib`），所以运行时永远与板子的固件和 BPU 匹配，同一个包在
S100 / S100P / S600 上通用。

> hobot 运行时（`libdnn`、`libhbucp`、`libhbrt4`…）和它依赖的设备平台库（`libbpu`、
> `libhbmem`…）都随 RDK 系统镜像提供，必须与板子的固件版本一致，所以刻意不随包分发。
> 0.9.0 之前的包依赖 `hobot-dnn`，带了一份 S100 SDK 的运行时，它会挡住板上的那份；从旧版本
> 升级时 conda 会把 `hobot-dnn` 一并移除。想确认实际加载的是哪一份，运行
> `python -c "import bllm; print(bllm.runtime_info())"`，`dnn_library` 应当位于 `/usr/hobot/lib` 下；
> `models` 列出每个已加载的 `.hbm` 和跑它的运行时。

还需要**一次性**把 ION carveout 调大，然后重启 —— 模型权重活在 ION 里而不是进程 RSS，
carveout 不够时运行时会在 alloc 处直接**段错误**：

```bash
sudo /usr/hobot/bin/hb_switch_ion.sh balanced && sudo reboot   # S100P 上到 4B 都够（Qwen3.5-4B 要 2026-12 起的包）；S600 的 4B 和 7B 用 bpu_first
```

拿不准放不放得下，就运行 `bllm-bpu-mem <模型目录>`：它读出现在空闲的 BPU 内存（不做分配，用 sudo
才能数到所有进程），再拿模型的每张图去比；加 `--load` 会真的加载模型跑一遍，量出包括中间内存在内的
实际占用。`bputop`（随 bpurt 安装）像 `top` 一样实时显示 BPU 负载、内存和在用它的进程（见
[`docs/MODELS.zh.md`](docs/MODELS.zh.md)）。

性能模式按板子设：S100P 写两个寄存器、每次开机一遍，S600 确认 BPU 调频策略是 `performance`（见 [`docs/MODELS.zh.md`](docs/MODELS.zh.md)）。

### 2. 拿一个模型（一分钟）

最快的一条：**下载我们编译好、可直接 `bllm.load()` 的模型包**。Qwen3.5 图文（VLM）发布在
Hugging Face，附带完整验收数据的 model card；仓库里按板子分目录（`s100p/` 给 RDK S100P，
`s100/` 给 RDK S100，`s600/` 给 RDK S600），每个下面是 ctx4k / ctx512 两档。4B 没有 `s100/`；
`s600/` 目前只有 4B 的 ctx4k，需要 bllm ≥ 0.10.3：

**📦 [ruisv/bllm-qwen3.5-0.8b](https://huggingface.co/ruisv/bllm-qwen3.5-0.8b) ·
[ruisv/bllm-qwen3.5-2b](https://huggingface.co/ruisv/bllm-qwen3.5-2b) ·
[ruisv/bllm-qwen3.5-4b](https://huggingface.co/ruisv/bllm-qwen3.5-4b)**

```bash
hf download ruisv/bllm-qwen3.5-2b --include "s100p/ctx512/*" --local-dir bllm-qwen3.5-2b
```

`s100p/` 和 `s100/` 的包在 2026-12 把 decode 图和 prefill 图合成了一个 `model.hbm`，两张图共用一份
权重：图文会话占的 BPU 内存，0.8B 从 2.5 降到 **1.8 GiB**，2B 从 5.4 降到 **3.6 GiB**，4B 从 10.7 降到
**6.7 GiB**（ctx4k），加载也更快，输出与原来逐字节相同。已经下载过的，重新 `hf download` 一次，再删掉旧的
`model_prefill.hbm`；老版本 bllm 也能加载新包。

**PaddleOCR-VL-1.8**（文档识别，RDK S100P / S100 / S600，需要 bllm ≥ 0.13，见 [PaddleOCR-VL](#paddleocr-vl文档识别)）：

**📦 [ruisv/bllm-paddleocr-vl-1.8](https://huggingface.co/ruisv/bllm-paddleocr-vl-1.8)**

```bash
hf download ruisv/bllm-paddleocr-vl-1.8 --include "s100p/ctx4k/*" --local-dir bllm-paddleocr-vl-1.8
# RDK S100 用 "s100/ctx4k/*"；RDK S600 用 "s600/ctx4k/*"（4 核）或 "s600/ctx4k-1core/*"（单核）
```

S600 的 4 核版加载前要设一个环境变量，见 [PaddleOCR-VL](#paddleocr-vl文档识别)。

转换方法论、验收协议、被拒绝的构建版本见
[bllm-model-zoo](https://github.com/ruisv/bllm-model-zoo)。

**官方 LLM 2.0 的模型包**（Qwen3、Qwen3-VL、Qwen2.5-VL、MiniCPM5、Phi-4-mini、Qwen3-ASR，S100P）解压后
直接 `bllm.load("Qwen3-1.7B_w4/")`，不用任何配置，见
[部署手册第二节](docs/MODELS.zh.md#二官方-llm-20-包解压即用s100p)。1.0 SDK 的 `.hbm` 用
`bllm-make-model-dir` 拼成模型目录，见[制作模型目录](#制作模型目录)。

### 3. 跑（一分钟）

```python
import bllm

llm = bllm.load("bllm-qwen3.5-2b/s100p/ctx512")  # 目录，或 裸 .hbm + tokenizer_dir=
llm.set_sampling(temp=0.7, top_p=0.9)            # 不设即贪心
for chunk in llm.stream_chat("用一句话介绍北京"):   # 流式、多轮
    print(chunk, end="", flush=True)
print(llm.last_decode_tps)
```

C++：

```cpp
#include "bllm/native_llm.h"
bllm::NativeLlm llm("/path/to/qwen2.5-1.5b");
std::string reply = llm.chat("你好", 400, [](const std::string& s){ std::cout << s << std::flush; });
```

REPL：`bllm_chat_native --model <dir>`（见 [`examples/chat_native.cc`](examples/chat_native.cc)）。

> 📖 完整 API 文档：Python [中文](docs/API.zh.md) · [English](docs/API.en.md)｜C++ [中文](docs/CPP_API.zh.md) · [English](docs/CPP_API.en.md)

## 能做什么

| 能力 | 一句话用法 | 示例 |
|---|---|---|
| **对话 / 流式** | `llm.chat(...)` · `llm.stream_chat(...)` | [`chat_native.cc`](examples/chat_native.cc) · [`native_session.py`](examples/native_session.py) |
| **多轮与上下文** | 会话自持历史，`llm.context_left` 跟踪剩余额度 | [`docs/API.zh.md`](docs/API.zh.md) |
| **采样** | `llm.set_sampling(temp=…, top_p=…, …)`，可复现 | [采样参数速览](docs/API.zh.md) |
| **结构化输出** | `llm.set_grammar("root ::= …")` / JSON Schema | [`docs/API.zh.md`](docs/API.zh.md) |
| **图文（VLM）** | `vlm.chat("描述这张图", images=["a.jpg"])` | [`vlm_native.py`](examples/vlm_native.py) · [`qwen35_native.cc`](examples/qwen35_native.cc) |
| **文 / 图 / 音 / 视频** | Qwen2.5-Omni，路径或原始数组（相机/麦克风零拷贝） | [`vlm_native.cc`](examples/vlm_native.cc) |
| **语音识别** | `asr.transcribe("a.wav")` → 文字 + 语言（官方 Qwen3-ASR 包），可接 Qwen3.5 做语音对话 | [`voice_chat.py`](examples/voice_chat.py) · [`asr_native.cc`](examples/asr_native.cc) |
| **文本嵌入** | `NativeEmbedder`（Qwen3-VL-Embedding；C++ API，暂无 Python 绑定） | [`embed_native.cc`](examples/embed_native.cc) |
| **具身策略（VLA）** | `bllm.load_policy(...).act(图, 腕部图, "指令")` → 动作块 | [上文](#具身策略π05-跑在-bpu-上) · [π0.5 文档](docs/PI05.zh.md) · [`pi05_policy.cc`](examples/pi05_policy.cc) · [`smolvla_policy.cc`](examples/smolvla_policy.cc) |
| **服务化** | OpenAI 兼容 HTTP + Docker，含工具调用 | [`docker/README.zh.md`](docker/README.zh.md) |
| **与视觉共享 BPU** | `llm.set_bpu_priority(0)` | [与视觉流水线共享 BPU](#与视觉流水线共享-bpu) |

## 制作模型目录

一个模型是一个**目录**（`.hbm` + `tokenizer.json` + `model.json` 清单）。下载的官方模型
（`.hbm` 散在 `model/`、tokenizer 散在 `config/`）用 `bllm-make-model-dir` 拼成这个目录 ——
它随 `bllm` 包一起装好，不必 clone 本仓（等价形式：`python -m bllm.make_model_dir`；
源码树里是 `scripts/make_model_dir.py`）：

```bash
R=<sdk>/oellm_runtime
bllm-make-model-dir dense ~/models/qwen2.5-1.5b \
    --hbm       $R/model/Qwen2.5_1.5B_Instruct_1024.hbm \
    --tokenizer $R/config/Qwen2.5_1.5B_Instruct_config/tokenizer.json \
    --cache-len 1024
```

**别手写 `model.json`** —— 该工具会按权威性依次从 `generation_config.json`、
tokenizer 声明的 special token 解析停止符并打印用了哪个来源。猜错 eos 的下场是模型永不停：
Qwen2.5 的词表里就有一个 id 128247 的字面量 `</s>`，它并不是停止符。

三种 `arch`：`dense`（上面）、`hybrid`（Qwen3.5 SSM，另需 `--embed`）、
`omni`（[多模态](#多模态)，另需塔与嵌入表）。官方包结构、ION 设置等完整部署步骤见
[`docs/MODELS.zh.md`](docs/MODELS.zh.md)。

## 服务化部署（OpenAI 兼容 HTTP）

把运行时打包成 OpenAI 兼容的推理服务（`/v1/chat/completions`，流式 + 非流式），容器化部署在板上。
完整说明见 [`docker/README.zh.md`](docker/README.zh.md)。

**自包含镜像（模型烤进去，开箱即用）** —— `docker run` 直接对话，无需挂载模型：

```bash
cd docker
./bake-model.sh ~/models/qwen3.5-2b bllm-serve:qwen3.5-2b-ctx512-int8-s100p
docker run -d --network host \
  --device /dev/bpu --device /dev/bpu_core0 --device /dev/ion \
  --device /dev/ipcdrv --device /dev/dcore0_rpmsg_bpu \
  bllm-serve:qwen3.5-2b-ctx512-int8-s100p
```

**模型无关镜像（模型走 volume，一个镜像跑任意模型）** —— 用 docker compose：

```bash
cd docker && ./stage-libs.sh
MODEL_DIR=~/models/qwen3.5-2b docker compose up -d --build
```

服务默认监听 `:8866`，已开 CORS。用任意 OpenAI 兼容客户端指向 `http://<板子IP>:8866/v1` 即可
（[chatbox-lite](https://github.com/lfbear/chatbox-lite)、桌面 Chatbox、Open WebUI、OpenAI SDK…）：

```bash
curl localhost:8866/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好"}]}'
```

服务端会**缓存对话前缀**：OpenAI 协议无状态、客户端每轮重发全部历史，服务端只 prefill
新增部分。命中量在 `usage.prompt_tokens_details.cached_tokens`，整体统计看 `GET /metrics`。
匹配是逐 token 精确前缀比对，改了历史只会不命中并退化为全量 prefill，不会给出错答案。
板上实测：hybrid（Qwen3.5）31.6s → 1.3s（~25×），dense TTFT 274 → 141 ms。
一次只跑一个生成（单 BPU 图），排队超过 `BLLM_MAX_QUEUE` 返回 429。
详见 [`docker/README.zh.md`](docker/README.zh.md)。

**工具调用与思考内容**（0.8.0 起）：模型清单里写明了对话模板家族（`chat.dialect`）的模型
—— 官方 2.0 的 Qwen3、Qwen3-2507、Qwen2.5、Qwen3-VL 包，以及我们发布的 Qwen3.5 包 ——
请求里的 `tools` 按该模板**自己的格式**交给模型（Hermes 式 `<tool_call>{json}` 或 Qwen3.5 的
XML），模型发起的调用以 OpenAI `tool_calls` 返回（`finish_reason: "tool_calls"`），`role: "tool"`
的结果再按模板拼回提示，"调用 → 拿到结果 → 回答"整轮走通，流式同样。思考内容拆到
`message.reasoning_content`，不混进 `content`。整段对话的渲染与 HF 原版模板逐字节一致。
`tool_choice` 支持 `"auto"` / `"none"`；没有声明家族的模型收到 `tools` 会返回 400，而不是静默忽略。

## 多模态

四条路：**官方 LLM 2.0 的 Qwen3-VL / Qwen2.5-VL**（解压即用），官方 Qwen2.5-Omni（文/图/音/视频），
**Qwen3.5 图文**（我们自己编的视觉塔），以及做文档识别的 **PaddleOCR-VL**（同样是我们自己编的）。

### 官方 Qwen3-VL / Qwen2.5-VL

```python
vlm = bllm.load("Qwen3-VL-2B_w4/")     # 官方 2.0 包，解压即用
print(vlm.chat("描述这张图片。", images=["a.jpg"]))
```

送进 BPU 的每一个输入都与官方运行时逐字节相同（图片预处理、拼接、三维位置、DeepStack），
回答与官方 `chat_demo` 逐 token 相同。S100P 实测：

| 包 | 视觉塔 | 首字延迟 | 解码 |
|---|---:|---:|---:|
| Qwen3-VL-2B w4 | 180 ms | 0.41 s | 26.2 tok/s |
| Qwen3-VL-4B w4 | 181 ms | 0.73 s | 14.7 tok/s |
| Qwen3-VL-8B w4 | 229 ms | 1.01 s | 9.0 tok/s |
| Qwen2.5-VL-3B w4 | 302 ms | 0.90 s | 21.7 tok/s |
| Qwen2.5-VL-7B w4 | 304 ms | 1.46 s | 10.4 tok/s |

### Qwen3.5 图文

Qwen3.5 官方就是 image-text-to-text —— 纯文本的包只是编译时把视觉半边丢掉了。
同一个 hybrid 文本 `.hbm` 配上视觉塔即可（视觉塔离线转换，成品包直接可用）：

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

vlm.set_thinking(False)                       # 直接给答案，跳过 <think>...</think> 推理过程
m = bllm.load("~/models/qwen3.5-0.8b-vlm448-ctx4096-int8-s100p", vision=False)
print(m.chat("介绍一下你自己"))                 # 强制走纯文本会话，视觉塔权重完全不加载
```

S100P 实测（0.8B，含分块 prefill 图）：

| 桶 | token/图 | 塔输出 cosine vs HF fp32 | 首字延迟 |
|---|---|---|---|
| 320×320（更快，推荐） | 100 | 0.9987 | **1.23 s** |
| 448×448 | 196 | 0.99654 | **2.30 s** |

> ⚠️ 后四个参数**必填且不能照抄 Omni**（patch 16 vs 14、mean/std 0.5 vs CLIP、
> rope 分段 `11 11 10` vs `16 24 24`、频率布局 interleaved vs 连续）。编译好的 `.hbm`
> 里看不出这些，配错只会得到**形状正确的垃圾**。尤其 `--mrope-interleaved`：
> `t==h==w` 时两种布局完全等价，所以纯文本一切正常，**只有喂进图像之后位置才开始错**。
>
> ⚠️ 首字延迟的大头是把视觉行喂进文本模型，**不是视觉塔**（448 塔 encode 仅 0.36 s）。
> 分块 delta-rule 的 prefill 图（`--hbm-prefill`）把逐 token 摄入摊薄到秒级，分辨率越低越快。
>
> 目前只支持**静止图像**：视频路径实现的是 Omni 的 TMRoPE，而 Qwen3.5 用时间戳 token
> 分隔帧，传 `videos=` 会明确报错而不是悄悄编出顺序错乱的答案。

### Qwen2.5-Omni（文/图/音/视频）

官方发布的 Omni 是**三个塔 + 一张宿主嵌入表**，先拼成一个模型目录
（`bllm-make-model-dir` 随 conda 包一起装好，不必 clone 本仓）：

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

> ⚠️ **`embed_tokens.bin` 是 Omni 必需的，且极易漏下**：它在官方下载清单里是单独一行
> 1.2 GB 的 `wget`，躺在 `model/` 下，而且**文件名不带 Omni 字样** —— 只下三个
> `*_Omni_3B_*.hbm` 看着像下全了，其实缺它根本跑不起来（Omni 的嵌入表放在宿主侧，
> BPU 图吃的是 embedding 而非 token id）。

然后文本 + 图像 + 音频 + 视频，媒体可传文件路径**或**原始数组（`HxWx3` uint8 帧、16 kHz 单声道 float PCM），
相机/麦克风流水线无需落盘：

```python
vlm = bllm.load("/models/qwen2.5-omni-3b")       # model.json 里 arch="omni"
for chunk in vlm.stream_chat("描述这张图片。", ["bus.jpg"]):
    print(chunk, end="", flush=True)

vlm.reset(); vlm.chat("这段音频里说了什么？", audios=["clip.wav"])
vlm.reset(); vlm.chat("描述这段视频。", videos=[bllm.load_video("clip.mp4")])
```

**实时输入**：边采集边把每 2 秒的分块编入 KV 缓存，提问时的首字延迟远低于离线：

```python
vlm.stream_begin(fps=2.0)
while capturing:
    vlm.stream_frame(frame_hwc_uint8)     # 相机帧
    vlm.stream_audio(pcm_float32)         # 麦克风 16 kHz 单声道
print(vlm.stream_ask("刚才发生了什么？"))
```

KV 窗口**就是**上下文，也是硬约束（`vlm.context_left` 跟踪剩余额度，越界会报错而非静默丢弃）。
**官方 `Visual.hbm` 固定 448px = 256 token/frame-pair，配 2048 的 KV 窗口 ⇒ 视频只有约 8 秒 @2fps**，
且这还没扣 prompt 和音频（音频另收 ~25 token/s）；单张图片不受影响，一张图就是一次 256 token。
更低分辨率的塔能换来成比例的时长（`(size/14/2)²`：336→144、224→64 token），但分辨率在离线导出时
就已定死，换塔要在 x86 上用 `leap_llm` 重新导出，不在本仓范围，官方也未发布别的塔。

完整部署步骤（dense 模型、ION 设置、官方包结构）见
[`docs/MODELS.zh.md`](docs/MODELS.zh.md)，更多用法见 [API 文档](docs/API.zh.md)。

### PaddleOCR-VL（文档识别）

[PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) 是 PaddleOCR-VL 文档解析里那个
0.9B 的识别模型：逐个版面元素识别文字、表格、公式、图表。两半都在 BPU 上——SigLIP-400M 视觉塔和
ERNIE-4.5-0.3B 解码器——成品是现成的模型目录（[下载](#2-拿一个模型一分钟)）：

```python
ocr = bllm.load("bllm-paddleocr-vl-1.8/s100p/ctx4k")
print(ocr.chat("OCR:", images=["line.png"]))                                  # 文字
print(ocr.chat("Table Recognition:", images=["table.png"], max_new=2048))    # 表格（OTSL）
print(ocr.chat("Formula Recognition:", images=["eq.png"]))                   # 公式（LaTeX）
```

提示词就是模型自己的任务名：`OCR:`、`Table Recognition:`、`Formula Recognition:`、`Chart Recognition:`。
每次识别一个版面元素（一段文字、一张表、一个公式），也就是 PaddleOCR 流水线做完版面检测后喂给它的
样子；它不是整页解析器。

**每张图都保持原有宽高比。**一行文字高 30 像素、宽 600 像素，像 Qwen 的视觉塔那样压成正方形就毁了。
图片按 HF 处理器的做法缩放（`smart_resize`、Pillow 双三次插值，两者都用 C++ 重写并逐位核对过），
视觉塔按图片自己的网格跑，补齐到编译时的 1024 个 patch。更大的图缩小到放得下（约 20 万像素，模型默认
上限是 100 万）；在下面的评测集上，这对文字和公式相对真值没有可测出的影响。

S100P 实测（S100P 版），OmniDocBench 中 145 个不参与校准的版面元素（文字 80、公式 40、表格 25），贪心解码：

| | 文字 | 公式 | 表格 |
|---|---|---|---|
| 相对真值的 NED，本构建 / 浮点模型 | 0.059 / 0.054 | 0.175 / 0.178 | — |
| 与浮点模型回答完全相同 | 81% | 73% | 56% |
| 相对浮点模型回答的 NED | 0.014 | 0.035 | 0.009 |

（浮点模型用同样的图片上限跑。表格输出为 OTSL，只与浮点模型比。）145 个元素上 bpurt 与 libdnn 的
回答完全相同。S100 版（在 S100P 上测）和 S600 版用同一套元素验收：相对真值的 NED 文字 0.059 / 0.057、
公式 0.182 / 0.185（S100 / S600），S600 的 4 核版与单核版 145 个回答逐字相同，逐项数字见 model card。

速度：同样四个元素（一行文字、一段文字、公式、表格）各跑 3 轮取最好，表里是四个元素的范围，括号里是
原样 libdnn：

| 板子 / 构建 | 视觉塔 | 首字 | 解码 | BPU 内存 |
|---|---|---|---|---|
| S100P | 574–593 ms（576–595） | 0.73–0.90 s（0.74–0.90） | 62–66 tok/s（61–64） | 4.00 GiB（4.12） |
| S100 版，在 S100P 上测 | 569–588 ms（570–589） | 0.72–0.88 s（0.72–0.88） | 63–66 tok/s（61–64） | 3.95 GiB（3.93） |
| S600，4 核 | 94–110 ms（98–114） | 0.17–0.25 s（0.17–0.25） | 189–199 tok/s（162–170） | 1.79 GiB（2.01） |
| S600，单核 | 217–233 ms（218–235） | 0.28–0.34 s（0.28–0.34） | 143–151 tok/s（136–142） | 1.19 GiB（1.17） |

视觉塔每张图耗时相同（总是按编译尺寸跑），是首字延迟的大头。S600 4 核版的 bpurt 数据要 bpurt 0.3.1，见下。

**S600 4 核版的图用了片上 L2 内存**：编译时给每个核 6 MiB（地瓜自己的 S600 大模型配方也是这个预算）。
bpurt 0.3.1 起它直接在 bpurt 上跑，什么都不用设，bllm 0.13.0 换上这个 bpurt 就行，不用重装。bpurt 0.3.0
不认这种图，BLLM 会退回 libdnn，而 libdnn 要在加载模型之前设好：

```bash
export HB_DNN_USER_DEFINED_L2M_SIZES=6:6:6:6
```

不设就一点也不分，第一张图就报 `L2 memory not enough ... user-assigned l2 memspace size: [0, 0, 0, 0]`。
bllm 0.13.0 要手动设这个变量；之后的版本走 libdnn 而它没设时会自己设成这个值。单核版两样都不需要。

## 语音：说给 Qwen3.5 听

官方 LLM 2.0 的 **Qwen3-ASR** 语音识别包（S100P）`bllm.load()` 解压即用；接上 Qwen3.5，就是一条
全在 BPU 上跑的语音对话：

```python
import bllm
asr = bllm.load("Qwen3-ASR-0.6B_w8/")                         # 官方 2.0 包，解压即用
llm = bllm.load("bllm-qwen3.5-2b/s100p/ctx512", vision=False)  # 只要文本塔，省 ION
r = asr.transcribe("question.wav")       # {'text': '...', 'language': 'Chinese', 'rtf': ...}
for piece in llm.stream_chat(r["text"]):
    print(piece, end="", flush=True)
```

[`examples/voice_chat.py`](examples/voice_chat.py) 把这条链做成了命令行：可以 `--record 5` 从麦克风录，
装了 [bcdl](https://github.com/ruisv/bcdl) 的话 `--tts-dir` 用它的 Matcha-TTS 把回答念出来。
服务端的 OpenAI 兼容 `/v1/audio/transcriptions` 见 [`docker/USAGE.zh.md`](docker/USAGE.zh.md)。

- **语言**可以强制（`language="zh"` / `"Chinese"`），也可以不填，让模型自己说出是什么语言（`r["language"]`）。
  `context` 传人名、术语等模型可以参考的文字。
- **长录音**：解码器缓存一次只放得下约 40 s，更长的按上游 qwen-asr 的规则在安静处切开，逐段转写后拼接。
- **输入**：文件（WAV 进程内解码，其他格式经 ffmpeg），或原始数组（16 kHz float32 / int16，
  其他采样率自动重采样）——麦克风管线不必落盘。

**准确率**——AISHELL-1 测试集，干净与带噪各 600 句，字错率（CER），所有系统同一套归一化：

| AISHELL-1 | 官方 2.0 运行时 | BLLM | 参照：Paraformer（bcdl） |
|---|---|---|---|
| 干净，强制中文 | 4.63% | **3.92%** | 3.78% |
| 带噪，强制中文 | 7.62% | **7.41%** | 5.58% |
| 干净，不指定语言 | 10.04% | **4.57%** | — |
| 带噪，不指定语言 | 15.90% | **7.32%** | — |

同一个官方包，转写却不与官方逐字相同，原因在包本身：它的音频编码器对输入极其敏感——**任意一个输入值
差 1 LSB，几乎全部输出都会变**（逐行余弦低至 0.81）。BLLM 的 log-mel 用双精度算、STFT 两端反射填充，
送进编码器的特征与官方只在万分之一量级的个别值上差 1 LSB，可这已足以让两边的标点、个别字不同。所以该比的
是准确率——它与官方持平，强制中文时还略好一些。

**不指定语言**是默认用法，也是差得最多的地方。这个编译出来的模型让它自己说语言时，大约每六句普通话里就有一句
回答"没有语音"（`language None`）然后什么也不输出；官方运行时塞一个空的语言名，也有一成句子落空，而且不知道说
的是什么语言。BLLM 只让模型从它认识的 30 种语言里挑一个名字（"没有语音"不在其中），再按这门语言转写：字错率
回到强制中文的水平，普通话也认对了 574/600（干净）、591/600（带噪）；静音和噪声照样返回空。

**对着清楚的话回答空**是这个模型的另一种失败：偶尔一个字都没说就停了（上面 2400 次解码里有 5 次；官方运行时也一样，
强制语言时每 600 句有 1–3 句）。越过这个停止符接着解码，被跳过的句子会完整、有把握地出来，而静音、噪声、哼声、单音
只会续出"嗯。""The."之类。所以 BLLM 遇到空回答会再解一次，只有得到一句有把握的话才保留：5 句全部找回，其余 2395 句
转写一字不变，96 次没有语音的解码（静音、噪声、环境底噪、哼声、单音）没有一次多出文字（`rescue_empty=False` 可关闭）。

**速度**（S100P，11.4 s 英文样例，同一块板上与官方 `asr_demo` 前后脚测）：

| | 端到端 | 首字 | 解码 | RTF |
|---|---|---|---|---|
| 0.6B · 官方 | 1537 ms | 409 ms | 33.7 tok/s | 0.135 |
| 0.6B · BLLM | **1499 ms** | **365 ms** | 32.7 tok/s | **0.131** |
| 1.7B · 官方 | 2853 ms | 580 ms | 18.9 tok/s | 0.250 |
| 1.7B · BLLM | **2658 ms** | **535 ms** | 18.4 tok/s | **0.233** |

官方只发了 S100P（nash-m）的 Qwen3-ASR 包，RDK S100（nash-e）暂无。

## 与视觉流水线共享 BPU

S100/S100P 单 BPU 核，LLM 与视觉（bcdl）会争用。一次解码是一个大图，默认会挡住同驻的检测器。
让检测器插队需要**两个**条件一起：`.hbm` 编译时设 `max_time_per_fc`（让调度器能在图内切换）
+ 运行时把 LLM 优先级压低：

```python
llm.set_bpu_priority(0)      # 最低，让视觉抢占 BPU 队列
```

实测（yolo26s vs Qwen2.5-1.5B 解码，检测器 p99）：两个旋钮都开时检测器 p99 从 41 ms 降到 **2.95 ms**、
383 FPS，LLM 24→17 tok/s；空载时几乎不损耗。

## 性能

板端实测（int8 权重，解码吞吐 / 首字延迟）：

| 模型 | 板子 | 上下文 | 解码 |
|---|---|---|---|
| Qwen3.5-0.8B（混合 SSM） | S100P | 2048 | **22.5 tok/s** |
| Qwen3.5-0.8B（混合 SSM） | S100P | 4096 | **19.5 tok/s** |
| Qwen3.5-0.8B（混合 SSM，VLM） | S100P | 512 | **23.18 tok/s** |
| Qwen3.5-0.8B（混合 SSM，VLM） | S100P | 4096 | **18.52 tok/s** |
| Qwen3.5-2B（混合 SSM，VLM） | S100P | 512 | **15.29 tok/s** |
| Qwen3.5-2B（混合 SSM，VLM） | S100P | 4096 | **13.20 tok/s** |
| Qwen3.5-4B（混合 SSM，VLM） | S100P | 512 | **7.54 tok/s** |
| Qwen3.5-4B（混合 SSM，VLM） | S100P | 4096 | **6.14 tok/s** |
| Qwen2.5-1.5B（稠密） | S100P | 1024 | **约 24 tok/s** |
| Qwen3.5-0.8B（混合 SSM） | S600（单核） | — | **42.7 tok/s** |
| Qwen3.5-4B（混合 SSM，VLM） | S600（4 核） | 4096 | **14.3 tok/s** |

官方 LLM 2.0 包（S100P，w4/w8 权重）的解码速度与官方运行时持平：Qwen3-0.6B w8 **39.7**、
Qwen3-1.7B w4 **28.4**、Qwen3-4B w4 **15.8**、Qwen3-8B w4 **9.4**、MiniCPM5-2B w4 **28.4** tok/s
（官方：40.0 / 28.7 / 15.9 / 9.5 / 28.8）；图文包见[多模态](#官方-qwen3-vl--qwen25-vl)。

2B/4B 一行是本轮 GQA batched matmul + mask 去重重写后的实测（4B 相比重写前的
3.29 tok/s 提升近 2 倍——省下的主要是 `expand_win` 广播冗余的 DMA）。

首字延迟（含图像编码，S100P 实测）：Qwen3.5-0.8B VLM **1.23 s**（320px，ctx2048）/
**2.30 s**（448px，ctx2048）/ **1.19 s**（320px，ctx512）/ **1.32 s**（320px，ctx4096）；
Qwen3.5-2B VLM **1.51 s**（ctx512）/ **1.65 s**（ctx4096）；
Qwen3.5-4B VLM **2.93 s**（ctx512）/ **3.29 s**（ctx4096）。
服务端命中对话前缀缓存后 hybrid **31.6 s → 1.3 s**、dense TTFT **274 → 141 ms**。

**短提示的首字延迟（0.8.0 + 2026-11 重新发布的 Qwen3.5 包）**。Qwen3.5 的提示按 32 token 一块
走 prefill 图；凑不满一块的尾部 —— 一句普通的问题全都在这里 —— 以前只能交给 decode 图**逐
token 一步一步喂**，每一步都要把整个模型的权重从内存读一遍。所以首字延迟随长度不是平滑上升，
而是一道悬崖：0.8B 上 31 个 token 要 1.65 s，32 个 token 反而只要 0.39 s。现在尾部补齐成一整块
走 prefill 图：补齐的行不改动递推状态，它们写进注意力窗口的 K/V 由运行时挪走，所以数学上和
逐 token 喂等价；实际跑在两张不同的 int8 图上（prefill 图与 decode 图），下一 token 困惑度相差
−0.36% ~ +0.56%，top-1 一致 63–64/64。纯文本、31 token 提示喂到第一个 token（S100P 实测）：

| 模型 | ctx4096 | ctx512 |
|---|---|---|
| Qwen3.5-0.8B | 1.65 s → **0.34 s**（4.9×） | 1.33 s → **0.31 s**（4.3×） |
| Qwen3.5-2B | 2.37 s → **0.36 s**（6.5×） | 2.05 s → **0.34 s**（6.0×） |
| Qwen3.5-4B | 5.09 s → **0.75 s**（6.8×） | 4.24 s → **0.78 s**（5.5×） |

尾部太短（各包实测 5–8 个 token 以下）时逐 token 仍更快，就照旧逐 token；一整块的 prefill
多花约 2%（0.8B 每块 +6–8 ms）。凡是满块，新 prefill 图的缓存和 logits 与旧图**逐位相同**。
旧版 bllm 加载新包行为与以前完全一样（只是没有提速）；旧包配新版 bllm 也照旧逐 token。
上面图像那几行首字延迟测于这之前，图后问题文字的尾部同样受益。

**长提示的首字延迟（0.11.0）**。prefill 图每块有几百个小矩阵乘留在 CPU 上，hobot 运行时只用一个核
算它们。0.11.0 起 BLLM 自带更快的算子并自动启用，老的模型包也一样受益；`bllm.runtime_info()["cpu_ops"]`
显示是否生效。（bpurt 成为默认运行时之后，这份算子只给跑在 libdnn 上的文件用：bpurt 用自己的算子算
这些节点，结果相同，prefill 还要再快 7–11%，见 CHANGELOG。）贪心、48 token 回答，400–800 token 的提示：

| 模型 | 板子 | 0.10.3 | 0.11.0 |
|---|---|---|---|
| Qwen3.5-0.8B ctx4096 | S100P | 6.18 s | **4.00 s**（1.55×） |
| Qwen3.5-2B ctx4096 | S100P | 6.86 s | **4.58 s**（1.50×） |
| Qwen3.5-4B ctx4096 | S100P | 14.94 s | **9.03 s**（1.65×） |
| Qwen3.5-4B ctx4096 | S600 | 14.58 s | **7.88 s**（1.85×） |

### 运行时对比

同样的模型文件、同样的 token，在三种运行时上（S100P，中位数，每次运行一个进程、三种交替；每格依次是
**厂商原样的 libdnn / 加 BLLM CPU 插件的 libdnn / bpurt（默认）**；详见 [CHANGELOG.zh.md](CHANGELOG.zh.md) 0.12.0 节）：

| 模型 | 每块 prefill | 首字延迟 | BPU 内存 |
|---|---|---|---|
| Qwen3.5-0.8B | 282 / 172 / **155** ms | 2.83 / 1.72 / **1.55** s | 1370 / 1370 / **1256** MiB |
| Qwen3.5-2B | 306 / 195 / **179** ms | 3.05 / 1.95 / **1.79** s | 2478 / 2478 / **2362** MiB |
| Qwen3.5-4B | 698 / 403 / **375** ms | 6.98 / 4.03 / **3.75** s | 5637 / 5637 / **5325** MiB |
| Qwen3-0.6B（LLM 2.0） | 164 / 164 / **163** ms | 0.49 / 0.49 / 0.49 s | 968 / 968 / **966** MiB |
| MiniCPM5-2B（LLM 2.0） | 262 / 262 / **261** ms | 0.78 / 0.78 / 0.78 s | 1454 / 1454 / **1445** MiB |

Qwen3.5 的 prefill 有 CPU 上的 MatMul：原样的 libdnn 用厂商的标量核，BLLM 的插件和 bpurt 用 NEON 核；
decode 几乎全在 BPU 上，三者相同。S600 上 Qwen3.5-4B 的 prefill 每块从（加插件的）libdnn 的 415 ms 降到 bpurt 的 186 ms。

## 支持的模型

下列模型走同一条免配置路径（自动识别类型、发现对话模板、处理各家差异如 int8 KV），
在 q8/q4 × 上下文 1024/4096 等变体上验证。

**D-Robotics 官方 LLM 2.0 包**（S100P，解压即用；贪心输出与官方 `chat_demo` 逐 token 相同）：

- **Qwen3** 0.6B / 1.7B / 4B / 8B，**Qwen3-4B-Instruct-2507**，**Qwen3-4B-Thinking-2507**
- **Qwen2.5-3B** · **MiniCPM5-2B** · **Phi-4-mini**
- **Qwen3-VL** 2B / 4B / 8B · **Qwen2.5-VL** 3B / 7B（图文）
- **Qwen3-ASR** 0.6B / 1.7B（语音识别；转写不逐字对拍，字错率比官方还低，见[语音](#语音说给-qwen35-听)）

**D-Robotics 官方 1.0 SDK 的 `.hbm`**：

- **Qwen2.5** 1.5B / 7B（Base + Instruct）
- **DeepSeek-R1-Distill-Qwen** 1.5B / 7B
- **InternLM2-1.8B**
- **Qwen2.5-Omni-3B**（多模态）

**本仓自行转换的 `.hbm`**（S100 / S100P 上官方没有的架构，由我们离线转换后在板上验证）：

- **Qwen3.5-0.8B / 2B / 4B**（混合 SSM，100% 落 BPU int8；官方 2.0 只发了 S600 版）
- **GLM-Edge** · **Phi-4-mini**（int8，早于官方 2.0 的 w8 包）
- **PaddleOCR-VL-1.8**（文档识别：文字、表格、公式；视觉塔和解码器都在 BPU 上，S100P / S100 / S600）

模型转换（`.hbm` 如何产出）是离线流程，不在本仓范围；本仓消费成品 `.hbm` + tokenizer 配置。
预编译好的模型包见[快速上手](#快速上手)。

## 能力清单

- **原生 BPU 推理**：直接驱动 `.hbm`，跑在 BLLM 与 BCDL 共用的 BPU 运行时 bpurt 上（只经过板子的驱动库，
  和视觉共用同一 BPU 驱动），bpurt 拒绝的文件由通用 hbDNN / hbUCP 跑。
- **稠密 + 混合架构**：Qwen2.5 / DeepSeek-R1-Distill / InternLM2 / GLM-Edge / Phi-4-mini 等稠密文本模型，
  以及 **Qwen3.5 混合 Gated-DeltaNet/SSM**（严格 100% 落 BPU）。
- **多模态**：Qwen2.5-Omni 的 文本 + 图像 + 音频 + 视频，**Qwen3.5 图文**（自编视觉塔），以及 **PaddleOCR-VL** 文档识别（每张图按自己的宽高比）；支持文件路径或原始数组（相机/麦克风零拷贝）。
- **语音识别**：官方 Qwen3-ASR 包——强制或自动识别语言、长录音在安静处切段、流式输出，
  服务端提供 OpenAI 兼容的 `/v1/audio/transcriptions`。
- **一行式会话**：`bllm.load(...)` / `NativeSession`，内置 C++ tokenizer、ChatML 模板、流式、多轮、采样。
- **完整采样**：贪心 / 温度 / top-k / top-p / min-p / typical-p / 重复·频率·存在惩罚，可复现；
  另有 `logit_bias`（强推/封禁 token）与 `logprobs`（全词表精确对数概率）。
- **结构化输出**：GBNF 语法约束解码 + JSON Schema → 语法。**解码期**只允许仍能满足语法的
  token，所以 `json.loads()` 不会失败——是保证，不是提示词里的请求。
- **文本嵌入**：`NativeEmbedder`（Qwen3-VL-Embedding，C++ API）—— 检索 / 相似度场景可直接用。
- **分块 prefill**：混合模型的 prompt / 图像摄入走 seq_len=N 的 prefill 图，
  比逐 token 摄入约快 76×（无 prefill 图的模型自动退回逐 token 路径）；凑不满一块的尾部
  补齐后也走一块 prefill（Qwen3.5，需重新发布的包），短提示的首字延迟快 4–7×。
- **生产特性**：困惑度、异步提交、提示缓存（KV+SSM 状态存取，逐位一致）、停止串（命中即停）、
  与视觉流水线共享 BPU 的优先级/时间片控制。

## 从源码构建

多数用户直接 `conda install bllm` 即可（见[快速上手](#快速上手)）。想改源码/自行构建，则**在板上**
克隆并构建（运行时只在板上）：

```bash
# 在 RDK S100 / S100P / S600 板上
git clone https://github.com/ruisv/bllm.git && cd bllm

# 构建依赖（示例，从我们的 conda 源）；hobot SDK 用板子系统镜像自带的
# （/usr/include/hobot + /usr/hobot/lib），不需要另装
conda install -c https://mirrors.ruis.ai/conda -c conda-forge \
    cmake ninja cxx-compiler nlohmann_json tokenizers-cpp nanobind numpy bpurt

scripts/build.sh --python          # cmake + ninja；产物在 build/
export PYTHONPATH="$PWD/python"     # 就地 import；或 scripts/build.sh --python --install
```

一个 CMake 目标 `bllm::native`，依赖 bpurt（`find_package(bpurt)`，必需）和板载通用 hobot 运行时
（+ `tokenizers-cpp` 做字符串 I/O）：

```cmake
find_package(bllm REQUIRED)
target_link_libraries(app PRIVATE bllm::native)
```

Python 里 `import bllm` 在有无扩展时都能导入；`bllm.available_backends()` 返回 `("native",)` 或 `()`。

在 libdnn 上加快 Qwen3.5 首字延迟的 CPU 算子（`libbllm_cpu_ops.so`；bpurt 有自己的）在 conda 包里是编好的。自己编它需要 hobot
的算子头文件（`ude/`、`hbtl/`），板子镜像里没有，在 OpenExplorer 工具链的
`hbdk4_runtime_aarch64_unknown_linux_gnu_nash` wheel 里：解包后用
`-DBLLM_HBTL_INCLUDE_DIR=<…/include>` 配置 CMake。没有这些头文件时其余部分照常编译；也可以用环境变量
`BLLM_CPU_OPS_LIB=<路径>/libbllm_cpu_ops.so` 指向 conda 包里的那一份。

## 文档

| 文档 | 涵盖内容 |
|---|---|
| [`docs/API.zh.md`](docs/API.zh.md) · [`docs/API.en.md`](docs/API.en.md) | **Python API 参考** —— 会话、多模态、采样参数、服务化原语。 |
| [`docs/CPP_API.zh.md`](docs/CPP_API.zh.md) · [`docs/CPP_API.en.md`](docs/CPP_API.en.md) | **C++ API 参考** —— `NativeLlm` / `NativeVlm` / `NativeEmbedder`、语法约束、引擎层。 |
| [`docs/MODELS.zh.md`](docs/MODELS.zh.md) · [`docs/MODELS.en.md`](docs/MODELS.en.md) | **部署手册** —— 官方包结构、模型目录、ION 与性能模式。 |
| [`docs/PI05.zh.md`](docs/PI05.zh.md) · [`docs/PI05.md`](docs/PI05.md) | **具身策略 π0.5** —— 包结构、`load_policy` / `act`、LIBERO 回放与板上实测。 |
| [`docker/README.zh.md`](docker/README.zh.md) · [`docker/README.md`](docker/README.md) | **服务化** —— OpenAI 兼容服务、镜像构建、前缀缓存与指标。 |
| [`docker/USAGE.zh.md`](docker/USAGE.zh.md) · [`docker/USAGE.en.md`](docker/USAGE.en.md) | **容器使用指南** —— 拿到镜像后怎么跑、环境变量、排障。 |
| [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) | 如何搭建、构建（在板上）、测试并提交改动。 |
| [`CHANGELOG.zh.md`](CHANGELOG.zh.md) · [`CHANGELOG.md`](CHANGELOG.md) | 发布说明（Keep a Changelog / SemVer）。 |

## 社区交流

欢迎加入 **BPU 技术交流群**，一起讨论 RDK / BPU 端侧部署与本项目的使用（与
[bcdl](https://github.com/ruisv/bcdl) 共用同一社区群）。

<img src="https://ruisv.oss-cn-beijing.aliyuncs.com/public/rdk/images/bllm-qrcode.jpg" alt="BPU 技术交流群二维码" width="240">

> 微信群二维码有有效期，上面这张会在同一链接上原地更新；若扫码仍失效，
> 请在 [Issues](../../issues) 留言，也欢迎直接在 Issues 交流。

## 参与贡献

欢迎贡献 —— issue 与 pull request 皆可。完整指南见 [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md)；要点：

- **在任意机器开发，在板上构建与运行。** BPU 运行时只存在于 RDK 硬件上，所以 C++
  库、Python 扩展和板端测试必须在 S100 / S100P / S600 上构建执行；纯元数据的单测
  （`tests/test_modelmeta.py` 等）可在任意主机上跑。
- **约定** —— 头文件 `.h`、实现 `.cc`，命名空间 `bllm`，错误经 `BLLM_CHECK(...)`；与周围
  代码风格保持一致。
- **测试** —— 行为变更需补测试：能离线跑的用元数据/路由单测钉死逻辑，涉及模型的补一个
  板端端到端测试且模型缺失时干净跳过。
- **提交** —— 保持聚焦，遵循日志里已有的 [Conventional Commits](https://www.conventionalcommits.org/) 风格。

## 致谢

- **D-Robotics** —— RDK S100 / S100P / S600 平台与 hobot 运行时（`hbDNN` / `hbUCP` /
  `HBRT`），BLLM 构建于其上。
- **[nanobind](https://github.com/wjakob/nanobind)** —— Python 绑定层。
- **[mlc-ai/tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp)** +
  **[HuggingFace tokenizers](https://github.com/huggingface/tokenizers)** —— C++ 分词。
- 所运行模型的上游作者 —— **Qwen**（Qwen2.5 / Qwen3.5 / Qwen2.5-Omni，阿里巴巴）、
  **DeepSeek**、**InternLM**（上海人工智能实验室）、**GLM**（智谱）、**Phi**（微软）。
  各权重受其各自上游许可证约束。

## 许可证

BLLM 以 **Apache License 2.0** 授权 —— 见 [`LICENSE`](LICENSE)。仅覆盖 BLLM 自身源码；
`.hbm` 模型权重受其各自上游许可证约束。
