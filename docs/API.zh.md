<!-- 中文 API 文档；English: API.en.md -->

# BLLM API 参考（中文）

Python 包 `bllm`。C++ 对应类型见每节末尾。English: [API.en.md](API.en.md)。

## 顶层函数

### `bllm.load(path, *, backend="auto", **kwargs)`

加载模型，返回相应的会话对象。

- `path` 为**模型目录**（含 `model.json`）→ 按**是否带视觉塔**路由，而不是按 `arch`：目录含
  `visual`（Qwen2.5-Omni 或 **Qwen3.5 图文**）返回 `NativeVlmSession`，否则（纯文本稠密/混合）
  返回 `NativeSession`。
- `path` 为**官方 LLM 2.0 包目录**（`*_language_*.hbm` + `*_embed_tokens.bin`，图文包另有
  `*_vision_*.hbm`）→ 从 `.hbm` 内嵌的描述合成清单（缓存在 `$BLLM_CACHE`），文本包返回
  `NativeSession`，图文包返回 `NativeVlmSession`，**Qwen3-ASR** 语音识别包（带
  `*_audio_*.hbm`）返回 `NativeAsrSession`。`vision=False` 只加载文本塔；`system="..."`
  覆盖模板自带的默认 system。
- `path` 为**裸 `.hbm`** 且传 `tokenizer_dir=<目录>` → 运行时合成清单并返回 `NativeSession`。
- 多余的关键字参数透传给会话构造函数。

```python
llm = bllm.load("/models/qwen2.5-1.5b")
llm = bllm.load("Qwen3-1.7B_w4/")                      # 官方 2.0 包，解压即用
vlm = bllm.load("Qwen3-VL-2B_w4/")                     # 官方 2.0 图文包
asr = bllm.load("Qwen3-ASR-0.6B_w8/")                  # 官方 2.0 语音识别包
llm = bllm.load("Qwen2.5_1.5B.hbm", tokenizer_dir="Qwen2.5_1.5B_config/")
```

### `bllm.available_backends() -> tuple[str, ...]`

返回可用运行时，原生构建下为 `("native",)`（无扩展的开发机上为 `()`）。

### `bllm.runtime_info() -> dict`

本进程用的是哪些 BPU 运行时。BLLM 的每张图都跑在自己的 BPU 运行时 **bpurt** 上：`.hbm` 自己读，
BPU 段之间的 CPU 节点用自己的算子算，只经过板子的驱动库。bpurt 不支持的文件改由厂商运行时 libdnn
跑，stderr 上会有一行说明原因；同一个模型里互相传缓冲的图（文本模型的 decode 和 prefill）总在同一个
运行时上。两条路输出的 token 相同。

- `runtime`：之后加载的模型走哪个运行时 —— `"bpurt"`，设了 `BLLM_RUNTIME=dnn` 时是 `"dnn"`。
- `models`：当前已加载的每个 `.hbm`，`[{path, runtime, reason}]`；`reason` 说明为什么在 libdnn 上
  （在 bpurt 上时为 `""`）。
- `bpurt_version`、`bpurt_library`：加载的 libbpurt 的版本，以及它是从哪个文件加载的。
- `dnn_version`、`ucp_version`、`soc_name` 和 `dnn_library` —— libdnn 是从哪个文件解析来的。
  BLLM 链接板子系统镜像自带的 SDK，所以这个路径通常位于 `/usr/hobot/lib` 下；在别处就说明另有
  一份 SDK 挡住了板上的那份，而这单从结果上看不出来。
- `cpu_ops`：libdnn 里是否用上了 BLLM 自己的 CPU 算子：有模型加载到 libdnn 上之后是 `"on"`，否则是
  `"off: <原因>"`。Qwen3.5 的 prefill 图里有几百个小矩阵乘要在 CPU 上算，libdnn 只用一个核算它们；
  BLLM 的算子更快，并且用两个核（S600 上四个）。bpurt 用自己的算子算，结果相同。

提 issue 时请附上它。开发机上没有扩展时抛 `RuntimeError`。环境变量在加载模型时读取（`BLLM_CPU_OPS*`
在 `import bllm` 时读取）：

| 变量 | 作用 |
|---|---|
| `BLLM_RUNTIME=dnn` | 本进程所有模型都跑在 libdnn 上（默认 `bpurt`） |
| `BLLM_CPU_OPS=0` | libdnn：用它自己的算子 |
| `BLLM_CPU_OPS_THREADS=n` | 每个矩阵乘用几个 CPU 核，两个运行时都适用（默认 2，12 核及以上的板子是 4；`1` 最省 CPU 时间） |

libdnn 每个进程只在第一次加载模型时装载一次算子。如果程序里还要在 libdnn 上加载视觉模型，请在
加载它们之前先 `import bllm`。

```python
>>> llm = bllm.load("bllm-qwen3.5-2b/s100p/ctx512")
>>> bllm.runtime_info()["models"]
[{'path': '/models/bllm-qwen3.5-2b/s100p/ctx512/model.hbm', 'runtime': 'bpurt', 'reason': ''}]
>>> bllm.runtime_info()["dnn_library"]
'/usr/hobot/lib/libdnn.so'
```

### `bllm.bpu_memory() -> dict`

BPU 内存用了多少、还剩多少，单位字节，从内核读出来，不做任何分配。每块 BPU 缓冲都是一块 ION
缓冲，内核会列出每个进程持有的那些（`/proc/<pid>/fdinfo`），每块只算一次加起来就是在用的量：

- `regions`：设备树预留的 ION 区域，`{名字: 字节}`；`capacity`：其中 BPU 内存来自的那些（不含片上 SRAM）。
- `used`：`users` 里的进程持有的总量；`free`：`capacity - used`。
- `users`：`[{pid, name, user, bytes, buffers, uses_bpu}]`，按占用从大到小；`uses_bpu` 表示这个进程
  打开了 BPU 设备（在提交任务），而不只是占着内存。
- `spans_regions`：一次分配能否由几块区域拼成（RDK S100 / S100P 可以），能的话一张图只受 `free`
  限制；不能的板子（RDK S600）上，大于 `largest_region` 的图根本加载不了。
- `complete`：是否检查到了每个进程。非 root 只能看到自己的进程，`free` 可能偏大；内核驱动自己
  留用的缓冲（摄像头、编解码）任何时候都看不到。

几毫秒，任何时候、任何进程里调用都安全。命令行 `bllm-bpu-mem [模型目录]` 包装了它，并直接告诉你
模型放不放得下（见 [`MODELS.zh.md`](MODELS.zh.md)）；`bputop`（随 bpurt 安装，这里用的就是它的
`bpurt::bpuMemory()`）实时显示。0.12 之前的版本靠把空闲块
全部分配一遍来测，期间别的进程会分配失败，还可能经 ION 的错误处理路径让内核崩溃；它们接受的
`total` 参数现在被忽略。

```python
>>> m = bllm.bpu_memory()      # bpu_first 的 S100P，另一个进程加载了 0.8B
>>> m["regions"], m["used"], m["free"]
({'ion_carveout': 5368709120, 'ion_cma': 5368709120, 'ion_reserved': 5368709120}, 2565406720, 13540720640)
>>> m["users"]
[{'pid': 26726, 'name': 'python', 'user': 'user', 'bytes': 2565406720, 'buffers': 114, 'uses_bpu': True}]
```

### `bllm.load_video(path, fps=2.0, size=448, max_frames=10, with_audio=True, ffmpeg="ffmpeg") -> dict`

把视频文件采样成 `NativeVlmSession.chat(videos=...)` 所需的字典（内部调用 ffmpeg 抽帧+抽音）。

## `bllm.NativeSession` — 文本对话

```python
llm = bllm.NativeSession(model_dir)          # 或 bllm.load(...)
```

**属性**：`name`、`arch`（`"dense"` / `"hybrid"`）、`vocab_size`、`last_decode_tps`（上次解码 tok/s）。

**方法**（多数返回 `self`，可链式）：

| 方法 | 说明 |
|---|---|
| `set_sampling(temp=0.0, top_p=1.0, top_k=0, rep_pen=1.0, seed=SEED_RANDOM, min_p=0.0, typ_p=1.0, min_keep=1, penalty_last_n=64, penalty_freq=0.0, penalty_present=0.0, logit_bias=None, logprobs=-1)` | 配置采样；`temp<=0` 即贪心。`logit_bias={token_id: 偏置}` 强推(+)/封禁(-)特定 token（OpenAI 的 [-100, 100]）；`logprobs>=0` 记录每个 token 的对数概率（外加这么多个备选），下轮结束后用 `last_logprobs()` 取。 |
| `last_logprobs() -> list[dict]` | 上一轮的逐 token 对数概率 `[{id, logprob, top: [(id, logprob), ...]}]`。未开 `logprobs` 时为空。给的是**原始**模型分布（全词表精确 log-softmax），不随 temperature/惩罚/`logit_bias` 变——所以生成的 token 未必是 `top[0]`。 |
| `token_bytes(token_id) -> bytes` | 该 token 真实贡献的字节（控制 token 为空）。`decode([id])` 给不了：只含半个多字节字符的 token 会解码成 U+FFFD——按 token 重组文本时中文会烂，这也是 OpenAI `bytes` 字段存在的原因。 |
| `set_grammar(gbnf, root="root")` / `clear_grammar()` / `has_grammar` | **GBNF 语法约束解码**（llama.cpp 的格式）：每一步只允许仍能满足语法的 token，所以结构是**保证**的而不是求来的。`""` 等于清除。每轮从语法根重新开始。首次使用会建一张全词表的 token→字节表（板上约 315 ms，每会话一次），之后每步对候选各做一次语法测试（实测 14.3 → 13.4 tok/s）。 |
| `bllm.json_grammar(schema=None) -> str` | JSON Schema → GBNF。不给 schema 就是「任意合法 JSON」。支持 `type`/`enum`/`const`/`properties`+`required`/`items`/`anyOf`/`oneOf`/`$ref`(→`$defs`)。两条有意收窄：可选字段必须按 schema 顺序出现；`additionalProperties` 一律当 false。 |
| `set_stop(stop: list[str])` | 常驻停止串：回复中一旦出现即结束该轮并从流与返回值中裁掉。 |
| `set_bpu_priority(priority: int)` | BPU 队列优先级 0..255（默认 0 最低，让同驻视觉抢占）。 |
| `reset()` | 清空多轮历史，开始新会话。 |
| `chat(message, max_new=400, on_text=None, stop=None) -> str` | ChatML 多轮；返回完整回复，`on_text` 回调流式增量。 |
| `generate(prompt, max_new=256, on_text=None, stop=None) -> str` | 原样补全（不套对话模板）。 |
| `stream_chat(message, max_new=400, stop=None) -> Iterator[str]` | `chat` 的惰性生成器版本。 |
| `stream(prompt, max_new=256, stop=None) -> Iterator[str]` | `generate` 的生成器版本。 |
| `chat_async(...)` / `generate_async(...)` -> `concurrent.futures.Future[str]` | 非阻塞提交（释放 GIL）；每会话同一时刻一个生成。 |
| `perplexity(text) -> float` | 原文（不套模板）的教师强制困惑度；会重置会话。 |
| `save_state(path)` / `load_state(path)` | 保存/恢复会话的 KV(+SSM) 状态 + 末次 logits，恢复后逐位一致（跳过重复 prefill）。 |
| `set_prefix(shared_context="")` | 把系统提示 + 可选 `shared_context`（一篇文档/固定工具上下文/少样本示例）**prefill 一次**并内存快照。之后每次 `ask()` 复用它。 |
| `ask(query, max_new=400, on_text=None, stop=None) -> str` | 针对 `set_prefix` 的前缀回答 `query`，**每次独立不累积**（每次恢复前缀，从不重复 prefill 前缀）。 |
| `stream_ask(query, max_new=400, stop=None) -> Iterator[str]` | `ask` 的惰性生成器版本。 |
| `has_prefix -> bool` / `clear_prefix()` | 是否已设前缀 / 丢弃缓存的前缀。 |
| `encode(text) -> list[int]` / `decode(ids) -> str` | 用模型的 C++ 分词器编/解码。 |
| `set_thinking(enabled)` | Qwen3.5 思考开关。`False` 在 assistant 处预填空 `<think></think>` → **直接作答**(更快、更省 token);`True`(默认)推理并显示 `<think>…</think>`。(消息里的 `/no_think` 软开关对本 checkpoint 不可靠,预填才可靠。) |

```python
llm.set_thinking(False)                 # 关思考：直接作答,4B 快很多
```

**前缀复用示例**（多问答共享一篇文档，前缀只 prefill 一次）：

```python
llm = bllm.load("/models/qwen3.5-4b")
llm.set_prefix(open("report.txt").read())     # 一次性 prefill 这篇文档
print(llm.ask("这份报告的结论是什么？"))
print(llm.ask("它提到了哪些风险？"))            # 复用前缀，不再重复 prefill
```

C++：`bllm::NativeLlm`（`bllm/native_llm.h`，见 [CPP_API.zh.md](CPP_API.zh.md)）。`set_prefix`/`ask` 由引擎内存快照
`snapshot()`/`restore()`（`bllm::NativeHybridEngine` 与 `bllm::NativeEngine`）支撑。


### 服务化原语（自建会话池 / 前缀缓存）

`set_prefix()`/`ask()` 服务的是**一个固定前缀**。要同时持有多个会话状态、每个请求挑一个
（比如一个 OpenAI 兼容服务），就自己驱动快照：

| 方法 | 说明 |
|---|---|
| `snapshot() -> bytes` | 把当前上下文快照成字节串（同 `save_state` 的载荷，但不落盘）。 |
| `restore(blob)` | 恢复快照，之后的生成逐位一致。形状不匹配会报错。 |
| `feed_ids(ids)` | 只喂入 token 不解码（`generate()` 的 prefill 那一半）。 |
| `decode_stream(max_new=256, on_text=None, stop=None) -> str` | 从当前上下文解码（`generate()` 的生成那一半）。 |
| `stream_decode(max_new=256, stop=None) -> Iterator[str]` | 同上的惰性生成器版本。 |
| `cache_align(n) -> int` | **可安全快照的最大前缀长度**，见下方警告。 |
| `prefill_chunk -> int` | prefill 分块宽度；`0` 表示该引擎不分块（不带 prefill 图的 hybrid 包）。 |
| `prefill_pads -> bool` | hybrid（Qwen3.5）：包声明了 prefill 图能处理补齐的块（`model.json` 的 `prefill_pads`），不足一块的提示尾部一次 prefill 走完，不再逐 token 走 decode。旧包为 `False`。 |
| `prefill_min_tail -> int`（可写） | hybrid：尾部至少多少个 token 才补齐走 prefill，更短的逐 token 走 decode。设得比 `prefill_chunk` 大就关闭补齐。 |
| `context_left -> int` | KV/SSM 窗口剩余 token。窗口**就是**上下文，越界报错而非静默丢弃。 |
| `request_cancel()` / `canceled -> bool` | 在 token 边界干净地中断进行中的生成。**线程安全**，可从别的线程调用（比如服务端发现客户端断连）。上下文保持一致，取消后会话可立即复用。 |

> ⚠️ **快照必须打在 `prefill_chunk` 的整数倍上。** dense 引擎把足够长的 token 走批量
> prefill 图、剩余的走单 token decode 图，两者在 int8 下**数值不同**。分段只取决于剩余
> token 数，所以未缓存路径的分块边界必落在 `prefill_chunk` 的倍数上；只在这些点快照，
> 尾部分段才与未缓存时一致。板上实测（Qwen2.5-1.5B，greedy）：对齐切分 **5/5** 复现原答案，
> 不对齐 **1/18**，其中一次把 "Venus is the hottest" 变成 "Earth is the hottest"。
> 用 `cache_align()` 即可，别自己算。带 prefill 图的 hybrid 包（Qwen3.5，分块 32）同理：尾部是补齐走
> prefill 还是逐 token 走 decode，也只看剩余 token 数。不分块的（`prefill_chunk == 0`）任意点都安全。

```python
ids  = sess.encode(prompt)
blob, n = cache.match(ids)             # 你自己的缓存：最长的【已对齐】前缀命中
sess.restore(blob) if blob else sess.reset()

at = sess.cache_align(len(ids))        # 可安全快照的位置
sess.feed_ids(ids[n:at])               # 先喂到边界
cache.put(ids[:at], sess.snapshot())   # 此刻状态 == ids[:at]
sess.feed_ids(ids[at:])                # 再喂剩下的
for piece in sess.stream_decode(256):
    print(piece, end="", flush=True)
```

现成实现见 `docker/serving/`（`cache.py` 的前缀缓存 + `engine.py` 的单 worker 线程）。

## `bllm.NativeVlmSession` — 多模态（Qwen2.5-Omni / Qwen3.5 图文 / 官方 Qwen3-VL、Qwen2.5-VL / PaddleOCR-VL）

```python
vlm = bllm.NativeVlmSession(model_dir)        # 或 bllm.load(...)
```

`bllm.load()` 按**包里是否带 `visual` 塔**路由，而不是按 `arch`。两种包都走这个类：

| 包 | 文本塔 | 模态 | 视觉 token |
|---|---|---|---|
| `arch="omni"`（Qwen2.5-Omni） | dense KV 双图 | 图 / 音 / 视频 | 448px → 256 |
| `arch="hybrid"` + `visual`（Qwen3.5） | Gated-DeltaNet 单图 | **仅图** | 448px → 196 |
| 官方 LLM 2.0 图文包（Qwen3-VL / Qwen2.5-VL） | dense KV 双图（RoPE 在图内） | **仅图** | 448px → 196 / 256 |
| `arch="omni"` + `vision.kind="navit"`（PaddleOCR-VL） | dense KV 双图 | **仅图** | 按图片自己的宽高比：144–512 |

官方图文包的图片直接拉伸到 448×448（与官方运行时一致，不保持宽高比）；图片路径用 Pillow 解码
（装了的话），送进 BPU 的输入与官方运行时逐字节相同。

多模态是**包**的属性、不是解码器家族的属性：同一个 hybrid 文本 `.hbm`，配上视觉塔就是
图文模型。两者的静止图布局是**同一套**（`<vision_start>` + 视觉行 + `<vision_end>`，
图像行走 3-D mrope 位置 `(t, t+row, t+col)`），已对 HF 参考逐位核过。

> **视频只在 Omni 包上可用。** 这里的视频路径是 Qwen2.5-Omni 的 TMRoPE（每格
> `秒数*25` 的时间位置、音视频按 2 秒块交织）；Qwen3.5 用的是**时间戳 token 分隔帧**，
> 是另一套位置分配。对 hybrid 包传 `videos=`/`stream_begin(fps>0)` 会**明确报错**，
> 而不是悄悄按 Omni 那套编出一个看着通顺、其实顺序错乱的答案。

**PaddleOCR-VL 保持每张图的宽高比。**图片按 HF `PaddleOCRVLImageProcessor` 的做法缩放
（`smart_resize` 到 28 的倍数、面积在 `vision.min_pixels` 与 `vision.max_pixels` 之间，Pillow 8 位双三次插值，
两者都逐位一致），视觉塔按这个网格跑，补齐到包里最小的那个 patch 数分档。一行文字还是一行：这种塔的
`vision_tokens`、`vision_image_size` 为 0，`last_image_grid` 报告上一张图占了多少。提示词就是任务：
`"OCR:"`、`"Table Recognition:"`、`"Formula Recognition:"`、`"Chart Recognition:"`。

**属性**：`name`、`vision_tokens`、`vision_image_size`、`has_audio`、`last_decode_tps`、
`last_ttft_ms`（首字延迟，含媒体编码）、`last_ntok`（上一轮实际生成的 token 数）、`streaming`、`tokens_used`、`context_left`（KV 窗口剩余额度）、
`last_image_grid`（PaddleOCR-VL：上一张图占的解码器 token 行列数 `(rows, cols)`）、`last_image_bucket`（PaddleOCR-VL：它跑在哪个 patch 数分档）。

**离线问答**（媒体传文件路径或原始数组：`HxWx3` uint8 帧 / 16 kHz 单声道 float PCM）：

| 方法 | 说明 |
|---|---|
| `chat(text, images=(), audios=(), videos=(), max_new=256, on_text=None, stop=None) -> str` | 文本 + 图/音/视频一轮问答。 |
| `stream_chat(text, images=(), audios=(), videos=(), max_new=256, stop=None) -> Iterator[str]` | 流式版本。 |
| `append_turn(text, images=(), reply="")` | 回放一轮**已经知道回复**的历史——只做 prefill，不解码。给需要"重放对话历史但不重新生成"的调用方用（比如 HTTP 服务端收到客户端重发的完整历史，其中大部分轮次它自己刚生成过，见 `docker/USAGE.zh.md` 图文一节）。留给下一轮的上下文与真的 `chat()` 过一遍完全一样。 |
| `encode(text) -> list[int]` | 纯 tokenizer 编码（不套 ChatML），只用于统计 token 数，不会真的喂进上下文。 |
| `encode_image(image) -> np.ndarray` | PaddleOCR-VL：一张图的解码器行，`[rows*cols, hidden]` float32，行优先（行列数见 `last_image_grid`）；不动对话。 |
| `chat_rows(text, rows, rows_h, rows_w, max_new=256) -> str` | PaddleOCR-VL：图片以解码器行而不是像素给出的一轮——比如浮点参考的图像特征，用来单独测解码器、排除视觉塔。 |
| `set_sampling(...)` / `set_stop(...)` / `set_bpu_priority(...)` / `reset()` | 同 `NativeSession`。 |

**实时输入**（边采集边编码）：

| 方法 | 说明 |
|---|---|
| `stream_begin(fps=2.0, with_audio=True)` | 开始一段实时会话。 |
| `stream_frame(frame)` | 送入一帧 `HxWx3` uint8。 |
| `stream_audio(pcm)` | 送入一段 16 kHz 单声道 float PCM。 |
| `stream_ask(text, max_new=256, on_text=None) -> str` | 就已编入的媒体提问。 |

> **上下文即约束**：KV 窗口就是上下文。2 fps 下视频每秒约耗一个 frame-pair 的视觉 token、音频约 25 token/s；
> 越过 `context_left` 会抛异常而非静默丢弃（丢弃最早 token 会让这类全注意力模型输出乱码）。视觉塔分辨率
> 在离线导出时定死，决定视频预算。

C++：`bllm::NativeVlm`（`bllm/native_vlm.h`，见 [CPP_API.zh.md](CPP_API.zh.md)）。

## `bllm.NativeAsrSession` — 语音识别（官方 Qwen3-ASR）

```python
asr = bllm.load("Qwen3-ASR-0.6B_w8/")         # 官方 S100P 包，解压即用
r = asr.transcribe("meeting.wav")             # {'text': '...', 'language': 'Chinese', ...}
r = asr.transcribe(pcm, language="zh")        # 16 kHz float32 数组，强制语言
for piece in asr.stream_transcribe("clip.flac"):
    print(piece, end="", flush=True)
```

音频可以是文件路径（WAV 在进程内解码，其他格式经 `ffmpeg`），也可以是数组：float32 或
int16，单声道或 `[n, channels]`，采样率由 `sample_rate` 指定（默认 16000，其他会重采样）。

| 方法 | 说明 |
|---|---|
| `transcribe(audio, language=None, context="", *, sample_rate=16000, max_new=0, chunk_seconds=0, on_text=None, rescue_empty=True) -> dict` | 转写。`language` 是名称（`"Chinese"`）或代码（`"zh"`）；`None` 由模型自己说出语言。`context` 是模型可以参考的文字——人名、术语。`on_text(str)` 流式输出。`rescue_empty` 见下文。 |
| `stream_transcribe(audio, language=None, context="", ...) -> Iterator[str]` | 边解码边输出转写；完整结果在 `last_result`。 |

返回值：`text`、`language`（强制的、模型识别出的——长音频跨块时如 `"Chinese,English"`——或模型
没说时为 `""`）、`raw`（模型原文，含 `language X<asr_text>` 头）、`chunks`、`ntok`、
`audio_seconds`、`e2e_ms`、`ttft_ms`、`decode_tps`、`rtf`。**属性**：`name`、
`default_chunk_seconds`、`last_result`。

一次放不进解码器缓存的长音频（`default_chunk_seconds`，1024 token 的包为 40 s）会在安静处切开
——每个切点 ±5 s 内能量最低的 100 ms，与上游 qwen-asr 相同——逐块独立转写后拼接。

**空回答补救**（`rescue_empty`，默认开）：模型偶尔会在一句普通话的第一个字之前就停下，返回空。遇到空回答时，
BLLM 越过这个停止符再解码一次，只有得到的是一句模型有把握的话（至少 6 个不同 token、平均对数概率不低于 −1、
自己正常结束）才保留；静音、噪声、哼声、单音续出来的只是"嗯。""The."之类，照样丢掉、返回空。不影响非空回答，
也只在回答为空时多花几步解码。`rescue_empty=False` 则与官方运行时一样，空回答原样返回。

C++：`bllm::NativeAsr`（`bllm/native_asr.h`，见 [CPP_API.zh.md](CPP_API.zh.md)）。

## 采样参数速览

`temp<=0` → 贪心（argmax）。`top_k`（0=词表大小）、`top_p`、`min_p`、`typ_p` 为候选过滤，`min_keep` 为每个
过滤器保底数量。`rep_pen`（重复）、`penalty_freq`（频率）、`penalty_present`（存在）作用于最近 `penalty_last_n`
个 token。`seed` 默认为 `bllm.SEED_RANDOM`，即每次生成重新取种子 —— 采样器是每次生成新建的，
固定种子会让每一轮重放同一条随机流，temperature 看起来完全不起作用。传入具体的 `seed` 可获得
可复现的采样。
