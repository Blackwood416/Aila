# C++ Qwen3 / Qwen3.5 Hybrid / Qwen4Exp 多模态 HTTP/SSE 服务

`AilaServer` 是跨平台（Windows x64 MSVC C++17 与 Linux x64，见 [Linux HTTP/SSE 服务](Linux-chat-server.md)）的本地与受控局域网多模态推理服务，通过 [InferenceClient / IPC v2](inference-ipc-v2-implementation.md) 启动独立 `AilaWorker`（Windows 为 `AilaWorker.exe`，Linux 为 POSIX 管道托管 `AilaWorker`；对 DiffusionGemma 及多模态模型通过隔离 IPC v1 Worker 托管）。Worker 加载一份 Qwen3 NF4/BF16、Qwen3.5 Hybrid NF4/BF16、Qwen4Exp NF4 或 DiffusionGemma NF4（Text + Vision）权重（亦可通过 `--asr-model`、`--align-model`、`--tts-model`、`--yolo-model` 协同托管或仅以纯多模态模式运行），最多服务 4 个独立 Session；Hybrid 的 DeltaNet 递归矩阵、卷积历史和 host mirror 也归各 Session。服务默认启用基于最长公共前缀（LCP）+ `Truncate` 的跨请求会话增量复用（`--reuse-sessions 1`）。

服务默认监听 `127.0.0.1`（可通过 `--host` 修改，如 `0.0.0.0`），支持 HTTP/1.1、CORS 跨域头（`--cors-origin`）与可选 Bearer 鉴权（`--api-key` / `AILA_SERVER_API_KEY`），并在根路径 `/` 内置 100% 离线 **Unified Console** WebUI 工作台（集成 **Chat / Monitor / Media Lab / Config / Logs** 五大工作区：单聊与多路并发推理对比、会话搜索/分支/重命名/导入导出、`>10K` 长输出增量 Markdown 尾段流畅渲染与剔除 TTFT 的实时/汇总解码 `tok/s`、硬件与 DFlash 2 / MoE 蜂窝监控、实时加载进度与一键保存重启、麦克风语音输入与助手朗读、多模态实验室、运行日志查看与 API 接入示例，可通过 `--no-webui` 关闭）。宿主不链接 AilaLib、SYCL、Aurex 或 oneDNN；设备运行时留在 Worker 进程中。默认由 Scheduler 交替推进独立请求；连续 decode 合批（[continuous-batching](continuous-batching.md)）已支持 `qwen3_nf4`、`qwen3_bf16`、`qwen35_nf4` 与 `qwen35_bf16` 的多行权重复用与核函数批处理加速。

## 构建与运行

先按主项目要求安装 Intel oneAPI、Visual Studio C++ x64 工具链、CMake 和 Ninja。分别构建 Worker 与普通宿主：

```powershell
pwsh -NoProfile -File build.ps1 -BuildDir build-refactor -Config Release -Jobs 6
pwsh -NoProfile -File tools/server/build.ps1 -Parallelism 6
```

第二条命令首次会构建隔离的服务依赖。默认目录为 `build-refactor-server-deps` 和 `build-refactor-server`，不复用历史 HTTP 探针目录。依赖已构建且锁文件校验通过后，可使用：

```powershell
pwsh -NoProfile -File tools/server/build.ps1 -SkipDependencies -Parallelism 6
ctest --test-dir build-refactor-server -C Release --output-on-failure
```

`-WorkerBuildDir`、`-BuildRoot` 和 `-DependencyRoot` 可覆盖这三个目录。构建脚本从 Worker 的 `build_info.json` 读取完整 Git 身份，编译到宿主 hello 校验中；更新或重新提交 Worker 源码后，先重建 Worker，再重建 Server。构建信息与依赖哈希保存在 `server-build-info.json` 和 `dependency-lock.json`。

```powershell
$env:AILA_KV_QUANT = '0'
$env:AILA_VLM_KV_QUANT = '0'
./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaWorker.exe --model ./models/qwen3-0.6B-bnb-nf4-offline --port 8080
```

启动 Hybrid 时可省略 `--backend` 由服务自动检测，也可显式指定；未传 `--model-id` 时默认使用模型目录的规范名（如 `qwen3.5-0.8B-bnb-nf4-offline`）：

```powershell
./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaWorker.exe --backend qwen35_nf4 --model ./models/qwen3.5-0.8B-bnb-nf4-offline --port 8080
```

未量化 Qwen3.5 BF16 checkpoint 使用独立后端名，仍复用 Qwen3.5 的聊天模板、reasoning、会话隔离与资源额度：

```powershell
./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaWorker.exe --backend qwen35_bf16 --model ./models/Qwen3.5-0.8B --port 8080
```

启动 Qwen4Exp（Qwen3.8-Flash-Next）使用 `qwen4exp_nf4` 后端（推荐使用 `tools/server/start-qwen38.ps1`，默认组合 `--sessions 1 --decode-batch-size 1`；需确保 checkpoint 的 `tokenizer_config.json` 包含合法 `chat_template`，否则服务虽可进入 ready，首条聊天请求会返回 `500 invalid_server_configuration`）：

```powershell
./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaWorker.exe --backend qwen4exp_nf4 --model <QWEN38_MODEL_DIR> --context 12288 --prefill-chunk-size 8192 --kv-type auto --sessions 1 --decode-batch-size 1 --port 8080
```

启用 DFlash 2 块并行投机解码（`Qwen4-35B-A3B` 推荐配置，默认在线 NF4 量化并自动关闭内置 MTP；同时支持 greedy 与无损投机采样、多轮前缀快照复用及空闲会话卸载；Prefill 复用 8192 分块且按滑窗尾部自动裁剪捕获显存至 ≤40.2 MB）：

```powershell
./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaWorker.exe --model <QWEN4_35B_MODEL_DIR> --dflash2-model <QWEN4_DFLASH2_DIR> --context 8192 --port 8080
```

加载完成后，stdout 输出包含 `event=ready`、端口、模型名、backend、`kv_type`、`context_tokens`、`max_new_tokens`、`modalities`（含 `vision`）、`reasoning_effort_*` 和 Worker epoch 的 JSON（与 `/health` 对齐）；`/health` 与最终 report 也提供相同字段。所有值参数同时支持 `--flag value` 与 `--flag=value` 写法（`--mtp` 亦支持 `--mtp=auto|on|off`）。后端与模型配置不匹配时启动失败，不自动切换。Ctrl+C 停止接入新请求、取消活动请求、关闭 socket，并等待 Worker 退出。也可指定 `--shutdown-file PATH`，由受控启动程序创建该文件触发关闭；`--report PATH` 将最终状态写成 JSON。没有 HTTP 关闭端点。

主要选项：

| 选项 | 默认值 | 约束 |
| --- | ---: | --- |
| `--config` | `<exe_dir>/aila-server.json` | 可选持久化 JSON 配置文件；启动时仅在文件存在时读取，命令行显式参数优先级高于配置文件；通过 WebUI 或 `/api/config` 保存时创建/原子更新 |
| `--backend` | `auto`（自动识别） | 显式传 `auto` 或省略时，根据 `--model` 目录下的 `config.json`（及 YOLO26 `manifest.json`）通过 `ModelSpec` 自动推断 `qwen3_nf4`、`qwen3_bf16`、`qwen35_nf4`、`qwen35_bf16`、`qwen4exp_nf4`、`diffusion_gemma_nf4`、`qwen3_asr`、`qwen3_forced_aligner`、`qwen3_tts` 或 `yolo26`（纯多模态模式可解析为具体媒体后端或 `multimodal`）；传入具体后端名时跳过自动推断 |
| `--kv-type` | `auto` | `auto`、`bf16` 或 `int8`（`qwen4exp_nf4` 适用） |
| `--llm-device-selector` | 空（继承进程环境） | 仅 LLM Worker 进程的 `ONEAPI_DEVICE_SELECTOR`（如 `level_zero:0`）；与 `--media-device-selector` 配合可在多 GPU 系统上将 LLM 与媒体模型分到不同显卡 |
| `--media-device-selector` | 空（继承进程环境） | 仅 ASR/Align/TTS/YOLO Worker 进程的 `ONEAPI_DEVICE_SELECTOR`（如 `level_zero:1`）；为空时继承服务进程环境。注意：选择器只作用于 `ONEAPI_DEVICE_SELECTOR`，服务进程环境中的 `ZE_AFFINITY_MASK` 等亲和性变量仍会原样传给所有 Worker |
| `--process-priority` | `normal` | 服务进程及子 Worker 调度优先级：`normal`、`above_normal`、`high`（优先级：`CLI > 配置文件 > 环境变量 AILA_SERVER_PRIORITY > normal`）；在初始化 Worker 前应用，使 Windows 子 Worker 同步继承避免桌面进程抢占 |
| `--asr-model` / `--align-model` / `--tts-model` / `--yolo-model` | 空 | 可选协同托管的多模态模型目录；配置任一模态时可省略 `--model` |
| `--asr-max-seq` / `--align-max-seq` / `--tts-max-seq` | 4096 | 32–262144，ASR / ForcedAligner / TTS Worker 最大序列长度 |
| `--log-level` | `info` | `verbose`、`debug`、`info`、`warning`、`error`（未显式指定时回退 `AILA_LOG_LEVEL`）；支持 `/api/config` 热更新并同步到活跃 Worker |
| `--log-file` | 空 | 可选 UTF-8 日志落盘文件路径（stderr 始终输出结构化日志，stdout 仅保留 `ready` 与关闭摘要） |
| `--env` | 无 | 可重复传入 `KEY=VALUE`，在启动 Worker 前写入进程环境；受保护的运行时键自动附加到 `AILA_WORKER_ENV_PASSTHROUGH` |
| `--model-id` | 由模型目录名推导（回退按后端） | 未在 CLI 或配置文件显式指定时，优先取模型目录的规范名（如 `Qwen4-35B-A3B-BNB-NF4`，跳过通用名并做字符清洗，YOLO26 子目录如 `n` 自动补前缀 `yolo26-n`），无效或混杂多模态时回退后端默认名；可覆盖为 1–128 个 ASCII 模型名字符（`A-Z a-z 0-9 . _ / -`） |
| `--host` | `127.0.0.1` | 监听地址（非空且不含空白/控制字符，如 `0.0.0.0`） |
| `--port` | 8080 | 1–65535，监听端口 |
| `--cors-origin` | `*` | CORS `Access-Control-Allow-Origin` 响应头（`*`、指定 Origin，或 `none`/`off` 关闭）；支持持久化到 `restart_required.cors_origin` |
| `--api-key` | 空 | 可选 Bearer 鉴权密钥（拒绝控制字符/换行/NUL）。生效规则见下文鉴权表：命令行显式传 `--api-key ""` 会强制关闭鉴权并阻止回退到 `AILA_SERVER_API_KEY`；省略 `--api-key` 且配置文件 `api_key` 为空时，仍会回退读取启动环境中的 `AILA_SERVER_API_KEY`（通过 WebUI 清除后重启若原启动环境存在 `AILA_SERVER_API_KEY`，重启后会再次生效） |
| `--no-webui` | 关闭=false（默认启用） | 禁用内置离线 WebUI 路由、`/api/config`、`/api/logs` 与 `/api/restart`（使相关端点返回 404） |
| `--open` | false | 绑定 HTTP 监听端口后立即调用默认浏览器打开 WebUI（仅 CLI 生效，不写入 `aila-server.json`；`0.0.0.0` / `::` 自动映射为 `127.0.0.1`） |
| `--tui` | false | 同宿主直接启动终端交互式监控看板（禁用 stderr 控制台刷屏，保持零外部 TUI 依赖；不可与 `--no-webui` 同时使用；自重启时自动保留该参数） |
| `--tui-compact` / `--tui-plain` | false | 以紧凑双行双极头栏或纯 ASCII 无 ANSI 字符模式渲染 TUI 看板（也可在界面内按 `b` 切换紧凑顶栏） |
| `--tui-seam` | `block` | 对角斜线分界与 Banner 徽章样式：`block`（`▟`/`▛` 通用零接缝方块）、`smooth`（Nerd Font / Powerline ``/`` 平滑斜线）、`tri`（`◢`/`◤`） |
| `--tui-refresh-ms` | 250 | TUI 遥测轮询周期（50–5000 ms） |
| `--attach` | 空 | 以独立监控客户端附着到运行中的 `AilaServer`（沿用主 CLI `--api-key`、`--tui-compact`、`--tui-plain`、`--tui-seam`、`--tui-refresh-ms`） |
| `top [URL]` | 子命令 | 独立监控子命令（另支持 `--host`/`--port`、`--view 1..4`、`--demo`、`--dump WxH` 等快捷参数） |
| `--no-warmup` | 关闭=false（默认启用） | 跳过启动阶段模型预热（默认启动时提前完成模型加载 + prefill/decode JIT 预热） |
| `--context` | 4096 | 32–1048576 token（实际可用值仍受模型 `max_position_embeddings` 约束） |
| `--prefill-chunk-size` | 512 / 8192 | 1–8192，单步调度 prefill 分块大小（`qwen4exp_nf4` 默认 8192，其余后端 512） |
| `--mtp` / `--no-mtp` | `auto` | 启用或关闭投机 MTP 解码（支持 `--mtp` / `--no-mtp` / `--mtp=auto|on|off`，适用于 `qwen4exp_nf4`） |
| `--mtp-max-context` | 262144 | MTP 追踪的最大上下文长度（2–1048576，默认仍为 262144） |
| `--cpu-threads` | `clamp(cores/2,1,8)` | `Qwen4Exp` 冷专家 CPU 线程池上限（1–18） |
| `--ple-host-ram` / `--no-ple-host-ram` | `off` | 将 `Qwen4Exp` PLE N-gram 表拷入匿名主机内存，消除磁盘缺页抖动 |
| `--dflash2-model` | 空 | 启用 DFlash 2 外部块并行草稿器目录（支持 `qwen4exp_nf4` 与 `qwen35_*`，纯文本请求同时支持 greedy 与无损投机采样 `temperature > 0` / `top_p` / `top_k <= 64` / `seed`，并支持多轮快照复用与空闲卸载；penalties、`top_k > 64`、`AILA_DEVICE_SAMPLING=0` 与 vision 自动透明回退单 token 解码；启用时与内置 `--mtp` 严格互斥，自动将 MTP 显存置零） |
| `--dflash2-quant` | `nf4` | DFlash 2 草稿器权重精度：`nf4`/`q2`（默认在线 NF4，省 ~360–725 MB 显存）、`bf16`、`q1`、`q3` |
| `--dflash2-gpu-codebooks` / `--no-dflash2-gpu-codebooks` | `off` | 将 DFlash 2 选择器码本（约 242.5 MB）保留在显存而非主机 mmap（默认关闭） |
| `--sessions` | 4 | 1–4 个同时占用的请求槽 |
| `--decode-batch-size` | 1 | 1–4，且不超过 sessions；同 LoadedModel/固定 adapter 的就绪 decode 行上限 |
| `--reuse-sessions` | 1 | `0/1`；默认开启，基于最长公共前缀（LCP ≥ 90%）+ `Truncate` 增量复用已完成 token 前缀（`qwen3_nf4`、`qwen3_bf16`、`qwen35_nf4`、`qwen35_bf16`、`qwen4exp_nf4` 均支持）；弱匹配且存在空闲槽位时优先保留既有缓存并新开槽位，槽位满载时按最短未锁定缓存优先淘汰（`POST /api/cache/lock` 可显式锁定保护重要长前缀会话，全锁定满载时返回 `429`）；传入 `--reuse-sessions 0` 可关闭 |
| `--max-device-bytes` | 0 | Context 显式 device USM 上限，包含权重/缓存/执行 scratch；0 不启用 |
| `--max-pinned-host-bytes` | 0 | Context 显式 pinned host USM 上限；0 不启用 |
| `--max-session-host-bytes` | 0 | 全部 Session host mirror payload 上限；0 不启用 |
| `--max-new-tokens` | `auto` (`0`) | 每请求生成上限：`0` / `auto` 动态跟随有效上下文（`context − 1`），或显式指定 `1..1048576`（超过有效上下文时自动缩至 `context − 1`）；HTTP 请求省略 `max_tokens` 时亦自动按剩余上下文适配 |
| `--default-temperature` | 0.6 | 0–2，请求未传 `temperature` 时的默认值 |
| `--max-body-bytes` | `auto` (`0`) | 聊天请求体与渲染后 prompt 的应用层字节上限：`0` / `auto` 按当前上下文自动缩放（`[2 MiB, 32 MiB]`，4K–32K 为 2 MiB，64K 为 4 MiB，128K 为 8 MiB，256K 为 16 MiB，512K 及以上饱和为 32 MiB），或显式指定 `65536..33554432`（32 MiB）；Drogon 框架层对所有请求（含视觉与媒体路由）的请求体/内存上限为 64 MiB |
| `--max-output-bytes` | `auto` (`0`) | 序列化输出字节上限：`0` / `auto` 按有效 `max_new_tokens` 自动缩放（`[256 KiB, 256 MiB]`），或显式指定 `4096..268435456`（256 MiB）；预留 2048 字节错误收尾 |
| `--stream-buffer-bytes` | 524288 | 32768–16777216（32 KiB–16 MiB），Trantor 待写数据门限 |
| `--stream-stall-ms` | 30000 | 100–300000，持续无法接纳下一帧的 SSE 停滞超时（ms） |
| `--request-timeout-ms` | 0 | `0`（不限制）或 `1000–86400000` ms，按无进展空闲时长滑动计算 |

Server 要求 Worker 的 `allocation_limits_v1` 能力，并检查额度确认。`/health` 与最终 report 的 `memory` 回显上限、加载完成时的模型 device 分配以及每 Session 的 device/host 预留；这些字段不表示当前 RSS 或 WDDM 驻留显存。配额范围、增长峰值及失败恢复见 [执行资源](execution-resources.md)。

可用 `--memory-sample-ms 100` 开启独立的运行时USM采样，默认0关闭，允许100–60000ms。启用后 `/health` 增加带状态、年龄和停止标记的 `runtime_memory` 缓存；HTTP线程不作内存RPC。busy/未初始化不表示零占用，查询失败停止采样并保留错误。字段和限制见 [运行时分配快照](runtime-memory.md)。

`--decode-batch-size 2..4` 在启动时要求 Worker 的 `continuous_batching_v1` 能力；不支持、数值越界或未精确回显时启动失败。默认 `1` 保持旧配置帧，不要求该能力。`/health`、ready 消息和最终 report 的 `max_decode_batch_size` 回显配置上限，不表示实际批次大小。prefill 仍独立分块轮转，取消、输出背压、请求槽和资源额度保持各请求的边界。`qwen3_nf4`、`qwen3_bf16`、`qwen35_nf4` 与 `qwen35_bf16` 在 `B=2..4` 下使用多行权重复用；`qwen4exp_nf4` 不支持原生连续合批，但配置合法的较大批上限不会在协议层被自动拒绝，调度器会逐行推进（`tools/server/start-qwen38.ps1` 默认选用 `--sessions 1 --decode-batch-size 1`）。Qwen3 的 `AILA_PROFILE_Q3_DECODE=1`、Hybrid 的旧单序列诊断及 legacy linear 模式回退为单请求执行；强制单行请配置 `--decode-batch-size 1`。该选项属于服务配置，不是 HTTP 请求 JSON 字段；多 LoRA 与分页 KV 不由本开关启用。

## HTTP 接口

| 方法与路径 | 行为 |
| --- | --- |
| `OPTIONS *` | CORS 预检请求，在鉴权与路由校验前直接返回 `204 No Content`（`Cache-Control: no-store`）；启用 CORS 时附带 `Access-Control-Allow-*` 响应头（无需 `Authorization`） |
| `GET /`、`/index.html`、`/app.css`、`/i18n.js`、`/markdown.js`、`/extras.js`、`/monitor.js`、`/app.js`、`/logo.svg`、`/banner.svg`、`/favicon.svg`、`/favicon.ico` | 内置离线 Unified Console WebUI（早期启动加载进度页、中英文 i18n、单聊/多路并发推理对比、`>10K` 长响应增量尾部 Markdown 渲染、剔除 TTFT 的解码速度指示、VL 视觉对话最多 16 张图片上传/拖拽/`Ctrl+V` 粘贴与缩略图预览、首 Token 前排队/Prefill 等待指示、麦克风语音输入、助手气泡一键朗读、Monitor 实时监控工作区、Media Lab、Config 与 Logs 查看器、API Key 登录弹窗与友好错误引导）；开启 `--api-key` 时静态资源仍公开可访问，`--no-webui` 时返回 404 |
| `GET /api/telemetry` | 查询服务端实时遥测 JSON（含 `model`、`state`、`speed.decode_tok_per_s` / `last_decode_tok_per_s` / `prefill_tok_per_s` / `last_ttft_ms`、`hardware`、`engine` 含 `dflash2_*` 状态/量化/块宽/显存与 MoE 驻留率、`slots`、`recent_requests`；其中 `decode_tok_per_s` 与 `last_decode_tok_per_s` 均从首 token 之后起算，剔除 TTFT）；受 `--api-key` 保护，`--no-webui` 时返回 404 |
| `GET /api/config`、`POST /api/config` | 读取或保存持久化服务配置（含 `env_catalog`、`active`/`saved` 的 `env` 与 `active_env_effective`），明确区分即时生效参数（`immediate`：`model_id`、`log_level`、`default_temperature`、`max_new_tokens` 等）与需重启生效参数（`restart_required`：模型/多模态路径/环境变量 `env`/日志路径/后端/KV/监听/`cors_origin`/`api_key` 等）；`GET` 响应仅对专用 `api_key` 字段做脱敏（返回 `api_key_configured` 布尔值而不回传明文 `api_key`，而 `env` / `active_env_effective` 会按路径回显实际值，该接口受 Bearer 鉴权保护）；`POST` 省略 `api_key` 时保留现有密钥，传空串 `""` 清除；初始化中 `POST` 返回 503，`--no-webui` 时返回 404 |
| `POST /api/restart` | 可选应用并持久化配置 JSON 后返回 `202 Accepted`（含目标 `host`/`port`），随后优雅关闭 Worker 与监听端口并以纯净 OS 环境块 + `--worker` + `--config` 自重启进程；初始化中返回 503，`--no-webui` 时返回 404 |
| `GET /api/logs` | 查询结构化日志环形缓冲区（支持 `since`、`limit` 1..500、`level` 过滤）；`--no-webui` 时返回 404 |
| `GET /health` | 公开健康探针（开启 `--api-key` 时仍无需鉴权，附带 `auth_required` 布尔标记）：早期 HTTP 绑定后模型加载期间返回 503（`status="initializing"`、`initializing=true`、`init_stage`、`init_detail`、`planned_modalities`）；全部就绪返回 200；停止或 Worker 故障返回 503，附 `modalities` 状态、请求、配置摘要、IPC 和连接计数 |
| `GET /v1/models` | 返回当前已加载模型（LLM 及已配置的 ASR/Align/TTS/YOLO）的 OpenAI 风格模型列表；所有条目均携带 `id`、`backend`、`modality`、`vision`、`reasoning_effort_supported`、`reasoning_effort_levels`、`default_reasoning_effort` 元信息（媒体模型默认 `id` 亦由其目录名推导并去重，初始化期间返回 503 `server_initializing`） |
| `POST /v1/chat/completions` | `application/json` 请求；完整 JSON 或 SSE 响应；加载含视觉编码器的 Qwen3.5 Hybrid（NF4/BF16）或 DiffusionGemma NF4（未设置 `AILA_DG_RELEASE_VISION=1`）时支持 OpenAI 风格 `image_url` / `image`（`data:image/...;base64,...`）多模态对话（纯多模态模式未加载 LLM 时返回 503 `model_not_loaded`） |
| `POST /v1/audio/transcriptions` | Whisper 兼容语音识别（支持 `multipart/form-data` `file` 或 JSON `audio_base64`，支持 `segment_sec` 与 `past_text_conditioning`，返回 `json`/`verbose_json`/`text`） |
| `POST /v1/audio/alignments` | Qwen3-ForcedAligner 强制时间戳对齐（支持 `multipart/form-data` `file`+`text`+`language` 或 JSON `audio_base64`，返回字/词级毫秒 `start_ms`/`end_ms` 列表） |
| `POST /v1/audio/speech` | OpenAI 兼容语音合成（`application/json` `input`，支持 `speaker`/`voice`、`instruct`、`reference_audio_base64`/`voice_clone_mode` 声音克隆与采样参数，返回 `audio/wav` 或原始 `pcm`） |
| `POST /v1/vision/detections` | YOLO26 目标检测（支持 `multipart/form-data` `image`/`file` 或 JSON `image_base64`/`image_url`，返回边界框、置信度与类别） |

### 终端交互监控（`--tui` / `AilaServer top`）

- **同宿主直启**：`AilaServer --model <path> --tui` 在后台线程运行 HTTP/SSE 服务、主线程运行黑白双极斜切监控界面（左暗右明对角布局、SVG 还原盾牌 `AILA X` 徽章、5 阶灰度 MoE 蜂窝图），退出按 `q` / `Ctrl-C` / `Esc` 即优雅关闭服务端与 Worker。
- **独立附着 / 静态快照**：`AilaServer top [http://127.0.0.1:8080]` 或 `AilaServer --attach URL` 通过明文 HTTP/1.1 轮询 `/api/telemetry`、增量 `/api/logs?since=` 与 `/api/config`（支持 `--api-key` 或 `AILA_SERVER_API_KEY`；也提供 `--dump WxH` 与离线演示工具 `AilaTuiPreview --demo`）。
- **快捷键与遥测**：`1–4` 切换总览 / 请求 / 日志 / 配置视图，`j/k` 或方向键选择与滚动，`PageUp`/`PageDown` 翻页日志，`Enter`/`+`/`-` 热修改即时配置项（`log_level`、`default_temperature`、`max_new_tokens`、`stream_stall_ms`、`request_timeout_ms`），连按两次 `r` 触发 `/api/restart`，`b` 切换紧凑顶栏，`s` 切换对角斜线样式（`▟` 方块 / `` Powerline 平滑斜线 / `◢` 三角），`d` 在 `--demo` 模式切换预览场景，`Space`/`p` 暂停刷新，`f`/`a` 过滤或锁定日志尾行，`q` / `Ctrl-C` / `Esc` 退出；Overview 同步展示剔除 TTFT 的 `decode_tok_per_s` 与 DFlash 2 启用状态 / 块宽。

当启用 `--api-key`（或 `AILA_SERVER_API_KEY` / `aila-server.json` 中的 `restart_required.api_key`）时：

| 来源组合 | 最终鉴权行为 |
| --- | --- |
| CLI `--api-key <非空>` | 启用鉴权（优先级最高） |
| CLI `--api-key ""` | 关闭鉴权，且阻止回退到配置或 `AILA_SERVER_API_KEY` |
| 省略 CLI，配置 `api_key` 非空 | 启用鉴权 |
| 省略 CLI，配置 `api_key` 为空或缺省 | 若进程环境中存在非空 `AILA_SERVER_API_KEY` 则回退启用；否则关闭（注意 `POST /api/restart` 继承原启动环境） |

- **公开端点（无需鉴权）**：`OPTIONS *`（CORS 预检）、`GET /health` 以及 `--no-webui` 未关闭时的静态 WebUI 资源（`/`、`/index.html`、`/app.css`、`/i18n.js`、`/markdown.js`、`/extras.js`、`/monitor.js`、`/app.js`、`/logo.svg`、`/banner.svg`、`/favicon.svg`、`/favicon.ico`）。
- **受保护端点（必须携带 `Authorization: Bearer <apiKey>`）**：`/v1/models`、`/v1/chat/completions`、`/v1/audio/transcriptions`、`/v1/audio/alignments`、`/v1/audio/speech`、`/v1/vision/detections`、`/api/telemetry`、`/api/cache/lock`（POST `{session_id, locked}`）、`/api/config`（GET/POST）、`/api/logs`、`/api/restart`。缺少或密钥不匹配时使用常量时间比对拒绝并返回 HTTP `401 Unauthorized`（响应头 `WWW-Authenticate: Bearer realm="AilaServer"`，错误码 `invalid_api_key`）。
- 开启 CORS 时（默认 `--cors-origin *`，设为 `none`/`off` 可关闭），所有普通 JSON、SSE 流式、401/4xx/5xx 错误及 `OPTIONS` 预检响应均携带 `Access-Control-Allow-Origin`、`Access-Control-Allow-Methods: GET, POST, OPTIONS`、`Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With` 与 `Access-Control-Max-Age: 86400`。

示例：

```powershell
$request = @{
    model = 'qwen3'
    messages = @(@{ role = 'user'; content = '用一句话解释为什么天空是蓝色的。' })
    max_tokens = 64
    temperature = 0
} | ConvertTo-Json -Depth 6
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($request))
```

需要流式输出时，增加 `"stream":true`；增加 `"stream_options":{"include_usage":true}` 可在结束前获得 usage 帧。每条 SSE 记录使用 `data: <JSON>\n\n`，最后为 `data: [DONE]\n\n`。先发送 assistant role，再发送 `content` / `reasoning_content` 或 `tool_calls` 增量；正常终态 `finish_reason` 为 `stop`、`length` 或 `tool_calls`。终态之后仅发送可选 usage 和 `[DONE]`。启用 include_usage 时，普通 chunk 带 `usage:null`，最终 usage chunk 的 `choices` 为空数组；未启用时省略 usage 字段。

支持字段：

| 字段 | 语义 |
| --- | --- |
| `model`、`messages` | 必填；model 必须等于 `--model-id`，messages 为 1–16384 条消息 |
| 消息 `role` | `system`、`developer`、`user`、`assistant`、`tool` |
| 消息 `content` | 字符串，或含 1–2048 个内容段的数组（`{ "type":"text", "text":"..." }`）；加载支持视觉编码器的模型时，`user` 消息额外支持最多 16 个 `{ "type":"image_url", "image_url":{"url":"data:image/...;base64,..."} }` 或 `{ "type":"image", "image":"data:image/...;base64,..." }` 图片段（兼容旧 Worker 时回退 8 个；单图 ≤ 16 MiB、视觉请求体整包 ≤ 64 MiB，拒绝 `http://`/`https://`/`file://` 以防 SSRF）；携带非空 tool_calls 的 assistant 可省略或传 null |
| 消息 `name`、`reasoning_content` | name 为 1–128 字节字符串；reasoning_content 仅允许 assistant 消息 |
| assistant `tool_calls` | 1–512 个 `{id,type:"function",function:{name,arguments}}`（ID ≤ 256 字节）；arguments 必须是严格 JSON object 的字符串（≤ 4 MiB） |
| tool `tool_call_id` | 必填，关联当前未完成的 assistant 调用（同一轮待处理调用内 ID 唯一、结果不可重复，全部结果返回后才能开始下一普通消息；跨不同 assistant 轮次允许客户端复用如 `call_0` 的短 ID） |
| `tools` | 至多 512 个 function 定义；name 唯一，1–128 个 ASCII 字母、数字、下划线或连字符；可选 description 最多 128 KiB，parameters 为最多 4 MiB 的 JSON object，省略时为 `{}`；仍受总请求体额度约束 |
| `tool_choice` | `auto`（默认）、`none`、`required`，或 `{ "type":"function", "function":{"name":"..."} }`；required 必须提供工具，指定函数必须存在 |
| `parallel_tool_calls` | boolean，默认 true；false 时最多返回一个调用；这是输出约束，不控制 GPU 调度并发 |
| `stream` | boolean，默认 false |
| `stop` | 字符串或 1–4 个非空字符串数组（每条 ≤ 256 字节），命中止序列后提前停止 |
| `stream_options.include_usage` | boolean，仅允许与 stream=true 同用（亦支持 `include_obfuscation`）；默认 false |
| `max_tokens` / `max_completion_tokens` | 正整数，二选一；默认 min(512, 服务生成上限)，prompt + 生成额度必须放入 context |
| `temperature` | 可表示为 float 的非负有限数，正数转换后不能为 0；0 为 greedy，默认 0.6 |
| `top_p`、`top_k` | top_p ∈ (0,1] 且转为 float 后不为 0，默认 0.95；top_k 为 0–INT32_MAX 整数，默认 20 |
| `seed` | 0–UINT64_MAX 整数；每个请求独立 RNG |
| `repetition_penalty` | 可表示为 float 的正有限数，转换后不能为 0；默认 1 |
| `presence_penalty`、`frequency_penalty` | 可表示为 float 的有限数，默认 0 |
| `n` | 仅支持 1 |
| `store` | 可选，仅接受 `false` 或 `null`（兼容 OpenAI 客户端，不持久化会话） |
| `enable_thinking` | boolean，默认 false；控制可信模型模板的 thinking 开关 |
| `reasoning_effort` | 可选字符串（如 `"none"`/`"low"`/`"medium"`/`"high"` 等）；在未显式指定 `enable_thinking` 时影响 thinking 开关与推理力度，但最终若预算为 `0` 仍强制关闭 thinking |
| `max_thinking_tokens` / `thinking_budget` / `thinking_budget_tokens` | 三选一；`-1` 仅关闭预算上限、`0` 强制关闭 thinking、正整数限定 reasoning 内容 token；未显式提供 `enable_thinking` 时正预算开启 thinking |

未知字段、重复键、错误类型、非法 Unicode、非有限数、额外 JSON 文本均拒绝。音频/视频对话输入、远程图片 URL、logprobs、response_format 和请求侧模板覆盖尚未支持。模板优先使用 `tokenizer_config.json` 中的可信 `chat_template`；缺少时 Qwen3 使用固定 ChatML fallback，带工具或工具历史时使用工具感知版本，Hybrid 使用项目已有 `qwen35-fixed-v20` 模板。HTTP 不读取独立 `chat_template.jinja`，也不接受环境变量或请求参数覆盖模板；因此不承诺与该独立文件渲染的 prompt token 相同。检查点自带模板负责渲染相应工具能力；服务不尝试改写任意 Jinja 模板的语义。

工具定义传入可信模板，服务返回调用给客户端处理。例如：

```json
{
  "model": "qwen3",
  "messages": [{"role": "user", "content": "查询北京天气"}],
  "tools": [{"type": "function", "function": {
    "name": "weather",
    "description": "查询城市天气",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
  }}],
  "tool_choice": {"type": "function", "function": {"name": "weather"}},
  "parallel_tool_calls": false,
  "max_tokens": 192,
  "temperature": 0
}
```

支持 Qwen JSON 风格 `<tool_call>{"name":"weather","arguments":{"city":"北京"}}</tool_call>` 和已有 XML 函数/参数形式。JSON 形式保留参数对象的原始字节，包括高精度小数和负零；XML 沿用公共解析器的值转换规则（普通标量是字符串，JSON object/array/bool/null 等保留 JSON 值）。服务校验完整块、严格 JSON object 参数、声明的函数、指定函数与调用个数；不会校验参数是否满足 JSON Schema，也没有约束解码。`function.strict=true` 返回 400，`strict=false` 可以省略或显式提供。

响应 `message.tool_calls` 包含响应内稳定的 `id`、`type` 和 `function:{name,arguments}`；arguments 是 JSON 字符串。只有调用且无可见文本时 `content:null`，reasoning 仍独立。正常调用使用 `finish_reason:"tool_calls"`；已到生成上限且调用完整时保留 `length`。没有工具或选择 none 时沿用普通 tokenizer 解码与文本输出，解码后可见的意外工具块作为文本保留。Server 不执行函数。

启用工具时，HTTP 解码保留 tokenizer 中独立的 `<tool_call>` / `</tool_call>` token，也接受与普通 BPE 标签混合的输出。该处理只作用于工具 HTTP 请求；公共 Tokenizer 和旧 ABI 的解码规则保持原样。排查格式失败可在启动 Server 前设置 `AILA_SERVER_TOOL_DIAGNOSTICS=1`：WARN 日志包含请求 ID、具体原因及最多 4096 字节的 JSON 转义工具块，可能包含模型生成的参数内容，默认关闭。

SSE 在完整工具块验证后发布调用；较长参数再按最多 1024 个原始 UTF-8 字节拆分，保证每帧不超过 HTTP 的 256 KiB 交付上限。首个工具 delta 带 index/id/type/name，后续同 index 只带 arguments 片段，客户端按 index 拼接。所有帧计入既有序列化输出预算。未闭合或损坏的块、未声明函数返回 502 `invalid_tool_call`；未满足 required/指定函数或违反 parallel=false 返回 `tool_choice_violation`；超过 512 次调用返回 `tool_call_limit_exceeded`。后续错误仍走唯一的 error + `[DONE]` 终态，客户端应将该请求视为失败。

下一轮把 assistant 的 tool_calls 与每个调用对应的 `role:"tool"` 消息放回 messages。工具结果可以按任意顺序到达，但不能缺失、重复或引用不存在的调用；可选 name 必须匹配调用名称。历史函数不必出现在本轮 tools 中，允许工具集合变化。

thinking budget 的标记来自可信 tokenizer，结束序列计入总输出额度与 usage。剩余空间放不下完整结束序列时，可以提前以 `length` 完成；具体强制关闭、RNG 和 KV 语义见 [请求级预算](thinking-budget.md)。

Hybrid 固定模板沿用项目的 `preserve_thinking=true` 默认值，保留并规范化 assistant 历史中的 inline 或独立 reasoning；本轮未实现历史思维块自动剥离。`<|think_on|>` / `<|think_off|>` 文本开关可覆盖 `enable_thinking`，服务根据渲染后的实际后缀判断是否已进入 reasoning。0.8B 与 4B 的 HTTP 默认均显式关闭 thinking，开启后 reasoning token 同样计入生成额度。结束 token 从 tokenizer 获取并去重，不复用 Qwen3 的硬编码 ID；本地 Hybrid 检查点同时使用 `<|im_end|>`（248046）和 `<|endoftext|>`（248044）。包含 `vision_config` 与视觉权重的 Qwen3.5 Hybrid（NF4 与 BF16）在 Worker 内自动共用已加载的 `LoadedModel` 权重初始化 `Qwen35VisionEncoder`，通过 IPC v2 `vision_chat_v1`（`session.vision_encode` / `session.vision_apply`）完成图片编码与每会话 MRoPE / embedding override 注入，并通过 `/health` 的 `modalities.vision` 与 `/v1/models` 的 `vision` 标志对外暴露；纯文本模型及纯文本请求仍严格沿用原有 `max_body_bytes` 与前缀复用快路径。

usage 的 `prompt_tokens` 包括完整模板化输入，`completion_tokens` 来自 Worker 的生成摘要，包含输出控制 token 和 reasoning token；它不等于文本字符数。正常生成因长度结束且最后 token 只构成合法 UTF-8 字符的前缀时，用一个 U+FFFD 收尾；非法 UTF-8、StopToken 时不完整字符及异常断流返回错误。

未开始 SSE 时，错误使用非 2xx JSON：例如 400 参数错误、404 模型名错误、413 body 超额、415 类型错误、429 请求槽占满、503 Worker 不可用、504 `request_timeout`。SSE 已开始后，Worker/输出解析失败及请求空闲超时（当配置非零 `--request-timeout-ms` 时）均优先发送 `data: {"error":...}` 与 `[DONE]`，没有命名的 `event: error`，也不伪造成功 finish_reason。客户端断开、持续慢读、超时宽限期后仍无法交付或服务关闭直接终止连接；此类客户端可能收不到最终事件。HTTP parser 自身的错误响应格式由 Drogon 决定。

## 并发、背压与生命周期

两个 HTTP IO loop 只处理 socket、少量 host 状态和计时器。固定大小的 job pool 负责 tokenization、创建 Session、提交请求与读取 token。IO loop 不执行模型推理、不等待 IPC RPC。

每个请求只有一个最多 256 KiB 的跨线程待交付帧，生产线程等它被接受后才读取下一条 IPC token。IO loop 用 Trantor `pendingWriteBytes()` 读取实际待写队列，检查下一帧的 HTTP chunk 开销，并预留 5 字节结束块。超过门限时暂停消费；持续超过 stall 时间则取消该请求。下游停止读取会经 IPC 的累计 ACK/credit 回传压力；其他请求拥有各自的通道状态和额度。

每条连接仅服务一个应用请求，所有响应声明 `Connection: close`。同连接复用、同包或延迟到达的第二个请求会关闭该连接。`Expect: 100-continue` 支持正常传入单个请求。Drogon 1.9.11 内部 close=true 会跳过 async stream callback，因此 SSE 使用应用持有的关闭路径：写完结束块后 half-close，等待连接关闭或最多 2 秒 drain。SSE 请求槽在 job 与 IO 清理都完成后归还。

请求空闲超时（`--request-timeout-ms`，默认 `0` 不限制；显式配置 `1000..86400000` ms）采用独立 IO 计时器按“无进展空闲时长”滑动计算：每次会话就绪、视觉编码/提交或收到新 token 均顺延期限，因此持续吐字的流式长思考不会因总耗时超过阈值被中断；真正触发超时时先进入短暂优雅收尾窗口（未发响应头返回 HTTP 504 JSON，SSE 已开始则发送 `data: {"error":...}` + `[DONE]` 后半关闭），宽限期内仍未交付再强关连接。单次等待超时不主动杀掉共享 Worker。Session 异步释放后可能短暂占用容量，创建新 Session 遇到 ResourceLimit 时允许 2 秒重试窗口；取消与最终 JSON / `[DONE]` 接纳使用同一把锁，避免成功终态与取消同时被记录。

关闭顺序是停止准入、取消请求/关闭连接、等待 Worker Shutdown、join 请求线程池、确认请求和连接集合排空，再退出 IO loop。客户端主动取消请求后，底层会话回滚至已提交校验的 KV/状态前缀（并在重复 prompt 场景下保留 N-1 快照），供下一轮续用。Worker 故障使未完成请求失败，后续推理默认返回 503（便于开发态保留 `/health` 故障现场与转储排查）；生产环境若挂接 Windows 任务计划程序 / NSSM / systemd / 容器守护进程，建议显式设置 `AILA_SERVER_EXIT_ON_WORKER_FAULT=1`，连续两次 500 ms 轮询检测到 LLM Worker 处于 `Faulted`/`Closed` 时服务端将以退出码 `3` 主动退出并触发守护进程自动重启恢复。

## 依赖与额度边界

固定依赖为 Drogon 1.9.11、Trantor 1.5.24、JsonCpp 1.9.6、zlib 1.3.1；框架静态链接、CRT 使用 `/MD`，关闭 TLS/DNS/ORM。构建锁记录源 archive SHA512、补丁 SHA256 与产物 SHA256。三处本地补丁分别转发 Windows listener 回调、提供 IO-loop-only 待写字节查询，以及在写回调分发前重新检查写事件是否仍启用；源码和哈希随仓库保存。

`pendingWriteBytes()` 对 memory/async 节点求和；遇到未支持的 TLS、文件、同步流节点返回 SIZE_MAX，由服务关闭连接。它不把 bytesSent 当作客户端消费确认。Channel 补丁处理同批事件中读回调先禁用写入的情况，避免继续调用陈旧的写就绪回调；有效写事件仍正常分发。构建另使用保留原始输出字节的 `/showIncludes` 探针，修正本机 CMake/MSVC 输出编码导致的头文件依赖丢失；脚本检查 Ninja 依赖有效。

聊天请求体与渲染后 prompt 的应用层上限默认按上下文自动缩放（`--max-body-bytes` 默认 `0`/`auto`，在 2 MiB–32 MiB 间随上下文线性扩展，256K 上下文自动为 16 MiB，也可显式配置 `65536..33554432`）；Drogon 框架层的请求体与内存上限为 64 MiB（视觉请求与媒体路由 `/v1/audio/*`、`/v1/vision/detections` 受此上限约束），连接上限 128。正常输出以 `maxOutputBytes−2048` 分别限制原始生成文本和序列化输出，预留 2048 字节用于错误收尾；SSE 累计预算包括 `[DONE]`。输出预算、单帧额度和 Trantor 额度是各自的 payload 限制，**不是总 RSS 或显存上限**。它们不覆盖内核 socket buffer、Drogon 全部 header/parser 内存、allocator、权重、共享 scratch 和 oneDNN/driver 分配。非流式 JSON 有单独的输出预算，不使用 SSE 的 pending 门限。单独限制连接数并不能证明全部 HTTP 内存已精确有界。

远端 Hybrid 固定关闭 recurrent snapshots，必要 host mirror 仍保留。IPC 可协商 `session_context_v1` 执行 reset/truncate；Hybrid 没有可用 checkpoint 时 truncate 返回实际恢复长度0，调用方须重新补算上下文。因此对 Hybrid 模型（`qwen4exp_nf4` / `qwen35_*`）启用 `--reuse-sessions 1` 时，客户端应**保持 `system` 提示词及稳定前缀逐字节不变**，将动态时间戳、轮次状态或工具结果追加在对话尾部：GDN 循环状态快照仅在已提交的序列长度边界记录，若只改动 `system` 末尾单个字段，即便前缀 LCP 达到 99% 也会因找不到 `<= lcp` 的检查点而触发 `trunc_restored=0`（整段重算 prefill，命中率降至 0%）；而保持不变前置前缀并在尾部追加新轮次时，可稳定命中最近检查点仅增量 prefill 新增末尾 token。`sessionReservationBytes` / `cacheBytes` 包含 Full KV、递归矩阵和卷积状态的 device payload；host mirror 受Session数及独立的 `--max-session-host-bytes` 限制，未纳入device字节额度，host上限为0时不启用字节限制。进程内 Hybrid 默认4个快照的API不受此设置影响。

本服务当前用于本机或受控局域网 HTTP/1.1 文本与多模态推理（已支持 CORS 跨域、`--api-key` Bearer 鉴权以及文本、ASR 语音识别、TTS 语音合成、YOLO 目标检测接口）；TLS、HTTP/2、代理环境、持久连接、远程 URL 媒体拉取、完整内存准入和长期压力/性能分布仍需后续实现或验收。新增 decode 合批先完成独立数值与功能边界检查，再安排集中压力测试。

## Socket 验收

本轮新增 `tests/server/batching_socket_tests.py`，最终 CPU Fake Worker HTTP 复核已通过默认、显式 1、2、4 配置、健康报告、独立请求语义及非法参数检查。最终主 CPU 组 20 项（含旧 ABI）、Server CPU 组 4 项、trace 38 项、policy trace 6 项及 MSVC SDK 检查均通过。Fake 后端不具备原生合批执行器，该脚本验证配置与回退边界。既有 socket runner 新增 `--decode-batch-size`，可在限定用例中验证合批开启时的服务行为。

底层四种模型/权重配置已通过 288 行完整 logits、64,576,512 个值的对照，最大绝对误差和归一化 RMS 误差均为 0；冻结 B1 对照每种配置的每侧 12 个请求、96 个生成 token 完全一致。`4→3→2→1` 动态缩批、合计 28 行独立 Request 重放，以及前向后 pinned 额度拒绝时整批 reset、不发布部分结果、唯一终态和非成员恢复均通过。具体模型和证据见 [连续 decode 合批](continuous-batching.md)。

真实 Server/Worker 的四模型 HTTP 各通过 7 项功能用例，合计 28 项。上限 1 与 4 下单请求的 JSON/SSE 结果一致，1/2/4 并发、断连请求取消与同组请求完成、请求槽复用，以及活动请求关闭的唯一保留 outcome 均通过；两个 Worker 的 trace 已分别关联到参考阶段和上限 4 的功能阶段。

HTTP trace 在 Qwen3 0.6B NF4、Qwen3.5 0.8B NF4、Hybrid BF16 文本夹具上均观察到执行批宽 2、3、4；4B NF4 本轮为 2、3。4B 已通过四并发用例及上限 4 配置，其原生 B4 由后端和 Request 用例验证，本轮 HTTP 未观察到 B4。有限功能验证不提供吞吐、尾延迟或长期稳定性结论。

预热后的性能与生命周期测量使用 `tools/server/service_benchmark.py`。该工具为每个 prompt/seed 先建立独立单请求参考，再测 1/2/4 并发的短请求与长短混合请求；保存原始 SSE、逐请求时刻、health、进程内存/句柄采样和最终报告。示例：

```powershell
python tools/server/service_benchmark.py --server ./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaWorker.exe --model ./models/qwen3-0.6B-bnb-nf4-offline --output ./tmp/refactor/service-q3 --mode probe
```

默认 probe 只生成两条短串行请求，不提供性能或长期稳定性结论。它限制 context≤512、生成≤16 token、最多60秒，并先经过 `gpu_run_guard.py` 的系统故障检查；存在未审查证据时阻断启动。只有调查与低压力验证完成后才使用 `--allow-stress --mode benchmark|lifecycle|both`，此开关不会清除已有故障。压力模式保留 1/2/4 和 mixed 场景，默认整轮300秒，`--max-run-seconds`可设置明确上限；超过期限请求关闭服务，仍未结束则仅终止本次 Job。

runner 默认限制显式 device USM 为 probe 4 GiB / stress 8 GiB、pinned host 16 MiB、Session host payload 256 MiB，可用相应 `--max-*-bytes` 正整数覆盖。这些不是总显存/RSS 限制。机器固定目录的进程锁、启动/结束状态和系统证据阻止未收尾或故障后的自动重跑，不能控制其他不使用该守卫的 GPU 程序，也不能保证防止系统 bugcheck。JSONL fsync、原子 JSON 和 active-batch 记录纳入观测成本；不得把新日志路径测量与旧 runner 数据直接当作等价基准。

WER 旧报告的重复投递按完整 ReportId/payload 和关联转储扫描信息识别，原始事件仍保存；新事故、扫描变化、已有待审失败和 boot 变化继续由 `tools/server/gpu_run_guard.py` 阻断。

收尾先关闭请求/采样并清理 owned Job，再关闭日志、校验报告并持久写入 `result.json`，最后提交 guard 的 `finished`。单个清理或诊断异常不会跳过 Job 与守卫锁释放；结果和 guard 同时写盘失败会保留未完成状态。验收必须同时满足 runner 退出码 0、结果 `passed=true`，以及 guard journal 中同一 `gpu_guard_run_id` 的 `finished` 记录与 `details.result_sha256` 匹配；仅一个提前落盘的 `passed=true` 不是验收凭据。成功提交后不再进行必需写盘；此后的锁释放异常通过终端 `post_commit_errors` 报告，不改写已完成的 GPU 验证和结果哈希。

失败收尾可能在guard记录提交前hash后，继续把 `result.json` 改为 `passed=false` 并加入诊断；失败guard的hash因此不必等于最终失败文件。分析时保留二者，核对失败阶段及实际写入顺序，不把重构出的提交前内容当作成功验收。

每次输出到唯一子目录；基线参考和 warmup 不计入性能统计。所有完成请求都校验 content/reasoning、usage 和结束原因；生命周期阶段交替完成与断连，默认 512 请求，必须越过 256 个 retained request handle 的边界。可用 `--max-private-growth-mib`、`--max-handle-growth` 设置明确的空闲期增长门限。

跨独立进程的性能汇总使用 `tools/server/service_baseline.py`。它校验 acceptance/守卫/原始记录的哈希、时刻和覆盖，分别统计 mixed 单并发的短、长输入，并要求每后端至少三轮。复现参数、观测成本和初步筛查边界见 [服务基线](service-baselines.md)。

TTFT 从客户端开始请求到首个非空 content/reasoning 事件，排除 role 事件；吞吐以确认的 `completion_tokens` 计算。SSE 内容事件可能拆分或合并 token，所以事件间隔单独记录，不能称作逐 token 延迟。有限轮数的 p95/p99 不构成服务尾延迟保证。工具的 Windows Job 仅管理本次启动的 Server/Worker，最终检查正常关闭、Job 为空、逻辑计数回收与可观察的错误日志。

Python runner 仅依赖标准库，持有自己的子进程句柄和唯一 shutdown 文件，保存原始 HTTP/SSE、启动参数、日志、health 样本及最终 report；框架 ERROR/FATAL 日志也使验收失败。CPU CTest 另包括真实 loopback Channel 的读写事件回归。先运行 CPU fake 组，再独占 GPU 运行真实模型组：

```powershell
python tests/server/socket_tests.py --server ./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaFakeInferenceWorker.exe --mode fake --output ./tmp/refactor/server-sockets-fake
python tests/server/socket_tests.py --server ./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaWorker.exe --model ./models/qwen3-0.6B-bnb-nf4-offline --mode gpu --output ./tmp/refactor/server-sockets-gpu
python tests/server/socket_tests.py --server ./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaWorker.exe --model ./models/qwen3.5-0.8B-bnb-nf4-offline --backend qwen35_nf4 --mode gpu --output ./tmp/refactor/server-sockets-hybrid-gpu
python tests/server/socket_tests.py --server ./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaWorker.exe --model ./models/Qwen3.5-0.8B --backend qwen35_bf16 --mode gpu --output ./tmp/refactor/server-sockets-hybrid-bf16-gpu
```

Fake 模式自动创建专用 tokenizer，用每 token 约 4 KiB 的文本稳定触发 socket 背压，并单独启动故障 Worker 验证失败终态。GPU 组验证真实推理的 JSON/SSE 一致性、1/2/4 并发独立 seed、连接行为、断连隔离和活动请求关闭。短文本 GPU 请求不保证填满网络缓冲区，因此慢读门限由 fake socket 组验收。记录的冷启动/JIT 与端到端用例耗时不是服务性能基准。

工具调用另有专用 socket 组，覆盖请求校验、JSON/XML 调用、结果历史、并发隔离、失败后恢复、长参数 SSE 分片以及 none/无工具兼容：

```powershell
python tests/server/tool_socket_tests.py --server ./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaFakeInferenceWorker.exe --mode fake --output ./tmp/refactor/server-tool-sockets-fake
python tests/server/tool_socket_tests.py --server ./build-refactor-server/AilaServer.exe --worker ./build-refactor/AilaFakeInferenceWorker.exe --mode fake --backend qwen35_nf4 --output ./tmp/refactor/server-tool-sockets-hybrid-fake
```

Fake 工具夹具同时覆盖独立标签 token 和普通 BPE 标签；真实模型组验证实际生成的调用与单请求参考，不能要求模型稳定生成专门的损坏输出。Qwen3.5 的 GPU 用例明确要求完整 XML 格式：0.8B NF4 在原较短请求中漏生成 `<function=weather>`，逐 token 记录与独立词表解码确认该错误来自模型输出，服务正确返回 502；原失败、格式明确后成功的诊断均保留。因此这些用例验收协议、解码与会话隔离，不代表任意自然语言请求的工具调用成功率。GPU 执行由外层机器守卫、Windows Job 和 watchdog 串行管理，独立旧 Server 的普通文本对照与工具验证分别留档。

## 用户体验改进清单（UX Backlog）

按真实普通用户体感梳理的服务端与 WebUI 体验改进项（**1–11 项均已完成**）：

1. **早期 HTTP 就绪与加载进度页 + `--open` 自动打开浏览器** *(已实现)*：服务先绑定 HTTP 端口再异步加载 LLM/ASR/TTS/YOLO 模型；加载期间 `/health` 返回 `503` + `init_stage`，WebUI 显示实时初始化进度与日志流并在就绪后自动切入工作台；新增 `--open` 参数于监听绑定后自动拉起默认浏览器。
2. **WebUI 一键「保存并重启服务」（`POST /api/restart`）** *(已实现)*：支持将当前/已编辑配置持久化到 `aila-server.json` 后受控释放 Worker 与监听端口，并以纯净初始 OS 环境块及 `--worker` + `--config` 自重启 `AilaServer.exe`（避免旧 CLI 参数或上一轮 `_putenv_s` 覆盖新配置），前端自动轮询目标地址直到重新就绪并跳转刷新。
3. **多模态融入主对话与实验室操作效率提升** *(已实现)*：
   - 对话输入框支持麦克风语音输入（浏览器录制并重采样编码为 16kHz 单声道 PCM16 WAV 送入 `/v1/audio/transcriptions`）；
   - 助手回复操作栏支持一键朗读（调用 `/v1/audio/speech` 在气泡下方内联播放）；
   - 顶栏提供 `ASR / Align / TTS / YOLO` 一级模态直达入口与加载状态指示灯；多模态实验室支持拖拽文件、`Ctrl+V` 剪贴板粘贴图片、ASR 分段上下文开关与一键发送到对齐、ForcedAligner 交互式字/词级时间轴播放定位与 JSON/SRT 导出、TTS 音色/语言预设与 `voice_clone_mode` + 高级采样参数，YOLO 支持下载带检测框的标注 PNG。
4. **首 Token 前排队/Prefill 等待状态反馈** *(已实现)*：从发出请求到首 token 到达之间在气泡内显示动态阶段提示与已等待秒数（如等待推理槽位 / 正在处理上下文 Prefill），消除长提示词等待期间空白光标带来的“假死”感。
5. **危险操作二次确认 + 会话导出/导入与重命名** *(已完成)*：「清空所有会话」及删除非空会话增加确认；支持会话重命名、导出 Markdown / JSON 与备份导入（合并去重且不干扰流式输出会话）。
6. **键盘快捷键与全局 Toast 反馈** *(已完成)*：支持 `Esc` 按优先级关闭最上层弹窗/菜单/抽屉/编辑态、全局操作轻量 Toast 提示、以及 `Enter` / `Ctrl+Enter` 发送快捷键切换（`localStorage` 持久化并同步单聊/并发窗格）。
7. **顶栏自适应精简** *(已完成)*：将 `.topbar-actions` 次要操作（日志、API、语言、主题）收拢进 `#topbar-more-wrap` 响应式分组（宽屏 `>= 1180px` 内联平铺，中窄屏自动折叠为弹出菜单），避免挤压标题与模型徽章。
8. **纯多模态（无 LLM）模式首页引导** *(已完成)*：当 `modalities.llm === false` 时禁用对话输入并隐藏并发/参数入口，在首页直接呈现可点击的已加载模态能力卡片与未加载提示，并在首次就绪时自动打开首个已加载模态实验室。
9. **CORS 跨域支持** *(已完成)*：新增 `--cors-origin`（默认 `*`，`none`/`off` 可关闭）及 `restart_required.cors_origin`；`registerPreRoutingAdvice` 在鉴权与路由检查之前处理 `OPTIONS` 预检返回 `204 No Content`，`registerPreSendingAdvice` 为所有 JSON/SSE/4xx/5xx/OPTIONS 响应统一附加 `Access-Control-Allow-*` 响应头，支持 Cherry Studio / LobeChat / 浏览器端客户端直连。
10. **局域网共享可选 API Key 鉴权（`--api-key`）** *(已完成)*：支持 `--api-key`、环境变量 `AILA_SERVER_API_KEY` 与 `aila-server.json` 持久化重启；对 `/v1/*` 与 `/api/*` 执行常量时间 Bearer 校验（无效返回 401 + `WWW-Authenticate`），保留 `OPTIONS`、`/health`（含 `auth_required`）及静态 WebUI 页面公开访问；`GET /api/config` 对专用 `api_key` 字段仅返回 `api_key_configured` 不泄露明文（环境变量映射按受保护接口回显）；WebUI 内置 `#auth-modal` 登录弹窗（`localStorage` 持久化并自动注入 Bearer 头）、顶栏入口及 `#api-modal` 自动示例集成。
11. **错误提示友好化映射** *(已完成)*：新增共享 `formatFriendlyError` 中英文映射器，将 401 鉴权失败、413 超限、上下文溢出（`context_length_exceeded`）、429 槽位繁忙、503 初始化/模型未加载、超时/流式停滞、音视频/图片解码失败及网络断连翻译为带可操作参数建议的提示卡片，并在聊天错误框、多模态实验室与服务配置横幅中保留可折叠原始报错详情。

