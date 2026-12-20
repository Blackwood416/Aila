# 多卡并行推理（PP / DP / PD 分离）

Aila `feat/multi-gpu` 提供三种面向 Intel Arc 多卡主机的 `AilaServer` 部署模式，均基于隔离的 Worker 进程与 Level Zero / SYCL 运行时，无需 P2P 显存直连即可在双卡 **Intel Arc A770 16 GB** 上工作。

## 模式对比与选型矩阵

以下数据来自双卡 **Intel Arc A770 16 GB**（Windows 11 LTSC，64 GB RAM，驱动 `32.0.101.9261`），模型 `Qwen4-35B-A3B-BNB-NF4`，开启 `--kv-type int8 --ple-host-ram --context 262144 --reuse-sessions 1` 及预热：

| 模式 | 启动旗标 | 核心优势 | 适用场景 | 双卡 A770 实测参考 |
|---|---|---|---|---|
| **PP 流水线并行** | `--pp-devices 0,1` | 双卡显存池化（MoE 专家 100% 驻留双卡 VRAM），单请求低延迟与超长上下文 | 单用户高速解码、512K KV 驻留 | `qwen4exp_nf4`：单流 decode `~97–112 tok/s`（DFlash2 `~141 tok/s`），支持 512K QSA 驻留 |
| **DP 数据并行** | `--dp-devices 0,1` | 启动 `W` 个独立 Worker，LCP 前缀感知路由与单卡故障隔离 | 多用户均衡短/中请求并发吞吐 | 4–8 并发总 decode 吞吐约为单卡 `1.8×–2.0×`；混合突发场景下解码易受长 prefill 阻塞 |
| **PD 分离** | `--pd-prefill-devices 0 --pd-decode-devices 1` | P-Worker 专责重 prefill、D-Worker 专责连续 decode，`L-1` 边界经 OS 命名共享内存移交并配合智能混合路由 | 长 prefill 突发与实时流式 decode 混合、尾延迟 SLA 隔离 | 4 并发混合（2 条 200-token 流 + `4.3K`/`8.7K` 冷 prefill）：TPOT P99 **`63.7 ms`**（DP `253.4 ms` / PP `268.2 ms`），流均速 **`52.5 tok/s`**（DP `26.0` / PP `23.5`）；45K 重压突发：P99 **`47.6 ms`**（DP `3,047.7 ms`），`3.62×` 流速度 |

> **选型建议**：
> - 追求**单人极致速度或 512K 长上下文显存池化**：用 **PP**。
> - 追求**高并发均衡吞吐且无频繁超长冷 prefill**：用 **DP**。
> - 追求**边做长文档 prefill 边保持流式对话丝滑**：用 **PD**。

---

## CLI 旗标与环境变量

参数优先级遵循 `CLI > Config > Env`。三种多卡模式**两两互斥**，且均不可用于 `diffusion_gemma_nf4`。

### Pipeline Parallelism（PP，当前支持 `qwen4exp_nf4`）

| CLI 旗标 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `--pp-devices IDS` | `AILA_PP_DEVICES` | 未启用 | 逗号分隔的 GPU 索引（至少 2 个，如 `0,1`） |
| `--pp-split LAYERS` | `AILA_PP_SPLIT` | 均匀切分 | 各 stage 层数（如 `20,20`），之和须等于模型层数 |
| `--pp-prefill-micro-chunk N` | `AILA_PP_PREFILL_MICRO_CHUNK` | `auto`（`-1`） | PP 双缓冲 prefill micro-chunk 大小，`0` 关闭 |
| — | `AILA_PP_PINGPONG` | `1` | 启用 PP ping-pong 流水调度 |
| — | `AILA_PP_SPEC_PINGPONG` | `1` | 启用投机解码下的 PP ping-pong |
| — | `AILA_PP_SHARED_CTX` | 视平台默认 | 控制是否共享跨 stage Level Zero 上下文 |
| — | `AILA_PP_PROFILE` | `0` | 输出逐 stage PP 耗时统计日志 |

### Data Parallelism（DP）

| CLI 旗标 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `--dp-devices SPEC` | `AILA_DP_DEVICES` | 未启用 | 逗号分隔的 GPU 列表（如 `0,1` 或 `level_zero:0,level_zero:1`），自动规范化为 `level_zero:<idx>` |
| — | `AILA_DP_PARALLEL_LOAD` | `0` | 设为 `1` 时允许多个 DP Worker 并行冷启动加载（默认串行以降低峰值 I/O 与内存压力） |

### Prefill-Decode Disaggregation（PD）

| CLI 旗标 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `--pd-prefill-devices SPEC` | `AILA_PD_PREFILL_DEVICES` | 未启用 | P-Worker GPU 列表，须与 `--pd-decode-devices` 成对出现 |
| `--pd-decode-devices SPEC` | `AILA_PD_DECODE_DEVICES` | 未启用 | D-Worker GPU 列表，须与 `--pd-prefill-devices` 成对出现 |
| `--pd-min-prefill-tokens N` | `AILA_PD_MIN_PREFILL_TOKENS` | `256` | 智能混合路由阈值：D-Worker 前缀缓存未命中 token `< N` 的请求直接走 D-Worker |
| — | `AILA_PD_PREFILL_SESSIONS` | `1` | 每个 P-Worker 并发会话槽上限（`1..4`，且不超过 `--sessions`） |
| — | `AILA_PD_QUEUE_TIMEOUT_MS` | `120000` | P-Worker 队列等待超时（毫秒），防止突发排队过早回退到 D-Worker |
| — | `AILA_PD_SHM_POOL` | `1` | 启用 P-Worker 预热复用 SHM 池与 D-Worker 只读映射 LRU 缓存（配合 USM pinned staging、异步 DMA 重叠与 4 线程并行 KV 拷贝，暖池下 6.4K–13K 状态移交：export `19–26 ms` / `6.5–7.5 GB/s`，import `32–41 ms` / `4.0–4.8 GB/s`；设 `0` 可回退一次性 SHM） |

---

## 双卡 A770 启动示例（Windows PowerShell）

### 1. PP 流水线并行（单流高速 / 长上下文）

```powershell
.\build-refactor-server\AilaServer.exe `
  --worker .\build-refactor\AilaWorker.exe `
  --model D:\QwenModels\Qwen4-35B-A3B-BNB-NF4 `
  --pp-devices 0,1 --pp-split 20,20 `
  --kv-type int8 --ple-host-ram --context 262144 `
  --sessions 1 --reuse-sessions 1
```

### 2. DP 数据并行（均衡多并发吞吐）

```powershell
.\build-refactor-server\AilaServer.exe `
  --worker .\build-refactor\AilaWorker.exe `
  --model D:\QwenModels\Qwen4-35B-A3B-BNB-NF4 `
  --dp-devices 0,1 `
  --kv-type int8 --ple-host-ram --context 262144 `
  --sessions 2 --decode-batch-size 2 --reuse-sessions 1
```

### 3. PD 分离（混合长 prefill + 低尾延迟流式 decode）

```powershell
.\build-refactor-server\AilaServer.exe `
  --worker .\build-refactor\AilaWorker.exe `
  --model D:\QwenModels\Qwen4-35B-A3B-BNB-NF4 `
  --pd-prefill-devices 0 --pd-decode-devices 1 `
  --pd-min-prefill-tokens 256 `
  --kv-type int8 --ple-host-ram --context 262144 `
  --sessions 4 --decode-batch-size 4 --reuse-sessions 1
```

---

## 运行机制与可观测性

- **PD `L-1` 边界与智能混合路由**：对于未命中 token `>= --pd-min-prefill-tokens` 的冷请求，P-Worker 仅执行 `prompt[0..L-2]` prefill 并通过命名共享内存（Windows `Local\<key>` / Linux POSIX `shm_open`）导出完整会话状态（PLE、30 层 GDN、10 层 QSA KV；启用 `kv_stream=1` 时 KV 直接在 pinned host memory 与 SHM 间拷贝，**零 KV GPU 拷贝**），随即释放 P 槽位；D-Worker 导入后对末 token `prompt[L-1]` 执行原生前向与采样，自动写入 D-Worker 前缀缓存。后续多轮追问可直接命中 D-Worker 缓存实现零迁移绕过（实测 5.6K `-80.8%`、14.4K `-94.3%` TTFT）。
- **故障隔离**：PD 模式下若全部 P-Worker 异常退出，`/health` 保持 HTTP `200` 并标记 `degraded`，新请求自动回退到 D-Worker 执行，不中断服务。
- **监控接口**：
  - `GET /health` 与 `GET /api/telemetry` 暴露 `dp_size`、`pp_mode` / `pp_stages` / `pp_devices` / `pp_stage_layers`（由 `AILA_PP_SPLIT` 透传）、`pd_mode` / `prefill_workers` / `decode_workers` / `healthy_prefill_workers` / `healthy_decode_workers` / `pd_min_prefill_tokens` / `pd_routed_requests` / `pd_bypassed_requests` / `pd_fallback_requests` / `pd_last_transfer_bytes` / `pd_last_transfer_ms` 以及逐 Worker 数组 `workers[]`（含 `role`、`device_selector`、`status`、`active_requests`、`max_sessions`、`prefix_hits`、`usm_device_bytes` 等）。
  - **WebUI Monitor** 自动在标题栏展示拓扑徽章（`PD 1P1D` / `PP ×2` / `DP ×2`），并在多卡模式下展开 **Multi-GPU topology / 多卡拓扑** 卡片（PD 统计条 + 逐 Worker/Stage 卡片）。
  - **Obsidian TUI** 在横幅/紧凑头部展示拓扑徽章，并在 Overview 左侧渲染 **MULTI-GPU TOPOLOGY** 区域（单卡模式下自动隐藏）。

---

## 注意事项与硬件探针

- **P-Worker 自动关闭投机解码**：PD 模式下启动 P-Worker 时会自动关闭 MTP 与 DFlash2（`AILA_Q4E_SERVER_MTP=0`、`AILA_Q4E_MTP_DRAFT=0` 并清除 `AILA_DFLASH2_*`），将更多显存留给 MoE 专家缓存。
- **PD v1 投机解码回退**：当前 PD v1 导入会话状态时会重置 `mtpState` / `dflash2Valid`，因此经 P-Worker 移交后的请求在 D-Worker 安全回退至 target decode（后续版本规划跨卡草稿 KV 同步）。
- **Windows 大页 / 锁页**：多卡高内存配置下建议为当前账户授予 `Lock Pages in Memory`，并预留充足物理内存供 pinned host KV 与 PLE 使用。
- **多卡硬件探针（`AilaMultiGpuProbe`）**：在部署前可用探针检测多卡拓扑、PCIe 带宽与 P2P/拷贝能力。*注意：Xe2 系列目前仅在多卡硬件探针工具范围内受支持，并非 Aila 官方推理支持平台。*
