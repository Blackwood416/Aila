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
| — | `AILA_PD_SHM_POOL` | `1` | 启用 P-Worker 预热复用 SHM 池（默认槽位 **`256 MiB`**，按 `64 MiB` 步长扩至 `512 MiB`、最多 4 槽）与 D-Worker 只读映射 LRU 缓存（上限 4 槽，扩池自动淘汰旧 `_g` 代句柄）；设 `0` 可回退一次性 SHM |
| — | `AILA_PD_PREWARM_DECODE_SESSIONS` | `1` | PD 启动时在每个 D-Worker 预创建的空白空闲 Session 数（`> 0` 时 P-Worker 同时预建 1 个），消除冷请求首次 `CreateSession` 约 `~200–250 ms` 分配开销（设 `0` 关闭） |
| — | `AILA_PD_DRAFT_SYNC` | `1` | 启用跨卡 MTP / DFlash 2 草稿 KV 状态同步（向后兼容 `PdTransferHeader` v1 尾部扩展，P-Worker 自动设 `AILA_DFLASH2_GPU_CODEBOOKS=0` 节省 `242.5 MB` 显存）；设 `0` 关闭 P-Worker 草稿加载 |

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

## 实测参考与多级压测

以下实测均在双卡 **Intel Arc A770 16 GB**（Windows 11 LTSC，64 GB RAM）上使用 `Qwen4-35B-A3B-BNB-NF4`（`--kv-type int8 --ple-host-ram --context 262144 --reuse-sessions 1`，Warmup ON）采集。

### PD 256 MiB 暖池、会话预热与跨卡草稿同步

- **空闲会话预创建**：`AILA_PD_PREWARM_DECODE_SESSIONS=1` 启动时完成预分配（P-Worker `140–173 ms`，D-Worker `173–221 ms`），消除冷请求首次 `CreateSession` 开销。
- **跨卡草稿同步**（`AILA_PD_DRAFT_SYNC=1`，向后兼容 `PdTransferHeader` v1 尾部扩展）：

| 配置 | 草稿体积与窗口 | 导出耗时 | 导入耗时 | `2K` / `6K` 端到端解码参考 |
|---|---|---|---|---|
| PD + MTP | `1.84 MB` (`2K`) / `5.59 MB` (`6K`) | `1.60` / `2.01 ms` | `2.81` / `4.40 ms`（`ok=1`） | `56.14` / `41.09 tok/s`（纯 decode `~86 tok/s`） |
| PD + DFlash 2 | `7.34 MB` (`[0,1503)`) / `10.04 MB` (`[3238,5294)`) | `2.51` / `3.30 ms` | `8.63` / `11.29 ms`（`ok=1`） | `62.36` (`256t`) / `27.76 tok/s` (`147t`) |

### PP / DP / PD 多级加长压测

压测脚本 [`tools/bench/multigpu_stress_bench.py`](../tools/bench/multigpu_stress_bench.py) 依次执行 4 阶段：冷 prefill/decode 阶梯（`3,172` → `104,672` tokens）、`65s` 静置后的多轮保缓存续聊、4 并发混压（2 条冷长请求 + 2 条 4K 续聊）及压测后健康回归（`--mtp=off`）：

| 模式 | 启动耗时 | `3.2K` / `12.6K` / `25.8K` / `51.8K` / `104.7K` 耗时 | 65s 静置 Turn2 / Turn3 | 4 并发混压（暖续聊 / 冷请求） | 结果 |
|---|---|---|---|---|---|
| **PP** | `49.13 s` | `2.85` / `6.34` / `10.96` / `21.15` / `43.10 s` | `0.38 s` (`11,095/11,122`) / `2.36 s` (`11,129/11,779`) | `13.70–13.73 s` / `13.76 s` | **PASS** |
| **DP** | `77.93 s` | `3.15` / `7.58` / `14.46` / `27.58` / `55.78 s` | `5.07 s` (`11,097/11,124`) / `8.15 s` (`11,131/11,781`) | `8.18–10.36 s` / `8.38–11.11 s` | **PASS** |
| **PD** | `89.93 s` | `3.22` / `7.75` / `14.72` / `27.78` / `55.91 s` | `0.57 s` (`11,098/11,125`) / `1.72 s` (`11,132/11,782`) | **`1.94–2.39 s`** / `7.44–16.40 s` | **PASS** |

- **PD 关键传输与资源峰值**：`5.9K` / `11.3K` / `17.4K`（`125.41` / `182.05` / `246.06 MB`，256 MiB 暖池零扩池）总移交 `79.0–94.7` / `95.2` / `127.3 ms`（export `6.53–7.93 GB/s`）；`104.7K`（`1,165.14 MB`）一次性 SHM 移交 `1,469.9 ms` 零崩溃；压测峰值 `RAM 45.7 GB`、`VRAM 29.8 GB`（`G0 15.1 GB` / `G1 14.7 GB`），压测后 `health=ok`（回归请求 `0.44 s`）。
- **状态一致性验证**：已修复 PD 状态传输中硬编码 `CONV_CHANNELS=10240` 导致 `ple_.hc_hidden_size()=8192` 模型 PLE `conv_state` 被清零的问题（`1e463b9`）；`AILA_Q4E_MTP_BOUNDARY_DUMP=1` 复核 `pos=8946` 处 P-Worker `post` 与 D-Worker `pre` 全部 10 项状态张量 FNV-1a 哈希 100% 比特级一致（含 `ple=15461990233c9f6b`）。

复现命令示例（PD 模式）：

```powershell
python tools/bench/multigpu_stress_bench.py `
  --mode pd `
  --server build-pp-server/AilaServer.exe `
  --worker build-pp/AilaWorker.exe `
  --model D:/QwenModels/Qwen4-35B-A3B-BNB-NF4 `
  --devices 0,1 `
  --levels 2048,8192,16384,32768,65536 `
  --idle-sec 65 --concurrency 4 `
  --output stress_pd.json
```

---

## 注意事项与硬件探针

- **跨卡草稿 KV 同步（`AILA_PD_DRAFT_SYNC`）**：默认 `1`，PD 模式下保留 P-Worker 的 MTP / DFlash 2 加载（强制 `AILA_DFLASH2_GPU_CODEBOOKS=0` 节省 `242.5 MB` 显存），并将草稿状态追加到 `PdTransferHeader` v1 尾部供 D-Worker 恢复投机解码；若草稿配置/窗口不匹配，D-Worker 会安全回退至 target decode。设为 `0` 可恢复旧行为（P-Worker 关闭投机解码以最大化 MoE 专家显存）。
- **Windows 大页 / 锁页**：多卡高内存配置下建议为当前账户授予 `Lock Pages in Memory`，并预留充足物理内存供 pinned host KV 与 PLE 使用。
- **多卡硬件探针（`AilaMultiGpuProbe`）**：在部署前可用探针检测多卡拓扑、PCIe 带宽与 P2P/拷贝能力。*注意：Xe2 系列目前仅在多卡硬件探针工具范围内受支持，并非 Aila 官方推理支持平台。*
