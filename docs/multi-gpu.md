# 多卡并行推理（PP / DP / PD 分离）

Aila `feat/multi-gpu` 提供三种面向 Intel Arc 多卡主机的 `AilaServer` 部署模式，均基于隔离的 Worker 进程与 Level Zero / SYCL 运行时，无需 P2P 显存直连即可在双卡 **Intel Arc A770 16 GB** 上工作。

> **致谢**：特别感谢 **`大地女神`** 出借双卡 Intel Arc A770 16 GB 实机，支撑本分支 PP / DP / PD 与复杂拓扑的真实硬件开发与高压验证。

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
| `--pp-split LAYERS` | `AILA_PP_SPLIT` | 均匀切分（异构 DG2 自动显存加权） | 各 stage 层数（如 `20,20`），之和须等于模型层数；省略时异构显存 DG2 按 4-layer block 加权自动切分（如 40 层 `A770+A750` 自动 `[28, 12]`） |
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

- **PD 关键传输与资源峰值（共享 PLE 前旧基线）**：`5.9K` / `11.3K` / `17.4K`（`125.41` / `182.05` / `246.06 MB`，256 MiB 暖池零扩池）总移交 `79.0–94.7` / `95.2` / `127.3 ms`（export `6.53–7.93 GB/s`）；`104.7K`（`1,165.14 MB`）一次性 SHM 移交 `1,469.9 ms` 零崩溃；共享内存去重前压测峰值 `RAM 45.7–56.0 GiB`、`VRAM 29.8 GB`（`G0 15.1 GB` / `G1 14.7 GB`），压测后 `health=ok`（回归请求 `0.44 s`）。
- **Windows 跨进程共享 `--ple-host-ram` 去重（`aa48e41`，默认 `AILA_Q4E_PLE_SHM=1`）**：DP / PD 双 Worker 仅保留 1 份 `11.92 GiB` 只读共享 N-gram 表（第二个 Worker 直接 `Attached` 零拷贝复用，启动大幅缩短）；同口径 `3.2K→104.7K` + 4 并发突发实测：
  - **DP `--ple-host-ram`**：启动 `82.4 s → 53.6 s`，峰值 RAM `46.4 GiB`（65s 静置轮 `57.8 GiB`）`→ 23.3 GiB`，`25.8K` / `104.7K` 为 `1930.3 / 51.08` 与 `1919.6 / 38.10 tok/s`（`pp / tg_net`）。
  - **PD `--ple-host-ram`**：启动 `132.7 s → 52.1 s`，峰值 RAM `56.0 GiB → 22.3 GiB`（降幅 `-60%`），`25.8K` / `104.7K` 为 `1893.6 / 63.40` 与 `1895.1 / 49.46 tok/s`（`pp / tg_net`）。
- **`--no-ple-host-ram` 实测（mmap）**：PP / DP / PD 三模式均通过 `3.2K→104.7K` + 65s 静置 + 4 并发突发，峰值 RAM `11.3` / `35.8` / `23.6 GiB`、启动 `21.7` / `41.5` / `84.1 s`；热页缓存下吞吐与开启基本持平，冷页缓存回读盘时可见约 `507 MB/s` 突发读盘。
- **并发与遥测修复**：已修复跨会话 batch L0 decode 下 `append_qsa_score_and_select_blocks_ctrl_l0` 复用 `wg_hist` 无 trailing barrier 引发的 `L=3` `ZE_RESULT_ERROR_DEVICE_LOST`（`ce5b4db`），以及 PD 模式下 `ObserveRequestStart()` 晚于 P-Worker prefill 导致的 `ttft_ms` / `prefill_tok_per_s` / `decode_tok_per_s` 失真（`6a0adb3`）。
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

## 硬件支持矩阵与复杂拓扑指南

### 统一设备编号规则

`PP` / `DP` / `PD` **全链路统一使用 Level Zero 原始设备序号**（与 `sycl-ls`、`ONEAPI_DEVICE_SELECTOR=level_zero:<idx>`、`AilaMultiGpuProbe` 完全一致）。PP 不再静默跳过核显（iGPU），避免在带核显或混插主机上出现序号错位；若未设置 `ONEAPI_DEVICE_SELECTOR` 的普通单卡启动遇到核显或 Xe2 排在 `#0`，`Context` 会自动优先选择第一张受支持的 DG2 独显。

### 拓扑准入与兜底矩阵

| 拓扑类别 | 判定特征（基于 PCI ID / L0 属性） | 默认行为 | 说明与建议 |
|---|---|---|---|
| **双卡同构 A770 16 GB** | 2× DG2 (`0x56a0`)，显存差 `≤ 20%` | **官方支持** | 已完成 PP / DP / PD 全量压测验证 |
| **3+ 卡 A770** | `≥ 3`× DG2 (`0x5690–0x56cf`) | **实验性放行 + 告警** | 架构支持 N-stage PP 与多 Worker DP/PD；仅双卡实测验证，3+ Worker 建议宿主机 RAM `≥ 48 GiB` |
| **异构显存 DG2（如 A770 + A750）** | 全为 DG2，`max_vram / min_vram > 1.20` | **实验性放行 + 兜底** | PP 未显式指定 `--pp-split` 时自动按显存加权分配 4-layer block（如 40 层 `A770+A750` 自动切 `[28, 12]`，保留 tail stage 余量）；DP/PD 提醒木桶效应 |
| **非对称 PCIe（如 CPU x16 + 芯片组 x4）** | 启动期 `16 MiB` 速测任一卡 `< 4.0 GB/s` 或卡间比 `> 2.5×` | **放行 + 告警与选型建议** | 因 Win WDDM / Linux `xe` 均不支持 `zeDevicePciGetPropertiesExt`，改用轻量实测带宽判定：非对称拓扑**优先选 DP**；PD 建议高速卡作 D-Worker；3+ 卡 PP 建议高速卡相邻 |
| **小显存 DG2（如 A380 6 GB）** | DG2 且 `vram < 7.0 GiB` | **多卡 PP 默认拒绝** | 单卡放行并告警；多卡 PP 可用 `AILA_ALLOW_UNSUPPORTED_GPU=1` 强制调试 |
| **Xe2 / Battlemage（B580 / B570）** | `0x8086:0xe200–0xe2ff` | **默认拒绝** | Dev-AOT / Release 仅含 DG2 机器码；报错附完整 L0 设备对照表与可用 DG2 替代命令。`AILA_ALLOW_UNSUPPORTED_GPU=1` 仅供 JIT 开发测试 |
| **A/B 系列跨架构混插组 PP** | 所选设备包含多种 `GpuArch` | **始终拒绝** | 即便设置 `AILA_ALLOW_UNSUPPORTED_GPU=1` 也不允许跨架构组 PP |
| **核显（UHD / Iris Xe / Arc iGPU）** | `ZE_DEVICE_PROPERTY_FLAG_INTEGRATED != 0` | **默认拒绝** | 即使 L0 上报大容量共享内存（如 14–57 GiB）也会被拦截并标为 `SKIP (iGPU)`；逃生阀 `AILA_ALLOW_IGPU=1` |
| **非 Intel GPU** | `vendorId != 0x8086` | **默认拒绝** | 逃生阀 `AILA_ALLOW_UNSUPPORTED_GPU=1` |
| **重复 / P-D 重叠设备** | DP 内重复、P∩D 重叠、PP 同卡重复 | **默认拒绝** | 防止多 Worker 抢占同一张卡 OOM；测试逃生阀分别为 `AILA_ALLOW_DUPLICATE_DEVICES=1` 与 `AILA_ALLOW_VIRTUAL_PP=1` |

> **启动期轻量 PCIe 带宽速测**：多卡模式（PP / DP / PD）在初始化完成时会自动对每张卡执行一次 `16 MiB` host-pinned H2D/D2H 测速（通常耗时数毫秒），打印设备型号、`vendor:device`、架构、显存与实测带宽，并在检测到慢链路或非对称拓扑时输出对应模式建议；如需跳过可设 `AILA_SKIP_PCIE_PROBE=1`。
> **宿主机 RAM 检查**：DP / PD 启动 `≥ 2` 个 Worker 时，若宿主机总物理内存 `< 32 GiB`（2 Worker）或 `< 48 GiB`（3+ Worker），会输出 `[WARNING]` 提示换页/OOM 风险。

---

## 注意事项与硬件探针

- **跨卡草稿 KV 同步（`AILA_PD_DRAFT_SYNC`）**：默认 `1`，PD 模式下保留 P-Worker 的 MTP / DFlash 2 加载（强制 `AILA_DFLASH2_GPU_CODEBOOKS=0` 节省 `242.5 MB` 显存），并将草稿状态追加到 `PdTransferHeader` v1 尾部供 D-Worker 恢复投机解码；若草稿配置/窗口不匹配，D-Worker 会安全回退至 target decode。设为 `0` 可恢复旧行为（P-Worker 关闭投机解码以最大化 MoE 专家显存）。
- **Windows 大页 / 锁页**：多卡高内存配置下建议为当前账户授予 `Lock Pages in Memory`，并预留充足物理内存供 pinned host KV 与 PLE 使用。
- **已知平台与功能限制**：
  - **Linux `--ple-host-ram`**：跨进程共享内存去重目前仅在 Windows 实现（`Local\AilaPleArena_<hash>`）；Linux 下多 Worker 仍各自 `malloc` 私有副本（2 Worker = `2× 11.92 GiB`），小内存 Linux 主机建议关闭 `--ple-host-ram` 改用 mmap + `AILA_Q4E_PLE_PREFETCH=1`。
  - **PD `cached_tokens` 口径**：P-Worker 自身命中的 `p_cached` 属于内部统计；OpenAI `usage.prompt_tokens_details.cached_tokens` 仍仅上报 D-Worker 前缀缓存复用，而服务端 `/api/telemetry` 的 `ttft_ms` / `prefill_tok_per_s` / `decode_tok_per_s` 已完整覆盖 P-Worker prefill + SHM 移交 + D-Worker 首 token。
  - **`QueryDxgiLocalVram()` 多卡遥测**：Windows 上 `worker:llm:1` 等副卡日志中上报的 DXGI 占用当前仍读取 adapter 0（仅影响遥测显示与自动 `DecodeTrim` 触发判断，不影响推理正确性）。
  - **并发批处理提示**：`qwen4exp_nf4` 的 `--sessions > 1` 会按需交错调度多会话并预留额外 KV 显存（会减少 GPU 专家缓存槽位）。
- **多卡硬件探针（`AilaMultiGpuProbe`）**：在部署前可用探针检测多卡拓扑、PCIe 带宽与 P2P/拷贝能力。*注意：Xe2 系列目前仅在多卡硬件探针工具范围内受支持，并非 Aila 官方推理支持平台。*
