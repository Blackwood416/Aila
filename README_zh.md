<p align="center">
  <img src="assets/banner.svg" alt="Aila — An inference engine leveraging Arc graphics" width="100%">
</p>

<p align="center">
  <b>专为 Intel Arc 显卡打造的高性能 LLM 与多模态推理引擎</b><br>
  <a href="README.md">English</a> &middot;
  <a href="docs/getting-started/Supported_Models.md">支持模型列表</a> &middot;
  <a href="docs/models/MLX_Quantization.md">MLX 量化支持</a> &middot;
  <a href="docs/serving/inference-server.md">HTTP/SSE 服务文档</a> &middot;
  <a href="docs/serving/C_API.md">C API 文档</a> &middot;
  <a href="docs/internals/Environment_Variables.md">环境变量参考</a> &middot;
  <a href="docs/README.md">全部文档索引</a> &middot;
  <a href="CONTRIBUTING.md">参与贡献</a>
</p>

---

**Aila** 是面向 **Intel Arc（Xe-HPG / DG2）** 显卡的原生 C++ / SYCL / Level Zero 推理引擎，底层由 **[Aurex](https://github.com/Blackwood416/Aurex)** 零溢出 ESIMD XMX（`dpasw`）算子库与原生 Level Zero Regular Command List 解码图驱动。引擎支持 **Apple MLX（`affine` 2/3/4/5/6/8-bit 与 `mxfp4` 4-bit）零转换直载**、**bitsandbytes NF4** 与 **BF16** 权重，覆盖 **NemoChonk-Nano-95B-A7B-Preview**、**Muse-Glimmer-1.5-30B**、**Qwen4-35B-A3B**、**Qwen3.8-Flash-Next（MoE Hybrid）**、**Qwen3.5 Hybrid**、**Qwen3 Dense**、**Dory 2.0 4B**、**DiffusionGemma** 以及多模态同服的 **ASR / 强制对齐 / TTS / VoxCPM2 / YOLO26**，并提供拆分布局的纯 MSVC HTTP/SSE 服务与离线可视化监控 WebUI。

## ✨ 核心特性

- **🍎 原生零转换 Apple MLX 量化支持（`affine` 2–8 bit 与 `mxfp4`）** — 直接加载 `mlx-community/*` 与 ModelScope MLX `.safetensors` 权重免离线转换：`Qwen3` / `Qwen3.5` / `Dory2` 支持 **2/3/4/5/6/8-bit `mlx_affine`**（`MlxAffineLinear` 融合投影）；`Qwen4-35B-A3B` 与 **`Muse-Glimmer-1.5-30B`** 支持 **4-bit `mlx_affine`**（子层 GPU/CPU MLP 神经元切分、AVX2 Q8-g64 微内核、Aurex ESIMD XMX D128 SDPA 与 Split-K FlashDecoding、INT4 `fractional_q4` DFlash 2）；**`NemoChonk-Nano-95B-A7B-Preview`** 支持 **4-bit `mlx_mxfp4`**（95B/7B 混合 GDP + 稀疏 DSA + 512E MoE，W1-only GPU `AdaptiveCache` + 大页 `W2_col` 主机内存池、异构高速 Prefill 及原生 Tekken v15 `[THINK]`/工具模板）。同时支持 DFlash 2 草稿器在线 MLX 量化（`--dflash2-quant mlx2..mlx8`）— 详见 [MLX 量化指南](docs/models/MLX_Quantization.md)。
- **⚡ Aurex ESIMD XMX 与原生 Level Zero 管线** — 零寄存器溢出（`0 B` spill）的 ESIMD XMX（`dpasw`）GEMM/SwiGLU、融合 NF4/MLX/W8A16 解码 GEMV、ESIMD XMX QSA/GDN/GDP Prefill 算子，以及单次提交的原生 Level Zero 解码图（覆盖 `Qwen3`、`Qwen3.5`、`Qwen4Exp`、`MuseGlimmer`、`MistralLarge5` 与 `Dory2` 全栈）。
- **🧠 262K 超长上下文 MoE Hybrid（`Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next`）** — 两级 GPU `AdaptiveCache` + 大页 `HostArena` 异构 CPU/GPU 协同计算、超过 64K 自动切换 INT8 KV（`--kv-type auto`）与 QSA KV 流式卸载、无损投机多 Token 预测（`--mtp`，支持贪心与 `--sample` 拒绝采样）、可选 PLE N-gram 查表卸载至主机内存（`--ple-host-ram`，Windows 下默认通过 `AILA_Q4E_PLE_SHM=1` 在 DP/PD 多 Worker 间共享同一份表），以及低发热默认 CPU 调度（`--cpu-threads`，默认 `clamp(cores/2, 1, 8)`、`500 µs` 自旋）。
- **🚀 DFlash 2 块并行投机解码（`--dflash2-model`）** — 支持 `Qwen4-35B-A3B`（`B=8`，BNB NF4 与 MLX 4-bit）、`Muse-Glimmer-1.5-30B`（`B=16`，INT4 `fractional_q4` 与 BF16）及 `Qwen3.5`（`B=16`）外部 5 层并行草稿器（CLI 与 `AilaServer` 均已接入）。同时支持 **greedy 与无损投机拒绝采样**（`temperature > 0`、`top_p`、`top_k <= 64`）、多轮快照回滚（`SaveSnapshot`/`RestoreSnapshot`）与空闲卸载恢复（`262K` 上下文 L0 对等恢复）、默认在线 `Q2/nf4` 或 `mlx2`–`mlx8` 量化、单 Level Zero 图融合 Drafter+LM Head+Top-K+Selector、单遍 7/8-row ESIMD W8A16 LM Head、零 Barrier Subgroup-16 Split-K FlashDecoding 块注意力、显存驻留感知的自适应 Verify 分块，并与内置 MTP 严格互斥释放 `545 MB` 显存；`Qwen4-35B-A3B` 实测可达 **`126.9 tok/s`（`1.82–1.90×`）**。
- **🌐 Unified Console WebUI 与黑白双极 TUI 监控（`AilaServer`）** — 跨平台隔离式 C++17 Drogon 服务（Windows 命名管道 / Linux POSIX 管道），支持 `/v1/chat/completions`（SSE 流式、思考预算、跨轮短 `tool_call_id` 复用、LCP 前缀复用与取消保留 N-1 快照、最高 **16 张** 视觉图片、连续批处理）、`/v1/audio/*` 与 `/v1/vision/detections`。内置改版 **Unified Console WebUI**（Chat 支持 `>10K` 增量尾部 Markdown 渲染与剔除 TTFT 的纯 Decode `tok/s`，Monitor 集成 `GET /api/telemetry` 1 Hz 遥测与 MoE 蜂窝驻留热力图，以及 Media Lab、Config、Logs）与交互式 **Obsidian Monochrome TUI**（`--tui` / `AilaServer top`，支持 `--tui-seam block|smooth|tri`）。
- **🐧 原生 Linux Intel Arc 支持** — 支持 Linux x64 下运行 `Qwen4Exp`（`262K` INT8 KV、DFlash 2）与原生 `AilaServer` / `AilaWorker`，并提供 `process_madvise` 批量 PLE 页预取（`AILA_Q4E_PLE_PREFETCH=1`）。
- **🎙️ 全栈多模态能力** — Qwen4 / Qwen3.8 / Qwen3.5 视觉理解、Qwen3-ASR（离线与流式转录）、Qwen3-ForcedAligner 词级对齐、Qwen3-TTS（ICL 与 x-vector 零样本音色克隆、CustomVoice、VoiceDesign、24 kHz 流式 PCM，RTF `0.89`）、VoxCPM2（原生 SYCL TSLM + flow-matching DiT，48 kHz，RTF `0.45`）、DiffusionGemma-26B-A4B 块扩散以及 NMS-free YOLO26 目标检测。
- **🖥️ 多卡并行推理（`PP` / `DP` / `PD` 分离）** — `AilaServer` 提供三种无需 P2P 的双卡 Intel Arc A770（DG2）部署模式（特别感谢 **`大地女神`** 提供双卡 A770 实机支持）：流水线并行（`--pp-devices`，当前支持 `qwen4exp_nf4`，异构显存 DG2 自动按显存加权切分）用于单流提速与 512K 显存池化、数据并行（`--dp-devices`）扩展并发吞吐、PD 分离（`--pd-prefill-devices` / `--pd-decode-devices`）经命名共享内存隔离长 prefill 与实时流式 decode 尾延迟，并内置复杂拓扑准入守卫与 Windows `--ple-host-ram` 跨进程共享去重 — 详见 [docs/serving/multi-gpu.md](docs/serving/multi-gpu.md)。
- **🔌 稳定隔离的 C API** — 拆分布局的 `AilaShared.dll` 与 `AilaInference.dll` 宿主代理层（无 oneAPI 导入），便于 Python、C#、Rust、Go 与 ComfyUI 安全集成，详见 [docs/serving/C_API.md](docs/serving/C_API.md)。

---

## 🖥️ 控制台界面展示（WebUI 与 Obsidian TUI）

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="assets/webui-chat.png" alt="Aila Unified Console WebUI 对话界面" width="100%">
      <br><sub><b>Unified Console — Chat 对话页</b>（Qwen4-35B-A3B + DFlash 2 实跑 <code>110.6 tok/s</code>，折叠思考轨迹、C++20 语法高亮、>10K 长输出增量渲染）</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/webui-monitor.png" alt="Aila Unified Console WebUI 监控看板" width="100%">
      <br><sub><b>Unified Console — Monitor 监控看板</b>（实时 Decode/Prefill 速率波纹、VRAM/PLE 遥测、MoE 63.4% 蜂窝图、<code>DFlash2 B=8</code> 与槽位状态）</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/tui-monitor.png" alt="Aila Obsidian Monochrome TUI 终端监控" width="94%">
  <br><sub><b>Obsidian Monochrome TUI</b>（真实推理负载下运行 <code>AilaServer top --seam smooth</code>：延续 Banner 风格的双极斜切布局、1 Hz Braille 速率曲线、MoE 专家蜂窝图、并发槽位与实时日志流）</sub>
</p>

---

## 📦 支持的模型家族

Aila 原生加载 **Apple MLX（`affine` 2–8 bit 与 `mxfp4`）**、**bitsandbytes NF4** 与 **BF16/FP16** 权重，覆盖 LLM、VLM、投机草稿器、语音与目标检测全栈：

| 模型家族 | 代表模型 | 量化格式 | 后端指南 |
| :--- | :--- | :--- | :--- |
| **Mistral Large 5（MoE Hybrid）** | `NemoChonk-Nano-95B-A7B-Preview`（95B / 7B 激活，Tekken v15） | MLX `mxfp4`（4-bit） | [MistralLarge5_A770.md](docs/models/MistralLarge5_A770.md) |
| **Muse-Glimmer 1.5（30B 稠密）** | `Muse-Glimmer-1.5-30B` + INT4/BF16 DFlash 2 Assistant | MLX `affine`（4-bit） | [MuseGlimmer_A770.md](docs/models/MuseGlimmer_A770.md) |
| **Qwen4 / Qwen3.8（MoE Hybrid）** | `Qwen4-35B-A3B`（支持 DFlash 2 / MTP）、`Qwen3.8-Flash-Next` | BNB NF4、MLX `affine`（4-bit） | [Qwen4Exp_A770.md](docs/models/Qwen4Exp_A770.md) |
| **Qwen3 / Qwen3.5（Dense &amp; Hybrid）** | `Qwen3-0.6B/4B`、`Qwen3.5-0.8B/4B`（含视觉与 DFlash 2） | BNB NF4、MLX `affine`（2/3/4/5/6/8-bit）、BF16 | [MLX_Quantization.md](docs/models/MLX_Quantization.md) |
| **Dory 2.0（循环混合 4B）** | `Dory 2.0 4B`（`dory2_bf16`、`dory2_mlx`，仅单卡） | MLX `affine`（2/3/4/5/6/8-bit）、BF16 | [Supported_Models.md](docs/getting-started/Supported_Models.md) · [MLX_Quantization.md](docs/models/MLX_Quantization.md) |
| **块扩散模型** | `DiffusionGemma-26B-A4B-it`（含视觉） | BNB NF4 | [DiffusionGemma_A770.md](docs/models/DiffusionGemma_A770.md) |
| **语音与目标检测** | `Qwen3-ASR`、`Qwen3-ForcedAligner`、`Qwen3-TTS`、`VoxCPM2`（48 kHz）、`YOLO26` | BNB NF4、BF16、FP16 | [VoxCPM2_A770.md](docs/models/VoxCPM2_A770.md) · [YOLO26.md](docs/models/YOLO26.md) |

👉 完整的已验证模型清单、Hugging Face / ModelScope 权重下载直链与后端能力矩阵，请参阅 **[docs/getting-started/Supported_Models.md](docs/getting-started/Supported_Models.md)**。

---

## 📊 性能基准（Intel Arc A770 16 GB，Windows 11）

### Qwen3.5-4B（`pp=2048, tg=1024`，greedy）

| 引擎 | 后端 | 模型 | Prefill | Decode |
|------|------|------|--------:|-------:|
| **Aila v0.4.2** | **Aurex ESIMD XMX + 原生 L0 解码图** | **Qwen3.5-4B BNB NF4（含视觉）** | **2,888 tok/s** | **66.7 tok/s** |
| Aila v0.1.3 | SYCL + oneDNN（旧架构） | Qwen3.5-4B BNB NF4（含视觉） | 1,649 tok/s | 58.0 tok/s |
| llama.cpp b8996 | SYCL | Qwen3.5-4B Q4_K_XL | 1,290 tok/s | 28.0 tok/s |
| llama.cpp b8996 | Vulkan | Qwen3.5-4B Q4_K_XL | 700 tok/s | 60.0 tok/s |

### MoE Hybrid 模型（`Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next`，Arc A770 16 GB + 18 核 Xeon / 64 GB 内存）

| 模型 | 测试场景 | 吞吐速度 | 说明 |
|------|----------|---------:|------|
| **Qwen4-35B-A3B BNB NF4** | 8K Prefill（`7,627 tok`, `chunk=8192`） | **2,503 tok/s** | `3.05 s`，紧凑 XMX MoE + ESIMD XMX QSA + GDN XMX |
| **Qwen4-35B-A3B BNB NF4** | Decode B1（`Q8 LM Head`） | **75.2 tok/s** | 原生 L0 逐层回放 + HC W8A16 |
| **Qwen4-35B-A3B BNB NF4** | Decode MTP `T=2`（`Q8 LM Head`, 默认 8T/500µs） | **88.1 tok/s** | `code` 场景（CPU 负载仅 ~32%）；中文 `70.6 tok/s` |
| **Qwen4-35B-A3B BNB NF4** | Decode **DFlash 2**（`--dflash2-model`，默认 NF4） | **126.9 tok/s** | 支持贪婪与无损投机采样（`code` `1.82×` / `math` `123.5 tok/s` / `qa` `95.6 tok/s`）；262K 多轮回滚 `111–138 tok/s`；216K Prefill `1,286 tok/s`（相对基线仅差 `0.9%`） |
| **Qwen4-35B-A3B BNB NF4** | 262K 稀疏 QSA + INT8 流式 KV（`--mtp --sample`） | **72.5 tok/s** | 原生 L0 无损投机拒绝采样 |
| **Qwen3.8-Flash-Next BNB NF4** | 8K Prefill（`7,764 tok`, `chunk=8192`） | **678.2 tok/s** | `11.45 s`（48 层，512 专家，62 GB 专家权重） |
| **Qwen3.8-Flash-Next BNB NF4** | Decode B1 / MTP `T=2` | **28.4 / 30.4 tok/s** | 两级 GPU `AdaptiveCache` + 大页 `HostArena` |

### 原生 MLX 模型基准（`Muse-Glimmer-1.5-30B`、`NemoChonk-Nano-95B`、`Qwen4-35B-A3B MLX4`、`Qwen3`/`Qwen3.5` MLX）

实测环境：**Intel Arc A770 16 GB**（Windows 11，18 核 Xeon / 64 GB 内存，greedy，Warmup ON）。完整 `3/4/6/8-bit` 位宽对比见 [docs/models/MLX_Quantization.md](docs/models/MLX_Quantization.md)。

| 模型 | 量化与体积 | 测试场景 | Prefill | Decode | 说明 |
|------|------------|----------|--------:|-------:|------|
| **NemoChonk-Nano-95B-A7B-Preview**（`mistral_large5_mxfp4`） | MLX `mxfp4` 4-bit（`56.7 GB`） | `pp=2048, tg=128` | **771.7 tok/s** *（热态 814.2）* | **39.7 tok/s** *（热态 41.4）* | 95B/7B MoE Hybrid；`pp=8192` 达 `564.8` / `32.9 tok/s`（[MistralLarge5_A770.md](docs/models/MistralLarge5_A770.md)） |
| **Muse-Glimmer-1.5-30B**（`muse_glimmer_mlx4`） | MLX `affine` 4-bit（`19.5 GB`） | `pp=2048, tg=128` | **700.2 tok/s** | **16.6 tok/s** | 30B 稠密；`pp=8192` 达 `390.8` / `16.5 tok/s` 零衰减（[MuseGlimmer_A770.md](docs/models/MuseGlimmer_A770.md)） |
| **Muse-Glimmer-1.5-30B + INT4 DFlash 2** | MLX4 + `fractional_q4`（`B=16`） | 代码提示词（`tg=256`） | — | **29.3 tok/s** | 较单模型提速 **`1.76×`**（`EAL=2.66`，草稿显存 `1,320 MB`） |
| **Qwen4-35B-A3B-4bit**（`qwen4exp_nf4`） | MLX `affine` 4-bit（`32.2 GB`） | `pp=8192, tg=64`（`--ple-host-ram`） | **2,655.1 tok/s** | **84.6 tok/s** | `pp=2048, tg=128` 达 `1,641.0` / **`90.4 tok/s`** |
| **Qwen4-35B-A3B-4bit + DFlash 2**（`--dflash2-quant mlx4`） | MLX4 + 在线 MLX4（`B=8`） | 代码提示词（`tg=256`） | — | **117.1 tok/s** | `EAL=3.19`，草稿显存仅 `159.0 MB` |
| **Qwen3.5-0.8B MLX**（`mlx-community`） | MLX `affine` 4-bit（`0.65 GB`） | `pp=2048, tg=256` | **7,753.6 tok/s** | **192.4 tok/s** | 3/6/8-bit 解码：`192.5` / `174.1` / `170.8 tok/s` |
| **Qwen3-0.6B MLX**（`mlx-community`） | MLX `affine` 4-bit（`0.35 GB`） | `pp=2048, tg=256` | **3,772.5 tok/s** | **144.4 tok/s** | 3/6/8-bit 解码：`144.7` / `135.8` / `136.0 tok/s` |

### 语音合成（`Qwen3-TTS-12Hz-0.6B-Base` 与 `VoxCPM2`）

| 引擎 | 模型 | RTF | 说明 |
|------|------|----:|------|
| **Aila** | VoxCPM2（48 kHz） | **0.45** | 原生 SYCL TSLM + RALM + LocDiT + FP32 AudioVAE V2（见 [VoxCPM2_A770.md](docs/models/VoxCPM2_A770.md)） |
| **Aila** | Qwen3-TTS-12Hz-0.6B-Base（24 kHz） | **0.89** | 原生 SG=16 BF16 GEMV（较基线 `8.08` 提速 9×，快于实时） |

### 多卡基准测试（双卡 Intel Arc A770 16 GB，Windows 11，`Qwen4-35B-A3B BNB NF4`）

实测环境：双卡 **Intel Arc A770 16 GB**（Windows 11 LTSC，64 GB RAM，驱动 `32.0.101.9261`，oneAPI 2026.2，`--kv-type int8 --ple-host-ram --context 262144 --reuse-sessions 1`，Warmup ON）。特别感谢 **`大地女神`** 提供双卡 A770 实机。完整拓扑守卫与压测详情见 [docs/serving/multi-gpu.md](docs/serving/multi-gpu.md)（英文）。

#### 模式对比（`PP=2` vs `DP=2` vs `PD 1P1D`）

| 模式 | 最适用场景 | 吞吐亮点 | 混合突发 SLA（2 活跃流 + `4.3K`/`8.7K` 冷 prefill） | 启动 / 峰值 RAM（`SHM PLE`） |
|------|------------|----------|---------------------------------------------------|------------------------------|
| **PP=2**（`--pp-devices 0,1`） | 单流极速与 512K 显存池化 | `c=1` `--no-mtp` `86.0` / MTP **`112–124.6`** / DFlash 2 **`183.0 tok/s`**（`pp512`）；`c=4` Ping-Pong **`253.6 tok/s`**；`c=8` **`314.4 tok/s`**；`2K`/`3K` prefill `-14.7%`/`-18.5%` | TPOT P99 `268.2 ms`，均速 `23.5 tok/s` | `37.0 s` / `11.7 GiB` |
| **DP=2**（`--dp-devices 0,1`） | 均衡高并发与 2× 前缀缓存 | CPU 物理核分区（`256t`）：`c=2` **`110.8`**（`+23.9%`）/ `c=4` **`153.6`**（`+25.4%`）/ `c=8` **`200.4 tok/s`**（`+17.8%`）；`128t` `c=8` **`215.7`**（纯解码 `263.9`）；MTP `c=2` **`142.1–143.7 tok/s`** | TPOT P99 `253.4 ms`，均速 `26.0 tok/s` | `53.6 s` / **`23.3–36.2 GiB`**（共享前 `57.8 GiB`） |
| **PD 1P1D**（`--pd-prefill-devices 0 --pd-decode-devices 1`） | 长 prefill 突发 + 低延迟流式解码 | `104.7K` `1,916.2` pp / `48.6`（DFlash 2 `60.0`）tg；`16K`/`64K` SHM 移交 **`78.6` / `175.3 ms`**（**5.2–6.5× 提速**）；命中 D 卡旁路 TTFT **`-80.8%` ~ `-94.3%`** | **TPOT P99 `47.5 ms`**（**5.3× 改善**），Max **`78.95 ms`**（`>250 ms` 卡顿清零），均速 **`61.1 tok/s`**；45K 重压突发 P99 **`47.6 ms`**（DP `3,047.7 ms`） | **`52.1 s`** / **`22.3–24.0 GiB`**（共享前 `56.0 GiB`，**`-60%`**） |

#### 长上下文扩展（`PP=2`，512K QSA-V2，全 GPU 常驻 INT8 KV）

| 上下文 | `--no-mtp` Prefill / Decode | `--dflash2-model` Prefill / Decode | 说明 |
|--------|----------------------------:|-----------------------------------:|------|
| **256K（`262,144`）** | `3,682.4` / `75.6 tok/s`（`71.2 s`） | `3,686.5` / `73.1 tok/s`（`71.1 s`） | `EAL=5.120`，零冷专家 |
| **480K（`491,520`）** | `3,153.6` / `70.7 tok/s`（`155.9 s`） | `3,155.5` / **`98.5 tok/s`**（`155.8 s`） | 较 QSA-V2 前基线（`56.7 tok/s`）提升 **`+73.7%`** |

---

## 🔧 系统要求与 Aurex 兼容性说明

- **显卡（预编译发行包）**：**Intel Arc Alchemist（DG2 / Xe-HPG）** 独立显卡 — **A770（16 GB，主要测试平台）**、A750、A580、A380（`≥ 8 GB` 显存）。
  > [!IMPORTANT]
  > 自 **v0.4.0** 起，官方 Windows 预编译发行包采用 **DG2 AOT（`-device dg2`）**、**Aurex ESIMD XMX（`dpasw`）** 与 **原生 Level Zero** 队列/解码图编译。非 DG2 架构显卡（如旧款 Xe-LP / UHD 核显，或 Xe2 / Battlemage B580）**无法直接二进制运行 DG2 AOT 预编译包**；其他具备 XMX 的 Intel GPU 需从源码开启 JIT（`-Profile Dev`）或指定对应目标设备自行编译。Aurex ESIMD/L0 图路径不再支持 OpenCL 后端。
- **操作系统**：Windows 10 22H2+ / Windows 11 x64（预编译发行包）与 Linux x64（源码构建，详见 [docs/getting-started/Linux-A770.md](docs/getting-started/Linux-A770.md)）。
- **显卡驱动**：最新 [Intel Arc 显卡驱动](https://www.intel.cn/content/www/cn/zh/products/docs/discrete-gpus/arc/software/drivers.html)（含 Level Zero 运行时）。
- **依赖运行库**：`Aila-vX.Y.Z-win64.zip` 已完整内置所需 oneAPI 2026.2、SYCL、TBB 与 MSVC CRT DLL。

---

## 📥 安装与拆分运行时布局

1. 安装最新 **Intel Arc 显卡驱动**。
2. 从 [GitHub Releases](https://github.com/Blackwood416/Aila/releases) 下载并解压 `Aila-v0.4.3-win64.zip`（Linux 端可从源码编译，详见 [docs/getting-started/Linux-A770.md](docs/getting-started/Linux-A770.md)）。
3. 将模型目录放入 `./models/`（或直接传入绝对路径）。

```text
Aila-v0.4.3-win64/
├── AilaServer.exe              # 纯 MSVC C++17 HTTP/SSE 服务（无 oneAPI 导入）
├── AilaShared.dll              # 兼容层 C ABI 宿主代理
├── AilaInference.dll           # 异步 C ABI 宿主代理
├── <MSVC CRT 宿主 DLL>
└── aila_runtime/
    ├── AilaWorker.exe          # 隔离的 SYCL / Aurex / Level Zero 推理工作进程
    ├── Aila.exe                # 独立 CLI 可执行文件
    ├── licenses/soxr/
    └── <oneAPI 2026.2、SYCL、TBB 及运行时 DLL>
```

- 在解压根目录直接启动 `AilaServer.exe` 时会自动探测 `aila_runtime\AilaWorker.exe`（无需手写 `--worker`）。
- 同一发行包内 `AilaServer.exe`、`AilaShared.dll`、`AilaInference.dll` 与 `AilaWorker.exe` 会校验 `AILA_BUILD_ID`，请勿混用跨版本二进制。
- Python / ComfyUI 等 C API 宿主嵌入时请先设置 `AILA_RUNTIME_DLL_DIR=aila_runtime`，不要将 `aila_runtime` 加入宿主 `PATH`（详见 [docs/serving/C_API.md](docs/serving/C_API.md)）。

---

## 🚀 快速开始

### 🌐 HTTP / SSE 服务与离线 WebUI（`AilaServer.exe`）

```powershell
# Qwen4-35B-A3B（262K 上下文、自动 INT8 KV + 流式卸载、投机 MTP、PLE N-gram 常驻主机内存）
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --context 262144 --kv-type auto --mtp --ple-host-ram --open

# Qwen4-35B-A3B 在 262K 上下文启用 DFlash 2 块并行投机解码（默认在线 NF4，同时支持贪婪与无损采样，并开启 TUI + WebUI）
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --dflash2-model .\models\Qwen4-35B-A3B-Dflash2 --context 262144 --ple-host-ram --tui --open

# 进一步降低 CPU 发热（将冷专家 CPU 线程池限制为 6 线程；默认 clamp(cores/2, 1, 8)）
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --context 262144 --mtp --ple-host-ram --cpu-threads 6

# Muse-Glimmer-1.5-30B MLX4 + INT4 DFlash 2 草稿器（自动识别后端）
.\AilaServer.exe --model .\models\Muse-Glimmer-1.5-30B-MLX-4bit --dflash2-model .\models\Muse-Glimmer-1.5-30B-INT4-assistant --context 16384 --open

# NemoChonk-Nano-95B-A7B-Preview MXFP4（自动识别后端，建议 >= 64 GB 主机内存）
.\AilaServer.exe --model .\models\NemoChonk-Nano-95B-A7B-Preview-MLX-4bit --context 16384 --open

# Qwen3.5-4B Hybrid NF4 + 连续批处理解码
.\AilaServer.exe --backend qwen35_nf4 --model .\models\Qwen3.5-4B-BNB-NF4-with-vision --sessions 4 --decode-batch-size 4 --open

# 多模态同服（LLM + ASR + TTS + YOLO26）
.\AilaServer.exe --model .\models\Qwen3.5-4B-BNB-NF4-with-vision `
    --asr-model .\models\Qwen3-ASR-1.7B-BNB-NF4 `
    --tts-model .\models\Qwen3-TTS-12Hz-0.6B-Base `
    --yolo-model .\models\yolo26\aila\n --port 8080
```

浏览器访问 `http://127.0.0.1:8080/` 即可使用内置 **Chat**、**Monitor（实时监控面板）**、**Media Lab**、**Config** 与 **Logs**；或在终端运行自带黑白双极交互监控 **Obsidian Monochrome TUI**（`--tui` 同服启动，或 `AilaServer top [http://host:port]` / `AilaServer --attach URL` 挂载到运行中的实例，支持 `[1-4]` 切换视图、MoE 驻留蜂窝图、热改配置及 `[r]x2` 重启）。完整服务选项与端点（`--api-key`、`--cors-origin`、`--config`、`--no-webui`、`--tui`）见 [docs/serving/inference-server.md](docs/serving/inference-server.md)。

### ⌨️ 独立命令行（`aila_runtime\Aila.exe`）

```powershell
# 交互式对话
.\aila_runtime\Aila.exe -m .\models\Qwen3.5-4B-BNB-NF4-with-vision

# Qwen4-35B-A3B / Qwen3.8-Flash-Next（262K 自动 INT8 KV + MTP + PLE 内存常驻）
.\aila_runtime\Aila.exe -m .\models\Qwen4-35B-A3B-BNB-NF4 -s 262144 --kv-type auto --mtp --ple-host-ram

# Qwen4-35B-A3B 启用 DFlash 2 块并行投机解码（默认在线 NF4 量化，同时支持 --greedy 与采样解码）
.\aila_runtime\Aila.exe -m .\models\Qwen4-35B-A3B-BNB-NF4 --dflash2-model .\models\Qwen4-35B-A3B-Dflash2 -s 262144 --ple-host-ram --greedy

# Prefill 与 Decode 性能基准测试
.\aila_runtime\Aila.exe -m .\models\Qwen3.5-4B-BNB-NF4-with-vision -s 4096 --bench --bench-pp 2048 --bench-tg 1024

# ASR 语音转录 / 强制对齐 / YOLO26 目标检测 / 零样本 ICL 音色克隆 TTS
.\aila_runtime\Aila.exe -m .\models\Qwen3-ASR-1.7B-BNB-NF4 --transcribe input.wav
.\aila_runtime\Aila.exe -m .\models\Qwen3-ForcedAligner-0.6B-BNB-NF4 --align-text "你好世界" --align-audio input.wav --align-lang Chinese
.\aila_runtime\Aila.exe -m .\models\yolo26\aila\n --detect image.jpg --save-detect result.png
.\aila_runtime\Aila.exe -m .\models\Qwen3-TTS-12Hz-0.6B-Base --synthesize "你好，世界。" --ref ref.wav --ref-text "参考文本" --output-wav out.wav
```

常用新参数（完整列表见 `--help` 及 [docs/internals/Environment_Variables.md](docs/internals/Environment_Variables.md)）：
- `--kv-type auto|bf16|int8`：`Qwen4Exp` 在 64K 以上自动启用 INT8 KV 与流式卸载。
- `--mtp` / `--no-mtp`、`--mtp-max-context N`（默认 `262144`）：投机 MTP 草稿/验证解码。
- `--dflash2-model <path>`、`--dflash2-quant nf4|bf16|q1|q2|q3|mlx2..mlx8|mlx4-all`（默认 `nf4`）、`--dflash2-gpu-codebooks`：启用 DFlash 2 块并行草稿器（覆盖 `Qwen4-35B-A3B` BNB/MLX4、`Muse-Glimmer-1.5-30B` INT4/BF16、`Qwen3.5-4B`；纯文本请求同时支持 greedy 与 `temperature > 0` / `top_p` / `top_k <= 64` 无损投机采样，并具备多轮快照回滚与空闲卸载能力；多模态与 penalties 自动透明回退单 token 解码；与内置 MTP 严格互斥并自动释放 `545 MB` 显存）。
- `--ple-host-ram` / `--no-ple-host-ram`：将 128 个 PLE N-gram 分片（35B 约 `11.9 GiB`）拷入匿名主机内存（需保留至少 `4 GiB` 物理内存余量），消除 SSD 缺页抖动并自动解除 PLE SafeTensors 映射。
- `--cpu-threads <N>`（`1..18`，默认 `auto`）：全局跨后端 CPU 工作线程上限（覆盖 `Qwen4Exp`、`MuseGlimmer`、`MistralLarge5` 及 `Qwen3.5` 视觉等异构后端）。
- `--vram-reserve-mb <N>`（`0..65536`，默认各后端自动 `950`/`1050`/`1400` MiB）：全局跨后端显存安全预留（MiB，对应 `AILA_VRAM_RESERVE_MB`）。
- `--tui`、`--tui-compact`、`--tui-plain`、`--tui-seam block|smooth|tri`、`--tui-refresh-ms N`、`top [URL]`、`--attach URL`：内置交互式黑白终端监控（`AilaServer --model ... --tui` 或 `AilaServer top http://127.0.0.1:8080`；按 `s` 可在 `block` `▟` 与 Powerline `smooth` `` 斜切拼缝间实时切换）。

### 多卡并行推理（`PP` / `DP` / `PD` 分离）

无需 P2P 直连即可在双卡 Intel Arc A770（DG2）上启动 `AilaServer`（特别感谢 **`大地女神`** 出借双卡 A770 实机支持；完整参数、拓扑限制与实测选型见 [docs/serving/multi-gpu.md](docs/serving/multi-gpu.md)）：

> **支持范围与限制**：官方验证覆盖双卡 **DG2 A770 16 GB**（`PP` 当前仅支持 `qwen4exp_nf4`；3+ 卡与异构 DG2 为实验性放行；默认拒绝 Xe2 / 核显 / 非 Intel 及跨架构 PP）。**Windows** 下 `--ple-host-ram` 在 DP/PD 多 Worker 间默认共享同一份 `11.92 GiB` 只读内存（`AILA_Q4E_PLE_SHM=1`）；**Linux** 下当前仍按 Worker 私有 `malloc` 分配。异构 DG2（如 A770+A750）可省略 `--pp-split` 启用显存加权自动切分。

```powershell
# PP 流水线并行（单流高速 / 512K 显存池化，Qwen4Exp）
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --pp-devices 0,1 --pp-split 20,20 --kv-type int8 --ple-host-ram --context 262144 --sessions 1

# DP 数据并行（扩展均衡多并发吞吐）
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --dp-devices 0,1 --kv-type int8 --ple-host-ram --context 262144 --sessions 2 --decode-batch-size 2

# PD 分离（长 prefill 突发 + 低尾延迟流式 decode 隔离）
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --pd-prefill-devices 0 --pd-decode-devices 1 --pd-min-prefill-tokens 256 --kv-type int8 --ple-host-ram --context 262144 --sessions 4 --decode-batch-size 4
```

---

## 📦 模型导出（BNB NF4）

使用 `tools/export/export_bnb_nf4.py` 将 Hugging Face 权重导出为 bitsandbytes NF4 格式（需 Intel XPU 版 `torch`、`transformers`、`bitsandbytes`）：

```powershell
python tools/export/export_bnb_nf4.py --source Qwen/Qwen3.5-4B --output ./models/Qwen3.5-4B-BNB-NF4-with-vision --vision
python tools/export/export_bnb_nf4.py --source Qwen/Qwen3-ASR-1.7B --output ./models/Qwen3-ASR-1.7B-BNB-NF4
```

---

## 🛠️ 从源码构建

**环境要求**：Windows 10/11 x64（Visual Studio 2022+ MSVC C++17/C++20、PowerShell 7 `pwsh`）或 Linux x64（GCC/Clang C++17 用于 `AilaServer`，详见 [docs/getting-started/Linux-A770.md](docs/getting-started/Linux-A770.md)）、Intel oneAPI Base Toolkit **2026.2+**（Windows 端 `icx-cl 2026.2.0` / Linux 端 `icx` 与 `icpx`、oneTBB）、**Level Zero SDK 1.33+**、CMake >= 3.24、Ninja，以及同级目录的 **[Aurex](https://github.com/Blackwood416/Aurex)** 仓库（`../Aurex`，或通过 `-AurexDir <path>` 指定）。

```powershell
# 1. Release / DG2 AOT 构建（Worker、CLI、共享库与测试）
pwsh -NoProfile -File build.ps1 -BuildDir build-refactor -Profile Release

# 2. 快速增量 GPU 迭代（DG2 AOT, per_source）或 JIT 构建（-Profile Dev）
pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT

# 3. 纯 MSVC HTTP/SSE 服务构建（首次会构建并锁定 Drogon/Trantor/JsonCpp；后续加 -SkipDependencies）
pwsh -NoProfile -File tools/server/build.ps1
pwsh -NoProfile -File tools/server/build.ps1 -SkipDependencies

# 4. 打包完整的 Windows 拆分布局发行包与 SHA256SUMS.txt
pwsh -NoProfile -File tools/package-release.ps1
```

> **手动执行 `AilaServer` CMake 构建命令需先导入 MSVC 环境。** `tools/server/build.ps1` 仅在其自身进程内加载 x64 MSVC 环境（`VsDevCmd.bat -arch=x64 -host_arch=x64`），因此不会持久化到外层终端。若需手动执行 `cmake` / `cmake --build build-refactor-server ...`，请从 **x64 Native Tools Command Prompt** 或已加载 `VsDevCmd.bat` 的终端运行；在简体中文（CP936）等非英文系统代码页下还需先执行 `chcp 65001`，以确保 MSVC `/showIncludes` 为 Ninja 输出 UTF-8。日常重编服务推荐直接重新运行 `pwsh -NoProfile -File tools/server/build.ps1 -SkipDependencies`（或直接运行 `tools/package-release.ps1`）。

---

## 🤝 贡献者

感谢所有为 **Aila** 做出贡献的开发者！

<p>
  <a href="https://github.com/Blackwood416" title="@Blackwood416"><img src="https://github.com/Blackwood416.png?size=88" width="44" height="44" alt="Blackwood416" /></a>
  <a href="https://github.com/duncanmcqueen" title="@duncanmcqueen"><img src="https://github.com/duncanmcqueen.png?size=88" width="44" height="44" alt="duncanmcqueen" /></a>
  <a href="https://github.com/XiaoCXXX" title="@XiaoCXXX"><img src="https://github.com/XiaoCXXX.png?size=88" width="44" height="44" alt="XiaoCXXX" /></a>
  <a href="https://github.com/savvadesogle" title="@savvadesogle"><img src="https://github.com/savvadesogle.png?size=88" width="44" height="44" alt="savvadesogle" /></a>
  <a href="https://github.com/1830488003" title="@1830488003"><img src="https://github.com/1830488003.png?size=88" width="44" height="44" alt="1830488003" /></a>
  <a href="https://github.com/domm671" title="@domm671"><img src="https://github.com/domm671.png?size=88" width="44" height="44" alt="domm671" /></a>
  <a href="https://github.com/yeweimei" title="@yeweimei"><img src="https://github.com/yeweimei.png?size=88" width="44" height="44" alt="yeweimei" /></a>
  <a href="https://github.com/qqjoyko" title="@qqjoyko"><img src="https://github.com/qqjoyko.png?size=88" width="44" height="44" alt="qqjoyko" /></a>
  <a href="https://github.com/aslater3" title="@aslater3"><img src="https://github.com/aslater3.png?size=88" width="44" height="44" alt="aslater3" /></a>
  <a href="https://github.com/rtlinux" title="@rtlinux"><img src="https://github.com/rtlinux.png?size=88" width="44" height="44" alt="rtlinux" /></a>
  <a href="https://github.com/NINE-99-nine" title="@NINE-99-nine"><img src="https://github.com/NINE-99-nine.png?size=88" width="44" height="44" alt="NINE-99-nine" /></a>
</p>

<details>
<summary>查看全部 11 位贡献者与主要贡献明细</summary>

| 贡献者 | PR | 主要贡献 |
| :--- | :---: | :--- |
| **[@Blackwood416](https://github.com/Blackwood416)** | 维护者 ([#2](https://github.com/Blackwood416/Aila/pull/2), [#3](https://github.com/Blackwood416/Aila/pull/3), [#28](https://github.com/Blackwood416/Aila/pull/28)) | 项目发起人与核心维护者（SYCL/Aurex 推理后端、DFlash 2、`AilaServer`、Unified Console WebUI、Obsidian TUI、发行构建体系） |
| **[@duncanmcqueen](https://github.com/duncanmcqueen)** | **7** ([#10](https://github.com/Blackwood416/Aila/pull/10), [#11](https://github.com/Blackwood416/Aila/pull/11), [#15](https://github.com/Blackwood416/Aila/pull/15), [#17](https://github.com/Blackwood416/Aila/pull/17), [#18](https://github.com/Blackwood416/Aila/pull/18), [#24](https://github.com/Blackwood416/Aila/pull/24), [#40](https://github.com/Blackwood416/Aila/pull/40)) | Linux Intel Arc 移植（`Qwen4Exp`、原生 Linux `AilaServer` 与 `AilaWorker`）、批量 PLE 预取（`process_madvise`）、服务端死锁与调度器窗口合批修复、跨轮 `tool_call_id` 复用与 Q4E 诊断 |
| **[@XiaoCXXX](https://github.com/XiaoCXXX)** | **7** ([#8](https://github.com/Blackwood416/Aila/pull/8), [#19](https://github.com/Blackwood416/Aila/pull/19), [#20](https://github.com/Blackwood416/Aila/pull/20), [#21](https://github.com/Blackwood416/Aila/pull/21), [#22](https://github.com/Blackwood416/Aila/pull/22), [#35](https://github.com/Blackwood416/Aila/pull/35), [#36](https://github.com/Blackwood416/Aila/pull/36)) | Windows 构建与服务端工具链修复（`dependencies.ps1`、`vswhere`、32 位 CMake `ze_loader.dll`、`--prefill-chunk-size`）、`--process-priority` 及子 Worker 优先级继承、Win11/前缀缓存运维文档 |
| **[@savvadesogle](https://github.com/savvadesogle)** | **2** ([#33](https://github.com/Blackwood416/Aila/pull/33), [#34](https://github.com/Blackwood416/Aila/pull/34)) | 扩展 server/IPC/CLI 上下文上限至 `1048576`，以及按角色为 LLM 与多模态 Worker 分别配置 `ONEAPI_DEVICE_SELECTOR` |
| **[@1830488003](https://github.com/1830488003)** | **2** ([#42](https://github.com/Blackwood416/Aila/pull/42), [#43](https://github.com/Blackwood416/Aila/pull/43), [Aurex#2](https://github.com/Blackwood416/Aurex/pull/2)) | 视觉会话后 `Qwen4Exp` 可选 L0 与 MTP 文本续写重放（`AILA_Q4E_VISION_TEXT_REPLAY`、Aurex RoPE 偏移支持）及单流双会话前缀缓存保留（`AILA_Q4E_TWO_CHAT_CACHE`） |
| **[@domm671](https://github.com/domm671)** | **1** ([#30](https://github.com/Blackwood416/Aila/pull/30), [Aurex#3](https://github.com/Blackwood416/Aurex/pull/3)) | 修复 `simdjson` 单头文件合并源码导致的 `AilaServer` 头文件依赖校验构建失败；Aurex 双 Token NF4 MoE 权重复用与 L1/L2 tile 缓存优化（`RoutedMoeMode`） |
| **[@yeweimei](https://github.com/yeweimei)** | **1** ([#23](https://github.com/Blackwood416/Aila/pull/23)) | 非 Windows 平台基于 `stb_image` 的图像解码支持 |
| **[@qqjoyko](https://github.com/qqjoyko)** | **1** ([#44](https://github.com/Blackwood416/Aila/pull/44)) | Linux 混合 P/E 核物理拓扑发现与 `pthread_setaffinity_np` 线程绑核（`CpuTilePool`），以及基于 Level Zero Sysman（`zesMemoryGetState`）的实时显存预算保护 |
| **[@aslater3](https://github.com/aslater3)** | **1** ([#46](https://github.com/Blackwood416/Aila/pull/46)) | Linux GPU 遥测在读取 `/proc/<pid>/fdinfo` 前通过 `fstatat` 预过滤 DRM 字符设备（主设备号 226），避免扫描超大 `fanotify` 描述符导致的 CPU 开销与 `kswapd` 唤醒 |
| **[@rtlinux](https://github.com/rtlinux)** | **1** ([#54](https://github.com/Blackwood416/Aila/pull/54), `d8867b4`) | 放宽 `tool_call_id` 校验（支持 `/` 与 `:`）、`cache_prompt` 前缀缓存控制、延迟 SSE 首帧 assistant role 修复 `llama-benchy` 指标（[#51](https://github.com/Blackwood416/Aila/issues/51)、[#52](https://github.com/Blackwood416/Aila/issues/52)）及长会话 MTP 诊断 |
| **[@NINE-99-nine](https://github.com/NINE-99-nine)** | **1** ([#76](https://github.com/Blackwood416/Aila/pull/76)) | 原生 C++/SYCL **VoxCPM2** 48 kHz TTS 引擎（TSLM/RALM/LocEnc/LocDiT/AudioVAE V2）、请求级 64-bit 固定种子确定性 TTS 采样、SHA-256 参考音色显存缓存及 Server/WebUI 媒体任务跟踪 |

</details>

---

## 🙏 致谢与许可

- **[Aurex](https://github.com/Blackwood416/Aurex)** — ESIMD XMX（`dpasw`）算子库与原生 Level Zero 解码图运行时
- **[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)** — NF4 量化格式与反量化参考
- **[Drogon](https://github.com/drogonframework/drogon)** 与 **[simdjson](https://github.com/simdjson/simdjson)** — 高并发 HTTP/SSE 服务与高速 JSON 解析
- **[llama.cpp jinja](https://github.com/ggml-org/llama.cpp/tree/master/common/jinja)** — 原生 C++ Jinja 聊天模板引擎
- **[KaTeX](https://katex.org/)**（MIT）— WebUI 离线 LaTeX 数学公式渲染
- **[libsoxr](https://sourceforge.net/projects/soxr/)**（LGPL v2.1）与 **[dr_libs](https://github.com/mackron/dr_libs)** — 音频重采样与解码

详见 [LICENSE](LICENSE)（`third_party/soxr` 遵循 [GNU LGPL v2.1](third_party/soxr/COPYING.LGPL)）。
