<p align="center">
  <img src="assets/banner.svg" alt="Aila — An inference engine leveraging Arc graphics" width="100%">
</p>

<p align="center">
  <b>专为 Intel Arc 显卡打造的高性能 LLM 与多模态推理引擎</b><br>
  <a href="README.md">English</a> &middot;
  <a href="docs/inference-server.md">HTTP/SSE 服务文档</a> &middot;
  <a href="docs/C_API.md">C API 文档</a> &middot;
  <a href="docs/Environment_Variables.md">环境变量参考</a>
</p>

---

**Aila** 是面向 **Intel Arc（Xe-HPG / DG2）** 显卡的原生 C++ / SYCL / Level Zero 推理引擎，底层由 **[Aurex](https://github.com/Blackwood416/Aurex)** 零溢出 ESIMD XMX（`dpasw`）算子库与原生 Level Zero Regular Command List 解码图驱动。引擎支持 bitsandbytes NF4 量化与 BF16 权重，覆盖 **Qwen4-35B-A3B**、**Qwen3.8-Flash-Next（MoE Hybrid）**、**Qwen3.5 Hybrid**、**Qwen3 Dense**、**DiffusionGemma** 以及多模态同服的 **ASR / 强制对齐 / TTS / YOLO26**，并提供拆分布局的纯 MSVC HTTP/SSE 服务与离线可视化监控 WebUI。

## ✨ 核心特性

- **⚡ Aurex ESIMD XMX 与原生 Level Zero 管线** — 零寄存器溢出（`0 B` spill）的 ESIMD XMX（`dpasw`）GEMM/SwiGLU、融合 NF4/W8A16 解码 GEMV、ESIMD XMX QSA/GDN Prefill 算子，以及单次提交的原生 Level Zero 解码图（覆盖 `Qwen3`、`Qwen3.5` 与 `Qwen4Exp` 全栈）。
- **🧠 262K 超长上下文 MoE Hybrid（`Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next`）** — 两级 GPU `AdaptiveCache` + 大页 `HostArena` 异构 CPU/GPU 协同计算、超过 64K 自动切换 INT8 KV（`--kv-type auto`）与 QSA KV 流式卸载、无损投机多 Token 预测（`--mtp`，支持贪心与 `--sample` 拒绝采样）、可选 PLE N-gram 查表卸载至主机内存（`--ple-host-ram`），以及低发热默认 CPU 调度（`--cpu-threads`，默认 `clamp(cores/2, 1, 8)`、`500 µs` 自旋）。
- **🚀 DFlash 2 块并行投机解码（`--dflash2-model`）** — 支持 `Qwen4-35B-A3B`（`B=8`）与 `Qwen3.5`（`B=16`）外部 5 层并行草稿器（CLI 与 `AilaServer` 均已接入）。默认启用在线 `Q2/nf4` 量化与主机码本（仅占 `151.4 MB` 显存）、单 Level Zero 图融合 Drafter+LM Head+Top-K+Selector、单遍 7/8-row ESIMD W8A16 LM Head、零 Barrier Subgroup-16 Split-K FlashDecoding 块注意力、置信度自适应 2/4 行 Verify 分块，并与内置 MTP 严格互斥释放 `545 MB` 显存；`Qwen4-35B-A3B` 实测可达 **`126.9 tok/s`（`1.82–1.90×`）**。
- **🌐 隔离式 HTTP/SSE 服务（`AilaServer.exe`）与 Obsidian 监控 WebUI** — 纯 MSVC C++17 Drogon 服务（零 GPU/oneAPI DLL 依赖），通过 Win32 命名管道（IPC v2）隔离驱动 `aila_runtime/AilaWorker.exe`。内置 OpenAI 兼容 `/v1/chat/completions`（SSE 流式、思考预算、工具调用、LCP 前缀会话复用、连续批处理解码）、多模态 `/v1/audio/*` 与 `/v1/vision/detections`，以及零 GPU 负担的离线 **Obsidian WebUI**（内置全屏 **Monitor** 面板与 `GET /api/telemetry`：1 Hz 主机侧 DXGI/PDH 采集 GPU 负载、整卡显存、CPU、内存、磁盘吞吐、实时 Decode/Prefill 折线、MoE 专家蜂窝驻留热力图、每槽位上下文进度与请求历史，全程零 `backdrop-filter` 与零 60fps 动画循环）。
- **🎙️ 全栈多模态能力** — Qwen4 / Qwen3.8 / Qwen3.5 视觉理解、Qwen3-ASR（离线与流式转录）、Qwen3-ForcedAligner 词级对齐、Qwen3-TTS（ICL 与 x-vector 零样本音色克隆、CustomVoice、VoiceDesign、24 kHz 流式 PCM，RTF `0.89`）、DiffusionGemma-26B-A4B 块扩散以及 NMS-free YOLO26 目标检测。
- **🔌 稳定隔离的 C API** — 拆分布局的 `AilaShared.dll` 与 `AilaInference.dll` 宿主代理层（无 oneAPI 导入），便于 Python、C#、Rust、Go 与 ComfyUI 安全集成，详见 [docs/C_API.md](docs/C_API.md)。

---

## 📦 支持的模型

| 模型 | 架构 | 量化 | 视觉 | 语音 (ASR / TTS) |
|------|------|------|------|------------------|
| [Qwen4-35B-A3B](https://www.modelscope.cn/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4) (`qwen4exp_nf4`) | MoE Hybrid（30 GDN + 10 QSA，256E，PLE） | BNB NF4 | ✅ | ❌ |
| [Qwen3.8-Flash-Next](https://www.modelscope.cn/models/Blackwood416/Qwen3.8-Flash-Next-BNB-NF4-v2) | MoE Hybrid（36 GDN + 12 QSA，512E，PLE） | BNB NF4 | ✅ | ❌ |
| [Qwen3.5-0.8B](https://huggingface.co/Blackwood416/Qwen3.5-0.8B-BNB-NF4-with-vision) / [4B](https://huggingface.co/Blackwood416/Qwen3.5-4B-BNB-NF4-with-vision) | Hybrid（GQA + DeltaNet） | BNB NF4, BF16 | ✅ | ❌ |
| [Qwen3-0.6B](https://huggingface.co/Blackwood416/Qwen3-0.6B-BNB-NF4) / [4B](https://huggingface.co/Blackwood416/Qwen3-4B-BNB-NF4) | Dense（GQA） | BNB NF4, BF16 | ❌ | ❌ |
| [DiffusionGemma-26B-A4B-it](https://www.modelscope.cn/models/Blackwood416/DiffusionGemma-26B-A4B-it-BNB-NF4) | 块扩散（Gemma 4 + MoE） | BNB NF4 | ✅ | ❌ |
| [Qwen3-ASR-0.6B](https://huggingface.co/Blackwood416/Qwen3-ASR-0.6B-BNB-NF4) / [1.7B](https://huggingface.co/Blackwood416/Qwen3-ASR-1.7B-BNB-NF4) | Dense + Audio Encoder | BNB NF4, BF16 | ❌ | ✅ ASR |
| [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Blackwood416/Qwen3-ForceAligner-0.6B-BNB-NF4) | Dense + Audio Encoder | BNB NF4, BF16 | ❌ | ✅ 对齐 |
| [Qwen3-TTS-12Hz-0.6B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) / [1.7B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Talker + Mimi Vocoder（Base / CustomVoice / VoiceDesign） | BF16 | ❌ | ✅ TTS |
| [YOLO26 n/s/m/l/x](https://docs.ultralytics.com/models/yolo26/) | 端到端 NMS-Free 目标检测（640×640） | FP16 | ✅ 检测 | ❌ |
| **DFlash 2 草稿模型（Qwen4-35B-A3B）** — [Hugging Face](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) / [ModelScope](https://www.modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) | 5 层因果块并行草稿器（`B=8`，`sw=2048`） | 在线 NF4（默认）, BF16 | ❌ | ❌ |
| **DFlash 2 草稿模型（Qwen3.5-4B）** — [Hugging Face](https://huggingface.co/nchapman/Qwen3.5-4B-DFlash2) / [vLLM 镜像](https://huggingface.co/vllm/Qwen3.5-4B-DFlash2) | 5 层双向块并行草稿器（`B=16`） | 在线 NF4（默认）, BF16 | ❌ | ❌ |

> YOLO26 权重需先转换为 Aila 稳定格式，详见 [docs/YOLO26.md](docs/YOLO26.md)。

---

## 📊 性能基准（Intel Arc A770 16 GB，Windows 11）

### Qwen3.5-4B（`pp=2048, tg=1024`，greedy）

| 引擎 | 后端 | 模型 | Prefill | Decode |
|------|------|------|--------:|-------:|
| **Aila v0.4.0** | **Aurex ESIMD XMX + 原生 L0 解码图** | **Qwen3.5-4B BNB NF4（含视觉）** | **2,888 tok/s** | **66.7 tok/s** |
| Aila v0.1.3 | SYCL + oneDNN（旧架构） | Qwen3.5-4B BNB NF4（含视觉） | 1,649 tok/s | 58.0 tok/s |
| llama.cpp b8996 | SYCL | Qwen3.5-4B Q4_K_XL | 1,290 tok/s | 28.0 tok/s |
| llama.cpp b8996 | Vulkan | Qwen3.5-4B Q4_K_XL | 700 tok/s | 60.0 tok/s |

### MoE Hybrid 模型（`Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next`，Arc A770 16 GB + 18 核 Xeon / 64 GB 内存）

| 模型 | 测试场景 | 吞吐速度 | 说明 |
|------|----------|---------:|------|
| **Qwen4-35B-A3B BNB NF4** | 8K Prefill（`7,627 tok`, `chunk=8192`） | **2,503 tok/s** | `3.05 s`，紧凑 XMX MoE + ESIMD XMX QSA + GDN XMX |
| **Qwen4-35B-A3B BNB NF4** | Decode B1（`Q8 LM Head`） | **75.2 tok/s** | 原生 L0 逐层回放 + HC W8A16 |
| **Qwen4-35B-A3B BNB NF4** | Decode MTP `T=2`（`Q8 LM Head`, 默认 8T/500µs） | **88.1 tok/s** | `code` 场景（CPU 负载仅 ~32%）；中文 `70.6 tok/s` |
| **Qwen4-35B-A3B BNB NF4** | Decode **DFlash 2**（`--dflash2-model`，默认 NF4，贪婪） | **126.9 tok/s** | `code` `1.82×` / `math` `123.5 tok/s`（`1.90×`）/ `qa` `95.6 tok/s`（`1.35×`）；`PP=8192` `2,138 tok/s`（Linux A770） |
| **Qwen4-35B-A3B BNB NF4** | 262K 稀疏 QSA + INT8 流式 KV（`--mtp --sample`） | **72.5 tok/s** | 原生 L0 无损投机拒绝采样 |
| **Qwen3.8-Flash-Next BNB NF4** | 8K Prefill（`7,764 tok`, `chunk=8192`） | **678.2 tok/s** | `11.45 s`（48 层，512 专家，62 GB 专家权重） |
| **Qwen3.8-Flash-Next BNB NF4** | Decode B1 / MTP `T=2` | **28.4 / 30.4 tok/s** | 两级 GPU `AdaptiveCache` + 大页 `HostArena` |

### 语音合成（`Qwen3-TTS-12Hz-0.6B-Base`）

| 引擎 | 模型 | RTF | 说明 |
|------|------|----:|------|
| **Aila** | Qwen3-TTS-12Hz-0.6B-Base | **0.89** | 原生 SG=16 BF16 GEMV（较基线 `8.08` 提速 9×，快于实时） |

---

## 🔧 系统要求与 Aurex 兼容性说明

- **显卡（预编译发行包）**：**Intel Arc Alchemist（DG2 / Xe-HPG）** 独立显卡 — **A770（16 GB，主要测试平台）**、A750、A580、A380（`≥ 8 GB` 显存）。
  > [!IMPORTANT]
  > 自 **v0.4.0** 起，官方 Windows 预编译发行包采用 **DG2 AOT（`-device dg2`）**、**Aurex ESIMD XMX（`dpasw`）** 与 **原生 Level Zero** 队列/解码图编译。非 DG2 架构显卡（如旧款 Xe-LP / UHD 核显，或 Xe2 / Battlemage B580）**无法直接二进制运行 DG2 AOT 预编译包**；其他具备 XMX 的 Intel GPU 需从源码开启 JIT（`-Profile Dev`）或指定对应目标设备自行编译。Aurex ESIMD/L0 图路径不再支持 OpenCL 后端。
- **操作系统**：Windows 10 22H2+ / Windows 11 x64。
- **显卡驱动**：最新 [Intel Arc 显卡驱动](https://www.intel.cn/content/www/cn/zh/products/docs/discrete-gpus/arc/software/drivers.html)（含 Level Zero 运行时）。
- **依赖运行库**：`Aila-vX.Y.Z-win64.zip` 已完整内置所需 oneAPI 2026.2、SYCL、oneDNN、TBB 与 MSVC CRT DLL。

---

## 📥 安装与拆分运行时布局

1. 安装最新 **Intel Arc 显卡驱动**。
2. 从 [GitHub Releases](https://github.com/Blackwood416/Aila/releases) 下载并解压 `Aila-v0.4.0-win64.zip`。
3. 将模型目录放入 `./models/`（或直接传入绝对路径）。

```text
Aila-v0.4.0-win64/
├── AilaServer.exe              # 纯 MSVC C++17 HTTP/SSE 服务（无 oneAPI 导入）
├── AilaShared.dll              # 兼容层 C ABI 宿主代理
├── AilaInference.dll           # 异步 C ABI 宿主代理
├── <MSVC CRT 宿主 DLL>
└── aila_runtime/
    ├── AilaWorker.exe          # 隔离的 SYCL / Aurex / Level Zero 推理工作进程
    ├── Aila.exe                # 独立 CLI 可执行文件
    ├── licenses/soxr/
    └── <oneAPI 2026.2、SYCL、oneDNN、TBB 及运行时 DLL>
```

- 在解压根目录直接启动 `AilaServer.exe` 时会自动探测 `aila_runtime\AilaWorker.exe`（无需手写 `--worker`）。
- 同一发行包内 `AilaServer.exe`、`AilaShared.dll`、`AilaInference.dll` 与 `AilaWorker.exe` 会校验 `AILA_BUILD_ID`，请勿混用跨版本二进制。
- Python / ComfyUI 等 C API 宿主嵌入时请先设置 `AILA_RUNTIME_DLL_DIR=aila_runtime`，不要将 `aila_runtime` 加入宿主 `PATH`（详见 [docs/C_API.md](docs/C_API.md)）。

---

## 🚀 快速开始

### 🌐 HTTP / SSE 服务与离线 WebUI（`AilaServer.exe`）

```powershell
# Qwen4-35B-A3B（262K 上下文、自动 INT8 KV + 流式卸载、投机 MTP、PLE N-gram 常驻主机内存）
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --context 262144 --kv-type auto --mtp --ple-host-ram --open

# Qwen4-35B-A3B 启用 DFlash 2 块并行投机解码（默认在线 NF4，纯文本贪婪自动加速，自动关闭内置 MTP）
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --dflash2-model .\models\Qwen4-35B-A3B-Dflash2 --context 8192 --open

# 进一步降低 CPU 发热（将冷专家 CPU 线程池限制为 6 线程；默认 clamp(cores/2, 1, 8)）
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --context 262144 --mtp --ple-host-ram --cpu-threads 6

# Qwen3.5-4B Hybrid NF4 + 连续批处理解码
.\AilaServer.exe --backend qwen35_nf4 --model .\models\Qwen3.5-4B-BNB-NF4-with-vision --sessions 4 --decode-batch-size 4 --open

# 多模态同服（LLM + ASR + TTS + YOLO26）
.\AilaServer.exe --model .\models\Qwen3.5-4B-BNB-NF4-with-vision `
    --asr-model .\models\Qwen3-ASR-1.7B-BNB-NF4 `
    --tts-model .\models\Qwen3-TTS-12Hz-0.6B-Base `
    --yolo-model .\models\yolo26\aila\n --port 8080
```

浏览器访问 `http://127.0.0.1:8080/` 即可使用内置 **Chat**、**Monitor（实时监控面板）**、**Media Lab**、**Config** 与 **Logs**。完整服务选项与端点见 [docs/inference-server.md](docs/inference-server.md)。

### ⌨️ 独立命令行（`aila_runtime\Aila.exe`）

```powershell
# 交互式对话
.\aila_runtime\Aila.exe -m .\models\Qwen3.5-4B-BNB-NF4-with-vision

# Qwen4-35B-A3B / Qwen3.8-Flash-Next（262K 自动 INT8 KV + MTP + PLE 内存常驻）
.\aila_runtime\Aila.exe -m .\models\Qwen4-35B-A3B-BNB-NF4 -s 262144 --kv-type auto --mtp --ple-host-ram

# Qwen4-35B-A3B 启用 DFlash 2 块并行投机解码（默认在线 NF4 量化，贪婪解码）
.\aila_runtime\Aila.exe -m .\models\Qwen4-35B-A3B-BNB-NF4 --dflash2-model .\models\Qwen4-35B-A3B-Dflash2 --greedy

# Prefill 与 Decode 性能基准测试
.\aila_runtime\Aila.exe -m .\models\Qwen3.5-4B-BNB-NF4-with-vision -s 4096 --bench --bench-pp 2048 --bench-tg 1024

# ASR 语音转录 / 强制对齐 / YOLO26 目标检测 / 零样本 ICL 音色克隆 TTS
.\aila_runtime\Aila.exe -m .\models\Qwen3-ASR-1.7B-BNB-NF4 --transcribe input.wav
.\aila_runtime\Aila.exe -m .\models\Qwen3-ForcedAligner-0.6B-BNB-NF4 --align-text "你好世界" --align-audio input.wav --align-lang Chinese
.\aila_runtime\Aila.exe -m .\models\yolo26\aila\n --detect image.jpg --save-detect result.png
.\aila_runtime\Aila.exe -m .\models\Qwen3-TTS-12Hz-0.6B-Base --synthesize "你好，世界。" --ref ref.wav --ref-text "参考文本" --output-wav out.wav
```

常用新参数（完整列表见 `--help` 及 [docs/Environment_Variables.md](docs/Environment_Variables.md)）：
- `--kv-type auto|bf16|int8`：`Qwen4Exp` 在 64K 以上自动启用 INT8 KV 与流式卸载。
- `--mtp` / `--no-mtp`、`--mtp-max-context N`（默认 `262144`）：投机 MTP 草稿/验证解码。
- `--dflash2-model <path>`、`--dflash2-quant nf4|bf16|q1|q2|q3`（默认 `nf4`）、`--dflash2-gpu-codebooks`：启用 DFlash 2 块并行草稿器（仅纯文本贪婪走多 token 窗口；采样/多模态自动透明回退单 token 解码；与内置 MTP 严格互斥并自动释放 `545 MB` 显存）。
- `--ple-host-ram` / `--no-ple-host-ram`：将 128 个 PLE N-gram 分片（35B 约 `11.9 GiB`）拷入匿名主机内存（需保留至少 `4 GiB` 物理内存余量），消除 SSD 缺页抖动并自动解除 PLE SafeTensors 映射。
- `--cpu-threads N`（`1..18`，默认 `clamp(cores/2, 1, 8)`）：限制冷专家 CPU 线程池占用。

---

## 📦 模型导出（BNB NF4）

使用 `export_bnb_nf4.py` 将 Hugging Face 权重导出为 bitsandbytes NF4 格式（需 Intel XPU 版 `torch`、`transformers`、`bitsandbytes`）：

```powershell
python export_bnb_nf4.py --source Qwen/Qwen3.5-4B --output ./models/Qwen3.5-4B-BNB-NF4-with-vision --vision
python export_bnb_nf4.py --source Qwen/Qwen3-ASR-1.7B --output ./models/Qwen3-ASR-1.7B-BNB-NF4
```

---

## 🛠️ 从源码构建

**环境要求**：Windows 10/11 x64、Intel oneAPI Base Toolkit **2026.2**（`icx-cl 2026.2.0`、oneDNN、oneTBB）、**Level Zero SDK 1.33+**、Visual Studio 2022+（MSVC C++17/C++20）、CMake >= 3.24、Ninja、PowerShell 7（`pwsh`），以及同级目录的 **[Aurex](https://github.com/Blackwood416/Aurex)** 仓库（`../Aurex`，或通过 `-AurexDir <path>` 指定）。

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

---

## 🤝 贡献者看板

感谢所有向 **Aila** 提交并成功合并 PR 的贡献者：

| 贡献者 | 已合并 PR | 主要贡献 |
| :--- | :---: | :--- |
| <a href="https://github.com/Blackwood416"><img src="https://github.com/Blackwood416.png?size=48" width="36" valign="middle" alt="Blackwood416" /></a> **[@Blackwood416](https://github.com/Blackwood416)** | 维护者 ([#2](https://github.com/Blackwood416/Aila/pull/2), [#3](https://github.com/Blackwood416/Aila/pull/3)) | 项目发起人与核心维护者（SYCL/Aurex 推理后端、DFlash 2、`AilaServer`、发行构建体系） |
| <a href="https://github.com/duncanmcqueen"><img src="https://github.com/duncanmcqueen.png?size=48" width="36" valign="middle" alt="duncanmcqueen" /></a> **[@duncanmcqueen](https://github.com/duncanmcqueen)** | **5** ([#10](https://github.com/Blackwood416/Aila/pull/10), [#11](https://github.com/Blackwood416/Aila/pull/11), [#15](https://github.com/Blackwood416/Aila/pull/15), [#17](https://github.com/Blackwood416/Aila/pull/17), [#18](https://github.com/Blackwood416/Aila/pull/18)) | Linux Intel Arc 移植（`Qwen4Exp`、原生 Linux `AilaServer` 与 `AilaWorker`）、批量 PLE 预取（`process_madvise`）、服务端死锁修复 |
| <a href="https://github.com/XiaoCXXX"><img src="https://github.com/XiaoCXXX.png?size=48" width="36" valign="middle" alt="XiaoCXXX" /></a> **[@XiaoCXXX](https://github.com/XiaoCXXX)** | **5** ([#8](https://github.com/Blackwood416/Aila/pull/8), [#19](https://github.com/Blackwood416/Aila/pull/19), [#20](https://github.com/Blackwood416/Aila/pull/20), [#21](https://github.com/Blackwood416/Aila/pull/21), [#22](https://github.com/Blackwood416/Aila/pull/22)) | Windows 构建与服务端工具链修复（`dependencies.ps1` PS 5.1 stderr/死锁修复、`vswhere` 自动发现、32 位 CMake `ze_loader.dll` 兼容、`--prefill-chunk-size` 传递、构建文档） |

---

## 🙏 致谢与许可

- **[Aurex](https://github.com/Blackwood416/Aurex)** — ESIMD XMX（`dpasw`）算子库与原生 Level Zero 解码图运行时
- **[oneDNN](https://github.com/oneapi-src/oneDNN)** — 辅助深度学习原语库
- **[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)** — NF4 量化格式与反量化参考
- **[Drogon](https://github.com/drogonframework/drogon)** 与 **[simdjson](https://github.com/simdjson/simdjson)** — 高并发 HTTP/SSE 服务与高速 JSON 解析
- **[llama.cpp jinja](https://github.com/ggml-org/llama.cpp/tree/master/common/jinja)** — 原生 C++ Jinja 聊天模板引擎
- **[libsoxr](https://sourceforge.net/projects/soxr/)**（LGPL v2.1）与 **[dr_libs](https://github.com/mackron/dr_libs)** — 音频重采样与解码

详见 [LICENSE](LICENSE)（`third_party/soxr` 遵循 [GNU LGPL v2.1](third_party/soxr/COPYING.LGPL)）。
