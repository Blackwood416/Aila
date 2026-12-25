# VoxCPM2 A770 原生推理引擎

这是 Aila 仓库内新增的 **VoxCPM2 原生 TTS 引擎**。运行时只使用 C++ / SYCL / oneAPI，不调用 Python `voxcpm`、PyTorch、ComfyUI 或 ggml 做推理。当前入口为独立可执行文件 `AilaVoxCPM2Tts.exe`；尚未注册进 `AilaServer` 的 `/v1/audio/speech`。

## 已实现

- 28 层 TSLM、8 层 RALM、12 层 LocEnc、12 层 LocDiT（10 步 CFM，CFG=2.0）和 AudioVAE V2 编解码。
- 零样本合成（Voice Design）。
- 参考克隆：仅参考音频（reference-only）以及参考音频 + 原文 + prompt continuation（ultimate cloning，同一参考同时作为 reference 和 prompt）。
- VoxCPM2 的括号内联风格前缀；由调用方传入 `--control`，引擎按官方用法包成 `(...)` 接到目标文本前。
- 48 kHz 输出、固定 seed、参考内容寻址缓存、可选 `--repeat` 基准。
- 可选环境变量：`AILA_VOXCPM2_LM_NF4=1` 使用 TSLM/RALM NF4；`AILA_VOXCPM2_DIT_NF4=1` 使用 DiT NF4。**两者默认关闭**，见下方“未采用为默认”的实测原因。
- 默认开启 DiT 的 SYCL 命令图：两边 CFG 合并成同一个 batch=2 的 12 层 decoder（块对角 attention mask），整段 9 次 Euler 估算被捕获并 replay；捕获或工作失败时自动回退 eager。
- 不再自行实现卷积：AudioVAE 的 Causal Conv1d / Causal Transpose Conv1d 直接用 Aurex `conv1d_f32` / `conv_transpose1d_f32`；RMSNorm、GEMM/GEMV、Attention、SwiGLU、KV cache、embedding 用 Aila/Aurex 现有实现。

## 模型资产

运行时读取：

| 路径 | 内容 |
|---|---|
| `F:\LLM_Model\aila\VoxCPM2` | 原始下载的 VoxCPM2：`config.json`、tokenizer、`model.safetensors`、`audiovae.pth` |
| `F:\LLM_Model\aila\VoxCPM2-aila\vae_f32.safetensors` | 从 `audiovae.pth` 折入 weight_norm 的派生权重（必需） |
| `F:\LLM_Model\aila\VoxCPM2-aila\dit_nf4.safetensors` | 可选 DiT NF4（84 个 decoder 线性层） |
| `F:\LLM_Model\aila\VoxCPM2-aila\lm_nf4.safetensors` | 可选 TSLM/RALM NF4（252 个线性层） |

原始模型目录不改。转换脚本在 `tools/voxcpm2/`：`convert_vae_weights.py`、`export_dit_nf4.py`、`export_lm_nf4.py`。NF4 脚本需要 `torch`、`safetensors`、`bitsandbytes`（本机在 jiujiu-2 ComfyUI venv 中运行，`PYTHONUTF8=1`）。

## 构建

和 Aila 其它目标相同，使用 oneAPI 2026.2 / DG2 配置：

```powershell
pwsh -NoProfile -File build.ps1 -BuildDir build-refactor -Targets AilaVoxCPM2Tts
```

产物：`build-refactor\AilaVoxCPM2Tts.exe`。测试目标：

```powershell
pwsh -NoProfile -File build.ps1 -BuildDir build-refactor -Targets AilaVoxCPM2LayerTests,AilaVoxCPM2EngineTests
```

## 调用

```powershell
# 零样本 Voice Design
AilaVoxCPM2Tts.exe --model-dir F:\LLM_Model\aila\VoxCPM2 --text "今天先到这里，明天我们继续。" --out out.wav --seed 42

# Ultimate cloning：--ref 旁有同名 .txt 时自动读参考原文
AilaVoxCPM2Tts.exe --model-dir F:\LLM_Model\aila\VoxCPM2 --text "你好。" --ref voice.wav --out clone.wav --seed 42

# 内联风格前缀 + 重复测量（第 2 次命中参考缓存）
AilaVoxCPM2Tts.exe --model-dir F:\LLM_Model\aila\VoxCPM2 --text "今天先到这里，明天我们继续。" --ref voice.wav --control "slightly faster, cheerful tone" --out control.wav --seed 42 --repeat 2
```

`--ref` 给定但没有 `--ref-text` 且找不到同名 `.txt` 时走 reference-only cloning（不提供转写）。`--language` 不属于 VoxCPM2 的接口；模型自动处理语言。CLI 在 Windows 上通过 `CommandLineToArgvW` 接收 UTF-8 参数；但 Aila 现有 `load_audio`/`save_wav` 使用窄路径，中文参考音频路径会在解码时崩溃，中文输出文件名会被写坏。当前请把参考音频和输出都放到 ASCII 路径（例如先把 `达妮娅.wav` 复制成 `daniya.wav`）。目标文本、`--control` 和 `--ref-text` 的 UTF-8 内容本身不受影响。

## 数值对齐（固定噪声注入，BF16 / FP32，对比官方 PyTorch CPU BF16）

对照保存在工作区 `_work\tts\voxcpm2-engine-20261225\dumps\`，不进入仓库。

| 阶段 | relative L2 | cosine |
|---|---:|---:|
| base_lm prefill | 0.01005 | 0.999951 |
| 第一 CFM patch（DiT） | 0.01012 | 0.999949 |
| DiT 首步 estimator | 0.00743 | 0.999972 |
| zero-shot 4 patch latent | 0.01428 | 0.999899 |
| AudioVAE decode（喂官方 latent） | 0.0000031 | 1.000000 |
| AudioVAE reference encode | 0.000118 | 1.000000 |
| ultimate clone latent（含 3 上下文 patch） | 0.00565 | 0.999984 |
| ultimate clone 最终 PCM | 0.00105 | 0.999999 |

固定噪声注入只用于对照；正式路径用 `std::mt19937_64(seed)` + `std::normal_distribution<float>` 产生每 patch 的噪声，因此同 seed 的二进制逐字节可复现（已对重复运行的 WAV 做 SHA-256 验证）。

## A770 实测（2026-12-25，空载；Release/Custom，DG2 AOT=OFF，BF16 默认，official timesteps=10, cfg=2.0, seed=42）

时间口径：模型/图/内核均已加载并 warmup；`synth_s` 为一次 `synthesize` 的墙钟，包含参考处理、TSLM/RALM、CFM、VAE 和输出准备；不含模型加载。RTF = synth_s / 实际音频秒数。表格是 `--repeat 2` 的第二次（零样本自身没有参考缓存；克隆第二次命中参考缓存）。

| 用例 | 音频 s | synth_s | RTF | peak VRAM |
|---|---:|---:|---:|---:|
| 零样本短句「你好。」 | 0.80 | 0.371 | **0.464** | 5.51 GB |
| 零样本中句「今天先到这里，明天我们继续。」 | 3.04 | 1.375 | **0.452** | 6.20 GB |
| 零样本长句（约 35 汉字） | 4.80 | 2.164 | **0.451** | 6.75 GB |
| 达妮娅 clone「你好。」（参考缓存热） | 1.92 | 0.902 | **0.470** | 6.01 GB |
| 达妮娅 clone + `slightly faster, cheerful tone`（参考缓存热） | 8.00 | 3.660 | **0.457** | 7.88 GB |

冷参考（`--repeat 2` 第一次）：克隆短句 RTF 0.718，带控制长句 RTF 0.554；命中缓存后分别降到 0.470 / 0.457。参考缓存按 16 kHz 样本身份（SHA-256）+ 左/右 padding 区分，最多 8 项，命中时把条目移到末尾；缓存内容为 VAE 特征和 LocEnc 之后的 2048 维 patch embedding。它不是 promp KV cache，因此不会改变合成语义。

## 未采用为默认的实验

- **DiT NF4**：同机实验里有效探测到 `fused_gemm` 路径，但小 M=22 的 NF4 XMX 路径比 BF16 慢（CFM 阶段约 0.043 -> 0.066 s/patch 级别；短句整词 RTF 也变慢）；且 zero-shot 4 patch latent 余弦只有 0.83，明显漂移。默认关闭。
- **TSLM/RALM NF4**：单个 4.8 s 零样本长句从 RTF 0.451 到约 0.421，带来约 1 GB 额外常驻显存；与 BF16 同噪声的 PCM 相位差异很大，质量未由九九听感确认。保留为 `AILA_VOXCPM2_LM_NF4=1` 实验项，默认关闭。

## 验收与当前边界

- 硬线：5–15 s 句子 RTF ≤ 0.5；2–4 s 句子 RTF ≤ 0.6。本次 BF16 实测满足；目标 0.35 未达到。
- 输出 48 kHz。Aila 现有 `synthesizeSpeech`/C-API 以 24 kHz 保存的假设尚未改，因此本引擎目前没有接进 AilaServer 的 `/v1/audio/speech`，也没有流式、并发 batching、LoRA/训练、自动 ASR 补参考文本。
- 单实例串行；参考缓存未做跨线程锁，接入服务前必须加请求串行或锁。
- Aila 现有的 `load_audio`/`save_wav` 窄路径问题会影响中文参考音频路径和中文输出文件名；CLI 的参考原文自动读取已用 `std::filesystem` 宽路径处理。
- 没有把参考缓存做成 Qwen3-TTS 的通用缓存类；两者的数据形态和生命周期不同，沿用各自引擎内部实现，避免耦合。

## 已运行的验证

- `AilaVoxCPM2LayerTests <model> <oracle>`：embedding、base_lm prefill、DiT、time table、首步 estimator。
- `AilaVoxCPM2EngineTests <model> <oracle>`：zero-shot latent、official latent 的 VAE 解码、引擎 latent 的 VAE 解码、VAE 参考编码、ultimate clone latent/PCM、DiT graph=1。两个目标均通过。
- 固定 seed 重复运行，输出 WAV SHA-256 相同。
- 用本机 Aila Qwen3-ASR 对样本转写：零样本中句和 clone 短句「你好。」转写正确；带内联风格前缀样本会连着前缀一起被转写，官方 PyTorch 样本也同样如此（当前模型/ASR 的已知现象，非本引擎 tokenizer 偏差）。

## 文件

- 核心：`src/voxcpm2/VoxCPM2Engine.*`、`VoxCPM2Layers.*`、`VoxCPM2DiT.*`、`VoxCPM2LocEnc.*`、`VoxCPM2FSQ.*`、`VoxCPM2AudioVAE.*`、`VoxCPM2Ops.*`。
- 入口：`tools/voxcpm2/voxcpm2_tts.cpp`；资产脚本：`tools/voxcpm2/*.py`。
- 测试：`tests/models/VoxCPM2LayerTests.cpp`、`tests/models/VoxCPM2EngineTests.cpp`。
- 外部 oracle、固定噪声与结果：`_work\tts\voxcpm2-engine-20261225\`。
