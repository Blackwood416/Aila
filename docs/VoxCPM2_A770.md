# VoxCPM2 A770 原生推理引擎

这是 Aila 仓库内新增的 **VoxCPM2 原生 TTS 引擎**。运行时只使用 C++ / SYCL / oneAPI，不调用 Python `voxcpm`、PyTorch、ComfyUI 或 ggml 做推理。既可作为独立程序 `AilaVoxCPM2Tts.exe` 使用，也已通过 `--tts-model` 接入 `AilaServer` 的 OpenAI 兼容 `POST /v1/audio/speech`（48 kHz WAV/PCM）。

## 已实现

- 28 层 TSLM、8 层 RALM、12 层 LocEnc、12 层 LocDiT（10 步 CFM，CFG=2.0）和 AudioVAE V2 编解码。
- 零样本合成（Voice Design）。
- 参考克隆：仅参考音频（reference-only）以及参考音频 + 原文 + prompt continuation（ultimate cloning，同一参考同时作为 reference 和 prompt）。
- VoxCPM2 的括号内联风格前缀；由调用方传入 `--control`，引擎按官方用法包成 `(...)` 接到目标文本前。
- 48 kHz 输出、可选固定 seed（不指定时随机）、参考内容寻址缓存、可选 `--repeat` 基准。
- `AilaServer --tts-model F:\LLM_Model\aila\VoxCPM2` 自动识别 `architecture: voxcpm2`；`/v1/audio/speech` 的 WAV 路径保留 48 kHz 头，C API 文件输出也按模型采样率写 WAV。HTTP 端已禁用“无采样率字段的 24 kHz 内存快路径”，统一走能保留采样率的 WAV 文件路径。
- 逐 patch 流式输出：`VoxCPM2::Engine::SynthesisOptions::on_audio`、`InferenceEngine::synthesizeSpeechStream`、`aila_synthesize_stream_ex` 和 `Aila.exe --stream-tts` 都已支持。流式非默认参数（`inference_timesteps != 10` 或 `cfg_value != 2.0`）走 eager；默认 10 步 / 2.0 仍走命令图。
- 连续流匹配生成参数：`inference_timesteps`（1..100，默认 10）、`cfg_value`（(0,10]，默认 2.0）、`max_patches`（0=自动，上限 2000）。HTTP 字段名与 C API `AilaTTSOptions` 字段同名。Qwen 的 `temperature / top_p / top_k / repetition_penalty / max_tokens` 是离散 token 采样参数，**不适用于 VoxCPM2**。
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

### HTTP 服务

```powershell
# 在 Aila\src 下构建 worker 与 server（当前开发构建目录为 build-refactor / build-server-out）
pwsh build.ps1 -BuildDir build-refactor -Targets AilaWorker
pwsh tools/server/build.ps1 -BuildRoot build-server-out -DependencyRoot ../build-deps -SkipDependencies

# 启动：9082 上同时只放一个 TTS 模型（先停掉旧的 Qwen TTS 9082 实例）
.\build-server-out\AilaServer.exe --tts-model F:\LLM_Model\aila\VoxCPM2 `
  --worker .\build-refactor\AilaWorker.exe --host 127.0.0.1 --port 9082
```

`/v1/audio/speech` 请求示例（`reference_audio_base64` 与 `instruct` 可同时出现）：

```json
{
  "input": "今天先到这里，明天我们继续。",
  "reference_audio_base64": "<wav base64>",
  "reference_audio_ext": "wav",
  "reference_text": "好吧好吧……我会帮你的。",
  "instruct": "slightly faster, cheerful tone",
  "seed": 42,
  "inference_timesteps": 10,
  "cfg_value": 2.0,
  "max_patches": 0,
  "response_format": "wav"
}
```

有 `instruct` 时按下面的规则走 reference-only 可控克隆，返回的音频不再朗读风格前缀；`response_format=pcm` 时是 48 kHz 单声道 16-bit PCM。

`seed`、`inference_timesteps`、`cfg_value`、`max_patches` 可省略；省略时 seed 随机（日志会打印 `[VoxCPM2] random seed=...`，填回即可复现），其余分别为 10、2.0、自动。`max_patches=0` 表示按目标 token 数自动估计（最多 2000）。`temperature / top_p / top_k / repetition_penalty / max_tokens` 仍由 Qwen3TTS 使用。

### WebUI（多模态实验室 → TTS 语音合成）

- WebUI 根据 `/health` 里 `modality_models.tts` 的已加载模型自动切换 TTS 面板；没有改 Qwen3TTS 的字段逻辑。
- **VoxCPM2 面板**只显示它实际支持的字段：文本、参考音频、参考原文、风格/音色描述、seed、输出格式；高级区是 `inference_timesteps / cfg_value / max_patches` 与模式提示。
- **Qwen3TTS 面板**保持原来的 `voice / language / clone mode / temperature / top_p / top_k / repetition_penalty / max_tokens`，并补上 seed 字段。
- seed 留空时每次随机生成不同 take；填入整数则固定 seed、结果可复现。界面标签与 placeholder 都明确提示“留空 = 随机”。
- 选择参考音频后面板内立即出现 `<audio controls>` 试听播放器；切换文件或清除时释放旧 object URL。
- “开始合成”按钮已移到左侧文本输入框下方、参数区之前，与右侧结果区同一屏可见，不用在弹窗里上下滚动找按钮。
- 参考音频 `File` 现在存进前端 `mediaState.ttsRefFile`，面板重渲染或再次生成后仍显示已选文件名并可继续复用；有独立的“清除”按钮。刷新页面后仍会清空（与其它表单字段一致）。

## 风格指令的模式规则

VoxCPM2 2.0.3 的内联括号风格前缀只在 **reference-only / controllable cloning** 生效；在 ultimate cloning（`prompt_wav + prompt_text + reference_wav`）里控制前缀会被当成正文读出来。因此引擎现在按以下规则选择模式：

- 有参考音频、**没有**风格指令：参考原文非空则 ultimate cloning；否则 reference-only cloning。
- 有参考音频、**有**风格指令：一律走 controllable reference-only cloning，`reference_text` 即使传入也不送入 prompt continuation；这样才能保证风格前缀影响语气而不会被朗读。
- 没有参考音频：zero-shot / Voice Design，风格指令按官方括号前缀生效。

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
| 达妮娅 clone + `slightly faster, cheerful tone`（参考缓存热） | 2.08 | 1.008 | **0.484** | 5.99 GB |

冷参考（`--repeat 2` 第一次）：克隆短句 RTF 0.718，带控制中句 RTF 0.630；命中缓存后分别降到 0.470 / 0.484。带控制样本修正前会朗读风格前缀并生成约 8 s；修正后走 reference-only 可控克隆为 2.08 s。参考缓存按 16 kHz 样本身份（SHA-256）+ 左/右 padding 区分，最多 8 项，命中时把条目移到末尾；缓存内容为 VAE 特征和 LocEnc 之后的 2048 维 patch embedding。它不是 prompt KV cache，因此不会改变合成语义。

## 未采用为默认的实验

- **DiT NF4**：同机实验里有效探测到 `fused_gemm` 路径，但小 M=22 的 NF4 XMX 路径比 BF16 慢（CFM 阶段约 0.043 -> 0.066 s/patch 级别；短句整词 RTF 也变慢）；且 zero-shot 4 patch latent 余弦只有 0.83，明显漂移。默认关闭。
- **TSLM/RALM NF4**：单个 4.8 s 零样本长句从 RTF 0.451 到约 0.421，带来约 1 GB 额外常驻显存；与 BF16 同噪声的 PCM 相位差异很大，质量未由九九听感确认。保留为 `AILA_VOXCPM2_LM_NF4=1` 实验项，默认关闭。

## 验收与当前边界

- 硬线：5–15 s 句子 RTF ≤ 0.5；2–4 s 句子 RTF ≤ 0.6。本次 BF16 实测满足；目标 0.35 未达到。
- 输出 48 kHz；HTTP 的 WAV/PCM 和 C API 文件输出都按模型采样率处理。流式已支持引擎 / C API / CLI；**HTTP `/v1/audio/speech` 与 WebUI 不提供流式**（Qwen3TTS 同样只在底层流式，HTTP/UI 也是整段返回）。没有并发 batching、LoRA、训练、自动 ASR 补参考文本；这些 Qwen3TTS 也不支持，不属于需要对齐的能力。
- 单实例串行；`MediaWorkerClient` 用互斥锁串行化 TTS 请求，因此参考缓存不会被并发访问。若以后绕开该锁做并发，需要给参考缓存加锁。
- Aila 现有的 `load_audio`/`save_wav` 窄路径问题会影响中文参考音频路径和中文输出文件名；CLI 的参考原文自动读取已用 `std::filesystem` 宽路径处理。
- 没有把参考缓存做成 Qwen3-TTS 的通用缓存类；两者的数据形态和生命周期不同，沿用各自引擎内部实现，避免耦合。

## 已运行的验证

- `AilaVoxCPM2LayerTests <model> <oracle>`：embedding、base_lm prefill、DiT、time table、首步 estimator。
- `AilaVoxCPM2EngineTests <model> <oracle>`：zero-shot latent、official latent 的 VAE 解码、引擎 latent 的 VAE 解码、VAE 参考编码、ultimate clone latent/PCM、DiT graph=1。两个目标均通过。
- 固定 seed 重复运行，输出 WAV SHA-256 相同。
- 不传 seed 的两次 WebUI 生成 hash 不同；固定 `seed=7` 的两次生成 hash 相同；服务日志分别打印了两次随机 seed（10599712880351669292 / 12117440316549835161）。
- 流式自检（零样本）与 CLI 流式/阻塞对照（零样本、参考音频）均为逐样本 `max_abs=0`；CLI 流式/阻塞 WAV 的 SHA-256 相同，已验证 48 kHz、46080 / 69120 样本。`--stream-tts` 的原始 stdout 是 48 kHz float32 mono。
- HTTP 参数生效：同一输入下 `inference_timesteps=5` 与 10、`cfg_value=1.0` 与 2.0 的输出 hash/波形均不同；`max_patches=6` 将输出限制在 6 个 patch（0.96 s）。
- WebUI 自动化（Edge headless + CDP，端口 9096）：VoxCPM2 面板出现 Vox 字段且无 Qwen 专有字段；选参考音频后出现播放器且连续生成时两次请求都带 `reference_audio_base64`（690084 chars），第二次无需重新选文件；按钮位于参考音频输入之前；一次带 `seed=7 / inference_timesteps=5 / cfg_value=1.5 / max_patches=6 / instruct` 的请求字段完整写入、无错误。
- 音质审计（详见 `_work\tts\voxcpm2-engine-20261225\audio_quality_audit.md`）：HTTP PCM16 相对 CLI float32 的最大差 ≤4.0e-5、rel L2 ≤0.000244；48 kHz、无削波、DC 正常。官方与本地相同固定噪声对齐保持；多个 seed 下官方与本地的高频占比/响度都随 take 波动，没有发现引擎系统性偏噪。已知模型侧参考噪声放大、偶发气声/尖刺属于模型/runtime 采样风险。
- Qwen3TTS 0.6B 回归：新 server/worker 的无参考无 seed 请求仍然 HTTP 200、24 kHz、80640 样本；Qwen WebUI 面板仍显示原字段。
- 用本机 Aila Qwen3-ASR 对样本转写：零样本中句、clone 短句「你好。」转写正确；修正后的带 `slightly faster, cheerful tone` 可控克隆只转写出“今天先到这里，明天我们继续。”，不再出现风格前缀。HTTP 的 zero-shot / ultimate clone / controllable clone 三个请求均为 HTTP 200 且返回 48 kHz WAV。
- Qwen3-TTS 0.6B 回归：同一新 server/worker 的 `/v1/audio/speech` 无参考、无 seed 请求仍为 HTTP 200、24 kHz、2.8 s，说明采样率/文件路径改动未破坏旧 TTS。

## 文件

- 核心：`src/voxcpm2/VoxCPM2Engine.*`、`VoxCPM2Layers.*`、`VoxCPM2DiT.*`、`VoxCPM2LocEnc.*`、`VoxCPM2FSQ.*`、`VoxCPM2AudioVAE.*`、`VoxCPM2Ops.*`。
- 入口：`tools/voxcpm2/voxcpm2_tts.cpp`；资产脚本：`tools/voxcpm2/*.py`。
- 测试：`tests/models/VoxCPM2LayerTests.cpp`、`tests/models/VoxCPM2EngineTests.cpp`。
- 外部 oracle、固定噪声与结果：`_work\tts\voxcpm2-engine-20261225\`。
