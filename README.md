# Aila

<p align="center">
  <b>An inference engine leveraging Arc graphics.</b><br>
  <a href="README_zh.md">中文</a>
</p>

---

> [!NOTE]
> This project is under active development and does not yet fully support all listed models. Some models performance may not be optimal.

A high-performance LLM inference engine for **Intel Arc GPUs**, built with **SYCL + Level Zero + Aurex** (with oneDNN for auxiliary paths). Features hand-optimized ESIMD/SYCL kernels for bitsandbytes 4-bit (NF4) and BF16 models, native Level Zero Regular Command List Decode Graphs, and GPU-accelerated DeltaNet recurrence for Qwen3.5 hybrid architectures.

## ✨ Features

- **⚡ Bitsandbytes 4-bit (NF4) inference** — run quantized models directly on Intel Arc with Aurex ESIMD XMX GEMM/GEMV, fused NF4 dequant+matmul kernels, and fused gate+up+SiLU projection
- **🔢 Bfloat16 inference** — dense (unquantized) models via Aurex ESIMD XMX GEMM/GEMV (with oneDNN retained for auxiliary paths)
- **🏗️ Qwen3.5 Hybrid architecture** — full GPU acceleration for the dual attention (GQA + DeltaNet linear attention) architecture
- **🧠 Qwen3.8-Flash-Next (MoE Hybrid)** — 48-layer Gated DeltaNet + Query-Sparse Attention (QSA) + 512 routed NF4 experts with GPU/CPU heterogeneous execution (`AdaptiveCache` + `HostArena`), automatic INT8 KV selection past 64K (`--kv-type auto`) + QSA KV streaming (`>=64K` BF16 / `>=128K` INT8 when resident pool < logical blocks), and speculative Multi-Token Prediction (`--mtp`)
- **📐 Qwen3 Dense architecture** — standard Transformer with GQA, QK-norm, and SwiGLU FFN
- **🌐 OpenAI-compatible HTTP/SSE Server (`AilaServer.exe`)** — pure MSVC C++17 Drogon server with isolated `AilaWorker.exe` IPC, embedded offline WebUI workbench, multimodal co-hosting (ASR/TTS/YOLO26), continuous decode batching (`--decode-batch-size 1..4`), LCP prefix session reuse (`--reuse-sessions 1`), CORS / optional `--api-key` Bearer auth, streaming SSE, reasoning budget, and tool calling
- **🧩 DiffusionGemma block diffusion** — 256-token canvas denoising with recurrent self-conditioning, BNB NF4 MoE weights, and CLI multimodal vision input (`Gemma4VisionEncoder`, when checkpoint includes vision weights; HTTP server does not host DiffusionGemma)
- 👁️ Vision (Qwen3.5) — image understanding with CPU preprocessing and GPU vision transformer
- 🎯 **YOLO26 detection** — NMS-free n/s/m/l/x inference at 640×640 with FP16 oneDNN/SYCL execution, file/encoded/raw-pixel APIs, and UTF-8 class names
- 🎙️ Audio (Qwen3-ASR) — speech-to-text transcription with audio preprocessing and GPU-accelerated audio encoder. Supports both offline wav transcription and real-time streaming input ASR
- 🎯 **Forced Alignment** — word-level timestamp alignment from audio + text, with CJK character-level tokenization and LIS-based timestamp correction
- 🔊 Audio (Qwen3-TTS) — text-to-speech synthesis with Mimi Vocoder, high-quality libsoxr Kaiser resampling, and native zero-shot voice cloning. Supports In-Context Learning (ICL) voice cloning, x-vector cloning, CustomVoice presets, and VoiceDesign prompt styling
- 🎤 **CustomVoice / VoiceDesign** — named speaker presets (vivian, ryan, etc.) for instant voice selection and text-described voice styles via VoiceDesign for creative TTS control
- 🔉 **Streaming TTS** — real-time raw 24kHz mono f32 PCM audio output to stdout for low-latency streaming speech synthesis
- ⚡ **Native bf16 GEMV kernel** — hand-optimized SG=16 vec8+FMA bf16 GEMV for TTS decode, delivering 9x faster TTS (RTF 8.08 to 0.89 on 0.6B)
- 🔄 Streaming output — token-level streaming callback with abort support
- **💬 Interactive CLI** — multi-turn conversation with runtime commands (`/clear`, `/greedy`, `/sample`, etc.)
- **📊 Benchmark mode** — measure prefill and decode throughput separately
- **🔌 C API** — stable C FFI interface (Python, C#, Rust, Go, Java) — see [docs/C_API.md](docs/C_API.md)
- **💭 Chat formatting** — llama.cpp-style Jinja rendering, fixed Qwen3.5 template, structured reasoning/tool-call parsing, and JSONL chat stream events

## 📦 Supported Models

| Model | Architecture | Quantization | Vision | Audio (ASR / TTS) |
|-------|-------------|-------------|--------|-------------------|
| [Qwen3.5-0.8B](https://huggingface.co/Blackwood416/Qwen3.5-0.8B-BNB-NF4-with-vision) | Hybrid (GQA + DeltaNet) | BNB NF4, dense | ✅ | ❌ |
| [Qwen3.5-4B](https://huggingface.co/Blackwood416/Qwen3.5-4B-BNB-NF4-with-vision) | Hybrid (GQA + DeltaNet) | BNB NF4, dense | ✅ | ❌ |
| [Qwen3.8-Flash-Next](https://www.modelscope.cn/models/Blackwood416/Qwen3.8-Flash-Next-BNB-NF4-v2) | MoE Hybrid (GDN + QSA, 512E) | BNB NF4 | ❌ | ❌ |
| [Qwen3-0.6B](https://huggingface.co/Blackwood416/Qwen3-0.6B-BNB-NF4) | Dense (GQA) | BNB NF4, dense | ❌ | ❌ |
| [Qwen3-4B](https://huggingface.co/Blackwood416/Qwen3-4B-BNB-NF4) | Dense (GQA) | BNB NF4, dense | ❌ | ❌ |
| DiffusionGemma-26B-A4B-it | Block diffusion (Gemma 4 + MoE) | BNB NF4 | ✅ (CLI, with vision weights) | ❌ |
| [Qwen3-ASR-0.6B](https://huggingface.co/Blackwood416/Qwen3-ASR-0.6B-BNB-NF4) | Dense + Audio Encoder | BNB NF4, dense | ❌ | ✅ (ASR) |
| [Qwen3-ASR-1.7B](https://huggingface.co/Blackwood416/Qwen3-ASR-1.7B-BNB-NF4) | Dense + Audio Encoder | BNB NF4, dense | ❌ | ✅ (ASR) |
| [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Blackwood416/Qwen3-ForceAligner-0.6B-BNB-NF4) | Dense + Audio Encoder | BNB NF4, dense | ❌ | ✅ (Alignment) |
| [Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | Talker + Mimi Vocoder | BF16 | ❌ | ✅ TTS (Voice Cloning) |
| [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Talker + Mimi Vocoder | BF16 | ❌ | ✅ TTS (Voice Cloning) |
| [Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) | Talker + Mimi Vocoder | BF16 | ❌ | ✅ TTS (Pre-trained Voices) |
| [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | Talker + Mimi Vocoder | BF16 | ❌ | ✅ TTS (Pre-trained Voices) |
| [Qwen3-TTS-12Hz-1.7B-VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) | Talker + Mimi Vocoder | BF16 | ❌ | ✅ TTS (Instruct-based) |
| [YOLO26 n/s/m/l/x](https://docs.ultralytics.com/models/yolo26/) | Detection, one-to-one end-to-end head | FP16 | ✅ (detection) | ❌ |

Other Qwen3 / Qwen3.5 model sizes may work if they match the supported architecture pattern.

YOLO26 assets must first be converted to Aila's stable format and are not included
in release packages. See [YOLO26 preparation and validation](docs/YOLO26.md).

## 🔧 Requirements

### 🖥️ Hardware
- **Intel Arc A770** (16 GB) — primary development and test target
- Other Intel Arc discrete GPUs (A750, A580, A380, B580) with ≥8 GB VRAM should work
- Integrated GPUs (Xe-LP, Xe-LPG) may work for small models but are not tested

### 💿 Operating System
- **Windows 10 22H2** or later / **Windows 11**

### 💻 Software
- [Intel Arc Graphics Driver](https://www.intel.com/content/www/us/en/products/docs/discrete-gpus/arc/software/drivers.html)
- The `Aila-vX.Y.Z-win64.zip` release bundle includes all required runtime DLLs

## 📥 Installation

1. Install the latest **Intel Arc Graphics Driver**.
2. Download `Aila-vX.Y.Z-win64.zip` from the [Releases](https://github.com/Blackwood416/Aila/releases) page.
3. Extract to a directory of your choice.
4. Place your model files in a directory (e.g. `./models/qwen3.5-0.8B-bnb-nf4-offline/`).

The Windows release uses a split runtime layout:

```text
Aila-vX.Y.Z-win64/
|-- AilaServer.exe              # Pure MSVC HTTP/SSE server (no oneAPI DLL imports)
|-- AilaShared.dll              # Legacy C ABI proxy
|-- AilaInference.dll           # Async C ABI host proxy
|-- <MSVC CRT host DLLs>
`-- aila_runtime/
    |-- AilaWorker.exe          # Isolated SYCL/oneDNN inference worker
    |-- Aila.exe                # Standalone CLI executable
    |-- licenses/soxr/
    `-- <oneAPI, SYCL, oneDNN, Level Zero, and third-party runtime DLLs>
```

`AilaServer.exe`, `AilaShared.dll`, and `AilaInference.dll` have **no oneAPI inference imports**. Each initialized engine or server runs inference inside an isolated `AilaWorker.exe` process residing in `aila_runtime/`.
When running `AilaServer.exe` from the extracted release root, it automatically detects `aila_runtime\AilaWorker.exe` beside itself (no `--worker` flag needed).
For C API embedding, set `AILA_RUNTIME_DLL_DIR=aila_runtime` before loading the
proxy. Relative values resolve **relative to AilaShared.dll**; absolute paths are
also accepted and are normalized internally. If the variable is unset or empty,
the proxy looks beside itself, preserving the legacy flat layout. That fallback
is for old deployment compatibility, not DLL-search isolation: exposing a flat
directory exposes both the proxy and private runtime. Python, ComfyUI, and other
embedding hosts must use the split layout and explicitly set
`AILA_RUNTIME_DLL_DIR`. Non-Windows builds continue to use in-process inference.

Python example:

```python
import ctypes
import os

os.environ["AILA_RUNTIME_DLL_DIR"] = "aila_runtime"
lib = ctypes.CDLL(r".\AilaShared.dll")
lib.aila_engine_create.restype = ctypes.c_void_p
engine = lib.aila_engine_create()
```

Only add the proxy directory to the host's DLL search path. Never call
`os.add_dll_directory("aila_runtime")` or add `aila_runtime` to the host `PATH`;
that would expose Aila's private oneAPI DLLs to Python and defeat isolation. The
existing generation, ASR, alignment, and Aila-owned memory-release entry points
remain source-compatible. The TTS streaming API has changed in 0.1.7: it now
returns an `AilaTTSStream*`, and wait/destroy operate on that stream handle; see
[docs/C_API.md](docs/C_API.md) for the migration.

The worker uses the runtime directory as its working directory and receives an
isolated child `PATH` (and SYCL/Level Zero runtime defaults such as
`UR_L0_BATCH_SIZE=64` and copy-engine acceleration are configured automatically
in code before first GPU initialization). Missing `AilaWorker.exe`,
server/proxy/worker build ID mismatch, startup timeout, and worker exit are
returned by the server or C API error functions. Failed operations are not
automatically retried. Keep `AilaServer.exe`, `AilaShared.dll`,
`AilaInference.dll`, and `AilaWorker.exe` from the same release; cross-version
worker compatibility is not guaranteed. CLI examples below run from the release bundle root using `.\aila_runtime\Aila.exe` (or replace with `.\build-refactor\Aila.exe` in a local source build) so relative `./models/...` paths work consistently.

ASR and TTS stream handles retain shared ownership of their engine. Destroy ASR
streams, and wait for or cancel then destroy TTS streams, before destroying
`AilaEngine`; otherwise, worker shutdown can be delayed until the final stream
handle is destroyed.

## 📊 Benchmark

Benchmark on Intel Arc A770 16 GB, Qwen3.5-4B, pp=2048 tg=1024:

| Engine | Backend | Model | Prefill | Decode |
|--------|---------|-------|---------|--------|
| **Aila 0.1.3** | SYCL + oneDNN | Qwen3.5-4B BNB NF4 | **1649 tok/s** | 58 tok/s |
| llama.cpp b8996 | SYCL | Qwen3.5-4B Q4_K_XL | 1290 tok/s | 28 tok/s |
| llama.cpp b8996 | Vulkan | Qwen3.5-4B Q4_K_XL | 700 tok/s | **60 tok/s** |

Aila delivers the highest prefill throughput and competitive decode performance against Vulkan while using a more accurate NF4 4-bit quantization that retains vision capabilities.

TTS benchmark on Intel Arc A770 16 GB, Qwen3-TTS-12Hz-0.6B-Base:

| Engine | Model | RTF | Notes |
|--------|-------|-----|-------|
| **Aila** | Qwen3-TTS-12Hz-0.6B-Base | **0.89** | Native bf16 GEMV kernel |
| Aila (pre-optimization) | Qwen3-TTS-12Hz-0.6B-Base | 8.08 | oneDNN matmul only |

Real-time factor (RTF) < 1 means the engine synthesizes speech faster than real-time. The native bf16 GEMV kernel delivers a 9x TTS speedup.

## 🚀 Usage

### ⌨️ CLI Quick Start

```powershell
# Interactive conversation
.\aila_runtime\Aila.exe -m ./models/Qwen3.5-4B-BNB-NF4-with-vision

# Offline audio transcription (ASR)
.\aila_runtime\Aila.exe -m ./models/Qwen3-ASR-1.7B --transcribe input.wav

# YOLO26 detection (stable one-line JSON; optional annotated PNG)
.\aila_runtime\Aila.exe -m ./models/yolo26/aila/n --detect image.jpg --conf 0.25 --max-det 300 --save-detect result.png

# Forced alignment (word-level timestamps)
.\aila_runtime\Aila.exe -m ./models/Qwen3-ForcedAligner-0.6B-BNB-NF4 --align-text "你好世界" --align-audio input.wav --align-lang Chinese

# Text-to-speech synthesis (TTS)
.\aila_runtime\Aila.exe -m ./models/Qwen3-TTS-12Hz-0.6B-Base --synthesize "Hello world!" --output-wav output.wav

# TTS with voice cloning (zero-shot)
.\aila_runtime\Aila.exe -m ./models/Qwen3-TTS-12Hz-0.6B-Base --synthesize "今天天气真好。" --ref ./reference_speaker.wav --output-wav cloned.wav

# Single prompt from JSON file
.\aila_runtime\Aila.exe -m ./models/Qwen3.5-4B-BNB-NF4-with-vision --messages-json prompt.json

# Single prompt from stdin
'{"messages":[{"role":"user","content":"hello"}]}' | .\aila_runtime\Aila.exe -m ./models/qwen3.5-0.8B-bnb-nf4-offline --messages-json -

# Benchmark (greedy)
.\aila_runtime\Aila.exe -m ./models/Qwen3.5-4B-BNB-NF4-with-vision --bench --bench-pp 512 --bench-tg 128

# Benchmark (sampling)
.\aila_runtime\Aila.exe -m ./models/Qwen3.5-4B-BNB-NF4-with-vision --bench --sample

# Qwen3.8-Flash-Next with auto INT8 KV / streaming past 64K + speculative MTP
.\aila_runtime\Aila.exe -m ./models/Qwen3.8-Flash-Next-BNB-NF4 -s 262144 --kv-type auto --mtp
```

### 🌐 HTTP / SSE Server (`AilaServer.exe`)

`AilaServer.exe` exposes an OpenAI-compatible local HTTP/1.1 API (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with SSE streaming, `tools`, and reasoning budget, plus multimodal `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, and `POST /v1/vision/detections` via `--asr-model`, `--tts-model`, `--yolo-model`) along with a zero-build built-in offline WebUI at `http://127.0.0.1:8080/` (bind elsewhere with `--host 0.0.0.0`, configure CORS with `--cors-origin`, protect `/v1/*` and `/api/*` with optional Bearer `--api-key` / `AILA_SERVER_API_KEY`, pass `--open` to auto-launch your browser once the HTTP listener binds with a live model-loading progress screen, or disable the WebUI, `/api/config`, `/api/logs`, and `/api/restart` with `--no-webui`). It includes structured logging (`--log-level`, `--log-file`, worker log forwarding, and an in-UI **Logs** viewer), single-chat & multi-pane concurrent comparison with session search/fork/export/import, a **Media Lab** + inline chat mic/TTS read-aloud support for ASR/TTS/YOLO, actionable friendly error mapping, longest-common-prefix (LCP) + `Truncate` incremental session reuse (`--reuse-sessions 1`), persistent JSON configuration via `--config PATH` (default: `aila-server.json` beside `AilaServer.exe`), and an in-UI **Server Config** modal (`GET`/`POST /api/config` + one-click `POST /api/restart`) covering both **Immediate** settings (`log_level`, sampling/limits) and **Restart Required** settings including full `restart_required.env` / `--env KEY=VALUE` environment variable configuration. In the release layout it automatically finds `aila_runtime\AilaWorker.exe` beside itself:

```powershell
# Qwen3 NF4 (default backend: qwen3_nf4)
.\AilaServer.exe --model .\models\qwen3-0.6B-bnb-nf4-offline --port 8080

# Qwen3.5 Hybrid NF4 with continuous decode batching
.\AilaServer.exe --backend qwen35_nf4 --model .\models\qwen3.5-4B-bnb-nf4-offline --sessions 4 --decode-batch-size 4 --port 8080

# Qwen3.8-Flash-Next (262K context, auto INT8 KV + KV streaming, speculative MTP)
.\AilaServer.exe --backend qwen4exp_nf4 --model .\models\Qwen3.8-Flash-Next-BNB-NF4 --context 262144 --kv-type auto --sessions 1 --mtp --port 8080
```

When running from source builds where `AilaServer.exe` and `AilaWorker.exe` are in separate directories, pass `--worker .\build-refactor\AilaWorker.exe` (or use `tools\server\start-qwen38.ps1`). See [docs/inference-server.md](docs/inference-server.md) for full HTTP API details.

### ⚙️ CLI Arguments

| Flag | Description | Default |
|------|-------------|---------|
| `-m, --model <path>` | Model directory | `AILA_MODEL_DIR` env |
| `-s, --max-seq <N>` | Max sequence length | 4096 |
| `-t, --temperature <F>` | Sampling temperature | 0.7 |
| `-k, --top-k <N>` | Top-K sampling | 15 |
| `-p, --top-p <F>` | Top-P (nucleus) sampling | 0.95 |
| `--seed <N>` | Sampling RNG seed | (none) |
| `--greedy` / `--sample` | Decoding mode | sample |
| `--stream` / `--no-stream` | Force streaming on/off | auto |
| `--max-tokens <N>` | Max new tokens | 1024 |
| `--thinking-budget <N>` | Thinking budget: -1 off, 0 no-think, >0 cap | -1 |
| `--decode-chunk <N>` | Decode chunk size | 12 |
| `--stream-chunk <N>` | Stream chunk size | 4 |
| `--rep-penalty <F>` | Repetition penalty | 1.0 |
| `--pres-penalty <F>` | Presence penalty | 0.0 |
| `--freq-penalty <F>` | Frequency penalty | 0.0 |
| `--detect <image>` | Run one YOLO26 JPEG/PNG detection | off |
| `--conf <F>` | Detection confidence in `[0,1]` | 0.25 |
| `--max-det <N>` | Maximum detections in `[1,300]` | 300 |
| `--save-detect <png>` | Save original-size annotated PNG | off |
| `--bench` | Benchmark mode | off |
| `--bench-pp <N>` | Benchmark prompt length | 512 |
| `--bench-tg <N>` | Benchmark generation length | 128 |
| `--bench-iters <N>` | Benchmark iterations | 5 |
| `--bench-warmup <N>` | Benchmark warmup iterations | 1 |
| `--bench-sample` / `--bench-greedy` | Benchmark decode mode | greedy |
| `--log-level <level>` | Minimum log level (verbose/debug/info/warning/error) | info |
| `--messages-json <path>` | JSON prompt file (`-` = stdin) | (none) |
| `--chat-output-json` | With `--messages-json`, print structured assistant JSON instead of raw text | off |
| `--chat-stream-jsonl` | With `--messages-json`, print structured stream events as JSONL | off |
| `--lora <path>` | LoRA adapter directory | `AILA_LORA_DIR` env |
| `--transcribe <path>` | Transcription mode for audio WAV files | (none) |
| `--synthesize <text>` | TTS text-to-speech synthesis | (none) |
| `--output-wav <path>` | TTS output WAV file path | `output.wav` |
| `--ref <path>` | Reference audio for TTS voice cloning | (none) |
| `--ref-text <text>` | Reference transcript for ICL voice cloning | (none) |
| `--clone-mode <mode>` | Voice clone mode: `auto` (default), `icl`, `xvector` | `auto` |
| `--speaker <name>` | TTS named voice (e.g., vivian, ryan) | (none) |
| `--instruct <text>` | VoiceDesign style description for TTS (e.g., "deep warm voice") | (none) |
| `--language <lang>` | TTS language: chinese, english, japanese, korean, auto | auto |
| `--ref-cache-dir <dir>` | Speaker embedding cache directory | `AILA_REF_CACHE_DIR` env |
| `--stream-tts` | Stream raw 24kHz mono f32 PCM to stdout | off |
| `--stream-batch <N>` | Frames per streaming TTS chunk | 4 |
| `--align-text <text>` | Forced alignment: transcript text to align | (none) |
| `--align-audio <path>` | Forced alignment: audio file path | (none) |
| `--align-lang <lang>` | Forced alignment: language (default: Chinese) | Chinese |
| `--forced-lang <lang>` | Force ASR language (e.g. Chinese, English) | (none) |
| `--asr-system <prompt>` | ASR system prompt text bias | (none) |
| `--asr-segment <sec>` | ASR segment split duration in seconds | 0.0 (disabled) |
| `--asr-past` / `--no-asr-past` | Toggle past-text conditioning for ASR segments | no-asr-past |
| `--q35-prefill-step <N>` | Qwen3.5 recurrent-state checkpoint interval | 64 |
| `--prefill-chunk <N>` | Prefill chunk size (`8192` for Qwen4Exp, `512` for Qwen3.5) | model default |
| `--kv-type <type>` | KV cache precision (`auto`, `bf16`, `int8`; `auto` uses `int8` + streaming above 64K for Qwen4Exp) | `auto` |
| `--kv-quant` | Enable FP8 E4M3 KV-cache quantization (Qwen3 / Qwen3.5) | off |
| `--mtp` / `--no-mtp` | Enable or disable speculative MTP draft decoding (Qwen4Exp) | off |
| `--mtp-max-context <N>` | Maximum context tracked by MTP before falling back to T1 decode | 32768 |
| `-h, --help` | Show help | — |
| `-v, --version` | Show version | — |

### 🎮 Interactive Commands

| Command | Description |
|---------|-------------|
| `/help` | Show available commands |
| `/quit`, `/exit` | Exit |
| `/transcribe <path>` | Transcribe audio file (ASR) |
| `/align text="..." audio=<path> [language="..."]` | Forced alignment (word-level timestamps) |
| `/tts <text> [--ref <path>]` | Synthesize speech (TTS) with optional voice cloning |
| `/synthesize <text> [--ref <path>]` | Alias for `/tts` |
| `/voice <name>` | Set TTS voice (vivian, ryan, etc.) |
| `/clear` | Clear conversation history |
| `/context` | Show context usage |
| `/greedy` | Switch to greedy decoding |
| `/sample` | Switch to sampling |
| `/seed <N>` | Set sampling seed |
| `/stream_on` / `/stream_off` | Toggle streaming |
| `/decode_chunk <N>` | Set decode chunk size |
| `/stream_chunk <N>` | Set stream chunk size |
| `/thinking_budget <N|off>` | Set thinking budget |
| `/log_level <level>` | Set log level (verbose/debug/info/warning/error) |
| `/config` | Show current configuration |

### 💭 Chat Formatting and Tool Calls

`--messages-json` accepts OpenAI-style chat requests with `messages`, `tools`,
`tool_choice`, `chat_template_kwargs`, and generation parameters. Qwen3.5 Hybrid
models use Aila's built-in fixed Qwen3.5 Jinja template unless a request or
environment override is provided.

By default `--messages-json` prints raw assistant text. Add `--chat-output-json`
to print structured assistant JSON with `content`, `reasoning_content`,
`tool_calls`, `raw_text`, `finish_reason`, `warnings`, and `metadata`.
Use `--chat-stream-jsonl` instead to print structured stream events as
newline-delimited JSON.

Aila formats and parses tool calls but does not execute tools. Callers should
execute returned `tool_calls` externally and send tool results back as `tool`
messages. `tool_policy` can be `"warn"` or `"strict"`; strict policy marks
violations with `finish_reason: "tool_policy"`. Reasoning can be bounded with
`reasoning_budget` / `--thinking-budget`. C API callers can use
`aila_generate_chat_json_ex` and `aila_generate_chat_json_stream_ex` with
`AilaGenConfigV2` for ABI-safe chat options.
Streaming callers can use the final JSONL/C API event with
`finish_reason: "tool_calls"` as the handoff point for executing tools and
starting the next request.

### 🎤 TTS Voice Cloning

Aila supports **zero-shot voice cloning** for Qwen3-TTS models in two modes:
- **In-Context Learning (ICL) mode** (`--ref` + `--ref-text`): Combines reference audio with its transcript for high-fidelity speech and prosody cloning. Audio is resampled via high-quality `libsoxr` Kaiser sinc resampler and encoded into discrete acoustic codes via Mimi Audio Encoder.
- **x-vector mode** (`--ref` only): Extracts global speaker embeddings via a native C++ ECAPA-TDNN encoder (no Python dependency).

**Reference audio requirements:**

| Requirement | Value |
|-------------|-------|
| **Format** | WAV, MP3, or FLAC |
| **Sample rate** | Any (auto-resampled to 24kHz using libsoxr Kaiser resampler) |
| **Channels** | Mono recommended (multi-channel is averaged to mono) |
| **Duration** | ≥ 3 seconds of clear speech recommended |
| **Content** | Clean speech from the target speaker with minimal background noise |
| **Encoding** | 16-bit PCM or 32-bit float |

```powershell
# 1. Native ICL Voice Cloning (recommended for highest quality)
.\aila_runtime\Aila.exe -m ./models/Qwen3-TTS-12Hz-0.6B-Base `
    --synthesize "你好，世界。" `
    --ref ./reference_speaker.wav `
    --ref-text "这是一个参考音频的文本。" `
    --output-wav cloned_icl.wav

# 2. x-vector Voice Cloning (audio-only)
.\aila_runtime\Aila.exe -m ./models/Qwen3-TTS-12Hz-0.6B-Base `
    --synthesize "今天天气真好。" `
    --ref ./reference_speaker.wav `
    --output-wav cloned_xvector.wav

# 3. Streaming ICL Voice Cloning (streams 24 kHz mono f32le PCM to stdout; --output-wav also saves WAV)
.\aila_runtime\Aila.exe -m ./models/Qwen3-TTS-12Hz-0.6B-Base `
    --synthesize "你好，世界。" `
    --ref ./reference_speaker.wav `
    --ref-text "这是一个参考音频的文本。" `
    --stream-tts --output-wav cloned_stream.wav > $null

# 4. CustomVoice — use a named speaker preset
.\aila_runtime\Aila.exe -m ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice `
    --speaker vivian `
    --synthesize "Hello world!" `
    --output-wav vivian_output.wav

# 5. VoiceDesign — describe the voice style in natural language
.\aila_runtime\Aila.exe -m ./models/Qwen3-TTS-12Hz-1.7B-VoiceDesign `
    --instruct "A deep, warm voice with a slow pace" `
    --synthesize "Hello world!" `
    --output-wav styled_output.wav

# 6. CustomVoice + language + instruct override
.\aila_runtime\Aila.exe -m ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice `
    --speaker ryan `
    --language english `
    --instruct "whispering softly" `
    --synthesize "Hello" `
    --output-wav ryan_english.wav

# 7. Streaming TTS — save WAV while streaming (or pipe stdout 24 kHz mono f32le PCM to an external player such as ffplay -f f32le -ar 24000 -ac 1 -)
.\aila_runtime\Aila.exe -m ./models/Qwen3-TTS-12Hz-0.6B-Base `
    --stream-tts --synthesize "Hello!" --output-wav stream_out.wav > $null
```

The `--rep-penalty` flag controls repetition penalty for TTS: values `<= 1.0` are automatically raised to `1.1` on the CLI TTS path; pass higher values (e.g. `--rep-penalty 1.3`) to further suppress repetitive artifacts.

Speaker embeddings are **automatically cached**: in-memory for the session lifetime, and persisted to disk as `<audio_path>.dim<dim>.ref.bin` (or `<dir>/<basename>.dim<dim>.ref.bin` when `--ref-cache-dir` / `AILA_REF_CACHE_DIR` is set; note that shared-directory lookup uses the audio basename, while ICL caches additionally incorporate a path hash).

### 📄 Messages JSON Format

Supports standard OpenAI compatible JSON objects with `"messages"` as the top-level key, which also allows passing sampling/generation parameters directly (e.g. `temperature`, `max_tokens`/`max_new_tokens`, `seed`/`do_sample`):

```json
{
  "messages": [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user",   "content": [{"type": "text", "text": "Introduce yourself"}]}
  ],
  "temperature": 0.7,
  "max_tokens": 128
}
```

It also backward-compatibly supports a raw JSON array as the top-level key: `[{"role": "user", "content": "..."}]`.

Supports `text`, `image`, `audio`, and `video` content types. Image parts accept `image`, `image_url` (with base64 Data URI or file path), or `{"image_url":{"url":"..."}}`. Audio parts accept `audio`, `audio_url` (with base64 Data URI or file path), or `{"input_audio": {"data": "base64", "format": "wav"}}`.

### 🔌 C API

See **[docs/C_API.md](docs/C_API.md)** for the full C API reference (Python ctypes, C# P/Invoke, Rust FFI, etc.).

### 🌐 Environment Variables

See **[docs/Environment_Variables.md](docs/Environment_Variables.md)** for the complete list of configuration variables.

## 📦 Model Export

Use `export_bnb_nf4.py` to quantize a Hugging Face model to BNB NF4 format:

```powershell
# Text-only model
python export_bnb_nf4.py `
    --source Qwen/Qwen3.5-0.8B `
    --output ./models/Qwen3.5-0.8B-BNB-NF4

# Model with vision
python export_bnb_nf4.py `
    --source Qwen/Qwen3.5-4B `
    --output ./models/Qwen3.5-4B-BNB-NF4-with-vision `
    --vision

# ASR model
python export_bnb_nf4.py `
    --source Qwen/Qwen3-ASR-1.7B `
    --output ./models/Qwen3-ASR-1.7B-BNB-NF4

# ForceAligner model (auto-detected, classify_head kept dense)
python export_bnb_nf4.py `
    --source Qwen/Qwen3-ForcedAligner-0.6B `
    --output ./models/Qwen3-ForcedAligner-0.6B-BNB-NF4

# From local directory, overwriting existing export
python export_bnb_nf4.py `
    --source ./Qwen3-0.6B `
    --output ./models/Qwen3-0.6B-BNB-NF4 `
    --overwrite
```

Requirements: `torch`, `transformers`, `bitsandbytes` with Intel XPU backend.

## 🛠️ Build from Source

```powershell
# Requires: Intel oneAPI Base Toolkit 2026.2 (pinned stack in perf/oneapi-stacks.json), Level Zero SDK 1.33+, MSVC (VS 2022+), CMake 3.24+, Ninja, sibling Aurex repo (../Aurex or -AurexDir <path>)
# Fast GPU development build (DG2 AOT + -fno-sycl-rdc + per_source)
pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT

# Release / Benchmark build (DG2 AOT + -fno-sycl-rdc + per_kernel)
pwsh -NoProfile -File build.ps1 -BuildDir build-refactor -Profile Release

# JIT development build (no AOT; fastest compile for CPU/logic changes)
pwsh -NoProfile -File build.ps1 -BuildDir build-dev -Profile Dev

# Build the pure MSVC HTTP/SSE server (first run also builds pinned Drogon/Trantor/JsonCpp deps)
pwsh -NoProfile -File tools/server/build.ps1

# Subsequent server rebuilds (skip dependency build)
pwsh -NoProfile -File tools/server/build.ps1 -SkipDependencies

# Clean build
pwsh -NoProfile -File build.ps1 -BuildDir build-refactor -Profile Release -Clean
```

Outputs:
| File | Description |
|------|-------------|
| `build-refactor/Aila.exe` | CLI executable |
| `build-refactor/AilaShared.dll` | Legacy C ABI proxy library |
| `build-refactor/AilaInference.dll` | Async C ABI host proxy library |
| `build-refactor/AilaWorker.exe` | Windows isolated inference worker |
| `build-refactor/AilaEngine.lib` | Core static library (linked via CMake `INTERFACE` target `AilaLib`) |
| `build-refactor/build_info.json` | Local build and oneAPI toolchain provenance |
| `build-refactor-server/AilaServer.exe` | Pure MSVC C++17 HTTP/SSE OpenAI-compatible server |

To assemble a complete Windows release bundle (including `AilaServer.exe`, `AilaShared.dll`, `AilaInference.dll`, `aila_runtime/`, standalone binaries, and `SHA256SUMS.txt`):

```powershell
pwsh -NoProfile -File tools/package-release.ps1
```

Or run `cmake --build build-refactor --target release` to stage only the core CMake integration layout under `build-refactor/Release/bin` (`build_info.json` is never packaged).

## 📁 Project Structure

```
Aila/
├── include/
│   ├── aila_api.h               # Public legacy C API header
│   ├── aila_inference.h         # Public async C API header
│   └── engine/Engine.hpp        # InferenceEngine class
├── src/
│   ├── main.cpp                 # CLI entry point
│   ├── api/aila_api.cpp         # C API implementation
│   ├── cli/                     # CLI argument parsing & interactive loop
│   ├── core/                    # SYCL context & tensor management
│   ├── engine/                  # Engine lifecycle & generation loop
│   ├── inference/               # Shared LoadedModel, Session, Scheduler
│   ├── ipc/                     # IPC v2 binary framing & Win32 pipes
│   ├── memory/                  # KV cache & SessionMemory budgets
│   ├── models/                  # Model backends (Qwen3, Qwen3.5, Qwen4Exp, DiffusionGemma)
│   ├── ops/                     # SYCL & CPU AVX2 kernels
│   ├── profile/                 # Logging, profiling & device info
│   ├── runtime/                 # Host InferenceClient & worker process launcher
│   ├── server/                  # Pure MSVC Drogon HTTP/SSE server
│   ├── audio/                   # Audio preprocessing (ASR) + speaker encoder (TTS voice cloning)
│   ├── utils/                   # Tokenizer, SafeTensors, DXGI memory, env defaults
│   ├── vision/                  # Vision encoder (Qwen3.5) & YOLO26
│   └── worker/                  # AilaWorker.exe IPC host
├── docs/
│   ├── C_API.md                 # C API documentation
│   ├── inference-server.md      # HTTP/SSE server documentation
│   ├── Qwen38FlashNext_A770_Handoff.md
│   └── Environment_Variables.md # Environment variable reference
├── tools/
│   ├── verify-q4e.ps1           # 3-tier verification script
│   ├── package-release.ps1      # Windows split-layout release bundler
│   └── server/                  # Server dependency & build scripts
├── build.ps1                    # Build script
└── CMakeLists.txt
```

---

## 🙏 Credits

- **[oneDNN](https://github.com/oneapi-src/oneDNN)** — Intel's deep neural network library providing the matmul primitives used for bf16 inference
- **[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)** — NF4 quantization format and dequantization reference
- **[simdjson](https://github.com/simdjson/simdjson)** — Fast JSON parser used for model config and tokenizer metadata
- **[libsoxr](https://sourceforge.net/projects/soxr/)** — High-performance 1D sample-rate conversion library for audio preprocessing and 24kHz reference resampling (LGPL v2.1)
- **[dr_libs](https://github.com/mackron/dr_libs)** — Single-header audio decoding libraries (`dr_wav`, `dr_mp3`, `dr_flac`) used for ASR audio preprocessing
- **[llama.cpp jinja module](https://github.com/ggml-org/llama.cpp/tree/master/common/jinja)** — jinja chat template parser module, used for parsing and building chat template

## 📄 License

See [LICENSE](LICENSE) for details. Third-party components retain their respective licenses:
- `third_party/soxr` is licensed under the [GNU LGPL v2.1](third_party/soxr/COPYING.LGPL).
