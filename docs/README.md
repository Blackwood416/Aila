# Aila Documentation Index

Architecture guides, API references, operational runbooks, and model notes for **Aila**. All technical documentation under `docs/` is maintained in English; [README_zh.md](../README_zh.md) provides a Chinese project overview.

## Directory Layout

```text
docs/
├── README.md                  # Documentation index & platform matrix (this page)
├── getting-started/           # Supported models, Linux setup, troubleshooting
├── models/                    # Quantization & per-backend architecture guides
├── serving/                   # HTTP/SSE server, Multi-GPU, C API, IPC v2, chat formatting
└── internals/                 # Environment variables, perf tuning, scheduling, tracing
```

## Getting Started & Platforms (`docs/getting-started/`)

| Document | Summary |
| :--- | :--- |
| [README.md](../README.md) / [README_zh.md](../README_zh.md) | Project overview, quick start, WebUI/TUI showcase, single- & multi-GPU benchmarks |
| [Supported_Models.md](getting-started/Supported_Models.md) | Complete verified model catalog (Apple MLX affine/MXFP4, BNB NF4, BF16, DFlash 2, Vision, Audio, Detection) |
| [model-catalog.json](getting-started/model-catalog.json) | Machine-readable JSON catalog (`schemaVersion: 1`) of verified model checkpoints, drafters, and official release URLs |
| [Linux-A770.md](getting-started/Linux-A770.md) | Building and running `Aila` CLI, DFlash 2, and `AilaServer` (`systemd`) on Linux x64 |
| [TROUBLESHOOTING.md](getting-started/TROUBLESHOOTING.md) | Common Windows & Linux build, driver, runtime isolation, and memory fixes |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Cross-repo (`Aila` + `Aurex`) build/test gates and pull request workflow |

## Model Backends & Quantization (`docs/models/`)

| Document | Summary |
| :--- | :--- |
| [MLX_Quantization.md](models/MLX_Quantization.md) | Zero-conversion native Apple MLX (`affine` 2/3/4/5/6/8-bit & `mxfp4` 4-bit) quantization guide |
| [Qwen4Exp_A770.md](models/Qwen4Exp_A770.md) | Qwen4-35B-A3B (BNB NF4 & MLX 4-bit) / Qwen3.8-Flash-Next MoE Hybrid architecture, residency, DFlash 2, and tuning |
| [MuseGlimmer_A770.md](models/MuseGlimmer_A770.md) | Muse-Glimmer-1.5-30B MLX4 heterogeneous GPU/CPU MLP split, segmented L0 graph, and INT4 DFlash 2 |
| [MistralLarge5_A770.md](models/MistralLarge5_A770.md) | NemoChonk-Nano-95B-A7B-Preview MXFP4 hybrid GDP/DSA MoE architecture, W1 GPU cache, and Tekken v15 |
| [DiffusionGemma_A770.md](models/DiffusionGemma_A770.md) | DiffusionGemma-26B-A4B NF4 build, run, env vars, and A770 performance |
| [VoxCPM2_A770.md](models/VoxCPM2_A770.md) | Native VoxCPM2 TTS engine, VAE weight conversion, server/WebUI integration, streaming, and A770 benchmarks |
| [YOLO26.md](models/YOLO26.md) | YOLO26 weight conversion, detection CLI/API, and COCO validation |

## Serving, Multi-GPU & Public APIs (`docs/serving/`)

| Document | Summary |
| :--- | :--- |
| [inference-server.md](serving/inference-server.md) | `AilaServer` HTTP/SSE endpoints, auth/CORS, WebUI, TUI, and socket tests |
| [multi-gpu.md](serving/multi-gpu.md) | Multi-GPU serving (`PP` / `DP` / `PD`), topology guards, SHM PLE, and dual-A770 benchmarks |
| [C_API.md](serving/C_API.md) | Stable C ABI (`AilaShared.dll`, `aila_api.h`), Windows runtime isolation, and bindings |
| [async-c-api.md](serving/async-c-api.md) | Asynchronous token-streaming C ABI (`AilaInference.dll`) & legacy text adapter |
| [ipc-v2.md](serving/ipc-v2.md) | IPC v2 wire protocol, capabilities, flow control, and host/worker boundaries |
| [Chat_Formatting.md](serving/Chat_Formatting.md) | Native Jinja2 chat templates (Qwen, Tekken v15, Muse-Glimmer), tool calling, and structured outputs |

## Engine Internals, Config & Diagnostics (`docs/internals/`)

| Document | Summary |
| :--- | :--- |
| [Environment_Variables.md](internals/Environment_Variables.md) | Authoritative registry of `AILA_*` runtime and tuning environment variables |
| [perf/README.md](../perf/README.md) | Active benchmark harnesses (`verify.py` prefill/decode ladders, `multigpu_stress_bench`, `shared-session-bench`) and shared toolchain/perf helpers |
| [perf-tuning.md](internals/perf-tuning.md) | Benchmarking quick start, profiling trade-offs, and key tuning knobs |
| [sessions-and-scheduling.md](internals/sessions-and-scheduling.md) | Shared sessions, Hybrid state, fair scheduler, continuous batching, and thinking budget |
| [resources-and-tracing.md](internals/resources-and-tracing.md) | Explicit USM/host allocation quotas, runtime memory snapshots, and JSONL tracing |
| [MULTIGPU_PROBE_README.md](../tools/diagnostics/MULTIGPU_PROBE_README.md) | Standalone Level Zero multi-GPU topology & P2P diagnostic probe |

---

## Windows vs Linux Capability Matrix

| Capability | Windows 10/11 x64 | Linux x64 (Source Build) | Notes |
| :--- | :---: | :---: | :--- |
| `Aila` CLI + `AilaWorker` (DG2 AOT) | Supported (Prebuilt Release) | Supported | Requires oneAPI 2026.2+ & Level Zero runtime |
| `AilaServer` (HTTP/SSE + WebUI + TUI) | Supported | Supported | MSVC on Windows, GCC/Clang on Linux |
| Native MLX Checkpoints (`affine` 2–8 bit & `mxfp4`) | Supported | Source-supported | Zero-conversion loading for Qwen3 / Qwen3.5 / Qwen4Exp / Muse-Glimmer / NemoChonk / Dory 2.0 4B |
| Qwen3 / Qwen3.5 Hybrid / Qwen4Exp + MTP + DFlash 2 | Supported | Supported | Host Arena uses Win32 Large Pages or Linux `hugetlb`/THP |
| Muse-Glimmer-1.5 (`muse_glimmer_mlx4`) & NemoChonk-Nano-95B (`mistral_large5_mxfp4`) | Supported | Source-supported | Text-only currently; heterogeneous GPU/CPU offload |
| Dory 2.0 4B (`dory2_bf16`, `dory2_mlx`) | Supported | Source-supported | Looped hybrid (GDP + NoPE GQA + ReLU² MLP); single-GPU only; native L0 decode graph for `dory2_mlx`; host-side prefix-cache snapshots |
| Multi-GPU `PP` / `DP` / `PD` (`AilaServer`) | Supported (dual A770) | Source-supported | Windows deduplicates `--ple-host-ram` via SHM; Linux allocates per worker |
| Continuous Decode Batching (`qwen3*`, `qwen35*`, `qwen4exp_nf4`, `muse_glimmer_mlx4`, `muse_glimmer_nf4`) | Supported | Supported | Cross-session continuous decode batching (`--decode-batch-size 1..4`) |
| Host DLL Isolation (`AILA_RUNTIME_DLL_DIR`) | Supported | N/A (`RPATH`/loader) | Avoids DLL conflicts with Python / ComfyUI |
