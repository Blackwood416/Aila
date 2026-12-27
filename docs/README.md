# Aila Documentation Index

Architecture guides, API references, operational runbooks, and model notes for **Aila**. All technical documentation under `docs/` is maintained in English; `README_zh.md` provides a Chinese project overview.

## Getting Started & Platforms

| Document | Summary |
| :--- | :--- |
| [README.md](../README.md) / [README_zh.md](../README_zh.md) | Project overview, quick start, WebUI/TUI showcase, single- & multi-GPU benchmarks |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Cross-repo (`Aila` + `Aurex`) build/test gates and pull request workflow |
| [Linux-A770.md](Linux-A770.md) | Building and running `Aila` CLI, DFlash 2, and `AilaServer` (`systemd`) on Linux x64 |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Common Windows & Linux build, driver, runtime isolation, and memory fixes |
| [Environment_Variables.md](Environment_Variables.md) | Authoritative registry of `AILA_*` runtime and tuning environment variables |

## Serving, Multi-GPU & Public APIs

| Document | Summary |
| :--- | :--- |
| [inference-server.md](inference-server.md) | `AilaServer` HTTP/SSE endpoints, auth/CORS, WebUI, TUI, and socket tests |
| [multi-gpu.md](multi-gpu.md) | Multi-GPU serving (`PP` / `DP` / `PD`), topology guards, SHM PLE, and dual-A770 benchmarks |
| [C_API.md](C_API.md) | Stable C ABI (`AilaShared.dll`, `aila_api.h`), Windows runtime isolation, and bindings |
| [async-c-api.md](async-c-api.md) | Asynchronous token-streaming C ABI (`AilaInference.dll`) & legacy text adapter |
| [ipc-v2.md](ipc-v2.md) | IPC v2 wire protocol, capabilities, flow control, and host/worker boundaries |
| [Chat_Formatting.md](Chat_Formatting.md) | Native Jinja2 chat templates, tool calling, and structured outputs |

## Engine Internals & Performance

| Document | Summary |
| :--- | :--- |
| [sessions-and-scheduling.md](sessions-and-scheduling.md) | Shared sessions, Qwen3.5 Hybrid state, fair scheduler, continuous batching, and thinking budget |
| [resources-and-tracing.md](resources-and-tracing.md) | Explicit USM/host allocation quotas, runtime memory snapshots, and JSONL tracing |
| [perf-tuning.md](perf-tuning.md) | Benchmarking quick start, profiling trade-offs, and key tuning knobs |
| [perf/README.md](../perf/README.md) | Active benchmark harnesses (`prefill-bench`, `decode-bench`, `shared-session-bench`) and archived `perf/legacy/` scripts |

## Model Notes & Diagnostics

| Document | Summary |
| :--- | :--- |
| [Qwen4Exp_A770.md](Qwen4Exp_A770.md) | Qwen4-35B-A3B / Qwen3.8-Flash-Next MoE Hybrid architecture, residency, and tuning |
| [DiffusionGemma_A770.md](DiffusionGemma_A770.md) | DiffusionGemma-26B-A4B NF4 build, run, env vars, and A770 performance |
| [YOLO26.md](YOLO26.md) | YOLO26 weight conversion, detection CLI/API, and COCO validation |
| [VoxCPM2_A770.md](VoxCPM2_A770.md) | Native VoxCPM2 TTS engine, VAE weight conversion, server/WebUI integration, streaming, and A770 benchmarks |
| [MULTIGPU_PROBE_README.md](../tools/diagnostics/MULTIGPU_PROBE_README.md) | Standalone Level Zero multi-GPU topology & P2P diagnostic probe |

---

## Windows vs Linux Capability Matrix

| Capability | Windows 10/11 x64 | Linux x64 (Source Build) | Notes |
| :--- | :---: | :---: | :--- |
| `Aila` CLI + `AilaWorker` (DG2 AOT) | Supported (Prebuilt Release) | Supported | Requires oneAPI 2026.2+ & Level Zero runtime |
| `AilaServer` (HTTP/SSE + WebUI + TUI) | Supported | Supported | MSVC on Windows, GCC/Clang on Linux |
| Qwen3 / Qwen3.5 Hybrid / Qwen4Exp + MTP + DFlash 2 | Supported | Supported | Host Arena uses Win32 Large Pages or Linux `hugetlb`/THP |
| Multi-GPU `PP` / `DP` / `PD` (`AilaServer`) | Supported (dual A770) | Source-supported | Windows deduplicates `--ple-host-ram` via SHM; Linux allocates per worker |
| Continuous Decode Batching (`qwen3*`, `qwen35*`) | Supported | Supported | `qwen4exp_nf4` supports interleaved `--sessions > 1` |
| Shared-Memory Host Isolation (`AILA_RUNTIME_DLL_DIR`) | Supported | N/A (`RPATH`/loader) | Avoids DLL conflicts with Python / ComfyUI |
