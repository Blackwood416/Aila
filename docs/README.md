# Aila Documentation Index

This directory contains architecture guides, API references, operational runbooks, and model notes for **Aila**.
Language tags (`EN` / `ZH` / `EN+ZH`) indicate the primary language of each document.

## Getting Started & Platform Guides

| Document | Lang | Summary |
| :--- | :---: | :--- |
| [README.md](../README.md) / [README_zh.md](../README_zh.md) | EN / ZH | Project overview, quick start, WebUI/TUI showcase, and release layout |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | EN | Cross-repo (`Aila` + `Aurex`) build/test gates and pull request workflow |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | EN+ZH | Common Windows & Linux build, driver, runtime isolation, and memory/VRAM fixes |
| [Linux-A770.md](Linux-A770.md) | EN | Building and running the `Aila` CLI and DFlash 2 on Linux x64 (Arc A770) |
| [Linux-chat-server.md](Linux-chat-server.md) | EN | Building `AilaServer` on Linux x64 and running via `systemd` |
| [Environment_Variables.md](Environment_Variables.md) | EN | Authoritative registry of `AILA_*` runtime and tuning environment variables |

## Serving, IPC & Public APIs

| Document | Lang | Summary |
| :--- | :---: | :--- |
| [inference-server.md](inference-server.md) | ZH | `AilaServer` HTTP/SSE endpoints, WebUI, TUI, auth/CORS, prefix cache, and socket tests |
| [multi-gpu.md](multi-gpu.md) | Multi-GPU serving guide: PP (`--pp-devices`), DP (`--dp-devices`), and PD disaggregation (`--pd-prefill-devices` / `--pd-decode-devices`) on dual Intel Arc A770 |
| [C_API.md](C_API.md) | EN | Stable C ABI (`AilaShared.dll`, `aila_api.h`), Windows runtime isolation, and bindings |
| [async-c-api.md](async-c-api.md) | ZH | Asynchronous token-streaming C ABI (`AilaInference.dll`, `aila_inference.h`) |
| [legacy-text-adapter.md](legacy-text-adapter.md) | ZH | Legacy text C ABI compatibility adapter over shared sessions |
| [inference-ipc-v2.md](inference-ipc-v2.md) | ZH | IPC v2 wire protocol specification (frames, handshake, schema, flow control) |
| [inference-ipc-v2-implementation.md](inference-ipc-v2-implementation.md) | ZH | IPC v2 host/worker implementation boundaries and process lifecycle |
| [Chat_Formatting.md](Chat_Formatting.md) | EN | Native Jinja2 chat templates, tool calling, and structured outputs |
| [thinking-budget.md](thinking-budget.md) | ZH | Per-request reasoning / thinking token budget semantics and wire schema |

## Engine Internals, Scheduling & Observability

| Document | Lang | Summary |
| :--- | :---: | :--- |
| [shared-sessions.md](shared-sessions.md) | ZH | Shared-model multi-session lifecycle and KV cache isolation |
| [qwen35-shared-sessions.md](qwen35-shared-sessions.md) | ZH | Qwen3.5 Hybrid recurrent/GDN state management across shared sessions |
| [scheduler.md](scheduler.md) | ZH | Token-level fair scheduler and admission/resource bounds |
| [continuous-batching.md](continuous-batching.md) | ZH | Multi-row decode batching (`--decode-batch-size 1..4`) design and verification |
| [execution-resources.md](execution-resources.md) | ZH | Explicit device/host USM quotas and reservation accounting |
| [runtime-memory.md](runtime-memory.md) | ZH | Runtime memory snapshot API and sampling |
| [execution-tracing.md](execution-tracing.md) | ZH | Persistent execution-stage tracing records |
| [perf-tuning.md](perf-tuning.md) | EN | Performance tuning knobs and DG2/A770 profiling notes |
| [service-baselines.md](service-baselines.md) | ZH | Multi-run server baseline aggregation and verification methodology |

## Model-Specific Notes & Diagnostics

| Document | Lang | Summary |
| :--- | :---: | :--- |
| [Qwen4Exp_A770.md](Qwen4Exp_A770.md) | EN | Qwen4-35B-A3B / Qwen3.8-Flash-Next MoE Hybrid architecture, residency, and tuning |
| [YOLO26.md](YOLO26.md) | EN+ZH | YOLO26 weight conversion and detection usage |
| [DiffusionGemma_A770_Handoff.md](DiffusionGemma_A770_Handoff.md) | EN+ZH | DiffusionGemma 26B A4B NF4 engineering handoff & notes |
| [MULTIGPU_PROBE_README.md](../tools/diagnostics/MULTIGPU_PROBE_README.md) | EN+ZH | Standalone Level Zero multi-GPU topology & P2P diagnostic probe |

---

## Windows vs Linux Capability Matrix

| Capability | Windows 10/11 x64 | Linux x64 (Source Build) | Notes |
| :--- | :---: | :---: | :--- |
| `Aila` CLI + `AilaWorker` (DG2 AOT) | Supported (Prebuilt Release) | Supported | Requires oneAPI 2026.2+ & Level Zero runtime |
| `AilaServer` (HTTP/SSE + WebUI + TUI) | Supported | Supported | Built with MSVC on Win, GCC/Clang on Linux |
| Qwen3 / Qwen3.5 Hybrid / Qwen4Exp + MTP + DFlash 2 | Supported | Supported | Qwen4Exp Host Arena uses Win32 Large Pages or Linux `hugetlb`/THP |
| Continuous Decode Batching (`qwen3*`, `qwen35*`) | Supported | Supported | `qwen4exp_nf4` uses single-stream / speculative decode |
| Multimodal Co-Hosting (Vision, ASR, TTS, YOLO26) | Supported | Partial (Vision/CLI) | Windows is the primary validated target for full multimodal serving |
| Isolated Split-Layout C ABI Proxy (`AilaShared.dll` + `aila_runtime/`) | Supported | In-process `libAilaShared.so` | Linux links shared library directly instead of Win32 IPC proxy DLL |
| Prebuilt Release Archive (`tools/package-release.ps1`) | Supported | Source build only | Linux uses `tools/server/build-linux.sh` |
