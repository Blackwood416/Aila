# Aila Project Guide

Aila is a high-performance SYCL & Level Zero LLM inference engine optimized for Intel Arc GPUs (DG2 / Alchemist, e.g. A770). It integrates **Aurex** (`Aurex::aurex`) for ESIMD XMX GEMM, native Level Zero Regular Command List Decode Graphs, and fused Domain-I kernels, supporting zero-conversion Apple MLX (`affine` 2–8 bit & `mxfp4` 4-bit), bitsandbytes NF4-quantized, and BF16 models (Qwen3 dense, Qwen3.5 Hybrid, Qwen4Exp MoE Hybrid, MuseGlimmer, MistralLarge5, Dory2, DiffusionGemma) with shared-model multi-session execution, continuous batching, multimodal co-hosting (ASR/TTS/YOLO26), and isolated C++ HTTP/SSE serving with an embedded offline WebUI.

---

## 1. Quick Start & Build

### Requirements
- **OS**: Windows 10/11 x64 (primary release target) and Linux x64 (source build; see `docs/getting-started/Linux-A770.md`)
- **Toolchains**:
  - Intel oneAPI Base Toolkit 2026.2+ (`icx-cl` on Windows / `icx` & `icpx` on Linux, oneTBB, SYCL / Level Zero SDK 1.33.1+)
  - Windows host: Microsoft Visual Studio 2022 / Build Tools (MSVC v143/v145, C++17 / C++20 for Aurex); Linux host: GCC/Clang C++17 for `AilaServer`
  - CMake >= 3.24, Ninja >= 1.12, Python >= 3.10, Node.js >= 22 (required for `webui`, `portable`, and `all` test suites), PowerShell 7 (`pwsh`)
  - Sibling **Aurex** repo (`../Aurex` by default, override via `build.ps1 -AurexDir <path>` or `-DAILA_AUREX_DIR=<path>`)

### Building the Primary Runtime (Worker, Lib, Tests)
`build.ps1` supports `-Profile Dev|Dev-AOT|Release|Benchmark|Custom`:

| Profile | Mode | Purpose |
|---|---|---|
| `Dev` | JIT (`AILA_SYCL_AOT_DG2=OFF`, `SYCL_CACHE_PERSISTENT=0`) | Fast compile for CPU/logic development |
| `Dev-AOT` | DG2 AOT + `-fno-sycl-rdc` + `per_source` | Recommended GPU kernel/runtime iteration (~3× faster incremental AOT builds) |
| `Release` / `Benchmark` | DG2 AOT + `-fno-sycl-rdc` + `per_kernel` | Production builds & benchmarking |

```powershell
# Fast GPU iteration (DG2 AOT, -fno-sycl-rdc, per_source)
pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT

# Release / Benchmark build
pwsh -NoProfile -File build.ps1 -BuildDir build-refactor -Profile Release
```
Note: `SYCL_CACHE_PERSISTENT=1` is disabled by default because `sycl9.dll` on Windows oneAPI 2026.2 can crash (`0xC0000005`). Per-TU `-fno-sycl-rdc` is active only when both `AILA_SYCL_AOT_DG2=ON` and `AILA_SYCL_NO_RDC=ON` (JIT `Dev` keeps `-Xs` `-Xfinalizer` flags on the link line); bundled SYCL PCH (`cmake/AilaSyclPch.cmake`) is automatically disabled when effective `-fno-sycl-rdc` (`AILA_SYCL_USE_NO_RDC`) is ON.

Artifacts produced in the build directory:
- `Aila.exe`: Standalone CLI inference binary.
- `AilaWorker.exe`: IPC v2 inference worker host.
- `AilaShared.dll`: Public C ABI export (`aila_api.h`) with legacy adapter.
- `AilaInference.dll`: Core async C ABI export (`aila_inference.h`).
- CTest test executables (CPU, ABI, GPU kernel/batch/session/policy suites).

Build configuration is factored into seven CMake modules under `cmake/`:
- `cmake/AilaCompilerOptions.cmake` (SYCL/MSVC compiler flags, DG2 AOT, `-fno-sycl-rdc`)
- `cmake/AilaHostTargets.cmake` (host proxy DLLs, fake worker targets, and `aila_define_portable_host_tests` portable CPU suites including `AilaChatTests`, `AilaKvQuantPolicyTests`, `AilaInferenceProtocolTests`, `AilaRuntimeFaultTests`, and `AilaResourceConfigTests`)
- `cmake/AilaLibraries.cmake` (layered core/ops/models/inference static sub-libraries, decoupling shared `AilaCoreOps` and `AilaMoeCache` from family-private ops libraries such as `AilaOpsQwen4Exp`, `AilaModelDense`, `AilaModelMistral5`, `AilaModelDory2`, `AilaDFlash2Draft`, and `AilaModelAudio`)
- `cmake/AilaRuntimeDllSelection.cmake` (Windows oneAPI/TBB/SYCL runtime DLL selection)
- `cmake/AilaRuntimeStaging.cmake` (split-layout `aila_runtime/` staging)
- `cmake/AilaSyclPch.cmake` (optional SYCL precompiled headers when RDC is enabled)
- `cmake/AilaTestHelpers.cmake` (CTest registration & label helpers)

### Building the HTTP/SSE Inference Server
Prerequisites: build the primary Worker directory first (`build-refactor/` by default, or pass `-WorkerBuildDir`), which must contain `AilaWorker.exe`, `AilaFakeInferenceWorker.exe`, and `build_info.json` (`schemaVersion: 2`).

```powershell
# First-time build (also builds and locks pinned Drogon/Trantor/JsonCpp/zlib dependencies into build-refactor-server-deps/)
pwsh -NoProfile -File tools/server/build.ps1

# Subsequent incremental server rebuilds (verifies dependency-lock.json and skips dependency rebuild)
pwsh -NoProfile -File tools/server/build.ps1 -SkipDependencies
```
Artifacts produced in `build-refactor-server/`:
- `AilaServer.exe`: High-concurrency Drogon-based HTTP/SSE OpenAI-compatible server (pure MSVC C++17, zero SYCL/Aurex/Level Zero linkage), linked against the `AilaServerCore` static library (`tools/server/CMakeLists.txt`, encapsulating server config, telemetry, worker pool, request runner, HTTP route registry, media worker/job tracking, and env catalog) plus `AilaServerChatCodec` (layering `AilaServerChatJinja` and `AilaServerTraceProfile`) and `AilaServerTui`.

---

## 2. System Architecture

```
+-------------------------------------------------------------+
|                  Client / OpenAI API / CLI                  |
+-------------------------------------------------------------+
                              | HTTP / SSE (Port 8080)
+-------------------------------------------------------------+
|               AilaServer.exe (Pure MSVC C++17)              |
|  - Drogon HTTP / SSE + Embedded WebUI   - ChatCodec / Jinja |
|  - CORS / Optional Bearer Auth          - ServerLog / Config|
|  - MediaWorkerClient (ASR/TTS/YOLO)     - host::InferenceClient|
+-------------------------------------------------------------+
                              | Win32 Named Pipes (IPC v2)
+-------------------------------------------------------------+
|             AilaWorker.exe (Intel oneAPI DPC++/SYCL)        |
|  - worker::InferenceWorker         - inference::Scheduler   |
|  - DeviceRuntime (USM Ledger)      - LoadedModel (Weights)  |
|  - Sessions (KV Cache / DeltaNet)  - BatchDecodeExecutor    |
+-------------------------------------------------------------+
                              | SYCL In-Order Queue
+-------------------------------------------------------------+
|                 Intel Arc GPU (e.g. A770 16GB)              |
|  - Aurex ESIMD XMX GEMM & L0 Decode Graphs (GraphControl)   |
|  - Packed NF4 GEMV / GEMM         - Multi-row Attention     |
|  - XMX Joint Matrix Acceleration  - Native L0 Replay / Copy |
+-------------------------------------------------------------+
```

### Resource Ownership Hierarchy
| Component | Responsibility & Lifetime |
|---|---|
| `DeviceRuntime` | Manages SYCL queue/device, shared `aurex::Context`, and explicit USM allocation ledger (`device_budget_`, `host_budget_`, including external Aurex decode-graph arenas via `track_external_device_bytes`). |
| `ExecutionPolicy` | Immutable snapshot of runtime execution knobs captured once per backend (`src/core/ExecutionPolicy.hpp`). Fields registered in `ExecutionPolicy::Resolve` follow `Explicit Env > CLI/Server Flag > Code Default` (note: CLI `main.cpp` and `ServerMain.cpp` have documented per-flag precedence exceptions for `--kv-type`/`--prefill-chunk*`/`--mtp`, and child-worker env maps apply CLI `--env > OS env > config env`). |
| `LoadedModel` | Read-only model configuration, fused NF4/BF16 weights, and static layer plans. Loaded once; shared across all sessions. |
| `Session` | Per-conversation state: independent KV caches (Full Attention), DeltaNet recurrent matrix & conv history (Linear Attention), per-session `DecodeGraphWorkspace` (holding `shared_ptr<aurex::Context>`), and checkpoint snapshots. |
| `Request` | Single generation lifecycle: input prompt token IDs, generation limits, sampling parameters (RNG seed, temp, top-k/p, penalties), thinking budget controller, and stream cancellation flags. |
| `Scheduler` | Round-robin token/chunk scheduler running on a dedicated worker thread. Handles dynamic continuous batching, admission limits, backpressure, and fault propagation. |

### Layered Module & Capability Boundaries
- **`src/base/`**: Leaf utility layer (`ConfigTier.hpp`, `ResourceConfig.hpp`, `GpuTopologyGuard.hpp`, `PipelineConfig.hpp`, `EnvUtils.hpp`, `AllocationBudget.hpp`, `CpuCorePartition.hpp`, `DxgiMemory.hpp`, `LargePages.hpp`, `Profiling.hpp`, `ThinkingBudget.hpp`, `ToolCallGuard.hpp`, `VisionLimits.hpp`) with zero outgoing internal module edges and zero SYCL/oneDNN includes (enforced by `scripts/check_include_graph.py`).
- **`src/lifecycle/`**: Warmup token-sequence helper (`BuildVariedWarmupTokenIds` in `ModelLifecycle.hpp`) and KV cache quantization policy (`KvQuantPolicy.hpp`).
- **`src/models/BackendCapabilities.hpp` & `src/engine/BackendFactory.cpp`**: Opt-in polymorphic capability interfaces (`ISessionCapability`, `IBatchDecodeCapability`, `ISpeculativeCapability`, `IPipelineParallelCapability`, `IResidencyCapability`, `IVisionCapability`, `IAuxiliaryModelCapability`, `IDiffusionCapability`) decoupling `src/inference/` from concrete model backends, instantiated through `src/engine/BackendFactory.cpp`.
- **P2/P3 Shared Substrates**: Declarative unified LoRA application via `LoraApplier` (`src/lora/LoraApplier.hpp` across `Linear`, `Bnb4BitLinear`, `MlxAffineLinear`, and `Projection`); unified MoE expert residency cache in `src/memory/moe_cache/` (`VramBudget`, `ResidencyTable`, `HostSlotArena`, `DeviceSlotPool`, `MoeCopyQueue`); continuous batch-decode slot management in `src/memory/KvSlotTable.hpp` and `src/memory/BatchSlotManager.hpp`; and multi-GPU pipeline-parallel execution in `src/core/pipeline/` (`PipelinePlan`, `StageWorker`, `StageChannel`).
- **`src/ops/` Family Layout & Include-Graph DAG**: Shared SYCL/Aurex primitives live at `src/ops/` alongside topic/family subdirectories (`audio/`, `dory2/`, `gdn/`, `mistral_large5/`, `moe/`, `muse_glimmer/`, `qwen4_exp/`, `speculative/`). `scripts/check_include_graph.py` enforces zero SCC cycles at sub-module granularity (`src/{core,memory,ops,models}/*`), zero `src/` leaks in `include/**`, host-only `src/server/` isolation (no `src/{core,models,ops,engine,inference,memory}/` includes), zero `src/ipc/` includes in `src/inference/`, and strict family-private ops isolation (`src/models/<A>/` and `src/ops/<A>/` may never include another family's private ops under `src/ops/{qwen4_exp,mistral_large5,muse_glimmer,audio}/`).

---

## 3. Kernel & Compute Architecture

### Quantization (BNB NF4 & Apple MLX)
- **BNB NF4**: NormalFloat 4-bit weights packed into `uint8` (2 × 4-bit nibbles per byte) with per-block float absmax and a 16-element float dequantization LUT. 0.5 bytes/weight provides a fundamental 4× memory bandwidth advantage over BF16 for memory-bound decode GEMV.
- **Apple MLX (`affine` & `mxfp4`)**: Zero-conversion native loading of MLX `.safetensors` checkpoints via `MlxAffineLinear` (`src/ops/MlxAffineLinear.hpp`) for 2/3/4/5/6/8-bit affine quantization (`gs=64` typical, used by `Qwen3`, `Qwen3.5`, `Qwen4Exp`, `MuseGlimmerBackend`, and `Dory2Backend`) and 4-bit Microscaling FP4 (`mxfp4`, `gs=32`, UE8M0 scales, used by `MistralLarge5Backend`).

### Continuous Decode Batching & Aurex Decode Graphs
- **Batch Bounds**: Configurable via `--decode-batch-size 1..4` (default `4` in `AilaServer`) for `qwen3_nf4`, `qwen3_bf16`, `qwen35_nf4`, `qwen35_bf16`, `qwen4exp_nf4`, `muse_glimmer_mlx4`, and `muse_glimmer_nf4`. `Qwen4ExpBnb4Backend` (`src/models/qwen4_exp/Qwen4ExpBnb4Backend.hpp`, `src/models/qwen4_exp/Qwen4ExpL0Decode.cpp`) and `MuseGlimmerBackend` (`src/models/muse_glimmer/MuseGlimmerBackend.hpp`, backed by P3-B `BatchSlotManager`) implement `IBatchDecodeCapability`, return `true` from `SupportsDecodeBatch()`, and support 1 to 4 session cross-session decode batching.
- **Aurex Level Zero Decode Graphs**: Single-row text decode on `Qwen3Backend` (`AILA_Q3_DECODE_GRAPH=1`) and `Qwen35HybridBackend` (`AILA_Q35_DECODE_GRAPH=1`) captures the full layer stack into a closed native Level Zero Regular Command List (`aurex::ExecutableGraph`) with fixed-address `GraphControl` indirect replay and dedicated fixed-address `decode_logits`, automatically guarded against unsupported modes (quantized KV, decode window/sink, LoRA, multimodal/MRoPE).
- **Multi-Row Decode Projections & LM Head**:
  - NF4: `Bnb4BitLinear::ForwardDecodeRows` routes standard packed NF4 projections through Aurex NF4 GEMV (`Aurex::aurex`) when packed weight / blocksize / K alignment checks pass, and uses Aila's `packed_nf4_decode_rows_bf16<2..4>` weight-reuse path for Qwen4Exp verification windows; `try_forward_decode_gate_up_swiglu` dispatches fused `rows=1..4` `Gate+Up+SwiGLU`.
  - BF16: `Linear::ForwardDecodeRows` (`bf16_gemv_bf16` / Aurex BF16 GEMV) reuses `lm_head` and BF16 weights across 2–4 rows; `HybridDecodeBatchExecutor` dispatches per-row Aurex/Aila symmetry for mixed text+multimodal batches.
- **Multi-Row Elementwise, Norm & DeltaNet**:
  - `ops::rms_norm_decode_rows`, `ops::fused_add_rms_norm_decode_rows`, `ops::sigmoid_mul` / `aurex::sigmoid_mul_bf16`, `ops::decode_prepare_qkv*_rows`, and `run_linear_delta_decode_rows_gpu` eliminate per-row launch loops while preserving B=1 row arithmetic.
- **Multi-Row Decode Attention (`attention_decode_rows`)**:
  - Graph-symmetric decode paths invoke Aurex SDPA per session (`Aurex/src/kernels/sdpa_bf16.cpp`).
  - Inside Aila's `attention_decode_rows`: eligible `head_dim == 256` rows at or above threshold use multi-row exact-partial-merge with private `[4, head, tile, stride]` scratch blocks; contiguous BF16 KV rows, `head_dim == 128`, window/sink, or mixed-threshold rows dispatch per-row.

### Model Backends
- `Qwen3Backend` (unified NF4 + BF16 via `WeightPrecision`): Dense Qwen3 models (0.6B, 4B) with GQA full attention and Aurex Decode Graph support.
- `Qwen35HybridBackend` (unified NF4 + BF16 via `WeightPrecision`): Qwen3.5 Hybrid models (0.8B, 4B) with alternating GQA full attention (`head_dim=256`) and DeltaNet linear attention (`head_dim=128`), Aurex Decode Graph, and `HybridDecodeBatchExecutor`.
- `Qwen4ExpBnb4Backend`: Qwen4-35B-A3B (40-layer Hybrid: 30 Gated DeltaNet + 10 Query-Sparse Attention, 256 routed NF4/MLX4 experts top-8 + 1 shared expert) and Qwen3.8-Flash-Next (48-layer Hybrid: 36 GDN + 12 QSA, 512 routed experts) — 4-stream Hyper-Connection, Layer-1 PLE, 2-tier `Qwen4ExpAdaptiveCache` + `Qwen4ExpHostArena` residency, 1–4 session cross-session decode batching (`IBatchDecodeCapability`), built-in MTP, and opt-in DFlash 2 block-parallel speculative decoding via `DFlash2Runtime` + `DFlash2DraftModel` + `DFlash2L0Ops`. See `docs/models/Qwen4Exp_A770.md`.
- `MuseGlimmerBackend`: Muse-Glimmer-1.5-30B (`muse_glimmer_mlx4`, `src/models/muse_glimmer/MuseGlimmerBackend.hpp`) — 52-layer dense GQA model with 4-bit Apple MLX `affine` weights (`MlxAffineLinear`), heterogeneous GPU/CPU MLP split, segmented L0 decode graph, 1–4 session continuous decode batching (`IBatchDecodeCapability`, P3-B `BatchSlotManager`), and INT4/BF16 DFlash 2 drafter support. See `docs/models/MuseGlimmer_A770.md`.
- `MistralLarge5Backend`: NemoChonk-Nano-95B-A7B-Preview (`mistral_large5_mxfp4`, `src/models/mistral_large5/MistralLarge5Backend.hpp`) — 40-layer hybrid GDP + sparse DSA + 512-expert MoE model with 4-bit MLX `mxfp4` weights, W1-only GPU `MistralLarge5ExpertCache`, LargePages host arena, and Tekken v15 chat template. See `docs/models/MistralLarge5_A770.md`.
- `Dory2Backend`: Nemotron-Labs Dory 2.0 4B (`dory2_bf16`, `dory2_mlx`, `src/models/dory2/Dory2Backend.hpp`) — looped hybrid (Gated DeltaProduct + NoPE GQA + ReLU² MLP, 1..4 loops) supporting BF16 and Apple MLX `affine` checkpoints with native Level Zero decode graph (`dory2_mlx`), single-GPU only.
- `DiffusionGemmaBnb4Backend`: DiffusionGemma 26B A4B MoE Block Diffusion Model.
- `Qwen3ASRBackend`: Qwen3-ASR offline and streaming speech recognition backend (`src/models/audio/Qwen3ASRBackend.hpp`).
- `Qwen3ForceAlignerBackend`: Qwen3-ForcedAligner word/character timestamp alignment backend (`src/models/audio/Qwen3ForceAlignerBackend.hpp`).
- `Qwen3TTSBackend`: Qwen3-TTS Talker + Mimi Vocoder 24 kHz text-to-speech backend (`src/models/audio/Qwen3TTSBackend.hpp`).
- `voxcpm2::Engine`: Native SYCL VoxCPM2 (TSLM + RALM + LocDiT + AudioVAE V2) 48 kHz text-to-speech engine (`src/models/audio/voxcpm2/VoxCPM2Engine.hpp`).
- `Gemma4VisionEncoder` / `YOLO26`: Vision tower and object detection modules.

---

## 4. Chat Template & Reasoning Engine

- **Jinja2 Templating**: Native high-speed C++ Jinja engine (`src/templates/jinja/`) formatting prompts according to tokenizer chat templates.
- **Thinking Block Stripping**: `aila::chat::strip_thinking_blocks` automatically strips historical `<think>...</think>` blocks from external multi-turn history (`mm_history_`), preventing reasoning pollution across turns.
- **Thinking Budget Control**: `ThinkingBudgetController` monitors reasoning token generation against `max_thinking_tokens` / `thinking_budget`. When exhausted, it forcefully injects `</think>\n` to transition the model to content generation.

---

## 5. Verification & Testing Guide

### 0. Unified Real-Model & GPU Verification Entry Point (`scripts/verify.py`)
Decoupled from `scripts/aila.py` (which owns builds, Portable CI, unit tests, and fake-worker server suites), `scripts/verify.py` is the unified cross-platform (Windows & Linux) entry point for real-model and GPU hardware verification across all model families (`qwen3`, `qwen35`, `qwen4_exp`, `muse_glimmer`, `mistral_large5`, `dflash2`, `voxcpm2`, `yolo26`):

```bash
# Discover configured / local models across families:
python scripts/verify.py list

# Tier 1 (Fast Inner Loop): Family GPU operator & synthetic model suites (zero weights required)
python scripts/verify.py run --family qwen4_exp --tier fast

# Tier 2 (Real-Model Gate): Real-model module/tolerance/session checks + deterministic CLI smoke
python scripts/verify.py run --family qwen4_exp --tier real --model <path-to-model>

# Tier 3 (Server Continuous-Batching Gate): Real-model AilaServer serial vs concurrent batch parity & tok/s
python scripts/verify.py run --family muse_glimmer --tier server --model <path-to-model> --batch 2

# Tier 4 (Bench): Cross-platform prefill & decode throughput measurement (`Aila --bench`)
python scripts/verify.py run --family auto --model <path-to-model> --tier bench
```

### 1. Unified Portable & CI Test Coordinator (`scripts/aila.py`)
Matches `.github/workflows/ci.yml` and `.github/workflows/a770-stitch-verify.yml` across Windows and Linux (`--suite`: `python`, `cmake-scripts`, `webui`, `webui-browser`, `portable`, `cpu`, `server`, `socket-fake`, `server-all`, `gpu-smoke`, `qwen4exp`, `all`):
- `portable` runs zero-build checks (`python` including the live include-graph check in `scripts/test_check_include_graph.py`, `cmake-scripts`, and `webui`) on a fresh checkout without any compiled build directory (`node` 22+ is required in `PATH`).
- `server-all` runs `server` CTest + `socket-fake` against a compiled server build directory.
- `gpu-smoke` runs CTest `-L gpu_smoke --output-on-failure --no-tests=error` (`AilaMoeCacheGpuTests`, `AilaBnb4BitLinearKernelTests`, `AilaInterGpuTransportTests`, `AilaStageChannelTests`, `AilaConvOpsKernelTests`, matching the `win-gpu-smoke` CMake test preset).
- `webui-browser` is opt-in (excluded from `portable` and `all`) and requires Python `playwright` plus system Chrome/Chromium or `python -m playwright install chromium`.
- On Linux, `python3 scripts/aila.py build --server-only --server-dir build-server --deps-dir <prefix>` builds host-only `AilaServer` via `tools/server/build-linux.sh --server-only` without requiring a SYCL worker build directory.
```powershell
python scripts/aila.py test --suite portable
python scripts/aila.py test --suite server-all --build-dir build-refactor --server-dir build-refactor-server
python scripts/aila.py test --suite gpu-smoke --build-dir build-refactor
python scripts/aila.py test --suite webui-browser
python scripts/aila.py test --suite all --build-dir build-refactor --server-dir build-refactor-server
```

### 2. CPU & ABI Unit Tests (Fast CI)
```powershell
ctest --test-dir build-refactor -L 'cpu|abi' --output-on-failure
```

### 3. Full CTest Suite
```powershell
ctest --test-dir build-refactor --output-on-failure
```

### 4. Server CTest & Socket Concurrency Tests (CPU Fake Worker)
```powershell
ctest --test-dir build-refactor-server -C Release --output-on-failure
python tests/server/socket_tests.py --server build-refactor-server/AilaServer.exe --worker build-refactor/AilaFakeInferenceWorker.exe --mode fake --output tmp/socket-fake
python tests/server/batching_socket_tests.py --server build-refactor-server/AilaServer.exe --worker build-refactor/AilaFakeInferenceWorker.exe --output tmp/batch-fake
python tests/server/tool_socket_tests.py --server build-refactor-server/AilaServer.exe --worker build-refactor/AilaFakeInferenceWorker.exe --mode fake --output tmp/tool-fake
```

### 5. GPU Real HTTP & Concurrency Acceptance
```powershell
python tests/server/socket_tests.py --server build-refactor-server/AilaServer.exe --worker build-refactor/AilaWorker.exe --model models/qwen3-0.6B-bnb-nf4-offline --mode gpu --case incremental_utf8_json_sse --output tmp/gpu-http
python tests/server/batching_gpu_tests.py --server build-refactor-server/AilaServer.exe --worker build-refactor/AilaWorker.exe --backend qwen3_nf4 --model models/qwen3-0.6B-bnb-nf4-offline --output tmp/gpu-batching
```

### 6. Service Benchmark & DXGI Memory Profiling
```powershell
python tools/server/service_benchmark.py --server build-refactor-server/AilaServer.exe --worker build-refactor/AilaWorker.exe --model models/qwen3-0.6B-bnb-nf4-offline --output tmp/bench-probe --mode probe
```

---

## 6. Coding Conventions & Invariants

- **Kernel Functions**: `snake_case` inside anonymous namespaces.
- **Class Methods & Public Types**: `PascalCase` with `camelCase` private members.
- **SYCL Types**: `using bf16 = sycl::ext::oneapi::bfloat16;`.
- **Sub-group Attribute**: Explicit `[[sycl::reqd_sub_group_size(16)]]` or `[[sycl::reqd_sub_group_size(8)]]`.
- **Environment Variables**: Use `aila::env::*` (`src/base/EnvUtils.hpp`) and immutable `ExecutionPolicy` snapshots (`src/core/ExecutionPolicy.hpp`) rather than raw `std::getenv` or legacy `read_env_int_local` helpers.
- **Zero Allocations on Hot Path**: Decode loops must never issue dynamic USM allocations or reallocate graph workspaces. Scratchpads and intermediate buffers must be pre-allocated per execution slot.
- **Memory Safety & Cancellation**: Canceled requests must drain submitted GPU work before freeing USM; never free device pointers while kernels may still reference them.

---

## 7. Known Negative Optimizations (Do Not Attempt)

Documented regressions to avoid:
- **SLM input caching in GEMV**: Bank conflicts (32 banks cannot service 16 lanes × vec8).
- **BF16 weight path for decode GEMV**: Bandwidth loss (4× slower than packed NF4).
- **Blocked weight layout for GEMV**: Causes +15ms regression on DG2 memory controller.
- **2 rows per subgroup in GEMV**: Degrades register pressure and occupancy.
- **uint64 weight loads**: Intel SIMD hardware is heavily optimized for uint32 vector loads.
- **QMAP in private registers instead of SLM**: Reduces throughput from 58 to 45 tok/s.
- **Fused residual add in GEMV**: -1.5% due to register bloat.

---

## 8. Development, Hygiene & Anti-Entropy Specification

To keep the codebase lean, deterministic, and free of dead experimental baggage, all contributors and coding agents must follow these nine rules:

1. **Mandatory Verification Tiers (`scripts/verify.py` & `scripts/aila.py`)**:
   - Run `python scripts/verify.py run --family <family> --tier fast` during inner-loop operator/kernel iteration.
   - Run `python scripts/aila.py test --suite portable` and `ctest --test-dir <build-dir> -L 'cpu|abi' --output-on-failure` (plus the target family's `--tier fast` GPU suite when touching GPU code) before every code commit.
   - Run `python scripts/verify.py run --family <family> --tier real --model <path>` (plus `--tier server` / `--tier bench` back-to-back A/B as applicable) before changing any production default.
2. **Aurex-First Operator & ESIMD Boundary (`../Aurex`)**:
   - **Put reusable GPU kernels in Aurex**: Implement all new or upgraded ESIMD / XMX (`dpasw`) / general-purpose GPU operator kernels and their native Level Zero `GraphBuilder` nodes (GEMM/GEMV, quantized ops, fused activations/norms, attention/GDN scans, argmax) in the sibling `../Aurex` repo and consume them via `aurex::*` / `aurex::GraphBuilder` so every model backend benefits. Keep `src/` free of `*Esimd*` files and `SYCL_ESIMD_KERNEL` definitions.
   - **Keep runtime orchestration and memory management in Aila**: Graph-level scheduling (`GraphControl` single-submit command lists, Main Copy Engine host KV offload pipelines), host/mmap residency (`embed_tokens`, snapshots), and VRAM budget/compression policies (BF16 absmax compaction, Q8 `lm_head`, N-tiling, session budgets) stay in Aila.
   - **Cross-repo gate**: Before modifying `../Aurex`, read `../Aurex/AGENTS.md` and satisfy its kernel gates (`spillMemSize == 0 B`, `privateMemSize == 0 B`, exact L0 `numKernelArgs` ABI, all Aurex GPU test suites passing), then verify end-to-end in Aila and commit both repos.
3. **Zero Dead-Experiment Retention (Test-Then-Prune)**:
   - Develop candidate kernels or schedules behind a default-OFF flag or inside the subsystem's existing `--bench` harness (`AilaBnb4BitLinearKernelTests`, `AilaGdnChunkTests`, `AilaMoeExpertXmxTests`, `AilaQsaAttentionProbe`).
   - Measure paired back-to-back A/B in a single session. If a candidate wins and passes Tier 2 + Tier 3, promote it and **delete the superseded branch**. If it is neutral or negative, **revert/delete it immediately**—never leave losing or superseded kernel modes parked behind environment flags in production files.
4. **No Ad-Hoc Probe Headers or One-Off Campaign Scripts**:
   - Do not add new `tests/models/*Probe.hpp` or `*Acceptance.hpp` files included into `Qwen4ExpToleranceTests.cpp`. Add unit/operator tests to the canonical test binary for that subsystem.
   - Do not commit one-off `.py` or `.ps1` campaign wrappers into `perf/qwen4exp/`. Temporary scripts, CSVs, and logs belong exclusively in gitignored `tmp/`.
5. **Single-Source Documentation (`docs/`)**:
   - `docs/models/Qwen4Exp_A770.md` is the **single authoritative architecture and performance reference** for `Qwen4Exp`.
   - `docs/internals/Environment_Variables.md` is the **single authoritative registry** of active environment variables.
   - Do not create chronological session diaries, process plans, or JSON result dumps in `docs/plans/`. Update the authoritative reference in place when architecture or scoreboard numbers change.
6. **Environment Variable Precedence Discipline**:
   - Effective precedence is strictly: `Explicit Environment Variable > CLI / Server Flag > Code Default`.
   - Before modifying a code default, verify all call sites and update `docs/internals/Environment_Variables.md` in the same commit.
7. **Hardware & Numeric Safety Invariants**:
   - **VRAM Headroom**: Maintain 1.0–1.5 GB actual free VRAM headroom at peak 8K prefill on 16 GB Arc A770 (canonical `AILA_VRAM_RESERVE_MB` in `src/base/ResourceConfig.hpp`, legacy alias `AILA_Q4E_VRAM_RESERVE_MB=1050`, DFlash 2 auto `1320`/`1620` NF4 or `1800`/`2100` BF16, default `AILA_Q4E_MAX_GPU_SLOTS` cap = `3072` MTP / `3456` non-MTP Q8 head / `3360` non-Q8 head, further bounded by `expert_cache_bytes / slot_bytes - 2 * staging_slots`, with multi-phase `buf_.phase_scratch` aliasing); never pre-allocate full-context scratch buffers at model load (`AILA_Q4E_RUNTIME_MIN_CAP` causes severe WDDM eviction stalls).
   - **Two-Level SLM Reductions**: Any two-level reduction staged through SLM must include an explicit `item.barrier(sycl::access::fence_space::local_space)` between the per-subgroup write and the second-level read.
   - **SLM Barrier & Control-Flow Safety**: Keep any SLM slot read as a post-barrier branch predicate strictly read-only until the next `group_barrier`; never apply `atomic_ref::fetch_add` in-place to that slot inside the branch (divergent subgroups deadlock and trigger Windows 2s TDR / `0xC0000409`). Allocate a separate SLM slot for atomic write offsets.
   - **Multi-GPU & Multi-Session Level Zero Lifecycle**: (a) Drain every owning/auxiliary device queue (including tail-stage MTP/DFlash2 queues) at the end of `Reset()` and before `sycl::free` in destructors, tearing down follower stages in reverse order (`UR_RESULT_ERROR_DEVICE_LOST`); (b) key cached L0 command lists by monotonic `state_id + buffer_gen` (never raw USM pointers alone, preventing `0xC0000005` stale-BO reuse crashes) and propagate invalidation across all PP peers; (c) allocate mutable indirect device descriptors/page tables (e.g., `d_kv_maps`) per cached CL entry rather than sharing one buffer across sessions (`ZE_RESULT_ERROR_DEVICE_LOST`).
   - **Single-Row vs. Multi-Row Symmetry**: Single-row and batched (`_rows`) entry points for the same operator must dispatch to numerically symmetric kernel variants so verification and interior-checkpoint canaries stay aligned.
8. **Commit on Every Completed Round**:
   - Unless the user explicitly asks to defer committing, create a git commit for all verified changes at the end of every completed round (staging only intentional project files, keeping local untracked directories such as `.pi/` unstaged) and include the resulting commit ID in the final reply.
9. **Real-Model Warmup Discipline**:
   - Keep warmup enabled across all real-model tests, acceptance probes, and benchmarks (leave `AILA_INIT_WARMUP` at its default enabled state—never set `AILA_INIT_WARMUP=0`, `--no-warmup`, or `skip_warmup`); disable warmup only for isolated single-factor warmup troubleshooting.


