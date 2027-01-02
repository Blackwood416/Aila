# Environment Variables

Aila supports the following environment variables for runtime configuration. Unless a variable explicitly documents another parser, boolean/flag variables are parsed with `std::atoi(value) != 0`, so use **`0`** (off) and **`1`** (on) — do **not** pass `"true"` (which parses as `0` and silently disables the feature). Integer values are parsed from decimal strings.

```powershell
# PowerShell example
$env:AILA_Q3_DECODE_GRAPH = "1"
$env:AILA_KV_QUANT = "0"
```

> **ExecutionPolicy Resolution & Precedence**: Core backend/operator knobs registered in `aila::ExecutionPolicy::Resolve` (`src/core/ExecutionPolicy.hpp`) are resolved per model load and follow **`Explicit Environment Variable > CLI / Server Flag > Code Default`**. Note two practical exceptions in current entry points: (1) standalone `Aila.exe` (`src/main.cpp`) applies explicit CLI `--kv-type`/`--prefill-chunk`/`--mtp` by writing process env vars before load, while `AilaServer.exe` (`src/server/ServerMain.cpp`) uses per-flag resolution for KV/MTP; (2) child-worker environment maps resolve as `CLI --env > existing OS env > config env`.

---

## Global Resources (Standard Tier)

Cross-backend global controls (preferred over legacy backend-specific aliases; legacy keys remain supported with a one-time deprecation notice). Every entry in `src/server/EnvCatalog.cpp` is classified into one of three governance tiers: **`standard`** (end-user stable controls), **`experimental`** (opt-in / evolving controls and legacy aliases), or **`test`** (developer diagnostics, profiling, and ablations).

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_VRAM_RESERVE_MB` | int (MiB) | auto (backend default: 950/1050/1400) | Global VRAM headroom reserve across Qwen3.5, Qwen4Exp, MuseGlimmer, and MistralLarge5. Overrides legacy `AILA_*_VRAM_RESERVE_MB` aliases. |
| `AILA_HOST_RAM_BUDGET_MB` | int (MiB) | `0` | Global host RAM budget ceiling for offloaded arenas and host caches (`0` = auto / system available RAM). |
| `AILA_CPU_THREADS` | int | auto | Global CPU worker thread count across heterogeneous MoE/MLP/vision backends (`CpuTilePool`, Qwen4Exp, MuseGlimmer, MistralLarge5, Qwen3.5 Vision). Overrides legacy `AILA_*_CPU_THREADS` / `AILA_Q35_VISION_THREADS`. |
| `AILA_CPU_CORE_BASE` | int | `0` | First physical core index of the exclusive worker CPU partition (`0` = disabled/auto). Preferred over `AILA_Q4E_CPU_CORE_BASE`. |
| `AILA_CPU_CORE_COUNT` | int | `0` | Physical cores in the exclusive worker CPU partition (`0` = all cores; `<4` disables partitioning). Preferred over `AILA_Q4E_CPU_CORE_COUNT`. |
| `AILA_CPU_POOL_PIN` | bool | `1` | Pin CPU worker and `CpuTilePool` threads to physical cores. Preferred over `AILA_Q4E_CPU_POOL_PIN`. |
| `AILA_PREFILL_CHUNK` | int | auto (backend default) | Global prompt prefill chunk size across all backends (both outer engine loop and backend inner loops; values `<= 0` fall back to the backend default). Preferred over `AILA_Q35_PREFILL_CHUNK`, `AILA_MG_PREFILL_CHUNK`, and `AILA_ML5_PREFILL_CHUNK`. |
| `AILA_GPU_LAYERS` | int | `-1` | Global override for the number of offloadable layers resident in GPU VRAM (`-1` = auto). Preferred over `AILA_MG_GPU_LAYERS`. |
| `AILA_SKIP_VISION` | bool | `0` | Skip loading/retaining multimodal vision encoder weights for text-only runs. Preferred over `AILA_Q35_SKIP_VISION`, `AILA_Q4E_SKIP_VISION`, and `AILA_DG_RELEASE_VISION`. |

## Global Resources (Experimental Tier)

Cross-backend global resource knobs classified as `ConfigTier::Experimental` in `src/server/EnvCatalog.cpp`. Leave at defaults unless tuning host-arena memory or CPU spin behavior.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_CPU_POOL_SPIN_US` | int | `500` | Spin duration in microseconds before `CpuTilePool` workers sleep. Preferred over `AILA_Q4E_CPU_POOL_SPIN_US`. |
| `AILA_ARENA_FILL_THREADS` | int | `4` | Parallel thread count (`1..16`) used to populate host weight arenas at model load. Preferred over `AILA_Q4E_ARENA_FILL_THREADS` and `AILA_ML5_ARENA_FILL_THREADS`. |
| `AILA_HOST_ARENA_LARGE_PAGES` | bool | auto (backend default) | Global override for `MEM_LARGE_PAGES` / hugepages on host weight arenas. Preferred over `AILA_ML5_HOST_ARENA_LARGE_PAGES`, `AILA_MG_LARGE_PAGES`, and `AILA_Q4E_EMBED_LARGE_PAGES`. |

---

## Windows Runtime Isolation

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_RUNTIME_DLL_DIR` | directory path | directory containing `AilaShared.dll` | Directory containing `AilaWorker.exe` and the private oneAPI runtime. Relative values resolve relative to AilaShared.dll; absolute values are accepted. The selected path is normalized to an absolute path internally. An unset or empty value enables the legacy flat layout. |
| `AILA_LEGACY_TEXT_V2` | integer flag | `0` | Set `1` to route supported pure-text legacy C ABI calls through shared Model/Session/Request and IPC v2. Requires matching `AilaInference.dll` beside `AilaShared.dll`; Worker remains in `AILA_RUNTIME_DLL_DIR`. At most 4 Sessions share each owner. The generated-token ceiling follows context capacity, up to 32768, while prompt + generation must fit the shared 32768-token reservation budget. Media/quantized-KV/legacy-linear models retain v1. See [legacy text adapter](../serving/async-c-api.md). |
| `AILA_LEGACY_TEXT_MAX_SESSIONS` | unsigned decimal, 1–4 | `4` | Lower the number of legacy text Sessions sharing a Model/Worker; a full owner rejects another Engine without starting an extra Worker. |
| `AILA_LEGACY_TEXT_MAX_SESSION_CACHE_BYTES` | uint64 decimal bytes | `0` | Total reserved device cache/state payload for Sessions sharing one legacy text Model; `0` uses the Session-count bound alone. |
| `AILA_LEGACY_TEXT_MAX_DEVICE_BYTES` | uint64 decimal bytes | `0` | Maximum explicit device USM owned by this shared legacy Worker, including weights, Session state and execution scratch. `0` disables this additional byte ceiling. |
| `AILA_LEGACY_TEXT_MAX_PINNED_HOST_BYTES` | uint64 decimal bytes | `0` | Maximum explicit pinned host USM in this shared legacy Worker, including sampling scratch. `0` disables this additional byte ceiling. |
| `AILA_LEGACY_TEXT_MAX_SESSION_HOST_BYTES` | uint64 decimal bytes | `0` | Total reserved pageable host Session payload, including Hybrid mirrors; `0` uses the Session-count bound alone. |
| `AILA_WORKER_ENV_PASSTHROUGH` | `;`-separated variable names | `""` | Names of scrubbed GPU-runtime variables (see below) that the host explicitly wants forwarded to the worker anyway. Matched case-insensitively; surrounding spaces are ignored. Example: `AILA_WORKER_ENV_PASSTHROUGH=ZES_ENABLE_SYSMAN;UR_L0_USE_COPY_ENGINE`. |
| `AILA_KEEP_SYCL_CACHE_PERSISTENT` | flag | `0` | `Aila.exe` and `AilaWorker.exe` force `SYCL_CACHE_PERSISTENT=0` at startup because an enabled persistent cache crashes the bundled oneAPI 2026.2 DPC++ runtime (`sycl9.dll` raises `0xC0000005` even after removing oneDNN). Prefer `-DAILA_SYCL_AOT_DG2=ON` (DG2 AOT compilation) to eliminate cold JIT overhead. Set `1` to keep the inherited value, e.g. to test a future runtime that fixes the bug. For the worker, the variable must also be forwarded via `AILA_WORKER_ENV_PASSTHROUGH=SYCL_CACHE_PERSISTENT`. |

The unset/empty fallback exists only for compatibility with legacy deployments.
When the proxy and runtime DLLs share one directory, exposing the proxy directory
to the host DLL loader also exposes the private runtime, so the flat layout does
not provide host DLL-search isolation. Python, ComfyUI, and other embedding hosts
must use the split layout and explicitly set `AILA_RUNTIME_DLL_DIR`.

The recommended release/integration layout keeps the host API DLLs in the
integration root, with `AilaWorker.exe`, `Aila.exe`, and the oneAPI runtime DLLs
under `aila_runtime/`:

```text
integration_root/
|-- AilaShared.dll
|-- AilaInference.dll        (async API / shared legacy text)
|-- <host C++ runtime DLLs>  (when required by AilaInference.dll)
`-- aila_runtime/
    |-- AilaWorker.exe
    |-- Aila.exe
    `-- <oneAPI and other runtime DLLs>
```

For this layout, set `AILA_RUNTIME_DLL_DIR=aila_runtime` before the host loads
`AilaShared.dll`. The default v1 path uses one Worker per Engine. With
`AILA_LEGACY_TEXT_V2=1`, compatible text Engines share a Worker when their
model/runtime/capacity/backend/environment match. The worker
starts in the selected directory with a child-only `PATH` containing that
directory and Windows system directories. The host's DLL search path remains
unchanged.

The five legacy text admission settings are read once for each owner from the
same Win32 environment snapshot used to select that owner. They apply only to
the `AILA_LEGACY_TEXT_V2=1` path. Values must contain decimal digits only;
signs, whitespace, units and uint64 overflow are rejected as invalid arguments
before a Worker starts. Budgets describe Aila-owned payloads and explicit USM,
not total process RSS or WDDM residency. Different model/runtime/capacity or
environment groups have independent owners and budgets. Defaults leave the
existing optional adapter behavior unchanged.

The worker also does not inherit host GPU-runtime instrumentation variables.
GPU hosts such as PyTorch XPU set tracing and instrumentation variables in
their own process (`UR_ENABLE_LAYERS`, `XPTI_TRACE_ENABLE`,
`XPTI_FRAMEWORK_DISPATCHER`, `XPTI_SUBSCRIBERS`, `ZES_ENABLE_SYSMAN`, ...).
Inherited by the worker, these reconfigure the private oneAPI runtime and can
load the host's profiling DLLs into the isolated process, which has crashed the
worker under ComfyUI and other torch-based hosts. `SYCL_CACHE_PERSISTENT=1`
(commonly exported for llama.cpp-SYCL or torch XPU startup speedups) crashes
the bundled DPC++ runtime outright (issue #4). The proxy therefore removes
variables matching these prefixes from the worker environment: `LD_`, `DYLD_`,
`XPTI_`, `UR_`, `ZES_`, `ZET_`, `ZE_ENABLE_`, `OCL_ICD_`, `SYCL_CACHE_`, and
`__KMP_REGISTERED_LIB_`. All other variables — including `AILA_*`,
`ONEAPI_DEVICE_SELECTOR`, `ZE_AFFINITY_MASK`, and `ZE_FLAT_DEVICE_HIERARCHY` —
are inherited unchanged. To forward a scrubbed variable deliberately, list its
name in `AILA_WORKER_ENV_PASSTHROUGH`.

ASR and TTS stream handles keep shared ownership of their proxy engine. Destroy
ASR streams, and wait for or cancel then destroy TTS streams, before destroying
`AilaEngine`. Otherwise, worker shutdown can be deferred until the final stream
is destroyed.

Python and other embedding hosts must add only the directory containing the
proxy to their DLL search path. Do not call
`os.add_dll_directory("aila_runtime")`, and do not append `aila_runtime` to the
host `PATH`; doing so mixes Aila's private oneAPI DLLs back into the host runtime.

If the directory or `AilaWorker.exe` is missing, or if the worker does not match
the proxy's protocol, ABI, or build identity, engine initialization fails with a
diagnostic available through the C API. Worker failures are not automatically
retried. Deploy `AilaShared.dll` and `AilaWorker.exe` from the same release.

This variable controls the Windows proxy/worker architecture. Non-Windows builds
continue to run inference in-process.

---

## General

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_MODEL_DIR` | string | `""` | Default model directory (fallback for `-m` CLI argument) |
| `AILA_LORA_DIR` | string | `""` | Default LoRA adapter directory (fallback for `--lora`) |
| `AILA_MAX_SEQ_LEN` | int | `4096` | Maximum context window length |
| `AILA_DECODE_CHUNK_SIZE` | int | `12` | Non-streaming greedy decode chunk size (tokens per host sync) |
| `AILA_STREAM_CHUNK_SIZE` | int | `4` | Streaming greedy decode chunk size |
| `AILA_THINKING_BUDGET` | int | `-1` | Thinking budget: `-1` = disabled, `0` = no-think prompt mode, `>0` = max generated tokens inside `<think>` |
| `AILA_STREAM_OUTPUT` | int | auto | Force streaming (`1`) or non-streaming (`0`). Auto-detected from terminal type when not set |
| `AILA_LOG_LEVEL` | string | `info` | Minimum log level: `verbose` (-1), `debug` (0), `info` (1), `warning` (2), `error` (3). Accepts names (case-insensitive) or numeric values |
| `AILA_INIT_WARMUP` | int | `-1` (auto) | Init warmup: `0` = skip, `1` = force, `-1` = auto. The legacy engine auto-enables except for Qwen3-TTS and unsupported Qwen3.5 specs; the Qwen4Exp worker path (`LoadedModel::Load`) runs only when set to `1`. On that path the warmup executes one production-shaped chunk plus one decode step in a scratch session at load. Measured 2026-10-15 on A770 (pair `retained21`): warmup ~96 s, first large request 110 s -> 51 s, startup +111 s, decode unchanged |
| `AILA_INIT_WARMUP_ROWS` | int | `16` | Row count of the Qwen4Exp load-time warmup chunk (clamped to the max sequence length). Only read when `AILA_INIT_WARMUP=1` on the Qwen4Exp path; aligned with the legacy engine's 16-token warmup while `WarmupPrefillKernels` warms prefill GEMM/XMX shapes. Skipped when `AILA_Q4E_HOTSET_EXPORT` is set |
| `AILA_INIT_WARMUP_BATCH` | int | `1` | Decode batch size warmed up at model load (`1..4`; automatically set by `AilaServer` when `--decode-batch-size > 1`) |
| `AILA_MAX_NEW_TOKENS` | string/int | `""` | Standalone `Aila` CLI fallback for `--max-new-tokens` (`auto`/`0` or positive integer) |
| `AILA_STATE_FILE_TRANSFER` | bool | `1` | Enable direct worker-to-disk streaming file transfer (`TransportKind::File`) for large session state cache snapshots (avoids Server RAM spikes; set `0` to force SHM-only transfer) |
| `AILA_VRAM_YIELD_PREFLIGHT_MARGIN_MB` | int | `512` | Extra safety margin (MiB) required above recorded worker VRAM footprint during `POST /api/runtime/resume` DXGI/Sysman VRAM preflight checks |
| `AILA_DG_WARMUP_PASSES` | int | `1` | DiffusionGemma warmup: number of dummy full-canvas decoder passes run at init (vLLM-style JIT/primitive amortization) |
| `AILA_DG_WARMUP_CANVAS` | int | `0` | DiffusionGemma warmup canvas override: `0` = real canvas length, `>0` = smaller dummy canvas (JIT cost is shape-independent; only compute scales) |
| `AILA_DG_STEP_TIMING` | int | `0` | Print unprofiled per-step buckets: input H2D, decoder/logits total, decoder submission, logits D2H wait, argmax, entropy, gumbel, accept/renoise, host total, softmax submission, soft-embedding GEMM submission, soft-embed D2H wait, and total; no extra profiling synchronization is added |

---

## Chat Formatting

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_CHAT_TEMPLATE` | string | unset | Raw Jinja chat template override. Takes precedence over request/model/built-in template selection when the request does not provide an explicit template override. |
| `AILA_CHAT_TEMPLATE_PATH` | string | unset | Path to a Jinja chat template override file. Used when `AILA_CHAT_TEMPLATE` is unset and the request does not provide an explicit template override. |

Qwen3.5 Hybrid models use Aila's built-in fixed Qwen3.5 template when no explicit override is provided. Request-level `chat_template_kwargs` can set `enable_thinking`, `preserve_thinking`, `auto_disable_thinking_with_tools`, `max_tool_arg_chars`, and `max_tool_response_chars`. Request JSON may also set `reasoning_budget`, `thinking_budget`, or `thinking_budget_tokens`.

---

## KV Cache Quantization

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_KV_QUANT` | bool | `false` | Global KV cache quantization fallback for all model backends |
| `AILA_KV_QUANT_FORMAT` | string | unset (default `fp8`) | KV quantization format string; set `int8` (case-insensitive) for Qwen4Exp INT8 KV (auto-selected above 65,536 context when `--kv-type auto` and unset) |
| `AILA_ASR_KV_QUANT` | bool | inherits global | ASR-specific override; can enable or disable quantization independently |
| `AILA_TTS_KV_QUANT` | bool | inherits global | TTS-specific override; applies to talker and predictor caches |
| `AILA_VLM_KV_QUANT` | bool | inherits global | Qwen3.5 VLM-specific override for full and linear attention caches |

---

## Bitsandbytes 4-bit (AILA_BNB4_*)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_BNB4_FUSED_PREFILL` | int | `-1` (auto) | Prefill GEMM mode (`-1` = auto, `1` = prefer fused NF4 GEMM, `0` = prefer dequant + Aurex GEMM; note `force_dense_xmx_` can still select XMX when enabled). Final dispatch also depends on projection shape, `M` threshold, and blocksize |
| `AILA_Q35_PREFILL_XMX` | bool | `0` | Qwen3.5 prefill fused dense-NF4 GEMM on A770. Defaults to `0` so all NF4 shapes use coalesced N-tiled (`<= 32 MB`) dequantization + Aurex `gemm_bf16` (5x–10x faster on medium/large `M` without WDDM VRAM overflow); set `1` to force fused NF4 GEMM |
| `AILA_BNB4_GEMM_XMX` | bool | unset | Process-wide override for the A770 dense-NF4 XMX GEMM: `1` forces it on, `0` forces it off. Unset follows the per-backend default |

---

## Decode Attention (AILA_ATTN_*)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_ATTN_DECODE_ROWS` | int | `1` | Batched decode (`attention_decode_rows`): `1` enables multi-row exact-partial-merge for eligible `head_dim == 256` rows; contiguous BF16 KV, `head_dim == 128`, window/sink, and mixed-threshold rows dispatch per-row (graph-symmetric paths invoke Aurex SDPA per session). `0` forces per-row dispatch |
| `AILA_ATTN_DECODE_WG` | int | `512` | Decode attention work-group size |
| `AILA_ATTN_DECODE_WINDOW` | int | `0` | Decode attention sliding window size (`0` = full context). Positive values restrict each decode step to recent tokens for significant throughput gains |
| `AILA_ATTN_DECODE_WINDOW_START` | int | `-1` | Enable decode window only after context length exceeds this threshold. Auto = `max(512, window)` when `-1` |
| `AILA_ATTN_DECODE_SINK` | int | `-1` | Number of prefix sink tokens kept with the recent window. Auto = `0` when `-1` |

---

## Qwen3 Dense (AILA_Q3_*)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_Q3_DECODE_GRAPH` | bool | `true` | Compile each Qwen3 Session's single-token decode path into a zero-rebuild native Level Zero `aurex::ExecutableGraph` (dynamic `GraphControl` step/seq_len). Automatically falls back to eager when LoRA, quantized KV, sliding window (`AILA_ATTN_DECODE_WINDOW > 0`), or decode stage profiling is active |

### Attention Window Tuning

For multi-turn chat on Arc A770, a practical starting point:
```
AILA_ATTN_DECODE_WINDOW=128
AILA_ATTN_DECODE_WINDOW_START=512
AILA_ATTN_DECODE_SINK=0
```

Window mode is a quality/speed trade-off. Keep `WINDOW=0` for strict quality parity.

---

## Qwen3.5 Hybrid (AILA_Q35_*)

### Linear Attention

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_Q35_DECODE_GRAPH` | bool | `true` | Compile each Qwen3.5 Hybrid Session's single-token decode path (DeltaNet + Gated Full Attention) into a zero-rebuild native Level Zero `aurex::ExecutableGraph` (dynamic `GraphControl` step/seq_len/conv_head). Automatically falls back to eager when LoRA, quantized KV, sliding window (`AILA_ATTN_DECODE_WINDOW > 0`), MRoPE/vision overrides, host grouped linear, or decode profiling/debug flags are active |
| `AILA_Q35_BATCH_DECODE_GRAPH` | bool | `true` | Enable batched native Level Zero decode graph execution for multi-session Qwen3.5 Hybrid decode when eligible |
| `AILA_Q35_LINEAR_DELTA` | bool | `true` | Qwen3.5 linear attention mode: `1` = GPU DeltaNet recurrent path, `0` = legacy attention fallback (requires `AILA_Q35_ALLOW_UNSUPPORTED_LEGACY_LINEAR`) |
| `AILA_Q35_ALLOW_UNSUPPORTED_LEGACY_LINEAR` | bool | `false` | Allow legacy linear attention path (not recommended) |
| `AILA_Q35_EXPERIMENTAL_GQA_FASTPATH` | bool | `false` | Enable experimental GQA grouped fast path for linear attention |
| `AILA_Q35_EXPERIMENTAL_GROUPED_LINEAR_GPU` | bool | `false` | Run grouped linear attention on GPU (experimental) |
| `AILA_Q35_FORCE_HOST_GROUPED_LINEAR` | bool | `false` | Force host-side grouped linear attention fallback |

### LM Head & Large-Model Memory Management

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_Q35_DIRECT_TIED_LM_HEAD` | bool | `false` | Force direct tied LM head (use embed weight directly instead of transposed copy) |
| `AILA_Q35_HOST_EMBED` | bool | auto | Keep `model.language_model.embed_tokens.weight` on host mmap and gather rows via pinned async H2D instead of VRAM (`auto`: enabled when `hidden_size >= 4096` or `num_hidden_layers >= 48`, e.g. Qwen3.8-27B saves 2425 MB VRAM) |
| `AILA_Q35_LM_HEAD_Q8` | bool | auto | Stream-quantize standalone BF16 `lm_head.weight` to block-64 INT8 (4096-row staging) and execute via Aurex `w8a16` (`auto`: enabled when `hidden_size >= 4096` or `num_hidden_layers >= 48`, cutting 27B head VRAM from 2425 MB to 1288 MB) |
| `AILA_Q35_KV_OFFLOAD` | bool | auto | Offload full-attention KV caches to pinned host memory with a 2-slot double-buffered async prefetch/writeback copy queue (`auto`: enabled when full-GPU KV + runtime scratch + `AILA_Q35_VRAM_RESERVE_MB` exceeds available DXGI/device VRAM) |
| `AILA_Q35_VRAM_RESERVE_MB` | int | `1400` | Deprecated alias (prefer `AILA_VRAM_RESERVE_MB`). Free VRAM headroom (MiB) reserved by the Qwen3.5 auto KV offload budget decision |
| `AILA_Q35_SKIP_VISION` | bool | `false` | Deprecated alias (prefer `AILA_SKIP_VISION`). Skip indexing and loading `model.visual.*` weights on Qwen3.5 Hybrid models (~234 MB VRAM saved for text-only serving) |

### Vision

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_Q35_VISION_THREADS` | int | `0` (auto) | Deprecated alias (prefer `AILA_CPU_THREADS`). CPU threads for vision image preprocessing. Auto = `std::thread::hardware_concurrency()` |
| `AILA_Q35_VISION_SPLIT_QKV_BIAS_FUSED` | int | `0` | Vision split-QKV bias fusion mode (experimental) |
| `AILA_Q35_VISION_LINEAR_BIAS_FUSED` | int | `0` | Vision linear bias fusion mode (experimental) |
| `AILA_Q35_VISION_FC1_GELU_FUSED` | int | `0` | Vision FC1+GELU fusion mode (experimental) |
| `AILA_Q35_VISION_MIN_TOKENS` | int | from config | Minimum vision tokens (override) |
| `AILA_Q35_VISION_MAX_TOKENS` | int | from config | Maximum vision tokens (override) |
| `AILA_Q35_VISION_MIN_PIXELS` | int | from config | Minimum pixels (override) |
| `AILA_Q35_VISION_MAX_PIXELS` | int | from config | Maximum pixels (override) |
| `AILA_Q35_VISION_PATCH` | int | from config | Vision patch size (override) |
| `AILA_Q35_VISION_MERGE` | int | from config | Vision merge size (override) |

### Debug / Prefill

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_Q35_PREFILL_CHUNK` | int | `512` (Qwen3.5; `256` if `hidden_size >= 4096`) / `8192` (Qwen4Exp) | Deprecated alias (prefer `AILA_PREFILL_CHUNK`). Maximum prompt slice length per prefill forward. Caps temporary attention/runtime scratch memory during long prompt or incremental prefill (Qwen3.5 27B-class models default to `256` to preserve 16 GB VRAM headroom; Qwen4Exp defaults to `8192`). Values `<= 0` fall back to the backend default |
| `AILA_Q35_PREFILL_STEP` | int | `64` | Qwen3.5 DeltaNet recurrent-state checkpoint interval used for context rollback; must be positive. Follows `Env > --q35-prefill-step > default` precedence |
| `AILA_Q35_PREFILL_TOKENWISE` | bool | `false` | Tokenwise prefill mode (debug only — feeds tokens one at a time) |

---

## DiffusionGemma

The Aila DiffusionGemma backend does **not** require
`UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS`. It partitions runtime storage so that
no individual Aila allocation exceeds the Level Zero limit.

That Unified Runtime variable is only needed by the separate Python/Transformers
checkpoint reconstruction or reference workflow when it creates allocations
larger than 4 GiB. Do not treat it as an Aila runtime requirement.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_DIFFUSION_STEPS` | int | `min(model config, 25)` | Upper bound on canvas denoising steps (both CPU and GPU sampling paths may early-stop via confidence/stability thresholds unless disabled) |
| `AILA_DG_CONFIDENCE_THRESHOLD` | float | model config | Entropy threshold override for canvas early stopping (`>= 0`; `0.0` disables entropy early stopping; unset uses model config) |
| `AILA_DG_STABILITY_THRESHOLD` | int | model config | Consecutive stable steps override (`> 0`; unset uses model config) |
| `AILA_DG_PARALLEL_CANVASES` | int | model config | Positive integer override for parallel diffusion canvases (unset or `<= 0` uses `cfg.num_parallel_canvases`) |
| `AILA_DG_GPU_SAMPLING` | bool | `0` (false) | Opt-in GPU-resident Gumbel noise generation and canvas token sampling |
| `AILA_DG_GPU_ROUTER` | bool | `1` (true) | GPU-resident MoE router Top-K expert selection and softmax weights calculation |
| `AILA_DG_FUSED_DECODER` | bool | `1` (true) | Enable fused decoder post-attention and post-FFN norm & residual accumulation |
| `AILA_DG_FUSED_GATE_UP` | bool | `0` (false) | Opt-in fused gate+up projection with activation |
| `AILA_DG_FUSED_POST_LOGITS` | bool | `1` (true) | Enable fused post-logits soft-capping, temperature scaling, stats, and argmax |
| `AILA_DG_RELEASE_VISION` | bool | `0` (false) | Deprecated alias (prefer `AILA_SKIP_VISION`). Free DiffusionGemma vision tower weights (`model.encoder.vision_tower` and `model.encoder.embed_vision`) at model load time (text-only mode) to save VRAM for diffusion generation |
| `AILA_DG_MOE_BATCHED` | int | `1` | DiffusionGemma MoE batched-transfer path: single flat gather + one D2H for all expert groups instead of per-group blocking H2D/D2H (`0` restores per-group host path) |
| `AILA_DG_MOE_GPU` | bool | `0` (false) | Opt-in GPU-resident MoE output path (per-expert dequant + Aurex matmul + GPU expert-order bf16 accumulation). Note: when `AILA_DG_MOE_GPU=1` is set alongside `AILA_DG_MOE_BATCHED=1`, the GPU path takes precedence |
| `AILA_DG_MOE_HARNESS` | bool | `0` (false) | Diagnostic harness that runs the host MoE reference alongside the enabled batched/GPU path and logs `abs(float(a)-float(b)) > 0` differences per layer (does not fail exit code; validation/logging only) |
| `AILA_DG_MOE_DIAG` | bool | `0` (false) | Enable diagnostic logging for MoE weights and routing |
| `AILA_DG_MOE_TRACE` | bool | `0` (false) | Detailed trace logging for MoE layer execution |
| `AILA_DG_DEBUG_PROBES` | bool | `0` (false) | Enable expensive host-side finite-value probes in the DiffusionGemma decoder |
| `AILA_DG_DUMP_DIR` | path | empty | Dump DiffusionGemma intermediate tensors and `committed_tokens.bin` for numerical comparison |
| `AILA_DG_TOKEN_DUMP` | path | empty | Dump only the committed int32 token stream; unlike `AILA_DG_DUMP_DIR`, this does not enable intermediate tensor dumps or their synchronization overhead |
| `AILA_DG_DUMP_LAYER` | int | `0` | Layer selected by `AILA_DG_DUMP_DIR` |
| `AILA_DG_DUMP_DECODER` | bool | `0` (false) | Dump decoder/self-conditioning tensors instead of the causal encoder layer |
| `AILA_DG_REUSE_LAYER_SYNC` | bool | `0` (false) | Layer scratch reuse is always active; set `1` to insert a layer-tail queue drain for stale-data diagnosis |
| `AILA_PROFILE_DG` | bool | `0` (false) | Synchronize DiffusionGemma decoder sub-phase boundaries and report projection, attention, dense MLP, router, MoE, and post-processing wall time |

---

## Qwen3.8-Flash-Next (AILA_Q4E_*)

Routed experts are partitioned across two cooperating resident tiers: `Qwen4ExpAdaptiveCache` (default cap: `3,456` GPU slots when non-MTP + Q8 head, `3,360` when non-MTP + BF16 head, `3,072` when MTP is active; actual allocated slots = `min(max_gpu_slots, floor(expert_cache_bytes / slot_bytes) - 2 * staging_slots)`) and `Qwen4ExpHostArena` (Windows large-page host RAM holding the remaining cold experts, `24,576 - num_gpu_slots`). Cold experts are streamed directly from the host arena via a dedicated in-order `copy_q_`. Each expert slot holds compact packed NF4 `gate_up` + `down` matrices plus nested `u8` absmax codes (2,534,400 bytes/expert).

### Expert Residency & Staging

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_Q4E_EXPERT_CACHE_MB` | int | `0` (auto) | GPU expert slot pool budget. Auto = device memory minus static weights, session KV/recurrent state for `max_seq_len`, and `AILA_Q4E_VRAM_RESERVE_MB` (floored at 1024 MB). |
| `AILA_Q4E_VRAM_RESERVE_MB` | int | `1050` (DFlash 2 auto: `1320`/`1620` NF4, `1450`/`1750` MLX5/6, `1550`/`1850` MLX8, `1800`/`2100` BF16) | Deprecated alias (prefer `AILA_VRAM_RESERVE_MB`). Headroom kept free by the auto cache size for runtime buffers, scratchpad, and display (~1.0–1.5 GB free VRAM at peak 8K prefill). When `AILA_DFLASH2_MODEL` is set and `AILA_VRAM_RESERVE_MB` / `AILA_Q4E_VRAM_RESERVE_MB` is unset, CLI/Server raise this automatically to account for DFlash 2 weights + scratch (`1320` NF4 / `1620` NF4 + GPU codebooks, `1450` `mlx5`/`mlx6` / `1750` `mlx5`/`mlx6` + GPU codebooks, `1550` `mlx8` / `1850` `mlx8` + GPU codebooks, `1800` BF16 / `2100` BF16 + GPU codebooks). |
| `AILA_Q4E_VRAM_RESERVE_TAIL_ONLY` | bool | `0` | When `1` in pipeline-parallel (`PP`) mode, apply the elevated `AILA_VRAM_RESERVE_MB` only on the last PP stage (which hosts DFlash 2) while earlier stages keep the base `1050` MiB reserve (auto-set to `1` by CLI/Server when DFlash 2 auto-reserves VRAM). |
| `AILA_Q4E_SKIP_VISION` | bool | `false` | Deprecated alias (prefer `AILA_SKIP_VISION`). Skip indexing and loading `model.visual.*` weights on Qwen4Exp models (~230 MB VRAM saved for text-only serving). |
| `AILA_Q4E_VISION_TEXT_REPLAY` | bool | `false` | Experimental single-session Qwen4Exp text decode after images. Set to `1` before starting the worker to allow L0 replay and synchronized MTP or DFlash 2 verification once the entire four-token QSA block is past the explicit MRoPE prompt. Requires Aurex with `AUREX_HAS_QSA_ROPE_DELTA`. Older builds keep the reference path. Multi-session batch replay and multi-GPU pipeline DFlash 2 remain excluded for image prompts. |
| `AILA_Q4E_MAX_GPU_SLOTS` | int | single-GPU: `3456`/`3360`/`3072`; PP: `stage_experts` | Upper bound on resident GPU expert slots (`num_gpu_slots = min(stage_experts, max_gpu_slots, floor(expert_cache_bytes / slot_bytes) - 2 * staging_slots)`). In PP mode, each stage uses its admitted VRAM budget (with a `768 MiB` prefill safety headroom for `>= 512`-expert models) rather than the single-GPU cap. |
| `AILA_Q4E_HOST_ARENA_PINNED` | bool | `0` (Windows) / `1` (Linux) | Allocate `Qwen4ExpHostArena` via pinned host USM (`1`) instead of large pages (`0`: Windows `MEM_LARGE_PAGES` or Linux `MAP_HUGETLB` 2 MiB huge pages). |
| `AILA_Q4E_LM_HEAD_Q8` | bool | `1` | Quantize the LM head to block-64 INT8 at load, saving ~50% static VRAM and halving decode LM-head memory traffic. |
| `AILA_Q4E_LM_HEAD_NF4` | bool | `0` | Opt-in block-64 NF4 LM head quantization (`Aurex::quantize_bf16_to_nf4_64`), saving an extra ~242 MB static VRAM on `Qwen4-35B-A3B` and cutting decode `lm_head` latency further (takes precedence over `AILA_Q4E_LM_HEAD_Q8` when set to `1`). |
| `AILA_Q4E_HC_W8A16` | bool | `1` | Quantize Hyper-Connection `down`/`up` projection weights to block-64 INT8 (`W8A16`), halving HC decode bandwidth (`hc_decode_*_w8a16_bf16`), routing large-M prefill through Aurex XMX GEMM (`41.4 TFLOPs`), and reclaiming ~314 MB static VRAM on `Qwen4-35B-A3B`. |
| `AILA_Q4E_HOTSET_PROFILE` | path | empty | Path to a pre-collected Qwen4Exp hotset routing profile (`AILA_Q4E_HOTSET` v1 format) used to seed initial GPU-resident expert rankings at model load. |
| `AILA_Q4E_HOTSET_EXPORT` | path | empty | Collect full 48x512 routing counts during a run and write a legacy `AILA_Q4E_HOTSET` profile at clean shutdown (warmup is skipped while export is enabled so calibration counts stay clean). In PP mode the head backend merges every follower stage's decode/prefill/unique counts via `Qwen4ExpHotsetPolicy::MergeFrom()` before the single `Save()` and disables follower exports, so Stage 1 teardown cannot overwrite Stage 0's layers. |
| `AILA_Q4E_HOTSET` | format magic | `AILA_Q4E_HOTSET` | File-format header magic (`AILA_Q4E_HOTSET 1`) written by `AILA_Q4E_HOTSET_EXPORT` and validated by `Qwen4ExpHotsetPolicy::Load` when loading `AILA_Q4E_HOTSET_PROFILE` (format identifier, not a standalone runtime environment variable). |
| `AILA_Q4E_MTP_DRAFT_SLOTS` | int | `num_experts` (`<=256`) / `64` (`>256`) | Resident GPU expert slot count for `Qwen4ExpMtpDraft` (defaults to full `256` GPU-resident draft experts on `Qwen4-35B-A3B`, `64` on 512-expert models). On PP=2 Qwen3.8-Flash-Next, `512` enables `TryStepL0()` and cuts `draft_ms` by ~33% (5.0 -> 2.8 ms) with ~+4-5% steady decode, but it consumes 448 Stage 1 expert slots (`3382 -> 2934`) and slows `verify_ms` by ~10-16%; default remains `64` and `512` is opt-in. |
| `AILA_Q4E_MTP_L0_DRAFT` | bool | `1` | Execute single-token `Qwen4ExpMtpDraft::Step` via a closed native Level Zero Regular Command List with fused `append_argmax_margin_rows_bf16_l0` (across all greedy unbanned widths `2..4`) and async L0 `kvOnly` tail slots (`0..2`) on `ze_compute_queue()`. Supports both full-resident (`num_slots == num_experts`, zero-sync fast path) and partial-slot hybrid execution (`num_slots < num_experts`, e.g., default `64/512` on Qwen3.8-Flash-Next, overlapping GPU resident/shared experts with CPU cold experts via `ev_route`/`ev_cpu_done`). |
| `AILA_Q4E_MTP_L0_COPY_CAPTURE` | bool | `1` | Execute MTP recurrent checkpoint capture (`linear_state`, `linear_conv_state`, `ple_conv`) via a static native Level Zero Regular Command List on the dedicated Main Copy Engine (`ordinal 1`), overlapping `draft_cl` on `ordinal 0` in hardware. |
| `AILA_Q4E_MTP_L0_ROLLBACK` | bool | `1` | Execute MTP rejected-window rollback (`linear_conv` restore + pipelined 30/36-layer ESIMD GDN 1/2/3-step replay + PLE row restore) via a cached native Level Zero Regular Command List on `ze_compute_queue()`. |
| `AILA_Q4E_STAGING_SLOTS` | int | `16` | Number of expert slots per GPU staging bank (2 banks by default). |
| `AILA_Q4E_TWO_CHAT_CACHE` | bool | `0` | Set to `1` on AilaServer with `--backend qwen4exp_nf4 --sessions 1 --reuse-sessions 1` to retain up to two sessions. Short side requests can use a separate slot while the long chat stays cached. HTTP admission and decode remain single-stream. See `/health` fields `max_sessions` and `prefix_cache.capacity`. Both sessions consume memory. Existing KV streaming defaults for multiple sessions apply, and explicit KV settings take precedence. Cache locks, allocation limits and eviction still apply. Restart with `0` to revert. |
| `AILA_Q4E_KV_STREAM` | bool | `auto` (`1` when BF16 `>=64K` or INT8 `>=128K`, and resident slot pool < logical blocks) | Enable QSA KV streaming: keeps authoritative full-context K/V (and INT8 scales) in pinned host USM while holding a bounded VRAM slot pool with device-side CLOCK eviction and `indexer_compressed_k` in VRAM. Auto-decided in `SessionMemory` when unset (independent of INT8 KV auto-selection which triggers at `>65536` under `--kv-type auto`). |
| `AILA_Q4E_KV_RESIDENT_TOKENS` | int | `auto` (`16384` fallback, tiers `8208/16384/32768/65536`) | Number of logical KV tokens kept in the VRAM slot pool per full-attention layer when `AILA_Q4E_KV_STREAM=1` (minimum `8208` = `2052` 4-token blocks). When unset, load-time DXGI headroom selects the largest fitting tier. |
| `AILA_Q4E_KV_HOST_SEGMENT_TOKENS` | int | `16384` | Tokens per pinned host USM KV segment when `AILA_Q4E_KV_STREAM=1` (clamped to `[4096, capacity]`, auto-scaled so segment count <= `16`). Segments are allocated lazily as context grows instead of pinning full `capacity` upfront. |
| `AILA_Q4E_IDLE_SESSION_OFFLOAD` | bool | `auto` (`true` when `max_seq_len >= 4096`) | Automatically suspend excess idle (unleased) `Qwen4Exp` sessions and their MTP draft state from GPU VRAM to host RAM whenever GPU-resident sessions would exceed the admitted residency budget (`AILA_Q4E_RESIDENT_SESSIONS`, default `1` under `--sessions 1` / `AILA_Q4E_TWO_CHAT_CACHE=1`), preserving 100% prefix cache in host memory. |
| `AILA_Q4E_RESIDENT_SESSIONS` | int | `auto` (`1` for `--sessions 1` or `AILA_Q4E_TWO_CHAT_CACHE=1`, otherwise `--sessions` clamped to VRAM headroom) | Number of `Qwen4Exp` sessions to keep simultaneously resident in GPU VRAM. Reserves session state VRAM upfront before sizing `ExpertCache` and KV auto-tiering, preventing VRAM oversubscription and `SessionOffload` suspend/resume thrashing under `--sessions > 1`. Set `1` to maximize GPU expert slots and offload idle peers. |
| `AILA_Q4E_DXGI_BUDGET` | bool | `true` | Query live local VRAM budget & usage (`DXGI LocalBudget - OtherProcessUsage` on Windows; Level Zero Sysman `zesMemoryGetState` on Linux) at load so `ExpertCache` and auto-tiered KV resident slots adapt to real available VRAM. |
| `AILA_Q4E_AUTO_DECODE_TRIM` | bool | `true` | Automatically trim `phase_scratch` back to `64` rows at the end of prefill (`TrimDecodeRuntimeBuffers`) when live available VRAM (Windows DXGI / Linux Sysman) drops below `AILA_Q4E_DECODE_TRIM_TRIGGER_MB`. |
| `AILA_Q4E_DECODE_TRIM_TRIGGER_MB` | int | `2048` | Live available VRAM threshold (MiB) below which `AILA_Q4E_AUTO_DECODE_TRIM` releases large prefill workspace before decode. |
| `AILA_Q4E_DECODE_TRIM_CAP` | int | `0` | Explicit post-prefill workspace trim capacity (`0` = automatic DXGI trigger only, `>=64` = always trim to this row capacity). |
| `AILA_Q4E_MTP_BATCH_CATCHUP` | bool | `true` | Batch MTP draft prefill catch-up (`Qwen4ExpMtpDraft::StepBatchKvOnly`) instead of stepping token-by-token inside `AfterForward`. |
| `AILA_Q4E_DIRECT_STAGE_NO_HOST_WAIT` | bool | `true` | Skip host-side `staging_copy_.wait_and_throw()` when staging directly from `Qwen4ExpHostArena` onto the in-order `copy_q_`. |
| `AILA_Q4E_STAGE_DEQUANT_FENCE` | bool | `true` | Release each prefill staging bank as soon as `submit_dequant` completes instead of waiting for `submit_scatter`. |

### Prefill & Decode Kernels / State

> Prompt prefill chunk size is controlled by `AILA_PREFILL_CHUNK` (default `8192` on Qwen4Exp; see [Global Resources (Standard Tier)](#global-resources-standard-tier)).

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_Q4E_PREFILL_XMX` | bool | `1` | Enable XMX / Aurex GEMM paths for dense NF4 prefill projections. |
| `AILA_BNB4_ONEDNN_MIN_M` | int | `128` | Legacy variable name (kept for compatibility): minimum sequence length `M` at which dense NF4 projections route to vectorized `dequantize_weight` + Aurex GEMM. |
| `AILA_Q4E_DIRECT_PREFILL_IO` | bool | `1` | Read/write prefill projection inputs and outputs directly without intermediate scratch copies. |
| `AILA_Q4E_PHASE_SCRATCH` | bool | `1` | Share one phase-multiplexed device buffer across non-overlapping attention, GDN (`raw`), and MoE (`moe_down_acc`) prefill tensors. |
| `AILA_Q4E_PREFILL_EXPERT_XMX` | bool | `1` | Use batched Aurex grouped GEMM/SwiGLU (`MoeExpertXmx`) for prefill MoE chunks (`count >= AILA_Q4E_PREFILL_EXPERT_XMX_GATE_ROWS`, default `256`; adaptive band `MIN_M = 64` for `count < 4096` and `192` for `count >= 4096`). |
| `AILA_Q4E_PREFILL_EXPERT_XMX_GATE_ROWS` | int | `256` | Minimum prefill token count (`count >= N`) required to route MoE prefill through the bucketed `MoeExpertXmx` grouped GEMM path. |
| `AILA_Q4E_PREFILL_EXPERT_XMX_COMPACT` | bool | `1` | Zero-padding compact grouped MoE prefill dispatch (`submit_gather_compact` / `submit_scatter_compact` with variable per-expert row offsets directly into Aurex `GroupedSwigluGemmLargeBf16Kernel` and `grouped_gemm_bf16_large_body`). |
| `AILA_Q4E_CPU_OVERLAP` | bool | `true` | Enable CPU/GPU heterogeneous decode MoE execution: GPU computes resident hot experts while the physical-core-pinned CPU pool computes cold experts from `Qwen4ExpHostArena`. |
| `AILA_Q4E_CPU_POOL_PIN` | bool | `true` | Deprecated alias (prefer `AILA_CPU_POOL_PIN`). Pin host decode thread to Core `base+0`, PLE worker to Core `base+1`, `CpuWorker` to Core `base+2`, and `CpuTilePool` workers to Cores `base+3..base+count-1` (via `SetThreadGroupAffinity` on Windows and P-core-first `pthread_setaffinity_np` on Linux). |
| `AILA_Q4E_CPU_CORE_BASE` | int | `0` (unset) | Deprecated alias (prefer `AILA_CPU_CORE_BASE`). Starting physical core index for this worker's CPU affinity partition. In multi-worker DP/PD mode (`numWorkers > 1`, host physical cores `>= numWorkers * 4`), `AilaServer` automatically injects disjoint slices per worker unless explicitly overridden. |
| `AILA_Q4E_CPU_CORE_COUNT` | int | `0` (all cores) | Deprecated alias (prefer `AILA_CPU_CORE_COUNT`). Number of contiguous physical cores assigned to this worker's partition (auto-sized by `AilaServer` in multi-worker DP/PD mode, e.g., `[0,8)` and `[8,16)` on a 16-core host, and also bounds `CpuTilePool` / PD copy worker counts). |
| `AILA_Q4E_CPU_POOL_SPIN_US` | int | `500` | Deprecated alias (prefer `AILA_CPU_POOL_SPIN_US`). Spin duration in microseconds before `CpuTilePool` workers sleep on `workCv_` (lowered from `20000` to cut decode CPU load/thermals ~60% while keeping 96–98% peak throughput). |
| `AILA_Q4E_CPU_HANDOFF_SPIN_US` | int | `500` | Spin duration in microseconds for `CpuWorker` job handoff before `condition_variable::wait` (lowered from `20000` alongside `AILA_CPU_POOL_SPIN_US`). |
| `AILA_Q4E_CPU_RESULT_HOST_READ` | bool | `true` | Read CPU cold-expert down outputs directly from pinned host USM inside `moe_ordered_accumulate_cpu_host_rows` with by-value route weights. |
| `AILA_Q4E_MOE_COPY_VIA_COPYQ` | bool | `true` | Route CPU-complement host copies through the dedicated in-order copy queue. |
| `AILA_Q4E_CPU_THREADS` | int | `clamp(cores / 2, 1, 8)` | Deprecated alias (prefer `AILA_CPU_THREADS`). Number of `CpuTilePool` worker threads (`8` on an 18-core host, configurable via `--cpu-threads 1..18` on `Aila.exe` / `AilaServer.exe`). `PinCurrentThreadToNonWorkerCores()` automatically tracks this count. Tuning note (Arc A770 + Qwen4-35B-A3B BNB NF4 + DFlash 2 on 6P/12T i5-11400): `3` (default) measured 142–143 tok/s, `4` reached 153–154 tok/s (+7.7%), `6` measured ~143 tok/s, and `5/7/8` dropped to ~50–66 tok/s due to core-pinning contention; on `<=12`-thread CPUs try `4`. |
| `AILA_Q4E_CPU_MAX_EXPERTS` | int | `10` | Maximum number of cold experts per token offloaded to the CPU overlap pool before remaining experts fall back to GPU staging. |
| `AILA_Q4E_CPU_MAX_TOKENS` | int | `4` | Maximum token batch size eligible for CPU cold-expert overlap execution. |
| `AILA_Q4E_CPU_POOL_CLAIM` | int | `1` | Number of tiles claimed per atomic fetch in `CpuTilePool::Consume`. |
| `AILA_Q4E_DECODE_DEFER_CPU_JOIN` | bool | `1` | Defer `JoinResidentCold` / `FinishResidentCpuRead` from layer `L` to layer `L+1` after `router_softmax_topk_device(L+1)` submission (requires `UR_L0_BATCH_SIZE >= 32`; `Context` / `EnvUtils` automatically sets `UR_L0_BATCH_SIZE=64`, `UR_L0_USE_COPY_ENGINE=1`, `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`, and `SYCL_CACHE_PERSISTENT=0` before SYCL init). |
| `AILA_Q4E_ADAPTIVE_SWAP_FREQ` | int | `8` | Decode token interval for online hot-expert promotion into `Qwen4ExpAdaptiveCache`. |
| `AILA_Q4E_MAX_SWAPS` | int | `4` | Maximum expert swaps executed per swap interval. |
| `AILA_Q4E_MAX_SWAPS_PER_LAYER` | int | `2` | Maximum expert swaps allowed in a single layer per swap interval. |
| `AILA_Q4E_ADAPTIVE_SWAP_MIN_POS` | int | `48` | Minimum sequence position before online decode expert swaps begin. |
| `AILA_Q4E_ADAPTIVE_SWAP_DECAY` | bool | `1` | Multiply `Qwen4ExpAdaptiveCache` routing usage counters by `0.50` at end-of-prefill and `0.85` after each swap interval. |
| `AILA_Q4E_VERIFY_LINEAR_REUSE` | int | `3` | Multi-row NF4 weight-reuse level for Qwen4Exp verification windows (`0` = off / per-row weight reads, `>0` = enable 2..4-row weight reuse). |
| `AILA_Q4E_MTP_DRAFT` | bool | `0` | Enable built-in Qwen4Exp MTP speculative draft model loading and execution (`--mtp on` on CLI). Strictly disabled whenever `AILA_DFLASH2_MODEL` is set (`MTP = 0.0 MB`). |
| `AILA_Q4E_SERVER_MTP` | bool | `0` | Enable speculative MTP draft/verify runtime on `LoadedModel::LoadQwen4ExpNf4` (also enabled when `AILA_Q4E_MTP_DRAFT=1`). Strictly disabled whenever `AILA_DFLASH2_MODEL` is set (`MTP = 0.0 MB`). |
| `AILA_Q4E_MTP_WIDTH` | int | `2` | Maximum MTP speculative window width (`2..4`). |
| `AILA_Q4E_MTP_PROMPT_LOOKUP` | bool | `0` | Extend MTP windows past `AILA_Q4E_MTP_WIDTH` up to `4` tokens with text copied from an earlier occurrence of the current ending in the same session (at least `5` matching tokens; from `12` on, the copy also replaces the model's own drafts). Helps when the output repeats text already in the session, such as rewriting a file. Every copied token is still verified by the target model. |
| `AILA_Q4E_MTP_MARGIN_TH1` | float | `-1` (off) | Draft step-1 top-2 logit margin threshold (`> 0` to enable). If `margin1 < threshold`, the window stops drafting at `width = 2` instead of advancing to `d = 2`. |
| `AILA_Q4E_MTP_MARGIN_TH2` | float | `-1` (off) | Draft step-2 top-2 logit margin threshold (`> 0` to enable). If `margin2 < threshold`, a `width = 4` window stops drafting at `width = 3`. |
| `AILA_Q4E_MTP_VERIFY_MARGIN_TH2` | float | `-1` (off) | Post-draft verify-width gate for `width = 3` (`> 0` to enable). If `margin2 < threshold`, drops the 3rd column before `ForwardImpl` and verifies `width = 2`. |
| `AILA_Q4E_MTP_VERIFY_MARGIN_TH3` | float | `-1` (off) | Post-draft verify-width gate for `width = 4` (`> 0` to enable). If `margin3 < threshold`, drops the 4th column before `ForwardImpl` and verifies `width = 3`. |
| `AILA_Q4E_MTP_MAX_CONTEXT` | int | `262144` | Maximum sequence context length tracked by `Qwen4ExpMtpRuntime` before gracefully falling back to standard T1 decode. Above `16384` tokens, the draft layer automatically uses 16K-token streamed KV (matching INT8/BF16 target precision) + 2-block ring `indexer_k_tail_only` (~32.6 MB VRAM at 262K INT8). |
| `AILA_Q4E_CPU_COMPLETION_SINGLE_PASS` | bool | `true` | Fuse CPU cold-expert `gate_up`, inline `h` quantization, and completion-ordered `down` tiles into a single `CpuTilePool::ParallelFor` pass per layer. |
| `AILA_Q4E_DECODE_STRIDE_SNAPSHOT` | bool | `false` | Capture periodic `AILA_Q4E_PREFILL_STEP` recurrent snapshots during unforced single-token decode steps (off by default to avoid 64-token D2H stalls and preserve prompt checkpoints). |
| `AILA_Q4E_PREFILL_STEP` | int | `64` | Qwen4Exp recurrent-state checkpoint stride during prefill (and decode when `AILA_Q4E_DECODE_STRIDE_SNAPSHOT=1`). |
| `AILA_Q4E_RUNTIME_MIN_CAP` | int | `0` | Minimum pre-allocated runtime scratch row capacity at model load (`0` = lazy growth). Leave at `0` on 16 GB GPUs; pre-allocating large scratch buffers at load can trigger WDDM eviction stalls. |

---

## DFlash 2 Speculative Decoding (`AILA_DFLASH2_*`)

Opt-in external block-parallel speculative drafter for `Qwen4Exp` (`Qwen4-35B-A3B`, `B=8`), `Qwen35Hybrid` (`Qwen3.5-4B`, `B=16`), and `MuseGlimmer` (`Muse-Glimmer-1.5-30B`, `B=16`). See [`docs/models/Qwen4Exp_A770.md`](../models/Qwen4Exp_A770.md) and [`docs/models/MuseGlimmer_A770.md`](../models/MuseGlimmer_A770.md) for architecture and A770 benchmark details.

> **Mutual Exclusion with Built-In MTP**: Whenever `AILA_DFLASH2_MODEL` is non-empty, built-in `Qwen4Exp` MTP (`AILA_Q4E_MTP_DRAFT` / `AILA_Q4E_SERVER_MTP`) is strictly disabled in both VRAM admission (`MTP = 0.0 MB`) and runtime loading so DFlash 2 owns the speculative VRAM budget.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_DFLASH2_MODEL` | directory path | `""` | Path to a DFlash 2 drafter checkpoint directory (`config.json` + `model.safetensors`). Enables opt-in DFlash 2 speculative decoding on text-only requests for **both greedy and lossless speculative sampling** (`temperature > 0`, `top_p`, `top_k <= 64`, `seed`), with multi-turn snapshot/suspend/resume parity (penalties, `top_k > 64`, `AILA_DEVICE_SAMPLING=0`, and vision requests automatically fall back to standard single-token decode; standalone CLI also requires `thinking_budget <= 0`). CLI/Server flag: `--dflash2-model <path>`. |
| `AILA_DFLASH2_QUANT` | string | `"nf4"` | Online drafter weight quantization mode: `nf4`/`q2` (default — 5-layer backbone + `fc` quantized to NF4 `gs=64` with compact BF16 absmax scales; `conv`/`selector`/norms stay BF16, saving `359.8 MB` on Qwen4 and `725.2 MB` on Qwen3.5), `bf16`/`q0` (full BF16), `q1` (NF4 backbone only), `q3` (NF4 all linear including conv/selector), `mlx2`/`mlx3`/`mlx4`/`mlx5`/`mlx6`/`mlx8` (online MLX affine `gs=64` on backbone + `fc`), `mlx4-all` (MLX 4-bit affine on all linear layers including conv/selector). CLI/Server flag: `--dflash2-quant <mode>`. |
| `AILA_DFLASH2_GPU_CODEBOOKS` | bool | `0` | Keep DFlash 2 predecessor/successor selector codebooks (`~242.5 MB`) in GPU VRAM (`1`) instead of host mmap (`0`, default). In multi-GPU pipeline-parallel (`PP`) mode, `AilaServer` auto-enables `AILA_DFLASH2_GPU_CODEBOOKS=1` when unset to use tail-stage VRAM headroom. CLI/Server flag: `--dflash2-gpu-codebooks` / `--no-dflash2-gpu-codebooks`. |
| `AILA_DFLASH2_L0_DRAFT` | bool | `1` | Run the entire 5-layer Draft + single-pass 7/8-row ESIMD W8A16 LM Head + Row Top-K + Selector hidden projection inside one persistent native Level Zero Command List (`1`, default) vs. eager SYCL (`0`, debug/parity fallback). |
| `AILA_DFLASH2_L0_CTX` | bool | `1` | Execute `DFlash2DraftModel::TryAppendTargetContextL0` (`UpdateContext` target hidden projection + draft KV append) inside a native Level Zero Command List (`1`, default) vs. eager SYCL (`0`). |
| `AILA_DFLASH2_L0_COPY_CAPTURE` | bool | `1` | Capture `Qwen4Exp` GDN + PLE + 262K `indexer_k_tail_only` rollback checkpoints asynchronously on the dedicated Level Zero Copy Engine overlapped with Drafter compute (`1`, default). |
| `AILA_DFLASH2_L0_ROLLBACK` | bool | `1` | Execute `Qwen4Exp` rejected-row rollback (GDN replay + PLE restore + `q4_indexer_k_tail_ckpt_` restore) via cached native Level Zero Command Lists (`1`, default) vs. eager SYCL (`0`). |
| `AILA_DFLASH2_NF4_GEMM` | bool | `0` | Force NF4 GEMM path instead of GEMV for DFlash 2 NF4 linear layers (`0` = use GEMV for `rows <= 8`). |
| `AILA_DFLASH2_SWAP_INTERVAL` | int | `32` | Minimum sequence-position interval (tokens) between deferred `Qwen4Exp` adaptive MoE hot-expert swaps during DFlash 2 decoding (`0` disables swaps while DFlash 2 is active). |
| `AILA_DFLASH2_ADAPTIVE_CHUNK` | int | `1` | Confidence-gated adaptive verification chunk width on `Qwen4Exp` (`1` = dynamically shrink uncertain verify chunks from `4 -> 2` or `4 -> 3` rows using draft margins/probabilities; `0` = fixed 4-row chunks). |
| `AILA_DFLASH2_ADAPTIVE_CHUNK3` | int | `1` | Enable shrinking uncertain `4`-row verification chunks to `3` rows when `chunk == 4` and the 3rd-token confidence is below threshold (`1`, default). |
| `AILA_DFLASH2_CHUNK2_M0` | float | `2.0` (`2.8` if GPU residency `<55%`) | Primary Top-1/Top-2 greedy draft logit margin threshold for shrinking a verification chunk to `2` rows when `margin[off] < M0`. Auto-tightens to `2.8` when unset and GPU expert residency is `< 55%`. |
| `AILA_DFLASH2_CHUNK2_M1` | float | `1.5` (`2.1` if GPU residency `<55%`) | Secondary greedy draft logit margin threshold: shrinks to `2` rows when `margin[off] < 2 * M0` and `margin[off + 1] < M1`. Auto-tightens to `2.1` at `< 55%` residency. |
| `AILA_DFLASH2_CHUNK3_M2` | float | `1.5` (`2.1` if GPU residency `<55%`) | Greedy 3rd-token draft logit margin threshold: shrinks a `4`-row chunk to `3` rows when `margin[off + 2] < M2`. Auto-tightens to `2.1` at `< 55%` residency. |
| `AILA_DFLASH2_SAMPLE_CHUNK2_Q0` | float | `0.55` (`0.70` if GPU residency `<55%`) | Speculative-sampling primary draft probability threshold for shrinking a verification chunk to `2` rows when `q0 < Q0`. Auto-tightens to `0.70` at `< 55%` residency. |
| `AILA_DFLASH2_SAMPLE_CHUNK2_Q01` | float | `0.30` (`0.45` if GPU residency `<55%`) | Speculative-sampling joint two-token draft probability threshold for shrinking to `2` rows when `q0 * q1 < Q01`. Auto-tightens to `0.45` at `< 55%` residency. |
| `AILA_DFLASH2_SAMPLE_CHUNK3_Q012` | float | `0.25` (`0.40` if GPU residency `<55%`) | Speculative-sampling joint three-token draft probability threshold for shrinking a `4`-row chunk to `3` rows when `q0 * q1 * q2 < Q012`. Auto-tightens to `0.40` at `< 55%` residency. |
| `AILA_DFLASH2_LOG_MARGINS` | bool | `0` | Diagnostic flag: log per-step `accept_len` and proposal Top-1/Top-2 draft margins/probabilities (`[DF2Margin]`). |
| `AILA_DFLASH2_FRACQ4_BF16_SCALES` | bool | `1` | Store native `group_size=256` `fractional_q4` MLX4 drafter scales/biases as BF16 (`1`, default; `conv_proj` is quantized to 4-bit MLX `g64`, reducing drafter VRAM to `~1320.2 MB` on Muse-Glimmer-1.5 INT4 assistant) instead of F32 (`0`). |
| `AILA_Q4E_PREFILL_EXPERT_XMX_MIN_M` | int | `192` | Minimum padded band height `M` for prefill expert XMX batched GEMMs. |
| `AILA_Q4E_PREFILL_EXPERT_XMX_MAX_M` | int | `256` | Maximum band height for `count >= 1024` prefills: hot experts are split into `<= MAX_M` bands and the resulting `M` is rounded up to a 64-row multiple (`M in {64,128,192,256}`) for batched Aurex XMX GEMM dispatch. Requires the bucketed route (`AILA_Q4E_XMX_BUCKET_ROUTE`). |
| `AILA_Q4E_VERIFY_CPU_COLD` | bool | `true` | Serve a 2..4-row verification window's cold experts through the same arena CPU batch path as `count == 1` decode, one row at a time and capped by `AILA_Q4E_CPU_MAX_EXPERTS`. |
| `AILA_Q4E_VERIFY_CPU_BATCH` | bool | `true` | Run the whole 2..4-row verification window's cold experts as ONE `CpuWorker` job (one join per window) via `StartArenaColdRows` / `JoinArenaColdRowsRow`. |
| `AILA_Q4E_VERIFY_CPU_MERGE` | bool | `true` | Group identical `(row, expert)` CPU tasks of a batched verification window into one tile-pool group instead of recomputing per row. |
| `AILA_Q4E_VERIFY_DECODE_KERNELS` | bool | `true` | Route a 2..4-row verification window's dense, shared-expert and PLE projections through `ForwardDecodeRows` and the two-launch fused hyper-connection, while the LM head keeps its single-launch multi-row kernel (`AILA_Q4E_VERIFY_SMALL_ROWS` still takes precedence and also switches the LM head and QSA indexer to per-row GEMVs). |
| `AILA_Q4E_VERIFY_DECODE_ATTN` | bool | `true` | Multi-row verification windows use the single-row decode attention kernels per query row (or the fused 2-row pair kernel) instead of the multi-row prefill attention. |
| `AILA_Q4E_VERIFY_ATTN_PAIR` | bool | `true` | With `AILA_Q4E_VERIFY_DECODE_ATTN`, a 2-row window at `start_pos + 1 >= 1024` runs the fused `q4e_attention_decode_pair` kernel. |
| `AILA_Q4E_VERIFY_DECODE_PREPARE` | bool | `true` | Replace the 6-launch `split_qgkv + head_rms_norm` sequence on 2..4-row verification windows with two fused `ops::decode_prepare_qgkv_packed_partial` calls. |
| `AILA_Q4E_PLE_PREFETCH` | bool | `1` | Enable batched OS page prefetch (`PrefetchVirtualMemory` on Windows, `process_madvise`/`madvise(MADV_WILLNEED)` on Linux) for file-backed PLE N-gram shards (automatically skipped when `AILA_Q4E_PLE_HOST_RAM=1`). |
| `AILA_Q4E_PLE_PREFETCH_MIN` | int | `1` | Minimum token count at which `Qwen4ExpPle::prefetch_gather_pages` issues batched page prefetch (`PrefetchVirtualMemory` on Windows, `process_madvise`/`madvise(MADV_WILLNEED)` on Linux) over per-head PLE NF4 weight/absmax ranges (automatically skipped when `AILA_Q4E_PLE_HOST_RAM=1`). |
| `AILA_Q4E_PLE_HOST_RAM` | bool | `0` | Opt-in host-RAM offload for the 128 PLE N-gram lookup shards (`--ple-host-ram` / `--no-ple-host-ram` on `Aila.exe` / `AilaServer.exe`, ~11.92 GiB on `Qwen4-35B-A3B`). Requires `>= 4 GiB` remaining physical RAM headroom after `Qwen4ExpHostArena` allocation (skipped when attaching an existing ready Windows shared arena); when active, eliminates all PLE SSD demand faults and unmaps the PLE SafeTensors shards immediately after load. On Windows, DP/PD workers share a single read-only copy by default (`AILA_Q4E_PLE_SHM=1`); on non-Windows platforms each worker allocates its own private copy. |
| `AILA_Q4E_PLE_SHM` | bool | `1` | Windows only: share the `--ple-host-ram` N-gram table across `AilaWorker.exe` processes via a named read-only shared memory mapping (`Local\AilaPleArena_<fingerprint>`), avoiding duplicate `11.92 GiB` allocations in DP/PD/multi-GPU modes. Set `0` to fall back to private `VirtualAlloc` per worker. |
| `AILA_Q4E_PLE_SHM_KEY` | string | *(empty)* | Optional isolation salt hashed into the Windows `Local\AilaPleArena_<fingerprint>` shared memory object name alongside model layout and shard samples. |
| `AILA_Q4E_XMX_BUCKET_ROUTE` | bool | `true` | Bucket `(token, rank)` by expert once per layer in `O(count * top_k)` instead of rescanning routes per chunk. |
| `AILA_Q4E_XMX_SINGLE_PLAN_COPY` | bool | `true` | Pack each XMX chunk's `bases + tokens + ranks + slots` into a disjoint slice of pinned host USM and upload in a single `memcpy`. |
| `AILA_Q4E_GDN_CHUNK_MODE` | int | `1` | GDN prefill mode: `0` = recurrent, `1` = fused FP32 `chunk_scan` (`T = 16`). |
| `AILA_Q4E_GDN_XMX_SCAN` | bool | `1` | Route long non-interior-checkpoint GDN prefill (`length >= 512 && !interior`) to Aurex XMX-assisted `gdn_chunk_scan_xmx_f32` (keeps FP32 state/Gram/WY solve while accelerating `K*S`, `Q*S`, and `S += K^T*D` with `dpas<8,8,float>`). |
| `AILA_QSA_PREFILL_XMX` | bool | `1` | Enable Aurex ESIMD XMX QSA sparse prefill attention (`sdpa_prefill_qsa_d256_bf16`, `dpas<8,GTile,float>`, BF16 & INT8 KV + fused Sigmoid gate). Set `0` to fall back to SYCL Mode `AILA_QSA_HEADS_PER_WG`. |
| `AILA_QSA_HEADS_PER_WG` | int | `25` | QSA prefill attention kernel mode (`25` = 4 Q heads in registers + `vec4` KV loads + 1 barrier per 4-token block; `2` = 2-head fallback). |
| `AILA_QSA_FAST_BLOCK_SCORES` | bool | `true` | Use 8-block sub-group shuffle kernel for QSA compressed-K block scoring. |
| `AILA_QSA_SKIP_DENSE_SCORES` | bool | `true` | Skip QSA block scoring on wholly dense query tiles (`tile_max_blocks <= block_topk`). |
| `AILA_QSA_COMPRESSED_K` | bool | `1` | When QSA KV streaming is active, keep only an 8-slot `indexer_k` tail ring in VRAM alongside compressed-K blocks (`1`, default) instead of full-context raw `indexer_k` |
| `AILA_QSA_LOGITS_BUDGET_BYTES` | int64 | `67108864` (64 MiB) | Byte budget for the QSA prefill block-score buffer; drives automatic `AILA_QSA_QUERY_TILE` sizing (`16..1024`) when `AILA_QSA_QUERY_TILE` is unset. |
| `AILA_QSA_QUERY_TILE` | int | unset (budget-derived, 16..1024) | Query rows per QSA prefill tile. When unset the tile grows to whatever the `AILA_QSA_LOGITS_BUDGET_BYTES` score buffer allows at the window's block count (clamped to 16..1024), cutting the three launches per tile at long context; an explicit value is honored as-is. |
| `AILA_Q4E_HC_FUSED_SIGMOID` | bool | `true` | Fuse mix-up sigmoid directly into `ops::hc_mix_reduce`. |
| `AILA_Q4E_MOE_SHARED_FUSED` | bool | `true` | Fuse gated shared-expert addition into `ops::moe_ordered_accumulate_down_rows`. |
| `AILA_Q4E_INLINE_CHECKPOINT` | bool | `true` | Enable inline recurrent/KV checkpoint capture at `checkpoint_after`. |
| `AILA_Q4E_LONG_INLINE_CHECKPOINT` | bool | `true` | Allow inline checkpoint capture inside long untiled prefill slices (`count > 64`), collapsing `7760 + 4` splits into a single forward. |
| `AILA_Q4E_SKIP_REDUNDANT_END_SNAPSHOT` | bool | `true` | Skip the redundant end-of-slice `CaptureSnapshot` when an inline interior checkpoint was already captured. |
| `AILA_Q4E_HOST_EMBED` | bool | `true` | Gather input embedding rows from host memory instead of keeping the 1.3 GB table in VRAM. |
| `AILA_Q4E_EMBED_LARGE_PAGES` | bool | `false` | Deprecated alias (prefer `AILA_HOST_ARENA_LARGE_PAGES`). Lock the `1.18 GiB` host `embed_tokens` copy in non-pageable `MEM_LARGE_PAGES` instead of pageable `VirtualAlloc` (default `false` saves `1.18 GiB` locked physical RAM and shares the copy with MTP draft). |
| `AILA_Q4E_DENSE_GEMV` | bool | `true` | Single-row bf16 projections use native GEMV instead of dense GEMM fallback. |
| `AILA_Q4E_HC_FUSED` | bool | `true` | Decode hyper-connection runs as two fused kernels (down + inject, up + mix). |
| `AILA_Q4E_L0_DECODE` | bool | `true` | Enable single-queue native Level Zero decode replay (`Qwen4ExpL0Decode`) across both dense (`<= 2051`) and sparse QSA (`> 2051`) context, BF16/INT8 KV, direct/streamed KV, and `rows=1..4` (using single-pass 1/2/3/4-step ESIMD GDN) with device-routed resident MoE experts. Set to `0` to fall back to the direct SYCL/Aurex ESIMD decode path. |
| `AILA_Q4E_L0_BATCH_DECODE` | bool | `true` | Enable multi-session batched native Level Zero decode replay (`Qwen4ExpL0Decode`) when multiple Qwen4Exp sessions decode together. |
| `AILA_Q4E_L0_MONOLITHIC` | bool | `true` | Record all layers + embed + PLE + LM head + argmax into a single monolithic Level Zero Regular Command List (`full_cl`, 1 WDDM submit per forward), synchronized with CPU cold experts via hardware `zeCommandListAppendWaitOnEvents` / `zeEventHostSignal`. Set to `0` to fall back to per-layer split CLs. |
| `AILA_Q4E_L0_HEAD_ARGMAX` | bool | `true` | Fuse multi-row (`1..4`) ESIMD `append_argmax_margin_rows_bf16_l0` + pinned D2H mirror at the end of `full_cl` / `head_cl`, allowing `B1` and MTP greedy paths to consume argmax + top-2 margin with zero SYCL queue launch. |
| `AILA_Q4E_BF16_ABSMAX` | bool | `true` | Compact static NF4 linear F32 absmax scales and Q8 `lm_head` scales to BF16 in `Qwen4ExpLoader` (~50% scale VRAM & bandwidth savings). |
| `AILA_Q4E_GRAPH_GDN_STATE` | bool | `false` | Use device-owned GDN conv-ring state for single-token decode replay. |

### Profiling / Debug

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_PROFILE_Q4E_DECODE` | bool | `false` | Per-forward `[Q4E Adaptive Profile]` line: total time, router sync, cache hits/misses, staged experts, and DMA MiB. |
| `AILA_PROFILE_Q4E_STAGES` | bool | `false` | With `AILA_PROFILE_Q4E_DECODE`, synchronize after every stage and log per-stage time (relative cost only). |
| `AILA_Q4E_WORK_SUMMARY` | bool | `false` | Print per-forward `[Q4E AdaptiveWork]` summary counters. |
| `AILA_DEBUG_Q4E_DUMP_DIR` | path | empty | Dump per-layer hidden states, final mixer output, and logits for numerical comparison. |

---

## TTS (AILA_TTS_*)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_BF16_GEMV` | int | `1` | Enable native/Aurex bf16 GEMV kernel for decode projections and TTS decode. Set to `0` to fall back to dense GEMM |
| `AILA_TTS_STREAM_BATCH` | int | `4` | CLI streaming TTS (`--stream-tts`) fallback batch size (audio frames per chunk when `--stream-batch` is not passed on CLI; higher values reduce callback overhead at the cost of latency) |
| `AILA_TTS_MIMI_TRANSPOSE_CONV_VEC8` | bool | `1` | Reorder Mimi transpose-conv weights for contiguous vec8 input/weight loads |
| `AILA_TTS_MIMI_DECODER_FUSED_CONV2_RESIDUAL` | bool | `1` | Fuse Mimi decoder kernel-1 conv2 output with residual accumulation |
| `AILA_TTS_VOICE_CACHE` | bool | `1` | Device-resident cache of prepared ICL reference codec embeddings. `0` bypasses cache for controlled A/B comparison |
| `AILA_TTS_VOICE_CACHE_BYTES` | int | `16777216` | Hard byte budget for cached device tensors (0..1 GiB); one entry larger than the budget is served without caching |
| `AILA_TTS_VOICE_CACHE_ENTRIES` | int | `4` | Maximum cache entries (0..256); least-recently-used unpinned entry is evicted first |
| `AILA_TTS_VOICE_CACHE_TTL_MS` | int | `300000` | Idle TTL; expired unpinned entries are reclaimed on the next cache access. `0` disables expiry |

## TTS Reference Embedding Cache (AILA_REF_*)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_REF_CACHE_DIR` | string | `""` | Directory for the optional persistent speaker-embedding cache. In-memory caches are content-addressed by SHA-256, so HTTP temporary filenames do not defeat reuse. Persistent files keep their legacy naming; avoid basename collisions across directories. |

Speaker embeddings and Mimi reference codes are cached in memory by audio content
(not by the temporary upload path). The first ICL request also places the prepared
BF16 codec embeddings in the bounded device cache described above; later requests
with the same audio, reference text, and clone mode reuse that tensor directly.
The legacy optional disk cache remains for cross-process embedding reuse.

---

## VoxCPM2 (`AILA_VOXCPM2_*`)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_VOXCPM2_DISABLE_WARMUP` | bool | `0` | Set to `1` to skip the one-time VoxCPM2 load-time warmup (one zero-shot patch through CFM + AudioVAE decode, plus a silent VAE encode). Keep it at `0` for production; it is only for cold-start diagnostics. |

---

## Profiling and Debugging

### Performance Profiling (AILA_PROFILE_*)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_PROFILE_Q35_PREFILL` | bool | `false` | Profile Qwen3.5 prefill (logs timing per operation) |
| `AILA_PROFILE_Q35_PREFILL_EVERY` | int | `1` | Profile every Nth prefill |
| `AILA_PROFILE_Q35_DECODE` | bool | `false` | Profile Qwen3.5 decode (logs timing per step) |
| `AILA_PROFILE_Q35_DECODE_EVERY` | int | `32` | Profile every Nth decode step |
| `AILA_PROFILE_Q35_HOST_ONLY` | bool | `false` | Measure host submission time only (skip GPU sync). Diagnostic only |
| `AILA_PROFILE_Q3_PREFILL` | bool | `false` | Profile Qwen3/Qwen3-ASR prefill operations |
| `AILA_PROFILE_Q3_PREFILL_EVERY` | int | `1` | Profile every Nth Qwen3/Qwen3-ASR prefill |
| `AILA_PROFILE_Q3_DECODE` | bool | `false` | Profile Qwen3/Qwen3-ASR decode operations |
| `AILA_PROFILE_Q3_DECODE_EVERY` | int | `32` | Profile every Nth Qwen3/Qwen3-ASR decode step |
| `AILA_PROFILE_Q3_HOST_ONLY` | bool | `false` | Measure Qwen3/Qwen3-ASR host submission time only. Diagnostic only |
| `AILA_Q35_VISION_PROFILE` | bool | `false` | Profile vision encoder |
| `AILA_Q35_VISION_PROFILE_BLOCKS` | bool | `false` | Profile individual vision transformer blocks |
| `AILA_Q35_VISION_PROFILE_PREP` | bool | `false` | Profile vision image preprocessing |
| `AILA_TTS_PROFILE` | int | `0` | Enable detailed TTS profiling (talker, mimi, text projection stage timing). Set to `1` to enable |

### Debug Output (AILA_DEBUG_*)

Shared inference also supports `AILA_EXECUTION_TRACE_DIR` (directory, unset by
default), read once before its DeviceRuntime is created. It writes exclusive,
per-domain JSONL files with durable host execution/wait/free boundaries; no
extra GPU synchronization is added. It changes host timing and is diagnostic
only. Trace failures stop new shared inference work without skipping cleanup.
This does not instrument legacy Context users or individual kernels. The HTTP
runner enables it only via `--mode probe --execution-trace`, otherwise removes
an inherited path. See [resources-and-tracing.md](resources-and-tracing.md).

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_EXECUTION_TRACE_DIR` | directory path | unset | Directory for per-domain JSONL execution traces (read once before `DeviceRuntime` creation; diagnostic only, alters host timing; see [resources-and-tracing.md](resources-and-tracing.md)). |
| `AILA_DEBUG_PROMPT_TEXT` | bool | `false` | Log the fully rendered prompt text before prefill, including chat-template special markers such as `<|im_start|>` and `<|im_end|>` |
| `AILA_DEBUG_CHAT_TEMPLATE` | bool | `false` | Log the selected chat template source/version without dumping the full prompt |
| `AILA_SERVER_API_KEY` | string | `""` | HTTP Server (`AilaServer.exe`) Bearer token fallback for `/v1/*` and `/api/*` when `--api-key` is omitted and config `api_key` is empty. See [inference-server.md](../serving/inference-server.md). |
| `AILA_SERVER_KV_TYPE` | string | `""` | HTTP Server (`AilaServer.exe`) KV type fallback (`auto`/`bf16`/`int8`) when `--kv-type` is not passed on CLI. |
| `AILA_SERVER_PRIORITY` | string | `normal` | HTTP Server (`AilaServer.exe`) process scheduling priority fallback (`normal`, `above_normal`, `high`). Precedence: `--process-priority > aila-server.json > AILA_SERVER_PRIORITY > normal`. Applied before launching worker processes so Windows child workers inherit it cleanly; on Linux maps to `setpriority` (`-5`/`-10`) and logs a warning on permission failure. |
| `AILA_TELEMETRY_GPU_LUID` | string | `""` | Windows HTTP Server telemetry override: case-insensitive DXGI adapter LUID match (e.g. `luid_0x00000000_0x00012345` or low-part hex) selecting the monitored GPU when multiple adapters exist. Defaults to preferring Intel discrete (`0x8086`, `> 2 GiB`) over non-Intel GPUs. |
| `AILA_TELEMETRY_GPU_NAME` | string | `""` | Windows HTTP Server telemetry override: case-insensitive DXGI adapter description substring match (e.g. `Arc A770`) when `AILA_TELEMETRY_GPU_LUID` is unset. |
| `AILA_SERVER_TOOL_DIAGNOSTICS` | int | `0` | HTTP Server only: a nonzero value logs invalid tool blocks at WARN with the request ID, parse reason and at most 4096 bytes of JSON-escaped block text. Read once on the first tool parse failure; set before starting the Server. May include generated argument content; diagnostic only |
| `AILA_SERVER_AUTO_THINKING_RESERVE` | int | `1` | HTTP Server only: `1` (default) automatically reserves answer/tool-call headroom (`clamp(max_new_tokens / 4, 1024, 8192)`) as a thinking budget when thinking is enabled (`enable_thinking=true` or non-off `reasoning_effort`), `max_new_tokens >= 4096`, no explicit thinking budget field (`max_thinking_tokens`/`thinking_budget`/`thinking_budget_tokens`) was provided, and the tokenizer supports `<think>`/`</think>`. Set `0` to disable |
| `AILA_SERVER_TOOL_EOS_GUARD` | int | `1` | HTTP Server only: `1` (default) sends an engine-side `toolCallGuard` when function tools are active (`tool_choice != none`) and the tokenizer defines `<tool_call>`/`</tool_call>`, masking stop tokens (`<\|im_end\|>`/`<\|endoftext\|>`) inside an unclosed `<tool_call>` block to prevent premature mid-argument termination on long generations. Set `0` to disable |
| `AILA_SERVER_TOOL_EOS_GUARD_MAX_TOKENS` | int | `32768` | HTTP Server only: safety token cap for `AILA_SERVER_TOOL_EOS_GUARD` per open `<tool_call>` block (`0` = bounded only by `max_new_tokens`). Once reached, stop-token masking is lifted so a stray prose marker cannot loop indefinitely |
| `AILA_SERVER_EXIT_ON_WORKER_FAULT` | bool | `0` | HTTP Server only: when `1`/`true`, `AilaServer` exits with code `3` after two consecutive 500 ms polls observe the LLM worker domain in `Faulted` or `Closed` state, allowing supervisors such as systemd (`Restart=on-failure`) to restart cleanly instead of serving `503` indefinitely. Off by default to preserve terminal-fault inspection |
| `AILA_SERVER_PREFIX_DIAG` | bool | `0` | HTTP Server only: log prefix-cache take/keep/truncate diagnostics at WARN level |
| `AILA_SERVER_WORKER_LOG` | path | `""` | HTTP Server only: write raw IPC v2 LLM worker log lines to this diagnostic file path |
| `AILA_TELEMETRY_GPU_PCI` | string | unset | HTTP Server / TUI monitor only: select a specific GPU PCI bus address for hardware telemetry instead of matching `ONEAPI_DEVICE_SELECTOR` or largest VRAM |
| `AILA_MAX_RECURRENT_SNAPSHOTS` | int | `-1` (auto, default `4`) | Worker (`AilaWorker.exe`): overrides the number of Hybrid recurrent-state host RAM snapshots per session (`0..32`, 0 GPU VRAM) used by `SessionTruncate(lcp)` for multi-turn prefix rollback. When unset (`<0`), uses `ModelOptions` default (`4`), automatically clamped to fit an explicit `maxSessionHostBytes` budget when set. |
| `AILA_DEBUG_PROMPT_TEXT_MAX_CHARS` | int | `20000` | Maximum rendered prompt characters to log when `AILA_DEBUG_PROMPT_TEXT=1`. Set to `0` for unlimited output |
| `AILA_DUMP_LOGITS` | bool | `false` | Dump intermediate Qwen3-ASR audio-encoder tensors as `debug_cpp_*.bin` files in the process/worker working directory. Diagnostic only |
| `AILA_DEBUG_TOKEN_IDS` | bool | `false` | Log token IDs during generation |
| `AILA_DEBUG_Q35_LOGITS` | bool | `false` | Log top-N logits after prefill |
| `AILA_DEBUG_Q35_LAYER_STATS` | bool | `false` | Log per-layer statistics |
| `AILA_DEBUG_Q35_LAYER_DETAIL` | int | `-1` | Log detailed info for a specific layer index |
| `AILA_DEBUG_Q35_LINEAR_COMPARE` | bool | `false` | Compare linear layer outputs (GPU vs host reference) |
| `AILA_DEBUG_Q35_LINEAR_COMPARE_LAYER` | int | `-1` | Target layer index for linear comparison |
| `AILA_MIMI_DEBUG` | bool | `false` | Enable detailed step-by-step debug logging for Mimi Vocoder |

---

## Other

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_DEVICE_SAMPLING` | bool | `true` | Device-side sampling: `0` = force host fallback, `1` = allow GPU sampling |
| `AILA_NO_MROPE` | bool | `false` | Disable multimodal rotary position IDs for embedded media inputs. Debug/compatibility use only |
| `AILA_YOLO_DUMP_DIR` | directory path | empty | Directory to dump YOLO detector debug visualizations and intermediate predictions |
| `AILA_REGISTER_LARGE_HOST_MEMORY` | bool | `1` | Register large host-allocated buffers with Level Zero (`zeMemAllocHost` / host memory import) for faster DMA transfers (`0` disables registration). |

---

## Multi-GPU (PP / DP / PD)

See [multi-gpu.md](../serving/multi-gpu.md) for deployment examples, mutual-exclusion rules, and dual-A770 benchmarks.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_PP_DEVICES` | string | unset | Comma-separated GPU indices for pipeline parallelism on `Qwen4Exp` (e.g. `0,1`); CLI equivalent `--pp-devices`. |
| `AILA_MULTIGPU_MODE` | string | `""` | Internal/server multi-GPU role indicator injected into workers (`"dp"` or `"pd"`) so worker-side session/KV policies adapt to Data Parallel or Prefill-Decode disaggregation mode. |
| `AILA_PP_SPLIT` | string | auto (even) | Comma-separated per-stage layer counts for PP (e.g. `20,20`); CLI equivalent `--pp-split`. |
| `AILA_PP_PREFILL_MICRO_CHUNK` | int | `-1` (auto) | Prefill micro-chunk size for PP double-buffered pipelining (`0` disables); CLI equivalent `--pp-prefill-micro-chunk`. Auto schedule: `0` when any stage holds host-resident cold experts (avoids re-staging cold experts per chunk), or `<=3072 -> 0`, `<=4096 -> 2048`, `<=12288 -> 3072`, `>12288 -> 4096` for fully VRAM-resident models. |
| `AILA_PP_CPU_PARTITION` | bool | `1` | Automatically assign disjoint physical CPU core partitions across PP stages when host physical cores `>= stage_count * 4` (e.g. `[0,8)` and `[8,16)` with 1 coordinator core + 7 compute threads per stage on a 16-core host), eliminating cross-stage `CpuTilePool` spin contention during PP ping-pong. |
| `AILA_PP_PINGPONG` | bool | `1` | Enable PP ping-pong scheduling across stages. |
| `AILA_PP_SPEC_PINGPONG` | bool | `1` | Enable PP ping-pong scheduling during speculative decoding. |
| `AILA_PP_SHARED_CTX` | bool | platform default | Allow shared Level Zero context across PP stages. |
| `AILA_PP_PARALLEL_LOAD` | bool | `0` | Load PP follower stages concurrently with Stage 0 via `ParallelStageLoadScope` / `LoadStagesParallel` (`0` preserves sequential stage loading). Shared `ModelWeights` mmaps must not be released until all stages finish loading. |
| `AILA_PP_PROFILE` | bool | `0` | Emit per-stage PP timing diagnostics. |
| `AILA_PP_PREWARM_SESSIONS` | int | `min(4, sessions)` | Number of empty idle sessions pre-created at startup on PP workers when `--reuse-sessions 1` is enabled (`0` disables prewarm), eliminating first-burst `CreateSession` serialization against `LifecycleLock`/`StepLock` during concurrent prefill arrival. |
| `AILA_DP_DEVICES` | string | unset | Comma-separated GPU list for `AilaServer` Data Parallelism (e.g. `0,1` or `level_zero:0,level_zero:1`); CLI equivalent `--dp-devices`. |
| `AILA_DP_PARALLEL_LOAD` | bool | `0` | Set to `1` to launch/load DP workers in parallel instead of sequentially. |
| `AILA_PD_PREFILL_DEVICES` | string | unset | Prefill-worker GPU list for PD disaggregation (must pair with `AILA_PD_DECODE_DEVICES`); CLI equivalent `--pd-prefill-devices`. |
| `AILA_PD_DECODE_DEVICES` | string | unset | Decode-worker GPU list for PD disaggregation (must pair with `AILA_PD_PREFILL_DEVICES`); CLI equivalent `--pd-decode-devices`. |
| `AILA_PD_MIN_PREFILL_TOKENS` | int | `256` | Smart hybrid routing threshold for PD: uncached prompt tokens `< N` stay on D-worker; CLI equivalent `--pd-min-prefill-tokens`. |
| `AILA_PD_PREFILL_SESSIONS` | int | `1` | Per P-worker concurrent session cap (`1..4`, clamped to `--sessions`). |
| `AILA_PD_QUEUE_TIMEOUT_MS` | int | `120000` | P-worker queue wait timeout in milliseconds before falling back to D-worker. |
| `AILA_PD_SHM_POOL` | bool | `1` | Enable pre-faulted reusable SHM pool (with parallel page prefault, chunked async `kvDevJobs` DMA, and background async `ReleaseTransfer`) on P-workers and persistent read-only LRU mapping cache (capped at 4 slots, stale generation eviction) on D-workers (`0` falls back to per-request SHM segments). P-workers also prewarm one 256 MiB pool slot at startup when `AILA_PD_PREWARM_DECODE_SESSIONS > 0`. |
| `AILA_PD_SHM_POOL_MAX_MB` | int | `1024` | Maximum size in MiB of one pooled SHM slot (64–4096). At most one oversized slot (`> 512 MiB`) is retained so large 64K+ transfers reuse the warm pool while RAM stays bounded. |
| `AILA_PD_PREWARM_DECODE_SESSIONS` | int | `min(4, max(1, sessions))` | Number of empty idle sessions pre-created at startup on each PD D-worker (and 1 on each P-worker when `> 0`) to eliminate cold `CreateSession` allocation latency; also triggers P-worker SHM pool slot prewarm when `> 0` (`0` disables prewarm). |
| `AILA_PD_PREWARM_SHM_POOL` | bool | `0` | Internal/worker flag injected by `AilaServer` (`1` when `AILA_PD_PREWARM_DECODE_SESSIONS > 0`) to prewarm one P-worker SHM transfer pool slot at startup. |
| `AILA_PD_DRAFT_SYNC` | bool | `1` | Keep MTP / DFlash 2 drafters enabled on PD P-workers (forcing `AILA_DFLASH2_GPU_CODEBOOKS=0`) and append draft KV state to `PdTransferHeader` v1 transfers so D-workers keep speculative decoding active after handoff (`0` disables drafter loading on P-workers). |
| `AILA_ALLOW_UNSUPPORTED_GPU` | bool | `0` | Override default rejection for unsupported GPU architectures (Xe2/Battlemage, other Intel dGPUs, non-Intel GPUs) and `< 7 GiB` DG2 cards in multi-GPU PP. Cross-architecture PP remains rejected. |
| `AILA_ALLOW_IGPU` | bool | `0` | Override default rejection when an integrated GPU (iGPU) is explicitly selected. |
| `AILA_ALLOW_VIRTUAL_PP` | bool | `0` | Allow duplicate GPU indices in `--pp-devices` / `AILA_PP_DEVICES` for single-card virtual multi-stage PP debugging. |
| `AILA_ALLOW_DUPLICATE_DEVICES` | bool | `0` | Allow duplicate selectors in `--dp-devices` or overlapping P/D selectors in `--pd-prefill-devices` / `--pd-decode-devices` (testing only). |
| `AILA_SKIP_PCIE_PROBE` | bool | `0` | Skip the lightweight startup `16 MiB` H2D/D2H host-pinned PCIe bandwidth probe in multi-GPU modes. |

---

## MistralLarge5 (`NemoChonk-Nano-95B`, `AILA_ML5_*`)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_ML5_GPU_SLOTS` | int | `-1` (auto) | GPU-resident W1-only MXFP4 expert slots (`-1` sizes automatically from live DXGI VRAM; full column-major `W2_col` stays permanently in the Host RAM arena, initialized in descending `router_biases` order). |
| `AILA_ML5_STAGING_SLOTS` | int | `6` | Expert slots per ping-pong H2D staging bank (2 banks). |
| `AILA_ML5_VRAM_RESERVE_MB` | int | `950` | Deprecated alias (prefer `AILA_VRAM_RESERVE_MB`). Free VRAM headroom (MiB) reserved when auto-sizing GPU expert slots. |
| `AILA_ML5_PREFILL_CHUNK` | int | `1024` | Deprecated alias (prefer `AILA_PREFILL_CHUNK`). Maximum prompt tokens processed per prefill chunk. |
| `AILA_ML5_HOST_ARENA_LARGE_PAGES` | bool | `1` | Deprecated alias (prefer `AILA_HOST_ARENA_LARGE_PAGES`). Prefer Windows 2 MiB large pages (`MEM_LARGE_PAGES`) for the complementary Host RAM expert arena (falls back to `_aligned_malloc` if unavailable). |
| `AILA_ML5_HOST_ARENA_PREFETCH` | bool | `1` | Issue advisory `PrefetchVirtualMemory` hints (1 MiB chunks) before copying each MoE layer from safetensors shards. |
| `AILA_ML5_ARENA_FILL_THREADS` | int | `4` | Worker threads used to copy & validate cold experts into the Host RAM arena per layer (`1..16`). |
| `AILA_ML5_ARENA_WORKING_SET_TRIM` | bool | `auto` (`1` when large pages active) | Call `SetProcessWorkingSetSize(-1, -1)` after each MoE layer finishes to release consumed mmap source pages. |
| `AILA_ML5_CPU_OVERLAP` | bool | `1` | Overlap AVX2 CPU cold-expert execution with GPU `self_attn` + shared expert via pre-mixer routing and pinned host output readback (`0` uses pure GPU PCIe staging). |
| `AILA_ML5_CPU_THREADS` | int | `clamp(cores - 2, 1, 16)` | Deprecated alias (prefer `AILA_CPU_THREADS`). `CpuTilePool` threads for cold MXFP4 experts (`16` on an 18-core host: caller pinned to core 2, 15 workers on cores 3..17, cores 0..1 reserved for OS/WDDM). |
| `AILA_ML5_CPU_EXACT_F32` | bool | `0` | Use FP32-AVX2 CPU reference path (`1`) instead of default per-32 Q8/U8-AVX2 sparse-block dot products (`0`). |
| `AILA_ML5_PREFILL_CPU_MAX_ROWS` | int | `36` | Cold-expert prefill buckets with `rows <= threshold` run asynchronously on grouped AVX2 CPU in parallel with GPU mixer/shared and zero-transpose `W2_col` XMX grouped GEMM (`0` disables). W1-hit prefill buckets automatically route sparse `W2_col` to CPU up to `max(threshold * 4, 24)` rows. |
| `AILA_ML5_L0_DECODE` | bool | `1` | Enable monolithic single-submit native Level Zero Regular Command List decode graph (`full_cl` for `pos < index_topk`, lazily constructed pure-GPU Radix Top-K `sparse_cl` for `pos >= index_topk`) with hardware event sync (`0` falls back to Eager SYCL path). |
| `AILA_ML5_ADAPTIVE_SWAP_FREQ` | int | `8` | Decode token interval for intra-layer hysteresis adaptive hot-expert replacement. |
| `AILA_ML5_MAX_SWAPS` | int | `4` | Maximum total expert swaps per adaptive swap interval. |
| `AILA_ML5_ADAPTIVE_SWAP_MIN_POS` | int | `16` | Minimum sequence length before adaptive expert swaps trigger. |
| `AILA_ML5_ADAPTIVE_SWAP_DECAY` | float | `0.85` | Usage counter decay factor applied after each adaptive swap interval. |
| `AILA_ML5_PROFILE` | int | `0` | Print decode/prefill timing breakdown (`0` off, `1` summary per chunk / every 32 decode tokens and at shutdown, `2` detailed per-stage synchronized prefill breakdown). |
| `AILA_MISTRAL_REASONING_EFFORT` | string | `low` | Value written to `[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]` in the Tekken v15 chat template. |

---

## Dory 2.0 4B (`dory2_bf16`, `dory2_mlx`, `AILA_DORY2_*`)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_DORY2_LOOPS` | int | `auto` | Recurrent loop count override (`auto`/0 = config `n_recurrent_loops`; `1..loop_conditioning_max_loops`). Changes the loop-conditioning progress/budget vectors built at load time. |
| `AILA_DORY2_KV_CACHE` | string | `auto` | Recurrent attention KV cache policy: `auto` = config `recurrent_kv_cache_mode`; `per_loop` (one KV cache per loop) or `last_loop` (share one cache across loops, overwritten on each loop). GDP conv/SSM state always stays per loop. |
| `AILA_DORY2_PREFILL_CHUNK` | int | `128` | Prefill chunk size in tokens for Dory2 4B. |
| `AILA_DORY2_L0_GRAPH` | bool | `1` | Enable (`1`) or disable (`0`) the native Level Zero Regular Command List decode graph for Dory2 4B MLX affine single-token decode. |
| `AILA_DORY2_DISABLE_FUSE` | bool | `0` | Disable horizontal projection fusion (`InitMlxAffineFusedRows`) in Dory2 4B for A/B debugging. |
| `AILA_DORY2_CHECK_FUSE` | bool | `0` | Enable runtime numerical cross-check between fused and unfused Dory2 4B projections (debug). |

---

## Muse-Glimmer-1.5 (`AILA_MG_*`)

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_MG_GPU_LAYERS` | int | `-1` (auto) | Deprecated alias (prefer `AILA_GPU_LAYERS`). Optional override for equivalent GPU-resident MLP capacity (`-1` auto-sizes from live DXGI VRAM while keeping all 52 attention stacks GPU-resident; deficit MLP neurons are split to Host RAM in 64-neuron increments). |
| `AILA_MG_VRAM_RESERVE_MB` | int | `1400` | Deprecated alias (prefer `AILA_VRAM_RESERVE_MB`). Free VRAM headroom (MiB) reserved when auto-sizing sub-layer GPU-resident MLP neurons. |
| `AILA_MG_STAGING_SLOTS` | int | `1` | Lightweight GPU chunk staging slots (`~21.9 MB` each, max `2048` neurons) used for async Copy Engine H2D during `count > 16` prefill. |
| `AILA_MG_CPU_SPLIT_LAYERS` | int | `-1` (auto: `52` w/ DFlash2+L0, else min) | Number of uniformly interleaved layers across which Host MLP neurons are distributed in 256-neuron increments (`-1` selects all 52 layers when `AILA_DFLASH2_MODEL` and `AILA_MG_L0_GRAPH=1` are active so GPU/CPU overlap maximizes throughput, else uses minimum layers). |
| `AILA_MG_CPU_THREADS` | int | `16` (clamped to cores) | Deprecated alias (prefer `AILA_CPU_THREADS`). Worker thread count for `MlxAffineCpuOps` AVX2 execution of Host MLP chunks (values `<= 0` fall back to `min(16, PhysicalCoreCount)`). |
| `AILA_MG_CPU_EXACT_F32` | bool | `0` | Use exact FP32-AVX2 dot products (`1`) instead of symmetric Q8-g64 horizontal-pack AVX2 (`0`, default) for Host MLP chunks. |
| `AILA_MG_LARGE_PAGES` | bool | `1` | Deprecated alias (prefer `AILA_HOST_ARENA_LARGE_PAGES`). Prefer Windows 2 MB large pages (`LargePages`) for the contiguous Host MLP arena (`0` forces `_aligned_malloc`). |
| `AILA_MG_L0_GRAPH` | bool | `1` | Enable the native Level Zero segmented command-list engine (`LRU 16`) with 3-in-1 RMSNorm fusion and overlapped D2H/GPU-MLP/CPU-MLP execution for `1 <= count <= 16`. |
| `AILA_MG_DFLASH2_DYN_VLEN` | bool | `1` | Enable lossless confidence-truncated DFlash 2 verification length (`V_len in {4, 8, 12, 16}`) in `StepMuseGlimmer`. |
| `AILA_MG_DFLASH2_MARGIN_T` | float | `3.5` | Greedy Top-1/Top-2 draft logit margin threshold used to truncate `V_len` to `{4, 8, 12, 16}` when `AILA_MG_DFLASH2_DYN_VLEN=1`. |
| `AILA_MG_DFLASH2_CONF_T` | float | `0.45` | Sampling draft confidence `q(chosen)` threshold used to truncate `V_len` to `{4, 8, 12, 16}` when `AILA_MG_DFLASH2_DYN_VLEN=1`. |
| `AILA_MG_PREFILL_CHUNK` | int | `512` | Deprecated alias (prefer `AILA_PREFILL_CHUNK`). Maximum prompt tokens processed per prefill chunk under `DFlash2Runtime::PrefillMuseGlimmer`. |
| `AILA_MG_PROFILE` | bool | `0` | Print per-forward timing breakdown (`embed`, `d2h`, `cpu_mlp`, `copy_wait`, `slot_wait`, `lmhead`, `total` ms) in `MuseGlimmerBackend::Forward`, plus `[MG DynVlen]` bucket info when DFlash 2 is active. |
| `AILA_MUSE_W4A8_PREFILL` | bool | `1` | Enable Aurex native W4A8 (`s8 x s4`) ESIMD XMX prefill and batched verify/draft GEMM for MuseGlimmer INT4Sym. |
| `AILA_MUSE_W4A8_SWIGLU_MIN_M` | int | `33` | Minimum row count `M` to route fused Gate+Up+SwiGLU through Aurex W4A8 (default `33` with `128×128` tile; `81` = legacy W4A16 `VerifyBatch`). |
| `AILA_MUSE_W4A8_DOWN_MIN_M` | int | `17` | Minimum row count `M` to route wide-K `down_proj` (`in_features>=16384`) through Aurex W4A8 (default `17` with `64×128 Split-K=4`; `65` = legacy W4A16). |
| `AILA_GPU_WATCHDOG_S` | int | `0` | Idle-safe GPU scheduler watchdog timeout in seconds (`0` = disabled). Exits with code `70` if active GPU work stalls. |
| `AILA_DFLASH2_FUSED_QKV` | bool | `1` | Fuse DFlash2 INT4Sym Q/K/V weights into one matrix for `ForwardBlockBatch`. |
| `AILA_MUSE_DFLASH2_BATCH` | bool | `1` | Enable batched DFlash2 draft forward path (`ForwardBlockBatch`) for INT4Sym drafters. |
| `AILA_DF2_FUSE_CONV_RES` | bool | `1` | Fuse residual add into DFlash2 grouped convolution kernel in `ForwardBlockBatch`. |
| `AILA_DF2_FUSE_CONV_NORM` | bool | `1` | Fuse residual add and RMSNorm into DFlash2 side=1 grouped convolution kernel in `ForwardBlockBatch`. |
| `AILA_DF2_PAR_TREE` | bool | `1` | Run CPU DFlash2 draft tree selection in parallel across batch slots using a persistent worker pool. |
| `AILA_DF2_BATCH_TIGHT_B` | bool | `1` | Shrink DFlash2 `ForwardBlockBatch` block width to `round_up_even(max_prop+1)` when trimming tail proposals. |
| `AILA_DF2_TRIM_TAIL_PROP` | bool | `1` | Trim DFlash2 draft LM-head, Top-K, and selector rows to `max_chunk-1` in batch drafting. |
| `AILA_DF2_PACK_KERNEL` | bool | `1` | Use fused GPU pack kernel for DFlash2 batch Q/K/V buffer assembly. |
| `AILA_DF2_LPROF` | bool | `0` | Log per-stage timing breakdown inside `DFlash2DraftModel::ForwardBlockBatch`. |
| `AILA_DFLASH2_L0_BF16_GEMM` | bool | `1` | Use BF16 GEMM path inside DFlash2 Level Zero draft command lists when available. |
| `AILA_L0_PROPS` | bool | `0` | Print Level Zero device properties on MuseGlimmer L0 ops initialization. |
| `AILA_MUSE_ATTN_GQA_SPLIT` | bool | `1` | Enable Split-K GQA decode attention inside MuseGlimmer L0 decode graph. |
| `AILA_MUSE_BATCH_GRAPH` | bool | `1` | Enable Level Zero batched decode command-list graph on MuseGlimmerBnb4Backend. |
| `AILA_MUSE_BF16_ABSMAX` | bool | `1` | Store INT4Sym/NF4 LM head group scales as BF16 in MuseGlimmerBnb4Backend. |
| `AILA_MUSE_DECODE_GRAPH` | bool | `1` | Enable Level Zero single-token decode graph on MuseGlimmerBnb4Backend. |
| `AILA_MUSE_DIRECT_RING_SDPA` | bool | `1` | Read sliding-window ring KV directly in MuseGlimmer SDPA kernels. |
| `AILA_MUSE_FAST_PREFILL_ATTN` | bool | `1` | Use fused GQA16 prefill attention kernel on MuseGlimmerBnb4Backend. |
| `AILA_MUSE_FAST_VERIFY_ATTN` | bool | `1` | Use fused GQA16 verify attention kernel on MuseGlimmerBnb4Backend. |
| `AILA_MUSE_FUSED_NORM` | bool | `1` | Fuse post-norm and residual add in MuseGlimmerBnb4Backend verify batch. |
| `AILA_MUSE_FUSE_NORM_QUANT` | bool | `1` | Fuse per-row symmetric INT8 activation quantization into `post_norm_residual_and_rmsnorm` for W4A8 `VerifyBatch` and prefill. |
| `AILA_MUSE_FUSED_PREFILL_NORM` | bool | `1` | Fuse post-norm and residual add in MuseGlimmerBnb4Backend prefill. |
| `AILA_MUSE_FUSED_PREFILL_PREP` | bool | `1` | Fuse QK-norm, RoPE, and KV write during MuseGlimmerBnb4Backend prefill. |
| `AILA_MUSE_HOST_EMBED` | bool | `auto` | Keep MuseGlimmer embedding table in host RAM for large models. |
| `AILA_MUSE_L0_HEAD_ARGMAX` | bool | `1` | Fuse greedy argmax-margin epilogue inside MuseGlimmer L0 decode head. |
| `AILA_MUSE_LM_HEAD_INT4SYM` | bool | `1` | Quantize MuseGlimmer untied LM head to INT4Sym (gs=64) in VRAM. |
| `AILA_MUSE_LM_HEAD_NF4` | bool | `0` | Fallback opt-in NF4 LM head when AILA_MUSE_LM_HEAD_INT4SYM=0. |
| `AILA_MUSE_LM_HEAD_Q8` | bool | `auto` | Use W8A16 Q8 LM head when INT4Sym/NF4 LM head is disabled. |
| `AILA_MUSE_PARALLEL_LOAD` | bool | `1` | Load MuseGlimmer PP follower stages concurrently across GPUs. |
| `AILA_MUSE_PP_EVEN_CHUNK` | bool | `1` | Balance MuseGlimmer PP prefill micro-chunks evenly across stages. |
| `AILA_MUSE_PP_L0_RELAY` | bool | `1` | Use L0-backed relay path for MuseGlimmer PP stage activation transfer. |
| `AILA_MUSE_PP_PINGPONG` | bool | `1` | Enable 2-stage decode/verify ping-pong on MuseGlimmer PP=2. |
| `AILA_MUSE_PP_TAIL_CHUNK` | bool | `0` | Opt-in short tail micro-chunk for MuseGlimmer PP prefill. |
| `AILA_MUSE_PREFILL_CHUNK` | int | `-1` | Override MuseGlimmerBnb4Backend prefill chunk size (-1=auto). |
| `AILA_MUSE_PREFIX_CACHE` | bool | `0` | Enable opt-in host-RAM 64-token radix prefix cache for MuseGlimmer. |
| `AILA_MUSE_PREFIX_CACHE_MB` | int | `4096` | Host-RAM budget in MiB for MuseGlimmer radix prefix cache. |
| `AILA_MUSE_PROFILE_PP_RELAY` | bool | `0` | Log MuseGlimmer PP=2 relay timing diagnostics for decode. |
| `AILA_MUSE_PROFILE_VERIFY` | bool | `0` | Log per-stage timing breakdown inside MuseGlimmer verify path. |
| `AILA_MUSE_RING_MULT` | int | `2` | Sliding-window KV ring multiplier (window * mult; clamped to 2..16). |
| `AILA_MUSE_SPLITK_EPILOGUE` | bool | `1` | Fuse Split-K epilogue in MuseGlimmer L0 verify graph. |
| `AILA_MUSE_VB_BATCH_ATTN` | bool | `1` | Use batched attention kernel in MuseGlimmer verify batch. |
| `AILA_MUSE_VB_FUSED_SWIGLU` | bool | `1` | Use fused SwiGLU down-proj in MuseGlimmer verify batch. |
| `AILA_MUSE_VB_LAYER_PROF` | bool | `0` | Log per-layer timing breakdown in MuseGlimmer verify batch. |
| `AILA_MUSE_VB_MAX_CHUNK` | int | `12` | Maximum per-slot draft chunk width (`2..16`) inside MuseGlimmer VerifyBatch / PairPP (default `12`, i.e., `M=48` at `c=4`). |
| `AILA_MUSE_VB_PAIR_PINGPONG` | bool | `1` | Enable overlapped `3+3`/`4+4` Pair Ping-Pong verify batching for `c>=6` MuseGlimmer sessions. |
| `AILA_MUSE_VB_PAIR_MIN_GROUP` | int | `3` | Minimum group size (`2..4`) for Pair Ping-Pong verify batching (`3` keeps `c=4` on single VerifyBatch). |
| `AILA_MUSE_PRESIZE_ROWS` | int | `768` | Pre-size MuseGlimmer runtime/prefill workspace buffers at `load()` to avoid mid-serving resizes/recompiles. |
| `AILA_PREFILL_SHORT_PRIORITY` | bool | `1` | Prioritize short prompts (`<=4096t`) ahead of long prefills (`>=8192t`) with anti-starvation cap. |
| `AILA_PREFILL_PREEMPT_SLICE` | int | `2304` | Prefill slice cap (tokens) applied only when waiting/runnable short work is queued. |
| `AILA_PREFILL_SLICE_MAX` | int | `0` | Optional global prefill slice cap (tokens, `>=256`; `0` disables global slicing). |
| `AILA_PREFILL_INTRA_YIELD` | bool | `1` | Enable cooperative `768`-row intra-prefill yielding on PP head stage when short work arrives. |
| `AILA_DFLASH2_ASYNC_PREQUANT` | bool | `1` | Pre-quantize DFlash-2 CPU weights via `PrewarmQuantCpu` during MuseGlimmer load. |
| `AILA_DFLASH2_PREQUANT_THREADS` | int | `8` | CPU thread count (`1..32`) for DFlash-2 pre-quantization. |
| `AILA_DFLASH2_DISK_CACHE` | bool | `1` | Cache pre-quantized DFlash-2 tensors (`AIDF2PQ1`, FNV-1a keyed) under `%LOCALAPPDATA%\Aila\df2_cache\`. |
| `AILA_MUSE_VERIFY_BATCH` | bool | `1` | Enable batched DFlash2 verify execution in MuseGlimmerBnb4Backend. |
| `AILA_MUSE_VERIFY_GRAPH` | bool | `1` | Enable Level Zero M=2..16 verify command-list graph on MuseGlimmerBnb4Backend. |
| `AILA_MUSE_VERIFY_L0_PROF` | bool | `0` | Log per-layer L0 timestamp breakdown in MuseGlimmer verify graph. |
| `AILA_MUSE_WIRE_I8` | bool | `0` | Opt-in symmetric INT8 activation relay for MuseGlimmer PP prefill. |
| `AILA_PP_COPY_ENGINE` | bool | `0` | Use ordinal-1 L0 Copy Engine for InterGpuTransport pinned-host transfers (default 0). |
| `AILA_PP_TEST_FAIL_CHUNK` | int | `-1` | Fault-injection hook: fail MuseGlimmer PP prefill at this micro-chunk index (-1=off). |
| `AILA_MUSE_GLOBAL_KV_INT8` | bool | `1` | Enable symmetric INT8 KV cache on MuseGlimmer 13 global layers (paired with Stage 6 DPAS). |
| `AILA_MUSE_GLOBAL_KV_INT8_DPAS` | bool | `1` | Enable Stage 6 INT8-XMX prefill DPAS kernels (required for Stage 4b INT8 KV). |
| `AILA_MUSE_GLOBAL_KV_HOST` | bool | `0` | Place MuseGlimmer INT8 global KV cache in pinned host RAM. |
| `AILA_MUSE_GI8_DECODE_DP4A` | bool | `1` | Use dp4a INT8 dot-product kernel for MuseGlimmer global KV decode attention. |
| `AILA_MUSE_I8_DPAS_1BAR` | int | `2` | Barrier mode for MuseGlimmer INT8-XMX prefill DPAS kernel. |
| `AILA_MUSE_I8_DPAS_G16` | bool | `1` | Use G16 tiling in MuseGlimmer INT8-XMX prefill DPAS kernel. |
| `AILA_MUSE_I8_DPAS_8ROW` | bool | `1` | Use 8-row Q tiling in MuseGlimmer INT8-XMX prefill DPAS kernel. |
| `AILA_MUSE_I8_DPAS_STREAM` | int | `2` | Streaming cache hint mode for MuseGlimmer INT8-XMX prefill DPAS. |
| `AILA_MUSE_RING_PREFILL_INT8` | bool | `0` | Closed NO-GO: disabled by default; INT8 sliding-window ring KV prefill. |
| `AILA_MUSE_KVQSA_MODEL` | string | `` | Opt-in path to KVQSA-13Global sparse attention adapter weights. |
| `AILA_MUSE_KVQSA_TOPK` | int | `512` | Top-K pages retained per query in KVQSA-13Global sparse attention. |
| `AILA_MUSE_KVQSA_MIN_POS` | int | `4096` | Minimum context position before KVQSA-13Global sparse decode activates. |
| `AILA_MUSE_KVQSA_PREFILL` | bool | `0` | Enable opt-in KVQSA-13Global sparse attention during long prefill. |
| `AILA_MUSE_KVQSA_PREFILL_MIN_POS` | int | `16384` | Minimum context position before KVQSA-13Global sparse prefill activates. |
| `AILA_MUSE_KVQSA_SINK_PAGES` | int | `2` | Initial sink pages always retained by KVQSA-13Global. |
| `AILA_MUSE_KVQSA_RECENT_PAGES` | int | `4` | Trailing recent pages always retained by KVQSA-13Global. |
| `AILA_MUSE_KVQSA_PREFILL_SUBROWS` | int | `768` | Rows processed per sub-tile in KVQSA-13Global sparse prefill (default `768`). |
| `AILA_MUSE_KVQSA_FAST_COMPACT` | bool | `1` | Use 32-WG deterministic 2-phase KVQSA-13Global compaction kernel (`2.36x` faster). |
| `AILA_MUSE_KVQSA_PROF` | bool | `0` | Enable opt-in L0 timestamp profiling inside KVQSA-13Global kernels. |
| `AILA_MUSE_VERIFY_SLIDING_XMX` | bool | `1` | Use XMX dpas stage-1 kernel for MuseGlimmer sliding verify attention (M>=4). |
| `AILA_MUSE_XMX_PREFILL_ATTN` | bool | `1` | Enable XMX dpas GQA16 BF16 prefill attention kernel on MuseGlimmer. |
| `AILA_MUSE_XMX_PREFILL_32KEY` | bool | `1` | Use 32-key tile variant in MuseGlimmer XMX prefill attention. |
| `AILA_MUSE_XMX_PREFILL_4ROW` | bool | `1` | Use 4-row Q variant in MuseGlimmer XMX prefill attention. |
| `AILA_MUSE_XMX_SINGLE_P` | bool | `1` | Use single-pass softmax scaling in MuseGlimmer XMX prefill attention. |
| `AILA_DEFAULT_REASONING_EFFORT` | string | `` | Override template default reasoning effort level when supported by the loaded chat template. |
| `AILA_MUSE_VISION` | bool | `0` | Enable opt-in 50-layer BF16 ViT-G vision encoder for MuseGlimmer image inputs. |
| `AILA_MUSE_VISION_DYNAMIC` | bool | `0` | Stream MuseGlimmer ViT-G layer weights from host RAM through 2 ping-pong GPU slots (saves ~3.4 GiB VRAM on Stage 0). |
| `AILA_PIN_CURRENT_DATE` | string | `auto` | Pin `strftime_now('%Y-%m-%d')` per conversation prefix (`auto`, `off`, or `YYYY-MM-DD`) to preserve KV prefix caches across midnight. |

---

## Internal and Diagnostic Flags

The variables below are low-level kernel, scheduler, CPU-offload, and diagnostic switches used for regression isolation, profiling, and A/B verification. Operators should leave them at their code defaults unless instructed by a troubleshooting or benchmark workflow.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `AILA_ATTN_KVREUSE` | string | `""` | Experimental decode attention KV-reuse mode (`"pair2"` enables 2-query KV reuse in `AttentionOps.cpp`). |
| `AILA_ATTN_KVREUSE_MIN_LEN` | int | `2048` | Minimum sequence length threshold for `AILA_ATTN_KVREUSE=pair2`. |
| `AILA_DFLASH2_L0_NF4_R8` | bool | `1` | Use 8-row NF4 GEMV path inside DFlash 2 Level Zero draft command lists. |
| `AILA_DFLASH2_PROFILE_L0` | bool | `0` | Log per-stage DFlash 2 Level Zero draft timing diagnostics. |
| `AILA_KV_QUANT_VEC` | bool | `1` | Use vectorized quantized KV attention decode loads (`AttentionOps.cpp`). |
| `AILA_STATE_CACHE_DIAG` | bool | `0` | Emit verbose diagnostic logs for unified L2 Host-RAM / L3 Disk session state cache lookups, evictions, and restores. |
| `AILA_PROFILE_Q4E_COLD_DEVICE` | bool | `0` | Enable device-side profiling for Qwen4Exp cold-expert execution (`EngineLoad.cpp`). |
| `AILA_Q4E_4TOKEN_REUSE` | bool | `1` | Enable 4-token weight reuse in Qwen4Exp MoE prefill dispatch. |
| `AILA_Q4E_4TOKEN_WGSHARE` | int | `0` | Work-group sharing mode for 4-token MoE prefill kernels (`MoePrefillOps.cpp`). |
| `AILA_Q4E_8TOKEN_REUSE` | bool | `0` | Enable 8-token weight reuse in Qwen4Exp MoE prefill dispatch. |
| `AILA_Q4E_ARENA_FILL_PREFETCH` | int | `0` | Prefetch lookahead depth (`0..16`) during `Qwen4ExpHostArena` fill. |
| `AILA_Q4E_ARENA_FILL_THREADS` | int | `1` (BNB NF4) / `4` (MLX) | Worker thread count (`1..16`) for `Qwen4ExpHostArena` fill (defaults to `1` for BNB NF4 and `4` for MLX checkpoints). |
| `AILA_Q4E_ARENA_READ_THREADS` | int | `0` | Reader thread count (`0..32`, `0` = auto) for `Qwen4ExpHostArena` file reads. |
| `AILA_Q4E_ARENA_VERIFY_ROWS` | bool | `0` | Verify host-arena multi-row cold-expert outputs against reference (`Qwen4ExpExpertExecutor.cpp`). |
| `AILA_Q4E_ARENA_WORKING_SET_TRIM` | bool | `1` | Trim process working set during `Qwen4ExpHostArena` initialization to reduce paging pressure. |
| `AILA_Q4E_ASYNC_DEQUANT` | bool | `1` | Enable asynchronous NF4 weight dequantization overlap in Qwen4Exp loader/PLE. |
| `AILA_Q4E_ATTN_NF4_Q8` | bool | `0` | Experimental Q8 weight path for Qwen4Exp NF4 attention projections. |
| `AILA_Q4E_COLD_MODE` | int | `0` | Override Qwen4Exp cold-expert execution mode (`0` = default). |
| `AILA_Q4E_COLD_SPLIT_NUM` | int | `0` | Split count (`0..256`) for Qwen4Exp cold-expert dispatch partitioning. |
| `AILA_Q4E_CPU_A64_ROW2` | bool | `1` | Use 2-row specialized activation-64 CPU expert kernel (`Qwen4ExpCpuExpertOps.cpp`). |
| `AILA_Q4E_CPU_A64_SPECIALIZE` | bool | `1` | Use specialized activation-64 CPU expert kernel path (`Qwen4ExpCpuExpertOps.cpp`). |
| `AILA_Q4E_CPU_A64_VERIFY` | bool | `0` | Verify CPU activation-64 expert outputs against reference (`Qwen4ExpExpertExecutor.cpp`). |
| `AILA_Q4E_CPU_DEFER_ARENA_WAIT` | bool | `0` | Defer waiting on arena readiness in CPU cold-expert execution. |
| `AILA_Q4E_CPU_DIAGNOSTIC` | bool | `0` | Emit CPU cold-expert diagnostic logs in `Qwen4ExpExpertExecutor`. |
| `AILA_Q4E_CPU_NF4_Q8` | bool | `1` | Enable Q8 intermediate quantization path for CPU NF4 expert kernels. |
| `AILA_Q4E_CPU_Q8_ACTIVATION64` | bool | `1` | Enable 64-element block activation quantization in CPU NF4 Q8 experts. |
| `AILA_Q4E_CPU_Q8_CHUNKS` | int | `0` | Chunking factor (`0..8`) for CPU Q8 expert kernel partitioning. |
| `AILA_Q4E_CPU_Q8_VERIFY` | bool | `0` | Verify CPU Q8 expert outputs against FP32 reference. |
| `AILA_Q4E_CPU_RESULT_PACKET` | bool | `0` | Pack CPU expert results into compact result packets. |
| `AILA_Q4E_CPU_ROUTE_EARLY` | bool | `1` | Launch CPU cold-expert routing early before shared-expert completion. |
| `AILA_Q4E_CPU_SCALE_CACHE_MB` | int | `0` | Optional CPU scale cache size in MiB (`0..2048`, `0` = disabled). |
| `AILA_Q4E_CPU_SCALE_REGISTER` | bool | `1` | Keep dequantization scales in registers in CPU expert inner loops. |
| `AILA_Q4E_CPU_SCALE_SHIFT` | bool | `1` | Enable scale-shift optimization in CPU NF4 expert kernels. |
| `AILA_Q4E_CPU_TILE_POOL` | bool | `1` | Use `CpuTilePool` work-stealing pool for CPU cold-expert execution. |
| `AILA_Q4E_DECODE_PENDING_MLP_RESIDUAL` | bool | `1` | Defer MLP residual accumulation across decode stages/L0 replay. |
| `AILA_Q4E_DECODE_STAGE_EVENTS` | bool | `0` | Record per-stage SYCL/L0 events during Qwen4Exp decode for profiling. |
| `AILA_Q4E_DEMAND_MICROBATCH` | int | `0` | Demand-paged MoE prefill micro-batch size (`0` = disabled). |
| `AILA_Q4E_DEVICE_QUEUE_PROFILING` | bool | `0` | Enable SYCL queue profiling property on Qwen4Exp device queue. |
| `AILA_Q4E_EXPERT_HISTOGRAM` | bool | `0` | Collect per-layer routed expert selection histograms during runs. |
| `AILA_Q4E_EXPERT_MAJOR_PREFILL` | bool | `1` | Use expert-major prefill dispatch layout when compact tiling is enabled. |
| `AILA_Q4E_FUSE_ATTN_MLP_GR` | bool | `1` | Fuse attention/MLP gate-residual operations in `Qwen4ExpForward`. |
| `AILA_Q4E_GDN_FUSED_SCAN` | bool | `1` | Use fused GDN chunk scan kernel (`GdnChunkOps.cpp`). |
| `AILA_Q4E_GDN_HISTORY_FUSED` | bool | `1` | Fuse GDN history update during Qwen4Exp prefill. |
| `AILA_Q4E_GPU_Q8_ADAPTIVE_WG` | int | `0` | Override work-group size for adaptive GPU Q8 MoE decode (`0` = auto). |
| `AILA_Q4E_GPU_Q8_FAST_RTE` | bool | `0` | Use fast round-to-nearest-even in GPU Q8 MoE decode kernels. |
| `AILA_Q4E_HC_DECODE_DOWN_WG` | int | `256` | Work-group size for Hyper-Connection decode down-projection. |
| `AILA_Q4E_HC_SUBMIT_TIMING` | bool | `0` | Log host submission timing for Hyper-Connection operations. |
| `AILA_Q4E_HOST_ARENA_PREFETCH` | bool | `1` | Prefetch upcoming chunks while filling `Qwen4ExpHostArena`. |
| `AILA_Q4E_HOST_ARENA_PREFETCH_ASYNC` | bool | `1` | Run `Qwen4ExpHostArena` file prefetch asynchronously. |
| `AILA_Q4E_HOST_ARENA_PREFETCH_CHUNK_KB` | int | `1024` | Prefetch chunk size in KiB (`64..16384`) for `Qwen4ExpHostArena`. |
| `AILA_Q4E_HOST_ARENA_PREFETCH_LOOKAHEAD` | int | `1` | Prefetch lookahead chunks (`1..2`) for `Qwen4ExpHostArena`. |
| `AILA_Q4E_JOIN_RELEASE` | bool | `1` | Release staging/CPU join fences as early as possible in Qwen4Exp MoE dispatch. |
| `AILA_Q4E_L0_SDPA_SPLIT` | int | `64` | SDPA split-K tile size (`32..128`) in Qwen4Exp MTP L0 draft replay. |
| `AILA_Q4E_LOAD_TIMING` | bool | `0` | Log detailed Qwen4Exp model and host-arena load timing breakdowns. |
| `AILA_Q4E_LOG_DISPATCH` | bool | `0` | Log Qwen4Exp per-forward dispatch path selection. |
| `AILA_Q4E_MOE_FRONT_FUSED` | bool | `1` | Fuse front-end MoE router/normalization operations in Qwen4Exp decode and L0 replay. |
| `AILA_Q4E_MTP_BOUNDARY_DUMP` | bool | `0` | Dump MTP speculative boundary tensors for parity debugging (`Model.cpp`). |
| `AILA_Q4E_PLE_ASYNC` | bool | `1` | Run PLE N-gram lookup asynchronously overlapped with layer execution. |
| `AILA_Q4E_PRED_IDS_ONLY` | bool | `1` | Predict/transfer only required expert IDs in Qwen4Exp prefill routing. |
| `AILA_Q4E_PREFILL_ACT_SLM` | bool | `0` | Cache prefill MoE activations in SLM (`MoePrefillOps.cpp`). |
| `AILA_Q4E_PREFILL_ATTN_TILE` | int | `0` | Override Qwen4Exp prefill attention tile size (`0` = auto). |
| `AILA_Q4E_PREFILL_EXPERT_TIMING` | bool | `0` | Log per-stage timing for Qwen4Exp prefill MoE expert execution. |
| `AILA_Q4E_PREFILL_EXPERT_XMX_C1_F32` | bool | `0` | Use FP32 intermediate C1 buffer in `MoeExpertXmx` prefill GEMM. |
| `AILA_Q4E_PREFILL_EXPERT_XMX_ROWS` | int | `4096` | Maximum chunk row count (`>= 16`) per `MoeExpertXmx` prefill dispatch. |
| `AILA_Q4E_PREFILL_EXPERT_XMX_W_F16` | bool | `0` | Use FP16 dequantized weights in `MoeExpertXmx` prefill GEMM. |
| `AILA_Q4E_PREFILL_EXPERT_XMX_W_KN` | bool | `0` | Use `[K, N]` weight layout in `MoeExpertXmx` prefill GEMM. |
| `AILA_Q4E_PREFILL_STAGING_BANKS` | int | `staging_banks` | Override number of GPU staging banks used during Qwen4Exp prefill. |
| `AILA_Q4E_PROFILE_COMPONENTS` | bool | `0` | Log per-component Qwen4Exp forward timing breakdown. |
| `AILA_Q4E_QSA_KV_GROUPED` | bool | unset (auto) | Override grouped KV layout for QSA attention (`AttentionOps.cpp`). |
| `AILA_Q4E_ROUTE_REPLAY_COUNT` | bool | `0` | Log router replay counts in `Qwen4ExpForward`. |
| `AILA_Q4E_STAGEIN_HOIST` | bool | `1` | Hoist cold-expert stage-in scheduling earlier in Qwen4Exp decode. |
| `AILA_Q4E_STAGE_COPY_PARALLEL` | bool | `1` | Parallelize staging copy preparation in `Qwen4ExpAdaptiveCache`. |
| `AILA_Q4E_STAGE_DIRECT_ARENA` | bool | `1` | Stage cold experts directly from `Qwen4ExpHostArena` without intermediate copy. |
| `AILA_Q4E_TRACE_MARKERS` | bool | `0` | Emit detailed Qwen4Exp forward trace markers. |
| `AILA_Q4E_VERIFY_CPU_MERGE_LOG` | bool | `0` | Log CPU merge statistics for batched verification windows. |
| `AILA_Q4E_VERIFY_GDN_ORDER` | bool | `0` | Verify GDN evaluation order consistency across MTP and prefill paths. |
| `AILA_Q4E_VERIFY_SMALL_ROWS` | bool | `0` | Route 2..4-row verification windows (including LM head and QSA indexer) through per-row decode GEMVs. |
| `AILA_Q4E_WEIGHT_REUSE` | bool | `1` | Enable multi-token weight reuse in Qwen4Exp MoE prefill dispatch. |
| `AILA_Q4E_WINDOW_ACCOUNT_LOG` | bool | `0` | Log speculative window token accounting diagnostics (`Request.cpp`). |
| `AILA_QSA_BATCHED_PREFILL` | bool | `1` | Enable batched QSA prefill attention path (`Qwen4ExpPrefill.cpp`). |
| `AILA_QSA_BLOCK_NATIVE` | bool | `1` | Use block-native QSA KV layout and kernels (`Qwen4ExpForward.cpp` / `Qwen4ExpPrefill.cpp`). |
| `AILA_QSA_K_ONLY_PROJ` | bool | `1` | Use K-only projection optimization in QSA prefill (`Qwen4ExpPrefill.cpp`). |
| `AILA_QSA_SELECTOR` | int | `-1` (auto) | Override QSA block selector kernel implementation (`QsaIndexerOps.cpp`). |
| `AILA_QSA_XMX_BLOCK_SCORES` | bool | `1` | Use XMX-accelerated QSA compressed-K block scoring (`QsaIndexerOps.cpp`). |
| `AILA_DFLASH2_LOG_STATS` | bool | `0` | Log per-step DFlash2 acceptance and timing statistics (`DFlash2Runtime.cpp`). |
| `AILA_MUSEGLIMMER_DFLASH2_PREFILL_CHUNK` | int | `256` | Maximum chunk size used when capturing MuseGlimmer DFlash2 prefill context (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_ADAPTIVE_MIN_ROWS` | int | `4` | Minimum verify rows when `AILA_MUSE_ADAPTIVE_VERIFY=1` (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_ADAPTIVE_VERIFY` | int | `0` | Enable confidence-based adaptive verify length cutoff for MuseGlimmer DFlash2 (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_DRAFT_TREES` | bool | `1` | Enable draft tree verification in MuseGlimmer batched DFlash2 rounds (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_DRAFT_TREE_CHILDREN` | int | `6` | Maximum branching factor per node in MuseGlimmer DFlash2 draft trees (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_LOG_MARGINS` | bool | `0` | Log per-slot DFlash2 draft margins/probabilities during MuseGlimmer decode (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_LOOKUP_MAX_NGRAM` | int | `8` | Maximum suffix n-gram length for zero-VRAM MuseGlimmer prompt lookup (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_LOOKUP_MIN_NGRAM` | int | `4` | Minimum suffix n-gram length for zero-VRAM MuseGlimmer prompt lookup (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_LOOKUP_SPEC_S0` | int | `0` | Enable speculative Stage 0 prefetch during confident MuseGlimmer prompt-lookup streaks (`DFlash2Runtime.cpp`; off by default to preserve `Session::ForwardWindow` committed-length invariant on PP=2). |
| `AILA_MUSE_LOOKUP_WINDOW` | int | `4096` | Lookback token window for MuseGlimmer prompt lookup (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_PROMPT_LOOKUP` | int | `1` | Enable zero-VRAM prompt lookup inside MuseGlimmer DFlash2 greedy decode (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_SUFFIX_DRAFTER` | bool | `1` | Use dual-hash `SuffixDrafter` (3-gram + 8-gram, cursor lock-on, `learn_rename`) for MuseGlimmer greedy prompt lookup (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_SPECPP_DRAFT_TREES` | bool | `1` | Enable draft trees during MuseGlimmer PP speculative ping-pong (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_SPEC_PP_PROF` | bool | `0` | Log Stage 0/Stage 1 timing breakdowns during MuseGlimmer PP speculative ping-pong (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_VB_BATCH_GREEDY` | bool | `1` | Use batched greedy argmax across MuseGlimmer verify-batch rows (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_VB_PROF` | bool | `0` | Log per-round timing breakdowns for MuseGlimmer verify batches (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_VERIFY_BATCH_MIN_C` | int | `4` | Minimum concurrent sessions (`2..4`) required to enter MuseGlimmer verify batching (`Scheduler.cpp`; default `4` so `SpecPingPong` handles `c=2..3`). |
| `AILA_MUSE_VERIFY_LOW_PATIENCE` | int | `1` | Consecutive low-confidence slots before adaptive verify cutoff (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_VERIFY_MARGIN_THR` | float | `1.5` | Greedy margin threshold for MuseGlimmer adaptive verify cutoff (`DFlash2Runtime.cpp`). |
| `AILA_MUSE_VERIFY_PROB_THR` | float | `0.35` | Sampling probability threshold for MuseGlimmer adaptive verify cutoff (`DFlash2Runtime.cpp`). |
