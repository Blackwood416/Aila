# Execution Resources, Memory Snapshots & Execution Tracing

## 1. Execution Resources & Allocation Quotas (`allocation_limits_v1`)

Aila tracks explicit device USM, pinned host, and session host payload allocations against optional upper bounds (passed via server flags `--max-device-bytes`, `--max-pinned-host-bytes`, `--max-session-host-bytes`, C ABI options, or legacy env vars `AILA_LEGACY_TEXT_MAX_DEVICE_BYTES`, `AILA_LEGACY_TEXT_MAX_PINNED_HOST_BYTES`, `AILA_LEGACY_TEXT_MAX_SESSION_HOST_BYTES`, `AILA_LEGACY_TEXT_MAX_SESSION_CACHE_BYTES`, `AILA_LEGACY_TEXT_MAX_SESSIONS`).

- Quotas apply to Aila-managed allocations (they are not OS total-RSS or driver-wide VRAM caps).
- Exhausting a quota fails the admitting request/session cleanly without tearing down unrelated sessions or triggering a device-domain fault.
- Reservations are released on cancellation, session teardown, or error unwinding.
- Cross-backend P1 global resource controls (canonical `AILA_VRAM_RESERVE_MB`, `AILA_HOST_RAM_BUDGET_MB`, `AILA_CPU_THREADS`, `AILA_ARENA_FILL_THREADS`, `AILA_PREFILL_CHUNK`, `AILA_GPU_LAYERS`, `AILA_SKIP_VISION`, and `AILA_HOST_ARENA_LARGE_PAGES`, with legacy backend-specific alias fallback such as `AILA_Q4E_VRAM_RESERVE_MB`) are resolved centrally in `src/base/ResourceConfig.hpp`.

## 2. Runtime Memory Snapshots (`runtime_memory_v1`)

- Exposes current and peak device USM, pinned host, and session host bytes via C++, the async C ABI (`AilaInferenceRuntimeMemoryInfo`, `AILA_INFERENCE_MEMORY_READY`), `GET /health`, and `GET /api/telemetry`.
- `AilaServer` performs lightweight background sampling (configurable via `--memory-sample-ms`) without synchronizing the GPU queue.

## 3. Persistent Execution Tracing

Enabled by `AILA_EXECUTION_TRACE_DIR=<dir>` (via the process environment, `AilaServer --env AILA_EXECUTION_TRACE_DIR=<dir>`, or `restart_required.env`). Note: `--execution-trace` exists only on `tools/server/service_benchmark.py` in `--mode probe` (which forwards it via `AILA_EXECUTION_TRACE_DIR`), not on `AilaServer`:

- Records persistent stage-level JSONL entries across startup, load, prefill, decode, cancellation, and shutdown (including unclosed scopes on crash or non-zero exit).
- Trace writes are flushed outside hot GPU locks; flush failures are surfaced cleanly without masking primary inference errors.
- Offline inspection helper: `tools/diagnostics/execution_trace.py`.

## 4. Verification

```powershell
ctest --test-dir build-dg2 -R '^Aila(ExecutionResources|SessionMemory|ModelAllocation|RuntimeFault|ResourceConfig)Tests$' --output-on-failure
ctest --test-dir build-dg2 -L 'cpu|abi' --output-on-failure
```
