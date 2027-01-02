# Shared-Inference IPC v2 Protocol & Implementation

IPC v2 connects host processes (`AilaServer`, `AilaShared.dll`, `AilaInference.dll`) to an isolated `AilaWorker` process over three inherited pipes (Windows anonymous inherited pipes via `CreatePipe()` or Linux POSIX pipes), providing multi-session multiplexing, bounded flow control, cancellation, and device-domain fault isolation.

## 1. Architecture & Code Boundaries

- **Protocol (`src/ipc/InferenceProtocol.*`)**: Frame encoding/decoding, handshake schema, capability negotiation, and validation.
- **Host client (`src/runtime/InferenceClient.*`)**: Worker spawn, pipe I/O threads, correlation ID tracking, cumulative ACKs, and error propagation.
- **Worker core (`src/worker/InferenceWorker.cpp`)**: Request dispatch, shared-model `Session` / `Scheduler` integration, structured log forwarding, and graceful shutdown.
- **Shared memory (`src/ipc/SharedMemorySegment.*`)**: Cross-process named SHM used by `session_state_transfer_v1` for PD disaggregation (`Local\<key>` on Windows, POSIX `shm_open` on Linux).

## 2. Handshake & Capabilities

On launch, host and worker validate protocol version, build identity (`build_info.json`), and capability flags. Core and optional capabilities include:

- **Base & lifecycle**: `token_requests_v1`, `multi_inflight_v1`, `session_lifecycle_v1`, `session_context_v1`, `domain_epoch_v1`, `cumulative_ack_v1`, `worker_log_control_v1`.
- **Execution, limits & telemetry**: `continuous_batching_v1`, `allocation_limits_v1`, `runtime_memory_v1`, `engine_telemetry_v1`, `extended_context_v1`, `extended_generation_v1`, `extended_generation_v2`, `extended_sessions_v1`, `host_sampling_v1`.
- **Reasoning & multimodal**: `thinking_budget_v1`, `thinking_budget_close_once_v1`, `vision_chat_v1`, `vision_images_16_v1` (raises per-request vision image cap from 8 to 16), `vision_inline_bytes_v1` (streams encoded image bytes inline in `session.vision_encode` via `frame.attachment` + `imageByteLengths` up to `maxAttachmentBytes`, falling back to `imagePaths` when absent or oversized).
- **Model backends**: `qwen3_nf4_bf16_kv`, `qwen3_bf16_bf16_kv`, `qwen35_nf4_bf16_kv`, `qwen35_bf16_bf16_kv`, `qwen4exp_nf4_bf16_kv`, `qwen4exp_nf4_int8_kv`, `muse_glimmer_mlx4_bf16_kv`, `muse_glimmer_nf4_bf16_kv`, `mistral_large5_mxfp4_bf16_kv`, `dory2_bf16_bf16_kv`, `dory2_mlx_bf16_kv`.
- **PD, state snapshot & VRAM yield**: `prefill_only_v1`, `session_state_transfer_v1`, `state_snapshot_v2` (unified `AILASS01` envelope with SHA-256 model fingerprint, truncation/checkpoint metadata, and direct file streaming via `transfer_file_path`), `worker_trim_memory_v1` (`worker.trim_memory` for Level 1 VRAM yield), `legacy_prefill_logits_v1`.

Optional capabilities leave the wire shape unchanged when unused. If a client requests a capability absent on an older worker, it rejects the request locally before sending.

## 3. Framing, Ownership & Completion

- Every frame carries a length prefix, message type, correlation/request ID, and JSON (or bounded binary) payload. Worker events cover `EventKind::Token`, `EventKind::Terminal`, `EventKind::DomainFault`, `EventKind::Log`, and `EventKind::Telemetry` (structured runtime telemetry under `engine_telemetry_v1`; `model.load` also populates optional `ModelInfo.telemetry`).
- Object ownership is strictly scoped to handle IDs (sessions, requests, epochs). A request completes only once its terminal frame (`completed`, `cancelled`, or `failed`) is emitted.
- Wire methods (`MethodNames`):
  - **Worker & model**: `worker.configure`, `worker.query`, `worker.set_log_level`, `worker.memory_query`, `worker.trim_memory`, `worker.shutdown`, `model.load`, `handle.release`.
  - **Session**: `session.create`, `session.query`, `session.reset`, `session.truncate`, `session.vision_encode`, `session.vision_apply`, `session.export_state`, `session.import_state`, `session.release_transfer`.
  - **Request**: `request.submit` (supports optional `thinkingBudget` and `toolCallGuard` fields), `request.cancel`, `request.query`, `request.ack`.

## 4. Flow Control & Backpressure

- Output streams operate under **bounded in-flight credits** with cumulative ACKs (`cumulative_ack_v1`) and fair scheduling across concurrent sessions.
- Slow consumers stall only their own request credit window; worker callbacks never execute user code or block pipe writers indefinitely.
- Log forwarding uses a bounded ring/queue (`worker_log_control_v1`); slow log sinks may drop entries without stalling inference.

## 5. Error Semantics, Epochs & Shutdown

- **Local request errors** (validation, capacity, busy, unsupported feature) fail only that request and keep the worker alive.
- **Device-domain faults** (synchronous `sycl::exception`, `aurex::AurexException`, or failed cleanup drain) record the first root cause, advance the domain `epoch`, fail active requests as `RuntimeFault`, and block further GPU submission on that worker.
- **Graceful shutdown** drains in-flight cancellations, releases SHM handles and sessions, and joins reader/writer threads before DLL unload or process exit.

## 6. Legacy Worker Mode

Legacy text C ABI callers can opt into the shared-session worker via `AILA_LEGACY_TEXT_V2` (`--ffi-worker-v2`); see [async-c-api.md](async-c-api.md).

## 7. Verification

```powershell
# CPU / ABI protocol, client, pipe, worker, and fault tests
ctest --test-dir build-dg2 -R '^Aila(Inference(Protocol|Client|Pipe|Worker)|RuntimeFault|Scheduler)Tests$' --output-on-failure

# GPU IPC session tests (run serially; set model env vars as needed)
# AILA_QWEN35_TEST_MODEL=<dir> AILA_QWEN35_BF16_TEST_MODEL=<dir>
ctest --test-dir build-dg2 -C Release -R '^AilaQwen3(5(Bf16)?)?IpcSessionTests$' --output-on-failure
```
