# Asynchronous Token C ABI (`AilaInference.dll`)

`AilaInference.dll` provides a stable, token-streaming C ABI backed by an isolated `AilaWorker` process over [IPC v2](ipc-v2.md). For the synchronous/general-purpose C ABI (`AilaShared.dll`, `aila_api.h`), see [C_API.md](C_API.md).

## 1. Versioning & Struct Rules

- All top-level structs begin with `struct_size` and `abi_version` (`AILA_INFERENCE_ABI_VERSION == 1`, independent from the IPC protocol version).
- Three options structs provide default initializer helpers; input `reserved` fields must be `0`.
- Version 1 accepts larger future structs by reading/writing only the known prefix.

## 2. Backends & Entry Points

- Supported backend enum values: `AILA_INFERENCE_QWEN3_NF4`, `AILA_INFERENCE_QWEN3_BF16`, `AILA_INFERENCE_QWEN35_NF4`, `AILA_INFERENCE_QWEN35_BF16`, `AILA_INFERENCE_QWEN4EXP_NF4`.
- Start with `aila_inference_client_start_with_batching()` (or legacy default width) and submit requests streaming `AILA_INFERENCE_EVENT_TOKEN` events until terminal status (`AILA_INFERENCE_COMPLETED`, `AILA_INFERENCE_REQUEST_FAILED`, `AILA_INFERENCE_TIMEOUT`, etc.).
- Metadata and observability structs: `AilaInferenceSessionInfo`, `AilaInferenceRuntimeMemoryInfo`, `AilaInferenceLogEvent`.
- Extended generation limits use `AILA_INFERENCE_EXTENDED_MAX_GENERATED_TOKENS` (`extended_generation_v1`).

## 3. Lifecycle, Threading & Logging

- Events and log callbacks fire from bounded host dispatcher threads (up to 256 queued items for async dispatch); callbacks must not re-enter destroying calls or block indefinitely.
- Worker log delivery honours `aila_set_log_level()` before load and at runtime (`worker_log_control_v1`); slow sinks may drop log messages without stalling inference.
- Worker faults advance the domain epoch and surface cleanly to pending requests; log reader threads join before DLL unload.

## 4. Legacy Text C ABI Shared-Session Adapter

When `AILA_LEGACY_TEXT_V2=1` is set, legacy text calls on `AilaShared.dll` route multiple engines through one shared `AilaWorker` process via `AilaInference.dll` (set `AILA_RUNTIME_DLL_DIR` on Windows so host DLLs stay isolated):

- Resource bounds are configurable via `AILA_LEGACY_TEXT_MAX_SESSIONS`, `AILA_LEGACY_TEXT_MAX_DEVICE_BYTES`, `AILA_LEGACY_TEXT_MAX_PINNED_HOST_BYTES`, `AILA_LEGACY_TEXT_MAX_SESSION_HOST_BYTES`, and `AILA_LEGACY_TEXT_MAX_SESSION_CACHE_BYTES`.
- Plain-text model media rejections return `AILA_ERR_INVALID_ARGUMENT` without disturbing sibling sessions.
- Logs from the shared worker are deduplicated across engines (not guaranteed 1:1 identical to four separate legacy worker processes).

## 5. Verification

```powershell
ctest --test-dir build-dg2 -R '^AilaInference(CHeader|CApi|Client|Pipe)Tests$' --output-on-failure
ctest --test-dir build-dg2 -R '^AilaLegacyText(Session|Api)Tests$' --output-on-failure
```
