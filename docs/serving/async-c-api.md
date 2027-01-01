# Asynchronous Token C ABI (`AilaInference.dll`)

`AilaInference.dll` provides a stable, pull-based asynchronous token C ABI declared in `include/aila_inference.h` and backed by an isolated `AilaWorker` process over [IPC v2](ipc-v2.md). For the synchronous/general-purpose C ABI (`AilaShared.dll`, `include/aila_api.h`), see [C_API.md](C_API.md).

## 1. Header, Versioning & Struct Rules

- **Public header**: `include/aila_inference.h` (C99 and C++17 compatible, default 8-byte ABI packing via `#pragma pack(push, 8)`).
- **Strings and ownership**: All strings are UTF-8. Input pointers are borrowed only until the call returns. All output storage belongs to the caller; no C++ objects cross the ABI boundary.
- **ABI constants**:
  - `AILA_INFERENCE_ABI_VERSION` (`1u`) — independent from the IPC protocol version.
  - `AILA_INFERENCE_MESSAGE_BYTES` (`1025u`) — fixed UTF-8 error/status/log message buffer size (including trailing NUL).
  - `AILA_INFERENCE_EPOCH_BYTES` (`33u`) — fixed UTF-8 worker epoch buffer size (including trailing NUL).
  - `AILA_INFERENCE_MAX_HANDLES` (`4096u`) — handle table limit.
  - `AILA_INFERENCE_EXTENDED_MAX_GENERATED_TOKENS` (`32768u`) — optional `extended_generation_v1` ceiling (defaults remain `1024`; prompt + generation must still fit context and the negotiated outstanding-token reservation).
- **Struct headers**: Every top-level struct begins with `uint32_t struct_size` and `uint32_t abi_version` (`AILA_INFERENCE_ABI_VERSION`). Version 1 accepts a larger `struct_size`, ignores its unknown tail, and writes only the known prefix. Reserved input fields must be zero.
- **Option defaults**: `AilaInferenceClientOptions`, `AilaInferenceModelOptions`, and `AilaInferenceRequestOptions` provide default initializers (`aila_inference_default_*_options`) that accept the caller's `sizeof(...)` and preserve unknown tail bytes. Passing `NULL` for options uses defaults.
- **Error output**: `AilaInferenceError* error` is optional (`NULL` allowed). When supplied, its `struct_size` and `abi_version` header must be initialized. Each call clears and fills its own `error`; there is no process- or thread-local last-error state. Valid `out_handle` storage is zeroed before any potentially failing operation.
- **Typed handles**:
  ```c
  typedef uint64_t AilaInferenceClientHandle;
  typedef uint64_t AilaInferenceModelHandle;
  typedef uint64_t AilaInferenceSessionHandle;
  typedef uint64_t AilaInferenceRequestHandle;
  ```
  `0` is never a live handle. Handles are process/DLL-instance local, typed, generation-checked, and never rebound to a different Worker epoch.

## 2. Concurrency, Status, Timeout & Logging Contracts

- **Return codes vs. request lifecycle states**:
  - `AilaInferenceResult` is the **function return code** of every C ABI call. `AILA_INFERENCE_OK` (0), `AILA_INFERENCE_TIMEOUT` (1), and `AILA_INFERENCE_END_OF_STREAM` (2) are normal read outcomes.
  - `AilaInferenceRequestStatus` is the **request lifecycle state** reported inside `AilaInferenceProgress` (`QUEUED`, `PREFILL`, `DECODE`, `FINALIZING`, `COMPLETED`, `CANCELLED`, `FAILED`). Do not conflate `AilaInferenceResult` return codes with `AilaInferenceRequestStatus` states.
- **Timeouts never cancel**:
  - For RPC calls (`client_query_memory`, `client_set_log_level`, `client_shutdown`, `model_load`, `session_create`, `session_query`, `session_reset`, `session_truncate`, `request_submit`, `request_submit_with_policy`, `request_prefill`, `request_cancel`, `request_query`), `timeout_ms == 0` uses the configured client timeout.
  - For pull-based reads (`aila_inference_request_read` and `aila_inference_client_read_log`), `timeout_ms == 0` is a nonblocking poll.
  - Returning `AILA_INFERENCE_TIMEOUT` **does not cancel** an in-flight request, a submitted session mutation (`session_reset` / `session_truncate`), or a submitted log-level change (`client_set_log_level`). For timed-out session mutations, query the session until idle (`busy == 0`) before deciding whether another operation is needed.
- **Pull-based token streaming (no host callbacks on I/O threads)**:
  - `AilaInference.dll` does **not** invoke caller callbacks on connection I/O or GPU threads. Callers pull token and terminal events via `aila_inference_request_read`.
  - Only **one reader per Request** may be active at a time; an overlapping `aila_inference_request_read` returns `AILA_INFERENCE_BUSY`.
  - Output headers are validated before consuming any event. Each `AILA_INFERENCE_OK` read returns exactly one `AILA_INFERENCE_EVENT_TOKEN` or `AILA_INFERENCE_EVENT_TERMINAL` event; subsequent reads after the terminal event return `AILA_INFERENCE_END_OF_STREAM`.
  - Independent Requests may be read concurrently, and all other operations may overlap with `aila_inference_request_read`.
- **Pull-based Worker logging**:
  - Worker logs are pulled via `aila_inference_client_read_log` from a separate bounded host queue (**64 KiB** by default). Only **one log reader per Client** may be active at a time; overlap returns `AILA_INFERENCE_BUSY`.
  - On host queue overflow, new logs are dropped (counted in `dropped_logs`) without blocking inference or consuming token credit.
  - Queued logs can still be drained after shutdown or fault until `AILA_INFERENCE_END_OF_STREAM` is returned; consult `aila_inference_client_snapshot` for connection failure details.
  - Adjust Worker log verbosity at runtime with `aila_inference_client_set_log_level` (`worker_log_control_v1`: `0=debug`, `1=info`, `2=warning`, `3=error`), which applies to the entire shared Worker across all Models and Sessions.
- **Release vs. Shutdown & DLL unload**:
  - All `*_release` functions are nonblocking and treat handle `0` as a no-op; stale or wrong-type handles fail.
  - Releasing a parent handle (`client`, `model`, `session`) leaves previously created child handles usable; releasing a Client discards queued logs and wakes any pending `aila_inference_client_read_log`.
  - `aila_inference_request_release` immediately asks the private connection to cancel and drain the request, even while a reader owns it.
  - `aila_inference_client_shutdown` explicitly stops the Worker connection and is distinct from `aila_inference_client_release`. Releasing the last owner also initiates asynchronous shutdown.
  - Before unloading `AilaInference.dll`, finish all in-flight API calls, shut down all clients, and release every handle.

## 3. Enumerations

### `AilaInferenceResult`

Function return codes. `AILA_INFERENCE_TIMEOUT` and `AILA_INFERENCE_END_OF_STREAM` are normal read outcomes.

```c
enum AilaInferenceResult {
    AILA_INFERENCE_OK = 0,
    AILA_INFERENCE_TIMEOUT = 1,
    AILA_INFERENCE_END_OF_STREAM = 2,
    AILA_INFERENCE_INVALID_ARGUMENT = 3,
    AILA_INFERENCE_INVALID_HANDLE = 4,
    AILA_INFERENCE_BUSY = 5,
    AILA_INFERENCE_RESOURCE_LIMIT = 6,
    AILA_INFERENCE_CONTEXT_OVERFLOW = 7,
    AILA_INFERENCE_UNSUPPORTED = 8,
    AILA_INFERENCE_CLOSED = 9,
    AILA_INFERENCE_PROTOCOL_ERROR = 10,
    AILA_INFERENCE_RUNTIME_FAULT = 11,
    AILA_INFERENCE_REQUEST_FAILED = 12,
    AILA_INFERENCE_INTERNAL_ERROR = 13,
    AILA_INFERENCE_OUT_OF_MEMORY = 14,
    AILA_INFERENCE_STALE_EPOCH = 15
};
```

### `AilaInferenceRemoteError`

Stable remote error numbers reported over IPC, separate from `AilaInferenceResult`.

```c
enum AilaInferenceRemoteError {
    AILA_INFERENCE_REMOTE_NONE = 0,
    AILA_INFERENCE_REMOTE_INVALID_ARGUMENT = 1,
    AILA_INFERENCE_REMOTE_BUSY = 2,
    AILA_INFERENCE_REMOTE_CONTEXT_OVERFLOW = 3,
    AILA_INFERENCE_REMOTE_UNSUPPORTED_MODEL = 4,
    AILA_INFERENCE_REMOTE_RESOURCE_LIMIT = 5,
    AILA_INFERENCE_REMOTE_RUNTIME_FAULT = 6,
    AILA_INFERENCE_REMOTE_SCHEDULER_STOPPED = 7,
    AILA_INFERENCE_REMOTE_UNSUPPORTED_PROTOCOL = 8,
    AILA_INFERENCE_REMOTE_UNSUPPORTED_CAPABILITY = 9,
    AILA_INFERENCE_REMOTE_STALE_EPOCH = 10,
    AILA_INFERENCE_REMOTE_INVALID_HANDLE = 11,
    AILA_INFERENCE_REMOTE_PROTOCOL_ERROR = 12,
    AILA_INFERENCE_REMOTE_REQUEST_FAILED = 13,
    AILA_INFERENCE_REMOTE_TRANSPORT_ERROR = 14
};
```

### `AilaInferenceBackend`

Supported model backend identifiers passed to `aila_inference_model_load`.

```c
enum AilaInferenceBackend {
    AILA_INFERENCE_QWEN3_NF4 = 1,
    AILA_INFERENCE_QWEN35_NF4 = 2,
    AILA_INFERENCE_QWEN35_BF16 = 3,
    AILA_INFERENCE_QWEN4EXP_NF4 = 4,
    AILA_INFERENCE_QWEN3_BF16 = 5,
    AILA_INFERENCE_MUSE_GLIMMER_MLX4 = 6,
    AILA_INFERENCE_MISTRAL_LARGE5_MXFP4 = 7,
    AILA_INFERENCE_DORY2_BF16 = 8,
    AILA_INFERENCE_DORY2_MLX = 9
};
```

### `AilaInferenceRequestStatus`

Request lifecycle states reported in `AilaInferenceProgress.status`.

```c
enum AilaInferenceRequestStatus {
    AILA_INFERENCE_QUEUED = 0,
    AILA_INFERENCE_PREFILL = 1,
    AILA_INFERENCE_DECODE = 2,
    AILA_INFERENCE_FINALIZING = 3,
    AILA_INFERENCE_COMPLETED = 4,
    AILA_INFERENCE_CANCELLED = 5,
    AILA_INFERENCE_FAILED = 6
};
```

### `AilaInferenceEndReason`

Terminal reason reported in `AilaInferenceProgress.end_reason`.

```c
enum AilaInferenceEndReason {
    AILA_INFERENCE_END_NONE = 0,
    AILA_INFERENCE_END_LENGTH = 1,
    AILA_INFERENCE_END_STOP_TOKEN = 2,
    AILA_INFERENCE_END_CANCELLED = 3,
    AILA_INFERENCE_END_OUTPUT_BACKPRESSURE = 4,
    AILA_INFERENCE_END_SCHEDULER_STOPPED = 5,
    AILA_INFERENCE_END_RUNTIME_FAULT = 6,
    AILA_INFERENCE_END_FAILED = 7
};
```

### `AilaInferenceDomainStatus`

Worker domain lifecycle status reported in `AilaInferenceClientInfo.domain_status`.

```c
enum AilaInferenceDomainStatus {
    AILA_INFERENCE_DOMAIN_STARTING = 0,
    AILA_INFERENCE_DOMAIN_READY = 1,
    AILA_INFERENCE_DOMAIN_STOPPING = 2,
    AILA_INFERENCE_DOMAIN_FAULTED = 3,
    AILA_INFERENCE_DOMAIN_CLOSED = 4
};
```

### `AilaInferenceMemoryState`

Worker runtime memory snapshot state reported in `AilaInferenceRuntimeMemoryInfo.state`.

```c
enum AilaInferenceMemoryState {
    AILA_INFERENCE_MEMORY_UNINITIALIZED = 0,
    AILA_INFERENCE_MEMORY_BUSY = 1,
    AILA_INFERENCE_MEMORY_READY = 2
};
```

### `AilaInferenceEventKind`

Event discriminator in `AilaInferenceEvent.kind`.

```c
enum AilaInferenceEventKind {
    AILA_INFERENCE_EVENT_NONE = 0,
    AILA_INFERENCE_EVENT_TOKEN = 1,
    AILA_INFERENCE_EVENT_TERMINAL = 2
};
```

### `AilaInferenceThinkingPolicy`

Thinking-budget re-open policy for `AilaInferenceRequestPolicy.thinking_policy`.

```c
enum AilaInferenceThinkingPolicy {
    AILA_INFERENCE_THINKING_LIMIT_EACH_REOPEN = 0,
    AILA_INFERENCE_THINKING_CLOSE_ONCE = 1
};
```

### `AilaInferenceSamplingPolicy`

Sampler placement policy for `AilaInferenceRequestPolicy.sampling_policy`.

```c
enum AilaInferenceSamplingPolicy {
    AILA_INFERENCE_SAMPLING_AUTO = 0,
    AILA_INFERENCE_SAMPLING_HOST = 1
};
```

### `AilaInferencePrefillLogitsPolicy`

Prefill logits row selection for `AilaInferenceRequestPolicy.prefill_logits_policy`. New callers should keep `AILA_INFERENCE_PREFILL_LOGITS_LAST`.

```c
enum AilaInferencePrefillLogitsPolicy {
    AILA_INFERENCE_PREFILL_LOGITS_LAST = 0,
    AILA_INFERENCE_PREFILL_LOGITS_LEGACY = 1
};
```

## 4. Structures

All structs are packed with `#pragma pack(push, 8)`.

### `AilaInferenceError`

```c
typedef struct AilaInferenceError {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t code;
    uint32_t remote_error;
    char message[AILA_INFERENCE_MESSAGE_BYTES];
} AilaInferenceError;
```

### `AilaInferenceClientOptions`

```c
typedef struct AilaInferenceClientOptions {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t handshake_timeout_ms;
    uint32_t command_timeout_ms;
    uint32_t shutdown_timeout_ms;
    uint32_t max_active_requests;
    uint32_t max_outstanding_requests;
    uint32_t max_prompt_tokens;
    uint32_t max_generated_tokens;
    uint32_t max_sessions;
    uint32_t max_retained_request_handles;
    uint32_t max_buffered_tokens_per_request;
    uint32_t token_window;
    uint32_t max_prefill_chunk_size;
    uint64_t max_outstanding_tokens;
    uint64_t max_session_cache_bytes;
    uint32_t reserved[8];
} AilaInferenceClientOptions;
```

### `AilaInferenceModelOptions`

```c
typedef struct AilaInferenceModelOptions {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_sequence_length;
    uint32_t max_sessions;
    uint64_t max_session_cache_bytes;
    uint32_t allocation_limits_enabled; /* 0/1; when 0 all three limits must be 0 */
    uint32_t reserved0;
    uint64_t max_device_bytes;          /* explicit USM; 0 = no byte ceiling */
    uint64_t max_pinned_host_bytes;     /* explicit USM; 0 = no byte ceiling */
    uint64_t max_session_host_bytes;    /* mirrors/checkpoints, not process RSS */
    uint32_t reserved[8];
} AilaInferenceModelOptions;
```

### `AilaInferenceRequestOptions`

```c
typedef struct AilaInferenceRequestOptions {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_new_tokens;
    uint32_t prefill_chunk_size;
    uint32_t do_sample;                /* 0/1 */
    uint32_t use_fixed_seed;           /* 0/1 */
    uint64_t sampling_seed;
    double temperature;
    double top_p;
    double repetition_penalty;
    double presence_penalty;
    double frequency_penalty;
    uint32_t top_k;
    uint32_t stop_token_count;
    const int32_t* stop_token_ids;
    int32_t thinking_budget_tokens;    /* -1 disabled; >=0 content token budget */
    uint32_t prompt_opens_think;        /* 0/1 */
    int32_t thinking_open_token_id;
    int32_t thinking_close_token_id;
    const int32_t* thinking_close_token_ids; /* starts with close marker, 1..16 */
    uint32_t thinking_close_token_count;
    uint32_t reserved[8];
} AilaInferenceRequestOptions;
```

### `AilaInferenceRequestPolicy`

```c
typedef struct AilaInferenceRequestPolicy {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t thinking_policy;
    uint32_t sampling_policy;
    uint32_t prefill_logits_policy;
    uint32_t reserved[3];
} AilaInferenceRequestPolicy;
```

### `AilaInferenceProgress`

Embedded inside `AilaInferenceEvent` and `AilaInferenceRequestInfo`.

```c
typedef struct AilaInferenceProgress {
    uint32_t status;
    uint32_t end_reason;
    uint32_t remote_error;
    uint32_t reserved0;
    uint64_t prompt_tokens_processed;
    uint64_t generated_tokens;
    uint64_t event_count;
    char message[AILA_INFERENCE_MESSAGE_BYTES];
} AilaInferenceProgress;
```

### `AilaInferenceEvent`

```c
typedef struct AilaInferenceEvent {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t kind;
    uint32_t local_failure;            /* 1 = host failure, not a wire terminal */
    uint64_t sequence;                 /* local failure terminal has sequence 0 */
    int32_t token_id;                  /* -1 unless kind == TOKEN */
    uint32_t delivery_abandoned;
    uint64_t delivered_tokens;
    uint64_t discarded_published_tokens;
    AilaInferenceProgress progress;
} AilaInferenceEvent;
```

### `AilaInferenceClientInfo`

```c
typedef struct AilaInferenceClientInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t domain_status;
    uint32_t reserved0;
    uint64_t outstanding_requests;
    uint64_t retained_request_handles;
    uint64_t pending_commands;
    uint64_t queued_commands;
    uint64_t reserved_tokens;
    uint64_t ingress_bytes;
    uint64_t transport_bytes;
    uint64_t peak_ingress_bytes;
    uint64_t peak_transport_bytes;
    uint64_t dropped_logs;
    char epoch[AILA_INFERENCE_EPOCH_BYTES];
    char message[AILA_INFERENCE_MESSAGE_BYTES];
} AilaInferenceClientInfo;
```

### `AilaInferenceRuntimeMemoryInfo`

Optional `runtime_memory_v1` snapshot. Byte, count, and limit fields are meaningful only when `state == AILA_INFERENCE_MEMORY_READY`. They describe explicit USM allocations (not process RSS, WDDM residency, Session host mirrors, or driver-private allocations). Lifetime peaks survive model unload and may exceed a later, lower allocation limit.

```c
typedef struct AilaInferenceRuntimeMemoryInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t state;
    uint32_t reserved0;
    uint64_t device_bytes;
    uint64_t peak_device_bytes;
    uint64_t pinned_host_bytes;
    uint64_t peak_pinned_host_bytes;
    uint64_t device_allocations;
    uint64_t pinned_host_allocations;
    uint64_t device_limit_bytes;
    uint64_t pinned_host_limit_bytes;
    char epoch[AILA_INFERENCE_EPOCH_BYTES];
} AilaInferenceRuntimeMemoryInfo;
```

### `AilaInferenceLogEvent`

Worker-wide logs have no Request identity. `event_ordinal` shares the wire connection's order with token, terminal, and fault events and may contain gaps. `message_bytes` excludes the trailing NUL; `epoch` identifies the Worker run; `dropped_logs` counts host queue overflow/release, not Worker-side drops.

```c
typedef struct AilaInferenceLogEvent {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t event_ordinal;
    uint32_t level;
    uint32_t message_bytes;
    uint64_t dropped_logs;
    char epoch[AILA_INFERENCE_EPOCH_BYTES];
    char message[AILA_INFERENCE_MESSAGE_BYTES];
} AilaInferenceLogEvent;
```

### `AilaInferenceModelInfo`

```c
typedef struct AilaInferenceModelInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t model_id;
    uint32_t vocab_size;
    uint32_t max_sequence_length;
    uint32_t backend;
    uint32_t has_memory_info;
    uint64_t session_reservation_bytes;
    uint64_t resident_device_bytes;
    uint64_t session_host_reservation_bytes;
    uint64_t max_device_bytes;
    uint64_t max_pinned_host_bytes;
    uint64_t max_session_host_bytes;
    char epoch[AILA_INFERENCE_EPOCH_BYTES];
} AilaInferenceModelInfo;
```

### `AilaInferenceSessionInfo`

```c
typedef struct AilaInferenceSessionInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t session_id;
    uint64_t model_id;
    uint32_t capacity;
    uint32_t busy;
    uint64_t cache_bytes;
    uint32_t has_context_length;
    uint32_t context_length;
    char epoch[AILA_INFERENCE_EPOCH_BYTES];
} AilaInferenceSessionInfo;
```

### `AilaInferenceRequestInfo`

```c
typedef struct AilaInferenceRequestInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t inference_id;
    uint64_t buffered_tokens;
    uint64_t last_sent_sequence;
    uint64_t last_acknowledged_sequence;
    uint32_t completion_ready;
    uint32_t reserved0;
    char epoch[AILA_INFERENCE_EPOCH_BYTES];
    AilaInferenceProgress progress;
} AilaInferenceRequestInfo;
```

## 5. API Reference

### Version & Option Initializers

#### `aila_inference_abi_version`

```c
uint32_t aila_inference_abi_version(void);
```

Returns the ABI version implemented by the loaded `AilaInference.dll` (`AILA_INFERENCE_ABI_VERSION`).

#### `aila_inference_build_id`

```c
const char* aila_inference_build_id(void);
```

Returns the static UTF-8 build identity string of the DLL. The spawned `AilaWorker` executable must match this build ID.

#### `aila_inference_default_client_options`

```c
int32_t aila_inference_default_client_options(
    AilaInferenceClientOptions* options, uint32_t struct_size);
```

Initializes `options` with default client limits and timeouts while preserving unknown tail bytes when `struct_size` is larger than v1.

#### `aila_inference_default_model_options`

```c
int32_t aila_inference_default_model_options(
    AilaInferenceModelOptions* options, uint32_t struct_size);
```

Initializes `options` with default model loading options while preserving unknown tail bytes.

#### `aila_inference_default_request_options`

```c
int32_t aila_inference_default_request_options(
    AilaInferenceRequestOptions* options, uint32_t struct_size);
```

Initializes `options` with default generation and sampling options while preserving unknown tail bytes.

### Client Lifecycle, Observability & Logging

#### `aila_inference_client_start`

```c
int32_t aila_inference_client_start(
    const char* runtime_directory, const char* worker_executable,
    const AilaInferenceClientOptions* options, AilaInferenceClientHandle* out_handle,
    AilaInferenceError* error);
```

Launches `AilaWorker` and performs the IPC v2 handshake (blocking). `worker_executable` may be `NULL` to select `AilaWorker.exe` directly inside `runtime_directory`. `options` may be `NULL` for defaults.

#### `aila_inference_client_start_with_batching`

```c
int32_t aila_inference_client_start_with_batching(
    const char* runtime_directory, const char* worker_executable,
    const AilaInferenceClientOptions* options, uint32_t max_decode_batch_size,
    AilaInferenceClientHandle* out_handle, AilaInferenceError* error);
```

Additive `continuous_batching_v1` startup entry point. `max_decode_batch_size` must be in `1..4` and `<= options.max_active_requests` (defaults apply when `options == NULL`). Width `1` uses the original scheduling path and requires no extra Worker capability; values `2..4` require capability acknowledgement during startup and remain fixed for the Worker's lifetime without increasing admission, Session, cache, token, or output limits.

#### `aila_inference_client_snapshot`

```c
int32_t aila_inference_client_snapshot(
    AilaInferenceClientHandle handle, AilaInferenceClientInfo* out_info,
    AilaInferenceError* error);
```

Fills `out_info` with the current host-side client snapshot (domain status, outstanding requests, queued/pending commands, byte counters, `dropped_logs`, epoch, and fault message).

#### `aila_inference_client_query_memory`

```c
int32_t aila_inference_client_query_memory(
    AilaInferenceClientHandle handle, uint32_t timeout_ms,
    AilaInferenceRuntimeMemoryInfo* out_info, AilaInferenceError* error);
```

Issues one explicit `runtime_memory_v1` RPC (`timeout_ms == 0` uses the configured RPC timeout). Returns `AILA_INFERENCE_OK` for all three `AilaInferenceMemoryState` values. `AILA_INFERENCE_MEMORY_BUSY` means no immediate execution-lock snapshot was available; `AILA_INFERENCE_MEMORY_UNINITIALIZED` does not create a device; neither implies zero device usage. The output header is validated before issuing the RPC.

#### `aila_inference_client_read_log`

```c
int32_t aila_inference_client_read_log(
    AilaInferenceClientHandle handle, uint32_t timeout_ms,
    AilaInferenceLogEvent* out_event, AilaInferenceError* error);
```

Pulls one Worker log entry from the Client's bounded 64 KiB host log queue. `timeout_ms == 0` polls without blocking. Only one log reader per Client may call this concurrently (overlap returns `AILA_INFERENCE_BUSY`). Output headers are validated before consuming an entry. Queued logs can be drained after shutdown or fault until `AILA_INFERENCE_END_OF_STREAM` is returned.

#### `aila_inference_client_set_log_level`

```c
int32_t aila_inference_client_set_log_level(
    AilaInferenceClientHandle handle, uint32_t level, uint32_t timeout_ms,
    AilaInferenceError* error);
```

Optional `worker_log_control_v1` RPC setting the shared Worker's minimum log level (`0=debug`, `1=info`, `2=warning`, `3=error`) across all Models and Sessions. Returning `AILA_INFERENCE_TIMEOUT` does not undo a submitted level change; no callback runs on I/O or GPU threads.

#### `aila_inference_client_shutdown`

```c
int32_t aila_inference_client_shutdown(
    AilaInferenceClientHandle handle, uint32_t timeout_ms,
    AilaInferenceError* error);
```

Explicitly shuts down the Worker connection (blocking up to `timeout_ms`, or the configured shutdown timeout when `0`). Distinct from `aila_inference_client_release`.

#### `aila_inference_client_release`

```c
int32_t aila_inference_client_release(
    AilaInferenceClientHandle handle, AilaInferenceError* error);
```

Nonblocking release of a Client handle (`0` is a no-op). Discards queued logs and wakes any pending `aila_inference_client_read_log`, while leaving previously created Model, Session, and Request handles usable. Releasing the last owner of the underlying connection initiates asynchronous shutdown.

### Model Lifecycle

#### `aila_inference_model_load`

```c
int32_t aila_inference_model_load(
    AilaInferenceClientHandle client, uint32_t backend, const char* model_directory,
    const AilaInferenceModelOptions* options, uint32_t timeout_ms,
    AilaInferenceModelHandle* out_handle, AilaInferenceError* error);
```

Loads a model on the Worker using an `AilaInferenceBackend` identifier (`options` may be `NULL` for defaults; `timeout_ms == 0` uses the configured command timeout).

#### `aila_inference_model_info`

```c
int32_t aila_inference_model_info(
    AilaInferenceModelHandle handle, AilaInferenceModelInfo* out_info,
    AilaInferenceError* error);
```

Returns cached metadata and memory reservation/limit details for the loaded Model.

#### `aila_inference_model_release`

```c
int32_t aila_inference_model_release(
    AilaInferenceModelHandle handle, AilaInferenceError* error);
```

Nonblocking release of a Model handle (`0` is a no-op). Previously created Session and Request handles remain usable until released.

### Session Lifecycle & Context Control

#### `aila_inference_session_create`

```c
int32_t aila_inference_session_create(
    AilaInferenceModelHandle model, uint32_t timeout_ms,
    AilaInferenceSessionHandle* out_handle, AilaInferenceError* error);
```

Creates a new Session bound to `model`.

#### `aila_inference_session_query`

```c
int32_t aila_inference_session_query(
    AilaInferenceSessionHandle handle, uint32_t timeout_ms,
    AilaInferenceSessionInfo* out_info, AilaInferenceError* error);
```

Queries live Session state (`capacity`, `busy`, `cache_bytes`, `has_context_length`, `context_length`, `epoch`).

#### `aila_inference_session_reset`

```c
int32_t aila_inference_session_reset(
    AilaInferenceSessionHandle handle, uint32_t timeout_ms,
    AilaInferenceSessionInfo* out_info, AilaInferenceError* error);
```

Optional `session_context_v1` mutation. Rejects busy Sessions, reserves the Session until completion, and resets `context_length` to `0`. Output/error headers are checked before submitting. Returning `AILA_INFERENCE_TIMEOUT` does not cancel a submitted reset — query with `aila_inference_session_query` until idle before deciding whether another operation is needed.

#### `aila_inference_session_truncate`

```c
int32_t aila_inference_session_truncate(
    AilaInferenceSessionHandle handle, uint32_t length, uint32_t timeout_ms,
    AilaInferenceSessionInfo* out_info, AilaInferenceError* error);
```

Optional `session_context_v1` mutation. Rejects busy Sessions and requires `length` not to exceed the current context length. Returns the actual restored checkpoint in `out_info->context_length`, which may precede `length`; callers must replay the missing prefix. Returning `AILA_INFERENCE_TIMEOUT` does not cancel a submitted truncation — query until idle before retrying.

#### `aila_inference_session_release`

```c
int32_t aila_inference_session_release(
    AilaInferenceSessionHandle handle, AilaInferenceError* error);
```

Nonblocking release of a Session handle (`0` is a no-op). Previously created Request handles remain usable until released.

### Request Lifecycle & Streaming

#### `aila_inference_request_submit`

```c
int32_t aila_inference_request_submit(
    AilaInferenceSessionHandle session, const int32_t* prompt_token_ids,
    uint32_t prompt_token_count, const AilaInferenceRequestOptions* options,
    uint32_t timeout_ms, AilaInferenceRequestHandle* out_handle,
    AilaInferenceError* error);
```

Submits a generation request on `session` with default policies (`AILA_INFERENCE_THINKING_LIMIT_EACH_REOPEN`, `AILA_INFERENCE_SAMPLING_AUTO`, `AILA_INFERENCE_PREFILL_LOGITS_LAST`). Returns after Worker acceptance without waiting for generation to complete.

#### `aila_inference_request_submit_with_policy`

```c
int32_t aila_inference_request_submit_with_policy(
    AilaInferenceSessionHandle session, const int32_t* prompt_token_ids,
    uint32_t prompt_token_count, const AilaInferenceRequestOptions* options,
    const AilaInferenceRequestPolicy* policy, uint32_t timeout_ms,
    AilaInferenceRequestHandle* out_handle, AilaInferenceError* error);
```

Same contract as `aila_inference_request_submit`, with explicit optional `policy` (`NULL` uses defaults). `AILA_INFERENCE_THINKING_CLOSE_ONCE` requires `thinking_budget_close_once_v1` when a thinking budget is enabled (first forced close exhausts the policy even if the model re-opens reasoning; does not alter budget `0`, and no-think callers should pass budget `-1`). `AILA_INFERENCE_SAMPLING_HOST` requires `host_sampling_v1` and preserves the host sampler's numerical behavior.

#### `aila_inference_request_prefill`

```c
int32_t aila_inference_request_prefill(
    AilaInferenceSessionHandle session, const int32_t* prompt_token_ids,
    uint32_t prompt_token_count, uint32_t chunk_size, uint32_t timeout_ms,
    AilaInferenceRequestHandle* out_handle, AilaInferenceError* error);
```

Optional `prefill_only_v1` capability. Appends a nonempty prompt prefix without sampling using the same scheduler admission, busy check, and Request lifetime as submit. `chunk_size` must be positive and within the negotiated limit. Success emits one terminal event (`AILA_INFERENCE_COMPLETED` / `AILA_INFERENCE_END_LENGTH` with zero generated tokens). Cancellation may leave a completed prefix of prompt chunks in the Session; query the Session's actual `context_length` before replaying the remainder.

#### `aila_inference_request_read`

```c
int32_t aila_inference_request_read(
    AilaInferenceRequestHandle handle, uint32_t timeout_ms,
    AilaInferenceEvent* out_event, AilaInferenceError* error);
```

Pulls the next token or terminal event for a Request. `timeout_ms == 0` polls without blocking. One reader per Request; overlapping reads return `AILA_INFERENCE_BUSY`. Output headers are checked before consuming anything. Success (`AILA_INFERENCE_OK`) returns one `AILA_INFERENCE_EVENT_TOKEN` or `AILA_INFERENCE_EVENT_TERMINAL` event; after the terminal event, subsequent calls return `AILA_INFERENCE_END_OF_STREAM`. `AILA_INFERENCE_TIMEOUT` does **not** cancel the Request.

#### `aila_inference_request_cancel`

```c
int32_t aila_inference_request_cancel(
    AilaInferenceRequestHandle handle, uint32_t timeout_ms,
    uint32_t* out_cancel_requested, AilaInferenceError* error);
```

Requests cooperative cancellation of an active Request. Sets `*out_cancel_requested` (when non-NULL) to indicate whether cancellation was requested.

#### `aila_inference_request_query`

```c
int32_t aila_inference_request_query(
    AilaInferenceRequestHandle handle, uint32_t timeout_ms,
    AilaInferenceRequestInfo* out_info, AilaInferenceError* error);
```

Queries current Request progress, sequence counters, buffered token count, and completion readiness.

#### `aila_inference_request_release`

```c
int32_t aila_inference_request_release(
    AilaInferenceRequestHandle handle, AilaInferenceError* error);
```

Nonblocking release of a Request handle (`0` is a no-op). Immediately asks the private connection to cancel and drain the Request even while a reader owns it. Calls already in flight may complete or report a released/closed handle.

## 6. Legacy Text C ABI Shared-Session Adapter

When `AILA_LEGACY_TEXT_V2=1` is set, legacy text calls on `AilaShared.dll` route multiple engines through one shared `AilaWorker` process via `AilaInference.dll` (set `AILA_RUNTIME_DLL_DIR` on Windows so host DLLs stay isolated):

- Resource bounds are configurable via `AILA_LEGACY_TEXT_MAX_SESSIONS`, `AILA_LEGACY_TEXT_MAX_DEVICE_BYTES`, `AILA_LEGACY_TEXT_MAX_PINNED_HOST_BYTES`, `AILA_LEGACY_TEXT_MAX_SESSION_HOST_BYTES`, and `AILA_LEGACY_TEXT_MAX_SESSION_CACHE_BYTES`.
- Plain-text model media rejections return `AILA_ERR_MODEL_CAPABILITY` (`7`) without disturbing sibling sessions.
- Logs from the shared worker are deduplicated across engines (not guaranteed 1:1 identical to four separate legacy worker processes).

## 7. Verification

```powershell
ctest --test-dir build-dg2 -R '^AilaInference(CHeader|CApi|Client|Pipe)Tests$' --output-on-failure
ctest --test-dir build-dg2 -R '^AilaLegacyText(Session|Api)Tests$' --output-on-failure
```
