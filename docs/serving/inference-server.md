# Native Multimodal HTTP/SSE Server (`AilaServer`)

`AilaServer` is a cross-platform C++17 HTTP/SSE server (Windows x64 MSVC and Linux x64, see [Linux-A770.md](../getting-started/Linux-A770.md)) powered by Drogon. It launches isolated `AilaWorker` processes over [IPC v2](ipc-v2.md) (Windows anonymous inherited pipes via `CreatePipe()` or Linux POSIX pipes) so `AilaServer` itself links no SYCL or Level Zero libraries.

The server binds `127.0.0.1` by default (`--host 0.0.0.0` for controlled LAN access), disables cross-origin CORS by default (`--cors-origin none`), supports optional API key authentication via `Authorization: Bearer` or `X-API-Key` (`--api-key` / `AILA_SERVER_API_KEY`), and serves the zero-build offline **Unified Console WebUI** at `/` plus the **Obsidian Monochrome TUI** (`--tui` / `AilaServer top`).

## Build & Run

```powershell
# Build worker (DG2 AOT) and pure-MSVC server
pwsh -NoProfile -File build.ps1 -BuildDir build-dg2 -Profile Release
pwsh -NoProfile -File tools/server/build.ps1 -WorkerBuildDir build-dg2 -SkipDependencies

# Qwen4-35B-A3B (262K context, auto INT8 KV + streaming, MTP, PLE in host RAM)
.\build-refactor-server\AilaServer.exe --worker .\build-dg2\AilaWorker.exe `
  --model .\models\Qwen4-35B-A3B-BNB-NF4 --model-id aila-qwen4 `
  --context 262144 --kv-type auto --ple-host-ram --mtp --port 8080

# With DFlash 2 block-parallel speculative decoding + Obsidian TUI
.\build-refactor-server\AilaServer.exe --worker .\build-dg2\AilaWorker.exe `
  --model .\models\Qwen4-35B-A3B-BNB-NF4 --dflash2-model .\models\Qwen4-35B-A3B-Dflash2 `
  --context 262144 --kv-type int8 --ple-host-ram --tui --port 8080
```

For `Qwen3.8-Flash-Next`, pass `--backend qwen4exp_nf4 --sessions 1 --decode-batch-size 1` (helper script: `tools/server/start-qwen38.ps1`; confirm `tokenizer_config.json` contains a valid `chat_template`).

On startup readiness, `stdout` emits a JSON line containing `event=ready`, port, `model`, `backend`, `kv_type`, `context_tokens`, `max_new_tokens`, `modalities`, `reasoning_effort_*`, and worker epoch (matching `GET /health`).

### Key CLI Flags

Precedence: `CLI > Config JSON (--config) > Env` (exception: `restart_required.env` uses `CLI (--env) > OS Env > Config JSON`). Multi-GPU flags are documented in [multi-gpu.md](multi-gpu.md).

| Flag | Default | Description |
|---|---|---|
| `--config` | `<exe_dir>/aila-server.json` | Optional persistent JSON config (CLI flags always override) |
| `--host` / `--port` | `127.0.0.1` / `8080` | Bind address and port |
| `--model` / `--model-id` / `--backend` | — | Model directory, OpenAI model ID, and backend (`auto`, `qwen3_nf4`, `qwen3_bf16`, `qwen35_nf4`, `qwen35_bf16`, `qwen4exp_nf4`, `muse_glimmer_mlx4`, `muse_glimmer_nf4`, `mistral_large5_mxfp4`, `dory2_bf16`, `dory2_mlx`, `diffusion_gemma_nf4`, `qwen3_asr`, `qwen3_forced_aligner`, `qwen3_tts`, `voxcpm2`, `yolo26`) |
| `--worker` | `<exe_dir>/AilaWorker[.exe]` | Path to matching `AilaWorker` binary (verified by build identity) |
| `--context` / `--max-new-tokens` | `4096` / default | Context window and default completion cap |
| `--sessions` / `--decode-batch-size` | `4` / `4` | Per-worker concurrent slots (CLI and `POST /api/config` `restart_required.sessions` `1..8`) and decode batch width (`1..4`, `<= --sessions`) |
| `--reuse-sessions` | `1` | Enable LCP prefix caching and snapshot preservation across turns/cancels |
| `--kv-type` | `auto` | `auto`, `bf16`, or `int8` (`qwen4exp_nf4` auto-selects INT8 + streaming past 64K) |
| `--mtp` / `--no-mtp` / `--mtp-max-context` | `auto` / `262144` | Built-in speculative MTP (`on`/`off`/`auto`) |
| `--dflash2-model` / `--dflash2-quant` | off / `nf4` | External DFlash 2 drafter (`nf4`/`bf16`/`q0`/`q1`/`q2`/`q3`/`q4`/`q5`/`int4sym`/`int4sym-fc`/`int4sym-all`/`int4sym-all-linear`/`mlx2`/`mlx3`/`mlx4`/`mlx4-all`/`mlx4-all-linear`/`mlx5`/`mlx6`/`mlx8`); `--dflash2-gpu-codebooks` / `--no-dflash2-gpu-codebooks` |
| `--ple-host-ram` / `--no-ple-host-ram` | `off` | Offload Qwen4Exp PLE N-gram shards into host RAM (shared across Windows DP/PD workers when `AILA_Q4E_PLE_SHM=1`) |
| `--cpu-threads` | `auto` | Global CPU worker thread limit across heterogeneous backends (`1..18`; maps to `AILA_CPU_THREADS`) |
| `--vram-reserve-mb` | `backend default` | Global VRAM headroom reserve in MiB (`0..65536`; maps to `AILA_VRAM_RESERVE_MB`) |
| `--host-ram-budget-mb` | `0` (auto) | Global host RAM budget ceiling in MiB for offloaded arenas (`0..1048576`; maps to `AILA_HOST_RAM_BUDGET_MB`) |
| `--gpu-layers` | `auto` | Global GPU-resident layer count override for layer-split backends (`0..512`; maps to `AILA_GPU_LAYERS`) |
| `--log-level` / `--log-file` | `info` / stderr | Log verbosity (`verbose`/`debug`/`info`/`warning`/`error`; hot-updatable via `/api/config`); `--log-file` / `restart_required.log_file` is confined to a regular filename directly inside `<exe_dir>/logs` (no traversal or symlinks) |
| `--cors-origin` | `none` | `Access-Control-Allow-Origin` (`none`/`off`, explicit origin, or `*`; wildcard `*` fails startup when WebUI is enabled — requires `--no-webui` or an explicit origin) |
| `--api-key` | empty | Optional API key accepted via `Authorization: Bearer` or `X-API-Key` (`--api-key ""` disables auth and blocks `AILA_SERVER_API_KEY` fallback) |
| `--no-webui` | `false` | Disable embedded WebUI, `/api/config`, `/api/logs`, `/api/restart`, `/api/telemetry`, and `/api/cache/lock` (`404`) |
| `--tui` / `--tui-compact` / `--tui-plain` | `false` | Run built-in terminal monitor (`--tui-seam block|smooth|tri`, `--tui-refresh-ms 250`, `--attach URL`, `top [URL]`) |
| `--asr-model`, `--align-model`, `--tts-model`, `--yolo-model` | off | Optional co-hosted multimodal workers (with `--*-max-seq`, `--media-device-selector`) |
| `--max-body-bytes`, `--max-output-bytes`, `--stream-buffer-bytes`, `--stream-stall-ms`, `--request-timeout-ms` | bounded defaults | Request/stream size limits, backpressure buffer, stall timeout, and request deadline |
| `--max-device-bytes`, `--max-pinned-host-bytes`, `--max-session-host-bytes` | optional | Explicit USM/host reservation limits passed to workers (see [resources-and-tracing.md](../internals/resources-and-tracing.md)) |

---

## HTTP Endpoints

| Method & Path | Auth | Behavior |
|---|---|---|
| `OPTIONS *` | Public | CORS preflight (`204 No Content`, `Cache-Control: no-store`; returns `403 forbidden_origin` on disallowed cross-origin preflights) |
| `GET /` & static WebUI assets | Public | Embedded offline **Unified Console WebUI** (Chat with up to 16 vision images & incremental Markdown, Monitor, Media Lab, Config, Logs); `404` when `--no-webui` |
| `GET /healthz` | Public | Minimal unauthenticated liveness probe (`status`, `initializing`, `auth_required`; `200` when ready/`degraded`, `503` while initializing or stopped/faulted) |
| `GET /health` | Bearer / X-API-Key | Returns `503` while initializing (`status="initializing"`), `200` when ready (`"degraded"` if partial DP/PD worker loss), `503` if stopped/faulted. Includes `modalities`, `tts_backend`, multi-GPU topology fields, and `auth_required`. Legacy `active_requests`/`counters` stay LLM-only; `active_requests_total` adds media work, and `media` reports queued, executing, per-modality counters, active details, and recent TTS/ASR/Align/Vision jobs |
| `GET /v1/models` | Bearer / X-API-Key | OpenAI model list with `backend`, `modality`, `vision`, `reasoning_effort_*` (`503` while initializing) |
| `POST /v1/chat/completions` | Bearer / X-API-Key | JSON or SSE streaming chat completions, function tool calling (cross-turn short `tool_call_id` reuse), reasoning budget, LCP prefix caching, and base64 `image_url`/`image` vision (<= 16 MiB/image, <= 64 MiB body; rejects remote URLs) |
| `POST /v1/completions` | Bearer / X-API-Key | JSON or SSE streaming legacy text completions |
| `POST /v1/audio/transcriptions` | Bearer / X-API-Key | Whisper-compatible ASR (`multipart/form-data` `file` or JSON `audio_base64`; `json`/`verbose_json`/`text`) |
| `POST /v1/audio/alignments` | Bearer / X-API-Key | Qwen3-ForcedAligner word/char millisecond timestamps (`file`+`text`+`language` or JSON) |
| `POST /v1/audio/speech` | Bearer / X-API-Key | OpenAI-compatible TTS (`application/json` `input`, `speaker`/`voice`, `instruct`, `reference_audio_base64` cloning, optional `seed`, plus VoxCPM2 `inference_timesteps`/`cfg_value`/`max_patches`; returns `audio/wav` or raw `pcm`) |
| `POST /v1/vision/detections` | Bearer / X-API-Key | YOLO26 detection (`multipart/form-data` `image`/`file` or JSON `image_base64`/`image_url`) |
| `GET /api/telemetry` | Bearer / X-API-Key | Live 1 Hz JSON telemetry (`model`, `state`, `speed` pure-decode `tok/s` excluding TTFT, `hardware`, `engine`, `slots`, `workers[]`, `recent_requests`); `404` when `--no-webui` |
| `POST /api/cache/lock` | Bearer / X-API-Key + CSRF | Pin/unpin L1 GPU prefix cache slot (`{session_id, locked}`); `404` when `--no-webui` |
| `GET /api/cache/status` | Bearer / X-API-Key | Unified L2 Host-RAM & L3 Disk session state cache quotas, occupancy, hit/eviction counters, and integrity stats (available with or without `--webui`) |
| `GET` / `DELETE /api/cache/entries` | Bearer / X-API-Key (+ CSRF on `DELETE`) | List or clear L2/L3 cached session state entries (`?key=<id>&include_pinned=true`) |
| `POST /api/cache/flush` | Bearer / X-API-Key + CSRF | Flush eligible L2 Host-RAM session snapshots to L3 Disk (`--cache-dir`) |
| `POST /api/cache/pin` | Bearer / X-API-Key + CSRF | Pin or unpin an L2/L3 state cache entry (`{id, pinned}`) |
| `POST /api/cache/evict` | Bearer / X-API-Key + CSRF | Evict a single entry (`{id}`) or clear a tier (`{all: true, scope: "ram"|"disk"|"all", include_pinned}`) |
| `GET /api/runtime/status` | Bearer / X-API-Key | Runtime power state machine (`active` / `draining` / `suspending` / `suspended` / `resuming`), active VRAM yield lease, preserved sessions, and reclaimed VRAM metrics |
| `POST /api/runtime/yield` | Bearer / X-API-Key + CSRF | Yield GPU VRAM (Level 2 full worker exit for 0 B residual VRAM or Level 1 `kv_only` trim) after preserving active sessions to RAM/Disk, with optional lease (`auto_resume`, `lease_ttl_ms`, `reason`, `snapshot_tier`) |
| `POST /api/runtime/resume` | Bearer / X-API-Key + CSRF | Resume yielded runtime workers with DXGI/Sysman VRAM preflight guard (`force`, `lease_id`, `restore_sessions`: `none`/`locked`/`latest`) |
| `GET` / `POST /api/config` | Bearer / X-API-Key (+ CSRF on `POST`) | Read/persist `aila-server.json`, separating `immediate` hot-update keys from `restart_required` keys (`api_key` redacted as `api_key_configured`; enforces `log_file` confinement and `restart_required.env` allowlisting); `404` when `--no-webui` |
| `POST /api/restart` | Bearer / X-API-Key + CSRF | Optionally persist config JSON, return `202 Accepted`, shut down gracefully, and self-restart with `--config`; `404` when `--no-webui` |
| `GET /api/logs` | Bearer / X-API-Key | Structured ring-buffer logs (`since`, `limit` `1..500`, `level`); `404` when `--no-webui` |

### TTS Reproducibility & VoxCPM2

`POST /v1/audio/speech` accepts optional `seed` (`0..18446744073709551615`) in addition to `temperature`, `top_p`, `top_k`, `repetition_penalty`, and `max_tokens`.
All sampling state is request-local: a fixed seed uses the full 64-bit value and does not advance any other request's random stream.
Repeating a request with the same binary, model files, reference audio bytes, reference text, text, clone mode, sampling parameters, and seed produces identical PCM samples; the guarantee does not cross model/binary/driver versions. Setting `temperature=0` selects deterministic greedy decoding and ignores `seed`.
For ICL voice cloning, prepared reference codec embeddings are cached on the device with defaults of 4 entries, 16 MiB, and a 300-second idle TTL (`AILA_TTS_VOICE_CACHE*`). The cache is bounded by entry count and actual device bytes; an entry in use is never evicted.

With `--tts-model` pointing at a VoxCPM2 directory (or `--backend voxcpm2 --model <dir>`), `POST /v1/audio/speech` additionally accepts optional `inference_timesteps` (1..100, default 10), `cfg_value` ((0,10], default 2.0), and `max_patches` (0 = automatic, cap 2000). Omitting `seed` selects a fresh random seed and logs `[VoxCPM2] random seed=...`; Qwen token-sampling fields (`temperature`, `top_p`, `top_k`, `repetition_penalty`, `max_tokens`) do not apply to VoxCPM2. VoxCPM2 output is 48 kHz WAV/PCM. See [VoxCPM2_A770.md](../models/VoxCPM2_A770.md).

### Authentication & Security Guards

API key configuration precedence:

1. CLI `--api-key <non-empty>` — auth enabled.
2. CLI `--api-key ""` — auth explicitly disabled (blocks config and env fallback).
3. Config `restart_required.api_key` non-empty — auth enabled.
4. Otherwise falls back to `AILA_SERVER_API_KEY` env var if non-empty.

- **Request headers**: Authenticated endpoints accept `Authorization: Bearer <key>` or `X-API-Key: <key>` (constant-time compare). When both headers are sent, `Authorization` takes precedence and is validated strictly (an invalid Bearer token is never overridden by `X-API-Key`). Unauthorized requests return `401 Unauthorized` with `WWW-Authenticate: Bearer realm="AilaServer"` and `invalid_api_key`.
- **CSRF protection on state-changing `/api/*` routes** (`/api/config`, `/api/restart`, `/api/cache/*`, `/api/runtime/yield`, `/api/runtime/resume`): Every request must pass `Host` validation against the server listener (`403 invalid_host`), `Origin` validation when an `Origin` header is present (`403 forbidden_origin`), and `Sec-Fetch-Site` validation (`Sec-Fetch-Site: cross-site` is rejected with `403 forbidden_origin` unless `Origin` was explicitly allowed), and must send `Content-Type: application/json` (including empty-body `POST /api/restart`, otherwise `415 unsupported_media_type`).
- **Log file confinement**: `--log-file` and `restart_required.log_file` must resolve to a regular filename directly inside `<exe_dir>/logs` (relative traversal `.`/`..`, subdirectories, and symlinks are rejected).
- **Persisted environment allowlisting**: `restart_required.env` only accepts keys registered in the server environment catalog (`EnvCatalog`). Reserved keys (such as `AILA_SERVER_API_KEY`) and loader/runtime variables or prefixes (`LD_*`, `DYLD_*`, `XPTI_*`, `UR_*`, `ZES_*`, `ZET_*`, `ZE_ENABLE_*`, `OCL_ICD_*`, `SYCL_CACHE_*`, `__KMP_REGISTERED_LIB_*`, `PATH`, `AILA_WORKER_ENV_PASSTHROUGH`) are blocked.

### Host Header Validation (DNS Rebinding Protection)

All matched endpoints except `GET /healthz` validate the HTTP `Host` header against the bound listener address and port, rejecting mismatched hosts with `403 Forbidden` (`invalid_host`). Loopback binds (`127.0.0.1`, `::1`, `localhost`) accept loopback aliases on the bound port, and wildcard binds (`0.0.0.0`, `::`) accept any valid hostname on the bound port.

If you run `AilaServer` behind a reverse proxy that forwards to a loopback-bound listener (`127.0.0.1`) with an external `Host` header, either preserve/rewrite the `Host` header to `127.0.0.1:<port>` at the proxy, or bind `AilaServer` to a wildcard interface (`--host 0.0.0.0` or `--host ::`) with `--api-key` enabled.

### Chat Completions & SSE Notes

- Streaming chunks use `data: <JSON>\n\n` ending with `data: [DONE]\n\n`. `finish_reason` is `stop`, `length`, or `tool_calls`. With `stream_options: {"include_usage": true}`, a final usage chunk with empty `choices` precedes `[DONE]`.
- `messages` supports `1..16384` items with roles `system`, `developer`, `user`, `assistant`, `tool`; `tool_calls` supports `1..512` strict JSON-object calls; `tool` results allow reusing short IDs (e.g., `call_0`) across distinct assistant turns.
- Reasoning/thinking budget fields (`max_thinking_tokens`, `thinking_budget`, `thinking_budget_tokens`, `enable_thinking`, `reasoning_effort`) are documented in [sessions-and-scheduling.md](../internals/sessions-and-scheduling.md) and [Chat_Formatting.md](Chat_Formatting.md).

### Terminal Monitor (`--tui` / `AilaServer top`)

Interactive keyboard shortcuts: switch views (`Overview` / `Requests` / `Logs` / `Config`), `j`/`k`/`PageUp`/`PageDown` scroll logs, `Enter`/`+`/`-` hot-edit immediate settings, double-press `r` to restart, `b` compact header, `s` seam glyph (`block` / `smooth` / `tri`), `Space`/`p` pause refresh, `f`/`a` filter/follow logs, `q`/`Ctrl-C`/`Esc` exit.

---

## Concurrency, Backpressure & Lifecycle

- Each active request holds a bounded output buffer (`--stream-buffer-bytes`) and stall timeout (`--stream-stall-ms`). Slow or disconnected clients are isolated without stalling other slots.
- Client disconnect cancels only that request's GPU slot while preserving reusable LCP snapshots when `--reuse-sessions 1` is active.
- On worker faults, `AilaServer` surfaces `503` (or exits with code `3` when `AILA_SERVER_EXIT_ON_WORKER_FAULT=1`, suitable for `systemd` restarts). In multi-GPU DP/PD modes, partial worker failures degrade cleanly — see [multi-gpu.md](multi-gpu.md).

## Multi-GPU Serving (`PP` / `DP` / `PD`)

See [multi-gpu.md](multi-gpu.md) for `--pp-devices`, `--dp-devices`, `--pd-prefill-devices` / `--pd-decode-devices`, topology guards, Windows shared-memory `--ple-host-ram`, and dual-A770 benchmarks.

## Socket & Benchmark Verification

Run CPU fake-worker suites first, then GPU suites serially:

```powershell
# Core HTTP/SSE, streaming backpressure, and failure isolation
python tests/server/socket_tests.py --server .\build-refactor-server\AilaServer.exe --worker .\build-dg2\AilaFakeInferenceWorker.exe --mode fake --output .\tmp\server-sockets-fake
python tests/server/socket_tests.py --server .\build-refactor-server\AilaServer.exe --worker .\build-dg2\AilaWorker.exe --model <MODEL_DIR> --mode gpu --output .\tmp\server-sockets-gpu

# Tool-calling validation
python tests/server/tool_socket_tests.py --server .\build-refactor-server\AilaServer.exe --worker .\build-dg2\AilaFakeInferenceWorker.exe --mode fake --output .\tmp\server-tool-fake

# Multi-GPU DP and PD contract tests (CPU FakeWorker)
python tests/server/dp_socket_tests.py --server .\build-refactor-server\AilaServer.exe --worker .\build-dg2\AilaFakeInferenceWorker.exe --output .\tmp\server-dp-fake
python tests/server/pd_socket_tests.py --server .\build-refactor-server\AilaServer.exe --worker .\build-dg2\AilaFakeInferenceWorker.exe --output .\tmp\server-pd-fake
```

On Linux, use forward-slash paths without `.exe` (for example, `./build-server/AilaServer` and `./build-server/AilaFakeInferenceWorker` or `./build-dg2/AilaWorker`).

For guarded multi-concurrency benchmarking and lifecycle soak checks, use `tools/server/service_benchmark.py` (default `--mode probe` runs a safe short check; pass `--allow-stress --mode benchmark|lifecycle|both` for full runs; `tools/server/service_baseline.py` aggregates independent runs offline).
