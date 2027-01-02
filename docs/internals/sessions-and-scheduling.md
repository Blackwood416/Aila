# Shared Sessions, Scheduling, Continuous Batching & Thinking Budget

Multiple concurrent text requests can share a single loaded model instance with isolated KV/recurrent state, fair token-level scheduling, optional continuous decode batching, and per-request reasoning budgets.

## 1. Shared Sessions & Device-Domain Lifecycle

- `DeviceRuntime` owns the shared SYCL / `aurex::Context` and execution lock across all active session handles on a GPU.
- Each `Session` owns its independent KV cache, snapshots/rollback state, RNG, and (for `Qwen3.5 Hybrid` / `Qwen4Exp`) recurrent DeltaNet/GDN and conv state plus per-session `DecodeGraphWorkspace`.
- Model loading and session initialization execute through `RunDeviceLifecycle`: the first synchronous `sycl::exception` / `aurex::AurexException` is preserved and normalized to `RuntimeFault`, and resources are published only after a final queue drain succeeds. Ordinary file/config/host-allocation/busy errors remain local.
- **KV quantization** is controlled via `AILA_KV_QUANT`, `AILA_KV_QUANT_FORMAT`, and `AILA_VLM_KV_QUANT` (see [Environment_Variables.md](Environment_Variables.md)); decode graphs automatically fall back to eager when quantized KV, sliding window, LoRA, or stage profiling is active.

### Qwen3.5 Hybrid Sessions

- Each session isolates its linear-attention (GDN) recurrent state, conv buffer, and full-attention KV cache (`AILA_PREFILL_CHUNK`, with legacy alias `AILA_Q35_PREFILL_CHUNK`, configures prefill chunking; `AILA_Q35_PREFILL_STEP` configures the DeltaNet recurrent-state checkpoint interval, default `64`).
- Per-session `DecodeGraphWorkspace` uses a fixed `decode_logits` address so long prefills reallocating shared buffers cannot invalidate idle session graphs.
- Rollback, multi-turn truncation, and mid-stream cancellation restore exact state checkpoints without corrupting sibling sessions.

## 2. Token-Level Scheduler

- Interleaves prefill and decode steps fairly across admitted requests under explicit session and memory bounds.
- Each request owns independent sampling RNG, stop/penalty history, cancellation flag, and terminal state (`completed`, `cancelled`, `failed`).
- Shutdown signals active requests, waits for in-flight execution to drain, and never invokes user callbacks while holding internal scheduler locks.

## 3. Continuous Decode Batching (`--decode-batch-size 1..4`)

- Enabled via `--decode-batch-size N` (`1..4`) in `AilaServer` or `aila_inference_client_start_with_batching()` in the C ABI (advertised as `continuous_batching_v1`) for `IBatchDecodeCapability` backends: `Qwen3Backend` (`qwen3_nf4`, `qwen3_bf16`), `Qwen35HybridBackend` (`qwen35_nf4`, `qwen35_bf16`), `Qwen4ExpBnb4Backend` (`qwen4exp_nf4`), `MuseGlimmerBackend` (`muse_glimmer_mlx4`), and `MuseGlimmerBnb4Backend` (`muse_glimmer_nf4`).
- **P3-B Shared Batching Substrate (`src/memory/KvSlotTable.hpp`, `src/memory/BatchSlotManager.hpp`):**
  - `KvSlotTable` (`src/memory/KvSlotTable.hpp`, `KvSlotLayout`) defines model-agnostic KV layer geometry and per-layer access windows (`FullAttention`, `SlidingWindow`, `RecurrentLinear`, `SparseFull`).
  - `BatchSlotManager` (`src/memory/BatchSlotManager.hpp`) owns ABA-safe logical session slot handles (`BatchSlotHandle`), packs active decode rows via `PrepareBatch`, advances slot positions transactionally via `CommitBatch`, caches compiled batch L0 plans with session/slot invalidation via `BatchPlanCache`, and provides consume-once greedy token transfer via `BatchArgmaxBuffer`.
- Groups compatible active decode rows into shared multi-row projections and batched attention (`AILA_ATTN_DECODE_ROWS=1` enables multi-row exact partial-merge for eligible `head_dim=256` rows; `0` forces per-row dispatch).
- When `in_dim` is not a multiple of 8 or `rows == 1`, execution falls back to the single-row kernel for alignment and zero overhead.
- Cancellation, backpressure, and failure remain strictly per-request; removing a cancelled row preserves state for remaining rows in the batch.
- For `qwen4exp_nf4`, `--sessions > 1` reserves extra KV VRAM per slot (reducing GPU expert cache capacity) and serializes per-row QSA block selection in batch L0 decode to prevent scratch races.
- For `MuseGlimmerBackend` (`muse_glimmer_mlx4`), 1–4 concurrent sessions share `BatchSlotManager` slots (reclaimed via `OnSessionDestroy`) and skip redundant device token-ID H2D copies (`NeedsDeviceTokenIdsH2D() == false`).

## 4. Per-Request Thinking Budget

Shared across `RequestState`, IPC v2 (`thinking_budget_v1` / `thinking_budget_close_once_v1`), and `AilaServer`:

- HTTP accepts mutually exclusive aliases `max_thinking_tokens`, `thinking_budget`, and `thinking_budget_tokens`, plus `enable_thinking` and `reasoning_effort`.
- Resolution order:
  1. `-1` disables the budget cap only.
  2. When `enable_thinking` is omitted, `reasoning_effort` or a positive budget enables thinking (explicit `enable_thinking=false` keeps it off).
  3. Budget `0` forces thinking off (overriding explicit `true` and `reasoning_effort`).
  4. Invalid types, duplicate aliases, or values `< -1` return HTTP `400`.
- Only tokens inside thinking tags count toward the budget (not `<think>` / `</think>` itself). On exhaustion, the state machine injects the tokenizer-encoded closing sequence (e.g., `</think>\n\n`) as normal output tokens counted in completion usage and KV, then continues answering.
- Total output remains bounded by `max_tokens` / `max_completion_tokens`. If remaining room cannot fit the full closing sequence, the request stops with `finish_reason="length"` without emitting a partial tag.
- Over IPC v2, `thinkingBudget` carries `maxTokens`, `openTokenId`, `closeTokenId`, `promptOpensThink`, `closeTokenIds` (`1..16`, validated against the model vocabulary), and optional `closeOnce` (when `thinking_budget_close_once_v1` is negotiated).

## 5. Verification

```powershell
# CPU state, scheduler, P3-B batch slot substrate, and fault semantics
ctest --test-dir build-dg2 -C Release -R '^Aila(RequestState|Scheduler|RuntimeFault|DeferredLogging|SessionMemory)Tests$' --output-on-failure
ctest --test-dir build-dg2 -C Release -R '^AilaBatchSlotManagerTests$' --output-on-failure

# GPU session & continuous batching tests (run serially)
ctest --test-dir build-dg2 -C Release -R '^AilaQwen3(Session|Scheduler|Batch)Tests$' --output-on-failure
ctest --test-dir build-dg2 -C Release -R '^Aila(Qwen35Session|HybridBatch)Tests$' --output-on-failure
ctest --test-dir build-dg2 -C Release -R '^AilaMuseGlimmerTests$' --output-on-failure
```
