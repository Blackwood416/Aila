# Qwen4Exp (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`) on Intel Arc A770 — Architecture & Performance Reference

> **Status:** Current Architecture Reference (262K Native L0 + Device-Routed MoE + HC W8A16 + Native L0 PLE/MTP-Draft + Compact XMX MoE / ESIMD XMX QSA & GDN Prefill + **DFlash 2 Block-Parallel Speculative Decoding**).
> `docs/plans/` intermediate logs and the legacy `Qwen4ExpExpertCache` / `Qwen4ExpLayerStage` / `Qwen4ExpLayerMajor` / `L0HostImport` / `Qwen4ExpTokenGraph*` / `Qwen4ExpWholeTokenGraph` modules have been retired.
> Environment variable reference: [`docs/internals/Environment_Variables.md`](../internals/Environment_Variables.md).

---

## 1. Hardware & Model Overview

| Component | Value |
|---|---|
| GPU | Intel Arc A770 16 GB (DG2 / Alchemist, ACM-G10, 15,933 MB visible VRAM) |
| Interconnect | PCIe 3.0 x16 (~15.75 GB/s theoretical, ~9.2–9.8 GB/s sustained DMA) |
| CPU | Intel Xeon E5-2696 v3 (18C / 18T, AVX2) |
| Host RAM | 64 GiB quad-channel DDR3-1866 (~45–52 GB/s sustained) |
| Toolchain | Intel oneAPI 2026.2 (`icx-cl 2026.2.0`, oneDNN 3.13.2, oneTBB 2023.2, SYCL / Level Zero 1.33.1, DG2 AOT `-fno-sycl-rdc` via `build.ps1 -Profile Dev-AOT|Release`), MSVC |
| Checkpoint | `<MODEL_DIR> (e.g. ./models/Qwen4-35B-A3B-BNB-NF4 or Qwen3.8-Flash-Next-BNB-NF4)` (bitsandbytes NF4 with nested block-256 absmax) |

Model geometry (`qwen4_exp`):

| Property | Value |
|---|---|
| Layers | 48 (36 GDN Linear Attention + 12 QSA Sparse Full Attention at `(i+1) % 4 == 0`) |
| Hidden / Residual | `hidden_size = 2560`, 4-stream Hyper-Connections (`10240` total stream width, low-rank `320`) |
| GDN Linear Attention | 16 Q/K heads, 48 V heads, `head_dim = 128`, causal `conv1d` kernel=4, chunk size `T = 16` |
| QSA Full Attention | 24 Q heads, 2 KV heads (`GQA = 12`), `head_dim = 256`, indexer 4 Q / 1 KV head (`dim = 128`, ratio=4, `block_topk = 512`) |
| MoE | 512 routed experts per layer (`top_k = 8`, `moe_intermediate_size = 640`) + 1 shared expert per layer |
| Per-Layer Embedding | PLE injected at Layer 1 (16 n-gram heads, 128 shards, dilated conv1d) |

---

## 2. Memory & Expert Residency Architecture

Because 48 layers × 512 experts × 2.5344 MB = **62.28 GB** of expert weights cannot fit in 16 GB VRAM, `Qwen4ExpBnb4Backend` partitions all 24,576 experts across two complementary tiers with zero checkpoint mmap fallback at runtime:

### 2.1 `Qwen4ExpAdaptiveCache` (GPU Resident Tier)
- **Resident slot cap formula (`Qwen4ExpLoader.cpp`)**: Default `AILA_Q4E_MAX_GPU_SLOTS` cap is **`3,456`** (non-MTP + `AILA_Q4E_LM_HEAD_Q8=1`, 48×72, ~8.16 GiB / 8.76 GB payload), **`3,360`** (non-MTP + BF16 `lm_head`), or **`3,072`** (MTP enabled via `AILA_Q4E_MTP_DRAFT=1` / `AILA_Q4E_SERVER_MTP=1`, 48×64). Actual allocated slots are `min(max_gpu_slots, floor(expert_cache_bytes / 2,534,400) - 2 * staging_slots)`.
- Sized automatically at model load from available VRAM after subtracting static weights (~3,672–3,752 MB with `AILA_Q4E_LM_HEAD_Q8=1`, saving 568.4 MiB vs. BF16 `lm_head`), session KV/recurrent state (445 MB at `max_seq = 12288`), MTP draft reserve (`160 MiB` base + extra draft slots up to `256` on 35B; `705 MiB` base + `64` draft slots on 512-expert models), and headroom reserve (`AILA_VRAM_RESERVE_MB = 1050`), maintaining **~1.15–1.6 GB** free physical VRAM at peak 8K prefill (preventing WDDM eviction stalls during 8K `PhaseScratch` expansion).
- Each slot stores compact packed NF4 `gate_up` (1,638,400 B) + `gate_up` u8 absmax codes (51,200 B) + `down` packed (819,200 B) + `down` u8 absmax codes (25,600 B) = **2,534,400 bytes**.

### 2.2 `Qwen4ExpHostArena` (Large-Page Host Complement)
- **21,120 cold experts (49.89 GiB)** at `3,456` GPU slots, or **21,504 cold experts (50.80 GiB)** at `3,072` GPU slots, held in Windows large-page (`MEM_LARGE_PAGES`, requires `SeLockMemoryPrivilege`; set `AILA_Q4E_HOST_ARENA_PINNED=1` for pinned host fallback) alongside per-layer nested scale metadata (`LayerNestedMetadata`).
- Together, `num_gpu_slots + cold_experts = 24,576` experts are 100% memory-resident after load.

### 2.3 Direct-Arena DMA Staging via `copy_q_`
- Cold experts routed during prefill are streamed directly from `Qwen4ExpHostArena` into a **2-bank × 16-slot** GPU staging ring over a dedicated in-order `copy_q_`.
- **Adjacent-slot copy coalescing**: Consecutive cold experts in the arena are merged into single contiguous `memcpy` transfers (~13–20 MB each).
- **Decoupled host submission & dequant release fence**: `StageColdExpertsAsync` does not stall the host submit thread on `staging_copy_` under `direct_arena`, and each staging bank is released as soon as `submit_dequant` completes (`AILA_Q4E_STAGE_DEQUANT_FENCE=1`) rather than waiting for the end of the chunk's GEMM/scatter pipeline.

---

## 3. Prefill, Decode & Speculative Architecture

### 3.1 Current Measured Scoreboard (Intel Arc A770 16 GB)

#### `Qwen4-35B-A3B-BNB-NF4` (40L, `hidden=2048`, 256 experts, `max-seq 12288`, `AILA_CPU_THREADS=8`)
- **8K Prefill (`p8k.json`, 7,627 tok, `chunk 8192`)**: **`3,047.2 ms` (`2,503.0 tok/s`)**, peak DXGI free VRAM **`1,927 MB`**.
- **Single-Stream Decode (Monolithic Native L0 `AILA_Q4E_L0_MONOLITHIC=1`, 192 tokens)**:
  - **`B1` (Greedy, no-MTP)**: `code` **`85.00 tok/s`**, `essay` **`83.68 tok/s`**, `zh` **`81.81 tok/s`**.
  - **`T=2` (Greedy, default MTP)**: `code` **`109.64 tok/s`**, `essay` **`108.07 tok/s`**, `zh` **`107.24 tok/s`** — 100% bit-exact SHA-256 parity across all modes.
  - **`T=2` (`--sample -t 0.7 -p 0.9 -k 20`)**: `code` **`104.44 tok/s`**, `essay` **`101.32 tok/s`**, `zh` **`105.02 tok/s`**.
  - **`T=3` / `T=4` (Greedy)**: `code/T=3` **`105.42 tok/s`**, `essay/T=3` **`95.52 tok/s`**, `zh/T=3` **`103.86 tok/s`**, `code/T=4` **`84.06 tok/s`** (`T=2` remains the optimal default once WDDM submit overhead is removed).
- **262K Sparse QSA + INT8 Streamed KV (`ram-long.json`, `2145–2146p + 128g`, `--mtp --kv-type auto --thinking-budget 0`)**:
  - **Greedy**: **`67.15 tok/s`** (`avg_win = 23.35 ms`, `verify = 19.07 ms`, `wall = 3,655.27 ms`).
  - **Lossless Speculative Sampling (`t=0.6, p=0.95, k=20`)**: **`72.54 tok/s`** (`76.4%` accept rate, `avg_win = 24.32 ms`, `wall = 3,570.54 ms`).

#### `Qwen3.8-Flash-Next-BNB-NF4` (48L, `hidden=2560`, 512 experts, `max-seq 12288`)
- **Prefill (`tools/bench/prefill-bench.ps1 -Chunk 8192`)**:

| Prompt Tokens | Wall Time | ms/token | Throughput |
|---:|---:|---:|---:|
| **2,007** | 7,421.5 ms | 3.698 | 270.4 tok/s |
| **4,895** | 9,526.6 ms | 1.946 | 513.8 tok/s |
| **7,764** | **11,447.5 ms** | **1.474** | **678.2 tok/s** |

- **Decode (`essay.json`, 256 generated tokens, Aurex ESIMD + Single-Queue Native L0 Decode `AILA_Q4E_L0_DECODE=1`)**:
  - **Non-MTP**: **`27.5 tok/s`** overall (`65–256` steady-state **`28.4 tok/s`**, `p50 = 35.39 ms`, `cache hit = 44.1%`).
  - **MTP (`AILA_Q4E_MTP_DRAFT=1`, `T=2`, `3,072` slots)**: **`30.4 tok/s`** overall (`65–256` steady-state **`30.6 tok/s`**, `p50 = 28.26 ms`, `cache hit = 41.1%`).

### 3.2 Prefill Architecture (Aurex ESIMD XMX)
1. **Dense NF4 Projections via Vectorized Dequant + Aurex ESIMD XMX GEMM (`AILA_BNB4_ONEDNN_MIN_M = 128`, legacy env name)**: Routes all `seq_len >= 128` dense NF4 projections (including `linear_o_proj`, QSA `o_proj`, `shared_down_proj`, and PLE `value_proj`) through word-vectorized `dequantize_weight` + Aurex ESIMD XMX GEMM.
2. **Compact Zero-Padding XMX MoE (`AILA_Q4E_PREFILL_EXPERT_XMX_COMPACT = 1`)**: `RunAdaptivePrefill` buckets `(token, rank)` by expert in one `O(count * top_k)` pass (`AILA_Q4E_XMX_BUCKET_ROUTE = 1`) and uploads per-chunk plans in a single pinned `memcpy` (`AILA_Q4E_XMX_SINGLE_PLAN_COPY = 1`). `RunGroupedExpertsXmx` dispatches Aurex `grouped_gemm_bf16_large_body` (`BM=128, BN=256`) and `GroupedSwigluGemmLargeBf16Kernel` (`BM=128, BN_out=128`) directly over compact unpadded expert groups, with 128-bit `vec<uint32_t, 4>` NF4 dequantization and division-free 3D gather/scatter.
3. **ESIMD XMX QSA Prefill (`AILA_QSA_PREFILL_XMX = 1`)**: Uses Aurex `sdpa_prefill_qsa_d256_bf16` (`dpas<8,GTile,float>`, double-buffered SLM, BF16/INT8 KV + fused Sigmoid gate), paired with 8-block sub-group indexer scoring (`AILA_QSA_FAST_BLOCK_SCORES = 1`), dense-tile score skipping (`AILA_QSA_SKIP_DENSE_SCORES = 1`), and budget-derived dynamic query tiling (`16..1024` rows from `AILA_QSA_LOGITS_BUDGET_BYTES / blocks`).
4. **XMX-Assisted GDN Prefill (`AILA_Q4E_GDN_XMX_SCAN = 1`, `AILA_Q4E_GDN_CHUNK_MODE = 1`)**: Generalizes `prepare_inputs` to arbitrary `group_size = v_heads / q_heads` and dispatches `gdn_chunk_scan_xmx_f32` for `length >= 512 && !interior` (preserving FP32 chunk scan exactness on short prompts and `--preset-model` interior checkpoints).
5. **W8A16 Hyper-Connections & Fused Accumulators (`AILA_Q4E_HC_W8A16 = 1`, `AILA_Q4E_HC_FUSED_SIGMOID = 1`, `AILA_Q4E_MOE_SHARED_FUSED = 1`)**: Quantizes HC `down`/`up` weights to block-64 INT8 with an XMX large-M fastpath (`gemm_w8a16_bf16`), folds sigmoid into `ops::hc_mix_reduce`, and folds shared-expert accumulation into vectorized `ops::moe_ordered_accumulate_down_rows`.
6. **Multi-Phase `buf_.phase_scratch` Aliasing & Inline Long Checkpointing**: `buf_.phase_scratch` aliases mutually exclusive Layer-1 PLE, Hyper-Connection, GDN, QSA (`q/z/k/v/indexer_*`), and MoE intermediates on the in-order queue (~2.94 GB scratch savings at 8K), expanding resident GPU expert slots while preserving 1.0–1.5 GB free VRAM headroom. `AILA_Q4E_LONG_INLINE_CHECKPOINT = 1` captures reusable prefix checkpoints inline without splitting the tail, and `AILA_Q4E_SKIP_REDUNDANT_END_SNAPSHOT = 1` omits redundant end-of-slice snapshots.

### 3.3 Decode Architecture (Single-Queue Native L0 + Aurex ESIMD + CPU Cold-Expert Overlap)
1. **Single-Queue Native Level Zero Decode (`Qwen4ExpL0Decode`, `AILA_Q4E_L0_DECODE = 1`, `AILA_Q4E_L0_MONOLITHIC = 1`)**:
   - Runs exclusively on `actx.ze_compute_queue()` across **both dense (`<= 2051`) and 262K sparse QSA (`> 2051`) regimes**, BF16 and INT8 KV, direct and streamed KV (`AILA_Q4E_KV_STREAM = 1`), and `rows = 1..4` (single-token and MTP verify windows).
   - Pre-records closed Level Zero command lists (`sync_slots_cl`, `embed_cl`, `layer_cl`, `acc_cl`, `head_cl`, and monolithic `full_cl` using hardware `zeCommandListAppendWaitOnEvents` / `zeEventHostSignal`) with `GraphControl` indirect replay, static `indexer_k` row copies, inlined device-routed resident MoE (`moe_nf4_nested256_*_routed_*_l0` reading `slot_table_dev_` + `d_resident_slots`), and fused multi-row L0 Argmax+Margin (`AILA_Q4E_L0_HEAD_ARGMAX = 1`).
2. **Zero-Spill Aurex ESIMD Decode Kernels (`spillMemSize == 0 B`, `privateMemSize == 0 B`)**:
   - **Hyper-Connections**: W8A16 `hc_decode_down_inject_w8a16_bf16` / `hc_decode_up_mix_w8a16_bf16` and 2-barrier subgroup-reduced `hc_inject_grouped_rmsnorm`.
   - **Gated DeltaNet**: 1-pass GRF `gdn_decode`, 2-pass WY-representation fused 2-step `gdn_decode_2step`, and 3/4-step single-pass ESIMD GDN with out-of-place `state_in` support and `commit_conv_history` overlapped with `linear_o_proj`.
   - **MoE & Router**: Zero-SLM `EsimdRouterSoftmaxTopK256Kernel` / `router_softmax_topk512`, `moe_front_fused`, 256-entry `half2` SLM LUT `moe_n256_gu` / 4-row-per-thread `moe_n256_down_f32` with `load_nested256_scales32_aligned`, and uncached-host-load `EsimdMoeOrderedAccumulateKernel`.
   - **Attention & Sampling**: Zero-spill GQA-fused `head_dim=256` Sparse QSA & BF16/INT8 SDPA (`sdpa_decode_qsa_d256_bf16` + fused Sigmoid gate), 262K radix selector (`65,536` blocks = `262,144` tokens at `compress_ratio = 4`), and zero-atomic 2-pass GRF radix sampling (`aurex::sample_topk_topp_bf16` / `sample_topk_topp_rows_bf16`, `rows = 1..4`, `top_k <= 64`).
3. **Native L0 PLE, LM Head Quantization & Residency**:
   - Layer-1 PLE (`Qwen4ExpPle`) runs on a closed native L0 `ple_cl` (`ple_host_ms = 0.00 ms`), with per-token `PrefetchVirtualMemory` (`AILA_Q4E_PLE_PREFETCH_MIN = 1`) and optional anonymous host-RAM offload (`AILA_Q4E_PLE_HOST_RAM = 1` / `--ple-host-ram`, guarded by `>= 4 GiB` free physical RAM).
   - `AILA_Q4E_LM_HEAD_Q8 = 1` quantizes `lm_head` to block-64 INT8 by default (with opt-in `AILA_Q4E_LM_HEAD_NF4 = 1`), and `AILA_Q4E_BF16_ABSMAX = 1` compacts static linear F32 absmax and Q8 `lm_head` scales to BF16.
   - Multi-domain calibrated hotsets (`Qwen4ExpHotExperts.hpp`, including `kQwen4Exp35BDefaultHotKeys[7200]` for 35B) initialize GPU residency; adaptive swaps run asynchronously on `copy_q_` (`AILA_Q4E_ADAPTIVE_SWAP_FREQ = 8`, `AILA_Q4E_MAX_SWAPS = 4`, `AILA_Q4E_ADAPTIVE_SWAP_MIN_POS = 48`, `0.85` decay). Unforced 64-token decode-stride snapshots are off by default (`AILA_Q4E_DECODE_STRIDE_SNAPSHOT = 0`).
4. **CPU Cold-Expert Overlap & Threading (`CpuTilePool`, `src/ops/CpuTilePool.hpp`)**:
   - Measured i5-11400 (6P/12T) tuning: `AILA_CPU_THREADS=4` beat the `3` default (`PhysicalCoreCount()/2` on 6 physical cores) by ~7.3% decode (153–154 vs 142–143 tok/s, `pp512/tg128` with DFlash 2 + 112,885-token draft vocab), with identical EAL and bit-exact greedy outputs; 5–8 workers regressed to ~50–66 tok/s. Try `4` on <=12-thread CPUs; the default remains unchanged for larger hosts.
   - `DefaultTilePoolThreads()` defaults to **`clamp(cores / 2, 1, 8)`** unpartitioned (e.g. `8` workers on an 18C Xeon) or `clamp(plan.count - reserved, 1, 8)` when CPU core partitioning is active, overrideable via `AILA_CPU_THREADS` / `--cpu-threads` in `1..18`. `PinCurrentThreadToNonWorkerCores()` keeps coordinator/PLE threads off pool worker cores, with experimental spin defaults `AILA_CPU_POOL_SPIN_US = AILA_Q4E_CPU_HANDOFF_SPIN_US = 500` balancing low CPU utilization (~32–36%) and near-peak throughput.
   - Cold experts execute directly from `Qwen4ExpHostArena` via completion-ordered single-pass AVX2 dispatch (`AILA_Q4E_CPU_COMPLETION_SINGLE_PASS = 1`, 4-row `nf4_q8_dot_activation64_rows4`, inline `h` quantization, unconditional `_mm256_permute4x64_epi64`), overlapped across layers via deferred CPU join (`AILA_Q4E_DECODE_DEFER_CPU_JOIN = 1`) and `ev_route` signaling.

### 3.4 Built-In Speculative Execution (MTP)
- **Dynamic Draft GPU Slot Sizing (`src/models/qwen4_exp/Qwen4ExpLoader.cpp`)**: `AILA_Q4E_MTP_DRAFT_SLOTS` defaults to **`256`** on `Qwen4-35B-A3B` (`num_experts <= 256 ? num_experts : 64` — 100% GPU-resident draft experts) and **`64`** on 512-expert `Qwen3.8-Flash-Next` (with async zero-VRAM adaptive hotset promotion on `copy_q_`).
- **Single-Submit Native L0 Draft & Overlapped Pipeline**: `Qwen4ExpMtpDraft::TryStepL0` (`AILA_Q4E_MTP_L0_DRAFT = 1`) fuses `append_argmax_bf16_l0` directly inside `draft_full_cl`, uses L0 Main Copy Engine (`ordinal 1`) hardware-overlapped checkpoint capture (`AILA_Q4E_MTP_L0_COPY_CAPTURE = 1`), async L0 `kvOnly` + `lastHidden` handoff, and pipelined native L0 rollback (`AILA_Q4E_MTP_L0_ROLLBACK = 1`) with zero-copy ESIMD GDN replay from checkpoint.
- **Lossless Speculative Sampling & Multi-Row Verification (`rows = 2..4`)**: Implements exact Leviathan et al. (2023) rejection sampling with residual `max(0, p_target - p_draft)` for `--sample` (`top_k <= 64`), supports `thinkingBudget` and multi-turn prefix reuse (`SaveSnapshot` / `RestoreSnapshot`), uses fused multi-row verify prepare (`AILA_Q4E_VERIFY_DECODE_PREPARE = 1`) and weight reuse (`AILA_Q4E_VERIFY_LINEAR_REUSE = 3`), and supports optional dynamic `T = 2..4` margin gating (`AILA_Q4E_MTP_MARGIN_TH1/2`, `AILA_Q4E_MTP_VERIFY_MARGIN_TH2/3`).
- **Prompt Lookup Drafts (`Qwen4ExpPromptLookup`, `AILA_Q4E_MTP_PROMPT_LOOKUP = 0` by default)**: Extends MTP windows up to `4` rows with text copied from an earlier occurrence of the current ending in the same session. With streamed KV, `rows = 3..4` MTP windows stay on native L0: the first three `indexer_k` ring slots are saved with the recurrent checkpoint and restored when a rejected suffix crossed a 4-token block.

---

## 4. Decode & Retained Research Subsystems

The following decode and experimental subsystems are actively maintained and covered by unit/module tests:

- **QSA KV Streaming (`QsaKvStreamOps`, `AILA_Q4E_KV_STREAM=1`) & Dynamic DXGI Budget**: Keeps authoritative full-context QSA K/V (and INT8 scales) in lazily grown `16K`-token pinned host USM segments (`AILA_Q4E_KV_HOST_SEGMENT_TOKENS=16384`) and replaces the `768 MB` full-context host `indexer_k` with a `24 KB` (`{8, 128}`) per-layer device tail ring + shared prefill staging buffer, while holding `indexer_compressed_k` and a bounded KV VRAM slot pool with device-side CLOCK eviction (`ops::qsa_kv_stream_resolve`), and stages chunked prefill 1 layer at a time inside `buf_.phase_scratch` (`ops::qsa_kv_stream_stage_from_host`). At load and prefill boundaries, `DxgiMemory` (`AILA_Q4E_DXGI_BUDGET=1`) adapts `ExpertCache` ceiling to real available VRAM, auto-selects KV resident tiers (`8208/16384/32768/65536` when `AILA_Q4E_KV_RESIDENT_TOKENS` is unset), and trims `phase_scratch` + prefill scratch (`1,356.7 MB`) right after prefill (`AILA_Q4E_AUTO_DECODE_TRIM=1`, trigger `2048 MiB`). Combined with pageable shared `embed_tokens` (`-1.18 GiB` locked RAM), post-load unmapping of `96` unused SafeTensors shards, `512`-row `hiddenRows` (`-150 MB` MTP VRAM), QSA-bounded `decode_scores`/`decode_attn_partials` (`-73 MB` VRAM), batched MTP draft catch-up (`StepBatchKvOnly`), and multi-row sparse QSA decode attention (`attention_decode_qsa_rows`), `262K` INT8 Session VRAM stays `503.2 MB`, GPU slots rise `2,978 -> 3,070` (`7,499 MB`, `54.5%` decode hit rate), peak system RAM drops from `>98%` to `93.9%` peak / `93.3%` steady (`4.0-4.4 GiB` free on 64 GiB host), and 20K TTFT reaches `35.67s (~560 tok/s)` with decode `~24-25 tok/s`. Auto-enabled in `SessionMemory` when `AILA_Q4E_KV_STREAM` is unset at `>=64K` BF16 or `>=128K` INT8 (provided the resident slot pool is smaller than the logical block count); `tools/server/start-qwen38.ps1` only forwards CLI options.
- **Adaptive Resident Decode (`RunResidentDecode`)**: Single-token and small-window decode over `Qwen4ExpAdaptiveCache` + `Qwen4ExpHostArena`, backed by Aurex ESIMD decode operators, fused router + shared gate (`moe_front_fused`), pending MLP residual deferral into the next layer's HC RMSNorm, and dynamic hotset swaps.
- **Single-Queue Native Level Zero Per-Layer Decode Replay (`Qwen4ExpL0Decode`, `AILA_Q4E_L0_DECODE=1`)**: Pre-records closed Level Zero Regular Command Lists per layer (`sync_slots_cl`, `embed_cl`, `layer_cl`, `acc_cl`, `head_cl`) on `actx.ze_compute_queue()` with `GraphControl` indirect replay, device-routed resident MoE experts inside `layer_cl[L]`, and per-layer `ev_route` host-CPU cold-expert overlap across both dense (`<= 2051`) and sparse QSA (`> 2051`) context, BF16/INT8 KV, direct/streamed KV, and `rows=1..4`.
- **Multi-Token Prediction (`Qwen4ExpMtpDraft`, `Qwen4ExpMtpRuntime`)**: Speculative draft head (`mtp.layers.0`) with a dynamically sized GPU expert cache (`AILA_Q4E_MTP_DRAFT_SLOTS`, defaulting to `256` on 35B and `64` on 512-expert models), native L0 draft execution (`AILA_Q4E_MTP_L0_DRAFT=1`), and multi-row verification alignment (`AILA_Q4E_MTP_DRAFT`).
- **DFlash 2 Block-Parallel Speculative Decoding (`DFlash2DraftModel`, `DFlash2Runtime`, `DFlash2L0Ops`)**: Opt-in external 5-layer parallel block drafter (`--dflash2-model`, `B=8` causal `sw=2048` for `Qwen4-35B-A3B`; `B=16` bidirectional for `Qwen3.5-4B`) with online `Q2/nf4` quantization (`151.4 MB` VRAM + `242.5 MB` host codebooks), monolithic L0 Draft+LM+TopK+Selector graph, single-pass 7/8-row ESIMD W8A16 LM Head, zero-barrier subgroup-16 Split-K FlashDecoding block attention, Copy Engine async GDN/PLE capture, confidence-gated adaptive 2/4-row verify chunking, 8192-aligned prefill with sliding-window tail capture, and strict mutual exclusion with built-in MTP (`MTP=0.0 MB`).
- **CPU Heterogeneous Cold Expert Execution (`Qwen4ExpExpertExecutor`, `Qwen4ExpCpuExpertOps`)**: Bounded TBB/AVX2 worker executing cold experts directly from `Qwen4ExpHostArena` in parallel with GPU hotset execution (`StartArenaCold*`, `RunGraphColdPacket`, `StartArenaVerifyRows`).
- **Kernel Variants (`src/ops/moe/MoeExpertXmx.cpp`)**: Retained for decode/prefill A/B microbenchmarks (`perf/qwen4exp/`).

---

## 5. Default Production Configuration & Verification Commands

All production optimizations for `Qwen4Exp` on Intel Arc A770 are built directly into the C++ runtime defaults (no `--performance-preset` flag required):
- **SYCL / Level Zero Runtime (`EnvUtils::configure_sycl_runtime_defaults` + `Context`)**: Automatically configures `UR_L0_USE_COPY_ENGINE=1`, `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, `UR_L0_BATCH_SIZE=64`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`, and `SYCL_CACHE_PERSISTENT=0` before the first SYCL/UR initialization (covering `Aila.exe`, `AilaWorker.exe`, `AilaShared.dll`, and `AilaInference.dll`) while respecting explicit environment overrides.
- **Built-in `Qwen4Exp` Defaults**: `AILA_Q4E_L0_DECODE=1`, `AILA_Q4E_HC_W8A16=1`, `AILA_Q4E_MTP_L0_DRAFT=1`, `AILA_Q4E_PREFILL_XMX=1`, `AILA_Q4E_PREFILL_EXPERT_XMX_COMPACT=1`, `AILA_QSA_PREFILL_XMX=1`, `AILA_Q4E_GDN_XMX_SCAN=1`, `AILA_Q4E_DIRECT_PREFILL_IO=1`, `AILA_Q4E_PHASE_SCRATCH=1`, `AILA_PREFILL_CHUNK=8192`, `AILA_Q4E_INLINE_CHECKPOINT=1`, `AILA_Q4E_LONG_INLINE_CHECKPOINT=1`, `AILA_Q4E_PREFILL_EXPERT_XMX_MIN_M=192`, `AILA_Q4E_GDN_CHUNK_MODE=1`, `AILA_VRAM_RESERVE_MB=1050`, `AILA_Q4E_LM_HEAD_Q8=1` (`AILA_Q4E_LM_HEAD_NF4=0` opt-in), `AILA_Q4E_MAX_GPU_SLOTS` cap = `3072` (MTP) / `3456` (non-MTP + Q8 head) / `3360` (non-MTP + BF16 head), `AILA_Q4E_MTP_MAX_CONTEXT=262144`, `AILA_Q4E_CPU_OVERLAP=1`, `AILA_Q4E_MOE_COPY_VIA_COPYQ=1`, `AILA_Q4E_CPU_RESULT_HOST_READ=1`.
- **Aligned CLI & Server Long-Context Options**:
  - `Aila.exe` uses `--kv-type auto|bf16|int8`, `--prefill-chunk N`, `--mtp` / `--no-mtp`, `--mtp-max-context N`; `AilaServer.exe` uses `--kv-type auto|bf16|int8`, `--prefill-chunk-size N`, `--mtp` / `--no-mtp`, `--mtp-max-context N`.
  - **Two distinct thresholds**: (1) **INT8 KV auto-selection** (when `--kv-type auto` and `AILA_KV_QUANT`/`AILA_KV_QUANT_FORMAT` are unset): `max_seq_len <= 65536` stays BF16; `max_seq_len > 65536` (e.g. `65537`, `131072`) selects INT8 (`AILA_KV_QUANT_FORMAT=int8`). (2) **QSA KV streaming** (`SessionMemory`, when `AILA_Q4E_KV_STREAM` is unset): activates at `>=65536` for BF16 KV or `>=131072` for INT8 KV, provided the resident VRAM slot pool is smaller than the logical block count.

### Unified Verification & Benchmarking (`scripts/verify.py`)
```bash
# Tier 1: Fast operator/kernel inner loop (zero weights)
python scripts/verify.py run --family qwen4_exp --tier fast

# Tier 2: Pre-commit CTest gate via scripts/aila.py (cpu + qwen4exp)
python scripts/aila.py test --suite cpu --build-dir build-aot
python scripts/aila.py test --suite qwen4exp --build-dir build-aot

# Tier 3: Real-model E2E module/tolerance/preset parity + CLI smoke
python scripts/verify.py run --family qwen4_exp --tier real --model <path-to-model>

# Tier 4: Real-model AilaServer continuous batching parity & throughput
python scripts/verify.py run --family qwen4_exp --tier server --model <path-to-model> --batch 2

# Full 3-point Prefill Scoreboard (2K / 5K / 8K, Windows)
pwsh -NoProfile -File tools/bench/prefill-bench.ps1 -Tokens @(2026, 4952, 7878) -Chunk 8192
```

---

## 6. DFlash 2 Block-Parallel Speculative Decoding (Round 18+, A770 Verified)

For text-only generation — supporting **both greedy and lossless speculative sampling** (CLI `--dflash2-model` and `AilaServer --dflash2-model`), `DFlash2Runtime` replaces built-in `T=2` MTP with an external 5-layer parallel block drafter ([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) / [ModelScope](https://www.modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2), `B=8`, causal, `sliding_window=2048`, 5 target tap layers, low-rank `CandidateSelector` with `rank=256, top_k=16`):

- **Online NF4 (`Q2/nf4`, default) + Host Codebooks**: Quantizes 5-layer backbone + `fc` to standard NF4 (`gs=64`, compact BF16 absmax scales) at load time while keeping `conv` / `selector` / norms in BF16 and codebooks in host mmap (`151.4 MB` draft weights + `82.1 MB` runtime scratch + `10.0 MB` session KV, saving `359.8 MB` VRAM vs `Q0/bf16`). Strictly disables built-in MTP (`MTP = 0.0 MB`, freeing `545 MB` VRAM -> **`7,224` GPU-resident experts** vs `7,124` under MTP).
- **Monolithic Native L0 Drafter Graph (`DFlash2DraftModel::TryRunDraftAndSelectL0`, `DFlash2L0Ops`)**:
  - Fuses `Add+RMSNorm`, parallel `q/k/v` NF4 GEMV, parallel `q/k` RoPE, fast `append_gemv_bf16_l0` for `conv.kernel_proj` / `selector_hidden_proj`, **single-pass 7/8-row ESIMD W8A16 LM Head** (`DFlash2LmHeadW8A16EsimdKernel`, halving 508.6 MB LM-head HBM reads), and **zero-barrier subgroup-16 Split-K FlashDecoding** (`K_SPLITS=16`, `1.02 MB` shared scratch, `0` workgroup barriers) into one persistent Level Zero command list.
  - Cuts total Draft + LM Head + Top-K + Selector latency from `11.57 ms/step` to **`4.52–4.94 ms/step`** at short context and **`6.25 ms/step`** at `ctx=2048..8192` (down from `18.65 ms/step`).
- **Lossless Speculative Sampling (`temperature > 0`, `top_p`, `top_k <= 64`, `seed`)**:
  - Draft steps evaluate proposal distributions over the candidate/selected token distribution (`DFlash2DraftModel::DraftAndSelect` with temperature/top-k/top-p) while target verify rows run `aurex::sample_topk_topp_rows_bf16` and exact Leviathan et al. rejection sampling with residual `max(0, p_target - p_draft)`.
- **Async Copy Capture, 262K L0 Rollback, Adaptive `4 -> 2 / 3` Verify Chunking & Long-Context Prefill Parity**:
  - Overlaps 60 MB GDN/PLE checkpoint capture (and `q4_indexer_k_tail_ckpt_` for `indexer_k_tail_only` at 262K QSA) on the dedicated L0 Copy Engine with Drafter compute; pre-caches `[B-1]` MASK embeddings on device (only 4 KB anchor H2D per step). `DFlash2Runtime::TrySubmitQ4L0Rollback` (`AILA_DFLASH2_L0_ROLLBACK=1`) restores `q4_indexer_k_tail_ckpt_` alongside GDN/PLE state on rejected draft rows, and `TryAppendTargetContextL0` (`AILA_DFLASH2_L0_CTX=1`) keeps `UpdateContext` on native L0.
  - Defers adaptive MoE swaps past verify chunks and throttles via `AILA_DFLASH2_SWAP_INTERVAL=32`.
  - Uses free draft Top-K margins (`m0/m1/m2` for greedy, `q0/q01/q012` probability thresholds for sampling) to shrink uncertain verify chunks from `4 -> 2` or `4 -> 3` rows (`AILA_DFLASH2_ADAPTIVE_CHUNK=1`, `AILA_DFLASH2_ADAPTIVE_CHUNK3=1`), automatically tightening thresholds when GPU expert residency drops below `55%` (long-context streamed KV regimes).
  - Aligns `PrefillQwen4Exp` with `AILA_PREFILL_CHUNK=8192` and caps `dflash2_capture_` (`aux_row_offset`) to the trailing `sliding_window + block_size` (`2056` rows = `40.2 MB` transient peak), holding 6.4K–216K long-context prefill within `~0.8–1.5%` of the non-DFlash2 baseline.
- **Server Multi-Turn / Offload / Warmup Parity & Fallback Safety**:
  - `DFlash2DraftModel` & `DFlash2Runtime` implement `SaveSnapshot` / `RestoreSnapshot` and `SuspendState` / `ResumeState` parity with built-in MTP for multi-session prefix cache rollback and idle session VRAM offload (`AILA_Q4E_IDLE_SESSION_OFFLOAD`), plus startup warmup in `LoadedModel`.
  - Text-only requests (greedy or sampled with `top_k <= 64`, `AILA_DEVICE_SAMPLING=1`, and no penalties; plus `thinking_budget <= 0` in standalone CLI) use windowed `ForwardWindow` (up to 8 tokens/step on Qwen4, 16 on Qwen3.5); penalties, `top_k > 64`, host-forced sampling, and vision requests transparently fall back to standard single-token decode while keeping `DFlash2` context synchronized. On a single GPU, `AILA_Q4E_VISION_TEXT_REPLAY=1` also enables windowed decode for the text that follows an image prompt.

### A770 16 GB Linux Measured Scoreboard (`Qwen4-35B-A3B BNB NF4`, Greedy, No-Think)

| Workload | Normal | MTP (`T=2`) | DFlash 2 NF4 (Default) | Speedup vs Normal | Notes |
|---|---:|---:|---:|---:|---|
| `Code` E2E (`128 tok`, len=33) | `69.9 tok/s` | — | **`126.9 tok/s`** | **`1.82×`** | `EAL=5.08`, `draft=4.75 ms/step` |
| `Math` E2E (`128 tok`, len=58) | `65.0 tok/s` | — | **`123.5 tok/s`** | **`1.90×`** | `EAL=5.52`, `draft=4.94 ms/step`, 100% exact |
| `QA` E2E (`128 tok`, len=28) | `70.8 tok/s` | — | **`95.6 tok/s`** | **`1.35×`** | `EAL=3.02`, `draft=4.52 ms/step` |
| CLI 45-tok Code (`128 tok`) | `~69.3 tok/s` | `~85.3 tok/s` | **`117.8 tok/s`** | **`1.70×`** | `1.38×` vs MTP (`BF16` drafter: `116.0 tok/s`) |
| `AilaServer` HTTP (`128 tok`, warm) | — | — | **`~112+ tok/s`** | — | `2192.7 ms` total HTTP incl. 45-tok prefill |
| `PP=512` Prefill | `555.3 tok/s` (`922 ms`) | `527.1 tok/s` (`971 ms`) | **`533.5 tok/s` (`960 ms`)** | `-3.9%` | Faster than MTP (`-12 ms`) |
| `PP=2048` Prefill / `tg16` | `1241.8` / `59.1 tok/s` | `1196.6` / `56.8 tok/s` | **`1177.8` / `111.4 tok/s`** | `-5.1%` / **`1.88×`** | `draft=6.25 ms/step` at `ctx=2048` |
| `PP=4096` Prefill / `tg16` | `1907.6` / `54.6 tok/s` | — | **`1839.7` / `100.6 tok/s`** | `-3.6%` / **`1.84×`** | Single-chunk prefill + `2056`-row tail cap |
| `PP=8192` Prefill / `tg16` | `2264.5` / `54.0 tok/s` | — | **`2138.0` / `87.9 tok/s`** | `-5.6%` / **`1.63×`** | `draft=6.26 ms/step`, `40.2 MB` peak aux tmp |

---

## 7. Windows 11 Desktop Coexistence & Long-Context Server Tuning (16 GB Arc A770)

When running `AilaServer` (`qwen4exp_nf4`, `Qwen4-35B-A3B BNB-NF4`) unattended on a **Windows 11 + 16 GB Arc A770** host shared with WDDM desktop consumers (DWM, browsers, remote desktop), single-stream `128K` / `256K` stability depends on reserving explicit DXGI headroom and avoiding private RAM exhaustion:

- **Recommended Single-Stream Server Profile**:
  - `--sessions 1 --decode-batch-size 1 --kv-type int8 --prefill-chunk-size 4096 --mtp --mtp-max-context <ctx>` (`131072` or `262144`), plus `AILA_Q4E_LM_HEAD_NF4=1` when maximizing GPU-resident MoE expert slots (`--cpu-threads` tuned to physical cores).
  - Keep `--no-ple-host-ram` (the default) on 32 GB system-memory hosts at `256K`: `262K` INT8 QSA host KV/state mirrors allocate `~2.9 GiB` (`SessHost`), so leaving the `~11.9 GiB` PLE shards memory-mapped prevents unnecessary private commit growth.
- **WDDM VRAM Reserve (`AILA_VRAM_RESERVE_MB` / `--vram-reserve-mb`)**:
  - The built-in default (`1050 MB`; or `1200–1400 MB` on desktop-shared single-session setups) is comfortable at `128K`.
  - At **`256K` (`--context 262144`)**, setting `AILA_VRAM_RESERVE_MB=1800` (or `--vram-reserve-mb 1800`) reserves extra DXGI headroom for DWM/desktop surfaces before capping adaptive GPU expert slots (`6,531` GPU-resident / `3,709` CPU cold experts, `ModelResidentDevice=12.37 GiB`, `SessDev=421.5 MiB`, peak DXGI dedicated VRAM `~14.4 GB` / `15.9 GB`), preventing WDDM eviction stalls while holding `86.0–87.6 tok/s` decode and `1,755–1,887.6 tok/s` 12K prefill.
- **Daemon Recovery & Prefix-Cache Hygiene**:
  - Set `AILA_SERVER_EXIT_ON_WORKER_FAULT=1` under Windows Task Scheduler / service wrappers so faulted workers exit with code `3` for automatic restart (see [inference-server.md](../serving/inference-server.md)).
  - Keep `system` prompts byte-identical across turns and append volatile state (timestamps, turn history) at the end so Hybrid GDN snapshots remain reusable under `--reuse-sessions 1`.

---

## 8. Native MLX 4-Bit Support (`mlx-community/Qwen4-35B-A3B-4bit`)

In addition to bitsandbytes NF4, `Qwen4ExpBnb4Backend` natively loads **Apple MLX affine 4-bit (`group_size=64`)** checkpoints such as [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) zero-conversion (auto-detected via `config.json` `quantization: {bits: 4, group_size: 64, mode: "affine"}`):

- **Execution Stack**: Uses Aurex ESIMD L0 decode kernels for MLX4 weights, online-dequant MLX4 XMX MoE prefill (no persistent BF16 materialization), and AVX2 Q8 cold-expert forward on `Qwen4ExpHostArena`.
- **DFlash 2 Compatibility**: Because `mlx-community/Qwen4-35B-A3B-4bit` omits the built-in MTP head, pair it with `--dflash2-model` (`RadixArk/Qwen4-35B-A3B-Dflash2`). `--dflash2-quant` supports both default online `nf4` and online MLX affine modes (`mlx4`, `mlx4-all`, `mlx2`/`mlx3`/`mlx5`/`mlx6`/`mlx8`).
- **Further Details**: See [MLX_Quantization.md](MLX_Quantization.md) for format details and cross-model MLX benchmarks.

---

## 9. Compressed-Tensors AWQ W4A16 Support (`kfcVme50/Qwen4-35B-A3B-AWQ-W4A16`)

Source checkpoint: [`kfcVme50/Qwen4-35B-A3B-AWQ-W4A16`](https://modelscope.cn/models/kfcVme50/Qwen4-35B-A3B-AWQ-W4A16) (ModelScope).

`Qwen4ExpBnb4Backend` also loads **`compressed-tensors` `pack-quantized` AWQ W4A16** checkpoints whose routed expert projections are symmetric INT4 with `group_size=128`: `config.json` must carry `quantization_config.quant_method="compressed-tensors"`, `format="pack-quantized"`, and `config_groups.<g>.weights = {num_bits: 4, group_size: 128, symmetric: true, type: "int", strategy: "group", dynamic: false}`. Only exact Qwen4Exp 35B/80B hybrid specs are accepted.

- **Checkpoint layout**: The checkpoint (`qwen4_moe` / `qwen4_moe_text`) keeps routed experts in per-expert `weight_packed` (`I32`), `weight_scale` (`BF16`), and `weight_shape` (`I64`) tensors, and leaves all dense projections (attention, GDN, HC, shared expert, PLE `key_proj`/`value_proj`, embed, lm_head) in BF16. The 41 GB BF16 PLE n-gram embedding table stays file-backed mmap (never copied into host RAM).
- **Native g128 slot layout (`MoeAwqG128SlotDesc`)**: packed nibbles are copied verbatim (LSB-first offset-binary, `stored = signed + 8`) and each g128 BF16 scale is stored once, with no bias tensor; dequantization is `(stored - 8) * scale`, evaluated in FP32 as `stored * scale + (-8 * scale)`. Dedicated Aurex ESIMD routed/eager decode kernels, GRF256 online-dequant grouped AWQ XMX prefill kernels, L0 appenders (`11` kernel args, `spill=0 B`, `priv=0 B`), and the AVX2 Q8 CPU cold-expert complement specialize on g128. Dense projections use native BF16 `Linear`/`Projection` (with host-to-GPU fused-row assembly and upstream unit-offset `RMSNorm` handling).
- **Execution (text-only MVP)**: Decode uses the native L0 plan: BF16 dense projections are emitted through `append_gemv_bf16_l0` / `append_gemv_bf16_gate_up_swiglu_l0`, routed experts through the native AWQ g128 L0 kernels, and cold experts overlap on the host CPU; prefill uses BF16 dense GEMM and compact online-dequant AWQ XMX MoE. Cross-session batch L0 remains disabled for this format, matching the MLX4 checkpoint limitation.
- **BF16 ESIMD GEMV**: BF16 dense L0 projections use Aurex `EsimdBf16GemvKernel` (double-buffered weight loads, L1-streaming/L2-uncached hints, vector accumulation, `RowsPerWG x KSplit` tiling with SLM reduction) mirroring the MLX/NF4 ESIMD GEMV structure; the generic SYCL kernel remains the fallback for non-aligned shapes and rows > 4. All instantiated kernels report `spill=0 B`, `priv=0 B`.
- **Built-in MTP support (`--mtp`)**: The checkpoint's `model_mtp.safetensors` stores the full MTP head in BF16 (including stacked `mtp.layers.0.mlp.experts.{gate_up,down}_proj`). On load, `Qwen4ExpLoader` converts those BF16 experts once (GPU `aurex::quantize_bf16_to_nf4_64` + 8-bit nested absmax encoding) into the existing nested-NF4-256 host layout, and `Qwen4ExpMtpDraft` accepts BF16 dense/FC projections via `Projection` (with BF16 L0 GEMV/fused SwiGLU emitters). Draft slots default to all `256` resident experts.
- **Opt-in dense re-quantization (`AILA_Q4E_AWQ_DENSE_MLX8=1`)**: Re-encodes the BF16 GDN/QSA/shared-expert dense matrices to MLX affine 8-bit group-64 on load (`ops/MlxAffineHostQuant.hpp`, router/norms/PLE/embed/lm_head unchanged), reusing the existing MLX8 L0/GEMM paths. Default stays `0` to preserve exact BF16 dense weights; enabling it trades small 8-bit dense quantization error for lower weight footprint and faster decode.
- **Current limitations**: Vision is still disabled for this checkpoint (text-only build; vision weights skipped automatically). Cross-session batch L0 remains disabled, matching the MLX4 checkpoint limitation; MTP works on single-stream/PP text paths.

---

## 10. Mixed-Precision MLX oQ4e Support (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`)

Source checkpoint: [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) (ModelScope).

`Qwen4ExpBnb4Backend` natively loads **mixed per-tensor Apple MLX affine** checkpoints produced by oMLX/oQ (`config.json` top-level `quantization` with default `{bits, group_size, mode: "affine"}` plus per-tensor overrides). Only exact Qwen4Exp 35B/80B hybrid specs are accepted; other model families continue to require uniform MLX quantization.

- **Checkpoint layout (`Qwen4-35B-A3B-oQ4e-mtp`)**: routed experts are 4-bit g64 affine in stacked `mlp.switch_mlp.{gate_proj,up_proj,down_proj}` tensors under the `language_model.model.` key prefix; GDN/QSA/HC/PLE `key_proj`/`value_proj`/`embed_tokens`/`shared_expert_gate` are 8-bit g64; shared experts are 8-bit g128; `lm_head` is 6-bit g64; the 128 PLE n-gram shards are 4-bit g32 (`ngram_embedding.shards.N.{weight,scales,biases}`); router, norms and vision stay BF16. Norms retain upstream Qwen4 unit-offset convention (`1 + weight`), identical to AWQ.
- **Format/key adaptation**: `ModelSpec` parses all per-tensor overrides and exposes `resolve_tensor_affine`; weight prefix resolution supports `model.`, `model.language_model.`, `language_model.model.` and `language_model.`; `Qwen4ExpHostArena` loads the `language_model.model...switch_mlp` expert layout directly into the MLX4 g64 slot arena; PLE supports MLX n-gram shards with generic host row dequant (4-bit g32) while staying file-backed mmap.
- **Exact/lossless re-encodings**: 8-bit g128 shared experts use the same packed byte codes as 8-bit g64; each g128 scale/bias is duplicated into two g64 groups bit-for-bit so Aurex's native MLX8 g64 ESIMD/L0 fast paths are reused without changing checkpoint semantics. HC 8-bit g64 is dequantized and re-encoded to W8A16 group-64 to keep the fused L0/eager HC kernels at 8-bit bandwidth. `lm_head` uses native MLX 6-bit g64; `embed_tokens` uses generic host MLX affine lookup; L0 eligibility accepts bits `{2,3,4,5,6,8}` for group-64 MLX affine.
- **Text-only MVP**: mixed-precision checkpoints skip vision and reject `--mtp` with a clear error (use `--no-mtp`). Cross-session batch L0 remains disabled, matching the MLX checkpoint limitation.
- **Current limitations**: Built-in MTP and vision are not yet enabled for this mixed-precision format; `--mtp` is rejected and vision (`vision_tower.*`) is skipped automatically.
