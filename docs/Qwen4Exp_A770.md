# Qwen4Exp (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`) on Intel Arc A770 — Architecture & Performance Reference

> **Status:** Post-Round-18 Architecture Reference (262K Native L0 + Device-Routed MoE + HC W8A16 + Native L0 PLE/MTP-Draft + Compact XMX MoE / ESIMD XMX QSA & GDN Prefill + **DFlash 2 Block-Parallel Speculative Decoding**).
> `docs/plans/` intermediate logs and the legacy `Qwen4ExpExpertCache` / `Qwen4ExpLayerStage` / `Qwen4ExpLayerMajor` / `L0HostImport` / `Qwen4ExpTokenGraph*` / `Qwen4ExpWholeTokenGraph` modules have been retired.
> Environment variable reference: [`docs/Environment_Variables.md`](Environment_Variables.md).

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

### Windows 10 checkpoint loading

On one Windows 10 Pro 22H2 system (build 19045.3570, Arc A770 16 GB, driver
32.0.101.9175), Aila v0.4.1 reported
`parse bitsandbytes quant_state failed: UTF8_ERROR` while loading
`Qwen4-35B-A3B-OU-BNB-NF4`. All 641 quantization JSON tensors parsed when
read directly from the original shards. The following combination allowed the
stock worker to load and generate on that machine. The underlying fault and
the contribution of each setting remain unisolated. If loading works normally,
keep the original files and defaults.

1. From the Aila source tree, use Python 3.10+ to make a separate inference
   copy. Allow about 34 GB of additional disk space for this checkpoint.
   Choose a destination that does not exist. No GPU or Python packages are
   required for this step.

```powershell
$source = 'D:\Models\Qwen4-35B-A3B-OU-BNB-NF4'
$copy = 'D:\Models\Win10\Qwen4-35B-A3B-OU-BNB-NF4'
python .\tools\align_safetensors.py $source $copy
if ($LASTEXITCODE -ne 0) { throw 'Checkpoint conversion failed' }
```

The tool accepts `model.safetensors` or a `model.safetensors.index.json`
with local shard filenames. It aligns each original tensor’s file offset to
4096 bytes using header spaces and explicit zero-filled U8 tensors named
`__win10_pad_*`. It verifies the payloads against the source before publishing
the directory. The original index still lists only model weights. The copy
includes common Qwen tokenizer and configuration files, including
`tokenizer-compat`, and omits model Python scripts. Use this layout locally
with Aila. Other loaders may reject the extra tensors.

2. In the same fresh PowerShell window, change to the extracted Aila release
   directory. Pass the runtime settings through the server’s worker environment
   filter. These changes last only for this shell and its children.

```powershell
$runtime = @{
    SYCL_UR_USE_LEVEL_ZERO_V2 = '0'
    UR_LOADER_USE_LEVEL_ZERO_V2 = '0'
    UR_L0_USE_IMMEDIATE_COMMANDLISTS = '0'
    SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS = '0'
    UR_L0_USE_COPY_ENGINE = '0'
    SYCL_PI_LEVEL_ZERO_USE_COPY_ENGINE = '0'
    UR_L0_BATCH_SIZE = '64'
    SYCL_PI_LEVEL_ZERO_BATCH_SIZE = '64'
}
foreach ($name in $runtime.Keys) { Set-Item "Env:$name" $runtime[$name] }
$forward = @($env:AILA_WORKER_ENV_PASSTHROUGH -split ';') + @($runtime.Keys)
$env:AILA_WORKER_ENV_PASSTHROUGH = ($forward | Where-Object { $_ } | Sort-Object -Unique) -join ';'
$env:AILA_Q4E_HOST_ARENA_PINNED = '1'
$serverArgs = @(
    '--model', $copy, '--backend', 'qwen4exp_nf4', '--host', '127.0.0.1',
    '--port', '8080', '--context', '32768', '--kv-type', 'auto', '--ple-host-ram',
    '--sessions', '1', '--decode-batch-size', '1', '--prefill-chunk-size', '512',
    '--cpu-threads', '8', '--mtp', '--mtp-max-context', '32768'
)
& .\AilaServer.exe @serverArgs
```

3. Wait for `LLM model ready`, check `Invoke-RestMethod http://127.0.0.1:8080/health`
   in another shell and send a short prompt in the web UI. This is a loading
   check. For throughput tests, tune the prefill chunk separately.
   To revert, stop the server, close the shell and launch normally with the
   original model directory. The generated copy can then be removed.


## 2. Memory & Expert Residency Architecture

Because 48 layers × 512 experts × 2.5344 MB = **62.28 GB** of expert weights cannot fit in 16 GB VRAM, `Qwen4ExpBnb4Backend` partitions all 24,576 experts across two complementary tiers with zero checkpoint mmap fallback at runtime:

### 2.1 `Qwen4ExpAdaptiveCache` (GPU Resident Tier)
- **Resident slot cap formula (`Qwen4ExpLoader.cpp`)**: Default `AILA_Q4E_MAX_GPU_SLOTS` cap is **`3,456`** (non-MTP + `AILA_Q4E_LM_HEAD_Q8=1`, 48×72, ~8.16 GiB / 8.76 GB payload), **`3,360`** (non-MTP + BF16 `lm_head`), or **`3,072`** (MTP enabled via `AILA_Q4E_MTP_DRAFT=1` / `AILA_Q4E_SERVER_MTP=1`, 48×64, reserving `705 MiB` for the draft model + 64 draft expert slots). Actual allocated slots are `min(max_gpu_slots, floor(expert_cache_bytes / 2,534,400) - 2 * staging_slots)`. (Earlier 2,800-slot figures in historical rounds are superseded.)
- Sized automatically at model load from available VRAM after subtracting static weights (~3,672–3,752 MB with `AILA_Q4E_LM_HEAD_Q8=1`, saving 568.4 MiB vs. BF16 `lm_head`), session KV/recurrent state (445 MB at `max_seq = 12288`), MTP reserve (`705 MiB` when active), and headroom reserve (`AILA_Q4E_VRAM_RESERVE_MB = 1400`), maintaining **~1.15–1.6 GB** free physical VRAM at peak 8K prefill (preventing WDDM eviction stalls during 8K `PhaseScratch` expansion).
- Each slot stores compact packed NF4 `gate_up` (1,638,400 B) + `gate_up` u8 absmax codes (51,200 B) + `down` packed (819,200 B) + `down` u8 absmax codes (25,600 B) = **2,534,400 bytes**.

### 2.2 `Qwen4ExpHostArena` (Large-Page Host Complement)
- **21,120 cold experts (49.89 GiB)** at `3,456` GPU slots, or **21,504 cold experts (50.80 GiB)** at `3,072` GPU slots, held in Windows large-page (`MEM_LARGE_PAGES`, requires `SeLockMemoryPrivilege`; set `AILA_Q4E_HOST_ARENA_PINNED=1` for pinned host fallback) alongside per-layer nested scale metadata (`LayerNestedMetadata`).
- Together, `num_gpu_slots + cold_experts = 24,576` experts are 100% memory-resident after load.

### 2.3 Direct-Arena DMA Staging via `copy_q_`
- Cold experts routed during prefill are streamed directly from `Qwen4ExpHostArena` into a **2-bank × 16-slot** GPU staging ring over a dedicated in-order `copy_q_`.
- **Adjacent-slot copy coalescing**: Consecutive cold experts in the arena are merged into single contiguous `memcpy` transfers (~13–20 MB each).
- **Decoupled host submission & dequant release fence**: `StageColdExpertsAsync` does not stall the host submit thread on `staging_copy_` under `direct_arena`, and each staging bank is released as soon as `submit_dequant` completes (`AILA_Q4E_STAGE_DEQUANT_FENCE=1`) rather than waiting for the end of the chunk's GEMM/scatter pipeline.

---

## 3. Prefill & Decode Architecture & Latest Scoreboard

### 3.1 Measured Prefill & Decode Scoreboard (`tools/prefill-bench.ps1 -Chunk 8192`, `max-seq 12288`)

| Prompt Tokens | Round 6 | Round 9 | Round 11 (`9169dc0`) | Round 12 Wall | **Current Wall** | **ms/token** | **Current Tok/s** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **2,007** | 10,177.8 ms (197.2 tok/s) | 8,277.9 ms (242.5 tok/s) | 7,966.9 ms (251.9 tok/s) | 7,421.5 ms (270.4 tok/s) | 7,421.5 ms | 3.698 | 270.4 tok/s |
| **4,895** | 11,701.2 ms (418.3 tok/s) | 9,847.4 ms (497.1 tok/s) | 9,751.9 ms (502.0 tok/s) | 9,526.6 ms (513.8 tok/s) | 9,526.6 ms | 1.946 | 513.8 tok/s |
| **7,764** | 15,071.3 ms (515.1 tok/s) | 12,282.8 ms (632.1 tok/s) | 12,317.0 ms (630.4 tok/s) | 12,008.2 ms (646.6 tok/s) | **11,447.5 ms** | **1.474** | **678.2 tok/s** |

- **Single-Stream TG Optimization (`Qwen4-35B-A3B-BNB-NF4`, 40L, `hidden=2048`, 256 experts, `-s 12288`, `AILA_Q4E_CPU_THREADS=8`, 192 tokens)**:
  - **Monolithic Single-Submit Native L0 `full_cl` (`AILA_Q4E_L0_MONOLITHIC=1`)** with hardware `zeCommandListAppendWaitOnEvents` / `zeEventHostSignal` + uncached host loads in `EsimdMoeOrderedAccumulateKernel` (eliminates 40× per-layer WDDM submits), **Fused Multi-Row L0 Argmax+Margin (`AILA_Q4E_L0_HEAD_ARGMAX=1`)**, **3/4-Step Single-Pass ESIMD GDN**, **L0 Main Copy Engine (`ordinal 1`) Hardware-Overlapped MTP Capture (`AILA_Q4E_MTP_L0_COPY_CAPTURE=1`)**, **Async L0 `kvOnly` + `lastHidden` Handoff**, and **Pipelined Native L0 Rollback (`AILA_Q4E_MTP_L0_ROLLBACK=1`)** (100% zero-SYCL hot path):
    - **`B1` (Greedy, no-MTP)**: `code` `66.19 → 85.00 tok/s (+28.4%)`, `essay` `83.68 tok/s`, `zh` `81.81 tok/s`.
    - **`T=2` (Greedy, default)**: `code` `82.28 → 109.64 tok/s (+33.3%)`, `essay` `79.93 → 108.07 tok/s (+35.2%)`, `zh` `80.42 → 107.24 tok/s (+33.3%)` — 100% bit-exact SHA-256 parity across all modes.
    - **`T=2` (`--sample -t 0.7 -p 0.9 -k 20`)**: `code` **`104.44 tok/s`**, `essay` **`101.32 tok/s`**, `zh` **`105.02 tok/s`**.
    - **`T=3` / `T=4` (Greedy)**: `code/T=3` `84.43 → 105.42 tok/s (+24.9%)`, `essay/T=3` `75.98 → 95.52 tok/s (+25.7%)`, `zh/T=3` `83.61 → 103.86 tok/s (+24.2%)`, `code/T=4` `70.38 → 84.06 tok/s (+19.4%)`. Because the 1-layer self-autoregressive `d=2` draft drops acceptance to `~42–56%` even at high `m1`, `T=2` remains the optimal default on A770 once WDDM submit tax is removed.
- **Decode throughput (Current — Aurex ESIMD + Single-Queue Native L0 Decode `AILA_Q4E_L0_DECODE=1`, `D:/QwenModels/Qwen3.8-Flash-Next-BNB-NF4-v2`)**:
  - **Non-MTP 256 Generated Tokens (`essay.json`)**: **`27.5 tok/s`** overall (`65–256` steady-state **`28.4 tok/s`**, `p50 = 35.39 ms`, `WallMs = 11,606.0 ms`, `cache hit = 44.1%`; up from pre-refactor `25.0 tok/s / 39.92 ms` and Round 12 `23.5–23.7 tok/s`).
  - **MTP Speculative Decode (`AILA_Q4E_MTP_DRAFT=1`, `T=2`, `3,072` slots, `essay.json` 256g)**: **`30.4 tok/s`** (`65–256` steady-state **`30.6 tok/s`**, `p50 = 28.26 ms`, `WallMs = 10,437.6 ms`, `cache hit = 41.1%`; up from Round 12 `28.8–29.2 tok/s`).
  - **Long-Context Sparse QSA (`ram-long.json`, `2135p + 32g`, `cached_len > 2051` auto-routed to pure Aurex ESIMD SYCL path)**: **`24.2 tok/s`** (`p50 = 39.95 ms`, `WallMs = 9,037.2 ms`, `cache hit = 34.6%`).
- **Historical Round 12 Baseline (for reference)**:
  - **Non-MTP (`essay.json`, 256g / 512g)**: `23.5–23.7 tok/s` (`p50 = 41.87–41.98 ms`) / `23.4–23.5 tok/s` (`p50 = 42.32 ms`).
  - **MTP (`AILA_Q4E_MTP_DRAFT=1`, `T=2`, 3-prompt 256g)**: `essay 29.15 tok/s`, `mtp-code 31.14 tok/s`, `mtp-zh 25.31 tok/s`; 512g `27.9 tok/s`; 8K prefill with MTP `12,290.7 ms (625.5 tok/s)`.
  - **Built-in Hotset & Threading**: `Qwen4ExpHotExperts.hpp` rebuilt from 38 multi-domain prompts + `agent6k-v1` + `h4-v1` (2.41M decode observations); `CpuTilePool` uses `DefaultTilePoolThreads() = clamp(total - 3, 1, 15)` (`15` workers on 18C Xeon) with `PinCurrentThreadToNonWorkerCores()` pinning Main/PLE off worker cores; adaptive swaps run asynchronously on `copy_q_` (`RunPendingAdaptiveSwap` overlapped with `ForwardLmHead` / `draft->Step`).
  - **T=3 / T=4 MTP Optimization & Dynamic Margin Gating**:
    - `Bnb4BitLinear::ForwardDecodeRows` (`packed_nf4_decode_rows_bf16<1..4>`) and `HyperConnectionOps` (`hc_decode_down_inject_k10240_rows_impl<2..4>`, `hc_decode_up_mix_k320_rows_impl<3..4>`) reuse weights across 3- and 4-row verification windows with exact B1 bitwise parity, while `Qwen4ExpMtpRuntime::ForwardWindow` extends the overlapped `greedy_bf16` + `kvOnly(proposal[1])` + `RunPendingAdaptiveSwap` fast path to `width = 2..4` and `EngineLoad` warms all widths `2..ConfiguredWidth()`.
    - Fixed `T=3` jumped from `24.14 / 28.48 / 20.28 tok/s` (`90–96 ms`) to **`27.46 / 32.34 / 22.86 tok/s`** (`79–85 ms`, **`+13.6%`**), surpassing `T=2` (`31.14`) on `mtp-code`.
    - Zero-cost top-2 logit margin tracking inside `ops::greedy_bf16` (`GreedyResult::reserved`) enables dynamic `T=2..4` gating via `AILA_Q4E_MTP_MARGIN_TH1`, `AILA_Q4E_MTP_MARGIN_TH2`, `AILA_Q4E_MTP_VERIFY_MARGIN_TH2`, and `AILA_Q4E_MTP_VERIFY_MARGIN_TH3`:
      - Dynamic `T=2/3` (`TH1=4.0, VERIFY_TH2=2.0`): `essay 29.16`, `mtp-code 31.87` (`32.56` at `TH1=4.5`), `mtp-zh 24.54 tok/s`.
      - Dynamic `T=2/3/4` (`TH1=4.5, TH2=6.0, VERIFY_TH2=2.0`): **`mtp-code 32.76 tok/s`** (`em/win=2.802`, `count=4` windows at `35.65 tok/s` / `3.921/4`), `essay 28.28`, `mtp-zh 24.72 tok/s`.
    - Remaining bottleneck for `T=3/T=4` on low-predictability prose/Chinese: CPU cold-expert compute (`~34–43 ms` across 15 AVX2 cores) + `draft->Step` LM-head bandwidth (`~4.2 ms/step`) + partial-window 36-layer GDN replay (`~3.2 ms`), so `T=2` remains the balanced default while `AILA_Q4E_MTP_WIDTH=3/4` with margin gating excels on code/structured workloads.

### 3.2 Key Prefill Optimizations
1. **Dense NF4 Projections via Vectorized Dequant + Aurex GEMM (`AILA_BNB4_ONEDNN_MIN_M = 128`, legacy env name)**: Routes all `seq_len >= 128` dense NF4 projections (including the 97 `N = 2560` calls: 36 `linear_o_proj`, 12 QSA `o_proj`, 48 `shared_down_proj`, 1 PLE `value_proj`) to word-vectorized `dequantize_weight` + Aurex GEMM (originally migrated from custom JM to oneDNN in Round 6, and subsequently unified onto Aurex ESIMD XMX GEMM).
2. **4-Head Block-Batched QSA Prefill Attention (`AILA_QSA_HEADS_PER_WG = 25`)**: 64-thread work-groups (four 16-lane sub-groups) process 4 Q heads per work-group with `Q` cached in registers, contiguous `vec<bf16, 4>` K/V/gate loads, and double-buffered parity SLM partials that require only **1 work-group barrier per 4-token compressed block (0.25 barriers/token)** — 2.22× faster on sparse tiles. Paired with 8-block sub-group indexer scoring (`AILA_QSA_FAST_BLOCK_SCORES = 1`) and dense-tile score skipping (`AILA_QSA_SKIP_DENSE_SCORES = 1`).
3. **Fused GDN Chunk Scan (`AILA_Q4E_GDN_CHUNK_MODE = 1`, `ops::chunk_scan`)**: Single 48-work-group launch per GDN layer walking all `T = 16` chunks in order with `q/k` staged in SLM, `kPrefetch = 8` state columns, and `kUpdateBlock = 4`.
4. **Expert-XMX Batched GEMM (`MoeExpertXmx`) & Single Pinned Plan Upload (`AILA_Q4E_PREFILL_EXPERT_XMX = 1`, `MIN_M = 192`)**:
   - `RunAdaptivePrefill` buckets `(token, rank)` by expert in one `O(count * top_k)` pass per layer (`AILA_Q4E_XMX_BUCKET_ROUTE = 1`).
   - `RunGroupedExpertsXmx` dispatches batched Aurex grouped GEMM/SwiGLU (`src/ops/MoeExpertXmx.cpp`), packing `bases + tokens + ranks + slots` into disjoint per-chunk slices of pinned host USM (`xmx_plan_pinned_[0]`) and uploading each chunk's plan in a single `memcpy` (`AILA_Q4E_XMX_SINGLE_PLAN_COPY = 1`).
   - `submit_dequant` uses 128-bit `vec<uint32_t, 4>` loads (32 NF4 codes per work-item, 1 nested scale lookup per 32 weights), and `submit_gather` / `submit_scatter` use division-free 3D grids.
5. **Fused HC Sigmoid & Fused Shared Expert Accumulation**: `AILA_Q4E_HC_FUSED_SIGMOID = 1` folds sigmoid into `ops::hc_mix_reduce` (eliminating 96 launches and ~30.5 GB DRAM traffic per prefill); `AILA_Q4E_MOE_SHARED_FUSED = 1` folds the shared expert addition into vectorized `ops::moe_ordered_accumulate_down_rows`.
6. **Long Interior Checkpointing (`AILA_Q4E_LONG_INLINE_CHECKPOINT = 1`)**: Captures the reusable prefix checkpoint inline at `checkpoint_after` inside a single 7,764-token forward and skips the redundant end-of-slice snapshot (`AILA_Q4E_SKIP_REDUNDANT_END_SNAPSHOT = 1`), eliminating the `7760 + 4` tail split (-1.37 s).
7. **3.14 GB Multi-Phase Scratch VRAM Reclamation & 3× GQA-Grouped GDN `prepare_inputs`**: `buf_.phase_scratch` (1,022 MB at 8K) aliases four mutually exclusive lifetimes on the in-order queue: Layer-1 PLE intermediates (835 MB), Hyper-Connection intermediates (`hc_N`, `hc_mix_down`, `hc_mix_up` = 323 MB), GDN `linear_all + raw + prepared` (1,022 MB), and MoE `moe_down_acc + router_scores + moe_h + shared_*` (952 MB), freeing >1.6 GB of VRAM to expand resident GPU experts from 2,800 to 3,360 slots while keeping ~1.3–1.4 GB free VRAM headroom. GDN `prepare_inputs` groups 3 V heads per Q/K head (3× fewer work-groups and barrier reductions).
8. **Adaptive Expert-XMX Band Sizing (`GATE_ROWS = 1024`, `MIN_M = 64` for `< 4K` and `192` for `>= 4K`), Process-Wide oneDNN Primitive Sharing & Prefill Warmup**: Lowering the expert-XMX gate to 1,024 rows with a 64-row minimum band below 4,096 tokens eliminates 3× padding waste at 2K tokens (`10,191 ms -> 8,904.9 ms`, **+16.1%**), while process-wide `dnnl::matmul` primitive caches in `Bnb4BitLinear` and `Linear` plus `WarmupPrefillKernels` remove ~570 redundant primitive creations per prefill (`7,764 tokens -> 14,878.8 ms / 521.8 tok/s`).
9. **Disjoint Physical-Core Pinned CPU/GPU Decode Pipeline & Fused `bf16_moe_front_fused` Host Stage-In**: Reserves Core 0 for the GPU host submission thread, Core 1 for the PLE worker, Core 2 for `CpuWorker`, and Cores 3..17 for 15 `CpuTilePool` workers with a 20 ms lock-free `sleepers_`-gated spin window. Fuses the 5 KB `x_host_` stage-in into the idle work-group of `bf16_moe_front_fused` and carries route weights by value into the `vec4`-vectorized `moe_ordered_accumulate_cpu_host_rows` merge kernel, eliminating all per-layer Level Zero waits on `CpuWorker` and all 48 per-layer 40 B weight DMA copies.
10. **4-Row AVX2 A64 Dot Products with Software Prefetch, Inline Per-Expert `h` Quantization, Batched Zero-Memcpy Adaptive Swaps & Long-Context Decode Attention Tuning (Round 8)**:
    - `nf4_q8_dot_activation64_rows4` shares quantized activation loads across 4 rows simultaneously with L1 software prefetching, while `CpuTilePool` claims 1 tile at a time (`AILA_Q4E_CPU_POOL_CLAIM=1`) and quantizes each expert's intermediate `h` inline as soon as its 40th gate tile finishes.
    - `GatedDeltaNetOps` caches the 128-element recurrent column `s_col[128]` in registers across the two decode passes (saving 108 MB/tok of global DRAM reads), `HyperConnectionOps` hoists `a_row` into registers in `hc_decode_up_mix`, unrolls `hc_decode_down_inject_wgrow`, and routes single-token `mlp_hc` through `try_hc_decode_inject_add_and_grouped_rms_norm` with in-register `v_reg`.
    - `AttentionOps` unrolls the baseline `V` accumulation 8-way and lowers the `head_dim=256` exact tiled decode threshold from 1,024 to 256 tokens (now built into `AttentionOps.cpp` directly), while `ExecuteSwapsAsync` batches swaps through `staging_dev_[0]` with zero CPU `std::memcpy` (Round 8 initially used `swap_freq=16, min_pos=64`; current production defaults in `Qwen4ExpForward.cpp` are `AILA_Q4E_ADAPTIVE_SWAP_FREQ=8`, `AILA_Q4E_MAX_SWAPS=4`, `AILA_Q4E_ADAPTIVE_SWAP_MIN_POS=48`, with `0.85` decay after each swap interval).
11. **VTune-Guided Cross-Layer Deferred CPU Join, Level Zero Batch-64 Coalescing, 2.94 GB QSA Phase-Scratch Aliasing & Subgroup-Reduced Fused HC RMSNorm (Round 9)**:
    - **Cross-Layer Deferred CPU Join (`AILA_Q4E_DECODE_DEFER_CPU_JOIN=1`) + Level Zero Batch Size 64 (`UR_L0_BATCH_SIZE=64`)**: `RunResidentDecode(L)` pre-populates `PrepareDeferredHostReadRows` and submits `ops::moe_ordered_accumulate_cpu_host_rows(L)` immediately without blocking the host thread on `JoinResidentCold`, deferring the CPU completion wait to layer `L+1` right after `router_softmax_topk_device(L+1)` is submitted. Paired with `UR_L0_BATCH_SIZE=64`, the Level Zero command list remains open across the 10–12 intervening kernels so `JoinResidentCold(L)` completes before the batch flushes to the GPU, collapsing `cpu_join_ms` from `8–15 ms` to `0.3–2.7 ms` while preserving 100% deterministic token parity.
    - **Unconditional AVX2 `_mm256_permute4x64_epi64` Byte Shuffle & Coarse `steady_clock` Polling**: VTune hotspot profiling exposed two cross-lane `_mm256_permute2x128_si256` merges per weight vector on the default `Nested256` scale mode and `3.7%` total CPU time in `Query_perf_counter` inside spin loops. Enabling `_mm256_permute4x64_epi64` across all scale modes with precomputed `_mm256_abs_epi8(activation)`, widening spin-loop clock polling from `& 63u` to `& 1023u`, and boosting pinned decode threads to `THREAD_PRIORITY_HIGHEST` eliminate both bottlenecks.
    - **2-Barrier Subgroup-Reduced Fused HC Inject + RMSNorm (`try_hc_decode_inject_add_and_grouped_rms_norm`)**: Replaces the 8-barrier full-workgroup SLM tree reduction and scalar strided loop with `vec8` loads cached in registers (`vh_reg[2]`) plus a 2-barrier `sycl::reduce_over_group` subgroup reduction that is bitwise identical to `hc_inject_add + grouped_rms_norm`.
    - **QSA Attention Intermediate Aliasing into `buf_.phase_scratch`**: Aliases `buf_.q`, `buf_.z`, `buf_.k`, `buf_.v`, `buf_.indexer_qk`, and `buf_.indexer_q` into `buf_.phase_scratch` above `qsa_base_bytes`, increasing 8K prefill scratch savings from `2.31 GB` to **`2.94 GB`** without growing `phase_scratch` (`1,022 MB`) and lifting 8K prefill from `14,878.8 ms (521.8 tok/s)` to **`12,282.8 ms (632.1 tok/s)`**.
12. **Completion-Ordered Single-Pass CPU Cold-Expert Pipeline, Q8 LM Head + Full 3,456-Slot Hotset Residency, Decode-Stride Snapshot Suppression & Division-Free GEMV/HC Unrolling (Round 10)**:
    - **Completion-Ordered Single-Pass `CpuTilePool` Dispatch (`AILA_Q4E_CPU_COMPLETION_SINGLE_PASS=1`)**: Replaces the two-pass (`gate_up` barrier + `down` barrier) `ParallelFor` in `nf4_q8_batch_forward` with a single `ParallelFor` over `count * (gate_tile_cols + down_tile_cols)`. The thread finishing an expert's 40th gate tile quantizes `h` inline and publishes the expert ID into a completion-ordered queue (`gate_countdown[slot].ready_unit`), so `down` tiles immediately drain finished experts in completion order without a mid-layer thread-pool barrier or straggler stall.
    - **Q8 Quantized LM Head (`AILA_Q4E_LM_HEAD_Q8=1`) & Full 3,456-Slot GPU Hotset (`AILA_Q4E_MAX_GPU_SLOTS=3456`)**: Quantizes the `[248320, 2560]` LM head to block-64 INT8 by default, reclaiming **568.4 MiB of static VRAM**, expanding GPU resident experts from 3,360 to the full **3,456 slots (72 experts/layer × 48 layers)**, and halving `lm_head` decode bandwidth while deferring Layer-47 `complete_deferred_cpu_join()` behind host-side `mixer_ + lm_head_` recording (`head_host_ms = 0.00 ms` on non-swap tokens).
    - **Unforced Decode-Stride Snapshot Suppression (`AILA_Q4E_DECODE_STRIDE_SNAPSHOT=0`)**: Prevents unforced single-token decode steps from firing `CaptureSnapshot` every 64 tokens (`cached_len % 64 == 0`), eliminating a `35.6 ms` 112.2 MB D2H GDN state copy stall every 64 tokens and preserving the 2-slot reusable prompt prefix checkpoints across long generations.
    - **Division-Free NF4 GEMV Scales, Redundant Input-Prefetch Elimination & 4-Stream HC Up-Mix Unrolling**: Replaces signed integer division `byte_offset / packed_bytes_per_block` with `byte_offset >> 5` on `blocksize == 64`, disables redundant per-subgroup LSC input prefetches (`AILA_BNB4_GEMV_INPUT_PREFETCH_OFF=1`), unrolls the 4-stream `hc_decode_up_mix` loop on `lowrank == 320`, and gates chunked GDN prefill on `count > 64 || !cold_epoch_enabled_` so the 16-token load-time warmup compiles `ops::try_linear_delta_prefill_chunked` while short post-warmup prompts preserve exact interior-checkpoint bitwise parity.
13. **262K-Context QSA Sparse Attention Scaling, Unified Q8/MTP Speculative Runtime & Server Preset Propagation (Round 11)**:
    - **262K-Context QSA Radix Selector & 8-Block Sub-Group Decode Scoring**: Raises the `qsa_selector_mode` radix-selector threshold from `32,768` blocks (`131,072` tokens) to **`65,536` blocks (`262,144` tokens at `compress_ratio = 4`)**, replaces the single-lane serial scan in the legacy cutoff selector with a 256-lane `sycl::exclusive_scan_over_group` stable compaction, adds the 8-blocks-per-workgroup sub-group shuffle fastpath (`AILA_QSA_FAST_BLOCK_SCORES=1`) to single-token `qsa_compute_block_scores_compressed` past 514 blocks, and retains cross-layer deferred CPU join past `2,051` tokens during block-native single-token decode (`!s_qsa_block_native || count > 1`).
    - **Unified `ForwardLmHead` Entry Point, 2-Row Q8 Head Weight-Reuse Kernel & MTP Runtime Unblocking**: Unifies target and draft LM-head dispatch through `Qwen4ExpBnb4Backend::ForwardLmHead`, adds a single-launch 2-row weight-reuse fastpath to `ops::bf16_q8_head_forward` alongside default-on 2-row NF4 verification weight reuse (`AILA_Q4E_VERIFY_LINEAR_REUSE=3`), and removes the legacy `!lmHeadQ8Enabled_` and `gdn_chunk_mode_ == 0` blocks from `Qwen4ExpMtpRuntime` while bounding MTP session allocations by `EffectiveCapacity(maxSequenceLength)`.
    - **Sparse QSA & Fused Operators in `Qwen4ExpMtpDraft`**: Upgrades the 1-layer MTP draft head to use `target_.RunHyperConnectionCombined`, `ops::bf16_moe_front_fused`, `target_.ForwardLmHead`, and sparse QSA block selection past 2,048 tokens using `mtp.layers.0.self_attn.indexer.*`.
    - **Adaptive Cache Warmup Isolation & Usage Decay**: Guards `adaptive_cache_.ObserveRouting` on `cold_epoch_enabled_` so synthetic load-time warmup tokens cannot pollute hotset frequencies, and ages `usage_` by `0.85` after each swap interval (`AILA_Q4E_ADAPTIVE_SWAP_DECAY=1`; current default `AILA_Q4E_ADAPTIVE_SWAP_FREQ=8`, `AILA_Q4E_ADAPTIVE_SWAP_MIN_POS=48`).
14. **Pre-Warmed Canonical Expert-XMX Band Bucketing, Per-Token PLE Page Prefetch, Zero-Readback Host Token IDs & Multi-Row Verification Fusion (Round 12)**:
    - **Canonical Expert-XMX Band Splitting & `(B, M)` Primitive Pre-Warming (`AILA_Q4E_PREFILL_EXPERT_XMX_MAX_M=256`, `moe_expert_xmx_warmup_primitives`)**: Splits hot prefill experts (`count >= 1024`) into `<= 256`-row bands rounded to `{64, 128, 192, 256}`, buckets tail chunk expert counts to `{1, 2, 4, 8, 12, 16}` in `ensure_xmx_prim`, and pre-warms all 24 `(B, M)` `dnnl::matmul` primitives during `WarmupPrefillKernels`, eliminating mid-prefill oneDNN JIT compilation across 2K/5K/8K prefills (`2K: 7,966.9 -> 7,421.5 ms`, `5K: 9,751.9 -> 9,526.6 ms`, `8K: 12,317.0 -> 12,008.2 ms / 646.6 tok/s`).
    - **Dynamic Budget-Derived QSA Query Tile (`AILA_QSA_QUERY_TILE` unset -> `16..1024`)**: Sizes `qsa_tile_active_blocks` and `qsa_tile_valid_counts` for up to 1,024 query rows and derives `effective_query_tile` per prefill window from `AILA_QSA_LOGITS_BUDGET_BYTES / blocks` (`16..1024`), reducing QSA prefill launches up to 16× before sparse context grows huge.
    - **Per-Token PLE `PrefetchVirtualMemory` (`AILA_Q4E_PLE_PREFETCH_MIN=1`) & Zero-Readback `host_token_ids`**: Lowers the PLE Win32 `PrefetchVirtualMemory` floor from 64 tokens to 1 token (eliminating 16–32 demand page faults per decode step on the PLE worker, `ple_host: 6.55 -> 0.26 ms`, `ForwardWall: 64.17 -> 60.14 ms`) and passes `options.host_token_ids` + `next_prefill_tokens` directly from `EngineGeneration` so neither prompt slices nor decode steps block on a D2H token-ID readback.
    - **Fused Multi-Row Verification Prepare (`AILA_Q4E_VERIFY_DECODE_PREPARE=1`), Pinned Host Readback in `JoinArenaColdRowsRow` & 64-Slot `Qwen4ExpMtpDraft` Host Embedding Ring**: Replaces the 6-launch `split_qgkv + head_rms_norm` sequence on 2..4-row verification windows with two fused `ops::decode_prepare_qgkv_packed_partial` launches, enables zero-upload pinned host readback (`moe_ordered_accumulate_cpu_host_rows`) on batched verification rows, and replaces the single-slot blocking host embedding upload in `Qwen4ExpMtpDraft::Step` with a 64-slot non-blocking ring (`hostEmbedEvents_[64]`).

15. **Aurex Zero-Spill ESIMD Decode Kernels & Single-Queue Native Level Zero Per-Layer Decode Replay (Round 13)**:
    - **Legacy SYCL `TokenGraph` Retirement**: Removed all 6 retired SYCL `ext_oneapi_graph` dead files (`Qwen4ExpTokenGraph*.hpp`, `Qwen4ExpWholeTokenGraph.cpp`, ~3,550 lines) while retaining device-side control/state primitives (`ops::GraphControl`, `gdn_conv_heads_dev_`, `qsa_*_graph`, `ple_.consume_graph`).
    - **Zero-Spill Aurex ESIMD HC / GDN / MoE Decode Suite (`Aurex/src/kernels/hc_moe_decode_ops.cpp`)**: Implemented 8 zero-spill (`spillMemSize == 0 B`, `privateMemSize == 0 B`) ESIMD kernels + native L0 `append_*_l0` recorders in `Aurex`: `hc_inject_grouped_rmsnorm`, `hc_down_inject` (`r1/r2/r4`), `hc_up_mix_k320` (`r1/r2/r4`), `moe_n256_gu` (`r8_k2` & `r16_k1`), `moe_n256_down_f32`, `moe_front_fused` (`r1..r4`), `router_softmax_topk512`, `moe_ordered_accumulate`, and a **128-GRF L2-Resident 2-Pass `32t×4f` GDN decode kernel** (4-way batched streaming load keeping the 3.0 MB `S[48,128,128]` state resident in A770's 16 MB L2 cache, cutting `linear_dev_ms` by `-0.415 ms`, `experts_dev_ms` by `-2.835 ms`, `router_dev_ms` by `-0.472 ms`, and `hc_dev_ms` by `-0.233 ms`). Also routes MTP `combined_hot` multi-row MoE and standard NF4 prefill GEMM through Aurex ESIMD (`7,764`-token prefill `12,008.2 -> 11,447.5 ms / 678.2 tok/s`).
    - **Single-Queue Native Level Zero Per-Layer Replay (`Qwen4ExpL0Decode`, `AILA_Q4E_L0_DECODE=1`)**: Runs exclusively on `actx.ze_compute_queue()` (eliminating Windows WDDM dual-queue context-switch and `zeEventHostSignal` KMD overhead) for dense-KV single-token decode (`cached_len <= 2051`, BF16 resident KV, gated on `consecutive_b1_decode_steps_ >= 1` so MTP runs incur zero plan-build overhead). Pre-records static `embed_cl`, `layer_cl[0..47]`, `acc_cl[0..47]`, and `head_cl`, lazily caches `hot_cl[L][hit_count]` on demand, and batches `{acc_cl[L], layer_cl[L+1]}` (or `{hot_cl, acc_cl, layer_cl[L+1]}` on full-hit layers) into single `zeCommandQueueExecuteCommandLists` submissions with `ev_route(L)` waking host CPU cold experts right after `router_softmax_topk512`. Lifts non-MTP steady-state decode to **`28.4 tok/s`** (`27.5 tok/s` overall, `p50 = 35.39 ms`) and MTP `T=2` to **`30.4 tok/s`** (`p50 = 28.26 ms`); sparse QSA steps (`cached_len > 2051`) automatically stay on the pure Aurex ESIMD SYCL path (`24.2 tok/s`) to avoid 12× L0<->SYCL ping-pong syncs.

16. **`Qwen4-35B-A3B` Global Multi-Domain Hotset, Static `indexer_k` Copy & Unified Multi-Row Native L0 MTP Verify (Round 14)**:
    - **Global Ranked 35B Hotset (`kQwen4Exp35BDefaultHotKeys[7200]` in `Qwen4ExpHotExperts.hpp`)**: Ranked across 16 multi-domain calibration prompts (610K decode + 458K prefill observations; `40` layers × `256` experts, `1.62 MB/expert`) so high-entropy layers receive more VRAM slots automatically (`139..207`/layer at `6,462` GPU slots). Lifts unseen-prompt decode cache hit rate on `Qwen4-35B-A3B` from **`67.8%–72.0%` to `92.5%–96.4%`** (cutting CPU cold-expert join wait `6.2×` from `2.12 ms` to `0.34 ms`).
    - **Zero-Spill `append_copy_row_by_ctrl_bf16_l0` (`Aurex`) & Unified `rows=1..4` `Qwen4ExpL0Decode`**: Moves Full-Attention `indexer_k` row copies into static `layer_cl[L]` via `GraphControl` indirect indexing (eliminating 10–12× per-step `dyn_hot_cl` reset/record/close cycles) and generalizes `Qwen4ExpL0Decode` (`l0_decode_plans_[0..3]`) to replay 2..4-row MTP verification windows (`verify_ms` drops `30.3 -> 23.0 ms`, `-24%`) on the native single-queue L0 path.
    - **`Qwen4-35B-A3B-BNB-NF4` Scoreboard (`max-seq 12288`, 256 generated tokens)**:
      - **Non-MTP (`L0Decode`)**: `essay` `6,069 -> 5,614 ms` (**`45.6 tok/s`** overall / **`54.1 tok/s`** steady, `+7.5%`), `mtp-code` `6,292 -> 5,841 ms` (`43.8 tok/s`, `+7.2%`), `mtp-zh` `6,247 -> 5,913 ms` (`43.3 tok/s`, `+5.3%`).
      - **MTP `T=2` (`L0Verify2`)**: `essay` `6,180 -> 5,132 ms` (**`49.9 tok/s`** overall / **`56.6 tok/s`** steady, **`+17.0%`**), `mtp-code` `5,540 -> 4,491 ms` (**`57.0 tok/s`** overall, **`+18.9%`**), `mtp-zh` `6,673 -> 5,396 ms` (**`47.4 tok/s`** overall, **`+19.1%`**).
      - **Prefill (`chunk 8192`)**: `2K` `1,095 tok/s`, `5K` `1,679 tok/s`, `8K` (`7,779` tok) `4,133 ms` (**`1,882 tok/s`**).

17. **`Qwen4-35B-A3B` Deep ESIMD Kernel Suite, 2-Pass WY 2-Step GDN & Zero-Copy MTP Reject / Adaptive Draft (Round 15)**:
    - **Aurex Zero-Spill ESIMD Decode Kernel Wave (`Aurex/src/kernels/quant_int4_nf4.cpp`, `hc_moe_decode_ops.cpp`)** — all kernels verified `spill=0 B, priv=0 B` on Arc A770:
      - `shared_gu` (`ff_dim <= 1024`): upgraded `<64,1>` (8 WGs) to `<8,4>` (64 WGs × 32), cutting cold-L2 time `15.22 -> 8.65 µs` (`r=1`, `-43%`) and `20.18 -> 10.77 µs` (`r=2`, `-46%`).
      - `moe_front_fused`: upgraded to `<2,8>` (`E <= 256`, 129 WGs) / `<4,4>` (`E > 256`), cutting `10.04 -> 5.72 µs` (`r=1`, `-43%`) and `10.08 -> 5.81 µs` (`r=2`, `-42%`).
      - `moe_n256_gu` (`RowsPerWG=32, KSplit=1`): replaced 16-entry `slm_gather<float,32>` with 256-entry `half2` SLM LUT (Gate) + branchless ALU `decode_std_nf4_h32` (Up) 50/50 overlap (`E=8` `44.72 -> 35.91 µs`, `E=16` `79.65 -> 62.36 µs`, `-21%`).
      - `moe_n256_down_f32`: upgraded to 4 rows/thread (`kWg=32`, 4× activation register reuse, 100% 256-entry `half2` SLM LUT avoiding multi-row IGC predicate-flag aliasing, coalesced 16B `block_store<float,4>`), cutting `E=8` `32.86 -> 19.77 µs` (`-40%`) and `E=16` `66.45 -> 37.07 µs` (`-44%`).
      - `quant_int4_nf4` `r=2`: widened `(K & 511) == 0` shapes to 256B blocks and `<16,2,256,2>` for `N <= 4096, K >= 4096` (`linear_o`/`full_o` `22.68 -> 21.71 µs`).
      - **2-Pass WY-Representation Fused 2-Step GDN (`EsimdGdnDecode2StepBf16Kernel` + `EsimdGdnCommitConvHistory2StepKernel`)** & out-of-place `state_in` support on both 1-step and 2-step GDN: reads `S` from VRAM once, folds step-0 rank-1 update into step-1 delta projection via scalar `(q0·k0, k1·k0)` in registers, and writes `S2` back once (`2×24.7 = 49.4 µs -> 30.2 µs`, `-39%`), deployed directly in `Qwen4ExpL0Decode` (`rows == 2`).
    - **MTP Runtime & Draft Pipeline (`Qwen4ExpMtpRuntime.cpp`, `Qwen4ExpMtpDraft.cpp`)**:
      - **Zero-Copy ESIMD Rollback Replay**: Skips the redundant synchronous `PublishGdnHostHeadsToDevice` queue drain in `Restore()` on rejected windows (`emitted < width`) and replays 1-step / 2-step GDN directly from `checkpoint` (`state_in = ckpt_state`) into `linear_state` via `aurex::gdn_decode_*_esimd_bf16`, cutting total reject penalty from `~2.7 ms` to `~1.2 ms`.
      - **ESIMD Draft GPU Experts & Zero-VRAM Async Adaptive 64-Slot Hotset**: Routes `Qwen4ExpMtpDraft` GPU hits through Aurex ESIMD (`moe_nf4_nested256_*`) via pinned host descriptors and promotes hot draft experts asynchronously on `copy_q_` after `ForwardLmHead` (zero extra VRAM, lifting 35B draft 64-slot hit rate from `25%` to `75.3%`, cutting `cpu_cold` to `0.10 ms`).
    - **`Qwen4-35B-A3B-BNB-NF4` Round 15 Scoreboard (`max-seq 12288`, 256 generated tokens)**:
      - **Non-MTP (`L0Decode`)**: `essay` `5,614 -> 5,389 ms` (**`47.5 tok/s`** overall / **`55.5 tok/s`** steady, `+4.2%`), `mtp-code` `5,841 -> 5,616 ms` (**`45.6 tok/s`**, `+4.0%`), `mtp-zh` `5,913 -> 5,704 ms` (**`44.9 tok/s`**, `+3.7%`).
      - **MTP `T=2` (`L0Verify2`)**: `essay` `5,132 -> 4,658 ms` (**`55.0 tok/s`** overall / **`62.4 tok/s`** steady, **`+10.2%`**), `mtp-code` `4,491 -> 4,357 ms` (**`58.8 tok/s`** overall, `+3.1%`), `mtp-zh` `5,396 -> 5,050 ms` (**`50.7 tok/s`** overall, **`+6.9%`**).
      - **Prefill (`chunk 8192`)**: `2K` `1,126.5 tok/s` (`+2.9%`), `5K` `1,698.5 tok/s` (`+1.2%`), `8K` (`7,779` tok) `4,130.2 ms` (**`1,883.5 tok/s`**, marginal `2,475 tok/s`).

18. **Full-Context 262K Native L0, Device-Routed MoE, ESIMD Sampling/QSA-SDPA & Lossless Speculative MTP (Round 16)**:
    - **Aurex Zero-Spill Core Decode & 262K L0 Emitters (`Aurex`)**:
      - Fixed `1,984 B` register spill in `SdpaDecodeOrder1Kernel<256, 8>` -> `spill=0 B, priv=0 B`.
      - Upgraded `hc_down_inject` (`kRowsPerWg=2, kKSplit=8`), `hc_up_mix` (`256B` loads + `L2::uncached` weights), `gdn_decode` / `gdn_decode_2step` (`1-Pass GRF kWg=64`, `25.98/31.05 -> 18.76/21.85 µs` in microbench), and `moe_n256_gu` / `moe_front_fused` (`256B` loads + `L2::uncached` weights).
      - Added zero-atomic 2-pass GRF-resident 4-bit `cbit(pack_mask)` radix sampling (`aurex::sample_topk_topp_bf16` / `sample_topk_topp_rows_bf16`, `rows=1..4`, `top_k<=64`, optional `out_topk_ids`/`probs`, wired into `SamplingOps.cpp`, replacing the 2-pass insertion-sort SYCL kernel), zero-spill GQA-fused D=256 Sparse QSA & BF16/INT8 SDPA (`sdpa_decode_qsa_d256_bf16` + `append_sdpa_decode_qsa_d256_ctrl_l0`, wired into `AttentionOps.cpp`), device-routed MoE kernels (`append_moe_nf4_nested256_*_routed_*_l0`), and 4 native L0 262K emitters (`append_decode_prepare_qgkv_partial_ext_ctrl_l0`, `append_qsa_prepare_q_compress_k_ctrl_l0`, `append_qsa_score_and_select_blocks_ctrl_l0`, `append_qsa_kv_stream_resolve_ctrl_l0`).
    - **Full 262K `Qwen4ExpL0Decode` + Device-Routed MoE + BF16 Scales (`Aila`)**:
      - Inlined `moe_nf4_nested256_*_routed_*_l0` into static `layer_cl[L]` reading GPU `slot_table_dev_` + `d_resident_slots` (updated via `sync_slots_cl` only on adaptive swap generation change), eliminating lazy per-layer `hot_cl` submissions.
      - Removed the `kv_stream_enabled` / `int8` / `indexer_k_tail_only` / `dense_phase` restrictions in `Qwen4ExpL0Decode` so `262K` sparse QSA + INT8 streamed KV decode and MTP `rows=2..4` verification stay 100% on single-queue native L0 (`l0_replay=2`), and compacted static linear F32 absmax + Q8 `lm_head` scales to BF16 (`AILA_Q4E_BF16_ABSMAX=1`).
    - **Lossless Speculative MTP for `--sample`, `thinkingBudget` & Multi-Turn Prefix Reuse (`EngineGeneration`, `Request`, `Model`, `Qwen4ExpMtpRuntime`)**:
      - Implemented exact Leviathan et al. (2023) rejection sampling with normalized residual `max(0, p_target - p_draft)` for `--sample` windows (`top_k <= 64`, `top_p`, temperature), enabled MTP windows during `thinkingBudget`, and preserved `mtpState` across multi-turn prefix reuse (`RestoreSnapshot`/`SaveSnapshot`).
    - **Measured `Qwen4-35B-A3B-BNB-NF4` Round 16 Real-World & Short-Context Results (`--thinking-budget 0`, `128g`)**:
      - **262K `--mtp --kv-type auto --greedy` (`ram-long.json`, `2146p + 128g`, sparse QSA + INT8 streamed KV)**: decode `39.33 tok/s` (`avg_win = 39.56 ms`, `verify = 34.03 ms`, `wall = 5,133.35 ms`) -> **`67.15 tok/s`** (`avg_win = 23.35 ms`, `verify = 19.07 ms`, **`+70.7%`**, `wall = 3,655.27 ms`).
      - **262K `--mtp --kv-type auto --sample` (`ram-long.json`, `2145p + 128g`, `t=0.6, p=0.95, k=20, seed=42`)**: baseline fell back to B1 non-L0 **`35.89 tok/s`** (`avg_step = 27.86 ms`, `wall = 5,722.18 ms`) -> lossless speculative MTP + native L0 **`72.54 tok/s`** (`76.4%` accept rate, `avg_win = 24.32 ms`, **`2.02×`**, `wall = 3,570.54 ms`); VTune `gpu-hotspots` sampling kernel GPU time dropped from `116.0 ms` (256 launches) to `19.5 ms` (`EsimdSampleTopKLocal+Merge`), Full-Attention SDPA time dropped from `136.9 ms` (`attention_decode_exact*`) to `61.2 ms` (`EsimdSdpaQsa256` incl. fused Sigmoid gate), and total measured GPU kernel time dropped from `6,313.9 ms` to `5,743.5 ms` while host+GPU bubble shrank sharply.
      - **Short Context `12K` (`--thinking-budget 0`, `128g`)**: Non-MTP `essay` `69.22 tok/s` (`14.45 ms/step`, `126/126 l0_replay=1`, `wall = 2,473.44 ms`); MTP `mtp-code` greedy **`84.17 tok/s`** (`90.9%` accept, `avg_win = 22.68 ms`, `wall = 2,238.52 ms`) and `--sample` **`83.94 tok/s`** (`90.9%` accept, `avg_win = 22.74 ms`, `wall = 2,221.88 ms`).

19. **`Qwen4-35B-A3B` Decode & 8K Prefill Full-Pipeline Refactor (Round 17, Aurex `a95e4f9`)**:
    - **Wave 1a/1b — Native L0 PLE (`Qwen4ExpPle`) & Single-Submit Native L0 MTP Draft (`Qwen4ExpMtpDraft`)**:
      - Moved Layer-1 PLE (`ple_gate_value_bf16`, `ple_dilated_conv_silu_add_bf16`, `hc_inject_add`) onto a closed native L0 `ple_cl` (`ple_host_ms: 0.85 -> 0.00 ms`).
      - Sized `Qwen4ExpMtpDraft` GPU slots dynamically (`AILA_Q4E_MTP_DRAFT_SLOTS` defaults to `256` on 35B = 100% GPU-resident draft experts, exact `mtp_draft_base` + `ws_xmx_scratch_bytes` VRAM accounting recovering `~430 MB` = `+275..409` target GPU expert slots while preserving `1400 MB` reserve headroom).
      - Added `Qwen4ExpMtpDraft::TryStepL0` (`AILA_Q4E_MTP_L0_DRAFT=1`) fusing `append_argmax_bf16_l0` directly inside `draft_full_cl` (when greedy, unbanned, `width == 2`), while keeping `kvOnly` async on `ctx_.queue()` to overlap `verifyGreedyEv` (`100%` bit-exact `461/461` parity vs SYCL draft; `draft_ms: 3.01 -> 2.05 ms` Q8 / **`1.61 ms`** NF4).
    - **Wave 2 — Hyper-Connection W8A16 (`AILA_Q4E_HC_W8A16=1`), Opt-In NF4 LM Head (`AILA_Q4E_LM_HEAD_NF4=0`) & Decode Kernel Polish**:
      - Quantized HC `down`/`up` weights to block-64 INT8 (`hc_decode_down_inject_w8a16_bf16`, `hc_decode_up_mix_w8a16_bf16`, plus `gemm_w8a16_bf16` large-M XMX fastpath at `41.4 TFLOPs`), cutting static VRAM by `314 MB` (`2,267.9 -> 1,954.0 MB`, or `1,711.5 MB` with `AILA_Q4E_LM_HEAD_NF4=1`) and 8K prefill `hc_dev_ms` by **`2.88×`** (`882.5 -> 306.8 ms`).
      - Added zero-SLM/zero-barrier `EsimdRouterSoftmaxTopK256Kernel`, overlapped GDN `commit_conv_history` in parallel with `linear_o_proj` (eliminating 30 L0 barriers/tok), and added `load_nested256_scales32_aligned` for routed NF4 MoE (`34.5 -> 32.7 µs` E=8, `58.3 -> 55.4 µs` E=16).
    - **Wave 4a/4b/4c — Compact Zero-Padding XMX MoE, ESIMD XMX QSA & XMX-Assisted GDN Prefill**:
      - **Compact MoE Prefill (`AILA_Q4E_PREFILL_EXPERT_XMX_COMPACT=1`)**: Fixed `grouped_gemm_bf16_large_body` (`BM=128, BN=256`, `31.0 TFLOPs`) partial-M tiles and added `GroupedSwigluGemmLargeBf16Kernel` (`BM=128, BN_out=128`, `35.4 TFLOPs`), eliminating band splitting and zero-padding (`experts_dev_ms: 1,566.9 -> 1,308.2 ms`).
      - **ESIMD XMX QSA Prefill (`AILA_QSA_PREFILL_XMX=1`)**: Implemented `sdpa_prefill_qsa_d256_bf16` (`dpas<8,GTile,float>`, double-buffered SLM, BF16/INT8 KV + fused Sigmoid gate, `2.35×` faster per sparse tile, `full_dev_ms: 858.0 -> 573.4 ms`).
      - **GDN Prefill (`AILA_Q4E_GDN_XMX_SCAN=1`)**: Generalized `prepare_inputs` to arbitrary `group_size = v_heads / q_heads` (eliminating 2× redundant Q/K work on 35B) and wired `gdn_chunk_scan_xmx_f32` for `length >= 512 && !interior` (preserving FP32 exactness on short prompts and `--preset-model` interior checkpoints; `linear_dev_ms: 1,111.2 -> 719.3 ms`).
    - **Measured `Qwen4-35B-A3B-BNB-NF4` Round 17 Scoreboard (`max-seq 12288`, Arc A770 16 GB)**:
      - **8K Prefill (`p8k.json`, 7,627 tok)**: `4,106.4 ms` (`1,857.4 tok/s`) -> **`3,047.2 ms` (`2,503.0 tok/s`, `+34.8%`, `1.35×`)**; peak DXGI free VRAM **`1,033 -> 1,927 MB`**.
      - **Decode B1 (`code.json`)**: `14.80 ms` (`67.6 tok/s`) -> **`13.30 ms` (`75.2 tok/s`, `+11.2%`)** with Q8 LM head, or **`12.70 ms` (`78.7 tok/s`, `+16.5%`)** with `AILA_Q4E_LM_HEAD_NF4=1`.
      - **Decode MTP `T=2` (`code.json`)**: `22.17 ms` (`dr=3.01`, `86.7 tok/s`) -> **`20.52 ms` (`dr=2.05`, `88.2 tok/s`)** with Q8 LM head, or **`19.63 ms` (`dr=1.61`, `92.8 tok/s`, `102 tok/s` @ em=2)** with `AILA_Q4E_LM_HEAD_NF4=1`.
    - **CPU Thermal/Load Optimization & Optional PLE Host-RAM Offload**:
      - Measured CPU cold-expert overlap vs GPU PCIe 3.0 DMA staging (`AILA_Q4E_CPU_OVERLAP=0`) on `Qwen4-35B-A3B`: CPU AVX2 overlap remains ~1.6–2.1× faster than PCIe staging (`90.1` / `73.8 tok/s` vs `32.5` / `24.2 tok/s`), while lowering defaults to `AILA_Q4E_CPU_THREADS = clamp(cores/2, 1, 8)` (8 threads on 18C Xeon, adjustable via `--cpu-threads 1..18`) and `AILA_Q4E_CPU_POOL_SPIN_US = AILA_Q4E_CPU_HANDOFF_SPIN_US = 500` cuts decode-phase CPU utilization from **`88.2%` (15.9 cores) to `32–36%` (5.9–6.6 cores)** at 96–98% of peak speed (`88.1 tok/s` `mtp-code`, faster on B1).
      - Added optional `AILA_Q4E_PLE_HOST_RAM=1` (`--ple-host-ram` / `--no-ple-host-ram`) offloading the 128 PLE N-gram shards (~11.92 GiB on 35B) into anonymous host RAM after `Qwen4ExpHostArena` allocation (guarded by `>= 4 GiB` physical RAM headroom), skipping `PrefetchVirtualMemory` and unmapping all PLE SafeTensors shards post-load.

---

## 4. Decode & Retained Research Subsystems

The following decode and experimental subsystems are actively maintained and covered by unit/module tests:

- **QSA KV Streaming (`QsaKvStreamOps`, `AILA_Q4E_KV_STREAM=1`) & Dynamic DXGI Budget**: Keeps authoritative full-context QSA K/V (and INT8 scales) in lazily grown `16K`-token pinned host USM segments (`AILA_Q4E_KV_HOST_SEGMENT_TOKENS=16384`) and replaces the `768 MB` full-context host `indexer_k` with a `24 KB` (`{8, 128}`) per-layer device tail ring + shared prefill staging buffer, while holding `indexer_compressed_k` and a bounded KV VRAM slot pool with device-side CLOCK eviction (`ops::qsa_kv_stream_resolve`), and stages chunked prefill 1 layer at a time inside `buf_.phase_scratch` (`ops::qsa_kv_stream_stage_from_host`). At load and prefill boundaries, `DxgiMemory` (`AILA_Q4E_DXGI_BUDGET=1`) adapts `ExpertCache` ceiling to real available VRAM, auto-selects KV resident tiers (`8208/16384/32768/65536` when `AILA_Q4E_KV_RESIDENT_TOKENS` is unset), and trims `phase_scratch` + prefill scratch (`1,356.7 MB`) right after prefill (`AILA_Q4E_AUTO_DECODE_TRIM=1`, trigger `2048 MiB`). Combined with pageable shared `embed_tokens` (`-1.18 GiB` locked RAM), post-load unmapping of `96` unused SafeTensors shards, `512`-row `hiddenRows` (`-150 MB` MTP VRAM), QSA-bounded `decode_scores`/`decode_attn_partials` (`-73 MB` VRAM), batched MTP draft catch-up (`StepBatchKvOnly`), and multi-row sparse QSA decode attention (`attention_decode_qsa_rows`), `262K` INT8 Session VRAM stays `503.2 MB`, GPU slots rise `2,978 -> 3,070` (`7,499 MB`, `54.5%` decode hit rate), peak system RAM drops from `>98%` to `93.9%` peak / `93.3%` steady (`4.0-4.4 GiB` free on 64 GiB host), and 20K TTFT reaches `35.67s (~560 tok/s)` with decode `~24-25 tok/s`. Auto-enabled in `SessionMemory` when `AILA_Q4E_KV_STREAM` is unset at `>=64K` BF16 or `>=128K` INT8 (provided the resident slot pool is smaller than the logical block count); `tools/server/start-qwen38.ps1` only forwards CLI options.
- **Adaptive Resident Decode (`RunResidentDecode`)**: Single-token and small-window decode over `Qwen4ExpAdaptiveCache` + `Qwen4ExpHostArena`, backed by Aurex ESIMD decode operators, fused router + shared gate (`moe_front_fused`), pending MLP residual deferral into the next layer's HC RMSNorm, and dynamic hotset swaps.
- **Single-Queue Native Level Zero Per-Layer Decode Replay (`Qwen4ExpL0Decode`, `AILA_Q4E_L0_DECODE=1`)**: Pre-records closed Level Zero Regular Command Lists per layer (`sync_slots_cl`, `embed_cl`, `layer_cl`, `acc_cl`, `head_cl`) on `actx.ze_compute_queue()` with `GraphControl` indirect replay, device-routed resident MoE experts inside `layer_cl[L]`, and per-layer `ev_route` host-CPU cold-expert overlap across both dense (`<= 2051`) and sparse QSA (`> 2051`) context, BF16/INT8 KV, direct/streamed KV, and `rows=1..4`.
- **Multi-Token Prediction (`Qwen4ExpMtpDraft`, `Qwen4ExpMtpRuntime`)**: Speculative draft head (`mtp.layers.0`) with a self-contained 64-slot GPU expert LRU cache and multi-row verification alignment (`AILA_Q4E_MTP_DRAFT`).
- **DFlash 2 Block-Parallel Speculative Decoding (`DFlash2DraftModel`, `DFlash2Runtime`, `DFlash2L0Ops`)**: Opt-in external 5-layer parallel block drafter (`--dflash2-model`, `B=8` causal `sw=2048` for `Qwen4-35B-A3B`; `B=16` bidirectional for `Qwen3.5-4B`) with online `Q2/nf4` quantization (`151.4 MB` VRAM + `242.5 MB` host codebooks), monolithic L0 Draft+LM+TopK+Selector graph, single-pass 7/8-row ESIMD W8A16 LM Head, zero-barrier subgroup-16 Split-K FlashDecoding block attention, Copy Engine async GDN/PLE capture, confidence-gated adaptive 2/4-row verify chunking, 8192-aligned prefill with sliding-window tail capture, and strict mutual exclusion with built-in MTP (`MTP=0.0 MB`).
- **CPU Heterogeneous Cold Expert Execution (`Qwen4ExpExpertExecutor`, `Qwen4ExpCpuExpertOps`)**: Bounded TBB/AVX2 worker executing cold experts directly from `Qwen4ExpHostArena` in parallel with GPU hotset execution (`StartArenaCold*`, `RunGraphColdPacket`, `StartArenaVerifyRows`).
- **Kernel Variants (`src/ops/MoeExpertXmx.cpp`)**: Retained for decode/prefill A/B microbenchmarks (`perf/qwen4exp/`).

---

## 5. Default Production Configuration & Verification Commands

All production optimizations for `Qwen4Exp` on Intel Arc A770 are built directly into the C++ runtime defaults (no `--performance-preset` flag required):
- **SYCL / Level Zero Runtime (`EnvUtils::configure_sycl_runtime_defaults` + `Context`)**: Automatically configures `UR_L0_USE_COPY_ENGINE=1`, `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, `UR_L0_BATCH_SIZE=64`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`, and `SYCL_CACHE_PERSISTENT=0` before the first SYCL/UR initialization (covering `Aila.exe`, `AilaWorker.exe`, `AilaShared.dll`, and `AilaInference.dll`) while respecting explicit environment overrides.
- **Built-in `Qwen4Exp` Defaults**: `AILA_Q4E_L0_DECODE=1`, `AILA_Q4E_HC_W8A16=1`, `AILA_Q4E_MTP_L0_DRAFT=1`, `AILA_Q4E_PREFILL_XMX=1`, `AILA_Q4E_PREFILL_EXPERT_XMX_COMPACT=1`, `AILA_QSA_PREFILL_XMX=1`, `AILA_Q4E_GDN_XMX_SCAN=1`, `AILA_Q4E_DIRECT_PREFILL_IO=1`, `AILA_Q4E_PHASE_SCRATCH=1`, `AILA_Q35_PREFILL_CHUNK=8192`, `AILA_Q4E_INLINE_CHECKPOINT=1`, `AILA_Q4E_LONG_INLINE_CHECKPOINT=1`, `AILA_Q4E_PREFILL_EXPERT_XMX_MIN_M=192`, `AILA_Q4E_GDN_CHUNK_MODE=1`, `AILA_Q4E_VRAM_RESERVE_MB=1400`, `AILA_Q4E_LM_HEAD_Q8=1` (`AILA_Q4E_LM_HEAD_NF4=0` opt-in), `AILA_Q4E_MAX_GPU_SLOTS` cap = `3072` (MTP) / `3456` (non-MTP + Q8 head) / `3360` (non-MTP + BF16 head), `AILA_Q4E_MTP_MAX_CONTEXT=262144`, `AILA_Q4E_CPU_OVERLAP=1`, `AILA_Q4E_MOE_COPY_VIA_COPYQ=1`, `AILA_Q4E_CPU_RESULT_HOST_READ=1`.
- **Aligned CLI & Server Long-Context Options**:
  - `Aila.exe` uses `--kv-type auto|bf16|int8`, `--prefill-chunk N`, `--mtp` / `--no-mtp`, `--mtp-max-context N`; `AilaServer.exe` uses `--kv-type auto|bf16|int8`, `--prefill-chunk-size N`, `--mtp` / `--no-mtp`, `--mtp-max-context N`.
  - **Two distinct thresholds**: (1) **INT8 KV auto-selection** (when `--kv-type auto` and `AILA_KV_QUANT`/`AILA_KV_QUANT_FORMAT` are unset): `max_seq_len <= 65536` stays BF16; `max_seq_len > 65536` (e.g. `65537`, `131072`) selects INT8 (`AILA_KV_QUANT_FORMAT=int8`). (2) **QSA KV streaming** (`SessionMemory`, when `AILA_Q4E_KV_STREAM` is unset): activates at `>=65536` for BF16 KV or `>=131072` for INT8 KV, provided the resident VRAM slot pool is smaller than the logical block count.

### Unified Verification & Benchmarking (`tools/verify-q4e.ps1`)
```powershell
# Tier 1: Fast operator/kernel inner loop (~2 min)
pwsh -NoProfile -File tools/verify-q4e.ps1 -Tier fast

# Tier 2: Pre-commit CTest gate (qwen4_exp 11/11 + cpu|abi 20/20, ~6 min)
pwsh -NoProfile -File tools/verify-q4e.ps1 -Tier ctest

# Tier 3: Real-model E2E tolerance, preset interior-checkpoint parity, and 8K prefill benchmark (~5 min)
pwsh -NoProfile -File tools/verify-q4e.ps1 -Tier real

# Full 3-point Prefill Scoreboard (2K / 5K / 8K)
pwsh -NoProfile -File tools/prefill-bench.ps1 -Tokens @(2026, 4952, 7878) -Chunk 8192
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
  - Aligns `PrefillQwen4Exp` with `AILA_Q35_PREFILL_CHUNK=8192` and caps `dflash2_capture_` (`aux_row_offset`) to the trailing `sliding_window + block_size` (`2056` rows = `40.2 MB` transient peak), holding 6.4K–216K long-context prefill within `~0.8–1.5%` of the non-DFlash2 baseline.
- **Server Multi-Turn / Offload / Warmup Parity & Fallback Safety**:
  - `DFlash2DraftModel` & `DFlash2Runtime` implement `SaveSnapshot` / `RestoreSnapshot` and `SuspendState` / `ResumeState` parity with built-in MTP for multi-session prefix cache rollback and idle session VRAM offload (`AILA_Q4E_IDLE_SESSION_OFFLOAD`), plus startup warmup in `LoadedModel`.
  - Text-only requests (greedy or sampled with `top_k <= 64`, `AILA_DEVICE_SAMPLING=1`, and no penalties; plus `thinking_budget <= 0` in standalone CLI) use windowed `ForwardWindow` (up to 8 tokens/step on Qwen4, 16 on Qwen3.5); penalties, `top_k > 64`, host-forced sampling, and vision requests transparently fall back to standard single-token decode while keeping `DFlash2` context synchronized.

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
- **WDDM VRAM Reserve (`AILA_Q4E_VRAM_RESERVE_MB`)**:
  - The built-in default (`1400 MB`, or `1200 MB` on quiet headless-like single-session setups) is comfortable at `128K`.
  - At **`256K` (`--context 262144`)**, setting `AILA_Q4E_VRAM_RESERVE_MB=1800` reserves extra DXGI headroom for DWM/desktop surfaces before capping adaptive GPU expert slots (`6,531` GPU-resident / `3,709` CPU cold experts, `ModelResidentDevice=12.37 GiB`, `SessDev=421.5 MiB`, peak DXGI dedicated VRAM `~14.4 GB` / `15.9 GB`), preventing WDDM eviction stalls while holding `86.0–87.6 tok/s` decode and `1,755–1,887.6 tok/s` 12K prefill.
- **Daemon Recovery & Prefix-Cache Hygiene**:
  - Set `AILA_SERVER_EXIT_ON_WORKER_FAULT=1` under Windows Task Scheduler / service wrappers so faulted workers exit with code `3` for automatic restart (see [inference-server.md](inference-server.md)).
  - Keep `system` prompts byte-identical across turns and append volatile state (timestamps, turn history) at the end so Hybrid GDN snapshots remain reusable under `--reuse-sessions 1`.
