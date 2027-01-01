# Multi-GPU Serving (`PP` / `DP` / `PD`)

Aila provides three zero-P2P multi-GPU deployment modes in `AilaServer`, built on isolated Worker processes and the Level Zero / SYCL runtime for dual **Intel Arc A770 16 GB (DG2)** hosts.

> **Acknowledgements**: Special thanks to **`大地女神`** for providing the dual Intel Arc A770 16 GB machine used to develop and stress-test PP, DP, PD, and complex-topology guards.

## Mode Comparison & Selection Matrix

Measured on dual **Intel Arc A770 16 GB** (Windows 11 LTSC, 64 GB RAM, driver `32.0.101.9261`, oneAPI 2026.2) with `Qwen4-35B-A3B-BNB-NF4`, `--kv-type int8 --ple-host-ram --context 262144 --reuse-sessions 1`, Warmup ON:

| Mode | Flags | Strengths | Best For | Dual-A770 Reference |
|---|---|---|---|---|
| **PP (Pipeline Parallelism)** | `--pp-devices 0,1` | Pools VRAM across GPUs (100% MoE experts resident in VRAM), unlocks 512K GPU-resident KV | Single-stream speed & long-context VRAM pooling | `qwen4exp_nf4`: `c=1` MTP `112–124.6 tok/s`, DFlash 2 `183.0 tok/s` (`pp512`); `c=4` Ping-Pong `253.6 tok/s`; `c=8` `314.4 tok/s`; retuned auto micro-chunk cuts `2K`/`3K` prefill by `-14.7%`/`-18.5%` |
| **DP (Data Parallelism)** | `--dp-devices 0,1` | Launches `W` independent Workers with disjoint CPU core partitions, LCP prefix-aware routing, and per-GPU fault isolation | Balanced concurrent throughput without frequent huge cold prefills | `256 tok/req` (CPU-partitioned): `c=2` **`110.8`** (`+23.9%`), `c=4` **`153.6`** (`+25.4%`), `c=8` **`200.4 tok/s`** (`+17.8%`); `128 tok/req` `c=8` `215.7 tok/s` (`263.9` pure decode); MTP `c=2` `142.1–143.7 tok/s` |
| **PD (Prefill-Decode Disaggregation)** | `--pd-prefill-devices 0 --pd-decode-devices 1` | P-Worker handles heavy prefill, D-Worker handles continuous decode; `L-1` state handoff over warm SHM pool with smart hybrid routing & concurrent short-prompt offload | Mixed long prefill bursts + low-latency streaming decode | 4-way mixed (2 active streams + `4.3K`/`8.7K` cold prefill): TPOT P99 **`47.5 ms`** (DP `253.4` / PP `268.2 ms`), Max **`78.95 ms`** (`0` stalls `>250 ms`), avg **`61.1 tok/s`**; 45K heavy burst: P99 **`47.6 ms`** (DP `3,047.7 ms`), `3.62×` stream speed |

---

## CLI Flags & Environment Variables

Precedence follows `CLI > Config > Env`. The three modes are mutually exclusive and are not supported with `diffusion_gemma_nf4` (PD mode also rejects `muse_glimmer_mlx4`, `muse_glimmer_nf4`, `mistral_large5_mxfp4`, `dory2_bf16` and `dory2_mlx`). See [Environment_Variables.md](../internals/Environment_Variables.md) for the full registry.

### Pipeline Parallelism (`PP`, currently `qwen4exp_nf4` only)

| CLI Flag | Env Var | Default | Description |
|---|---|---|---|
| `--pp-devices IDS` | `AILA_PP_DEVICES` | off | Comma-separated raw Level Zero GPU indices (at least 2, e.g., `0,1`) |
| `--pp-split LAYERS` | `AILA_PP_SPLIT` | equal (or VRAM-weighted on heterogeneous DG2) | Per-stage layer counts (e.g., `20,20`) summing to model layers. When omitted on heterogeneous DG2, splits in 4-layer blocks weighted by VRAM (e.g., 40L `A770+A750` -> `[28, 12]`) |
| `--pp-prefill-micro-chunk N` | `AILA_PP_PREFILL_MICRO_CHUNK` | `auto` (`-1`) | Double-buffered prefill micro-chunk size (`0` disables). Auto schedule: `<=3072 -> 0`, `<=4096 -> 2048`, `<=12288 -> 3072`, `>12288 -> 4096` |
| — | `AILA_PP_PINGPONG` | `1` | Enable PP ping-pong decode scheduling |
| — | `AILA_PP_SPEC_PINGPONG` | `1` | Enable speculative PP ping-pong (`MTP` / `DFlash 2`) |
| — | `AILA_PP_SHARED_CTX` | platform default | Share Level Zero context across stages |
| — | `AILA_PP_PROFILE` | `0` | Emit per-stage PP timing logs |

### Data Parallelism (`DP`)

| CLI Flag | Env Var | Default | Description |
|---|---|---|---|
| `--dp-devices SPEC` | `AILA_DP_DEVICES` | off | Comma-separated GPU list (e.g., `0,1` or `level_zero:0,level_zero:1`); bare indices normalize to `level_zero:<idx>` |
| — | `AILA_DP_PARALLEL_LOAD` | `0` | Set `1` to load DP Workers concurrently (default serializes loading to reduce peak I/O and RAM pressure) |

### Prefill-Decode Disaggregation (`PD`)

| CLI Flag | Env Var | Default | Description |
|---|---|---|---|
| `--pd-prefill-devices SPEC` | `AILA_PD_PREFILL_DEVICES` | off | P-Worker GPU list (must pair with `--pd-decode-devices`) |
| `--pd-decode-devices SPEC` | `AILA_PD_DECODE_DEVICES` | off | D-Worker GPU list (must pair with `--pd-prefill-devices`) |
| `--pd-min-prefill-tokens N` | `AILA_PD_MIN_PREFILL_TOKENS` | `256` | Smart hybrid routing threshold; requests with uncached tokens `< N` bypass P-Worker and run directly on D-Worker |
| — | `AILA_PD_PREFILL_SESSIONS` | `1` | Max concurrent slots per P-Worker (`1..4`, capped by `--sessions`) |
| — | `AILA_PD_QUEUE_TIMEOUT_MS` | `120000` | P-Worker queue wait timeout (ms) before falling back to D-Worker |
| — | `AILA_PD_SHM_POOL` | `1` | Enable reusable pre-faulted SHM pool (default `256 MiB`, startup prewarm, parallel prefault, `2×64 MiB` chunked async `kvDevJobs` DMA, and background async `ReleaseTransfer`) |
| — | `AILA_PD_SHM_POOL_MAX_MB` | `1024` | Maximum pooled SHM slot size in MiB (64–4096; at most one `> 512 MiB` slot retained) |
| — | `AILA_PD_PREWARM_DECODE_SESSIONS` | `min(4, max(1, sessions))` | Pre-allocate idle sessions on startup on D-workers (and 1 on P-workers when `> 0`) to avoid cold `CreateSession` spikes; also prewarms P-worker SHM pool when `> 0` |
| — | `AILA_PD_DRAFT_SYNC` | `1` | Retain P-Worker MTP/DFlash 2 (`AILA_DFLASH2_GPU_CODEBOOKS=0`) and append draft state to `PdTransferHeader` v1 for D-Worker resumption (`0` frees draft VRAM on P-Worker) |

### Shared-Memory PLE Deduplication (Windows) & Per-Worker CPU Partitioning

| Env Var | Default | Description |
|---|---|---|
| `AILA_Q4E_PLE_SHM` | `1` | Windows only: share the read-only `11.92 GiB` `--ple-host-ram` N-gram arena across DP/PD workers via `Local\AilaPleArena_<hash>` (`0` forces private `VirtualAlloc` per worker) |
| `AILA_Q4E_PLE_SHM_KEY` | empty | Optional custom key mixed into the SHM fingerprint to isolate independent server instances |
| `AILA_Q4E_CPU_CORE_BASE` | auto (`0` single-worker) | Starting physical core index for a worker's CPU cold-expert pool. Automatically partitioned into disjoint slices per worker in DP/PD mode when host physical cores `>= numWorkers * 4` |
| `AILA_Q4E_CPU_CORE_COUNT` | auto (all cores) | Number of contiguous physical cores assigned to a worker (e.g., `[0,8)` and `[8,16)` on a 16-core dual-A770 host; prevents cross-worker `HIGHEST`-priority thread contention) |

---

## Launch Examples

```powershell
# Release layout (AilaServer.exe auto-discovers .\aila_runtime\AilaWorker.exe;
# for source builds, pass --worker .\build-refactor\AilaWorker.exe)

# 1. PP (single-stream speed & 512K VRAM pooling)
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 `
  --pp-devices 0,1 --pp-split 20,20 --kv-type int8 --ple-host-ram --context 262144 --sessions 1 --reuse-sessions 1

# 2. DP (balanced concurrent throughput)
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 `
  --dp-devices 0,1 --kv-type int8 --ple-host-ram --context 262144 --sessions 2 --decode-batch-size 2 --reuse-sessions 1

# 3. PD (mixed long prefill + low-latency streaming decode)
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 `
  --pd-prefill-devices 0 --pd-decode-devices 1 --pd-min-prefill-tokens 256 `
  --kv-type int8 --ple-host-ram --context 262144 --sessions 4 --decode-batch-size 4 --reuse-sessions 1
```

---

## Runtime Semantics & Observability

- **PD `L-1` handoff & smart hybrid routing**: For cold requests with uncached tokens `>= --pd-min-prefill-tokens` (as well as concurrent short cold prompts with `>= 2` tokens and zero D-Worker prefix hit while D-Worker already has an active decode stream), P-Worker prefills `prompt[0..L-2]` and exports full state (PLE, 30 GDN layers, 10 QSA KV layers) over named shared memory (Windows `Local\<key>` / Linux POSIX `shm_open`). With `kv_stream=1`, KV copies directly between pinned host memory and SHM (**zero GPU KV copy**); device-resident `kvDevJobs` use `2×64 MiB` double-buffered async DMA overlapped with parallel SHM copies, and successful `ReleaseTransfer` RPCs drain asynchronously off the TTFT critical path. D-Worker imports state, runs native forward/sampling on `prompt[L-1]`, and registers the prefix cache so follow-up turns bypass P-Worker (`-80.8%` TTFT at 5.6K, `-94.3%` at 14.4K).
- **Fault isolation**: If all P-Workers exit unexpectedly, `/health` remains HTTP `200` with `"status": "degraded"` and new requests transparently fall back to D-Workers. In DP mode, a dead worker degrades capacity and triggers automatic failover before headers are sent.
- **Telemetry**: `GET /health` and `GET /api/telemetry` expose `dp_size`, `pp_*`, and `pd_*` (`pd_routed_requests`, `pd_bypassed_requests`, `pd_fallback_requests`, `pd_last_transfer_bytes`, `pd_last_transfer_ms`); per-worker entries are serialized under `dp_workers[]` in `GET /health` and `workers[]` in `GET /api/telemetry`. Both the **WebUI Monitor** and **Obsidian TUI** automatically render topology badges and per-worker cards when running in multi-GPU mode.

---

## Benchmarks & Stress Testing

All numbers below use `Qwen4-35B-A3B-BNB-NF4` on dual **Intel Arc A770 16 GB** (Windows 11 LTSC, 64 GB RAM, `--kv-type int8 --ple-host-ram --context 262144 --reuse-sessions 1`, Warmup ON).

### Long-Context Scaling (`PP=2`, 512K QSA-V2)

| Context | `--no-mtp` PP / TG | `--dflash2-model` PP / TG | Notes |
|---|---:|---:|---|
| `256K` (`262,144`) | `3,682.4` / `75.6 tok/s` (`71.2 s`) | `3,686.5` / `73.1 tok/s` (`71.1 s`) | `EAL=5.120`, full GPU-resident INT8 KV |
| `480K` (`491,520`) | `3,153.6` / `70.7 tok/s` (`155.9 s`) | `3,155.5` / **`98.5 tok/s`** (`155.8 s`) | `+73.7%` decode vs pre-QSA-V2 baseline (`56.7 tok/s`) |

### PD Draft-State Sync (`AILA_PD_DRAFT_SYNC=1`)

| Config | Payload & Window | Export | Import | `2K` / `6K` End-to-End Decode |
|---|---|---:|---:|---:|
| PD + MTP | `1.84 MB` (`2K`) / `5.59 MB` (`6K`) | `1.60` / `2.01 ms` | `2.81` / `4.40 ms` | `56.14` / `41.09 tok/s` (`~86 tok/s` pure decode) |
| PD + DFlash 2 | `7.34 MB` (`[0,1503)`) / `10.04 MB` (`[3238,5294)`) | `2.51` / `3.30 ms` | `8.63` / `11.29 ms` | `62.36` (`256t`) / `27.76 tok/s` (`147t`) |

### Qwen3.8-Flash-Next (48L / 512 Experts / 94.5 GiB) Dual-A770 PP=2

Measured on dual **Intel Arc A770 16 GB** (Windows 11 LTSC, Xeon E5-2698 v3 16C/32T, 64 GB RAM, driver `32.0.101.9261`, oneAPI 2026.2) with `Qwen3.8-Flash-Next-BNB-NF4-v2` (`59.24 GiB` routed experts + `29.82 GiB` PLE), `--kv-type int8 --context 32768`, Warmup ON, **without `--ple-host-ram`** (recommended on 64 GB RAM hosts so `~40 GiB` HostArena + OS working set stay comfortably inside physical RAM):

- **Per-stage PP CPU partitioning (`AILA_PP_CPU_PARTITION=1`)**: Splits 16 physical cores into disjoint `[0,8)` (Stage 0: coord `0`, worker `1`, 6 pool workers `2..7`) and `[8,16)` (Stage 1: coord `8`, worker `9`, 6 pool workers `10..15`), dropping Ping-Pong `cpu_join / cpu_compute` wait inflation from `1.91x–1.99x` down to **`1.01x–1.02x`**.
- **PP VRAM budgeting & balanced MTP split**: Removes single-GPU `3072/3360/3456` slot caps in PP while reserving `768 MiB` prefill headroom for `>= 512`-expert models (Stage 0/1 slots `3834/3735` Base, `3808/3382` MTP; HostArena `40.18 / 41.07 GiB`), keeps `[24, 24]` auto split for lightweight 1-layer MTP on 512-expert models, keeps `micro_chunk=0` when host cold experts are present (avoiding `+5%..+52%` cold-expert re-staging overhead), and raises L0 decode `kMaxTopK` to `40` (`4 rows x top_k=10`).

**Wave 2 optimizations (default config, no tuning env)**:
- **Stage 1 HostArena prefetch fix**: The async prefetch start now uses `eff_begin + 1` and the inline first-layer hint uses `layer == eff_begin`; `AILA_Q4E_LOAD_TIMING` counters are per-call and log `layers=[begin,end)`. Stage 1 `host_arena.LoadFromModelWeights` dropped from `120.3 s` to **`71.5 s`** (`-40.6%`, final LOAD_TIMING run; `61.0 s` in the calibration run), and Base PP=2 startup dropped from `228.2 s` to **`172.0 s`** (`-24.6%`; `186.9 s` with `LOAD_TIMING`, Stage 0/1 `66.0/71.5 s`).
- **Fused global overflow hotset (`kQwen4Exp512OverflowHotKeys`)**: Keeps the original `48 x 72` per-layer table (`3,456` experts) first for zero single-GPU regression, then adds `8,832` globally ranked overflow keys from the 24-prompt calibration run (`1,486,080` decode observations) to cover `12,288` experts (`50%` of `48 x 512`) before the low-ID fallback. PP stages now admit calibrated overflow keys (`rank_prior 0.0009..0.0001`) after the default table instead of blind low-ID fill.
- **PP hotset export merge fix**: `AILA_Q4E_HOTSET_EXPORT` now merges every follower stage's counts into the head via `Qwen4ExpHotsetPolicy::MergeFrom()` before one `Save()` and disables follower exports, preventing Stage 1 teardown from overwriting Stage 0's layers. Verified on a PP=2 calibration export with all 48 layers nonzero.
- **Optional `AILA_Q4E_MTP_DRAFT_SLOTS=512` tradeoff**: Setting `512` on 512-expert PP models enables `TryStepL0()` and cuts `draft_ms` from `4.12` to `2.78 ms` (`-33%`), with A/B steady gains of `+5.2%` (MTP `c=1`) and `+4.2%` (MTP `c=2`) median. However, it reduces Stage 1 expert slots from `3382` to `2934` (`-448`), drops Stage 1 hit rate by `1.6-1.9 pp`, and increases `verify_ms` by `10.5-15.6%`; the default stays **`64`** and `512` remains opt-in.

| Workload (Phase 1 steady log-decode protocol, `pp=64, tg=128, temperature=0`) | Wave 1 | Wave 2 | Delta | Stage 0 / Stage 1 hit rate (Wave 1 -> Wave 2) |
|---|---:|---:|---:|---|
| **PP=2 Base `c=1`** | `29.6 tok/s` | **`30.77 tok/s`** | **`+3.9%`** | `64.97 / 68.02%` -> **`72.33 / 74.95%`** |
| **PP=2 Base `c=2` Ping-Pong** | `52.7 tok/s` (`beat 19.0 ms`) | **`59.56 tok/s`** (`beat 16.79 ms`) | **`+13.0%`** | `70.23 / 74.65%` -> **`76.82 / 80.17%`** |
| **PP=2 Base `c=4` Ping-Pong** | `84.5 tok/s` (`beat 23.7 ms`) | **`99.53 tok/s`** (`beat 20.09 ms`) | **`+17.8%`** | `75.63 / 80.06%` -> **`81.88 / 84.71%`** |
| **PP=2 + MTP `c=1`** | `31.65 tok/s` (`draft 5.05 / verify 49.09 ms`) | **`35.03 tok/s`** (`draft 4.93 / verify 43.68 ms`) | **`+10.7%`** | `64.62 / 66.26%` -> **`72.19 / 71.46%`** |
| **PP=2 + MTP `c=2` Spec-Ping-Pong** | `51.1 tok/s` (`beat 34.1 ms`) | **`56.61 tok/s`** (`beat 29.72 ms`) | **`+10.8%`** | `68.41 / 70.83%` -> **`74.85 / 74.97%`** |
| **Base `sessions=1`, `snapshot=0`, `pp=2048 / 4096`** | PASS (`31.19 / 30.25 tok/s`) | **PASS** (`29.82 / 30.52 tok/s` net, TTFT `5.63 / 7.35 s`) | `0 OOM`, `0 TDR`, `0 [PP-Prof]` | auto `micro_chunk=0` |

- On the independent held-out Probe B 4-prompt set (not in calibration), the fused table raised `c=1` total hit rate from `58.5%` to `69.9%` and steady decode from `24.28` to `29.62 tok/s` (`+22.0%`) in the Phase 2 probe; the final built-in table measured `28.58 tok/s` and `~69%` hit on the same prompt set without a profile env.
- MTP `c=1` acceptance stayed `75.0%` (`54/72` windows, `1.75` emitted tokens/window); `c=2` averaged `1.68` emitted tokens/beat (`68.2%` accepted/window) with `verify` stage wall `23.15/24.07 ms` (steady spec-pingpong windows do not emit per-window `MtpWindow` logs; a startup window measured `draft 4.17 ms`).
- Qwen4-35B-A3B PP=2 regression: startup `47.6 s`, auto split `[20,20]`, all `5,120` experts/stage GPU-resident (`HostArena 0 experts`, `100%` hit), `c=1/c=2` steady log decode `79.4/155.6 tok/s`, HTTP 200, `0` warnings/errors.

**Wave 3 optimizations (default config, no tuning env)**:
- **Partial-slot hybrid Level Zero MTP draft (`Qwen4ExpMtpDraft::TryStepL0`)**: Unlocks native Level Zero Regular Command List draft execution (and async L0 `kvOnly` tail slots) at the default `draft_slots=64` on 512-expert models without sacrificing Stage 1 expert slots (`3382` slots unchanged, zero extra VRAM). GPU resident/shared experts overlap CPU cold experts via `ev_route`/`ev_cpu_done` with a TDR-safe `PartialL0Guard` and synced host/device slot maps after async swaps. On the 4-prompt independent held-out set (`tg=128, temp=0`), `L0_DRAFT=1` vs `0` cuts `draft_ms` from `4.89` to **`3.98 ms`** (`-18.7%`), lifts MTP `c=1` steady log decode from `31.49` to **`33.15 tok/s`** (`+5.3%`, telemetry `+5.1%`, acceptance `79.8%`, Stage 1 `verify_ms` zero regression), and leaves full-resident `Qwen4-35B-A3B` MTP (`256` slots, `c=1/c=2` steady `96.8/164.9 tok/s`, `draft_ms 1.86 ms`) untouched.
- **PP startup idle session prewarm (`AILA_PP_PREWARM_SESSIONS`)**: Extends `--reuse-sessions 1` startup idle session pre-creation to PP mode (default `min(4, sessions)`, `~1.0 s` for 4 sessions on Qwen3.8 PP=2). Eliminates first-burst `CreateSession` serialization against `LifecycleLock`/`StepLock`: request admission spacing drops from `~727 ms` to **`~47 ms`** at `c=4` (and `~270 ms` to **`~15 ms`** at `c=2`), trimming cold-burst mean TTFT by **`-9.3%` (`c=4`) / `-9.6%` (`c=2`)** and `c=4` wall time by **`-4.5%`**, with `sessions=1, snapshot=0, pp=2048/4096` passing `0 OOM / 0 TDR`.

### Multi-Stage Stress Bench (`tools/bench/multigpu_stress_bench.py`)

Runs a cold ladder (`3.2K` -> `104.7K` tokens), `65s` idle multi-turn cache retention, 4-way mixed burst (2 warm 4K + 2 cold long), and post-stress health regression (with `AILA_Q4E_PLE_SHM=1`, per-worker CPU partitioning, warm SHM pool + async release):

| Mode | Startup / Peak RAM | `3.2K` / `12.6K` / `25.8K` / `51.8K` / `104.7K` (s) | 65s Idle Turn 2 / Turn 3 | 4-Way Burst (warm / cold) | Result |
|---|---:|---|---|---|---|
| **PP Base** | `37.0 s` / `11.7 GiB` | `2.71` / `6.18` / `11.06` / `21.30` / `43.72` | `0.39 s` (`11,123/11,151`) / `2.76 s` (`11,157/11,813`) | `13.82–13.87 s` / `13.87–13.89 s` | **PASS** |
| **DP Base** | `105.5 s` / `36.2 GiB` | `6.95` / `7.99` / `14.85` / `27.94` / `55.80` | `0.64 s` (`11,124/11,152`) / `6.76 s` (`11,158/11,814`) | `8.55–11.58 s` / `8.67–11.63 s` | **PASS** |
| **PD Base** | `91.5 s` / `24.0 GiB` | `2.98` / `7.41` / `14.31` / `27.36` / `55.77` | `0.58 s` (`11,115/11,143`) / `3.06 s` (`11,149/11,805`) | **`2.56 s`** / `7.45–16.43 s` | **PASS** |
| **PD + DFlash 2** | `59.7 s` / `25.3 GiB` | `3.28` / `7.59` / `14.50` / `27.59` / `55.93` | `0.60 s` (`11,125/11,153`) / `3.17 s` (`11,159/11,815`) | **`3.04–3.07 s`** / `7.42–16.42 s` | **PASS** |

- **PD SHM transfers (prewarmed pool + parallel prefault + chunked async DMA + async release)**:
  - Dedicated transfer benchmarks: `16K` first handoff `95.2 ms`, steady-state **`78.6–79.9 ms`** (`-80.9%` / `5.2×` vs initial `412 ms`); `64K` steady-state **`175.3 ms`** (`-84.7%` / `6.5×` vs initial `1,142 ms`, peak RAM `20.2 GiB`).
  - Full stress ladder: `3.2K` / `12.6K` (`96.5` / `196.2 MB`) hand off in **`79.4` / `79.0 ms`**; `104.7K` (`1,165.1 MB`, one-shot above `AILA_PD_SHM_POOL_MAX_MB=1024`) drops from `1,469.9 ms` to **`1,073.7 ms`** (`PD + DFlash 2`: `1,175.2 MB` in **`1,194.5 ms`**, all `import_dflash2` `ok=1` in `10.8–11.5 ms`, `104.7K` decode `60.0 tok/s`).
- **Windows shared-memory `--ple-host-ram` deduplication (`AILA_Q4E_PLE_SHM=1`)**:
  - **DP**: warm startup `82.4 s -> 53.6 s`, peak RAM `57.8 GiB` (pre-SHM) `-> 23.3–36.2 GiB` (`0 B` duplicated on worker 1); `25.8K` / `104.7K` at `1,894–1,930` pp.
  - **PD**: warm startup `132.7 s -> 52.1 s` (**2.5×**), peak RAM `56.0 GiB -> 22.3–24.0 GiB` (**`-57%` to `-60%`**); `25.8K` / `104.7K` at `1,922.6 / 62.2` and `1,916.2 / 48.6 tok/s` (`pp / tg_net`).
- **`--no-ple-host-ram` (mmap)**: PP / DP / PD all pass `3.2K -> 104.7K` + 65s idle + 4-way burst with peak RAM `11.3 / 35.8 / 23.6 GiB` and startup `21.7 / 41.5 / 84.1 s` (cold page cache may show `~507 MB/s` disk read bursts).
- **Verified fixes & tuning**: per-adapter LUID-based `QueryDxgiLocalVramByLuid()` for secondary-GPU VRAM telemetry and auto-`DecodeTrim`; automatic per-worker physical CPU core partitioning in DP/PD; serialized per-row QSA block selection in batch L0 decode to prevent `wg_hist` races (`L=3` `ZE_RESULT_ERROR_DEVICE_LOST`); preserved PD request start timestamp for accurate `/api/telemetry` `ttft_ms` / `prefill_tok_per_s` / `decode_tok_per_s`; fixed PLE `conv_state` channel size in PD transfer (10/10 state hashes bitwise identical at `pos=8946`).

```powershell
python tools/bench/multigpu_stress_bench.py `
  --mode pd `
  --server build-pp-server/AilaServer.exe `
  --worker build-pp/AilaWorker.exe `
  --model ./models/Qwen4-35B-A3B-BNB-NF4 `
  --devices 0,1 `
  --levels 2048,8192,16384,32768,65536 `
  --idle-sec 65 --concurrency 4 `
  --output stress_pd.json
```

---

## Hardware Support & Complex Topology Guards

`PP`, `DP`, and `PD` use raw Level Zero device indices consistently (matching `sycl-ls`, `ONEAPI_DEVICE_SELECTOR=level_zero:<idx>`, and `AilaMultiGpuProbe`). For plain single-GPU launches without `ONEAPI_DEVICE_SELECTOR`, `Context` automatically skips iGPUs / Xe2 and selects the first supported DG2 discrete GPU.

| Topology | Detection Criteria | Default Action | Notes |
|---|---|---|---|
| **Dual homogeneous A770 16 GB** | 2× DG2 (`0x56a0`), VRAM delta `<= 20%` | **Officially supported** | Full PP / DP / PD stress validation |
| **3+ DG2 A770** | `>= 3`× DG2 (`0x5690–0x56cf`) | **Experimental + warning** | N-stage PP & multi-worker DP/PD supported architecturally; recommend `>= 48 GiB` RAM |
| **Heterogeneous VRAM DG2 (e.g., A770 + A750)** | All DG2, `max_vram / min_vram > 1.20` | **Experimental + fallback** | PP auto-splits in 4-layer blocks weighted by VRAM (e.g., `[28, 12]`); DP/PD warn about straggler effects |
| **Asymmetric PCIe (e.g., x16 + x4)** | Startup `16 MiB` probe `< 4.0 GB/s` or ratio `> 2.5×` | **Allow + warning** | Prefer **DP** on asymmetric links; put the faster card on D-Worker for PD (`AILA_SKIP_PCIE_PROBE=1` skips probe) |
| **Small-VRAM DG2 (e.g., A380 6 GB)** | DG2 with `vram < 7.0 GiB` | **Reject for multi-GPU PP** | Override for debugging with `AILA_ALLOW_UNSUPPORTED_GPU=1` |
| **Xe2 / Battlemage (B580 / B570)** | `0x8086:0xe200–0xe2ff` | **Reject by default** | Prebuilt DG2 AOT binaries lack Xe2 machine code; `AILA_ALLOW_UNSUPPORTED_GPU=1` is JIT-dev only |
| **Cross-arch PP (A + B series)** | Mixed `GpuArch` in PP | **Always reject** | Not overridable |
| **iGPU (UHD / Iris Xe / Arc iGPU)** | `ZE_DEVICE_PROPERTY_FLAG_INTEGRATED != 0` | **Reject by default** | Escape hatch: `AILA_ALLOW_IGPU=1` |
| **Non-Intel GPU** | `vendorId != 0x8086` | **Reject by default** | Escape hatch: `AILA_ALLOW_UNSUPPORTED_GPU=1` |
| **Duplicate / P∩D overlap** | Repeated device ID | **Reject by default** | Escape hatches: `AILA_ALLOW_DUPLICATE_DEVICES=1`, `AILA_ALLOW_VIRTUAL_PP=1` |

Host RAM warnings fire automatically when launching `>= 2` DP/PD workers with `< 32 GiB` RAM (or `< 48 GiB` for `3+` workers).

---

## Known Limitations & Probe

- **Linux `--ple-host-ram`**: Cross-process SHM deduplication is currently Windows-only (`Local\AilaPleArena_<hash>`). On Linux, multi-worker runs allocate private `malloc` copies per worker (`2× 11.92 GiB`); on memory-constrained hosts, disable `--ple-host-ram` and use mmap + `AILA_Q4E_PLE_PREFETCH=1`.
- **PD `cached_tokens` accounting**: P-Worker internal `p_cached` hits are not exported in OpenAI `usage.prompt_tokens_details.cached_tokens` (which reports D-Worker reuse only). `/api/telemetry` `ttft_ms` / `prefill_tok_per_s` / `decode_tok_per_s` include P-Worker prefill + SHM handoff + D-Worker first token.
- **Hardware probe**: Run [`AilaMultiGpuProbe`](../../tools/diagnostics/MULTIGPU_PROBE_README.md) to measure topology, PCIe bandwidth, and P2P/copy behavior before deployment. *Xe2 support in the probe is diagnostic-only and does not imply official Aila inference support.*
