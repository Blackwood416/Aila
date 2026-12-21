# Multi-GPU Serving (`PP` / `DP` / `PD`)

Aila provides three zero-P2P multi-GPU deployment modes in `AilaServer`, built on isolated Worker processes and the Level Zero / SYCL runtime for dual **Intel Arc A770 16 GB (DG2)** hosts.

> **Acknowledgements**: Special thanks to **`大地女神`** for providing the dual Intel Arc A770 16 GB machine used to develop and stress-test PP, DP, PD, and complex-topology guards.

## Mode Comparison & Selection Matrix

Measured on dual **Intel Arc A770 16 GB** (Windows 11 LTSC, 64 GB RAM, driver `32.0.101.9261`, oneAPI 2026.2) with `Qwen4-35B-A3B-BNB-NF4`, `--kv-type int8 --ple-host-ram --context 262144 --reuse-sessions 1`, Warmup ON:

| Mode | Flags | Strengths | Best For | Dual-A770 Reference |
|---|---|---|---|---|
| **PP (Pipeline Parallelism)** | `--pp-devices 0,1` | Pools VRAM across GPUs (100% MoE experts resident in VRAM), unlocks 512K GPU-resident KV | Single-stream speed & long-context VRAM pooling | `qwen4exp_nf4`: `c=1` MTP `112–124.6 tok/s`, DFlash 2 `183.0 tok/s` (`pp512`); `c=4` Ping-Pong `253.6 tok/s`; `c=8` `314.4 tok/s` |
| **DP (Data Parallelism)** | `--dp-devices 0,1` | Launches `W` independent Workers with LCP prefix-aware routing and per-GPU fault isolation | Balanced concurrent throughput without frequent huge cold prefills | `c=2` `103.7`, `c=4` `138.8`, `c=8` `215.7 tok/s` (`263.9` pure decode); MTP `c=2` `142.1–143.7 tok/s` |
| **PD (Prefill-Decode Disaggregation)** | `--pd-prefill-devices 0 --pd-decode-devices 1` | P-Worker handles heavy prefill, D-Worker handles continuous decode; `L-1` state handoff over OS named shared memory with smart hybrid routing | Mixed long prefill bursts + low-latency streaming decode | 4-way mixed (2 active streams + `4.3K`/`8.7K` cold prefill): TPOT P99 **`63.7 ms`** (DP `253.4` / PP `268.2 ms`), avg **`52.5 tok/s`** (DP `26.0` / PP `23.5`); 45K heavy burst: P99 **`47.6 ms`** (DP `3,047.7 ms`), `3.62×` stream speed |

---

## CLI Flags & Environment Variables

Precedence follows `CLI > Config > Env`. The three modes are mutually exclusive and are not supported with `diffusion_gemma_nf4`. See [Environment_Variables.md](Environment_Variables.md) for the full registry.

### Pipeline Parallelism (`PP`, currently `qwen4exp_nf4` only)

| CLI Flag | Env Var | Default | Description |
|---|---|---|---|
| `--pp-devices IDS` | `AILA_PP_DEVICES` | off | Comma-separated raw Level Zero GPU indices (at least 2, e.g., `0,1`) |
| `--pp-split LAYERS` | `AILA_PP_SPLIT` | equal (or VRAM-weighted on heterogeneous DG2) | Per-stage layer counts (e.g., `20,20`) summing to model layers. When omitted on heterogeneous DG2, splits in 4-layer blocks weighted by VRAM (e.g., 40L `A770+A750` -> `[28, 12]`) |
| `--pp-prefill-micro-chunk N` | `AILA_PP_PREFILL_MICRO_CHUNK` | `auto` (`-1`) | Double-buffered prefill micro-chunk size (`0` disables) |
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
| — | `AILA_PD_SHM_POOL` | `1` | Enable reusable pre-faulted SHM pool (default `256 MiB`, P-worker startup prewarm) and overlapped DMA transfer |
| — | `AILA_PD_SHM_POOL_MAX_MB` | `1024` | Maximum pooled SHM slot size in MiB (64–4096; at most one `> 512 MiB` slot retained) |
| — | `AILA_PD_PREWARM_DECODE_SESSIONS` | `1` (up to `min(4, sessions)`) | Pre-allocate idle sessions on startup to avoid cold `CreateSession` spikes; also prewarms P-worker SHM pool when `> 0` |
| — | `AILA_PD_DRAFT_SYNC` | `1` | Retain P-Worker MTP/DFlash 2 (`AILA_DFLASH2_GPU_CODEBOOKS=0`) and append draft state to `PdTransferHeader` v1 for D-Worker resumption (`0` frees draft VRAM on P-Worker) |

### Shared-Memory PLE Deduplication (Windows)

| Env Var | Default | Description |
|---|---|---|
| `AILA_Q4E_PLE_SHM` | `1` | Windows only: share the read-only `11.92 GiB` `--ple-host-ram` N-gram arena across DP/PD workers via `Local\AilaPleArena_<hash>` (`0` forces private `VirtualAlloc` per worker) |
| `AILA_Q4E_PLE_SHM_KEY` | empty | Optional custom key mixed into the SHM fingerprint to isolate independent server instances |

---

## Launch Examples

```powershell
# 1. PP (single-stream speed & 512K VRAM pooling)
.\AilaServer.exe --worker .\AilaWorker.exe --model D:\models\Qwen4-35B-A3B-BNB-NF4 `
  --pp-devices 0,1 --pp-split 20,20 --kv-type int8 --ple-host-ram --context 262144 --sessions 1 --reuse-sessions 1

# 2. DP (balanced concurrent throughput)
.\AilaServer.exe --worker .\AilaWorker.exe --model D:\models\Qwen4-35B-A3B-BNB-NF4 `
  --dp-devices 0,1 --kv-type int8 --ple-host-ram --context 262144 --sessions 2 --decode-batch-size 2 --reuse-sessions 1

# 3. PD (mixed long prefill + low-latency streaming decode)
.\AilaServer.exe --worker .\AilaWorker.exe --model D:\models\Qwen4-35B-A3B-BNB-NF4 `
  --pd-prefill-devices 0 --pd-decode-devices 1 --pd-min-prefill-tokens 256 `
  --kv-type int8 --ple-host-ram --context 262144 --sessions 4 --decode-batch-size 4 --reuse-sessions 1
```

---

## Runtime Semantics & Observability

- **PD `L-1` handoff & smart hybrid routing**: For cold requests with uncached tokens `>= --pd-min-prefill-tokens`, P-Worker prefills `prompt[0..L-2]` and exports full state (PLE, 30 GDN layers, 10 QSA KV layers) over named shared memory (Windows `Local\<key>` / Linux POSIX `shm_open`). With `kv_stream=1`, KV copies directly between pinned host memory and SHM (**zero GPU KV copy**). D-Worker imports state, runs native forward/sampling on `prompt[L-1]`, and registers the prefix cache so follow-up turns bypass P-Worker (`-80.8%` TTFT at 5.6K, `-94.3%` at 14.4K).
- **Fault isolation**: If all P-Workers exit unexpectedly, `/health` remains HTTP `200` with `"status": "degraded"` and new requests transparently fall back to D-Workers. In DP mode, a dead worker degrades capacity and triggers automatic failover before headers are sent.
- **Telemetry**: `GET /health` and `GET /api/telemetry` expose `dp_size`, `pp_*`, `pd_*` (`pd_routed_requests`, `pd_bypassed_requests`, `pd_fallback_requests`, `pd_last_transfer_bytes`, `pd_last_transfer_ms`), and per-worker `workers[]`. Both the **WebUI Monitor** and **Obsidian TUI** automatically render topology badges and per-worker cards when running in multi-GPU mode.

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

### Multi-Stage Stress Bench (`tools/bench/multigpu_stress_bench.py`)

Runs a cold ladder (`3.2K` -> `104.7K` tokens), `65s` idle multi-turn cache retention, 4-way mixed burst (2 warm 4K + 2 cold long), and post-stress health regression (`--mtp=off`):

| Mode | Startup | `3.2K` / `12.6K` / `25.8K` / `51.8K` / `104.7K` (s) | 65s Idle Turn 2 / Turn 3 | 4-Way Burst (warm / cold) | Result |
|---|---:|---|---|---|---|
| **PP** | `49.1 s` | `2.85` / `6.34` / `10.96` / `21.15` / `43.10` | `0.38 s` (`11,095/11,122`) / `2.36 s` (`11,129/11,779`) | `13.70–13.73 s` / `13.76 s` | **PASS** |
| **DP** | `77.9 s` | `3.15` / `7.58` / `14.46` / `27.58` / `55.78` | `5.07 s` (`11,097/11,124`) / `8.15 s` (`11,131/11,781`) | `8.18–10.36 s` / `8.38–11.11 s` | **PASS** |
| **PD** | `89.9 s` | `3.22` / `7.75` / `14.72` / `27.78` / `55.91` | `0.57 s` (`11,098/11,125`) / `1.72 s` (`11,132/11,782`) | **`1.94–2.39 s`** / `7.44–16.40 s` | **PASS** |

- **PD SHM transfers (256 MiB warm pool)**: `5.9K` / `11.3K` / `17.4K` (`125.4` / `182.1` / `246.1 MB`) hand off in `79.0–94.7` / `95.2` / `127.3 ms` (`6.53–7.93 GB/s` export); `104.7K` (`1,165.1 MB`) transfers in `1,469.9 ms`.
- **Windows shared-memory `--ple-host-ram` deduplication (`AILA_Q4E_PLE_SHM=1`)**:
  - **DP**: startup `82.4 s -> 53.6 s`, peak RAM `46.4 GiB` (`57.8 GiB` on 65s-idle run) `-> 23.3 GiB`; `25.8K` / `104.7K` at `1,930.3 / 51.1` and `1,919.6 / 38.1 tok/s` (`pp / tg_net`).
  - **PD**: startup `132.7 s -> 52.1 s` (**2.5×**), peak RAM `56.0 GiB -> 22.3 GiB` (**`-60%`**); `25.8K` / `104.7K` at `1,893.6 / 63.4` and `1,895.1 / 49.5 tok/s` (`pp / tg_net`).
- **`--no-ple-host-ram` (mmap)**: PP / DP / PD all pass `3.2K -> 104.7K` + 65s idle + 4-way burst with peak RAM `11.3 / 35.8 / 23.6 GiB` and startup `21.7 / 41.5 / 84.1 s` (cold page cache may show `~507 MB/s` disk read bursts).
- **Verified fixes**: serialized per-row QSA block selection in batch L0 decode to prevent `wg_hist` races (`L=3` `ZE_RESULT_ERROR_DEVICE_LOST`); preserved PD request start timestamp for accurate `/api/telemetry` `ttft_ms` / `prefill_tok_per_s` / `decode_tok_per_s`; fixed PLE `conv_state` channel size in PD transfer (10/10 state hashes bitwise identical at `pos=8946`).

```powershell
python tools/bench/multigpu_stress_bench.py `
  --mode pd `
  --server build-pp-server/AilaServer.exe `
  --worker build-pp/AilaWorker.exe `
  --model D:/models/Qwen4-35B-A3B-BNB-NF4 `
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
- **Windows multi-GPU `QueryDxgiLocalVram()`**: Secondary workers (e.g., `worker:llm:1`) currently read DXGI adapter 0 in logs (affects telemetry and auto-`DecodeTrim` triggering only, not correctness).
- **Hardware probe**: Run [`AilaMultiGpuProbe`](../tools/diagnostics/MULTIGPU_PROBE_README.md) to measure topology, PCIe bandwidth, and P2P/copy behavior before deployment. *Xe2 support in the probe is diagnostic-only and does not imply official Aila inference support.*
