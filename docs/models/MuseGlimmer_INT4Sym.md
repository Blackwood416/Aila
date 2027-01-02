# Muse-Glimmer-1.5-30B INT4Sym on Dual Intel Arc A770 (PP=2)

This guide covers running **Muse-Glimmer-1.5-30B** in `aila_int4sym` / `bnb_nf4` format (`muse_glimmer_nf4` backend, `MuseGlimmerBnb4Backend`) with **2× Intel Arc A770 (16 GB VRAM each)** using pipeline parallelism (`PP=2`), **Aurex native W4A8 (`s8 × s4`) ESIMD XMX prefill** (zero oneDNN dependency), **DFlash-2** speculative decoding (batched draft + branching trees), paired **INT8 global KV + XMX prefill**, optional **KVQSA-13Global** sparse attention, and opt-in **50-layer BF16 ViT-G Vision**.

For the single-GPU MLX 4-bit backend (`muse_glimmer_mlx4`), see [MuseGlimmer_A770.md](MuseGlimmer_A770.md).

## Architecture Overview

| Component | Module | Notes |
| --- | --- | --- |
| Dense 52L INT4Sym/NF4 backend | `src/models/muse_glimmer/MuseGlimmerBnb4Backend.hpp` / `.cpp` | Centered RMSNorm, sliding window `2048` + 13 NoPE global layers, gated GQA, untied LM head |
| Level Zero decode/verify/batch graphs | `src/models/muse_glimmer/MuseGlimmerL0Decode.cpp` | `L0DecodePlan`, `L0VerifyPlan` (`M=2..16`), `L0BatchPlan` |
| Dedicated Bnb4 L0 ops | `src/ops/muse_glimmer/MuseGlimmerBnb4L0Ops.hpp` / `.cpp` | Kept separate from upstream MLX4 `MuseGlimmerL0Ops` |
| Native Aurex W4A8 prefill & batch GEMM | `src/models/muse_glimmer/MuseGlimmerW4A8Prefill.hpp` / `.cpp` | Pure Aurex ESIMD XMX `dpasw` (`s8 × s4` + fused Gate+Up+SwiGLU), zero oneDNN dependency |
| Paired INT8 global KV + XMX prefill | `src/ops/muse_glimmer/MuseGlobalKvInt8.hpp` / `.cpp` | Stage 4b paired with Stage 6 DPAS; INT8 sliding ring KV remains disabled (`0`) |
| Optional KVQSA-13Global sparse attention | `src/ops/muse_glimmer/MuseKvqsa13Global.hpp` / `.cpp` | Opt-in via `AILA_MUSE_KVQSA_MODEL` |
| Sliding XMX verify/prefill attention | `src/ops/muse_glimmer/MusePrefillAttnXmx.cpp` | `dpas<8,8>` GQA16 BF16 attention |
| Host-RAM radix prefix cache | `src/models/muse_glimmer/MusePrefixCache.hpp` / `.cpp` | Opt-in 64-token chained radix KV cache (`AILA_MUSE_PREFIX_CACHE=1`) |
| Standalone ViT-G vision encoder | `src/vision/MuseGlimmerVisionEncoder.hpp` / `.cpp` | Opt-in via `-Vision` / `AILA_MUSE_VISION=1` (~3.58 GiB VRAM on Stage 0) |

## Quick Launch (Dual Arc A770, PP=2)

Use `tools/server/start_muse_glimmer_2xa770.ps1`:

```powershell
# Text + DFlash-2 (default: PP=0,1 split 26,26, 32K ctx, 4 sessions)
pwsh tools/server/start_muse_glimmer_2xa770.ps1 `
    -ModelDir <path-to-Muse-Glimmer-1.5-30B-INT4Sym> `
    -DraftDir <path-to-Muse-Glimmer-1.5-30B-assistant>

# With opt-in 50-layer BF16 ViT-G vision (DFlash-2 stays active after vision prefill)
pwsh tools/server/start_muse_glimmer_2xa770.ps1 `
    -ModelDir <path-to-Muse-Glimmer-1.5-30B-INT4Sym> `
    -DraftDir <path-to-Muse-Glimmer-1.5-30B-assistant> `
    -Vision

# Long context with opt-in KVQSA-13Global sparse attention (default top-K=512; 256 for peak speed)
pwsh tools/server/start_muse_glimmer_2xa770.ps1 `
    -ModelDir <path-to-Muse-Glimmer-1.5-30B-INT4Sym> `
    -DraftDir <path-to-Muse-Glimmer-1.5-30B-assistant> `
    -Context 65536 -KvQsa -KvQsaDir <path-to-Muse-Glimmer-1.5-30B-KVQSA-13Global> -KvQsaTopK 256

# High-concurrency decode peak (PP split 30,22, PairPP 4+4: c=8 ~177 t/s on 2x A770 with Aurex native W4A8)
pwsh tools/server/start_muse_glimmer_2xa770.ps1 `
    -ModelDir <path-to-Muse-Glimmer-1.5-30B-INT4Sym> `
    -DraftDir <path-to-Muse-Glimmer-1.5-30B-assistant> `
    -PpSplit 30,22 -Sessions 8 -DecodeBatch 4

# Unified verification via scripts/verify.py (CLI + Vision + Server + Bench)
python scripts/verify.py run --family muse_glimmer --tier real --model <path-to-Muse-Glimmer-1.5-30B-INT4Sym> `
    --pp-devices 0,1 --pp-split 26,26 --vision
python scripts/verify.py run --family muse_glimmer --tier server --model <path-to-Muse-Glimmer-1.5-30B-INT4Sym> `
    --pp-devices 0,1 --pp-split 30,22 --dflash2-model <path-to-Muse-Glimmer-1.5-30B-assistant> `
    --dflash2-quant int4sym-all --batch 8 --decode-batch-size 4 --skip-parity
```

## Verified Benchmarks (`2× Intel Arc A770 16 GB`, Pure Aurex Native W4A8, Zero oneDNN)

Measured end-to-end on Windows 11 (`PP=2`, `Aila.exe` / `AilaWorker.exe` verified `0` `dnnl` DLL dependencies) using public `Muse-Glimmer-1.5-30B-INT4Sym`, `Muse-Glimmer-1.5-30B-assistant` (`int4sym-all`), and `Muse-Glimmer-1.5-30B-KVQSA-13Global`:

| Workload | Config (`PP=2`) | Result | Notes |
| --- | --- | --- | --- |
| CLI Prefill W4A16 baseline | `26,26`, `AILA_MUSE_W4A8_PREFILL=0`, `max-seq 4096` | `pp2048 = 1,471.25 t/s` (`1,392.0 ms`), `ttft = 1,432.5 ms`, `tg128 = 24.68 t/s` | Pure Aurex W4A16 baseline |
| **CLI Prefill Aurex W4A8 (default)** | `26,26`, `AILA_MUSE_W4A8_PREFILL=1`, `max-seq 4096` | **`pp2048 = 2,468.42 t/s`** (`829.7 ms`, **+67.8% / 1.68×**), **`ttft = 870.2 ms`** (**-39.3%**), `tg128 = 24.69 t/s` | Zero repack, parallel load `7.84 s`, warmup `224.5 ms` |
| **8K Long-Context + KVQSA** | `26,26`, `KVQSA-13Global` (`top_k=256`) | **`pp8192 = 2,714.58 t/s`** (`3,017.8 ms`, stddev `0.15 ms`), `tg64 = 23.11 t/s` | Sparse global attention |
| **50L BF16 ViT-G Vision E2E** | `26,26`, `AILA_MUSE_VISION=1` | 1,852 tensors (`10.25 GB` VRAM), `256×256` -> 81 vision tokens | Exact color + shape recognition |
| **Server `c=1` + DFlash-2** | `30,22`, `int4sym-all`, `AilaServer + AilaWorker` | **`67.82 t/s`** (`220` tok / `3.24 s`, **2.75×** vs non-speculative) | Warm ready `17.2–17.3 s` (36 cached prequant tensors) |
| **Server `c=4` VerifyBatch** | `30,22`, `int4sym-all`, `DecodeBatch=4` | **`87.90 t/s`** (`880` tok / `10.01 s`, `5/5` ok) | Batched target verify + draft |
| **Server `c=8` PairPP `4+4`** | `30,22`, `int4sym-all`, `Sessions=8`, `DecodeBatch=4` | **`176.95 t/s`** (`3,072` tok / `17.36 s`, `8/8` ok) | Exceeds prior oneDNN `s4_ba` peak (`161.12–162.50 t/s`, ~+9%) |

### `--pp-split` Trade-Off (`2x Intel Arc A770`, `52` layers)
- **`30,22`** — decode peak (**`c=1: 67.82 t/s`**, **`c=4: 87.90 t/s`**, **`c=8: 176.95 t/s`** with Aurex native W4A8 + PairPP `4+4`; `69K PP: ~2,502 t/s`); balances Stage 0 against Stage 1 + `lm_head` (`681 MiB`) + `DFlash-2 5L` (`1.46 GiB`).
- **`28,24`** — balanced (`c=4: ~93.7 t/s`, `c=8: ~153.3 t/s`).
- **`26,26`** — prefill peak (**`pp2048: 2,468.4 t/s`**, **`pp8192 + KVQSA top_k=256: 2,714.6 t/s`**; `69K PP: 2,720–2,952 t/s` with `subrows=768`).

## Key Defaults & Flags

- **`AILA_MUSE_W4A8_PREFILL=1`** (`ConfigTier::Test`, default `1`): uses Aurex native W4A8 (`s8 × s4` + fused SwiGLU) ESIMD XMX kernels directly on native INT4Sym weights (zero weight repack, zero oneDNN JIT cold-start spikes); set `0` to fall back to Aurex W4A16.
- **`AILA_DFLASH2_QUANT`** (global default remains `nf4`): pass `--dflash2-quant int4sym-all` (`Q5`) for native `INT4Sym` + W4A8 batched drafting with `fractional_q4` or BF16 drafters.
- **`AILA_MUSE_VERIFY_BATCH=1` + `AILA_MUSE_VERIFY_BATCH_MIN_C=4`**: keeps `c <= 3` on `SpecPingPong` and batches `c >= 4` on `VerifyBatch` (`AILA_MUSE_VB_MAX_CHUNK=12`, i.e., `M=48` at `c=4`).
- **`AILA_MUSE_VB_PAIR_PINGPONG=1` + `AILA_MUSE_VB_PAIR_MIN_GROUP=3`**: overlapped `3+3` (`c=6..7`: `+19.3%`) and `4+4` (`c>=8`: `+44.8%` on `26,26`, `+63.2%` to `162.5 t/s` on `30,22`); `c=4` stays on single `VerifyBatch`.
- **`AILA_PREFILL_SHORT_PRIORITY=1`, `AILA_PREFILL_PREEMPT_SLICE=2304`, `AILA_PREFILL_INTRA_YIELD=1`**: prioritizes short prompts (`<=4096t`) with cooperative `768`-row yielding on PP head stage (`short+54K`: `18.27 s -> 1.58 s` server / `6.21 s` client).
- **`AILA_MUSE_KVQSA_PREFILL_SUBROWS=768`**: raises `69K PP` from `1,975.3 -> 2,952.0 t/s` (`+49.4%`, 3/3 exact `NIAH`) alongside 32-WG 2-phase compaction (`2.36x`).
- **`AILA_DFLASH2_ASYNC_PREQUANT=1`, `AILA_DFLASH2_PREQUANT_THREADS=8`, `AILA_DFLASH2_DISK_CACHE=1`**: FNV-1a-keyed binary prequant cache (`AIDF2PQ1` under `%LOCALAPPDATA%\Aila\df2_cache\`) cuts warm startup from `35.25 s -> 11.04–12.31 s` (`DFlash-2 load_ms = 1.12–1.27 s`).
- **`AILA_MUSE_PRESIZE_ROWS=768`**: pre-sizes runtime/prefill/`verify_logits` buffers at `load()` to eliminate mid-serving resizes and repeated `L0Verify` recompiles.
- **`AILA_PP_SHARED_CTX=1` / `AILA_PP_COPY_ENGINE=0`**: shared SYCL/L0 relay enabled; ordinal-1 Copy Engine DMA remains opt-in (`0`) pending cross-engine barrier isolation.
- **`AILA_MUSE_LM_HEAD_INT4SYM=1` / `AILA_MUSE_SPLITK_EPILOGUE=1`**: INT4Sym untied LM head and fused Split-K epilogue enabled by default.
- **`AILA_MUSE_GLOBAL_KV_INT8=1` paired with `AILA_MUSE_GLOBAL_KV_INT8_DPAS=1`**: Stage 4b INT8 global KV is automatically gated by Stage 6 INT8-XMX prefill DPAS so it is never enabled alone.
- **`AILA_MUSE_RING_PREFILL_INT8=0`**: sliding-window ring INT8 KV remains disabled (closed NO-GO).
- **`AILA_MUSE_VISION=0`**: opt-in `-Vision` enables the 50L BF16 ViT-G tower on Stage 0; Muse uses 1D sequential positions (no MRoPE), so DFlash-2 speculative decoding stays active after vision prefill.

## Build Dependency Note

Full `INT4Sym` / native W4A8 (`s8 × s4`) / `BK=256` / `SplitK` / dual-output GPU execution is powered directly by `Blackwood416/Aurex` (`main`, zero oneDNN dependency).
