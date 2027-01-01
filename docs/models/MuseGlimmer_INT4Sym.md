# Muse-Glimmer-1.5-30B INT4Sym on Dual Intel Arc A770 (PP=2)

This guide covers running **Muse-Glimmer-1.5-30B** in `aila_int4sym` / `bnb_nf4` format (`muse_glimmer_nf4` backend, `MuseGlimmerBnb4Backend`) with **2× Intel Arc A770 (16 GB VRAM each)** using pipeline parallelism (`PP=2`), optional oneDNN `s4_ba` W4A8 prefill, **DFlash-2** speculative decoding (batched draft + branching trees), paired **INT8 global KV + XMX prefill**, optional **KVQSA-13Global** sparse attention, and opt-in **50-layer BF16 ViT-G Vision**.

For the single-GPU MLX 4-bit backend (`muse_glimmer_mlx4`), see [MuseGlimmer_A770.md](MuseGlimmer_A770.md).

## Architecture Overview

| Component | Module | Notes |
| --- | --- | --- |
| Dense 52L INT4Sym/NF4 backend | `src/models/muse_glimmer/MuseGlimmerBnb4Backend.hpp` / `.cpp` | Centered RMSNorm, sliding window `2048` + 13 NoPE global layers, gated GQA, untied LM head |
| Level Zero decode/verify/batch graphs | `src/models/muse_glimmer/MuseGlimmerL0Decode.cpp` | `L0DecodePlan`, `L0VerifyPlan` (`M=2..16`), `L0BatchPlan` |
| Dedicated Bnb4 L0 ops | `src/ops/muse_glimmer/MuseGlimmerBnb4L0Ops.hpp` / `.cpp` | Kept separate from upstream MLX4 `MuseGlimmerL0Ops` |
| Optional oneDNN `s4_ba` prefill | `src/models/muse_glimmer/MuseGlimmerOneDnnPrefill.hpp` / `.cpp` | Build-gated via `-DAILA_ENABLE_ONEDNN_PREFILL=ON` (default `OFF`) |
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
    -Context 65536 -KvQsa -KvQsaDir <path-to-Muse-Glimmer-1.5-30B-KVQSA-13Global> -KvQsaTopK 512
```

## Key Defaults & Flags

- **`AILA_ENABLE_ONEDNN_PREFILL`** (CMake, default `OFF`): keeps CI builds without oneDNN green; enable explicitly when Intel oneDNN is installed.
- **`AILA_DFLASH2_QUANT`** (global default remains `nf4`): pass `--dflash2-quant int4sym-all` (`Q5`) for `INT4Sym` + `s4_ba` drafting with `fractional_q4` or BF16 drafters.
- **`AILA_MUSE_ONEDNN_TAIL_MIN_M=384`**: routes uncached odd small prefill tails below `M=384` to Aurex AOT kernels to avoid cold oneDNN JIT spikes (`0` disables).
- **`AILA_MUSE_VERIFY_BATCH=1` + `AILA_MUSE_VERIFY_BATCH_MIN_C=3`**: keeps `c <= 2` on SpecPP+Tree and batches `c >= 3` on `VerifyBatch`+Tree.
- **`AILA_PP_SHARED_CTX=1` / `AILA_PP_COPY_ENGINE=0`**: shared SYCL/L0 relay enabled; ordinal-1 Copy Engine DMA remains opt-in (`0`) pending cross-engine barrier isolation.
- **`AILA_MUSE_LM_HEAD_INT4SYM=1` / `AILA_MUSE_SPLITK_EPILOGUE=1`**: INT4Sym untied LM head and fused Split-K epilogue enabled by default.
- **`AILA_MUSE_GLOBAL_KV_INT8=1` paired with `AILA_MUSE_GLOBAL_KV_INT8_DPAS=1`**: Stage 4b INT8 global KV is automatically gated by Stage 6 INT8-XMX prefill DPAS so it is never enabled alone.
- **`AILA_MUSE_RING_PREFILL_INT8=0`**: sliding-window ring INT8 KV remains disabled (closed NO-GO).
- **`AILA_MUSE_VISION=0`**: opt-in `-Vision` enables the 50L BF16 ViT-G tower on Stage 0; Muse uses 1D sequential positions (no MRoPE), so DFlash-2 speculative decoding stays active after vision prefill.

## Build Dependency Note

Full `INT4Sym` / `s4_ba` / `BK=256` / `SplitK` / dual-output GPU execution requires the matching `Blackwood416/Aurex` PRs (W8A16 wide-I8 GEMV, INT4Sym/NF4 ESIMD GEMV/XMX GEMM, BK=256/SplitK/dual-output fused epilogues, and native `s4` `format_tag::ba` support).
