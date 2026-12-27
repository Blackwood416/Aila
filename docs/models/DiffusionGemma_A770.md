# DiffusionGemma-26B-A4B on Intel Arc A770

Aila supports **DiffusionGemma-26B-A4B (BNB NF4)** block-diffusion text and vision inference on Intel Arc A770 (DG2, 16 GB VRAM).

## Build & Run

Build with DG2 AOT enabled:

```powershell
pwsh -NoProfile -File build.ps1 -BuildDir build-dg2 -Profile Release
```

Run a fixed 25-step diffusion generation (init warmup runs a dummy 256-token pass by default; set `AILA_INIT_WARMUP=0` only for cold-start measurements):

```powershell
$env:AILA_DIFFUSION_STEPS = "25"
# Opt-in GPU MoE and GPU Gumbel sampling (both default to 0 / false)
$env:AILA_DG_MOE_GPU = "1"
$env:AILA_DG_GPU_SAMPLING = "1"
# Optional: disable early stopping for fixed 25-step benchmarks
# $env:AILA_DG_CONFIDENCE_THRESHOLD = "0"

$request = '{"messages":[{"role":"user","content":"List 3 advantages of discrete diffusion language models."}]}'
$request | .\build-dg2\Aila.exe -m $ModelDir `
  --max-tokens 256 --messages-json - --seed 42 --no-stream --log-level info
```

For `AilaServer`, `--backend diffusion_gemma_nf4` is single-GPU only (multi-GPU PP/DP/PD flags are rejected). Unless `AILA_DG_RELEASE_VISION=1` is set, vision image inputs are accepted on `/v1/chat/completions`.

## Active Environment Variables

See [Environment_Variables.md](../internals/Environment_Variables.md) for the complete registry:

- `AILA_DIFFUSION_STEPS` — Number of denoising steps per canvas (default `25`).
- `AILA_DG_CONFIDENCE_THRESHOLD` — Early-stopping confidence threshold (`0` disables).
- `AILA_DG_RELEASE_VISION` — Release vision encoder VRAM after load (`1` disables multimodal inputs).
- `AILA_DG_MOE_GPU` / `AILA_DG_MOE_BATCHED` — GPU-resident / batched MoE execution controls (`AILA_DG_MOE_GPU` is opt-in, default `0` (`false`); `AILA_DG_MOE_BATCHED` defaults to `1`).
- `AILA_DG_GPU_SAMPLING` — Opt-in pure GPU Philox4x32 Gumbel sampling (default `0` (`false`)).
- `AILA_DG_WARMUP_CANVAS` / `AILA_DG_WARMUP_PASSES` — Init warmup configuration.
- `AILA_PROFILE_DG` — Stage timing profiler (adds synchronization; do not use for headline numbers).

## Performance Summary (Arc A770 16 GB, 25 steps)

Production path (with `AILA_DG_MOE_GPU=1` and `AILA_DG_GPU_SAMPLING=1`) uses XMX Joint Matrix (`dpasw`) dense NF4 GEMM (`BM=64, BN=64`, 32-bit packed weight loads, 128-bit SIMD vectorization), single-launch grouped MoE with GPU-resident accumulation, parallel cached routing, and pure GPU Gumbel sampling:

| Stage | Median 25-step wall time | Speedup vs Baseline |
|---|---:|---:|
| BK128 baseline | `329.87 s` | `1.00×` |
| BK64 tiled | `258.55 s` | `1.28×` |
| XMX Joint Matrix dense | `59.12 s` | `5.58×` |
| Single-launch grouped MoE | `42.94 s` | `7.69×` |
| GPU-resident MoE + cached router | `37.59 s` | `8.78×` |
| Pure GPU Gumbel + soft-embed opt | `33.75 s` | `9.78×` |
| **VTune tiling + 128-bit SIMD (current)** | **`30.48 s`** | **`10.82×`** |

- Runtime memory: `14,949.6 MiB` steady / `14,959.1 MiB` peak, **0 dynamic USM allocations** per step.
- Single decoder step: `~0.68 s/step` (`decoder_submit ~540 ms`, `gumbel_gpu ~13 ms`, `host_total ~0.45 ms`).
- Key operator speedups: NF4 GEMM `10–22.5×`, grouped MoE `66–177×` vs oneDNN, soft-embedding GEMM `1.88×`, softmax `142.5×`.

## Verification

```powershell
ctest --test-dir build-dg2 --output-on-failure -R AilaDiffusionGemma
```

## Known Constraints

- Synchronized profiling / tensor dump paths can destabilize the Windows A770 Level Zero driver (`UR_RESULT_ERROR_DEVICE_LOST`); keep both off in production runs.
- Multi-GPU `PP` / `DP` / `PD` modes are not supported for `diffusion_gemma_nf4`.
