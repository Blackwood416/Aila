# Performance Tuning Guide

## Benchmark Quick Start

### Windows (PowerShell)

```powershell
# Fast GPU iteration build (DG2 AOT + -fno-sycl-rdc + per_source)
pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT

# Release / benchmark build (DG2 AOT + -fno-sycl-rdc + per_kernel)
pwsh -NoProfile -File build.ps1 -BuildDir build-dg2 -Profile Release

# Standalone CLI benchmark
.\build-dg2\Aila.exe -m "<model>" --bench --bench-pp 2048 --bench-tg 512 --bench-iters 3 --bench-warmup 1
```

### Linux (CMake Presets)

See [Linux-A770.md](../getting-started/Linux-A770.md) for toolchain prerequisites and `sycl-ls` device discovery.

```bash
# Fast GPU iteration build (DG2 AOT + -fno-sycl-rdc + per_source -> build-dg2/)
cmake --preset linux-dev-aot
cmake --build --preset linux-dev-aot --target Aila AilaWorker --parallel "$(nproc)"

# Release / benchmark build (DG2 AOT + -fno-sycl-rdc + per_kernel -> build-dg2-release/)
cmake --preset linux-release
cmake --build --preset linux-release --target Aila AilaWorker --parallel "$(nproc)"

# Standalone CLI benchmark (match A770 index from `sycl-ls`)
ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build-dg2-release/Aila \
    -m "<model>" --bench --bench-pp 2048 --bench-tg 512 --bench-iters 3 --bench-warmup 1
```

For multi-run HTTP server baseline aggregation, use `tools/server/service_benchmark.py` and `tools/server/service_baseline.py` (ensure `--reuse-sessions` matches your cold reference and check that no stray `aila-server.json` sits beside `AilaServer.exe`). For multi-GPU stress testing, use `tools/bench/multigpu_stress_bench.py` (see [multi-gpu.md](../serving/multi-gpu.md)).

## Key Metrics

| Metric | Description |
|--------|-------------|
| **pp** (prefill) | Prompt processing throughput in tok/s |
| **tg** (decode) | Token generation throughput in tok/s |
| **ttft** | Time to first token (~prefill time + one decode step) |
| **tpot** | Time per output token during streaming decode |
| **stddev** | Standard deviation across benchmark iterations |

## Profiling vs Real Decode

Built-in stage profilers insert host/device synchronization (`ctx.synchronize()` or stage waits) between pipeline stages, serializing the async GPU pipeline and disabling Level Zero / Aurex Decode Graph capture on graph-backed backends.

- **Profiled decode time is ~2.5× slower** than real decode.
- **Profiled prefill time is ~1.3× slower** than real prefill.
- Use profiling only for relative stage comparisons, never for headline numbers.

### Qwen3 / Qwen3.5 Profiling

```powershell
# PowerShell: Qwen3.5 decode profile
$env:AILA_PROFILE_Q35_DECODE = '1'
$env:AILA_PROFILE_Q35_DECODE_EVERY = '4'
.\build-dg2\Aila.exe -m "<model>" --bench --bench-pp 2048 --bench-tg 32 --bench-iters 1 --bench-warmup 0

# PowerShell: Qwen3.5 prefill profile
$env:AILA_PROFILE_Q35_PREFILL = '1'
$env:AILA_PROFILE_Q35_PREFILL_EVERY = '1'
.\build-dg2\Aila.exe -m "<model>" --bench --bench-pp 2048 --bench-tg 1 --bench-iters 1 --bench-warmup 0
```

```bash
# Linux: Qwen3.5 decode profile (use AILA_PROFILE_Q3_DECODE / AILA_PROFILE_Q3_PREFILL for Qwen3)
ONEAPI_DEVICE_SELECTOR=level_zero:0 AILA_PROFILE_Q35_DECODE=1 AILA_PROFILE_Q35_DECODE_EVERY=4 \
    ./build-dg2-release/Aila -m "<model>" --bench --bench-pp 2048 --bench-tg 32 --bench-iters 1 --bench-warmup 0
```

### Qwen4Exp, MuseGlimmer, and MistralLarge5 Profiling

```bash
# Qwen4Exp (BNB NF4 or MLX4): per-forward summary (+ optional per-stage sync breakdown)
ONEAPI_DEVICE_SELECTOR=level_zero:0 AILA_PROFILE_Q4E_DECODE=1 AILA_PROFILE_Q4E_STAGES=1 \
    ./build-dg2-release/Aila -m "<qwen4exp-model>" --bench --bench-pp 2048 --bench-tg 32 --bench-iters 1 --bench-warmup 0

# MuseGlimmer (MLX4): per-forward stage timing (embed, d2h, cpu_mlp, copy_wait, slot_wait, lmhead)
ONEAPI_DEVICE_SELECTOR=level_zero:0 AILA_MG_PROFILE=1 \
    ./build-dg2-release/Aila -m "<muse-glimmer-model>" --bench --bench-pp 2048 --bench-tg 32 --bench-iters 1 --bench-warmup 0

# MistralLarge5 / NemoChonk (MLX MXFP4): 1=summary, 2=detailed synchronized per-stage prefill breakdown
ONEAPI_DEVICE_SELECTOR=level_zero:0 AILA_ML5_PROFILE=1 \
    ./build-dg2-release/Aila -m "<mistral-large5-model>" --bench --bench-pp 2048 --bench-tg 32 --bench-iters 1 --bench-warmup 0
```

## Key Environment Variables

See [Environment_Variables.md](Environment_Variables.md) for the authoritative registry (`Explicit Env > CLI/Server Flag > Code Default` for backend knobs registered in `ExecutionPolicy`).

### General, Qwen3 & Qwen3.5

| Variable | Default | Description |
|----------|---------|-------------|
| `AILA_Q3_DECODE_GRAPH` | `1` | Native Aurex Level Zero decode graph for `Qwen3Backend` (disabled for quantized KV, window/sink, LoRA, profiling) |
| `AILA_Q35_DECODE_GRAPH` | `1` | Native Aurex Level Zero decode graph for `Qwen35HybridBackend` (disabled for quantized KV, window/sink, LoRA, multimodal/MRoPE, host-grouped linear) |
| `AILA_BNB4_FUSED_PREFILL` | `-1` (auto) | NF4 prefill GEMM dispatch (`-1` auto, `1` fused NF4, `0` dequant + Aurex GEMM) |
| `AILA_Q35_PREFILL_XMX` | `0` (`false`) | Qwen3.5 dense-NF4 XMX prefill (defaults to `false` unless explicitly set; `0` uses dequant + Aurex `gemm_bf16`, `1` forces fused NF4 GEMM) |
| `AILA_BF16_GEMV` | `1` | Enable Aurex BF16 GEMV for single/multi-row decode |
| `AILA_ATTN_DECODE_ROWS` | `1` | Multi-row `head_dim=256` batched decode attention (`0` forces per-row) |
| `AILA_ATTN_DECODE_WG` | `512` | Phase-2 softmax/V work-group size |
| `AILA_ATTN_DECODE_WINDOW` | `0` | Sliding window attention length (`> 0` disables Decode Graph) |
| `AILA_LOG_LEVEL` | `info` | Log verbosity (`verbose`/`debug`/`info`/`warning`/`error`) |
| `SYCL_CACHE_PERSISTENT` | `0` | Kept disabled by default (`sycl9.dll` crash on Windows oneAPI 2026.2 when `1`); use `-Profile Dev-AOT` or `linux-dev-aot` instead |

### Qwen4Exp, MuseGlimmer & MistralLarge5 (MoE / MLX Offload)

| Variable | Default | Description |
|----------|---------|-------------|
| `AILA_VRAM_RESERVE_MB` | `1050` (`Qwen4Exp`), `1400` (`MuseGlimmer`), `950` (`MistralLarge5`) | Global VRAM headroom reserve (MiB) before auto-sizing GPU expert cache slots or GPU vs CPU-split MLP layers (auto-raised on `Qwen4Exp`/`MuseGlimmer` when `--dflash2-model` is active) |
| `AILA_CPU_THREADS` | `clamp(cores / 2, 1, 8)` (`Qwen4Exp`), `min(16, PhysicalCoreCount)` (`MuseGlimmer`), `clamp(cores - 2, 1, 16)` (`MistralLarge5`) | Global CPU worker thread count for cold-expert overlap and AVX2 Q8-g64 CPU MLP offload (`<= 0` falls back to each backend's default, e.g. `min(16, PhysicalCoreCount)` on `MuseGlimmer`) |
| `AILA_PREFILL_CHUNK` | `8192` (`Qwen4Exp`), `512` (`MuseGlimmer`), `1024` (`MistralLarge5`) | Global prompt prefill chunk size in tokens (`<= 0` falls back to the backend default) |
| `AILA_Q4E_L0_DECODE` | `1` | Single-queue native Level Zero decode replay on `Qwen4Exp` (dense & sparse QSA, BNB NF4 & MLX4) |
| `AILA_PROFILE_Q4E_DECODE` | `0` | Per-forward `[Q4E Adaptive Profile]` timing and cache/DMA summary (combine with `AILA_PROFILE_Q4E_STAGES=1` for synchronized per-stage timings) |
| `AILA_MG_L0_GRAPH` | `1` | Segmented Level Zero decode graph on `MuseGlimmer` (`muse_glimmer_mlx4`) |
| `AILA_MG_PROFILE` | `0` | Per-forward timing breakdown in `MuseGlimmerBackend::Forward` |
| `AILA_ML5_L0_DECODE` | `1` | Native Level Zero decode graph on `MistralLarge5` / NemoChonk (`mistral_large5_mxfp4`) |
| `AILA_ML5_MAX_SWAPS` | `4` | Maximum adaptive expert cache swaps per adaptive swap interval (`0` disables) |
| `AILA_ML5_PROFILE` | `0` | `MistralLarge5` profiling verbosity (`0` off, `1` summary, `2` detailed synchronized per-stage prefill breakdown) |

## Benchmark Methodology

1. **Always warm up**: The first iteration includes cold GPU clocks and JIT/graph compilation.
2. **Use 3+ iterations**: Average across runs to smooth thermal and driver variance.
3. **Close background GPU workloads**: Browsers, video decode, and overlays contend for GPU time.
4. **Prevent thermal throttling**: Allow short cool-downs between sustained sweeps.
5. **Separate profiling from benchmarking**: Never report synchronized profile timings as real throughput.
