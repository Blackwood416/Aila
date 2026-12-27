# Performance Tuning Guide

## Benchmark Quick Start

```powershell
# Fast GPU iteration build (DG2 AOT + -fno-sycl-rdc + per_source)
pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT

# Release / benchmark build (DG2 AOT + -fno-sycl-rdc + per_kernel)
pwsh -NoProfile -File build.ps1 -BuildDir build-dg2 -Profile Release

# Standalone CLI benchmark
.\build-dg2\Aila.exe -m "<model>" --bench --bench-pp 2048 --bench-tg 512 --bench-iters 3 --bench-warmup 1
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

The built-in profiler (`AILA_PROFILE_Q35_DECODE=1`) inserts `ctx.synchronize()` after each pipeline stage, serializing the async GPU pipeline and disabling Aurex Decode Graph capture.

- **Profiled decode time is ~2.5× slower** than real decode.
- **Profiled prefill time is ~1.3× slower** than real prefill.
- Use profiling only for relative stage comparisons, never for headline numbers.

```powershell
# Decode profile
$env:AILA_PROFILE_Q35_DECODE = '1'
$env:AILA_PROFILE_Q35_DECODE_EVERY = '4'
.\build-dg2\Aila.exe -m "<model>" --bench --bench-pp 2048 --bench-tg 32 --bench-iters 1 --bench-warmup 0

# Prefill profile
$env:AILA_PROFILE_Q35_PREFILL = '1'
$env:AILA_PROFILE_Q35_PREFILL_EVERY = '1'
.\build-dg2\Aila.exe -m "<model>" --bench --bench-pp 2048 --bench-tg 1 --bench-iters 1 --bench-warmup 0
```

## Key Environment Variables

See [Environment_Variables.md](Environment_Variables.md) for the authoritative registry (`Explicit Env > CLI/Server Flag > Code Default` for backend knobs registered in `ExecutionPolicy`).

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
| `SYCL_CACHE_PERSISTENT` | `0` | Kept disabled by default (`sycl9.dll` crash on Windows oneAPI 2026.2 when `1`); use `-Profile Dev-AOT` instead |

## Benchmark Methodology

1. **Always warm up**: The first iteration includes cold GPU clocks and JIT/graph compilation.
2. **Use 3+ iterations**: Average across runs to smooth thermal and driver variance.
3. **Close background GPU workloads**: Browsers, video decode, and overlays contend for GPU time.
4. **Prevent thermal throttling**: Allow short cool-downs between sustained sweeps.
5. **Separate profiling from benchmarking**: Never report synchronized profile timings as real throughput.
