# Performance Benchmarks & Harnesses

Active benchmarking tools, shared PowerShell helpers, and microbenchmark sources for **Aila**. For general tuning knobs and methodology, see [`docs/internals/perf-tuning.md`](../docs/internals/perf-tuning.md) and [`docs/models/Qwen4Exp_A770.md`](../docs/models/Qwen4Exp_A770.md).

## Active Performance Tools

| Script / Directory | Purpose |
| :--- | :--- |
| [`tools/bench/prefill-bench.ps1`](../tools/bench/prefill-bench.ps1) | Measures CLI prefill throughput (`tok/s`) across prompt sizes using `Aila.exe` (`-Tokens`, `-Chunk`, `-MaxSeq`). |
| [`tools/bench/decode-bench.ps1`](../tools/bench/decode-bench.ps1) | Measures `Qwen4Exp` decode throughput and per-token latency distributions (`P50`/`P90`, router wait, CPU compute/join, cache hit rate, interval throughput). |
| [`tools/bench/ab_receipt.py`](../tools/bench/ab_receipt.py) | Builds A/B benchmark receipts (per-arm medians, `p10`/`p90`, pair win counts, and A/A noise floor) from JSON runner logs or result files. |
| [`tools/bench/multigpu_stress_bench.py`](../tools/bench/multigpu_stress_bench.py) | Runs multi-GPU `PP`/`DP`/`PD` stress benchmarks for `AilaServer` (resource stability, long-context prefill/decode ladder, idle prefix cache retention, and 4-way concurrent mixed load). |
| [`perf/shared-session-bench.ps1`](shared-session-bench.ps1) | Runs the `AilaQwen3SchedulerTests` shared-session benchmark on the active `oneapi-2026.2` stack and records source/model provenance. |
| [`scripts/verify.py`](../scripts/verify.py) | Unified cross-platform real-model & GPU verification runner (`--tier fast|real|server|bench|all`) |
| [`perf/qwen4exp/`](qwen4exp/) | C++ microbenchmark sources, prompt fixtures, and profiles for `Qwen4Exp` GDN, HC, MoE, and arena DMA kernels. |

## Shared Helpers & Active Parity Utilities

- [`tools/common/ToolchainEnv.ps1`](../tools/common/ToolchainEnv.ps1): Shared PowerShell module for MSVC (`Import-AilaMsvcEnvironment`) and oneAPI (`Import-AilaOneApiEnvironment`) environment setup.
- [`perf/PerfCommon.ps1`](PerfCommon.ps1): Shared PowerShell helpers for repository root resolution, `oneapi-stacks.json` environment configuration, build metadata validation, and benchmark log parsing (tested by [`tests/perf/PerfCommonTests.ps1`](../tests/perf/PerfCommonTests.ps1)).
- [`perf/oneapi-stacks.json`](oneapi-stacks.json) & [`perf/presets.json`](presets.json): Active stack definitions (`oneapi-2026.1`, `oneapi-2026.2`) and benchmark presets.
- [`perf/compare-token-traces.ps1`](compare-token-traces.ps1) & [`perf/refactor-legacy-check.ps1`](refactor-legacy-check.ps1): Offline token-trace comparator and two-build parity checker on `oneapi-2026.2`.

> Retired **oneAPI 2025.3** comparison/regression scripts (`bench.ps1`, `smoke.ps1`, `regress.ps1`, `compare_accuracy.ps1`, `compare_oneapi.ps1`, `verify_oneapi_build.ps1`) have been removed following the migration to `IntelLLVM >= 2026.1` (still accessible in git history if needed). Active builds remain rooted at [`build.ps1`](../build.ps1).
