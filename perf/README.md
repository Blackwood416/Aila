# Performance Benchmarks & Harnesses

Active benchmarking tools, shared PowerShell helpers, microbenchmark sources, and archived legacy scripts for **Aila**. For general tuning knobs and methodology, see [`docs/perf-tuning.md`](../docs/perf-tuning.md) and [`docs/Qwen4Exp_A770.md`](../docs/Qwen4Exp_A770.md).

## Active Performance Tools

| Script / Directory | Purpose |
| :--- | :--- |
| [`tools/prefill-bench.ps1`](../tools/prefill-bench.ps1) | Measures CLI prefill throughput (`tok/s`) across prompt sizes using `Aila.exe` (`-Tokens`, `-Chunk`, `-MaxSeq`). |
| [`tools/decode-bench.ps1`](../tools/decode-bench.ps1) | Measures `Qwen4Exp` decode throughput and per-token latency distributions (`P50`/`P90`, router wait, CPU compute/join, cache hit rate, interval throughput). |
| [`perf/shared-session-bench.ps1`](shared-session-bench.ps1) | Runs the `AilaQwen3SchedulerTests` shared-session benchmark on the active `oneapi-2026.2` stack and records source/model provenance. |
| [`tools/verify-q4e.ps1`](../tools/verify-q4e.ps1) | Unified 3-tier verification entry point (`-Tier fast|ctest|real`) for `Qwen4Exp` builds, CTest suites, real-model tolerance, and 8K prefill/decode checks. |
| [`perf/qwen4exp/`](qwen4exp/) | C++ microbenchmark sources, prompt fixtures, and profiles for `Qwen4Exp` GDN, HC, MoE, and arena DMA kernels. |

## Shared Helpers & Active Parity Utilities

- [`perf/PerfCommon.ps1`](PerfCommon.ps1): Shared PowerShell helpers for repository root resolution, `oneapi-stacks.json` environment configuration, build metadata validation, and benchmark log parsing.
- [`perf/oneapi-stacks.json`](oneapi-stacks.json), [`perf/presets.json`](presets.json), [`perf/oneapi-regression-cases.json`](oneapi-regression-cases.json): Stack definitions, benchmark presets, and regression case manifests.
- [`perf/compare-token-traces.ps1`](compare-token-traces.ps1) & [`perf/refactor-legacy-check.ps1`](refactor-legacy-check.ps1): Offline token-trace comparator and two-build parity checker on `oneapi-2026.2`.

## Archived Legacy Scripts (`perf/legacy/`)

The `perf/legacy/` directory contains six retired **oneAPI 2025.3** comparison and gating scripts moved out of the repository root after the repository migrated to `oneapi-2026.2` (see root [`build.ps1`](../build.ps1)):

- `perf/legacy/bench.ps1`
- `perf/legacy/regress.ps1`
- `perf/legacy/smoke.ps1`
- `perf/legacy/compare_accuracy.ps1`
- `perf/legacy/compare_oneapi.ps1`
- `perf/legacy/verify_oneapi_build.ps1`

These scripts are **archived** and are not part of the active `oneapi-2026.2` workflow; they are retained under `perf/legacy/` to preserve git history and existing unit test coverage in [`tests/perf/PerfCommonTests.ps1`](../tests/perf/PerfCommonTests.ps1). Active builds remain rooted at `build.ps1`.
