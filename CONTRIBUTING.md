# Contributing to Aila

Thank you for your interest in contributing to **Aila**!

## Repository Layout & Cross-Repo Workflow

Aila integrates [**Aurex**](https://github.com/Blackwood416/Aurex) (`Aurex::aurex`) via CMake `add_subdirectory` (`../Aurex` by default, override with `-DAILA_AUREX_DIR=<path>`).

- If your change only touches Aila (CLI, Server, WebUI, TUI, Scheduler, Session, model loaders), open a PR against `Blackwood416/Aila`.
- If your change modifies Aurex kernels or public headers (`include/aurex/`), open matching PRs in `Blackwood416/Aurex` and `Blackwood416/Aila` and note the required Aurex commit/PR in the Aila PR description.

## Prerequisites

- **Hardware**: Intel Arc A770 / DG2 GPU for GPU kernel & model tests (CPU/Fake Server suites run without a GPU).
- **Windows x64**: Visual Studio 2022/Build Tools (MSVC), Intel oneAPI Base Toolkit 2026.2+, Level Zero SDK 1.33.1+, CMake >= 3.24, Ninja, Python >= 3.10, Node.js >= 22 (for `webui`/`portable`/`all` suites), PowerShell 7 (`pwsh`).
- **Linux x64**: Intel oneAPI Base Toolkit 2026.2+ (`icx`/`icpx`), Level Zero loader & headers, GCC/Clang (for `AilaServer`), CMake >= 3.24, Ninja, Python >= 3.10, Node.js >= 22 (for `webui`/`portable`/`all` suites).

## Quick Build & Pre-PR Verification Gates

### Windows (PowerShell 7 / `chcp 65001`)
```powershell
# 1. Build Worker, CLI, and test targets (fast DG2 AOT iteration)
pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT

# 2. Build HTTP/SSE Server (reusing worker build_info.json)
pwsh -NoProfile -File tools/server/build.ps1 -WorkerBuildDir build-aot -BuildRoot build-server

# 3. Fast CPU & ABI verification gate (runs without GPU)
ctest --test-dir build-aot -L "cpu|abi" --output-on-failure
ctest --test-dir build-server -C Release --output-on-failure
python tests/server/socket_tests.py --server build-server/AilaServer.exe --worker build-aot/AilaFakeInferenceWorker.exe --mode fake --output tmp/server-sockets-fake
```

For `Qwen4Exp` or GPU kernel changes, also run the relevant GPU unit tests (never disable warmup during real-model validation unless specifically diagnosing warmup itself):
```powershell
python scripts/verify.py run --family qwen4_exp --build-dir build-aot --tier fast
```

### Linux
```bash
# 1. Load Intel oneAPI environment and configure/build core worker (DG2 AOT)
source /opt/intel/oneapi/setvars.sh
cmake --preset linux-dev-aot
cmake --build --preset linux-dev-aot

# 2. Bootstrap server dependencies (first time only) and build AilaServer
bash tools/server/dependencies-linux.sh
bash tools/server/build-linux.sh build-dg2 build-server

# 3. Verify server CTest + fake-worker HTTP/SSE suite
ctest --test-dir build-server --output-on-failure
python3 tests/server/socket_tests.py --server build-server/AilaServer --worker build-server/AilaFakeInferenceWorker --mode fake --output tmp/server-sockets-fake
```

> Tip: `python scripts/aila.py build --profile dev-aot --with-server` wraps both Windows and Linux build steps (and `python3 scripts/aila.py build --server-only --server-dir build-server --deps-dir <prefix>` builds host-only `AilaServer` on Linux without requiring a SYCL worker build). Before opening a PR, run `python scripts/aila.py test --suite <suite>` (matching `.github/workflows/ci.yml` and `.github/workflows/a770-stitch-verify.yml`):
> - `python` — Python tool unit tests (including `scripts/test_check_include_graph.py`, which enforces acyclic C++ module boundaries on the live repository)
> - `cmake-scripts` — CMake script tests
> - `webui` — Node.js WebUI unit tests (requires Node.js 22+ / `node` in `PATH`)
> - `webui-browser` — Headless Chromium WebUI accessibility tests (requires Python `playwright` and system Chrome/Chromium or `python -m playwright install chromium`; intentionally excluded from `portable` and `all`)
> - `portable` — Zero-build portable suite: `python` + `cmake-scripts` + `webui` (runs on a fresh checkout without any compiled build directory; requires `node`)
> - `cpu` — Worker CPU CTest (`ctest -L cpu -LE gpu` on all operating systems)
> - `server` — Full `AilaServer` CTest suite
> - `socket-fake` — Fake-worker HTTP/SSE socket suite
> - `server-all` — `server` + `socket-fake` (requires a compiled `build-server` directory)
> - `gpu-smoke` — Lightweight GPU kernel smoke CTest suite (`ctest -L gpu_smoke --output-on-failure --no-tests=error`; matches the `win-gpu-smoke` CMake preset)
> - `qwen4exp` — Worker `qwen4_exp` CTest suite
> - `all` — `python` + `cmake-scripts` + `webui` + `cpu` + `server` + `socket-fake` (runs `webui` and fails without `node`; pass `--build-dir` / `--server-dir` to override directories)
>
> Direct `cmake --preset win-*` invocations require a shell with oneAPI + MSVC already initialized; on Windows prefer `build.ps1` or `scripts/aila.py`.

## Engineering & Documentation Standards

1. **Zero Dead-Experiment Retention**: Remove experimental branches, temporary debug scripts, and superseded toggles before opening a PR.
2. **Environment Variables**: Document any new public or operational `AILA_*` environment variable in [`docs/internals/Environment_Variables.md`](docs/internals/Environment_Variables.md) and prefer `aila::env::*` (`src/base/EnvUtils.hpp`) over raw `std::getenv`.
3. **Keep Docs in Sync**: Technical docs under `docs/` are maintained in English. User-facing CLI flags, endpoints, or features should update `README.md` (and `README_zh.md` when applicable) plus relevant docs indexed in [`docs/README.md`](docs/README.md).
4. **Clean Commits & Focused Scope**: Keep PRs focused on one logical fix or feature; never commit local model paths, temporary files, or build directories.
