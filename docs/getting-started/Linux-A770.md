# Linux Guide (Intel Arc A770 x64)

Build and run both the standalone `Aila` CLI and the native `AilaServer` HTTP/SSE server on Linux x64 with Intel Arc A770 (DG2).

## Prerequisites

Tested on CachyOS / Arch Linux with IntelLLVM 2026.2.1 (`icx` and `icpx` on `PATH`), Intel compute runtime, Level Zero headers and loader, oneTBB, CMake, and Ninja. For `AilaServer`, also install system `jsoncpp`, `zlib`, and `libuuid`. Clone `Aurex` as a sibling directory alongside `Aila`.

## 1. Build Standalone CLI & Worker (DG2 AOT)

Set `AILA_LEVEL_ZERO_ROOT` to the prefix containing `include/level_zero/ze_api.h` if headers are outside standard system include paths.

```bash
cmake -S . -B build-dg2 -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=icpx -DCMAKE_C_COMPILER=icx \
    -DAILA_SYCL_AOT_DG2=ON -DAILA_SYCL_NO_RDC=ON \
    -DAILA_SYCL_DEVICE_CODE_SPLIT=per_source
cmake --build build-dg2 --target Aila AilaWorker --parallel 2
sycl-ls
```

Match the A770 device name to its Level Zero index in `sycl-ls` (e.g., `level_zero:1`):

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:1 build-dg2/Aila \
    --model /path/to/Qwen4-35B-A3B-BNB-NF4 \
    --max-seq 4096
```

### Linux Memory, CPU Pinning & Sysman Notes

- **Expert arena**: Uses SYCL host allocations by default. Optional explicit 2 MiB huge pages use Linux `hugetlb` and require a pre-reserved pool.
- **PLE N-gram table**: Keep file-backed on RAM-constrained hosts; Linux batches page prefetch via `process_madvise` / `madvise(MADV_WILLNEED)` (`AILA_Q4E_PLE_PREFETCH=1`). Cross-process `--ple-host-ram` SHM deduplication is currently Windows-only.
- **Hybrid CPU pinning**: On P+E CPUs, `CpuTilePool` discovers physical cores, prioritizes P-cores, and pins host decode/PLE/worker/tile threads via `pthread_setaffinity_np` (`AILA_Q4E_CPU_POOL_PIN=1`).
- **Live VRAM budget**: `AILA_Q4E_DXGI_BUDGET=1` and `AILA_Q4E_AUTO_DECODE_TRIM=1` use Level Zero Sysman (`zesMemoryGetState` via `libze_loader.so.1`). On legacy `i915`, unprivileged processes may have free-VRAM counters hidden (requiring `CAP_PERFMON`/`CAP_SYS_ADMIN` or switching to `xe`); Aila fails closed and falls back to static VRAM reservation.

### DFlash 2 Speculative Decoding (CLI)

Supports text-only greedy (`--greedy`) and lossless speculative sampling (`--sample` / `--temperature`) with multi-turn snapshots (online `nf4` quantization and host-mmap codebooks by default; built-in MTP is disabled so `MTP = 0.0 MB`):

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:1 build-dg2/Aila \
    --model /path/to/Qwen4-35B-A3B-BNB-NF4 \
    --dflash2-model /path/to/Qwen4-35B-A3B-Dflash2 \
    --max-seq 8192 --greedy
```

## 2. Build & Run Native HTTP/SSE Server (`AilaServer`)

`AilaServer` runs the model in an isolated `AilaWorker` process over three inherited POSIX pipes and links no SYCL or Level Zero libraries.

1. Build pinned Drogon 1.9.11 and Trantor 1.5.24 dependencies once:

```bash
tools/server/dependencies-linux.sh
```

2. With Intel oneAPI sourced and an existing worker build directory (e.g., `build-dg2`), build `AilaWorker` and `AilaServer` with matching build identities:

```bash
tools/server/build-linux.sh build-dg2
```

3. Launch the server:

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:1 build-server/AilaServer \
    --model /path/to/Qwen4-35B-A3B-BNB-NF4 \
    --worker build-dg2/AilaWorker \
    --model-id aila-qwen4 --port 8081 --context 131072 --mtp
```

`GET /v1/models` returns `503` while loading and `200` when ready. The Unified Console WebUI is served at `http://127.0.0.1:8081/`; pass `--tui` (or `AilaServer top http://127.0.0.1:8081`) for the terminal monitor.

### systemd User Service

Set `AILA_SERVER_EXIT_ON_WORKER_FAULT=1` so `AilaServer` exits with code `3` on Worker faults for automatic restart. Copy `tools/server/aila.service` to `~/.config/systemd/user/aila.service`, adjust paths, and enable it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now aila.service
journalctl --user -u aila.service -f
```

See [Qwen4Exp_A770.md](../models/Qwen4Exp_A770.md) for architecture and memory details, and [inference-server.md](../serving/inference-server.md) for HTTP endpoints.
