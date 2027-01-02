# Troubleshooting Guide

## 1. Windows Build Issues

### `tools/server/CMakeLists.txt` fails with `/showIncludes` UTF-8 encoding error
- **Cause**: On Chinese/non-UTF-8 Windows consoles (CP936), MSVC `/showIncludes` prints localized non-UTF-8 prefixes.
- **Fix**: Always run `tools/server/build.ps1` under PowerShell 7 (`pwsh`) with `chcp 65001` (or via `scripts/aila.py`).

### `ze_loader.dll` / Level Zero SDK not found or 32-bit mismatch
- **Cause**: 32-bit CMake or an outdated Level Zero SDK cache path (`LevelZeroSDK/1.33.1` vs `1.34.0`).
- **Fix**: Ensure 64-bit CMake is used and pass `-DAILA_LEVEL_ZERO_ROOT="C:/Program Files/LevelZeroSDK/<ver>"` (or `-DAUREX_L0_INCLUDE_DIR` / `-DAUREX_L0_LOADER_LIB` when building Aurex standalone).

### Accidental JIT build instead of DG2 AOT (slow startup / high kernel latency)
- **Cause**: Passing `-Config Release` without `-Profile Release` (or `-Profile Dev-AOT`) falls back to `Custom` profile where `AILA_SYCL_AOT_DG2=OFF`.
- **Fix**: Always specify `-Profile Dev-AOT` (fast iteration) or `-Profile Release` (production/benchmark).

### `sycl9.dll` crash (`0xC0000005`) during startup
- **Cause**: `SYCL_CACHE_PERSISTENT=1` can trigger crashes in Windows oneAPI 2026.2 `sycl9.dll`.
- **Fix**: Keep `SYCL_CACHE_PERSISTENT=0` (Aila's runtime default via `SyclRuntimeEarlyInit` and `scripts/verify.py`).

## 2. Windows Runtime & Embedding Issues

### Python / ComfyUI / Host app fails to load `AilaShared.dll` or conflicts with host `sycl`/`tbb` DLLs
- **Fix**: Set `AILA_RUNTIME_DLL_DIR=aila_runtime` before loading `AilaShared.dll` or `AilaInference.dll`, and **never** add `aila_runtime` to the process `PATH`. See [C_API.md](../serving/C_API.md).

### Slow Qwen4Exp MoE cold expert transfers / Large Pages unavailable
- **Cause**: Windows Large Pages (`MEM_LARGE_PAGES`) require the `SeLockMemoryPrivilege` ("Lock pages in memory") user right.
- **Fix**: Grant `SeLockMemoryPrivilege` to your user in Local Security Policy (`secpol.msc`) and sign out/in, or run from an elevated shell. Otherwise Aila gracefully falls back to standard pinned pages.

### `AilaServer` rejects `AilaWorker` with Build Identity mismatch
- **Cause**: `AilaServer` embeds the worker's `build_info.json` identity at compile time.
- **Fix**: Rebuild `AilaWorker` first, then rebuild `AilaServer` pointing `-WorkerBuildDir` at the same worker build directory.

## 3. Linux Build & Runtime Issues

### `ninja: manifest 'build.ninja' still dirty after 100 tries` after dual-boot reboot
- **Cause**: Dual-booting Windows and Linux can shift the hardware clock by local timezone offset until NTP syncs, leaving files with future mtimes.
- **Fix**: Wait for NTP sync (`timedatectl status`) and clamp future timestamps before building:
  ```bash
  NOW=$(mktemp) && find ../Aurex . -newer "$NOW" -exec touch -r "$NOW" {} + && rm -f "$NOW"
  ```

### Level Zero device not visible or wrong GPU selected
- **Fix**: Check `sycl-ls` and verify your user is in the `render` and `video` groups. Use `ONEAPI_DEVICE_SELECTOR=level_zero:gpu` and optionally `AUREX_DEVICE_INDEX=0`.

### Prefix cache / `--reuse-sessions 1` unexpectedly recomputes prefill (`trunc_restored=0`)
- **Cause**: Hybrid models (`qwen4exp_nf4`, `qwen35_*`, `dory2_*`) only save recurrent checkpoints at committed boundaries (Dory 2.0 stores host-side GDP snapshots at prompt/anchor boundaries). Modifying even one character inside the `system` prompt or an earlier message invalidates checkpoints past that offset.
- **Fix**: Keep the `system` prompt and prior conversation prefix byte-identical across turns; append dynamic timestamps or tool outputs at the tail.
