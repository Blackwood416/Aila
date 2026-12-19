# Native Qwen4 inference on Linux with Arc A770

The standalone `Aila` executable loads the model directly. On CachyOS the build uses IntelLLVM 2026.2.1, the Intel compute runtime, Level Zero headers and loader, oneTBB, CMake and Ninja. Both `icx` and `icpx` must be on PATH. Install the compiler development files, including SYCL headers and device libraries.

Clone Aurex alongside Aila. From the Aila source directory, build the standalone executable for DG2. Set `AILA_LEVEL_ZERO_ROOT` to the prefix containing `include/level_zero/ze_api.h` if the headers are outside the system include path.

```bash
cmake -S . -B build-dg2 -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DAILA_SYCL_AOT_DG2=ON \
    -DAILA_SYCL_DEVICE_CODE_SPLIT=per_source
cmake --build build-dg2 --target Aila --parallel 2
sycl-ls
```

Match the A770 device name to its Level Zero index in the output. If the A770 is listed as `[level_zero:1]`, start the CLI with the following command. Set the model path to the directory containing the BNB NF4 shards, their index, and the tokenizer-compat directory.

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:1 build-dg2/Aila \
    --model /path/to/Qwen4-35B-A3B-BNB-NF4 \
    --max-seq 4096
```

The Linux expert arena uses SYCL host allocations by default. The optional explicit 2 MiB huge-page allocator uses Linux hugetlb and needs a reserved pool. Leave the PLE table file-backed on machines with limited RAM; Linux automatically batches file-backed PLE page prefetch via `process_madvise` / `madvise(MADV_WILLNEED)` (`AILA_Q4E_PLE_PREFETCH=1`). On hybrid Intel CPUs (such as 12th–14th Gen P+E architectures), `CpuTilePool` automatically discovers physical cores, prioritizes P-cores ahead of E-cores, and pins the host decode, PLE, `CpuWorker`, and tile-pool threads via `pthread_setaffinity_np` (`AILA_Q4E_CPU_POOL_PIN=1`). Live VRAM budget admission (`AILA_Q4E_DXGI_BUDGET=1`) and post-prefill scratch trimming (`AILA_Q4E_AUTO_DECODE_TRIM=1`) are backed by Level Zero Sysman (`zesMemoryGetState` via `libze_loader.so.1`). On the legacy `i915` kernel driver, unprivileged processes may have live free-VRAM counters hidden by the kernel (requiring `CAP_PERFMON`/`CAP_SYS_ADMIN` or switching to the `xe` driver), in which case Aila fails closed and falls back to static VRAM reservation.

To enable opt-in **DFlash 2** block-parallel speculative decoding on text-only workloads — supporting both greedy (`--greedy`) and lossless speculative sampling (`--sample` / `--temperature`) as well as multi-turn prefix snapshots (defaults to online `nf4` quantization and host-mmap codebooks, strictly disables built-in MTP so `MTP = 0.0 MB`, and aligns prefill chunking to `8192` with sliding-window tail capture):

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:1 build-dg2/Aila \
    --model /path/to/Qwen4-35B-A3B-BNB-NF4 \
    --dflash2-model /path/to/Qwen4-35B-A3B-Dflash2 \
    --max-seq 8192 --greedy
```

See [`docs/Qwen4Exp_A770.md`](Qwen4Exp_A770.md) for full `Qwen4Exp` architecture, memory accounting, and A770 benchmark details.
