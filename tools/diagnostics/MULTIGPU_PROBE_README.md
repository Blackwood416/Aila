# AilaMultiGpuProbe — Intel Arc Multi-GPU Hardware Probe

**AilaMultiGpuProbe** is a standalone, open-source, read-only Level Zero diagnostic tool for surveying real-world multi-GPU **Intel Arc A-series (DG2 / Alchemist, e.g., `A770` / `A750` / `A580` / `Arc Pro A-series`)** hardware topologies, P2P, IPC, and PCIe behavior.

> **Platform Scope Note**: Aila `main` officially targets **Intel Arc A-series (DG2)** GPUs only; **Xe2 / Battlemage (B-series) is NOT currently an officially supported inference platform**. Because this probe only calls standard Level Zero memory and P2P APIs (no inference kernels), Xe2 multi-GPU users are welcome to submit reports strictly as hardware/driver topology reference data.

## Privacy & Safety

- **Read-only**: Calls standard Level Zero copy and device property APIs; makes no system, registry, or driver changes.
- **Offline**: Zero network access; outputs are written locally (`run_multigpu_probe.sh` and `run_multigpu_probe.bat` change directory to the script folder and write reports there, while direct `AilaMultiGpuProbe` execution writes relative to the current directory).
- **No personal data**: Records GPU models, PCIe/driver metadata, and memory bandwidth/latency only.
- **Single auditable source**: Implemented in [`MultiGpuProbe.cpp`](./MultiGpuProbe.cpp) with no SYCL / oneAPI or model dependencies.

## Quick Start (~10–30 s)

### Windows (Prebuilt)

1. Ensure the Intel Arc graphics driver is installed (`ze_loader.dll`).
2. Extract the archive and run `run_multigpu_probe.bat` (or `AilaMultiGpuProbe.exe --report multigpu_probe_report.txt --json multigpu_probe_report.json`).
3. Collect `multigpu_probe_report.txt` and `multigpu_probe_report.json`.

### Linux (Source Build)

Requires `level-zero` and development headers (`level-zero-devel` / `level-zero-headers` + `level-zero-loader`):

```bash
g++ -O2 -std=c++17 tools/diagnostics/MultiGpuProbe.cpp -lze_loader -pthread -o tools/diagnostics/AilaMultiGpuProbe
bash tools/diagnostics/run_multigpu_probe.sh
```

### Optional Flags

- `--include-igpu`: Include integrated GPUs in peer tests (default: discrete GPUs only).
- `--force-try-d2d`: Attempt direct D2D copy even if `zeDeviceCanAccessPeer` returns `false`.
- `--max-mb <N>`: Maximum transfer size in MiB for bandwidth sweeps (default: `128`).
- `--self-test`: Run a GPU0 loopback check on single-GPU machines.

## What It Measures

1. **Device & PCIe topology**: Level Zero GPU enumeration, VRAM, Compute/Copy queue groups, PCIe BDF/link metadata (`i915`/`xe` negotiated speed/width on Linux).
2. **Per-device baseline & IPC export**: H2D/D2H/self-D2D bandwidth and `zeMemGetIpcHandle` availability (WDDM / `dma-buf`).
3. **Peer-to-peer matrix**: Pairwise `zeDeviceCanAccessPeer`, `zeDeviceGetP2PProperties`, and cross-GPU `zeMemOpenIpcHandle`.
4. **Cross-GPU bandwidth & host-staging detection**: Direct D2D vs host-pinned staging vs 2-slot pipelined copy across `4 KiB`–`128 MiB`, tracking RSS to detect hidden host/GTT fallback.
5. **Small-packet sync latency**: `20 KiB` / `80 KiB` round-trip latency and simulated 2-GPU AllReduce latency (P50 / P99 us).
6. **Concurrent PCIe contention**: Aggregate H2D/D2H bandwidth when all discrete GPUs transfer simultaneously.

## Submitting Results

Paste `multigpu_probe_report.txt` (and optionally attach `multigpu_probe_report.json`) in the Aila GitHub multi-GPU testing issue along with:

1. **Motherboard & CPU** (e.g., `Z790 + i7-13700K` or `X670E + 7950X`)
2. **PCIe slot wiring** (e.g., `CPU x8 + x8`, or `CPU x16 + chipset x4`)
3. **BIOS / driver notes** (ReBAR / Above 4G / ACS settings; Intel driver version)
