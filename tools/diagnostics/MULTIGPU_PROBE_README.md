# AilaMultiGpuProbe — Intel Arc Multi-GPU Hardware Probe

**AilaMultiGpuProbe** is a standalone, open-source, read-only Level Zero diagnostic tool used to survey real-world multi-GPU **Intel Arc A-series (DG2 / Alchemist, e.g., `A770` / `A750` / `A580` / `Arc Pro A-series`)** hardware topologies before finalizing Aila's multi-GPU inference architecture (`DP` / `PP` / `PD` / `TP`).

**AilaMultiGpuProbe** 是一个独立、开源、纯只读的 Level Zero 硬件诊断工具，用于在最终敲定 Aila 多卡并行推理架构（`DP` / `PP` / `PD` / `TP`）前，摸清真实环境中多张 **Intel Arc A 系列（DG2，如 `A770` / `A750` / `A580` / `Arc Pro A 系列`）** 显卡在不同主板与系统下的 P2P、IPC 与 PCIe 表现。

> **Platform Scope Note / 平台支持范围说明**:
> - Aila `main` officially targets **Intel Arc A-series (DG2)** GPUs only; **Xe2 / Battlemage (B-series) is NOT currently an officially supported inference platform**.
> - Because `AilaMultiGpuProbe` only exercises standard Level Zero memory & P2P APIs (no inference kernels), multi-GPU Xe2 / B-series users are still welcome to submit probe reports as **hardware/driver topology reference data only** — this does not imply official Xe2 inference support.
> - Aila 主分支目前官方支持的推理平台仅限 **Intel Arc A 系列（DG2）**，**Xe2 / B 系列目前并非官方受支持推理平台**。由于本探针仅调用标准 Level Zero 内存与 P2P API（不含推理算子），Xe2 多卡用户若运行并提交报告，**仅作为跨代驱动/PCIe 拓扑的环境探测参考**，不代表官方已支持 Xe2 推理。

---

## Privacy & Safety / 隐私与安全说明

- **Read-only hardware probe / 纯只读硬件探测**：仅调用标准 Level Zero 内存拷贝与设备属性 API，不修改系统设置、不写入注册表或驱动配置。
- **Zero network access / 零联网行为**：完全离线运行，不上传任何数据，结果仅保存在本地当前目录。
- **Zero personal data / 不采集个人信息**：仅输出 GPU 型号、PCIe/驱动信息及纯内存拷贝带宽/延迟数据。
- **100% auditable source / 源码完全公开**：全部实现位于单个文件 [`MultiGpuProbe.cpp`](./MultiGpuProbe.cpp)，不依赖 SYCL / oneAPI 运行时或模型权重。

---

## Quick Start / 快速运行（约 10–30 秒）

### Windows (Prebuilt / 预编译版)
1. Ensure the official Intel Arc graphics driver is installed (which provides `ze_loader.dll`).
2. Extract the zip archive and **double-click `run_multigpu_probe.bat`** (or run `AilaMultiGpuProbe.exe --report multigpu_probe_report.txt --json multigpu_probe_report.json` in PowerShell / CMD).
3. Two files will be generated in the same folder:
   - `multigpu_probe_report.txt`
   - `multigpu_probe_report.json`

### Linux (Build in 1 command / 一行编译运行)
Requires `level-zero` + `level-zero-devel` (or `level-zero-headers` + `level-zero-loader`):
```bash
g++ -O2 -std=c++17 tools/diagnostics/MultiGpuProbe.cpp -lze_loader -pthread -o tools/diagnostics/AilaMultiGpuProbe
bash tools/diagnostics/run_multigpu_probe.sh
```

### Optional Flags / 可选参数
- `--include-igpu`: Also include integrated GPUs in peer tests (default: discrete GPUs only).
- `--force-try-d2d`: Attempt direct D2D copy even if `zeDeviceCanAccessPeer` returns `false`.
- `--max-mb <N>`: Max transfer size in MiB for bandwidth sweeps (default: `128`).
- `--self-test`: On a single-GPU system, run a GPU0 loopback check to verify the probe binary itself.

---

## What It Measures / 探测内容

1. **Device & PCIe Topology**：枚举全部 Level Zero GPU、显存容量、Compute/Copy Engine 队列组、PCIe BDF 与速率（Linux 下额外采集 `i915`/`xe` 内核驱动及实际协商的 `current_link_speed`/`width`）。
2. **Per-Device Baseline & IPC Export**：单卡 H2D / D2H / Self-D2D 带宽，以及 `zeMemGetIpcHandle` 可用性（验证 WDDM / `dma-buf` 行为）。
3. **Peer-to-Peer Matrix**：两两查询 `zeDeviceCanAccessPeer`、`zeDeviceGetP2PProperties` 与跨卡 `zeMemOpenIpcHandle`。
4. **Cross-GPU Bandwidth & "Fake P2P" Detection**：在 `4 KiB / 20 KiB / 80 KiB / 1 MiB / 16 MiB / 128 MiB` 对比 Direct D2D、Host Pinned Staging 与 2-slot 双缓冲流水带宽，并监控进程 RSS 变化以识别驱动是否静默回退至 Host/GTT 中转。
5. **Small-Packet Sync Latency**：实测 `20 KiB` / `80 KiB`（对应 `Qwen4-35B` PP 单步/4-batch 激活尺寸）往返延迟及模拟 2 卡 TP AllReduce 延迟（P50 / P99 µs）。
6. **Concurrent PCIe Bus Contention**：所有独显同时 H2D/D2H，测量主板 PCIe Root Complex / 芯片组争用下的聚合带宽。

---

## Submitting Results / 如何提交结果

Paste `multigpu_probe_report.txt` (and optionally attach `multigpu_probe_report.json`) into the Aila GitHub Multi-GPU Call-for-Testing issue, along with 3 quick hardware notes:
1. **Motherboard & CPU** (e.g., `Z790 + i7-13700K` or `X670E + 7950X`)
2. **PCIe slot wiring** (e.g., `CPU x8 + x8`, or `CPU x16 + chipset x4`)
3. **BIOS / Driver notes** (ReBAR / Above 4G / ACS setting; Intel driver version)
