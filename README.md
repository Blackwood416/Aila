<p align="center">
  <img src="assets/banner.svg" alt="Aila — An inference engine leveraging Arc graphics" width="100%">
</p>

<p align="center">
  <b>High-performance LLM &amp; Multimodal Inference Engine for Intel Arc GPUs</b><br>
  <a href="README_zh.md">简体中文</a> &middot;
  <a href="docs/getting-started/Supported_Models.md">Supported Models</a> &middot;
  <a href="docs/models/MLX_Quantization.md">MLX Support</a> &middot;
  <a href="docs/serving/inference-server.md">HTTP/SSE Server</a> &middot;
  <a href="docs/serving/C_API.md">C API</a> &middot;
  <a href="docs/internals/Environment_Variables.md">Environment Variables</a> &middot;
  <a href="docs/README.md">All Docs</a> &middot;
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

**Aila** is a native C++ / SYCL / Level Zero inference runtime built for **Intel Arc (Xe-HPG / DG2)** GPUs and powered by **[Aurex](https://github.com/Blackwood416/Aurex)** ESIMD XMX (`dpasw`) kernels and closed native Level Zero Regular Command List Decode Graphs. It runs **Apple MLX (`affine` 2/3/4/5/6/8-bit &amp; `mxfp4` 4-bit) zero-conversion**, **bitsandbytes NF4**, and **BF16** models—including **NemoChonk-Nano-95B-A7B-Preview**, **Muse-Glimmer-1.5-30B**, **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next (MoE Hybrid)**, **Qwen3.5 Hybrid**, **Qwen3 Dense**, **Dory 2.0 4B**, **DiffusionGemma**, and co-hosted **ASR / ForcedAligner / TTS / VoxCPM2 / YOLO26**—through an isolated split-runtime architecture with a zero-build offline OpenAI-compatible HTTP/SSE server and live telemetry WebUI.

## ✨ Highlights

- **🍎 Zero-Conversion Apple MLX Quantization (`affine` 2–8 bit &amp; `mxfp4`)** — Load `mlx-community/*` and ModelScope MLX `.safetensors` checkpoints directly with no offline conversion: **2/3/4/5/6/8-bit `mlx_affine`** on `Qwen3` / `Qwen3.5` / `Dory2` (`MlxAffineLinear` fused projections), **4-bit `mlx_affine`** on `Qwen4-35B-A3B` and `Muse-Glimmer-1.5-30B` (sub-layer GPU/CPU MLP split, AVX2 Q8-g64 microkernel, Aurex ESIMD XMX D128 SDPA &amp; Split-K FlashDecoding, INT4 `fractional_q4` DFlash 2), and **4-bit `mlx_mxfp4`** on **NemoChonk-Nano-95B-A7B-Preview** (95B/7B hybrid GDP + sparse DSA + 512E MoE with W1-only GPU `AdaptiveCache`, LargePages `W2_col` host arena, heterogeneous prefill, and native Tekken v15 `[THINK]`/tool template). Also supports online MLX affine quantization (`--dflash2-quant mlx2..mlx8`) for DFlash 2 drafters — see [MLX Quantization](docs/models/MLX_Quantization.md).
- **⚡ Aurex ESIMD XMX &amp; Native Level Zero Engine** — Zero-spill (`0 B` scratch spill) ESIMD XMX (`dpasw`) GEMM/SwiGLU, fused NF4/MLX/W8A16 decode GEMV, ESIMD XMX QSA/GDN/GDP prefill scans, and single-submit native Level Zero Regular Command List Decode Graphs (`Qwen3`, `Qwen3.5`, `Qwen4Exp`, `MuseGlimmer`, `MistralLarge5`, `Dory2`).
- **🧠 MoE Hybrid at 262K Context (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`)** — 2-tier GPU `AdaptiveCache` + large-page `HostArena` heterogeneous CPU/GPU execution, automatic INT8 KV quantization (`--kv-type auto` past 64K) with QSA KV streaming, lossless speculative Multi-Token Prediction (`--mtp`, greedy & `--sample` rejection sampling), optional PLE N-gram host-RAM offload (`--ple-host-ram`, shared across DP/PD workers on Windows via `AILA_Q4E_PLE_SHM=1`), and low-thermal CPU thread/spin defaults (`--cpu-threads`, default `clamp(cores/2, 1, 8)`, `500 µs` spin).
- **🚀 DFlash 2 Block-Parallel Speculative Decoding (`--dflash2-model`)** — Opt-in external 5-layer parallel block drafter for `Qwen4-35B-A3B` (`B=8`, BNB NF4 &amp; MLX 4-bit), `Muse-Glimmer-1.5-30B` (`B=16`, INT4 `fractional_q4` &amp; BF16), and `Qwen3.5` (`B=16`) across CLI &amp; `AilaServer`. Supports both **greedy** and **lossless speculative rejection sampling** (`temperature > 0`, `top_p`, `top_k <= 64`), multi-turn snapshot/rollback (`SaveSnapshot`/`RestoreSnapshot`) &amp; idle host suspend/resume (`262K` context L0 parity), online `Q2/nf4` (default) or `mlx2`–`mlx8` quantization, a monolithic native Level Zero Draft+LM+TopK+Selector graph, single-pass 7/8-row ESIMD W8A16 LM Head, zero-barrier subgroup-16 Split-K FlashDecoding block attention, residency-aware adaptive verify chunking, and strict mutual exclusion with built-in MTP (`MTP=0.0 MB`), reaching **`126.9 tok/s` (`1.82–1.90×`)** on `Qwen4-35B-A3B`.
- **🌐 Unified Console WebUI & Obsidian Monochrome TUI (`AilaServer`)** — Isolated C++17 Drogon server (Windows named pipes & Linux POSIX pipes) powering `/v1/chat/completions` (SSE streaming, reasoning budget, cross-turn `tool_call_id` reuse, LCP prefix caching & snapshot preservation on cancel, up to **16 vision images**, continuous batching), `/v1/audio/*`, and `/v1/vision/detections`. Includes the redesigned **Unified Console WebUI** (Chat with `>10K` incremental Markdown streaming and pure-decode `tok/s`, live Monitor with `GET /api/telemetry` 1 Hz DXGI/PDH telemetry & MoE residency honeycomb, Media Lab, Config, Logs) plus the interactive **Obsidian Monochrome TUI** (`--tui` / `AilaServer top`, `--tui-seam block|smooth|tri`).
- **🐧 Native Linux Intel Arc Support** — Linux x64 support for `Qwen4Exp` (`262K` INT8 KV, DFlash 2) and native `AilaServer` / `AilaWorker`, plus batched `process_madvise` PLE page prefetching (`AILA_Q4E_PLE_PREFETCH=1`).
- **🎙️ Full Multimodal Suite** — Qwen4 / Qwen3.8 / Qwen3.5 Vision, Qwen3-ASR (offline + streaming), Qwen3-ForcedAligner, Qwen3-TTS (ICL & x-vector zero-shot voice cloning, CustomVoice, VoiceDesign, 24 kHz streaming PCM, RTF `0.89`), VoxCPM2 (native SYCL TSLM + flow-matching DiT, 48 kHz, RTF `0.45`), DiffusionGemma-26B-A4B block diffusion, and NMS-free YOLO26 detection.
- **🖥️ Multi-GPU Serving (`PP` / `DP` / `PD`)** — Three zero-P2P multi-GPU modes on `AilaServer` for dual Intel Arc A770 (DG2, validated with thanks to **`大地女神`** for providing the dual-A770 test host): Pipeline Parallelism (`--pp-devices`, `qwen4exp_nf4`, auto VRAM-weighted split on heterogeneous DG2) for single-stream speed & 512K VRAM pooling, Data Parallelism (`--dp-devices`) for concurrent throughput scaling, and Prefill-Decode Disaggregation (`--pd-prefill-devices` / `--pd-decode-devices`) over OS named shared memory for tail-latency SLA isolation, with complex topology guards and Windows shared-memory `--ple-host-ram` deduplication — see [docs/serving/multi-gpu.md](docs/serving/multi-gpu.md).
- **🔌 Stable Isolated C API** — Split-layout `AilaShared.dll` & `AilaInference.dll` host proxies with zero oneAPI imports for Python, C#, Rust, Go, and ComfyUI embedding — see [docs/serving/C_API.md](docs/serving/C_API.md).

---

## 🖥️ Console Showcase (WebUI & Obsidian TUI)

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="assets/webui-chat.png" alt="Aila Unified Console WebUI Chat" width="100%">
      <br><sub><b>Unified Console — Chat</b> (Qwen4-35B-A3B + DFlash 2 @ <code>110.6 tok/s</code>, collapsed thinking, C++20 highlight, incremental >10K rendering)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/webui-monitor.png" alt="Aila Unified Console WebUI Monitor" width="100%">
      <br><sub><b>Unified Console — Live Monitor</b> (live decode/prefill sparklines, VRAM/PLE telemetry, MoE 63.4% honeycomb, <code>DFlash2 B=8</code>, active slot gauges)</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/tui-monitor.png" alt="Aila Obsidian Monochrome TUI Monitor" width="94%">
  <br><sub><b>Obsidian Monochrome TUI</b> (<code>AilaServer top --seam smooth</code> under live GPU inference load: bipolar diagonal layout, 1 Hz Braille speed waves, MoE residency honeycomb, concurrent slots &amp; live log stream)</sub>
</p>

---

## 📦 Supported Model Families

Aila natively loads **Apple MLX (`affine` 2–8 bit &amp; `mxfp4`)**, **bitsandbytes NF4**, and **BF16/FP16** checkpoints across LLM, VLM, speculative drafter, audio, and detection families:

| Family | Highlighted Models | Quantization | Backend Guide |
| :--- | :--- | :--- | :--- |
| **Mistral Large 5 (MoE Hybrid)** | `NemoChonk-Nano-95B-A7B-Preview` (95B / 7B active, Tekken v15) | MLX `mxfp4` (4-bit) | [MistralLarge5_A770.md](docs/models/MistralLarge5_A770.md) |
| **Muse-Glimmer 1.5 (Dense 30B)** | `Muse-Glimmer-1.5-30B` + INT4/BF16 DFlash 2 Assistant | MLX `affine` (4-bit), `aila_int4sym` / BNB NF4 | [MuseGlimmer_A770.md](docs/models/MuseGlimmer_A770.md) · [MuseGlimmer_INT4Sym.md](docs/models/MuseGlimmer_INT4Sym.md) |
| **Qwen4 / Qwen3.8 (MoE Hybrid)** | `Qwen4-35B-A3B` (+ DFlash 2 / MTP), `Qwen3.8-Flash-Next` | BNB NF4, MLX `affine` (4-bit) | [Qwen4Exp_A770.md](docs/models/Qwen4Exp_A770.md) |
| **Qwen3 / Qwen3.5 (Dense &amp; Hybrid)** | `Qwen3-0.6B/4B`, `Qwen3.5-0.8B/4B` (Vision + DFlash 2) | BNB NF4, MLX `affine` (2/3/4/5/6/8-bit), BF16 | [MLX_Quantization.md](docs/models/MLX_Quantization.md) |
| **Dory 2.0 (Looped Hybrid 4B)** | `Dory 2.0 4B` (`dory2_bf16`, `dory2_mlx`, single-GPU only) | MLX `affine` (2/3/4/5/6/8-bit), BF16 | [Supported_Models.md](docs/getting-started/Supported_Models.md) · [MLX_Quantization.md](docs/models/MLX_Quantization.md) |
| **Block Diffusion** | `DiffusionGemma-26B-A4B-it` (Vision) | BNB NF4 | [DiffusionGemma_A770.md](docs/models/DiffusionGemma_A770.md) |
| **Audio &amp; Detection** | `Qwen3-ASR`, `Qwen3-ForcedAligner`, `Qwen3-TTS`, `VoxCPM2` (48 kHz), `YOLO26` | BNB NF4, BF16, FP16 | [VoxCPM2_A770.md](docs/models/VoxCPM2_A770.md) · [YOLO26.md](docs/models/YOLO26.md) |

👉 See **[docs/getting-started/Supported_Models.md](docs/getting-started/Supported_Models.md)** for the full verified checkpoint catalog, direct Hugging Face / ModelScope download links, and backend capability matrix.

---

## 📊 Benchmarks (Intel Arc A770 16 GB, Windows 11)

### Qwen3.5-4B (`pp=2048, tg=1024`, greedy)

| Engine | Backend | Model | Prefill | Decode |
|--------|---------|-------|--------:|-------:|
| **Aila v0.4.2** | **Aurex ESIMD XMX + Native L0 Graph** | **Qwen3.5-4B BNB NF4 (Vision)** | **2,888 tok/s** | **66.7 tok/s** |
| Aila v0.1.3 | SYCL + oneDNN (legacy) | Qwen3.5-4B BNB NF4 (Vision) | 1,649 tok/s | 58.0 tok/s |
| llama.cpp b8996 | SYCL | Qwen3.5-4B Q4_K_XL | 1,290 tok/s | 28.0 tok/s |
| llama.cpp b8996 | Vulkan | Qwen3.5-4B Q4_K_XL | 700 tok/s | 60.0 tok/s |

### MoE Hybrid Models (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`, Arc A770 16 GB + 18C Xeon / 64 GB RAM)

| Model | Workload | Throughput | Notes |
|-------|----------|-----------:|-------|
| **Qwen4-35B-A3B BNB NF4** | 8K Prefill (`7,627 tok`, `chunk=8192`) | **2,503 tok/s** | `3.05 s`, XMX MoE + ESIMD XMX QSA + GDN XMX |
| **Qwen4-35B-A3B BNB NF4** | Decode B1 (`Q8 LM Head`) | **75.2 tok/s** | Native L0 Replay + HC W8A16 |
| **Qwen4-35B-A3B BNB NF4** | Decode MTP `T=2` (`Q8 LM Head`, default 8T/500µs) | **88.1 tok/s** | `code` (~32% CPU load); `70.6 tok/s` on `zh` |
| **Qwen4-35B-A3B BNB NF4** | Decode **DFlash 2** (`--dflash2-model`, NF4 default) | **126.9 tok/s** | Greedy & lossless sampling (`code` `1.82×` / `math` `123.5 tok/s` / `qa` `95.6 tok/s`); 262K multi-turn/rollback `111–138 tok/s`; 216K prefill `1,286 tok/s` (`0.9%` vs baseline) |
| **Qwen4-35B-A3B BNB NF4** | 262K Sparse QSA + INT8 Streamed KV (`--mtp --sample`) | **72.5 tok/s** | Lossless speculative rejection sampling on native L0 |
| **Qwen3.8-Flash-Next BNB NF4** | 8K Prefill (`7,764 tok`, `chunk=8192`) | **678.2 tok/s** | `11.45 s` (48L, 512E, 62 GB experts) |
| **Qwen3.8-Flash-Next BNB NF4** | Decode B1 / MTP `T=2` | **28.4 / 30.4 tok/s** | 2-tier GPU `AdaptiveCache` + large-page `HostArena` |

### Native MLX Models (`Muse-Glimmer-1.5-30B`, `NemoChonk-Nano-95B`, `Qwen4-35B-A3B MLX4`, `Qwen3` / `Qwen3.5` MLX)

Measured on **Intel Arc A770 16 GB** (Windows 11, 18C Xeon / 64 GB RAM, greedy, warmup enabled). See [docs/models/MLX_Quantization.md](docs/models/MLX_Quantization.md) for the full bit-width (`3/4/6/8-bit`) breakdown.

| Model | Quantization & Size | Workload | Prefill | Decode | Notes |
|-------|---------------------|----------|--------:|-------:|-------|
| **NemoChonk-Nano-95B-A7B-Preview** (`mistral_large5_mxfp4`) | MLX `mxfp4` 4-bit (`56.7 GB`) | `pp=2048, tg=128` | **771.7 tok/s** *(814.2 warm)* | **39.7 tok/s** *(41.4 warm)* | 95B/7B MoE Hybrid; `pp=8192`: `564.8` / `32.9 tok/s` ([MistralLarge5_A770.md](docs/models/MistralLarge5_A770.md)) |
| **Muse-Glimmer-1.5-30B** (`muse_glimmer_mlx4`) | MLX `affine` 4-bit (`19.5 GB`) | `pp=2048, tg=128` | **700.2 tok/s** | **16.6 tok/s** | 30B Dense; `pp=8192`: `390.8` / `16.5 tok/s` flat ([MuseGlimmer_A770.md](docs/models/MuseGlimmer_A770.md)) |
| **Muse-Glimmer-1.5-30B + INT4 DFlash 2** | MLX4 + `fractional_q4` (`B=16`) | Code prompt (`tg=256`) | — | **29.3 tok/s** | **`1.76×`** vs base (`EAL=2.66`, draft VRAM `1,320 MB`) |
| **Qwen4-35B-A3B-4bit** (`qwen4exp_nf4`) | MLX `affine` 4-bit (`32.2 GB`) | `pp=8192, tg=64` (`--ple-host-ram`) | **2,655.1 tok/s** | **84.6 tok/s** | `pp=2048, tg=128`: `1,641.0` / **`90.4 tok/s`** |
| **Qwen4-35B-A3B-4bit + DFlash 2** (`--dflash2-quant mlx4`) | MLX4 + online MLX4 (`B=8`) | Code prompt (`tg=256`) | — | **117.1 tok/s** | `EAL=3.19`, draft VRAM `159.0 MB` |
| **Qwen3.5-0.8B MLX** (`mlx-community`) | MLX `affine` 4-bit (`0.65 GB`) | `pp=2048, tg=256` | **7,753.6 tok/s** | **192.4 tok/s** | 3/6/8-bit: `192.5` / `174.1` / `170.8 tok/s` |
| **Qwen3-0.6B MLX** (`mlx-community`) | MLX `affine` 4-bit (`0.35 GB`) | `pp=2048, tg=256` | **3,772.5 tok/s** | **144.4 tok/s** | 3/6/8-bit: `144.7` / `135.8` / `136.0 tok/s` |

### TTS (`Qwen3-TTS-12Hz-0.6B-Base` &amp; `VoxCPM2`)

| Engine | Model | RTF | Notes |
|--------|-------|----:|-------|
| **Aila** | VoxCPM2 (48 kHz) | **0.45** | Native SYCL TSLM + RALM + LocDiT + FP32 AudioVAE V2 (see [VoxCPM2_A770.md](docs/models/VoxCPM2_A770.md)) |
| **Aila** | Qwen3-TTS-12Hz-0.6B-Base (24 kHz) | **0.89** | Native SG=16 BF16 GEMV (9× faster than baseline `8.08`, faster than real-time) |

### Multi-GPU Benchmarks (Dual Intel Arc A770 16 GB, Windows 11, `Qwen4-35B-A3B BNB NF4`)

Measured on dual **Intel Arc A770 16 GB** (Windows 11 LTSC, 64 GB RAM, driver `32.0.101.9261`, oneAPI 2026.2, `--kv-type int8 --ple-host-ram --context 262144 --reuse-sessions 1`, Warmup ON). Special thanks to **`大地女神`** for providing the dual-A770 test host. See [docs/serving/multi-gpu.md](docs/serving/multi-gpu.md) for full topology guards and stress-test details.

#### Mode Comparison (`PP=2` vs `DP=2` vs `PD 1P1D`)

| Mode | Best For | Throughput Highlights | Mixed Burst SLA (`2` active streams + `4.3K`/`8.7K` cold prefill) | Startup / Peak RAM (`SHM PLE`) |
|------|----------|-----------------------|----------------------------------------------------------------------|----------------------------------|
| **PP=2** (`--pp-devices 0,1`) | Single-stream speed & 512K VRAM pooling | `c=1` `--no-mtp` `86.0` / MTP **`112–124.6`** / DFlash 2 **`183.0 tok/s`** (`pp512`); `c=4` Ping-Pong **`253.6 tok/s`**; `c=8` **`314.4 tok/s`**; `2K`/`3K` prefill `-14.7%`/`-18.5%` | TPOT P99 `268.2 ms`, avg `23.5 tok/s` | `37.0 s` / `11.7 GiB` |
| **DP=2** (`--dp-devices 0,1`) | Balanced concurrency & 2× prefix cache | CPU-partitioned (`256t`): `c=2` **`110.8`** (`+23.9%`) / `c=4` **`153.6`** (`+25.4%`) / `c=8` **`200.4 tok/s`** (`+17.8%`); `128t` `c=8` **`215.7`** (`263.9` pure decode); MTP `c=2` **`142.1–143.7 tok/s`** | TPOT P99 `253.4 ms`, avg `26.0 tok/s` | `53.6 s` / **`23.3–36.2 GiB`** (`57.8 GiB` pre-SHM) |
| **PD 1P1D** (`--pd-prefill-devices 0 --pd-decode-devices 1`) | Mixed long prefill + low-latency streaming | `104.7K` `1,916.2` pp / `48.6` (`60.0` DFlash 2) tg; `16K`/`64K` SHM handoff **`78.6` / `175.3 ms`** (`5.2–6.5×` faster); warm bypass **`-80.8%` to `-94.3%`** TTFT | **TPOT P99 `47.5 ms`** (`5.3×` better), Max **`78.95 ms`** (`0` stalls `>250 ms`), avg **`61.1 tok/s`**; 45K heavy burst P99 **`47.6 ms`** (DP `3,047.7 ms`) | **`52.1 s`** / **`22.3–24.0 GiB`** (`56.0 GiB` pre-SHM, **`-60%`**) |

#### Long-Context Scaling (`PP=2`, 512K QSA-V2, Full GPU-Resident INT8 KV)

| Context | `--no-mtp` Prefill / Decode | `--dflash2-model` Prefill / Decode | Notes |
|---------|----------------------------:|-----------------------------------:|-------|
| **256K (`262,144`)** | `3,682.4` / `75.6 tok/s` (`71.2 s`) | `3,686.5` / `73.1 tok/s` (`71.1 s`) | `EAL=5.120`, zero cold experts |
| **480K (`491,520`)** | `3,153.6` / `70.7 tok/s` (`155.9 s`) | `3,155.5` / **`98.5 tok/s`** (`155.8 s`) | `+73.7%` vs pre-QSA-V2 baseline (`56.7 tok/s`) |

---

## 🔧 Requirements & Aurex Compatibility

- **GPU (Pre-built Release Archive)**: **Intel Arc Alchemist (DG2 / Xe-HPG)** — **A770 (16 GB, primary target)**, A750, A580, A380 (`≥ 8 GB VRAM`).
  > [!IMPORTANT]
  > Starting with **v0.4.0**, official Windows release bundles are compiled AOT for **DG2 (`-device dg2`)** with **Aurex ESIMD XMX (`dpasw`)** and **native Level Zero** queues/graphs. Non-DG2 GPUs (e.g., Xe-LP / UHD iGPUs, or Xe2 / Battlemage B580) are **not binary-compatible** with the pre-built DG2 AOT archive; users on other XMX-capable Intel GPUs must build from source with JIT (`-Profile Dev`) or a matching target device. The OpenCL SYCL backend is no longer supported for Aurex ESIMD/L0 graph paths.
- **OS**: Windows 10 22H2+ / Windows 11 x64 (prebuilt release) and Linux x64 (source build; see [docs/getting-started/Linux-A770.md](docs/getting-started/Linux-A770.md)).
- **Driver**: Recent [Intel Arc Graphics Driver](https://www.intel.com/content/www/us/en/products/docs/discrete-gpus/arc/software/drivers.html) with Level Zero support.
- **Runtime DLLs**: All required oneAPI 2026.2, SYCL, TBB, and MSVC CRT DLLs are bundled inside `Aila-vX.Y.Z-win64.zip`.

---

## 📥 Installation & Split Runtime Layout

1. Install the latest **Intel Arc Graphics Driver**.
2. Download and extract `Aila-v0.4.3-win64.zip` from [GitHub Releases](https://github.com/Blackwood416/Aila/releases) (or build from source on Linux — see [docs/getting-started/Linux-A770.md](docs/getting-started/Linux-A770.md)).
3. Place your model directories under `./models/` (or pass an absolute path).

```text
Aila-v0.4.3-win64/
├── AilaServer.exe              # Pure MSVC C++17 HTTP/SSE server (zero oneAPI imports)
├── AilaShared.dll              # Legacy C ABI host proxy
├── AilaInference.dll           # Async C ABI host proxy
├── <MSVC CRT host DLLs>
└── aila_runtime/
    ├── AilaWorker.exe          # Isolated SYCL / Aurex / Level Zero worker
    ├── Aila.exe                # Standalone CLI executable
    ├── licenses/soxr/
    └── <oneAPI 2026.2, SYCL, TBB, and runtime DLLs>
```

- `AilaServer.exe` automatically locates `aila_runtime\AilaWorker.exe` beside itself (no `--worker` flag needed in the extracted release).
- Keep all binaries from the same release—strict `AILA_BUILD_ID` validation rejects mismatched server/proxy/worker versions.
- For Python / ComfyUI / C ABI embedding, set `AILA_RUNTIME_DLL_DIR=aila_runtime` before loading `AilaShared.dll` or `AilaInference.dll`, and never add `aila_runtime` to the host `PATH` (see [docs/serving/C_API.md](docs/serving/C_API.md)).

---

## 🚀 Quick Start

### 🌐 HTTP / SSE Server & Offline WebUI (`AilaServer.exe`)

```powershell
# Qwen4-35B-A3B (262K context, auto INT8 KV + streaming, speculative MTP, PLE N-gram in host RAM)
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --context 262144 --kv-type auto --mtp --ple-host-ram --open

# Qwen4-35B-A3B with DFlash 2 block-parallel speculative decoding at 262K context (online NF4 default, greedy & lossless sampling, Obsidian TUI + WebUI)
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --dflash2-model .\models\Qwen4-35B-A3B-Dflash2 --context 262144 --ple-host-ram --tui --open

# Lower CPU thermal load (limit cold-expert CPU pool to 6 threads; default is clamp(cores/2, 1, 8))
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --context 262144 --mtp --ple-host-ram --cpu-threads 6

# Muse-Glimmer-1.5-30B MLX4 with INT4 DFlash 2 drafter (auto-detected)
.\AilaServer.exe --model .\models\Muse-Glimmer-1.5-30B-MLX-4bit --dflash2-model .\models\Muse-Glimmer-1.5-30B-INT4-assistant --context 16384 --open

# NemoChonk-Nano-95B-A7B-Preview MXFP4 (auto-detected, >= 64 GB host RAM recommended)
.\AilaServer.exe --model .\models\NemoChonk-Nano-95B-A7B-Preview-MLX-4bit --context 16384 --open

# Qwen3.5-4B Hybrid NF4 with continuous decode batching
.\AilaServer.exe --backend qwen35_nf4 --model .\models\Qwen3.5-4B-BNB-NF4-with-vision --sessions 4 --decode-batch-size 4 --open

# Co-host multimodal endpoints (ASR / ForcedAligner / TTS / YOLO26)
.\AilaServer.exe --model .\models\Qwen3.5-4B-BNB-NF4-with-vision `
    --asr-model .\models\Qwen3-ASR-1.7B-BNB-NF4 `
    --tts-model .\models\Qwen3-TTS-12Hz-0.6B-Base `
    --yolo-model .\models\yolo26\aila\n --port 8080
```

Open `http://127.0.0.1:8080/` for the built-in **Chat**, **Monitor** (live telemetry dashboard), **Media Lab**, **Config**, and **Logs** workbench, or run headless in the terminal with the **Obsidian Monochrome TUI** (`--tui` alongside the server, or `AilaServer top [http://host:port]` / `AilaServer --attach URL` to monitor a running instance, supporting `[1-4]` tabs, MoE residency honeycomb, live config hot-patching, and `[r]x2` restart). See [docs/serving/inference-server.md](docs/serving/inference-server.md) for all endpoints and options (`--api-key`, `--cors-origin`, `--config`, `--no-webui`, `--tui`).

### ⌨️ Standalone CLI (`aila_runtime\Aila.exe`)

```powershell
# Interactive chat
.\aila_runtime\Aila.exe -m .\models\Qwen3.5-4B-BNB-NF4-with-vision

# Qwen4-35B-A3B / Qwen3.8-Flash-Next with 262K auto INT8 KV, MTP & PLE host-RAM offload
.\aila_runtime\Aila.exe -m .\models\Qwen4-35B-A3B-BNB-NF4 -s 262144 --kv-type auto --mtp --ple-host-ram

# Qwen4-35B-A3B with DFlash 2 speculative decoding (online NF4 default; supports --greedy and sampled generation)
.\aila_runtime\Aila.exe -m .\models\Qwen4-35B-A3B-BNB-NF4 --dflash2-model .\models\Qwen4-35B-A3B-Dflash2 -s 262144 --ple-host-ram --greedy

# Benchmark prefill & decode throughput
.\aila_runtime\Aila.exe -m .\models\Qwen3.5-4B-BNB-NF4-with-vision -s 4096 --bench --bench-pp 2048 --bench-tg 1024

# ASR transcription / Forced alignment / YOLO26 detection / Zero-shot ICL TTS voice cloning
.\aila_runtime\Aila.exe -m .\models\Qwen3-ASR-1.7B-BNB-NF4 --transcribe input.wav
.\aila_runtime\Aila.exe -m .\models\Qwen3-ForcedAligner-0.6B-BNB-NF4 --align-text "Hello world" --align-audio input.wav --align-lang English
.\aila_runtime\Aila.exe -m .\models\yolo26\aila\n --detect image.jpg --save-detect result.png
.\aila_runtime\Aila.exe -m .\models\Qwen3-TTS-12Hz-0.6B-Base --synthesize "Hello, world." --ref ref.wav --ref-text "Reference transcript." --output-wav out.wav
```

Key CLI & Server flags (see `--help` and [docs/internals/Environment_Variables.md](docs/internals/Environment_Variables.md) for the full reference):
- `--kv-type auto|bf16|int8` — Auto selects INT8 KV + streaming above 64K on `Qwen4Exp`.
- `--mtp` / `--no-mtp`, `--mtp-max-context N` (default `262144`) — Speculative MTP draft/verify decoding.
- `--dflash2-model <path>`, `--dflash2-quant nf4|bf16|q1|q2|q3|mlx2..mlx8|mlx4-all` (default `nf4`), `--dflash2-gpu-codebooks` — Opt-in DFlash 2 block-parallel drafter (`Qwen4-35B-A3B` BNB/MLX4, `Muse-Glimmer-1.5-30B` INT4/BF16, `Qwen3.5-4B`; text-only greedy & lossless speculative rejection sampling for `temperature > 0` / `top_p` / `top_k <= 64`, with multi-turn snapshot/suspend parity; vision & penalties transparently fall back to single-token decode; strictly disables built-in MTP to free `545 MB` VRAM).
- `--ple-host-ram` / `--no-ple-host-ram` — Offloads the 128 PLE N-gram shards (~11.9 GiB on 35B) into anonymous host RAM (requires `>= 4 GiB` free physical RAM headroom) and unmaps the PLE SafeTensors files.
- `--cpu-threads <N>` (`1..18`, default `auto`) — Global CPU worker thread limit across heterogeneous backends (`Qwen4Exp`, `MuseGlimmer`, `MistralLarge5`, `Qwen3.5` Vision).
- `--vram-reserve-mb <N>` (`0..65536`, default backend auto: `950`/`1050`/`1400` MiB) — Global VRAM headroom reserve in MiB across all backends (`AILA_VRAM_RESERVE_MB`).
- `--tui`, `--tui-compact`, `--tui-plain`, `--tui-seam block|smooth|tri`, `--tui-refresh-ms N`, `top [URL]`, `--attach URL` — Built-in interactive monochrome terminal monitor (`AilaServer --model ... --tui` or `AilaServer top http://127.0.0.1:8080`; press `s` in TUI to toggle `block` `▟` vs Nerd Powerline `smooth` `` diagonal seam).

### Multi-GPU Serving (`PP` / `DP` / `PD`)

Run dual Intel Arc A770 (DG2) GPUs without P2P using `AilaServer` (special thanks to **`大地女神`** for lending the dual-A770 machine; full guide, topology limits & benchmarks in [docs/serving/multi-gpu.md](docs/serving/multi-gpu.md)):

> **Scope & limits**: Official validation covers dual **DG2 A770 16 GB** (`PP` currently supports `qwen4exp_nf4` only; `3+` cards and heterogeneous DG2 are experimental; Xe2/iGPU/non-Intel and cross-arch PP are rejected by default). On **Windows**, `--ple-host-ram` deduplicates to a single `11.92 GiB` shared arena across DP/PD workers (`AILA_Q4E_PLE_SHM=1`); on **Linux**, `--ple-host-ram` currently allocates per worker. Omit `--pp-split` on heterogeneous DG2 (e.g., A770+A750) for automatic VRAM-weighted splitting.

```powershell
# Pipeline Parallelism (single-stream speed & 512K VRAM pooling, Qwen4Exp)
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --pp-devices 0,1 --pp-split 20,20 --kv-type int8 --ple-host-ram --context 262144 --sessions 1

# Data Parallelism (aggregate concurrent throughput)
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --dp-devices 0,1 --kv-type int8 --ple-host-ram --context 262144 --sessions 2 --decode-batch-size 2

# Prefill-Decode Disaggregation (mixed burst + low-latency streaming decode)
.\AilaServer.exe --model .\models\Qwen4-35B-A3B-BNB-NF4 --pd-prefill-devices 0 --pd-decode-devices 1 --pd-min-prefill-tokens 256 --kv-type int8 --ple-host-ram --context 262144 --sessions 4 --decode-batch-size 4
```

---

## 📦 Model Export (BNB NF4)

Quantize Hugging Face checkpoints to bitsandbytes NF4 using `tools/export/export_bnb_nf4.py` (requires `torch`, `transformers`, `bitsandbytes` with Intel XPU):

```powershell
python tools/export/export_bnb_nf4.py --source Qwen/Qwen3.5-4B --output ./models/Qwen3.5-4B-BNB-NF4-with-vision --vision
python tools/export/export_bnb_nf4.py --source Qwen/Qwen3-ASR-1.7B --output ./models/Qwen3-ASR-1.7B-BNB-NF4
```

---

## 🛠️ Build from Source

**Prerequisites**: Windows 10/11 x64 (Visual Studio 2022+ MSVC C++17/C++20, PowerShell 7 `pwsh`) or Linux x64 (GCC/Clang C++17 for `AilaServer`; see [docs/getting-started/Linux-A770.md](docs/getting-started/Linux-A770.md)), Intel oneAPI Base Toolkit **2026.2+** (`icx-cl 2026.2.0` on Windows / `icx` & `icpx` on Linux, oneTBB), **Level Zero SDK 1.33+**, CMake >= 3.24, Ninja, and the sibling **[Aurex](https://github.com/Blackwood416/Aurex)** repo at `../Aurex` (or pass `-AurexDir <path>`).

```powershell
# 1. Release / DG2 AOT Worker, CLI, Shared DLLs & Tests
pwsh -NoProfile -File build.ps1 -BuildDir build-refactor -Profile Release

# 2. Fast incremental GPU iteration (DG2 AOT, per_source) or JIT build (-Profile Dev)
pwsh -NoProfile -File build.ps1 -BuildDir build-aot -Profile Dev-AOT

# 3. Pure MSVC HTTP/SSE Server (first build locks Drogon/Trantor/JsonCpp deps; subsequent builds pass -SkipDependencies)
pwsh -NoProfile -File tools/server/build.ps1
pwsh -NoProfile -File tools/server/build.ps1 -SkipDependencies

# 4. Assemble complete split-layout Windows release bundle + SHA256SUMS.txt
pwsh -NoProfile -File tools/package-release.ps1
```

> **Manual `AilaServer` CMake commands need an MSVC developer shell.** `tools/server/build.ps1` imports the x64 MSVC environment (`VsDevCmd.bat -arch=x64 -host_arch=x64`) only inside its own process, so those variables do not persist in your shell. If you run `cmake` / `cmake --build build-refactor-server ...` manually (for example to rebuild a single target), do it from an **x64 Native Tools Command Prompt** or a shell where `VsDevCmd.bat` has already been sourced. Otherwise the build fails with a missing `INCLUDE` (`fatal error C1083: cannot open include file: 'cstddef'`) or a missing Windows SDK resource compiler (`rc.exe`). On non-English Windows code pages (such as Chinese CP936), also run `chcp 65001` in that shell first so MSVC `/showIncludes` emits UTF-8 for Ninja. The recommended way to rebuild the server is to re-run `pwsh -NoProfile -File tools/server/build.ps1 -SkipDependencies` (or `tools/package-release.ps1`, which orchestrates the worker, server, staging and packaging steps).

---

## 🤝 Contributors

Thanks to everyone who has contributed to **Aila**!

<p>
  <a href="https://github.com/Blackwood416" title="@Blackwood416"><img src="https://github.com/Blackwood416.png?size=88" width="44" height="44" alt="Blackwood416" /></a>
  <a href="https://github.com/duncanmcqueen" title="@duncanmcqueen"><img src="https://github.com/duncanmcqueen.png?size=88" width="44" height="44" alt="duncanmcqueen" /></a>
  <a href="https://github.com/XiaoCXXX" title="@XiaoCXXX"><img src="https://github.com/XiaoCXXX.png?size=88" width="44" height="44" alt="XiaoCXXX" /></a>
  <a href="https://github.com/savvadesogle" title="@savvadesogle"><img src="https://github.com/savvadesogle.png?size=88" width="44" height="44" alt="savvadesogle" /></a>
  <a href="https://github.com/1830488003" title="@1830488003"><img src="https://github.com/1830488003.png?size=88" width="44" height="44" alt="1830488003" /></a>
  <a href="https://github.com/domm671" title="@domm671"><img src="https://github.com/domm671.png?size=88" width="44" height="44" alt="domm671" /></a>
  <a href="https://github.com/yeweimei" title="@yeweimei"><img src="https://github.com/yeweimei.png?size=88" width="44" height="44" alt="yeweimei" /></a>
  <a href="https://github.com/qqjoyko" title="@qqjoyko"><img src="https://github.com/qqjoyko.png?size=88" width="44" height="44" alt="qqjoyko" /></a>
  <a href="https://github.com/aslater3" title="@aslater3"><img src="https://github.com/aslater3.png?size=88" width="44" height="44" alt="aslater3" /></a>
  <a href="https://github.com/rtlinux" title="@rtlinux"><img src="https://github.com/rtlinux.png?size=88" width="44" height="44" alt="rtlinux" /></a>
  <a href="https://github.com/NINE-99-nine" title="@NINE-99-nine"><img src="https://github.com/NINE-99-nine.png?size=88" width="44" height="44" alt="NINE-99-nine" /></a>
</p>

<details>
<summary>View all 11 contributors &amp; merged PR highlights</summary>

| Contributor | PRs | Key Contributions |
| :--- | :---: | :--- |
| **[@Blackwood416](https://github.com/Blackwood416)** | Maintainer ([#2](https://github.com/Blackwood416/Aila/pull/2), [#3](https://github.com/Blackwood416/Aila/pull/3), [#28](https://github.com/Blackwood416/Aila/pull/28)) | Project creator & core maintainer (SYCL/Aurex backends, DFlash 2, `AilaServer`, Unified Console WebUI, Obsidian TUI, release engineering) |
| **[@duncanmcqueen](https://github.com/duncanmcqueen)** | **7** ([#10](https://github.com/Blackwood416/Aila/pull/10), [#11](https://github.com/Blackwood416/Aila/pull/11), [#15](https://github.com/Blackwood416/Aila/pull/15), [#17](https://github.com/Blackwood416/Aila/pull/17), [#18](https://github.com/Blackwood416/Aila/pull/18), [#24](https://github.com/Blackwood416/Aila/pull/24), [#40](https://github.com/Blackwood416/Aila/pull/40)) | Linux Intel Arc port (`Qwen4Exp`, native `AilaServer` & `AilaWorker`), batched PLE prefetch (`process_madvise`), server deadlock & scheduler decode-window batching fixes, cross-turn `tool_call_id` reuse & Q4E diagnostics |
| **[@XiaoCXXX](https://github.com/XiaoCXXX)** | **7** ([#8](https://github.com/Blackwood416/Aila/pull/8), [#19](https://github.com/Blackwood416/Aila/pull/19), [#20](https://github.com/Blackwood416/Aila/pull/20), [#21](https://github.com/Blackwood416/Aila/pull/21), [#22](https://github.com/Blackwood416/Aila/pull/22), [#35](https://github.com/Blackwood416/Aila/pull/35), [#36](https://github.com/Blackwood416/Aila/pull/36)) | Windows build/server tooling (`dependencies.ps1`, `vswhere`, 32-bit CMake `ze_loader.dll`, `--prefill-chunk-size`), `--process-priority` with Win32 worker inheritance, and Win11/prefix-cache ops docs |
| **[@savvadesogle](https://github.com/savvadesogle)** | **2** ([#33](https://github.com/Blackwood416/Aila/pull/33), [#34](https://github.com/Blackwood416/Aila/pull/34)) | Extended context ceiling up to `1048576` tokens across server/IPC/CLI and per-role `ONEAPI_DEVICE_SELECTOR` for LLM & media workers |
| **[@1830488003](https://github.com/1830488003)** | **2** ([#42](https://github.com/Blackwood416/Aila/pull/42), [#43](https://github.com/Blackwood416/Aila/pull/43), [Aurex#2](https://github.com/Blackwood416/Aurex/pull/2)) | Opt-in `Qwen4Exp` L0 & MTP text decode replay after vision prompts (`AILA_Q4E_VISION_TEXT_REPLAY`, Aurex RoPE delta) and single-stream two-chat prefix retention (`AILA_Q4E_TWO_CHAT_CACHE`) |
| **[@domm671](https://github.com/domm671)** | **1** ([#30](https://github.com/Blackwood416/Aila/pull/30), [Aurex#3](https://github.com/Blackwood416/Aurex/pull/3)) | Fixed `AilaServer` build failure caused by amalgamated `simdjson` zero-header dependency checking; dual-token NF4 MoE weight reuse & L1/L2 tile caching (`RoutedMoeMode`) in Aurex |
| **[@yeweimei](https://github.com/yeweimei)** | **1** ([#23](https://github.com/Blackwood416/Aila/pull/23)) | Cross-platform `stb_image` image decoding on non-Windows platforms |
| **[@qqjoyko](https://github.com/qqjoyko)** | **1** ([#44](https://github.com/Blackwood416/Aila/pull/44)) | Linux hybrid P/E-core physical topology & `pthread_setaffinity_np` pinning (`CpuTilePool`) and Level Zero Sysman live VRAM budget guard (`zesMemoryGetState`) |
| **[@aslater3](https://github.com/aslater3)** | **1** ([#46](https://github.com/Blackwood416/Aila/pull/46)) | Filtered Linux DRM character devices (major 226) via `fstatat` before reading `/proc/<pid>/fdinfo` in GPU telemetry, avoiding large `fanotify` reads and `kswapd` wakeups |
| **[@rtlinux](https://github.com/rtlinux)** | **1** ([#54](https://github.com/Blackwood416/Aila/pull/54), `d8867b4`) | Relaxed `tool_call_id` validation (`/` and `:`), `cache_prompt` prefix-cache control, deferred SSE assistant role delta fixing `llama-benchy` PP metrics ([#51](https://github.com/Blackwood416/Aila/issues/51), [#52](https://github.com/Blackwood416/Aila/issues/52)), and long-session MTP diagnostics |
| **[@NINE-99-nine](https://github.com/NINE-99-nine)** | **1** ([#76](https://github.com/Blackwood416/Aila/pull/76)) | Native C++/SYCL **VoxCPM2** 48 kHz TTS engine (TSLM/RALM/LocEnc/LocDiT/AudioVAE V2), request-level 64-bit deterministic TTS seeding, SHA-256 reference-voice VRAM caching, and Server/WebUI media job tracking |

</details>

---

## 🙏 Credits & License

- **[Aurex](https://github.com/Blackwood416/Aurex)** — ESIMD XMX (`dpasw`) compute kernels & native Level Zero Decode Graph runtime
- **[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)** — NF4 quantization format & LUT reference
- **[Drogon](https://github.com/drogonframework/drogon)** & **[simdjson](https://github.com/simdjson/simdjson)** — High-concurrency HTTP/SSE serving & fast JSON parsing
- **[llama.cpp jinja](https://github.com/ggml-org/llama.cpp/tree/master/common/jinja)** — Native C++ Jinja chat template engine
- **[KaTeX](https://katex.org/)** (MIT) — Offline LaTeX math rendering in WebUI
- **[libsoxr](https://sourceforge.net/projects/soxr/)** (LGPL v2.1) & **[dr_libs](https://github.com/mackron/dr_libs)** — Audio resampling & decoding

See [LICENSE](LICENSE) for details (`third_party/soxr` retains [GNU LGPL v2.1](third_party/soxr/COPYING.LGPL)).
