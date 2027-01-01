# Native MLX Quantization (`mlx_affine` & `mlx_mxfp4`)

Aila natively loads Apple MLX-quantized `.safetensors` checkpoints **zero-conversion** directly from Hugging Face (e.g., `mlx-community/*`) or ModelScope. Instead of dequantizing weights at load time or requiring an offline conversion step, Aila dispatches packed MLX tensors directly to Intel Arc A770 ESIMD/XMX GPU kernels and AVX2 heterogeneous CPU microkernels.

Two MLX quantization formats are supported:

1. **MLX Affine (`mlx_affine`)** — Uniform integer affine quantization (`2`, `3`, `4`, `5`, `6`, or `8`-bit) with per-group `scales` and `biases`.
2. **MLX MXFP4 (`mlx_mxfp4`)** — 4-bit microscaling FP4 (`E2M1`) elements with `E8M0` / `F16` block scales (`group_size=32`).

---

## Format Specification & Auto-Detection

Format detection runs automatically in `ModelSpec.cpp` by inspecting the `quantization` (or `quantization_config`) block in `config.json`:

| Format | Detection Rule (`config.json`) | Weight Storage | Scale / Bias Storage | Supported Bit-Widths & Group Sizes |
| :--- | :--- | :--- | :--- | :--- |
| **`mlx_affine`** | `mode: "affine"` (or omitted `quant_method`), `bits ∈ {2, 3, 4, 5, 6, 8}`, `group_size > 0` | `U32` packed integer weights (`DT_U32`) | Per-group `scales` and `biases` (`BF16`, `F32`, or `F16` for 8-bit) | `2, 3, 4, 5, 6, 8`-bit; `group_size > 0` (typically `64`) |
| **`mlx_mxfp4`** | `mode: "mxfp4"`, `bits == 4`, `group_size == 32` | 4-bit `E2M1` FP4 packed in `uint8` / `uint32` | Block scales in `E8M0` / `F16` | `4`-bit only; `group_size == 32` |

### MLX Affine (`mlx_affine`) Layout
In `mlx_affine`, each quantized linear layer stores:
- `weight`: `uint32` (`DT_U32`) packed sub-byte or byte-aligned integers along the inner dimension.
- `scales`: per-group scaling factor (`BF16`, `F32`, or `F16` for 8-bit).
- `biases`: per-group additive zero-point offset (`BF16`, `F32`, or `F16` for 8-bit).

Dequantization follows the affine formulation $w = q \cdot \text{scale} + \text{bias}$ per group, fused directly into GPU register loads during GEMV/GEMM execution. For dense architectures (`Qwen3`, `Qwen3.5`), fused QKV and Gate+Up projections are constructed directly from packed MLX tensors via `MlxAffineLinear::init_fused_rows` without intermediate dequantization.

### MLX MXFP4 (`mlx_mxfp4`) Layout
In `mlx_mxfp4`, weights use 4-bit microscaling floating-point (`E2M1`) packed in `uint8`/`uint32` with 32-element block scaling (`group_size=32`) stored as `E8M0` / `F16` scales.

---

## Supported Model Families

See [Supported Models](../getting-started/Supported_Models.md) for the complete compatibility matrix. Below is the MLX support breakdown across Aila model families:

| Model Family | Example Checkpoint | Format & Bit-Width | Auto-Dispatch Model ID | Execution Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen3` Dense** | `mlx-community/Qwen3-*` | `mlx_affine`: **2 / 3 / 4 / 5 / 6 / 8-bit** | `qwen3_nf4` | `MlxAffineLinear` with fused QKV & Gate+Up projections (`init_fused_rows`). |
| **`Qwen3.5` Hybrid** | `mlx-community/Qwen3.5-*` | `mlx_affine`: **2 / 3 / 4 / 5 / 6 / 8-bit** | `qwen35_nf4` | `MlxAffineLinear` for linear layers; vision tower layers remain `BF16` when present. |
| **`Qwen4Exp`** | `mlx-community/Qwen4-35B-A3B-4bit` | `mlx_affine`: **4-bit, `group_size=64`** | `qwen4exp_nf4` | ESIMD Level Zero decode GEMV, online-dequant MLX4 XMX MoE prefill, AVX2 Q8 cold-expert CPU forward; supports DFlash 2 target + online MLX affine draft quantization. See [Qwen4Exp on A770](Qwen4Exp_A770.md). |
| **`MuseGlimmer`** | `Muse-Glimmer-1.5-30B` (MLX4) | `mlx_affine`: **4-bit, `group_size=64`** | `muse_glimmer_mlx4` | Aurex `M <= 16` MLX4 burst/SwiGLU, sub-layer GPU/CPU MLP split with AVX2 Q8-g64 group-major packed microkernel, interleaved Copy Engine offload, and INT4 `fractional_q4` DFlash 2. See [MuseGlimmer on A770](MuseGlimmer_A770.md). |
| **`MistralLarge5`** | `NemoChonk-Nano-95B-A7B-Preview` (MXFP4) | `mlx_mxfp4`: **4-bit, `group_size=32`** | `mistral_large5_mxfp4` | W1-only GPU `AdaptiveCache`, sparse `W2_col` large-page `HostArena`, AVX2 CPU overlap, heterogeneous ESIMD prefill, and native Level Zero decode graph. See [MistralLarge5 on A770](MistralLarge5_A770.md). |
| **`Dory2`** | Nemotron-Labs Dory 2.0 4B (MLX) | `mlx_affine`: **2 / 3 / 4 / 5 / 6 / 8-bit** | `dory2_mlx` | Looped hybrid (Gated DeltaProduct + NoPE GQA + ReLU² MLP, 1..4 loops) with fused `MlxAffineLinear` projections and native Level Zero Regular Command List decode graph. |

> **Note:** On `Qwen3` (`qwen3_nf4`), `Qwen3.5` (`qwen35_nf4`), and `Qwen4Exp` (`qwen4exp_nf4`), Aila reuses the `*_nf4` dispatch families while internally routing MLX checkpoints through native `mlx_affine` paths—no NF4 re-quantization occurs.

---

## Compute Path Architecture

Aila separates MLX inference into three specialized execution paths so that neither memory bandwidth (decode) nor compute throughput (prefill) nor 16 GB VRAM capacity (large MoE offload) becomes a bottleneck:

### 1. GPU Decode (`M = 1` / Small `M`)
- **Kernel Path:** `aurex::gemv_mlx_affine_bf16` and Aurex ESIMD XMX burst kernels (`M <= 16`).
- **Execution:** Packed `U32` weights, `scales`, and `biases` are read directly from VRAM into registers, dequantized inline, and accumulated without writing dequantized tensors back to global memory.
- **Graph Capture:** Supported families (`Qwen4Exp`, `MistralLarge5`, `Dory2`) integrate the MLX decode path into native Level Zero command graphs to eliminate per-token host launch overhead.

### 2. GPU Prefill (Large `M`)
- **Kernel Path:** `aurex::gemm_mlx_affine_bf16` and online-dequant XMX MoE GEMM.
- **Zero Persistent BF16 Materialization:** Unlike loaders that materialize full BF16 weights in VRAM before GEMM, Aila's XMX kernels dequantize `mlx_affine` / `mlx_mxfp4` weights online during GEMM execution. Peak VRAM stays bounded by the packed checkpoint size plus runtime buffers.

### 3. Heterogeneous CPU Offload (Models Exceeding 16 GB VRAM)
For large MoE checkpoints that exceed a single A770's 16 GB VRAM (`Qwen4Exp`, `MuseGlimmer`, `MistralLarge5`):
- **CPU Ops:** `MlxAffineCpuOps`, `Qwen4ExpCpuExpertOps`, and `MistralLarge5CpuExpertOps` execute offloaded or cold experts on the host CPU.
- **Microkernels:** Host-side weights are repacked into **AVX2 Q8 group-major packed microkernels** (e.g., Q8-g64 for `MuseGlimmer`, cold-expert Q8 for `Qwen4Exp`) and backed by a **Large Pages `HostArena`** (e.g., sparse `W2_col` placement in `MistralLarge5`) to minimize TLB misses.
- **Overlap & Residency:** Hot experts remain in GPU VRAM via `AdaptiveCache` (such as W1-only GPU caching on `MistralLarge5`) or interleaved Copy Engine transfers (`MuseGlimmer`), overlapping host AVX2 expert execution with GPU compute.

---

## DFlash 2 Speculative Decoding & Online MLX Quantization

When pairing a target model with a DFlash 2 speculative drafter (`--dflash2-model`), Aila can quantize a `BF16` DFlash 2 drafter **online at load time** into `mlx_affine` format using `--dflash2-quant` or the `AILA_DFLASH2_QUANT` environment variable.

Supported `--dflash2-quant` / `AILA_DFLASH2_QUANT` values:
- **MLX Affine options:** `mlx2`, `mlx3`, `mlx4`, `mlx4-all`, `mlx5`, `mlx6`, `mlx8`
- **Other supported formats:** `nf4` / `q2` (default), `bf16`, `q1`, `q3`

This is particularly useful when running `mlx-community` target checkpoints that omit built-in Multi-Token Prediction (MTP) heads:

- Supply the MLX target checkpoint as the main model and attach an external drafter with `--dflash2-model`.
- Select `--dflash2-quant mlx4` (or `mlx4-all`, `mlx2`–`mlx8`) to keep the drafter footprint compact and aligned with the target's MLX affine compute path.

For full CLI flags and server startup syntax, see the [Inference Server Guide](../serving/inference-server.md). For environment variable precedence and runtime knobs, see [Environment Variables](../internals/Environment_Variables.md).

---

## MLX Checkpoints vs. bitsandbytes NF4

| Aspect | Native MLX (`mlx_affine` / `mlx_mxfp4`) | bitsandbytes NF4 (`nf4`) |
| :--- | :--- | :--- |
| **Conversion Workflow** | **Zero conversion.** Load `mlx-community/*` or ModelScope MLX safetensors directly. | Requires NF4-quantized weights (`bitsandbytes` format) or conversion. |
| **Bit-Width Flexibility** | **2 / 3 / 4 / 5 / 6 / 8-bit** on `Qwen3` and `Qwen3.5`, allowing explicit VRAM-vs-perplexity trade-offs. | Fixed 4-bit NormalFloat (`NF4`). |
| **Scale / Bias Model** | Linear affine (`scales` + `biases`) in `mlx_affine`; microscaling `E2M1`/`E8M0` (`gs=32`) in `mlx_mxfp4`. | 4-bit blockwise NF4 quantization. |
| **Built-in MTP Heads** | Community checkpoints (e.g., `mlx-community/Qwen4-35B-A3B-4bit`) often strip built-in MTP heads; pair with `--dflash2-model` for speculative decoding. | Depends on upstream checkpoint packaging. |

---

## Benchmarks (Intel Arc A770 16 GB, Windows 11)

Measured on **Intel Arc A770 16 GB** (Windows 11, 18C Xeon / 64 GB RAM, `Aila.exe`, greedy, warmup enabled).

### Large MLX Models (Heterogeneous GPU + Host Arena)

| Model | Format & Size | Workload | Prefill | Decode | Notes |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **NemoChonk-Nano-95B-A7B-Preview** (`mistral_large5_mxfp4`) | MLX `mxfp4` 4-bit (`56.7 GB`) | `pp=2048, tg=128` | **771.7 tok/s** *(814.2 warm)* | **39.7 tok/s** *(41.4 warm)* | Peak VRAM `14.34 GB`; W1 GPU cache + LargePages `W2_col` arena |
| **NemoChonk-Nano-95B-A7B-Preview** (`mistral_large5_mxfp4`) | MLX `mxfp4` 4-bit (`56.7 GB`) | `pp=8192, tg=64` | **564.8 tok/s** | **32.9 tok/s** | `14.50 s` 8K prefill |
| **Muse-Glimmer-1.5-30B** (`muse_glimmer_mlx4`) | MLX `affine` 4-bit (`19.5 GB`) | `pp=2048, tg=128` | **700.2 tok/s** | **16.6 tok/s** | Peak VRAM `13.80 GB`; sub-layer GPU/CPU MLP split |
| **Muse-Glimmer-1.5-30B** (`muse_glimmer_mlx4`) | MLX `affine` 4-bit (`19.5 GB`) | `pp=8192, tg=64` | **390.8 tok/s** | **16.5 tok/s** | Flat decode speed via Split-K GQA FlashDecoding |
| **Muse-Glimmer-1.5-30B + INT4 DFlash 2** | MLX4 + `fractional_q4` (`B=16`) | Code prompt (`tg=256`) | — | **29.3 tok/s** | **`1.76×`** vs single-token (`EAL=2.66`, draft VRAM `1,320 MB`, total `13.85 GB`) |
| **Qwen4-35B-A3B-4bit** (`qwen4exp_nf4`) | MLX `affine` 4-bit (`32.2 GB`) | `pp=2048, tg=128` (`--ple-host-ram`) | **1,641.0 tok/s** | **90.4 tok/s** | Native L0 decode + online-dequant XMX MoE prefill |
| **Qwen4-35B-A3B-4bit** (`qwen4exp_nf4`) | MLX `affine` 4-bit (`32.2 GB`) | `pp=8192, tg=64` (`--ple-host-ram`) | **2,655.1 tok/s** | **84.6 tok/s** | `3.09 s` 8K prefill; Peak VRAM `13.67 GB` |
| **Qwen4-35B-A3B-4bit + DFlash 2** (`--dflash2-quant mlx4`) | MLX4 + online MLX4 drafter (`B=8`) | Code prompt (`tg=256`) | — | **117.1 tok/s** | `EAL=3.19`, draft VRAM `159.0 MB`, total VRAM `13.66 GB` |

### Small MLX Models Across Bit-Widths (`pp=2048, tg=256`, Greedy)

| Model | Bit-Width (`gs=64`) | On-Disk Size | Prefill (`pp=2048`) | Decode (`tg=256`) |
| :--- | :---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`mlx-community`) | 3-bit | 0.56 GB | 6,839.2 tok/s | **192.5 tok/s** |
| **Qwen3.5-0.8B** (`mlx-community`) | 4-bit | 0.65 GB | **7,753.6 tok/s** | **192.4 tok/s** |
| **Qwen3.5-0.8B** (`mlx-community`) | 6-bit | 0.84 GB | 7,424.7 tok/s | 174.1 tok/s |
| **Qwen3.5-0.8B** (`mlx-community`) | 8-bit | 1.03 GB | 7,708.4 tok/s | 170.8 tok/s |
| **Qwen3-0.6B** (`mlx-community`) | 3-bit | 0.28 GB | 3,703.8 tok/s | **144.7 tok/s** |
| **Qwen3-0.6B** (`mlx-community`) | 4-bit | 0.35 GB | **3,772.5 tok/s** | **144.4 tok/s** |
| **Qwen3-0.6B** (`mlx-community`) | 6-bit | 0.50 GB | 3,709.1 tok/s | 135.8 tok/s |
| **Qwen3-0.6B** (`mlx-community`) | 8-bit | 0.65 GB | 3,764.3 tok/s | 136.0 tok/s |

---

## Related Documentation

- [Supported Models](../getting-started/Supported_Models.md)
- [Qwen4Exp on Intel Arc A770](Qwen4Exp_A770.md)
- [MuseGlimmer on Intel Arc A770](MuseGlimmer_A770.md)
- [MistralLarge5 on Intel Arc A770](MistralLarge5_A770.md)
- [Inference Server Guide](../serving/inference-server.md)
- [Environment Variables](../internals/Environment_Variables.md)
