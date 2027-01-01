# Supported Models & Quantization Formats

> Back to [Project Overview](../../README.md) ([简体中文](../../README_zh.md)) · Related: [MLX Quantization](../models/MLX_Quantization.md) · [Inference Server](../serving/inference-server.md) · [Multi-GPU Serving](../serving/multi-gpu.md) · [Environment Variables](../internals/Environment_Variables.md)

This page is the authoritative reference for model families, verified checkpoints, quantization formats, speculative drafters, and multimodal backends supported by **Aila** on **Intel Arc (DG2 / Xe-HPG)** GPUs. A machine-readable companion catalog (`schemaVersion: 1`, using direct upstream URLs) is also available at [model-catalog.json](model-catalog.json).

---

## 1. Overview & Quantization Support Summary

Aila loads weights directly from standard Hugging Face and ModelScope `safetensors` directories without an intermediate engine-specific binary conversion step for supported LLM/VLM/Audio formats:

| Format | Precision / Layout | Loading Mode | Primary Backends | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **bitsandbytes NF4** | 4-bit NormalFloat (`blocksize=64`) | Zero-conversion native load | `qwen3_nf4`, `qwen35_nf4`, `qwen4exp_nf4`, `diffusion_gemma_nf4`, `qwen3_asr`, `qwen3_forced_aligner` | Export custom checkpoints with [`tools/export/export_bnb_nf4.py`](../../tools/export/export_bnb_nf4.py) |
| **Apple MLX (`affine`)** | 2 / 3 / 4 / 5 / 6 / 8-bit (`gs=64` typical) | Zero-conversion native load | `qwen3_nf4` (auto), `qwen35_nf4` (auto), `qwen4exp_nf4` (auto), `muse_glimmer_mlx4`, `dory2_mlx` | See [MLX Quantization Guide](../models/MLX_Quantization.md) |
| **Apple MLX (`mxfp4`)** | 4-bit Microscaling FP4 (`gs=32`) | Zero-conversion native load | `mistral_large5_mxfp4` | Block-scaled FP4 weights with UE8M0 scales; see [MLX Quantization Guide](../models/MLX_Quantization.md) |
| **BF16 / FP16 / FP32** | Unquantized floating-point | Native load | `qwen3_bf16`, `qwen35_bf16`, `dory2_bf16`, `qwen3_asr`, `qwen3_forced_aligner`, `qwen3_tts`, `voxcpm2`, `yolo26` | `yolo26` (FP16) and `voxcpm2` AudioVAE V2 (FP32) require weight preparation scripts |

| **compressed-tensors AWQ W4A16** | Routed experts INT4 symmetric `gs=128` (`pack-quantized`), dense BF16 (opt-in MLX8 dense via `AILA_Q4E_AWQ_DENSE_MLX8=1`) | Zero-conversion native load (native g128 slot layout with dedicated Aurex/AVX2 AWQ kernels); built-in MTP from checkpoint's BF16 MTP head | `qwen4exp_nf4` (auto) | [`kfcVme50/Qwen4-35B-A3B-AWQ-W4A16`](https://modelscope.cn/models/kfcVme50/Qwen4-35B-A3B-AWQ-W4A16); see [Qwen4Exp_A770.md](../models/Qwen4Exp_A770.md) |
| **Apple MLX mixed per-tensor affine (oQ4e)** | Per-tensor 4/6/8-bit affine (g32/g64/g128); Qwen4Exp exact 4b g32 n-gram shards | Native mixed-precision load (`language_model.model.*` prefix, exact g128->g64 shared-expert expansion) | `qwen4exp_nf4` (auto) | [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp); see [Qwen4Exp_A770.md](../models/Qwen4Exp_A770.md) |

In `AilaServer` and the CLI, `--backend auto` (default) inspects the checkpoint directory (`config.json` / `quantize_config.json` / `safetensors` metadata) and selects the matching backend automatically. For `qwen3`, `qwen3.5`, and `qwen4exp`, the `*_nf4` backend handles BNB NF4, MLX, and (for Qwen4Exp) compressed-tensors W4A16 AWQ checkpoints transparently.

---

## 2. Text & Vision-Language Models (LLM / VLM)

### 2.1 MLX Quantized Checkpoints (Zero-Conversion, Verified on Arc A770 16 GB)

| Model | Checkpoint | Backend ID (`--backend`) | Architecture | Quantization & Footprint | Modality & Notes | Guide |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NemoChonk-Nano-95B-A7B-Preview-MLX-4bit** | [ModelScope (`Xylolabs`)](https://modelscope.cn/models/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit) | `mistral_large5_mxfp4` | 40L Hybrid (Linear GDP + Sparse DSA + 512E MoE, 95B total / 7B active) | MLX `mxfp4` (`4-bit`, `gs=32`, ~56.7 GB) | Text-only currently; Tekken v15 (`[THINK]` / tool calling); upstream `mistralai/NemoChonk-Nano-95B-A7B-Preview` | [MistralLarge5_A770.md](../models/MistralLarge5_A770.md) |
| **Muse-Glimmer-1.5-30B-MLX-4bit** | [HF (`mlx-community`)](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit) | `muse_glimmer_mlx4` | 52L Dense GQA (Sliding `2048` + Full) | MLX `affine` (`4-bit`, `gs=64`, ~19.5 GB) | Text-only currently; pairs with DFlash 2 INT4/BF16 assistant drafter; upstream `meta-models/Muse-Glimmer-1.5-30B` | [MuseGlimmer_A770.md](../models/MuseGlimmer_A770.md) |
| **Qwen4-35B-A3B-4bit** | [HF (`mlx-community`)](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) | `qwen4exp_nf4` *(auto-detects MLX4)* | 40L MoE Hybrid (30 GDN + 10 QSA, 256E, PLE) | MLX `affine` (`4-bit`, `gs=64`, ~32.2 GB) | Text + Vision; omits built-in MTP head—pair with `--dflash2-model` for speculative decoding | [Qwen4Exp_A770.md](../models/Qwen4Exp_A770.md) |
| **Qwen4-35B-A3B-AWQ-W4A16** | [ModelScope (`kfcVme50/Qwen4-35B-A3B-AWQ-W4A16`)](https://modelscope.cn/models/kfcVme50/Qwen4-35B-A3B-AWQ-W4A16) | `qwen4exp_nf4` *(auto-detects compressed-tensors INT4 g128)* | 40L MoE Hybrid (30 GDN + 10 QSA, 256E, PLE) | Routed experts INT4 W4A16 `gs=128`, dense BF16 (~64 GB on disk) | Text-only (vision disabled); native L0 decode + XMX prefill; built-in MTP supported (converts BF16 MTP head to nested NF4 at load); opt-in `AILA_Q4E_AWQ_DENSE_MLX8=1` | [Qwen4Exp_A770.md](../models/Qwen4Exp_A770.md) |
| **Qwen4-35B-A3B-oQ4e-mtp** | [ModelScope (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`)](https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | `qwen4exp_nf4` *(auto-detects mixed MLX affine)* | 40L MoE Hybrid (30 GDN + 10 QSA, 256E, PLE) | Mixed MLX affine: experts/ngram 4-bit, dense 8-bit, shared 8-bit g128, lm_head 6-bit (~35 GB on disk) | Text-only MVP (vision/MTP not yet enabled); native L0 decode + XMX prefill; `--no-mtp` | [Qwen4Exp_A770.md](../models/Qwen4Exp_A770.md) |
| **Qwen3.5-0.8B MLX (3/4/6/8-bit)** | [3-bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-3bit) / [4-bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit) / [6-bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-6bit) / [8-bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-8bit) | `qwen35_nf4` *(auto-detects MLX)* | Hybrid (GQA + DeltaNet) | MLX `affine` (`gs=64`): ~0.56 / ~0.65 / ~0.84 / ~1.03 GB | Vision supported on vision-equipped checkpoints; backend supports any 2/3/4/5/6/8-bit MLX `affine` (`gs=64`) checkpoint in the Qwen3.5 family | [MLX_Quantization.md](../models/MLX_Quantization.md) |
| **Qwen3-0.6B MLX (3/4/6/8-bit)** | [3-bit](https://huggingface.co/mlx-community/Qwen3-0.6B-3bit) / [4-bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) / [6-bit](https://huggingface.co/mlx-community/Qwen3-0.6B-6bit) / [8-bit](https://huggingface.co/mlx-community/Qwen3-0.6B-8bit) | `qwen3_nf4` *(auto-detects MLX)* | Dense GQA | MLX `affine` (`gs=64`): ~0.28 / ~0.35 / ~0.50 / ~0.65 GB | Text-only; supports 2/3/4/5/6/8-bit MLX `affine` across the Qwen3 dense family | [MLX_Quantization.md](../models/MLX_Quantization.md) |
| **Dory 2.0 4B MLX** | Nemotron-Labs Dory 2.0 4B (MLX affine) | `dory2_mlx` | Looped Hybrid (Gated DeltaProduct + NoPE GQA + ReLU² MLP, 1..4 loops) | MLX `affine` (2/3/4/5/6/8-bit, `gs=64` typical) | Text-only; native Level Zero decode graph, single-GPU only | [MLX_Quantization.md](../models/MLX_Quantization.md) |

### 2.2 bitsandbytes NF4 & BF16 Checkpoints (Verified)

| Model | Checkpoint | Backend ID (`--backend`) | Architecture | Format | Capabilities & Notes | Guide |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B-BNB-NF4** | [ModelScope (`Blackwood416`)](https://www.modelscope.cn/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4) | `qwen4exp_nf4` | 40L MoE Hybrid (30 GDN + 10 QSA, 256E, PLE) | BNB NF4 | Vision ✅, built-in MTP ✅, DFlash 2 ✅, Multi-GPU PP/DP/PD ✅, 262K–512K INT8 KV | [Qwen4Exp_A770.md](../models/Qwen4Exp_A770.md) |
| **Qwen3.8-Flash-Next-BNB-NF4-v2** | [ModelScope (`Blackwood416`)](https://www.modelscope.cn/models/Blackwood416/Qwen3.8-Flash-Next-BNB-NF4-v2) | `qwen4exp_nf4` | 48L MoE Hybrid (36 GDN + 12 QSA, 512E, PLE) | BNB NF4 | Vision ✅, built-in MTP ✅ | [Qwen4Exp_A770.md](../models/Qwen4Exp_A770.md) |
| **Qwen3.5-0.8B / 4B (with Vision)** | [0.8B NF4](https://huggingface.co/Blackwood416/Qwen3.5-0.8B-BNB-NF4-with-vision) / [4B NF4](https://huggingface.co/Blackwood416/Qwen3.5-4B-BNB-NF4-with-vision) | `qwen35_nf4` / `qwen35_bf16` | Hybrid (GQA + DeltaNet) | BNB NF4, BF16 | Vision ✅, Continuous Batching ✅, DFlash 2 (4B) ✅ | — |
| **Qwen3-0.6B / 4B** | [0.6B NF4](https://huggingface.co/Blackwood416/Qwen3-0.6B-BNB-NF4) / [4B NF4](https://huggingface.co/Blackwood416/Qwen3-4B-BNB-NF4) | `qwen3_nf4` / `qwen3_bf16` | Dense GQA | BNB NF4, BF16 | Text-only, Continuous Batching ✅ | — |
| **Dory 2.0 4B** | Nemotron-Labs Dory 2.0 4B | `dory2_bf16` | Looped Hybrid (Gated DeltaProduct + NoPE GQA + ReLU² MLP, 1..4 loops) | BF16 | Text-only, single-GPU only | — |
| **DiffusionGemma-26B-A4B-it-BNB-NF4** | [ModelScope (`Blackwood416`)](https://www.modelscope.cn/models/Blackwood416/DiffusionGemma-26B-A4B-it-BNB-NF4) | `diffusion_gemma_nf4` | Block Diffusion (Gemma 4 + MoE) | BNB NF4 | Vision ✅ | [DiffusionGemma_A770.md](../models/DiffusionGemma_A770.md) |

---

## 3. Speculative Decoding Drafters (DFlash 2)

Pass `--dflash2-model <path>` to enable DFlash 2 block-parallel speculative decoding in the CLI or `AilaServer`. DFlash 2 supports both greedy decoding and lossless speculative rejection sampling (`temperature > 0`, `top_p`, `top_k <= 64`) and is mutually exclusive with built-in MTP on `qwen4exp_nf4`.

| Drafter Model | Checkpoint | Target Model(s) | Architecture & Block Size | Quantization Options (`--dflash2-quant`) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B-INT4-assistant** | [HF (`meta-models`)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | `Muse-Glimmer-1.5-30B-MLX-4bit` | Block-parallel drafter (`B=16`) | Pre-quantized `fractional_q4` (1.75 GB) | **Recommended** for 16 GB Arc A770 |
| **Muse-Glimmer-1.5-30B-assistant** | [HF (`meta-models`)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | `Muse-Glimmer-1.5-30B-MLX-4bit` | Block-parallel drafter (`B=16`) | BF16 (5.54 GB) | Higher VRAM footprint than the INT4 assistant |
| **Qwen4-35B-A3B-Dflash2** | [HF (`RadixArk`)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) / [ModelScope](https://www.modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) | `Qwen4-35B-A3B` (BNB NF4 & MLX 4-bit) | 5L causal drafter (`B=8`, `sw=2048`) | Online NF4 (default), MLX affine (`mlx4`, etc.), or BF16 | Restores speculative acceleration on `mlx-community/Qwen4-35B-A3B-4bit` (which omits MTP) |
| **Qwen3.5-4B-DFlash2** | [HF (`nchapman`)](https://huggingface.co/nchapman/Qwen3.5-4B-DFlash2) / [vLLM Mirror](https://huggingface.co/vllm/Qwen3.5-4B-DFlash2) | `Qwen3.5-4B` (BNB NF4 / BF16 / MLX) | 5L bidirectional drafter (`B=16`) | Online NF4 (default) or BF16 | Pairs with `qwen35_nf4` / `qwen35_bf16` |

---

## 4. Audio (ASR, Forced Alignment, TTS) & Vision Detection

These models can be run standalone via CLI/`AilaServer` (`--model` or modality flags) or co-hosted alongside an LLM in `AilaServer` (`--asr-model`, `--align-model`, `--tts-model`, `--yolo-model`).

| Model | Checkpoint / Docs | Backend ID (`--backend`) | Architecture | Format | Capabilities & Preparation | Guide |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen3-ASR-0.6B / 1.7B** | [0.6B NF4](https://huggingface.co/Blackwood416/Qwen3-ASR-0.6B-BNB-NF4) / [1.7B NF4](https://huggingface.co/Blackwood416/Qwen3-ASR-1.7B-BNB-NF4) | `qwen3_asr` | Dense + Audio Encoder | BNB NF4, BF16 | Offline & streaming ASR (`/v1/audio/transcriptions`) | [inference-server.md](../serving/inference-server.md) |
| **Qwen3-ForcedAligner-0.6B** | [0.6B NF4](https://huggingface.co/Blackwood416/Qwen3-ForcedAligner-0.6B-BNB-NF4) | `qwen3_forced_aligner` | Dense + Audio Encoder | BNB NF4, BF16 | Word-level forced audio/text alignment | [inference-server.md](../serving/inference-server.md) |
| **Qwen3-TTS-12Hz-0.6B / 1.7B** | [0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) / [1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | `qwen3_tts` | Talker + Mimi Vocoder | BF16 | Base (ICL / x-vector zero-shot cloning), CustomVoice, VoiceDesign; 24 kHz streaming PCM | [inference-server.md](../serving/inference-server.md) |
| **VoxCPM2** | [OpenBMB/VoxCPM2](https://huggingface.co/OpenBMB/VoxCPM2) | `voxcpm2` | TSLM + RALM + LocDiT + AudioVAE V2 | BF16 (LM/DiT), FP32 (VAE) | 48 kHz streaming TTS; **requires derived AudioVAE weights** ([`tools/export/convert_voxcpm2_vae.py`](../../tools/export/convert_voxcpm2_vae.py)) | [VoxCPM2_A770.md](../models/VoxCPM2_A770.md) |
| **YOLO26 (`n/s/m/l/x`)** | [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) | `yolo26` | End-to-End NMS-Free Detector (`640×640`) | FP16 | Real-time object detection (`/v1/vision/detections`); **requires Aila weight conversion** | [YOLO26.md](../models/YOLO26.md) |

---

## 5. Backend & Feature Support Matrix

| Model Family | Supported Quant Formats | `--backend` IDs | L0 Decode Graph | DFlash 2 / MTP | Vision | Continuous Batching | Multi-GPU (`AilaServer`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`qwen3`** | BNB NF4, MLX affine (2/3/4/5/6/8-bit), BF16 | `qwen3_nf4`, `qwen3_bf16` | ✅ | ❌ / ❌ | ❌ | ✅ (`--decode-batch-size 1..4`) | `DP` |
| **`qwen35`** | BNB NF4, MLX affine (2/3/4/5/6/8-bit), BF16 | `qwen35_nf4`, `qwen35_bf16` | ✅ | ✅ (4B, `B=16`) / ❌ | ✅ | ✅ (`--decode-batch-size 1..4`) | `DP` |
| **`qwen4exp`** | BNB NF4, MLX affine (4-bit and mixed per-tensor oQ4e), compressed-tensors AWQ W4A16 INT4 g128 (text-only, native L0 decode, built-in MTP) | `qwen4exp_nf4` | ? | ? (`B=8`) / ? (MTP; enabled for AWQ, disabled for oQ4e) | ? (vision disabled for AWQ/oQ4e) | ? (`--decode-batch-size 1..4`) | `PP`, `DP`, `PD` |
| **`muse_glimmer`** | MLX affine (4-bit, `gs=64`) | `muse_glimmer_mlx4` | ✅ | ✅ (`B=16`) / ❌ | ❌ | ✅ (`--decode-batch-size 1..4`) | `DP` (`PP` is `qwen4exp_nf4` only; `PD` unsupported) |
| **`mistral_large5`** | MLX `mxfp4` (4-bit, `gs=32`) | `mistral_large5_mxfp4` | ✅ | ❌ / ❌ | ❌ | ❌ | `DP` (`PP` is `qwen4exp_nf4` only; `PD` unsupported) |
| **`dory2`** | MLX affine (2/3/4/5/6/8-bit), BF16 | `dory2_bf16`, `dory2_mlx` | ✅ (`dory2_mlx`) | ❌ / ❌ | ❌ | ❌ | Single-GPU only |
| **`diffusion_gemma`** | BNB NF4 | `diffusion_gemma_nf4` | ❌ | ❌ / ❌ (block diffusion) | ✅ | ❌ | Single-GPU only |
| **Audio / Detection** | BNB NF4 / BF16 / FP32 (`voxcpm2` VAE) / FP16 (`yolo26`) | `qwen3_asr`, `qwen3_forced_aligner`, `qwen3_tts`, `voxcpm2`, `yolo26` | — | — | Detection (`yolo26`) | — | Dedicated worker selector (`ONEAPI_DEVICE_SELECTOR`) |

> [!NOTE]
> - `PP` (`--pp-devices`) currently supports `qwen4exp_nf4` only.
> - On `qwen4exp_nf4`, `--kv-type auto` selects **INT8 KV + QSA KV streaming** automatically when `--context > 65536`.
> - For runtime tuning knobs (`AILA_*`), see [Environment_Variables.md](../internals/Environment_Variables.md) and [multi-gpu.md](../serving/multi-gpu.md).

---

## 6. Exporting Custom BNB NF4 Checkpoints

If a Hugging Face checkpoint is only published in BF16/FP16 and you want a bitsandbytes NF4 copy for Aila, use [`tools/export/export_bnb_nf4.py`](../../tools/export/export_bnb_nf4.py) from the repository root (requires `torch`, `transformers`, and `bitsandbytes` with Intel XPU support):

```bash
# Text-only or ASR model
python tools/export/export_bnb_nf4.py --source Qwen/Qwen3-ASR-1.7B --output ./models/Qwen3-ASR-1.7B-BNB-NF4

# Multimodal (Vision-Language) model
python tools/export/export_bnb_nf4.py --source Qwen/Qwen3.5-4B --output ./models/Qwen3.5-4B-BNB-NF4-with-vision --vision
```

For MLX checkpoints (`affine` 2/3/4/5/6/8-bit and `mxfp4` 4-bit), no export script is needed—download the safetensors directory directly and load it with `--backend auto` (or the corresponding backend ID). See [MLX Quantization](../models/MLX_Quantization.md) for format details and memory layout.
