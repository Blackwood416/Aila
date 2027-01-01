# Muse-Glimmer-1.5-30B on Intel Arc A770 (16 GB)

This document describes the architecture, memory layout, kernel pipeline, speculative decoding integration, and operational runbook for running **Muse-Glimmer-1.5-30B** (Meta Superintelligence Labs, Apache 2.0) on a single **Intel Arc A770 (16 GB VRAM)** using Aila's `muse_glimmer_mlx4` backend (`MuseGlimmerBackend`).

> [!NOTE]
> **Text-Only Support:** In Aila, Muse-Glimmer-1.5-30B currently runs in **text-only** mode. Any `vision` layers present in the checkpoint are skipped during model loading.

---

## Target Model & Quantized Artifact

- **Base Model:** Muse-Glimmer-1.5-30B (Meta Superintelligence Labs, Apache 2.0)
- **Quantized Weights:** [mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit)
  - **On-disk footprint:** ~19.54 GB
  - **Format:** 4-bit MLX affine quantization (`group_size=64`)

For general background on MLX affine quantization in Aila, see [MLX_Quantization.md](MLX_Quantization.md).

---

## Model Architecture (`muse_glimmer_text`)

Muse-Glimmer-1.5-30B uses a 52-layer dense Grouped-Query Attention (GQA) Transformer architecture with a hybrid sliding-window / full-attention schedule and untied embeddings.

| Parameter | Value | Notes |
| --- | --- | --- |
| Layers | `52` | Hybrid 3:1 sliding/full pattern |
| Hidden size | `6656` | — |
| Intermediate size | `19968` | SiLU SwiGLU MLP |
| Attention heads (`num_attention_heads`) | `32` | Dense GQA |
| KV heads (`num_key_value_heads`) | `2` | 16:1 Q:KV ratio |
| Head dimension (`head_dim`) | `128` | — |
| Vocabulary size (`vocab_size`) | `202048` | Untied embeddings (`tie_word_embeddings=false`) |
| Max position embeddings | `1048576` | 1M context window |
| `bos_token_id` | `200000` | — |
| `eos_token_id` | `[200001, 200008]` | `<|end_of_text|>`, `<|eot|>` |

### Hybrid Attention & Numerical Details

- **Attention Pattern (3:1 repeating across 52 layers):**
  - 3 consecutive **sliding-window** layers (`sliding_window=2048`, `rope_theta=500000.0`)
  - Followed by 1 **full-attention** layer (`rope_theta=0` / NoPE)
- **Scaling, Normalization & Softcapping:**
  - `qk_scale_factor=3.87`
  - `output_multiplier=0.19611613513818404`
  - `final_logit_softcapping=20.0`
  - `rms_norm_eps=1e-5`
  - `post_norm_eps=1e-8`

---

## A770 16 GB Heterogeneous Memory & Compute Architecture

At ~19.54 GB on disk, the 4-bit MLX weights exceed the 16 GB VRAM capacity of a single Intel Arc A770—especially once KV cache, activations, runtime buffers, and an optional DFlash 2 drafter are accounted for. `MuseGlimmerBackend` (`--backend muse_glimmer_mlx4`) solves this via a four-part heterogeneous architecture:

```mermaid
flowchart LR
    GPU["Intel Arc A770 (16 GB VRAM)<br/>Embeddings, LM Head, All Attention,<br/>Full-GPU Layers + Split MLP GPU Slices"]
    CE["Interleaved Copy Engine<br/>(AILA_MG_STAGING_SLOTS = 1..2)"]
    CPU["Host LargePages Arena (MEM_LARGE_PAGES)<br/>Q8-g64 Packed Split MLP Slices<br/>AVX2 MlxAffineCpuOps (hpack4_epi32 Reduction)"]

    GPU <-->|"Overlap hidden states &<br/>partial MLP outputs"| CE
    CE <-->|"DMA transfer"| CPU
```

### 1. Sub-Layer MLP Neuron Split & LargePages Host Arena

Rather than offloading entire Transformer layers (which would force attention and KV operations onto the host), `MuseGlimmerBackend` keeps attention weights, embeddings, and the LM head on GPU and partitions the MLP intermediate dimension (`I=19968`) across GPU VRAM and host RAM:

- **VRAM Budgeting (`AILA_VRAM_RESERVE_MB`):** Defaults to `1400` MiB of reserved headroom when sizing the split between full-GPU layers and split GPU/CPU MLP layers. When `--dflash2-model` is active, an additional `~1320 MB` is automatically reserved for the drafter.
- **Layer Placement Overrides:** `AILA_GPU_LAYERS` (full-GPU layers) and `AILA_MG_CPU_SPLIT_LAYERS` (sub-layer GPU/CPU split MLP layers) default to `-1` (automatic sizing) and can be pinned manually if needed.
- **LargePages Host Arena (Experimental override: `AILA_HOST_ARENA_LARGE_PAGES`):** Host-side MLP weight slices are allocated inside a `MEM_LARGE_PAGES` / hugepages host arena by default (`1`) to minimize TLB misses during CPU matvec execution.

### 2. CPU Offload Microkernel & Copy Engine Overlap

- **AVX2 Q8-g64 Group-Major Packed Microkernel (`MlxAffineCpuOps`):** Host-side MLP slices are repacked into a group-major `Q8-g64` representation and executed on worker threads (`AILA_CPU_THREADS`, defaulting to `min(16, PhysicalCoreCount)`; values `<= 0` fall back to this default).
- **Numerical Reference Mode (`AILA_MG_CPU_EXACT_F32`):** Setting `AILA_MG_CPU_EXACT_F32=1` switches the CPU MLP path to a reference FP32 dequantization path for numerical verification (slower than the default Q8-g64 microkernel).
- **Interleaved Copy Engine Offload:** Transfers for offloaded MLP chunks overlap with GPU compute through dedicated Copy Engine staging slots (`AILA_MG_STAGING_SLOTS`, default `1`, clamped to `1..2`).

### 3. Aurex ESIMD XMX GPU Kernels

GPU-resident compute uses specialized Aurex ESIMD XMX kernels tailored to Muse-Glimmer's shapes (`D=128`, `32:2` GQA, `group_size=64`):

- **Decode, Continuous Batching & Speculative Verify (`M <= 16`):** MLX4 burst and fused SwiGLU kernels accelerate single-token decode (`M=1`), P3-B continuous decode batching across 1–4 concurrent sessions (`ForwardDecodeBatch`), and multi-token speculative verification (`M <= 16`).
- **Prefill SDPA (`D=128`):** Aurex ESIMD XMX `D=128` prefill Scaled Dot-Product Attention delivers a **13.4× speedup at 16K prefill** compared to the scalar fallback. When DFlash 2 is active, `DFlash2Runtime::PrefillMuseGlimmer` (`src/models/speculative/DFlash2Runtime.cpp`) chunks prompt prefill using `AILA_PREFILL_CHUNK` (backend default `512`).
- **Long-Context Decode:** Aurex ESIMD XMX Split-K GQA FlashDecoding keeps decode latency flat across long contexts.

### 4. Segmented Level Zero Decode Graph & AVX2 `hpack` Reduction

- **Segmented Level Zero Decode Graph (`AILA_MG_L0_GRAPH=1`):** Enabled by default to minimize host command submission overhead across both full-GPU layers and split layers.
- **AVX2 `hpack` Dot-Product Reduction:** Inside `MlxAffineCpuOps` (`hpack4_epi32` in `src/ops/MlxAffineCpuOps.cpp`), an internal CPU AVX2 horizontal-pack dot-product reduction (`_mm256_hadd_epi32`) packs four 8-lane `int32` partial dot vectors during Q8-g64 host MLP execution.

### 5. P3-B Continuous Decode Batching (1–4 Sessions)

`MuseGlimmerBackend` implements `IBatchDecodeCapability` (`src/models/muse_glimmer/MuseGlimmerBackend.hpp`) for cross-session continuous decode batching across **1 to 4 concurrent sessions** (`--decode-batch-size 1..4`, `MaxBatchSize() == 4`):

- **Batched Execution (`ForwardDecodeBatch`):** Active decode rows are grouped into shared multi-row projections and batched decode steps through `ForwardDecodeBatch` (`ForwardDecodeBatchSessions`).
- **Shared Slot Substrate (`BatchSlotManager`):** Session KV slots are managed by the P3-B `BatchSlotManager` (`src/memory/BatchSlotManager.hpp`), which assigns ABA-safe logical slots per session and reclaims/invalidates them on session teardown via `OnSessionDestroy`.
- **Zero H2D Token-ID Copies (`NeedsDeviceTokenIdsH2D() == false`):** Because `MuseGlimmerBackend` looks up token embeddings from host memory (`PrefersHostTokenIds() == true`), `NeedsDeviceTokenIdsH2D()` returns `false`, skipping redundant device token-ID H2D staging during batched decode.

---

## DFlash 2 Speculative Decoding (`--dflash2-model`)

`MuseGlimmerBackend` integrates Meta's official **DFlash 2** 5-layer parallel drafters (`B=16`, `target_layer_ids=[1, 13, 25, 37, 49]`, `mask_token_id=201818`, `selector_rank=256`, `selector_top_k=16`).

### Supported Drafter Models

| Variant | Hugging Face Repo | On-Disk Size | Notes |
| --- | --- | --- | --- |
| **INT4 Assistant (Recommended for 16 GB A770)** | [meta-models/Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | `1.75 GB` | Pre-quantized `fractional_q4` with BF16 scales (`AILA_DFLASH2_FRACQ4_BF16_SCALES=1`) and 4-bit MLX `conv_proj`; ~`1320 MB` total VRAM |
| **BF16 Assistant** | [meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | `5.54 GB` | Full BF16 drafter weights; significantly higher VRAM footprint on 16 GB cards |

### Dynamic Verify Length & Embedding Behavior

- **Dynamic Verify Length Tuning (`AILA_MG_DFLASH2_DYN_VLEN=1`):** Automatically adjusts the speculative verification window (`V_len`) per step based on drafter confidence and logit margin thresholds:
  - `AILA_MG_DFLASH2_MARGIN_T` (default `3.5`)
  - `AILA_MG_DFLASH2_CONF_T` (default `0.45`)
- **Raw Embedding Lookup (`LookupRawEmbeddingsHost`):** DFlash 2 consumes raw token embeddings directly, bypassing `embed_norm` via `LookupRawEmbeddingsHost`.

---

## Chat Template, Reasoning Channels & Tool Calling

Muse-Glimmer-1.5-30B uses native structured control framing (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`).

- **Control Token Visibility:** `Tokenizer::decode()` retains control tokens so downstream parsers can deterministically detect message and channel boundaries.
- **Channel Separation & Tool Parsing:** `AssistantOutputParser` and `StructuredStreamParser` separate recipient channels and tool invocations identically in both non-streaming and streaming responses:
  - `to=self` → routed to `reasoning_content`
  - `to=user` → routed to `content`
  - `<atem:function_calls>` → parsed into structured tool calls
- **Reasoning Effort Levels:** Exposes `reasoning_effort_levels`: `["low", "medium", "high", "xhigh"]`.

For OpenAI-compatible API fields and chat formatting details, see [Chat_Formatting.md](../serving/Chat_Formatting.md).

---

## Quick Start & Runbook

### 1. Download the Target Model (and Optional Drafter)

Download the 4-bit MLX base model and, for accelerated decoding on 16 GB VRAM, the INT4 DFlash 2 drafter:

- Target model: `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`
- Recommended drafter: `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`

### 2. CLI (`Aila.exe`)

`Aila.exe` automatically detects `MuseGlimmer` MLX4 checkpoints from `config.json`:

```powershell
# Interactive chat
.\aila_runtime\Aila.exe -m <path-to-Muse-Glimmer-1.5-30B-MLX-4bit> -s 16384

# Interactive chat with DFlash 2 INT4 speculative decoding
.\aila_runtime\Aila.exe -m <path-to-Muse-Glimmer-1.5-30B-MLX-4bit> --dflash2-model <path-to-Muse-Glimmer-1.5-30B-INT4-assistant> -s 16384

# Built-in prefill/decode benchmark
.\aila_runtime\Aila.exe -m <path-to-Muse-Glimmer-1.5-30B-MLX-4bit> -s 16384 --bench --bench-pp 2048 --bench-tg 128
```

### 3. Inference Server (`AilaServer.exe`)

`AilaServer.exe` automatically detects `muse_glimmer_mlx4` (or pass `--backend muse_glimmer_mlx4` explicitly). Launch the server with a target context window, optional DFlash 2 drafter, continuous decode batching (`--decode-batch-size 1..4`), and browser UI (`--open`):

```powershell
# Single-session serving with DFlash 2 INT4 drafter
.\AilaServer.exe --model <path-to-Muse-Glimmer-1.5-30B-MLX-4bit> --dflash2-model <path-to-Muse-Glimmer-1.5-30B-INT4-assistant> --context 16384 --open

# Concurrent serving with P3-B continuous decode batching (1..4 sessions)
.\AilaServer.exe --model <path-to-Muse-Glimmer-1.5-30B-MLX-4bit> --backend muse_glimmer_mlx4 --context 16384 --sessions 4 --decode-batch-size 4 --open
```

> [!IMPORTANT]
> **Serving Topology Limitation:** Prefill/Decode (PD) disaggregation is **not supported** for `muse_glimmer_mlx4`. Deploy in single-GPU or data-parallel (DP) mode only.

For server endpoints and options, see [inference-server.md](../serving/inference-server.md).

---

## Environment Variable Reference

All Muse-Glimmer and DFlash 2 runtime knobs below are verified against the Aila source code:

### Primary (Standard Tier) Controls

| Variable | Default | Description |
| --- | --- | --- |
| `AILA_VRAM_RESERVE_MB` | `1400` | VRAM reserve (MiB) used when sizing full-GPU vs CPU-split MLP layers (also configurable via `--vram-reserve-mb`). An extra `~1320 MB` is auto-reserved when `--dflash2-model` is active. |
| `AILA_GPU_LAYERS` | `-1` | Override number of full-GPU layers (`-1` = automatic; also configurable via `--gpu-layers`). |
| `AILA_CPU_THREADS` | `min(16, PhysicalCoreCount)` | Worker thread count for the AVX2 Q8-g64 CPU MLP offload microkernel (also configurable via `--cpu-threads`; `<= 0` falls back to `min(16, PhysicalCoreCount)`). |
| `AILA_PREFILL_CHUNK` | `512` | Maximum prompt tokens per chunk in `DFlash2Runtime::PrefillMuseGlimmer` (`src/models/speculative/DFlash2Runtime.cpp`; `<= 0` falls back to `512`). |

### Advanced / Experimental & Diagnostic Controls

Leave the backend-specific and experimental knobs below at their defaults unless troubleshooting or tuning split-layer/DFlash 2 behavior:

| Variable | Default | Description |
| --- | --- | --- |
| `AILA_MG_CPU_SPLIT_LAYERS` | `-1` | Override number of sub-layer GPU/CPU split MLP layers (`-1` = automatic). |
| `AILA_MG_STAGING_SLOTS` | `1` | Number of Copy Engine staging slots for offloaded MLP chunks (clamped to `1..2`). |
| `AILA_MG_CPU_EXACT_F32` | `0` | Enable (`1`) slower reference FP32 CPU dequantization path for numerical verification. |
| `AILA_MG_L0_GRAPH` | `1` | Enable (`1`) or disable (`0`) the segmented Level Zero decode graph. |
| `AILA_HOST_ARENA_LARGE_PAGES` | `1` (backend default) | Experimental global override: enable (`1`) or disable (`0`) `MEM_LARGE_PAGES` / hugepages for the host Q8 MLP arena. |
| `AILA_MG_DFLASH2_DYN_VLEN` | `1` | Enable (`1`) dynamic DFlash 2 verify length (`V_len`) tuning. |
| `AILA_MG_DFLASH2_MARGIN_T` | `3.5` | Drafter logit margin threshold used by dynamic `V_len` tuning. |
| `AILA_MG_DFLASH2_CONF_T` | `0.45` | Drafter confidence threshold used by dynamic `V_len` tuning. |
| `AILA_DFLASH2_FRACQ4_BF16_SCALES` | `1` | Store `fractional_q4` scales in BF16 for the INT4 DFlash 2 drafter. |
| `AILA_MG_PROFILE` | `0` | Emit (`1`) per-stage timing breakdown for profiling. |

For the full catalog of Aila environment variables, see [Environment_Variables.md](../internals/Environment_Variables.md).

---

## Troubleshooting & Diagnostics

- **Stage-by-Stage Profiling:** Set `AILA_MG_PROFILE=1` to print a per-stage timing breakdown across GPU attention, split MLP Copy Engine transfers, CPU microkernel execution, and DFlash 2 verify steps.
- **Numerical Verification:** Set `AILA_MG_CPU_EXACT_F32=1` to isolate whether an output discrepancy comes from the Q8-g64 host microkernel or elsewhere in the pipeline.
- **LargePages Allocation Issues:** If Windows `MEM_LARGE_PAGES` privilege or contiguous physical memory is unavailable, set the experimental override `AILA_HOST_ARENA_LARGE_PAGES=0` to fall back to standard host pages (at the cost of higher TLB pressure).
- **VRAM Pressure at Large Contexts:** If increasing `--context` triggers VRAM pressure on 16 GB cards, raise `AILA_VRAM_RESERVE_MB` (or `--vram-reserve-mb`) or reduce `AILA_GPU_LAYERS` so more MLP neurons are placed in the host Q8 arena.
- **Copy Engine Overlap Tuning:** Try `AILA_MG_STAGING_SLOTS=2` when tuning host-device overlap on split layers, and verify thread scaling with `AILA_CPU_THREADS`.
- **Graph Debugging:** Disable the segmented Level Zero decode graph with `AILA_MG_L0_GRAPH=0` if diagnosing command-list submission issues.

---

## Benchmarks (Intel Arc A770 16 GB, Windows 11)

Measured on **Intel Arc A770 16 GB** (Windows 11, 18C Xeon / 64 GB RAM, `Aila.exe`, greedy, warmup enabled) with `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` (`19.54 GB`).

| Configuration | Workload | Prefill | Decode | Peak VRAM | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Base (`muse_glimmer_mlx4`)** | `pp=2048, tg=128` (`-s 16384`) | **700.2 tok/s** (`2.92 s`) | **16.6 tok/s** | 13.80 GB | Sub-layer GPU/CPU MLP split + segmented L0 graph |
| **Base (`muse_glimmer_mlx4`)** | `pp=8192, tg=64` (`-s 16384`) | **390.8 tok/s** (`20.96 s`) | **16.5 tok/s** | 13.80 GB | Flat decode speed via Split-K GQA FlashDecoding |
| **+ DFlash 2 INT4 Assistant** (`--dflash2-model`) | Code prompt (`tg=256`, `-s 16384`) | — | **29.3 tok/s** | 13.85 GB | **`1.76×`** speedup (`EAL=2.66`, `B=16`, draft VRAM `1,320 MB`, host `197 MB`) |

---

## Related Documentation

- [Supported_Models.md](../getting-started/Supported_Models.md)
- [MLX_Quantization.md](MLX_Quantization.md)
- [inference-server.md](../serving/inference-server.md)
- [Chat_Formatting.md](../serving/Chat_Formatting.md)
- [Environment_Variables.md](../internals/Environment_Variables.md)
