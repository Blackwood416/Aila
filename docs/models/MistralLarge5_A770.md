# Mistral Large 5 / NemoChonk-Nano-95B on Intel Arc A770 (16 GB)

This document covers the model architecture, heterogeneous 16 GB VRAM + host memory execution engine, Tekken v15 chat/reasoning pipeline, tuning knobs, and operational runbook for running **NemoChonk-Nano-95B-A7B-Preview** (`mistral_large5_text`) on an Intel Arc A770 (16 GB) via Aila's `mistral_large5_mxfp4` backend (`MistralLarge5Backend`).

For related documentation, see [Supported Models](../getting-started/Supported_Models.md), [MLX Quantization](MLX_Quantization.md), [Inference Server](../serving/inference-server.md), [Chat Formatting](../serving/Chat_Formatting.md), and [Environment Variables](../internals/Environment_Variables.md).

---

## Target Model & Quantization Format

| Property | Value |
| --- | --- |
| **Target Model** | `NemoChonk-Nano-95B-A7B-Preview` (Mistral AI, upstream `mistralai/NemoChonk-Nano-95B-A7B-Preview`) |
| **Recommended Checkpoint** | [Xylolabs/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit (ModelScope)](https://modelscope.cn/models/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit) |
| **Disk Footprint** | ~56.65 GB |
| **Quantization** | MLX **MXFP4** (`bits=4`, `group_size=32`) |
| **Aila Backend** | `mistral_large5_mxfp4` (`MistralLarge5Backend`) |
| **Modality Support** | Text-only (currently supported in Aila) |

---

## Model Architecture (`mistral_large5_text`)

`NemoChonk-Nano-95B-A7B-Preview` uses a ~95B total / ~7B active parameter hybrid sparse-MoE architecture across **40 layers** with a heterogeneous block topology defined by `hybrid_layer_pattern`:

```text
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

### Attention & Sequence Mixing

1. **Linear Attention (GDP — Generalized Delta-Product)**
   - `linear_attention_type`: `"gdp"`
   - `linear_num_householder`: `3`
   - `linear_conv_kernel_dim`: `4`
   - `linear_num_key_heads`: `24`, `linear_key_head_dim`: `128`
   - `linear_num_value_heads`: `24`, `linear_value_head_dim`: `64`

2. **Full Attention with Sparse DSA Indexer**
   - `num_attention_heads`: `16`, `num_key_value_heads`: `1` (MQA), `head_dim`: `256`
   - Sparse DSA Indexer: `index_head_dim`: `128`, `index_n_heads`: `4`, `index_topk`: `2048`, `indexer_norm_eps`: `1e-6`

### FFN / Sparse MoE

- **Early-layer Dense FFN**: `intermediate_size = 12288`
- **Main-stack Sparse MoE**:
  - `n_routed_experts`: `512`
  - `num_experts_per_tok`: `10`
  - `n_shared_experts`: `1`
  - `moe_intermediate_size`: `4096`
  - `moe_latent_size`: `768`
  - Routing & scaling: `scoring_func = "sigmoid"`, `norm_topk_prob = true`, `routed_scaling_factor = 3.16`

### Wide Residual, Embeddings & Numerics

- `hidden_size`: `3072`
- `num_residual_streams`: `3`
- `wide_residual_max_forget`: `0.1`
- `activation_tanh_clamp_scale`: `16.0`
- `unemb_logits_in_fp32`: `true`
- `vocab_size`: `262144` (untied embeddings)
- `max_position_embeddings`: `1048576`

---

## A770 16 GB Heterogeneous Execution & Memory Architecture

Fitting a ~56.7 GB 95B-parameter MoE model onto a 16 GB Intel Arc A770 with 64 GB of host RAM relies on four coordinated subsystems in `MistralLarge5Backend`:

### 1. W1-Only GPU `AdaptiveCache` + Sparse `W2_col` Host Arena

`MistralLarge5ExpertCache` splits routed expert storage across VRAM and host RAM:

- **Hot Expert `W1` VRAM Cache (`AdaptiveCache`)**: Only `W1` projections for hot experts are pinned in VRAM cache slots, enabling early launch of hot-expert compute while preserving VRAM headroom (bounded by `AILA_VRAM_RESERVE_MB`, backend default `950` MiB, or overridden with `AILA_ML5_GPU_SLOTS`).
- **Adaptive Hotness-Driven Swapping**: Expert residency is updated dynamically using hit/hotness tracking controlled by `AILA_ML5_ADAPTIVE_SWAP_FREQ`, `AILA_ML5_MAX_SWAPS`, `AILA_ML5_ADAPTIVE_SWAP_MIN_POS`, and optional `AILA_ML5_ADAPTIVE_SWAP_DECAY`.
- **LargePages Host Arena & Sparse `W2_col`**: Cold experts and `W2_col` reside in a **LargePages (`MEM_LARGE_PAGES`) host arena** (experimental override: `AILA_HOST_ARENA_LARGE_PAGES`, default `1` on MistralLarge5). During model loading, shards are released incrementally as the arena is populated (`AILA_ML5_ARENA_FILL_THREADS`, `AILA_ML5_HOST_ARENA_PREFETCH`, `AILA_ML5_ARENA_WORKING_SET_TRIM`) to keep peak host RAM bounded within 64 GB.

### 2. Fused Level Zero Decode Graph, Pure-GPU Sparse DSA & Argmax Fast Path

When `AILA_ML5_L0_DECODE=1` (default), single-token decode executes inside a closed native Level Zero graph featuring:

- **F16 scales** and **fused QKV** projections.
- **Pure-GPU long-context sparse DSA** execution inside the L0 decode path.
- **GPU-side L0 argmax fast path**, avoiding full 262K vocab logits host readback during greedy decode.

### 3. Heterogeneous High-Throughput Prefill

To accelerate prompt processing across 512 routed experts without saturating PCIe or VRAM:

- **ESIMD GDP Linear-Attention Scans**: Custom ESIMD kernels execute the Generalized Delta-Product recurrence across chunked prefill sequences (`AILA_PREFILL_CHUNK`, backend default `1024`).
- **Persistent AVX2 CPU Expert Worker Pool (`MistralLarge5CpuExpertOps`)**: Cold experts and small-batch expert rows (up to `AILA_ML5_PREFILL_CPU_MAX_ROWS`, default `36` rows per expert) run on a persistent AVX2 CPU worker pool (`AILA_CPU_THREADS`).
- **Non-Temporal Staging & Copy Engine Async Overlap**: Weight/activation transfers use non-temporal (NT) staging buffers (`AILA_ML5_STAGING_SLOTS`, default `6`) and overlap CPU cold-expert execution with GPU hot-expert execution (`AILA_ML5_CPU_OVERLAP=1`), pushing NemoChonk prefill throughput past **800 tok/s** on Arc A770 + Xeon.

### 4. Session Truncation & Server Integration

`MistralLarge5Backend` implements `Truncate(Session&, int)` and byte-exact `SessionMemory` accounting so `AilaServer` can perform LCP prefix reuse and multi-turn session management accurately.

> [!NOTE]
> Prefill/Decode (PD) disaggregation is **not** supported for `mistral_large5_mxfp4`.

---

## Tekken v15 Tokenizer, Chat Template & Reasoning Effort

### Native Tekken v15 & Built-in Jinja Template

Aila uses a native **Tekken v15** tokenizer (`vocab_size=262144`) paired with the built-in `mistral-tekken-v15` Jinja chat template. The template supports Mistral's structured control tokens:

- `[MODEL_SETTINGS]`
- `[SYSTEM_PROMPT]`
- `[AVAILABLE_TOOLS]`
- `[TOOL_CALLS]`
- `[TOOL_RESULTS]`
- `[THINK]` / `[/THINK]`

### Zero-Leakage Reasoning Separation

Both streaming (`StructuredStreamParser`) and non-streaming (`AssistantOutputParser`) output parsers separate `[THINK]...[/THINK]` blocks into `reasoning_content` cleanly with zero tag leakage into the user-visible `content` stream.

### Configurable Reasoning Effort

The model exposes `reasoning_effort_levels`: `["low", "high", "max"]`. You can control reasoning effort in two ways:

1. **Globally via environment variable**: Set `AILA_MISTRAL_REASONING_EFFORT` to `low` (default), `high`, `max`, or `none`.
2. **Per request via OpenAI `reasoning_effort`**: Pass `"reasoning_effort"` in the request payload (see [Chat Formatting](../serving/Chat_Formatting.md) and [Inference Server](../serving/inference-server.md)).

---

## Hardware Requirements & Quick Start

### Hardware Recommendations

- **GPU**: Intel Arc A770 (16 GB VRAM).
- **System RAM**: **>= 64 GB** recommended (model weights occupy ~56.65 GB on disk; the host arena + incremental shard release relies on keeping peak host memory under 64 GB).
- **Storage**: SSD storage is strongly recommended for fast (~45 s) startup.

### Running via CLI (`Aila.exe`)

`Aila.exe` auto-detects `MistralLarge5` MXFP4 checkpoints from `config.json`:

```powershell
# Optional: set reasoning effort (default: low)
$env:AILA_MISTRAL_REASONING_EFFORT = "low"

# Interactive chat
.\aila_runtime\Aila.exe -m <path-to-NemoChonk-Nano-95B-A7B-Preview-MLX-4bit> -s 16384

# Built-in prefill/decode benchmark
.\aila_runtime\Aila.exe -m <path-to-NemoChonk-Nano-95B-A7B-Preview-MLX-4bit> -s 16384 --bench --bench-pp 2048 --bench-tg 128
```

### Serving via `AilaServer.exe`

`AilaServer.exe` also auto-detects `mistral_large5_mxfp4` (or pass `--backend mistral_large5_mxfp4` explicitly; see [Inference Server](../serving/inference-server.md)):

```powershell
$env:AILA_MISTRAL_REASONING_EFFORT = "low"
.\AilaServer.exe --model <path-to-NemoChonk-Nano-95B-A7B-Preview-MLX-4bit> --context 16384 --open
```

Per-request OpenAI `reasoning_effort` payload example:

```json
{
  "model": "NemoChonk-Nano-95B-A7B-Preview-MLX-4bit",
  "reasoning_effort": "high",
  "messages": [
    { "role": "user", "content": "Explain the hybrid GDP + sparse DSA architecture." }
  ]
}
```

---

## Environment Variables

All defaults below match the `MistralLarge5Backend` source configuration:

### Primary (Standard Tier) Controls

| Variable | Default | Description |
| --- | --- | --- |
| `AILA_VRAM_RESERVE_MB` | `950` | VRAM safety reserve (MiB) subtracted before sizing GPU expert cache slots (also configurable via `--vram-reserve-mb`). |
| `AILA_PREFILL_CHUNK` | `1024` | Prefill chunk size in tokens (`<= 0` falls back to backend default). |
| `AILA_CPU_THREADS` | `auto` (`clamp(cores - 2, 1, 16)`) | Worker thread count for the persistent cold-expert AVX2 CPU pool (also configurable via `--cpu-threads`; `<= 0` falls back to backend default). |
| `AILA_MISTRAL_REASONING_EFFORT` | `low` | Global default reasoning effort (`low`, `high`, `max`, or `none`). |

### Advanced / Experimental & Diagnostic Controls

Leave the backend-specific and experimental knobs below at their defaults unless troubleshooting or tuning host-arena behavior:

| Variable | Default | Description |
| --- | --- | --- |
| `AILA_ML5_GPU_SLOTS` | `-1` (`auto`) | Override the number of GPU hot-expert `W1` cache slots (`-1` enables automatic sizing). |
| `AILA_ML5_STAGING_SLOTS` | `6` (min `1`) | Number of staging buffer slots used for Copy Engine weight transfers. |
| `AILA_ML5_PREFILL_CPU_MAX_ROWS` | `36` | Maximum rows per expert dispatched to the CPU AVX2 pool during heterogeneous prefill. |
| `AILA_ML5_CPU_OVERLAP` | `1` | Overlap CPU cold-expert execution with GPU hot-expert execution (`1` = enabled, `0` = disabled). |
| `AILA_ML5_CPU_EXACT_F32` | `0` | Use reference FP32 CPU dequantization path for numerical verification (`0` = disabled). |
| `AILA_ML5_L0_DECODE` | `1` | Enable the closed native Level Zero decode graph (`1` = enabled, `0` = disabled). |
| `AILA_HOST_ARENA_LARGE_PAGES` | `1` (backend default) | Experimental global override: allocate the host expert arena using `MEM_LARGE_PAGES` / hugepages (`1` = enabled). |
| `AILA_ML5_HOST_ARENA_PREFETCH` | `1` | Prefetch host arena pages during initialization (`1` = enabled). |
| `AILA_ML5_ARENA_FILL_THREADS` | `4` (clamped `1..16`) | Parallel worker threads used to populate the host expert arena while incrementally releasing shards. |
| `AILA_ML5_ARENA_WORKING_SET_TRIM` | `using_large_pages` | Trim process working set during arena initialization (defaults to whether LargePages is active). |
| `AILA_ML5_ADAPTIVE_SWAP_FREQ` | `8` | Step cadence for adaptive GPU hot-expert cache swapping. |
| `AILA_ML5_MAX_SWAPS` | `4` | Maximum expert slots swapped per adaptive swap cycle. |
| `AILA_ML5_ADAPTIVE_SWAP_MIN_POS` | `16` | Minimum sequence position before adaptive cache swapping activates. |
| `AILA_ML5_ADAPTIVE_SWAP_DECAY` | unset (optional `float`) | Optional exponential decay factor applied to expert hotness counters. |
| `AILA_ML5_PROFILE` | `0` | Profiling verbosity level for `MistralLarge5Backend`. |

---

## Benchmarks (Intel Arc A770 16 GB, Windows 11)

Measured on **Intel Arc A770 16 GB** (Windows 11, 18C Xeon / 64 GB RAM, SSD storage, `Aila.exe`, greedy, warmup enabled) with `Xylolabs/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit` (`56.65 GB`).

| Workload | Prefill | Decode | Peak VRAM | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `pp=2048, tg=128` (`-s 16384`) | **771.7 tok/s** *(814.2 tok/s warm)* | **39.7 tok/s** *(41.4 tok/s warm)* | 14.34 GB | W1-only GPU `AdaptiveCache` + LargePages `W2_col` arena + ESIMD GDP & CE overlap |
| `pp=8192, tg=64` (`-s 16384`) | **564.8 tok/s** (`14.50 s`) | **32.9 tok/s** | 14.34 GB | Pure-GPU sparse DSA L0 decode (`index_topk=2048`) |
| `AilaServer` E2E Startup & Chat | ~46.8 s cold load (SSD) | `34+ tok/s` E2E | ~14.3 GB | Native Tekken v15 `[THINK]` separation, zero tag leakage |
