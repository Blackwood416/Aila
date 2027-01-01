#pragma once

#include "../../core/Context.hpp"
#include "../../core/Tensor.hpp"

namespace aila::muse {

// One-shot in-place repack of Aurex INT4Sym W[N, K/2] into oneDNN s4
// format_tag::ba (lo = q_even, hi = q_odd, two's complement [-8..7]).
// Zero extra VRAM. Returns true on success.
bool repack_aurex_to_onednn_s4_inplace(
    Context& ctx,
    Tensor& w_packed,
    int out_features,
    int in_features);

bool onednn_s4_inplace_enabled() noexcept;

// Returns true if oneDNN bf16 x s4 g64 prefill is compiled in, enabled by
// AILA_MUSE_ONEDNN_PREFILL=1, and eligible for this shape/dtype.
// When w_is_s4_ba is true, skips weight repack and passes w_packed directly.
bool try_onednn_int4sym_prefill(
    Context& ctx,
    const Tensor& in_bf16,
    const Tensor& w_packed,
    const Tensor& scales_bf16,
    Tensor& out_bf16,
    int rows,
    int out_features,
    int in_features,
    int group_size,
    bool w_is_s4_ba = false,
    bool reuse_quantized_src = false);

// Fuses split_gate_up + silu(g)*u + dynamic INT8 quantization (ptok or pgrp64)
// directly into oneDNN s8 x s4 g64 down_proj, eliminating the intermediate BF16
// [rows, FF] round-trip (~7.36 GB/chunk saved at rows=1024, FF=19968, 30L).
bool try_onednn_int4sym_swiglu_down_prefill(
    Context& ctx,
    const Tensor& gate_up_bf16,
    const Tensor& w_packed,
    const Tensor& scales_bf16,
    Tensor& out_bf16,
    int rows,
    int out_features,
    int ff_dim,
    int group_size,
    bool w_is_s4_ba = false,
    bool allow_small_m = false);

bool onednn_int4sym_prefill_enabled() noexcept;

// Stage 2B: Batched DFlash-2 verify projection for M in [16, 128] (c=2..4 slots).
// Bypasses the rows<64 prefill threshold and tail_min_m cold-JIT guard.
// forced_mode: 0 = bf16 x s4 g64 (fastest/most accurate on mlp_gu),
//              1 = s8 x s4 g64 per-token + binary_mul post-op (fastest on qkv/gate/o/down).
bool try_onednn_int4sym_verify_batch(
    Context& ctx,
    const Tensor& in_bf16,
    const Tensor& w_packed,
    const Tensor& scales_bf16,
    Tensor& out_bf16,
    int rows,
    int out_features,
    int in_features,
    int group_size,
    bool w_is_s4_ba,
    int forced_mode,
    bool reuse_quantized_src = false);

// 0 = bf16 x s4 g64 (default), 1 = s8 x s4 g64 per-token + binary_mul post-op,
// 2 = s8 x s4 g64 per-group64, 3 = hybrid (ptok for K==6656, pgrp64 otherwise).
int onednn_w4a8_mode() noexcept;

} // namespace aila::muse
