#pragma once

#include "../../core/Context.hpp"
#include "../../core/Tensor.hpp"

#include <memory>

namespace aila::muse {

// Per-instance reusable 64B-aligned device scratch for Aurex native W4A8 (s8 x s4)
// prefill and batched verify/draft GEMMs. Owns only the quantized activation buffer
// A_s8[M, K] and row_scales_f32[M] (zero weight repack, zero scale transpose, zero oneDNN).
class W4A8Scratch {
public:
    W4A8Scratch();
    ~W4A8Scratch();
    W4A8Scratch(W4A8Scratch&&) noexcept;
    W4A8Scratch& operator=(W4A8Scratch&&) noexcept;
    W4A8Scratch(const W4A8Scratch&) = delete;
    W4A8Scratch& operator=(const W4A8Scratch&) = delete;

    void reset() noexcept;
    void invalidate_quant_cache() noexcept;

    struct Impl;
    Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// Controlled by AILA_MUSE_W4A8_PREFILL (default 1).
bool w4a8_int4sym_prefill_enabled() noexcept;

// Controlled by AILA_MUSE_FUSE_NORM_QUANT (default 1).
bool w4a8_fuse_norm_quant_enabled() noexcept;

// Controlled by AILA_MUSE_W4A8_SWIGLU_MIN_M (default 33).
int w4a8_int4sym_swiglu_min_rows(int fallback_min_rows) noexcept;

// Ensures 64B-aligned activation scratch buffers for fused norm+quant_s8 producers.
bool prepare_w4a8_quant_buffers(
    Context& ctx,
    W4A8Scratch& scratch,
    int rows,
    int in_features,
    int8_t*& out_s8,
    float*& out_scales);

// Records that scratch now holds fresh quantized activations for (src_ptr, rows, in_features).
void mark_w4a8_quantized(
    W4A8Scratch& scratch,
    const void* src_ptr,
    int rows,
    int in_features) noexcept;

// Runs Aurex native W4A8 (s8 x s4 g64) GEMM:
//   out_bf16[rows, out_features] = in_bf16[rows, in_features] @ w_packed^T * scales.
// When reuse_quantized_src is true and scratch holds the quantized activation for
// the exact (in_bf16.data(), rows, in_features), skips quantize_bf16_to_s8_per_row.
// Returns false when disabled or shape/dtype is ineligible (caller falls back to W4A16).
bool try_w4a8_int4sym_gemm(
    Context& ctx,
    W4A8Scratch& scratch,
    const Tensor& in_bf16,
    const Tensor& w_packed,
    const Tensor& scales,
    Tensor& out_bf16,
    int rows,
    int out_features,
    int in_features,
    int group_size,
    bool reuse_quantized_src = false,
    int min_rows = 16);

// Runs Aurex native fused W4A8 (s8 x s4 g64) Gate+Up+SwiGLU GEMM:
//   out_bf16[rows, ff_dim] = SiLU(in @ W_gate^T) * (in @ W_up^T),
// eliminating the intermediate [rows, 2*ff_dim] BF16 round-trip and split/swiglu launches.
bool try_w4a8_int4sym_gate_up_swiglu(
    Context& ctx,
    W4A8Scratch& scratch,
    const Tensor& in_bf16,
    const Tensor& w_gate_up_packed,
    const Tensor& scales_gate_up,
    Tensor& out_bf16,
    int rows,
    int ff_dim,
    int in_features,
    int group_size,
    bool reuse_quantized_src = false,
    int min_rows = 81);

} // namespace aila::muse
