#pragma once

#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include <vector>

namespace voxcpm2 {

// LongRoPE used by all VoxCPM2 MiniCPM stacks. The model's configured
// short/long factors are per rotary pair; for the supported context window
// they select the short-factor branch. Rotation uses the Llama half-split
// layout (x1*cos - x2*sin, x2*cos + x1*sin), not interleaved pairs.
void apply_long_rope(Context& ctx,
                     Tensor& q, Tensor& k,
                     int rows, int start_pos,
                     int num_heads_q, int num_kv_heads, int head_dim,
                     float theta,
                     const float* factors_device);

void silu_bf16_inplace(Context& ctx, Tensor& x, int n);

// out = a * mask_a + b * mask_b, where masks are per-row int32 flags.
void combine_by_row_mask_bf16(Context& ctx, Tensor& out,
                               const Tensor& a, const Tensor& b,
                               const Tensor& mask_a, const Tensor& mask_b,
                               int rows, int cols);

// out = x * mask, where mask is a per-row int32 flag.
void multiply_by_row_mask_bf16(Context& ctx, Tensor& out,
                               const Tensor& x, const Tensor& mask,
                               int rows, int cols);

// out[:, :a_cols] = a, out[:, a_cols:] = b (row-major, BF16).
void concat_columns_bf16(Context& ctx, Tensor& out,
                         const Tensor& a, const Tensor& b,
                         int rows, int a_cols, int b_cols);

// out = a * mask_a + b * mask_b for a single row.
void combine_two_bf16(Context& ctx, Tensor& out,
                      const Tensor& a, const Tensor& b, int n);

// FSQ: x <- round(tanh(x) * scale) / scale, in BF16. Separate rounding steps
// mirror the arithmetic sequence of the reference implementation.
void fsq_tanh_round_bf16(Context& ctx, Tensor& x, int n, float scale);

// (1 / sqrt(rows)) * q for a [rows, cols] BF16 tensor, used before the
// scale=1 masked SDPA entry point.
void scale_bf16(Context& ctx, Tensor& x, int n, float scale);

// out[col, row] = in[row, col] for a dense BF16 matrix.
void transpose_2d_bf16(Context& ctx, Tensor& in, Tensor& out, int rows, int cols);

// x <- x - dt * direction (all BF16 inputs/output).
void euler_update_bf16(Context& ctx, Tensor& x, const Tensor& direction, float dt, int n);

// Pack the one-branch DiT sequence:
// rows [0,1] = mu[0,1], row 2 = t, rows 3..6 = cond, rows 7..10 = x.
void pack_dit_sequence_bf16(Context& ctx, Tensor& out,
                            const Tensor& mu, const Tensor& t,
                            const Tensor& cond, const Tensor& x);

// 2-branch CFG sequence [22,1024]: branch 0 has mu, branch 1 uses zero mu;
// both share t, projected cond, and projected x.
void pack_dit_sequence_pair_bf16(Context& ctx, Tensor& out,
                                 const Tensor& mu, const Tensor& t,
                                 const Tensor& cond, const Tensor& x);

void fill_zero_bf16(Context& ctx, Tensor& x, int n);

// VoxCPM2 CFG Zero-Star: second branch uses the same x/t/cond/dt but zero mu.
// g = neg * st + cfg * (pos - neg * st), st = dot(pos, neg) /
// (dot(neg, neg) + 1e-8). n must be <= 1024.
void cfg_zero_star_bf16(Context& ctx, const Tensor& pos, const Tensor& neg,
                        Tensor& out, float cfg, int n);

} // namespace voxcpm2
