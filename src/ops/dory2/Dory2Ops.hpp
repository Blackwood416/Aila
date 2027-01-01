#pragma once

#include "core/Context.hpp"
#include "core/Tensor.hpp"

#include <cstdint>

namespace ops {

using bf16 = sycl::ext::oneapi::bfloat16;

// y = bf16(bf16((1 + gamma) * x) + beta), gamma/beta broadcast over rows.
// x, gamma, beta, out: BF16; x/out: [rows, dim].
void dory2_film(Context& ctx, const Tensor& x, const Tensor& gamma, const Tensor& beta,
                Tensor& out, int rows, int dim);

// Loop seam entry (MLX LoopSeam.entry):
//   out = bf16(bf16(bf16((1 + gamma) * normed) + beta) + bf16(mix * input_h))
// The last term is applied only when has_mix is true. BF16 tensors, [rows, dim].
void dory2_entry_mix(Context& ctx, const Tensor& normed, const Tensor& input_h,
                     const Tensor& gamma, const Tensor& beta, const Tensor& mix,
                     Tensor& out, int rows, int dim, bool has_mix);

// Fused branch gate + residual add:
//   h[r, c] = bf16(h[r, c] + bf16(u[r, c] * (1 + gate[c])))
// All BF16; h/u [rows, dim], gate [dim].
void dory2_gate_residual(Context& ctx, Tensor& h, const Tensor& u, const Tensor& gate,
                         int rows, int dim);

// out[r, c] = bf16(x[r, c] * vec[c]). BF16, x/out [rows, dim], vec [dim].
void dory2_mul_vec(Context& ctx, const Tensor& x, const Tensor& vec, Tensor& out,
                   int rows, int dim);

// beta = bf16(sigmoid(f32(proj)) * alpha_f32). proj/beta BF16 [rows, dim],
// alpha_f32 F32 [dim].
void dory2_state_beta(Context& ctx, const Tensor& proj, const Tensor& alpha_f32,
                      Tensor& beta, int rows, int dim);

// Fused loop-seam state update (in-place on state):
//   new_state = bf16(state + (h - state) * beta[r, c])
//   state     = bf16(state + (new_state - state) * exit_gate[c])
// state/h [rows, dim] BF16, beta [rows, dim] BF16, exit_gate [dim] BF16.
void dory2_state_update(Context& ctx, Tensor& state, const Tensor& h, const Tensor& beta,
                        const Tensor& exit_gate, int rows, int dim);

// out = bf16(a + b) elementwise (out must not alias a or b).
void dory2_add(Context& ctx, const Tensor& a, const Tensor& b, Tensor& out, int64_t n);

// out = bf16(max(x, 0)^2) (Dory 2.0 ReLU^2 MLP activation).
void dory2_relu2(Context& ctx, const Tensor& x, Tensor& out, int64_t n);

// Split a fused projection output [rows, w0 + w1 + w2] into three contiguous
// row-major tensors [rows, w0], [rows, w1], [rows, w2].
void dory2_split3(Context& ctx, const Tensor& src, Tensor& d0, int w0, Tensor& d1, int w1,
                  Tensor& d2, int w2, int rows);

// Causal depthwise conv1d + SiLU for the GDP mixer input.
// Inputs are the three projections concatenated in [v | k | q] order:
//   v: [tokens, m * hv * dv], k: [tokens, m * hk * dk], q: [tokens, hk * dk]
// conv_w: [conv_dim, kernel] BF16 (conv_dim = m*hv*dv + m*hk*dk + hk*dk),
// conv_state: [kernel - 1, conv_dim] BF16 (updated in place),
// conv_out: [tokens, conv_dim] BF16.
void dory2_gdp_conv1d_silu(Context& ctx, const Tensor& v, const Tensor& k, const Tensor& q,
                           const Tensor& conv_w, Tensor& conv_state, Tensor& conv_out,
                           int tokens, int vdim, int kdim, int qdim, int kernel);

// L2-normalize (eps = 1e-6 inside sqrt) the GDP conv output into qkn:
//   qkn[t] = [k(s=0..m-1, hk, dk) L2-normalized | q(hk, dk) L2-normalized]
// conv_out layout: [v(m*hv*dv) | k(m*hk*dk) | q(hk*dk)]. BF16.
void dory2_gdp_norm_qk(Context& ctx, const Tensor& conv_out, Tensor& qkn,
                       int tokens, int m, int vdim, int kdim, int qdim, int hk, int dk);

// Gated DeltaProduct scan (virtual Gated DeltaNet with m steps per token):
//   qkn:       [tokens, m*kd + kd] BF16 (see dory2_gdp_norm_qk)
//   conv_out:  [tokens, m*vd + m*kd + kd] BF16 (v slice read directly)
//   a_out:     [tokens, hv] BF16 (a_proj output, before dt_bias)
//   b_out:     [tokens, m*hv] BF16 (b_proj output)
//   a_log, dt_bias: [hv] BF16
//   state_f32: [hv, dv, dk] F32 (updated in place, contiguous dk per subgroup lane group)
//   out_bf16:  [tokens, hv * dv] BF16 (pre-gate, pre-norm)
// Expects m == 3, dk == 64, dv == 32, hv % hk == 0 (Dory 2.0 4B geometry).
void dory2_gdp_scan(Context& ctx, const Tensor& qkn, const Tensor& conv_out,
                    const Tensor& a_out, const Tensor& b_out, const Tensor& a_log,
                    const Tensor& dt_bias, Tensor& state_f32, Tensor& out_bf16,
                    int tokens, int m, int hv, int hk, int dk, int dv);

// Gate + grouped RMSNorm of the GDP output:
//   xf = f32(scan) * silu(f32(z))
//   out[t, g*group_dim + i] = bf16(xf * rsqrt(mean(xf^2 over group) + eps) * f32(norm_w))
// scan and z are BF16 [tokens, groups * group_dim]; norm_w BF16 [groups * group_dim].
void dory2_gdp_gate_norm(Context& ctx, const Tensor& scan_out, const Tensor& z,
                         const Tensor& norm_w, Tensor& out, int tokens, int groups,
                         int group_dim, float eps);

}  // namespace ops
