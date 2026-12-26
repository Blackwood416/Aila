#pragma once

#include "../core/Context.hpp"
#include "../core/Tensor.hpp"

namespace ops {

using bf16 = sycl::ext::oneapi::bfloat16;

// Broadcast embed [tokens, hidden] BF16 -> streams [tokens, num_streams, hidden] BF16.
void wide_residual_init(Context& ctx,
                        const Tensor& embed_bf16,
                        Tensor& streams_bf16,
                        int tokens,
                        int num_streams,
                        int hidden);

// Read weighted sum of wide-residual streams and apply RMSNorm:
//   factors = bf16(sigmoid(f32(read_logit)))
//   mix = bf16(sum_s f32(streams[t, s, d]) * f32(factors[s]))
//   out[t, d] = bf16(rmsnorm(mix, eps) * f32(norm_w[d]))
void wide_read_rms_norm(Context& ctx,
                        const Tensor& streams_bf16,
                        const Tensor& read_logit_bf16,
                        const Tensor& norm_w_bf16,
                        Tensor& out_bf16,
                        int tokens,
                        int num_streams,
                        int hidden,
                        float eps);

// In-place wide-residual write:
//   w[s]   = 2.0f * sigmoid(f32(write_logit[s]))
//   ret[s] = 1.0f - max_forget * sigmoid(-f32(ret_logit[s]))
//   streams[t, s, d] = bf16(f32(streams[t, s, d]) * ret[s] + f32(upd[t, d]) * w[s])
void wide_write_inplace(Context& ctx,
                        Tensor& streams_bf16,
                        const Tensor& upd_bf16,
                        const Tensor& write_logit_bf16,
                        const Tensor& ret_logit_bf16,
                        int tokens,
                        int num_streams,
                        int hidden,
                        float max_forget);

// Clamped squared-ReLU:
//   c = bf16(clamp_scale * tanh(f32(x) / clamp_scale))
//   r = max(f32(c), 0.0f)
//   out = bf16(r * r)
void clamped_relu2_bf16(Context& ctx,
                        const Tensor& x_bf16,
                        Tensor& out_bf16,
                        int64_t numel,
                        float clamp_scale);

// Causal depthwise conv1d + SiLU over [state (K-1, C); x (T, C)] BF16:
//   w: [C, K] BF16, state: [K-1, C] BF16 (updated in-place to last K-1 rows).
void gdp_conv1d_silu(Context& ctx,
                     const Tensor& x_bf16,
                     const Tensor& w_bf16,
                     Tensor& state_bf16,
                     Tensor& out_bf16,
                     int tokens,
                     int C,
                     int K);

// 3-in-1 fused Q+K+V causal depthwise conv1d + SiLU directly from contiguous qkvg [T, q+k+v+o].
void gdp_qkv_conv1d_silu_prefill(Context& ctx,
                                 const Tensor& qkvg_bf16,
                                 const Tensor& qw_bf16,
                                 const Tensor& kw_bf16,
                                 const Tensor& vw_bf16,
                                 Tensor& q_state_bf16,
                                 Tensor& k_state_bf16,
                                 Tensor& v_state_bf16,
                                 Tensor& q_out_bf16,
                                 Tensor& k_out_bf16,
                                 Tensor& v_out_bf16,
                                 int tokens,
                                 int q_dim,
                                 int k_dim,
                                 int v_dim,
                                 int o_dim,
                                 int K);

// Fused SLM-shared GDP Householder scan + gated group RMSNorm directly from qkvg gate slice
// and contiguous decay_beta_f32 [T, H + H*nh]. Falls back cleanly for unusual geometry.
void gdp_householder_scan_gated_norm(Context& ctx,
                                     const Tensor& q_c,
                                     const Tensor& k_c,
                                     const Tensor& v_c,
                                     const Tensor& decay_beta_f32,
                                     const Tensor& A_log,
                                     const Tensor& dt_bias,
                                     const Tensor& gate_src_bf16,
                                     int gate_row_stride,
                                     int gate_col_offset,
                                     const Tensor& o_norm_w,
                                     Tensor& ssm_state_f32,
                                     Tensor& out_norm_bf16,
                                     int tokens,
                                     int H,
                                     int nh,
                                     int kd,
                                     int vd,
                                     bool has_decay_lb,
                                     float decay_lb,
                                     float eps);

// Gated DeltaProduct (GDP) Householder recurrent scan (nh = 1..4, kd=128, vd=64):
//   q_c:       [T, H * kd] BF16
//   k_c:       [T, H * nh * kd] BF16
//   v_c:       [T, H * nh * vd] BF16
//   decay:     [T, H] BF16 or F32
//   beta_raw:  [T, H * nh] BF16 or F32
//   A_log:     [H] BF16
//   dt_bias:   [H] BF16
//   ssm_state: [H, vd, kd] F32 (updated in-place)
//   out:       [T, H * vd] BF16
void gdp_householder_scan(Context& ctx,
                          const Tensor& q_c,
                          const Tensor& k_c,
                          const Tensor& v_c,
                          const Tensor& decay,
                          const Tensor& beta_raw,
                          const Tensor& A_log,
                          const Tensor& dt_bias,
                          Tensor& ssm_state_f32,
                          Tensor& out_bf16,
                          int tokens,
                          int H,
                          int nh,
                          int kd,
                          int vd,
                          bool has_decay_lb,
                          float decay_lb);

// RMSNormGated with norm_before_gate = false:
//   xf = f32(o) * silu(f32(gate))
//   per head group (vd elements): RMSNorm(xf, eps) * f32(weight) -> BF16
void rms_norm_gated_group_bf16(Context& ctx,
                               const Tensor& o_bf16,
                               const Tensor& gate_bf16,
                               const Tensor& weight_bf16,
                               Tensor& out_bf16,
                               int tokens,
                               int H,
                               int vd,
                               float eps);

// Standard LayerNorm with affine weight & bias -> BF16.
void layer_norm_bf16(Context& ctx,
                     const Tensor& x_bf16,
                     const Tensor& weight_bf16,
                     const Tensor& bias_bf16,
                     Tensor& out_bf16,
                     int tokens,
                     int dim,
                     float eps);

// DSA lightning indexer: appends k_idx [tokens, hd] into k_cache [max_seq_len, hd] at kv_pos.
// When kv_pos + tokens > index_topk, computes causal MQA ReLU dot-product scores on GPU using
// the pre-allocated scores_scratch_f32 [batch, max_seq_len] (no host sort or dynamic alloc)
// and writes topk_indices [tokens, index_topk] (I32) via exact 4-pass radix histogram top-k.
void dsa_indexer_cache_and_topk(Context& ctx,
                                const Tensor& q_idx_bf16,
                                const Tensor& k_idx_bf16,
                                const Tensor& weights_idx_f32,
                                Tensor& k_cache_bf16,
                                Tensor& topk_indices_i32,
                                Tensor& scores_scratch_f32,
                                int kv_pos,
                                int tokens,
                                int n_heads,
                                int head_dim,
                                int max_seq_len,
                                int index_topk);

// NoPE DSA Sparse MQA attention (head_dim=256, nkv=1 or general GQA/MQA):
// Writes k_new, v_new [tokens, nkv * hd] into [nkv, max_seq_len, hd] caches at kv_pos.
// If kv_pos + tokens <= index_topk (or topk_indices == nullptr), runs dense causal MQA
// (8-SG split-K when tokens == 1). Otherwise attends only to topk_indices[t, 0..index_topk-1].
void dsa_nope_mqa_attention(Context& ctx,
                            const Tensor& q_bf16,
                            const Tensor& k_new_bf16,
                            const Tensor& v_new_bf16,
                            Tensor& k_cache_bf16,
                            Tensor& v_cache_bf16,
                            Tensor& out_bf16,
                            int kv_pos,
                            int tokens,
                            int nh,
                            int nkv,
                            int hd,
                            int max_seq_len,
                            const Tensor* topk_indices_i32,
                            int index_topk);

// Sigmoid + load-balancing bias + top-k routing (tie-break lower expert ID):
//   scores = sigmoid(logits)
//   keys = bias_on_logits ? (logits + bias) : (scores + bias)
//   top_w = (scores[top_id] / sum(scores[top_ids])) * routed_scale
void moe_router_sigmoid_topk_f32(Context& ctx,
                                 const Tensor& router_logits_f32,
                                 const Tensor& router_biases_f32,
                                 Tensor& topk_ids_i32,
                                 Tensor& topk_weights_f32,
                                 int tokens,
                                 int num_experts,
                                 int top_k,
                                 float routed_scale,
                                 bool bias_on_logits);

// Weighted reduction over top_k ranks + RMSNorm -> BF16:
//   y_lat = bf16(sum_r rank_acc[t, r, l] * topk_weights[t, r])
//   out = bf16(rmsnorm(y_lat, eps) * f32(norm_w))
void moe_weighted_sum_rmsnorm_bf16(Context& ctx,
                                   const Tensor& rank_acc_f32,
                                   const Tensor& topk_weights_f32,
                                   const Tensor& norm_w_bf16,
                                   Tensor& out_bf16,
                                   int tokens,
                                   int top_k,
                                   int L,
                                   float eps);

// Heterogeneous variant reading CPU cold-expert rows directly from pinned host USM
// without an H2D copy. Bit `t * top_k + r` set in `cpu_rank_mask` selects `cpu_rank_out_host`.
// Supports tokens * top_k <= 64.
void moe_weighted_sum_rmsnorm_hetero_bf16(Context& ctx,
                                          const Tensor& rank_acc_f32,
                                          const float* cpu_rank_out_host,
                                          uint64_t cpu_rank_mask,
                                          const Tensor& topk_weights_f32,
                                          const Tensor& norm_w_bf16,
                                          Tensor& out_bf16,
                                          int tokens,
                                          int top_k,
                                          int L,
                                          float eps);

// Prefill GPU-side gather/scatter for grouped MXFP4 expert batches (avoids D2H/H2D roundtrips).
void mxfp4_gather_rows_bf16(Context& ctx,
                            const bf16* src_latent,
                            const int32_t* row_tok_dev,
                            bf16* dst_a,
                            int rows,
                            int L);

void mxfp4_scatter_rank_f32(Context& ctx,
                            const float* src_o,
                            const int32_t* row_tok_dev,
                            const int32_t* row_rank_dev,
                            float* dst_rank_acc,
                            int rows,
                            int top_k,
                            int L);

// Elementwise BF16 add: out = a + b.
void bf16_add_out(Context& ctx,
                  const Tensor& a_bf16,
                  const Tensor& b_bf16,
                  Tensor& out_bf16,
                  int64_t numel);

// Split contiguous [tokens, d0 + d1 + d2 + d3] BF16 -> 4 contiguous row-major outputs.
void split_4way_bf16(Context& ctx,
                     const Tensor& src_bf16,
                     Tensor& out0, int d0,
                     Tensor& out1, int d1,
                     Tensor& out2, int d2,
                     Tensor& out3, int d3,
                     int tokens);

// Split contiguous [tokens, d0 + d1] F32 -> 2 contiguous row-major outputs.
void split_2way_f32(Context& ctx,
                    const Tensor& src_f32,
                    Tensor& out0, int d0,
                    Tensor& out1, int d1,
                    int tokens);

// Linear projection with BF16 input & BF16 weight [out_dim, in_dim] -> BF16 or F32 output.
// Used for small non-quantized projections (w_decay, w_beta, idx_weights_proj, router gate_weight).
void linear_bf16_w_out(Context& ctx,
                       const Tensor& x_bf16,
                       const Tensor& w_bf16,
                       Tensor& y,
                       int tokens,
                       int in_dim,
                       int out_dim);

} // namespace ops
