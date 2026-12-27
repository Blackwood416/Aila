#pragma once

#include "../core/Context.hpp"
#include "../core/Tensor.hpp"

namespace ops {

// Extract Q, Gate, K, V from fused projection output
//   qkvg: [seq_len, q_dim + q_dim + kv_dim + kv_dim] BF16 (layout: [q | gate | k | v])
// Applies weightless FP32 per-head RMSNorm to Q and K (eps), scales Q by
// qk_scale_factor, optionally applies NEOX (half-split) RoPE when rope_theta > 0,
// writes K/V into [num_kv_heads, kv_cap, head_dim] BF16 caches at
// ring index (pos % kv_cap) when sliding_window > 0 (else pos), and copies
// gate -> gate_out [seq_len, q_dim] BF16 and normed/roped Q -> q_out [seq_len, q_dim] BF16.
void muse_glimmer_qk_norm_rope_kv_write(Context& ctx,
                                        const Tensor& qkvg,
                                        Tensor& q_out,
                                        Tensor& gate_out,
                                        Tensor& k_cache,
                                        Tensor& v_cache,
                                        int seq_len,
                                        int start_pos,
                                        int kv_cap,
                                        int num_heads,
                                        int num_kv_heads,
                                        int head_dim,
                                        float rms_norm_eps,
                                        float qk_scale_factor,
                                        float rope_theta,
                                        bool is_sliding);

// Online-softmax causal GQA attention with fused per-element sigmoid(gate) output gate.
//   q:       [seq_len, num_heads * head_dim] BF16
//   gate:    [seq_len, num_heads * head_dim] BF16
//   k_cache: [num_kv_heads, kv_cap, head_dim] BF16
//   v_cache: [num_kv_heads, kv_cap, head_dim] BF16
//   out:     [seq_len, num_heads * head_dim] BF16
// For query at absolute position q_pos = start_pos + s:
//   - If sliding_window > 0: attends to [max(0, q_pos - sliding_window + 1), q_pos]
//     with cache slot (t % kv_cap).
//   - Else: attends to [0, q_pos] with cache slot t.
// Softmax scale is 1 / sqrt(head_dim) (qk_scale_factor is already applied to Q).
void muse_glimmer_attention(Context& ctx,
                            const Tensor& q,
                            const Tensor& gate,
                            const Tensor& k_cache,
                            const Tensor& v_cache,
                            Tensor& out,
                            int seq_len,
                            int start_pos,
                            int kv_cap,
                            int num_heads,
                            int num_kv_heads,
                            int head_dim,
                            int sliding_window);

// In-place logits post-processing:
//   x = bf16(tanh((float(x) * output_multiplier) / softcap) * softcap)
void muse_glimmer_scale_softcap_bf16(Context& ctx,
                                     Tensor& logits_bf16,
                                     float output_multiplier,
                                     float softcap,
                                     int n);

} // namespace ops
