#pragma once

#include <aurex/context.hpp>
#include <level_zero/ze_api.h>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace ops {

using bf16 = sycl::ext::oneapi::bfloat16;

// Broadcast embed [1, D] BF16 -> streams [S, D] BF16.
void append_ml5_wide_residual_init_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* embed, bf16* streams,
    int num_streams, int hidden);

// Read weighted sum of wide-residual streams and apply RMSNorm (T = 1, num_streams <= 8).
void append_ml5_wide_read_rms_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* streams, const bf16* read_logit, const bf16* norm_w,
    bf16* out, int num_streams, int hidden, float eps);

// In-place wide-residual write (T = 1).
void append_ml5_wide_write_inplace_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* upd,
    const bf16* write_logit, const bf16* ret_logit,
    int num_streams, int hidden, float max_forget);

// Fused add + in-place wide-residual write (T = 1):
//   upd = bf16(f32(a) + f32(b)), streams[s, d] = bf16(cur * ret[s] + upd * w[s]).
void append_ml5_add_wide_write_inplace_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* a, const bf16* b,
    const bf16* write_logit, const bf16* ret_logit,
    int num_streams, int hidden, float max_forget);

// Fused wide-residual write + next wide-read RMSNorm (single & dual-read for MoE transition, T = 1).
void append_ml5_wide_write_and_read_rms_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* upd,
    const bf16* write_logit, const bf16* ret_logit,
    const bf16* read_logit, const bf16* norm_w, bf16* out,
    int num_streams, int hidden, float max_forget, float eps);

void append_ml5_add_wide_write_and_read_rms_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* a, const bf16* b,
    const bf16* write_logit, const bf16* ret_logit,
    const bf16* read_logit, const bf16* norm_w, bf16* out,
    int num_streams, int hidden, float max_forget, float eps);

void append_ml5_wide_write_and_dual_read_rms_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* upd,
    const bf16* write_logit, const bf16* ret_logit,
    const bf16* read_logit0, const bf16* norm_w0, bf16* out0,
    const bf16* read_logit1, const bf16* norm_w1, bf16* out1,
    int num_streams, int hidden, float max_forget, float eps);

void append_ml5_add_wide_write_and_dual_read_rms_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* streams, const bf16* a, const bf16* b,
    const bf16* write_logit, const bf16* ret_logit,
    const bf16* read_logit0, const bf16* norm_w0, bf16* out0,
    const bf16* read_logit1, const bf16* norm_w1, bf16* out1,
    int num_streams, int hidden, float max_forget, float eps);

// Clamped squared-ReLU BF16 (1D/flat numel).
void append_ml5_clamped_relu2_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, bf16* out, int numel, float clamp_scale);

// BF16 linear projection (T = 1): y[out_dim] = x[in_dim] @ w[out_dim, in_dim]^T.
void append_ml5_linear_bf16_w_out_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, const bf16* w, void* y,
    int in_dim, int out_dim, bool out_f32);

// Sigmoid + load-balancing bias + top-k routing (T = 1, num_experts <= 1024, top_k <= 32).
void append_ml5_moe_router_sigmoid_topk_f32_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const float* router_logits, const float* router_biases,
    int32_t* topk_ids, float* topk_weights,
    int num_experts, int top_k, float routed_scale, bool bias_on_logits);

// 3-in-1 fused Q+K+V causal depthwise conv1d + SiLU (T = 1, K <= 8) reading from contiguous qkvg.
void append_ml5_gdp_qkv_conv1d_silu_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkvg,
    const bf16* qw, const bf16* kw, const bf16* vw,
    bf16* q_state, bf16* k_state, bf16* v_state,
    bf16* q_out, bf16* k_out, bf16* v_out,
    int q_dim, int k_dim, int v_dim, int K);

// GDP Householder recurrent scan (T = 1, kd % 16 == 0, kd <= 256, nh <= 8).
void append_ml5_gdp_householder_scan_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_c, const bf16* k_c, const bf16* v_c,
    const float* decay_f32, const float* beta_f32,
    const bf16* A_log, const bf16* dt_bias,
    float* ssm_state_f32, bf16* out_bf16,
    int H, int nh, int kd, int vd,
    bool has_decay_lb, float decay_lb);

// RMSNormGated (T = 1, norm_before_gate = false).
void append_ml5_rms_norm_gated_group_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* o, const bf16* gate, const bf16* weight,
    bf16* out, int H, int vd, float eps);

// Fused GDP Householder recurrent scan + gated group RMSNorm (T = 1, vd <= 128, vd % 16 == 0,
// (vd <= 64 && kd <= 256) || (vd <= 128 && kd <= 128)).
void append_ml5_gdp_householder_scan_gated_norm_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_c, const bf16* k_c, const bf16* v_c,
    const float* decay_f32, const float* beta_f32,
    const bf16* A_log, const bf16* dt_bias,
    const bf16* gate, const bf16* o_norm_w,
    float* ssm_state_f32, bf16* out_norm_bf16,
    int H, int nh, int kd, int vd,
    bool has_decay_lb, float decay_lb, float eps);

// LayerNorm with affine weight & bias -> BF16 (T = 1).
void append_ml5_layer_norm_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, const bf16* weight, const bf16* bias,
    bf16* out, int dim, float eps);

// Indirect DSA indexer key cache write (T = 1, writes k_new[hd] into k_cache[*d_kv_pos, :]).
void append_ml5_dsa_idx_k_write_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* k_new, bf16* k_cache,
    const int32_t* d_kv_pos, int hd);

// Indirect DSA NoPE dense MQA KV write (T = 1).
void append_ml5_dsa_kv_write_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* k_new, const bf16* v_new,
    bf16* k_cache, bf16* v_cache,
    const int32_t* d_kv_pos,
    int nkv, int hd, int max_seq_len);

// Indirect DSA NoPE dense MQA Split-K attention (T = 1, hd % 16 == 0, hd <= 256).
// Valid when (*d_kv_pos) + 1 <= index_topk.
void append_ml5_dsa_attn_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, bf16* k_cache, bf16* v_cache, bf16* out,
    const int32_t* d_kv_pos,
    int nh, int nkv, int hd, int max_seq_len);

// Indirect DSA NoPE dense MQA KV write + Split-K attention (T = 1, hd % 16 == 0, hd <= 256).
// Valid when (*d_kv_pos) + 1 <= index_topk.
void append_ml5_dsa_kv_write_and_attn_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* k_new, const bf16* v_new,
    bf16* k_cache, bf16* v_cache, bf16* out,
    const int32_t* d_kv_pos,
    int nh, int nkv, int hd, int max_seq_len);

// Indirect DSA lightning indexer score computation (T = 1, reads *d_kv_pos).
// Writes ReLU weighted MQA dot products to scores_out[0..*d_kv_pos].
void append_ml5_dsa_idx_score_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_idx, const bf16* k_cache, const float* weights_idx,
    float* scores_out, const int32_t* d_kv_pos,
    int n_heads, int head_dim);

// Indirect DSA exact 4-pass 8-bit radix histogram top-k (T = 1, reads *d_kv_pos).
// Selects exactly index_topk indices (or 0..*d_kv_pos with -1 pad) into topk_out.
void append_ml5_dsa_idx_topk_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const float* scores, int32_t* topk_out,
    const int32_t* d_kv_pos, int index_topk);

// Indirect DSA NoPE sparse MQA 16-SG Split-K attention (T = 1, hd % 16 == 0, hd <= 256).
// Attends strictly to topk_ids[0..index_topk-1] masked by <= *d_kv_pos.
void append_ml5_dsa_sparse_attn_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, bf16* k_cache, bf16* v_cache,
    const int32_t* topk_ids, bf16* out,
    const int32_t* d_kv_pos,
    int nh, int nkv, int hd, int max_seq_len, int index_topk);

// Indirect heterogeneous weighted sum over top_k ranks + RMSNorm -> BF16 (T = 1, top_k <= 64).
// Reads bitmask dynamically from *cpu_rank_mask_ptr (pinned host or device USM).
void append_ml5_moe_weighted_sum_rmsnorm_hetero_indirect_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const float* rank_acc_f32,
    const float* cpu_rank_out_host,
    const uint64_t* cpu_rank_mask_ptr,
    const float* topk_weights_f32,
    const bf16* norm_w_bf16,
    bf16* out_bf16,
    int top_k, int L, float eps);

} // namespace ops
