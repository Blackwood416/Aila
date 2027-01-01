#pragma once

#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace ops {

using bf16 = sycl::ext::oneapi::bfloat16;

void append_dflash2_rmsnorm_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, const bf16* w, bf16* out,
    int rows, int hidden_size, float eps);

void append_dflash2_add_rmsnorm_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* h_inout, const bf16* delta, const bf16* w, bf16* norm_out,
    int rows, int hidden_size, float eps);

void append_dflash2_grouped_conv_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* hidden, const bf16* delta, const bf16* base, bf16* out,
    int rows, int hidden_size, int block_size, int taps, int group_size, int side);

void append_dflash2_head_rmsnorm_rope_ctrl_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* src, const bf16* norm_weight, bf16* dst,
    const int32_t* d_prefix_len,
    int rows, int num_heads, int head_dim, float rope_theta, float eps);

void append_dflash2_block_attention_ctrl_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* k_cur, const bf16* v_cur,
    const bf16* k_cache, const bf16* v_cache, bf16* out,
    const int32_t* d_prefix_len,
    int block_size, int kv_capacity, int num_heads, int num_kv_heads,
    int head_dim, int is_causal, int sliding_window);

void append_dflash2_row_topk_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* logits, int rows, int vocab_size, int k,
    float output_multiplier, float softcap,
    float* scratch_vals, int32_t* scratch_ids,
    int32_t* out_ids_dev, float* out_vals_dev);

void append_dflash2_swiglu_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* gate, const bf16* up, bf16* out, int total);

// Single-pass ESIMD 7-row / 8-row W8A16 (I8, group_size=64, K%256==0) LM Head.
// Returns true if appended; false if unsupported (caller falls back to 4-row chunks).
bool append_dflash2_nf4_gemv_r8_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const uint8_t* W_packed, const void* scales, bool scale_is_bf16,
    const bf16* X, bf16* Y, int rows, int N, int K, int group_size);

bool append_dflash2_nf4_gate_up_swiglu_r8_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const uint8_t* W_packed, const void* scales, bool scale_is_bf16,
    const bf16* X, bf16* Y, int rows, int ff_dim, int K, int group_size);

bool append_dflash2_lmhead_w8a16_fast_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const void* W_q_i8, const void* scales, bool scale_is_bf16,
    const bf16* X, bf16* Y, int rows, int N, int K, int group_size);

constexpr int kDFlash2AttnSplitK = 16;

// Zero-barrier subgroup-16 Split-K FlashDecoding for head_dim in {128, 256}.
// Falls back to single-WG kernel if head_dim is unsupported or scratch is null.
void append_dflash2_block_attention_splitk_ctrl_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* k_cur, const bf16* v_cur,
    const bf16* k_cache, const bf16* v_cache, bf16* out,
    const int32_t* d_prefix_len,
    float* partial_o, float* partial_m, float* partial_l,
    int block_size, int kv_capacity, int num_heads, int num_kv_heads,
    int head_dim, int is_causal, int sliding_window);

struct DFlash2BatchAttnSlots {
    static constexpr int kMaxSlots = 4;
    const bf16* k_cache[kMaxSlots]{};
    const bf16* v_cache[kMaxSlots]{};
    int kv_capacity[kMaxSlots]{};
};

// Stage 2H: Batched zero-barrier SG16 Split-K FlashDecoding across c<=4 sessions
// (1 Stage-1 + 1 Stage-2 launch instead of 2*c!).
void dflash2_block_attention_splitk_batch_sycl(
    sycl::queue& q,
    const bf16* q_all, const bf16* k_cur_all, const bf16* v_cur_all,
    const DFlash2BatchAttnSlots& slots, bf16* out_all,
    const int32_t* d_prefix_lens,
    float* partial_o, float* partial_m, float* partial_l,
    int c, int block_size, int num_heads, int num_kv_heads,
    int is_causal, int sliding_window,
    int q_ld = 0, int kv_ld = 0);

// Stage 2C: SYCL launcher for the exact zero-barrier SG16 Split-K FlashDecoding kernel (head_dim=128).
void dflash2_block_attention_splitk_sycl(
    sycl::queue& q,
    const bf16* q_buf, const bf16* k_cur, const bf16* v_cur,
    const bf16* k_cache, const bf16* v_cache, bf16* out,
    const int32_t* d_prefix_len,
    float* partial_o, float* partial_m, float* partial_l,
    int block_size, int kv_capacity, int num_heads, int num_kv_heads,
    int is_causal, int sliding_window);

void append_dflash2_write_ctx_kv_ctrl_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* k_in, const bf16* v_in, const bf16* k_norm_weight,
    bf16* k_cache, bf16* v_cache,
    const int32_t* d_start_pos,
    int rows, int num_kv_heads, int head_dim, int kv_capacity,
    float rope_theta, float eps);

} // namespace ops
