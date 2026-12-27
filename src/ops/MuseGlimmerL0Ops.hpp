#pragma once

#include <aurex/context.hpp>
#include <level_zero/ze_api.h>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace ops {

using bf16 = sycl::ext::oneapi::bfloat16;

// Append tap capture copy: src_hidden[rows, H] -> aux_concat[rows, num_taps * H] at tap slot tap_idx.
void append_muse_glimmer_tap_capture_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* src_hidden, bf16* aux_concat,
    int rows, int H, int num_taps, int tap_idx);

// Append Q/Gate/K/V split + weightless per-head RMSNorm + Q scale + optional NEOX RoPE
// (using precomputed inv_freq[head_dim/2]) + KV cache write using device-side d_start_pos.
// inv_freq_dev may be nullptr when rope_theta <= 0 (NoPE layer).
void append_muse_glimmer_qk_norm_rope_kv_write_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkvg, bf16* q_out, bf16* gate_out,
    bf16* k_cache, bf16* v_cache,
    const float* inv_freq_dev,
    const int32_t* d_start_pos,
    int seq_len, int kv_cap,
    int num_heads, int num_kv_heads, int head_dim,
    float rms_norm_eps, float qk_scale_factor,
    int is_sliding);

// Append online-softmax causal GQA attention + fused sigmoid(gate) using device-side d_start_pos.
// Dispatches Aurex ESIMD XMX Split-K GQA FlashDecoding when head_dim==128 && gqa%4==0
// (64B-aligned K/V), else 8-SG Split-K fallback kernel per (s, head).
void append_muse_glimmer_attention_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* gate,
    const bf16* k_cache, const bf16* v_cache, bf16* out,
    const int32_t* d_start_pos,
    int seq_len, int kv_cap,
    int num_heads, int num_kv_heads, int head_dim,
    int sliding_window,
    void* splitk_scratch = nullptr);

// Vectorized BF16 logits post-processing: x = bf16(tanh((float(x) * output_multiplier) / softcap) * softcap).
void append_muse_glimmer_scale_softcap_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* logits_bf16, float output_multiplier, float softcap, int n);

} // namespace ops
