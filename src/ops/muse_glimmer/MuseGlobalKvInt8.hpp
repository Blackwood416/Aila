#pragma once

#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace ops {

using bf16 = sycl::ext::oneapi::bfloat16;

// Symmetric per-token, per-KV-head INT8 global (non-ring) KV cache helpers for
// Muse Glimmer 1.5 (head_dim=128, GQA=16:1). Keeps sliding-window ring layers
// in exact BF16 while cutting global KV VRAM & DRAM bandwidth ~1.94x.
bool muse_global_kv_int8_enabled() noexcept;

void store_global_kv_int8_d128(
    sycl::queue& q,
    const bf16* k_bf16,
    const bf16* v_bf16,
    int8_t* k_i8,
    int8_t* v_i8,
    float* k_scale,
    float* v_scale,
    int rows,
    int start_pos,
    int num_kv_heads,
    int cache_rows);

bool attention_decode_global_int8_d128(
    sycl::queue& q,
    const bf16* q_ptr,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scale,
    const float* v_scale,
    const bf16* gate_ptr,
    bf16* out_ptr,
    float* partials,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int cache_rows);

struct MuseVerifyBatchInt8Slots {
    static constexpr int kMaxSlots = 4;
    static constexpr int kMaxTreeNodes = 16;
    int8_t* k_i8[kMaxSlots]{};
    int8_t* v_i8[kMaxSlots]{};
    float* k_scale[kMaxSlots]{};
    float* v_scale[kMaxSlots]{};
    int start_pos[kMaxSlots]{};
    int rows[kMaxSlots]{};
    int cache_rows[kMaxSlots]{};
    int q_row_off[kMaxSlots]{};
    bool use_tree = false;
    uint16_t tree_anc_mask[kMaxSlots][kMaxTreeNodes]{};
};

// Stage 2K: Conflict-free in-place INT8 KV + scale compaction across <=16 global layers.
struct MuseTreeCompactInt8Desc {
    static constexpr int kMaxLayers = 16;
    static constexpr int kMaxPath = 16;
    int num_layers = 0;
    int num_kv_heads = 0;
    int head_dim = 128;
    int start_pos = 0;
    int commit_len = 0;
    int8_t* k_i8[kMaxLayers]{};
    int8_t* v_i8[kMaxLayers]{};
    float* k_scale[kMaxLayers]{};
    float* v_scale[kMaxLayers]{};
    int cache_rows[kMaxLayers]{};
    int8_t path[kMaxPath]{};
};

bool compact_kv_tree_int8(sycl::queue& q, const MuseTreeCompactInt8Desc& desc);

// Stage 2G: Batched fused split_qkv + Q/K RMSNorm (NoPE) + INT8 KV quant/store across c<=4 sessions.
bool prepare_qkv_batch_global_int8_d128(
    sycl::queue& q,
    const bf16* qkv_all, bf16* q_out_all,
    const bf16* q_norm, const bf16* k_norm,
    const MuseVerifyBatchInt8Slots& slots,
    int c, int max_rows, int num_heads_q, int num_kv_heads,
    float eps);

// Stage 2G: Batched ESIMD dp4a verify attention over INT8 global KV (1 Stage-1 + 1 Stage-2 launch).
bool attention_verify_global_int8_batch_d128(
    sycl::queue& q,
    const bf16* q_all,
    const bf16* gate_all,
    bf16* out_all,
    float* partials,
    int total_rows,
    int max_rows,
    const MuseVerifyBatchInt8Slots& slots,
    int c,
    int num_heads,
    int num_kv_heads);

bool attention_verify_global_int8_d128(
    sycl::queue& q,
    const bf16* q_ptr,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scale,
    const float* v_scale,
    const bf16* gate_ptr,
    bf16* out_ptr,
    float* partials,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int cache_rows);

bool attention_prefill_global_int8_xmx_d128(
    sycl::queue& q,
    const bf16* q_ptr,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scale,
    const float* v_scale,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int cache_rows);

// C6-3 v3: Pre-quantizes the visible sliding ring window [win_lo, start_pos+rows)
// ONCE per layer into a tiny reusable linear INT8 buffer (~2 MiB), then runs
// native s8xs8/u8xs8 dpas K=32 with zero per-tile quant overhead and zero
// changes to BF16 ring decode/verify or SessionMemory.
bool attention_prefill_ring_int8_xmx_d128(
    sycl::queue& q,
    const bf16* q_ptr,
    const bf16* k_ring_bf16,
    const bf16* v_ring_bf16,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int ring_rows,
    int window);

void append_muse_decode_prepare_qkv_global_int8_d128_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* q_ptr, const bf16* k_ptr, const bf16* v_ptr,
    const bf16* q_norm, const bf16* k_norm,
    int8_t* k_i8, int8_t* v_i8,
    float* k_scale, float* v_scale,
    const aurex::GraphControl* d_ctrl,
    int num_heads_q, int num_kv_heads,
    int cache_rows, float eps);

void append_muse_verify_prepare_qkv_global_int8_d128_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkv_rows, bf16* q_out,
    const bf16* q_norm, const bf16* k_norm,
    int8_t* k_i8, int8_t* v_i8,
    float* k_scale, float* v_scale,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads_q, int num_kv_heads,
    int cache_rows, float eps);

bool append_muse_attention_decode_global_int8_d128_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_ptr,
    const int8_t* k_i8, const int8_t* v_i8,
    const float* k_scale, const float* v_scale,
    bf16* out_ptr, const bf16* gate_ptr,
    float* partials,
    const aurex::GraphControl* d_ctrl,
    int num_heads, int num_kv_heads, int cache_rows);

// Reused by KVQSA-13Global L0 sparse decode attention (Stage 2 Split-K=16 reduction + sigmoid gate).
void append_muse_gi8_stage2_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    float* partials, const bf16* gate_ptr, bf16* out_ptr,
    int rows, int num_heads);

struct MuseTreeVerifyCtrl;

bool append_muse_attention_verify_global_int8_d128_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_ptr,
    const int8_t* k_i8, const int8_t* v_i8,
    const float* k_scale, const float* v_scale,
    const bf16* gate_ptr, bf16* out_ptr,
    float* partials,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads, int num_kv_heads, int cache_rows,
    const MuseTreeVerifyCtrl* d_tree = nullptr);

// Batched D=128 global INT8 KV helpers for L0BatchPlan (mixed sequence lengths per row).
void append_muse_decode_prepare_qkv_global_int8_batch_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* qkv, int qkv_stride,
    const bf16* q_norm, const bf16* k_norm,
    int8_t* const* k_ptrs, int8_t* const* v_ptrs,
    float* const* ks_ptrs, float* const* vs_ptrs,
    const aurex::GraphControl* d_ctrl,
    int batch_size, int num_heads_q, int num_kv_heads,
    int cache_rows, float eps);

bool append_muse_attention_decode_global_int8_batch_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkv, int qkv_stride,
    int8_t* const* k_ptrs, int8_t* const* v_ptrs,
    float* const* ks_ptrs, float* const* vs_ptrs,
    bf16* out_ptr, const bf16* gate_ptr,
    float* partials,
    const aurex::GraphControl* d_ctrl,
    int batch_size, int num_heads, int num_kv_heads, int cache_rows);

} // namespace ops
