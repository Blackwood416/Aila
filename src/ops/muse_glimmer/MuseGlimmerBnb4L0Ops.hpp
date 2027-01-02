#pragma once

#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace ops {

using bf16 = sycl::ext::oneapi::bfloat16;

// Raw BF16 embedding row gather reading the token id from device/host-visible USM.
void append_muse_embed_lookup_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* embed_table, const int32_t* d_token_id, bf16* out,
    int vocab_size, int hidden_size);

// Single-row BF16 RMSNorm (weighted when w != nullptr, unweighted when w == nullptr).
// Uses SG16 hardware reduction + vec<bf16,8> loads (WG=256).
void append_muse_rms_norm_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, const bf16* w, bf16* out,
    int hidden_size, float eps);

// Fused single-row post-norm residual: hidden[d] = bf16(hidden[d] + rms_norm(sublayer, w, eps)[d]).
// Eliminates the separate norm_scratch write/read and saves 104 launches/token on 52-layer Muse.
void append_muse_post_norm_residual_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* hidden, const bf16* sublayer, const bf16* w,
    int hidden_size, float eps);

// Fused single-row post-norm residual + next pre-norm:
//   hidden[d] = bf16(hidden[d] + bf16(rms_norm(sublayer, post_w, post_eps)[d]))
//   norm_out[d] = bf16(rms_norm(hidden, next_w, next_eps)[d])
// Saves another 104 kernel launches and 104 L0 barriers per token across 52 layers.
void append_muse_post_norm_residual_and_rmsnorm_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* hidden, const bf16* sublayer, const bf16* post_w,
    const bf16* next_w, bf16* norm_out,
    int hidden_size, float post_eps, float next_eps);

// Dynamic single-token Q/K RMSNorm + optional RoPE (theta > 0) + BF16 KV cache write.
// Reads `pos = d_ctrl->step` and writes slot = is_ring ? (pos % ring_rows) : pos.
// Note: q_norm already folds qk_scale_factor (3.87), k_norm stays constant 1.0.
void append_muse_decode_prepare_qkv_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* q, bf16* k, const bf16* v,
    const bf16* q_norm, const bf16* k_norm,
    bf16* k_cache, bf16* v_cache,
    const aurex::GraphControl* d_ctrl,
    int num_heads_q, int num_kv_heads, int head_dim,
    int ring_rows, bool is_ring, float eps, float theta);

// Barrier-free 32xSG16 direct ring/linear decode SDPA with fused sigmoid gate.
// Reads `pos = d_ctrl->step`; computes vis = (window > 0) ? min(pos + 1, window) : (pos + 1)
// and first_pos = pos + 1 - vis on GPU. Handles head_dim in {32, 64, 128, 256}.
// When `attn_partials != nullptr` and `head_dim == 128` with GQA 16:1, uses the
// grouped GQA-16 split-K kernel (2 kv x 16 splits = 32 WGs) + reduce kernel.
inline constexpr int kMuseAttnGqaSplitK = 16;
inline size_t muse_attn_ring_split_partials_bytes(int num_heads, int head_dim) {
    return static_cast<size_t>(num_heads) * kMuseAttnGqaSplitK *
           (static_cast<size_t>(head_dim) + 2) * sizeof(float);
}
void append_muse_attention_decode_ring_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q, const bf16* k_cache, const bf16* v_cache,
    bf16* out, const bf16* gate,
    float* attn_partials,
    const aurex::GraphControl* d_ctrl,
    int num_heads, int num_kv_heads, int head_dim,
    int ring_rows, int window);

// Batched D=128 variants for L0BatchPlan: launch all B rows in one grid (group(1) = batch row)
// using per-row device pointer tables `k_ptrs[B]` / `v_ptrs[B]`, eliminating B× kernel launches
// and making compiled command lists invariant to session ordering.
void append_muse_decode_prepare_qkv_batch_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* qkv, int qkv_stride,
    const bf16* q_norm, const bf16* k_norm,
    bf16* const* k_ptrs, bf16* const* v_ptrs,
    const aurex::GraphControl* d_ctrl,
    int batch_size, int num_heads_q, int num_kv_heads,
    int ring_rows, bool is_ring, float eps, float theta);

void append_muse_attention_decode_ring_batch_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkv, int qkv_stride,
    bf16* const* k_ptrs, bf16* const* v_ptrs,
    bf16* out, int out_stride, const bf16* gate,
    float* attn_partials, int partials_stride_f32,
    const aurex::GraphControl* d_ctrl,
    int batch_size, int num_heads, int num_kv_heads,
    int ring_rows, int window);

// Fused BF16 logits epilogue: x = bf16(tanh(float(x) * multiplier / cap) * cap) (or * multiplier).
void append_muse_logits_scale_softcap_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* logits, int64_t n, float multiplier, float cap);

// Direct-ring / linear GQA-16 Split-K multi-row attention for DFlash-2 verify (rows 2..16, head_dim=128).
// Shares KV cache loads across all 16 Q heads sharing a KV head (via WG L1 broadcast) and across 2 query
// rows per subgroup (32x KV traffic cut), eliminates ring gather/copy/mask kernels, and fuses sigmoid(gate).
inline constexpr int kMuseAttnVerifySplitK = 16;
inline size_t muse_attn_verify_partials_bytes(int rows, int num_heads, int head_dim) {
    return static_cast<size_t>(rows) * static_cast<size_t>(num_heads) *
           kMuseAttnVerifySplitK * (static_cast<size_t>(head_dim) + 2) * sizeof(float);
}
bool attention_verify_gqa16_bf16(
    sycl::queue& q,
    const bf16* q_ptr,
    const bf16* k_cache,
    const bf16* v_cache,
    const bf16* gate_ptr,
    bf16* out_ptr,
    float* partials,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int cache_rows,
    int window,
    bool is_ring);

// Direct-ring / linear GQA-16 prefill attention (rows >= 17, head_dim=128, 16 Q heads per KV head).
// Eliminates ring_gather_prefix, copy_rows_into_slice, and the 5.2 MB FP32 sliding mask tensor,
// shares K/V across all 16 Q heads via 16 KB SLM tiles with heavy-first causal dispatch,
// and fuses the sigmoid(gate) epilogue.
bool attention_prefill_gqa16_xmx_bf16(
    sycl::queue& q,
    const bf16* q_ptr,
    const bf16* k_cache,
    const bf16* v_cache,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int cache_rows,
    int window,
    bool is_ring);

bool attention_prefill_gqa16_bf16(
    sycl::queue& q,
    const bf16* q_ptr,
    const bf16* k_cache,
    const bf16* v_cache,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int cache_rows,
    int window,
    bool is_ring);

// --- C1k: Multi-row Level Zero verify helpers (rows in [2..16]) ---
void append_muse_rms_norm_rows_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* x, const bf16* w, bf16* out,
    int rows, int hidden_size, float eps);

void append_muse_post_norm_residual_rows_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* hidden, const bf16* sublayer, const bf16* w,
    int rows, int hidden_size, float eps);

void append_muse_post_norm_residual_and_rmsnorm_rows_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    bf16* hidden, const bf16* sublayer, const bf16* post_w,
    const bf16* next_w, bf16* norm_out,
    int rows, int hidden_size, float post_eps, float next_eps);

// Eager SYCL launchers reusing the GRF-cached multi-row norm kernels (C6-4a).
bool post_norm_residual_rows_bf16(
    sycl::queue& q,
    bf16* hidden, const bf16* sublayer, const bf16* w,
    int rows, int hidden_size, float eps);

bool post_norm_residual_and_rmsnorm_rows_bf16(
    sycl::queue& q,
    bf16* hidden, const bf16* sublayer, const bf16* post_w,
    const bf16* next_w, bf16* norm_out,
    int rows, int hidden_size, float post_eps, float next_eps);

// Fused post_norm_residual + next rms_norm + per-row symmetric INT8 quantization
// (bit-exact with Aurex quantize_bf16_to_s8_per_row: rint(x * 127 / max|x|)).
// norm_out may be nullptr when callers only consume s8_out + row_scales.
bool post_norm_residual_and_rmsnorm_quant_s8_rows_bf16(
    sycl::queue& q,
    bf16* hidden, const bf16* sublayer, const bf16* post_w,
    const bf16* next_w, bf16* norm_out, int8_t* s8_out, float* row_scales,
    int rows, int hidden_size, float post_eps, float next_eps);

struct MuseVerifyBatchBf16Slots {
    static constexpr int kMaxSlots = 4;
    static constexpr int kMaxTreeNodes = 16;
    bf16* k_cache[kMaxSlots]{};
    bf16* v_cache[kMaxSlots]{};
    int start_pos[kMaxSlots]{};
    int rows[kMaxSlots]{};
    int cache_rows[kMaxSlots]{};
    int q_row_off[kMaxSlots]{};
    bool use_tree = false;
    int8_t tree_depth[kMaxSlots][kMaxTreeNodes]{};
    uint16_t tree_anc_mask[kMaxSlots][kMaxTreeNodes]{};
};

// Stage 2K: Conflict-free in-place KV compaction for accepted draft-tree path across <=32 local layers.
// Copies KV[start_pos + path[d]] -> KV[start_pos + d] sequentially for d = 1..commit_len-1.
struct MuseTreeCompactBf16Desc {
    static constexpr int kMaxLayers = 32;
    static constexpr int kMaxPath = 16;
    int num_layers = 0;
    int num_kv_heads = 0;
    int head_dim = 128;
    int start_pos = 0;
    int commit_len = 0;
    bf16* k_cache[kMaxLayers]{};
    bf16* v_cache[kMaxLayers]{};
    int cache_rows[kMaxLayers]{};
    uint8_t is_ring[kMaxLayers]{};
    int8_t path[kMaxPath]{};
};

bool compact_kv_tree_bf16(sycl::queue& q, const MuseTreeCompactBf16Desc& desc);

// Stage 2G: Batched fused QKV split + Q/K RMSNorm + optional RoPE + ring/linear KV store
// across c<=4 sessions in ONE launch.
bool prepare_qkv_batch_d128_bf16(
    sycl::queue& q,
    const bf16* qkv_all, bf16* q_out_all,
    const bf16* q_norm, const bf16* k_norm,
    const MuseVerifyBatchBf16Slots& slots,
    int c, int max_rows, int num_heads_q, int num_kv_heads,
    bool is_ring, float eps, float theta);

// Stage 2G: Batched GQA-16 verify attention across c<=4 sessions (1 Stage-1 + 1 Stage-2 launch).
// Caller must allocate partials for at least total_rows * num_heads.
bool attention_verify_gqa16_batch_bf16(
    sycl::queue& q,
    const bf16* q_all,
    const bf16* gate_all,
    bf16* out_all,
    float* partials,
    int total_rows,
    int max_rows,
    const MuseVerifyBatchBf16Slots& slots,
    int c,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int window,
    bool is_ring);

// Eager fused multi-row QKV split + Q/K RMSNorm + optional RoPE + ring/linear KV store (C6-4b).
bool prepare_qkv_d128_bf16(
    sycl::queue& q,
    const bf16* qkv_rows, bf16* q_out,
    const bf16* q_norm, const bf16* k_norm,
    bf16* k_cache, bf16* v_cache,
    int rows, int start_pos, int num_heads_q, int num_kv_heads,
    int cache_rows, bool is_ring, float eps, float theta);

// Stage 2K-B: Compact 56-byte per-step tree control block for c=1 L0VerifyPlan.
struct MuseTreeVerifyCtrl {
    uint32_t active = 0;
    uint32_t pad = 0;
    int8_t depth[16]{};
    uint16_t anc_mask[16]{};
};

// Fused multi-row QKV split + Q/K RMSNorm + optional RoPE + ring/linear KV store.
// Reads interleaved [rows, (nQ + 2*nKv) * 128] qkv_rows, writes contiguous [rows, nQ * 128] q_out,
// and writes K/V directly to k_cache/v_cache slots starting at d_ctrl->step.
void append_muse_verify_prepare_qkv_d128_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* qkv_rows, bf16* q_out,
    const bf16* q_norm, const bf16* k_norm,
    bf16* k_cache, bf16* v_cache,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads_q, int num_kv_heads,
    int ring_rows, bool is_ring, float eps, float theta,
    const MuseTreeVerifyCtrl* d_tree = nullptr);

// L0 command-list version of attention_verify_gqa16_bf16 reading start_pos from d_ctrl->step.
bool append_muse_attention_verify_gqa16_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_ptr, const bf16* k_cache, const bf16* v_cache,
    const bf16* gate_ptr, bf16* out_ptr, float* partials,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads, int num_kv_heads, int head_dim,
    int cache_rows, int window, bool is_ring,
    const MuseTreeVerifyCtrl* d_tree = nullptr);

// C13-1: XMX dpas<8,8> BF16 SplitK=16 4-row Stage-1 kernel for sliding/full verify attention.
// Writes partial_o/m/l in exact MuseAttnVerifyGqa16Stage2Kernel layout.
bool append_muse_attention_verify_gqa16_xmx_stage1_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_ptr, const bf16* k_cache, const bf16* v_cache,
    float* partial_o, float* partial_m, float* partial_l,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads, int num_kv_heads,
    int cache_rows, int window, bool is_ring, float scale_log2e,
    const MuseTreeVerifyCtrl* d_tree = nullptr);

// L0 command-list DFlash-2 tap scatter: [rows, H] -> [rows, num_taps * H] at tap_idx.
void append_muse_dflash2_scatter_tap_bf16_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* src_hidden, bf16* dst_concat,
    int rows, int hidden_size, int num_taps, int tap_idx);

} // namespace ops
