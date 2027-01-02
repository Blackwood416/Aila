#pragma once

#include "../../core/Context.hpp"
#include "../../core/Tensor.hpp"
#include <array>
#include <cstdint>
#include <random>
#include <vector>
#include <sycl/sycl.hpp>

namespace ops {

using bf16 = sycl::ext::oneapi::bfloat16;

// Grouped causal dynamic depthwise convolution matching sglang/speculators DFlash2:
//   hidden: [rows, hidden_size] bf16
//   delta:  [rows, 2, taps, num_groups] bf16 (projection output; side selects 0=in or 1=out)
//   base:   [2, taps, hidden_size] bf16
//   out:    [rows, hidden_size] bf16
// Never crosses block_size boundary (position = row % block_size). FP32 accumulation, single bf16 round.
void dflash2_grouped_conv_bf16(
    Context& ctx,
    const bf16* hidden,
    const bf16* delta,
    const bf16* base,
    bf16* out,
    int rows,
    int hidden_size,
    int block_size,
    int taps,
    int group_size,
    int side,
    bf16* add_residual = nullptr);

// Fused Stage-P1 kernel: grouped_conv(side, add_residual) + in-register RMSNorm.
// Eliminates 10 launches and 10 [M, H] DRAM round-trips across 5 DFlash-2 layers.
bool dflash2_grouped_conv_add_rms_norm_bf16(
    Context& ctx,
    const bf16* hidden,
    const bf16* delta,
    const bf16* base,
    bf16* add_residual,
    const bf16* norm_weight,
    bf16* norm_out,
    int rows,
    int hidden_size,
    int block_size,
    int taps,
    int group_size,
    int side,
    float eps);

// Standard Qwen3 per-head RMSNorm (direct weight multiply, NOT 1+w) + 1D NeoX RoPE (full head_dim).
//   src: [rows, num_heads, head_dim] bf16
//   norm_weight: [head_dim] bf16
//   dst: [rows, num_heads, head_dim] bf16 (can alias src for in-place)
//   position for row r is start_pos + r.
void dflash2_head_rmsnorm_rope_bf16(
    Context& ctx,
    const bf16* src,
    const bf16* norm_weight,
    bf16* dst,
    int rows,
    int num_heads,
    int head_dim,
    int start_pos,
    float rope_theta,
    float eps);

// Write context K (with RMSNorm + RoPE) and V into a ring-addressed draft KV cache.
//   k_in, v_in: [rows, num_kv_heads, head_dim] bf16
//   k_norm_weight: [head_dim] bf16
//   k_cache, v_cache: [kv_capacity, num_kv_heads, head_dim] bf16
//   row r corresponds to logical position (start_pos + r), written to slot (start_pos + r) % kv_capacity.
void dflash2_write_ctx_kv_bf16(
    Context& ctx,
    const bf16* k_in,
    const bf16* v_in,
    const bf16* k_norm_weight,
    bf16* k_cache,
    bf16* v_cache,
    int rows,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int kv_capacity,
    float rope_theta,
    float eps);

// GQA block attention over [cached prefix (0..prefix_len-1) | current block (0..block_size-1)].
//   q: [block_size, num_heads, head_dim] bf16 (already normed + roped at start_pos + 0..block_size-1)
//   k_cur, v_cur: [block_size, num_kv_heads, head_dim] bf16 (k_cur already normed + roped)
//   k_cache, v_cache: [kv_capacity, num_kv_heads, head_dim] bf16 (ring-addressed by logical pos % kv_capacity)
//   out: [block_size, num_heads, head_dim] bf16
//   sliding_window <= 0 means unlimited prefix; > 0 enforces kv_pos > q_pos - sliding_window.
//   is_causal == true: within current block, q_idx attends to j <= q_idx; false: bidirectional within block.
void dflash2_block_attention_bf16(
    Context& ctx,
    const bf16* q,
    const bf16* k_cur,
    const bf16* v_cur,
    const bf16* k_cache,
    const bf16* v_cache,
    bf16* out,
    int block_size,
    int prefix_len,
    int kv_capacity,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    bool is_causal,
    int sliding_window);

// Elementwise residual add: dst[i] = bf16(float(a[i]) + float(b[i])).
void dflash2_add_bf16(
    Context& ctx,
    const bf16* a,
    const bf16* b,
    bf16* dst,
    size_t count);

struct DFlash2BatchRopeSlots {
    static constexpr int kMaxSlots = 4;
    int start_pos[kMaxSlots]{};
};

// Stage 2H: Batched zero-barrier SG16 Q+K RMSNorm + NeoX RoPE (head_dim=128) across c<=4 sessions in ONE launch.
bool dflash2_head_rmsnorm_rope_qk_batch_d128_bf16(
    Context& ctx,
    bf16* q_all, const bf16* q_norm_weight,
    bf16* k_all, const bf16* k_norm_weight,
    int c, int block_size,
    int num_heads_q, int num_kv_heads,
    const DFlash2BatchRopeSlots& slots,
    float rope_theta, float eps,
    int q_ld = 0, int k_ld = 0);

// Row-wise Top-K over [rows, vocab_size] bf16 logits with FP32 comparison and lowest-ID tie-break.
//   out_ids_host: [rows, k] int32 (pinned host or device accessible)
//   out_vals_host: [rows, k] float32 (after optional output_multiplier and tanh softcap)
//   scratch_vals: [rows, num_chunks * k] f32 device buffer (num_chunks = ceil(vocab_size / 1024))
//   scratch_ids:  [rows, num_chunks * k] s32 device buffer
//   out_ids_dev:  [rows, k] s32 device buffer
//   out_vals_dev: [rows, k] f32 device buffer
int dflash2_topk_num_chunks(int vocab_size);

void dflash2_row_topk_bf16(
    Context& ctx,
    const bf16* logits,
    int rows,
    int vocab_size,
    int k,
    float output_multiplier,
    float softcap, // <= 0 disables softcapping
    float* scratch_vals,
    int32_t* scratch_ids,
    int32_t* out_ids_dev,
    float* out_vals_dev);

// Single-request greedy CandidateSelector walk on CPU (using host/mmap BF16 codebooks).
//   proj_h_host: [slots, rank] bf16
//   cand_ids_host: [slots, k] int32
//   unary_vals_host: [slots, k] float32
//   pred_codebook_host, succ_codebook_host: [vocab_size, rank] bf16
//   Returns `slots` selected token IDs matching sglang/speculators greedy lattice walk.
void dflash2_selector_greedy_host(
    const bf16* proj_h_host,
    const int32_t* cand_ids_host,
    const float* unary_vals_host,
    const bf16* pred_codebook_host,
    const bf16* succ_codebook_host,
    int slots,
    int top_k,
    int rank,
    int vocab_size,
    int anchor_token_id,
    int32_t* out_tokens_host,
    float* out_margins_host = nullptr,
    const std::vector<int>* banned_tokens = nullptr);

// Stage 2K: Best-first branching draft tree over DFlash-2 selector scores (no extra drafter pass).
// Node 0 is the anchor token (parent=-1, depth=0, anc_mask=1). Nodes 1..num_nodes-1 satisfy parent[n] < n.
struct DFlash2DraftTree {
    static constexpr int kMaxNodes = 16;
    int num_nodes = 0;
    std::array<int32_t, kMaxNodes> tokens{};
    std::array<int8_t, kMaxNodes> parent{};
    std::array<int8_t, kMaxNodes> depth{};
    std::array<uint16_t, kMaxNodes> anc_mask{};
    std::array<float, kMaxNodes> cum_logp{};
    std::array<float, kMaxNodes> margins{};
};

struct DFlash2TreeScratch {
    std::vector<float> ctx_heap;
    std::vector<float> scores;
    std::vector<int> order;
    struct FrontierCand {
        float cum_logp;
        float margin;
        int32_t token;
        int8_t parent;
        int8_t depth;
    };
    std::vector<FrontierCand> frontier;
};

void dflash2_selector_tree_host(
    const bf16* proj_h_host,
    const int32_t* cand_ids_host,
    const float* unary_vals_host,
    const bf16* pred_codebook_host,
    const bf16* succ_codebook_host,
    int slots,
    int top_k,
    int rank,
    int vocab_size,
    int anchor_token_id,
    int max_nodes,
    DFlash2DraftTree& out_tree,
    const std::vector<int>* banned_tokens = nullptr,
    int max_children_per_node = 4,
    DFlash2TreeScratch* scratch = nullptr);

// Single-request sampling CandidateSelector walk on CPU (using host/mmap BF16 codebooks).
// Builds exact normalized draft distribution q_e over the top-K candidates using post-selector scores,
// temperature, eff_top_k, top_p, and optional banned tokens, draws token x_{e+1} ~ q_e sequentially,
// and outputs both sampled tokens and per-slot discrete distributions for exact Leviathan rejection sampling.
void dflash2_selector_sample_host(
    const bf16* proj_h_host,
    const int32_t* cand_ids_host,
    const float* unary_vals_host,
    const bf16* pred_codebook_host,
    const bf16* succ_codebook_host,
    int slots,
    int top_k,
    int rank,
    int vocab_size,
    int anchor_token_id,
    float inv_temperature,
    int eff_top_k,
    float top_p,
    const std::vector<int>* banned_tokens,
    std::mt19937& rng,
    int32_t* out_tokens_host,
    int32_t* out_dist_ids_host,
    float* out_dist_probs_host,
    int* out_dist_counts_host,
    float* out_confidences_host = nullptr);

// Single-request greedy CandidateSelector walk on GPU (using device BF16 codebooks).
void dflash2_selector_greedy_device(
    Context& ctx,
    const bf16* proj_h_dev,
    const int32_t* cand_ids_dev,
    const float* unary_vals_dev,
    const bf16* pred_codebook_dev,
    const bf16* succ_codebook_dev,
    int slots,
    int top_k,
    int rank,
    int vocab_size,
    int anchor_token_id,
    int32_t* out_tokens_dev,
    float* out_margins_dev = nullptr);


// Copy one captured target layer hidden state [rows, hidden_size] bf16 into
// concatenated buffer [rows, num_taps * hidden_size] bf16 at tap index `tap_idx`.
void dflash2_scatter_tap_bf16(
    Context& ctx,
    const bf16* src_hidden,
    bf16* dst_concat,
    int rows,
    int hidden_size,
    int num_taps,
    int tap_idx);

// Pack the first `out_prop` prediction rows [s * block_size + 1 .. s * block_size + out_prop]
// for s in [0, c) into contiguous [c * out_prop, hidden_size] bf16 (out_prop <= 0 => block_size - 1).
void dflash2_pack_pred_rows_bf16(
    Context& ctx,
    const bf16* src_hidden,
    bf16* dst_pred,
    int c,
    int block_size,
    int hidden_size,
    int out_prop = 0);

} // namespace ops
