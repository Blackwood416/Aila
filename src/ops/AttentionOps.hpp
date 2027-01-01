#pragma once

#include "Ops.hpp"

namespace ops {

// Sliding-window ring-cache variant of decode_prepare_qkv_partial (BF16 KV
// only, non-interleaved): per-element Q/K RMSNorm, partial RoPE at rope_pos
// and the V copy are identical to decode_prepare_qkv_partial, but the K/V
// cache row is written at cache_slot of a ring tensor whose row stride is
// k_cache.shape(1) instead of at rope_pos. This decouples the RoPE position
// from the ring write index without touching the fused kernel's arithmetic.
void decode_prepare_qkv_partial_ring(
    Context& ctx, Tensor& q, Tensor& k, Tensor& v,
    Tensor& q_norm_weight, Tensor& k_norm_weight,
    Tensor& k_cache, Tensor& v_cache,
    int rope_pos, int cache_slot,
    int num_heads_q, int num_kv_heads, int head_dim,
    float eps, int rotary_dim, float theta);

// Direct ring-KV BF16 decode attention (zero gather copy, optional fused
// sigmoid gate). Uses 16 interleaved slices per head (WG=512) with explicit
// per-slice SLM dot reduction and clamped online-softmax rescaling so it stays
// exact regardless of IGC sub-group width. Requires head_dim in {32,64,128,256}.
void attention_decode_ring_bf16(
    Context& ctx, const Tensor& q, const Tensor& k_ring, const Tensor& v_ring,
    Tensor& output, const Tensor* gate_buf,
    int num_heads, int num_kv_heads, int head_dim,
    int first_pos, int vis, int ring_rows);

// Graph-safe sparse-QSA selector validation. This node must run immediately
// before attention_decode_exact_head256_block_native_graph: it validates every
// active block, tail token and cache row selected by GraphControl, and marks
// sticky abort on failure without modifying attention output or cache state.
void attention_validate_qsa_active_blocks_graph(
    Context& ctx, const Tensor& k_cache, const Tensor& v_cache,
    const Tensor& active_blocks, GraphControl control, int num_kv_heads,
    int layer = 0);

// Diagnostic A/B variant of the block-native graph attention. It caches the
// selected cache row for each active token in SLM once per tile work-group,
// then reuses it for both QK and PV. The production entry point above remains
// on the original path until real-model timing clears the default-on gate.
void attention_decode_exact_head256_block_native_graph_token_cache(
    Context& ctx, const Tensor& q, const Tensor& k_cache,
    const Tensor& v_cache, Tensor& output, Tensor& partials_buf,
    const Tensor& active_blocks, GraphControl control, int num_heads,
    int num_kv_heads, const Tensor* gate_buf = nullptr, int layer = 0);

} // namespace ops
