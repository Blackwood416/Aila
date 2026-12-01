#pragma once

#include "../core/Context.hpp"
#include <aurex/graph.hpp>
#include <cstdint>

namespace ops {

// High-bandwidth ESIMD NF4 GEMV using a 1 KB packed FP16x2 byte-level SLM LUT
// (single slm_gather decodes 64 NF4 weights per block64), double-buffered
// 128B/256B OWord streaming loads, and K-split workgroup reduction for tall/narrow
// projections (e.g. down_proj [5120, 17408]).
//
// Supports both compact BF16 scales (scales_bf16=true) and F32 scales
// (scales_bf16=false), and both standard NF4 LUT (qmap_or_null=nullptr) and
// custom 16-entry F32 LUT.
//
// Returns false without submitting work when the shape or alignment is not
// supported (requires group_size == 64, K > 0, K % 256 == 0, rows in [1, 4]).
bool try_esimd_nf4_gemv_bf16(Context& ctx,
                             const uint8_t* w_packed,
                             const void* scales,
                             bool scales_bf16,
                             const float* qmap_or_null,
                             const sycl::ext::oneapi::bfloat16* x,
                             sycl::ext::oneapi::bfloat16* y,
                             int N,
                             int K,
                             int group_size,
                             int rows);

// Fused Gate+Up+SwiGLU ESIMD NF4 GEMV:
//   W_packed is [2 * ff_dim, K / 2], scales is [2 * ff_dim, K / 64],
//   X is [rows, K], Y is [rows, ff_dim].
// Returns false without submitting work when unsupported.
bool try_esimd_nf4_gate_up_swiglu_bf16(Context& ctx,
                                       const uint8_t* w_packed,
                                       const void* scales,
                                       bool scales_bf16,
                                       const float* qmap_or_null,
                                       const sycl::ext::oneapi::bfloat16* x,
                                       sycl::ext::oneapi::bfloat16* y,
                                       int ff_dim,
                                       int K,
                                       int group_size,
                                       int rows);

// Native Level Zero Decode Graph recorders (via aurex::GraphBuilder::custom_l0_node).
// Record rows=1 ESIMD NF4 GEMV / GateUpSwiGLU directly into the closed L0 Regular
// Command List. Returns false without modifying the graph if unsupported.
bool record_esimd_nf4_gemv_l0(Context& ctx,
                              aurex::GraphBuilder& gb,
                              aurex::TensorId x,
                              int N,
                              int K,
                              int group_size,
                              const uint8_t* w_packed,
                              const void* scales,
                              bool scales_bf16,
                              const float* qmap_or_null,
                              aurex::TensorId& out);

bool record_esimd_nf4_gate_up_swiglu_l0(Context& ctx,
                                        aurex::GraphBuilder& gb,
                                        aurex::TensorId x,
                                        int ff_dim,
                                        int K,
                                        int group_size,
                                        const uint8_t* w_packed,
                                        const void* scales,
                                        bool scales_bf16,
                                        const float* qmap_or_null,
                                        aurex::TensorId& out);

// Records a 2-pass ESIMD BF16 argmax + 4-byte D2H copy to pinned host memory
// directly into a Level Zero Regular Command List via GraphBuilder::custom_l0_node.
// Tie-breaking matches ops::argmax (strictly greater value, or equal value with
// smaller index; returns 0 if all logits are NaN).
bool record_esimd_argmax_l0(Context& ctx,
                            aurex::GraphBuilder& gb,
                            aurex::TensorId logits,
                            int vocab_size,
                            int32_t* host_argmax_out);

} // namespace ops
