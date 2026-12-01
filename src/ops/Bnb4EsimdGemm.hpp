#pragma once

#include "../core/Context.hpp"
#include <cstdint>

namespace ops {

// Fused ESIMD XMX (dpasw<8,8>) standard-NF4 GEMM for BF16 activations/output:
//   C[M, N] = A[M, K] @ dequant(W_packed[N, K/2], scales[N, K/64])^T
//
// Features:
//   - Zero BF16 dequantization scratch VRAM and zero N-tiling / scatter passes.
//   - Zero-SLM 4-level ALU NF4 merge-tree decode inside GRF=256 split-barrier
//     double-buffered XMX tiles (64x128, 128x128 pipelined, and 128x256).
//   - Native support for both compact BF16 scales (scales_bf16=true) and F32
//     scales (scales_bf16=false), as well as arbitrary M and N (including
//     non-128-aligned projections such as linear_all N=16480 and odd VL tails).
//
// Returns false without submitting work when the shape, group_size, or pointer
// alignment is unsupported (requires group_size == 64, K > 0, K % 64 == 0,
// M > 0, N > 0, and 64B/32B aligned A/W pointers).
bool try_esimd_nf4_gemm_bf16(Context& ctx,
                             const uint8_t* w_packed,
                             const void* scales,
                             bool scales_bf16,
                             const sycl::ext::oneapi::bfloat16* a,
                             sycl::ext::oneapi::bfloat16* c,
                             int M,
                             int N,
                             int K,
                             int group_size);

// Fused Gate+Up+SwiGLU standard-NF4 ESIMD XMX GEMM for prefill:
//   W_packed is row-concatenated [2 * ff_dim, K/2] (first ff_dim = gate, next ff_dim = up),
//   scales is [2 * ff_dim, K/64], A is [M, K], Out is [M, ff_dim]:
//   Out = SiLU(A @ W_gate^T) * (A @ W_up^T)
// Eliminates the intermediate [M, 2*ff_dim] buffer and split_gate_up/swiglu passes.
// Requires group_size == 64, K % 64 == 0, ff_dim % 128 == 0, M > 0, and aligned pointers.
bool try_esimd_nf4_gate_up_swiglu_gemm_bf16(Context& ctx,
                                            const uint8_t* w_packed,
                                            const void* scales,
                                            bool scales_bf16,
                                            const sycl::ext::oneapi::bfloat16* a,
                                            sycl::ext::oneapi::bfloat16* out,
                                            int M,
                                            int ff_dim,
                                            int K,
                                            int group_size);

} // namespace ops
