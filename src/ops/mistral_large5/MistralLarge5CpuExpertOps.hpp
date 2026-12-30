#pragma once

#include "ops/CpuTilePool.hpp"

#include <cstdint>
#include <sycl/sycl.hpp>

namespace ops {
namespace cpu {

using bf16 = sycl::ext::oneapi::bfloat16;

struct Mxfp4CpuExpertSlot {
    const uint32_t* w1_weight = nullptr; // [Eh, L/8] u32 (LSB-first FP4 E2M1)
    const uint8_t*  w1_scales = nullptr; // [Eh, L/32] u8 (OCP E8M0)
    const uint32_t* w2_weight = nullptr; // row-major: [L, Eh/8] u32; col-major: [Eh, L/8] u32
    const uint8_t*  w2_scales = nullptr; // row-major: [L, Eh/32] u8; col-major: [Eh/32, L] u8
    bool w2_col_major = false;
};

struct Mxfp4CpuTask {
    Mxfp4CpuExpertSlot slot{};
    int token = 0; // index into x[tokens, L]
};

struct Mxfp4CpuGroupedExpert {
    Mxfp4CpuExpertSlot slot{}; // requires slot.w2_col_major == true
    int row_start = 0;         // start index inside row_tokens / out
    int row_count = 0;         // number of tokens routed to this expert
};

struct Mxfp4CpuW2OnlyTask {
    const uint32_t* w2_weight = nullptr; // col-major [Eh, L/8] u32
    const uint8_t*  w2_scales = nullptr; // col-major [Eh/32, L] u8
    const bf16*     h_bf16 = nullptr;    // [Eh] post-clamped_relu2 activation from GPU W1
    float*          out_ptr = nullptr;   // optional [L] direct output destination (fallback: out + e * L)
};

struct Mxfp4CpuGroupedW2Expert {
    const uint32_t* w2_weight = nullptr; // col-major [Eh, L/8] u32
    const uint8_t*  w2_scales = nullptr; // col-major [Eh/32, L] u8
    const bf16*     h_bf16 = nullptr;    // [row_count, Eh] contiguous BF16 post-clamped_relu2
    float*          out_ptr = nullptr;   // [row_count, L] contiguous F32 output
    int             row_count = 0;
};

// Exact lossless cache-blocked 2x2 nibble transpose between GPU row-major W2
// (w:[L, Eh/2] bytes, s:[L, Eh/32] bytes) and Host Arena column-major W2_col
// (w:[Eh, L/2] bytes, s:[Eh/32, L] bytes). Requires L % 32 == 0, Eh % 32 == 0.
// Source and destination buffers must not alias.
void transpose_mxfp4_w2_row_to_col(
    const uint8_t* src_w, const uint8_t* src_s,
    uint8_t* dst_w, uint8_t* dst_s,
    int L, int Eh);

void transpose_mxfp4_w2_col_to_row(
    const uint8_t* src_w, const uint8_t* src_s,
    uint8_t* dst_w, uint8_t* dst_s,
    int L, int Eh);

// Executes a batch of OCP MXFP4 routed experts (no gate_proj, clamped_relu2 activation)
// entirely on CPU using AVX2/FMA (and optional CpuTilePool single-pass completion-ordered
// scheduling). When slot.w2_col_major is true, uses exact neuron-level sparse W2 skipping.
//   x   : [tokens, L] BF16 (host)
//   out : [count, L] F32 (host, overwritten per task)
// Requires L % 32 == 0, Eh % 32 == 0. All tasks in a batch must share w2_col_major.
void mxfp4_cpu_expert_batch_forward(
    const Mxfp4CpuTask* tasks,
    int count,
    const bf16* x,
    int tokens,
    float* out,
    int L,
    int Eh,
    float clamp_scale,
    CpuTilePool* pool = nullptr,
    bool exact_f32 = false);

// Executes grouped OCP MXFP4 routed experts (slot.w2_col_major == true) with multi-row
// AVX2 W1 weight reuse (chunks up to 4 rows: 2 W1-rows x 4 tokens = 8 YMM accumulators)
// followed by column-sparse W2_col execution.
//   row_tokens : [total_rows] indices into x[tokens, L]
//   out        : [total_rows, L] F32 (host, overwritten per row)
// Requires L % 32 == 0, Eh % 32 == 0.
void mxfp4_cpu_grouped_expert_batch_forward(
    const Mxfp4CpuGroupedExpert* experts,
    int num_experts,
    const int* row_tokens,
    int total_rows,
    const bf16* x,
    int tokens,
    float* out,
    int L,
    int Eh,
    float clamp_scale,
    CpuTilePool* pool = nullptr,
    bool exact_f32 = false);

// Executes a batch of column-major sparse MXFP4 W2-only projections on CPU
// from pre-computed BF16 post-clamped_relu2 activations produced by GPU W1.
// Writes to tasks[e].out_ptr if non-null, otherwise out + e * L.
// Requires L % 32 == 0, Eh % 32 == 0.
void mxfp4_cpu_w2_col_batch_forward(
    const Mxfp4CpuW2OnlyTask* tasks,
    int count,
    float* out,
    int L,
    int Eh,
    CpuTilePool* pool = nullptr);

// Grouped column-major sparse MXFP4 W2-only execution with multi-row weight reuse
// (up to 16 rows share each W2_col cache line & E8M0/FP4 decode in L1).
// Requires L % 32 == 0, Eh % 32 == 0.
void mxfp4_cpu_grouped_w2_col_batch_forward(
    const Mxfp4CpuGroupedW2Expert* experts,
    int num_experts,
    int L,
    int Eh,
    CpuTilePool* pool = nullptr);

} // namespace cpu
} // namespace ops
