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
    const uint32_t* w2_weight = nullptr; // [L, Eh/8] u32
    const uint8_t*  w2_scales = nullptr; // [L, Eh/32] u8
};

struct Mxfp4CpuTask {
    Mxfp4CpuExpertSlot slot{};
    int token = 0; // index into x[tokens, L]
};

// Executes a batch of OCP MXFP4 routed experts (no gate_proj, clamped_relu2 activation)
// entirely on CPU using AVX2/FMA (and optional CpuTilePool single-pass completion-ordered
// scheduling).
//   x   : [tokens, L] BF16 (host)
//   out : [count, L] F32 (host, overwritten per task)
// Requires L % 32 == 0, Eh % 32 == 0.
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

} // namespace cpu
} // namespace ops
