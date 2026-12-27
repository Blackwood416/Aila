#pragma once

#include "ops/CpuTilePool.hpp"

#include <cstdint>
#include <vector>
#include <sycl/sycl.hpp>

namespace ops {
namespace cpu {

using bf16 = sycl::ext::oneapi::bfloat16;

struct Mlx4CpuChunkDesc {
    // gate_up: [2 * chunk_inter, hidden], gate rows [0..chunk_inter), up rows [chunk_inter..2*chunk_inter)
    const uint32_t* gu_weight = nullptr; // [2 * chunk_inter, hidden / 8] u32 (LSB-first 4-bit)
    const bf16*     gu_scales = nullptr; // [2 * chunk_inter, hidden / 64] bf16
    const bf16*     gu_biases = nullptr; // [2 * chunk_inter, hidden / 64] bf16
    // down: [hidden, chunk_inter]
    const uint32_t* down_weight = nullptr; // [hidden, chunk_inter / 8] u32 (LSB-first 4-bit)
    const bf16*     down_scales = nullptr; // [hidden, chunk_inter / 64] bf16
    const bf16*     down_biases = nullptr; // [hidden, chunk_inter / 64] bf16
    int chunk_inter = 0; // positive multiple of 64
    int hidden = 0;      // positive multiple of 64
};

struct Mlx4CpuMlpScratch {
    int cap_tokens = 0;
    int cap_hidden = 0;
    int cap_inter = 0;

    // Input activations [tokens, hidden] (g64 symmetric Q8 + group-major packed layout)
    std::vector<int8_t> x_q;          // [tokens, hidden]
    std::vector<float>  x_sc;         // [tokens, hidden / 64]
    std::vector<float>  x_sum64;      // [tokens, hidden / 64]
    std::vector<int8_t> x_q_packed;   // [hidden / 64, 16, 64]
    std::vector<float>  x_sc_packed;  // [hidden / 64, 16]
    std::vector<float>  x_sum_packed; // [hidden / 64, 16]
    std::vector<float>  x_f32;        // [tokens, hidden]

    // Intermediate SwiGLU activations [tokens, max_chunk_inter]
    std::vector<float>  h_f32;
    std::vector<int8_t> h_q;          // [tokens, max_chunk_inter]
    std::vector<float>  h_sc;         // [tokens, max_chunk_inter / 64]
    std::vector<float>  h_sum64;      // [tokens, max_chunk_inter / 64]
    std::vector<int8_t> h_q_packed;   // [max_chunk_inter / 64, 16, 64]
    std::vector<float>  h_sc_packed;  // [max_chunk_inter / 64, 16]
    std::vector<float>  h_sum_packed; // [max_chunk_inter / 64, 16]

    // Accumulated output [tokens, hidden]
    std::vector<float>  out_f32;

    void Ensure(int max_tokens, int hidden, int max_chunk_inter);
};

// Computes sum_{c=0}^{num_chunks-1} down_c(silu(gate_c(x)) * up_c(x)) -> out_bf16 [tokens, hidden].
// Requires hidden % 64 == 0, every chunk_inter % 64 == 0, and 1 <= tokens <= 16.
// Zero heap allocations after scratch.Ensure(tokens, hidden, max_chunk_inter).
void mlx4_cpu_mlp_chunks_forward(
    const Mlx4CpuChunkDesc* chunks,
    int num_chunks,
    const bf16* x_bf16,
    int tokens,
    bf16* out_bf16,
    Mlx4CpuMlpScratch& scratch,
    CpuTilePool* pool = nullptr,
    bool exact_f32 = false);

} // namespace cpu
} // namespace ops
