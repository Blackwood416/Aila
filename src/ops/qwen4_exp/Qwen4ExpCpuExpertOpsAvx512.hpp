#pragma once
#include "Qwen4ExpCpuExpertOps.hpp"

// Runtime-gated AVX-512 (F/BW/DQ/VL/VBMI/VNNI) cold-expert kernels.
// Implemented in Qwen4ExpCpuExpertOpsAvx512.cpp (compiled with -mavx512* only).
namespace ops {
namespace cpu {
namespace avx512_kernels {

bool available();
bool self_test();
extern thread_local bool g_in_selftest;
// AVX-512 VNNI+VBMI equivalent of nf4_q8_dot_activation64 (bit-exact with AVX2 path).
float nf4_q8_dot_activation64(const uint8_t* packed, const float* absmax,
                              const MoeNestedScaleHost& nested, size_t row,
                              const int8_t* input, const float* input_scales,
                              __m128i lut, float lut_scale, bool nf4_scale_shift,
                              int scale_mode, int columns);
void nf4_q8_dot_activation64_rows4(const uint8_t* packed, const float* absmax,
                                   const MoeNestedScaleHost& nested, size_t row0, size_t row1,
                                   size_t row2, size_t row3, const int8_t* input,
                                   const float* input_scales, __m128i lut, float lut_scale,
                                   bool nf4_scale_shift, int scale_mode, int columns, float* output);
void gate_up_swiglu(const MoeExpertSlotHost& slot, const float* x_f32, bf16* h,
                    int r_begin, int r_end, int tokens, const float* quant_map,
                    int in_features, int intermediate_size, int blocksize);
void down(const MoeExpertSlotHost& slot, const float* h_f32, float* out,
          int row_begin, int row_end, int tokens, const float* quant_map,
          float weight, bool accumulate, int intermediate_size, int out_features,
          int blocksize);

} // namespace avx512_kernels
} // namespace cpu
} // namespace ops
