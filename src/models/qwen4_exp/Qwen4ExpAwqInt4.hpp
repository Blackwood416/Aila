#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace aila {
namespace qwen4exp {
namespace awq {

using bf16 = sycl::ext::oneapi::bfloat16;

// compressed-tensors "pack-quantized" W4A16 stores symmetric signed INT4
// values as offset-binary nibbles (stored = signed + 8, LSB-first 4-bit
// stream), with one BF16 scale per group of 128 input channels.  The internal
// Qwen4Exp expert slot layout is MLX affine 4-bit group_size=64:
//   w = unsigned_q * scale + bias
// Both encodings agree after splitting each g128 group into two identical g64
// groups with bias = -8 * scale:
//   (stored) * scale + (-8 * scale) = (stored - 8) * scale = signed * scale.
inline void expand_scales_to_mlx_g64(const bf16* src, int rows, int src_groups,
                                     int dup_factor, bf16* dst_scale, bf16* dst_bias) {
    const int dst_groups = src_groups * dup_factor;
    for (int r = 0; r < rows; ++r) {
        const bf16* s_row = src + static_cast<size_t>(r) * src_groups;
        bf16* ds_row = dst_scale + static_cast<size_t>(r) * dst_groups;
        bf16* db_row = dst_bias + static_cast<size_t>(r) * dst_groups;
        for (int g = 0; g < src_groups; ++g) {
            const bf16 s = s_row[g];
            const bf16 b = bf16(static_cast<float>(s) * -8.0f);
            for (int j = 0; j < dup_factor; ++j) {
                ds_row[g * dup_factor + j] = s;
                db_row[g * dup_factor + j] = b;
            }
        }
    }
}

}  // namespace awq
}  // namespace qwen4exp
}  // namespace aila
