#pragma once

#include <cstdint>

namespace aila {
namespace mlx_host {

// Resolve MLX affine (bits, group_size) from packed U32 word count and
// scales/biases group count. Mirrors LoadMlxAffineWeightRef's ambiguity check.
inline bool resolve_affine_layout(int64_t packed_words_u32,
                                  int64_t groups_per_row,
                                  int* bits_out,
                                  int* group_size_out,
                                  int64_t* in_features_out = nullptr,
                                  int bits_hint = 0,
                                  int group_size_hint = 0) {
    if (packed_words_u32 <= 0 || groups_per_row <= 0) return false;
    int bits = 0;
    int gs = 0;
    int64_t in_f = 0;
    int matches = 0;
    const int bit_candidates[6] = {2, 3, 4, 5, 6, 8};
    const int gs_candidates[3] = {32, 64, 128};
    const int64_t total_bits = packed_words_u32 * 32;
    for (int bc : bit_candidates) {
        if (bits_hint > 0 && bc != bits_hint) continue;
        if ((total_bits % bc) != 0) continue;
        const int64_t candidate_in = total_bits / bc;
        for (int gc : gs_candidates) {
            if (group_size_hint > 0 && gc != group_size_hint) continue;
            if (groups_per_row * gc == candidate_in) {
                bits = bc;
                gs = gc;
                in_f = candidate_in;
                ++matches;
            }
        }
    }
    if (matches != 1) return false;
    if (bits_out) *bits_out = bits;
    if (group_size_out) *group_size_out = gs;
    if (in_features_out) *in_features_out = in_f;
    return true;
}

inline uint32_t read_code(const uint8_t* row, int k, int bits) {
    if (bits == 8) return row[k];
    if (bits == 4) {
        const uint8_t b = row[k >> 1];
        return (k & 1) ? static_cast<uint32_t>((b >> 4) & 0xFu)
                       : static_cast<uint32_t>(b & 0xFu);
    }
    const size_t bit_pos = static_cast<size_t>(k) * static_cast<size_t>(bits);
    const size_t byte_idx = bit_pos >> 3;
    const uint32_t shift = static_cast<uint32_t>(bit_pos & 7u);
    uint32_t raw = static_cast<uint32_t>(row[byte_idx]);
    if (shift + static_cast<uint32_t>(bits) > 8u) {
        raw |= static_cast<uint32_t>(row[byte_idx + 1]) << 8;
    }
    return (raw >> shift) & ((1u << bits) - 1u);
}

// Dequantize one MLX affine row (LSB-first packed nibbles/byte stream).
// Param may be BF16 or F32; Out may be any float-convertible bf16 type.
template <typename Param, typename Out>
inline void dequant_row(const uint8_t* w_row,
                        const Param* scales,
                        const Param* biases,
                        int cols,
                        int bits,
                        int group_size,
                        Out* dst) {
    if (!w_row || !scales || !biases || !dst || cols <= 0 ||
        bits <= 0 || group_size <= 0 || (cols % group_size) != 0) {
        return;
    }
    const int groups = cols / group_size;
    for (int g = 0; g < groups; ++g) {
        const float sc = static_cast<float>(scales[g]);
        const float bi = static_cast<float>(biases[g]);
        const int base = g * group_size;
        for (int j = 0; j < group_size; ++j) {
            const int k = base + j;
            const uint32_t q = read_code(w_row, k, bits);
            dst[k] = Out(static_cast<float>(q) * sc + bi);
        }
    }
}

} // namespace mlx_host
} // namespace aila
