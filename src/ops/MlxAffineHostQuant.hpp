#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace aila {
namespace mlx_host {

inline float bf16_bits_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        u = (u & 0x80000000u) | 0x7fc00000u;
    } else {
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7fffu + lsb;
    }
    return static_cast<uint16_t>(u >> 16);
}

// Quantizes row-major BF16 [rows, cols] into MLX affine 8-bit group-64:
//   packed: one uint8 code per weight (stored as little-endian U32 words by caller)
//   scales_bits/biases_bits: BF16 bit patterns [rows, cols/64]
// The BF16-rounded scale/bias are used during quantization so dequantization
// from the stored BF16 parameters reproduces the intended grid.
inline void quantize_bf16_rows_to_mlx8_g64(const uint16_t* src, int rows, int cols,
                                           uint8_t* packed,
                                           uint16_t* scales_bits,
                                           uint16_t* biases_bits,
                                           int threads = 0) {
    if (!src || !packed || !scales_bits || !biases_bits ||
        rows <= 0 || cols <= 0 || (cols % 64) != 0) {
        return;
    }
    const int groups = cols / 64;
    auto worker = [&](int row_begin, int row_end) {
        for (int r = row_begin; r < row_end; ++r) {
            const uint16_t* row_src = src + static_cast<size_t>(r) * static_cast<size_t>(cols);
            uint8_t* row_dst = packed + static_cast<size_t>(r) * static_cast<size_t>(cols);
            uint16_t* row_s = scales_bits + static_cast<size_t>(r) * static_cast<size_t>(groups);
            uint16_t* row_b = biases_bits + static_cast<size_t>(r) * static_cast<size_t>(groups);
            for (int g = 0; g < groups; ++g) {
                const int k0 = g * 64;
                float wmin = bf16_bits_to_f32(row_src[k0]);
                float wmax = wmin;
                for (int k = k0 + 1; k < k0 + 64; ++k) {
                    const float v = bf16_bits_to_f32(row_src[k]);
                    if (v < wmin) wmin = v;
                    if (v > wmax) wmax = v;
                }
                const float span = wmax - wmin;
                const float scale_raw = (span > 0.0f) ? (span * (1.0f / 255.0f)) : 1.0f;
                const uint16_t s_bits = f32_to_bf16_bits(scale_raw);
                const uint16_t b_bits = f32_to_bf16_bits(wmin);
                row_s[g] = s_bits;
                row_b[g] = b_bits;
                const float scale = bf16_bits_to_f32(s_bits);
                const float bias = bf16_bits_to_f32(b_bits);
                const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                for (int k = k0; k < k0 + 64; ++k) {
                    if (scale <= 0.0f) {
                        row_dst[k] = 0;
                        continue;
                    }
                    int q = static_cast<int>(std::lround(
                        (bf16_bits_to_f32(row_src[k]) - bias) * inv));
                    q = std::clamp(q, 0, 255);
                    row_dst[k] = static_cast<uint8_t>(q);
                }
            }
        }
    };
    int n_threads = threads > 0 ? threads
                                : std::max(1, std::min(8, static_cast<int>(
                                      std::thread::hardware_concurrency())));
    if (static_cast<int64_t>(rows) * cols < 262144) n_threads = 1;
    n_threads = std::max(1, std::min(n_threads, rows));
    if (n_threads <= 1) {
        worker(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));
    const int chunk = (rows + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        const int r0 = t * chunk;
        const int r1 = std::min(rows, r0 + chunk);
        if (r0 < r1) pool.emplace_back(worker, r0, r1);
    }
    for (auto& th : pool) th.join();
}

}  // namespace mlx_host
}  // namespace aila
