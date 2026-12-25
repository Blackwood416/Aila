#include "ops/MlxAffineCpuOps.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#if defined(_MSC_VER)
#include <immintrin.h>
#else
#include <x86intrin.h>
#endif

namespace ops {
namespace cpu {

void Mlx4CpuMlpScratch::Ensure(int max_tokens, int hidden, int max_chunk_inter) {
    if (max_tokens <= cap_tokens && hidden <= cap_hidden && max_chunk_inter <= cap_inter) {
        return;
    }
    cap_tokens = std::max(cap_tokens, max_tokens);
    cap_hidden = std::max(cap_hidden, hidden);
    cap_inter = std::max(cap_inter, max_chunk_inter);
    const size_t t_h = static_cast<size_t>(cap_tokens) * static_cast<size_t>(cap_hidden);
    const size_t t_i = static_cast<size_t>(cap_tokens) * static_cast<size_t>(cap_inter);
    x_q.resize(t_h);
    x_sc.resize(static_cast<size_t>(cap_tokens) * static_cast<size_t>(cap_hidden / 32));
    x_sum64.resize(static_cast<size_t>(cap_tokens) * static_cast<size_t>(cap_hidden / 64));
    x_f32.resize(t_h);
    h_f32.resize(t_i);
    h_q.resize(t_i);
    h_sc.resize(static_cast<size_t>(cap_tokens) * static_cast<size_t>(cap_inter / 32));
    h_sum64.resize(static_cast<size_t>(cap_tokens) * static_cast<size_t>(cap_inter / 64));
    out_f32.resize(t_h);
}

namespace {

inline float bf16_to_f32_scalar(bf16 v) noexcept {
    return static_cast<float>(v);
}

inline float silu_mul(float g, float u) noexcept {
    return (g / (1.0f + std::exp(-g))) * u;
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline __m256 load_8_bf16_as_f32(const bf16* src) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

// LSB-first MLX4 unpack of 16 bytes (32 elements) into 32 unsigned bytes [0..15].
// Even element indices come from low nibble; odd indices from high nibble.
inline __m256i decode_mlx4_32_u8(const uint8_t* ptr, __m128i mask0f) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    const __m128i lo = _mm_and_si128(raw, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m128i e0_15 = _mm_unpacklo_epi8(lo, hi);
    const __m128i e16_31 = _mm_unpackhi_epi8(lo, hi);
    return _mm256_set_m128i(e16_31, e0_15);
}

inline void quantize_f32_row_q8_g32_sum64(const float* src,
                                          int len,
                                          int8_t* dst_q,
                                          float* dst_sc32,
                                          float* dst_sum64) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i min_v = _mm256_set1_epi32(-127);
    const __m256i max_v = _mm256_set1_epi32(127);
    const __m256i perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    const int n_g64 = len / 64;
    for (int g = 0; g < n_g64; ++g) {
        __m256 sum64 = _mm256_setzero_ps();
        for (int half = 0; half < 2; ++half) {
            const int base = g * 64 + half * 32;
            const __m256 v0 = _mm256_loadu_ps(src + base);
            const __m256 v1 = _mm256_loadu_ps(src + base + 8);
            const __m256 v2 = _mm256_loadu_ps(src + base + 16);
            const __m256 v3 = _mm256_loadu_ps(src + base + 24);
            sum64 = _mm256_add_ps(sum64, _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));

            __m256 vmax = _mm256_max_ps(
                _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)),
                _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask)));
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            const float amax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
            const int sg_idx = g * 2 + half;
            if (amax == 0.0f) {
                dst_sc32[sg_idx] = 0.0f;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + base), _mm256_setzero_si256());
            } else {
                dst_sc32[sg_idx] = amax / 127.0f;
                const __m256 inv = _mm256_set1_ps(127.0f / amax);
                const __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(
                    _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
                    min_v), max_v);
                const __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(
                    _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
                    min_v), max_v);
                const __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(
                    _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
                    min_v), max_v);
                const __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(
                    _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
                    min_v), max_v);
                const __m256i p01 = _mm256_packs_epi32(q0, q1);
                const __m256i p23 = _mm256_packs_epi32(q2, q3);
                const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm_idx);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + base), packed);
            }
        }
        dst_sum64[g] = hsum256_ps(sum64);
    }
}

inline void quantize_bf16_row_q8_g32_sum64(const bf16* src,
                                           int len,
                                           int8_t* dst_q,
                                           float* dst_sc32,
                                           float* dst_sum64) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i min_v = _mm256_set1_epi32(-127);
    const __m256i max_v = _mm256_set1_epi32(127);
    const __m256i perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    const int n_g64 = len / 64;
    for (int g = 0; g < n_g64; ++g) {
        __m256 sum64 = _mm256_setzero_ps();
        for (int half = 0; half < 2; ++half) {
            const int base = g * 64 + half * 32;
            const __m256 v0 = load_8_bf16_as_f32(src + base);
            const __m256 v1 = load_8_bf16_as_f32(src + base + 8);
            const __m256 v2 = load_8_bf16_as_f32(src + base + 16);
            const __m256 v3 = load_8_bf16_as_f32(src + base + 24);
            sum64 = _mm256_add_ps(sum64, _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));

            __m256 vmax = _mm256_max_ps(
                _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)),
                _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask)));
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            const float amax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
            const int sg_idx = g * 2 + half;
            if (amax == 0.0f) {
                dst_sc32[sg_idx] = 0.0f;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + base), _mm256_setzero_si256());
            } else {
                dst_sc32[sg_idx] = amax / 127.0f;
                const __m256 inv = _mm256_set1_ps(127.0f / amax);
                const __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(
                    _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
                    min_v), max_v);
                const __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(
                    _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
                    min_v), max_v);
                const __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(
                    _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
                    min_v), max_v);
                const __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(
                    _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
                    min_v), max_v);
                const __m256i p01 = _mm256_packs_epi32(q0, q1);
                const __m256i p23 = _mm256_packs_epi32(q2, q3);
                const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm_idx);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + base), packed);
            }
        }
        dst_sum64[g] = hsum256_ps(sum64);
    }
}

// Single-token 4-row parallel Q8-g32 MLX4 dot product (group_size=64).
// Reuses 1 activation vector across 4 weight rows with L1 prefetching.
inline void mlx4_q8_dot_rows4(const uint8_t* w_base,
                              const bf16* s_base,
                              const bf16* b_base,
                              size_t row_w_bytes,
                              size_t row_g_count,
                              const int8_t* x_q,
                              const float* x_sc32,
                              const float* x_sum64,
                              int n_g64,
                              float out4[4]) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    const uint8_t* w0 = w_base;
    const uint8_t* w1 = w_base + row_w_bytes;
    const uint8_t* w2 = w_base + row_w_bytes * 2;
    const uint8_t* w3 = w_base + row_w_bytes * 3;
    const bf16* s0 = s_base;
    const bf16* s1 = s_base + row_g_count;
    const bf16* s2 = s_base + row_g_count * 2;
    const bf16* s3 = s_base + row_g_count * 3;
    const bf16* b0 = b_base;
    const bf16* b1 = b_base + row_g_count;
    const bf16* b2 = b_base + row_g_count * 2;
    const bf16* b3 = b_base + row_g_count * 3;

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    float bias0 = 0.0f, bias1 = 0.0f, bias2 = 0.0f, bias3 = 0.0f;

    for (int g = 0; g < n_g64; ++g) {
        const int off = g * 32;
        if (g + 2 < n_g64) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + off + 64), _MM_HINT_T0);
        }
        const __m256i xq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * 64));
        const __m256i xq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * 64 + 32));
        const float sx0 = x_sc32[g * 2];
        const float sx1 = x_sc32[g * 2 + 1];
        const float xs = x_sum64[g];

        auto step = [&](const uint8_t* wp, bf16 sb, bf16 bb, __m256& acc, float& b_acc) {
            const float sc = bf16_to_f32_scalar(sb);
            const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
            const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
            const __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, xq0), ones16);
            const __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, xq1), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(sc * sx0), _mm256_cvtepi32_ps(d0), acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(sc * sx1), _mm256_cvtepi32_ps(d1), acc);
            b_acc += bf16_to_f32_scalar(bb) * xs;
        };
        step(w0, s0[g], b0[g], acc0, bias0);
        step(w1, s1[g], b1[g], acc1, bias1);
        step(w2, s2[g], b2[g], acc2, bias2);
        step(w3, s3[g], b3[g], acc3, bias3);
    }

    out4[0] = hsum256_ps(acc0) + bias0;
    out4[1] = hsum256_ps(acc1) + bias1;
    out4[2] = hsum256_ps(acc2) + bias2;
    out4[3] = hsum256_ps(acc3) + bias3;
}

inline float mlx4_q8_dot_row1(const uint8_t* wp,
                              const bf16* sp,
                              const bf16* bp,
                              const int8_t* x_q,
                              const float* x_sc32,
                              const float* x_sum64,
                              int n_g64) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    float b_acc = 0.0f;
    for (int g = 0; g < n_g64; ++g) {
        const int off = g * 32;
        const float sc = bf16_to_f32_scalar(sp[g]);
        const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
        const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
        const __m256i xq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * 64));
        const __m256i xq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * 64 + 32));
        const __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, xq0), ones16);
        const __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, xq1), ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(sc * x_sc32[g * 2]), _mm256_cvtepi32_ps(d0), acc);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(sc * x_sc32[g * 2 + 1]), _mm256_cvtepi32_ps(d1), acc);
        b_acc += bf16_to_f32_scalar(bp[g]) * x_sum64[g];
    }
    return hsum256_ps(acc) + b_acc;
}

// Multi-token weight-reuse Q8-g32 MLX4 microkernel for 1 weight row x TB tokens (1 <= TB <= 8).
// Decodes each 64-weight group exactly once and reuses it across TB activation tokens.
template <int TB>
inline void mlx4_q8_dot_row1_tokens(const uint8_t* wp,
                                    const bf16* sp,
                                    const bf16* bp,
                                    const int8_t* x_q_base,
                                    const float* x_sc32_base,
                                    const float* x_sum64_base,
                                    int K,
                                    int n_g64,
                                    float out_t[TB]) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int n_g32 = n_g64 * 2;
    __m256 acc[TB];
    float b_acc[TB];
    #pragma unroll
    for (int t = 0; t < TB; ++t) {
        acc[t] = _mm256_setzero_ps();
        b_acc[t] = 0.0f;
    }

    for (int g = 0; g < n_g64; ++g) {
        const int off = g * 32;
        if (g + 4 < n_g64) {
            _mm_prefetch(reinterpret_cast<const char*>(wp + off + 128), _MM_HINT_T0);
        }
        const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
        const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
        const float sc = bf16_to_f32_scalar(sp[g]);
        const float bi = bf16_to_f32_scalar(bp[g]);
        const int k0 = g * 64;
        const int sg0 = g * 2;

        #pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int8_t* xq = x_q_base + static_cast<size_t>(t) * K + k0;
            const float* xsc = x_sc32_base + static_cast<size_t>(t) * n_g32 + sg0;
            const __m256i d0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq))), ones16);
            const __m256i d1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32))), ones16);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(sc * xsc[0]), _mm256_cvtepi32_ps(d0), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(sc * xsc[1]), _mm256_cvtepi32_ps(d1), acc[t]);
            b_acc[t] += bi * x_sum64_base[static_cast<size_t>(t) * n_g64 + g];
        }
    }

    #pragma unroll
    for (int t = 0; t < TB; ++t) {
        out_t[t] = hsum256_ps(acc[t]) + b_acc[t];
    }
}

// Dispatches multi-token dot for arbitrary tokens in [2..16] by processing TB=8/4/tail slices
// while keeping each weight row streamed from L1/DRAM in a single pass per slice.
inline void mlx4_q8_dot_row1_multi(const uint8_t* wp,
                                   const bf16* sp,
                                   const bf16* bp,
                                   const int8_t* x_q_base,
                                   const float* x_sc32_base,
                                   const float* x_sum64_base,
                                   int tokens,
                                   int K,
                                   int n_g64,
                                   float* out_tokens) noexcept {
    const int n_g32 = n_g64 * 2;
    int t = 0;
    for (; t + 8 <= tokens; t += 8) {
        float tmp[8];
        mlx4_q8_dot_row1_tokens<8>(
            wp, sp, bp,
            x_q_base + static_cast<size_t>(t) * K,
            x_sc32_base + static_cast<size_t>(t) * n_g32,
            x_sum64_base + static_cast<size_t>(t) * n_g64,
            K, n_g64, tmp);
        for (int k = 0; k < 8; ++k) out_tokens[t + k] = tmp[k];
    }
    if (t + 4 <= tokens) {
        float tmp[4];
        mlx4_q8_dot_row1_tokens<4>(
            wp, sp, bp,
            x_q_base + static_cast<size_t>(t) * K,
            x_sc32_base + static_cast<size_t>(t) * n_g32,
            x_sum64_base + static_cast<size_t>(t) * n_g64,
            K, n_g64, tmp);
        for (int k = 0; k < 4; ++k) out_tokens[t + k] = tmp[k];
        t += 4;
    }
    if (t + 2 <= tokens) {
        float tmp[2];
        mlx4_q8_dot_row1_tokens<2>(
            wp, sp, bp,
            x_q_base + static_cast<size_t>(t) * K,
            x_sc32_base + static_cast<size_t>(t) * n_g32,
            x_sum64_base + static_cast<size_t>(t) * n_g64,
            K, n_g64, tmp);
        out_tokens[t] = tmp[0];
        out_tokens[t + 1] = tmp[1];
        t += 2;
    }
    if (t < tokens) {
        out_tokens[t] = mlx4_q8_dot_row1(
            wp, sp, bp,
            x_q_base + static_cast<size_t>(t) * K,
            x_sc32_base + static_cast<size_t>(t) * n_g32,
            x_sum64_base + static_cast<size_t>(t) * n_g64,
            n_g64);
    }
}

// Fast exact FP32-AVX2 dot product for MLX4 group_size=64.
// Uses exact integer nibble -> float conversion + FMA with bf16 scale/bias.
inline float mlx4_f32_dot_row(const uint8_t* wp,
                              const bf16* sp,
                              const bf16* bp,
                              const float* x_f32,
                              int n_g64) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < n_g64; ++g) {
        const __m256 sc = _mm256_set1_ps(bf16_to_f32_scalar(sp[g]));
        const __m256 bi = _mm256_set1_ps(bf16_to_f32_scalar(bp[g]));
        const uint8_t* gp = wp + g * 32;
        const float* xp = x_f32 + g * 64;
        for (int half = 0; half < 2; ++half) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + half * 16));
            const __m128i lo = _mm_and_si128(raw, mask0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            const __m128i e0_15 = _mm_unpacklo_epi8(lo, hi);
            const __m128i e16_31 = _mm_unpackhi_epi8(lo, hi);
            const float* xh = xp + half * 32;

            auto step8 = [&](__m128i bytes, const float* x8) {
                const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                const __m256 w = _mm256_fmadd_ps(qf, sc, bi);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x8), w, acc);
            };
            step8(e0_15, xh);
            step8(_mm_srli_si128(e0_15, 8), xh + 8);
            step8(e16_31, xh + 16);
            step8(_mm_srli_si128(e16_31, 8), xh + 24);
        }
    }
    return hsum256_ps(acc);
}

#else
inline float mlx4_scalar_dot_row(const uint8_t* wp,
                                 const bf16* sp,
                                 const bf16* bp,
                                 const float* x_f32,
                                 int n_g64) noexcept {
    float acc = 0.0f;
    for (int g = 0; g < n_g64; ++g) {
        const float sc = bf16_to_f32_scalar(sp[g]);
        const float bi = bf16_to_f32_scalar(bp[g]);
        const uint8_t* gp = wp + g * 32;
        const float* xp = x_f32 + g * 64;
        for (int b = 0; b < 32; ++b) {
            const uint8_t byte = gp[b];
            acc += xp[b * 2] * (static_cast<float>(byte & 0x0Fu) * sc + bi);
            acc += xp[b * 2 + 1] * (static_cast<float>(byte >> 4) * sc + bi);
        }
    }
    return acc;
}
#endif

} // namespace

void mlx4_cpu_mlp_chunks_forward(
    const Mlx4CpuChunkDesc* chunks,
    int num_chunks,
    const bf16* x_bf16,
    int tokens,
    bf16* out_bf16,
    Mlx4CpuMlpScratch& scratch,
    CpuTilePool* pool,
    bool exact_f32) {
    if (!chunks || num_chunks <= 0 || !x_bf16 || !out_bf16 || tokens <= 0) return;
    if (tokens > 16) {
        throw std::invalid_argument("mlx4_cpu_mlp_chunks_forward: tokens must be in [1, 16]");
    }
    const int H = chunks[0].hidden;
    if (H <= 0 || (H % 64) != 0) {
        throw std::invalid_argument("mlx4_cpu_mlp_chunks_forward: hidden must be positive multiple of 64");
    }
    int max_inter = 0;
    for (int c = 0; c < num_chunks; ++c) {
        if (chunks[c].hidden != H || chunks[c].chunk_inter <= 0 || (chunks[c].chunk_inter % 64) != 0) {
            throw std::invalid_argument("mlx4_cpu_mlp_chunks_forward: invalid chunk geometry");
        }
        max_inter = std::max(max_inter, chunks[c].chunk_inter);
    }

    Mlx4CpuMlpScratch* const sp = &scratch;
    sp->Ensure(tokens, H, max_inter);

#if !defined(__AVX2__)
    const bool use_f32 = true;
#else
    const bool use_f32 = exact_f32;
#endif

    const int gH64 = H / 64;
    const int gH32 = H / 32;
    for (int t = 0; t < tokens; ++t) {
        const bf16* x_row = x_bf16 + static_cast<size_t>(t) * H;
        if (use_f32) {
            float* dst = sp->x_f32.data() + static_cast<size_t>(t) * H;
            for (int d = 0; d < H; ++d) dst[d] = bf16_to_f32_scalar(x_row[d]);
        }
#if defined(__AVX2__)
        else {
            quantize_bf16_row_q8_g32_sum64(
                x_row, H,
                sp->x_q.data() + static_cast<size_t>(t) * H,
                sp->x_sc.data() + static_cast<size_t>(t) * gH32,
                sp->x_sum64.data() + static_cast<size_t>(t) * gH64);
        }
#endif
    }

    constexpr int kGuTile = 64;
    constexpr int kDownTile = 64;
    const size_t gu_row_w_bytes = static_cast<size_t>(H) / 2;
    const size_t gu_row_g_count = static_cast<size_t>(gH64);

    for (int c = 0; c < num_chunks; ++c) {
        const auto& ch = chunks[c];
        const int I = ch.chunk_inter;
        const int gI64 = I / 64;
        const int gI32 = I / 32;
        const size_t d_row_w_bytes = static_cast<size_t>(I) / 2;
        const size_t d_row_g_count = static_cast<size_t>(gI64);
        const auto* gu_w = reinterpret_cast<const uint8_t*>(ch.gu_weight);
        const bf16* gu_s = ch.gu_scales;
        const bf16* gu_b = ch.gu_biases;
        const auto* d_w = reinterpret_cast<const uint8_t*>(ch.down_weight);
        const bf16* d_s = ch.down_scales;
        const bf16* d_b = ch.down_biases;

        const int gu_tiles = (I + kGuTile - 1) / kGuTile;
        auto run_gu_tile = [&, sp](int tile_idx) {
            const int r_begin = tile_idx * kGuTile;
            const int r_end = std::min(I, r_begin + kGuTile);
            if (use_f32) {
                for (int r = r_begin; r < r_end; ++r) {
                    const uint8_t* gw_r = gu_w + static_cast<size_t>(r) * gu_row_w_bytes;
                    const bf16* gs_r = gu_s + static_cast<size_t>(r) * gu_row_g_count;
                    const bf16* gb_r = gu_b + static_cast<size_t>(r) * gu_row_g_count;
                    const uint8_t* uw_r = gu_w + static_cast<size_t>(I + r) * gu_row_w_bytes;
                    const bf16* us_r = gu_s + static_cast<size_t>(I + r) * gu_row_g_count;
                    const bf16* ub_r = gu_b + static_cast<size_t>(I + r) * gu_row_g_count;
                    for (int t = 0; t < tokens; ++t) {
                        const float* xf = sp->x_f32.data() + static_cast<size_t>(t) * H;
#if defined(__AVX2__)
                        const float gv = mlx4_f32_dot_row(gw_r, gs_r, gb_r, xf, gH64);
                        const float uv = mlx4_f32_dot_row(uw_r, us_r, ub_r, xf, gH64);
#else
                        const float gv = mlx4_scalar_dot_row(gw_r, gs_r, gb_r, xf, gH64);
                        const float uv = mlx4_scalar_dot_row(uw_r, us_r, ub_r, xf, gH64);
#endif
                        sp->h_f32[static_cast<size_t>(t) * I + r] = silu_mul(gv, uv);
                    }
                }
            }
#if defined(__AVX2__)
            else if (tokens == 1) {
                const int8_t* xq = sp->x_q.data();
                const float* xsc = sp->x_sc.data();
                const float* xsum = sp->x_sum64.data();
                int r = r_begin;
                for (; r + 4 <= r_end; r += 4) {
                    float g4[4], u4[4];
                    mlx4_q8_dot_rows4(
                        gu_w + static_cast<size_t>(r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(r) * gu_row_g_count,
                        gu_row_w_bytes, gu_row_g_count, xq, xsc, xsum, gH64, g4);
                    mlx4_q8_dot_rows4(
                        gu_w + static_cast<size_t>(I + r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(I + r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(I + r) * gu_row_g_count,
                        gu_row_w_bytes, gu_row_g_count, xq, xsc, xsum, gH64, u4);
                    sp->h_f32[r + 0] = silu_mul(g4[0], u4[0]);
                    sp->h_f32[r + 1] = silu_mul(g4[1], u4[1]);
                    sp->h_f32[r + 2] = silu_mul(g4[2], u4[2]);
                    sp->h_f32[r + 3] = silu_mul(g4[3], u4[3]);
                }
                for (; r < r_end; ++r) {
                    const float gv = mlx4_q8_dot_row1(
                        gu_w + static_cast<size_t>(r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(r) * gu_row_g_count,
                        xq, xsc, xsum, gH64);
                    const float uv = mlx4_q8_dot_row1(
                        gu_w + static_cast<size_t>(I + r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(I + r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(I + r) * gu_row_g_count,
                        xq, xsc, xsum, gH64);
                    sp->h_f32[r] = silu_mul(gv, uv);
                }
            } else {
                float gv[16], uv[16];
                for (int r = r_begin; r < r_end; ++r) {
                    mlx4_q8_dot_row1_multi(
                        gu_w + static_cast<size_t>(r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(r) * gu_row_g_count,
                        sp->x_q.data(), sp->x_sc.data(), sp->x_sum64.data(),
                        tokens, H, gH64, gv);
                    mlx4_q8_dot_row1_multi(
                        gu_w + static_cast<size_t>(I + r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(I + r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(I + r) * gu_row_g_count,
                        sp->x_q.data(), sp->x_sc.data(), sp->x_sum64.data(),
                        tokens, H, gH64, uv);
                    for (int t = 0; t < tokens; ++t) {
                        sp->h_f32[static_cast<size_t>(t) * I + r] = silu_mul(gv[t], uv[t]);
                    }
                }
            }
#endif
        };

        if (pool && gu_tiles > 1) {
            pool->ParallelFor(gu_tiles, [&, sp](int first, int last) {
                for (int ti = first; ti < last; ++ti) run_gu_tile(ti);
            });
        } else {
            for (int ti = 0; ti < gu_tiles; ++ti) run_gu_tile(ti);
        }

#if defined(__AVX2__)
        if (!use_f32) {
            for (int t = 0; t < tokens; ++t) {
                quantize_f32_row_q8_g32_sum64(
                    sp->h_f32.data() + static_cast<size_t>(t) * I, I,
                    sp->h_q.data() + static_cast<size_t>(t) * I,
                    sp->h_sc.data() + static_cast<size_t>(t) * gI32,
                    sp->h_sum64.data() + static_cast<size_t>(t) * gI64);
            }
        }
#endif

        const bool first_chunk = (c == 0);
        const int down_tiles = (H + kDownTile - 1) / kDownTile;
        auto run_down_tile = [&, sp](int tile_idx) {
            const int r_begin = tile_idx * kDownTile;
            const int r_end = std::min(H, r_begin + kDownTile);
            if (use_f32) {
                for (int r = r_begin; r < r_end; ++r) {
                    const uint8_t* w_r = d_w + static_cast<size_t>(r) * d_row_w_bytes;
                    const bf16* s_r = d_s + static_cast<size_t>(r) * d_row_g_count;
                    const bf16* b_r = d_b + static_cast<size_t>(r) * d_row_g_count;
                    for (int t = 0; t < tokens; ++t) {
                        const float* hf = sp->h_f32.data() + static_cast<size_t>(t) * I;
#if defined(__AVX2__)
                        const float v = mlx4_f32_dot_row(w_r, s_r, b_r, hf, gI64);
#else
                        const float v = mlx4_scalar_dot_row(w_r, s_r, b_r, hf, gI64);
#endif
                        float& dst = sp->out_f32[static_cast<size_t>(t) * H + r];
                        dst = first_chunk ? v : (dst + v);
                    }
                }
            }
#if defined(__AVX2__)
            else if (tokens == 1) {
                const int8_t* hq = sp->h_q.data();
                const float* hsc = sp->h_sc.data();
                const float* hsum = sp->h_sum64.data();
                int r = r_begin;
                for (; r + 4 <= r_end; r += 4) {
                    float o4[4];
                    mlx4_q8_dot_rows4(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        d_row_w_bytes, d_row_g_count, hq, hsc, hsum, gI64, o4);
                    for (int k = 0; k < 4; ++k) {
                        float& dst = sp->out_f32[r + k];
                        dst = first_chunk ? o4[k] : (dst + o4[k]);
                    }
                }
                for (; r < r_end; ++r) {
                    const float v = mlx4_q8_dot_row1(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        hq, hsc, hsum, gI64);
                    float& dst = sp->out_f32[r];
                    dst = first_chunk ? v : (dst + v);
                }
            } else {
                float ov[16];
                for (int r = r_begin; r < r_end; ++r) {
                    mlx4_q8_dot_row1_multi(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        sp->h_q.data(), sp->h_sc.data(), sp->h_sum64.data(),
                        tokens, I, gI64, ov);
                    for (int t = 0; t < tokens; ++t) {
                        float& dst = sp->out_f32[static_cast<size_t>(t) * H + r];
                        dst = first_chunk ? ov[t] : (dst + ov[t]);
                    }
                }
            }
#endif
        };

        if (pool && down_tiles > 1) {
            pool->ParallelFor(down_tiles, [&, sp](int first, int last) {
                for (int ti = first; ti < last; ++ti) run_down_tile(ti);
            });
        } else {
            for (int ti = 0; ti < down_tiles; ++ti) run_down_tile(ti);
        }
    }

    const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(H);
    for (size_t i = 0; i < total; ++i) {
        out_bf16[i] = bf16(sp->out_f32[i]);
    }
}

} // namespace cpu
} // namespace ops
