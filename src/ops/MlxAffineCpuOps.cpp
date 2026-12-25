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
    const size_t gH = static_cast<size_t>(cap_hidden / 64);
    const size_t gI = static_cast<size_t>(cap_inter / 64);

    x_q.resize(t_h);
    x_sc.resize(static_cast<size_t>(cap_tokens) * gH);
    x_sum64.resize(static_cast<size_t>(cap_tokens) * gH);
    x_q_packed.resize(gH * 16u * 64u);
    x_sc_packed.resize(gH * 16u);
    x_sum_packed.resize(gH * 16u);
    x_f32.resize(t_h);

    h_f32.resize(t_i);
    h_q.resize(t_i);
    h_sc.resize(static_cast<size_t>(cap_tokens) * gI);
    h_sum64.resize(static_cast<size_t>(cap_tokens) * gI);
    h_q_packed.resize(gI * 16u * 64u);
    h_sc_packed.resize(gI * 16u);
    h_sum_packed.resize(gI * 16u);

    out_f32.resize(t_h);
}

namespace {

inline float bf16_to_f32_scalar(bf16 v) noexcept {
    return static_cast<float>(v);
}

inline float silu_val(float g) noexcept {
    return g / (1.0f + std::exp(-g));
}

inline float silu_mul(float g, float u) noexcept {
    return silu_val(g) * u;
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

inline void quantize_8x8_to_i8_pair(const __m256 v[8],
                                    float amax64,
                                    int8_t* dst64,
                                    float& out_sc) noexcept {
    if (amax64 == 0.0f) {
        out_sc = 0.0f;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64), _mm256_setzero_si256());
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64 + 32), _mm256_setzero_si256());
        return;
    }
    const __m256i min_v = _mm256_set1_epi32(-127);
    const __m256i max_v = _mm256_set1_epi32(127);
    const __m256i perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    out_sc = amax64 / 127.0f;
    const __m256 inv = _mm256_set1_ps(127.0f / amax64);

    __m256i q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __m256 r = _mm256_round_ps(_mm256_mul_ps(v[i], inv),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        q[i] = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(r), min_v), max_v);
    }
    const __m256i p0 = _mm256_permutevar8x32_epi32(
        _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3])), perm_idx);
    const __m256i p1 = _mm256_permutevar8x32_epi32(
        _mm256_packs_epi16(_mm256_packs_epi32(q[4], q[5]), _mm256_packs_epi32(q[6], q[7])), perm_idx);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64), p0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64 + 32), p1);
}

inline void quantize_bf16_row_q8_g64(const bf16* src,
                                     int len,
                                     int8_t* dst_q,
                                     float* dst_sc64,
                                     float* dst_sum64) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const int n_g64 = len / 64;
    for (int g = 0; g < n_g64; ++g) {
        const int base = g * 64;
        __m256 v[8];
        __m256 sum64 = _mm256_setzero_ps();
        __m256 vmax = _mm256_setzero_ps();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = load_8_bf16_as_f32(src + base + i * 8);
            sum64 = _mm256_add_ps(sum64, v[i]);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(v[i], abs_mask));
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
        quantize_8x8_to_i8_pair(v, amax, dst_q + base, dst_sc64[g]);
        dst_sum64[g] = hsum256_ps(sum64);
    }
}

inline void quantize_bf16_row_q8_g64_packed(const bf16* src,
                                            int tok,
                                            int tokens,
                                            int len,
                                            int8_t* dst_q_packed,
                                            float* dst_sc_packed,
                                            float* dst_sum_packed) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const int n_g64 = len / 64;
    for (int g = 0; g < n_g64; ++g) {
        const int base = g * 64;
        __m256 v[8];
        __m256 sum64 = _mm256_setzero_ps();
        __m256 vmax = _mm256_setzero_ps();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = load_8_bf16_as_f32(src + base + i * 8);
            sum64 = _mm256_add_ps(sum64, v[i]);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(v[i], abs_mask));
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
        const size_t slot = static_cast<size_t>(g) * static_cast<size_t>(tokens) + static_cast<size_t>(tok);
        quantize_8x8_to_i8_pair(v, amax, dst_q_packed + slot * 64u, dst_sc_packed[slot]);
        dst_sum_packed[slot] = hsum256_ps(sum64);
    }
}

inline void quantize_f32_row_q8_g64(const float* src,
                                    int len,
                                    int8_t* dst_q,
                                    float* dst_sc64,
                                    float* dst_sum64) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const int n_g64 = len / 64;
    for (int g = 0; g < n_g64; ++g) {
        const int base = g * 64;
        __m256 v[8];
        __m256 sum64 = _mm256_setzero_ps();
        __m256 vmax = _mm256_setzero_ps();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = _mm256_loadu_ps(src + base + i * 8);
            sum64 = _mm256_add_ps(sum64, v[i]);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(v[i], abs_mask));
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
        quantize_8x8_to_i8_pair(v, amax, dst_q + base, dst_sc64[g]);
        dst_sum64[g] = hsum256_ps(sum64);
    }
}

inline void quantize_f32_row_q8_g64_packed(const float* src,
                                           int tok,
                                           int tokens,
                                           int len,
                                           int8_t* dst_q_packed,
                                           float* dst_sc_packed,
                                           float* dst_sum_packed) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const int n_g64 = len / 64;
    for (int g = 0; g < n_g64; ++g) {
        const int base = g * 64;
        __m256 v[8];
        __m256 sum64 = _mm256_setzero_ps();
        __m256 vmax = _mm256_setzero_ps();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = _mm256_loadu_ps(src + base + i * 8);
            sum64 = _mm256_add_ps(sum64, v[i]);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(v[i], abs_mask));
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
        const size_t slot = static_cast<size_t>(g) * static_cast<size_t>(tokens) + static_cast<size_t>(tok);
        quantize_8x8_to_i8_pair(v, amax, dst_q_packed + slot * 64u, dst_sc_packed[slot]);
        dst_sum_packed[slot] = hsum256_ps(sum64);
    }
}

// Single-token 4-row parallel Q8-g64 MLX4 dot product (merged p0 + p1 halves madd_epi16 & FMA).
// Overflow check: max |p0| <= 2 * 15 * 127 = 3810; |p0 + p1| <= 7620 << 32767.
inline void mlx4_q8_dot_rows4(const uint8_t* w_base,
                              const bf16* s_base,
                              const bf16* b_base,
                              size_t row_w_bytes,
                              size_t row_g_count,
                              const int8_t* x_q,
                              const float* x_sc64,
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
        const float sx = x_sc64[g];
        const float xs = x_sum64[g];

        auto step = [&](const uint8_t* wp, bf16 sb, bf16 bb, __m256& acc, float& b_acc) {
            const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
            const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
            const __m256i p0 = _mm256_maddubs_epi16(q0, xq0);
            const __m256i p1 = _mm256_maddubs_epi16(q1, xq1);
            const __m256i d = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(bf16_to_f32_scalar(sb) * sx), _mm256_cvtepi32_ps(d), acc);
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
                              const float* x_sc64,
                              const float* x_sum64,
                              int n_g64) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    float b_acc = 0.0f;
    for (int g = 0; g < n_g64; ++g) {
        const int off = g * 32;
        const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
        const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
        const __m256i xq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * 64));
        const __m256i xq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * 64 + 32));
        const __m256i p0 = _mm256_maddubs_epi16(q0, xq0);
        const __m256i p1 = _mm256_maddubs_epi16(q1, xq1);
        const __m256i d = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(bf16_to_f32_scalar(sp[g]) * x_sc64[g]),
                              _mm256_cvtepi32_ps(d), acc);
        b_acc += bf16_to_f32_scalar(bp[g]) * x_sum64[g];
    }
    return hsum256_ps(acc) + b_acc;
}

// Group-major packed Q8-g64 microkernel for 1 weight row x all tokens in [2..16].
// Streams weight row in L1-resident kGBlk=32 group chunks (1 KB per row chunk),
// keeping TB<=8 accumulators in YMM registers with zero spills and vectorized bias FMA.
inline void mlx4_q8_dot_row1_packed_multi(const uint8_t* wp,
                                          const bf16* sp,
                                          const bf16* bp,
                                          const int8_t* x_q_packed,
                                          const float* x_sc_packed,
                                          const float* x_sum_packed,
                                          int tokens,
                                          int n_g64,
                                          float* out_tokens) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    constexpr int kGBlk = 32;

    if (tokens <= 8) {
        __m256 acc[8];
        float b_acc[8] = {};
        for (int t = 0; t < tokens; ++t) acc[t] = _mm256_setzero_ps();
        __m256 b_vec = _mm256_setzero_ps();

        for (int g = 0; g < n_g64; ++g) {
            const int off = g * 32;
            if (g + 4 < n_g64) {
                _mm_prefetch(reinterpret_cast<const char*>(wp + off + 128), _MM_HINT_T0);
            }
            const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
            const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
            const float sc = bf16_to_f32_scalar(sp[g]);
            const float bi = bf16_to_f32_scalar(bp[g]);
            const int8_t* xq_g = x_q_packed + static_cast<size_t>(g) * static_cast<size_t>(tokens) * 64u;
            const float* xsc_g = x_sc_packed + static_cast<size_t>(g) * static_cast<size_t>(tokens);
            const float* xsum_g = x_sum_packed + static_cast<size_t>(g) * static_cast<size_t>(tokens);

            if (tokens == 8) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const __m256i p0 = _mm256_maddubs_epi16(
                        q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + t * 64)));
                    const __m256i p1 = _mm256_maddubs_epi16(
                        q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + t * 64 + 32)));
                    const __m256i d = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(sc * xsc_g[t]), _mm256_cvtepi32_ps(d), acc[t]);
                }
                b_vec = _mm256_fmadd_ps(_mm256_set1_ps(bi), _mm256_loadu_ps(xsum_g), b_vec);
            } else {
                for (int t = 0; t < tokens; ++t) {
                    const __m256i p0 = _mm256_maddubs_epi16(
                        q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + t * 64)));
                    const __m256i p1 = _mm256_maddubs_epi16(
                        q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + t * 64 + 32)));
                    const __m256i d = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(sc * xsc_g[t]), _mm256_cvtepi32_ps(d), acc[t]);
                    b_acc[t] += bi * xsum_g[t];
                }
            }
        }
        if (tokens == 8) {
            alignas(32) float bv[8];
            _mm256_storeu_ps(bv, b_vec);
            #pragma unroll
            for (int t = 0; t < 8; ++t) out_tokens[t] = hsum256_ps(acc[t]) + bv[t];
        } else {
            for (int t = 0; t < tokens; ++t) out_tokens[t] = hsum256_ps(acc[t]) + b_acc[t];
        }
        return;
    }

    // tokens in [9..16]: L1-blocked kGBlk=32 single-pass weight stream.
    alignas(32) float tot[16] = {};
    for (int g0 = 0; g0 < n_g64; g0 += kGBlk) {
        const int g1 = std::min(n_g64, g0 + kGBlk);

        // First slice: tokens 0..7 (exact TB=8 vectorized bias FMA)
        __m256 acc0[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc0[t] = _mm256_setzero_ps();
        __m256 b_vec0 = _mm256_setzero_ps();
        for (int g = g0; g < g1; ++g) {
            const int off = g * 32;
            if (g + 4 < g1) _mm_prefetch(reinterpret_cast<const char*>(wp + off + 128), _MM_HINT_T0);
            const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
            const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
            const float sc = bf16_to_f32_scalar(sp[g]);
            const float bi = bf16_to_f32_scalar(bp[g]);
            const int8_t* xq_g = x_q_packed + static_cast<size_t>(g) * static_cast<size_t>(tokens) * 64u;
            const float* xsc_g = x_sc_packed + static_cast<size_t>(g) * static_cast<size_t>(tokens);
            const float* xsum_g = x_sum_packed + static_cast<size_t>(g) * static_cast<size_t>(tokens);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const __m256i p0 = _mm256_maddubs_epi16(
                    q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + t * 64)));
                const __m256i p1 = _mm256_maddubs_epi16(
                    q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + t * 64 + 32)));
                const __m256i d = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
                acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(sc * xsc_g[t]), _mm256_cvtepi32_ps(d), acc0[t]);
            }
            b_vec0 = _mm256_fmadd_ps(_mm256_set1_ps(bi), _mm256_loadu_ps(xsum_g), b_vec0);
        }
        {
            alignas(32) float bv[8];
            _mm256_storeu_ps(bv, b_vec0);
            #pragma unroll
            for (int t = 0; t < 8; ++t) tot[t] += hsum256_ps(acc0[t]) + bv[t];
        }

        // Second slice: tokens 8..tokens-1 (reuses the L1-warm 1 KB weight chunk!)
        const int rem = tokens - 8;
        __m256 acc1[8];
        float b_acc1[8] = {};
        for (int t = 0; t < rem; ++t) acc1[t] = _mm256_setzero_ps();
        __m256 b_vec1 = _mm256_setzero_ps();
        for (int g = g0; g < g1; ++g) {
            const int off = g * 32;
            const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
            const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
            const float sc = bf16_to_f32_scalar(sp[g]);
            const float bi = bf16_to_f32_scalar(bp[g]);
            const int8_t* xq_g = x_q_packed + (static_cast<size_t>(g) * static_cast<size_t>(tokens) + 8u) * 64u;
            const float* xsc_g = x_sc_packed + static_cast<size_t>(g) * static_cast<size_t>(tokens) + 8u;
            const float* xsum_g = x_sum_packed + static_cast<size_t>(g) * static_cast<size_t>(tokens) + 8u;
            if (rem == 8) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const __m256i p0 = _mm256_maddubs_epi16(
                        q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + t * 64)));
                    const __m256i p1 = _mm256_maddubs_epi16(
                        q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + t * 64 + 32)));
                    const __m256i d = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
                    acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(sc * xsc_g[t]), _mm256_cvtepi32_ps(d), acc1[t]);
                }
                b_vec1 = _mm256_fmadd_ps(_mm256_set1_ps(bi), _mm256_loadu_ps(xsum_g), b_vec1);
            } else {
                for (int t = 0; t < rem; ++t) {
                    const __m256i p0 = _mm256_maddubs_epi16(
                        q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + t * 64)));
                    const __m256i p1 = _mm256_maddubs_epi16(
                        q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + t * 64 + 32)));
                    const __m256i d = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
                    acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(sc * xsc_g[t]), _mm256_cvtepi32_ps(d), acc1[t]);
                    b_acc1[t] += bi * xsum_g[t];
                }
            }
        }
        if (rem == 8) {
            alignas(32) float bv[8];
            _mm256_storeu_ps(bv, b_vec1);
            #pragma unroll
            for (int t = 0; t < 8; ++t) tot[8 + t] += hsum256_ps(acc1[t]) + bv[t];
        } else {
            for (int t = 0; t < rem; ++t) tot[8 + t] += hsum256_ps(acc1[t]) + b_acc1[t];
        }
    }
    for (int t = 0; t < tokens; ++t) out_tokens[t] = tot[t];
}

// Fast exact FP32-AVX2 dot product for MLX4 group_size=64.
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
    for (int t = 0; t < tokens; ++t) {
        const bf16* x_row = x_bf16 + static_cast<size_t>(t) * H;
        if (use_f32) {
            float* dst = sp->x_f32.data() + static_cast<size_t>(t) * H;
            for (int d = 0; d < H; ++d) dst[d] = bf16_to_f32_scalar(x_row[d]);
        }
#if defined(__AVX2__)
        else if (tokens == 1) {
            quantize_bf16_row_q8_g64(
                x_row, H,
                sp->x_q.data(), sp->x_sc.data(), sp->x_sum64.data());
        } else {
            quantize_bf16_row_q8_g64_packed(
                x_row, t, tokens, H,
                sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data());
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
                    mlx4_q8_dot_row1_packed_multi(
                        gu_w + static_cast<size_t>(r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(r) * gu_row_g_count,
                        sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data(),
                        tokens, gH64, gv);
                    mlx4_q8_dot_row1_packed_multi(
                        gu_w + static_cast<size_t>(I + r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(I + r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(I + r) * gu_row_g_count,
                        sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data(),
                        tokens, gH64, uv);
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

        const bool first_chunk = (c == 0);

#if defined(__AVX2__)
        if (!use_f32) {
            if (tokens == 1) {
                quantize_f32_row_q8_g64(
                    sp->h_f32.data(), I,
                    sp->h_q.data(), sp->h_sc.data(), sp->h_sum64.data());
            } else if (pool && tokens > 1) {
                pool->ParallelFor(tokens, [&, sp](int first, int last) {
                    for (int t = first; t < last; ++t) {
                        quantize_f32_row_q8_g64_packed(
                            sp->h_f32.data() + static_cast<size_t>(t) * I, t, tokens, I,
                            sp->h_q_packed.data(), sp->h_sc_packed.data(), sp->h_sum_packed.data());
                    }
                });
            } else {
                for (int t = 0; t < tokens; ++t) {
                    quantize_f32_row_q8_g64_packed(
                        sp->h_f32.data() + static_cast<size_t>(t) * I, t, tokens, I,
                        sp->h_q_packed.data(), sp->h_sc_packed.data(), sp->h_sum_packed.data());
                }
            }
        }
#endif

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
                    mlx4_q8_dot_row1_packed_multi(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        sp->h_q_packed.data(), sp->h_sc_packed.data(), sp->h_sum_packed.data(),
                        tokens, gI64, ov);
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
