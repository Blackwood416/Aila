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

// Horizontal-pack 4 int32 partial dot vectors (each holding 8 lanes of one token)
// into a single 8-lane int32 vector:
//   lo 128-bit = [sum(d0[0..3]), sum(d1[0..3]), sum(d2[0..3]), sum(d3[0..3])]
//   hi 128-bit = [sum(d0[4..7]), sum(d1[4..7]), sum(d2[4..7]), sum(d3[4..7])]
// Max |sum(d[0..3])| <= 32 * 15 * 127 = 60960 << 2^31-1 (zero overflow).
inline __m256i hpack4_epi32(__m256i d0, __m256i d1, __m256i d2, __m256i d3) noexcept {
    const __m256i h01 = _mm256_hadd_epi32(d0, d1);
    const __m256i h23 = _mm256_hadd_epi32(d2, d3);
    return _mm256_hadd_epi32(h01, h23);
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

// Quantizes BF16 activation row into group-major packed layout with stride tok_stride = (tokens+3)&~3.
inline void quantize_bf16_row_q8_g64_packed(const bf16* src,
                                            int tok,
                                            int tok_stride,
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
        const size_t slot = static_cast<size_t>(g) * static_cast<size_t>(tok_stride) + static_cast<size_t>(tok);
        quantize_8x8_to_i8_pair(v, amax, dst_q_packed + slot * 64u, dst_sc_packed[slot]);
        dst_sum_packed[slot] = hsum256_ps(sum64);
    }
}

inline void quantize_f32_64_to_slot(const float* src64,
                                    int8_t* dst_q64,
                                    float& dst_sc,
                                    float& dst_sum) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 v[8];
    __m256 sum64 = _mm256_setzero_ps();
    __m256 vmax = _mm256_setzero_ps();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = _mm256_loadu_ps(src64 + i * 8);
        sum64 = _mm256_add_ps(sum64, v[i]);
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(v[i], abs_mask));
    }
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    const float amax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
    quantize_8x8_to_i8_pair(v, amax, dst_q64, dst_sc);
    dst_sum = hsum256_ps(sum64);
}

inline void zero_packed_tail_slot(int g, int tok, int tok_stride,
                                  int8_t* dst_q_packed,
                                  float* dst_sc_packed,
                                  float* dst_sum_packed) noexcept {
    const size_t slot = static_cast<size_t>(g) * static_cast<size_t>(tok_stride) + static_cast<size_t>(tok);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q_packed + slot * 64u), _mm256_setzero_si256());
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q_packed + slot * 64u + 32u), _mm256_setzero_si256());
    dst_sc_packed[slot] = 0.0f;
    dst_sum_packed[slot] = 0.0f;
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

// 4-row x up-to-4-token horizontal-pack single-pass Q8-g64 microkernel.
// Reuses loaded xq0/xq1 across 4 weight rows, using only 4 YMM acc + 4 XMM bias.
inline void mlx4_q8_dot_rows4_hpack4(const uint8_t* w_base,
                                     const bf16* s_base,
                                     const bf16* b_base,
                                     size_t row_w_bytes,
                                     size_t row_g_count,
                                     const int8_t* x_q_packed,
                                     const float* x_sc_packed,
                                     const float* x_sum_packed,
                                     int n_g64,
                                     float out4x4[4][4]) noexcept {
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
    __m128 bias0 = _mm_setzero_ps();
    __m128 bias1 = _mm_setzero_ps();
    __m128 bias2 = _mm_setzero_ps();
    __m128 bias3 = _mm_setzero_ps();

    for (int g = 0; g < n_g64; ++g) {
        const int off = g * 32;
        if (g + 2 < n_g64) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + off + 64), _MM_HINT_T0);
        }
        const int8_t* xq_g = x_q_packed + static_cast<size_t>(g) * 256u;
        const __m256i x0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + 0 * 64));
        const __m256i x0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + 0 * 64 + 32));
        const __m256i x1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + 1 * 64));
        const __m256i x1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + 1 * 64 + 32));
        const __m256i x2a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + 2 * 64));
        const __m256i x2b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + 2 * 64 + 32));
        const __m256i x3a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + 3 * 64));
        const __m256i x3b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_g + 3 * 64 + 32));
        const __m256 xsc4 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(x_sc_packed + static_cast<size_t>(g) * 4u));
        const __m128 xsum4 = _mm_loadu_ps(x_sum_packed + static_cast<size_t>(g) * 4u);

        auto step_row = [&](const uint8_t* wp, bf16 sb, bf16 bb, __m256& acc, __m128& bvec) {
            const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
            const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
            const __m256i d0 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q0, x0a), _mm256_maddubs_epi16(q1, x0b)), ones16);
            const __m256i d1 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q0, x1a), _mm256_maddubs_epi16(q1, x1b)), ones16);
            const __m256i d2 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q0, x2a), _mm256_maddubs_epi16(q1, x2b)), ones16);
            const __m256i d3 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q0, x3a), _mm256_maddubs_epi16(q1, x3b)), ones16);
            const __m256 f4 = _mm256_cvtepi32_ps(hpack4_epi32(d0, d1, d2, d3));
            const __m256 sc_v = _mm256_mul_ps(_mm256_set1_ps(bf16_to_f32_scalar(sb)), xsc4);
            acc = _mm256_fmadd_ps(sc_v, f4, acc);
            bvec = _mm_fmadd_ps(_mm_set1_ps(bf16_to_f32_scalar(bb)), xsum4, bvec);
        };
        step_row(w0, s0[g], b0[g], acc0, bias0);
        step_row(w1, s1[g], b1[g], acc1, bias1);
        step_row(w2, s2[g], b2[g], acc2, bias2);
        step_row(w3, s3[g], b3[g], acc3, bias3);
    }

    auto finish = [](__m256 acc, __m128 bvec, float dst[4]) {
        const __m128 s = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)), bvec);
        _mm_storeu_ps(dst, s);
    };
    finish(acc0, bias0, out4x4[0]);
    finish(acc1, bias1, out4x4[1]);
    finish(acc2, bias2, out4x4[2]);
    finish(acc3, bias3, out4x4[3]);
}

// 2-row x up-to-8-token horizontal-pack single-pass Q8-g64 microkernel.
// Uses 4 YMM acc + 2 YMM bias (6 YMM live), keeping 10 YMM free for zero spills.
inline void mlx4_q8_dot_rows2_hpack8(const uint8_t* w_base,
                                     const bf16* s_base,
                                     const bf16* b_base,
                                     size_t row_w_bytes,
                                     size_t row_g_count,
                                     const int8_t* x_q_packed,
                                     const float* x_sc_packed,
                                     const float* x_sum_packed,
                                     int n_g64,
                                     float out2x8[2][8]) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    const uint8_t* w0 = w_base;
    const uint8_t* w1 = w_base + row_w_bytes;
    const bf16* s0 = s_base;
    const bf16* s1 = s_base + row_g_count;
    const bf16* b0 = b_base;
    const bf16* b1 = b_base + row_g_count;

    __m256 acc0a = _mm256_setzero_ps(), acc0b = _mm256_setzero_ps();
    __m256 acc1a = _mm256_setzero_ps(), acc1b = _mm256_setzero_ps();
    __m256 bv0 = _mm256_setzero_ps(), bv1 = _mm256_setzero_ps();

    for (int g = 0; g < n_g64; ++g) {
        const int off = g * 32;
        if (g + 3 < n_g64) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 96), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + off + 96), _MM_HINT_T0);
        }
        const __m256i q0a = decode_mlx4_32_u8(w0 + off, mask0f);
        const __m256i q0b = decode_mlx4_32_u8(w0 + off + 16, mask0f);
        const __m256i q1a = decode_mlx4_32_u8(w1 + off, mask0f);
        const __m256i q1b = decode_mlx4_32_u8(w1 + off + 16, mask0f);

        const float fs0 = bf16_to_f32_scalar(s0[g]);
        const float fs1 = bf16_to_f32_scalar(s1[g]);
        const float fb0 = bf16_to_f32_scalar(b0[g]);
        const float fb1 = bf16_to_f32_scalar(b1[g]);

        const int8_t* xq_g = x_q_packed + static_cast<size_t>(g) * 512u;
        const float* xsc_g = x_sc_packed + static_cast<size_t>(g) * 8u;
        const float* xsum_g = x_sum_packed + static_cast<size_t>(g) * 8u;

        auto half_step = [&](const int8_t* xqh, const float* xsch, __m256& a0, __m256& a1) {
            const __m256 xsc4 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xsch));
            const __m256i xa0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqh + 0 * 64));
            const __m256i xb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqh + 0 * 64 + 32));
            const __m256i xa1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqh + 1 * 64));
            const __m256i xb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqh + 1 * 64 + 32));
            const __m256i xa2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqh + 2 * 64));
            const __m256i xb2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqh + 2 * 64 + 32));
            const __m256i xa3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqh + 3 * 64));
            const __m256i xb3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqh + 3 * 64 + 32));

            const __m256i d00 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q0a, xa0), _mm256_maddubs_epi16(q0b, xb0)), ones16);
            const __m256i d01 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q0a, xa1), _mm256_maddubs_epi16(q0b, xb1)), ones16);
            const __m256i d02 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q0a, xa2), _mm256_maddubs_epi16(q0b, xb2)), ones16);
            const __m256i d03 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q0a, xa3), _mm256_maddubs_epi16(q0b, xb3)), ones16);
            a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(fs0), xsc4),
                                 _mm256_cvtepi32_ps(hpack4_epi32(d00, d01, d02, d03)), a0);

            const __m256i d10 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q1a, xa0), _mm256_maddubs_epi16(q1b, xb0)), ones16);
            const __m256i d11 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q1a, xa1), _mm256_maddubs_epi16(q1b, xb1)), ones16);
            const __m256i d12 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q1a, xa2), _mm256_maddubs_epi16(q1b, xb2)), ones16);
            const __m256i d13 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(q1a, xa3), _mm256_maddubs_epi16(q1b, xb3)), ones16);
            a1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(fs1), xsc4),
                                 _mm256_cvtepi32_ps(hpack4_epi32(d10, d11, d12, d13)), a1);
        };
        half_step(xq_g, xsc_g, acc0a, acc1a);
        half_step(xq_g + 4 * 64, xsc_g + 4, acc0b, acc1b);

        const __m256 xsum8 = _mm256_loadu_ps(xsum_g);
        bv0 = _mm256_fmadd_ps(_mm256_set1_ps(fb0), xsum8, bv0);
        bv1 = _mm256_fmadd_ps(_mm256_set1_ps(fb1), xsum8, bv1);
    }

    auto finish8 = [](__m256 aa, __m256 ab, __m256 bv, float dst[8]) {
        const __m128 lo4 = _mm_add_ps(_mm256_castps256_ps128(aa), _mm256_extractf128_ps(aa, 1));
        const __m128 hi4 = _mm_add_ps(_mm256_castps256_ps128(ab), _mm256_extractf128_ps(ab, 1));
        _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_set_m128(hi4, lo4), bv));
    };
    finish8(acc0a, acc0b, bv0, out2x8[0]);
    finish8(acc1a, acc1b, bv1, out2x8[1]);
}

// 1-row x up-to-16-token single-pass horizontal-pack Q8-g64 microkernel (zero weight reload!).
// Supports tok_stride in {4, 8, 12, 16}.
inline void mlx4_q8_dot_row1_hpack_multi(const uint8_t* wp,
                                         const bf16* sp,
                                         const bf16* bp,
                                         const int8_t* x_q_packed,
                                         const float* x_sc_packed,
                                         const float* x_sum_packed,
                                         int tok_stride,
                                         int n_g64,
                                         float* out_tokens) noexcept {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    auto run_4grp = [&](int num_grp) {
        __m256 acc[4];
        __m128 bvec[4];
        for (int b = 0; b < 4; ++b) {
            acc[b] = _mm256_setzero_ps();
            bvec[b] = _mm_setzero_ps();
        }
        for (int g = 0; g < n_g64; ++g) {
            const int off = g * 32;
            if (g + 4 < n_g64) {
                _mm_prefetch(reinterpret_cast<const char*>(wp + off + 128), _MM_HINT_T0);
            }
            const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
            const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
            const __m256 sc_v = _mm256_set1_ps(bf16_to_f32_scalar(sp[g]));
            const __m128 bi_v = _mm_set1_ps(bf16_to_f32_scalar(bp[g]));
            const int8_t* xq_g = x_q_packed + static_cast<size_t>(g) * static_cast<size_t>(tok_stride) * 64u;
            const float* xsc_g = x_sc_packed + static_cast<size_t>(g) * static_cast<size_t>(tok_stride);
            const float* xsum_g = x_sum_packed + static_cast<size_t>(g) * static_cast<size_t>(tok_stride);

            for (int b = 0; b < num_grp; ++b) {
                const int tb = b * 4;
                const int8_t* xqb = xq_g + tb * 64;
                const __m256i d0 = _mm256_madd_epi16(
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 0 * 64))),
                        _mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 0 * 64 + 32)))),
                    ones16);
                const __m256i d1 = _mm256_madd_epi16(
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 1 * 64))),
                        _mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 1 * 64 + 32)))),
                    ones16);
                const __m256i d2 = _mm256_madd_epi16(
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 2 * 64))),
                        _mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 2 * 64 + 32)))),
                    ones16);
                const __m256i d3 = _mm256_madd_epi16(
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 3 * 64))),
                        _mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 3 * 64 + 32)))),
                    ones16);
                const __m256 xsc4 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xsc_g + tb));
                acc[b] = _mm256_fmadd_ps(_mm256_mul_ps(sc_v, xsc4),
                                         _mm256_cvtepi32_ps(hpack4_epi32(d0, d1, d2, d3)), acc[b]);
                bvec[b] = _mm_fmadd_ps(bi_v, _mm_loadu_ps(xsum_g + tb), bvec[b]);
            }
        }
        for (int b = 0; b < num_grp; ++b) {
            const __m128 s = _mm_add_ps(
                _mm_add_ps(_mm256_castps256_ps128(acc[b]), _mm256_extractf128_ps(acc[b], 1)),
                bvec[b]);
            _mm_storeu_ps(out_tokens + b * 4, s);
        }
    };

    if (tok_stride == 16) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        __m256 bv0 = _mm256_setzero_ps(), bv1 = _mm256_setzero_ps();
        for (int g = 0; g < n_g64; ++g) {
            const int off = g * 32;
            if (g + 4 < n_g64) {
                _mm_prefetch(reinterpret_cast<const char*>(wp + off + 128), _MM_HINT_T0);
            }
            const __m256i q0 = decode_mlx4_32_u8(wp + off, mask0f);
            const __m256i q1 = decode_mlx4_32_u8(wp + off + 16, mask0f);
            const __m256 sc_v = _mm256_set1_ps(bf16_to_f32_scalar(sp[g]));
            const __m256 bi_v = _mm256_set1_ps(bf16_to_f32_scalar(bp[g]));
            const int8_t* xq_g = x_q_packed + static_cast<size_t>(g) * 1024u;
            const float* xsc_g = x_sc_packed + static_cast<size_t>(g) * 16u;
            const float* xsum_g = x_sum_packed + static_cast<size_t>(g) * 16u;

            auto step4 = [&](int tb, __m256& a) {
                const int8_t* xqb = xq_g + tb * 64;
                const __m256i d0 = _mm256_madd_epi16(
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 0 * 64))),
                        _mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 0 * 64 + 32)))),
                    ones16);
                const __m256i d1 = _mm256_madd_epi16(
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 1 * 64))),
                        _mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 1 * 64 + 32)))),
                    ones16);
                const __m256i d2 = _mm256_madd_epi16(
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 2 * 64))),
                        _mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 2 * 64 + 32)))),
                    ones16);
                const __m256i d3 = _mm256_madd_epi16(
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 3 * 64))),
                        _mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xqb + 3 * 64 + 32)))),
                    ones16);
                const __m256 xsc4 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xsc_g + tb));
                a = _mm256_fmadd_ps(_mm256_mul_ps(sc_v, xsc4),
                                    _mm256_cvtepi32_ps(hpack4_epi32(d0, d1, d2, d3)), a);
            };
            step4(0, acc0);
            step4(4, acc1);
            step4(8, acc2);
            step4(12, acc3);
            bv0 = _mm256_fmadd_ps(bi_v, _mm256_loadu_ps(xsum_g), bv0);
            bv1 = _mm256_fmadd_ps(bi_v, _mm256_loadu_ps(xsum_g + 8), bv1);
        }
        auto fin8 = [](__m256 aa, __m256 ab, __m256 bv, float* dst) {
            const __m128 lo4 = _mm_add_ps(_mm256_castps256_ps128(aa), _mm256_extractf128_ps(aa, 1));
            const __m128 hi4 = _mm_add_ps(_mm256_castps256_ps128(ab), _mm256_extractf128_ps(ab, 1));
            _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_set_m128(hi4, lo4), bv));
        };
        fin8(acc0, acc1, bv0, out_tokens);
        fin8(acc2, acc3, bv1, out_tokens + 8);
    } else if (tok_stride == 12) {
        run_4grp(3);
    } else if (tok_stride == 8) {
        run_4grp(2);
    } else {
        run_4grp(1);
    }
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
    int total_inter = 0;
    int tile_off_stack[32]{};
    std::vector<int> tile_off_heap;
    int* chunk_tile_off = tile_off_stack;
    if (num_chunks > 32) {
        tile_off_heap.resize(static_cast<size_t>(num_chunks));
        chunk_tile_off = tile_off_heap.data();
    }
    for (int c = 0; c < num_chunks; ++c) {
        if (chunks[c].hidden != H || chunks[c].chunk_inter <= 0 || (chunks[c].chunk_inter % 64) != 0) {
            throw std::invalid_argument("mlx4_cpu_mlp_chunks_forward: invalid chunk geometry");
        }
        chunk_tile_off[c] = total_inter / 64;
        total_inter += chunks[c].chunk_inter;
    }

    Mlx4CpuMlpScratch* const sp = &scratch;
    sp->Ensure(tokens, H, total_inter);

#if !defined(__AVX2__)
    const bool use_f32 = true;
#else
    const bool use_f32 = exact_f32;
#endif

    const int gH64 = H / 64;
    const int tok_stride = (tokens == 1) ? 1 : ((tokens + 3) & ~3);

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
                x_row, t, tok_stride, H,
                sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data());
        }
#endif
    }
#if defined(__AVX2__)
    if (!use_f32 && tokens > 1 && tokens < tok_stride) {
        for (int g = 0; g < gH64; ++g) {
            for (int t = tokens; t < tok_stride; ++t) {
                zero_packed_tail_slot(g, t, tok_stride,
                                      sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data());
            }
        }
    }
#endif

    constexpr int kGuTile = 64;
    constexpr int kDownTile = 64;
    const size_t gu_row_w_bytes = static_cast<size_t>(H) / 2;
    const size_t gu_row_g_count = static_cast<size_t>(gH64);
    const int total_gu_tiles = total_inter / kGuTile;

    // Merged cross-chunk Gate+Up+SwiGLU + L1 in-place Q8-g64 quantization in ONE ParallelFor.
    // Every kGuTile=64 aligns 1:1 with one down_proj group_size=64 slot (g_tile).
    auto run_gu_tile = [&, sp, chunk_tile_off](int g_tile) {
        int c = 0;
        while (c + 1 < num_chunks && g_tile >= chunk_tile_off[c + 1]) ++c;
        const auto& ch = chunks[c];
        const int I = ch.chunk_inter;
        const int local_tile = g_tile - chunk_tile_off[c];
        const int r_begin = local_tile * kGuTile;
        const int r_end = r_begin + kGuTile;
        const auto* gu_w = reinterpret_cast<const uint8_t*>(ch.gu_weight);
        const bf16* gu_s = ch.gu_scales;
        const bf16* gu_b = ch.gu_biases;

        if (use_f32) {
            const int global_r0 = g_tile * kGuTile;
            for (int r = r_begin; r < r_end; ++r) {
                const uint8_t* gw_r = gu_w + static_cast<size_t>(r) * gu_row_w_bytes;
                const bf16* gs_r = gu_s + static_cast<size_t>(r) * gu_row_g_count;
                const bf16* gb_r = gu_b + static_cast<size_t>(r) * gu_row_g_count;
                const uint8_t* uw_r = gu_w + static_cast<size_t>(I + r) * gu_row_w_bytes;
                const bf16* us_r = gu_s + static_cast<size_t>(I + r) * gu_row_g_count;
                const bf16* ub_r = gu_b + static_cast<size_t>(I + r) * gu_row_g_count;
                const int gr = global_r0 + (r - r_begin);
                for (int t = 0; t < tokens; ++t) {
                    const float* xf = sp->x_f32.data() + static_cast<size_t>(t) * H;
#if defined(__AVX2__)
                    const float gv = mlx4_f32_dot_row(gw_r, gs_r, gb_r, xf, gH64);
                    const float uv = mlx4_f32_dot_row(uw_r, us_r, ub_r, xf, gH64);
#else
                    const float gv = mlx4_scalar_dot_row(gw_r, gs_r, gb_r, xf, gH64);
                    const float uv = mlx4_scalar_dot_row(uw_r, us_r, ub_r, xf, gH64);
#endif
                    sp->h_f32[static_cast<size_t>(t) * total_inter + gr] = silu_mul(gv, uv);
                }
            }
        }
#if defined(__AVX2__)
        else if (tokens == 1) {
            alignas(32) float h_tile[64];
            const int8_t* xq = sp->x_q.data();
            const float* xsc = sp->x_sc.data();
            const float* xsum = sp->x_sum64.data();
            for (int r = r_begin; r < r_end; r += 4) {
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
                const int lr = r - r_begin;
                h_tile[lr + 0] = silu_mul(g4[0], u4[0]);
                h_tile[lr + 1] = silu_mul(g4[1], u4[1]);
                h_tile[lr + 2] = silu_mul(g4[2], u4[2]);
                h_tile[lr + 3] = silu_mul(g4[3], u4[3]);
            }
            quantize_f32_64_to_slot(
                h_tile,
                sp->h_q.data() + static_cast<size_t>(g_tile) * 64u,
                sp->h_sc[static_cast<size_t>(g_tile)],
                sp->h_sum64[static_cast<size_t>(g_tile)]);
        } else {
            alignas(32) float h_tile[16][64];
            if (tok_stride == 4) {
                for (int r = r_begin; r < r_end; r += 4) {
                    float g4x4[4][4], u4x4[4][4];
                    mlx4_q8_dot_rows4_hpack4(
                        gu_w + static_cast<size_t>(r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(r) * gu_row_g_count,
                        gu_row_w_bytes, gu_row_g_count,
                        sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data(),
                        gH64, g4x4);
                    mlx4_q8_dot_rows4_hpack4(
                        gu_w + static_cast<size_t>(I + r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(I + r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(I + r) * gu_row_g_count,
                        gu_row_w_bytes, gu_row_g_count,
                        sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data(),
                        gH64, u4x4);
                    const int lr = r - r_begin;
                    for (int k = 0; k < 4; ++k) {
                        for (int t = 0; t < tokens; ++t) {
                            h_tile[t][lr + k] = silu_mul(g4x4[k][t], u4x4[k][t]);
                        }
                    }
                }
            } else if (tok_stride == 8) {
                for (int r = r_begin; r < r_end; r += 2) {
                    float g2x8[2][8], u2x8[2][8];
                    mlx4_q8_dot_rows2_hpack8(
                        gu_w + static_cast<size_t>(r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(r) * gu_row_g_count,
                        gu_row_w_bytes, gu_row_g_count,
                        sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data(),
                        gH64, g2x8);
                    mlx4_q8_dot_rows2_hpack8(
                        gu_w + static_cast<size_t>(I + r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(I + r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(I + r) * gu_row_g_count,
                        gu_row_w_bytes, gu_row_g_count,
                        sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data(),
                        gH64, u2x8);
                    const int lr = r - r_begin;
                    for (int k = 0; k < 2; ++k) {
                        for (int t = 0; t < tokens; ++t) {
                            h_tile[t][lr + k] = silu_mul(g2x8[k][t], u2x8[k][t]);
                        }
                    }
                }
            } else {
                float gv[16], uv[16];
                for (int r = r_begin; r < r_end; ++r) {
                    mlx4_q8_dot_row1_hpack_multi(
                        gu_w + static_cast<size_t>(r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(r) * gu_row_g_count,
                        sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data(),
                        tok_stride, gH64, gv);
                    mlx4_q8_dot_row1_hpack_multi(
                        gu_w + static_cast<size_t>(I + r) * gu_row_w_bytes,
                        gu_s + static_cast<size_t>(I + r) * gu_row_g_count,
                        gu_b + static_cast<size_t>(I + r) * gu_row_g_count,
                        sp->x_q_packed.data(), sp->x_sc_packed.data(), sp->x_sum_packed.data(),
                        tok_stride, gH64, uv);
                    const int lr = r - r_begin;
                    for (int t = 0; t < tokens; ++t) {
                        h_tile[t][lr] = silu_mul(gv[t], uv[t]);
                    }
                }
            }
            const size_t base_slot = static_cast<size_t>(g_tile) * static_cast<size_t>(tok_stride);
            for (int t = 0; t < tokens; ++t) {
                const size_t slot = base_slot + static_cast<size_t>(t);
                quantize_f32_64_to_slot(
                    h_tile[t],
                    sp->h_q_packed.data() + slot * 64u,
                    sp->h_sc_packed[slot],
                    sp->h_sum_packed[slot]);
            }
            for (int t = tokens; t < tok_stride; ++t) {
                zero_packed_tail_slot(g_tile, t, tok_stride,
                                      sp->h_q_packed.data(), sp->h_sc_packed.data(), sp->h_sum_packed.data());
            }
        }
#endif
    };

    if (pool && total_gu_tiles > 1) {
        pool->ParallelFor(total_gu_tiles, [&, sp](int first, int last) {
            for (int ti = first; ti < last; ++ti) run_gu_tile(ti);
        });
    } else {
        for (int ti = 0; ti < total_gu_tiles; ++ti) run_gu_tile(ti);
    }

    // Merged cross-chunk Down projection in ONE ParallelFor, accumulating in L1 acc_tile
    // and storing BF16 directly to out_bf16 (zero out_f32 round-trip and zero serial conversion).
    const int down_tiles = (H + kDownTile - 1) / kDownTile;
    auto run_down_tile = [&, sp, chunk_tile_off](int tile_idx) {
        const int r_begin = tile_idx * kDownTile;
        const int r_end = std::min(H, r_begin + kDownTile);
        const int r_len = r_end - r_begin;
        alignas(32) float acc_tile[16][64]{};

        for (int c = 0; c < num_chunks; ++c) {
            const auto& ch = chunks[c];
            const int I = ch.chunk_inter;
            const int gI64 = I / 64;
            const int t_off = chunk_tile_off[c];
            const size_t d_row_w_bytes = static_cast<size_t>(I) / 2;
            const size_t d_row_g_count = static_cast<size_t>(gI64);
            const auto* d_w = reinterpret_cast<const uint8_t*>(ch.down_weight);
            const bf16* d_s = ch.down_scales;
            const bf16* d_b = ch.down_biases;

            if (use_f32) {
                for (int r = r_begin; r < r_end; ++r) {
                    const uint8_t* w_r = d_w + static_cast<size_t>(r) * d_row_w_bytes;
                    const bf16* s_r = d_s + static_cast<size_t>(r) * d_row_g_count;
                    const bf16* b_r = d_b + static_cast<size_t>(r) * d_row_g_count;
                    const int lr = r - r_begin;
                    for (int t = 0; t < tokens; ++t) {
                        const float* hf = sp->h_f32.data() + static_cast<size_t>(t) * total_inter + static_cast<size_t>(t_off) * 64u;
#if defined(__AVX2__)
                        acc_tile[t][lr] += mlx4_f32_dot_row(w_r, s_r, b_r, hf, gI64);
#else
                        acc_tile[t][lr] += mlx4_scalar_dot_row(w_r, s_r, b_r, hf, gI64);
#endif
                    }
                }
            }
#if defined(__AVX2__)
            else if (tokens == 1) {
                const int8_t* hq = sp->h_q.data() + static_cast<size_t>(t_off) * 64u;
                const float* hsc = sp->h_sc.data() + t_off;
                const float* hsum = sp->h_sum64.data() + t_off;
                int r = r_begin;
                for (; r + 4 <= r_end; r += 4) {
                    float o4[4];
                    mlx4_q8_dot_rows4(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        d_row_w_bytes, d_row_g_count, hq, hsc, hsum, gI64, o4);
                    const int lr = r - r_begin;
                    acc_tile[0][lr + 0] += o4[0];
                    acc_tile[0][lr + 1] += o4[1];
                    acc_tile[0][lr + 2] += o4[2];
                    acc_tile[0][lr + 3] += o4[3];
                }
                for (; r < r_end; ++r) {
                    acc_tile[0][r - r_begin] += mlx4_q8_dot_row1(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        hq, hsc, hsum, gI64);
                }
            } else if (tok_stride == 4) {
                const size_t base_slot = static_cast<size_t>(t_off) * 4u;
                const int8_t* hqp = sp->h_q_packed.data() + base_slot * 64u;
                const float* hsp = sp->h_sc_packed.data() + base_slot;
                const float* hup = sp->h_sum_packed.data() + base_slot;
                int r = r_begin;
                for (; r + 4 <= r_end; r += 4) {
                    float o4x4[4][4];
                    mlx4_q8_dot_rows4_hpack4(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        d_row_w_bytes, d_row_g_count,
                        hqp, hsp, hup, gI64, o4x4);
                    const int lr = r - r_begin;
                    for (int k = 0; k < 4; ++k) {
                        for (int t = 0; t < tokens; ++t) {
                            acc_tile[t][lr + k] += o4x4[k][t];
                        }
                    }
                }
                for (; r < r_end; ++r) {
                    float ov[4];
                    mlx4_q8_dot_row1_hpack_multi(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        hqp, hsp, hup, 4, gI64, ov);
                    const int lr = r - r_begin;
                    for (int t = 0; t < tokens; ++t) {
                        acc_tile[t][lr] += ov[t];
                    }
                }
            } else if (tok_stride == 8) {
                const size_t base_slot = static_cast<size_t>(t_off) * 8u;
                const int8_t* hqp = sp->h_q_packed.data() + base_slot * 64u;
                const float* hsp = sp->h_sc_packed.data() + base_slot;
                const float* hup = sp->h_sum_packed.data() + base_slot;
                int r = r_begin;
                for (; r + 2 <= r_end; r += 2) {
                    float o2x8[2][8];
                    mlx4_q8_dot_rows2_hpack8(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        d_row_w_bytes, d_row_g_count,
                        hqp, hsp, hup, gI64, o2x8);
                    const int lr = r - r_begin;
                    for (int k = 0; k < 2; ++k) {
                        for (int t = 0; t < tokens; ++t) {
                            acc_tile[t][lr + k] += o2x8[k][t];
                        }
                    }
                }
                for (; r < r_end; ++r) {
                    float ov[8];
                    mlx4_q8_dot_row1_hpack_multi(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        hqp, hsp, hup, 8, gI64, ov);
                    const int lr = r - r_begin;
                    for (int t = 0; t < tokens; ++t) {
                        acc_tile[t][lr] += ov[t];
                    }
                }
            } else {
                const size_t base_slot = static_cast<size_t>(t_off) * static_cast<size_t>(tok_stride);
                const int8_t* hqp = sp->h_q_packed.data() + base_slot * 64u;
                const float* hsp = sp->h_sc_packed.data() + base_slot;
                const float* hup = sp->h_sum_packed.data() + base_slot;
                float ov[16];
                for (int r = r_begin; r < r_end; ++r) {
                    mlx4_q8_dot_row1_hpack_multi(
                        d_w + static_cast<size_t>(r) * d_row_w_bytes,
                        d_s + static_cast<size_t>(r) * d_row_g_count,
                        d_b + static_cast<size_t>(r) * d_row_g_count,
                        hqp, hsp, hup, tok_stride, gI64, ov);
                    const int lr = r - r_begin;
                    for (int t = 0; t < tokens; ++t) {
                        acc_tile[t][lr] += ov[t];
                    }
                }
            }
#endif
        }

        for (int t = 0; t < tokens; ++t) {
            bf16* dst_row = out_bf16 + static_cast<size_t>(t) * H + r_begin;
            for (int lr = 0; lr < r_len; ++lr) {
                dst_row[lr] = bf16(acc_tile[t][lr]);
            }
        }
    };

    if (pool && down_tiles > 1) {
        pool->ParallelFor(down_tiles, [&, sp](int first, int last) {
            for (int ti = first; ti < last; ++ti) run_down_tile(ti);
        });
    } else {
        for (int ti = 0; ti < down_tiles; ++ti) run_down_tile(ti);
    }
}

} // namespace cpu
} // namespace ops
