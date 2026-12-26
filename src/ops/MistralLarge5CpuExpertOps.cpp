#include "ops/MistralLarge5CpuExpertOps.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER)
#include <immintrin.h>
#else
#include <x86intrin.h>
#endif

namespace ops {
namespace cpu {

namespace {

// Exact 2x integer representation of OCP FP4 E2M1:
// {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6} * 2
alignas(32) constexpr int8_t kE2m1Times2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

alignas(32) constexpr float kE2m1F32[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float e8m0_to_f32(uint8_t e) noexcept {
    const uint32_t u = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline float clamped_relu2_scalar(float acc, float clamp_scale) noexcept {
    if (!(acc > 0.0f)) return 0.0f;
    const bf16 c = bf16(clamp_scale * std::tanh(acc / clamp_scale));
    const float r = static_cast<float>(c);
    return (r > 0.0f) ? static_cast<float>(bf16(r * r)) : 0.0f;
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

inline void quantize_bf16_q8_g32(const bf16* src,
                                 int len,
                                 int8_t* dst_q,
                                 uint8_t* dst_abs,
                                 float* dst_sc_half) noexcept {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i min_v = _mm256_set1_epi32(-127);
    const __m256i max_v = _mm256_set1_epi32(127);
    const __m256i perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    const int groups = len / 32;
    for (int g = 0; g < groups; ++g) {
        const int base = g * 32;
        __m256 vals[4];
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + base + i * 8));
            vals[i] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(vals[i], abs_mask));
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
        if (amax == 0.0f) {
            dst_sc_half[g] = 0.0f;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + base), _mm256_setzero_si256());
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_abs + base), _mm256_setzero_si256());
            continue;
        }
        dst_sc_half[g] = (amax / 127.0f) * 0.5f;
        const __m256 inv = _mm256_set1_ps(127.0f / amax);
        __m256i q[4];
        for (int i = 0; i < 4; ++i) {
            const __m256 r = _mm256_round_ps(_mm256_mul_ps(vals[i], inv),
                                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            q[i] = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(r), min_v), max_v);
        }
        const __m256i p01 = _mm256_packs_epi32(q[0], q[1]);
        const __m256i p23 = _mm256_packs_epi32(q[2], q[3]);
        const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm_idx);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + base), packed);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_abs + base), _mm256_abs_epi8(packed));
    }
}

// Exact round-to-nearest-even FP32 -> BF16 (as FP32 with low 16 bits zeroed).
inline __m256 round_f32_to_bf16_ps(__m256 x) noexcept {
    const __m256i bits = _mm256_castps_si256(x);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    const __m256i rounded = _mm256_and_si256(_mm256_add_epi32(bits, bias),
                                             _mm256_set1_epi32(static_cast<int>(0xFFFF0000u)));
    return _mm256_castsi256_ps(rounded);
}

// Fast AVX2 exp(-y) for y in [0, 11.5] (max rel err < 1e-6).
inline __m256 avx2_exp_neg_ps(__m256 y) noexcept {
    const __m256 t = _mm256_mul_ps(y, _mm256_set1_ps(-1.4426950408889634f));
    const __m256 k = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(t, k);
    __m256 p = _mm256_set1_ps(0.001894643f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.009675912f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.05549844f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.24022650f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.69314718f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_cvttps_epi32(k);
    const __m256 scale = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, scale);
}

// 8-wide exact clamped_relu2: x <= 0 -> 0, else bf16(bf16(s * tanh(x / s))^2).
inline __m256 clamped_relu2_8_ps(__m256 x, float clamp_scale, float inv_scale) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 pos_mask = _mm256_cmp_ps(x, zero, _CMP_GT_OQ);
    if (_mm256_movemask_ps(pos_mask) == 0) return zero;
    const __m256 z = _mm256_mul_ps(_mm256_max_ps(x, zero), _mm256_set1_ps(inv_scale));
    const __m256 sat_mask = _mm256_cmp_ps(z, _mm256_set1_ps(5.5f), _CMP_GE_OQ);
    const __m256 zc = _mm256_min_ps(z, _mm256_set1_ps(5.5f));
    const __m256 e = avx2_exp_neg_ps(_mm256_add_ps(zc, zc));
    __m256 t = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    t = _mm256_blendv_ps(t, one, sat_mask);
    const __m256 c = round_f32_to_bf16_ps(_mm256_mul_ps(t, _mm256_set1_ps(clamp_scale)));
    const __m256 r = _mm256_max_ps(c, zero);
    const __m256 out = round_f32_to_bf16_ps(_mm256_mul_ps(r, r));
    return _mm256_and_ps(out, pos_mask);
}

// Inline unsigned uint8 [0..255] quantization for a single 32-element non-negative group.
// Returns true iff amax > 0.
inline bool quantize_nonneg_f32_u8_g32(const float* src,
                                       uint8_t* dst_u8,
                                       float* dst_sc_half) noexcept {
    const __m256 v0 = _mm256_loadu_ps(src);
    const __m256 v1 = _mm256_loadu_ps(src + 8);
    const __m256 v2 = _mm256_loadu_ps(src + 16);
    const __m256 v3 = _mm256_loadu_ps(src + 24);
    const __m256 vmax = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    const float amax = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));
    if (!(amax > 0.0f)) {
        *dst_sc_half = 0.0f;
        return false;
    }
    *dst_sc_half = (amax / 255.0f) * 0.5f;
    const __m256 inv = _mm256_set1_ps(255.0f / amax);
    const __m256i q0 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i q1 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i q2 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i q3 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256i p01 = _mm256_packus_epi32(q0, q1);
    const __m256i p23 = _mm256_packus_epi32(q2, q3);
    const __m256i perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm_idx);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_u8), packed);
    return true;
}

// LSB-first MXFP4 decode of 16 bytes (32 elements) into 32 signed int8 (2 * E2M1)
inline __m256i decode_mxfp4_32_i8(const uint8_t* ptr, __m256i lut256, __m128i mask0f) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    const __m128i lo = _mm_and_si128(raw, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m128i n0 = _mm_unpacklo_epi8(lo, hi); // elements 0..15
    const __m128i n1 = _mm_unpackhi_epi8(lo, hi); // elements 16..31
    return _mm256_shuffle_epi8(lut256, _mm256_set_m128i(n1, n0));
}

inline void mxfp4_q8_dot_rows4(const uint8_t* w_base,
                               const uint8_t* s_base,
                               size_t row_w_bytes,
                               size_t row_s_bytes,
                               const int8_t* act_q,
                               const uint8_t* act_abs,
                               const float* act_sc_half,
                               int groups,
                               float out4[4]) noexcept {
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1Times2)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    const uint8_t* w0 = w_base;
    const uint8_t* w1 = w_base + row_w_bytes;
    const uint8_t* w2 = w_base + row_w_bytes * 2;
    const uint8_t* w3 = w_base + row_w_bytes * 3;
    const uint8_t* s0 = s_base;
    const uint8_t* s1 = s_base + row_s_bytes;
    const uint8_t* s2 = s_base + row_s_bytes * 2;
    const uint8_t* s3 = s_base + row_s_bytes * 3;

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int g = 0; g < groups; ++g) {
        const float ash = act_sc_half[g];
        if (ash == 0.0f) continue;
        const int off = g * 16;
        if (g + 4 < groups) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + off + 64), _MM_HINT_T0);
        }
        const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_q + g * 32));
        const __m256i aa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_abs + g * 32));

        auto step_row = [&](const uint8_t* wp, uint8_t sb, __m256& acc) {
            const __m256i w = decode_mxfp4_32_i8(wp + off, lut256, mask0f);
            const __m256i pairs = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w, aq));
            const __m256i dot = _mm256_madd_epi16(pairs, ones);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(e8m0_to_f32(sb) * ash), _mm256_cvtepi32_ps(dot), acc);
        };
        step_row(w0, s0[g], acc0);
        step_row(w1, s1[g], acc1);
        step_row(w2, s2[g], acc2);
        step_row(w3, s3[g], acc3);
    }

    out4[0] = hsum256_ps(acc0);
    out4[1] = hsum256_ps(acc1);
    out4[2] = hsum256_ps(acc2);
    out4[3] = hsum256_ps(acc3);
}

// Unsigned uint8 (0..255) W2 dot product: no sign_epi8 and no h_abs buffer!
// Max pair product sum = 2 * 255 * 12 = 6120 << 32767 (never saturates).
inline void mxfp4_u8_dot_rows4_sparse(const uint8_t* w_base,
                                      const uint8_t* s_base,
                                      size_t row_w_bytes,
                                      size_t row_s_bytes,
                                      const uint8_t* act_u8,
                                      const float* act_sc_half,
                                      const uint16_t* active_groups,
                                      int n_active,
                                      float out4[4]) noexcept {
    if (n_active == 0) {
        out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
        return;
    }
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1Times2)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    const uint8_t* w0 = w_base;
    const uint8_t* w1 = w_base + row_w_bytes;
    const uint8_t* w2 = w_base + row_w_bytes * 2;
    const uint8_t* w3 = w_base + row_w_bytes * 3;
    const uint8_t* s0 = s_base;
    const uint8_t* s1 = s_base + row_s_bytes;
    const uint8_t* s2 = s_base + row_s_bytes * 2;
    const uint8_t* s3 = s_base + row_s_bytes * 3;

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int i = 0; i < n_active; ++i) {
        const int g = active_groups[i];
        if (i + 3 < n_active) {
            const int pf_off = static_cast<int>(active_groups[i + 3]) * 16;
            _mm_prefetch(reinterpret_cast<const char*>(w0 + pf_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + pf_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + pf_off), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + pf_off), _MM_HINT_T0);
        }
        const int off = g * 16;
        const float ash = act_sc_half[g];
        const __m256i au = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_u8 + g * 32));

        auto step_row = [&](const uint8_t* wp, uint8_t sb, __m256& acc) {
            const __m256i w = decode_mxfp4_32_i8(wp + off, lut256, mask0f);
            const __m256i pairs = _mm256_maddubs_epi16(au, w);
            const __m256i dot = _mm256_madd_epi16(pairs, ones);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(e8m0_to_f32(sb) * ash), _mm256_cvtepi32_ps(dot), acc);
        };
        step_row(w0, s0[g], acc0);
        step_row(w1, s1[g], acc1);
        step_row(w2, s2[g], acc2);
        step_row(w3, s3[g], acc3);
    }

    out4[0] = hsum256_ps(acc0);
    out4[1] = hsum256_ps(acc1);
    out4[2] = hsum256_ps(acc2);
    out4[3] = hsum256_ps(acc3);
}

inline float mxfp4_u8_dot_row1_sparse(const uint8_t* wp,
                                      const uint8_t* sp,
                                      const uint8_t* act_u8,
                                      const float* act_sc_half,
                                      const uint16_t* active_groups,
                                      int n_active) noexcept {
    if (n_active == 0) return 0.0f;
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1Times2)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n_active; ++i) {
        const int g = active_groups[i];
        const __m256i w = decode_mxfp4_32_i8(wp + g * 16, lut256, mask0f);
        const __m256i au = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_u8 + g * 32));
        const __m256i pairs = _mm256_maddubs_epi16(au, w);
        const __m256i dot = _mm256_madd_epi16(pairs, ones);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(e8m0_to_f32(sp[g]) * act_sc_half[g]), _mm256_cvtepi32_ps(dot), acc);
    }
    return hsum256_ps(acc);
}

inline float mxfp4_q8_dot_row1(const uint8_t* wp,
                               const uint8_t* sp,
                               const int8_t* act_q,
                               const uint8_t* act_abs,
                               const float* act_sc_half,
                               const uint16_t* active_groups,
                               int n_active,
                               int groups) noexcept {
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1Times2)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    if (active_groups) {
        for (int i = 0; i < n_active; ++i) {
            const int g = active_groups[i];
            const __m256i w = decode_mxfp4_32_i8(wp + g * 16, lut256, mask0f);
            const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_q + g * 32));
            const __m256i aa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_abs + g * 32));
            const __m256i pairs = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w, aq));
            const __m256i dot = _mm256_madd_epi16(pairs, ones);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(e8m0_to_f32(sp[g]) * act_sc_half[g]), _mm256_cvtepi32_ps(dot), acc);
        }
    } else {
        for (int g = 0; g < groups; ++g) {
            const float ash = act_sc_half[g];
            if (ash == 0.0f) continue;
            const __m256i w = decode_mxfp4_32_i8(wp + g * 16, lut256, mask0f);
            const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_q + g * 32));
            const __m256i aa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_abs + g * 32));
            const __m256i pairs = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w, aq));
            const __m256i dot = _mm256_madd_epi16(pairs, ones);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(e8m0_to_f32(sp[g]) * ash), _mm256_cvtepi32_ps(dot), acc);
        }
    }
    return hsum256_ps(acc);
}

inline float mxfp4_f32_dot_row(const uint8_t* wp,
                               const uint8_t* sp,
                               const float* act_f32,
                               int groups) noexcept {
    const __m256 qlo = _mm256_loadu_ps(kE2m1F32);
    const __m256 qhi = _mm256_loadu_ps(kE2m1F32 + 8);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < groups; ++g) {
        const __m256 sc = _mm256_set1_ps(e8m0_to_f32(sp[g]));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + g * 16));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i n0 = _mm_unpacklo_epi8(lo, hi); // 0..15
        const __m128i n1 = _mm_unpackhi_epi8(lo, hi); // 16..31
        const float* xp = act_f32 + g * 32;

        auto step8 = [&](const __m256i codes, const float* x8) {
            const __m256 l = _mm256_permutevar8x32_ps(qlo, codes);
            const __m256 h = _mm256_permutevar8x32_ps(qhi, codes);
            const __m256 sign_mask = _mm256_castsi256_ps(_mm256_slli_epi32(codes, 28));
            const __m256 w = _mm256_mul_ps(_mm256_blendv_ps(l, h, sign_mask), sc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x8), w, acc);
        };
        step8(_mm256_cvtepu8_epi32(n0), xp);
        step8(_mm256_cvtepu8_epi32(_mm_srli_si128(n0, 8)), xp + 8);
        step8(_mm256_cvtepu8_epi32(n1), xp + 16);
        step8(_mm256_cvtepu8_epi32(_mm_srli_si128(n1, 8)), xp + 24);
    }
    return hsum256_ps(acc);
}
#else
inline float mxfp4_scalar_dot_row(const uint8_t* wp,
                                  const uint8_t* sp,
                                  const float* act_f32,
                                  int groups) noexcept {
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const float sc = e8m0_to_f32(sp[g]);
        const uint8_t* gp = wp + g * 16;
        const float* xp = act_f32 + g * 32;
        for (int b = 0; b < 16; ++b) {
            const uint8_t byte = gp[b];
            acc += xp[b * 2] * (kE2m1F32[byte & 0x0Fu] * sc);
            acc += xp[b * 2 + 1] * (kE2m1F32[byte >> 4] * sc);
        }
    }
    return acc;
}
#endif

struct BatchScratch {
    int cap_tasks = 0;
    int cap_tokens = 0;
    int cap_L = 0;
    int cap_Eh = 0;

    // Input activations per token
    std::vector<int8_t> x_q;
    std::vector<uint8_t> x_abs;
    std::vector<float> x_sc_half;
    std::vector<float> x_f32;
    std::vector<uint8_t> tok_prepared;

    // Per-task intermediate h
    std::vector<float> h_f32;
    std::vector<uint8_t> h_u8;
    std::vector<uint8_t> h_group_nz;
    std::vector<float> h_sc_half;
    std::vector<uint16_t> h_active_groups;
    std::vector<int> h_n_active;

    // Lock-free completion-ordered scheduling state
    std::unique_ptr<std::atomic<int>[]> w1_remaining;
    std::unique_ptr<std::atomic<int>[]> ready_queue;
    std::unique_ptr<std::atomic<int>[]> w2_next_tile;

    void Ensure(int count, int tokens, int L, int Eh) {
        const int gL = L / 32;
        const int gEh = Eh / 32;
        if (count > cap_tasks) {
            w1_remaining = std::make_unique<std::atomic<int>[]>(static_cast<size_t>(count));
            ready_queue = std::make_unique<std::atomic<int>[]>(static_cast<size_t>(count));
            w2_next_tile = std::make_unique<std::atomic<int>[]>(static_cast<size_t>(count));
            cap_tasks = count;
        }
        if (count > cap_tasks || Eh > cap_Eh || tokens > cap_tokens || L > cap_L) {
            cap_tokens = std::max(cap_tokens, tokens);
            cap_L = std::max(cap_L, L);
            cap_Eh = std::max(cap_Eh, Eh);
        }
        x_q.resize(static_cast<size_t>(tokens) * L);
        x_abs.resize(static_cast<size_t>(tokens) * L);
        x_sc_half.resize(static_cast<size_t>(tokens) * gL);
        x_f32.resize(static_cast<size_t>(tokens) * L);
        tok_prepared.assign(static_cast<size_t>(tokens), 0);

        h_f32.resize(static_cast<size_t>(count) * Eh);
        h_u8.resize(static_cast<size_t>(count) * Eh);
        h_group_nz.resize(static_cast<size_t>(count) * gEh);
        h_sc_half.resize(static_cast<size_t>(count) * gEh);
        h_active_groups.resize(static_cast<size_t>(count) * gEh);
        h_n_active.assign(static_cast<size_t>(count), 0);
    }
};

} // namespace

void mxfp4_cpu_expert_batch_forward(
    const Mxfp4CpuTask* tasks,
    int count,
    const bf16* x,
    int tokens,
    float* out,
    int L,
    int Eh,
    float clamp_scale,
    CpuTilePool* pool,
    bool exact_f32) {
    if (!tasks || count <= 0 || !x || tokens <= 0 || !out) return;
    if (L <= 0 || Eh <= 0 || (L % 32) != 0 || (Eh % 32) != 0) {
        throw std::invalid_argument("mxfp4_cpu_expert_batch_forward: L and Eh must be positive multiples of 32");
    }

    thread_local BatchScratch s_tls;
    // Capture a plain pointer to the caller thread's scratch so worker threads
    // never re-evaluate the thread_local thunk against their own empty TLS slot.
    BatchScratch* const sp = &s_tls;
    BatchScratch& s = *sp;
    s.Ensure(count, tokens, L, Eh);

    const int gL = L / 32;
    const int gEh = Eh / 32;
    const size_t w1_row_bytes = static_cast<size_t>(L) / 2;
    const size_t w2_row_bytes = static_cast<size_t>(Eh) / 2;
    const size_t w1_s_bytes = static_cast<size_t>(gL);
    const size_t w2_s_bytes = static_cast<size_t>(gEh);

    // Prepare activations for referenced tokens only.
#if !defined(__AVX2__)
    const bool use_f32 = true;
#else
    const bool use_f32 = exact_f32;
#endif
    for (int e = 0; e < count; ++e) {
        const int tok = tasks[e].token;
        if (tok < 0 || tok >= tokens || s.tok_prepared[static_cast<size_t>(tok)]) continue;
        s.tok_prepared[static_cast<size_t>(tok)] = 1;
        const bf16* src = x + static_cast<size_t>(tok) * L;
        if (use_f32) {
            float* dst = s.x_f32.data() + static_cast<size_t>(tok) * L;
            for (int d = 0; d < L; ++d) dst[d] = static_cast<float>(src[d]);
        }
#if defined(__AVX2__)
        else {
            quantize_bf16_q8_g32(
                src, L,
                s.x_q.data() + static_cast<size_t>(tok) * L,
                s.x_abs.data() + static_cast<size_t>(tok) * L,
                s.x_sc_half.data() + static_cast<size_t>(tok) * gL);
        }
#endif
    }

    constexpr int kW1TileRows = 64;
    constexpr int kW2TileRows = 32;
    const int w1_tiles = (Eh + kW1TileRows - 1) / kW1TileRows;
    const int w2_tiles = (L + kW2TileRows - 1) / kW2TileRows;

    const float inv_clamp_scale = 1.0f / clamp_scale;
    auto run_w1_tile = [&](int e, int tile_idx) {
        const auto& task = tasks[e];
        const int tok = task.token;
        const auto* w_base = reinterpret_cast<const uint8_t*>(task.slot.w1_weight);
        const auto* s_base = task.slot.w1_scales;
        const int r_begin = tile_idx * kW1TileRows;
        const int r_end = std::min(Eh, r_begin + kW1TileRows);

        if (use_f32) {
            float* h_dst = s.h_f32.data() + static_cast<size_t>(e) * Eh;
            const float* act = s.x_f32.data() + static_cast<size_t>(tok) * L;
            for (int r = r_begin; r < r_end; ++r) {
#if defined(__AVX2__)
                const float dot = mxfp4_f32_dot_row(
                    w_base + static_cast<size_t>(r) * w1_row_bytes,
                    s_base + static_cast<size_t>(r) * w1_s_bytes,
                    act, gL);
#else
                const float dot = mxfp4_scalar_dot_row(
                    w_base + static_cast<size_t>(r) * w1_row_bytes,
                    s_base + static_cast<size_t>(r) * w1_s_bytes,
                    act, gL);
#endif
                h_dst[r] = clamped_relu2_scalar(dot, clamp_scale);
            }
        }
#if defined(__AVX2__)
        else {
            const int8_t* aq = s.x_q.data() + static_cast<size_t>(tok) * L;
            const uint8_t* aa = s.x_abs.data() + static_cast<size_t>(tok) * L;
            const float* ash = s.x_sc_half.data() + static_cast<size_t>(tok) * gL;
            alignas(32) float h_tile[kW1TileRows];
            int local = 0;
            int r = r_begin;
            for (; r + 8 <= r_end; r += 8, local += 8) {
                float out4a[4], out4b[4];
                mxfp4_q8_dot_rows4(
                    w_base + static_cast<size_t>(r) * w1_row_bytes,
                    s_base + static_cast<size_t>(r) * w1_s_bytes,
                    w1_row_bytes, w1_s_bytes, aq, aa, ash, gL, out4a);
                mxfp4_q8_dot_rows4(
                    w_base + static_cast<size_t>(r + 4) * w1_row_bytes,
                    s_base + static_cast<size_t>(r + 4) * w1_s_bytes,
                    w1_row_bytes, w1_s_bytes, aq, aa, ash, gL, out4b);
                const __m256 v8 = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_loadu_ps(out4a)),
                    _mm_loadu_ps(out4b), 1);
                _mm256_store_ps(h_tile + local, clamped_relu2_8_ps(v8, clamp_scale, inv_clamp_scale));
            }
            for (; r + 4 <= r_end; r += 4, local += 4) {
                float out4[4];
                mxfp4_q8_dot_rows4(
                    w_base + static_cast<size_t>(r) * w1_row_bytes,
                    s_base + static_cast<size_t>(r) * w1_s_bytes,
                    w1_row_bytes, w1_s_bytes, aq, aa, ash, gL, out4);
                h_tile[local + 0] = clamped_relu2_scalar(out4[0], clamp_scale);
                h_tile[local + 1] = clamped_relu2_scalar(out4[1], clamp_scale);
                h_tile[local + 2] = clamped_relu2_scalar(out4[2], clamp_scale);
                h_tile[local + 3] = clamped_relu2_scalar(out4[3], clamp_scale);
            }
            for (; r < r_end; ++r, ++local) {
                const float dot = mxfp4_q8_dot_row1(
                    w_base + static_cast<size_t>(r) * w1_row_bytes,
                    s_base + static_cast<size_t>(r) * w1_s_bytes,
                    aq, aa, ash, nullptr, 0, gL);
                h_tile[local] = clamped_relu2_scalar(dot, clamp_scale);
            }
            // Inline L1-hot unsigned uint8 quantization for each 32-element group in this tile.
            uint8_t* h_u8_dst = s.h_u8.data() + static_cast<size_t>(e) * Eh;
            float* h_sc_dst = s.h_sc_half.data() + static_cast<size_t>(e) * gEh;
            uint8_t* h_nz_dst = s.h_group_nz.data() + static_cast<size_t>(e) * gEh;
            const int tile_len = r_end - r_begin;
            for (int off = 0; off < tile_len; off += 32) {
                const int g = (r_begin + off) >> 5;
                h_nz_dst[g] = quantize_nonneg_f32_u8_g32(
                    h_tile + off, h_u8_dst + (r_begin + off), h_sc_dst + g) ? 1u : 0u;
            }
        }
#endif
    };

    auto finalize_h = [&](int e) {
#if defined(__AVX2__)
        if (!use_f32) {
            const uint8_t* nz = s.h_group_nz.data() + static_cast<size_t>(e) * gEh;
            uint16_t* active = s.h_active_groups.data() + static_cast<size_t>(e) * gEh;
            int n_active = 0;
            for (int g = 0; g < gEh; ++g) {
                if (nz[g]) active[n_active++] = static_cast<uint16_t>(g);
            }
            s.h_n_active[static_cast<size_t>(e)] = n_active;
        }
#else
        (void)e;
#endif
    };

    auto run_w2_tile = [&](int e, int tile_idx) {
        const auto& task = tasks[e];
        const auto* w_base = reinterpret_cast<const uint8_t*>(task.slot.w2_weight);
        const auto* s_base = task.slot.w2_scales;
        float* o_dst = out + static_cast<size_t>(e) * L;
        const int r_begin = tile_idx * kW2TileRows;
        const int r_end = std::min(L, r_begin + kW2TileRows);

        if (use_f32) {
            const float* act = s.h_f32.data() + static_cast<size_t>(e) * Eh;
            for (int r = r_begin; r < r_end; ++r) {
#if defined(__AVX2__)
                o_dst[r] = mxfp4_f32_dot_row(
                    w_base + static_cast<size_t>(r) * w2_row_bytes,
                    s_base + static_cast<size_t>(r) * w2_s_bytes,
                    act, gEh);
#else
                o_dst[r] = mxfp4_scalar_dot_row(
                    w_base + static_cast<size_t>(r) * w2_row_bytes,
                    s_base + static_cast<size_t>(r) * w2_s_bytes,
                    act, gEh);
#endif
            }
        }
#if defined(__AVX2__)
        else {
            const uint8_t* au = s.h_u8.data() + static_cast<size_t>(e) * Eh;
            const float* ash = s.h_sc_half.data() + static_cast<size_t>(e) * gEh;
            const uint16_t* active = s.h_active_groups.data() + static_cast<size_t>(e) * gEh;
            const int n_active = s.h_n_active[static_cast<size_t>(e)];
            int r = r_begin;
            for (; r + 4 <= r_end; r += 4) {
                float out4[4];
                mxfp4_u8_dot_rows4_sparse(
                    w_base + static_cast<size_t>(r) * w2_row_bytes,
                    s_base + static_cast<size_t>(r) * w2_s_bytes,
                    w2_row_bytes, w2_s_bytes, au, ash, active, n_active, out4);
                o_dst[r + 0] = out4[0];
                o_dst[r + 1] = out4[1];
                o_dst[r + 2] = out4[2];
                o_dst[r + 3] = out4[3];
            }
            for (; r < r_end; ++r) {
                o_dst[r] = mxfp4_u8_dot_row1_sparse(
                    w_base + static_cast<size_t>(r) * w2_row_bytes,
                    s_base + static_cast<size_t>(r) * w2_s_bytes,
                    au, ash, active, n_active);
            }
        }
#endif
    };

    if (!pool || count * (w1_tiles + w2_tiles) <= 2) {
        for (int e = 0; e < count; ++e) {
            for (int t = 0; t < w1_tiles; ++t) run_w1_tile(e, t);
            finalize_h(e);
            for (int t = 0; t < w2_tiles; ++t) run_w2_tile(e, t);
        }
        return;
    }

    // Single-pass completion-ordered scheduling across W1 and W2 tiles.
    for (int e = 0; e < count; ++e) {
        s.w1_remaining[static_cast<size_t>(e)].store(w1_tiles, std::memory_order_relaxed);
        s.ready_queue[static_cast<size_t>(e)].store(-1, std::memory_order_relaxed);
        s.w2_next_tile[static_cast<size_t>(e)].store(0, std::memory_order_relaxed);
    }
    std::atomic<int> ready_written{0};
    const int total_w1 = count * w1_tiles;
    const int total_units = count * (w1_tiles + w2_tiles);

    pool->ParallelFor(total_units, [&, sp](int first, int last) {
        for (int unit = first; unit < last; ++unit) {
            if (unit < total_w1) {
                const int e = unit / w1_tiles;
                const int rt = unit - e * w1_tiles;
                run_w1_tile(e, rt);
                if (sp->w1_remaining[static_cast<size_t>(e)].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    finalize_h(e);
                    const int pos = ready_written.fetch_add(1, std::memory_order_acq_rel);
                    sp->ready_queue[static_cast<size_t>(pos)].store(e, std::memory_order_release);
                }
            } else {
                bool done = false;
                while (!done) {
                    const int w_cnt = std::min(count, ready_written.load(std::memory_order_acquire));
                    for (int idx = 0; idx < w_cnt; ++idx) {
                        const int e = sp->ready_queue[static_cast<size_t>(idx)].load(std::memory_order_acquire);
                        if (e < 0) continue;
                        const int rt = sp->w2_next_tile[static_cast<size_t>(e)].fetch_add(1, std::memory_order_relaxed);
                        if (rt < w2_tiles) {
                            run_w2_tile(e, rt);
                            done = true;
                            break;
                        }
                    }
                    if (!done) _mm_pause();
                }
            }
        }
    });
}

} // namespace cpu
} // namespace ops
