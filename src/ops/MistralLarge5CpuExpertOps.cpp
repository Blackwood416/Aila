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

// Multi-row weight-reuse AVX2 Q8 W1 kernel: 2 W1 rows x MR tokens (MR in 2..4).
// Uses 2*MR <= 8 YMM accumulators + temporaries (fits cleanly in 16 YMM with zero spills).
template <int MR>
inline void mxfp4_q8_dot_rows2_mr(const uint8_t* w_base,
                                  const uint8_t* s_base,
                                  size_t row_w_bytes,
                                  size_t row_s_bytes,
                                  const int8_t* const act_q[MR],
                                  const uint8_t* const act_abs[MR],
                                  const float* const act_sc_half[MR],
                                  int groups,
                                  float out2[MR][2]) noexcept {
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1Times2)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    const uint8_t* w0_ptr = w_base;
    const uint8_t* w1_ptr = w_base + row_w_bytes;
    const uint8_t* s0_ptr = s_base;
    const uint8_t* s1_ptr = s_base + row_s_bytes;

    __m256 acc0[MR];
    __m256 acc1[MR];
    for (int m = 0; m < MR; ++m) {
        acc0[m] = _mm256_setzero_ps();
        acc1[m] = _mm256_setzero_ps();
    }

    for (int g = 0; g < groups; ++g) {
        bool any_nz = false;
        for (int m = 0; m < MR; ++m) {
            if (act_sc_half[m][g] != 0.0f) { any_nz = true; break; }
        }
        if (!any_nz) continue;
        const int off = g * 16;
        if (g + 4 < groups) {
            _mm_prefetch(reinterpret_cast<const char*>(w0_ptr + off + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1_ptr + off + 64), _MM_HINT_T0);
        }
        const __m256i w0 = decode_mxfp4_32_i8(w0_ptr + off, lut256, mask0f);
        const __m256i w1 = decode_mxfp4_32_i8(w1_ptr + off, lut256, mask0f);
        const float sc0 = e8m0_to_f32(s0_ptr[g]);
        const float sc1 = e8m0_to_f32(s1_ptr[g]);
        const int act_off = g * 32;
        for (int m = 0; m < MR; ++m) {
            const float ash = act_sc_half[m][g];
            if (ash == 0.0f) continue;
            const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_q[m] + act_off));
            const __m256i aa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_abs[m] + act_off));
            const __m256i p0 = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w0, aq));
            const __m256i p1 = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w1, aq));
            const __m256i d0 = _mm256_madd_epi16(p0, ones);
            const __m256i d1 = _mm256_madd_epi16(p1, ones);
            acc0[m] = _mm256_fmadd_ps(_mm256_set1_ps(sc0 * ash), _mm256_cvtepi32_ps(d0), acc0[m]);
            acc1[m] = _mm256_fmadd_ps(_mm256_set1_ps(sc1 * ash), _mm256_cvtepi32_ps(d1), acc1[m]);
        }
    }

    for (int m = 0; m < MR; ++m) {
        out2[m][0] = hsum256_ps(acc0[m]);
        out2[m][1] = hsum256_ps(acc1[m]);
    }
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

#if defined(__AVX2__)
inline void transpose_16x16_u8_sse(const __m128i r[16], __m128i out[16]) noexcept {
    __m128i s1[16], s2[16], s3[16];
    for (int i = 0; i < 8; ++i) {
        s1[i]     = _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
        s1[i + 8] = _mm_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
    }
    for (int g = 0; g < 2; ++g) {
        const int b = g * 8;
        for (int j = 0; j < 4; ++j) {
            s2[b + j]     = _mm_unpacklo_epi16(s1[b + 2 * j], s1[b + 2 * j + 1]);
            s2[b + j + 4] = _mm_unpackhi_epi16(s1[b + 2 * j], s1[b + 2 * j + 1]);
        }
    }
    for (int g = 0; g < 4; ++g) {
        const int b = g * 4;
        for (int j = 0; j < 2; ++j) {
            s3[b + j]     = _mm_unpacklo_epi32(s2[b + 2 * j], s2[b + 2 * j + 1]);
            s3[b + j + 2] = _mm_unpackhi_epi32(s2[b + 2 * j], s2[b + 2 * j + 1]);
        }
    }
    for (int g = 0; g < 8; ++g) {
        const int b = g * 2;
        out[b + 0] = _mm_unpacklo_epi64(s3[b + 0], s3[b + 1]);
        out[b + 1] = _mm_unpackhi_epi64(s3[b + 0], s3[b + 1]);
    }
}
#endif

inline void transpose_mxfp4_nibbles_2d(
    const uint8_t* src_w, uint8_t* dst_w, int rows, int cols) noexcept {
    const int src_stride = cols >> 1;
    const int dst_stride = rows >> 1;
    const int r2_total = rows >> 1;
    const int c2_total = cols >> 1;
#if defined(__AVX2__)
    if ((r2_total & 15) == 0 && (c2_total & 15) == 0) {
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i mf0 = _mm_set1_epi8(static_cast<char>(0xF0));
        __m128i d0[16], d1[16], t0[16], t1[16];
        for (int r2b = 0; r2b < r2_total; r2b += 16) {
            for (int c2b = 0; c2b < c2_total; c2b += 16) {
                for (int dr = 0; dr < 16; ++dr) {
                    const uint8_t* s0 = src_w + static_cast<size_t>((r2b + dr) * 2) * src_stride + c2b;
                    const uint8_t* s1 = s0 + src_stride;
                    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0));
                    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1));
                    d0[dr] = _mm_or_si128(_mm_and_si128(b0, m0f),
                                          _mm_slli_epi16(_mm_and_si128(b1, m0f), 4));
                    d1[dr] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(b0, 4), m0f),
                                          _mm_and_si128(b1, mf0));
                }
                transpose_16x16_u8_sse(d0, t0);
                transpose_16x16_u8_sse(d1, t1);
                for (int dc = 0; dc < 16; ++dc) {
                    uint8_t* dw0 = dst_w + static_cast<size_t>((c2b + dc) * 2) * dst_stride + r2b;
                    uint8_t* dw1 = dw0 + dst_stride;
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dw0), t0[dc]);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dw1), t1[dc]);
                }
            }
        }
        return;
    }
#endif
    constexpr int kB = 32; // 32x32 byte pairs = 64x64 nibbles (2 KB L1-resident tile)
    alignas(64) uint8_t tile_out[kB * 2][kB];

    for (int r2b = 0; r2b < r2_total; r2b += kB) {
        const int r2_cnt = std::min(kB, r2_total - r2b);
        for (int c2b = 0; c2b < c2_total; c2b += kB) {
            const int c2_cnt = std::min(kB, c2_total - c2b);
            for (int dr = 0; dr < r2_cnt; ++dr) {
                const uint8_t* s0 = src_w + static_cast<size_t>((r2b + dr) * 2) * src_stride + c2b;
                const uint8_t* s1 = s0 + src_stride;
                for (int dc = 0; dc < c2_cnt; ++dc) {
                    const uint8_t b0 = s0[dc];
                    const uint8_t b1 = s1[dc];
                    tile_out[dc * 2 + 0][dr] = static_cast<uint8_t>((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
                    tile_out[dc * 2 + 1][dr] = static_cast<uint8_t>(((b0 >> 4) & 0x0Fu) | (b1 & 0xF0u));
                }
            }
            const int out_rows = c2_cnt * 2;
            for (int out_r = 0; out_r < out_rows; ++out_r) {
                uint8_t* dw = dst_w + static_cast<size_t>(c2b * 2 + out_r) * dst_stride + r2b;
                std::memcpy(dw, tile_out[out_r], static_cast<size_t>(r2_cnt));
            }
        }
    }
}

inline void transpose_bytes_2d(
    const uint8_t* src, uint8_t* dst, int rows, int cols) noexcept {
#if defined(__AVX2__)
    if ((rows & 15) == 0 && (cols & 15) == 0) {
        __m128i in[16], out[16];
        for (int rb = 0; rb < rows; rb += 16) {
            for (int cb = 0; cb < cols; cb += 16) {
                for (int dr = 0; dr < 16; ++dr) {
                    in[dr] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        src + static_cast<size_t>(rb + dr) * cols + cb));
                }
                transpose_16x16_u8_sse(in, out);
                for (int dc = 0; dc < 16; ++dc) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(
                        dst + static_cast<size_t>(cb + dc) * rows + rb), out[dc]);
                }
            }
        }
        return;
    }
#endif
    constexpr int kB = 32;
    alignas(64) uint8_t tile_out[kB][kB];
    for (int rb = 0; rb < rows; rb += kB) {
        const int r_cnt = std::min(kB, rows - rb);
        for (int cb = 0; cb < cols; cb += kB) {
            const int c_cnt = std::min(kB, cols - cb);
            for (int dr = 0; dr < r_cnt; ++dr) {
                const uint8_t* sr = src + static_cast<size_t>(rb + dr) * cols + cb;
                for (int dc = 0; dc < c_cnt; ++dc) {
                    tile_out[dc][dr] = sr[dc];
                }
            }
            for (int dc = 0; dc < c_cnt; ++dc) {
                std::memcpy(dst + static_cast<size_t>(cb + dc) * rows + rb,
                            tile_out[dc], static_cast<size_t>(r_cnt));
            }
        }
    }
}

#if defined(__AVX2__)
inline void decode_e8m0_32_f32_avx2(const uint8_t* src, float* dst) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i subn = _mm256_set1_epi32(0x00400000);
    for (int i = 0; i < 4; ++i) {
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i * 8));
        const __m256i ev = _mm256_cvtepu8_epi32(raw);
        const __m256i is_z = _mm256_cmpeq_epi32(ev, zero);
        const __m256i bits = _mm256_blendv_epi8(_mm256_slli_epi32(ev, 23), subn, is_z);
        _mm256_store_ps(dst + i * 8, _mm256_castsi256_ps(bits));
    }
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
    std::vector<uint16_t> h_nz_idx;
    std::vector<float> h_nz_val_half;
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
        h_nz_idx.resize(static_cast<size_t>(count) * Eh);
        h_nz_val_half.resize(static_cast<size_t>(count) * Eh);
        h_n_active.assign(static_cast<size_t>(count), 0);
    }

    void EnsureW2Only(int count, int L, int Eh) {
        if (count > cap_tasks || Eh > cap_Eh || L > cap_L) {
            cap_tasks = std::max(cap_tasks, count);
            cap_L = std::max(cap_L, L);
            cap_Eh = std::max(cap_Eh, Eh);
        }
        h_nz_idx.resize(static_cast<size_t>(count) * Eh);
        h_nz_val_half.resize(static_cast<size_t>(count) * Eh);
        h_n_active.assign(static_cast<size_t>(count), 0);
    }

    void EnsureGrouped(int total_rows, int num_chunks, int tokens, int L, int Eh) {
        const int gL = L / 32;
        if (num_chunks > cap_tasks || total_rows > cap_tasks) {
            const int new_cap = std::max(num_chunks, total_rows);
            w1_remaining = std::make_unique<std::atomic<int>[]>(static_cast<size_t>(new_cap));
            ready_queue = std::make_unique<std::atomic<int>[]>(static_cast<size_t>(new_cap));
            w2_next_tile = std::make_unique<std::atomic<int>[]>(static_cast<size_t>(new_cap));
            cap_tasks = new_cap;
        }
        cap_tokens = std::max(cap_tokens, tokens);
        cap_L = std::max(cap_L, L);
        cap_Eh = std::max(cap_Eh, Eh);

        x_q.resize(static_cast<size_t>(tokens) * L);
        x_abs.resize(static_cast<size_t>(tokens) * L);
        x_sc_half.resize(static_cast<size_t>(tokens) * gL);
        x_f32.resize(static_cast<size_t>(tokens) * L);
        tok_prepared.assign(static_cast<size_t>(tokens), 0);

        h_f32.resize(static_cast<size_t>(total_rows) * Eh);
    }
};

constexpr int kW2ColTileL = 256;
constexpr int kGroupedW2RowBlock = 16;
constexpr int kGroupedW2TileL = 128;

struct GroupedW2SparseChunk {
    const uint8_t* w2_weight = nullptr;
    const uint8_t* w2_scales = nullptr;
    float* out_base = nullptr; // [r_cnt, L]
    int r_cnt = 0;
    int col_start = 0;  // index into active_cols / col_counts
    int n_act = 0;
    int nz_start = 0;   // index into nz_rows / nz_vals
};

template <bool InputBf16>
inline void build_grouped_w2_chunk_sparse(
    const void* h_base,
    int r_cnt,
    int Eh,
    uint16_t* active_cols_dst,
    uint8_t* col_counts_dst,
    uint8_t* nz_rows_dst,
    float* nz_vals_dst,
    int& out_n_act,
    int& out_n_nz) noexcept {
    // Fast path for r_cnt == 1: avoid 8 KB col_mask memset + second scan!
    if (r_cnt == 1) {
        int n_act = 0;
        if constexpr (InputBf16) {
            const bf16* h = static_cast<const bf16*>(h_base);
#if defined(__AVX2__)
            const __m256 zero = _mm256_setzero_ps();
            alignas(32) float tmp[8];
            for (int j = 0; j < Eh; j += 8) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h + j));
                const __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
                unsigned m = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_GT_OQ)));
                if (m) {
                    _mm256_store_ps(tmp, v);
                    do {
                        unsigned long bit = 0;
                        _BitScanForward(&bit, m);
                        active_cols_dst[n_act] = static_cast<uint16_t>(j + static_cast<int>(bit));
                        col_counts_dst[n_act] = 1u;
                        nz_rows_dst[n_act] = 0u;
                        nz_vals_dst[n_act] = 0.5f * tmp[bit];
                        ++n_act;
                        m &= (m - 1u);
                    } while (m);
                }
            }
#else
            for (int j = 0; j < Eh; ++j) {
                const float v = static_cast<float>(h[j]);
                if (v > 0.0f) {
                    active_cols_dst[n_act] = static_cast<uint16_t>(j);
                    col_counts_dst[n_act] = 1u;
                    nz_rows_dst[n_act] = 0u;
                    nz_vals_dst[n_act] = 0.5f * v;
                    ++n_act;
                }
            }
#endif
        } else {
            const float* h = static_cast<const float*>(h_base);
#if defined(__AVX2__)
            const __m256 zero = _mm256_setzero_ps();
            for (int j = 0; j < Eh; j += 8) {
                const __m256 v = _mm256_loadu_ps(h + j);
                unsigned m = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_GT_OQ)));
                while (m) {
                    unsigned long bit = 0;
                    _BitScanForward(&bit, m);
                    const int col = j + static_cast<int>(bit);
                    active_cols_dst[n_act] = static_cast<uint16_t>(col);
                    col_counts_dst[n_act] = 1u;
                    nz_rows_dst[n_act] = 0u;
                    nz_vals_dst[n_act] = 0.5f * h[col];
                    ++n_act;
                    m &= (m - 1u);
                }
            }
#else
            for (int j = 0; j < Eh; ++j) {
                if (h[j] > 0.0f) {
                    active_cols_dst[n_act] = static_cast<uint16_t>(j);
                    col_counts_dst[n_act] = 1u;
                    nz_rows_dst[n_act] = 0u;
                    nz_vals_dst[n_act] = 0.5f * h[j];
                    ++n_act;
                }
            }
#endif
        }
        out_n_act = n_act;
        out_n_nz = n_act;
        return;
    }

    // Small stack bitmask per column (4096 * 2 B = 8 KB; fallback vector if Eh > 8192).
    alignas(32) uint16_t mask_stack[8192];
    std::vector<uint16_t> mask_heap;
    uint16_t* col_mask = mask_stack;
    if (Eh <= 8192) {
        std::memset(mask_stack, 0, static_cast<size_t>(Eh) * sizeof(uint16_t));
    } else {
        mask_heap.assign(static_cast<size_t>(Eh), 0u);
        col_mask = mask_heap.data();
    }

    for (int r = 0; r < r_cnt; ++r) {
        const uint16_t bit_r = static_cast<uint16_t>(1u << r);
        if constexpr (InputBf16) {
            const bf16* h = static_cast<const bf16*>(h_base) + static_cast<size_t>(r) * Eh;
#if defined(__AVX2__)
            const __m256 zero = _mm256_setzero_ps();
            for (int j = 0; j < Eh; j += 8) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h + j));
                const __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
                unsigned m = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_GT_OQ)));
                while (m) {
                    unsigned long bit = 0;
                    _BitScanForward(&bit, m);
                    col_mask[j + static_cast<int>(bit)] |= bit_r;
                    m &= (m - 1u);
                }
            }
#else
            for (int j = 0; j < Eh; ++j) {
                if (static_cast<float>(h[j]) > 0.0f) col_mask[j] |= bit_r;
            }
#endif
        } else {
            const float* h = static_cast<const float*>(h_base) + static_cast<size_t>(r) * Eh;
#if defined(__AVX2__)
            const __m256 zero = _mm256_setzero_ps();
            for (int j = 0; j < Eh; j += 8) {
                const __m256 v = _mm256_loadu_ps(h + j);
                unsigned m = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_GT_OQ)));
                while (m) {
                    unsigned long bit = 0;
                    _BitScanForward(&bit, m);
                    col_mask[j + static_cast<int>(bit)] |= bit_r;
                    m &= (m - 1u);
                }
            }
#else
            for (int j = 0; j < Eh; ++j) {
                if (h[j] > 0.0f) col_mask[j] |= bit_r;
            }
#endif
        }
    }

    int n_act = 0;
    int n_nz = 0;
    auto emit_col = [&](int j, unsigned m) {
        active_cols_dst[n_act] = static_cast<uint16_t>(j);
        uint8_t rc = 0;
        while (m) {
            unsigned long r = 0;
#if defined(_MSC_VER)
            _BitScanForward(&r, m);
#else
            r = static_cast<unsigned long>(__builtin_ctz(m));
#endif
            float val = 0.0f;
            if constexpr (InputBf16) {
                const uint16_t u16 = reinterpret_cast<const uint16_t*>(h_base)[static_cast<size_t>(r) * Eh + j];
                const uint32_t u32 = static_cast<uint32_t>(u16) << 16;
                std::memcpy(&val, &u32, sizeof(float));
            } else {
                val = static_cast<const float*>(h_base)[static_cast<size_t>(r) * Eh + j];
            }
            nz_rows_dst[n_nz] = static_cast<uint8_t>(r);
            nz_vals_dst[n_nz] = 0.5f * val;
            ++n_nz;
            ++rc;
            m &= (m - 1u);
        }
        col_counts_dst[n_act++] = rc;
    };
#if defined(__AVX2__)
    const __m256i z256 = _mm256_setzero_si256();
    int j = 0;
    for (; j + 16 <= Eh; j += 16) {
        const __m256i mv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col_mask + j));
        const unsigned eq = static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(mv, z256)));
        unsigned nz_even = (~eq) & 0x55555555u;
        while (nz_even) {
            unsigned long bit = 0;
            _BitScanForward(&bit, nz_even);
            const int col = j + static_cast<int>(bit >> 1);
            emit_col(col, col_mask[col]);
            nz_even &= (nz_even - 1u);
        }
    }
    for (; j < Eh; ++j) {
        if (col_mask[j]) emit_col(j, col_mask[j]);
    }
#else
    for (int j = 0; j < Eh; ++j) {
        if (col_mask[j]) emit_col(j, col_mask[j]);
    }
#endif
    out_n_act = n_act;
    out_n_nz = n_nz;
}

inline void run_w2_col_grouped_tile(
    const uint8_t* w_base,
    const uint8_t* s_base,
    const uint16_t* active_cols,
    const uint8_t* col_counts,
    int n_act,
    const uint8_t* nz_rows,
    const float* nz_vals,
    float* out_base,
    int r_cnt,
    int L,
    int tile_idx) noexcept {
    const int l_begin = tile_idx * kGroupedW2TileL;
    const int l_end = std::min(L, l_begin + kGroupedW2TileL);
    const int l_len = l_end - l_begin;
    if (n_act == 0) {
        for (int r = 0; r < r_cnt; ++r) {
            std::memset(out_base + static_cast<size_t>(r) * L + l_begin, 0, static_cast<size_t>(l_len) * sizeof(float));
        }
        return;
    }
    const size_t w_col_stride = static_cast<size_t>(L) >> 1;
    const size_t w_off_l = static_cast<size_t>(l_begin) >> 1;
#if defined(__AVX2__)
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1Times2)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    alignas(32) float acc[kGroupedW2RowBlock][kGroupedW2TileL];
    alignas(32) float sc_buf[kGroupedW2TileL];
    for (int r = 0; r < r_cnt; ++r) {
        for (int off = 0; off < l_len; off += 8) {
            _mm256_store_ps(acc[r] + off, _mm256_setzero_ps());
        }
    }
    int cur_g = -1;
    int p = 0;
    for (int k = 0; k < n_act; ++k) {
        const int j = static_cast<int>(active_cols[k]);
        const int rc = static_cast<int>(col_counts[k]);
        if (k + 6 < n_act) {
            const int j_pf = static_cast<int>(active_cols[k + 6]);
            _mm_prefetch(reinterpret_cast<const char*>(
                w_base + static_cast<size_t>(j_pf) * w_col_stride + w_off_l), _MM_HINT_T0);
        }
        const int g = j >> 5;
        if (g != cur_g) {
            cur_g = g;
            const uint8_t* sp_g = s_base + static_cast<size_t>(g) * L + l_begin;
            for (int off = 0; off < l_len; off += 32) {
                decode_e8m0_32_f32_avx2(sp_g + off, sc_buf + off);
            }
        }
        const uint8_t* wp = w_base + static_cast<size_t>(j) * w_col_stride + w_off_l;
        int h_off = 0;
        for (; h_off + 64 <= l_len; h_off += 64) {
            const __m256i wa = decode_mxfp4_32_i8(wp + (h_off >> 1), lut256, mask0f);
            const __m256i wb = decode_mxfp4_32_i8(wp + ((h_off + 32) >> 1), lut256, mask0f);
            const __m128i a0 = _mm256_castsi256_si128(wa);
            const __m128i a1 = _mm256_extracti128_si256(wa, 1);
            const __m128i b0 = _mm256_castsi256_si128(wb);
            const __m128i b1 = _mm256_extracti128_si256(wb, 1);

            const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a0)), _mm256_load_ps(sc_buf + h_off + 0));
            const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a0, 8))), _mm256_load_ps(sc_buf + h_off + 8));
            const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a1)), _mm256_load_ps(sc_buf + h_off + 16));
            const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a1, 8))), _mm256_load_ps(sc_buf + h_off + 24));
            const __m256 w4 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0)), _mm256_load_ps(sc_buf + h_off + 32));
            const __m256 w5 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8))), _mm256_load_ps(sc_buf + h_off + 40));
            const __m256 w6 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1)), _mm256_load_ps(sc_buf + h_off + 48));
            const __m256 w7 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8))), _mm256_load_ps(sc_buf + h_off + 56));

            for (int u = 0; u < rc; ++u) {
                const int r = nz_rows[p + u];
                const __m256 hv = _mm256_set1_ps(nz_vals[p + u]);
                float* dst = acc[r] + h_off;
                _mm256_store_ps(dst + 0,  _mm256_fmadd_ps(w0, hv, _mm256_load_ps(dst + 0)));
                _mm256_store_ps(dst + 8,  _mm256_fmadd_ps(w1, hv, _mm256_load_ps(dst + 8)));
                _mm256_store_ps(dst + 16, _mm256_fmadd_ps(w2, hv, _mm256_load_ps(dst + 16)));
                _mm256_store_ps(dst + 24, _mm256_fmadd_ps(w3, hv, _mm256_load_ps(dst + 24)));
                _mm256_store_ps(dst + 32, _mm256_fmadd_ps(w4, hv, _mm256_load_ps(dst + 32)));
                _mm256_store_ps(dst + 40, _mm256_fmadd_ps(w5, hv, _mm256_load_ps(dst + 40)));
                _mm256_store_ps(dst + 48, _mm256_fmadd_ps(w6, hv, _mm256_load_ps(dst + 48)));
                _mm256_store_ps(dst + 56, _mm256_fmadd_ps(w7, hv, _mm256_load_ps(dst + 56)));
            }
        }
        for (; h_off < l_len; h_off += 32) {
            const __m256i wa = decode_mxfp4_32_i8(wp + (h_off >> 1), lut256, mask0f);
            const __m128i a0 = _mm256_castsi256_si128(wa);
            const __m128i a1 = _mm256_extracti128_si256(wa, 1);
            const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a0)), _mm256_load_ps(sc_buf + h_off + 0));
            const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a0, 8))), _mm256_load_ps(sc_buf + h_off + 8));
            const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a1)), _mm256_load_ps(sc_buf + h_off + 16));
            const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a1, 8))), _mm256_load_ps(sc_buf + h_off + 24));
            for (int u = 0; u < rc; ++u) {
                const int r = nz_rows[p + u];
                const __m256 hv = _mm256_set1_ps(nz_vals[p + u]);
                float* dst = acc[r] + h_off;
                _mm256_store_ps(dst + 0,  _mm256_fmadd_ps(w0, hv, _mm256_load_ps(dst + 0)));
                _mm256_store_ps(dst + 8,  _mm256_fmadd_ps(w1, hv, _mm256_load_ps(dst + 8)));
                _mm256_store_ps(dst + 16, _mm256_fmadd_ps(w2, hv, _mm256_load_ps(dst + 16)));
                _mm256_store_ps(dst + 24, _mm256_fmadd_ps(w3, hv, _mm256_load_ps(dst + 24)));
            }
        }
        p += rc;
    }
    for (int r = 0; r < r_cnt; ++r) {
        std::memcpy(out_base + static_cast<size_t>(r) * L + l_begin, acc[r], static_cast<size_t>(l_len) * sizeof(float));
    }
#else
    float acc[kGroupedW2RowBlock][kGroupedW2TileL];
    for (int r = 0; r < r_cnt; ++r) std::memset(acc[r], 0, static_cast<size_t>(l_len) * sizeof(float));
    int p = 0;
    for (int k = 0; k < n_act; ++k) {
        const int j = static_cast<int>(active_cols[k]);
        const int rc = static_cast<int>(col_counts[k]);
        const uint8_t* wp = w_base + static_cast<size_t>(j) * w_col_stride + w_off_l;
        const uint8_t* sp_g = s_base + static_cast<size_t>(j >> 5) * L + l_begin;
        for (int u = 0; u < rc; ++u) {
            const int r = nz_rows[p + u];
            const float hv = nz_vals[p + u] * 2.0f;
            for (int off = 0; off < l_len; off += 2) {
                const uint8_t b = wp[off >> 1];
                acc[r][off + 0] += hv * (kE2m1F32[b & 0x0Fu] * e8m0_to_f32(sp_g[off + 0]));
                acc[r][off + 1] += hv * (kE2m1F32[b >> 4]    * e8m0_to_f32(sp_g[off + 1]));
            }
        }
        p += rc;
    }
    for (int r = 0; r < r_cnt; ++r) {
        std::memcpy(out_base + static_cast<size_t>(r) * L + l_begin, acc[r], static_cast<size_t>(l_len) * sizeof(float));
    }
#endif
}

struct GroupedW2Scratch {
    std::vector<GroupedW2SparseChunk> chunks;
    std::vector<uint16_t> active_cols;
    std::vector<uint8_t> col_counts;
    std::vector<uint8_t> nz_rows;
    std::vector<float> nz_vals;

    void Ensure(int num_chunks, int total_rows, int Eh) {
        chunks.resize(static_cast<size_t>(num_chunks));
        active_cols.resize(static_cast<size_t>(num_chunks) * Eh);
        col_counts.resize(static_cast<size_t>(num_chunks) * Eh);
        nz_rows.resize(static_cast<size_t>(total_rows) * Eh);
        nz_vals.resize(static_cast<size_t>(total_rows) * Eh);
    }
};

inline void run_w2_col_tile(const uint8_t* w_base,
                            const uint8_t* s_base,
                            const uint16_t* nz_idx,
                            const float* nz_val_h,
                            int n_nz,
                            float* o_dst,
                            int L,
                            int tile_idx) noexcept {
    const int l_begin = tile_idx * kW2ColTileL;
    const int l_end = std::min(L, l_begin + kW2ColTileL);
    const int l_len = l_end - l_begin;
    if (n_nz == 0) {
        std::memset(o_dst + l_begin, 0, static_cast<size_t>(l_len) * sizeof(float));
        return;
    }
    const size_t w_col_stride = static_cast<size_t>(L) >> 1;
    const size_t w_off_l = static_cast<size_t>(l_begin) >> 1;
#if defined(__AVX2__)
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1Times2)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    alignas(32) float acc_buf[kW2ColTileL];
    alignas(32) float sc_buf[kW2ColTileL];
    for (int off = 0; off < l_len; off += 8) {
        _mm256_store_ps(acc_buf + off, _mm256_setzero_ps());
    }
    int cur_g = -1;
    for (int k = 0; k < n_nz; ++k) {
        const int j = static_cast<int>(nz_idx[k]);
        if (k + 8 < n_nz) {
            const int j_pf = static_cast<int>(nz_idx[k + 8]);
            const char* pf = reinterpret_cast<const char*>(w_base + static_cast<size_t>(j_pf) * w_col_stride + w_off_l);
            _mm_prefetch(pf, _MM_HINT_T0);
            if (l_len > 128) _mm_prefetch(pf + 64, _MM_HINT_T0);
        }
        const int g = j >> 5;
        if (g != cur_g) {
            cur_g = g;
            const uint8_t* sp_g = s_base + static_cast<size_t>(g) * L + l_begin;
            for (int off = 0; off < l_len; off += 32) {
                decode_e8m0_32_f32_avx2(sp_g + off, sc_buf + off);
            }
        }
        const __m256 h_half = _mm256_set1_ps(nz_val_h[k]);
        const uint8_t* wp = w_base + static_cast<size_t>(j) * w_col_stride + w_off_l;
        for (int off = 0; off < l_len; off += 32) {
            const __m256i w32 = decode_mxfp4_32_i8(wp + (off >> 1), lut256, mask0f);
            const __m128i lo128 = _mm256_castsi256_si128(w32);
            const __m128i hi128 = _mm256_extracti128_si256(w32, 1);

            const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
            const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
            const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
            const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));

            const __m256 s0 = _mm256_mul_ps(h_half, _mm256_load_ps(sc_buf + off + 0));
            const __m256 s1 = _mm256_mul_ps(h_half, _mm256_load_ps(sc_buf + off + 8));
            const __m256 s2 = _mm256_mul_ps(h_half, _mm256_load_ps(sc_buf + off + 16));
            const __m256 s3 = _mm256_mul_ps(h_half, _mm256_load_ps(sc_buf + off + 24));

            _mm256_store_ps(acc_buf + off + 0,  _mm256_fmadd_ps(w0, s0, _mm256_load_ps(acc_buf + off + 0)));
            _mm256_store_ps(acc_buf + off + 8,  _mm256_fmadd_ps(w1, s1, _mm256_load_ps(acc_buf + off + 8)));
            _mm256_store_ps(acc_buf + off + 16, _mm256_fmadd_ps(w2, s2, _mm256_load_ps(acc_buf + off + 16)));
            _mm256_store_ps(acc_buf + off + 24, _mm256_fmadd_ps(w3, s3, _mm256_load_ps(acc_buf + off + 24)));
        }
    }
    std::memcpy(o_dst + l_begin, acc_buf, static_cast<size_t>(l_len) * sizeof(float));
#else
    float acc_buf[kW2ColTileL];
    std::memset(acc_buf, 0, static_cast<size_t>(l_len) * sizeof(float));
    for (int k = 0; k < n_nz; ++k) {
        const int j = static_cast<int>(nz_idx[k]);
        const float hv = nz_val_h[k] * 2.0f;
        const uint8_t* wp = w_base + static_cast<size_t>(j) * w_col_stride + w_off_l;
        const uint8_t* sp_g = s_base + static_cast<size_t>(j >> 5) * L + l_begin;
        for (int off = 0; off < l_len; off += 2) {
            const uint8_t b = wp[off >> 1];
            acc_buf[off + 0] += hv * (kE2m1F32[b & 0x0Fu] * e8m0_to_f32(sp_g[off + 0]));
            acc_buf[off + 1] += hv * (kE2m1F32[b >> 4]    * e8m0_to_f32(sp_g[off + 1]));
        }
    }
    std::memcpy(o_dst + l_begin, acc_buf, static_cast<size_t>(l_len) * sizeof(float));
#endif
}

} // namespace

void transpose_mxfp4_w2_row_to_col(
    const uint8_t* src_w, const uint8_t* src_s,
    uint8_t* dst_w, uint8_t* dst_s,
    int L, int Eh) {
    if (!src_w || !src_s || !dst_w || !dst_s || L <= 0 || Eh <= 0 || (L % 32) != 0 || (Eh % 32) != 0) {
        throw std::invalid_argument("transpose_mxfp4_w2_row_to_col: invalid args");
    }
    transpose_mxfp4_nibbles_2d(src_w, dst_w, L, Eh);
    transpose_bytes_2d(src_s, dst_s, L, Eh / 32);
}

void transpose_mxfp4_w2_col_to_row(
    const uint8_t* src_w, const uint8_t* src_s,
    uint8_t* dst_w, uint8_t* dst_s,
    int L, int Eh) {
    if (!src_w || !src_s || !dst_w || !dst_s || L <= 0 || Eh <= 0 || (L % 32) != 0 || (Eh % 32) != 0) {
        throw std::invalid_argument("transpose_mxfp4_w2_col_to_row: invalid args");
    }
    transpose_mxfp4_nibbles_2d(src_w, dst_w, Eh, L);
    transpose_bytes_2d(src_s, dst_s, Eh / 32, L);
}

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
    const bool col_w2 = tasks[0].slot.w2_col_major;
    for (int i = 1; i < count; ++i) {
        if (tasks[i].slot.w2_col_major != col_w2) {
            throw std::invalid_argument("mxfp4_cpu_expert_batch_forward: mixed w2_col_major layouts in batch");
        }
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
    const int w2_tiles = col_w2
        ? ((L + kW2ColTileL - 1) / kW2ColTileL)
        : ((L + kW2TileRows - 1) / kW2TileRows);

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
            // When using column-sparse W2_col, keep exact FP32/BF16 h_f32 and skip u8 quantization!
            if (col_w2) {
                std::memcpy(s.h_f32.data() + static_cast<size_t>(e) * Eh + r_begin,
                            h_tile, static_cast<size_t>(r_end - r_begin) * sizeof(float));
            } else {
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
        }
#endif
    };

    auto finalize_h = [&](int e) {
        if (col_w2) {
            const float* hf = s.h_f32.data() + static_cast<size_t>(e) * Eh;
            uint16_t* nz_idx = s.h_nz_idx.data() + static_cast<size_t>(e) * Eh;
            float* nz_val_h = s.h_nz_val_half.data() + static_cast<size_t>(e) * Eh;
            int n_nz = 0;
#if defined(__AVX2__)
            const __m256 zero = _mm256_setzero_ps();
            for (int j = 0; j < Eh; j += 8) {
                const __m256 v = _mm256_loadu_ps(hf + j);
                unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_GT_OQ)));
                while (mask) {
                    unsigned bit = 0;
#if defined(_MSC_VER)
                    unsigned long idx = 0;
                    _BitScanForward(&idx, mask);
                    bit = static_cast<unsigned>(idx);
#else
                    bit = static_cast<unsigned>(__builtin_ctz(mask));
#endif
                    const int col = j + static_cast<int>(bit);
                    nz_idx[n_nz] = static_cast<uint16_t>(col);
                    nz_val_h[n_nz] = 0.5f * hf[col];
                    ++n_nz;
                    mask &= (mask - 1u);
                }
            }
#else
            for (int j = 0; j < Eh; ++j) {
                if (hf[j] > 0.0f) {
                    nz_idx[n_nz] = static_cast<uint16_t>(j);
                    nz_val_h[n_nz] = 0.5f * hf[j];
                    ++n_nz;
                }
            }
#endif
            s.h_n_active[static_cast<size_t>(e)] = n_nz;
            return;
        }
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

        if (col_w2) {
            run_w2_col_tile(
                w_base, s_base,
                s.h_nz_idx.data() + static_cast<size_t>(e) * Eh,
                s.h_nz_val_half.data() + static_cast<size_t>(e) * Eh,
                s.h_n_active[static_cast<size_t>(e)],
                o_dst, L, tile_idx);
            return;
        }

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

void mxfp4_cpu_grouped_expert_batch_forward(
    const Mxfp4CpuGroupedExpert* experts,
    int num_experts,
    const int* row_tokens,
    int total_rows,
    const bf16* x,
    int tokens,
    float* out,
    int L,
    int Eh,
    float clamp_scale,
    CpuTilePool* pool,
    bool exact_f32) {
    if (!experts || num_experts <= 0 || !row_tokens || total_rows <= 0 || !x || tokens <= 0 || !out) return;
    if (L <= 0 || Eh <= 0 || (L % 32) != 0 || (Eh % 32) != 0) {
        throw std::invalid_argument("mxfp4_cpu_grouped_expert_batch_forward: L and Eh must be positive multiples of 32");
    }

    struct GroupChunk {
        int exp_idx = 0;
        int row_start = 0;
        int mr = 0;
    };
    std::vector<GroupChunk> chunks;
    chunks.reserve(static_cast<size_t>(total_rows));
    std::vector<int> row_to_exp(static_cast<size_t>(total_rows), 0);
    for (int ei = 0; ei < num_experts; ++ei) {
        if (!experts[ei].slot.w2_col_major) {
            throw std::invalid_argument("mxfp4_cpu_grouped_expert_batch_forward: requires w2_col_major == true");
        }
        int cur = experts[ei].row_start;
        int rem = experts[ei].row_count;
        while (rem > 0) {
            const int mr = std::min(4, rem);
            chunks.push_back(GroupChunk{ei, cur, mr});
            for (int m = 0; m < mr; ++m) row_to_exp[static_cast<size_t>(cur + m)] = ei;
            cur += mr;
            rem -= mr;
        }
    }
    const int num_chunks = static_cast<int>(chunks.size());
    if (num_chunks <= 0) return;

    thread_local BatchScratch s_tls;
    BatchScratch* const sp = &s_tls;
    BatchScratch& s = *sp;
    s.EnsureGrouped(total_rows, num_chunks, tokens, L, Eh);

    const int gL = L / 32;
    const size_t w1_row_bytes = static_cast<size_t>(L) / 2;
    const size_t w1_s_bytes = static_cast<size_t>(gL);
#if !defined(__AVX2__)
    const bool use_f32 = true;
#else
    const bool use_f32 = exact_f32;
#endif
    for (int r = 0; r < total_rows; ++r) {
        const int tok = row_tokens[r];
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
    const int w1_tiles = (Eh + kW1TileRows - 1) / kW1TileRows;
    const float inv_clamp_scale = 1.0f / clamp_scale;

    auto run_chunk_w1_tile = [&, sp](int c_idx, int tile_idx) {
        const GroupChunk ch = chunks[static_cast<size_t>(c_idx)];
        const auto& exp = experts[static_cast<size_t>(ch.exp_idx)];
        const auto* w_base = reinterpret_cast<const uint8_t*>(exp.slot.w1_weight);
        const auto* s_base = exp.slot.w1_scales;
        const int r_begin = tile_idx * kW1TileRows;
        const int r_end = std::min(Eh, r_begin + kW1TileRows);
        const int tile_len = r_end - r_begin;

        if (use_f32) {
            for (int m = 0; m < ch.mr; ++m) {
                const int row_i = ch.row_start + m;
                const int tok = row_tokens[row_i];
                const float* act = sp->x_f32.data() + static_cast<size_t>(tok) * L;
                float* h_dst = sp->h_f32.data() + static_cast<size_t>(row_i) * Eh;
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
            return;
        }
#if defined(__AVX2__)
        if (ch.mr == 1) {
            const int row_i = ch.row_start;
            const int tok = row_tokens[row_i];
            const int8_t* aq = sp->x_q.data() + static_cast<size_t>(tok) * L;
            const uint8_t* aa = sp->x_abs.data() + static_cast<size_t>(tok) * L;
            const float* ash = sp->x_sc_half.data() + static_cast<size_t>(tok) * gL;
            alignas(32) float h_tile[kW1TileRows];
            int local = 0;
            int r = r_begin;
            for (; r + 8 <= r_end; r += 8, local += 8) {
                float out4a[4], out4b[4];
                mxfp4_q8_dot_rows4(w_base + static_cast<size_t>(r) * w1_row_bytes,
                                   s_base + static_cast<size_t>(r) * w1_s_bytes,
                                   w1_row_bytes, w1_s_bytes, aq, aa, ash, gL, out4a);
                mxfp4_q8_dot_rows4(w_base + static_cast<size_t>(r + 4) * w1_row_bytes,
                                   s_base + static_cast<size_t>(r + 4) * w1_s_bytes,
                                   w1_row_bytes, w1_s_bytes, aq, aa, ash, gL, out4b);
                const __m256 v8 = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_loadu_ps(out4a)), _mm_loadu_ps(out4b), 1);
                _mm256_store_ps(h_tile + local, clamped_relu2_8_ps(v8, clamp_scale, inv_clamp_scale));
            }
            for (; r + 4 <= r_end; r += 4, local += 4) {
                float out4[4];
                mxfp4_q8_dot_rows4(w_base + static_cast<size_t>(r) * w1_row_bytes,
                                   s_base + static_cast<size_t>(r) * w1_s_bytes,
                                   w1_row_bytes, w1_s_bytes, aq, aa, ash, gL, out4);
                for (int j = 0; j < 4; ++j) h_tile[local + j] = clamped_relu2_scalar(out4[j], clamp_scale);
            }
            for (; r < r_end; ++r, ++local) {
                h_tile[local] = clamped_relu2_scalar(
                    mxfp4_q8_dot_row1(w_base + static_cast<size_t>(r) * w1_row_bytes,
                                      s_base + static_cast<size_t>(r) * w1_s_bytes,
                                      aq, aa, ash, nullptr, 0, gL),
                    clamp_scale);
            }
            std::memcpy(sp->h_f32.data() + static_cast<size_t>(row_i) * Eh + r_begin,
                        h_tile, static_cast<size_t>(tile_len) * sizeof(float));
            return;
        }

        alignas(32) float h_raw[4][kW1TileRows];
        const int8_t* aq_ptrs[4]{};
        const uint8_t* aa_ptrs[4]{};
        const float* ash_ptrs[4]{};
        for (int m = 0; m < ch.mr; ++m) {
            const int tok = row_tokens[ch.row_start + m];
            aq_ptrs[m] = sp->x_q.data() + static_cast<size_t>(tok) * L;
            aa_ptrs[m] = sp->x_abs.data() + static_cast<size_t>(tok) * L;
            ash_ptrs[m] = sp->x_sc_half.data() + static_cast<size_t>(tok) * gL;
        }
        int local = 0;
        int r = r_begin;
        for (; r + 2 <= r_end; r += 2, local += 2) {
            if (ch.mr == 4) {
                float o[4][2];
                mxfp4_q8_dot_rows2_mr<4>(w_base + static_cast<size_t>(r) * w1_row_bytes,
                                         s_base + static_cast<size_t>(r) * w1_s_bytes,
                                         w1_row_bytes, w1_s_bytes, aq_ptrs, aa_ptrs, ash_ptrs, gL, o);
                for (int m = 0; m < 4; ++m) { h_raw[m][local] = o[m][0]; h_raw[m][local + 1] = o[m][1]; }
            } else if (ch.mr == 3) {
                float o[3][2];
                mxfp4_q8_dot_rows2_mr<3>(w_base + static_cast<size_t>(r) * w1_row_bytes,
                                         s_base + static_cast<size_t>(r) * w1_s_bytes,
                                         w1_row_bytes, w1_s_bytes, aq_ptrs, aa_ptrs, ash_ptrs, gL, o);
                for (int m = 0; m < 3; ++m) { h_raw[m][local] = o[m][0]; h_raw[m][local + 1] = o[m][1]; }
            } else {
                float o[2][2];
                mxfp4_q8_dot_rows2_mr<2>(w_base + static_cast<size_t>(r) * w1_row_bytes,
                                         s_base + static_cast<size_t>(r) * w1_s_bytes,
                                         w1_row_bytes, w1_s_bytes, aq_ptrs, aa_ptrs, ash_ptrs, gL, o);
                for (int m = 0; m < 2; ++m) { h_raw[m][local] = o[m][0]; h_raw[m][local + 1] = o[m][1]; }
            }
        }
        for (; r < r_end; ++r, ++local) {
            for (int m = 0; m < ch.mr; ++m) {
                h_raw[m][local] = mxfp4_q8_dot_row1(
                    w_base + static_cast<size_t>(r) * w1_row_bytes,
                    s_base + static_cast<size_t>(r) * w1_s_bytes,
                    aq_ptrs[m], aa_ptrs[m], ash_ptrs[m], nullptr, 0, gL);
            }
        }
        for (int m = 0; m < ch.mr; ++m) {
            float* dst = sp->h_f32.data() + static_cast<size_t>(ch.row_start + m) * Eh + r_begin;
            int off = 0;
            for (; off + 8 <= tile_len; off += 8) {
                _mm256_storeu_ps(dst + off, clamped_relu2_8_ps(_mm256_load_ps(h_raw[m] + off), clamp_scale, inv_clamp_scale));
            }
            for (; off < tile_len; ++off) dst[off] = clamped_relu2_scalar(h_raw[m][off], clamp_scale);
        }
#endif
    };

    // Run grouped W1 across CpuTilePool first, then grouped multi-row column-sparse W2_col!
    const int total_w1 = num_chunks * w1_tiles;
    if (!pool || total_w1 <= 2) {
        for (int c = 0; c < num_chunks; ++c) {
            for (int t = 0; t < w1_tiles; ++t) run_chunk_w1_tile(c, t);
        }
    } else {
        pool->ParallelFor(total_w1, [&, sp](int first, int last) {
            for (int unit = first; unit < last; ++unit) {
                const int c = unit / w1_tiles;
                const int rt = unit - c * w1_tiles;
                run_chunk_w1_tile(c, rt);
            }
        });
    }

    // Build up-to-16-row grouped W2_col chunks per expert so W2_col weights are loaded & decoded ONCE!
    thread_local GroupedW2Scratch gw2_tls;
    GroupedW2Scratch* const gsp = &gw2_tls;
    int num_w2_chunks = 0;
    for (int ei = 0; ei < num_experts; ++ei) {
        num_w2_chunks += (experts[ei].row_count + kGroupedW2RowBlock - 1) / kGroupedW2RowBlock;
    }
    gsp->Ensure(num_w2_chunks, total_rows, Eh);
    int w2c_idx = 0;
    for (int ei = 0; ei < num_experts; ++ei) {
        int cur = experts[ei].row_start;
        int rem = experts[ei].row_count;
        while (rem > 0) {
            const int rc = std::min(kGroupedW2RowBlock, rem);
            auto& ch = gsp->chunks[static_cast<size_t>(w2c_idx)];
            ch.w2_weight = reinterpret_cast<const uint8_t*>(experts[ei].slot.w2_weight);
            ch.w2_scales = experts[ei].slot.w2_scales;
            ch.out_base = out + static_cast<size_t>(cur) * L;
            ch.r_cnt = rc;
            ch.col_start = w2c_idx * Eh;
            ch.nz_start = cur * Eh;
            ch.n_act = 0;
            ++w2c_idx;
            cur += rc;
            rem -= rc;
        }
    }
    auto scan_w2_chunk = [&, sp, gsp](int ci) {
        auto& ch = gsp->chunks[static_cast<size_t>(ci)];
        const int row0 = ch.nz_start / Eh;
        int n_act = 0, n_nz = 0;
        build_grouped_w2_chunk_sparse<false>(
            sp->h_f32.data() + static_cast<size_t>(row0) * Eh,
            ch.r_cnt, Eh,
            gsp->active_cols.data() + ch.col_start,
            gsp->col_counts.data() + ch.col_start,
            gsp->nz_rows.data() + ch.nz_start,
            gsp->nz_vals.data() + ch.nz_start,
            n_act, n_nz);
        ch.n_act = n_act;
    };
    if (pool && num_w2_chunks > 4) {
        pool->ParallelFor(num_w2_chunks, [&](int first, int last) {
            for (int ci = first; ci < last; ++ci) scan_w2_chunk(ci);
        });
    } else {
        for (int ci = 0; ci < num_w2_chunks; ++ci) scan_w2_chunk(ci);
    }

    const int gw2_tiles = (L + kGroupedW2TileL - 1) / kGroupedW2TileL;
    const int total_w2 = num_w2_chunks * gw2_tiles;
    auto run_gw2 = [gsp, L, gw2_tiles](int unit) {
        const int ci = unit / gw2_tiles;
        const int ti = unit - ci * gw2_tiles;
        const auto& ch = gsp->chunks[static_cast<size_t>(ci)];
        run_w2_col_grouped_tile(
            ch.w2_weight, ch.w2_scales,
            gsp->active_cols.data() + ch.col_start,
            gsp->col_counts.data() + ch.col_start,
            ch.n_act,
            gsp->nz_rows.data() + ch.nz_start,
            gsp->nz_vals.data() + ch.nz_start,
            ch.out_base, ch.r_cnt, L, ti);
    };
    if (!pool || total_w2 <= 2) {
        for (int u = 0; u < total_w2; ++u) run_gw2(u);
    } else {
        pool->ParallelFor(total_w2, [&](int first, int last) {
            for (int u = first; u < last; ++u) run_gw2(u);
        });
    }
}

void mxfp4_cpu_grouped_w2_col_batch_forward(
    const Mxfp4CpuGroupedW2Expert* experts,
    int num_experts,
    int L,
    int Eh,
    CpuTilePool* pool) {
    if (!experts || num_experts <= 0) return;
    if (L <= 0 || Eh <= 0 || (L % 32) != 0 || (Eh % 32) != 0) {
        throw std::invalid_argument("mxfp4_cpu_grouped_w2_col_batch_forward: L and Eh must be positive multiples of 32");
    }
    int total_rows = 0;
    int num_chunks = 0;
    for (int ei = 0; ei < num_experts; ++ei) {
        if (experts[ei].row_count <= 0) continue;
        total_rows += experts[ei].row_count;
        num_chunks += (experts[ei].row_count + kGroupedW2RowBlock - 1) / kGroupedW2RowBlock;
    }
    if (num_chunks <= 0) return;

    thread_local GroupedW2Scratch gw2_tls;
    GroupedW2Scratch* const gsp = &gw2_tls;
    gsp->Ensure(num_chunks, total_rows, Eh);
    std::vector<const bf16*> chunk_h_ptrs(static_cast<size_t>(num_chunks), nullptr);

    int ci = 0;
    int row_cursor = 0;
    for (int ei = 0; ei < num_experts; ++ei) {
        const auto& exp = experts[ei];
        int loc = 0;
        int rem = exp.row_count;
        while (rem > 0) {
            const int rc = std::min(kGroupedW2RowBlock, rem);
            auto& ch = gsp->chunks[static_cast<size_t>(ci)];
            ch.w2_weight = reinterpret_cast<const uint8_t*>(exp.w2_weight);
            ch.w2_scales = exp.w2_scales;
            ch.out_base = exp.out_ptr + static_cast<size_t>(loc) * L;
            ch.r_cnt = rc;
            ch.col_start = ci * Eh;
            ch.nz_start = row_cursor * Eh;
            ch.n_act = 0;
            chunk_h_ptrs[static_cast<size_t>(ci)] = exp.h_bf16 + static_cast<size_t>(loc) * Eh;
            ++ci;
            loc += rc;
            row_cursor += rc;
            rem -= rc;
        }
    }

    auto scan_chunk = [&, gsp](int c_idx) {
        auto& ch = gsp->chunks[static_cast<size_t>(c_idx)];
        int n_act = 0, n_nz = 0;
        build_grouped_w2_chunk_sparse<true>(
            chunk_h_ptrs[static_cast<size_t>(c_idx)],
            ch.r_cnt, Eh,
            gsp->active_cols.data() + ch.col_start,
            gsp->col_counts.data() + ch.col_start,
            gsp->nz_rows.data() + ch.nz_start,
            gsp->nz_vals.data() + ch.nz_start,
            n_act, n_nz);
        ch.n_act = n_act;
    };
    if (pool && num_chunks > 4) {
        pool->ParallelFor(num_chunks, [&](int first, int last) {
            for (int c_idx = first; c_idx < last; ++c_idx) scan_chunk(c_idx);
        });
    } else {
        for (int c_idx = 0; c_idx < num_chunks; ++c_idx) scan_chunk(c_idx);
    }

    const int gw2_tiles = (L + kGroupedW2TileL - 1) / kGroupedW2TileL;
    const int total_units = num_chunks * gw2_tiles;
    auto run_unit = [gsp, L, gw2_tiles](int unit) {
        const int c_idx = unit / gw2_tiles;
        const int t_idx = unit - c_idx * gw2_tiles;
        const auto& ch = gsp->chunks[static_cast<size_t>(c_idx)];
        run_w2_col_grouped_tile(
            ch.w2_weight, ch.w2_scales,
            gsp->active_cols.data() + ch.col_start,
            gsp->col_counts.data() + ch.col_start,
            ch.n_act,
            gsp->nz_rows.data() + ch.nz_start,
            gsp->nz_vals.data() + ch.nz_start,
            ch.out_base, ch.r_cnt, L, t_idx);
    };
    if (!pool || total_units <= 2) {
        for (int u = 0; u < total_units; ++u) run_unit(u);
    } else {
        pool->ParallelFor(total_units, [&](int first, int last) {
            for (int u = first; u < last; ++u) run_unit(u);
        });
    }
}

void mxfp4_cpu_w2_col_batch_forward(
    const Mxfp4CpuW2OnlyTask* tasks,
    int count,
    float* out,
    int L,
    int Eh,
    CpuTilePool* pool) {
    if (!tasks || count <= 0) return;
    if (L <= 0 || Eh <= 0 || (L % 32) != 0 || (Eh % 32) != 0) {
        throw std::invalid_argument("mxfp4_cpu_w2_col_batch_forward: L and Eh must be positive multiples of 32");
    }

    thread_local BatchScratch s_tls;
    BatchScratch* const sp = &s_tls;
    BatchScratch& s = *sp;
    s.EnsureW2Only(count, L, Eh);

    auto scan_one = [tasks, Eh, sp](int e) {
        const bf16* h = tasks[e].h_bf16;
        uint16_t* nz_idx = sp->h_nz_idx.data() + static_cast<size_t>(e) * Eh;
        float* nz_val_h = sp->h_nz_val_half.data() + static_cast<size_t>(e) * Eh;
        int n_nz = 0;
        if (h) {
#if defined(__AVX2__)
            const __m256 zero = _mm256_setzero_ps();
            alignas(32) float tmp[8];
            for (int j = 0; j < Eh; j += 8) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h + j));
                const __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
                unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_GT_OQ)));
                if (mask) {
                    _mm256_store_ps(tmp, v);
                    do {
                        unsigned bit = 0;
#if defined(_MSC_VER)
                        unsigned long idx = 0;
                        _BitScanForward(&idx, mask);
                        bit = static_cast<unsigned>(idx);
#else
                        bit = static_cast<unsigned>(__builtin_ctz(mask));
#endif
                        nz_idx[n_nz] = static_cast<uint16_t>(j + static_cast<int>(bit));
                        nz_val_h[n_nz] = 0.5f * tmp[bit];
                        ++n_nz;
                        mask &= (mask - 1u);
                    } while (mask);
                }
            }
#else
            for (int j = 0; j < Eh; ++j) {
                const float v = static_cast<float>(h[j]);
                if (v > 0.0f) {
                    nz_idx[n_nz] = static_cast<uint16_t>(j);
                    nz_val_h[n_nz] = 0.5f * v;
                    ++n_nz;
                }
            }
#endif
        }
        sp->h_n_active[static_cast<size_t>(e)] = n_nz;
    };

    if (pool && count > 16) {
        pool->ParallelFor(count, [&](int first, int last) {
            for (int e = first; e < last; ++e) scan_one(e);
        });
    } else {
        for (int e = 0; e < count; ++e) scan_one(e);
    }

    const int w2_tiles = (L + kW2ColTileL - 1) / kW2ColTileL;
    const int total_units = count * w2_tiles;
    auto run_unit = [tasks, out, L, Eh, w2_tiles, sp](int unit) {
        const int e = unit / w2_tiles;
        const int tile_idx = unit - e * w2_tiles;
        const auto& task = tasks[e];
        float* o_dst = task.out_ptr ? task.out_ptr : (out + static_cast<size_t>(e) * L);
        if (!o_dst) return;
        run_w2_col_tile(
            reinterpret_cast<const uint8_t*>(task.w2_weight),
            task.w2_scales,
            sp->h_nz_idx.data() + static_cast<size_t>(e) * Eh,
            sp->h_nz_val_half.data() + static_cast<size_t>(e) * Eh,
            sp->h_n_active[static_cast<size_t>(e)],
            o_dst, L, tile_idx);
    };

    if (!pool || total_units <= 2) {
        for (int u = 0; u < total_units; ++u) run_unit(u);
        return;
    }
    pool->ParallelFor(total_units, [&](int first, int last) {
        for (int u = first; u < last; ++u) run_unit(u);
    });
}

} // namespace cpu
} // namespace ops
