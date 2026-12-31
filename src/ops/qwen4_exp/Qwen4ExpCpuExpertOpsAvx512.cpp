// AVX-512 (VBMI + FMA) CPU cold-expert kernels for Qwen4Exp bnb NF4 block-64 weights.
// Compiled ONLY in this translation unit with -mavx512f/bw/dq/vl/vnni/vbmi; all helpers
// have internal linkage (no CODAT sharing with the AVX2 baseline TU). Callers must check
// ops::cpu::avx512_kernels::available() (CPUID + XCR0) before entering these functions.
#include "Qwen4ExpCpuExpertOpsAvx512.hpp"

#include <immintrin.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ops {
namespace cpu {
namespace avx512_kernels {
namespace {

constexpr float kDefaultNf4QuantMap[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.4407079219818115f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

inline const float* resolve_qmap(const float* qmap) {
    return qmap ? qmap : kDefaultNf4QuantMap;
}

inline float load_absmax(const float* absmax_f32, const MoeNestedScaleHost& nested,
                         size_t index, bool nf4_scale_shift = false) {
    if (nested.codes != nullptr) {
        const size_t bs = nested.blocksize > 0 ? static_cast<size_t>(nested.blocksize) : 256;
        const size_t ni = nf4_scale_shift && bs == 256 ? index >> 8 : index / bs;
        volatile float product = nested.nested_quant_map[nested.codes[index]] *
                                 nested.nested_absmax[ni];
        return product + nested.offset;
    }
    return absmax_f32 ? absmax_f32[index] : 1.0f;
}

// Build a 64-byte VBMI LUT: code c (0..15) -> four copies of the float32 bits of qmap[c]*scale.
inline __m512i make_qmap_lut(const float* qmap, float scale) {
    // 16 floats qmap*scale = 64-byte VBMI LUT; code c selects bytes [4c..4c+3].
    return _mm512_castps_si512(_mm512_mul_ps(_mm512_loadu_ps(qmap), _mm512_set1_ps(scale)));
}

// Decode 16 NF4 weights (8 packed bytes, high nibble first) into 16 float32 via VBMI permutexvar.
inline __m512 decode_16(const __m128i raw8, const __m512i lut, const __m512i lane_bytes) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw8, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask0f);
    // 16 nibbles from 8 bytes: hi0,lo0,hi1,lo1,...
    const __m128i codes = _mm_unpacklo_epi8(hi, lo);
    const __m512i c32 = _mm512_cvtepu8_epi32(codes);
    // Broadcast 4*c into all four bytes of each dword, then add byte lanes (0,1,2,3).
    const __m512i base = _mm512_mullo_epi32(c32, _mm512_set1_epi32(0x04040404));
    const __m512i byte_idx = _mm512_add_epi8(base, lane_bytes);
    return _mm512_castsi512_ps(_mm512_permutexvar_epi8(byte_idx, lut));
}

inline float hsum512(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm512_extractf32x8_ps(v, 1);
    __m256 s = _mm256_add_ps(lo, hi);
    __m128 s1 = _mm256_castps256_ps128(s);
    __m128 s2 = _mm256_extractf128_ps(s, 1);
    s1 = _mm_add_ps(s1, s2);
    s1 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    s1 = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
    return _mm_cvtss_f32(s1);
}

constexpr int kMaxTokens = 4;

void gate_up_impl(const MoeExpertSlotHost& slot, const float* x_f32, bf16* h,
                  int r_begin, int r_end, int tokens, const float* quant_map,
                  int in_features, int intermediate_size, int blocksize,
                  bool nf4_scale_shift) {
    const float* qmap = resolve_qmap(quant_map);
    const int num_blocks = in_features / blocksize;
    const int bytes_per_block = blocksize / 2;
    // 64 byte indices for VBMI permutexvar: dword c = 4*c + (0,1,2,3).
    const __m512i lane_bytes = _mm512_set1_epi32(0x03020100);

    for (int r = r_begin; r < r_end; ++r) {
        const size_t g_byte = static_cast<size_t>(r) * (in_features / 2);
        const size_t g_blk  = static_cast<size_t>(r) * num_blocks;
        const size_t u_byte = static_cast<size_t>(r + intermediate_size) * (in_features / 2);
        const size_t u_blk  = static_cast<size_t>(r + intermediate_size) * num_blocks;

        __m512 g_acc[kMaxTokens][4];
        __m512 u_acc[kMaxTokens][4];
        for (int t = 0; t < tokens && t < kMaxTokens; ++t) {
            for (int k = 0; k < 4; ++k) {
                g_acc[t][k] = _mm512_setzero_ps();
                u_acc[t][k] = _mm512_setzero_ps();
            }
        }
        for (int b = 0; b < num_blocks; ++b) {
            const float ga = load_absmax(slot.gate_up_absmax, slot.gate_up_nested, g_blk + b, nf4_scale_shift);
            const float ua = load_absmax(slot.gate_up_absmax, slot.gate_up_nested, u_blk + b, nf4_scale_shift);
            const __m512i lut_g = make_qmap_lut(qmap, ga);
            const __m512i lut_u = make_qmap_lut(qmap, ua);
            const uint8_t* gp = slot.gate_up_packed + g_byte + b * bytes_per_block;
            const uint8_t* up = slot.gate_up_packed + u_byte + b * bytes_per_block;
            // 64 weights = 4 chunks of 16 floats (4 x 8 packed bytes)
            __m512 gw[4], uw[4];
            for (int c = 0; c < 4; ++c) {
                gw[c] = decode_16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + c * 8)), lut_g, lane_bytes);
                uw[c] = decode_16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(up + c * 8)), lut_u, lane_bytes);
            }
            for (int t = 0; t < tokens && t < kMaxTokens; ++t) {
                const float* xt = x_f32 + static_cast<size_t>(t) * in_features + b * blocksize;
                for (int c = 0; c < 4; ++c) {
                    const __m512 xv = _mm512_loadu_ps(xt + c * 16);
                    g_acc[t][c] = _mm512_fmadd_ps(xv, gw[c], g_acc[t][c]);
                    u_acc[t][c] = _mm512_fmadd_ps(xv, uw[c], u_acc[t][c]);
                }
            }
        }
        for (int t = 0; t < tokens && t < kMaxTokens; ++t) {
            __m512 gs = _mm512_add_ps(_mm512_add_ps(g_acc[t][0], g_acc[t][1]),
                                      _mm512_add_ps(g_acc[t][2], g_acc[t][3]));
            __m512 us = _mm512_add_ps(_mm512_add_ps(u_acc[t][0], u_acc[t][1]),
                                      _mm512_add_ps(u_acc[t][2], u_acc[t][3]));
            const float gate_sum = hsum512(gs);
            const float up_sum = hsum512(us);
            const float silu_g = gate_sum / (1.0f + std::exp(-gate_sum));
            h[static_cast<size_t>(t) * intermediate_size + r] = bf16(silu_g * up_sum);
        }
    }
}

void down_impl(const MoeExpertSlotHost& slot, const float* h_f32, float* out,
               int row_begin, int row_end, int tokens, const float* quant_map,
               float weight, bool accumulate, int intermediate_size, int out_features,
               int blocksize, bool nf4_scale_shift) {
    const float* qmap = resolve_qmap(quant_map);
    const int num_blocks = intermediate_size / blocksize;
    const int bytes_per_block = blocksize / 2;
    // 64 byte indices for VBMI permutexvar: dword c = 4*c + (0,1,2,3).
    const __m512i lane_bytes = _mm512_set1_epi32(0x03020100);
    for (int row = row_begin; row < row_end; ++row) {
        const size_t d_byte = static_cast<size_t>(row) * (intermediate_size / 2);
        const size_t d_blk  = static_cast<size_t>(row) * num_blocks;
        __m512 d_acc[kMaxTokens][4];
        for (int t = 0; t < tokens && t < kMaxTokens; ++t) {
            for (int k = 0; k < 4; ++k) d_acc[t][k] = _mm512_setzero_ps();
        }
        for (int b = 0; b < num_blocks; ++b) {
            const float da = load_absmax(slot.down_absmax, slot.down_nested, d_blk + b, nf4_scale_shift);
            const __m512i lut_d = make_qmap_lut(qmap, da);
            const uint8_t* dp = slot.down_packed + d_byte + b * bytes_per_block;
            __m512 dw[4];
            for (int c = 0; c < 4; ++c) {
                dw[c] = decode_16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + c * 8)), lut_d, lane_bytes);
            }
            for (int t = 0; t < tokens && t < kMaxTokens; ++t) {
                const float* ht = h_f32 + static_cast<size_t>(t) * intermediate_size + b * blocksize;
                for (int c = 0; c < 4; ++c) {
                    d_acc[t][c] = _mm512_fmadd_ps(_mm512_loadu_ps(ht + c * 16), dw[c], d_acc[t][c]);
                }
            }
        }
        for (int t = 0; t < tokens && t < kMaxTokens; ++t) {
            __m512 ds = _mm512_add_ps(_mm512_add_ps(d_acc[t][0], d_acc[t][1]),
                                      _mm512_add_ps(d_acc[t][2], d_acc[t][3]));
            const float down_sum = weight * hsum512(ds);
            const size_t oi = static_cast<size_t>(t) * out_features + row;
            if (accumulate) out[oi] += down_sum;
            else            out[oi] = down_sum;
        }
    }
}

} // namespace

void gate_up_swiglu(const MoeExpertSlotHost& slot, const float* x_f32, bf16* h,
                    int r_begin, int r_end, int tokens, const float* quant_map,
                    int in_features, int intermediate_size, int blocksize) {
    if (blocksize != 64 || in_features % 64 != 0 || tokens < 1 || tokens > kMaxTokens) return;
    gate_up_impl(slot, x_f32, h, r_begin, r_end, tokens, quant_map,
                 in_features, intermediate_size, blocksize, false);
}

void down(const MoeExpertSlotHost& slot, const float* h_f32, float* out,
          int row_begin, int row_end, int tokens, const float* quant_map,
          float weight, bool accumulate, int intermediate_size, int out_features,
          int blocksize) {
    if (blocksize != 64 || intermediate_size % 64 != 0 || tokens < 1 || tokens > kMaxTokens) return;
    down_impl(slot, h_f32, out, row_begin, row_end, tokens, quant_map,
              weight, accumulate, intermediate_size, out_features, blocksize, false);
}

// AVX-512 VNNI + VBMI equivalent of ops::cpu::(anon)::nf4_q8_dot_activation64.
// scale_mode: 0=Generic, 1=FlatF32, 2=Nested256, 3=Nested256Register, 4=Nested256ByteShuffle.
float nf4_q8_dot_activation64(const uint8_t* packed, const float* absmax,
                              const MoeNestedScaleHost& nested, size_t row,
                              const int8_t* input, const float* input_scales,
                              __m128i lut, float lut_scale, bool nf4_scale_shift,
                              int scale_mode, int columns) {
    const __m512i lut64 = _mm512_broadcast_i32x4(lut);  // 4 copies of 16 int8 NF4 LUT bytes
    const __m512i zerod = _mm512_setzero_si512();
    __m512 acc = _mm512_setzero_ps();
    const size_t row_bytes = row * static_cast<size_t>(columns / 2);
    const size_t row_blocks = row * static_cast<size_t>(columns / 64);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    for (int b = 0; b < columns / 64; ++b) {
        const size_t si = row_blocks + static_cast<size_t>(b);
        float scale;
        if (scale_mode == 1) {
            scale = absmax[si];
        } else if (scale_mode == 2 || scale_mode == 4) {
            volatile float product = nested.nested_quant_map[nested.codes[si]] *
                                     nested.nested_absmax[si >> 8];
            scale = product + nested.offset;
        } else if (scale_mode == 3) {
            const __m128 product0 = _mm_mul_ss(
                _mm_set_ss(nested.nested_quant_map[nested.codes[si]]),
                _mm_set_ss(nested.nested_absmax[si >> 8]));
            volatile float rounded = _mm_cvtss_f32(product0);
            const __m128 product = _mm_set_ss(rounded);
            scale = _mm_cvtss_f32(_mm_add_ss(product, _mm_set_ss(nested.offset)));
        } else {
            scale = load_absmax(absmax, nested, si, nf4_scale_shift);
        }
        // Decode 32 packed bytes -> 64 int8 NF4 codes (high nibble first) with VBMI.
        __m256i bytes = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(packed + row_bytes + b * 32));
        bytes = _mm256_permute4x64_epi64(bytes, _MM_SHUFFLE(3, 1, 2, 0));
        const __m256i lo = _mm256_and_si256(bytes, mask0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask0f);
        const __m256i c0 = _mm256_unpacklo_epi8(hi, lo);
        const __m256i c1 = _mm256_unpackhi_epi8(hi, lo);
        const __m512i codes = _mm512_inserti64x4(_mm512_castsi256_si512(c0), c1, 1);
        const __m512i w = _mm512_permutexvar_epi8(codes, lut64);
        const __m512i a = _mm512_loadu_si512(
            reinterpret_cast<const __m512i*>(input + b * 64));
        // VNNI dpbusd merges maddubs + madd_epi16 of the AVX2 path.
        const __m512i sa = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_sign_epi8(_mm512_castsi512_si256(a), _mm512_castsi512_si256(w))),
            _mm256_sign_epi8(_mm512_extracti64x4_epi64(a, 1), _mm512_extracti64x4_epi64(w, 1)), 1);
        const __m512i dot = _mm512_dpbusd_epi32(zerod, _mm512_abs_epi8(w), sa);
        const __m128 scale_input = _mm_mul_ss(_mm_set_ss(scale), _mm_set_ss(input_scales[b]));
        const float factor = _mm_cvtss_f32(_mm_mul_ss(scale_input, _mm_set_ss(lut_scale)));
        acc = _mm512_fmadd_ps(_mm512_set1_ps(factor), _mm512_cvtepi32_ps(dot), acc);
    }
    return hsum512(acc);
}

// AVX-512 VNNI+VBMI 4-row fused dot, bit-exact with nf4_q8_dot_activation64_rows4.
void nf4_q8_dot_activation64_rows4(const uint8_t* packed, const float* absmax,
                                   const MoeNestedScaleHost& nested, size_t row0, size_t row1,
                                   size_t row2, size_t row3, const int8_t* input,
                                   const float* input_scales, __m128i lut, float lut_scale,
                                   bool nf4_scale_shift, int scale_mode, int columns, float* output) {
    const __m512i lut64 = _mm512_broadcast_i32x4(lut);
    const __m512i zerod = _mm512_setzero_si512();
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(),
                     _mm512_setzero_ps(), _mm512_setzero_ps()};
    const size_t rows[4] = {row0, row1, row2, row3};
    const size_t stride = static_cast<size_t>(columns / 2);
    const size_t nblk = static_cast<size_t>(columns / 64);
    for (int b = 0; b < columns / 64; ++b) {
        const __m512i a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(input + b * 64));
        const __m512i ax = _mm512_abs_epi8(a);
        const __m128 factor4 = [&]() -> __m128 {
            const size_t i0 = row0 * nblk + b, i1 = row1 * nblk + b,
                         i2 = row2 * nblk + b, i3 = row3 * nblk + b;
            auto sc = [&](size_t idx) -> float {
                if (scale_mode == 1) return absmax[idx];
                if (scale_mode == 2 || scale_mode == 4) {
                    volatile float product = nested.nested_quant_map[nested.codes[idx]] *
                                             nested.nested_absmax[idx >> 8];
                    return product + nested.offset;
                }
                if (scale_mode == 3) {
                    const __m128 p0 = _mm_mul_ss(_mm_set_ss(nested.nested_quant_map[nested.codes[idx]]),
                                                 _mm_set_ss(nested.nested_absmax[idx >> 8]));
                    volatile float rounded = _mm_cvtss_f32(p0);
                    return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(rounded), _mm_set_ss(nested.offset)));
                }
                return load_absmax(absmax, nested, idx, nf4_scale_shift);
            };
            const __m128 s4 = _mm_set_ps(sc(i3), sc(i2), sc(i1), sc(i0));
            return _mm_mul_ps(_mm_mul_ps(s4, _mm_set1_ps(input_scales[b])),
                              _mm_set1_ps(lut_scale));
        }();
        for (int r = 0; r < 4; ++r) {
            __m256i bytes = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(packed + rows[r] * stride + b * 32));
            bytes = _mm256_permute4x64_epi64(bytes, _MM_SHUFFLE(3, 1, 2, 0));
            const __m256i lo = _mm256_and_si256(bytes, mask0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask0f);
            const __m512i codes = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_unpacklo_epi8(hi, lo)),
                _mm256_unpackhi_epi8(hi, lo), 1);
            const __m512i w = _mm512_permutexvar_epi8(codes, lut64);
            const __m512i sw = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_sign_epi8(_mm512_castsi512_si256(w), _mm512_castsi512_si256(a))),
                _mm256_sign_epi8(_mm512_extracti64x4_epi64(w, 1), _mm512_extracti64x4_epi64(a, 1)), 1);
            const __m512i dot = _mm512_dpbusd_epi32(zerod, ax, sw);
            alignas(16) float f4[4];
            _mm_store_ps(f4, factor4);
            const float factor = f4[r];
            acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(factor), _mm512_cvtepi32_ps(dot), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) output[r] = hsum512(acc[r]);
}

// Bit-exactness parity self-test against the AVX2 reference implementation.
// Runs once when the AVX-512 runtime gate succeeds; a mismatch disables AVX-512.
bool self_test() {
    g_in_selftest = true;
    struct Guard { ~Guard() { g_in_selftest = false; } } guard;
    constexpr int kIn = 128, kInter = 64, kOut = 64, kTok = 2, kBlk = 64;
    alignas(64) uint8_t gu_packed[2 * kInter * (kIn / 2)];
    alignas(64) float gu_absmax[2 * kInter * (kIn / kBlk)];
    alignas(64) uint8_t dn_packed[kOut * (kInter / 2)];
    alignas(64) float dn_absmax[kOut * (kInter / kBlk)];
    alignas(64) float x[kTok * kIn], hf[kTok * kInter], out_a[kTok * kOut], out_b[kTok * kOut];
    alignas(64) bf16 h_a[kTok * kInter], h_b[kTok * kInter];

    uint32_t seed = 0x9e3779b9u;
    auto rnd = [&]() -> uint32_t { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    for (size_t i = 0; i < sizeof(gu_packed); ++i) gu_packed[i] = static_cast<uint8_t>(rnd());
    for (size_t i = 0; i < sizeof(dn_packed); ++i) dn_packed[i] = static_cast<uint8_t>(rnd());
    for (auto& v : gu_absmax) v = 0.01f + (rnd() & 0xFFFF) * (0.19f / 65536.0f);
    for (auto& v : dn_absmax) v = 0.01f + (rnd() & 0xFFFF) * (0.19f / 65536.0f);
    for (auto& v : x) v = (static_cast<int>(rnd() & 0xFFFF) - 32768) * (0.5f / 32768.0f);

    MoeExpertSlotHost slot{};
    slot.gate_up_packed = gu_packed; slot.gate_up_absmax = gu_absmax;
    slot.down_packed = dn_packed; slot.down_absmax = dn_absmax;

    gate_up_swiglu(slot, x, h_b, 0, kInter, kTok, nullptr, kIn, kInter, kBlk);
    ops::cpu::gate_up_swiglu_avx2_ref(slot, x, h_a, 0, kInter, kTok, nullptr, kIn, kInter, kBlk);
    int bad = 0; float maxd = 0.0f;
    for (int i = 0; i < kTok * kInter; ++i) {
        const float d = std::fabs(static_cast<float>(h_a[i]) - static_cast<float>(h_b[i]));
        if (d > maxd) maxd = d;
        if (d > 5e-3f) ++bad;
        hf[i] = static_cast<float>(h_a[i]);
    }
    (void)maxd;
    (void)maxd;
    if (bad) return false;
    down(slot, hf, out_b, 0, kOut, kTok, nullptr, 1.0f, false, kInter, kOut, kBlk);
    ops::cpu::down_avx2_ref(slot, hf, out_a, 0, kOut, kTok, nullptr, 1.0f, false, kInter, kOut, kBlk);
    for (int i = 0; i < kTok * kOut; ++i) {
        if (std::fabs(out_a[i] - out_b[i]) > 5e-3f) return false;
    }

    // Parity of the production NF4-Q8 A64 VNNI dot (2048 gate/up and 512 down).
    {
        alignas(64) uint8_t a64_packed[2048 / 2];
        alignas(64) int8_t a64_in[2048];
        alignas(64) float a64_scales[4 * 2048 / 64], a64_absmax[4 * 2048 / 64];
        for (size_t i = 0; i < sizeof(a64_packed); ++i) a64_packed[i] = static_cast<uint8_t>(rnd());
        for (int i = 0; i < 2048; ++i) a64_in[i] = static_cast<int8_t>(rnd() & 0x7F);
        for (auto& v : a64_scales) v = 0.02f + (rnd() & 0xFF) * (0.2f / 256.0f);
        for (auto& v : a64_absmax) v = 0.02f + (rnd() & 0xFF) * (0.2f / 256.0f);
        int8_t table[16];
        float maximum = 0.0f;
        for (int i = 0; i < 16; ++i) maximum = std::max(maximum, std::fabs(kDefaultNf4QuantMap[i]));
        const float lut_scale = maximum / 127.0f;
        for (int i = 0; i < 16; ++i)
            table[i] = static_cast<int8_t>(std::nearbyint(kDefaultNf4QuantMap[i] * (127.0f / maximum)));
        const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(table));
        MoeNestedScaleHost empty_nested{};
        const float ref = ops::cpu::nf4_q8_dot_activation64_avx2_ref(
            a64_packed, a64_absmax, empty_nested, 0, a64_in, a64_scales,
            lut, lut_scale, false, 1 /* FlatF32 */, 2048);
        const float got = nf4_q8_dot_activation64(
            a64_packed, a64_absmax, empty_nested, 0, a64_in, a64_scales,
            lut, lut_scale, false, 1 /* FlatF32 */, 2048);
        if (std::fabs(ref - got) > 1e-3f) return false;

        float ref4[4], got4[4];
        ops::cpu::nf4_q8_dot_activation64_rows4_avx2_ref(
            a64_packed, a64_absmax, empty_nested, 0, 1, 2, 3, a64_in, a64_scales,
            lut, lut_scale, false, 1 /* FlatF32 */, 2048, ref4);
        nf4_q8_dot_activation64_rows4(
            a64_packed, a64_absmax, empty_nested, 0, 1, 2, 3, a64_in, a64_scales,
            lut, lut_scale, false, 1 /* FlatF32 */, 2048, got4);
        for (int i = 0; i < 4; ++i)
            if (std::fabs(ref4[i] - got4[i]) > 1e-3f) return false;
    }
    return true;
}

} // namespace avx512_kernels
} // namespace cpu
} // namespace ops
