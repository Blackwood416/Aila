#include "Qwen4ExpCpuExpertOps.hpp"
#include "Qwen4ExpCpuExpertOpsAvx512.hpp"
#include "base/Profiling.hpp"
#include "base/EnvUtils.hpp"
#include "ops/CpuTilePool.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <atomic>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>
#include <stdexcept>

#if defined(_MSC_VER)
#include <immintrin.h>
#else
#include <x86intrin.h>
#endif

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <tbb/task_group.h>
#if !defined(_MSC_VER) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

namespace ops {
namespace cpu {

// Runtime AVX-512 VBMI/FMA gate (modeled on Strata's cpu_avx512_ok): CPUID + XCR0 state.
// Kept in this AVX2 baseline TU so no AVX-512 instruction can appear in the gate.
bool avx512_runtime_ok() {
    // Opt-in: measured ~4% slower than AVX2 on i5-11400 + A770 (AVX-512 downclock,
    // ~20% cold-expert share). Enable explicitly with AILA_Q4E_USE_AVX512=1.
    const char* use = std::getenv("AILA_Q4E_USE_AVX512");
    if (use == nullptr || use[0] != '1') return false;
    if (const char* e = std::getenv("AILA_Q4E_FORCE_AVX2"); e != nullptr && e[0] == '1') return false;
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, static_cast<int>(leaf), static_cast<int>(sub));
        for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(x[i]);
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) return false;
    cpuid(1, 0);
    if (!((r[2] >> 27) & 1u)) return false;  // OSXSAVE
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
    if ((xcr0 & 0xE6u) != 0xE6u) return false;  // OS saves ZMM state
    cpuid(7, 0);
    const unsigned ebx = r[1], ecx = r[2];
    // AVX512F(16) BW(30) VL(31) DQ(17) VBMI(1) VNNI(11)
    return ((ebx >> 16) & 1u) && ((ebx >> 17) & 1u) && ((ebx >> 30) & 1u) &&
           ((ebx >> 31) & 1u) && ((ecx >> 1) & 1u) && ((ecx >> 11) & 1u);
#else
    return false;
#endif
}

static constexpr float kDefaultNf4QuantMap[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.4407079219818115f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

namespace {

inline const float* resolve_quant_map(const float* qmap) {
    return qmap ? qmap : kDefaultNf4QuantMap;
}

inline float load_host_absmax(const float* absmax_f32,
                              const MoeNestedScaleHost& nested,
                              size_t index, bool nf4_scale_shift = false) {
    if (nested.codes != nullptr) {
        const size_t bs = nested.blocksize > 0 ? static_cast<size_t>(nested.blocksize) : 256;
        const size_t nested_index = nf4_scale_shift && bs == 256 ? index >> 8 : index / bs;
        // Match GPU/fill two-step f32 rounding; contraction changes real scales.
        volatile float product = nested.nested_quant_map[nested.codes[index]] *
                                 nested.nested_absmax[nested_index];
        return product + nested.offset;
    }
    return absmax_f32 ? absmax_f32[index] : 1.0f;
}

inline void convert_bf16_to_f32(const bf16* src, float* dst, int count) {
#if defined(__AVX2__)
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256i f32_bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw16), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(f32_bits));
    }
    for (; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
#else
    for (int i = 0; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
#endif
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum128 = _mm_add_ps(lo, hi);
    sum128 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    sum128 = _mm_add_ss(sum128, _mm_shuffle_ps(sum128, sum128, 1));
    return _mm_cvtss_f32(sum128);
}

inline void unpack_nf4_16bytes_avx2(
    __m128i raw16,
    const float* qmap_scaled,
    __m256& w0, __m256& w1, __m256& w2, __m256& w3) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw16, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);

    const __m128i nibbles_lo = _mm_unpacklo_epi8(hi, lo);
    const __m128i nibbles_hi = _mm_unpackhi_epi8(hi, lo);

    const __m256i idx0 = _mm256_cvtepu8_epi32(nibbles_lo);
    const __m256i idx1 = _mm256_cvtepu8_epi32(_mm_srli_si128(nibbles_lo, 8));
    const __m256i idx2 = _mm256_cvtepu8_epi32(nibbles_hi);
    const __m256i idx3 = _mm256_cvtepu8_epi32(_mm_srli_si128(nibbles_hi, 8));

    w0 = _mm256_i32gather_ps(qmap_scaled, idx0, 4);
    w1 = _mm256_i32gather_ps(qmap_scaled, idx1, 4);
    w2 = _mm256_i32gather_ps(qmap_scaled, idx2, 4);
    w3 = _mm256_i32gather_ps(qmap_scaled, idx3, 4);
}
#endif

constexpr int kMaxStackTokens = 4;

} // namespace

namespace avx512_kernels {
thread_local bool g_in_selftest = false;
bool self_test();
bool available() {
    static const bool ok = [] {
        const bool gate = avx512_runtime_ok();
        if (!gate) return false;
        const bool pass = self_test();
        std::fprintf(stderr, "[Q4E CPU AVX512] runtime gate enabled (self_test=%s)\n", pass ? "PASS" : "FAIL");
        return pass;
    }();
    return ok;
}
} // namespace avx512_kernels

// =========================================================================
// Scalar Implementations
// =========================================================================

void cpu_expert_gate_up_swiglu_scalar(
    const MoeExpertSlotHost& slot,
    const bf16* x,
    bf16* h,
    int tokens,
    const float* quant_map,
    int in_features,
    int intermediate_size,
    int blocksize) {
    if (!slot.gate_up_packed || !x || !h) return;
    if (tokens <= 0 || in_features <= 0 || intermediate_size <= 0 || blocksize <= 0) return;

    const float* qmap = resolve_quant_map(quant_map);
    const int num_blocks = in_features / blocksize;
    const int bytes_per_block = blocksize / 2;

    for (int t = 0; t < tokens; ++t) {
        const bf16* x_tok = x + static_cast<size_t>(t) * in_features;
        bf16* h_tok = h + static_cast<size_t>(t) * intermediate_size;

        for (int r = 0; r < intermediate_size; ++r) {
            float gate_acc = 0.0f;
            float up_acc = 0.0f;
            const size_t gate_byte_base = static_cast<size_t>(r) * (in_features / 2);
            const size_t gate_block_base = static_cast<size_t>(r) * num_blocks;
            const size_t up_byte_base = static_cast<size_t>(r + intermediate_size) * (in_features / 2);
            const size_t up_block_base = static_cast<size_t>(r + intermediate_size) * num_blocks;

            for (int b = 0; b < num_blocks; ++b) {
                const float ga = load_host_absmax(slot.gate_up_absmax, slot.gate_up_nested, gate_block_base + b);
                const float ua = load_host_absmax(slot.gate_up_absmax, slot.gate_up_nested, up_block_base + b);
                const size_t block_byte_start = static_cast<size_t>(b) * bytes_per_block;

                for (int byte_i = 0; byte_i < bytes_per_block; ++byte_i) {
                    const size_t byte_idx = block_byte_start + byte_i;
                    const uint8_t gb = slot.gate_up_packed[gate_byte_base + byte_idx];
                    const uint8_t ub = slot.gate_up_packed[up_byte_base + byte_idx];
                    const size_t d = byte_idx * 2;
                    const float x0 = static_cast<float>(x_tok[d]);
                    const float x1 = static_cast<float>(x_tok[d + 1]);

                    gate_acc += x0 * (qmap[gb >> 4] * ga) + x1 * (qmap[gb & 0xF] * ga);
                    up_acc   += x0 * (qmap[ub >> 4] * ua) + x1 * (qmap[ub & 0xF] * ua);
                }
            }

            const float silu_g = gate_acc / (1.0f + std::exp(-gate_acc));
            h_tok[r] = bf16(silu_g * up_acc);
        }
    }
}

void cpu_expert_down_scalar(
    const MoeExpertSlotHost& slot,
    const bf16* h,
    float* out,
    int tokens,
    const float* quant_map,
    float weight,
    bool accumulate,
    int intermediate_size,
    int out_features,
    int blocksize) {
    if (!slot.down_packed || !h || !out) return;
    if (tokens <= 0 || intermediate_size <= 0 || out_features <= 0 || blocksize <= 0) return;
    if (accumulate && weight == 0.0f) return;
    if (!accumulate && weight == 0.0f) {
        std::memset(out, 0, static_cast<size_t>(tokens) * out_features * sizeof(float));
        return;
    }

    const float* qmap = resolve_quant_map(quant_map);
    const int num_blocks = intermediate_size / blocksize;
    const int bytes_per_block = blocksize / 2;

    for (int t = 0; t < tokens; ++t) {
        const bf16* h_tok = h + static_cast<size_t>(t) * intermediate_size;
        float* out_tok = out + static_cast<size_t>(t) * out_features;

        for (int row = 0; row < out_features; ++row) {
            float down_acc = 0.0f;
            const size_t byte_base = static_cast<size_t>(row) * (intermediate_size / 2);
            const size_t block_base = static_cast<size_t>(row) * num_blocks;

            for (int b = 0; b < num_blocks; ++b) {
                const float da = load_host_absmax(slot.down_absmax, slot.down_nested, block_base + b);
                const size_t block_byte_start = static_cast<size_t>(b) * bytes_per_block;

                for (int byte_i = 0; byte_i < bytes_per_block; ++byte_i) {
                    const size_t byte_idx = block_byte_start + byte_i;
                    const uint8_t db = slot.down_packed[byte_base + byte_idx];
                    const size_t d = byte_idx * 2;
                    const float h0 = static_cast<float>(h_tok[d]);
                    const float h1 = static_cast<float>(h_tok[d + 1]);

                    down_acc += h0 * (qmap[db >> 4] * da) + h1 * (qmap[db & 0xF] * da);
                }
            }

            if (accumulate) {
                out_tok[row] += weight * down_acc;
            } else {
                out_tok[row] = weight * down_acc;
            }
        }
    }
}

void cpu_expert_forward_scalar(
    const MoeExpertSlotHost& slot,
    const bf16* x,
    float* out,
    int tokens,
    bf16* scratch_h,
    const float* quant_map,
    float weight,
    bool accumulate,
    int in_features,
    int intermediate_size,
    int out_features,
    int blocksize) {
    if (!slot.gate_up_packed || !slot.down_packed || !x || !out) return;
    if (tokens <= 0 || in_features <= 0 || intermediate_size <= 0 || out_features <= 0 || blocksize <= 0) return;
    if (accumulate && weight == 0.0f) return;

    alignas(64) bf16 local_h_stack[kMaxStackTokens * kIntermediateDim];
    std::vector<bf16> local_h_heap;
    bf16* effective_h = scratch_h;
    if (!effective_h) {
        if (tokens <= kMaxStackTokens && intermediate_size <= kIntermediateDim) {
            effective_h = local_h_stack;
        } else {
            local_h_heap.resize(static_cast<size_t>(tokens) * intermediate_size);
            effective_h = local_h_heap.data();
        }
    }

    cpu_expert_gate_up_swiglu_scalar(slot, x, effective_h, tokens, quant_map,
                                     in_features, intermediate_size, blocksize);
    cpu_expert_down_scalar(slot, effective_h, out, tokens, quant_map,
                           weight, accumulate, intermediate_size, out_features, blocksize);
}

// =========================================================================
// AVX2 Implementations
// =========================================================================

#if defined(__AVX2__)

static float gpu_order_dot(const uint8_t* packed, const float* absmax,
                           const MoeNestedScaleHost& nested, size_t row,
                           const float* x, int columns, const float* qmap) {
    const __m256i byte_offsets = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i input_offsets = _mm256_setr_epi32(0, 8, 16, 24, 32, 40, 48, 56);
    __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int column = 0; column < columns; column += 128) {
        for (int half = 0; half < 2; ++half) {
            const int start = column + half * 64;
            const float scale = load_host_absmax(absmax, nested, row * (columns / 64) + start / 64);
            const auto raw = _mm256_i32gather_epi32(
                reinterpret_cast<const int*>(packed + row * (columns / 2) + start / 2), byte_offsets, 1);
            for (int j = 0; j < 8; ++j) {
                const int shift = (j / 2) * 8 + ((j & 1) ? 0 : 4);
                const auto codes = _mm256_and_si256(_mm256_srlv_epi32(raw, _mm256_set1_epi32(shift)), _mm256_set1_epi32(15));
                const auto w = _mm256_mul_ps(_mm256_i32gather_ps(qmap, codes, 4), _mm256_set1_ps(scale));
                const auto values = _mm256_i32gather_ps(x + start + j, input_offsets, 4);
                acc[half] = _mm256_fmadd_ps(values, w, acc[half]);
            }
        }
    }
    alignas(32) float parts[16];
    _mm256_store_ps(parts, acc[0]);
    _mm256_store_ps(parts + 8, acc[1]);
    volatile float sums[16];
    for (int i = 0; i < 16; ++i) sums[i] = parts[i];
    for (int stride = 8; stride; stride /= 2)
        for (int i = 0; i < stride; ++i) sums[i] = sums[i] + sums[i + stride];
    return sums[0];
}

static int lane_input_index(int column) {
    return (column / 64) * 64 + (column % 8) * 8 + (column % 64) / 8;
}

static float gpu_order_dot_prepared(const uint8_t* packed, const float* absmax,
                                   const MoeNestedScaleHost& nested, size_t row,
                                   const float* x, int columns, const float* qmap) {
    const auto qlo = _mm256_loadu_ps(qmap);
    const auto qhi = _mm256_loadu_ps(qmap + 8);
    __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int column = 0; column < columns; column += 128) {
        for (int half = 0; half < 2; ++half) {
            const int start = column + half * 64;
            const auto scale = _mm256_set1_ps(load_host_absmax(absmax, nested, row * (columns / 64) + start / 64));
            const auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + row * (columns / 2) + start / 2));
            for (int j = 0; j < 8; ++j) {
                const int shift = (j / 2) * 8 + ((j & 1) ? 0 : 4);
                const auto codes = _mm256_and_si256(_mm256_srlv_epi32(raw, _mm256_set1_epi32(shift)), _mm256_set1_epi32(15));
                const auto low = _mm256_permutevar8x32_ps(qlo, codes);
                const auto high = _mm256_permutevar8x32_ps(qhi, codes);
                const auto values = _mm256_blendv_ps(low, high, _mm256_castsi256_ps(_mm256_slli_epi32(codes, 28)));
                const auto w = _mm256_mul_ps(values, scale);
                acc[half] = _mm256_fmadd_ps(_mm256_loadu_ps(x + start + j * 8), w, acc[half]);
            }
        }
    }
    // Same 16-lane reduction and rounding as the unprepared reference.
    alignas(32) float parts[16];
    _mm256_store_ps(parts, acc[0]);
    _mm256_store_ps(parts + 8, acc[1]);
    volatile float sums[16];
    for (int i = 0; i < 16; ++i) sums[i] = parts[i];
    for (int stride = 8; stride; stride /= 2)
        for (int i = 0; i < stride; ++i) sums[i] = sums[i] + sums[i + stride];
    return sums[0];
}

// Experimental CPU-only arithmetic. NF4 bytes/scales stay in their original
// layout; an int8 lookup and per-32 activation quantization replace FP32 dots.
// This borrows the integer-dot strategy used by Strata, with a separate NF4
// contract. It is not the GPU-order reference and requires model quality gates.
static void quantize_bf16_q8(const bf16* input, int columns, int8_t* codes, float* scales) {
    const auto abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int begin = 0; begin < columns; begin += 32) {
        __m256 values[4];
        auto maximum = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) {
            const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input + begin + i * 8));
            values[i] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
            maximum = _mm256_max_ps(maximum, _mm256_and_ps(values[i], abs_mask));
        }
        auto max4 = _mm_max_ps(_mm256_castps256_ps128(maximum), _mm256_extractf128_ps(maximum, 1));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(max4, _mm_movehdup_ps(max4)));
        scales[begin / 32] = amax / 127.0f;
        const auto inverse = _mm256_set1_ps(amax > 0.0f ? 127.0f / amax : 0.0f);
        __m256i q[4];
        for (int i = 0; i < 4; ++i) {
            // Fixed nearest-even rule, independent of the caller's MXCSR mode.
            const auto rounded = _mm256_round_ps(_mm256_mul_ps(values[i], inverse), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            q[i] = _mm256_cvttps_epi32(rounded);
            q[i] = _mm256_min_epi32(_mm256_max_epi32(q[i], _mm256_set1_epi32(-127)), _mm256_set1_epi32(127));
        }
        const auto q01 = _mm256_packs_epi32(q[0], q[1]);
        const auto q23 = _mm256_packs_epi32(q[2], q[3]);
        const auto packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(q01, q23),
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(codes + begin), packed);
    }
}

// A separate arithmetic contract: both halves share one activation scale.
// Keep the old per-32 quantizer unchanged for the H8 and bitwise candidates.
static void quantize_bf16_q8_activation64(const bf16* input, int columns, int8_t* codes, float* scales) {
    const auto abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int begin = 0; begin < columns; begin += 64) {
        __m256 values[8];
        auto maximum = _mm256_setzero_ps();
        for (int i = 0; i < 8; ++i) {
            const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input + begin + i * 8));
            values[i] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
            maximum = _mm256_max_ps(maximum, _mm256_and_ps(values[i], abs_mask));
        }
        auto max4 = _mm_max_ps(_mm256_castps256_ps128(maximum), _mm256_extractf128_ps(maximum, 1));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(max4, _mm_movehdup_ps(max4)));
        scales[begin / 64] = amax / 127.0f;
        const auto inverse = _mm256_set1_ps(amax > 0.0f ? 127.0f / amax : 0.0f);
        for (int half = 0; half < 2; ++half) {
            __m256i q[4];
            for (int i = 0; i < 4; ++i) {
                const auto rounded = _mm256_round_ps(_mm256_mul_ps(values[half * 4 + i], inverse),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                q[i] = _mm256_cvttps_epi32(rounded);
                q[i] = _mm256_min_epi32(_mm256_max_epi32(q[i], _mm256_set1_epi32(-127)), _mm256_set1_epi32(127));
            }
            const auto q01 = _mm256_packs_epi32(q[0], q[1]);
            const auto q23 = _mm256_packs_epi32(q[2], q[3]);
            const auto packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(q01, q23),
                _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(codes + begin + half * 32), packed);
        }
    }
}

static float nf4_q8_dot(const uint8_t* packed, const float* absmax,
                         const MoeNestedScaleHost& nested, size_t row,
                         const int8_t* input, const float* input_scales,
                         int columns, __m128i lut, float lut_scale, bool nf4_scale_shift) {
    const auto mask = _mm_set1_epi8(15);
    const auto ones = _mm256_set1_epi16(1);
    auto accumulator = _mm256_setzero_ps();
    for (int b = 0; b < columns / 64; ++b) {
        const float scale = load_host_absmax(absmax, nested, row * (columns / 64) + b, nf4_scale_shift);
        for (int half = 0; half < 2; ++half) {
            const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + row * (columns / 2) + b * 32 + half * 16));
            const auto high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
            const auto low = _mm_and_si128(bytes, mask);
            // BNB NF4 stores the earlier element in the high nibble.
            const auto w0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(high, low));
            const auto w1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(high, low));
            const auto weights = _mm256_set_m128i(w1, w0);
            const auto activation = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 64 + half * 32));
            // abs(weight)<=127 and activation excludes -128, so each adjacent
            // product pair fits int16 (2*127*127=32258): maddubs cannot saturate.
            const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(weights), _mm256_sign_epi8(activation, weights));
            const auto dot = _mm256_madd_epi16(pairs, ones);
            accumulator = _mm256_fmadd_ps(_mm256_set1_ps(scale * input_scales[b * 2 + half] * lut_scale),
                                          _mm256_cvtepi32_ps(dot), accumulator);
        }
    }
    return hsum256_ps(accumulator);
}

// One 32-byte read decodes all 64 NF4 weights. AVX2 byte unpack/shuffle work
// independently within 128-bit lanes, so the two decoded vectors initially
// contain [0..15,32..47] and [16..31,48..63]. Recombine those lanes into the
// original activation halves before performing H8's half0 then half1 FMA.
template <int Columns>
#if defined(_MSC_VER)
static __forceinline float nf4_q8_dot_block64(const uint8_t* packed, const float* absmax,
#else
static inline __attribute__((always_inline)) float nf4_q8_dot_block64(const uint8_t* packed, const float* absmax,
#endif
    const MoeNestedScaleHost& nested, size_t row, const int8_t* input,
    const float* input_scales, __m128i lut, float lut_scale, bool nf4_scale_shift) {
    static_assert(Columns > 0 && Columns % 64 == 0, "NF4Q8 block64 requires complete 64-weight blocks");
    const auto mask = _mm256_set1_epi8(15);
    const auto ones = _mm256_set1_epi16(1);
    const auto table = _mm256_broadcastsi128_si256(lut);
    auto accumulator = _mm256_setzero_ps();
    for (int b = 0; b < Columns / 64; ++b) {
        const float scale = load_host_absmax(absmax, nested, row * (Columns / 64) + b, nf4_scale_shift);
        const auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + row * (Columns / 2) + b * 32));
        const auto high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
        const auto low = _mm256_and_si256(bytes, mask);
        const auto wlo = _mm256_shuffle_epi8(table, _mm256_unpacklo_epi8(high, low));
        const auto whi = _mm256_shuffle_epi8(table, _mm256_unpackhi_epi8(high, low));
        const auto weights0 = _mm256_permute2x128_si256(wlo, whi, 0x20);
        const auto weights1 = _mm256_permute2x128_si256(wlo, whi, 0x31);
        const auto activation0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 64));
        const auto pairs0 = _mm256_maddubs_epi16(_mm256_abs_epi8(weights0), _mm256_sign_epi8(activation0, weights0));
        const auto dot0 = _mm256_madd_epi16(pairs0, ones);
        accumulator = _mm256_fmadd_ps(_mm256_set1_ps(scale * input_scales[b * 2] * lut_scale),
            _mm256_cvtepi32_ps(dot0), accumulator);
        const auto activation1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 64 + 32));
        const auto pairs1 = _mm256_maddubs_epi16(_mm256_abs_epi8(weights1), _mm256_sign_epi8(activation1, weights1));
        const auto dot1 = _mm256_madd_epi16(pairs1, ones);
        accumulator = _mm256_fmadd_ps(_mm256_set1_ps(scale * input_scales[b * 2 + 1] * lut_scale),
            _mm256_cvtepi32_ps(dot1), accumulator);
    }
    return hsum256_ps(accumulator);
}

// A64 source specialization is opt-in. Select once per tile, so the
// block loop has neither source-kind guards nor nested blocksize division.
enum class A64ScaleMode { Generic, FlatF32, Nested256, Nested256Register, Nested256ByteShuffle };

inline float a64_nested_scale_register(const MoeNestedScaleHost& nested, size_t index) {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    // Two scalar SSE operations retain the original separately rounded f32
    // multiply/add while avoiding volatile stack round trips in every block.
    auto product = _mm_mul_ss(
        _mm_set_ss(nested.nested_quant_map[nested.codes[index]]),
        _mm_set_ss(nested.nested_absmax[index >> 8]));
#if defined(__clang__)
    // Intrinsic mul/add can still contract after inlining despite local fp
    // pragmas. An opaque register value blocks FMA without stack traffic.
    __asm__("" : "+x"(product));
#else
    volatile float rounded = _mm_cvtss_f32(product);
    product = _mm_set_ss(rounded);
#endif
    return _mm_cvtss_f32(_mm_add_ss(product, _mm_set_ss(nested.offset)));
}

inline float a64_nested_scale_register_ptrs(const uint8_t* codes, const float* nested_absmax,
    const float* nested_quant_map, float offset, size_t index) {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    auto product = _mm_mul_ss(
        _mm_set_ss(nested_quant_map[codes[index]]),
        _mm_set_ss(nested_absmax[index >> 8]));
#if defined(__clang__)
    __asm__("" : "+x"(product));
#else
    volatile float rounded = _mm_cvtss_f32(product);
    product = _mm_set_ss(rounded);
#endif
    return _mm_cvtss_f32(_mm_add_ss(product, _mm_set_ss(offset)));
}

inline __m128 a64_nested_scale4_ptrs(const uint8_t* codes, const float* nested_absmax,
    const float* nested_quant_map, float offset,
    size_t idx0, size_t idx1, size_t idx2, size_t idx3) {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    const __m128 q = _mm_set_ps(
        nested_quant_map[codes[idx3]],
        nested_quant_map[codes[idx2]],
        nested_quant_map[codes[idx1]],
        nested_quant_map[codes[idx0]]);
    const __m128 a = _mm_set_ps(
        nested_absmax[idx3 >> 8],
        nested_absmax[idx2 >> 8],
        nested_absmax[idx1 >> 8],
        nested_absmax[idx0 >> 8]);
    __m128 product = _mm_mul_ps(q, a);
#if defined(__clang__)
    __asm__("" : "+x"(product));
#else
    volatile float r0 = _mm_cvtss_f32(product);
    (void)r0;
#endif
    return _mm_add_ps(product, _mm_set1_ps(offset));
}

inline A64ScaleMode a64_scale_mode(const float* absmax,
    const MoeNestedScaleHost& nested, bool nf4_scale_shift) {
    static const bool registerScale = aila::env::read_flag("AILA_Q4E_CPU_SCALE_REGISTER", true);
    if (nested.codes == nullptr && absmax != nullptr) return A64ScaleMode::FlatF32;
    if (nf4_scale_shift && nested.codes != nullptr && nested.blocksize == 256 &&
        nested.nested_absmax != nullptr && nested.nested_quant_map != nullptr)
        return registerScale ? A64ScaleMode::Nested256Register : A64ScaleMode::Nested256;
    return A64ScaleMode::Generic;
}

inline void mark_a64_specialize_enabled(A64ScaleMode mode) {
    // Report only a source-specialized tile that actually completed; generic
    // fallback alone must not claim the guarded inner loop was eliminated.
    if (mode == A64ScaleMode::Generic) return;
    static std::atomic<bool> reported{false};
    if (!reported.load(std::memory_order_relaxed) &&
        !reported.exchange(true, std::memory_order_relaxed))
        AILA_LOG_DEBUG("[Q4E A64SpecializeEnabled] source=%s",
            mode == A64ScaleMode::FlatF32 ? "flat_f32" : "nested256");
}

// Independent A64 approximation. Each lane merges two four-product integer
// sums before conversion and one FMA. 8*127*127=129032 fits int32; each
// maddubs pair is at most 32258, so signed saturation cannot occur.
template <int Columns, A64ScaleMode Mode = A64ScaleMode::Generic>
#if defined(_MSC_VER)
static __forceinline float nf4_q8_dot_activation64(const uint8_t* packed, const float* absmax,
#else
static inline __attribute__((always_inline)) float nf4_q8_dot_activation64(const uint8_t* packed, const float* absmax,
#endif
    const MoeNestedScaleHost& nested, size_t row, const int8_t* input,
    const float* input_scales, __m128i lut, float lut_scale, bool nf4_scale_shift) {
    static_assert(Columns > 0 && Columns % 64 == 0, "NF4Q8 A64 requires complete 64-weight blocks");
    if (!avx512_kernels::g_in_selftest && avx512_kernels::available()) {
        return avx512_kernels::nf4_q8_dot_activation64(packed, absmax, nested, row,
            input, input_scales, lut, lut_scale, nf4_scale_shift,
            static_cast<int>(Mode), Columns);
    }
    const auto mask = _mm256_set1_epi8(15);
    const auto ones = _mm256_set1_epi16(1);
    const auto table = _mm256_broadcastsi128_si256(lut);
    auto accumulator = _mm256_setzero_ps();
    for (int b = 0; b < Columns / 64; ++b) {
        const size_t scale_index = row * (Columns / 64) + b;
        float scale;
        if constexpr (Mode == A64ScaleMode::FlatF32) {
            scale = absmax[scale_index];
        } else if constexpr ((Mode == A64ScaleMode::Nested256 || Mode == A64ScaleMode::Nested256ByteShuffle)) {
            // Keep the original separately rounded f32 multiply then add.
            volatile float product = nested.nested_quant_map[nested.codes[scale_index]] *
                                     nested.nested_absmax[scale_index >> 8];
            scale = product + nested.offset;
        } else if constexpr (Mode == A64ScaleMode::Nested256Register) {
            scale = a64_nested_scale_register(nested, scale_index);
        } else {
            scale = load_host_absmax(absmax, nested, scale_index, nf4_scale_shift);
        }
        auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + row * (Columns / 2) + b * 32));
        // Reordering packed qwords makes unpacklo/unpackhi emit the ordered
        // weights directly for every Mode; the cross-lane merges were redundant.
        bytes = _mm256_permute4x64_epi64(bytes, _MM_SHUFFLE(3, 1, 2, 0));
        const auto high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
        const auto low = _mm256_and_si256(bytes, mask);
        const auto weights0 = _mm256_shuffle_epi8(table, _mm256_unpacklo_epi8(high, low));
        const auto weights1 = _mm256_shuffle_epi8(table, _mm256_unpackhi_epi8(high, low));
        const auto activation0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 64));
        const auto activation1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 64 + 32));
        const auto pairs0 = _mm256_maddubs_epi16(_mm256_abs_epi8(weights0), _mm256_sign_epi8(activation0, weights0));
        const auto pairs1 = _mm256_maddubs_epi16(_mm256_abs_epi8(weights1), _mm256_sign_epi8(activation1, weights1));
        const auto dot = _mm256_add_epi32(_mm256_madd_epi16(pairs0, ones), _mm256_madd_epi16(pairs1, ones));
        // Spell out left-associated FP32 multiplies; the scalar reference
        // checks this contract without relying on fast-math reassociation.
        const auto scale_input = _mm_mul_ss(_mm_set_ss(scale), _mm_set_ss(input_scales[b]));
        const float factor = _mm_cvtss_f32(_mm_mul_ss(scale_input, _mm_set_ss(lut_scale)));
        accumulator = _mm256_fmadd_ps(_mm256_set1_ps(factor), _mm256_cvtepi32_ps(dot), accumulator);
    }
    return hsum256_ps(accumulator);
}

template <int HiddenDim, int IntermediateDim, A64ScaleMode Mode>
static void nf4_q8_activation64_gate_tile(const MoeExpertSlotHost& slot,
    int begin, const int8_t* values, const float* scales, __m128i lut,
    float lut_scale, bool nf4_scale_shift, bf16* h) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (int row = begin; row < begin + 16; ++row) {
        const float gate = nf4_q8_dot_activation64<HiddenDim, Mode>(slot.gate_up_packed,
            slot.gate_up_absmax, slot.gate_up_nested, row, values, scales, lut, lut_scale, nf4_scale_shift);
        const float up = nf4_q8_dot_activation64<HiddenDim, Mode>(slot.gate_up_packed,
            slot.gate_up_absmax, slot.gate_up_nested, row + IntermediateDim,
            values, scales, lut, lut_scale, nf4_scale_shift);
        const float denominator = 1.0f + std::exp(-gate);
        const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
        h[row] = bf16(silu * up);
    }
}

template <int IntermediateDim, A64ScaleMode Mode>
static void nf4_q8_activation64_down_tile(const MoeExpertSlotHost& slot,
    int begin, const int8_t* values, const float* scales, __m128i lut,
    float lut_scale, bool nf4_scale_shift, float* out) {
    for (int row = begin; row < begin + 32; ++row)
        out[row] = nf4_q8_dot_activation64<IntermediateDim, Mode>(slot.down_packed,
            slot.down_absmax, slot.down_nested, row, values, scales, lut, lut_scale, nf4_scale_shift);
}

// A64 row2 shares only immutable activation loads. Independent accumulators
// keep each row's original increasing-block FMA and horizontal reduction.
template <int Columns, A64ScaleMode Mode>
#if defined(_MSC_VER)
static __forceinline void nf4_q8_dot_activation64_rows2(const uint8_t* packed, const float* absmax,
#else
static inline __attribute__((always_inline)) void nf4_q8_dot_activation64_rows2(const uint8_t* packed, const float* absmax,
#endif
    const MoeNestedScaleHost& nested, size_t row0, size_t row1, const int8_t* input,
    const float* input_scales, __m128i lut, float lut_scale, bool nf4_scale_shift, float* output) {
    static_assert(Columns > 0 && Columns % 64 == 0, "NF4Q8 A64 requires complete 64-weight blocks");
    const auto mask = _mm256_set1_epi8(15);
    const auto ones = _mm256_set1_epi16(1);
    const auto table = _mm256_broadcastsi128_si256(lut);
    auto accumulator0 = _mm256_setzero_ps();
    auto accumulator1 = _mm256_setzero_ps();
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (int b = 0; b < Columns / 64; ++b) {
        const auto activation0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 64));
        const auto activation1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 64 + 32));
        {
            const size_t scale_index = row0 * (Columns / 64) + b;
            float scale;
            if constexpr (Mode == A64ScaleMode::FlatF32) {
                scale = absmax[scale_index];
            } else if constexpr ((Mode == A64ScaleMode::Nested256 || Mode == A64ScaleMode::Nested256ByteShuffle)) {
                // Keep the original separately rounded f32 multiply then add.
                volatile float product = nested.nested_quant_map[nested.codes[scale_index]] *
                                         nested.nested_absmax[scale_index >> 8];
                scale = product + nested.offset;
            } else if constexpr (Mode == A64ScaleMode::Nested256Register) {
                scale = a64_nested_scale_register(nested, scale_index);
            } else {
                scale = load_host_absmax(absmax, nested, scale_index, nf4_scale_shift);
            }
            auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + row0 * (Columns / 2) + b * 32));
            bytes = _mm256_permute4x64_epi64(bytes, _MM_SHUFFLE(3, 1, 2, 0));
            const auto high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
            const auto low = _mm256_and_si256(bytes, mask);
            const auto weights0 = _mm256_shuffle_epi8(table, _mm256_unpacklo_epi8(high, low));
            const auto weights1 = _mm256_shuffle_epi8(table, _mm256_unpackhi_epi8(high, low));
            const auto pairs0 = _mm256_maddubs_epi16(_mm256_abs_epi8(weights0), _mm256_sign_epi8(activation0, weights0));
            const auto pairs1 = _mm256_maddubs_epi16(_mm256_abs_epi8(weights1), _mm256_sign_epi8(activation1, weights1));
            const auto dot = _mm256_add_epi32(_mm256_madd_epi16(pairs0, ones), _mm256_madd_epi16(pairs1, ones));
            // Spell out left-associated FP32 multiplies; the scalar reference
            // checks this contract without relying on fast-math reassociation.
            const auto scale_input = _mm_mul_ss(_mm_set_ss(scale), _mm_set_ss(input_scales[b]));
            const float factor = _mm_cvtss_f32(_mm_mul_ss(scale_input, _mm_set_ss(lut_scale)));
            accumulator0 = _mm256_fmadd_ps(_mm256_set1_ps(factor), _mm256_cvtepi32_ps(dot), accumulator0);
        }
        {
            const size_t scale_index = row1 * (Columns / 64) + b;
            float scale;
            if constexpr (Mode == A64ScaleMode::FlatF32) {
                scale = absmax[scale_index];
            } else if constexpr ((Mode == A64ScaleMode::Nested256 || Mode == A64ScaleMode::Nested256ByteShuffle)) {
                // Keep the original separately rounded f32 multiply then add.
                volatile float product = nested.nested_quant_map[nested.codes[scale_index]] *
                                         nested.nested_absmax[scale_index >> 8];
                scale = product + nested.offset;
            } else if constexpr (Mode == A64ScaleMode::Nested256Register) {
                scale = a64_nested_scale_register(nested, scale_index);
            } else {
                scale = load_host_absmax(absmax, nested, scale_index, nf4_scale_shift);
            }
            auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + row1 * (Columns / 2) + b * 32));
            bytes = _mm256_permute4x64_epi64(bytes, _MM_SHUFFLE(3, 1, 2, 0));
            const auto high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
            const auto low = _mm256_and_si256(bytes, mask);
            const auto weights0 = _mm256_shuffle_epi8(table, _mm256_unpacklo_epi8(high, low));
            const auto weights1 = _mm256_shuffle_epi8(table, _mm256_unpackhi_epi8(high, low));
            const auto pairs0 = _mm256_maddubs_epi16(_mm256_abs_epi8(weights0), _mm256_sign_epi8(activation0, weights0));
            const auto pairs1 = _mm256_maddubs_epi16(_mm256_abs_epi8(weights1), _mm256_sign_epi8(activation1, weights1));
            const auto dot = _mm256_add_epi32(_mm256_madd_epi16(pairs0, ones), _mm256_madd_epi16(pairs1, ones));
            // Spell out left-associated FP32 multiplies; the scalar reference
            // checks this contract without relying on fast-math reassociation.
            const auto scale_input = _mm_mul_ss(_mm_set_ss(scale), _mm_set_ss(input_scales[b]));
            const float factor = _mm_cvtss_f32(_mm_mul_ss(scale_input, _mm_set_ss(lut_scale)));
            accumulator1 = _mm256_fmadd_ps(_mm256_set1_ps(factor), _mm256_cvtepi32_ps(dot), accumulator1);
        }
    }
    output[0] = hsum256_ps(accumulator0);
    output[1] = hsum256_ps(accumulator1);
}

template <int Columns, A64ScaleMode Mode>
#if defined(_MSC_VER)
static __forceinline void nf4_q8_dot_activation64_rows4(const uint8_t* packed, const float* absmax,
#else
static inline __attribute__((always_inline)) void nf4_q8_dot_activation64_rows4(const uint8_t* packed, const float* absmax,
#endif
    const MoeNestedScaleHost& nested, size_t row0, size_t row1, size_t row2, size_t row3,
    const int8_t* input, const float* input_scales, __m128i lut, float lut_scale,
    bool nf4_scale_shift, float* output) {
    static_assert(Columns > 0 && Columns % 64 == 0, "NF4Q8 A64 requires complete 64-weight blocks");
    if (!avx512_kernels::g_in_selftest && avx512_kernels::available()) {
        avx512_kernels::nf4_q8_dot_activation64_rows4(packed, absmax, nested, row0, row1, row2, row3,
            input, input_scales, lut, lut_scale, nf4_scale_shift, static_cast<int>(Mode), Columns, output);
        return;
    }
    const auto mask = _mm256_set1_epi8(15);
    const auto ones = _mm256_set1_epi16(1);
    const auto table = _mm256_broadcastsi128_si256(lut);
    auto accumulator0 = _mm256_setzero_ps();
    auto accumulator1 = _mm256_setzero_ps();
    auto accumulator2 = _mm256_setzero_ps();
    auto accumulator3 = _mm256_setzero_ps();
    constexpr size_t stride = Columns / 2;
    // Hoisted nested scale pointers keep the per-block scale expression off the
    // struct reference, so step_row never reloads them inside the loop.
    [[maybe_unused]] const uint8_t* const codes = nested.codes;
    [[maybe_unused]] const float* const nested_absmax = nested.nested_absmax;
    [[maybe_unused]] const float* const nested_quant_map = nested.nested_quant_map;
    [[maybe_unused]] const float nested_offset = nested.offset;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (int b = 0; b < Columns / 64; ++b) {
        if ((b & 1) == 0 && b + 4 < Columns / 64) {
            _mm_prefetch(reinterpret_cast<const char*>(packed + row0 * stride + b * 32 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(packed + row1 * stride + b * 32 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(packed + row2 * stride + b * 32 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(packed + row3 * stride + b * 32 + 128), _MM_HINT_T0);
        }
        const auto activation0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 64));
        const auto activation1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 64 + 32));
        const auto ax0 = _mm256_abs_epi8(activation0);
        const auto ax1 = _mm256_abs_epi8(activation1);
        const auto in_scale_ps = _mm_set1_ps(input_scales[b]);
        const auto lut_scale_ps = _mm_set1_ps(lut_scale);
        const size_t idx0 = row0 * (Columns / 64) + b;
        const size_t idx1 = row1 * (Columns / 64) + b;
        const size_t idx2 = row2 * (Columns / 64) + b;
        const size_t idx3 = row3 * (Columns / 64) + b;
        __m128 scale4;
        if constexpr (Mode == A64ScaleMode::FlatF32) {
            scale4 = _mm_set_ps(absmax[idx3], absmax[idx2], absmax[idx1], absmax[idx0]);
        } else if constexpr (Mode == A64ScaleMode::Nested256 ||
                             Mode == A64ScaleMode::Nested256ByteShuffle ||
                             Mode == A64ScaleMode::Nested256Register) {
            scale4 = a64_nested_scale4_ptrs(codes, nested_absmax, nested_quant_map, nested_offset,
                                            idx0, idx1, idx2, idx3);
        } else {
            scale4 = _mm_set_ps(
                load_host_absmax(absmax, nested, idx3, nf4_scale_shift),
                load_host_absmax(absmax, nested, idx2, nf4_scale_shift),
                load_host_absmax(absmax, nested, idx1, nf4_scale_shift),
                load_host_absmax(absmax, nested, idx0, nf4_scale_shift));
        }
        const __m128 factor4 = _mm_mul_ps(_mm_mul_ps(scale4, in_scale_ps), lut_scale_ps);
        auto step_row = [&](size_t row, __m256 factor_v, __m256 acc) -> __m256 {
            auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + row * stride + b * 32));
            bytes = _mm256_permute4x64_epi64(bytes, _MM_SHUFFLE(3, 1, 2, 0));
            const auto high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
            const auto low = _mm256_and_si256(bytes, mask);
            const auto weights0 = _mm256_shuffle_epi8(table, _mm256_unpacklo_epi8(high, low));
            const auto weights1 = _mm256_shuffle_epi8(table, _mm256_unpackhi_epi8(high, low));
            const auto pairs0 = _mm256_maddubs_epi16(ax0, _mm256_sign_epi8(weights0, activation0));
            const auto pairs1 = _mm256_maddubs_epi16(ax1, _mm256_sign_epi8(weights1, activation1));
            const auto dot = _mm256_add_epi32(_mm256_madd_epi16(pairs0, ones), _mm256_madd_epi16(pairs1, ones));
            return _mm256_fmadd_ps(factor_v, _mm256_cvtepi32_ps(dot), acc);
        };
        accumulator0 = step_row(row0, _mm256_broadcastss_ps(factor4), accumulator0);
        accumulator1 = step_row(row1, _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(1, 1, 1, 1))), accumulator1);
        accumulator2 = step_row(row2, _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(2, 2, 2, 2))), accumulator2);
        accumulator3 = step_row(row3, _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(3, 3, 3, 3))), accumulator3);
    }
    output[0] = hsum256_ps(accumulator0);
    output[1] = hsum256_ps(accumulator1);
    output[2] = hsum256_ps(accumulator2);
    output[3] = hsum256_ps(accumulator3);
}

template <int Columns, A64ScaleMode Mode>
#if defined(_MSC_VER)
static __forceinline void nf4_q8_dot_activation64_rows2_pair(const uint8_t* packed, const float* absmax,
#else
static inline __attribute__((always_inline)) void nf4_q8_dot_activation64_rows2_pair(const uint8_t* packed, const float* absmax,
#endif
    const MoeNestedScaleHost& nested, size_t row0, size_t row1,
    const int8_t* input_a, const float* scales_a,
    const int8_t* input_b, const float* scales_b,
    __m128i lut, float lut_scale, bool nf4_scale_shift,
    float* output_a, float* output_b) {
    static_assert(Columns > 0 && Columns % 64 == 0, "NF4Q8 A64 requires complete 64-weight blocks");
    const auto mask = _mm256_set1_epi8(15);
    const auto ones = _mm256_set1_epi16(1);
    const auto table = _mm256_broadcastsi128_si256(lut);
    auto acc0_a = _mm256_setzero_ps();
    auto acc1_a = _mm256_setzero_ps();
    auto acc0_b = _mm256_setzero_ps();
    auto acc1_b = _mm256_setzero_ps();
    constexpr size_t stride = Columns / 2;
    [[maybe_unused]] const uint8_t* const codes = nested.codes;
    [[maybe_unused]] const float* const nested_absmax = nested.nested_absmax;
    [[maybe_unused]] const float* const nested_quant_map = nested.nested_quant_map;
    [[maybe_unused]] const float nested_offset = nested.offset;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (int b = 0; b < Columns / 64; ++b) {
        if ((b & 1) == 0 && b + 4 < Columns / 64) {
            _mm_prefetch(reinterpret_cast<const char*>(packed + row0 * stride + b * 32 + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(packed + row1 * stride + b * 32 + 128), _MM_HINT_T0);
        }
        const auto act0_a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input_a + b * 64));
        const auto act1_a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input_a + b * 64 + 32));
        const auto act0_b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input_b + b * 64));
        const auto act1_b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input_b + b * 64 + 32));
        const size_t idx0 = row0 * (Columns / 64) + b;
        const size_t idx1 = row1 * (Columns / 64) + b;
        __m128 scale4;
        if constexpr (Mode == A64ScaleMode::FlatF32) {
            scale4 = _mm_set_ps(absmax[idx1], absmax[idx0], absmax[idx1], absmax[idx0]);
        } else if constexpr (Mode == A64ScaleMode::Nested256 ||
                             Mode == A64ScaleMode::Nested256ByteShuffle ||
                             Mode == A64ScaleMode::Nested256Register) {
            scale4 = a64_nested_scale4_ptrs(codes, nested_absmax, nested_quant_map, nested_offset,
                                            idx0, idx1, idx0, idx1);
        } else {
            const float s0 = load_host_absmax(absmax, nested, idx0, nf4_scale_shift);
            const float s1 = load_host_absmax(absmax, nested, idx1, nf4_scale_shift);
            scale4 = _mm_set_ps(s1, s0, s1, s0);
        }
        const __m128 in_scales_ab = _mm_set_ps(scales_b[b], scales_b[b], scales_a[b], scales_a[b]);
        const __m128 factor4 = _mm_mul_ps(_mm_mul_ps(scale4, in_scales_ab), _mm_set1_ps(lut_scale));
        auto step_row = [&](size_t row, __m256 fa_v, __m256 fb_v, __m256& acc_a, __m256& acc_b) {
            auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + row * stride + b * 32));
            bytes = _mm256_permute4x64_epi64(bytes, _MM_SHUFFLE(3, 1, 2, 0));
            const auto high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
            const auto low = _mm256_and_si256(bytes, mask);
            const auto weights0 = _mm256_shuffle_epi8(table, _mm256_unpacklo_epi8(high, low));
            const auto weights1 = _mm256_shuffle_epi8(table, _mm256_unpackhi_epi8(high, low));
            const auto aw0 = _mm256_abs_epi8(weights0);
            const auto aw1 = _mm256_abs_epi8(weights1);
            {
                const auto pairs0 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(act0_a, weights0));
                const auto pairs1 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(act1_a, weights1));
                const auto dot = _mm256_add_epi32(_mm256_madd_epi16(pairs0, ones), _mm256_madd_epi16(pairs1, ones));
                acc_a = _mm256_fmadd_ps(fa_v, _mm256_cvtepi32_ps(dot), acc_a);
            }
            {
                const auto pairs0 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(act0_b, weights0));
                const auto pairs1 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(act1_b, weights1));
                const auto dot = _mm256_add_epi32(_mm256_madd_epi16(pairs0, ones), _mm256_madd_epi16(pairs1, ones));
                acc_b = _mm256_fmadd_ps(fb_v, _mm256_cvtepi32_ps(dot), acc_b);
            }
        };
        step_row(row0,
                 _mm256_broadcastss_ps(factor4),
                 _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(2, 2, 2, 2))),
                 acc0_a, acc0_b);
        step_row(row1,
                 _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(1, 1, 1, 1))),
                 _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(3, 3, 3, 3))),
                 acc1_a, acc1_b);
    }
    output_a[0] = hsum256_ps(acc0_a);
    output_a[1] = hsum256_ps(acc1_a);
    output_b[0] = hsum256_ps(acc0_b);
    output_b[1] = hsum256_ps(acc1_b);
}

inline void mark_a64_row2_enabled() {
    static std::atomic<bool> reported{false};
    if (!reported.load(std::memory_order_relaxed) &&
        !reported.exchange(true, std::memory_order_relaxed))
        AILA_LOG_DEBUG("[Q4E A64Row2Enabled] rows=2");
}

template <int HiddenDim, int IntermediateDim, A64ScaleMode Mode>
static void dispatch_a64_gate_tile_pair(const MoeExpertSlotHost& slot,
    int begin, const int8_t* values_a, const float* scales_a,
    const int8_t* values_b, const float* scales_b,
    __m128i lut, float lut_scale, bool nf4_scale_shift, bf16* h_a, bf16* h_b, int tile_rows = 16) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (int row = begin; row < begin + tile_rows; ++row) {
        float dots_a[2], dots_b[2];
        nf4_q8_dot_activation64_rows2_pair<HiddenDim, Mode>(slot.gate_up_packed,
            slot.gate_up_absmax, slot.gate_up_nested,
            row, row + IntermediateDim,
            values_a, scales_a, values_b, scales_b,
            lut, lut_scale, nf4_scale_shift, dots_a, dots_b);
        {
            const float gate = dots_a[0], up = dots_a[1];
            const float denominator = 1.0f + std::exp(-gate);
            const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
            h_a[row] = bf16(silu * up);
        }
        {
            const float gate = dots_b[0], up = dots_b[1];
            const float denominator = 1.0f + std::exp(-gate);
            const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
            h_b[row] = bf16(silu * up);
        }
    }
    mark_a64_row2_enabled();
}

template <int IntermediateDim, A64ScaleMode Mode>
static void dispatch_a64_down_tile_pair(const MoeExpertSlotHost& slot,
    int begin, const int8_t* values_a, const float* scales_a,
    const int8_t* values_b, const float* scales_b,
    __m128i lut, float lut_scale, bool nf4_scale_shift, float* out_a, float* out_b, int tile_rows = 32) {
    for (int row = begin; row < begin + tile_rows; row += 2) {
        nf4_q8_dot_activation64_rows2_pair<IntermediateDim, Mode>(slot.down_packed,
            slot.down_absmax, slot.down_nested, row, row + 1,
            values_a, scales_a, values_b, scales_b,
            lut, lut_scale, nf4_scale_shift, out_a + row, out_b + row);
    }
    mark_a64_row2_enabled();
}

template <int HiddenDim, int IntermediateDim, A64ScaleMode Mode>
static void dispatch_a64_gate_tile(const MoeExpertSlotHost& slot,
    int begin, const int8_t* values, const float* scales, __m128i lut,
    float lut_scale, bool nf4_scale_shift, bf16* h, bool row2) {
    if (!row2) {
        nf4_q8_activation64_gate_tile<HiddenDim, IntermediateDim, Mode>(slot, begin, values, scales,
            lut, lut_scale, nf4_scale_shift, h);
        return;
    }
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (int row = begin; row < begin + 16; row += 2) {
        float dots[4];
        nf4_q8_dot_activation64_rows4<HiddenDim, Mode>(slot.gate_up_packed,
            slot.gate_up_absmax, slot.gate_up_nested,
            row, row + IntermediateDim,
            row + 1, row + 1 + IntermediateDim,
            values, scales, lut, lut_scale, nf4_scale_shift, dots);
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
        for (int r = 0; r < 2; ++r) {
            const float gate = dots[r * 2], up = dots[r * 2 + 1];
            const float denominator = 1.0f + std::exp(-gate);
            const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
            h[row + r] = bf16(silu * up);
        }
    }
    mark_a64_row2_enabled();
}

template <int IntermediateDim, A64ScaleMode Mode>
static void dispatch_a64_down_tile(const MoeExpertSlotHost& slot,
    int begin, const int8_t* values, const float* scales, __m128i lut,
    float lut_scale, bool nf4_scale_shift, float* out, bool row2) {
    if (!row2) {
        nf4_q8_activation64_down_tile<IntermediateDim, Mode>(slot, begin, values, scales,
            lut, lut_scale, nf4_scale_shift, out);
        return;
    }
    for (int row = begin; row < begin + 32; row += 4)
        nf4_q8_dot_activation64_rows4<IntermediateDim, Mode>(slot.down_packed,
            slot.down_absmax, slot.down_nested,
            row, row + 1, row + 2, row + 3,
            values, scales, lut, lut_scale, nf4_scale_shift, out + row);
    mark_a64_row2_enabled();
}

// Keep the single-row reference above intact. Four independent accumulators
// share activation loads, but each row sees exactly its original block/half
// FMA order, scale expression and final horizontal reduction.
template <int Columns>
#if defined(_MSC_VER)
static __forceinline void nf4_q8_dot_rows4(const uint8_t* packed, const float* absmax,
#else
static inline __attribute__((always_inline)) void nf4_q8_dot_rows4(const uint8_t* packed, const float* absmax,
#endif
    const MoeNestedScaleHost& nested, size_t row0, size_t row1, size_t row2, size_t row3,
    const int8_t* input, const float* input_scales,
    __m128i lut, float lut_scale, float* result, bool nf4_scale_shift) {
    static_assert(Columns > 0 && Columns % 64 == 0, "NF4Q8 row4 requires complete 64-weight blocks");
    const auto mask = _mm_set1_epi8(15);
    const auto ones = _mm256_set1_epi16(1);
    auto acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    auto acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    constexpr size_t stride = Columns / 2;
    for (int b = 0; b < Columns / 64; ++b) {
        const float scale0 = load_host_absmax(absmax, nested, row0 * (Columns / 64) + b, nf4_scale_shift);
        const float scale1 = load_host_absmax(absmax, nested, row1 * (Columns / 64) + b, nf4_scale_shift);
        const float scale2 = load_host_absmax(absmax, nested, row2 * (Columns / 64) + b, nf4_scale_shift);
        const float scale3 = load_host_absmax(absmax, nested, row3 * (Columns / 64) + b, nf4_scale_shift);
        for (int half = 0; half < 2; ++half) {
            const auto activation = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + b * 64 + half * 32));
            const float input_scale = input_scales[b * 2 + half];
            const size_t offset = b * 32 + half * 16;
            auto update = [&](size_t row, float scale, __m256 accumulator) {
                const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + row * stride + offset));
                const auto high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
                const auto low = _mm_and_si128(bytes, mask);
                const auto w0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(high, low));
                const auto w1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(high, low));
                const auto weights = _mm256_set_m128i(w1, w0);
                const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(weights), _mm256_sign_epi8(activation, weights));
                const auto dot = _mm256_madd_epi16(pairs, ones);
                return _mm256_fmadd_ps(_mm256_set1_ps(scale * input_scale * lut_scale),
                    _mm256_cvtepi32_ps(dot), accumulator);
            };
            acc0 = update(row0, scale0, acc0);
            acc1 = update(row1, scale1, acc1);
            acc2 = update(row2, scale2, acc2);
            acc3 = update(row3, scale3, acc3);
        }
    }
    result[0] = hsum256_ps(acc0); result[1] = hsum256_ps(acc1);
    result[2] = hsum256_ps(acc2); result[3] = hsum256_ps(acc3);
}

int nf4_q8_chunk_factor() {
    static const int factor = std::clamp(aila::env::read_int_raw("AILA_Q4E_CPU_Q8_CHUNKS", 0), 0, 8);
    return factor;
}

template <class Body>
int nf4_q8_parallel_tiles(int tile_count, const Body& body) {
    if (currentTilePool) {
        currentTilePool->ParallelFor(tile_count, [&](int first, int last) {
            body(tbb::blocked_range<int>(first, last, 1));
        });
        return 0;
    }
    const int factor = nf4_q8_chunk_factor();
    if (!factor) {
        tbb::parallel_for(tbb::blocked_range<int>(0, tile_count, 1), body);
        return 0;
    }
    const int chunks = std::min(tile_count, factor * std::max(1, tbb::this_task_arena::max_concurrency()));
    tbb::parallel_for(tbb::blocked_range<int>(0, chunks, 1), [&](const tbb::blocked_range<int>& range) {
        for (int chunk = range.begin(); chunk < range.end(); ++chunk) {
            // Integral floor boundaries cover every complete original tile once.
            body(tbb::blocked_range<int>(chunk * tile_count / chunks, (chunk + 1) * tile_count / chunks, 1));
        }
    });
    return chunks;
}

uint64_t nf4_q8_phase_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <int HiddenDim, int IntermediateDim>
static void nf4_q8_activation64_dag_tiles(const CpuExpertTask* tasks, int count,
    const int8_t* input, const float* input_scales, bf16* h, float* out,
    int8_t* intermediate, float* intermediate_scales, __m128i lut, float lut_scale,
    bool nf4_scale_shift, bool a64_specialize, bool a64_row2,
    const CpuExpertDagTestHooks* test_hooks) {
    constexpr int GateTile = 16, DownTile = 32;
    constexpr int GateTiles = IntermediateDim / GateTile;
    struct alignas(64) GateCountdown { std::atomic<int> remaining{GateTiles}; };
    GateCountdown remaining[kMaxExpertBatchTasks];
    struct ActiveTile {
        std::atomic<int>* counter;
        explicit ActiveTile(std::atomic<int>* value) : counter(value) {
            if(counter)counter->fetch_add(1,std::memory_order_relaxed);
        }
        ~ActiveTile() {if(counter)counter->fetch_sub(1,std::memory_order_relaxed);}
    };
    // A fault in one concurrent invocation must not cancel a sibling batch.
    tbb::task_group_context context(tbb::task_group_context::isolated);
    tbb::task_group group(context);
    auto down_tile = [&](int c, int begin) {
        ActiveTile active(test_hooks ? test_hooks->active_tiles : nullptr);
        const auto& slot=tasks[c].slot;
        const auto mode=a64_specialize ? a64_scale_mode(slot.down_absmax,slot.down_nested,nf4_scale_shift) : A64ScaleMode::Generic;
        const auto* values=intermediate+c*IntermediateDim;
        const auto* scales=intermediate_scales+c*(IntermediateDim/64);
        auto* output=out+c*HiddenDim;
        switch(mode) {
        case A64ScaleMode::FlatF32:
            dispatch_a64_down_tile<IntermediateDim, A64ScaleMode::FlatF32>(slot,begin,values,scales,lut,lut_scale,nf4_scale_shift,output,a64_row2);break;
        case A64ScaleMode::Nested256:
            dispatch_a64_down_tile<IntermediateDim, A64ScaleMode::Nested256>(slot,begin,values,scales,lut,lut_scale,nf4_scale_shift,output,a64_row2);break;
        case A64ScaleMode::Nested256Register:
            dispatch_a64_down_tile<IntermediateDim, A64ScaleMode::Nested256Register>(slot,begin,values,scales,lut,lut_scale,nf4_scale_shift,output,a64_row2);break;
        case A64ScaleMode::Nested256ByteShuffle:
            dispatch_a64_down_tile<IntermediateDim, A64ScaleMode::Nested256ByteShuffle>(slot,begin,values,scales,lut,lut_scale,nf4_scale_shift,output,a64_row2);break;
        default:
            dispatch_a64_down_tile<IntermediateDim, A64ScaleMode::Generic>(slot,begin,values,scales,lut,lut_scale,nf4_scale_shift,output,a64_row2);break;
        }
        if(a64_specialize || a64_row2)mark_a64_specialize_enabled(mode);
    };
    auto gate_tile = [&](int c, int begin) {
        ActiveTile active(test_hooks ? test_hooks->active_tiles : nullptr);
        if(test_hooks && test_hooks->fail_gate_tile==c*GateTiles+begin/GateTile)
            throw std::runtime_error("Injected CPU expert DAG gate failure");
        const auto& slot=tasks[c].slot;
        const auto mode=a64_specialize ? a64_scale_mode(slot.gate_up_absmax,slot.gate_up_nested,nf4_scale_shift) : A64ScaleMode::Generic;
        const auto* values=input+tasks[c].token*HiddenDim;
        const auto* scales=input_scales+tasks[c].token*(HiddenDim/64);
        auto* output=h+c*IntermediateDim;
        switch(mode) {
        case A64ScaleMode::FlatF32:
            dispatch_a64_gate_tile<HiddenDim, IntermediateDim, A64ScaleMode::FlatF32>(slot,begin,values,scales,lut,lut_scale,nf4_scale_shift,output,a64_row2);break;
        case A64ScaleMode::Nested256:
            dispatch_a64_gate_tile<HiddenDim, IntermediateDim, A64ScaleMode::Nested256>(slot,begin,values,scales,lut,lut_scale,nf4_scale_shift,output,a64_row2);break;
        case A64ScaleMode::Nested256Register:
            dispatch_a64_gate_tile<HiddenDim, IntermediateDim, A64ScaleMode::Nested256Register>(slot,begin,values,scales,lut,lut_scale,nf4_scale_shift,output,a64_row2);break;
        case A64ScaleMode::Nested256ByteShuffle:
            dispatch_a64_gate_tile<HiddenDim, IntermediateDim, A64ScaleMode::Nested256ByteShuffle>(slot,begin,values,scales,lut,lut_scale,nf4_scale_shift,output,a64_row2);break;
        default:
            dispatch_a64_gate_tile<HiddenDim, IntermediateDim, A64ScaleMode::Generic>(slot,begin,values,scales,lut,lut_scale,nf4_scale_shift,output,a64_row2);break;
        }
        if(a64_specialize || a64_row2)mark_a64_specialize_enabled(mode);
        // Every gate tile releases its BF16 stores. The final acq_rel RMW
        // acquires the complete expert h before quantization reads all rows.
        if(remaining[c].remaining.fetch_sub(1,std::memory_order_acq_rel)==1) {
            quantize_bf16_q8_activation64(output,IntermediateDim,
                intermediate+c*IntermediateDim,intermediate_scales+c*(IntermediateDim/64));
            // Publish complete quantization to independently scheduled row
            // tasks. Other experts' gate tiles need not reach a batch barrier.
            for(int begin_down=0;begin_down<HiddenDim;begin_down+=DownTile)
                group.run([&,c,begin_down] {down_tile(c,begin_down);});
        }
    };
    try {
        // Keep row-level parallelism even when there is only one cold expert.
        for(int c=0;c<count;++c)for(int begin=0;begin<IntermediateDim;begin+=GateTile)
            group.run([&,c,begin] {gate_tile(c,begin);});
        group.wait();
    } catch(...) {
        // A scheduling allocation or descendant error must not outlive the
        // stack scratch, borrowed sources, or caller-owned output buffers.
        group.cancel();
        try {group.wait();}catch(...) {}
        throw;
    }
}

template <int HiddenDim, int IntermediateDim>
static void nf4_q8_batch_forward_impl(const CpuExpertTask* tasks, int count,
    const bf16* x, int tokens, bf16* h, float* out, const float* qmap, bool row4,
    bool block64, bool activation64, CpuExpertPhaseTimings* timings, bool nf4_scale_shift,
    bool a64_specialize, bool a64_row2, bool per_expert_dag,
    const CpuExpertDagTestHooks* dag_test_hooks,
    const CpuExpertGroup* groups = nullptr, const int* members = nullptr, int group_count = 0) {
    alignas(64) int8_t input[4 * HiddenDim];
    alignas(64) float input_scales[4 * HiddenDim / 32];
    alignas(64) int8_t intermediate[kMaxExpertBatchTasks * IntermediateDim];
    alignas(64) float intermediate_scales[kMaxExpertBatchTasks * IntermediateDim / 32];
    alignas(16) int8_t table[16];
    float maximum = 0.0f;
    for (int i = 0; i < 16; ++i) maximum = std::max(maximum, std::abs(qmap[i]));
    const float lut_scale = maximum / 127.0f;
    for (int i = 0; i < 16; ++i) {
        const float normalized = maximum > 0.0f ? qmap[i] * (127.0f / maximum) : 0.0f;
        table[i] = static_cast<int8_t>(_mm_cvtss_si32(_mm_round_ss(_mm_setzero_ps(), _mm_set_ss(normalized),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    }
    const auto lut = _mm_load_si128(reinterpret_cast<const __m128i*>(table));
    uint64_t phase_begin = timings ? nf4_q8_phase_ns() : 0;
    const int activation_block = activation64 ? 64 : 32;
    for (int t = 0; t < tokens; ++t) {
        if (activation64) quantize_bf16_q8_activation64(x + t * HiddenDim, HiddenDim,
            input + t * HiddenDim, input_scales + t * (HiddenDim / activation_block));
        else quantize_bf16_q8(x + t * HiddenDim, HiddenDim, input + t * HiddenDim,
            input_scales + t * (HiddenDim / activation_block));
    }
    if (timings) {
        const uint64_t now = nf4_q8_phase_ns();
        timings->quantize_ns = now - phase_begin;
        phase_begin = now;
    }
    if(per_expert_dag && activation64 && !timings && !currentTilePool) {
        if (group_count > 0) {
            nf4_q8_batch_forward_impl<HiddenDim, IntermediateDim>(tasks, count, x, tokens, h, out, qmap, row4, block64, activation64, timings,
                nf4_scale_shift, a64_specialize, a64_row2, per_expert_dag, dag_test_hooks);
            return;
        }
        static std::atomic<bool> reported{false};
        if(!reported.exchange(true,std::memory_order_relaxed))
            AILA_LOG_DEBUG("[Q4E CpuExpertDagEnabled] actual=1 gate_tile=16 down_tile=32 expert_dependency=1");
        nf4_q8_activation64_dag_tiles<HiddenDim, IntermediateDim>(tasks,count,input,input_scales,h,out,
            intermediate,intermediate_scales,lut,lut_scale,nf4_scale_shift,a64_specialize,a64_row2,dag_test_hooks);
        return;
    }
    constexpr int gate_tile = 16, down_tile = 32;
    const int gate_tile_cols = IntermediateDim / gate_tile;
    auto nf4_q8_gate_tile_body = [&](int c, int begin) {
                const auto& slot = tasks[c].slot;
                const auto* values = input + tasks[c].token * HiddenDim;
                if (activation64 && (a64_specialize || a64_row2)) {
                    const auto* scales64 = input_scales + tasks[c].token * (HiddenDim / 64);
                    auto* output = h + c * IntermediateDim;
                    const auto mode = a64_specialize
                        ? a64_scale_mode(slot.gate_up_absmax, slot.gate_up_nested, nf4_scale_shift)
                        : A64ScaleMode::Generic;
                    switch (mode) {
                    case A64ScaleMode::FlatF32:
                        dispatch_a64_gate_tile<HiddenDim, IntermediateDim, A64ScaleMode::FlatF32>(slot, begin,
                            values, scales64, lut, lut_scale, nf4_scale_shift, output, a64_row2); break;
                    case A64ScaleMode::Nested256:
                        dispatch_a64_gate_tile<HiddenDim, IntermediateDim, A64ScaleMode::Nested256>(slot, begin,
                            values, scales64, lut, lut_scale, nf4_scale_shift, output, a64_row2); break;
                    case A64ScaleMode::Nested256Register:
                        dispatch_a64_gate_tile<HiddenDim, IntermediateDim, A64ScaleMode::Nested256Register>(slot, begin,
                            values, scales64, lut, lut_scale, nf4_scale_shift, output, a64_row2); break;
                    case A64ScaleMode::Nested256ByteShuffle:
                        dispatch_a64_gate_tile<HiddenDim, IntermediateDim, A64ScaleMode::Nested256ByteShuffle>(slot, begin,
                            values, scales64, lut, lut_scale, nf4_scale_shift, output, a64_row2); break;
                    default:
                        dispatch_a64_gate_tile<HiddenDim, IntermediateDim, A64ScaleMode::Generic>(slot, begin,
                            values, scales64, lut, lut_scale, nf4_scale_shift, output, a64_row2); break;
                    }
                    mark_a64_specialize_enabled(mode);
                    return;
                }
                const auto* scales = input_scales + tasks[c].token * (HiddenDim / activation_block);
                if (activation64) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
                    for (int row = begin; row < begin + gate_tile; ++row) {
                        const float gate = nf4_q8_dot_activation64<HiddenDim>(slot.gate_up_packed, slot.gate_up_absmax,
                            slot.gate_up_nested, row, values, scales, lut, lut_scale, nf4_scale_shift);
                        const float up = nf4_q8_dot_activation64<HiddenDim>(slot.gate_up_packed, slot.gate_up_absmax,
                            slot.gate_up_nested, row + IntermediateDim, values, scales, lut, lut_scale, nf4_scale_shift);
                        const float denominator = 1.0f + std::exp(-gate);
                        const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
                        h[c * IntermediateDim + row] = bf16(silu * up);
                    }
                } else if (row4) {
                    for (int row = begin; row < begin + gate_tile; row += 2) {
                        float dots[4];
                        nf4_q8_dot_rows4<HiddenDim>(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested,
                            row, row + IntermediateDim, row + 1, row + 1 + IntermediateDim,
                            values, scales, lut, lut_scale, dots, nf4_scale_shift);
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
                        for (int r = 0; r < 2; ++r) {
                            const float gate = dots[r * 2], up = dots[r * 2 + 1];
                            const float denominator = 1.0f + std::exp(-gate);
                            const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
                            h[c * IntermediateDim + row + r] = bf16(silu * up);
                        }
                    }
                } else if (block64) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
                    for (int row = begin; row < begin + gate_tile; ++row) {
                        const float gate = nf4_q8_dot_block64<HiddenDim>(slot.gate_up_packed, slot.gate_up_absmax,
                            slot.gate_up_nested, row, values, scales, lut, lut_scale, nf4_scale_shift);
                        const float up = nf4_q8_dot_block64<HiddenDim>(slot.gate_up_packed, slot.gate_up_absmax,
                            slot.gate_up_nested, row + IntermediateDim, values, scales, lut, lut_scale, nf4_scale_shift);
                        const float denominator = 1.0f + std::exp(-gate);
                        const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
                        h[c * IntermediateDim + row] = bf16(silu * up);
                    }
                } else for (int row = begin; row < begin + gate_tile; ++row) {
                    const float gate = nf4_q8_dot(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested,
                        row, values, scales, HiddenDim, lut, lut_scale, nf4_scale_shift);
                    const float up = nf4_q8_dot(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested,
                        row + IntermediateDim, values, scales, HiddenDim, lut, lut_scale, nf4_scale_shift);
                    const float denominator = 1.0f + std::exp(-gate);
                    const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
                    h[c * IntermediateDim + row] = bf16(silu * up);
                }
    };
    auto nf4_q8_gate_tile_pair_body = [&](int c0, int c1, int begin, int tile_rows = 16) {
        if (!(activation64 && (a64_specialize || a64_row2) && a64_row2)) {
            nf4_q8_gate_tile_body(c0, begin);
            nf4_q8_gate_tile_body(c1, begin);
            return;
        }
        const auto& slot = tasks[c0].slot;
        const auto* values0 = input + tasks[c0].token * HiddenDim;
        const auto* scales0 = input_scales + tasks[c0].token * (HiddenDim / 64);
        auto* output0 = h + c0 * IntermediateDim;
        const auto* values1 = input + tasks[c1].token * HiddenDim;
        const auto* scales1 = input_scales + tasks[c1].token * (HiddenDim / 64);
        auto* output1 = h + c1 * IntermediateDim;
        const auto mode = a64_specialize
            ? a64_scale_mode(slot.gate_up_absmax, slot.gate_up_nested, nf4_scale_shift)
            : A64ScaleMode::Generic;
        switch (mode) {
        case A64ScaleMode::FlatF32:
            dispatch_a64_gate_tile_pair<HiddenDim, IntermediateDim, A64ScaleMode::FlatF32>(slot, begin,
                values0, scales0, values1, scales1, lut, lut_scale, nf4_scale_shift, output0, output1, tile_rows); break;
        case A64ScaleMode::Nested256:
            dispatch_a64_gate_tile_pair<HiddenDim, IntermediateDim, A64ScaleMode::Nested256>(slot, begin,
                values0, scales0, values1, scales1, lut, lut_scale, nf4_scale_shift, output0, output1, tile_rows); break;
        case A64ScaleMode::Nested256Register:
            dispatch_a64_gate_tile_pair<HiddenDim, IntermediateDim, A64ScaleMode::Nested256Register>(slot, begin,
                values0, scales0, values1, scales1, lut, lut_scale, nf4_scale_shift, output0, output1, tile_rows); break;
        case A64ScaleMode::Nested256ByteShuffle:
            dispatch_a64_gate_tile_pair<HiddenDim, IntermediateDim, A64ScaleMode::Nested256ByteShuffle>(slot, begin,
                values0, scales0, values1, scales1, lut, lut_scale, nf4_scale_shift, output0, output1, tile_rows); break;
        default:
            dispatch_a64_gate_tile_pair<HiddenDim, IntermediateDim, A64ScaleMode::Generic>(slot, begin,
                values0, scales0, values1, scales1, lut, lut_scale, nf4_scale_shift, output0, output1, tile_rows); break;
        }
        mark_a64_specialize_enabled(mode);
    };
    const int down_tile_cols = HiddenDim / down_tile;
    auto nf4_q8_down_tile_body = [&](int c, int begin) {
                const auto& slot = tasks[c].slot;
                if (activation64 && (a64_specialize || a64_row2)) {
                    const auto* values = intermediate + c * IntermediateDim;
                    const auto* scales64 = intermediate_scales + c * (IntermediateDim / 64);
                    auto* output = out + c * HiddenDim;
                    const auto mode = a64_specialize
                        ? a64_scale_mode(slot.down_absmax, slot.down_nested, nf4_scale_shift)
                        : A64ScaleMode::Generic;
                    switch (mode) {
                    case A64ScaleMode::FlatF32:
                        dispatch_a64_down_tile<IntermediateDim, A64ScaleMode::FlatF32>(slot, begin,
                            values, scales64, lut, lut_scale, nf4_scale_shift, output, a64_row2); break;
                    case A64ScaleMode::Nested256:
                        dispatch_a64_down_tile<IntermediateDim, A64ScaleMode::Nested256>(slot, begin,
                            values, scales64, lut, lut_scale, nf4_scale_shift, output, a64_row2); break;
                    case A64ScaleMode::Nested256Register:
                        dispatch_a64_down_tile<IntermediateDim, A64ScaleMode::Nested256Register>(slot, begin,
                            values, scales64, lut, lut_scale, nf4_scale_shift, output, a64_row2); break;
                    case A64ScaleMode::Nested256ByteShuffle:
                        dispatch_a64_down_tile<IntermediateDim, A64ScaleMode::Nested256ByteShuffle>(slot, begin,
                            values, scales64, lut, lut_scale, nf4_scale_shift, output, a64_row2); break;
                    default:
                        dispatch_a64_down_tile<IntermediateDim, A64ScaleMode::Generic>(slot, begin,
                            values, scales64, lut, lut_scale, nf4_scale_shift, output, a64_row2); break;
                    }
                    mark_a64_specialize_enabled(mode);
                    return;
                }
                if (activation64) {
                    for (int row = begin; row < begin + down_tile; ++row)
                        out[c * HiddenDim + row] = nf4_q8_dot_activation64<IntermediateDim>(slot.down_packed,
                            slot.down_absmax, slot.down_nested, row, intermediate + c * IntermediateDim,
                            intermediate_scales + c * (IntermediateDim / activation_block), lut, lut_scale, nf4_scale_shift);
                } else if (row4) {
                    for (int row = begin; row < begin + down_tile; row += 4)
                        nf4_q8_dot_rows4<IntermediateDim>(slot.down_packed, slot.down_absmax, slot.down_nested,
                            row, row + 1, row + 2, row + 3,
                            intermediate + c * IntermediateDim, intermediate_scales + c * (IntermediateDim / 32),
                            lut, lut_scale, out + c * HiddenDim + row, nf4_scale_shift);
                } else if (block64) {
                    for (int row = begin; row < begin + down_tile; ++row)
                        out[c * HiddenDim + row] = nf4_q8_dot_block64<IntermediateDim>(slot.down_packed,
                            slot.down_absmax, slot.down_nested, row, intermediate + c * IntermediateDim,
                            intermediate_scales + c * (IntermediateDim / 32), lut, lut_scale, nf4_scale_shift);
                } else for (int row = begin; row < begin + down_tile; ++row)
                    out[c * HiddenDim + row] = nf4_q8_dot(slot.down_packed, slot.down_absmax, slot.down_nested,
                        row, intermediate + c * IntermediateDim, intermediate_scales + c * (IntermediateDim / 32),
                        IntermediateDim, lut, lut_scale, nf4_scale_shift);
    };
    auto nf4_q8_down_tile_pair_body = [&](int c0, int c1, int begin, int tile_rows = 32) {
        if (!(activation64 && (a64_specialize || a64_row2) && a64_row2)) {
            nf4_q8_down_tile_body(c0, begin);
            nf4_q8_down_tile_body(c1, begin);
            return;
        }
        const auto& slot = tasks[c0].slot;
        const auto* values0 = intermediate + c0 * IntermediateDim;
        const auto* scales0 = intermediate_scales + c0 * (IntermediateDim / 64);
        auto* output0 = out + c0 * HiddenDim;
        const auto* values1 = intermediate + c1 * IntermediateDim;
        const auto* scales1 = intermediate_scales + c1 * (IntermediateDim / 64);
        auto* output1 = out + c1 * HiddenDim;
        const auto mode = a64_specialize
            ? a64_scale_mode(slot.down_absmax, slot.down_nested, nf4_scale_shift)
            : A64ScaleMode::Generic;
        switch (mode) {
        case A64ScaleMode::FlatF32:
            dispatch_a64_down_tile_pair<IntermediateDim, A64ScaleMode::FlatF32>(slot, begin,
                values0, scales0, values1, scales1, lut, lut_scale, nf4_scale_shift, output0, output1, tile_rows); break;
        case A64ScaleMode::Nested256:
            dispatch_a64_down_tile_pair<IntermediateDim, A64ScaleMode::Nested256>(slot, begin,
                values0, scales0, values1, scales1, lut, lut_scale, nf4_scale_shift, output0, output1, tile_rows); break;
        case A64ScaleMode::Nested256Register:
            dispatch_a64_down_tile_pair<IntermediateDim, A64ScaleMode::Nested256Register>(slot, begin,
                values0, scales0, values1, scales1, lut, lut_scale, nf4_scale_shift, output0, output1, tile_rows); break;
        case A64ScaleMode::Nested256ByteShuffle:
            dispatch_a64_down_tile_pair<IntermediateDim, A64ScaleMode::Nested256ByteShuffle>(slot, begin,
                values0, scales0, values1, scales1, lut, lut_scale, nf4_scale_shift, output0, output1, tile_rows); break;
        default:
            dispatch_a64_down_tile_pair<IntermediateDim, A64ScaleMode::Generic>(slot, begin,
                values0, scales0, values1, scales1, lut, lut_scale, nf4_scale_shift, output0, output1, tile_rows); break;
        }
        mark_a64_specialize_enabled(mode);
    };
    struct alignas(64) GateTileCountdown {
        std::atomic<int> rem{0};
        std::atomic<int> ready_unit{-1};
    };
    GateTileCountdown gate_countdown[kMaxExpertBatchTasks];
    std::atomic<int> ready_write{0};
    const int unit_count = group_count > 0 ? group_count : count;
    const bool inline_gate_quant = activation64 && !timings;
    static const bool s_completion_single_pass =
        aila::env::read_int_raw("AILA_Q4E_CPU_COMPLETION_SINGLE_PASS", 1) != 0;
    const bool use_completion_single_pass =
        inline_gate_quant && s_completion_single_pass && currentTilePool != nullptr && unit_count >= 1;
    if (inline_gate_quant) {
        for (int u = 0; u < unit_count; ++u) {
            gate_countdown[u].rem.store(gate_tile_cols, std::memory_order_relaxed);
            gate_countdown[u].ready_unit.store(-1, std::memory_order_relaxed);
        }
    }
    auto run_group_gate_tile = [&](int unit, int begin) {
        if (group_count <= 0) {
            nf4_q8_gate_tile_body(unit, begin);
            return;
        }
        const int member_begin = groups[unit].member_begin;
        const int member_count = groups[unit].member_count;
        int mi = 0;
        for (; mi + 1 < member_count; mi += 2) {
            nf4_q8_gate_tile_pair_body(members[member_begin + mi], members[member_begin + mi + 1], begin);
        }
        for (; mi < member_count; ++mi) {
            nf4_q8_gate_tile_body(members[member_begin + mi], begin);
        }
    };
    auto quantize_group_unit = [&](int unit) {
        if (group_count <= 0) {
            quantize_bf16_q8_activation64(
                h + unit * IntermediateDim, IntermediateDim,
                intermediate + unit * IntermediateDim,
                intermediate_scales + unit * (IntermediateDim / 64));
            return;
        }
        const int member_begin = groups[unit].member_begin;
        const int member_count = groups[unit].member_count;
        for (int mi = 0; mi < member_count; ++mi) {
            const int c = members[member_begin + mi];
            quantize_bf16_q8_activation64(
                h + c * IntermediateDim, IntermediateDim,
                intermediate + c * IntermediateDim,
                intermediate_scales + c * (IntermediateDim / 64));
        }
    };
    auto run_group_down_tile = [&](int unit, int begin) {
        if (group_count <= 0) {
            nf4_q8_down_tile_body(unit, begin);
            return;
        }
        const int member_begin = groups[unit].member_begin;
        const int member_count = groups[unit].member_count;
        int mi = 0;
        for (; mi + 1 < member_count; mi += 2) {
            nf4_q8_down_tile_pair_body(members[member_begin + mi], members[member_begin + mi + 1], begin);
        }
        for (; mi < member_count; ++mi) {
            nf4_q8_down_tile_body(members[member_begin + mi], begin);
        }
    };
    if (use_completion_single_pass) {
        const int total_gate_tiles = unit_count * gate_tile_cols;
        const int total_tiles = total_gate_tiles + unit_count * down_tile_cols;
        nf4_q8_parallel_tiles(total_tiles,
            [&](const tbb::blocked_range<int>& range) {
                for (int tile = range.begin(); tile < range.end(); ++tile) {
                    if (tile < total_gate_tiles) {
                        const int unit = tile / gate_tile_cols;
                        const int begin = (tile % gate_tile_cols) * gate_tile;
                        run_group_gate_tile(unit, begin);
                        if (gate_countdown[unit].rem.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            quantize_group_unit(unit);
                            const int dst = ready_write.fetch_add(1, std::memory_order_relaxed);
                            gate_countdown[dst].ready_unit.store(unit, std::memory_order_release);
                        }
                    } else {
                        const int down_tile_idx = tile - total_gate_tiles;
                        const int dst = down_tile_idx / down_tile_cols;
                        const int begin = (down_tile_idx % down_tile_cols) * down_tile;
                        int unit = gate_countdown[dst].ready_unit.load(std::memory_order_acquire);
                        while (unit < 0) {
                            _mm_pause();
                            unit = gate_countdown[dst].ready_unit.load(std::memory_order_acquire);
                        }
                        run_group_down_tile(unit, begin);
                    }
                }
            });
        return;
    }
    const int gate_chunks = nf4_q8_parallel_tiles(unit_count * gate_tile_cols,
        [&](const tbb::blocked_range<int>& range) {
            for (int tile = range.begin(); tile < range.end(); ++tile) {
                const int unit = tile / gate_tile_cols;
                const int begin = tile % gate_tile_cols * gate_tile;
                run_group_gate_tile(unit, begin);
                if (inline_gate_quant &&
                    gate_countdown[unit].rem.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    quantize_group_unit(unit);
                }
            }
        });
    if (timings) {
        const uint64_t now = nf4_q8_phase_ns();
        timings->gate_up_ns = now - phase_begin;
        timings->gate_chunks = gate_chunks;
        phase_begin = now;
    }
    if (!inline_gate_quant) {
        for (int c = 0; c < count; ++c) {
            if (activation64) quantize_bf16_q8_activation64(h + c * IntermediateDim, IntermediateDim,
                intermediate + c * IntermediateDim, intermediate_scales + c * (IntermediateDim / activation_block));
            else quantize_bf16_q8(h + c * IntermediateDim, IntermediateDim,
                intermediate + c * IntermediateDim, intermediate_scales + c * (IntermediateDim / activation_block));
        }
    }
    if (timings) {
        const uint64_t now = nf4_q8_phase_ns();
        timings->quantize_ns += now - phase_begin;
        phase_begin = now;
    }
    const int down_chunks = nf4_q8_parallel_tiles(unit_count * down_tile_cols,
        [&](const tbb::blocked_range<int>& range) {
            for (int tile = range.begin(); tile < range.end(); ++tile) {
                const int unit = tile / down_tile_cols;
                const int begin = tile % down_tile_cols * down_tile;
                run_group_down_tile(unit, begin);
            }
        });
    if (timings) {
        timings->down_ns = nf4_q8_phase_ns() - phase_begin;
        timings->down_chunks = down_chunks;
    }
}

static void nf4_q8_batch_forward(const CpuExpertTask* tasks, int count,
    const bf16* x, int tokens, bf16* h, float* out, const float* qmap, bool row4,
    bool block64, bool activation64, CpuExpertPhaseTimings* timings, bool nf4_scale_shift,
    bool a64_specialize, bool a64_row2, bool per_expert_dag,
    const CpuExpertDagTestHooks* dag_test_hooks,
    const CpuExpertGroup* groups = nullptr, const int* members = nullptr, int group_count = 0,
    int hidden_dim = kHiddenDim, int intermediate_dim = kIntermediateDim) {
    if (hidden_dim == 2560 && intermediate_dim == 640) {
        nf4_q8_batch_forward_impl<2560, 640>(tasks, count, x, tokens, h, out, qmap, row4, block64, activation64,
            timings, nf4_scale_shift, a64_specialize, a64_row2, per_expert_dag, dag_test_hooks,
            groups, members, group_count);
    } else if (hidden_dim == 2048 && intermediate_dim == 512) {
        nf4_q8_batch_forward_impl<2048, 512>(tasks, count, x, tokens, h, out, qmap, row4, block64, activation64,
            timings, nf4_scale_shift, a64_specialize, a64_row2, per_expert_dag, dag_test_hooks,
            groups, members, group_count);
    } else {
        throw std::invalid_argument("Unsupported NF4-Q8 CPU expert geometry");
    }
}

static bool is_supported_cpu_dims(int hidden, int intermediate) {
    return (hidden == 2560 && intermediate == 640) ||
           (hidden == 2048 && intermediate == 512);
}

static void gpu_order_gate_up(const MoeExpertSlotHost& slot, const bf16* x, bf16* h,
                              int tokens, const float* quant_map, int in_features, int intermediate_size, int blocksize) {
    if (!slot.gate_up_packed || !x || !h || tokens <= 0) return;
    if (tokens < 1 || tokens > 4 || !is_supported_cpu_dims(in_features, intermediate_size) || blocksize != 64)
        throw std::invalid_argument("GpuOrderAvx2 supports only (H=2560,I=640) or (H=2048,I=512) block=64 m=1..4");
    alignas(64) float input[4 * kHiddenDim];
    convert_bf16_to_f32(x, input, tokens * in_features);
    const auto* qmap = resolve_quant_map(quant_map);
    tbb::parallel_for(tbb::blocked_range<int>(0, intermediate_size, 16), [&](const tbb::blocked_range<int>& range) {
        for (int row = range.begin(); row < range.end(); ++row) {
            for (int t = 0; t < tokens; ++t) {
                const float* values = input + t * in_features;
                const float gate = gpu_order_dot(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested,
                                                 row, values, in_features, qmap);
                const float up = gpu_order_dot(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested,
                                               row + intermediate_size, values, in_features, qmap);
                // Explicit division avoids host fast-math reciprocal reassociation.
                const float denominator = 1.0f + std::exp(-gate);
                const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
                h[t * intermediate_size + row] = bf16(silu * up);
            }
        }
    });
}

static void gpu_order_down(const MoeExpertSlotHost& slot, const bf16* h, float* out, int tokens,
                           const float* quant_map, float weight, bool accumulate,
                           int intermediate_size, int out_features, int blocksize) {
    if (!slot.down_packed || !h || !out || tokens <= 0) return;
    if (tokens < 1 || tokens > 4 || !is_supported_cpu_dims(out_features, intermediate_size) || blocksize != 64)
        throw std::invalid_argument("GpuOrderAvx2 supports only (H=2560,I=640) or (H=2048,I=512) block=64 m=1..4");
    if (weight == 0.0f) {
        if (!accumulate) std::memset(out, 0, static_cast<size_t>(tokens) * out_features * sizeof(float));
        return;
    }
    alignas(64) float input[4 * kIntermediateDim];
    convert_bf16_to_f32(h, input, tokens * intermediate_size);
    const auto* qmap = resolve_quant_map(quant_map);
    tbb::parallel_for(tbb::blocked_range<int>(0, out_features, 32), [&](const tbb::blocked_range<int>& range) {
        for (int row = range.begin(); row < range.end(); ++row) {
            for (int t = 0; t < tokens; ++t) {
                const float sum = gpu_order_dot(slot.down_packed, slot.down_absmax, slot.down_nested,
                                                row, input + t * intermediate_size, intermediate_size, qmap);
                const int idx = t * out_features + row;
                if (accumulate) out[idx] += weight * sum;
                else out[idx] = weight * sum;
            }
        }
    });
}

static void cpu_expert_gate_up_swiglu_avx2_impl(
    const MoeExpertSlotHost& slot,
    const float* x_f32,
    bf16* h,
    int r_begin,
    int r_end,
    int tokens,
    const float* quant_map,
    int in_features,
    int intermediate_size,
    int blocksize) {
    if (blocksize == 64 && (in_features % 64) == 0 && tokens >= 1 &&
        tokens <= 4 && !avx512_kernels::g_in_selftest && avx512_kernels::available()) {
        avx512_kernels::gate_up_swiglu(slot, x_f32, h, r_begin, r_end, tokens,
                                       quant_map, in_features, intermediate_size, blocksize);
        return;
    }
    const float* qmap = resolve_quant_map(quant_map);
    const int num_blocks = in_features / blocksize;
    const int bytes_per_block = blocksize / 2;

    alignas(32) float qmap_scaled_g[16];
    alignas(32) float qmap_scaled_u[16];

    for (int r = r_begin; r < r_end; ++r) {
        const size_t gate_byte_base = static_cast<size_t>(r) * (in_features / 2);
        const size_t gate_block_base = static_cast<size_t>(r) * num_blocks;
        const size_t up_byte_base = static_cast<size_t>(r + intermediate_size) * (in_features / 2);
        const size_t up_block_base = static_cast<size_t>(r + intermediate_size) * num_blocks;

        // Accumulators for tokens (support up to kMaxStackTokens directly in registers)
        __m256 gate_acc[kMaxStackTokens][4];
        __m256 up_acc[kMaxStackTokens][4];
        for (int t = 0; t < tokens && t < kMaxStackTokens; ++t) {
            for (int k = 0; k < 4; ++k) {
                gate_acc[t][k] = _mm256_setzero_ps();
                up_acc[t][k]   = _mm256_setzero_ps();
            }
        }

        for (int b = 0; b < num_blocks; ++b) {
            const float ga = load_host_absmax(slot.gate_up_absmax, slot.gate_up_nested, gate_block_base + b);
            const float ua = load_host_absmax(slot.gate_up_absmax, slot.gate_up_nested, up_block_base + b);

            const __m256 ga_v = _mm256_set1_ps(ga);
            const __m256 ua_v = _mm256_set1_ps(ua);
            _mm256_store_ps(qmap_scaled_g,     _mm256_mul_ps(_mm256_loadu_ps(qmap), ga_v));
            _mm256_store_ps(qmap_scaled_g + 8, _mm256_mul_ps(_mm256_loadu_ps(qmap + 8), ga_v));
            _mm256_store_ps(qmap_scaled_u,     _mm256_mul_ps(_mm256_loadu_ps(qmap), ua_v));
            _mm256_store_ps(qmap_scaled_u + 8, _mm256_mul_ps(_mm256_loadu_ps(qmap + 8), ua_v));

            const uint8_t* g_packed = slot.gate_up_packed + gate_byte_base + b * bytes_per_block;
            const uint8_t* u_packed = slot.gate_up_packed + up_byte_base + b * bytes_per_block;

            // First 16 bytes of block (32 weights = 4 vectors of 8 floats)
            const __m128i g_raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_packed));
            const __m128i u_raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_packed));
            __m256 gw0, gw1, gw2, gw3;
            __m256 uw0, uw1, uw2, uw3;
            unpack_nf4_16bytes_avx2(g_raw0, qmap_scaled_g, gw0, gw1, gw2, gw3);
            unpack_nf4_16bytes_avx2(u_raw0, qmap_scaled_u, uw0, uw1, uw2, uw3);

            // Second 16 bytes of block (weights 32..63 = 4 vectors of 8 floats)
            const __m128i g_raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_packed + 16));
            const __m128i u_raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_packed + 16));
            __m256 gw4, gw5, gw6, gw7;
            __m256 uw4, uw5, uw6, uw7;
            unpack_nf4_16bytes_avx2(g_raw1, qmap_scaled_g, gw4, gw5, gw6, gw7);
            unpack_nf4_16bytes_avx2(u_raw1, qmap_scaled_u, uw4, uw5, uw6, uw7);

            for (int t = 0; t < tokens && t < kMaxStackTokens; ++t) {
                const float* x_tok_b = x_f32 + static_cast<size_t>(t) * in_features + b * blocksize;
                const __m256 x0 = _mm256_loadu_ps(x_tok_b);
                const __m256 x1 = _mm256_loadu_ps(x_tok_b + 8);
                const __m256 x2 = _mm256_loadu_ps(x_tok_b + 16);
                const __m256 x3 = _mm256_loadu_ps(x_tok_b + 24);
                const __m256 x4 = _mm256_loadu_ps(x_tok_b + 32);
                const __m256 x5 = _mm256_loadu_ps(x_tok_b + 40);
                const __m256 x6 = _mm256_loadu_ps(x_tok_b + 48);
                const __m256 x7 = _mm256_loadu_ps(x_tok_b + 56);

                gate_acc[t][0] = _mm256_fmadd_ps(x0, gw0, gate_acc[t][0]);
                gate_acc[t][1] = _mm256_fmadd_ps(x1, gw1, gate_acc[t][1]);
                gate_acc[t][2] = _mm256_fmadd_ps(x2, gw2, gate_acc[t][2]);
                gate_acc[t][3] = _mm256_fmadd_ps(x3, gw3, gate_acc[t][3]);
                gate_acc[t][0] = _mm256_fmadd_ps(x4, gw4, gate_acc[t][0]);
                gate_acc[t][1] = _mm256_fmadd_ps(x5, gw5, gate_acc[t][1]);
                gate_acc[t][2] = _mm256_fmadd_ps(x6, gw6, gate_acc[t][2]);
                gate_acc[t][3] = _mm256_fmadd_ps(x7, gw7, gate_acc[t][3]);

                up_acc[t][0] = _mm256_fmadd_ps(x0, uw0, up_acc[t][0]);
                up_acc[t][1] = _mm256_fmadd_ps(x1, uw1, up_acc[t][1]);
                up_acc[t][2] = _mm256_fmadd_ps(x2, uw2, up_acc[t][2]);
                up_acc[t][3] = _mm256_fmadd_ps(x3, uw3, up_acc[t][3]);
                up_acc[t][0] = _mm256_fmadd_ps(x4, uw4, up_acc[t][0]);
                up_acc[t][1] = _mm256_fmadd_ps(x5, uw5, up_acc[t][1]);
                up_acc[t][2] = _mm256_fmadd_ps(x6, uw6, up_acc[t][2]);
                up_acc[t][3] = _mm256_fmadd_ps(x7, uw7, up_acc[t][3]);
            }
        }

        for (int t = 0; t < tokens && t < kMaxStackTokens; ++t) {
            __m256 g_sum256 = _mm256_add_ps(_mm256_add_ps(gate_acc[t][0], gate_acc[t][1]),
                                            _mm256_add_ps(gate_acc[t][2], gate_acc[t][3]));
            __m256 u_sum256 = _mm256_add_ps(_mm256_add_ps(up_acc[t][0], up_acc[t][1]),
                                            _mm256_add_ps(up_acc[t][2], up_acc[t][3]));
            const float gate_sum = hsum256_ps(g_sum256);
            const float up_sum   = hsum256_ps(u_sum256);

            const float silu_g = gate_sum / (1.0f + std::exp(-gate_sum));
            h[static_cast<size_t>(t) * intermediate_size + r] = bf16(silu_g * up_sum);
        }
    }
}

static void cpu_expert_down_avx2_impl(
    const MoeExpertSlotHost& slot,
    const float* h_f32,
    float* out,
    int row_begin,
    int row_end,
    int tokens,
    const float* quant_map,
    float weight,
    bool accumulate,
    int intermediate_size,
    int out_features,
    int blocksize) {
    if (blocksize == 64 && (intermediate_size % 64) == 0 && tokens >= 1 &&
        tokens <= 4 && !avx512_kernels::g_in_selftest && avx512_kernels::available()) {
        avx512_kernels::down(slot, h_f32, out, row_begin, row_end, tokens,
                             quant_map, weight, accumulate, intermediate_size, out_features, blocksize);
        return;
    }
    const float* qmap = resolve_quant_map(quant_map);
    const int num_blocks = intermediate_size / blocksize;
    const int bytes_per_block = blocksize / 2;

    alignas(32) float qmap_scaled_d[16];

    for (int row = row_begin; row < row_end; ++row) {
        const size_t byte_base = static_cast<size_t>(row) * (intermediate_size / 2);
        const size_t block_base = static_cast<size_t>(row) * num_blocks;

        __m256 down_acc[kMaxStackTokens][4];
        for (int t = 0; t < tokens && t < kMaxStackTokens; ++t) {
            for (int k = 0; k < 4; ++k) {
                down_acc[t][k] = _mm256_setzero_ps();
            }
        }

        for (int b = 0; b < num_blocks; ++b) {
            const float da = load_host_absmax(slot.down_absmax, slot.down_nested, block_base + b);
            const __m256 da_v = _mm256_set1_ps(da);
            _mm256_store_ps(qmap_scaled_d,     _mm256_mul_ps(_mm256_loadu_ps(qmap), da_v));
            _mm256_store_ps(qmap_scaled_d + 8, _mm256_mul_ps(_mm256_loadu_ps(qmap + 8), da_v));

            const uint8_t* d_packed = slot.down_packed + byte_base + b * bytes_per_block;

            const __m128i d_raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d_packed));
            __m256 dw0, dw1, dw2, dw3;
            unpack_nf4_16bytes_avx2(d_raw0, qmap_scaled_d, dw0, dw1, dw2, dw3);

            const __m128i d_raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d_packed + 16));
            __m256 dw4, dw5, dw6, dw7;
            unpack_nf4_16bytes_avx2(d_raw1, qmap_scaled_d, dw4, dw5, dw6, dw7);

            for (int t = 0; t < tokens && t < kMaxStackTokens; ++t) {
                const float* h_tok_b = h_f32 + static_cast<size_t>(t) * intermediate_size + b * blocksize;
                const __m256 h0 = _mm256_loadu_ps(h_tok_b);
                const __m256 h1 = _mm256_loadu_ps(h_tok_b + 8);
                const __m256 h2 = _mm256_loadu_ps(h_tok_b + 16);
                const __m256 h3 = _mm256_loadu_ps(h_tok_b + 24);
                const __m256 h4 = _mm256_loadu_ps(h_tok_b + 32);
                const __m256 h5 = _mm256_loadu_ps(h_tok_b + 40);
                const __m256 h6 = _mm256_loadu_ps(h_tok_b + 48);
                const __m256 h7 = _mm256_loadu_ps(h_tok_b + 56);

                down_acc[t][0] = _mm256_fmadd_ps(h0, dw0, down_acc[t][0]);
                down_acc[t][1] = _mm256_fmadd_ps(h1, dw1, down_acc[t][1]);
                down_acc[t][2] = _mm256_fmadd_ps(h2, dw2, down_acc[t][2]);
                down_acc[t][3] = _mm256_fmadd_ps(h3, dw3, down_acc[t][3]);
                down_acc[t][0] = _mm256_fmadd_ps(h4, dw4, down_acc[t][0]);
                down_acc[t][1] = _mm256_fmadd_ps(h5, dw5, down_acc[t][1]);
                down_acc[t][2] = _mm256_fmadd_ps(h6, dw6, down_acc[t][2]);
                down_acc[t][3] = _mm256_fmadd_ps(h7, dw7, down_acc[t][3]);
            }
        }

        for (int t = 0; t < tokens && t < kMaxStackTokens; ++t) {
            __m256 d_sum256 = _mm256_add_ps(_mm256_add_ps(down_acc[t][0], down_acc[t][1]),
                                            _mm256_add_ps(down_acc[t][2], down_acc[t][3]));
            const float down_sum = hsum256_ps(d_sum256);
            const size_t out_idx = static_cast<size_t>(t) * out_features + row;
            if (accumulate) {
                out[out_idx] += weight * down_sum;
            } else {
                out[out_idx] = weight * down_sum;
            }
        }
    }
}

#endif // __AVX2__

void nf4_q8_dot_activation64_rows4_avx2_ref(const uint8_t* packed, const float* absmax,
    const MoeNestedScaleHost& nested, size_t row0, size_t row1, size_t row2, size_t row3,
    const int8_t* input, const float* input_scales, __m128i lut, float lut_scale,
    bool nf4_scale_shift, int scale_mode, int columns, float* output) {
    if (columns == 2048 && scale_mode == static_cast<int>(A64ScaleMode::FlatF32))
        nf4_q8_dot_activation64_rows4<2048, A64ScaleMode::FlatF32>(packed, absmax, nested,
            row0, row1, row2, row3, input, input_scales, lut, lut_scale, nf4_scale_shift, output);
    else if (columns == 2048 && scale_mode == static_cast<int>(A64ScaleMode::Nested256))
        nf4_q8_dot_activation64_rows4<2048, A64ScaleMode::Nested256>(packed, absmax, nested,
            row0, row1, row2, row3, input, input_scales, lut, lut_scale, nf4_scale_shift, output);
}

float nf4_q8_dot_activation64_avx2_ref(const uint8_t* packed, const float* absmax,
    const MoeNestedScaleHost& nested, size_t row, const int8_t* input,
    const float* input_scales, __m128i lut, float lut_scale, bool nf4_scale_shift,
    int scale_mode, int columns) {
    if (columns == 2048 && scale_mode == static_cast<int>(A64ScaleMode::FlatF32))
        return nf4_q8_dot_activation64<2048, A64ScaleMode::FlatF32>(packed, absmax, nested, row, input,
            input_scales, lut, lut_scale, nf4_scale_shift);
    if (columns == 2048 && scale_mode == static_cast<int>(A64ScaleMode::Nested256))
        return nf4_q8_dot_activation64<2048, A64ScaleMode::Nested256>(packed, absmax, nested, row, input,
            input_scales, lut, lut_scale, nf4_scale_shift);
    if (columns == 512 && scale_mode == static_cast<int>(A64ScaleMode::Nested256))
        return nf4_q8_dot_activation64<512, A64ScaleMode::Nested256>(packed, absmax, nested, row, input,
            input_scales, lut, lut_scale, nf4_scale_shift);
    return 0.0f;
}

void gate_up_swiglu_avx2_ref(const MoeExpertSlotHost& slot, const float* x_f32, bf16* h,
                             int r_begin, int r_end, int tokens, const float* quant_map,
                             int in_features, int intermediate_size, int blocksize) {
    cpu_expert_gate_up_swiglu_avx2_impl(slot, x_f32, h, r_begin, r_end, tokens, quant_map,
                                        in_features, intermediate_size, blocksize);
}
void down_avx2_ref(const MoeExpertSlotHost& slot, const float* h_f32, float* out,
                   int row_begin, int row_end, int tokens, const float* quant_map,
                   float weight, bool accumulate, int intermediate_size, int out_features,
                   int blocksize) {
    cpu_expert_down_avx2_impl(slot, h_f32, out, row_begin, row_end, tokens, quant_map,
                              weight, accumulate, intermediate_size, out_features, blocksize);
}

void cpu_expert_gate_up_swiglu_avx2(
    const MoeExpertSlotHost& slot,
    const bf16* x,
    bf16* h,
    int tokens,
    const float* quant_map,
    int in_features,
    int intermediate_size,
    int blocksize) {
#if defined(__AVX2__)
    if (!slot.gate_up_packed || !x || !h) return;
    if (tokens <= 0 || in_features <= 0 || intermediate_size <= 0 || blocksize <= 0) return;
    if (tokens > kMaxStackTokens || !is_supported_cpu_dims(in_features, intermediate_size) || blocksize != kBlockSize) {
        // Fallback to scalar for large batch sizes beyond stack allocation or non-standard dimensions
        cpu_expert_gate_up_swiglu_scalar(slot, x, h, tokens, quant_map, in_features, intermediate_size, blocksize);
        return;
    }

    alignas(64) float x_f32_stack[kMaxStackTokens * kHiddenDim];
    convert_bf16_to_f32(x, x_f32_stack, tokens * in_features);

    cpu_expert_gate_up_swiglu_avx2_impl(slot, x_f32_stack, h, 0, intermediate_size, tokens,
                                        quant_map, in_features, intermediate_size, blocksize);
#else
    cpu_expert_gate_up_swiglu_scalar(slot, x, h, tokens, quant_map, in_features, intermediate_size, blocksize);
#endif
}

void cpu_expert_down_avx2(
    const MoeExpertSlotHost& slot,
    const bf16* h,
    float* out,
    int tokens,
    const float* quant_map,
    float weight,
    bool accumulate,
    int intermediate_size,
    int out_features,
    int blocksize) {
#if defined(__AVX2__)
    if (!slot.down_packed || !h || !out) return;
    if (tokens <= 0 || intermediate_size <= 0 || out_features <= 0 || blocksize <= 0) return;
    if (accumulate && weight == 0.0f) return;
    if (!accumulate && weight == 0.0f) {
        std::memset(out, 0, static_cast<size_t>(tokens) * out_features * sizeof(float));
        return;
    }
    if (tokens > kMaxStackTokens || !is_supported_cpu_dims(out_features, intermediate_size) || blocksize != kBlockSize) {
        cpu_expert_down_scalar(slot, h, out, tokens, quant_map, weight, accumulate,
                               intermediate_size, out_features, blocksize);
        return;
    }

    alignas(64) float h_f32_stack[kMaxStackTokens * kIntermediateDim];
    convert_bf16_to_f32(h, h_f32_stack, tokens * intermediate_size);

    cpu_expert_down_avx2_impl(slot, h_f32_stack, out, 0, out_features, tokens,
                              quant_map, weight, accumulate, intermediate_size, out_features, blocksize);
#else
    cpu_expert_down_scalar(slot, h, out, tokens, quant_map, weight, accumulate,
                           intermediate_size, out_features, blocksize);
#endif
}

void cpu_expert_forward_avx2(
    const MoeExpertSlotHost& slot,
    const bf16* x,
    float* out,
    int tokens,
    bf16* scratch_h,
    const float* quant_map,
    float weight,
    bool accumulate,
    int in_features,
    int intermediate_size,
    int out_features,
    int blocksize) {
    if (!slot.gate_up_packed || !slot.down_packed || !x || !out) return;
    if (tokens <= 0 || in_features <= 0 || intermediate_size <= 0 || out_features <= 0 || blocksize <= 0) return;
    if (accumulate && weight == 0.0f) return;

    alignas(64) bf16 local_h_stack[kMaxStackTokens * kIntermediateDim];
    std::vector<bf16> local_h_heap;
    bf16* effective_h = scratch_h;
    if (!effective_h) {
        if (tokens <= kMaxStackTokens && intermediate_size <= kIntermediateDim) {
            effective_h = local_h_stack;
        } else {
            local_h_heap.resize(static_cast<size_t>(tokens) * intermediate_size);
            effective_h = local_h_heap.data();
        }
    }

    cpu_expert_gate_up_swiglu_avx2(slot, x, effective_h, tokens, quant_map,
                                   in_features, intermediate_size, blocksize);
    cpu_expert_down_avx2(slot, effective_h, out, tokens, quant_map,
                         weight, accumulate, intermediate_size, out_features, blocksize);
}

// =========================================================================
// oneTBB + AVX2 Parallel Implementations
// =========================================================================

void cpu_expert_gate_up_swiglu_tbb_avx2(
    const MoeExpertSlotHost& slot,
    const bf16* x,
    bf16* h,
    int tokens,
    const float* quant_map,
    int in_features,
    int intermediate_size,
    int blocksize) {
#if defined(__AVX2__)
    if (!slot.gate_up_packed || !x || !h) return;
    if (tokens <= 0 || in_features <= 0 || intermediate_size <= 0 || blocksize <= 0) return;
    if (tokens > kMaxStackTokens || !is_supported_cpu_dims(in_features, intermediate_size) || blocksize != kBlockSize) {
        cpu_expert_gate_up_swiglu_scalar(slot, x, h, tokens, quant_map, in_features, intermediate_size, blocksize);
        return;
    }

    alignas(64) float x_f32_stack[kMaxStackTokens * kHiddenDim];
    convert_bf16_to_f32(x, x_f32_stack, tokens * in_features);

    tbb::parallel_for(
        tbb::blocked_range<int>(0, intermediate_size, 16),
        [&](const tbb::blocked_range<int>& range) {
            cpu_expert_gate_up_swiglu_avx2_impl(
                slot, x_f32_stack, h, range.begin(), range.end(), tokens,
                quant_map, in_features, intermediate_size, blocksize);
        });
#else
    cpu_expert_gate_up_swiglu_scalar(slot, x, h, tokens, quant_map, in_features, intermediate_size, blocksize);
#endif
}

void cpu_expert_down_tbb_avx2(
    const MoeExpertSlotHost& slot,
    const bf16* h,
    float* out,
    int tokens,
    const float* quant_map,
    float weight,
    bool accumulate,
    int intermediate_size,
    int out_features,
    int blocksize) {
#if defined(__AVX2__)
    if (!slot.down_packed || !h || !out) return;
    if (tokens <= 0 || intermediate_size <= 0 || out_features <= 0 || blocksize <= 0) return;
    if (accumulate && weight == 0.0f) return;
    if (!accumulate && weight == 0.0f) {
        std::memset(out, 0, static_cast<size_t>(tokens) * out_features * sizeof(float));
        return;
    }
    if (tokens > kMaxStackTokens || !is_supported_cpu_dims(out_features, intermediate_size) || blocksize != kBlockSize) {
        cpu_expert_down_scalar(slot, h, out, tokens, quant_map, weight, accumulate,
                               intermediate_size, out_features, blocksize);
        return;
    }

    alignas(64) float h_f32_stack[kMaxStackTokens * kIntermediateDim];
    convert_bf16_to_f32(h, h_f32_stack, tokens * intermediate_size);

    tbb::parallel_for(
        tbb::blocked_range<int>(0, out_features, 32),
        [&](const tbb::blocked_range<int>& range) {
            cpu_expert_down_avx2_impl(
                slot, h_f32_stack, out, range.begin(), range.end(), tokens,
                quant_map, weight, accumulate, intermediate_size, out_features, blocksize);
        });
#else
    cpu_expert_down_scalar(slot, h, out, tokens, quant_map, weight, accumulate,
                           intermediate_size, out_features, blocksize);
#endif
}

void cpu_expert_forward_tbb_avx2(
    const MoeExpertSlotHost& slot,
    const bf16* x,
    float* out,
    int tokens,
    bf16* scratch_h,
    const float* quant_map,
    float weight,
    bool accumulate,
    int in_features,
    int intermediate_size,
    int out_features,
    int blocksize) {
    if (!slot.gate_up_packed || !slot.down_packed || !x || !out) return;
    if (tokens <= 0 || in_features <= 0 || intermediate_size <= 0 || out_features <= 0 || blocksize <= 0) return;
    if (accumulate && weight == 0.0f) return;

    alignas(64) bf16 local_h_stack[kMaxStackTokens * kIntermediateDim];
    std::vector<bf16> local_h_heap;
    bf16* effective_h = scratch_h;
    if (!effective_h) {
        if (tokens <= kMaxStackTokens && intermediate_size <= kIntermediateDim) {
            effective_h = local_h_stack;
        } else {
            local_h_heap.resize(static_cast<size_t>(tokens) * intermediate_size);
            effective_h = local_h_heap.data();
        }
    }

    cpu_expert_gate_up_swiglu_tbb_avx2(slot, x, effective_h, tokens, quant_map,
                                       in_features, intermediate_size, blocksize);
    cpu_expert_down_tbb_avx2(slot, effective_h, out, tokens, quant_map,
                             weight, accumulate, intermediate_size, out_features, blocksize);
}

// =========================================================================
// MLX Affine 4-bit (group_size=64, BF16 scales/biases) CPU Cold Expert Path
// =========================================================================

namespace {

#if defined(__AVX2__)

// Quantize BF16 activations to per-64 int8 [-127, 127], pre-deinterleaved into
// [even32, odd32] per group to match LSB-first 4-bit nibbles directly via
// _mm256_maddubs_epi16, while computing exact FP32 group sums for affine bias.
static void quantize_bf16_q8_mlx4_64(
    const bf16* input, int columns, int8_t* codes_eo, float* scales, float* group_sums) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i clamp_lo = _mm256_set1_epi32(-127);
    const __m256i clamp_hi = _mm256_set1_epi32(127);
    const __m256i pack_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i shuf_deint = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14,  1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14,  1, 3, 5, 7, 9, 11, 13, 15);
    for (int begin = 0, g = 0; begin < columns; begin += 64, ++g) {
        __m256 values[8];
        __m256 maximum = _mm256_setzero_ps();
        __m256 vsum0 = _mm256_setzero_ps();
        __m256 vsum1 = _mm256_setzero_ps();
        for (int i = 0; i < 8; ++i) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input + begin + i * 8));
            values[i] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
            maximum = _mm256_max_ps(maximum, _mm256_and_ps(values[i], abs_mask));
            if ((i & 1) == 0) vsum0 = _mm256_add_ps(vsum0, values[i]);
            else              vsum1 = _mm256_add_ps(vsum1, values[i]);
        }
        group_sums[g] = hsum256_ps(_mm256_add_ps(vsum0, vsum1));

        __m128 max4 = _mm_max_ps(_mm256_castps256_ps128(maximum), _mm256_extractf128_ps(maximum, 1));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        const float amax = _mm_cvtss_f32(_mm_max_ss(max4, _mm_movehdup_ps(max4)));
        scales[g] = amax / 127.0f;
        const __m256 inverse = _mm256_set1_ps(amax > 0.0f ? 127.0f / amax : 0.0f);

        auto pack32 = [&](int half) -> __m256i {
            __m256i q[4];
            for (int i = 0; i < 4; ++i) {
                const __m256 rounded = _mm256_round_ps(
                    _mm256_mul_ps(values[half * 4 + i], inverse),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                q[i] = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(rounded), clamp_lo), clamp_hi);
            }
            const __m256i q01 = _mm256_packs_epi32(q[0], q[1]);
            const __m256i q23 = _mm256_packs_epi32(q[2], q[3]);
            return _mm256_permutevar8x32_epi32(_mm256_packs_epi16(q01, q23), pack_perm);
        };
        const __m256i s0 = _mm256_shuffle_epi8(pack32(0), shuf_deint);
        const __m256i s1 = _mm256_shuffle_epi8(pack32(1), shuf_deint);
        const __m256i xq_even = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(s0, s1), _MM_SHUFFLE(3, 1, 2, 0));
        const __m256i xq_odd  = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(s0, s1), _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(codes_eo + begin), xq_even);
        _mm256_store_si256(reinterpret_cast<__m256i*>(codes_eo + begin + 32), xq_odd);
    }
}

// 4-row register-tiled MLX4 Q8-Activation64 AVX2 dot product.
// Weight nibbles are exact uint8 [0..15] (no LUT/sign/abs/unpack); max intermediate
// |p_lo + p_hi| = 4 * 15 * 127 = 7620 << 32767 (overflow-free single madd_epi16).
// Bias term b_g * x_gsum[g] is accumulated in exact vectorized FP32 outside the weight loop.
template <int Columns>
#if defined(_MSC_VER)
static __forceinline void mlx4_q8_dot_rows4(
#else
static inline __attribute__((always_inline)) void mlx4_q8_dot_rows4(
#endif
    const uint8_t* packed, const bf16* scales, const bf16* biases,
    size_t row0, size_t row1, size_t row2, size_t row3,
    const int8_t* xq_eo, const float* x_scales, const float* x_gsum,
    float* output) {
    static_assert(Columns > 0 && Columns % 64 == 0, "MLX4 Q8 requires Columns multiple of 64");
    constexpr int G = Columns / 64;
    constexpr size_t stride = Columns / 2;

    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(scales + row0 * G);
    const uint16_t* s1 = reinterpret_cast<const uint16_t*>(scales + row1 * G);
    const uint16_t* s2 = reinterpret_cast<const uint16_t*>(scales + row2 * G);
    const uint16_t* s3 = reinterpret_cast<const uint16_t*>(scales + row3 * G);

    auto init_bias_acc = [&](size_t row) -> __m256 {
        const bf16* br = biases + row * G;
        __m256 acc = _mm256_setzero_ps();
        int g = 0;
        for (; g + 8 <= G; g += 8) {
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(br + g));
            const __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw16), 16));
            acc = _mm256_fmadd_ps(bv, _mm256_loadu_ps(x_gsum + g), acc);
        }
        if (g < G) {
            float tail = 0.0f;
            for (; g < G; ++g) tail += static_cast<float>(br[g]) * x_gsum[g];
            acc = _mm256_add_ps(acc, _mm256_castps128_ps256(_mm_set_ss(tail)));
        }
        return acc;
    };

    __m256 acc0 = init_bias_acc(row0);
    __m256 acc1 = init_bias_acc(row1);
    __m256 acc2 = init_bias_acc(row2);
    __m256 acc3 = init_bias_acc(row3);

    const uint8_t* p0 = packed + row0 * stride;
    const uint8_t* p1 = packed + row1 * stride;
    const uint8_t* p2 = packed + row2 * stride;
    const uint8_t* p3 = packed + row3 * stride;

#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (int g = 0; g < G; ++g) {
        if constexpr (G >= 16) {
            if ((g & 1) == 0 && g + 4 < G) {
                const size_t pf = static_cast<size_t>(g) * 32 + 128;
                _mm_prefetch(reinterpret_cast<const char*>(p0 + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p1 + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p2 + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p3 + pf), _MM_HINT_T0);
            }
        }
        const __m256i xq_even = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq_eo + g * 64));
        const __m256i xq_odd  = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq_eo + g * 64 + 32));
        const __m128 s4 = _mm_castsi128_ps(_mm_slli_epi32(
            _mm_set_epi32(s3[g], s2[g], s1[g], s0[g]), 16));
        const __m128 factor4 = _mm_mul_ps(s4, _mm_set1_ps(x_scales[g]));

        auto step_row = [&](const uint8_t* p, __m256 fv, __m256 acc) -> __m256 {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + static_cast<size_t>(g) * 32));
            const __m256i q_lo = _mm256_and_si256(raw, mask0f);
            const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
            const __m256i p_lo = _mm256_maddubs_epi16(q_lo, xq_even);
            const __m256i p_hi = _mm256_maddubs_epi16(q_hi, xq_odd);
            const __m256i dot8 = _mm256_madd_epi16(_mm256_add_epi16(p_lo, p_hi), ones16);
            return _mm256_fmadd_ps(fv, _mm256_cvtepi32_ps(dot8), acc);
        };
        acc0 = step_row(p0, _mm256_broadcastss_ps(factor4), acc0);
        acc1 = step_row(p1, _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(1, 1, 1, 1))), acc1);
        acc2 = step_row(p2, _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(2, 2, 2, 2))), acc2);
        acc3 = step_row(p3, _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(3, 3, 3, 3))), acc3);
    }

    output[0] = hsum256_ps(acc0);
    output[1] = hsum256_ps(acc1);
    output[2] = hsum256_ps(acc2);
    output[3] = hsum256_ps(acc3);
}

// 2-row x 2-token weight-reuse pair dot product for grouped verification windows.
template <int Columns>
#if defined(_MSC_VER)
static __forceinline void mlx4_q8_dot_rows2_pair(
#else
static inline __attribute__((always_inline)) void mlx4_q8_dot_rows2_pair(
#endif
    const uint8_t* packed, const bf16* scales, const bf16* biases,
    size_t row0, size_t row1,
    const int8_t* xq_a, const float* xs_a, const float* xgs_a,
    const int8_t* xq_b, const float* xs_b, const float* xgs_b,
    float* out_a, float* out_b) {
    static_assert(Columns > 0 && Columns % 64 == 0, "MLX4 Q8 requires Columns multiple of 64");
    constexpr int G = Columns / 64;
    constexpr size_t stride = Columns / 2;

    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(scales + row0 * G);
    const uint16_t* s1 = reinterpret_cast<const uint16_t*>(scales + row1 * G);

    auto init_bias_pair = [&](size_t row, __m256& acc_a, __m256& acc_b) {
        const bf16* br = biases + row * G;
        acc_a = _mm256_setzero_ps();
        acc_b = _mm256_setzero_ps();
        int g = 0;
        for (; g + 8 <= G; g += 8) {
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(br + g));
            const __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw16), 16));
            acc_a = _mm256_fmadd_ps(bv, _mm256_loadu_ps(xgs_a + g), acc_a);
            acc_b = _mm256_fmadd_ps(bv, _mm256_loadu_ps(xgs_b + g), acc_b);
        }
        if (g < G) {
            float ta = 0.0f, tb = 0.0f;
            for (; g < G; ++g) {
                const float bv = static_cast<float>(br[g]);
                ta += bv * xgs_a[g];
                tb += bv * xgs_b[g];
            }
            acc_a = _mm256_add_ps(acc_a, _mm256_castps128_ps256(_mm_set_ss(ta)));
            acc_b = _mm256_add_ps(acc_b, _mm256_castps128_ps256(_mm_set_ss(tb)));
        }
    };

    __m256 acc0_a, acc0_b, acc1_a, acc1_b;
    init_bias_pair(row0, acc0_a, acc0_b);
    init_bias_pair(row1, acc1_a, acc1_b);

    const uint8_t* p0 = packed + row0 * stride;
    const uint8_t* p1 = packed + row1 * stride;

#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (int g = 0; g < G; ++g) {
        if constexpr (G >= 16) {
            if ((g & 1) == 0 && g + 4 < G) {
                const size_t pf = static_cast<size_t>(g) * 32 + 128;
                _mm_prefetch(reinterpret_cast<const char*>(p0 + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p1 + pf), _MM_HINT_T0);
            }
        }
        const __m256i xa_e = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq_a + g * 64));
        const __m256i xa_o = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq_a + g * 64 + 32));
        const __m256i xb_e = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq_b + g * 64));
        const __m256i xb_o = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq_b + g * 64 + 32));
        const __m128 s4 = _mm_castsi128_ps(_mm_slli_epi32(
            _mm_set_epi32(s1[g], s0[g], s1[g], s0[g]), 16));
        const __m128 xs_ab = _mm_set_ps(xs_b[g], xs_b[g], xs_a[g], xs_a[g]);
        const __m128 factor4 = _mm_mul_ps(s4, xs_ab);

        auto step_row = [&](const uint8_t* p, __m256 fa_v, __m256 fb_v, __m256& aa, __m256& ab) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + static_cast<size_t>(g) * 32));
            const __m256i q_lo = _mm256_and_si256(raw, mask0f);
            const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
            {
                const __m256i dot8 = _mm256_madd_epi16(
                    _mm256_add_epi16(_mm256_maddubs_epi16(q_lo, xa_e), _mm256_maddubs_epi16(q_hi, xa_o)), ones16);
                aa = _mm256_fmadd_ps(fa_v, _mm256_cvtepi32_ps(dot8), aa);
            }
            {
                const __m256i dot8 = _mm256_madd_epi16(
                    _mm256_add_epi16(_mm256_maddubs_epi16(q_lo, xb_e), _mm256_maddubs_epi16(q_hi, xb_o)), ones16);
                ab = _mm256_fmadd_ps(fb_v, _mm256_cvtepi32_ps(dot8), ab);
            }
        };
        step_row(p0,
                 _mm256_broadcastss_ps(factor4),
                 _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(2, 2, 2, 2))),
                 acc0_a, acc0_b);
        step_row(p1,
                 _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(1, 1, 1, 1))),
                 _mm256_broadcastss_ps(_mm_permute_ps(factor4, _MM_SHUFFLE(3, 3, 3, 3))),
                 acc1_a, acc1_b);
    }

    out_a[0] = hsum256_ps(acc0_a);
    out_a[1] = hsum256_ps(acc1_a);
    out_b[0] = hsum256_ps(acc0_b);
    out_b[1] = hsum256_ps(acc1_b);
}

template <int HiddenDim, int IntermediateDim>
static void mlx4_q8_batch_forward_impl(
    const CpuExpertTask* tasks, int count,
    const bf16* x, int tokens, bf16* h, float* out,
    CpuExpertPhaseTimings* timings,
    const CpuExpertGroup* groups, const int* members, int group_count) {
    constexpr int kXGroups = HiddenDim / 64;
    constexpr int kHGroups = IntermediateDim / 64;
    alignas(64) int8_t input_eo[4 * HiddenDim];
    alignas(64) float input_scales[4 * kXGroups];
    alignas(64) float input_gsum[4 * kXGroups];
    alignas(64) int8_t inter_eo[kMaxExpertBatchTasks * IntermediateDim];
    alignas(64) float inter_scales[kMaxExpertBatchTasks * kHGroups];
    alignas(64) float inter_gsum[kMaxExpertBatchTasks * kHGroups];

    uint64_t phase_begin = timings ? nf4_q8_phase_ns() : 0;
    for (int t = 0; t < tokens; ++t) {
        quantize_bf16_q8_mlx4_64(
            x + static_cast<size_t>(t) * HiddenDim, HiddenDim,
            input_eo + static_cast<size_t>(t) * HiddenDim,
            input_scales + static_cast<size_t>(t) * kXGroups,
            input_gsum + static_cast<size_t>(t) * kXGroups);
    }
    if (timings) {
        const uint64_t now = nf4_q8_phase_ns();
        timings->quantize_ns = now - phase_begin;
        phase_begin = now;
    }

    constexpr int gate_tile = 16;
    constexpr int down_tile = 32;
    constexpr int gate_tile_cols = IntermediateDim / gate_tile;
    constexpr int down_tile_cols = HiddenDim / down_tile;

    auto gate_tile_body = [&](int c, int begin) {
        const auto& slot = tasks[c].slot;
        const int tok = tasks[c].token;
        const int8_t* xq = input_eo + static_cast<size_t>(tok) * HiddenDim;
        const float* xs = input_scales + static_cast<size_t>(tok) * kXGroups;
        const float* xgs = input_gsum + static_cast<size_t>(tok) * kXGroups;
        bf16* h_dst = h + static_cast<size_t>(c) * IntermediateDim;
        const bf16* gu_s = slot.mlx4_gu_scales();
        const bf16* gu_b = slot.mlx4_gu_biases();

#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
        for (int row = begin; row < begin + gate_tile; row += 2) {
            float dots[4];
            mlx4_q8_dot_rows4<HiddenDim>(
                slot.gate_up_packed, gu_s, gu_b,
                row, row + IntermediateDim,
                row + 1, row + 1 + IntermediateDim,
                xq, xs, xgs, dots);
            for (int r = 0; r < 2; ++r) {
                const float g = dots[r * 2];
                const float u = dots[r * 2 + 1];
                const float denom = 1.0f + std::exp(-g);
                const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(g), _mm_set_ss(denom)));
                h_dst[row + r] = bf16(silu * u);
            }
        }
    };

    auto gate_tile_pair_body = [&](int c0, int c1, int begin) {
        const auto& slot = tasks[c0].slot;
        const int tok0 = tasks[c0].token;
        const int tok1 = tasks[c1].token;
        const int8_t* xq0 = input_eo + static_cast<size_t>(tok0) * HiddenDim;
        const float* xs0 = input_scales + static_cast<size_t>(tok0) * kXGroups;
        const float* xgs0 = input_gsum + static_cast<size_t>(tok0) * kXGroups;
        const int8_t* xq1 = input_eo + static_cast<size_t>(tok1) * HiddenDim;
        const float* xs1 = input_scales + static_cast<size_t>(tok1) * kXGroups;
        const float* xgs1 = input_gsum + static_cast<size_t>(tok1) * kXGroups;
        bf16* h_dst0 = h + static_cast<size_t>(c0) * IntermediateDim;
        bf16* h_dst1 = h + static_cast<size_t>(c1) * IntermediateDim;
        const bf16* gu_s = slot.mlx4_gu_scales();
        const bf16* gu_b = slot.mlx4_gu_biases();

#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
        for (int row = begin; row < begin + gate_tile; ++row) {
            float d0[2], d1[2];
            mlx4_q8_dot_rows2_pair<HiddenDim>(
                slot.gate_up_packed, gu_s, gu_b,
                row, row + IntermediateDim,
                xq0, xs0, xgs0, xq1, xs1, xgs1, d0, d1);
            {
                const float g = d0[0], u = d0[1];
                const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(g), _mm_set_ss(1.0f + std::exp(-g))));
                h_dst0[row] = bf16(silu * u);
            }
            {
                const float g = d1[0], u = d1[1];
                const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(g), _mm_set_ss(1.0f + std::exp(-g))));
                h_dst1[row] = bf16(silu * u);
            }
        }
    };

    auto down_tile_body = [&](int c, int begin) {
        const auto& slot = tasks[c].slot;
        const int8_t* hq = inter_eo + static_cast<size_t>(c) * IntermediateDim;
        const float* hs = inter_scales + static_cast<size_t>(c) * kHGroups;
        const float* hgs = inter_gsum + static_cast<size_t>(c) * kHGroups;
        float* o_dst = out + static_cast<size_t>(c) * HiddenDim;
        const bf16* dn_s = slot.mlx4_dn_scales();
        const bf16* dn_b = slot.mlx4_dn_biases();
        constexpr size_t dn_stride = IntermediateDim / 2;

        for (int row = begin; row < begin + down_tile; row += 4) {
            if (row + 4 < begin + down_tile) {
                const uint8_t* nxt = slot.down_packed + static_cast<size_t>(row + 4) * dn_stride;
                _mm_prefetch(reinterpret_cast<const char*>(nxt), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nxt + dn_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nxt + 2 * dn_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nxt + 3 * dn_stride), _MM_HINT_T0);
            }
            mlx4_q8_dot_rows4<IntermediateDim>(
                slot.down_packed, dn_s, dn_b,
                row, row + 1, row + 2, row + 3,
                hq, hs, hgs, o_dst + row);
        }
    };

    auto down_tile_pair_body = [&](int c0, int c1, int begin) {
        const auto& slot = tasks[c0].slot;
        const int8_t* hq0 = inter_eo + static_cast<size_t>(c0) * IntermediateDim;
        const float* hs0 = inter_scales + static_cast<size_t>(c0) * kHGroups;
        const float* hgs0 = inter_gsum + static_cast<size_t>(c0) * kHGroups;
        const int8_t* hq1 = inter_eo + static_cast<size_t>(c1) * IntermediateDim;
        const float* hs1 = inter_scales + static_cast<size_t>(c1) * kHGroups;
        const float* hgs1 = inter_gsum + static_cast<size_t>(c1) * kHGroups;
        float* o_dst0 = out + static_cast<size_t>(c0) * HiddenDim;
        float* o_dst1 = out + static_cast<size_t>(c1) * HiddenDim;
        const bf16* dn_s = slot.mlx4_dn_scales();
        const bf16* dn_b = slot.mlx4_dn_biases();

        for (int row = begin; row < begin + down_tile; row += 2) {
            mlx4_q8_dot_rows2_pair<IntermediateDim>(
                slot.down_packed, dn_s, dn_b,
                row, row + 1,
                hq0, hs0, hgs0, hq1, hs1, hgs1,
                o_dst0 + row, o_dst1 + row);
        }
    };

    struct alignas(64) GateTileCountdown {
        std::atomic<int> rem{0};
        std::atomic<int> ready_unit{-1};
    };
    GateTileCountdown gate_countdown[kMaxExpertBatchTasks];
    std::atomic<int> ready_write{0};
    const int unit_count = group_count > 0 ? group_count : count;
    const bool inline_gate_quant = (timings == nullptr);
    const bool use_completion_single_pass =
        inline_gate_quant && currentTilePool != nullptr && unit_count >= 1;
    if (inline_gate_quant) {
        for (int u = 0; u < unit_count; ++u) {
            gate_countdown[u].rem.store(gate_tile_cols, std::memory_order_relaxed);
            gate_countdown[u].ready_unit.store(-1, std::memory_order_relaxed);
        }
    }

    auto run_group_gate_tile = [&](int unit, int begin) {
        if (group_count <= 0) {
            gate_tile_body(unit, begin);
            return;
        }
        const int member_begin = groups[unit].member_begin;
        const int member_count = groups[unit].member_count;
        int mi = 0;
        for (; mi + 1 < member_count; mi += 2) {
            gate_tile_pair_body(members[member_begin + mi], members[member_begin + mi + 1], begin);
        }
        for (; mi < member_count; ++mi) {
            gate_tile_body(members[member_begin + mi], begin);
        }
    };

    auto quantize_group_unit = [&](int unit) {
        if (group_count <= 0) {
            quantize_bf16_q8_mlx4_64(
                h + static_cast<size_t>(unit) * IntermediateDim, IntermediateDim,
                inter_eo + static_cast<size_t>(unit) * IntermediateDim,
                inter_scales + static_cast<size_t>(unit) * kHGroups,
                inter_gsum + static_cast<size_t>(unit) * kHGroups);
            return;
        }
        const int member_begin = groups[unit].member_begin;
        const int member_count = groups[unit].member_count;
        for (int mi = 0; mi < member_count; ++mi) {
            const int c = members[member_begin + mi];
            quantize_bf16_q8_mlx4_64(
                h + static_cast<size_t>(c) * IntermediateDim, IntermediateDim,
                inter_eo + static_cast<size_t>(c) * IntermediateDim,
                inter_scales + static_cast<size_t>(c) * kHGroups,
                inter_gsum + static_cast<size_t>(c) * kHGroups);
        }
    };

    auto run_group_down_tile = [&](int unit, int begin) {
        if (group_count <= 0) {
            down_tile_body(unit, begin);
            return;
        }
        const int member_begin = groups[unit].member_begin;
        const int member_count = groups[unit].member_count;
        int mi = 0;
        for (; mi + 1 < member_count; mi += 2) {
            down_tile_pair_body(members[member_begin + mi], members[member_begin + mi + 1], begin);
        }
        for (; mi < member_count; ++mi) {
            down_tile_body(members[member_begin + mi], begin);
        }
    };

    if (use_completion_single_pass) {
        const int total_gate_tiles = unit_count * gate_tile_cols;
        const int total_tiles = total_gate_tiles + unit_count * down_tile_cols;
        nf4_q8_parallel_tiles(total_tiles, [&](const tbb::blocked_range<int>& range) {
            for (int tile = range.begin(); tile < range.end(); ++tile) {
                if (tile < total_gate_tiles) {
                    const int unit = tile / gate_tile_cols;
                    const int begin = (tile % gate_tile_cols) * gate_tile;
                    run_group_gate_tile(unit, begin);
                    if (gate_countdown[unit].rem.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        quantize_group_unit(unit);
                        const int dst = ready_write.fetch_add(1, std::memory_order_relaxed);
                        gate_countdown[dst].ready_unit.store(unit, std::memory_order_release);
                    }
                } else {
                    const int down_tile_idx = tile - total_gate_tiles;
                    const int dst = down_tile_idx / down_tile_cols;
                    const int begin = (down_tile_idx % down_tile_cols) * down_tile;
                    int unit = gate_countdown[dst].ready_unit.load(std::memory_order_acquire);
                    while (unit < 0) {
                        _mm_pause();
                        unit = gate_countdown[dst].ready_unit.load(std::memory_order_acquire);
                    }
                    run_group_down_tile(unit, begin);
                }
            }
        });
        return;
    }

    const int gate_chunks = nf4_q8_parallel_tiles(unit_count * gate_tile_cols,
        [&](const tbb::blocked_range<int>& range) {
            for (int tile = range.begin(); tile < range.end(); ++tile) {
                const int unit = tile / gate_tile_cols;
                const int begin = (tile % gate_tile_cols) * gate_tile;
                run_group_gate_tile(unit, begin);
                if (inline_gate_quant &&
                    gate_countdown[unit].rem.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    quantize_group_unit(unit);
                }
            }
        });
    if (timings) {
        const uint64_t now = nf4_q8_phase_ns();
        timings->gate_up_ns = now - phase_begin;
        timings->gate_chunks = gate_chunks;
        phase_begin = now;
    }
    if (!inline_gate_quant) {
        for (int c = 0; c < count; ++c) {
            quantize_bf16_q8_mlx4_64(
                h + static_cast<size_t>(c) * IntermediateDim, IntermediateDim,
                inter_eo + static_cast<size_t>(c) * IntermediateDim,
                inter_scales + static_cast<size_t>(c) * kHGroups,
                inter_gsum + static_cast<size_t>(c) * kHGroups);
        }
    }
    if (timings) {
        const uint64_t now = nf4_q8_phase_ns();
        timings->quantize_ns += now - phase_begin;
        phase_begin = now;
    }
    const int down_chunks = nf4_q8_parallel_tiles(unit_count * down_tile_cols,
        [&](const tbb::blocked_range<int>& range) {
            for (int tile = range.begin(); tile < range.end(); ++tile) {
                const int unit = tile / down_tile_cols;
                const int begin = (tile % down_tile_cols) * down_tile;
                run_group_down_tile(unit, begin);
            }
        });
    if (timings) {
        timings->down_ns = nf4_q8_phase_ns() - phase_begin;
        timings->down_chunks = down_chunks;
    }
}

#else

inline float mlx4_dot_row_scalar(
    const uint8_t* packed_row,
    const bf16* scales_row,
    const bf16* biases_row,
    const float* x_f32,
    const float* x_group_sum,
    int k_dim) {
    const int num_groups = k_dim / 64;
    float total = 0.0f;
    for (int g = 0; g < num_groups; ++g) {
        const uint8_t* gp = packed_row + static_cast<size_t>(g) * 32;
        const float* gx = x_f32 + static_cast<size_t>(g) * 64;
        const float sc = static_cast<float>(scales_row[g]);
        const float bi = static_cast<float>(biases_row[g]);
        float dot = 0.0f;
        for (int b = 0; b < 32; ++b) {
            const uint8_t byte = gp[b];
            dot += static_cast<float>(byte & 0x0Fu) * gx[2 * b] +
                   static_cast<float>(byte >> 4) * gx[2 * b + 1];
        }
        total += dot * sc + x_group_sum[g] * bi;
    }
    return total;
}

void compute_group_sums_64_scalar(const float* x, float* sums, int num_groups) {
    for (int g = 0; g < num_groups; ++g) {
        const float* gx = x + static_cast<size_t>(g) * 64;
        float s = 0.0f;
        for (int i = 0; i < 64; ++i) s += gx[i];
        sums[g] = s;
    }
}

#endif

void mlx4_cpu_batch_forward(
    const CpuExpertTask* tasks, int count,
    const bf16* x, int tokens, bf16* h, float* out,
    CpuExpertPhaseTimings* timings,
    const CpuExpertGroup* groups, const int* members, int group_count,
    int hidden_dim, int intermediate_dim) {
#if defined(__AVX2__)
    if (hidden_dim == 2048 && intermediate_dim == 512) {
        mlx4_q8_batch_forward_impl<2048, 512>(
            tasks, count, x, tokens, h, out, timings, groups, members, group_count);
        return;
    }
    if (hidden_dim == 2560 && intermediate_dim == 640) {
        mlx4_q8_batch_forward_impl<2560, 640>(
            tasks, count, x, tokens, h, out, timings, groups, members, group_count);
        return;
    }
    throw std::invalid_argument("Unsupported MLX4 CPU expert geometry");
#else
    (void)timings; (void)groups; (void)members; (void)group_count;
    alignas(64) float x_f32[4 * kHiddenDim];
    alignas(64) float x_gsum[4 * (kHiddenDim / 64)];
    alignas(64) float h_f32[kMaxExpertBatchTasks * kIntermediateDim];
    alignas(64) float h_gsum[kMaxExpertBatchTasks * (kIntermediateDim / 64)];

    const int x_groups = hidden_dim / 64;
    const int h_groups = intermediate_dim / 64;
    const int gu_half_k = hidden_dim / 2;
    const int dn_half_k = intermediate_dim / 2;

    convert_bf16_to_f32(x, x_f32, tokens * hidden_dim);
    for (int t = 0; t < tokens; ++t) {
        compute_group_sums_64_scalar(x_f32 + static_cast<size_t>(t) * hidden_dim,
                                     x_gsum + static_cast<size_t>(t) * x_groups, x_groups);
    }

    constexpr int gate_tile = 16;
    const int gate_tiles_per_exp = intermediate_dim / gate_tile;
    nf4_q8_parallel_tiles(count * gate_tiles_per_exp, [&](const tbb::blocked_range<int>& range) {
        for (int tile = range.begin(); tile < range.end(); ++tile) {
            const int c = tile / gate_tiles_per_exp;
            const int row0 = (tile % gate_tiles_per_exp) * gate_tile;
            const auto& slot = tasks[c].slot;
            const int tok = tasks[c].token;
            const float* xv = x_f32 + static_cast<size_t>(tok) * hidden_dim;
            const float* xs = x_gsum + static_cast<size_t>(tok) * x_groups;
            bf16* h_dst = h + static_cast<size_t>(c) * intermediate_dim;
            float* hf_dst = h_f32 + static_cast<size_t>(c) * intermediate_dim;
            const bf16* gu_s = slot.mlx4_gu_scales();
            const bf16* gu_b = slot.mlx4_gu_biases();

            for (int r = row0; r < row0 + gate_tile; ++r) {
                const float g = mlx4_dot_row_scalar(
                    slot.gate_up_packed + static_cast<size_t>(r) * gu_half_k,
                    gu_s + static_cast<size_t>(r) * x_groups,
                    gu_b + static_cast<size_t>(r) * x_groups,
                    xv, xs, hidden_dim);
                const float u = mlx4_dot_row_scalar(
                    slot.gate_up_packed + static_cast<size_t>(r + intermediate_dim) * gu_half_k,
                    gu_s + static_cast<size_t>(r + intermediate_dim) * x_groups,
                    gu_b + static_cast<size_t>(r + intermediate_dim) * x_groups,
                    xv, xs, hidden_dim);
                const float sw = (g / (1.0f + std::exp(-g))) * u;
                const bf16 sw_b = bf16(sw);
                h_dst[r] = sw_b;
                hf_dst[r] = static_cast<float>(sw_b);
            }
        }
    });

    for (int c = 0; c < count; ++c) {
        compute_group_sums_64_scalar(h_f32 + static_cast<size_t>(c) * intermediate_dim,
                                     h_gsum + static_cast<size_t>(c) * h_groups, h_groups);
    }

    constexpr int down_tile = 32;
    const int down_tiles_per_exp = hidden_dim / down_tile;
    nf4_q8_parallel_tiles(count * down_tiles_per_exp, [&](const tbb::blocked_range<int>& range) {
        for (int tile = range.begin(); tile < range.end(); ++tile) {
            const int c = tile / down_tiles_per_exp;
            const int row0 = (tile % down_tiles_per_exp) * down_tile;
            const auto& slot = tasks[c].slot;
            const float* hv = h_f32 + static_cast<size_t>(c) * intermediate_dim;
            const float* hs = h_gsum + static_cast<size_t>(c) * h_groups;
            float* o_dst = out + static_cast<size_t>(c) * hidden_dim;
            const bf16* dn_s = slot.mlx4_dn_scales();
            const bf16* dn_b = slot.mlx4_dn_biases();

            for (int r = row0; r < row0 + down_tile; ++r) {
                o_dst[r] = mlx4_dot_row_scalar(
                    slot.down_packed + static_cast<size_t>(r) * dn_half_k,
                    dn_s + static_cast<size_t>(r) * h_groups,
                    dn_b + static_cast<size_t>(r) * h_groups,
                    hv, hs, intermediate_dim);
            }
        }
    });
#endif
}

} // namespace

// =========================================================================
// General Dispatch Entry Points
// =========================================================================

void cpu_expert_batch_forward(const CpuExpertTask* tasks, int count,
    const bf16* x, int tokens, bf16* h, float* out, const float* quant_map, CpuKernelBackend backend,
    CpuExpertPhaseTimings* timings, bool nf4_scale_shift, std::optional<bool> a64_specialize_override,
    std::optional<bool> a64_row2_override, std::optional<bool> per_expert_dag_override,
    const CpuExpertDagTestHooks* dag_test_hooks,
    int hidden_dim, int intermediate_dim) {
    if (timings) *timings = {};
    if (count < 0 || count > kMaxExpertBatchTasks || tokens < 1 || tokens > 4)
        throw std::invalid_argument("CPU expert batch exceeds m=4/tasks=40 capacity");
    if (count == 0) return;
    if (!tasks || !x || !h || !out) throw std::invalid_argument("Null CPU expert batch buffer");
    if (!is_supported_cpu_dims(hidden_dim, intermediate_dim))
        throw std::invalid_argument("Unsupported CPU expert batch geometry");
    for (int c = 0; c < count; ++c)
        if (tasks[c].token < 0 || tasks[c].token >= tokens || !tasks[c].slot.gate_up_packed || !tasks[c].slot.down_packed)
            throw std::invalid_argument("Invalid CPU expert batch task");
    if (tasks[0].slot.is_mlx4()) {
        mlx4_cpu_batch_forward(tasks, count, x, tokens, h, out, timings, nullptr, nullptr, 0,
                               hidden_dim, intermediate_dim);
        return;
    }
#if defined(__AVX2__)
    if (backend == CpuKernelBackend::Nf4Q8Activation64Avx2 || backend == CpuKernelBackend::Nf4Q8Avx2 || backend == CpuKernelBackend::Nf4Q8Row4Avx2 ||
        backend == CpuKernelBackend::Nf4Q8Block64Avx2) {
        static const bool a64_specialize = aila::env::read_flag("AILA_Q4E_CPU_A64_SPECIALIZE", true);
        static const bool a64_row2 = aila::env::read_flag("AILA_Q4E_CPU_A64_ROW2", true);
        nf4_q8_batch_forward(tasks, count, x, tokens, h, out, resolve_quant_map(quant_map),
            backend == CpuKernelBackend::Nf4Q8Row4Avx2, backend == CpuKernelBackend::Nf4Q8Block64Avx2,
            backend == CpuKernelBackend::Nf4Q8Activation64Avx2, timings, nf4_scale_shift,
            a64_specialize_override.value_or(a64_specialize), a64_row2_override.value_or(a64_row2),
            per_expert_dag_override.value_or(false), dag_test_hooks,
            nullptr, nullptr, 0, hidden_dim, intermediate_dim);
        return;
    }
    alignas(64) float input[4 * kHiddenDim];
    alignas(64) float inter[kMaxExpertBatchTasks * kIntermediateDim];
    const bool prepared = backend == CpuKernelBackend::GpuOrderPreparedAvx2;
    if (prepared) {
        for (int t = 0; t < tokens; ++t)
            for (int col = 0; col < hidden_dim; ++col)
                input[t * hidden_dim + lane_input_index(col)] = static_cast<float>(x[t * hidden_dim + col]);
    } else convert_bf16_to_f32(x, input, tokens * hidden_dim);
    const float* qmap = resolve_quant_map(quant_map);
    const bool ordered = prepared || backend == CpuKernelBackend::GpuOrderAvx2;
    if (!ordered && backend != CpuKernelBackend::Avx2 && backend != CpuKernelBackend::TbbAvx2 && backend != CpuKernelBackend::Auto)
        throw std::invalid_argument("CPU batch supports AVX2 or GPU-order arithmetic");
    constexpr int gate_tile = 16, down_tile = 32;
    tbb::parallel_for(tbb::blocked_range<int>(0, count * (intermediate_dim / gate_tile), 1),
        [&](const tbb::blocked_range<int>& range) {
            for (int tile = range.begin(); tile < range.end(); ++tile) {
                const int c = tile / (intermediate_dim / gate_tile);
                const int begin = tile % (intermediate_dim / gate_tile) * gate_tile;
                const auto& slot = tasks[c].slot;
                const auto* values = input + tasks[c].token * hidden_dim;
                auto* result = h + c * intermediate_dim;
                if (!ordered) {
                    cpu_expert_gate_up_swiglu_avx2_impl(slot, values, result, begin, begin + gate_tile, 1, qmap, hidden_dim, intermediate_dim, 64);
                } else for (int row = begin; row < begin + gate_tile; ++row) {
                    const float gate = prepared
                        ? gpu_order_dot_prepared(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested, row, values, hidden_dim, qmap)
                        : gpu_order_dot(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested, row, values, hidden_dim, qmap);
                    const float up = prepared
                        ? gpu_order_dot_prepared(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested, row + intermediate_dim, values, hidden_dim, qmap)
                        : gpu_order_dot(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested, row + intermediate_dim, values, hidden_dim, qmap);
                    const float denominator = 1.0f + std::exp(-gate);
                    const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
                    result[row] = bf16(silu * up);
                }
                if (prepared) {
                    for (int row = begin; row < begin + gate_tile; ++row)
                        inter[c * intermediate_dim + lane_input_index(row)] = static_cast<float>(result[row]);
                } else convert_bf16_to_f32(result + begin, inter + c * intermediate_dim + begin, gate_tile);
            }
        });
    tbb::parallel_for(tbb::blocked_range<int>(0, count * (hidden_dim / down_tile), 1),
        [&](const tbb::blocked_range<int>& range) {
            for (int tile = range.begin(); tile < range.end(); ++tile) {
                const int c = tile / (hidden_dim / down_tile);
                const int begin = tile % (hidden_dim / down_tile) * down_tile;
                const auto& slot = tasks[c].slot;
                const auto* values = inter + c * intermediate_dim;
                auto* result = out + c * hidden_dim;
                if (!ordered) {
                    cpu_expert_down_avx2_impl(slot, values, result, begin, begin + down_tile, 1, qmap, 1.0f, false, intermediate_dim, hidden_dim, 64);
                } else for (int row = begin; row < begin + down_tile; ++row)
                    result[row] = prepared
                        ? gpu_order_dot_prepared(slot.down_packed, slot.down_absmax, slot.down_nested, row, values, intermediate_dim, qmap)
                        : gpu_order_dot(slot.down_packed, slot.down_absmax, slot.down_nested, row, values, intermediate_dim, qmap);
            }
        });
#else
    throw std::runtime_error("CPU expert batch requires AVX2/FMA");
#endif
}

void cpu_expert_batch_forward_groups(const CpuExpertGroup* groups, int group_count,
    const int* members, const CpuExpertTask* tasks, int pair_count,
    const bf16* x, int tokens, bf16* h, float* out, const float* quant_map,
    CpuKernelBackend backend, CpuExpertPhaseTimings* timings, bool nf4_scale_shift,
    int hidden_dim, int intermediate_dim) {
    if (timings) *timings = {};
    if (!groups || !members || !tasks || !x || !h || !out)
        throw std::invalid_argument("Null grouped CPU expert batch buffer");
    if (group_count < 1 || group_count > kMaxExpertBatchTasks)
        throw std::invalid_argument("Grouped CPU expert batch count out of range");
    if (pair_count < group_count || pair_count > kMaxExpertBatchTasks)
        throw std::invalid_argument("Grouped CPU expert pair count out of range");
    if (tokens < 1 || tokens > 4)
        throw std::invalid_argument("CPU expert batch exceeds m=4 capacity");
    if (!is_supported_cpu_dims(hidden_dim, intermediate_dim))
        throw std::invalid_argument("Unsupported grouped CPU expert batch geometry");
    alignas(64) std::array<int, kMaxExpertBatchTasks> seen{};
    int covered = 0;
    for (int g = 0; g < group_count; ++g) {
        const int member_begin = groups[g].member_begin, member_count = groups[g].member_count;
        if (!groups[g].slot.gate_up_packed || !groups[g].slot.down_packed)
            throw std::invalid_argument("Invalid grouped CPU expert slot");
        if (member_begin < 0 || member_count < 1 || member_count > 4 || member_begin + member_count > pair_count)
            throw std::invalid_argument("Invalid grouped CPU expert member span");
        for (int mi = 0; mi < member_count; ++mi) {
            const int p = members[member_begin + mi];
            if (p < 0 || p >= pair_count || seen[p])
                throw std::invalid_argument("Grouped CPU expert members must cover each pair exactly once");
            seen[p] = 1; ++covered;
            if (tasks[p].token < 0 || tasks[p].token >= tokens)
                throw std::invalid_argument("Invalid grouped CPU expert task token");
        }
    }
    if (covered != pair_count)
        throw std::invalid_argument("Grouped CPU expert members must cover each pair exactly once");
    if (tasks[0].slot.is_mlx4()) {
        mlx4_cpu_batch_forward(tasks, pair_count, x, tokens, h, out, timings,
                               groups, members, group_count, hidden_dim, intermediate_dim);
        return;
    }
#if defined(__AVX2__)
    const bool nf4_q8_family = backend == CpuKernelBackend::Nf4Q8Avx2 ||
        backend == CpuKernelBackend::Nf4Q8Row4Avx2 ||
        backend == CpuKernelBackend::Nf4Q8Block64Avx2 ||
        backend == CpuKernelBackend::Nf4Q8Activation64Avx2;
    if (!nf4_q8_family) {
        // Grouping is implemented for the NF4-Q8 family (the production cold
        // service). Every other backend keeps its exact ungrouped bytes.
        cpu_expert_batch_forward(tasks, pair_count, x, tokens, h, out, quant_map, backend, timings, nf4_scale_shift,
            std::nullopt, std::nullopt, std::nullopt, nullptr, hidden_dim, intermediate_dim);
        return;
    }
    static const bool a64_specialize = aila::env::read_flag("AILA_Q4E_CPU_A64_SPECIALIZE", true);
    static const bool a64_row2 = aila::env::read_flag("AILA_Q4E_CPU_A64_ROW2", true);
    nf4_q8_batch_forward(tasks, pair_count, x, tokens, h, out, resolve_quant_map(quant_map),
        backend == CpuKernelBackend::Nf4Q8Row4Avx2, backend == CpuKernelBackend::Nf4Q8Block64Avx2,
        backend == CpuKernelBackend::Nf4Q8Activation64Avx2, timings, nf4_scale_shift,
        a64_specialize, a64_row2, false, nullptr, groups, members, group_count,
        hidden_dim, intermediate_dim);
#else
    throw std::runtime_error("CPU expert batch requires AVX2/FMA");
#endif
}

void cpu_expert_gate_up_swiglu(
    const MoeExpertSlotHost& slot,
    const bf16* x,
    bf16* h,
    int tokens,
    const float* quant_map,
    int in_features,
    int intermediate_size,
    int blocksize,
    CpuKernelBackend backend) {
    switch (backend) {
        case CpuKernelBackend::Nf4Q8Activation64Avx2:
        case CpuKernelBackend::Nf4Q8Block64Avx2:
        case CpuKernelBackend::Nf4Q8Row4Avx2:
        case CpuKernelBackend::Nf4Q8Avx2:
        case CpuKernelBackend::GpuOrderPreparedAvx2:
            throw std::invalid_argument("GpuOrderPreparedAvx2 requires cpu_expert_batch_forward");
        case CpuKernelBackend::GpuOrderAvx2:
#if defined(__AVX2__)
            gpu_order_gate_up(slot, x, h, tokens, quant_map, in_features, intermediate_size, blocksize);
            break;
#else
            throw std::runtime_error("GpuOrderAvx2 requires AVX2/FMA");
#endif
        case CpuKernelBackend::Scalar:
            cpu_expert_gate_up_swiglu_scalar(slot, x, h, tokens, quant_map, in_features, intermediate_size, blocksize);
            break;
        case CpuKernelBackend::Avx2:
            cpu_expert_gate_up_swiglu_avx2(slot, x, h, tokens, quant_map, in_features, intermediate_size, blocksize);
            break;
        case CpuKernelBackend::TbbAvx2:
        case CpuKernelBackend::Auto:
        default:
            cpu_expert_gate_up_swiglu_tbb_avx2(slot, x, h, tokens, quant_map, in_features, intermediate_size, blocksize);
            break;
    }
}

void cpu_expert_down(
    const MoeExpertSlotHost& slot,
    const bf16* h,
    float* out,
    int tokens,
    const float* quant_map,
    float weight,
    bool accumulate,
    int intermediate_size,
    int out_features,
    int blocksize,
    CpuKernelBackend backend) {
    switch (backend) {
        case CpuKernelBackend::Nf4Q8Activation64Avx2:
        case CpuKernelBackend::Nf4Q8Block64Avx2:
        case CpuKernelBackend::Nf4Q8Row4Avx2:
        case CpuKernelBackend::Nf4Q8Avx2:
        case CpuKernelBackend::GpuOrderPreparedAvx2:
            throw std::invalid_argument("GpuOrderPreparedAvx2 requires cpu_expert_batch_forward");
        case CpuKernelBackend::GpuOrderAvx2:
#if defined(__AVX2__)
            gpu_order_down(slot, h, out, tokens, quant_map, weight, accumulate, intermediate_size, out_features, blocksize);
            break;
#else
            throw std::runtime_error("GpuOrderAvx2 requires AVX2/FMA");
#endif
        case CpuKernelBackend::Scalar:
            cpu_expert_down_scalar(slot, h, out, tokens, quant_map, weight, accumulate,
                                   intermediate_size, out_features, blocksize);
            break;
        case CpuKernelBackend::Avx2:
            cpu_expert_down_avx2(slot, h, out, tokens, quant_map, weight, accumulate,
                                 intermediate_size, out_features, blocksize);
            break;
        case CpuKernelBackend::TbbAvx2:
        case CpuKernelBackend::Auto:
        default:
            cpu_expert_down_tbb_avx2(slot, h, out, tokens, quant_map, weight, accumulate,
                                     intermediate_size, out_features, blocksize);
            break;
    }
}

void cpu_expert_forward(
    const MoeExpertSlotHost& slot,
    const bf16* x,
    float* out,
    int tokens,
    bf16* scratch_h,
    const float* quant_map,
    float weight,
    bool accumulate,
    int in_features,
    int intermediate_size,
    int out_features,
    int blocksize,
    CpuKernelBackend backend) {
    switch (backend) {
        case CpuKernelBackend::Nf4Q8Activation64Avx2:
        case CpuKernelBackend::Nf4Q8Block64Avx2:
        case CpuKernelBackend::Nf4Q8Row4Avx2:
        case CpuKernelBackend::Nf4Q8Avx2:
        case CpuKernelBackend::GpuOrderPreparedAvx2:
            throw std::invalid_argument("GpuOrderPreparedAvx2 requires cpu_expert_batch_forward");
        case CpuKernelBackend::GpuOrderAvx2: {
            if (!slot.gate_up_packed || !slot.down_packed || !x || !out || tokens <= 0) return;
            alignas(64) bf16 local_h[4 * kIntermediateDim];
            bf16* effective_h = scratch_h ? scratch_h : local_h;
            cpu_expert_gate_up_swiglu(slot, x, effective_h, tokens, quant_map, in_features, intermediate_size, blocksize, backend);
            cpu_expert_down(slot, effective_h, out, tokens, quant_map, weight, accumulate, intermediate_size, out_features, blocksize, backend);
            break;
        }
        case CpuKernelBackend::Scalar:
            cpu_expert_forward_scalar(slot, x, out, tokens, scratch_h, quant_map, weight, accumulate,
                                      in_features, intermediate_size, out_features, blocksize);
            break;
        case CpuKernelBackend::Avx2:
            cpu_expert_forward_avx2(slot, x, out, tokens, scratch_h, quant_map, weight, accumulate,
                                    in_features, intermediate_size, out_features, blocksize);
            break;
        case CpuKernelBackend::TbbAvx2:
        case CpuKernelBackend::Auto:
        default:
            cpu_expert_forward_tbb_avx2(slot, x, out, tokens, scratch_h, quant_map, weight, accumulate,
                                        in_features, intermediate_size, out_features, blocksize);
            break;
    }
}

} // namespace cpu
} // namespace ops
