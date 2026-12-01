#include "Bnb4EsimdGemv.hpp"

#include <sycl/ext/intel/esimd.hpp>
#if defined(AILA_HAS_LEVEL_ZERO)
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ops {

namespace esimd = sycl::ext::intel::esimd;
template <typename T, int N>
using esimd_simd = sycl::ext::intel::esimd::simd<T, N>;
using bf16 = sycl::ext::oneapi::bfloat16;
using fp16 = sycl::half;

namespace {

inline constexpr float kStandardNf4Lut[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f,
};

constexpr int kLut256Half2Bytes = 256 * 4; // 1024 B

// Zero-SLM pure-register 4-level merge tree for standard NF4 LUT.
// Produces bit-identical fp16 values to the 1KB SLM byte-pair LUT while running
// purely on ALU, allowing 50/50 LSU(SLM) + ALU overlap.
SYCL_ESIMD_FUNCTION inline esimd_simd<fp16, 32> decode_std_nf4_h32(esimd_simd<uint8_t, 32> nib) {
    auto m0 = (nib & uint8_t(1)) != uint8_t(0);
    auto m1 = (nib & uint8_t(2)) != uint8_t(0);
    auto m2 = (nib & uint8_t(4)) != uint8_t(0);
    auto m3 = (nib & uint8_t(8)) != uint8_t(0);
    esimd_simd<fp16, 32> t0 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[1])),  esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[0])),  m0);
    esimd_simd<fp16, 32> t1 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[3])),  esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[2])),  m0);
    esimd_simd<fp16, 32> t2 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[5])),  esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[4])),  m0);
    esimd_simd<fp16, 32> t3 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[7])),  esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[6])),  m0);
    esimd_simd<fp16, 32> t4 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[9])),  esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[8])),  m0);
    esimd_simd<fp16, 32> t5 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[11])), esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[10])), m0);
    esimd_simd<fp16, 32> t6 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[13])), esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[12])), m0);
    esimd_simd<fp16, 32> t7 = esimd::merge(
        esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[15])), esimd_simd<fp16, 32>(fp16(kStandardNf4Lut[14])), m0);
    esimd_simd<fp16, 32> u0 = esimd::merge(t1, t0, m1);
    esimd_simd<fp16, 32> u1 = esimd::merge(t3, t2, m1);
    esimd_simd<fp16, 32> u2 = esimd::merge(t5, t4, m1);
    esimd_simd<fp16, 32> u3 = esimd::merge(t7, t6, m1);
    esimd_simd<fp16, 32> v0 = esimd::merge(u1, u0, m2);
    esimd_simd<fp16, 32> v1 = esimd::merge(u3, u2, m2);
    return esimd::merge(v1, v0, m3);
}

SYCL_ESIMD_FUNCTION inline float reduce_simd32(esimd_simd<float, 32>& v) {
    esimd_simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    esimd_simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
    esimd_simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    esimd_simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

// Standard NF4 GEMV with 50/50 SLM-Gather + ALU-Tree pipelined overlap,
// merged 256B X loads (StaticRows == 1), and dual accumulators.
template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
SYCL_ESIMD_FUNCTION inline void esimd_nf4_gemv_std_ovl_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const bf16* X,
    bf16* Y,
    int N,
    int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    constexpr int kSlmBytes = kLut256Half2Bytes + (KSplit > 1 ? kWgThreads * StaticRows * 4 : 0);
    esimd::slm_init<kSlmBytes>();

    const int lid = static_cast<int>(it.get_local_linear_id());
    for (int b = lid; b < 256; b += kWgThreads) {
        const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(kStandardNf4Lut[(b >> 4) & 0xF]));
        const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(kStandardNf4Lut[b & 0xF]));
        esimd::slm_scalar_store<uint32_t>(
            b * 4, static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
    }
    esimd::barrier();

    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int n = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
    if (n >= N) return;

    const int half_k = K >> 1;
    const int num_groups = K >> 6; // group_size == 64
    const uint8_t* w_row = W_packed + static_cast<size_t>(n) * half_k;
    const size_t s_off = static_cast<size_t>(n) * num_groups;

    constexpr int kSubs = BlockBytes / 32;  // 4 (128B/256el) or 8 (256B/512el)
    constexpr int kPairs = kSubs / 2;       // 2 or 4
    constexpr int kKShift = (BlockBytes == 256) ? 9 : 8;
    constexpr int kGShift = (BlockBytes == 256) ? 3 : 2;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, BlockBytes> {
        auto u = esimd::block_load<uint32_t, BlockBytes / 4>(
            reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_s = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, kSubs> {
        if constexpr (ScaleBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, kSubs>(
                static_cast<const bf16*>(scales) + s_off + g, props_s));
        } else {
            return esimd::block_load<float, kSubs>(
                static_cast<const float*>(scales) + s_off + g, props_s);
        }
    };

    esimd_simd<float, 32> acc0[StaticRows];
    esimd_simd<float, 32> acc1[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    auto process_blk = [&](esimd_simd<uint8_t, BlockBytes>& wb, int k_base,
                           esimd_simd<float, kSubs>& scv) SYCL_ESIMD_FUNCTION {
        esimd_simd<uint32_t, 32> pairs_cur = esimd::slm_gather<uint32_t, 32>(
            esimd::convert<uint32_t>(wb.template select<32, 1>(0).read()) << 2);
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const int s0 = p * 2;
            const int s1 = p * 2 + 1;
            const int k0 = k_base + (s0 << 6);
            const float sc0 = scv[s0];
            const float sc1 = scv[s1];

            if constexpr (StaticRows == 1) {
                // Issue the 256B X load BEFORE the ALU merge tree so both
                // pairs_cur (SLM) and xu (L1/L2) fly concurrently with ALU!
                auto xu = esimd::block_load<uint32_t, 64>(
                    reinterpret_cast<const uint32_t*>(X + k0), props_x64);
                esimd_simd<uint8_t, 32> raw1 = wb.template select<32, 1>(s1 * 32).read();
                esimd_simd<float, 32> w1e = esimd::convert<float>(decode_std_nf4_h32(raw1 >> uint8_t(4)));
                esimd_simd<float, 32> w1o = esimd::convert<float>(decode_std_nf4_h32(raw1 & uint8_t(0xF)));

                esimd_simd<uint32_t, 32> pairs_nxt;
                if (p < kPairs - 1) {
                    pairs_nxt = esimd::slm_gather<uint32_t, 32>(
                        esimd::convert<uint32_t>(wb.template select<32, 1>((s0 + 2) * 32).read()) << 2);
                }

                auto x128 = xu.template bit_cast_view<bf16>();
                acc1[0] += (w1e * esimd::convert<float>(x128.template select<32, 2>(64).read())
                          + w1o * esimd::convert<float>(x128.template select<32, 2>(65).read())) * sc1;
                auto h0 = pairs_cur.template bit_cast_view<fp16>();
                acc0[0] += (esimd::convert<float>(h0.template select<32, 1>(0).read())
                                * esimd::convert<float>(x128.template select<32, 1>(0).read())
                          + esimd::convert<float>(h0.template select<32, 1>(32).read())
                                * esimd::convert<float>(x128.template select<32, 1>(32).read())) * sc0;

                if (p < kPairs - 1) {
                    pairs_cur = pairs_nxt;
                }
            } else {
                esimd_simd<uint8_t, 32> raw1 = wb.template select<32, 1>(s1 * 32).read();
                esimd_simd<float, 32> w1e = esimd::convert<float>(decode_std_nf4_h32(raw1 >> uint8_t(4)));
                esimd_simd<float, 32> w1o = esimd::convert<float>(decode_std_nf4_h32(raw1 & uint8_t(0xF)));

                esimd_simd<uint32_t, 32> pairs_nxt;
                if (p < kPairs - 1) {
                    pairs_nxt = esimd::slm_gather<uint32_t, 32>(
                        esimd::convert<uint32_t>(wb.template select<32, 1>((s0 + 2) * 32).read()) << 2);
                }

                auto h0 = pairs_cur.template bit_cast_view<fp16>();
                esimd_simd<float, 32> w0_lo = esimd::convert<float>(h0.template select<32, 1>(0).read());
                esimd_simd<float, 32> w0_hi = esimd::convert<float>(h0.template select<32, 1>(32).read());
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    auto xu = esimd::block_load<uint32_t, 64>(
                        reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(r) * K + k0), props_x64);
                    auto x128 = xu.template bit_cast_view<bf16>();
                    acc1[r] += (w1e * esimd::convert<float>(x128.template select<32, 2>(64).read())
                              + w1o * esimd::convert<float>(x128.template select<32, 2>(65).read())) * sc1;
                    acc0[r] += (w0_lo * esimd::convert<float>(x128.template select<32, 1>(0).read())
                              + w0_hi * esimd::convert<float>(x128.template select<32, 1>(32).read())) * sc0;
                }

                if (p < kPairs - 1) {
                    pairs_cur = pairs_nxt;
                }
            }
        }
    };

    const int total_blks = K >> kKShift;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (b_start < b_end) {
        auto w_cur = load_w(b_start << kKShift);
        auto s_cur = load_s(b_start << kGShift);
        for (int b = b_start; b < b_end - 1; ++b) {
            auto w_nxt = load_w((b + 1) << kKShift);
            auto s_nxt = load_s((b + 1) << kGShift);
            process_blk(w_cur, b << kKShift, s_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        process_blk(w_cur, (b_end - 1) << kKShift, s_cur);
    }

    float sums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        esimd_simd<float, 32> acc = acc0[r] + acc1[r];
        sums[r] = reduce_simd32(acc);
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            Y[static_cast<size_t>(r) * N + n] = bf16(sums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>(kLut256Half2Bytes + (lid * StaticRows + r) * 4, sums[r]);
        }
        esimd::barrier();
        if (k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float total = sums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    total += esimd::slm_scalar_load<float>(
                        kLut256Half2Bytes + ((local_row * KSplit + t) * StaticRows + r) * 4);
                }
                Y[static_cast<size_t>(r) * N + n] = bf16(total);
            }
        }
    }
}

// Generic custom-quant-map NF4 GEMV using the 1KB SLM byte-pair LUT.
template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
SYCL_ESIMD_FUNCTION inline void esimd_nf4_gemv_custom_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const float* qmap,
    const bf16* X,
    bf16* Y,
    int N,
    int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    constexpr int kSlmBytes = kLut256Half2Bytes + (KSplit > 1 ? kWgThreads * StaticRows * 4 : 0);
    esimd::slm_init<kSlmBytes>();

    const int lid = static_cast<int>(it.get_local_linear_id());
    for (int b = lid; b < 256; b += kWgThreads) {
        const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(qmap[(b >> 4) & 0xF]));
        const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(qmap[b & 0xF]));
        esimd::slm_scalar_store<uint32_t>(
            b * 4, static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
    }
    esimd::barrier();

    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int n = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
    if (n >= N) return;

    const int half_k = K >> 1;
    const int num_groups = K >> 6;
    const uint8_t* w_row = W_packed + static_cast<size_t>(n) * half_k;
    const size_t s_off = static_cast<size_t>(n) * num_groups;

    constexpr int kSubs = BlockBytes / 32;
    constexpr int kKShift = (BlockBytes == 256) ? 9 : 8;
    constexpr int kGShift = (BlockBytes == 256) ? 3 : 2;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w = [&](int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, BlockBytes> {
        auto u = esimd::block_load<uint32_t, BlockBytes / 4>(
            reinterpret_cast<const uint32_t*>(w_row + (k >> 1)), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_s = [&](int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, kSubs> {
        if constexpr (ScaleBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, kSubs>(
                static_cast<const bf16*>(scales) + s_off + g, props_s));
        } else {
            return esimd::block_load<float, kSubs>(
                static_cast<const float*>(scales) + s_off + g, props_s);
        }
    };

    esimd_simd<float, 32> acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) acc[r] = 0.0f;

    auto process_blk = [&](esimd_simd<uint8_t, BlockBytes>& wb, int k_base,
                           esimd_simd<float, kSubs>& scv) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
            const int k = k_base + (sub << 6);
            const float sc = scv[sub];
            esimd_simd<uint32_t, 32> off =
                esimd::convert<uint32_t>(wb.template select<32, 1>(sub * 32).read()) << 2;
            esimd_simd<uint32_t, 32> pairs = esimd::slm_gather<uint32_t, 32>(off);
            auto w_h64 = pairs.template bit_cast_view<fp16>();
            esimd_simd<float, 32> w_lo = esimd::convert<float>(w_h64.template select<32, 1>(0).read());
            esimd_simd<float, 32> w_hi = esimd::convert<float>(w_h64.template select<32, 1>(32).read());
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                esimd_simd<bf16, 64> x64 =
                    esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                esimd_simd<float, 32> x_lo = esimd::convert<float>(x64.template select<32, 1>(0).read());
                esimd_simd<float, 32> x_hi = esimd::convert<float>(x64.template select<32, 1>(32).read());
                acc[r] += (w_lo * x_lo + w_hi * x_hi) * sc;
            }
        }
    };

    const int total_blks = K >> kKShift;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (b_start < b_end) {
        auto w_cur = load_w(b_start << kKShift);
        auto s_cur = load_s(b_start << kGShift);
        for (int b = b_start; b < b_end - 1; ++b) {
            auto w_nxt = load_w((b + 1) << kKShift);
            auto s_nxt = load_s((b + 1) << kGShift);
            process_blk(w_cur, b << kKShift, s_cur);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        process_blk(w_cur, (b_end - 1) << kKShift, s_cur);
    }

    float sums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        sums[r] = reduce_simd32(acc[r]);
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            Y[static_cast<size_t>(r) * N + n] = bf16(sums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>(kLut256Half2Bytes + (lid * StaticRows + r) * 4, sums[r]);
        }
        esimd::barrier();
        if (k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float total = sums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    total += esimd::slm_scalar_load<float>(
                        kLut256Half2Bytes + ((local_row * KSplit + t) * StaticRows + r) * 4);
                }
                Y[static_cast<size_t>(r) * N + n] = bf16(total);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
struct EsimdNf4GemvStdKernel {
    const uint8_t* W_packed;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gemv_std_ovl_body<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16>(
            it, W_packed, scales, X, Y, N, K);
    }
};

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
struct EsimdNf4GemvCustomMapKernel {
    const uint8_t* W_packed;
    const void* scales;
    const float* qmap;
    const bf16* X;
    bf16* Y;
    int N;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gemv_custom_body<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16>(
            it, W_packed, scales, qmap, X, Y, N, K);
    }
};

// Fused GateUp+SwiGLU kernel.
// When StandardMap == true, gate weights use SLM gather while up weights use the
// pure-ALU merge tree concurrently on the shared X vector (50/50 LSU+ALU overlap).
template <int RowsPerWG, int KSplit, int StaticRows, bool ScaleBf16, bool StandardMap>
SYCL_ESIMD_FUNCTION inline void esimd_nf4_gate_up_swiglu_body(
    sycl::nd_item<1> it,
    const uint8_t* W_packed,
    const void* scales,
    const float* qmap,
    const bf16* X,
    bf16* Y,
    int ff_dim,
    int K) {
    constexpr int kWgThreads = RowsPerWG * KSplit;
    constexpr int kSlmBytes = kLut256Half2Bytes + (KSplit > 1 ? kWgThreads * StaticRows * 8 : 0);
    esimd::slm_init<kSlmBytes>();

    const int lid = static_cast<int>(it.get_local_linear_id());
    if constexpr (StandardMap) {
        for (int b = lid; b < 256; b += kWgThreads) {
            const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(kStandardNf4Lut[(b >> 4) & 0xF]));
            const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(kStandardNf4Lut[b & 0xF]));
            esimd::slm_scalar_store<uint32_t>(
                b * 4, static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
        }
    } else {
        for (int b = lid; b < 256; b += kWgThreads) {
            const uint16_t u0 = sycl::bit_cast<uint16_t>(fp16(qmap[(b >> 4) & 0xF]));
            const uint16_t u1 = sycl::bit_cast<uint16_t>(fp16(qmap[b & 0xF]));
            esimd::slm_scalar_store<uint32_t>(
                b * 4, static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16));
        }
    }
    esimd::barrier();

    const int local_row = lid / KSplit;
    const int k_tid = lid % KSplit;
    const int row = static_cast<int>(it.get_group(0)) * RowsPerWG + local_row;
    if (row >= ff_dim) return;

    const int half_k = K >> 1;
    const int num_groups = K >> 6;
    const uint8_t* gw_row = W_packed + static_cast<size_t>(row) * half_k;
    const uint8_t* uw_row = W_packed + static_cast<size_t>(ff_dim + row) * half_k;
    const size_t gs_off = static_cast<size_t>(row) * num_groups;
    const size_t us_off = static_cast<size_t>(ff_dim + row) * num_groups;

    constexpr esimd::properties props_w64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_x64{
        esimd::alignment<64>,
        esimd::cache_hint_L1<esimd::cache_hint::cached>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};
    constexpr esimd::properties props_s{
        esimd::alignment<8>,
        esimd::cache_hint_L1<esimd::cache_hint::streaming>,
        esimd::cache_hint_L2<esimd::cache_hint::cached>};

    auto load_w128 = [&](const uint8_t* base, int k) SYCL_ESIMD_FUNCTION -> esimd_simd<uint8_t, 128> {
        auto u = esimd::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(base + (k >> 1)), props_w64);
        return u.template bit_cast_view<uint8_t>().read();
    };
    auto load_s4 = [&](size_t base_off, int g) SYCL_ESIMD_FUNCTION -> esimd_simd<float, 4> {
        if constexpr (ScaleBf16) {
            return esimd::convert<float>(esimd::block_load<bf16, 4>(
                static_cast<const bf16*>(scales) + base_off + g, props_s));
        } else {
            return esimd::block_load<float, 4>(
                static_cast<const float*>(scales) + base_off + g, props_s);
        }
    };

    esimd_simd<float, 32> g_acc[StaticRows];
    esimd_simd<float, 32> u_acc[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    auto process_256 = [&](esimd_simd<uint8_t, 128>& gwb, esimd_simd<uint8_t, 128>& uwb,
                           int k_base, esimd_simd<float, 4>& gscv,
                           esimd_simd<float, 4>& uscv) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = k_base + (sub << 6);
            const float gsc = gscv[sub];
            const float usc = uscv[sub];
            esimd_simd<uint32_t, 32> goff =
                esimd::convert<uint32_t>(gwb.template select<32, 1>(sub * 32).read()) << 2;
            esimd_simd<uint32_t, 32> gpairs = esimd::slm_gather<uint32_t, 32>(goff);

            if constexpr (StandardMap) {
                if constexpr (StaticRows == 1) {
                    // Issue X load alongside gate SLM gather before ALU merge tree.
                    esimd_simd<bf16, 64> x64 = esimd::block_load<bf16, 64>(X + k, props_x64);
                    esimd_simd<uint8_t, 32> uraw = uwb.template select<32, 1>(sub * 32).read();
                    esimd_simd<float, 32> uwe = esimd::convert<float>(decode_std_nf4_h32(uraw >> uint8_t(4)));
                    esimd_simd<float, 32> uwo = esimd::convert<float>(decode_std_nf4_h32(uraw & uint8_t(0xF)));
                    u_acc[0] += (uwe * esimd::convert<float>(x64.template select<32, 2>(0).read())
                               + uwo * esimd::convert<float>(x64.template select<32, 2>(1).read())) * usc;
                    auto gh64 = gpairs.template bit_cast_view<fp16>();
                    g_acc[0] += (esimd::convert<float>(gh64.template select<32, 1>(0).read())
                                     * esimd::convert<float>(x64.template select<32, 1>(0).read())
                               + esimd::convert<float>(gh64.template select<32, 1>(32).read())
                                     * esimd::convert<float>(x64.template select<32, 1>(32).read())) * gsc;
                } else {
                    esimd_simd<uint8_t, 32> uraw = uwb.template select<32, 1>(sub * 32).read();
                    esimd_simd<float, 32> uwe = esimd::convert<float>(decode_std_nf4_h32(uraw >> uint8_t(4)));
                    esimd_simd<float, 32> uwo = esimd::convert<float>(decode_std_nf4_h32(uraw & uint8_t(0xF)));
                    auto gh64 = gpairs.template bit_cast_view<fp16>();
                    esimd_simd<float, 32> gw_lo = esimd::convert<float>(gh64.template select<32, 1>(0).read());
                    esimd_simd<float, 32> gw_hi = esimd::convert<float>(gh64.template select<32, 1>(32).read());
#pragma unroll
                    for (int r = 0; r < StaticRows; ++r) {
                        esimd_simd<bf16, 64> x64 =
                            esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                        u_acc[r] += (uwe * esimd::convert<float>(x64.template select<32, 2>(0).read())
                                   + uwo * esimd::convert<float>(x64.template select<32, 2>(1).read())) * usc;
                        g_acc[r] += (gw_lo * esimd::convert<float>(x64.template select<32, 1>(0).read())
                                   + gw_hi * esimd::convert<float>(x64.template select<32, 1>(32).read())) * gsc;
                    }
                }
            } else {
                esimd_simd<uint32_t, 32> uoff =
                    esimd::convert<uint32_t>(uwb.template select<32, 1>(sub * 32).read()) << 2;
                esimd_simd<uint32_t, 32> upairs = esimd::slm_gather<uint32_t, 32>(uoff);
                auto gh64 = gpairs.template bit_cast_view<fp16>();
                esimd_simd<float, 32> gw_lo = esimd::convert<float>(gh64.template select<32, 1>(0).read());
                esimd_simd<float, 32> gw_hi = esimd::convert<float>(gh64.template select<32, 1>(32).read());
                auto uh64 = upairs.template bit_cast_view<fp16>();
                esimd_simd<float, 32> uw_lo = esimd::convert<float>(uh64.template select<32, 1>(0).read());
                esimd_simd<float, 32> uw_hi = esimd::convert<float>(uh64.template select<32, 1>(32).read());
#pragma unroll
                for (int r = 0; r < StaticRows; ++r) {
                    esimd_simd<bf16, 64> x64 =
                        esimd::block_load<bf16, 64>(X + static_cast<size_t>(r) * K + k, props_x64);
                    esimd_simd<float, 32> x_lo = esimd::convert<float>(x64.template select<32, 1>(0).read());
                    esimd_simd<float, 32> x_hi = esimd::convert<float>(x64.template select<32, 1>(32).read());
                    g_acc[r] += (gw_lo * x_lo + gw_hi * x_hi) * gsc;
                    u_acc[r] += (uw_lo * x_lo + uw_hi * x_hi) * usc;
                }
            }
        }
    };

    const int total_blks = K >> 8;
    const int b_per_t = (total_blks + KSplit - 1) / KSplit;
    const int b_start = k_tid * b_per_t;
    const int b_end = std::min(total_blks, b_start + b_per_t);

    if (b_start < b_end) {
        auto gw_cur = load_w128(gw_row, b_start << 8);
        auto uw_cur = load_w128(uw_row, b_start << 8);
        auto gs_cur = load_s4(gs_off, b_start << 2);
        auto us_cur = load_s4(us_off, b_start << 2);
        for (int b = b_start; b < b_end - 1; ++b) {
            auto gw_nxt = load_w128(gw_row, (b + 1) << 8);
            auto uw_nxt = load_w128(uw_row, (b + 1) << 8);
            auto gs_nxt = load_s4(gs_off, (b + 1) << 2);
            auto us_nxt = load_s4(us_off, (b + 1) << 2);
            process_256(gw_cur, uw_cur, b << 8, gs_cur, us_cur);
            gw_cur = gw_nxt;
            uw_cur = uw_nxt;
            gs_cur = gs_nxt;
            us_cur = us_nxt;
        }
        process_256(gw_cur, uw_cur, (b_end - 1) << 8, gs_cur, us_cur);
    }

    float gsums[StaticRows], usums[StaticRows];
#pragma unroll
    for (int r = 0; r < StaticRows; ++r) {
        gsums[r] = reduce_simd32(g_acc[r]);
        usums[r] = reduce_simd32(u_acc[r]);
    }

    if constexpr (KSplit == 1) {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            const float sig = 1.0f / (1.0f + sycl::exp(-gsums[r]));
            Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gsums[r] * sig) * usums[r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < StaticRows; ++r) {
            esimd::slm_scalar_store<float>(kLut256Half2Bytes + (lid * StaticRows + r) * 8 + 0, gsums[r]);
            esimd::slm_scalar_store<float>(kLut256Half2Bytes + (lid * StaticRows + r) * 8 + 4, usums[r]);
        }
        esimd::barrier();
        if (k_tid == 0) {
#pragma unroll
            for (int r = 0; r < StaticRows; ++r) {
                float gt = gsums[r], ut = usums[r];
#pragma unroll
                for (int t = 1; t < KSplit; ++t) {
                    gt += esimd::slm_scalar_load<float>(
                        kLut256Half2Bytes + ((local_row * KSplit + t) * StaticRows + r) * 8 + 0);
                    ut += esimd::slm_scalar_load<float>(
                        kLut256Half2Bytes + ((local_row * KSplit + t) * StaticRows + r) * 8 + 4);
                }
                const float sig = 1.0f / (1.0f + sycl::exp(-gt));
                Y[static_cast<size_t>(r) * ff_dim + row] = bf16((gt * sig) * ut);
            }
        }
    }
}

template <int RowsPerWG, int KSplit, int StaticRows, bool ScaleBf16>
struct EsimdNf4GateUpSwigluStdKernel {
    const uint8_t* W_packed;
    const void* scales;
    const bf16* X;
    bf16* Y;
    int ff_dim;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gate_up_swiglu_body<RowsPerWG, KSplit, StaticRows, ScaleBf16, true>(
            it, W_packed, scales, nullptr, X, Y, ff_dim, K);
    }
};

template <int RowsPerWG, int KSplit, int StaticRows, bool ScaleBf16>
struct EsimdNf4GateUpSwigluCustomMapKernel {
    const uint8_t* W_packed;
    const void* scales;
    const float* qmap;
    const bf16* X;
    bf16* Y;
    int ff_dim;
    int K;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd_nf4_gate_up_swiglu_body<RowsPerWG, KSplit, StaticRows, ScaleBf16, false>(
            it, W_packed, scales, qmap, X, Y, ff_dim, K);
    }
};

// --- Eager dispatch helpers (C++17 compatible) ---

template <int RowsPerWG, int KSplit, int BlockBytes, int StaticRows, bool ScaleBf16>
void launch_gemv_eager(sycl::queue& q, const uint8_t* wp, const void* sp,
                       const float* qp, const bf16* xp, bf16* yp, int N, int K) {
    constexpr int kWg = RowsPerWG * KSplit;
    const size_t wgs = static_cast<size_t>((N + RowsPerWG - 1) / RowsPerWG);
    auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg));
    if (qp == nullptr) {
        q.parallel_for(ndr, EsimdNf4GemvStdKernel<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16>{
            wp, sp, xp, yp, N, K});
    } else {
        q.parallel_for(ndr, EsimdNf4GemvCustomMapKernel<RowsPerWG, KSplit, BlockBytes, StaticRows, ScaleBf16>{
            wp, sp, qp, xp, yp, N, K});
    }
}

template <int StaticRows, bool ScaleBf16>
void dispatch_gemv_rows(sycl::queue& q, const uint8_t* wp, const void* sp,
                        const float* qp, const bf16* xp, bf16* yp, int N, int K) {
    if constexpr (StaticRows == 1) {
        if ((K & 511) == 0) {
            const int total_blks = K >> 9;
            if (N <= 8192 && K >= 10240 && total_blks >= 4) {
                launch_gemv_eager<8, 4, 256, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else if (N >= 12288 && K >= 4096 && total_blks >= 2) {
                launch_gemv_eager<16, 2, 256, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else if (K >= 4096 && total_blks >= 2) {
                launch_gemv_eager<32, 2, 256, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else {
                launch_gemv_eager<64, 1, 256, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            }
        } else {
            const int total_blks = K >> 8;
            if (K >= 4096 && total_blks >= 2) {
                launch_gemv_eager<32, 2, 128, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            } else {
                launch_gemv_eager<64, 1, 128, 1, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
            }
        }
    } else {
        const int total_blks = K >> 8;
        if (K >= 4096 && total_blks >= 2) {
            launch_gemv_eager<32, 2, 128, StaticRows, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
        } else {
            launch_gemv_eager<64, 1, 128, StaticRows, ScaleBf16>(q, wp, sp, qp, xp, yp, N, K);
        }
    }
}

template <int StaticRows, bool ScaleBf16>
void dispatch_gate_up_rows(sycl::queue& q, const uint8_t* wp, const void* sp,
                           const float* qp, const bf16* xp, bf16* yp, int ff_dim, int K) {
    const int total_blks = K >> 8;
    // StandardMap overlap kernel prefers KSplit=1 for wide ff_dim to avoid register pressure;
    // CustomMap (SLM-only) benefits from KSplit=2 on large K.
    const bool use_k2 = (qp != nullptr) && (StaticRows == 1) && (K >= 4096) && (total_blks >= 2);
    if (use_k2) {
        const size_t wgs = static_cast<size_t>((ff_dim + 31) / 32);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64));
        q.parallel_for(ndr, EsimdNf4GateUpSwigluCustomMapKernel<32, 2, StaticRows, ScaleBf16>{
            wp, sp, qp, xp, yp, ff_dim, K});
    } else {
        const size_t wgs = static_cast<size_t>((ff_dim + 63) / 64);
        auto ndr = sycl::nd_range<1>(sycl::range<1>(wgs * 64), sycl::range<1>(64));
        if (qp == nullptr) {
            q.parallel_for(ndr, EsimdNf4GateUpSwigluStdKernel<64, 1, StaticRows, ScaleBf16>{
                wp, sp, xp, yp, ff_dim, K});
        } else {
            q.parallel_for(ndr, EsimdNf4GateUpSwigluCustomMapKernel<64, 1, StaticRows, ScaleBf16>{
                wp, sp, qp, xp, yp, ff_dim, K});
        }
    }
}

#if defined(AILA_HAS_LEVEL_ZERO)

struct NativeEsimdKernelEntry {
    sycl::kernel_bundle<sycl::bundle_state::executable> bundle;
    sycl::kernel sycl_kernel;
    ze_kernel_handle_t ze_kernel = nullptr;
};

struct NativeKernelCacheKey {
    ze_context_handle_t ze_ctx = nullptr;
    ze_device_handle_t ze_dev = nullptr;
    std::string name;
    bool operator==(const NativeKernelCacheKey& o) const {
        return ze_ctx == o.ze_ctx && ze_dev == o.ze_dev && name == o.name;
    }
};

struct NativeKernelCacheKeyHash {
    size_t operator()(const NativeKernelCacheKey& k) const {
        size_t h1 = std::hash<const void*>{}(k.ze_ctx);
        size_t h2 = std::hash<const void*>{}(k.ze_dev);
        size_t h3 = std::hash<std::string>{}(k.name);
        return h1 ^ (h2 * 1315423911u) ^ (h3 * 2654435761u);
    }
};

std::mutex& l0_kernel_mutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<NativeKernelCacheKey, std::shared_ptr<NativeEsimdKernelEntry>, NativeKernelCacheKeyHash>&
l0_kernel_cache() {
    static std::unordered_map<NativeKernelCacheKey, std::shared_ptr<NativeEsimdKernelEntry>, NativeKernelCacheKeyHash> c;
    return c;
}

void ze_check_local(ze_result_t r, const char* msg) {
    if (r != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "Bnb4EsimdGemv L0 error (" << msg << "): 0x" << std::hex << static_cast<uint32_t>(r);
        throw std::runtime_error(oss.str());
    }
}

template <typename KernelT>
std::shared_ptr<NativeEsimdKernelEntry> get_or_load_l0_kernel(
    Context& ctx, const std::string& name, uint32_t expected_args) {
    auto sycl_ctx = ctx.queue().get_context();
    auto sycl_dev = ctx.queue().get_device();
    ze_context_handle_t ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sycl_ctx);
    ze_device_handle_t ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sycl_dev);
    NativeKernelCacheKey key{ze_ctx, ze_dev, name};

    std::lock_guard<std::mutex> lock(l0_kernel_mutex());
    auto& cache = l0_kernel_cache();
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    auto kid = sycl::get_kernel_id<KernelT>();
    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(sycl_ctx, {sycl_dev}, {kid});
    auto sk = bundle.get_kernel(kid);
    ze_kernel_handle_t zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sk);
    if (!zk) {
        throw std::runtime_error("Bnb4EsimdGemv: null ze_kernel_handle_t for " + name);
    }
    ze_kernel_properties_t props{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES};
    ze_check_local(zeKernelGetProperties(zk, &props), "zeKernelGetProperties");
    if (props.numKernelArgs != expected_args) {
        std::ostringstream oss;
        oss << "Bnb4EsimdGemv L0 ABI mismatch for " << name
            << ": got " << props.numKernelArgs << " args, expected " << expected_args;
        throw std::runtime_error(oss.str());
    }
    auto entry = std::make_shared<NativeEsimdKernelEntry>(
        NativeEsimdKernelEntry{std::move(bundle), std::move(sk), zk});
    cache.emplace(std::move(key), entry);
    return entry;
}

template <typename KernelT, int RowsPerWG, int KSplit>
void record_gemv_l0_impl(Context& ctx, aurex::GraphBuilder& gb,
                         aurex::TensorId x, aurex::TensorId out,
                         const uint8_t* wp, const void* sp, const float* qp,
                         int N, int K, const char* key_name, bool custom_map) {
    const uint32_t expected_args = custom_map ? 7u : 6u;
    auto entry = get_or_load_l0_kernel<KernelT>(ctx, key_name, expected_args);
    const uint32_t wg_threads = static_cast<uint32_t>(RowsPerWG * KSplit);
    const uint32_t wgs = static_cast<uint32_t>((N + RowsPerWG - 1) / RowsPerWG);
    gb.custom_l0_node(
        {x}, {out},
        [entry, wp, sp, qp, N, K, wg_threads, wgs, custom_map](
            ze_command_list_handle_t cmd_list,
            const std::vector<void*>& ins,
            const std::vector<void*>& outs) {
            std::lock_guard<std::mutex> lock(l0_kernel_mutex());
            ze_kernel_handle_t zk = entry->ze_kernel;
            const bf16* xp = static_cast<const bf16*>(ins[0]);
            bf16* yp = static_cast<bf16*>(outs[0]);
            uint32_t arg = 0;
            ze_check_local(zeKernelSetArgumentValue(zk, arg++, sizeof(wp), &wp), "esimd_nf4 wp");
            ze_check_local(zeKernelSetArgumentValue(zk, arg++, sizeof(sp), &sp), "esimd_nf4 sp");
            if (custom_map) {
                ze_check_local(zeKernelSetArgumentValue(zk, arg++, sizeof(qp), &qp), "esimd_nf4 qp");
            }
            ze_check_local(zeKernelSetArgumentValue(zk, arg++, sizeof(xp), &xp), "esimd_nf4 xp");
            ze_check_local(zeKernelSetArgumentValue(zk, arg++, sizeof(yp), &yp), "esimd_nf4 yp");
            ze_check_local(zeKernelSetArgumentValue(zk, arg++, sizeof(N), &N), "esimd_nf4 N");
            ze_check_local(zeKernelSetArgumentValue(zk, arg++, sizeof(K), &K), "esimd_nf4 K");
            ze_check_local(zeKernelSetGroupSize(zk, wg_threads, 1, 1), "esimd_nf4 setGroupSize");
            ze_group_count_t gc{wgs, 1, 1};
            ze_check_local(zeCommandListAppendLaunchKernel(cmd_list, zk, &gc, nullptr, 0, nullptr),
                           "esimd_nf4 append");
        },
        key_name);
}

template <bool ScaleBf16>
bool record_gemv_l0_typed(Context& ctx, aurex::GraphBuilder& gb,
                          aurex::TensorId x, int N, int K,
                          const uint8_t* wp, const void* sp, const float* qp,
                          aurex::TensorId& out) {
    out = gb.alloc_virtual_2d(1, N, aurex::DType::BF16);
    const bool cm = (qp != nullptr);
    if ((K & 511) == 0) {
        const int total_blks = K >> 9;
        if (N <= 8192 && K >= 10240 && total_blks >= 4) {
            if (!cm) {
                record_gemv_l0_impl<EsimdNf4GemvStdKernel<8, 4, 256, 1, ScaleBf16>, 8, 4>(
                    ctx, gb, x, out, wp, sp, nullptr, N, K,
                    ScaleBf16 ? "esimd_nf4_ovl_256_8k4_bf16" : "esimd_nf4_ovl_256_8k4_f32", false);
            } else {
                record_gemv_l0_impl<EsimdNf4GemvCustomMapKernel<8, 4, 256, 1, ScaleBf16>, 8, 4>(
                    ctx, gb, x, out, wp, sp, qp, N, K,
                    ScaleBf16 ? "esimd_nf4_cm_256_8k4_bf16" : "esimd_nf4_cm_256_8k4_f32", true);
            }
        } else if (N >= 12288 && K >= 4096 && total_blks >= 2) {
            if (!cm) {
                record_gemv_l0_impl<EsimdNf4GemvStdKernel<16, 2, 256, 1, ScaleBf16>, 16, 2>(
                    ctx, gb, x, out, wp, sp, nullptr, N, K,
                    ScaleBf16 ? "esimd_nf4_ovl_256_16k2_bf16" : "esimd_nf4_ovl_256_16k2_f32", false);
            } else {
                record_gemv_l0_impl<EsimdNf4GemvCustomMapKernel<16, 2, 256, 1, ScaleBf16>, 16, 2>(
                    ctx, gb, x, out, wp, sp, qp, N, K,
                    ScaleBf16 ? "esimd_nf4_cm_256_16k2_bf16" : "esimd_nf4_cm_256_16k2_f32", true);
            }
        } else if (K >= 4096 && total_blks >= 2) {
            if (!cm) {
                record_gemv_l0_impl<EsimdNf4GemvStdKernel<32, 2, 256, 1, ScaleBf16>, 32, 2>(
                    ctx, gb, x, out, wp, sp, nullptr, N, K,
                    ScaleBf16 ? "esimd_nf4_ovl_256_32k2_bf16" : "esimd_nf4_ovl_256_32k2_f32", false);
            } else {
                record_gemv_l0_impl<EsimdNf4GemvCustomMapKernel<32, 2, 256, 1, ScaleBf16>, 32, 2>(
                    ctx, gb, x, out, wp, sp, qp, N, K,
                    ScaleBf16 ? "esimd_nf4_cm_256_32k2_bf16" : "esimd_nf4_cm_256_32k2_f32", true);
            }
        } else {
            if (!cm) {
                record_gemv_l0_impl<EsimdNf4GemvStdKernel<64, 1, 256, 1, ScaleBf16>, 64, 1>(
                    ctx, gb, x, out, wp, sp, nullptr, N, K,
                    ScaleBf16 ? "esimd_nf4_ovl_256_64k1_bf16" : "esimd_nf4_ovl_256_64k1_f32", false);
            } else {
                record_gemv_l0_impl<EsimdNf4GemvCustomMapKernel<64, 1, 256, 1, ScaleBf16>, 64, 1>(
                    ctx, gb, x, out, wp, sp, qp, N, K,
                    ScaleBf16 ? "esimd_nf4_cm_256_64k1_bf16" : "esimd_nf4_cm_256_64k1_f32", true);
            }
        }
    } else {
        const int total_blks = K >> 8;
        if (K >= 4096 && total_blks >= 2) {
            if (!cm) {
                record_gemv_l0_impl<EsimdNf4GemvStdKernel<32, 2, 128, 1, ScaleBf16>, 32, 2>(
                    ctx, gb, x, out, wp, sp, nullptr, N, K,
                    ScaleBf16 ? "esimd_nf4_ovl_128_32k2_bf16" : "esimd_nf4_ovl_128_32k2_f32", false);
            } else {
                record_gemv_l0_impl<EsimdNf4GemvCustomMapKernel<32, 2, 128, 1, ScaleBf16>, 32, 2>(
                    ctx, gb, x, out, wp, sp, qp, N, K,
                    ScaleBf16 ? "esimd_nf4_cm_128_32k2_bf16" : "esimd_nf4_cm_128_32k2_f32", true);
            }
        } else {
            if (!cm) {
                record_gemv_l0_impl<EsimdNf4GemvStdKernel<64, 1, 128, 1, ScaleBf16>, 64, 1>(
                    ctx, gb, x, out, wp, sp, nullptr, N, K,
                    ScaleBf16 ? "esimd_nf4_ovl_128_64k1_bf16" : "esimd_nf4_ovl_128_64k1_f32", false);
            } else {
                record_gemv_l0_impl<EsimdNf4GemvCustomMapKernel<64, 1, 128, 1, ScaleBf16>, 64, 1>(
                    ctx, gb, x, out, wp, sp, qp, N, K,
                    ScaleBf16 ? "esimd_nf4_cm_128_64k1_bf16" : "esimd_nf4_cm_128_64k1_f32", true);
            }
        }
    }
    return true;
}

template <bool ScaleBf16>
bool record_gate_up_l0_typed(Context& ctx, aurex::GraphBuilder& gb,
                             aurex::TensorId x, int ff_dim, int K,
                             const uint8_t* wp, const void* sp, const float* qp,
                             aurex::TensorId& out) {
    // For wide standard NF4 FFN (e.g. 27B ff_dim=17408, K=5120), separate 256B OVL
    // GEMV [2*ff_dim, K] + native L0 fused_gate_up_swiglu_bf16 reaches ~388 GB/s vs
    // ~338 GB/s fused due to sequential DRAM row access and halved register pressure.
    if (qp == nullptr && ff_dim >= 4096 && (K & 511) == 0) {
        aurex::TensorId t_gate_up{};
        if (record_gemv_l0_typed<ScaleBf16>(ctx, gb, x, 2 * ff_dim, K, wp, sp, nullptr, t_gate_up)) {
            out = gb.fused_gate_up_swiglu_bf16(t_gate_up);
            return true;
        }
    }
    out = gb.alloc_virtual_2d(1, ff_dim, aurex::DType::BF16);
    const bool cm = (qp != nullptr);
    const bool use_k2 = cm && (K >= 4096) && ((K >> 8) >= 2);
    if (use_k2) {
        record_gemv_l0_impl<EsimdNf4GateUpSwigluCustomMapKernel<32, 2, 1, ScaleBf16>, 32, 2>(
            ctx, gb, x, out, wp, sp, qp, ff_dim, K,
            ScaleBf16 ? "esimd_nf4_gu_cm_k2_bf16" : "esimd_nf4_gu_cm_k2_f32", true);
    } else if (!cm) {
        record_gemv_l0_impl<EsimdNf4GateUpSwigluStdKernel<64, 1, 1, ScaleBf16>, 64, 1>(
            ctx, gb, x, out, wp, sp, nullptr, ff_dim, K,
            ScaleBf16 ? "esimd_nf4_gu_ovl_k1_bf16" : "esimd_nf4_gu_ovl_k1_f32", false);
    } else {
        record_gemv_l0_impl<EsimdNf4GateUpSwigluCustomMapKernel<64, 1, 1, ScaleBf16>, 64, 1>(
            ctx, gb, x, out, wp, sp, qp, ff_dim, K,
            ScaleBf16 ? "esimd_nf4_gu_cm_k1_bf16" : "esimd_nf4_gu_cm_k1_f32", true);
    }
    return true;
}

constexpr int kArgmaxGroups = 64;
constexpr int kArgmaxThreadsPerWg = 16;
constexpr int32_t kArgmaxNanKey = std::numeric_limits<int32_t>::min();       // -2147483648 (strictly < sentinel)
constexpr int32_t kArgmaxInitKey = std::numeric_limits<int32_t>::min() + 1;  // -2147483647 (< -inf key -32640)

// Order-preserving integer key for raw IEEE-754 BF16 bits, immune to -ffast-math:
//   NaN        -> kArgmaxNanKey (-2147483648, never wins over kArgmaxInitKey)
//   -0.0, +0.0 -> 0 (equal keys tie-break by smaller index)
//   positive   -> +raw in [0, +32640] (+inf = +32640)
//   negative   -> -(raw & 0x7FFF) in [-32640, -1] (-inf = -32640)
SYCL_ESIMD_FUNCTION inline int32_t bf16_raw_to_ord_key_scalar(uint16_t raw) {
    const uint16_t mag = static_cast<uint16_t>(raw & 0x7FFFu);
    if (mag > 0x7F80u) return kArgmaxNanKey;
    if (mag == 0u) return 0;
    return (raw & 0x8000u) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
}

SYCL_ESIMD_FUNCTION inline esimd_simd<int32_t, 32> bf16_raw_to_ord_key_32(esimd_simd<uint16_t, 32> raw) {
    esimd_simd<uint16_t, 32> mag = raw & uint16_t(0x7FFFu);
    esimd_simd<int32_t, 32> mag_i = esimd::convert<int32_t>(mag);
    auto is_neg = (raw & uint16_t(0x8000u)) != uint16_t(0);
    auto is_nan = mag > uint16_t(0x7F80u);
    esimd_simd<int32_t, 32> key = esimd::merge(-mag_i, mag_i, is_neg);
    return esimd::merge(esimd_simd<int32_t, 32>(kArgmaxNanKey), key, is_nan);
}

SYCL_ESIMD_FUNCTION inline void reduce_argmax_16(
    esimd_simd<int32_t, 16> v16, esimd_simd<int32_t, 16> i16,
    int32_t& out_v, int32_t& out_i) {
    auto v16_lo = v16.select<8, 1>(0);
    auto v16_hi = v16.select<8, 1>(8);
    auto i16_lo = i16.select<8, 1>(0);
    auto i16_hi = i16.select<8, 1>(8);
    auto m8 = (v16_hi > v16_lo) | ((v16_hi == v16_lo) & (i16_hi < i16_lo));
    esimd_simd<int32_t, 8> v8 = esimd::merge(v16_hi, v16_lo, m8);
    esimd_simd<int32_t, 8> i8 = esimd::merge(i16_hi, i16_lo, m8);

    auto v8_lo = v8.select<4, 1>(0);
    auto v8_hi = v8.select<4, 1>(4);
    auto i8_lo = i8.select<4, 1>(0);
    auto i8_hi = i8.select<4, 1>(4);
    auto m4 = (v8_hi > v8_lo) | ((v8_hi == v8_lo) & (i8_hi < i8_lo));
    esimd_simd<int32_t, 4> v4 = esimd::merge(v8_hi, v8_lo, m4);
    esimd_simd<int32_t, 4> i4 = esimd::merge(i8_hi, i8_lo, m4);

    auto v4_lo = v4.select<2, 1>(0);
    auto v4_hi = v4.select<2, 1>(2);
    auto i4_lo = i4.select<2, 1>(0);
    auto i4_hi = i4.select<2, 1>(2);
    auto m2 = (v4_hi > v4_lo) | ((v4_hi == v4_lo) & (i4_hi < i4_lo));
    esimd_simd<int32_t, 2> v2 = esimd::merge(v4_hi, v4_lo, m2);
    esimd_simd<int32_t, 2> i2 = esimd::merge(i4_hi, i4_lo, m2);

    const int32_t a_v = v2[0];
    const int32_t b_v = v2[1];
    const int32_t a_i = i2[0];
    const int32_t b_i = i2[1];
    if (b_v > a_v || (b_v == a_v && b_i < a_i)) {
        out_v = b_v;
        out_i = b_i;
    } else {
        out_v = a_v;
        out_i = a_i;
    }
}

SYCL_ESIMD_FUNCTION inline void reduce_argmax_32(
    esimd_simd<int32_t, 32> v32, esimd_simd<int32_t, 32> i32,
    int32_t& out_v, int32_t& out_i) {
    auto v_lo = v32.select<16, 1>(0);
    auto v_hi = v32.select<16, 1>(16);
    auto i_lo = i32.select<16, 1>(0);
    auto i_hi = i32.select<16, 1>(16);
    auto m16 = (v_hi > v_lo) | ((v_hi == v_lo) & (i_hi < i_lo));
    esimd_simd<int32_t, 16> v16 = esimd::merge(v_hi, v_lo, m16);
    esimd_simd<int32_t, 16> i16 = esimd::merge(i_hi, i_lo, m16);
    reduce_argmax_16(v16, i16, out_v, out_i);
}

struct EsimdArgmaxPass1Kernel {
    const uint16_t* logits_raw;
    int32_t* partial_keys;
    int32_t* partial_ids;
    int vocab_size;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kArgmaxThreadsPerWg * 8>();
        const int wg = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int tid = wg * kArgmaxThreadsPerWg + lid;
        constexpr int kTotalThreads = kArgmaxGroups * kArgmaxThreadsPerWg;
        constexpr int kStride = kTotalThreads * 32;
        constexpr int32_t kIntMax = std::numeric_limits<int32_t>::max();

        esimd_simd<int32_t, 32> best_v(kArgmaxInitKey);
        esimd_simd<int32_t, 32> best_i(kIntMax);
        int32_t tail_v = kArgmaxInitKey;
        int32_t tail_i = kIntMax;

        for (int base = tid * 32; base < vocab_size; base += kStride) {
            if (base + 32 <= vocab_size) {
                esimd_simd<uint16_t, 32> raw = esimd::block_load<uint16_t, 32>(logits_raw + base);
                esimd_simd<int32_t, 32> kv = bf16_raw_to_ord_key_32(raw);
                esimd_simd<int32_t, 32> idx(base, 1);
                auto better = (kv > best_v) | ((kv == best_v) & (idx < best_i));
                best_v = esimd::merge(kv, best_v, better);
                best_i = esimd::merge(idx, best_i, better);
            } else {
                for (int i = base; i < vocab_size; ++i) {
                    const int32_t kv = bf16_raw_to_ord_key_scalar(logits_raw[i]);
                    if (kv > tail_v || (kv == tail_v && i < tail_i)) {
                        tail_v = kv;
                        tail_i = i;
                    }
                }
            }
        }

        int32_t thr_v = kArgmaxInitKey;
        int32_t thr_i = kIntMax;
        reduce_argmax_32(best_v, best_i, thr_v, thr_i);
        if (tail_v > thr_v || (tail_v == thr_v && tail_i < thr_i)) {
            thr_v = tail_v;
            thr_i = tail_i;
        }

        esimd::slm_scalar_store<int32_t>(static_cast<uint32_t>(lid) * 4u, thr_v);
        esimd::slm_scalar_store<int32_t>(
            static_cast<uint32_t>(kArgmaxThreadsPerWg * 4 + lid * 4), thr_i);
        esimd::barrier();

        if (lid == 0) {
            esimd_simd<int32_t, 16> gv = esimd::slm_block_load<int32_t, 16>(0u);
            esimd_simd<int32_t, 16> gi =
                esimd::slm_block_load<int32_t, 16>(static_cast<uint32_t>(kArgmaxThreadsPerWg * 4));
            int32_t wg_v = kArgmaxInitKey;
            int32_t wg_i = kIntMax;
            reduce_argmax_16(gv, gi, wg_v, wg_i);
            partial_keys[wg] = wg_v;
            partial_ids[wg] = wg_i;
        }
    }
};

struct EsimdArgmaxPass2Kernel {
    const int32_t* partial_keys;
    const int32_t* partial_ids;
    int32_t* out_idx;

    void operator()(sycl::nd_item<1>) const SYCL_ESIMD_KERNEL {
        esimd_simd<int32_t, 32> v0 = esimd::block_load<int32_t, 32>(partial_keys);
        esimd_simd<int32_t, 32> v1 = esimd::block_load<int32_t, 32>(partial_keys + 32);
        esimd_simd<int32_t, 32> i0 = esimd::block_load<int32_t, 32>(partial_ids);
        esimd_simd<int32_t, 32> i1 = esimd::block_load<int32_t, 32>(partial_ids + 32);
        auto m = (v1 > v0) | ((v1 == v0) & (i1 < i0));
        esimd_simd<int32_t, 32> v32 = esimd::merge(v1, v0, m);
        esimd_simd<int32_t, 32> i32 = esimd::merge(i1, i0, m);
        int32_t best_v = kArgmaxInitKey;
        int32_t best_i = std::numeric_limits<int32_t>::max();
        reduce_argmax_32(v32, i32, best_v, best_i);
        *out_idx = (best_i == std::numeric_limits<int32_t>::max()) ? 0 : best_i;
    }
};

void instantiate_esimd_argmax_kernels(sycl::queue& q, const uint16_t* logits_raw,
                                      int32_t* pk, int32_t* pi, int32_t* out, int vocab_size) {
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(kArgmaxGroups * kArgmaxThreadsPerWg),
                          sycl::range<1>(kArgmaxThreadsPerWg)),
        EsimdArgmaxPass1Kernel{logits_raw, pk, pi, vocab_size});
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
        EsimdArgmaxPass2Kernel{pk, pi, out});
}

#endif // AILA_HAS_LEVEL_ZERO

} // namespace

bool try_esimd_nf4_gemv_bf16(Context& ctx,
                             const uint8_t* w_packed,
                             const void* scales,
                             bool scales_bf16,
                             const float* qmap_or_null,
                             const bf16* x,
                             bf16* y,
                             int N,
                             int K,
                             int group_size,
                             int rows) {
    if (!w_packed || !scales || !x || !y ||
        N <= 0 || K <= 0 || (K & 255) != 0 || group_size != 64 ||
        rows < 1 || rows > 4) {
        return false;
    }
    auto& q = ctx.queue();
    if (scales_bf16) {
        if (rows == 1) dispatch_gemv_rows<1, true>(q, w_packed, scales, qmap_or_null, x, y, N, K);
        else if (rows == 2) dispatch_gemv_rows<2, true>(q, w_packed, scales, qmap_or_null, x, y, N, K);
        else if (rows == 3) dispatch_gemv_rows<3, true>(q, w_packed, scales, qmap_or_null, x, y, N, K);
        else dispatch_gemv_rows<4, true>(q, w_packed, scales, qmap_or_null, x, y, N, K);
    } else {
        if (rows == 1) dispatch_gemv_rows<1, false>(q, w_packed, scales, qmap_or_null, x, y, N, K);
        else if (rows == 2) dispatch_gemv_rows<2, false>(q, w_packed, scales, qmap_or_null, x, y, N, K);
        else if (rows == 3) dispatch_gemv_rows<3, false>(q, w_packed, scales, qmap_or_null, x, y, N, K);
        else dispatch_gemv_rows<4, false>(q, w_packed, scales, qmap_or_null, x, y, N, K);
    }
    return true;
}

bool try_esimd_nf4_gate_up_swiglu_bf16(Context& ctx,
                                       const uint8_t* w_packed,
                                       const void* scales,
                                       bool scales_bf16,
                                       const float* qmap_or_null,
                                       const bf16* x,
                                       bf16* y,
                                       int ff_dim,
                                       int K,
                                       int group_size,
                                       int rows) {
    if (!w_packed || !scales || !x || !y ||
        ff_dim <= 0 || K <= 0 || (K & 255) != 0 || group_size != 64 ||
        rows < 1 || rows > 4) {
        return false;
    }
    auto& q = ctx.queue();
    if (scales_bf16) {
        if (rows == 1) dispatch_gate_up_rows<1, true>(q, w_packed, scales, qmap_or_null, x, y, ff_dim, K);
        else if (rows == 2) dispatch_gate_up_rows<2, true>(q, w_packed, scales, qmap_or_null, x, y, ff_dim, K);
        else if (rows == 3) dispatch_gate_up_rows<3, true>(q, w_packed, scales, qmap_or_null, x, y, ff_dim, K);
        else dispatch_gate_up_rows<4, true>(q, w_packed, scales, qmap_or_null, x, y, ff_dim, K);
    } else {
        if (rows == 1) dispatch_gate_up_rows<1, false>(q, w_packed, scales, qmap_or_null, x, y, ff_dim, K);
        else if (rows == 2) dispatch_gate_up_rows<2, false>(q, w_packed, scales, qmap_or_null, x, y, ff_dim, K);
        else if (rows == 3) dispatch_gate_up_rows<3, false>(q, w_packed, scales, qmap_or_null, x, y, ff_dim, K);
        else dispatch_gate_up_rows<4, false>(q, w_packed, scales, qmap_or_null, x, y, ff_dim, K);
    }
    return true;
}

bool record_esimd_nf4_gemv_l0(Context& ctx,
                              aurex::GraphBuilder& gb,
                              aurex::TensorId x,
                              int N,
                              int K,
                              int group_size,
                              const uint8_t* w_packed,
                              const void* scales,
                              bool scales_bf16,
                              const float* qmap_or_null,
                              aurex::TensorId& out) {
#if defined(AILA_HAS_LEVEL_ZERO)
    if (!w_packed || !scales || N <= 0 || K <= 0 || (K & 255) != 0 || group_size != 64) {
        return false;
    }
    if (scales_bf16) {
        return record_gemv_l0_typed<true>(ctx, gb, x, N, K, w_packed, scales, qmap_or_null, out);
    }
    return record_gemv_l0_typed<false>(ctx, gb, x, N, K, w_packed, scales, qmap_or_null, out);
#else
    (void)ctx; (void)gb; (void)x; (void)N; (void)K; (void)group_size;
    (void)w_packed; (void)scales; (void)scales_bf16; (void)qmap_or_null; (void)out;
    return false;
#endif
}

bool record_esimd_nf4_gate_up_swiglu_l0(Context& ctx,
                                        aurex::GraphBuilder& gb,
                                        aurex::TensorId x,
                                        int ff_dim,
                                        int K,
                                        int group_size,
                                        const uint8_t* w_packed,
                                        const void* scales,
                                        bool scales_bf16,
                                        const float* qmap_or_null,
                                        aurex::TensorId& out) {
#if defined(AILA_HAS_LEVEL_ZERO)
    if (!w_packed || !scales || ff_dim <= 0 || K <= 0 || (K & 255) != 0 || group_size != 64) {
        return false;
    }
    if (scales_bf16) {
        return record_gate_up_l0_typed<true>(ctx, gb, x, ff_dim, K, w_packed, scales, qmap_or_null, out);
    }
    return record_gate_up_l0_typed<false>(ctx, gb, x, ff_dim, K, w_packed, scales, qmap_or_null, out);
#else
    (void)ctx; (void)gb; (void)x; (void)ff_dim; (void)K; (void)group_size;
    (void)w_packed; (void)scales; (void)scales_bf16; (void)qmap_or_null; (void)out;
    return false;
#endif
}

bool record_esimd_argmax_l0(Context& ctx,
                            aurex::GraphBuilder& gb,
                            aurex::TensorId logits,
                            int vocab_size,
                            int32_t* host_argmax_out) {
#if defined(AILA_HAS_LEVEL_ZERO)
    if (!logits.valid() || vocab_size <= 0 || !host_argmax_out) {
        return false;
    }
    // Keep both ESIMD argmax functors ODR-used in the SYCL device bundle.
    if (vocab_size == std::numeric_limits<int>::min()) {
        instantiate_esimd_argmax_kernels(ctx.queue(), nullptr, nullptr, nullptr, nullptr, 0);
    }
    auto entry1 = get_or_load_l0_kernel<EsimdArgmaxPass1Kernel>(ctx, "esimd_argmax_p1", 4u);
    auto entry2 = get_or_load_l0_kernel<EsimdArgmaxPass2Kernel>(ctx, "esimd_argmax_p2", 3u);
    auto tPartKeys = gb.alloc_virtual_1d(kArgmaxGroups, aurex::DType::I32);
    auto tPartIds = gb.alloc_virtual_1d(kArgmaxGroups, aurex::DType::I32);
    auto tOutIdx = gb.alloc_virtual_1d(1, aurex::DType::I32);

    gb.custom_l0_node(
        {logits}, {tPartKeys, tPartIds, tOutIdx},
        [entry1, entry2, vocab_size, host_argmax_out](
            ze_command_list_handle_t cmd_list,
            const std::vector<void*>& ins,
            const std::vector<void*>& outs) {
            std::lock_guard<std::mutex> lock(l0_kernel_mutex());
            const uint16_t* logits_ptr = static_cast<const uint16_t*>(ins[0]);
            int32_t* part_keys = static_cast<int32_t*>(outs[0]);
            int32_t* part_ids = static_cast<int32_t*>(outs[1]);
            int32_t* out_idx = static_cast<int32_t*>(outs[2]);

            ze_kernel_handle_t zk1 = entry1->ze_kernel;
            ze_check_local(zeKernelSetArgumentValue(zk1, 0, sizeof(logits_ptr), &logits_ptr), "argmax_p1 logits");
            ze_check_local(zeKernelSetArgumentValue(zk1, 1, sizeof(part_keys), &part_keys), "argmax_p1 pk");
            ze_check_local(zeKernelSetArgumentValue(zk1, 2, sizeof(part_ids), &part_ids), "argmax_p1 pi");
            ze_check_local(zeKernelSetArgumentValue(zk1, 3, sizeof(vocab_size), &vocab_size), "argmax_p1 vocab");
            ze_check_local(zeKernelSetGroupSize(zk1, static_cast<uint32_t>(kArgmaxThreadsPerWg), 1, 1),
                           "argmax_p1 setGroupSize");
            ze_group_count_t gc1{static_cast<uint32_t>(kArgmaxGroups), 1, 1};
            ze_check_local(zeCommandListAppendLaunchKernel(cmd_list, zk1, &gc1, nullptr, 0, nullptr),
                           "argmax_p1 append");
            ze_check_local(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "argmax_p1 barrier");

            ze_kernel_handle_t zk2 = entry2->ze_kernel;
            ze_check_local(zeKernelSetArgumentValue(zk2, 0, sizeof(part_keys), &part_keys), "argmax_p2 pk");
            ze_check_local(zeKernelSetArgumentValue(zk2, 1, sizeof(part_ids), &part_ids), "argmax_p2 pi");
            ze_check_local(zeKernelSetArgumentValue(zk2, 2, sizeof(out_idx), &out_idx), "argmax_p2 out");
            ze_check_local(zeKernelSetGroupSize(zk2, 1, 1, 1), "argmax_p2 setGroupSize");
            ze_group_count_t gc2{1, 1, 1};
            ze_check_local(zeCommandListAppendLaunchKernel(cmd_list, zk2, &gc2, nullptr, 0, nullptr),
                           "argmax_p2 append");
            ze_check_local(zeCommandListAppendBarrier(cmd_list, nullptr, 0, nullptr), "argmax_p2 barrier");

            ze_check_local(zeCommandListAppendMemoryCopy(
                               cmd_list, host_argmax_out, out_idx, sizeof(int32_t), nullptr, 0, nullptr),
                           "argmax_d2h");
        },
        "esimd_argmax_d2h");
    return true;
#else
    (void)ctx; (void)gb; (void)logits; (void)vocab_size; (void)host_argmax_out;
    return false;
#endif
}

} // namespace ops
