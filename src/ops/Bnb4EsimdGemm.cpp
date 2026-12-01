#include "Bnb4EsimdGemm.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdint>

namespace ops {

namespace esimd = sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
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

SYCL_ESIMD_FUNCTION inline void slm_fence_group() {
    esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none,
                 esimd::fence_scope::group>();
}

SYCL_ESIMD_FUNCTION inline void sbar_signal() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
}

SYCL_ESIMD_FUNCTION inline void sbar_wait() {
    exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();
}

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

template <bool ScaleBf16>
SYCL_ESIMD_FUNCTION inline float load_scale_scalar(const void* base, size_t idx) {
    if constexpr (ScaleBf16) {
        return static_cast<float>(static_cast<const bf16*>(base)[idx]);
    } else {
        return static_cast<const float*>(base)[idx];
    }
}

SYCL_ESIMD_FUNCTION inline esimd_simd<uint32_t, 32> dequant_32bytes_to_bf16_pairs(
    esimd_simd<uint8_t, 32> raw32,
    float s0, float s1, float s2, float s3) {
    esimd_simd<float, 32> sv;
    sv.template select<8, 1>(0)  = s0;
    sv.template select<8, 1>(8)  = s1;
    sv.template select<8, 1>(16) = s2;
    sv.template select<8, 1>(24) = s3;
    esimd_simd<bf16, 32> be =
        esimd::convert<bf16>(esimd::convert<float>(decode_std_nf4_h32(raw32 >> uint8_t(4))) * sv);
    esimd_simd<bf16, 32> bo =
        esimd::convert<bf16>(esimd::convert<float>(decode_std_nf4_h32(raw32 & uint8_t(0xF))) * sv);
    esimd_simd<uint16_t, 32> ue = be.template bit_cast_view<uint16_t>();
    esimd_simd<uint16_t, 32> uo = bo.template bit_cast_view<uint16_t>();
    return esimd::convert<uint32_t>(ue) | (esimd::convert<uint32_t>(uo) << 16);
}

inline int choose_swizzle(int grid_m, int grid_n) noexcept {
    if (grid_m * grid_n >= 32 && grid_n >= 8) {
        if (grid_m % 4 == 0) return 4;
        if (grid_m % 2 == 0) return 2;
    }
    return 1;
}

// =========================================================================
// 1. 128x128 BK=64 WG=32 GRF256 Pipelined Split-Barrier NF4 GEMM (16 KB SLM)
//    - 2 WGs/Xe-Core (64 HW threads) + 96 KB L1 cache!
//    - Pipelined next-K-tile A/W prefetch overlapped with XMX dpasw compute.
//    - Covers arbitrary M and N when Guarded=true.
// =========================================================================
template <bool ScaleBf16, bool Guarded>
struct EsimdNf4Gemm128x128Kernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int M;
    int N;
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBM = 128;
        constexpr int kBN = 128;
        constexpr int kDpasK = 16;
        constexpr int kBNtiles = kBN / 8;                    // 16
        constexpr int kBOpBytes = 256;                       // 16 * 8 * 2
        constexpr int kABufBytes = kBM * kDpasK * 2;         // 4096
        constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 4096
        constexpr int kStageBytes = kABufBytes + kBBufBytes; // 8192
        constexpr int kSlmBytes = 2 * kStageBytes;           // 16384 (16 KB)

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int swz_band = swizzle * grid_n;
        const int bm = (swizzle == 1)
                           ? (gid / grid_n)
                           : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
        const int bn = (swizzle == 1)
                           ? (gid % grid_n)
                           : ((gid % swz_band) / swizzle);

        // 8 (M) x 4 (N) -> each thread computes 16 rows x 32 cols = 2x4 dpasw<8,8>
        const int tid_m = tid >> 2;    // 0..7
        const int tid_n = tid & 3;     // 0..3
        const int lane_half = tid & 1; // 0..1 (adjacent threads share tid_m for dpasw)

        const int a_read_off0 = tid_m * 512 + lane_half * 128;
        const int a_read_off1 = tid_m * 512 + 256 + lane_half * 128;
        const int b_read_off_base = kABufBytes + (tid_n * 4) * kBOpBytes;

        const int a_row_base = bm * kBM + tid * 4;
        const int a_slm_store_off = tid * 128;

        const int b_ntile = tid >> 1;  // 0..15
        const int b_half = tid & 1;    // 0..1
        const int b_col0 = bn * kBN + b_ntile * 8 + b_half * 4;
        const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes + b_half * 16;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION {
            if constexpr (Guarded) return (r < M) ? r : (M - 1);
            else return r;
        };
        auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION {
            if constexpr (Guarded) return (c < N) ? c : (N - 1);
            else return c;
        };

        const uint16_t* a_ptr0 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 0)) * k_stride;
        const uint16_t* a_ptr1 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 1)) * k_stride;
        const uint16_t* a_ptr2 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 2)) * k_stride;
        const uint16_t* a_ptr3 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 3)) * k_stride;

        const int gn0 = clamp_n(b_col0 + 0);
        const int gn1 = clamp_n(b_col0 + 1);
        const int gn2 = clamp_n(b_col0 + 2);
        const int gn3 = clamp_n(b_col0 + 3);

        const uint8_t* w_ptr0 = W + static_cast<size_t>(gn0) * half_k;
        const uint8_t* w_ptr1 = W + static_cast<size_t>(gn1) * half_k;
        const uint8_t* w_ptr2 = W + static_cast<size_t>(gn2) * half_k;
        const uint8_t* w_ptr3 = W + static_cast<size_t>(gn3) * half_k;

        const size_t s_row0 = static_cast<size_t>(gn0) * num_groups;
        const size_t s_row1 = static_cast<size_t>(gn1) * num_groups;
        const size_t s_row2 = static_cast<size_t>(gn2) * num_groups;
        const size_t s_row3 = static_cast<size_t>(gn3) * num_groups;

        constexpr esimd::properties props_a{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<uint16_t, 64> a0, a1, a2, a3;
        esimd_simd<uint8_t, 32> w0, w1, w2, w3;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;

        esimd_simd<uint16_t, 64> na0, na1, na2, na3;
        esimd_simd<uint8_t, 32> nw0, nw1, nw2, nw3;
        float nsc0 = 0.0f, nsc1 = 0.0f, nsc2 = 0.0f, nsc3 = 0.0f;

        auto load_a = [&](int kt, esimd_simd<uint16_t, 64>& d0, esimd_simd<uint16_t, 64>& d1,
                          esimd_simd<uint16_t, 64>& d2, esimd_simd<uint16_t, 64>& d3) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kt) << 6;
            d0 = esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a);
            d1 = esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a);
            d2 = esimd::block_load<uint16_t, 64>(a_ptr2 + k_off, props_a);
            d3 = esimd::block_load<uint16_t, 64>(a_ptr3 + k_off, props_a);
        };
        auto load_w = [&](int kt, esimd_simd<uint8_t, 32>& d0, esimd_simd<uint8_t, 32>& d1,
                          esimd_simd<uint8_t, 32>& d2, esimd_simd<uint8_t, 32>& d3,
                          float& c0, float& c1, float& c2, float& c3) SYCL_ESIMD_FUNCTION {
            const size_t b_off = static_cast<size_t>(kt) << 5;
            auto u0 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr0 + b_off), props_w);
            auto u1 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr1 + b_off), props_w);
            auto u2 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr2 + b_off), props_w);
            auto u3 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr3 + b_off), props_w);
            d0 = u0.template bit_cast_view<uint8_t>().read();
            d1 = u1.template bit_cast_view<uint8_t>().read();
            d2 = u2.template bit_cast_view<uint8_t>().read();
            d3 = u3.template bit_cast_view<uint8_t>().read();
            c0 = load_scale_scalar<ScaleBf16>(S, s_row0 + kt);
            c1 = load_scale_scalar<ScaleBf16>(S, s_row1 + kt);
            c2 = load_scale_scalar<ScaleBf16>(S, s_row2 + kt);
            c3 = load_scale_scalar<ScaleBf16>(S, s_row3 + kt);
        };

        auto store_k16 = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            const int ak_off = ks * 16;
            esimd_simd<uint16_t, 64> ak;
            ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
            ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
            ak.template select<16, 1>(32) = a2.template select<16, 1>(ak_off);
            ak.template select<16, 1>(48) = a3.template select<16, 1>(ak_off);
            esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

            const int wb_off = ks * 8;
            esimd_simd<uint8_t, 32> raw32;
            raw32.template select<8, 1>(0)  = w0.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(8)  = w1.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(16) = w2.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(24) = w3.template select<8, 1>(wb_off);

            esimd_simd<uint32_t, 32> p32 = dequant_32bytes_to_bf16_pairs(raw32, sc0, sc1, sc2, sc3);
            const int b_slm = base + b_slm_tile_base;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<uint32_t, 4> four = p32.template select<4, 8>(kp).read();
                esimd::slm_block_store<uint32_t, 4>(b_slm + kp * 32, four);
            }
        };

        esimd_simd<float, 64> acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
        esimd_simd<float, 64> acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);
        esimd_simd<bf16, 64> sa0, sa1;
        esimd_simd<bf16, 128> sb0, sb1, sb2, sb3;

        auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            sa0 = esimd::slm_block_load<bf16, 64>(base + a_read_off0);
            sa1 = esimd::slm_block_load<bf16, 64>(base + a_read_off1);
            sb0 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 0 * kBOpBytes);
            sb1 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 1 * kBOpBytes);
            sb2 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 2 * kBOpBytes);
            sb3 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 3 * kBOpBytes);
        };

        auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
            acc00 = esimd::xmx::dpasw<8, 8, float>(acc00, sb0, sa0);
            acc10 = esimd::xmx::dpasw<8, 8, float>(acc10, sb0, sa1);
            acc01 = esimd::xmx::dpasw<8, 8, float>(acc01, sb1, sa0);
            acc11 = esimd::xmx::dpasw<8, 8, float>(acc11, sb1, sa1);
            acc02 = esimd::xmx::dpasw<8, 8, float>(acc02, sb2, sa0);
            acc12 = esimd::xmx::dpasw<8, 8, float>(acc12, sb2, sa1);
            acc03 = esimd::xmx::dpasw<8, 8, float>(acc03, sb3, sa0);
            acc13 = esimd::xmx::dpasw<8, 8, float>(acc13, sb3, sa1);
        };

        load_a(0, a0, a1, a2, a3);
        load_w(0, w0, w1, w2, w3, sc0, sc1, sc2, sc3);
        store_k16(0, 0);
        slm_fence_group();
        esimd::barrier();
        load_slm_ops(0);
        store_k16(1, 1);
        slm_fence_group();
        sbar_signal();

        for (int kt = 0; kt < nk; ++kt) {
            compute_ops();
            if (kt + 1 < nk) load_a(kt + 1, na0, na1, na2, na3);
            sbar_wait();
            load_slm_ops(1);
            store_k16(0, 2);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            if (kt + 1 < nk) load_w(kt + 1, nw0, nw1, nw2, nw3, nsc0, nsc1, nsc2, nsc3);
            sbar_wait();
            load_slm_ops(0);
            store_k16(1, 3);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            if (kt + 1 < nk) {
                a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                sc0 = nsc0; sc1 = nsc1; sc2 = nsc2; sc3 = nsc3;
            }
            sbar_wait();
            load_slm_ops(1);
            if (kt + 1 < nk) {
                store_k16(0, 0);
                slm_fence_group();
                sbar_signal();
                compute_ops();
                sbar_wait();
                load_slm_ops(0);
                store_k16(1, 1);
                slm_fence_group();
                sbar_signal();
            } else {
                compute_ops();
            }
        }

        const int row0 = bm * kBM + tid_m * 16;
        const int col0 = bn * kBN + tid_n * 32;
        if constexpr (Guarded) {
            if (col0 >= N) return;
        }
        constexpr esimd::properties props_st64{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        auto store_block8 = [&](int r_base,
                                esimd_simd<float, 64>& c0, esimd_simd<float, 64>& c1,
                                esimd_simd<float, 64>& c2, esimd_simd<float, 64>& c3) SYCL_ESIMD_FUNCTION {
            const bool aligned_vec_store = ((N & 7) == 0) && (col0 + 32 <= N);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = r_base + m;
                if constexpr (Guarded) {
                    if (r >= M) continue;
                }
                esimd_simd<bf16, 32> out32;
                out32.template select<8, 1>(0)  = esimd::convert<bf16>(c0.template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(8)  = esimd::convert<bf16>(c1.template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(16) = esimd::convert<bf16>(c2.template select<8, 1>(m * 8).read());
                out32.template select<8, 1>(24) = esimd::convert<bf16>(c3.template select<8, 1>(m * 8).read());
                if constexpr (Guarded) {
                    if (aligned_vec_store) {
                        esimd::block_store<bf16, 32>(C + static_cast<size_t>(r) * N + col0, out32);
                    } else {
                        for (int j = 0; j < 32 && col0 + j < N; ++j) {
                            C[static_cast<size_t>(r) * N + col0 + j] = out32[j];
                        }
                    }
                } else {
                    esimd::block_store<bf16, 32>(C + static_cast<size_t>(r) * N + col0, out32, props_st64);
                }
            }
        };
        store_block8(row0,     acc00, acc01, acc02, acc03);
        store_block8(row0 + 8, acc10, acc11, acc12, acc13);
    }
};

// =========================================================================
// 2. 128x256 BK=64 WG=32 GRF256 Split-Barrier NF4 GEMM (24 KB SLM)
//    - FusedSwiglu=false: standard GEMM (N % 256 == 0, 128x256 output tile).
//    - FusedSwiglu=true : fused Gate+Up+SwiGLU (N == ff_dim, ff_dim % 128 == 0,
//      loads 128 gate cols + 128 matching up cols, shares A in SLM, fuses
//      SiLU(gate) * up in GRF, writes 128x128 output tile).
// =========================================================================
template <bool ScaleBf16, bool GuardM, bool FusedSwiglu = false>
struct EsimdNf4Gemm128x256Kernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int M;
    int N; // total N (FusedSwiglu=false) or ff_dim (FusedSwiglu=true)
    int K;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBM = 128;
        constexpr int kBN = 256;
        constexpr int kDpasK = 16;
        constexpr int kBNtiles = kBN / 8;                    // 32
        constexpr int kBOpBytes = 256;
        constexpr int kABufBytes = kBM * kDpasK * 2;         // 4096
        constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 8192
        constexpr int kStageBytes = kABufBytes + kBBufBytes; // 12288
        constexpr int kSlmBytes = 2 * kStageBytes;           // 24576 (24 KB)

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int swz_band = swizzle * grid_n;
        const int bm = (swizzle == 1)
                           ? (gid / grid_n)
                           : ((gid / swz_band) * swizzle + (gid % swz_band) % swizzle);
        const int bn = (swizzle == 1)
                           ? (gid % grid_n)
                           : ((gid % swz_band) / swizzle);

        const int tid_m = tid >> 3;    // 0..3 -> 32 rows
        const int tid_n = tid & 7;     // 0..7 -> 32 cols (standard) or 16 gate + 16 up cols (SwiGLU)
        const int lane_half = tid & 1; // 0..1

        const int a_read_base = tid_m * 1024 + lane_half * 128;
        const int b_read_off_base = FusedSwiglu
            ? (kABufBytes + (tid_n * 2) * kBOpBytes)
            : (kABufBytes + (tid_n * 4) * kBOpBytes);

        const int a_row_base = bm * kBM + tid * 4;
        const int a_slm_store_off = tid * 128;

        const int b_ntile = tid; // 0..31
        const int b_col0 = FusedSwiglu
            ? ((b_ntile < 16) ? (bn * 128 + b_ntile * 8) : (N + bn * 128 + (b_ntile - 16) * 8))
            : (bn * kBN + b_ntile * 8);
        const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION {
            if constexpr (GuardM) return (r < M) ? r : (M - 1);
            else return r;
        };

        const uint16_t* a_ptr0 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 0)) * k_stride;
        const uint16_t* a_ptr1 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 1)) * k_stride;
        const uint16_t* a_ptr2 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 2)) * k_stride;
        const uint16_t* a_ptr3 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 3)) * k_stride;

        const uint8_t* w_base = W + static_cast<size_t>(b_col0) * half_k;
        const size_t s_base = static_cast<size_t>(b_col0) * num_groups;

        constexpr esimd::properties props_a{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<uint16_t, 64> a0, a1, a2, a3;
        esimd_simd<uint8_t, 32> wr[8];
        float sc[8];

        auto load_tile = [&](int kt) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kt) << 6;
            a0 = esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a);
            a1 = esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a);
            a2 = esimd::block_load<uint16_t, 64>(a_ptr2 + k_off, props_a);
            a3 = esimd::block_load<uint16_t, 64>(a_ptr3 + k_off, props_a);
            const size_t b_off = static_cast<size_t>(kt) << 5;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                auto u = esimd::block_load<uint32_t, 8>(
                    reinterpret_cast<const uint32_t*>(w_base + static_cast<size_t>(c) * half_k + b_off), props_w);
                wr[c] = u.template bit_cast_view<uint8_t>().read();
                sc[c] = load_scale_scalar<ScaleBf16>(S, s_base + static_cast<size_t>(c) * num_groups + kt);
            }
        };

        auto store_k16 = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            const int ak_off = ks * 16;
            esimd_simd<uint16_t, 64> ak;
            ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
            ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
            ak.template select<16, 1>(32) = a2.template select<16, 1>(ak_off);
            ak.template select<16, 1>(48) = a3.template select<16, 1>(ak_off);
            esimd::slm_block_store<uint16_t, 64>(base + a_slm_store_off, ak);

            const int wb_off = ks * 8;
            const int b_slm = base + b_slm_tile_base;
            esimd_simd<uint8_t, 32> r_lo, r_hi;
            r_lo.template select<8, 1>(0)  = wr[0].template select<8, 1>(wb_off);
            r_lo.template select<8, 1>(8)  = wr[1].template select<8, 1>(wb_off);
            r_lo.template select<8, 1>(16) = wr[2].template select<8, 1>(wb_off);
            r_lo.template select<8, 1>(24) = wr[3].template select<8, 1>(wb_off);
            r_hi.template select<8, 1>(0)  = wr[4].template select<8, 1>(wb_off);
            r_hi.template select<8, 1>(8)  = wr[5].template select<8, 1>(wb_off);
            r_hi.template select<8, 1>(16) = wr[6].template select<8, 1>(wb_off);
            r_hi.template select<8, 1>(24) = wr[7].template select<8, 1>(wb_off);

            esimd_simd<uint32_t, 32> p_lo = dequant_32bytes_to_bf16_pairs(r_lo, sc[0], sc[1], sc[2], sc[3]);
            esimd_simd<uint32_t, 32> p_hi = dequant_32bytes_to_bf16_pairs(r_hi, sc[4], sc[5], sc[6], sc[7]);
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<uint32_t, 8> eight;
                eight.template select<4, 1>(0) = p_lo.template select<4, 8>(kp).read();
                eight.template select<4, 1>(4) = p_hi.template select<4, 8>(kp).read();
                esimd::slm_block_store<uint32_t, 8>(b_slm + kp * 32, eight);
            }
        };

        esimd_simd<float, 64> acc[4][4];
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;

        esimd_simd<bf16, 64> sa0, sa1, sa2, sa3;
        esimd_simd<bf16, 128> sb0, sb1, sb2, sb3;

        auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            sa0 = esimd::slm_block_load<bf16, 64>(base + a_read_base + 0);
            sa1 = esimd::slm_block_load<bf16, 64>(base + a_read_base + 256);
            sa2 = esimd::slm_block_load<bf16, 64>(base + a_read_base + 512);
            sa3 = esimd::slm_block_load<bf16, 64>(base + a_read_base + 768);
            sb0 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 0 * kBOpBytes);
            sb1 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 1 * kBOpBytes);
            if constexpr (FusedSwiglu) {
                sb2 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 16 * kBOpBytes);
                sb3 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 17 * kBOpBytes);
            } else {
                sb2 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 2 * kBOpBytes);
                sb3 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 3 * kBOpBytes);
            }
        };

        auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
            acc[3][0] = esimd::xmx::dpasw<8, 8, float>(acc[3][0], sb0, sa3);
            acc[0][1] = esimd::xmx::dpasw<8, 8, float>(acc[0][1], sb1, sa0);
            acc[1][1] = esimd::xmx::dpasw<8, 8, float>(acc[1][1], sb1, sa1);
            acc[2][1] = esimd::xmx::dpasw<8, 8, float>(acc[2][1], sb1, sa2);
            acc[3][1] = esimd::xmx::dpasw<8, 8, float>(acc[3][1], sb1, sa3);
            acc[0][0] = esimd::xmx::dpasw<8, 8, float>(acc[0][0], sb0, sa0);
            acc[1][0] = esimd::xmx::dpasw<8, 8, float>(acc[1][0], sb0, sa1);
            acc[2][0] = esimd::xmx::dpasw<8, 8, float>(acc[2][0], sb0, sa2);

            acc[3][2] = esimd::xmx::dpasw<8, 8, float>(acc[3][2], sb2, sa3);
            acc[0][3] = esimd::xmx::dpasw<8, 8, float>(acc[0][3], sb3, sa0);
            acc[1][3] = esimd::xmx::dpasw<8, 8, float>(acc[1][3], sb3, sa1);
            acc[2][3] = esimd::xmx::dpasw<8, 8, float>(acc[2][3], sb3, sa2);
            acc[3][3] = esimd::xmx::dpasw<8, 8, float>(acc[3][3], sb3, sa3);
            acc[0][2] = esimd::xmx::dpasw<8, 8, float>(acc[0][2], sb2, sa0);
            acc[1][2] = esimd::xmx::dpasw<8, 8, float>(acc[1][2], sb2, sa1);
            acc[2][2] = esimd::xmx::dpasw<8, 8, float>(acc[2][2], sb2, sa2);
        };

        load_tile(0);
        store_k16(0, 0);
        slm_fence_group();
        esimd::barrier();
        load_slm_ops(0);
        store_k16(1, 1);
        slm_fence_group();
        sbar_signal();

        for (int kt = 0; kt < nk; ++kt) {
            compute_ops();
            sbar_wait();
            load_slm_ops(1);
            store_k16(0, 2);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            sbar_wait();
            load_slm_ops(0);
            store_k16(1, 3);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            if (kt + 1 < nk) load_tile(kt + 1);
            sbar_wait();
            load_slm_ops(1);
            if (kt + 1 < nk) {
                store_k16(0, 0);
                slm_fence_group();
                sbar_signal();
                compute_ops();
                sbar_wait();
                load_slm_ops(0);
                store_k16(1, 1);
                slm_fence_group();
                sbar_signal();
            } else {
                compute_ops();
            }
        }

        const int row0 = bm * kBM + tid_m * 32;
        if constexpr (FusedSwiglu) {
            const int col0 = bn * 128 + tid_n * 16;
            constexpr esimd::properties props_st32{
                esimd::alignment<32>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int r = row0 + h * 8 + m;
                    if constexpr (GuardM) {
                        if (r >= M) continue;
                    }
                    esimd_simd<float, 8> g0 = acc[h][0].template select<8, 1>(m * 8).read();
                    esimd_simd<float, 8> g1 = acc[h][1].template select<8, 1>(m * 8).read();
                    esimd_simd<float, 8> u0 = acc[h][2].template select<8, 1>(m * 8).read();
                    esimd_simd<float, 8> u1 = acc[h][3].template select<8, 1>(m * 8).read();
                    esimd_simd<float, 8> y0 = (g0 / (1.0f + esimd::exp(-g0))) * u0;
                    esimd_simd<float, 8> y1 = (g1 / (1.0f + esimd::exp(-g1))) * u1;
                    esimd_simd<bf16, 16> out16;
                    out16.template select<8, 1>(0) = esimd::convert<bf16>(y0);
                    out16.template select<8, 1>(8) = esimd::convert<bf16>(y1);
                    esimd::block_store<bf16, 16>(C + static_cast<size_t>(r) * N + col0, out16, props_st32);
                }
            }
        } else {
            const int col0 = bn * kBN + tid_n * 32;
            constexpr esimd::properties props_st64{
                esimd::alignment<64>,
                esimd::cache_hint_L1<esimd::cache_hint::write_back>,
                esimd::cache_hint_L2<esimd::cache_hint::write_back>};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int r = row0 + h * 8 + m;
                    if constexpr (GuardM) {
                        if (r >= M) continue;
                    }
                    esimd_simd<bf16, 32> out32;
                    out32.template select<8, 1>(0)  = esimd::convert<bf16>(acc[h][0].template select<8, 1>(m * 8).read());
                    out32.template select<8, 1>(8)  = esimd::convert<bf16>(acc[h][1].template select<8, 1>(m * 8).read());
                    out32.template select<8, 1>(16) = esimd::convert<bf16>(acc[h][2].template select<8, 1>(m * 8).read());
                    out32.template select<8, 1>(24) = esimd::convert<bf16>(acc[h][3].template select<8, 1>(m * 8).read());
                    esimd::block_store<bf16, 32>(C + static_cast<size_t>(r) * N + col0, out32, props_st64);
                }
            }
        }
    }
};

// =========================================================================
// 3. 64x128 BK=64 WG=32 GRF256 Split-Barrier NF4 GEMM (12 KB SLM, M <= 64)
//    - Fast path for short prompts (e.g. M=9..64) and small VL tail chunks.
// =========================================================================
template <bool ScaleBf16, bool Guarded>
struct EsimdNf4Gemm64x128Kernel {
    const bf16* A;
    const uint8_t* W;
    const void* S;
    bf16* C;
    int M;
    int N;
    int K;
    int grid_n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kBM = 64;
        constexpr int kBN = 128;
        constexpr int kDpasK = 16;
        constexpr int kBNtiles = kBN / 8;                    // 16
        constexpr int kBOpBytes = 256;
        constexpr int kABufBytes = kBM * kDpasK * 2;         // 2048
        constexpr int kBBufBytes = kBNtiles * kBOpBytes;     // 4096
        constexpr int kStageBytes = kABufBytes + kBBufBytes; // 6144
        constexpr int kSlmBytes = 2 * kStageBytes;           // 12288 (12 KB)

        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        const int bm = gid / grid_n;
        const int bn = gid % grid_n;

        const int tid_m = tid >> 3;    // 0..3 -> 16 rows
        const int tid_n = tid & 7;     // 0..7 -> 16 cols
        const int lane_half = tid & 1; // 0..1

        const int a_read_off0 = tid_m * 512 + lane_half * 128;
        const int a_read_off1 = tid_m * 512 + 256 + lane_half * 128;
        const int b_read_off_base = kABufBytes + (tid_n * 2) * kBOpBytes;

        const int a_row_base = bm * kBM + tid * 2;
        const int a_slm_store_off = tid * 64;

        const int b_ntile = tid >> 1;
        const int b_half = tid & 1;
        const int b_col0 = bn * kBN + b_ntile * 8 + b_half * 4;
        const int b_slm_tile_base = kABufBytes + b_ntile * kBOpBytes + b_half * 16;

        const size_t k_stride = static_cast<size_t>(K);
        const size_t half_k = static_cast<size_t>(K >> 1);
        const size_t num_groups = static_cast<size_t>(K >> 6);
        const int nk = K >> 6;

        auto clamp_m = [&](int r) SYCL_ESIMD_FUNCTION {
            if constexpr (Guarded) return (r < M) ? r : (M - 1);
            else return r;
        };
        auto clamp_n = [&](int c) SYCL_ESIMD_FUNCTION {
            if constexpr (Guarded) return (c < N) ? c : (N - 1);
            else return c;
        };

        const uint16_t* a_ptr0 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 0)) * k_stride;
        const uint16_t* a_ptr1 = reinterpret_cast<const uint16_t*>(A) + static_cast<size_t>(clamp_m(a_row_base + 1)) * k_stride;

        const int gn0 = clamp_n(b_col0 + 0);
        const int gn1 = clamp_n(b_col0 + 1);
        const int gn2 = clamp_n(b_col0 + 2);
        const int gn3 = clamp_n(b_col0 + 3);

        const uint8_t* w_ptr0 = W + static_cast<size_t>(gn0) * half_k;
        const uint8_t* w_ptr1 = W + static_cast<size_t>(gn1) * half_k;
        const uint8_t* w_ptr2 = W + static_cast<size_t>(gn2) * half_k;
        const uint8_t* w_ptr3 = W + static_cast<size_t>(gn3) * half_k;

        const size_t s_row0 = static_cast<size_t>(gn0) * num_groups;
        const size_t s_row1 = static_cast<size_t>(gn1) * num_groups;
        const size_t s_row2 = static_cast<size_t>(gn2) * num_groups;
        const size_t s_row3 = static_cast<size_t>(gn3) * num_groups;

        constexpr esimd::properties props_a{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_w{
            esimd::alignment<32>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd_simd<uint16_t, 64> a0, a1;
        esimd_simd<uint8_t, 32> w0, w1, w2, w3;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;

        auto load_tile = [&](int kt) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kt) << 6;
            a0 = esimd::block_load<uint16_t, 64>(a_ptr0 + k_off, props_a);
            a1 = esimd::block_load<uint16_t, 64>(a_ptr1 + k_off, props_a);
            const size_t b_off = static_cast<size_t>(kt) << 5;
            auto u0 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr0 + b_off), props_w);
            auto u1 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr1 + b_off), props_w);
            auto u2 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr2 + b_off), props_w);
            auto u3 = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(w_ptr3 + b_off), props_w);
            w0 = u0.template bit_cast_view<uint8_t>().read();
            w1 = u1.template bit_cast_view<uint8_t>().read();
            w2 = u2.template bit_cast_view<uint8_t>().read();
            w3 = u3.template bit_cast_view<uint8_t>().read();
            sc0 = load_scale_scalar<ScaleBf16>(S, s_row0 + kt);
            sc1 = load_scale_scalar<ScaleBf16>(S, s_row1 + kt);
            sc2 = load_scale_scalar<ScaleBf16>(S, s_row2 + kt);
            sc3 = load_scale_scalar<ScaleBf16>(S, s_row3 + kt);
        };

        auto store_k16 = [&](int buf, int ks) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            const int ak_off = ks * 16;
            esimd_simd<uint16_t, 32> ak;
            ak.template select<16, 1>(0)  = a0.template select<16, 1>(ak_off);
            ak.template select<16, 1>(16) = a1.template select<16, 1>(ak_off);
            esimd::slm_block_store<uint16_t, 32>(base + a_slm_store_off, ak);

            const int wb_off = ks * 8;
            esimd_simd<uint8_t, 32> raw32;
            raw32.template select<8, 1>(0)  = w0.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(8)  = w1.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(16) = w2.template select<8, 1>(wb_off);
            raw32.template select<8, 1>(24) = w3.template select<8, 1>(wb_off);

            esimd_simd<uint32_t, 32> p32 = dequant_32bytes_to_bf16_pairs(raw32, sc0, sc1, sc2, sc3);
            const int b_slm = base + b_slm_tile_base;
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd_simd<uint32_t, 4> four = p32.template select<4, 8>(kp).read();
                esimd::slm_block_store<uint32_t, 4>(b_slm + kp * 32, four);
            }
        };

        esimd_simd<float, 64> acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
        esimd_simd<bf16, 64> sa0, sa1;
        esimd_simd<bf16, 128> sb0, sb1;

        auto load_slm_ops = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int base = buf * kStageBytes;
            sa0 = esimd::slm_block_load<bf16, 64>(base + a_read_off0);
            sa1 = esimd::slm_block_load<bf16, 64>(base + a_read_off1);
            sb0 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 0 * kBOpBytes);
            sb1 = esimd::slm_block_load<bf16, 128>(base + b_read_off_base + 1 * kBOpBytes);
        };
        auto compute_ops = [&]() SYCL_ESIMD_FUNCTION {
            acc00 = esimd::xmx::dpasw<8, 8, float>(acc00, sb0, sa0);
            acc10 = esimd::xmx::dpasw<8, 8, float>(acc10, sb0, sa1);
            acc01 = esimd::xmx::dpasw<8, 8, float>(acc01, sb1, sa0);
            acc11 = esimd::xmx::dpasw<8, 8, float>(acc11, sb1, sa1);
        };

        load_tile(0);
        store_k16(0, 0);
        slm_fence_group();
        esimd::barrier();
        load_slm_ops(0);
        store_k16(1, 1);
        slm_fence_group();
        sbar_signal();

        for (int kt = 0; kt < nk; ++kt) {
            compute_ops();
            sbar_wait();
            load_slm_ops(1);
            store_k16(0, 2);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            sbar_wait();
            load_slm_ops(0);
            store_k16(1, 3);
            slm_fence_group();
            sbar_signal();

            compute_ops();
            if (kt + 1 < nk) load_tile(kt + 1);
            sbar_wait();
            load_slm_ops(1);
            if (kt + 1 < nk) {
                store_k16(0, 0);
                slm_fence_group();
                sbar_signal();
                compute_ops();
                sbar_wait();
                load_slm_ops(0);
                store_k16(1, 1);
                slm_fence_group();
                sbar_signal();
            } else {
                compute_ops();
            }
        }

        const int row0 = bm * kBM + tid_m * 16;
        const int col0 = bn * kBN + tid_n * 16;
        if constexpr (Guarded) {
            if (col0 >= N) return;
        }
        auto store_block8 = [&](int r_base, esimd_simd<float, 64>& c0, esimd_simd<float, 64>& c1) SYCL_ESIMD_FUNCTION {
            const bool aligned_vec_store = ((N & 7) == 0) && (col0 + 16 <= N);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int r = r_base + m;
                if constexpr (Guarded) {
                    if (r >= M) continue;
                }
                esimd_simd<bf16, 16> out16;
                out16.template select<8, 1>(0) = esimd::convert<bf16>(c0.template select<8, 1>(m * 8).read());
                out16.template select<8, 1>(8) = esimd::convert<bf16>(c1.template select<8, 1>(m * 8).read());
                if constexpr (Guarded) {
                    if (aligned_vec_store) {
                        esimd::block_store<bf16, 16>(C + static_cast<size_t>(r) * N + col0, out16);
                    } else {
                        for (int j = 0; j < 16 && col0 + j < N; ++j) {
                            C[static_cast<size_t>(r) * N + col0 + j] = out16[j];
                        }
                    }
                } else {
                    esimd::block_store<bf16, 16>(C + static_cast<size_t>(r) * N + col0, out16);
                }
            }
        };
        store_block8(row0,     acc00, acc01);
        store_block8(row0 + 8, acc10, acc11);
    }
};

template <bool ScaleBf16>
void dispatch_nf4_gemm(sycl::queue& q,
                       const uint8_t* w_packed,
                       const void* scales,
                       const bf16* a,
                       bf16* c,
                       int M,
                       int N,
                       int K) {
    const bool c_aligned64 = (reinterpret_cast<uintptr_t>(c) & 63u) == 0;
    const bool c_aligned16 = (reinterpret_cast<uintptr_t>(c) & 15u) == 0;

    if (M <= 64) {
        const int grid_m = (M + 63) / 64;
        const int grid_n = (N + 127) / 128;
        auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_m * grid_n) * 32, 32);
        if ((M % 64 == 0) && (N % 128 == 0) && c_aligned16) {
            q.parallel_for(ndr, EsimdNf4Gemm64x128Kernel<ScaleBf16, false>{a, w_packed, scales, c, M, N, K, grid_n});
        } else {
            q.parallel_for(ndr, EsimdNf4Gemm64x128Kernel<ScaleBf16, true>{a, w_packed, scales, c, M, N, K, grid_n});
        }
        return;
    }

    if (M >= 192 && (N % 256 == 0) && c_aligned64) {
        const int grid_m = (M + 127) / 128;
        const int grid_n = N / 256;
        const int wgs = grid_m * grid_n;
        if (wgs >= 32 && ((wgs % 32 == 0) || N >= 16384 || K >= 6144)) {
            const int swz = choose_swizzle(grid_m, grid_n);
            auto ndr = sycl::nd_range<1>(static_cast<size_t>(wgs) * 32, 32);
            if (M % 128 == 0) {
                q.parallel_for(ndr, EsimdNf4Gemm128x256Kernel<ScaleBf16, false>{
                    a, w_packed, scales, c, M, N, K, grid_n, swz});
            } else {
                q.parallel_for(ndr, EsimdNf4Gemm128x256Kernel<ScaleBf16, true>{
                    a, w_packed, scales, c, M, N, K, grid_n, swz});
            }
            return;
        }
    }

    const int grid_m = (M + 127) / 128;
    const int grid_n = (N + 127) / 128;
    const int swz = choose_swizzle(grid_m, grid_n);
    auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_m * grid_n) * 32, 32);
    if ((M % 128 == 0) && (N % 128 == 0) && c_aligned64) {
        q.parallel_for(ndr, EsimdNf4Gemm128x128Kernel<ScaleBf16, false>{
            a, w_packed, scales, c, M, N, K, grid_n, swz});
    } else {
        q.parallel_for(ndr, EsimdNf4Gemm128x128Kernel<ScaleBf16, true>{
            a, w_packed, scales, c, M, N, K, grid_n, swz});
    }
}

} // namespace

bool try_esimd_nf4_gemm_bf16(Context& ctx,
                             const uint8_t* w_packed,
                             const void* scales,
                             bool scales_bf16,
                             const bf16* a,
                             bf16* c,
                             int M,
                             int N,
                             int K,
                             int group_size) {
    if (!w_packed || !scales || !a || !c ||
        M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0 || group_size != 64) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(a) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w_packed) & 31u) != 0)) {
        return false;
    }
    auto& q = ctx.queue();
    if (scales_bf16) {
        dispatch_nf4_gemm<true>(q, w_packed, scales, a, c, M, N, K);
    } else {
        dispatch_nf4_gemm<false>(q, w_packed, scales, a, c, M, N, K);
    }
    return true;
}

template <bool ScaleBf16>
void dispatch_nf4_swiglu_gemm(sycl::queue& q,
                              const uint8_t* w_packed,
                              const void* scales,
                              const bf16* a,
                              bf16* out,
                              int M,
                              int ff_dim,
                              int K) {
    const int grid_m = (M + 127) / 128;
    const int grid_n = ff_dim / 128;
    const int swz = choose_swizzle(grid_m, grid_n);
    auto ndr = sycl::nd_range<1>(static_cast<size_t>(grid_m * grid_n) * 32, 32);
    if (M % 128 == 0) {
        q.parallel_for(ndr, EsimdNf4Gemm128x256Kernel<ScaleBf16, false, true>{
            a, w_packed, scales, out, M, ff_dim, K, grid_n, swz});
    } else {
        q.parallel_for(ndr, EsimdNf4Gemm128x256Kernel<ScaleBf16, true, true>{
            a, w_packed, scales, out, M, ff_dim, K, grid_n, swz});
    }
}

bool try_esimd_nf4_gate_up_swiglu_gemm_bf16(Context& ctx,
                                            const uint8_t* w_packed,
                                            const void* scales,
                                            bool scales_bf16,
                                            const bf16* a,
                                            bf16* out,
                                            int M,
                                            int ff_dim,
                                            int K,
                                            int group_size) {
    if (!w_packed || !scales || !a || !out ||
        M <= 0 || ff_dim <= 0 || (ff_dim & 127) != 0 ||
        K <= 0 || (K & 63) != 0 || group_size != 64) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(a) & 63u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w_packed) & 31u) != 0) ||
        ((reinterpret_cast<uintptr_t>(out) & 31u) != 0)) {
        return false;
    }
    auto& q = ctx.queue();
    if (scales_bf16) {
        dispatch_nf4_swiglu_gemm<true>(q, w_packed, scales, a, out, M, ff_dim, K);
    } else {
        dispatch_nf4_swiglu_gemm<false>(q, w_packed, scales, a, out, M, ff_dim, K);
    }
    return true;
}

} // namespace ops
