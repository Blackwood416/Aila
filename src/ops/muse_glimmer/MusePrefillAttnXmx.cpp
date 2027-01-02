#include "MuseGlimmerBnb4L0Ops.hpp"
#include "base/EnvUtils.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace ops {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr auto kA16 = esimd::properties{esimd::alignment<16>};

// Transpose [8 keys, 4 VNNI bf16 pairs] -> [4 VNNI bf16 pairs, 8 keys] for DG2 xmx::dpas B operand.
// Same layout verified in Aurex EsimdSdpaPrefillQsaD256Kernel.
SYCL_ESIMD_FUNCTION inline esimd::simd<uint32_t, 32> muse_transpose_8x4_u32_reg(
    esimd::simd<uint32_t, 4> r0, esimd::simd<uint32_t, 4> r1,
    esimd::simd<uint32_t, 4> r2, esimd::simd<uint32_t, 4> r3,
    esimd::simd<uint32_t, 4> r4, esimd::simd<uint32_t, 4> r5,
    esimd::simd<uint32_t, 4> r6, esimd::simd<uint32_t, 4> r7) {
    esimd::simd<uint32_t, 8> t0, t1, t2, t3;
    t0.select<4, 2>(0) = r0; t0.select<4, 2>(1) = r1;
    t1.select<4, 2>(0) = r2; t1.select<4, 2>(1) = r3;
    t2.select<4, 2>(0) = r4; t2.select<4, 2>(1) = r5;
    t3.select<4, 2>(0) = r6; t3.select<4, 2>(1) = r7;

    auto q0 = t0.bit_cast_view<uint64_t>();
    auto q1 = t1.bit_cast_view<uint64_t>();
    auto q2 = t2.bit_cast_view<uint64_t>();
    auto q3 = t3.bit_cast_view<uint64_t>();

    esimd::simd<uint64_t, 8> u_lo, u_hi;
    u_lo.select<4, 2>(0) = q0; u_lo.select<4, 2>(1) = q1;
    u_hi.select<4, 2>(0) = q2; u_hi.select<4, 2>(1) = q3;
    auto lo32 = u_lo.bit_cast_view<uint32_t>();
    auto hi32 = u_hi.bit_cast_view<uint32_t>();

    esimd::simd<uint32_t, 32> out;
    out.select<4, 1>(0)  = lo32.select<4, 1>(0);
    out.select<4, 1>(4)  = hi32.select<4, 1>(0);
    out.select<4, 1>(8)  = lo32.select<4, 1>(4);
    out.select<4, 1>(12) = hi32.select<4, 1>(4);
    out.select<4, 1>(16) = lo32.select<4, 1>(8);
    out.select<4, 1>(20) = hi32.select<4, 1>(8);
    out.select<4, 1>(24) = lo32.select<4, 1>(12);
    out.select<4, 1>(28) = hi32.select<4, 1>(12);
    return out;
}

template <bool Pow2Ring, bool IsRing, bool HasGate>
struct MuseAttnPrefillGqa16XmxKernel {
    static constexpr int kWg = 2;              // 2 threads split head_dim=128 (64 dims each)
    static constexpr int kD = 128;
    static constexpr int kDSlice = 64;
    static constexpr int kGTile = 8;           // 8 Q heads per WG (2 WGs share 1 KV head in L1)
    static constexpr int kAccElems = kGTile * 8;   // 64 floats
    static constexpr int kAElems = kGTile * 16;    // 128 bf16
    static constexpr int kThreadFloats = 2 * kAccElems; // 128 floats (two 8-key halves)
    static constexpr int kBankBytes = kWg * kThreadFloats * 4; // 1024 B
    static constexpr int kSlmBytes = 2 * kBankBytes;           // 2048 B double-buffered

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    const bf16* gate;
    bf16* O;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0 or 1
        const int groups_per_row = num_heads / kGTile;
        // Heavy-first dispatch: longest causal rows launch first to avoid tail waves.
        const int row = (rows - 1) - (group_id / groups_per_row);
        const int g_idx = group_id % groups_per_row;
        const int h0 = g_idx * kGTile;
        const int kv_h = h0 / 16;
        const int d_base = tid * kDSlice;
        const int mask = cache_rows - 1;

        const int abs_q = start_pos + row;
        const int key_lo = (window > 0 && abs_q - window + 1 > 0) ? (abs_q - window + 1) : 0;
        const int key_hi = abs_q;
        const int total_toks = key_hi + 1 - key_lo;

        // Load Q[8, 64] -> 4 x dpas A-operand tiles [8, 16] BF16 (32 GRFs persistent).
        esimd::simd<bf16, kAElems> Q_reg[4];
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const size_t q_off = (static_cast<size_t>(row) * static_cast<size_t>(num_heads) +
                                  static_cast<size_t>(h0 + q)) * kD + d_base;
            esimd::simd<bf16, 64> qv = esimd::block_load<bf16, 64>(Q + q_off, kA16);
            Q_reg[0].template select<16, 1>(q * 16) = qv.template select<16, 1>(0);
            Q_reg[1].template select<16, 1>(q * 16) = qv.template select<16, 1>(16);
            Q_reg[2].template select<16, 1>(q * 16) = qv.template select<16, 1>(32);
            Q_reg[3].template select<16, 1>(q * 16) = qv.template select<16, 1>(48);
        }

        // Persistent O accumulators: 8 x [8, 8] FP32 (64 GRFs persistent).
        esimd::simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kGTile> running_max(-1.0e30f);
        esimd::simd<float, kGTile> running_sum(0.0f);

        const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows) * kD;
        const bf16* k_head = K + kv_base + d_base;
        const bf16* v_head = V + kv_base + d_base;

        const esimd::simd<int, 16> iota16(0, 1);
        int parity = 0;

        for (int t0 = 0; t0 < total_toks; t0 += 16) {
            const int valid_n = (total_toks - t0) < 16 ? (total_toks - t0) : 16;
            int slots[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i < valid_n) {
                    const int abs_k = key_lo + t0 + i;
                    if constexpr (IsRing) {
                        if constexpr (Pow2Ring) {
                            slots[i] = abs_k & mask;
                        } else {
                            slots[i] = abs_k % cache_rows;
                        }
                    } else {
                        slots[i] = abs_k;
                    }
                } else {
                    slots[i] = 0; // safe readable slot; masked out via invalid_mask
                }
            }

            const int bank_off = parity * kBankBytes;

            // Phase 1: Q * K^T for keys [0..7] and [8..15] via XMX dpas<8, 8, float>.
#pragma unroll
            for (int th = 0; th < 2; ++th) {
                esimd::simd<uint32_t, 32> kr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(
                        k_head + static_cast<size_t>(slots[th * 8 + j]) * kD);
                    kr[j] = esimd::block_load<uint32_t, 32>(kp, kA16);
                }
                esimd::simd<float, kAccElems> s_part(0.0f);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int u0 = ks * 8;
                    esimd::simd<uint32_t, 64> B_u32;
                    B_u32.template select<32, 1>(0) = muse_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0).read(),
                        kr[1].template select<4, 1>(u0).read(),
                        kr[2].template select<4, 1>(u0).read(),
                        kr[3].template select<4, 1>(u0).read(),
                        kr[4].template select<4, 1>(u0).read(),
                        kr[5].template select<4, 1>(u0).read(),
                        kr[6].template select<4, 1>(u0).read(),
                        kr[7].template select<4, 1>(u0).read());
                    B_u32.template select<32, 1>(32) = muse_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0 + 4).read(),
                        kr[1].template select<4, 1>(u0 + 4).read(),
                        kr[2].template select<4, 1>(u0 + 4).read(),
                        kr[3].template select<4, 1>(u0 + 4).read(),
                        kr[4].template select<4, 1>(u0 + 4).read(),
                        kr[5].template select<4, 1>(u0 + 4).read(),
                        kr[6].template select<4, 1>(u0 + 4).read(),
                        kr[7].template select<4, 1>(u0 + 4).read());
                    esimd::simd<bf16, 128> B_bf = B_u32.template bit_cast_view<bf16>().read();
                    s_part = esimd::xmx::dpas<8, kGTile, float>(s_part, B_bf, Q_reg[ks]);
                }
                esimd::slm_block_store<float, kAccElems>(
                    static_cast<uint32_t>(bank_off + (tid * kThreadFloats + th * kAccElems) * 4),
                    s_part);
            }

            // Single WG barrier per 16 tokens (double-buffered SLM reduces the 2 d_halves).
            esimd::barrier();

            const uint32_t s_stride_bytes = static_cast<uint32_t>(kThreadFloats * 4);
            const uint32_t h1_off_bytes = static_cast<uint32_t>(kAccElems * 4);
            esimd::simd<float, kAccElems> s0 =
                esimd::slm_block_load<float, kAccElems>(static_cast<uint32_t>(bank_off)) +
                esimd::slm_block_load<float, kAccElems>(static_cast<uint32_t>(bank_off) + s_stride_bytes);
            esimd::simd<float, kAccElems> s1 =
                esimd::slm_block_load<float, kAccElems>(static_cast<uint32_t>(bank_off) + h1_off_bytes) +
                esimd::slm_block_load<float, kAccElems>(static_cast<uint32_t>(bank_off) + s_stride_bytes + h1_off_bytes);

            // Phase 2: Online softmax (base-2) with exact hi+lo BF16 P split (~15-bit P*V accuracy).
            esimd::simd<bf16, kAElems> P_hi;
            esimd::simd<bf16, kAElems> P_lo;
            const esimd::simd_mask<16> invalid_mask = (iota16 >= valid_n);
#pragma unroll
            for (int q = 0; q < kGTile; ++q) {
                esimd::simd<float, 16> sc;
                sc.template select<8, 1>(0) = s0.template select<8, 1>(q * 8) * scale_log2e;
                sc.template select<8, 1>(8) = s1.template select<8, 1>(q * 8) * scale_log2e;
                if (valid_n < 16) {
                    sc.merge(-1.0e30f, invalid_mask);
                }
                const float tile_max = esimd::hmax<float>(sc);
                const float prev_max = float(running_max[q]);
                const float new_max = (t0 == 0) ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                const float rescale = (t0 == 0) ? 0.0f : esimd::exp2(prev_max - new_max);
                esimd::simd<float, 16> diff = sc - new_max;
                diff = esimd::max<float>(diff, -126.0f);
                esimd::simd<float, 16> pf = esimd::exp2(diff);
                if (valid_n < 16) {
                    pf.merge(0.0f, invalid_mask);
                }
                running_sum[q] = float(running_sum[q]) * rescale + esimd::reduce<float>(pf, std::plus<>{});
                running_max[q] = new_max;
                esimd::simd<bf16, 16> phi = esimd::convert<bf16>(pf);
                esimd::simd<bf16, 16> plo = esimd::convert<bf16>(pf - esimd::convert<float>(phi));
                P_hi.template select<16, 1>(q * 16) = phi;
                P_lo.template select<16, 1>(q * 16) = plo;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                }
            }

            // Phase 3: P * V via hi+lo XMX dpas<8, 8, float>.
            esimd::simd<bf16, 128> B_v[8];
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                esimd::simd<bf16, 64> ve = esimd::block_load<bf16, 64>(
                    v_head + static_cast<size_t>(slots[kp * 2 + 0]) * kD, kA16);
                esimd::simd<bf16, 64> vo = esimd::block_load<bf16, 64>(
                    v_head + static_cast<size_t>(slots[kp * 2 + 1]) * kD, kA16);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    B_v[nt].template select<8, 2>(kp * 16 + 0) = ve.template select<8, 1>(nt * 8);
                    B_v[nt].template select<8, 2>(kp * 16 + 1) = vo.template select<8, 1>(nt * 8);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], B_v[nt], P_hi);
                O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], B_v[nt], P_lo);
            }

            parity ^= 1;
        }

        // Write normalized (+ optional fused sigmoid gate) BF16 output.
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd::simd<float, 64> out_f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_f.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8) * inv_sum;
            }
            const size_t out_off = (static_cast<size_t>(row) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h0 + q)) * kD + d_base;
            if constexpr (HasGate) {
                esimd::simd<float, 64> gv = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off, kA16));
                esimd::simd<float, 64> sig = 1.0f / (1.0f + esimd::exp(-gv));
                out_f *= sig;
            }
            esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(out_f), kA16);
        }
    }
};

template <bool Pow2Ring, bool IsRing, bool HasGate>
struct MuseAttnPrefillGqa16Xmx4RowKernel {
    static constexpr int kRowsPerWg = 4;
    static constexpr int kWg = kRowsPerWg * 2;        // 8 threads: 4 query rows x 2 d_halves (64 dims each)
    static constexpr int kD = 128;
    static constexpr int kDSlice = 64;
    static constexpr int kGTile = 8;                  // 8 Q heads per WG
    static constexpr int kAccElems = kGTile * 8;      // 64 floats
    static constexpr int kAElems = kGTile * 16;       // 128 bf16
    static constexpr int kThreadFloats = 2 * kAccElems; // 128 floats (two 8-key halves)
    // SLM layout (12 KB total, 1 WG uses only 96 persistent GRFs/thread):
    //   [0,    4096): K transposed B_bf [th=2][dh=2][ks=4][64 uint32_t]
    //   [4096, 8192): V raw bf16        [16 keys][128 bf16]
    //   [8192,12288): S partial sums    [r_loc=4][dh=2][128 floats]
    static constexpr uint32_t kKBase = 0u;
    static constexpr uint32_t kVBase = 4096u;
    static constexpr uint32_t kSBase = 8192u;
    static constexpr uint32_t kSlmBytes = 12288u;

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    const bf16* gate;
    bf16* O;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..7
        const int r_loc = tid >> 1;                                 // 0..3
        const int dh = tid & 1;                                     // 0 or 1
        const int d_base = dh * kDSlice;

        const int groups_per_row = num_heads / kGTile;
        const int row_groups = (rows + kRowsPerWg - 1) / kRowsPerWg;
        // Heavy-first dispatch across 4-row blocks.
        const int rg = (row_groups - 1) - (group_id / groups_per_row);
        const int g_idx = group_id % groups_per_row;
        const int row0 = rg * kRowsPerWg;
        const int row_last = (row0 + kRowsPerWg - 1 < rows) ? (row0 + kRowsPerWg - 1) : (rows - 1);
        const int my_row = row0 + r_loc;
        const bool row_valid = (my_row < rows);
        const int h0 = g_idx * kGTile;
        const int kv_h = h0 / 16;
        const int mask = cache_rows - 1;

        const int abs_q0 = start_pos + row0;
        const int abs_ql = start_pos + row_last;
        const int win_lo = (window > 0 && abs_q0 - window + 1 > 0) ? (abs_q0 - window + 1) : 0;
        const int win_hi = abs_ql;

        const int my_abs_q = row_valid ? (start_pos + my_row) : abs_q0;
        const int my_lo = (window > 0 && my_abs_q - window + 1 > 0) ? (my_abs_q - window + 1) : 0;
        const int my_hi = my_abs_q;

        // Load Q[8, 64] -> 4 x dpas A-operand tiles [8, 16] BF16 (32 GRFs).
        esimd::simd<bf16, kAElems> Q_reg[4];
        if (row_valid) {
#pragma unroll
            for (int q = 0; q < kGTile; ++q) {
                const size_t q_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                      static_cast<size_t>(h0 + q)) * kD + d_base;
                esimd::simd<bf16, 64> qv = esimd::block_load<bf16, 64>(Q + q_off, kA16);
                Q_reg[0].template select<16, 1>(q * 16) = qv.template select<16, 1>(0);
                Q_reg[1].template select<16, 1>(q * 16) = qv.template select<16, 1>(16);
                Q_reg[2].template select<16, 1>(q * 16) = qv.template select<16, 1>(32);
                Q_reg[3].template select<16, 1>(q * 16) = qv.template select<16, 1>(48);
            }
        }

        esimd::simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kGTile> running_max(-1.0e30f);
        esimd::simd<float, kGTile> running_sum(0.0f);
        bool has_any_tile = false;

        const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows) * kD;
        const bf16* k_head = K + kv_base;
        const bf16* v_head = V + kv_base;

        const esimd::simd<int, 16> iota16(0, 1);

        for (int t0 = win_lo; t0 <= win_hi; t0 += 16) {
            const int tile_valid = (win_hi + 1 - t0) < 16 ? (win_hi + 1 - t0) : 16;
            int slots[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i < tile_valid) {
                    const int abs_k = t0 + i;
                    if constexpr (IsRing) {
                        if constexpr (Pow2Ring) slots[i] = abs_k & mask;
                        else slots[i] = abs_k % cache_rows;
                    } else {
                        slots[i] = abs_k;
                    }
                } else {
                    slots[i] = 0;
                }
            }

            // Phase 0: threads 0..3 load & transpose K (shared 4x); threads 4..7 load raw V (in parallel!).
            if (tid < 4) {
                const int kth = tid >> 1; // 0 or 1
                const int kdh = tid & 1;  // 0 or 1
                const int kd_off = kdh * kDSlice;
                esimd::simd<uint32_t, 32> kr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(
                        k_head + static_cast<size_t>(slots[kth * 8 + j]) * kD + kd_off);
                    kr[j] = esimd::block_load<uint32_t, 32>(kp, kA16);
                }
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int u0 = ks * 8;
                    esimd::simd<uint32_t, 64> B_u32;
                    B_u32.template select<32, 1>(0) = muse_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0).read(),
                        kr[1].template select<4, 1>(u0).read(),
                        kr[2].template select<4, 1>(u0).read(),
                        kr[3].template select<4, 1>(u0).read(),
                        kr[4].template select<4, 1>(u0).read(),
                        kr[5].template select<4, 1>(u0).read(),
                        kr[6].template select<4, 1>(u0).read(),
                        kr[7].template select<4, 1>(u0).read());
                    B_u32.template select<32, 1>(32) = muse_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0 + 4).read(),
                        kr[1].template select<4, 1>(u0 + 4).read(),
                        kr[2].template select<4, 1>(u0 + 4).read(),
                        kr[3].template select<4, 1>(u0 + 4).read(),
                        kr[4].template select<4, 1>(u0 + 4).read(),
                        kr[5].template select<4, 1>(u0 + 4).read(),
                        kr[6].template select<4, 1>(u0 + 4).read(),
                        kr[7].template select<4, 1>(u0 + 4).read());
                    const uint32_t dst_off = kKBase + static_cast<uint32_t>(((kth * 2 + kdh) * 4 + ks) * 256);
                    esimd::slm_block_store<uint32_t, 64>(dst_off, B_u32);
                }
            } else {
                const int v_t = tid - 4; // 0..3 -> 4 keys each = 16 keys
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ki = v_t * 4 + r;
                    const bf16* vp = v_head + static_cast<size_t>(slots[ki]) * kD;
                    esimd::simd<bf16, 64> v0 = esimd::block_load<bf16, 64>(vp, kA16);
                    esimd::simd<bf16, 64> v1 = esimd::block_load<bf16, 64>(vp + 64, kA16);
                    const uint32_t dst_off = kVBase + static_cast<uint32_t>(ki * 256);
                    esimd::slm_block_store<bf16, 64>(dst_off, v0);
                    esimd::slm_block_store<bf16, 64>(dst_off + 128u, v1);
                }
            }
            esimd::barrier();

            const bool tile_active = row_valid && (t0 + 15 >= my_lo) && (t0 <= my_hi);

            // Phase 1: Q * K^T from SLM B_bf (all 4 rows reuse the transposed K tile!).
            if (tile_active) {
#pragma unroll
                for (int th = 0; th < 2; ++th) {
                    esimd::simd<float, kAccElems> s_part(0.0f);
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const uint32_t k_off = kKBase + static_cast<uint32_t>(((th * 2 + dh) * 4 + ks) * 256);
                        esimd::simd<uint32_t, 64> B_u32 = esimd::slm_block_load<uint32_t, 64>(k_off);
                        esimd::simd<bf16, 128> B_bf = B_u32.template bit_cast_view<bf16>().read();
                        s_part = esimd::xmx::dpas<8, kGTile, float>(s_part, B_bf, Q_reg[ks]);
                    }
                    const uint32_t s_off = kSBase + static_cast<uint32_t>((tid * kThreadFloats + th * kAccElems) * 4);
                    esimd::slm_block_store<float, kAccElems>(s_off, s_part);
                }
            }
            esimd::barrier();

            if (tile_active) {
                const uint32_t row_s_base = kSBase + static_cast<uint32_t>((r_loc * 2) * kThreadFloats * 4);
                const uint32_t s_stride_bytes = static_cast<uint32_t>(kThreadFloats * 4);
                const uint32_t h1_off_bytes = static_cast<uint32_t>(kAccElems * 4);
                esimd::simd<float, kAccElems> s0 =
                    esimd::slm_block_load<float, kAccElems>(row_s_base) +
                    esimd::slm_block_load<float, kAccElems>(row_s_base + s_stride_bytes);
                esimd::simd<float, kAccElems> s1 =
                    esimd::slm_block_load<float, kAccElems>(row_s_base + h1_off_bytes) +
                    esimd::slm_block_load<float, kAccElems>(row_s_base + s_stride_bytes + h1_off_bytes);

                const esimd::simd<int, 16> abs_k_vec = iota16 + t0;
                const esimd::simd_mask<16> invalid_mask = (abs_k_vec < my_lo) | (abs_k_vec > my_hi);
                const bool full_valid = (t0 >= my_lo) && (t0 + 15 <= my_hi);

                // Phase 2: Online softmax (base-2) with exact hi+lo BF16 P split.
                esimd::simd<bf16, kAElems> P_hi;
                esimd::simd<bf16, kAElems> P_lo;
#pragma unroll
                for (int q = 0; q < kGTile; ++q) {
                    esimd::simd<float, 16> sc;
                    sc.template select<8, 1>(0) = s0.template select<8, 1>(q * 8) * scale_log2e;
                    sc.template select<8, 1>(8) = s1.template select<8, 1>(q * 8) * scale_log2e;
                    if (!full_valid) sc.merge(-1.0e30f, invalid_mask);
                    const float tile_max = esimd::hmax<float>(sc);
                    const float prev_max = float(running_max[q]);
                    const float new_max = !has_any_tile ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                    const float rescale = !has_any_tile ? 0.0f : esimd::exp2(prev_max - new_max);
                    esimd::simd<float, 16> diff = sc - new_max;
                    diff = esimd::max<float>(diff, -126.0f);
                    esimd::simd<float, 16> pf = esimd::exp2(diff);
                    if (!full_valid) pf.merge(0.0f, invalid_mask);
                    running_sum[q] = float(running_sum[q]) * rescale + esimd::reduce<float>(pf, std::plus<>{});
                    running_max[q] = new_max;
                    esimd::simd<bf16, 16> phi = esimd::convert<bf16>(pf);
                    esimd::simd<bf16, 16> plo = esimd::convert<bf16>(pf - esimd::convert<float>(phi));
                    P_hi.template select<16, 1>(q * 16) = phi;
                    P_lo.template select<16, 1>(q * 16) = plo;
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                    }
                }
                has_any_tile = true;

                // Phase 3: P * V reading V from shared SLM (no global V loads!).
                esimd::simd<bf16, 128> B_v[8];
#pragma unroll
                for (int kp = 0; kp < 8; ++kp) {
                    const uint32_t ve_off = kVBase + static_cast<uint32_t>((kp * 2 + 0) * 256 + d_base * 2);
                    const uint32_t vo_off = kVBase + static_cast<uint32_t>((kp * 2 + 1) * 256 + d_base * 2);
                    esimd::simd<bf16, 64> ve = esimd::slm_block_load<bf16, 64>(ve_off);
                    esimd::simd<bf16, 64> vo = esimd::slm_block_load<bf16, 64>(vo_off);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        B_v[nt].template select<8, 2>(kp * 16 + 0) = ve.template select<8, 1>(nt * 8);
                        B_v[nt].template select<8, 2>(kp * 16 + 1) = vo.template select<8, 1>(nt * 8);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], B_v[nt], P_hi);
                    O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], B_v[nt], P_lo);
                }
            }
            esimd::barrier();
        }

        if (!row_valid) return;
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd::simd<float, 64> out_f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_f.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8) * inv_sum;
            }
            const size_t out_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h0 + q)) * kD + d_base;
            if constexpr (HasGate) {
                esimd::simd<float, 64> gv = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off, kA16));
                esimd::simd<float, 64> sig = 1.0f / (1.0f + esimd::exp(-gv));
                out_f *= sig;
            }
            esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(out_f), kA16);
        }
    }
};

// C6-2d: 32-key tile, 4 rows/WG, pre-packed VNNI B_v in SLM (zero per-row V shuffle),
// single online-softmax rescale across 32 keys, and 2x fewer barriers (192 vs 384 per 2K keys).
// SingleP=true drops the P_lo residual dpas pass (halves P*V dpas from 32->16, cuts P regs & ALU).
template <bool Pow2Ring, bool IsRing, bool HasGate, bool SingleP = false>
struct MuseAttnPrefillGqa16Xmx32KeyKernel {
    static constexpr int kRowsPerWg = 4;
    static constexpr int kWg = kRowsPerWg * 2;        // 8 threads: 4 query rows x 2 d_halves (64 dims each)
    static constexpr int kD = 128;
    static constexpr int kDSlice = 64;
    static constexpr int kGTile = 8;                  // 8 Q heads per WG
    static constexpr int kAccElems = kGTile * 8;      // 64 floats (8 Q x 8 keys)
    static constexpr int kAElems = kGTile * 16;       // 128 bf16 (8 Q x 16 keys)
    // SLM layout (24 KB total, 96 persistent GRFs/thread):
    //   [0,     8192): K transposed B_bf [sub=2][th=2][dh=2][ks=4][64 u32 = 256 B]
    //   [8192, 16384): V packed B_v      [sub=2][dh=2][nt=8][128 bf16 = 256 B]
    //   [16384,24576): S partial sums    [r_loc=4][dh=2][sub=2][th=2][64 f32 = 256 B]
    static constexpr uint32_t kKBase = 0u;
    static constexpr uint32_t kVBase = 8192u;
    static constexpr uint32_t kSBase = 16384u;
    static constexpr uint32_t kSlmBytes = 24576u;

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    const bf16* gate;
    bf16* O;
    int rows;
    int start_pos;
    int num_heads;
    int num_kv_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int group_id = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..7
        const int r_loc = tid >> 1;                                 // 0..3
        const int dh = tid & 1;                                     // 0 or 1
        const int d_base = dh * kDSlice;

        const int groups_per_row = num_heads / kGTile;
        const int row_groups = (rows + kRowsPerWg - 1) / kRowsPerWg;
        const int rg = (row_groups - 1) - (group_id / groups_per_row);
        const int g_idx = group_id % groups_per_row;
        const int row0 = rg * kRowsPerWg;
        const int row_last = (row0 + kRowsPerWg - 1 < rows) ? (row0 + kRowsPerWg - 1) : (rows - 1);
        const int my_row = row0 + r_loc;
        const bool row_valid = (my_row < rows);
        const int h0 = g_idx * kGTile;
        const int kv_h = h0 / 16;
        const int mask = cache_rows - 1;

        const int abs_q0 = start_pos + row0;
        const int abs_ql = start_pos + row_last;
        const int win_lo = (window > 0 && abs_q0 - window + 1 > 0) ? (abs_q0 - window + 1) : 0;
        const int win_hi = abs_ql;

        const int my_abs_q = row_valid ? (start_pos + my_row) : abs_q0;
        const int my_lo = (window > 0 && my_abs_q - window + 1 > 0) ? (my_abs_q - window + 1) : 0;
        const int my_hi = my_abs_q;

        esimd::simd<bf16, kAElems> Q_reg[4];
        if (row_valid) {
#pragma unroll
            for (int q = 0; q < kGTile; ++q) {
                const size_t q_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                      static_cast<size_t>(h0 + q)) * kD + d_base;
                esimd::simd<bf16, 64> qv = esimd::block_load<bf16, 64>(Q + q_off, kA16);
                Q_reg[0].template select<16, 1>(q * 16) = qv.template select<16, 1>(0);
                Q_reg[1].template select<16, 1>(q * 16) = qv.template select<16, 1>(16);
                Q_reg[2].template select<16, 1>(q * 16) = qv.template select<16, 1>(32);
                Q_reg[3].template select<16, 1>(q * 16) = qv.template select<16, 1>(48);
            }
        }

        esimd::simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kGTile> running_max(-1.0e30f);
        esimd::simd<float, kGTile> running_sum(0.0f);
        bool has_any_tile = false;

        const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows) * kD;
        const bf16* k_head = K + kv_base;
        const bf16* v_head = V + kv_base;
        const esimd::simd<int, 16> iota16(0, 1);

        for (int t0 = win_lo; t0 <= win_hi; t0 += 32) {
            const int tile_valid = (win_hi + 1 - t0) < 32 ? (win_hi + 1 - t0) : 32;
            int slots[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                if (i < tile_valid) {
                    const int abs_k = t0 + i;
                    if constexpr (IsRing) {
                        if constexpr (Pow2Ring) slots[i] = abs_k & mask;
                        else slots[i] = abs_k % cache_rows;
                    } else {
                        slots[i] = abs_k;
                    }
                } else {
                    slots[i] = 0;
                }
            }

            // Phase 0: threads 0..3 load & transpose K (2 x 16 keys); threads 4..7 load & pre-pack V into B_v!
            if (tid < 4) {
                const int kth = tid >> 1; // 0 or 1
                const int kdh = tid & 1;  // 0 or 1
                const int kd_off = kdh * kDSlice;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    esimd::simd<uint32_t, 32> kr[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t* kp = reinterpret_cast<const uint32_t*>(
                            k_head + static_cast<size_t>(slots[sub * 16 + kth * 8 + j]) * kD + kd_off);
                        kr[j] = esimd::block_load<uint32_t, 32>(kp, kA16);
                    }
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int u0 = ks * 8;
                        esimd::simd<uint32_t, 64> B_u32;
                        B_u32.template select<32, 1>(0) = muse_transpose_8x4_u32_reg(
                            kr[0].template select<4, 1>(u0).read(),
                            kr[1].template select<4, 1>(u0).read(),
                            kr[2].template select<4, 1>(u0).read(),
                            kr[3].template select<4, 1>(u0).read(),
                            kr[4].template select<4, 1>(u0).read(),
                            kr[5].template select<4, 1>(u0).read(),
                            kr[6].template select<4, 1>(u0).read(),
                            kr[7].template select<4, 1>(u0).read());
                        B_u32.template select<32, 1>(32) = muse_transpose_8x4_u32_reg(
                            kr[0].template select<4, 1>(u0 + 4).read(),
                            kr[1].template select<4, 1>(u0 + 4).read(),
                            kr[2].template select<4, 1>(u0 + 4).read(),
                            kr[3].template select<4, 1>(u0 + 4).read(),
                            kr[4].template select<4, 1>(u0 + 4).read(),
                            kr[5].template select<4, 1>(u0 + 4).read(),
                            kr[6].template select<4, 1>(u0 + 4).read(),
                            kr[7].template select<4, 1>(u0 + 4).read());
                        const uint32_t dst_off = kKBase + static_cast<uint32_t>(((((sub * 2 + kth) * 2 + kdh) * 4) + ks) * 256);
                        esimd::slm_block_store<uint32_t, 64>(dst_off, B_u32);
                    }
                }
            } else {
                const int vt = tid - 4;    // 0..3
                const int v_sub = vt >> 1; // 0 or 1 (16 keys each)
                const int v_dh = vt & 1;   // 0 or 1 (64 dims each)
                const int vd_off = v_dh * kDSlice;
                esimd::simd<bf16, 128> bv[8];
#pragma unroll
                for (int kp = 0; kp < 8; ++kp) {
                    esimd::simd<bf16, 64> ve = esimd::block_load<bf16, 64>(
                        v_head + static_cast<size_t>(slots[v_sub * 16 + kp * 2 + 0]) * kD + vd_off, kA16);
                    esimd::simd<bf16, 64> vo = esimd::block_load<bf16, 64>(
                        v_head + static_cast<size_t>(slots[v_sub * 16 + kp * 2 + 1]) * kD + vd_off, kA16);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        bv[nt].template select<8, 2>(kp * 16 + 0) = ve.template select<8, 1>(nt * 8);
                        bv[nt].template select<8, 2>(kp * 16 + 1) = vo.template select<8, 1>(nt * 8);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t dst_off = kVBase + static_cast<uint32_t>(((v_sub * 2 + v_dh) * 8 + nt) * 256);
                    esimd::slm_block_store<bf16, 128>(dst_off, bv[nt]);
                }
            }
            esimd::barrier();

            const bool tile_active = row_valid && (t0 + 31 >= my_lo) && (t0 <= my_hi);

            // Phase 1: Q * K^T for all 32 keys straight from SLM B_bf.
            if (tile_active) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                    for (int th = 0; th < 2; ++th) {
                        esimd::simd<float, kAccElems> s_part(0.0f);
#pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const uint32_t k_off = kKBase + static_cast<uint32_t>(((((sub * 2 + th) * 2 + dh) * 4) + ks) * 256);
                            esimd::simd<uint32_t, 64> B_u32 = esimd::slm_block_load<uint32_t, 64>(k_off);
                            esimd::simd<bf16, 128> B_bf = B_u32.template bit_cast_view<bf16>().read();
                            s_part = esimd::xmx::dpas<8, kGTile, float>(s_part, B_bf, Q_reg[ks]);
                        }
                        const uint32_t s_off = kSBase + static_cast<uint32_t>((((r_loc * 2 + dh) * 2 + sub) * 2 + th) * 256);
                        esimd::slm_block_store<float, kAccElems>(s_off, s_part);
                    }
                }
            }
            esimd::barrier();

            // Phase 2 & 3: Single online-softmax rescale across 32 keys + direct SLM B_v loads!
            if (tile_active) {
                const uint32_t s0_base = kSBase + static_cast<uint32_t>((r_loc * 2 * 4) * 256);
                const uint32_t s1_base = kSBase + static_cast<uint32_t>(((r_loc * 2 + 1) * 4) * 256);
                esimd::simd<float, kAccElems> s00 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 0u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 0u);
                esimd::simd<float, kAccElems> s01 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 256u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 256u);
                esimd::simd<float, kAccElems> s10 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 512u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 512u);
                esimd::simd<float, kAccElems> s11 =
                    esimd::slm_block_load<float, kAccElems>(s0_base + 768u) +
                    esimd::slm_block_load<float, kAccElems>(s1_base + 768u);

                const esimd::simd<int, 16> ak0 = iota16 + t0;
                const esimd::simd<int, 16> ak1 = iota16 + (t0 + 16);
                const esimd::simd_mask<16> inv0 = (ak0 < my_lo) | (ak0 > my_hi);
                const esimd::simd_mask<16> inv1 = (ak1 < my_lo) | (ak1 > my_hi);
                const bool full_valid = (t0 >= my_lo) && (t0 + 31 <= my_hi);

                esimd::simd<bf16, kAElems> P_hi0, P_lo0, P_hi1, P_lo1;
#pragma unroll
                for (int q = 0; q < kGTile; ++q) {
                    esimd::simd<float, 16> sc0, sc1;
                    sc0.template select<8, 1>(0) = s00.template select<8, 1>(q * 8) * scale_log2e;
                    sc0.template select<8, 1>(8) = s01.template select<8, 1>(q * 8) * scale_log2e;
                    sc1.template select<8, 1>(0) = s10.template select<8, 1>(q * 8) * scale_log2e;
                    sc1.template select<8, 1>(8) = s11.template select<8, 1>(q * 8) * scale_log2e;
                    if (!full_valid) {
                        sc0.merge(-1.0e30f, inv0);
                        sc1.merge(-1.0e30f, inv1);
                    }
                    const float m0 = esimd::hmax<float>(sc0);
                    const float m1 = esimd::hmax<float>(sc1);
                    const float tile_max = (m0 > m1) ? m0 : m1;
                    const float prev_max = float(running_max[q]);
                    const float new_max = !has_any_tile ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                    const float rescale = !has_any_tile ? 0.0f : esimd::exp2(prev_max - new_max);

                    esimd::simd<float, 16> pf0 = esimd::exp2(esimd::max<float>(sc0 - new_max, -126.0f));
                    esimd::simd<float, 16> pf1 = esimd::exp2(esimd::max<float>(sc1 - new_max, -126.0f));
                    if (!full_valid) {
                        pf0.merge(0.0f, inv0);
                        pf1.merge(0.0f, inv1);
                    }
                    running_sum[q] = float(running_sum[q]) * rescale +
                                     esimd::reduce<float>(pf0 + pf1, std::plus<>{});
                    running_max[q] = new_max;

                    esimd::simd<bf16, 16> ph0 = esimd::convert<bf16>(pf0);
                    esimd::simd<bf16, 16> ph1 = esimd::convert<bf16>(pf1);
                    P_hi0.template select<16, 1>(q * 16) = ph0;
                    P_hi1.template select<16, 1>(q * 16) = ph1;
                    if constexpr (!SingleP) {
                        esimd::simd<bf16, 16> pl0 = esimd::convert<bf16>(pf0 - esimd::convert<float>(ph0));
                        esimd::simd<bf16, 16> pl1 = esimd::convert<bf16>(pf1 - esimd::convert<float>(ph1));
                        P_lo0.template select<16, 1>(q * 16) = pl0;
                        P_lo1.template select<16, 1>(q * 16) = pl1;
                    }
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                    }
                }
                has_any_tile = true;

                // Zero V shuffling! Direct 256-byte B_v loads straight from SLM into dpas.
                const uint32_t v0_base = kVBase + static_cast<uint32_t>(dh * 8 * 256);
                const uint32_t v1_base = kVBase + static_cast<uint32_t>(((2 + dh) * 8) * 256);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    esimd::simd<bf16, 128> bv0 = esimd::slm_block_load<bf16, 128>(v0_base + static_cast<uint32_t>(nt * 256));
                    O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], bv0, P_hi0);
                    if constexpr (!SingleP) {
                        O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], bv0, P_lo0);
                    }
                    esimd::simd<bf16, 128> bv1 = esimd::slm_block_load<bf16, 128>(v1_base + static_cast<uint32_t>(nt * 256));
                    O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], bv1, P_hi1);
                    if constexpr (!SingleP) {
                        O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], bv1, P_lo1);
                    }
                }
            }
            esimd::barrier();
        }

        if (!row_valid) return;
        constexpr float kLog2e = 1.4426950408889634f;
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const float rsum = float(running_sum[q]);
            const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
            esimd::simd<float, 64> out_f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_f.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8) * inv_sum;
            }
            const size_t out_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h0 + q)) * kD + d_base;
            if constexpr (HasGate) {
                esimd::simd<float, 64> gv = esimd::convert<float>(esimd::block_load<bf16, 64>(gate + out_off, kA16));
                esimd::simd<float, 64> sig = 1.0f / (1.0f + esimd::exp2(-gv * kLog2e));
                out_f *= sig;
            }
            esimd::block_store<bf16, 64>(O + out_off, esimd::convert<bf16>(out_f), kA16);
        }
    }
};

template <bool Pow2Ring, bool IsRing, bool HasGate>
void launch_xmx(
    sycl::queue& q,
    const bf16* q_ptr, const bf16* k_cache, const bf16* v_cache,
    const bf16* gate_ptr, bf16* out_ptr,
    int rows, int start_pos, int num_heads, int num_kv_heads,
    int cache_rows, int window, float scale_log2e) {
    static const bool s_32key = aila::env::read_flag("AILA_MUSE_XMX_PREFILL_32KEY", true);
    static const bool s_single_p = aila::env::read_flag("AILA_MUSE_XMX_SINGLE_P", true);
    if (s_32key && rows >= 4) {
        if (s_single_p) {
            using KT32 = MuseAttnPrefillGqa16Xmx32KeyKernel<Pow2Ring, IsRing, HasGate, true>;
            const int groups_per_row = num_heads / KT32::kGTile;
            const int row_groups = (rows + KT32::kRowsPerWg - 1) / KT32::kRowsPerWg;
            const size_t total_wgs = static_cast<size_t>(row_groups) * static_cast<size_t>(groups_per_row);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(total_wgs * KT32::kWg), sycl::range<1>(KT32::kWg)),
                KT32{q_ptr, k_cache, v_cache, gate_ptr, out_ptr,
                     rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e});
        } else {
            using KT32 = MuseAttnPrefillGqa16Xmx32KeyKernel<Pow2Ring, IsRing, HasGate, false>;
            const int groups_per_row = num_heads / KT32::kGTile;
            const int row_groups = (rows + KT32::kRowsPerWg - 1) / KT32::kRowsPerWg;
            const size_t total_wgs = static_cast<size_t>(row_groups) * static_cast<size_t>(groups_per_row);
            q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(total_wgs * KT32::kWg), sycl::range<1>(KT32::kWg)),
                KT32{q_ptr, k_cache, v_cache, gate_ptr, out_ptr,
                     rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e});
        }
        return;
    }
    if (s_32key && rows >= 4) {
        using KT32 = MuseAttnPrefillGqa16Xmx32KeyKernel<Pow2Ring, IsRing, HasGate>;
        const int groups_per_row = num_heads / KT32::kGTile;
        const int row_groups = (rows + KT32::kRowsPerWg - 1) / KT32::kRowsPerWg;
        const size_t total_wgs = static_cast<size_t>(row_groups) * static_cast<size_t>(groups_per_row);
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * KT32::kWg), sycl::range<1>(KT32::kWg)),
            KT32{q_ptr, k_cache, v_cache, gate_ptr, out_ptr,
                 rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e});
        return;
    }
    static const bool s_4row = aila::env::read_flag("AILA_MUSE_XMX_PREFILL_4ROW", true);
    if (s_4row && rows >= 4) {
        using KT4 = MuseAttnPrefillGqa16Xmx4RowKernel<Pow2Ring, IsRing, HasGate>;
        const int groups_per_row = num_heads / KT4::kGTile;
        const int row_groups = (rows + KT4::kRowsPerWg - 1) / KT4::kRowsPerWg;
        const size_t total_wgs = static_cast<size_t>(row_groups) * static_cast<size_t>(groups_per_row);
        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * KT4::kWg), sycl::range<1>(KT4::kWg)),
            KT4{q_ptr, k_cache, v_cache, gate_ptr, out_ptr,
                rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e});
        return;
    }
    using KT = MuseAttnPrefillGqa16XmxKernel<Pow2Ring, IsRing, HasGate>;
    const int groups_per_row = num_heads / KT::kGTile;
    const size_t total_wgs = static_cast<size_t>(rows) * static_cast<size_t>(groups_per_row);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(total_wgs * KT::kWg), sycl::range<1>(KT::kWg)),
        KT{q_ptr, k_cache, v_cache, gate_ptr, out_ptr,
           rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e});
}

} // namespace

bool attention_prefill_gqa16_xmx_bf16(
    sycl::queue& q,
    const bf16* q_ptr,
    const bf16* k_cache,
    const bf16* v_cache,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int rows,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int cache_rows,
    int window,
    bool is_ring) {
    static const bool s_en = aila::env::read_flag("AILA_MUSE_XMX_PREFILL_ATTN", true);
    if (!s_en) return false;
    if (!q_ptr || !k_cache || !v_cache || !out_ptr) return false;
    if (rows < 1 || head_dim != 128 || num_kv_heads <= 0) return false;
    if (num_heads != num_kv_heads * 16) return false;
    if (cache_rows <= 0 || start_pos < 0) return false;
    if (!is_ring && start_pos + rows > cache_rows) return false;
    if (is_ring && window > 0 && window + rows > cache_rows) return false;
    if (((reinterpret_cast<std::uintptr_t>(q_ptr) |
          reinterpret_cast<std::uintptr_t>(k_cache) |
          reinterpret_cast<std::uintptr_t>(v_cache) |
          reinterpret_cast<std::uintptr_t>(out_ptr) |
          reinterpret_cast<std::uintptr_t>(gate_ptr)) & 15u) != 0) {
        return false;
    }

    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2e;
    const bool pow2 = is_ring && ((cache_rows & (cache_rows - 1)) == 0);
    const bool has_gate = (gate_ptr != nullptr);
    if (is_ring) {
        if (pow2) {
            if (has_gate) launch_xmx<true, true, true>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
            else          launch_xmx<true, true, false>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
        } else {
            if (has_gate) launch_xmx<false, true, true>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
            else          launch_xmx<false, true, false>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
        }
    } else {
        if (has_gate) launch_xmx<false, false, true>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
        else          launch_xmx<false, false, false>(q, q_ptr, k_cache, v_cache, gate_ptr, out_ptr, rows, start_pos, num_heads, num_kv_heads, cache_rows, window, scale_log2e);
    }
    return true;
}

// =========================================================================
// C13-1: L0 XMX dpas<8,8> BF16 4-row SplitK=16 Verify Stage-1 Kernel
// Replaces SIMT kQChunk=2 on sliding layers (0.158 ms -> ~0.04 ms target).
// =========================================================================
namespace {

inline void xmx_v_l0_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::ostringstream oss;
        oss << "MusePrefillAttnXmx L0: " << what << " failed (ze_result=" << static_cast<int>(r) << ")";
        throw std::runtime_error(oss.str());
    }
}

struct XmxVKKey {
    ze_context_handle_t zctx = nullptr;
    ze_device_handle_t zdev = nullptr;
    const char* name = nullptr;
    bool operator==(const XmxVKKey& o) const noexcept {
        return zctx == o.zctx && zdev == o.zdev && std::strcmp(name, o.name) == 0;
    }
};
struct XmxVKHash {
    size_t operator()(const XmxVKKey& k) const noexcept {
        size_t h = std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.zctx));
        h ^= std::hash<uintptr_t>{}(reinterpret_cast<uintptr_t>(k.zdev)) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<std::string_view>{}(k.name) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};
struct CachedXmxVK {
    std::unique_ptr<sycl::kernel_bundle<sycl::bundle_state::executable>> bundle;
    ze_kernel_handle_t zk = nullptr;
};

template <typename KernelT>
ze_kernel_handle_t get_or_load_xmx_v_l0(aurex::Context& actx, const char* name, int expected_args) {
    static std::mutex mu;
    static std::unordered_map<XmxVKKey, std::unique_ptr<CachedXmxVK>, XmxVKHash> cache;
    const XmxVKKey key{actx.ze_context(), actx.ze_device(), name};
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second->zk;

    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
        actx.sycl_queue().get_context(), {actx.sycl_queue().get_device()},
        {sycl::get_kernel_id<KernelT>()});
    sycl::kernel sk = bundle.get_kernel(sycl::get_kernel_id<KernelT>());
    ze_kernel_handle_t zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sk);
    ze_kernel_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    xmx_v_l0_check(zeKernelGetProperties(zk, &props), "zeKernelGetProperties");
    if (expected_args > 0 && static_cast<int>(props.numKernelArgs) != expected_args) {
        std::ostringstream oss;
        oss << "MusePrefillAttnXmx L0: kernel " << name << " arg mismatch (got="
            << props.numKernelArgs << ", expected=" << expected_args << ")";
        throw std::runtime_error(oss.str());
    }
    if (props.spillMemSize != 0 || props.privateMemSize != 0) {
        std::fprintf(stderr, "[MuseVerifyXmx] WARN kernel=%s spill=%u priv=%u\n",
                     name, props.spillMemSize, props.privateMemSize);
    }
    auto entry = std::make_unique<CachedXmxVK>();
    entry->bundle = std::make_unique<sycl::kernel_bundle<sycl::bundle_state::executable>>(std::move(bundle));
    entry->zk = zk;
    cache.emplace(key, std::move(entry));
    return zk;
}

template <bool Pow2Ring, bool IsRing>
struct MuseAttnVerifyGqa16Xmx4RowStage1CtrlKernel {
    static constexpr int kRowsPerWg = 4;
    static constexpr int kWg = kRowsPerWg * 2;          // 8 threads: 4 rows x 2 d_halves
    static constexpr int kD = 128;
    static constexpr int kDSlice = 64;
    static constexpr int kGTile = 8;
    static constexpr int kSplitK = kMuseAttnVerifySplitK; // 16
    static constexpr int kAccElems = kGTile * 8;        // 64 floats
    static constexpr int kAElems = kGTile * 16;         // 128 bf16
    static constexpr int kThreadFloats = 2 * kAccElems; // 128 floats
    static constexpr uint32_t kKBase = 0u;
    static constexpr uint32_t kVBase = 4096u;
    static constexpr uint32_t kSBase = 8192u;
    static constexpr uint32_t kSlmBytes = 12288u;

    const bf16* Q;
    const bf16* K;
    const bf16* V;
    float* partial_o;
    float* partial_m;
    float* partial_l;
    const aurex::GraphControl* d_ctrl;
    const MuseTreeVerifyCtrl* d_tree;
    int rows;
    int num_heads;
    int cache_rows;
    int window;
    float scale_log2e;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id()); // 0..7
        const int r_loc = tid >> 1;                                 // 0..3
        const int dh = tid & 1;                                     // 0 or 1
        const int d_base = dh * kDSlice;

        const int split = gid % kSplitK;
        const int rest = gid / kSplitK;
        const int groups_per_row = num_heads / kGTile;
        const int g_idx = rest % groups_per_row;
        const int rg = rest / groups_per_row;

        const int start_pos = d_ctrl->step;
        const int row0 = rg * kRowsPerWg;
        const int row_last = (row0 + kRowsPerWg - 1 < rows) ? (row0 + kRowsPerWg - 1) : (rows - 1);
        const int my_row = row0 + r_loc;
        const bool row_valid = (my_row < rows);
        const int h0 = g_idx * kGTile;
        const int kv_h = h0 / 16;
        const int mask = cache_rows - 1;

        const int tree_on = (d_tree != nullptr && d_tree->active != 0u) ? 1 : 0;
        const int abs_q0 = start_pos + row0;
        const int abs_ql = start_pos + row_last;
        const int win_base_q = tree_on ? start_pos : abs_q0;
        const int win_lo = (window > 0 && win_base_q - window + 1 > 0) ? (win_base_q - window + 1) : 0;
        const int win_hi = abs_ql;
        const int total_vis = win_hi - win_lo + 1;
        // Align chunk to 16 keys so all splits keep full XMX tiles where possible.
        const int raw_chunk = (total_vis + kSplitK - 1) / kSplitK;
        const int chunk = (raw_chunk + 15) & ~15;
        const int t_lo = win_lo + split * chunk;
        const int t_hi_raw = t_lo + chunk - 1;
        const int t_hi = (t_hi_raw < win_hi) ? t_hi_raw : win_hi;

        const size_t ml_stride = static_cast<size_t>(num_heads) * kSplitK;
        if (t_lo > t_hi) {
            if (row_valid && dh == 0) {
                const size_t row_ml = static_cast<size_t>(my_row) * ml_stride + static_cast<size_t>(h0) * kSplitK + split;
#pragma unroll
                for (int q = 0; q < kGTile; ++q) {
                    partial_m[row_ml + static_cast<size_t>(q) * kSplitK] = -1.0e30f;
                    partial_l[row_ml + static_cast<size_t>(q) * kSplitK] = 0.0f;
                }
            }
            return;
        }

        const int my_abs_q = row_valid ? (start_pos + my_row) : abs_q0;
        const int my_depth = (tree_on && row_valid) ? static_cast<int>(d_tree->depth[my_row]) : my_row;
        const int my_lo_raw = (window > 0 && start_pos + my_depth - window + 1 > 0)
            ? (start_pos + my_depth - window + 1) : 0;
        const int my_tile_lo = (my_lo_raw > t_lo) ? my_lo_raw : t_lo;
        const int my_tile_hi = (my_abs_q < t_hi) ? my_abs_q : t_hi;
        const uint32_t my_anc = (tree_on && row_valid) ? static_cast<uint32_t>(d_tree->anc_mask[my_row]) : 0u;

        esimd::simd<bf16, kAElems> Q_reg[4];
        if (row_valid) {
#pragma unroll
            for (int q = 0; q < kGTile; ++q) {
                const size_t q_off = (static_cast<size_t>(my_row) * static_cast<size_t>(num_heads) +
                                      static_cast<size_t>(h0 + q)) * kD + d_base;
                esimd::simd<bf16, 64> qv = esimd::block_load<bf16, 64>(Q + q_off, kA16);
                Q_reg[0].template select<16, 1>(q * 16) = qv.template select<16, 1>(0);
                Q_reg[1].template select<16, 1>(q * 16) = qv.template select<16, 1>(16);
                Q_reg[2].template select<16, 1>(q * 16) = qv.template select<16, 1>(32);
                Q_reg[3].template select<16, 1>(q * 16) = qv.template select<16, 1>(48);
            }
        }

        esimd::simd<float, kAccElems> O_acc[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = 0.0f;
        esimd::simd<float, kGTile> running_max(-1.0e30f);
        esimd::simd<float, kGTile> running_sum(0.0f);
        bool has_any_tile = false;

        const size_t kv_base = static_cast<size_t>(kv_h) * static_cast<size_t>(cache_rows) * kD;
        const bf16* k_head = K + kv_base;
        const bf16* v_head = V + kv_base;
        const esimd::simd<int, 16> iota16(0, 1);

        for (int t0 = t_lo; t0 <= t_hi; t0 += 16) {
            const int tile_valid = (t_hi + 1 - t0) < 16 ? (t_hi + 1 - t0) : 16;
            int slots[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i < tile_valid) {
                    const int abs_k = t0 + i;
                    if constexpr (IsRing) {
                        if constexpr (Pow2Ring) slots[i] = abs_k & mask;
                        else slots[i] = abs_k % cache_rows;
                    } else {
                        slots[i] = abs_k;
                    }
                } else {
                    slots[i] = 0;
                }
            }

            if (tid < 4) {
                const int kth = tid >> 1;
                const int kdh = tid & 1;
                const int kd_off = kdh * kDSlice;
                esimd::simd<uint32_t, 32> kr[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(
                        k_head + static_cast<size_t>(slots[kth * 8 + j]) * kD + kd_off);
                    kr[j] = esimd::block_load<uint32_t, 32>(kp, kA16);
                }
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int u0 = ks * 8;
                    esimd::simd<uint32_t, 64> B_u32;
                    B_u32.template select<32, 1>(0) = muse_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0).read(),
                        kr[1].template select<4, 1>(u0).read(),
                        kr[2].template select<4, 1>(u0).read(),
                        kr[3].template select<4, 1>(u0).read(),
                        kr[4].template select<4, 1>(u0).read(),
                        kr[5].template select<4, 1>(u0).read(),
                        kr[6].template select<4, 1>(u0).read(),
                        kr[7].template select<4, 1>(u0).read());
                    B_u32.template select<32, 1>(32) = muse_transpose_8x4_u32_reg(
                        kr[0].template select<4, 1>(u0 + 4).read(),
                        kr[1].template select<4, 1>(u0 + 4).read(),
                        kr[2].template select<4, 1>(u0 + 4).read(),
                        kr[3].template select<4, 1>(u0 + 4).read(),
                        kr[4].template select<4, 1>(u0 + 4).read(),
                        kr[5].template select<4, 1>(u0 + 4).read(),
                        kr[6].template select<4, 1>(u0 + 4).read(),
                        kr[7].template select<4, 1>(u0 + 4).read());
                    const uint32_t dst_off = kKBase + static_cast<uint32_t>(((kth * 2 + kdh) * 4 + ks) * 256);
                    esimd::slm_block_store<uint32_t, 64>(dst_off, B_u32);
                }
            } else {
                const int v_t = tid - 4;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ki = v_t * 4 + r;
                    const bf16* vp = v_head + static_cast<size_t>(slots[ki]) * kD;
                    esimd::simd<bf16, 64> v0 = esimd::block_load<bf16, 64>(vp, kA16);
                    esimd::simd<bf16, 64> v1 = esimd::block_load<bf16, 64>(vp + 64, kA16);
                    const uint32_t dst_off = kVBase + static_cast<uint32_t>(ki * 256);
                    esimd::slm_block_store<bf16, 64>(dst_off, v0);
                    esimd::slm_block_store<bf16, 64>(dst_off + 128u, v1);
                }
            }
            esimd::barrier();

            const bool tile_active = row_valid && (t0 + 15 >= my_tile_lo) && (t0 <= my_tile_hi);
            if (tile_active) {
#pragma unroll
                for (int th = 0; th < 2; ++th) {
                    esimd::simd<float, kAccElems> s_part(0.0f);
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const uint32_t k_off = kKBase + static_cast<uint32_t>(((th * 2 + dh) * 4 + ks) * 256);
                        esimd::simd<uint32_t, 64> B_u32 = esimd::slm_block_load<uint32_t, 64>(k_off);
                        esimd::simd<bf16, 128> B_bf = B_u32.template bit_cast_view<bf16>().read();
                        s_part = esimd::xmx::dpas<8, kGTile, float>(s_part, B_bf, Q_reg[ks]);
                    }
                    const uint32_t s_off = kSBase + static_cast<uint32_t>((tid * kThreadFloats + th * kAccElems) * 4);
                    esimd::slm_block_store<float, kAccElems>(s_off, s_part);
                }
            }
            esimd::barrier();

            if (tile_active) {
                const uint32_t row_s_base = kSBase + static_cast<uint32_t>((r_loc * 2) * kThreadFloats * 4);
                const uint32_t s_stride_bytes = static_cast<uint32_t>(kThreadFloats * 4);
                const uint32_t h1_off_bytes = static_cast<uint32_t>(kAccElems * 4);
                esimd::simd<float, kAccElems> s0 =
                    esimd::slm_block_load<float, kAccElems>(row_s_base) +
                    esimd::slm_block_load<float, kAccElems>(row_s_base + s_stride_bytes);
                esimd::simd<float, kAccElems> s1 =
                    esimd::slm_block_load<float, kAccElems>(row_s_base + h1_off_bytes) +
                    esimd::slm_block_load<float, kAccElems>(row_s_base + s_stride_bytes + h1_off_bytes);

                const esimd::simd<int, 16> abs_k_vec = iota16 + t0;
                esimd::simd_mask<16> invalid_mask = (abs_k_vec < my_tile_lo) | (abs_k_vec > my_tile_hi);
                bool full_valid = (t0 >= my_tile_lo) && (t0 + 15 <= my_tile_hi);
                if (tree_on && t0 + 15 >= start_pos) {
                    const esimd::simd_mask<16> is_draft = (abs_k_vec >= start_pos);
                    const esimd::simd<uint32_t, 16> rel = esimd::convert<uint32_t>(
                        esimd::max<int>(0, esimd::min<int>(15, abs_k_vec - start_pos)));
                    const esimd::simd_mask<16> anc_miss =
                        ((esimd::simd<uint32_t, 16>(my_anc) >> rel) & 1u) == 0u;
                    invalid_mask |= (is_draft & anc_miss);
                    full_valid = false;
                }

                esimd::simd<bf16, kAElems> P_hi;
                esimd::simd<bf16, kAElems> P_lo;
#pragma unroll
                for (int q = 0; q < kGTile; ++q) {
                    esimd::simd<float, 16> sc;
                    sc.template select<8, 1>(0) = s0.template select<8, 1>(q * 8) * scale_log2e;
                    sc.template select<8, 1>(8) = s1.template select<8, 1>(q * 8) * scale_log2e;
                    if (!full_valid) sc.merge(-1.0e30f, invalid_mask);
                    const float tile_max = esimd::hmax<float>(sc);
                    const float prev_max = float(running_max[q]);
                    const float new_max = !has_any_tile ? tile_max : ((tile_max > prev_max) ? tile_max : prev_max);
                    const float rescale = !has_any_tile ? 0.0f : esimd::exp2(prev_max - new_max);
                    esimd::simd<float, 16> diff = sc - new_max;
                    diff = esimd::max<float>(diff, -126.0f);
                    esimd::simd<float, 16> pf = esimd::exp2(diff);
                    if (!full_valid) pf.merge(0.0f, invalid_mask);
                    running_sum[q] = float(running_sum[q]) * rescale + esimd::reduce<float>(pf, std::plus<>{});
                    running_max[q] = new_max;
                    esimd::simd<bf16, 16> phi = esimd::convert<bf16>(pf);
                    esimd::simd<bf16, 16> plo = esimd::convert<bf16>(pf - esimd::convert<float>(phi));
                    P_hi.template select<16, 1>(q * 16) = phi;
                    P_lo.template select<16, 1>(q * 16) = plo;
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        O_acc[nt].template select<8, 1>(q * 8) *= rescale;
                    }
                }
                has_any_tile = true;

                esimd::simd<bf16, 128> B_v[8];
#pragma unroll
                for (int kp = 0; kp < 8; ++kp) {
                    const uint32_t ve_off = kVBase + static_cast<uint32_t>((kp * 2 + 0) * 256 + d_base * 2);
                    const uint32_t vo_off = kVBase + static_cast<uint32_t>((kp * 2 + 1) * 256 + d_base * 2);
                    esimd::simd<bf16, 64> ve = esimd::slm_block_load<bf16, 64>(ve_off);
                    esimd::simd<bf16, 64> vo = esimd::slm_block_load<bf16, 64>(vo_off);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        B_v[nt].template select<8, 2>(kp * 16 + 0) = ve.template select<8, 1>(nt * 8);
                        B_v[nt].template select<8, 2>(kp * 16 + 1) = vo.template select<8, 1>(nt * 8);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], B_v[nt], P_hi);
                    O_acc[nt] = esimd::xmx::dpas<8, kGTile, float>(O_acc[nt], B_v[nt], P_lo);
                }
            }
            esimd::barrier();
        }

        if (!row_valid) return;
        const size_t row_ml = static_cast<size_t>(my_row) * ml_stride + static_cast<size_t>(h0) * kSplitK + split;
#pragma unroll
        for (int q = 0; q < kGTile; ++q) {
            const size_t ml_idx = row_ml + static_cast<size_t>(q) * kSplitK;
            if (!has_any_tile) {
                if (dh == 0) {
                    partial_m[ml_idx] = -1.0e30f;
                    partial_l[ml_idx] = 0.0f;
                }
                continue;
            }
            if (dh == 0) {
                partial_m[ml_idx] = float(running_max[q]);
                partial_l[ml_idx] = float(running_sum[q]);
            }
            esimd::simd<float, 64> out_f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                out_f.template select<8, 1>(nt * 8) = O_acc[nt].template select<8, 1>(q * 8);
            }
            esimd::block_store<float, 64>(partial_o + ml_idx * kD + d_base, out_f, kA16);
        }
    }
};

template <bool Pow2Ring, bool IsRing>
void launch_verify_xmx_s1_l0(
    aurex::Context& actx, ze_command_list_handle_t cl, const char* name,
    const bf16* q_ptr, const bf16* k_cache, const bf16* v_cache,
    float* partial_o, float* partial_m, float* partial_l,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads, int cache_rows, int window, float scale_log2e,
    const MuseTreeVerifyCtrl* d_tree) {
    using K = MuseAttnVerifyGqa16Xmx4RowStage1CtrlKernel<Pow2Ring, IsRing>;
    if (false) {
        actx.sycl_queue().parallel_for(sycl::nd_range<1>(K::kWg, K::kWg), K{});
    }
    ze_kernel_handle_t zk = get_or_load_xmx_v_l0<K>(actx, name, 13);
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 0, sizeof(q_ptr), &q_ptr), "vx1 a0");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 1, sizeof(k_cache), &k_cache), "vx1 a1");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 2, sizeof(v_cache), &v_cache), "vx1 a2");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 3, sizeof(partial_o), &partial_o), "vx1 a3");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 4, sizeof(partial_m), &partial_m), "vx1 a4");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 5, sizeof(partial_l), &partial_l), "vx1 a5");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 6, sizeof(d_ctrl), &d_ctrl), "vx1 a6");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 7, sizeof(d_tree), &d_tree), "vx1 a7");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 8, sizeof(rows), &rows), "vx1 a8");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 9, sizeof(num_heads), &num_heads), "vx1 a9");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 10, sizeof(cache_rows), &cache_rows), "vx1 a10");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 11, sizeof(window), &window), "vx1 a11");
    xmx_v_l0_check(zeKernelSetArgumentValue(zk, 12, sizeof(scale_log2e), &scale_log2e), "vx1 a12");
    xmx_v_l0_check(zeKernelSetGroupSize(zk, K::kWg, 1, 1), "vx1 gs");
    const uint32_t row_groups = static_cast<uint32_t>((rows + K::kRowsPerWg - 1) / K::kRowsPerWg);
    const uint32_t gpr = static_cast<uint32_t>(num_heads / K::kGTile);
    ze_group_count_t g{row_groups * gpr * static_cast<uint32_t>(K::kSplitK), 1, 1};
    xmx_v_l0_check(zeCommandListAppendLaunchKernel(cl, zk, &g, nullptr, 0, nullptr), "vx1 launch");
}

} // namespace

bool append_muse_attention_verify_gqa16_xmx_stage1_ctrl_l0(
    aurex::Context& actx, ze_command_list_handle_t cl,
    const bf16* q_ptr, const bf16* k_cache, const bf16* v_cache,
    float* partial_o, float* partial_m, float* partial_l,
    const aurex::GraphControl* d_ctrl,
    int rows, int num_heads, int num_kv_heads,
    int cache_rows, int window, bool is_ring, float scale_log2e,
    const MuseTreeVerifyCtrl* d_tree) {
    if (!q_ptr || !k_cache || !v_cache || !partial_o || !partial_m || !partial_l || !d_ctrl) return false;
    if (rows < 2 || rows > 16 || num_kv_heads <= 0 || num_heads != num_kv_heads * 16 || cache_rows <= 0) return false;
    if (((reinterpret_cast<std::uintptr_t>(q_ptr) |
          reinterpret_cast<std::uintptr_t>(k_cache) |
          reinterpret_cast<std::uintptr_t>(v_cache) |
          reinterpret_cast<std::uintptr_t>(partial_o)) & 15u) != 0) {
        return false;
    }
    const bool pow2 = is_ring && ((cache_rows & (cache_rows - 1)) == 0);
    if (is_ring) {
        if (pow2) {
            launch_verify_xmx_s1_l0<true, true>(actx, cl, "muse_va1_xmx_rp", q_ptr, k_cache, v_cache,
                                                partial_o, partial_m, partial_l, d_ctrl,
                                                rows, num_heads, cache_rows, window, scale_log2e, d_tree);
        } else {
            launch_verify_xmx_s1_l0<false, true>(actx, cl, "muse_va1_xmx_rg", q_ptr, k_cache, v_cache,
                                                 partial_o, partial_m, partial_l, d_ctrl,
                                                 rows, num_heads, cache_rows, window, scale_log2e, d_tree);
        }
    } else {
        launch_verify_xmx_s1_l0<false, false>(actx, cl, "muse_va1_xmx_lin", q_ptr, k_cache, v_cache,
                                              partial_o, partial_m, partial_l, d_ctrl,
                                              rows, num_heads, cache_rows, window, scale_log2e, d_tree);
    }
    return true;
}

} // namespace ops
