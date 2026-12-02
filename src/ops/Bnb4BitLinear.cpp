#include "Bnb4BitLinear.hpp"
#include "Ops.hpp"
#include "core/AurexBridge.hpp"
#include "../utils/DeviceException.hpp"
#include "../utils/EnvUtils.hpp"
#include <sycl/ext/intel/math.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <vector>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

struct AtomicPrefillDispatchStats {
    std::atomic<uint64_t> fused_gemm{0};
    std::atomic<uint64_t> on_demand_dequant{0};
    std::atomic<uint64_t> sync_wait{0};
    std::atomic<uint64_t> direct_io{0};
};
static AtomicPrefillDispatchStats g_prefill_dispatch_stats;

int round_up_seq(int value, int granularity) {
    return ((value + granularity - 1) / granularity) * granularity;
}

// Fused split + SiLU(gate)*up for a [rows, 2*ff_dim] gate_up output.  Reads
// gate/up halves directly from the fused matmul output and writes the
// activated projection, producing exactly the same values as the two-kernel
// split + gelu path while saving one launch and two intermediate buffers.
void moe_gelu_tanh_gate_up_mul(Context& ctx, Tensor& gate_up,
                               Tensor& output, int rows, int ff_dim) {
    bf16* src_ptr = static_cast<bf16*>(gate_up.data());
    bf16* out_ptr = static_cast<bf16*>(output.data());
    constexpr float kAlpha = 0.7978845608028654f;
    ctx.queue().parallel_for(
        sycl::range<1>(static_cast<size_t>(rows) * ff_dim),
        [=](sycl::id<1> idx) {
            const int row = static_cast<int>(idx[0] / ff_dim);
            const int col = static_cast<int>(idx[0] % ff_dim);
            const float g = static_cast<float>(
                src_ptr[static_cast<size_t>(row) * 2 * ff_dim + col]);
            const float u = static_cast<float>(
                src_ptr[static_cast<size_t>(row) * 2 * ff_dim + ff_dim + col]);
            const float v = kAlpha * (g + 0.044715f * g * g * g);
            out_ptr[idx[0]] = bf16(0.5f * g * (1.0f + sycl::tanh(v)) * u);
        });
}

void moe_gather_rows_flat(Context& ctx, const bf16* input_ptr,
                          bf16* dst_ptr, const int* token_ids,
                          int total_rows, int hidden) {
    if (hidden % 8 == 0) {
        const int hidden_vec = hidden / 8;
        ctx.queue().parallel_for(
            sycl::range<1>(static_cast<size_t>(total_rows) * hidden_vec),
            [=](sycl::id<1> idx) {
                const int r = static_cast<int>(idx[0] / hidden_vec);
                const int h_vec = static_cast<int>(idx[0] % hidden_vec);
                const int t = token_ids[r];
                const size_t in_offset = static_cast<size_t>(t) * hidden + h_vec * 8;
                const size_t dst_offset = static_cast<size_t>(r) * hidden + h_vec * 8;
                *reinterpret_cast<sycl::vec<bf16, 8>*>(dst_ptr + dst_offset) =
                    *reinterpret_cast<const sycl::vec<bf16, 8>*>(input_ptr + in_offset);
            });
        return;
    }
    ctx.queue().parallel_for(
        sycl::range<1>(static_cast<size_t>(total_rows) * hidden),
        [=](sycl::id<1> idx) {
            const int r = static_cast<int>(idx[0] / hidden);
            const int h = static_cast<int>(idx[0] % hidden);
            dst_ptr[idx[0]] =
                input_ptr[static_cast<size_t>(token_ids[r]) * hidden + h];
        });
}

void packed_nf4_gemm_bf16(Context& ctx,
                          const uint8_t* packed_ptr,
                          const float* quant_map_ptr,
                          const float* absmax_ptr,
                          const bf16* input_ptr,
                          bf16* output_ptr,
                          int M, int N, int K,
                          int blocksize,
                          bool is_standard_qmap = false) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K % 2 != 0) || blocksize <= 0 || (K % blocksize != 0)) {
        throw std::invalid_argument(
            "packed_nf4_gemm_bf16: K must be positive/even and divisible by blocksize");
    }
    const auto a_view = aurex::TensorView::make_2d(
        const_cast<bf16*>(input_ptr), M, K, aurex::DType::BF16);
    const auto w_view = aurex::TensorView::make_2d(
        const_cast<uint8_t*>(packed_ptr), N, K / 2, aurex::DType::U8);
    const auto absmax_view = aurex::TensorView::make_2d(
        const_cast<float*>(absmax_ptr), N, K / blocksize, aurex::DType::F32);
    const auto c_view = aurex::TensorView::make_2d(
        output_ptr, M, N, aurex::DType::BF16);
    if (is_standard_qmap || quant_map_ptr == nullptr) {
        aurex::gemm_nf4_bf16(ctx.aurex(), a_view, w_view, absmax_view,
                             c_view, blocksize, nullptr);
    } else {
        const auto qmap_view = aurex::TensorView::make_1d(
            const_cast<float*>(quant_map_ptr), 16, aurex::DType::F32);
        aurex::gemm_nf4_bf16(ctx.aurex(), a_view, w_view, absmax_view,
                             c_view, blocksize, &qmap_view);
    }
}

void set_error(std::string* error_message, const std::string& message) {
    if (error_message) {
        *error_message = message;
    }
}

inline constexpr float kStandardNf4QuantMap[16] = {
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

bool is_standard_nf4_quant_map(const float* qmap, size_t n) {
    if (!qmap || n != 16) return false;
    for (size_t i = 0; i < 16; ++i) {
        if (std::abs(qmap[i] - kStandardNf4QuantMap[i]) > 5e-6f) {
            return false;
        }
    }
    return true;
}

bool can_use_packed_decode_fastpath(const Bnb4BitWeightRef& weight,
                                    int seq_len) {
    if (seq_len != 1) {
        return false;
    }
    if (!weight.packed_weight || !weight.packed_weight->valid()) {
        return false;
    }
    const int blocksize = weight.quant_state.blocksize;
    const int64_t in_features = weight.logical_in_features();
    return blocksize > 0 &&
           (blocksize % 2) == 0 &&
           in_features > 0 &&
           (in_features % blocksize) == 0;
}

inline int32_t dense_nf4_q8_dot_acc(int32_t packed_a, int32_t packed_b, int32_t acc) {
    // Keep the signed-byte DP4A idiom local: oneAPI dot_product.hpp supplies
    // non-inline external definitions and is also included by prototype tests.
    const int8_t* a = reinterpret_cast<const int8_t*>(&packed_a);
    const int8_t* b = reinterpret_cast<const int8_t*>(&packed_b);
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + acc;
}

template <typename QuantMap>
inline int32_t dense_nf4_q8_pack_half(uint32_t packed, int half, const QuantMap& qmap) {
    const uint32_t bytes = packed >> (half * 16);
    const uint32_t p0 = static_cast<uint32_t>(qmap[(bytes >> 4) & 15]) & 255u;
    const uint32_t p1 = static_cast<uint32_t>(qmap[bytes & 15]) & 255u;
    const uint32_t p2 = static_cast<uint32_t>(qmap[(bytes >> 12) & 15]) & 255u;
    const uint32_t p3 = static_cast<uint32_t>(qmap[(bytes >> 8) & 15]) & 255u;
    return sycl::bit_cast<int32_t>(p0 | (p1 << 8) | (p2 << 16) | (p3 << 24));
}

void packed_nf4_decode_q8_64(Context& ctx, const uint8_t* packed,
    const float* quant_map, const float* absmax, const int8_t* xq,
    const float* xs, bf16* output, int input_features, int output_features) {
    constexpr int wg = 256, sg_size = 16, rows_per_group = wg / sg_size;
    constexpr float lut_scale = 1.0f / 127.0f;
    const int bytes_per_row = input_features / 2;
    const int blocks_per_row = input_features / 64;
    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int32_t, 1> qmap(sycl::range<1>(16), cgh);
        cgh.parallel_for(sycl::nd_range<1>(size_t(output_features / rows_per_group) * wg, wg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int lid = static_cast<int>(item.get_local_id(0));
                const int lane = lid % sg_size;
                const int row = static_cast<int>(item.get_group(0)) * rows_per_group + lid / sg_size;
                if (lid < 16) {
                    const uint32_t bits = reinterpret_cast<const uint32_t*>(quant_map)[lid];
                    // Metadata guarantees an NF4 normalized codebook. Keep
                    // its Q8 conversion bounded even for malformed LUT values.
                    const float code = (bits & 0x7f800000u) == 0x7f800000u ? 0.0f : sycl::bit_cast<float>(bits);
                    qmap[lid] = static_cast<int32_t>(sycl::rint(sycl::clamp(code * 127.0f, -127.0f, 127.0f)));
                }
                item.barrier(sycl::access::fence_space::local_space);
                const auto sg = item.get_sub_group();
                const size_t byte_base = size_t(row) * bytes_per_row;
                const size_t block_base = size_t(row) * blocks_per_row;
                float acc = 0.0f;
                for (int byte_offset = lane * 4; byte_offset < bytes_per_row; byte_offset += sg_size * 4) {
                    const uint32_t weights = *reinterpret_cast<const uint32_t*>(packed + byte_base + byte_offset);
                    const int block = byte_offset / 32;
                    const float scale_leader = (lane == 0 || lane == 8) ? absmax[block_base + block] : 0.0f;
                    const float scale0 = sycl::group_broadcast(sg, scale_leader, 0);
                    const float scale8 = sycl::group_broadcast(sg, scale_leader, 8);
                    const float weight_scale = lane < 8 ? scale0 : scale8;
                    const int8_t* input = xq + byte_offset * 2;
                    const int32_t x0 = *reinterpret_cast<const int32_t*>(input);
                    const int32_t x1 = *reinterpret_cast<const int32_t*>(input + 4);
                    const int32_t dot = dense_nf4_q8_dot_acc(dense_nf4_q8_pack_half(weights, 0, qmap), x0, 0)
                        + dense_nf4_q8_dot_acc(dense_nf4_q8_pack_half(weights, 1, qmap), x1, 0);
                    acc = sycl::fma(static_cast<float>(dot), (weight_scale * lut_scale) * xs[block], acc);
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) output[row] = bf16(sum);
            });
    });
}

void packed_nf4_gemv_commit_history_bf16(Context& ctx,
                                         const Bnb4BitWeightRef& weight,
                                         Tensor& absmax_f32,
                                         Tensor& input,
                                         Tensor& output,
                                         int in_features,
                                         int out_features,
                                         const bf16* history_input,
                                         float* history,
                                         int history_channels,
                                         int history_row) {
    const uint8_t* packed_ptr = static_cast<const uint8_t*>(weight.packed_weight->data());
    const float* quant_map_ptr = static_cast<const float*>(weight.quant_map->data());
    const float* absmax_ptr = static_cast<const float*>(absmax_f32.data());
    const bf16* input_ptr = static_cast<const bf16*>(input.data());
    bf16* out_ptr = static_cast<bf16*>(output.data());

    const int blocksize = weight.quant_state.blocksize;
    const int packed_bytes_per_row = in_features / 2;
    const int packed_bytes_per_block = blocksize / 2;
    const int blocks_per_row = in_features / blocksize;

    constexpr size_t wg_size = 256;
    const size_t sub_group_size = 16;
    const size_t num_sub_groups = wg_size / sub_group_size;
    const size_t rows_per_group = num_sub_groups;
    const size_t num_groups = (static_cast<size_t>(out_features) + rows_per_group - 1) / rows_per_group;
    const size_t history_groups = (static_cast<size_t>(history_channels) + wg_size - 1) / wg_size;

    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> quant_map_cache(sycl::range<1>(16), cgh);
        cgh.parallel_for(sycl::nd_range<1>((num_groups + history_groups) * wg_size, wg_size),
                         [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int lid = static_cast<int>(item.get_local_id(0));
            // Uniform across the entire workgroup, before any barrier.
            // Projection groups preserve the original reduction order.
            if (item.get_group(0) >= num_groups) {
                const size_t channel = (item.get_group(0) - num_groups) * wg_size + lid;
                if (channel < static_cast<size_t>(history_channels))
                    history[static_cast<size_t>(history_row) * history_channels + channel] =
                        static_cast<float>(history_input[channel]);
                return;
            }
            const int sg_id = lid / sub_group_size;
            const int sg_lane = lid % sub_group_size;
            const int group_row_base = static_cast<int>(item.get_group(0)) * static_cast<int>(rows_per_group);
            const int row = group_row_base + sg_id;

            if (lid < 16) {
                quant_map_cache[lid] = quant_map_ptr[lid];
            }
            item.barrier(sycl::access::fence_space::local_space);

            float partial = 0.0f;
            if (row < out_features) {
                using vec8 = sycl::vec<bf16, 8>;
                const int row_byte_base = row * packed_bytes_per_row;
                const int row_block_base = row * blocks_per_row;
                int byte_offset = sg_lane * 4;
                const int stride = static_cast<int>(sub_group_size) * 4;
                for (; byte_offset + 3 < packed_bytes_per_row;
                     byte_offset += stride) {
                    if (byte_offset + stride + 3 < packed_bytes_per_row) {
                        sycl::ext::oneapi::experimental::prefetch(
                            packed_ptr + row_byte_base + byte_offset + stride);
                    }
                    const uint32_t p4 = *reinterpret_cast<const uint32_t*>(
                        packed_ptr + row_byte_base + byte_offset);
                    const int blk_off = (packed_bytes_per_block == 32)
                        ? (byte_offset >> 5) : (byte_offset / packed_bytes_per_block);
                    const float am = absmax_ptr[row_block_base + blk_off];
                    const int ib = byte_offset * 2;
                    const uint8_t b0 = static_cast<uint8_t>(p4);
                    const uint8_t b1 = static_cast<uint8_t>(p4 >> 8);
                    const uint8_t b2 = static_cast<uint8_t>(p4 >> 16);
                    const uint8_t b3 = static_cast<uint8_t>(p4 >> 24);
                    const vec8 in_v = *reinterpret_cast<const vec8*>(input_ptr + ib);
                    // Inline dequant into FMA: eliminates 8 float temporaries,
                    // giving the compiler freedom to schedule and reuse registers.
                    partial = sycl::fma(static_cast<float>(in_v[0]),
                        static_cast<float>(bf16(quant_map_cache[b0 >> 4] * am)), partial);
                    partial = sycl::fma(static_cast<float>(in_v[1]),
                        static_cast<float>(bf16(quant_map_cache[b0 & 0xF] * am)), partial);
                    partial = sycl::fma(static_cast<float>(in_v[2]),
                        static_cast<float>(bf16(quant_map_cache[b1 >> 4] * am)), partial);
                    partial = sycl::fma(static_cast<float>(in_v[3]),
                        static_cast<float>(bf16(quant_map_cache[b1 & 0xF] * am)), partial);
                    partial = sycl::fma(static_cast<float>(in_v[4]),
                        static_cast<float>(bf16(quant_map_cache[b2 >> 4] * am)), partial);
                    partial = sycl::fma(static_cast<float>(in_v[5]),
                        static_cast<float>(bf16(quant_map_cache[b2 & 0xF] * am)), partial);
                    partial = sycl::fma(static_cast<float>(in_v[6]),
                        static_cast<float>(bf16(quant_map_cache[b3 >> 4] * am)), partial);
                    partial = sycl::fma(static_cast<float>(in_v[7]),
                        static_cast<float>(bf16(quant_map_cache[b3 & 0xF] * am)), partial);
                }
                for (; byte_offset < packed_bytes_per_row;
                     byte_offset += static_cast<int>(sub_group_size)) {
                    const uint8_t pb = packed_ptr[row_byte_base + byte_offset];
                    const float am = absmax_ptr[row_block_base +
                        (byte_offset / packed_bytes_per_block)];
                    const int ii = byte_offset * 2;
                    partial = sycl::fma(static_cast<float>(input_ptr[ii]),
                        static_cast<float>(bf16(
                            quant_map_cache[(pb >> 4) & 0xF] * am)), partial);
                    partial = sycl::fma(static_cast<float>(input_ptr[ii + 1]),
                        static_cast<float>(bf16(
                            quant_map_cache[pb & 0xF] * am)), partial);
                }
            }

            float sum = sycl::reduce_over_group(item.get_sub_group(), partial, sycl::plus<>());
            if (sg_lane == 0 && row < out_features) {
                out_ptr[row] = bf16(sum);
            }
        });
    });
}

// Each sequence owns its own padded output-row grid. Keeping one SG16 per
// output and the original vec8/FMA reduction order makes B2..4 decode match
// B1, without dequantizing a whole weight matrix for a prefill GEMM.
//
// ReuseRows > 1 dequantizes one packed weight word once and reuses it for
// ReuseRows sequences, so a verification window pays the weight read once per
// row block instead of once per row. Every sequence still keeps its own FMA
// chain in the B1 order, so the results are bit-identical to B1.
template<int ReuseRows = 1>
void packed_nf4_decode_rows_bf16(Context& ctx,
                                const Bnb4BitWeightRef& weight,
                                Tensor& absmax_f32,
                                Tensor& input,
                                Tensor& output,
                                int in_features,
                                int out_features,
                                int rows,
                                const bf16* history_input = nullptr,
                                float* history = nullptr,
                                int history_channels = 0,
                                int history_initial_head = 0,
                                int history_input_stride = 0,
                                int history_rows = 3,
                                bf16* save_first_row_out = nullptr,
                                int save_first_row_cols = 0) {
    const uint8_t* packed_ptr = static_cast<const uint8_t*>(weight.packed_weight->data());
    const float* quant_map_ptr = static_cast<const float*>(weight.quant_map->data());
    const float* absmax_ptr = static_cast<const float*>(absmax_f32.data());
    const bf16* input_base = static_cast<const bf16*>(input.data());
    bf16* output_base = static_cast<bf16*>(output.data());

    const int blocksize = weight.quant_state.blocksize;
    const int packed_bytes_per_row = in_features / 2;
    const int packed_bytes_per_block = blocksize / 2;
    const int blocks_per_row = in_features / blocksize;
    const size_t wg_size = 256;
    const size_t sub_group_size = 16;
    const size_t rows_per_group = wg_size / sub_group_size;
    const size_t groups_per_sequence =
        (static_cast<size_t>(out_features) + rows_per_group - 1) / rows_per_group;
    // ReuseRows > 1 is only dispatched for rows == ReuseRows (or rows == 4
    // with ReuseRows == 2), so a row block spans a whole number of groups.
    const size_t num_groups = static_cast<size_t>(rows / ReuseRows) * groups_per_sequence;
    const int rows_to_copy = std::min(rows, history_rows);
    const int first_token = rows - rows_to_copy;
    const size_t total_history_elems =
        static_cast<size_t>(rows_to_copy) * static_cast<size_t>(history_channels);
    const size_t history_groups = (total_history_elems + wg_size - 1) / wg_size;
    const size_t save_elems = (save_first_row_out != nullptr && save_first_row_cols > 0)
        ? static_cast<size_t>(save_first_row_cols) : 0;
    const size_t save_groups = (save_elems + wg_size - 1) / wg_size;

    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> quant_map_cache(sycl::range<1>(16), cgh);
        cgh.parallel_for(sycl::nd_range<1>((num_groups + history_groups + save_groups) * wg_size, wg_size),
                         [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int lid = static_cast<int>(item.get_local_id(0));
            const size_t grp = item.get_group(0);
            if (grp >= num_groups) {
                if (grp < num_groups + history_groups) {
                    const uint32_t idx = static_cast<uint32_t>((grp - num_groups) * wg_size + lid);
                    if (idx < static_cast<uint32_t>(total_history_elems)) {
                        const uint32_t u_channels = static_cast<uint32_t>(history_channels);
                        const uint32_t channel = idx % u_channels;
                        const int token = first_token + static_cast<int>(idx / u_channels);
                        const int h_row = (history_initial_head + token % history_rows) % history_rows;
                        history[static_cast<size_t>(h_row) * history_channels + channel] =
                            static_cast<float>(history_input[static_cast<size_t>(token) * history_input_stride + channel]);
                    }
                } else if (save_first_row_out != nullptr) {
                    const size_t col = (grp - num_groups - history_groups) * wg_size + lid;
                    if (col < save_elems) {
                        save_first_row_out[col] = history_input[col];
                    }
                }
                return;
            }
            const int sg_id = lid / sub_group_size;
            const int sg_lane = lid % sub_group_size;
            const size_t sequence = (ReuseRows > 1 && rows == ReuseRows)
                ? 0
                : (item.get_group(0) / groups_per_sequence) * ReuseRows;
            const int group_row_base = (ReuseRows > 1 && rows == ReuseRows)
                ? static_cast<int>(item.get_group(0)) * static_cast<int>(rows_per_group)
                : static_cast<int>(item.get_group(0) % groups_per_sequence) *
                  static_cast<int>(rows_per_group);
            const int row = group_row_base + sg_id;
            const bf16* input_ptr = input_base + sequence * in_features;
            bf16* out_ptr = output_base + sequence * out_features;

            if (lid < 16) {
                quant_map_cache[lid] = quant_map_ptr[lid];
            }
            item.barrier(sycl::access::fence_space::local_space);

            float partial[ReuseRows] = {};
            if (row < out_features) {
                using vec8 = sycl::vec<bf16, 8>;
                const size_t row_byte_base = static_cast<size_t>(row) * packed_bytes_per_row;
                const size_t row_block_base = static_cast<size_t>(row) * blocks_per_row;
                const bool bs64 = (packed_bytes_per_block == 32);
                int byte_offset = sg_lane * 4;
                const int stride = static_cast<int>(sub_group_size) * 4;
                for (; byte_offset + 3 < packed_bytes_per_row;
                     byte_offset += stride) {
                    if (byte_offset + stride + 3 < packed_bytes_per_row) {
                        sycl::ext::oneapi::experimental::prefetch(
                            packed_ptr + row_byte_base + byte_offset + stride);
                    }
                    const uint32_t p4 = *reinterpret_cast<const uint32_t*>(
                        packed_ptr + row_byte_base + byte_offset);
                    const int blk_off = bs64
                        ? (byte_offset >> 5) : (byte_offset / packed_bytes_per_block);
                    const float am = absmax_ptr[row_block_base + blk_off];
                    const int ib = byte_offset * 2;
                    if constexpr (ReuseRows > 1) {
                        // Load all ReuseRows activation vec8 chunks in parallel
                        // and stream one dequantized weight at a time across all
                        // independent partial[r] chains: hides FMA latency and
                        // SLM QMAP lookup latency while keeping each sequence's
                        // exact B1 vec8 FMA order.
                        vec8 in_v[ReuseRows];
#pragma unroll
                        for (int r = 0; r < ReuseRows; ++r) {
                            in_v[r] = *reinterpret_cast<const vec8*>(
                                input_ptr + static_cast<size_t>(r) * in_features + ib);
                        }
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint8_t b = static_cast<uint8_t>(p4 >> (k * 8));
                            const float w_hi = float(bf16(quant_map_cache[b >> 4] * am));
#pragma unroll
                            for (int r = 0; r < ReuseRows; ++r) {
                                partial[r] = sycl::fma(float(in_v[r][k * 2]), w_hi, partial[r]);
                            }
                            const float w_lo = float(bf16(quant_map_cache[b & 15] * am));
#pragma unroll
                            for (int r = 0; r < ReuseRows; ++r) {
                                partial[r] = sycl::fma(float(in_v[r][k * 2 + 1]), w_lo, partial[r]);
                            }
                        }
                    } else {
                    const uint8_t b0 = static_cast<uint8_t>(p4);
                    const uint8_t b1 = static_cast<uint8_t>(p4 >> 8);
                    const uint8_t b2 = static_cast<uint8_t>(p4 >> 16);
                    const uint8_t b3 = static_cast<uint8_t>(p4 >> 24);
                    const vec8 in_v = *reinterpret_cast<const vec8*>(input_ptr + ib);
                    partial[0] = sycl::fma(static_cast<float>(in_v[0]),
                        static_cast<float>(bf16(quant_map_cache[b0 >> 4] * am)), partial[0]);
                    partial[0] = sycl::fma(static_cast<float>(in_v[1]),
                        static_cast<float>(bf16(quant_map_cache[b0 & 0xF] * am)), partial[0]);
                    partial[0] = sycl::fma(static_cast<float>(in_v[2]),
                        static_cast<float>(bf16(quant_map_cache[b1 >> 4] * am)), partial[0]);
                    partial[0] = sycl::fma(static_cast<float>(in_v[3]),
                        static_cast<float>(bf16(quant_map_cache[b1 & 0xF] * am)), partial[0]);
                    partial[0] = sycl::fma(static_cast<float>(in_v[4]),
                        static_cast<float>(bf16(quant_map_cache[b2 >> 4] * am)), partial[0]);
                    partial[0] = sycl::fma(static_cast<float>(in_v[5]),
                        static_cast<float>(bf16(quant_map_cache[b2 & 0xF] * am)), partial[0]);
                    partial[0] = sycl::fma(static_cast<float>(in_v[6]),
                        static_cast<float>(bf16(quant_map_cache[b3 >> 4] * am)), partial[0]);
                    partial[0] = sycl::fma(static_cast<float>(in_v[7]),
                        static_cast<float>(bf16(quant_map_cache[b3 & 0xF] * am)), partial[0]);
                    }
                }
                for (; byte_offset < packed_bytes_per_row;
                     byte_offset += static_cast<int>(sub_group_size)) {
                    const uint8_t pb = packed_ptr[row_byte_base + byte_offset];
                    const float am = absmax_ptr[row_block_base +
                        (byte_offset / packed_bytes_per_block)];
                    const int ii = byte_offset * 2;
                    if constexpr (ReuseRows > 1) {
                        const float w0 = float(bf16(quant_map_cache[(pb >> 4) & 0xF] * am));
                        const float w1 = float(bf16(quant_map_cache[pb & 0xF] * am));
#pragma unroll
                        for (int r = 0; r < ReuseRows; ++r) {
                            const bf16* row_input =
                                input_ptr + static_cast<size_t>(r) * in_features;
                            partial[r] = sycl::fma(float(row_input[ii]), w0, partial[r]);
                            partial[r] = sycl::fma(float(row_input[ii + 1]), w1, partial[r]);
                        }
                    } else {
                    partial[0] = sycl::fma(static_cast<float>(input_ptr[ii]),
                        static_cast<float>(bf16(
                            quant_map_cache[(pb >> 4) & 0xF] * am)), partial[0]);
                    partial[0] = sycl::fma(static_cast<float>(input_ptr[ii + 1]),
                        static_cast<float>(bf16(
                            quant_map_cache[pb & 0xF] * am)), partial[0]);
                    }
                }
            }

            float sums[ReuseRows];
#pragma unroll
            for (int r = 0; r < ReuseRows; ++r) {
                sums[r] = sycl::reduce_over_group(item.get_sub_group(), partial[r], sycl::plus<>());
            }
            if (sg_lane == 0 && row < out_features) {
#pragma unroll
                for (int r = 0; r < ReuseRows; ++r) {
                    out_ptr[static_cast<size_t>(r) * out_features + row] = bf16(sums[r]);
                }
            }
        });
    });
}

} // namespace

void Bnb4BitLinearScratch::ensure(Context& ctx, int seq_len, int in_features,
                                  int out_features, bool need_weight, bool need_input) {
    const bool need_io = seq_len > 0;
    const bool grow_input_seq = need_io && need_input && (!input_bf16.valid() || seq_len > input_seq_capacity);
    const bool grow_input_dim = need_io && need_input && (in_features > input_dim_capacity);
    const bool grow_output_seq = need_io && (!output_bf16.valid() || seq_len > output_seq_capacity);
    const bool grow_output_dim = need_io && (out_features > output_dim_capacity);
    const int64_t needed_weight_elems = static_cast<int64_t>(in_features) * static_cast<int64_t>(out_features);
    const int64_t curr_weight_elems = weight_bf16.valid() ? weight_bf16.numel() : 0;
    const bool grow_weight = need_weight && (needed_weight_elems > curr_weight_elems);

    const int new_input_seq_cap = (need_io && need_input)
        ? (grow_input_seq ? round_up_seq(seq_len, 64) : input_seq_capacity)
        : input_seq_capacity;
    const int new_output_seq_cap = need_io
        ? (grow_output_seq ? round_up_seq(seq_len, 64) : output_seq_capacity)
        : output_seq_capacity;
    const int new_input_dim_cap = (need_io && need_input)
        ? std::max(input_dim_capacity, in_features) : input_dim_capacity;
    const int new_output_dim_cap = need_io ? std::max(output_dim_capacity, out_features) : output_dim_capacity;

    // Tensor move-assignment frees the old USM allocation immediately.  Make
    // sure an earlier in-order kernel is no longer using a buffer before a
    // growth operation replaces it.
    const bool realloc_input = need_io && need_input && (grow_input_seq || grow_input_dim) &&
                               new_input_seq_cap > 0 && new_input_dim_cap > 0;
    const bool realloc_output = need_io && (grow_output_seq || grow_output_dim) &&
                                new_output_seq_cap > 0 && new_output_dim_cap > 0;
    if ((realloc_input && input_bf16.valid()) ||
        (realloc_output && output_bf16.valid()) ||
        (grow_weight && weight_bf16.valid())) {
        ctx.synchronize();
    }

    if (realloc_input) {
        input_bf16 = Tensor::allocate(ctx,
                                     {(int64_t)new_input_seq_cap, (int64_t)new_input_dim_cap},
                                     aila::DType::bf16);
    }

    if (realloc_output) {
        output_bf16 = Tensor::allocate(ctx,
                                      {(int64_t)new_output_seq_cap, (int64_t)new_output_dim_cap},
                                      aila::DType::bf16);
    }

    if (grow_weight) {
        weight_bf16 = Tensor::allocate(ctx,
                                      {(int64_t)in_features, (int64_t)out_features},
                                      aila::DType::bf16);
        weight_in_capacity = in_features;
        weight_out_capacity = out_features;
    }

    input_seq_capacity = new_input_seq_cap;
    output_seq_capacity = new_output_seq_cap;
    seq_capacity = std::max(input_seq_capacity, output_seq_capacity);
    input_dim_capacity = new_input_dim_cap;
    output_dim_capacity = new_output_dim_cap;
}

bool Bnb4BitLinear::init(Context& ctx, const Bnb4BitWeightRef& weight, std::string* error_message) {
    if (!weight.valid()) {
        set_error(error_message, "Invalid bitsandbytes 4-bit weight reference");
        return false;
    }

    owned_packed_weight_ = Tensor();
    absmax_bf16_ = Tensor();
    weight_ = weight;
    apply_policy(aila::ExecutionPolicy::Resolve());
    in_features_ = static_cast<int>(weight.logical_in_features());
    out_features_ = static_cast<int>(weight.logical_out_features());
    if (in_features_ <= 0 || out_features_ <= 0) {
        set_error(error_message, "bitsandbytes weight has invalid logical shape: " + weight.name);
        return false;
    }

    const int64_t block_count = weight.absmax->numel();
    std::vector<float> host_absmax(static_cast<size_t>(block_count), 0.0f);
    if (weight.quant_state.nested) {
        std::vector<uint8_t> qabsmax(static_cast<size_t>(block_count), 0);
        std::vector<float> nested_absmax(static_cast<size_t>(weight.nested_absmax->numel()), 0.0f);
        std::vector<float> nested_quant_map(static_cast<size_t>(weight.nested_quant_map->numel()), 0.0f);

        ctx.memcpy_d2h(qabsmax.data(), weight.absmax->data(), qabsmax.size() * sizeof(uint8_t));
        ctx.memcpy_d2h(nested_absmax.data(), weight.nested_absmax->data(), nested_absmax.size() * sizeof(float));
        ctx.memcpy_d2h(nested_quant_map.data(), weight.nested_quant_map->data(), nested_quant_map.size() * sizeof(float));

        const int nested_blocksize = weight.quant_state.nested_blocksize;
        for (int64_t i = 0; i < block_count; ++i) {
            const int64_t nested_block = i / nested_blocksize;
            const uint8_t qv = qabsmax[static_cast<size_t>(i)];
            host_absmax[static_cast<size_t>(i)] =
                nested_quant_map[static_cast<size_t>(qv)] * nested_absmax[static_cast<size_t>(nested_block)] +
                weight.quant_state.nested_offset;
        }
    } else {
        ctx.memcpy_d2h(host_absmax.data(), weight.absmax->data(), host_absmax.size() * sizeof(float));
    }
    absmax_f32_ = Tensor::allocate(ctx, {(int64_t)block_count}, aila::DType::f32);
    ctx.memcpy_h2d(absmax_f32_.data(), host_absmax.data(), host_absmax.size() * sizeof(float));
    is_standard_nf4_qmap_ = false;
    if (weight.quant_map && weight.quant_map->valid() &&
        weight.quant_map->dtype() == aila::DType::f32 &&
        weight.quant_map->numel() == 16) {
        float host_qmap[16] = {};
        ctx.memcpy_d2h(host_qmap, weight.quant_map->data(), sizeof(host_qmap));
        is_standard_nf4_qmap_ = is_standard_nf4_quant_map(host_qmap, 16);
    }
    return true;
}

bool Bnb4BitLinear::init_fused_rows(Context& ctx,
                                    const Bnb4BitLinear& first,
                                    const Bnb4BitLinear& second,
                                    std::string* error_message) {
    return init_fused_rows_impl(ctx, {&first, &second}, error_message);
}

bool Bnb4BitLinear::init_fused_rows(Context& ctx,
                                    const Bnb4BitLinear& first,
                                    const Bnb4BitLinear& second,
                                    const Bnb4BitLinear& third,
                                    std::string* error_message) {
    return init_fused_rows_impl(ctx, {&first, &second, &third}, error_message);
}

bool Bnb4BitLinear::init_fused_rows(Context& ctx,
                                    const Bnb4BitLinear& first,
                                    const Bnb4BitLinear& second,
                                    const Bnb4BitLinear& third,
                                    const Bnb4BitLinear& fourth,
                                    std::string* error_message) {
    return init_fused_rows_impl(ctx, {&first, &second, &third, &fourth}, error_message);
}

bool Bnb4BitLinear::init_fused_rows_impl(Context& ctx,
                                         const std::vector<const Bnb4BitLinear*>& sources,
                                         std::string* error_message) {
    if (sources.size() < 2 || sources.size() > 4) {
        set_error(error_message, "Bnb4BitLinear::init_fused_rows requires 2 to 4 source linears");
        return false;
    }

    const Bnb4BitLinear* first = sources.front();
    if (first == nullptr ||
        !first->weight_.packed_weight ||
        !first->weight_.quant_map ||
        !first->absmax_f32_.valid()) {
        set_error(error_message, "Bnb4BitLinear::init_fused_rows: source linear is not initialized");
        return false;
    }

    const int in_features = first->in_features_;
    const auto& ref_quant_state = first->weight_.quant_state;
    const int blocksize = ref_quant_state.blocksize;
    if (in_features <= 0 || blocksize <= 0 || (blocksize % 2) != 0 || (in_features % blocksize) != 0) {
        set_error(error_message, "Bnb4BitLinear::init_fused_rows: incompatible source weight geometry");
        return false;
    }

    std::vector<float> ref_quant_map(static_cast<size_t>(first->weight_.quant_map->numel()), 0.0f);
    ctx.memcpy_d2h(ref_quant_map.data(),
                   first->weight_.quant_map->data(),
                   ref_quant_map.size() * sizeof(float));

    int64_t total_out_features = 0;
    int64_t total_packed_bytes = 0;
    int64_t total_absmax_values = 0;
    std::string fused_name = "fused(";
    for (size_t source_index = 0; source_index < sources.size(); ++source_index) {
        const Bnb4BitLinear* src = sources[source_index];
        if (src == nullptr ||
            !src->weight_.packed_weight ||
            !src->weight_.quant_map ||
            !src->absmax_f32_.valid()) {
            set_error(error_message, "Bnb4BitLinear::init_fused_rows: source linear is not initialized");
            return false;
        }
        if (src->in_features_ != in_features ||
            src->weight_.quant_state.blocksize != blocksize ||
            src->weight_.quant_state.quant_type != ref_quant_state.quant_type ||
            src->weight_.quant_map->numel() != first->weight_.quant_map->numel()) {
            set_error(error_message, "Bnb4BitLinear::init_fused_rows: incompatible quantized linears");
            return false;
        }

        std::vector<float> src_quant_map(static_cast<size_t>(src->weight_.quant_map->numel()), 0.0f);
        ctx.memcpy_d2h(src_quant_map.data(),
                       src->weight_.quant_map->data(),
                       src_quant_map.size() * sizeof(float));
        for (size_t i = 0; i < ref_quant_map.size(); ++i) {
            if (std::abs(ref_quant_map[i] - src_quant_map[i]) > 1e-6f) {
                set_error(error_message, "Bnb4BitLinear::init_fused_rows: quant maps do not match");
                return false;
            }
        }

        total_out_features += src->out_features_;
        total_packed_bytes += src->weight_.packed_weight->size_bytes();
        total_absmax_values += src->absmax_f32_.numel();
        if (source_index > 0) {
            fused_name += ",";
        }
        fused_name += src->weight_.name;
    }
    fused_name += ")";

    owned_packed_weight_ = Tensor::allocate(ctx, {total_packed_bytes}, aila::DType::u8);
    absmax_f32_ = Tensor::allocate(ctx, {total_absmax_values}, aila::DType::f32);
    absmax_bf16_ = Tensor();

    size_t packed_offset = 0;
    size_t absmax_offset = 0;
    auto* fused_packed_ptr = static_cast<uint8_t*>(owned_packed_weight_.data());
    auto* fused_absmax_ptr = static_cast<float*>(absmax_f32_.data());
    try {
        for (const Bnb4BitLinear* src : sources) {
            const size_t packed_bytes = src->weight_.packed_weight->size_bytes();
            const size_t absmax_values = static_cast<size_t>(src->absmax_f32_.numel());
            ctx.queue().memcpy(fused_packed_ptr + packed_offset,
                               src->weight_.packed_weight->data(),
                               packed_bytes);
            ctx.queue().memcpy(fused_absmax_ptr + absmax_offset,
                               src->absmax_f32_.data(),
                               absmax_values * sizeof(float));
            packed_offset += packed_bytes;
            absmax_offset += absmax_values;
        }

        weight_ = {};
        weight_.name = fused_name;
        weight_.packed_weight = &owned_packed_weight_;
        weight_.quant_map = first->weight_.quant_map;
        weight_.quant_state = ref_quant_state;
        weight_.quant_state.shape = {total_out_features, (int64_t)in_features};
        in_features_ = in_features;
        out_features_ = static_cast<int>(total_out_features);
        allow_dense_xmx_ = first->allow_dense_xmx_;
        force_dense_xmx_ = first->force_dense_xmx_;
        allow_async_dequant_ = first->allow_async_dequant_;
        direct_prefill_io_ = first->direct_prefill_io_;
        fused_prefill_mode_ = first->fused_prefill_mode_;
        gemm_xmx_override_ = first->gemm_xmx_override_;
        onednn_min_m_ = first->onednn_min_m_;
        is_standard_nf4_qmap_ = is_standard_nf4_quant_map(ref_quant_map.data(), ref_quant_map.size());

        ctx.synchronize();
    } catch (...) {
        // The caller may own source linears on its stack. Drain before those
        // sources or this object's fused buffers can be destroyed by unwinding.
        const auto failure = std::current_exception();
        try {
            ctx.synchronize();
        } catch (...) {
            const auto drain_failure = std::current_exception();
            // Keep an original device failure; otherwise a failed drain must
            // escape as a device error, not a recoverable host/quota rejection.
            aila::device_failure::RecoverNonDeviceExceptions<sycl::exception, aurex::AurexException>(
                [&] { std::rethrow_exception(failure); },
                [&](const std::exception&) { std::rethrow_exception(drain_failure); });
        }
        std::rethrow_exception(failure);
    }
    return true;
}

bool Bnb4BitLinear::compact_absmax_to_bf16(Context& ctx) {
    if (absmax_bf16_.valid()) return true;
    if (!absmax_f32_.valid() || in_features_ <= 0 || out_features_ <= 0 ||
        (in_features_ & 255) != 0 || weight_.quant_state.blocksize != 64) {
        return false;
    }
    const int64_t n = absmax_f32_.numel();
    if (n <= 0) return false;
    Tensor compact = Tensor::allocate(ctx, {n}, aila::DType::bf16);
    const float* src = absmax_f32_.data_as<float>();
    bf16* dst = compact.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> idx) {
        dst[idx[0]] = bf16(src[idx[0]]);
    });
    ctx.synchronize();
    absmax_bf16_ = std::move(compact);
    absmax_f32_ = Tensor();
    return true;
}

void Bnb4BitLinear::dequantize_weight(Context& ctx, Tensor& weight_bf16_view) {
    dequantize_weight_rows(ctx, weight_bf16_view, 0, out_features_);
}

namespace {

template <typename ScaleT>
void dequantize_weight_rows_typed(Context& ctx,
                                  const uint8_t* packed_ptr,
                                  const float* quant_map_ptr,
                                  const ScaleT* absmax_ptr,
                                  bf16* out_ptr,
                                  int64_t total_values,
                                  int64_t in_features,
                                  int blocksize,
                                  int row_offset,
                                  int row_count) {
    const int64_t row_bytes = in_features / 2;
    const int64_t start_byte = static_cast<int64_t>(row_offset) * row_bytes;
    const int64_t tile_bytes = static_cast<int64_t>(row_count) * row_bytes;
    const int64_t base_flat = static_cast<int64_t>(row_offset) * in_features;
    const int64_t out_stride = static_cast<int64_t>(row_count);

    // Coalesced 16(N) x 32(K) SLM-transpose NF4 dequantization:
    //   - Phase 1: 16 lanes read 16 contiguous packed bytes (32 K elems) per row (100% coalesced load)
    //   - Phase 2: 16 lanes write 16 contiguous BF16 outputs along N per K row (100% coalesced store)
    if ((row_count % 16 == 0) && (in_features % 32 == 0) &&
        (blocksize >= 32) && (blocksize % 32 == 0)) {
        const size_t tiles_n = static_cast<size_t>(row_count / 16);
        const size_t tiles_k = static_cast<size_t>(in_features / 32);
        const size_t total_tiles = tiles_n * tiles_k;
        const size_t wg = 256;
        const size_t global = total_tiles * wg;
        const uint8_t* tile_packed_base = packed_ptr + start_byte;
        const int64_t blocks_per_row = in_features / blocksize;
        const ScaleT* tile_absmax_base = absmax_ptr + static_cast<int64_t>(row_offset) * blocks_per_row;
        ctx.queue().submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> qmap_slm(sycl::range<1>(16), cgh);
            // [32][17] padded transpose buffer avoids 16-way SLM bank conflicts.
            sycl::local_accessor<bf16, 1> tile_slm(sycl::range<1>(32 * 17), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(global, wg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t lid = item.get_local_id(0);
                    if (lid < 16) qmap_slm[lid] = quant_map_ptr[lid];
                    sycl::group_barrier(item.get_group());

                    const size_t tile_id = item.get_group(0);
                    const size_t tn_idx = tile_id / tiles_k;
                    const size_t tk_idx = tile_id % tiles_k;
                    const int64_t n_base = static_cast<int64_t>(tn_idx) * 16;
                    const int64_t k_base = static_cast<int64_t>(tk_idx) * 32;

                    const int64_t ty = static_cast<int64_t>(lid >> 4); // 0..15
                    const int64_t tx = static_cast<int64_t>(lid & 15); // 0..15

                    const uint8_t packed =
                        tile_packed_base[(n_base + ty) * row_bytes + (k_base >> 1) + tx];
                    const float am = static_cast<float>(
                        tile_absmax_base[(n_base + ty) * blocks_per_row + (k_base / blocksize)]);
                    tile_slm[(2 * tx) * 17 + ty] = bf16(qmap_slm[(packed >> 4) & 0x0Fu] * am);
                    tile_slm[(2 * tx + 1) * 17 + ty] = bf16(qmap_slm[packed & 0x0Fu] * am);

                    sycl::group_barrier(item.get_group());

                    out_ptr[(k_base + ty) * out_stride + (n_base + tx)] =
                        tile_slm[ty * 17 + tx];
                    out_ptr[(k_base + 16 + ty) * out_stride + (n_base + tx)] =
                        tile_slm[(16 + ty) * 17 + tx];
                });
        });
        return;
    }

    if ((in_features % 8 == 0) && (tile_bytes % 4 == 0) &&
        (blocksize >= 8) && (blocksize % 8 == 0)) {
        const size_t words = static_cast<size_t>(tile_bytes / 4);
        const uint32_t* tile_packed_u32 = reinterpret_cast<const uint32_t*>(packed_ptr + start_byte);
        const size_t wg = 256;
        const size_t global = ((words + wg - 1) / wg) * wg;
        ctx.queue().submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> qmap_slm(sycl::range<1>(16), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(global, wg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t lid = item.get_local_id(0);
                    if (lid < 16) qmap_slm[lid] = quant_map_ptr[lid];
                    sycl::group_barrier(item.get_group());
                    const size_t w = item.get_global_id(0);
                    if (w >= words) return;
                    const uint32_t u = tile_packed_u32[w];
                    const int64_t local_flat0 = static_cast<int64_t>(w) * 8;
                    const int64_t local_row = local_flat0 / in_features;
                    const int64_t col0 = local_flat0 % in_features;
                    const float am = static_cast<float>(absmax_ptr[(base_flat + local_flat0) / blocksize]);
                    int64_t out_idx = col0 * out_stride + local_row;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t byte = static_cast<uint8_t>((u >> (b * 8)) & 0xFFu);
                        out_ptr[out_idx] = bf16(qmap_slm[(byte >> 4) & 0x0Fu] * am);
                        out_idx += out_stride;
                        out_ptr[out_idx] = bf16(qmap_slm[byte & 0x0Fu] * am);
                        out_idx += out_stride;
                    }
                });
        });
        return;
    }

    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(tile_bytes)), [=](sycl::id<1> idx) {
        const int64_t byte_index = start_byte + static_cast<int64_t>(idx[0]);
        const uint8_t packed = packed_ptr[byte_index];
        const uint8_t hi = static_cast<uint8_t>((packed >> 4) & 0x0F);
        const uint8_t lo = static_cast<uint8_t>(packed & 0x0F);

        const int64_t flat0 = byte_index * 2;
        if (flat0 < total_values) {
            const int64_t row = flat0 / in_features - row_offset;
            const int64_t col = flat0 % in_features;
            const int64_t out_index = col * out_stride + row;
            out_ptr[out_index] = bf16(quant_map_ptr[hi] * static_cast<float>(absmax_ptr[flat0 / blocksize]));
        }

        const int64_t flat1 = flat0 + 1;
        if (flat1 < total_values) {
            const int64_t row = flat1 / in_features - row_offset;
            const int64_t col = flat1 % in_features;
            const int64_t out_index = col * out_stride + row;
            out_ptr[out_index] = bf16(quant_map_ptr[lo] * static_cast<float>(absmax_ptr[flat1 / blocksize]));
        }
    });
}

} // namespace

void Bnb4BitLinear::dequantize_weight_rows(Context& ctx, Tensor& weight_bf16_view,
                                           int row_offset, int row_count) {
    if (row_count <= 0) return;
    const uint8_t* packed_ptr = static_cast<const uint8_t*>(weight_.packed_weight->data());
    const float* quant_map_ptr = static_cast<const float*>(weight_.quant_map->data());
    bf16* out_ptr = static_cast<bf16*>(weight_bf16_view.data());
    const int64_t total_values = weight_.logical_numel();
    const int64_t in_features = weight_.logical_in_features();
    const int blocksize = weight_.quant_state.blocksize;
    if (absmax_bf16_.valid()) {
        dequantize_weight_rows_typed<bf16>(
            ctx, packed_ptr, quant_map_ptr, absmax_bf16_.data_as<bf16>(), out_ptr,
            total_values, in_features, blocksize, row_offset, row_count);
    } else {
        dequantize_weight_rows_typed<float>(
            ctx, packed_ptr, quant_map_ptr, absmax_f32_.data_as<float>(), out_ptr,
            total_values, in_features, blocksize, row_offset, row_count);
    }
}

bool Bnb4BitLinear::SupportsDecodeQ8() const {
    if (in_features_ <= 0 || in_features_ % 64 || out_features_ <= 0 || out_features_ % 16 ||
        weight_.quant_state.blocksize != 64 || weight_.quant_state.quant_type != "nf4" ||
        !lora_attachments_.empty() || !weight_.packed_weight || !weight_.packed_weight->valid() ||
        !weight_.quant_map || !weight_.quant_map->valid() || !absmax_f32_.valid()) return false;
    if (weight_.packed_weight->dtype() != aila::DType::u8 ||
        weight_.quant_map->dtype() != aila::DType::f32 ||
        absmax_f32_.dtype() != aila::DType::f32 || weight_.quant_map->numel() < 16) return false;
    const int64_t elements = int64_t(in_features_) * out_features_;
    return weight_.packed_weight->numel() >= elements / 2 && absmax_f32_.numel() >= elements / 64;
}

bool Bnb4BitLinear::TryForwardDecodeQ8(Context& ctx, const int8_t* xq,
    const float* xs, bf16* output) {
    if (!SupportsDecodeQ8() || !xq || !xs || !output ||
        weight_.packed_weight->context() != &ctx || weight_.quant_map->context() != &ctx ||
        absmax_f32_.context() != &ctx) return false;
    packed_nf4_decode_q8_64(ctx, weight_.packed_weight->data_as<uint8_t>(),
        weight_.quant_map->data_as<float>(), absmax_f32_.data_as<float>(),
        xq, xs, output, in_features_, out_features_);
    return true;
}

bool Bnb4BitLinear::try_forward_decode_gate_up_swiglu(Context& ctx,
                                                      Bnb4BitLinear& fused_gate_up,
                                                      Tensor& input,
                                                      Tensor& output,
                                                      int ff_dim,
                                                      int rows) {
    // Both gate and up adapters live on this fused projection. The fused
    // kernel only reads the base weights; let the ordinary projection apply
    // every adapter before the existing SwiGLU fallback instead.
    if (rows < 1 || rows > 4) return false;
    if (fused_gate_up.has_lora()) return false;
    if (input.dtype() != aila::DType::bf16 ||
        output.dtype() != aila::DType::bf16) return false;
    if (input.ndim() != 2) return false;

    const auto& w = fused_gate_up.weight_;
    if (!w.packed_weight || !w.packed_weight->valid()) return false;
    if (!w.quant_map || !w.quant_map->valid()) return false;
    if (!fused_gate_up.has_valid_absmax()) return false;
    if (fused_gate_up.out_features_ != 2 * ff_dim) return false;

    const int in_features = fused_gate_up.in_features_;
    const int blocksize = w.quant_state.blocksize;
    if (blocksize <= 0 || (blocksize % 2) != 0 || (in_features % blocksize) != 0) return false;
    if (input.numel() < static_cast<int64_t>(rows) * in_features ||
        output.numel() < static_cast<int64_t>(rows) * ff_dim) return false;

    const bool has_bf16_scales = fused_gate_up.has_bf16_absmax();
    if (has_bf16_scales) {
        const bool esimd_ready =
            (blocksize == 64) && ((in_features & 255) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(w.packed_weight->data()) & 63u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(input.data()) & 63u) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(fused_gate_up.active_absmax_data()) & 7u) == 0);
        if (!esimd_ready) return false;
    } else if (!fused_gate_up.absmax_f32_.valid()) {
        return false;
    }
    const auto w_view = aurex::TensorView::make_2d(
        w.packed_weight->data(), 2 * ff_dim, in_features / 2, aurex::DType::U8);
    const auto s_view = aurex::TensorView::make_2d(
        const_cast<void*>(fused_gate_up.active_absmax_data()),
        2 * ff_dim, in_features / blocksize,
        has_bf16_scales ? aurex::DType::BF16 : aurex::DType::F32);
    const auto qmap_view = aurex::TensorView::make_1d(
        w.quant_map->data(), 16, aurex::DType::F32);
    const auto x_view = aurex::TensorView::make_2d(
        input.data(), rows, in_features, aurex::DType::BF16);
    const auto y_view = aurex::TensorView::make_2d(
        output.data(), rows, ff_dim, aurex::DType::BF16);
    aurex::gemv_nf4_gate_up_swiglu_bf16(
        ctx.aurex(), w_view, s_view, x_view, y_view, blocksize,
        fused_gate_up.is_standard_nf4_qmap_ ? nullptr : &qmap_view);
    return true;
}

bool Bnb4BitLinear::try_forward_prefill_gate_up_swiglu(Context& ctx,
                                                       Bnb4BitLinear& fused_gate_up,
                                                       Tensor& input,
                                                       Tensor& output,
                                                       int ff_dim,
                                                       int rows) {
    if (rows < 65 && !(rows >= 32 && ff_dim >= 4096)) return false;
    if (ff_dim <= 0 || (ff_dim & 127) != 0) return false;
    if (fused_gate_up.fused_prefill_mode_ == 0) return false;
    if (!fused_gate_up.lora_attachments_.empty()) return false;
    if (!fused_gate_up.is_standard_nf4_qmap_) return false;
    if (input.dtype() != aila::DType::bf16 || output.dtype() != aila::DType::bf16) return false;

    const auto& w = fused_gate_up.weight_;
    if (!w.packed_weight || !w.packed_weight->valid()) return false;
    if (!fused_gate_up.has_valid_absmax()) return false;
    if (fused_gate_up.out_features_ != 2 * ff_dim) return false;

    const int in_features = fused_gate_up.in_features_;
    const int blocksize = w.quant_state.blocksize;
    if (blocksize != 64 || in_features <= 0 || (in_features & 63) != 0) return false;
    if (input.numel() < static_cast<int64_t>(rows) * in_features ||
        output.numel() < static_cast<int64_t>(rows) * ff_dim) {
        return false;
    }

    const size_t input_bytes = static_cast<size_t>(rows) * static_cast<size_t>(in_features) * sizeof(bf16);
    const size_t output_bytes = static_cast<size_t>(rows) * static_cast<size_t>(ff_dim) * sizeof(bf16);
    const auto in_addr = reinterpret_cast<std::uintptr_t>(input.data());
    const auto out_addr = reinterpret_cast<std::uintptr_t>(output.data());
    const bool disjoint = in_addr <= out_addr
        ? input_bytes <= out_addr - in_addr
        : output_bytes <= in_addr - out_addr;
    if (!disjoint) return false;

    if (((in_addr & 63u) != 0) ||
        ((reinterpret_cast<std::uintptr_t>(w.packed_weight->data()) & 31u) != 0) ||
        ((out_addr & 31u) != 0)) {
        return false;
    }
    const auto a_view = aurex::TensorView::make_2d(
        input.data(), rows, in_features, aurex::DType::BF16);
    const auto w_view = aurex::TensorView::make_2d(
        w.packed_weight->data(), 2 * ff_dim, in_features / 2, aurex::DType::U8);
    const auto s_view = aurex::TensorView::make_2d(
        const_cast<void*>(fused_gate_up.active_absmax_data()),
        2 * ff_dim, in_features / blocksize,
        fused_gate_up.has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
    const auto out_view = aurex::TensorView::make_2d(
        output.data(), rows, ff_dim, aurex::DType::BF16);
    aurex::gemm_nf4_gate_up_swiglu_bf16(ctx.aurex(), a_view, w_view, s_view, out_view, blocksize);
    g_prefill_dispatch_stats.fused_gemm.fetch_add(1, std::memory_order_relaxed);
    g_prefill_dispatch_stats.direct_io.fetch_add(1, std::memory_order_relaxed);
    return true;
}

float* Bnb4BitLinear::ensure_lora_scratch(Context& ctx, size_t count) {
    if (!lora_scratch_.valid() || static_cast<size_t>(lora_scratch_.numel()) < count) {
        ctx.synchronize();
        lora_scratch_ = Tensor::allocate(ctx, {static_cast<int64_t>(count)}, aila::DType::f32);
    }
    return lora_scratch_.data_as<float>();
}

void Bnb4BitLinear::apply_lora_decode(Context& ctx, Tensor& input, Tensor& output) {
    const bf16* in_ptr = static_cast<const bf16*>(input.data());
    bf16* out_ptr = static_cast<bf16*>(output.data());
    int in_f = in_features_;

    for (const auto& att : lora_attachments_) {
        const bf16* a_ptr = static_cast<const bf16*>(att.lora_a.data());
        const bf16* b_ptr = static_cast<const bf16*>(att.lora_b.data());
        int r = static_cast<int>(att.lora_a.shape(0));
        int rows = att.output_rows;
        int offset = att.output_offset;
        float scale = att.scaling;

        // Retain the intermediate until the execution slot is drained. SYCL
        // free and a local Tensor destructor do not wait for submitted kernels.
        float* inter_f32 = ensure_lora_scratch(ctx, static_cast<size_t>(r));

        // Step 1: intermediate[k] = sum_j A[k,j] * x[j]
        ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(r)),
            [=](sycl::id<1> idx) {
                int k = idx[0];
                float sum = 0.0f;
                for (int j = 0; j < in_f; ++j) {
                    sum += static_cast<float>(a_ptr[static_cast<size_t>(k) * in_f + j]) *
                           static_cast<float>(in_ptr[j]);
                }
                inter_f32[k] = sum;
            });

        // Step 2: output[offset + i] += sum_k B[i,k] * intermediate[k] * scale
        ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(rows)),
            [=](sycl::id<1> idx) {
                int i = idx[0];
                float acc = 0.0f;
                for (int k = 0; k < r; ++k) {
                    acc += static_cast<float>(b_ptr[static_cast<size_t>(i) * r + k]) * inter_f32[k];
                }
                int out_idx = offset + i;
                out_ptr[out_idx] = bf16(static_cast<float>(out_ptr[out_idx]) + acc * scale);
            });

    }
}

void Bnb4BitLinear::apply_lora_prefill(Context& ctx, Tensor& input, Tensor& output, int seq_len) {
    const bf16* in_ptr = static_cast<const bf16*>(input.data());
    bf16* out_ptr = static_cast<bf16*>(output.data());
    int in_f = in_features_;

    for (const auto& att : lora_attachments_) {
        const bf16* a_ptr = static_cast<const bf16*>(att.lora_a.data());
        const bf16* b_ptr = static_cast<const bf16*>(att.lora_b.data());
        int r = static_cast<int>(att.lora_a.shape(0));
        int rows = att.output_rows;
        int offset = att.output_offset;
        float scale = att.scaling;

        float* inter_ptr = ensure_lora_scratch(ctx, static_cast<size_t>(seq_len) * r);

        // Step 1: intermediate[b,k] = sum_j A[k,j] * input[b,j]
        ctx.queue().parallel_for(sycl::range<2>(static_cast<size_t>(seq_len), static_cast<size_t>(r)),
            [=](sycl::id<2> idx) {
                int b = idx[0];
                int k = idx[1];
                float sum = 0.0f;
                for (int j = 0; j < in_f; ++j) {
                    sum += static_cast<float>(a_ptr[static_cast<size_t>(k) * in_f + j]) *
                           static_cast<float>(in_ptr[static_cast<size_t>(b) * in_f + j]);
                }
                inter_ptr[static_cast<size_t>(b) * r + k] = sum;
            });

        // Step 2: output[b, offset+i] += sum_k B[i,k] * intermediate[b,k] * scale
        int out_f = static_cast<int>(output.shape(1));
        ctx.queue().parallel_for(sycl::range<2>(static_cast<size_t>(seq_len), static_cast<size_t>(rows)),
            [=](sycl::id<2> idx) {
                int b = idx[0];
                int i = idx[1];
                float acc = 0.0f;
                for (int k = 0; k < r; ++k) {
                    acc += static_cast<float>(b_ptr[static_cast<size_t>(i) * r + k]) *
                           inter_ptr[static_cast<size_t>(b) * r + k];
                }
                int out_idx = static_cast<size_t>(b) * out_f + offset + i;
                out_ptr[out_idx] = bf16(static_cast<float>(out_ptr[out_idx]) + acc * scale);
            });
    }
}

void Bnb4BitLinear::ForwardDecodeRows(Context& ctx,
                                     Bnb4BitLinearScratch& scratch,
                                     Tensor& input,
                                     Tensor& output,
                                     int rows) {
    if (rows < 1 || rows > 4) {
        throw std::invalid_argument("Bnb4BitLinear::ForwardDecodeRows: rows must be in [1, 4]");
    }
    if (in_features_ <= 0 || out_features_ <= 0) {
        throw std::invalid_argument("Bnb4BitLinear::ForwardDecodeRows: linear is not initialized");
    }
    const auto validate = [&](const Tensor& tensor, int features, const char* name) {
        if (!tensor.valid() || tensor.context() != &ctx ||
            tensor.dtype() != aila::DType::bf16 || tensor.ndim() != 2 ||
            tensor.shape(0) <= 0 || tensor.shape(1) <= 0) {
            throw std::invalid_argument(std::string("Bnb4BitLinear::ForwardDecodeRows: ") +
                                        name + " must be a valid BF16 matrix in this context");
        }
        // Tensor shapes describe capacity, not the logical projection stride.
        // Check multiplication before numel(): malformed view metadata must not
        // overflow or reach a device submission.
        if (tensor.shape(0) > std::numeric_limits<int64_t>::max() / tensor.shape(1) ||
            tensor.shape(0) * tensor.shape(1) < static_cast<int64_t>(rows) * features) {
            throw std::invalid_argument(std::string("Bnb4BitLinear::ForwardDecodeRows: ") +
                                        name + " capacity is invalid or too small");
        }
    };
    validate(input, in_features_, "input");
    validate(output, out_features_, "output");

    const bool use_decode_rows = rows > 1 &&
        can_use_packed_decode_fastpath(weight_, 1);
    if (!use_decode_rows) {
        // Preserve single-row behavior for B1 and non-packed/incompatible
        // weights. forward already applies adapters on these paths, so they must
        // not be added again below.
        for (int row = 0; row < rows; ++row) {
            auto row_input = Tensor::view(ctx,
                input.data_as<bf16>() + static_cast<size_t>(row) * in_features_,
                {1, in_features_}, aila::DType::bf16);
            auto row_output = Tensor::view(ctx,
                output.data_as<bf16>() + static_cast<size_t>(row) * out_features_,
                {1, out_features_}, aila::DType::bf16);
            forward(ctx, scratch, row_input, row_output, 1);
        }
        return;
    }

    const auto w_view = aurex::TensorView::make_2d(
        weight_.packed_weight->data(), out_features_, in_features_ / 2, aurex::DType::U8);
    const auto s_view = aurex::TensorView::make_2d(
        const_cast<void*>(active_absmax_data()),
        out_features_, in_features_ / weight_.quant_state.blocksize,
        has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
    const auto qmap_view = aurex::TensorView::make_1d(
        weight_.quant_map->data(), 16, aurex::DType::F32);
    const auto x_view = aurex::TensorView::make_2d(
        input.data(), rows, in_features_, aurex::DType::BF16);
    const auto y_view = aurex::TensorView::make_2d(
        output.data(), rows, out_features_, aurex::DType::BF16);
    aurex::gemv_nf4_bf16(ctx.aurex(), w_view, s_view, x_view, y_view,
                         weight_.quant_state.blocksize,
                         is_standard_nf4_qmap_ ? nullptr : &qmap_view);
    if (!lora_attachments_.empty()) {
        // The in-order queue safely reuses the retained single-row adapter
        // intermediate, including attachments with different ranks/overlaps.
        for (int row = 0; row < rows; ++row) {
            auto row_input = Tensor::view(ctx,
                input.data_as<bf16>() + static_cast<size_t>(row) * in_features_,
                {1, in_features_}, aila::DType::bf16);
            auto row_output = Tensor::view(ctx,
                output.data_as<bf16>() + static_cast<size_t>(row) * out_features_,
                {1, out_features_}, aila::DType::bf16);
            apply_lora_decode(ctx, row_input, row_output);
        }
    }
}

bool Bnb4BitLinear::supports_decode_graph() const {
    return in_features_ > 0 && out_features_ > 0 && !has_lora() &&
           has_valid_absmax() && can_use_packed_decode_fastpath(weight_, 1);
}

bool Bnb4BitLinear::TryForwardDecodeCommitHistory(Context& ctx, Tensor& input, Tensor& output,
    const bf16* historyInput, float* history, int channels, int ringRow,
    int rows, int inputStride, int historyRows, bf16* saveFirstRowOut, int saveFirstRowCols) {
    if (!can_use_packed_decode_fastpath(weight_, 1) ||
        has_lora() || in_features_ < 512 || !historyInput || !history || channels <= 0 || ringRow < 0 ||
        rows < 1 || rows > 4 || historyRows <= 0 ||
        !input.valid() || !output.valid() || input.context() != &ctx || output.context() != &ctx ||
        input.dtype() != aila::DType::bf16 || output.dtype() != aila::DType::bf16 ||
        input.numel() < static_cast<int64_t>(rows) * in_features_ ||
        output.numel() < static_cast<int64_t>(rows) * out_features_) return false;
    if (rows == 1 && saveFirstRowOut == nullptr) {
        packed_nf4_gemv_commit_history_bf16(ctx, weight_, absmax_f32_, input, output,
            in_features_, out_features_, historyInput, history, channels, ringRow);
        return true;
    }
    const int eff_stride = inputStride > 0 ? inputStride : channels;
    static const int verify_reuse = aila::env::read_int_raw("AILA_Q4E_VERIFY_LINEAR_REUSE", 3);
    const bool reuse_enabled = verify_reuse > 0;
    if (rows == 2 && reuse_enabled) {
        packed_nf4_decode_rows_bf16<2>(ctx, weight_, absmax_f32_, input, output,
            in_features_, out_features_, rows, historyInput, history, channels, ringRow,
            eff_stride, historyRows, saveFirstRowOut, saveFirstRowCols);
    } else if (rows == 3 && reuse_enabled) {
        packed_nf4_decode_rows_bf16<3>(ctx, weight_, absmax_f32_, input, output,
            in_features_, out_features_, rows, historyInput, history, channels, ringRow,
            eff_stride, historyRows, saveFirstRowOut, saveFirstRowCols);
    } else if (rows == 4 && reuse_enabled) {
        packed_nf4_decode_rows_bf16<4>(ctx, weight_, absmax_f32_, input, output,
            in_features_, out_features_, rows, historyInput, history, channels, ringRow,
            eff_stride, historyRows, saveFirstRowOut, saveFirstRowCols);
    } else {
        packed_nf4_decode_rows_bf16<1>(ctx, weight_, absmax_f32_, input, output,
            in_features_, out_features_, rows, historyInput, history, channels, ringRow,
            eff_stride, historyRows, saveFirstRowOut, saveFirstRowCols);
    }
    return true;
}

void Bnb4BitLinear::forward(Context& ctx,
                            Bnb4BitLinearScratch& scratch,
                            Tensor& input,
                            Tensor& output,
                            int seq_len) {
    if (input.dtype() != aila::DType::bf16 ||
        output.dtype() != aila::DType::bf16) {
        throw std::runtime_error("Bnb4BitLinear expects bf16 input/output tensors");
    }
    if (seq_len <= 0) {
        throw std::runtime_error("Bnb4BitLinear::forward: seq_len must be positive");
    }

    const bool use_packed_decode_fastpath =
        can_use_packed_decode_fastpath(weight_, seq_len);
    if (use_packed_decode_fastpath) {
        const auto w_view = aurex::TensorView::make_2d(
            weight_.packed_weight->data(), out_features_, in_features_ / 2, aurex::DType::U8);
        const auto s_view = aurex::TensorView::make_2d(
            const_cast<void*>(active_absmax_data()),
            out_features_, in_features_ / weight_.quant_state.blocksize,
            has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
        const auto qmap_view = aurex::TensorView::make_1d(
            weight_.quant_map->data(), 16, aurex::DType::F32);
        const auto x_view = aurex::TensorView::make_1d(
            input.data(), in_features_, aurex::DType::BF16);
        const auto y_view = aurex::TensorView::make_1d(
            output.data(), out_features_, aurex::DType::BF16);
        aurex::gemv_nf4_bf16(ctx.aurex(), w_view, s_view, x_view, y_view,
                             weight_.quant_state.blocksize,
                             is_standard_nf4_qmap_ ? nullptr : &qmap_view);
        if (!lora_attachments_.empty()) {
            apply_lora_decode(ctx, input, output);
        }
        return;
    }

    const size_t input_bytes = static_cast<size_t>(seq_len) * static_cast<size_t>(in_features_) * sizeof(bf16);
    const size_t output_bytes = static_cast<size_t>(seq_len) * static_cast<size_t>(out_features_) * sizeof(bf16);
    const auto input_address = reinterpret_cast<std::uintptr_t>(input.data());
    const auto output_address = reinterpret_cast<std::uintptr_t>(output.data());
    const bool disjoint = input_address <= output_address
        ? input_bytes <= output_address - input_address
        : output_bytes <= input_address - output_address;

    const bool direct_io = direct_prefill_io_ && seq_len > 1 && lora_attachments_.empty() && disjoint;

    // Small-M prefill is memory-bandwidth bound: dispatching specialized
    // multi-row NF4 GEMV (up to 4 rows per weight pass, zero BF16 dequant write)
    // beats XMX GEMM for M <= 8; for M >= 9, fused ESIMD XMX NF4 GEMM takes over.
    constexpr int max_gemv_m = 8;
    if (seq_len >= 2 && seq_len <= max_gemv_m &&
        can_use_packed_decode_fastpath(weight_, 1) &&
        weight_.quant_map && weight_.quant_map->valid()) {
        if (direct_io) {
            g_prefill_dispatch_stats.direct_io.fetch_add(1, std::memory_order_relaxed);
        }
        const bf16* in_base = static_cast<const bf16*>(input.data());
        bf16* out_base = static_cast<bf16*>(output.data());
        if (!disjoint) {
            scratch.ensure(ctx, seq_len, in_features_, out_features_, false);
            ctx.queue().memcpy(scratch.input_bf16.data(), input.data(), input_bytes);
            in_base = static_cast<const bf16*>(scratch.input_bf16.data());
            out_base = static_cast<bf16*>(scratch.output_bf16.data());
        }
        const auto w_view = aurex::TensorView::make_2d(
            weight_.packed_weight->data(), out_features_, in_features_ / 2, aurex::DType::U8);
        const auto s_view = aurex::TensorView::make_2d(
            const_cast<void*>(active_absmax_data()),
            out_features_, in_features_ / weight_.quant_state.blocksize,
            has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
        const auto qmap_view = aurex::TensorView::make_1d(
            weight_.quant_map->data(), 16, aurex::DType::F32);
        for (int r0 = 0; r0 < seq_len; r0 += 4) {
            const int step = std::min(4, seq_len - r0);
            const bf16* x_slice = in_base + static_cast<size_t>(r0) * in_features_;
            bf16* y_slice = out_base + static_cast<size_t>(r0) * out_features_;
            const auto x_view = aurex::TensorView::make_2d(
                const_cast<bf16*>(x_slice), step, in_features_, aurex::DType::BF16);
            const auto y_view = aurex::TensorView::make_2d(
                y_slice, step, out_features_, aurex::DType::BF16);
            aurex::gemv_nf4_bf16(ctx.aurex(), w_view, s_view, x_view, y_view,
                                 weight_.quant_state.blocksize,
                                 is_standard_nf4_qmap_ ? nullptr : &qmap_view);
        }
        if (!disjoint) {
            ctx.queue().memcpy(output.data(), scratch.output_bf16.data(), output_bytes);
        }
        if (!lora_attachments_.empty()) {
            if (!disjoint) {
                Tensor staged_in = Tensor::view(
                    ctx, scratch.input_bf16.data(),
                    {seq_len, static_cast<int64_t>(in_features_)}, aila::DType::bf16);
                apply_lora_prefill(ctx, staged_in, output, seq_len);
            } else {
                apply_lora_prefill(ctx, input, output, seq_len);
            }
        }
        return;
    }

    const int blocksize = weight_.quant_state.blocksize;
    const int fused_prefill_mode = fused_prefill_mode_;

    // Fused Aurex ESIMD XMX (dpasw<8,8>) standard-NF4 GEMM:
    // Directly consumes packed NF4 weights + BF16/F32 scales with zero BF16
    // weight scratch VRAM and zero N-tiling/scatter overhead (35-51+ TFLOPS on A770).
    if (seq_len > 1 && fused_prefill_mode != 0 && is_standard_nf4_qmap_ &&
        blocksize == 64 && in_features_ > 0 && (in_features_ % 64) == 0 &&
        weight_.packed_weight && weight_.packed_weight->valid() &&
        has_valid_absmax() &&
        ((reinterpret_cast<std::uintptr_t>(weight_.packed_weight->data()) & 31u) == 0)) {
        const auto w_view = aurex::TensorView::make_2d(
            weight_.packed_weight->data(), out_features_, in_features_ / 2, aurex::DType::U8);
        const auto s_view = aurex::TensorView::make_2d(
            const_cast<void*>(active_absmax_data()),
            out_features_, in_features_ / blocksize,
            has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
        if (disjoint && ((input_address & 63u) == 0)) {
            const auto a_view = aurex::TensorView::make_2d(
                input.data(), seq_len, in_features_, aurex::DType::BF16);
            const auto c_view = aurex::TensorView::make_2d(
                output.data(), seq_len, out_features_, aurex::DType::BF16);
            aurex::gemm_nf4_bf16(ctx.aurex(), a_view, w_view, s_view, c_view, blocksize, nullptr);
            g_prefill_dispatch_stats.fused_gemm.fetch_add(1, std::memory_order_relaxed);
            if (direct_io) {
                g_prefill_dispatch_stats.direct_io.fetch_add(1, std::memory_order_relaxed);
            }
            if (!lora_attachments_.empty()) {
                apply_lora_prefill(ctx, input, output, seq_len);
            }
            return;
        }
        scratch.ensure(ctx, seq_len, in_features_, out_features_, false);
        ctx.queue().memcpy(scratch.input_bf16.data(), input.data(), input_bytes);
        if ((reinterpret_cast<std::uintptr_t>(scratch.input_bf16.data()) & 63u) == 0) {
            const auto a_view = aurex::TensorView::make_2d(
                scratch.input_bf16.data(), seq_len, in_features_, aurex::DType::BF16);
            const auto c_view = aurex::TensorView::make_2d(
                scratch.output_bf16.data(), seq_len, out_features_, aurex::DType::BF16);
            aurex::gemm_nf4_bf16(ctx.aurex(), a_view, w_view, s_view, c_view, blocksize, nullptr);
            ctx.queue().memcpy(output.data(), scratch.output_bf16.data(), output_bytes);
            g_prefill_dispatch_stats.fused_gemm.fetch_add(1, std::memory_order_relaxed);
            if (!lora_attachments_.empty()) {
                apply_lora_prefill(ctx, input, output, seq_len);
            }
            return;
        }
    }
    const bool xmx_allowed = force_dense_xmx_ ||
                             (gemm_xmx_override_.has_value() ? *gemm_xmx_override_ : allow_dense_xmx_);
    const bool shape_prefers_onednn = !force_dense_xmx_ &&
                                      ((out_features_ <= 1280) ||
                                       (onednn_min_m_ > 0 && seq_len >= onednn_min_m_) ||
                                       (seq_len >= 64 && out_features_ > 8192));
    const bool use_fused_prefill = ((fused_prefill_mode == 1) ||
                                    (force_dense_xmx_) ||
                                    (fused_prefill_mode == -1 && xmx_allowed && !shape_prefers_onednn)) &&
                                   (seq_len > 1) && absmax_f32_.valid();
    if (use_fused_prefill &&
        (blocksize % 2) == 0 &&
        (128 % blocksize) == 0 &&
        in_features_ > 0 && (in_features_ % blocksize) == 0 &&
        weight_.packed_weight && weight_.packed_weight->valid() &&
        weight_.quant_map && weight_.quant_map->valid()) {
        g_prefill_dispatch_stats.fused_gemm.fetch_add(1, std::memory_order_relaxed);
        if (direct_io) {
            g_prefill_dispatch_stats.direct_io.fetch_add(1, std::memory_order_relaxed);
            packed_nf4_gemm_bf16(ctx,
                                 static_cast<const uint8_t*>(weight_.packed_weight->data()),
                                 static_cast<const float*>(weight_.quant_map->data()),
                                 static_cast<const float*>(absmax_f32_.data()),
                                 static_cast<const bf16*>(input.data()),
                                 static_cast<bf16*>(output.data()),
                                 seq_len, out_features_, in_features_,
                                 blocksize, is_standard_nf4_qmap_);
            return;
        }

        scratch.ensure(ctx, seq_len, in_features_, out_features_, false);
        Tensor fused_input = Tensor::view(
            ctx, scratch.input_bf16.data(), {seq_len, (int64_t)in_features_},
            aila::DType::bf16);
        Tensor fused_output = Tensor::view(
            ctx, scratch.output_bf16.data(), {seq_len, (int64_t)out_features_},
            aila::DType::bf16);
        ctx.queue().memcpy(fused_input.data(), input.data(), input_bytes);
        packed_nf4_gemm_bf16(ctx,
                             static_cast<const uint8_t*>(weight_.packed_weight->data()),
                             static_cast<const float*>(weight_.quant_map->data()),
                             static_cast<const float*>(absmax_f32_.data()),
                             static_cast<const bf16*>(fused_input.data()),
                             static_cast<bf16*>(fused_output.data()),
                             seq_len, out_features_, in_features_,
                             blocksize, is_standard_nf4_qmap_);
        ctx.queue().memcpy(output.data(), fused_output.data(), output_bytes);
        if (!lora_attachments_.empty()) {
            apply_lora_prefill(ctx, input, output, seq_len);
        }
        return;
    }

    // Cap temporary BF16 dequantization scratch at 32 MB by tiling along N.
    // On 27B-class models (e.g. gate_up [34816, 5120] = 340 MB full BF16),
    // N-tiling cuts peak scratch by >10x (avoiding WDDM VRAM eviction on 16 GB
    // Arc A770) while hitting Aurex's full-speed GRF=256 XMX BF16 GEMM (5x-10x
    // faster than fused NF4 GEMM on medium/large M).
    constexpr int64_t kMaxDequantWeightBytes = 32LL * 1024 * 1024;
    const int64_t row_bf16_bytes = static_cast<int64_t>(in_features_) * sizeof(bf16);
    const int64_t full_weight_bytes = static_cast<int64_t>(out_features_) * row_bf16_bytes;
    int tile_n = out_features_;
    if (full_weight_bytes > kMaxDequantWeightBytes && row_bf16_bytes > 0) {
        int max_rows = static_cast<int>(kMaxDequantWeightBytes / row_bf16_bytes);
        if (max_rows >= 192) {
            tile_n = (max_rows / 192) * 192;
        } else {
            tile_n = std::max(64, (max_rows / 64) * 64);
        }
        tile_n = std::min(out_features_, tile_n);
    }

    if (tile_n < out_features_) {
        scratch.ensure(ctx, seq_len, in_features_, tile_n, true, !direct_io);
        if (direct_io) g_prefill_dispatch_stats.direct_io.fetch_add(1, std::memory_order_relaxed);
        Tensor input_bf16 = Tensor::view(ctx, direct_io ? input.data() : scratch.input_bf16.data(),
                                         {seq_len, (int64_t)in_features_},
                                         aila::DType::bf16);
        if (!direct_io) ctx.queue().memcpy(input_bf16.data(), input.data(), input_bytes);

        const auto a_view = aurex::TensorView::make_2d(
            input_bf16.data(), seq_len, in_features_, aurex::DType::BF16);
        bf16* dst_base = static_cast<bf16*>(output.data());
        const bf16* tile_src_base = static_cast<const bf16*>(scratch.output_bf16.data());
        const int total_n = out_features_;

        g_prefill_dispatch_stats.on_demand_dequant.fetch_add(1, std::memory_order_relaxed);
        for (int n0 = 0; n0 < out_features_; n0 += tile_n) {
            const int tn = std::min(tile_n, out_features_ - n0);
            Tensor weight_tile = Tensor::view(ctx, scratch.weight_bf16.data(),
                                              {(int64_t)in_features_, (int64_t)tn},
                                              aila::DType::bf16);
            dequantize_weight_rows(ctx, weight_tile, n0, tn);
            if (!allow_async_dequant_) {
                ctx.synchronize();
                g_prefill_dispatch_stats.sync_wait.fetch_add(1, std::memory_order_relaxed);
            }
            const auto b_view = aurex::TensorView::make_2d(
                weight_tile.data(), in_features_, tn,
                aurex::DType::BF16, aurex::BLayout::RowMajor);
            const auto c_view = aurex::TensorView::make_2d(
                scratch.output_bf16.data(), seq_len, tn, aurex::DType::BF16);
            aurex::gemm_bf16(ctx.aurex(), a_view, b_view, c_view);

            if ((tn % 8 == 0) && (n0 % 8 == 0) && (total_n % 8 == 0)) {
                const size_t vec_cols = static_cast<size_t>(tn / 8);
                const size_t total_vec_cols = static_cast<size_t>(total_n / 8);
                const size_t n0_vec = static_cast<size_t>(n0 / 8);
                const size_t total_vecs = static_cast<size_t>(seq_len) * vec_cols;
                const auto* src_v = reinterpret_cast<const sycl::vec<bf16, 8>*>(tile_src_base);
                auto* dst_v = reinterpret_cast<sycl::vec<bf16, 8>*>(dst_base);
                ctx.queue().parallel_for(sycl::range<1>(total_vecs), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const size_t r = i / vec_cols;
                    const size_t c = i % vec_cols;
                    dst_v[r * total_vec_cols + n0_vec + c] = src_v[i];
                });
            } else {
                const size_t total_elems = static_cast<size_t>(seq_len) * static_cast<size_t>(tn);
                const size_t tn_sz = static_cast<size_t>(tn);
                const size_t total_n_sz = static_cast<size_t>(total_n);
                const size_t n0_sz = static_cast<size_t>(n0);
                ctx.queue().parallel_for(sycl::range<1>(total_elems), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const size_t r = i / tn_sz;
                    const size_t c = i % tn_sz;
                    dst_base[r * total_n_sz + n0_sz + c] = tile_src_base[i];
                });
            }
        }

        if (!lora_attachments_.empty()) {
            apply_lora_prefill(ctx, input_bf16, output, seq_len);
        }
        return;
    }

    scratch.ensure(ctx, direct_io ? 0 : seq_len, in_features_, out_features_, true);
    if (direct_io) g_prefill_dispatch_stats.direct_io.fetch_add(1, std::memory_order_relaxed);
    Tensor input_bf16 = Tensor::view(ctx, direct_io ? input.data() : scratch.input_bf16.data(),
                                    {seq_len, (int64_t)in_features_},
                                    aila::DType::bf16);
    Tensor output_bf16 = Tensor::view(ctx, direct_io ? output.data() : scratch.output_bf16.data(),
                                     {seq_len, (int64_t)out_features_},
                                     aila::DType::bf16);
    Tensor weight_bf16 = Tensor::view(ctx, scratch.weight_bf16.data(),
                                      {(int64_t)in_features_, (int64_t)out_features_},
                                      aila::DType::bf16);

    if (!direct_io) ctx.queue().memcpy(input_bf16.data(), input.data(), input_bytes);

    g_prefill_dispatch_stats.on_demand_dequant.fetch_add(1, std::memory_order_relaxed);
    dequantize_weight(ctx, weight_bf16);
    if (!allow_async_dequant_) {
        ctx.synchronize();
        g_prefill_dispatch_stats.sync_wait.fetch_add(1, std::memory_order_relaxed);
    }
    const auto a_view = aurex::TensorView::make_2d(
        input_bf16.data(), seq_len, in_features_, aurex::DType::BF16);
    const auto b_view = aurex::TensorView::make_2d(
        weight_bf16.data(), in_features_, out_features_,
        aurex::DType::BF16, aurex::BLayout::RowMajor);
    const auto c_view = aurex::TensorView::make_2d(
        output_bf16.data(), seq_len, out_features_, aurex::DType::BF16);
    aurex::gemm_bf16(ctx.aurex(), a_view, b_view, c_view);

    if (!lora_attachments_.empty()) {
        apply_lora_prefill(ctx, input_bf16, output_bf16, seq_len);
    }

    if (!direct_io) ctx.queue().memcpy(output.data(), output_bf16.data(), output_bytes);
}

// ============================================================
// Native bf16 GEMV kernel (no quantization)
// Cooperative SG=16, sub-group FMA reduce.
// Weight is [M, K] row-major (M=out_features, K=in_features).
// Uses contiguous vec8 load from both weight and input.
// ============================================================
namespace ops {

namespace {
// Keep these two helpers identical to the Q8 helpers in MoeExpertOps.cpp.
// They are copied because that implementation has translation-unit scope.
inline bool moe_front_q8_isfinite(float value) {
    return (sycl::bit_cast<uint32_t>(value) & 0x7f800000u) != 0x7f800000u;
}

inline int8_t quantize_moe_front_q8_value(float value, float maximum, bool fast_rte) {
    if (!moe_front_q8_isfinite(value) || !(maximum > 0.0f) || !moe_front_q8_isfinite(maximum)) return 0;
    if (fast_rte && maximum > 0x1p-110f && maximum <= 0x1p120f) {
        // Approximate reciprocal supplies a candidate integer. BF16 values
        // times these small integers are exact in f32; scaled half-thresholds
        // repair the candidate and preserve the exact rational RTE decision.
        // The range keeps reciprocal/threshold arithmetic away from FTZ and
        // overflow; extreme blocks retain the correctly rounded division.
        int magnitude = static_cast<int>(sycl::rint(sycl::clamp(sycl::fabs(value) * (127.0f / maximum), 0.0f, 127.0f)));
        const float numerator = sycl::fma(sycl::fabs(value), 254.0f / 256.0f, 0.0f);
        const float lower = sycl::fma(maximum, static_cast<float>(2 * magnitude - 1) / 256.0f, 0.0f);
        const float upper = sycl::fma(maximum, static_cast<float>(2 * magnitude + 1) / 256.0f, 0.0f);
        if (numerator > upper || (numerator == upper && (magnitude & 1))) ++magnitude;
        else if (numerator < lower || (numerator == lower && (magnitude & 1))) --magnitude;
        return static_cast<int8_t>(value < 0.0f ? -magnitude : magnitude);
    }
    // BF16 * 127 is exact in f32. Preserve correctly rounded division and
    // the original power-of-two scaling for very large finite BF16 values.
    const float ratio = maximum > 0x1p120f
        ? sycl::ext::intel::math::fdiv_rn(sycl::fma(value, 127.0f / 256.0f, 0.0f), maximum / 256.0f)
        : sycl::ext::intel::math::fdiv_rn(value * 127.0f, maximum);
    const float rounded = sycl::rint(sycl::clamp(ratio, -127.0f, 127.0f));
    return static_cast<int8_t>(rounded);
}

sycl::event quantize_bf16_head_blocks(Context& ctx, const bf16* input,
    int8_t* quantized, float* scales, size_t blocks) {
    constexpr int wg = 128, sg_size = 16, blocks_per_group = wg / sg_size;
    return ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>((blocks + blocks_per_group - 1) / blocks_per_group * wg, wg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t block = item.get_global_linear_id() / sg_size;
                const int lane = static_cast<int>(item.get_local_linear_id() % sg_size);
                if (block >= blocks) return; // Uniform subgroup exit; no WG barrier.
                sycl::vec<float, 4> values;
                float maximum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint16_t bits = reinterpret_cast<const uint16_t*>(input)[block * 64 + lane * 4 + j];
                    if ((bits & 0x7f80u) == 0x7f80u) bits = 0;
                    values[j] = static_cast<float>(sycl::bit_cast<bf16>(bits));
                    maximum = sycl::max(maximum, sycl::fabs(values[j]));
                }
                maximum = sycl::reduce_over_group(item.get_sub_group(), maximum, sycl::maximum<float>());
                if (lane == 0) scales[block] = maximum / 127.0f;
                sycl::vec<int8_t, 4> codes;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    codes[j] = quantize_moe_front_q8_value(values[j], maximum, true);
                *reinterpret_cast<sycl::vec<int8_t, 4>*>(quantized + block * 64 + lane * 4) = codes;
            });
    });
}

bool bf16_head_tensor_matches(Context& ctx, const Tensor& tensor,
    aila::DType dtype, int64_t elements) {
    const uintptr_t alignment = dtype == aila::DType::bf16 ? 2u : 4u;
    return tensor.valid() && tensor.context() == &ctx && tensor.dtype() == dtype && elements > 0 &&
        tensor.numel() >= elements && reinterpret_cast<uintptr_t>(tensor.data()) % alignment == 0;
}

bool bf16_head_tensors_overlap(const Tensor& a, const Tensor& b) {
    const auto begin_a = reinterpret_cast<uintptr_t>(a.data());
    const auto begin_b = reinterpret_cast<uintptr_t>(b.data());
    return begin_a <= begin_b ? begin_b - begin_a < a.size_bytes() : begin_a - begin_b < b.size_bytes();
}
}

bool bf16_q8_head_supported(Context& ctx, int hidden, int vocab) {
    if (hidden <= 0 || hidden % 64 != 0 || vocab <= 0 || vocab % 16 != 0 ||
        !ctx.queue().has_property<sycl::property::queue::in_order>()) return false;
    // Cache capabilities per submitting thread/device, never allocate/query
    // subgroup vectors repeatedly in the token loop.
    const auto device = ctx.queue().get_device();
    static thread_local sycl::device cached_device = device;
    static thread_local bool cached_valid = false;
    static thread_local bool supported = false;
    if (!cached_valid || cached_device != device) {
        cached_device = device;
        const auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
        supported = device.is_gpu() && device.has(sycl::aspect::usm_device_allocations) &&
            device.get_info<sycl::info::device::max_work_group_size>() >= 256 &&
            std::find(sizes.begin(), sizes.end(), size_t(16)) != sizes.end();
        cached_valid = true;
    }
    return supported;
}

sycl::event quantize_bf16_weights_q8_64(Context& ctx, Tensor& raw,
    Tensor& q8, Tensor& scales) {
    if (raw.ndim() != 2 || raw.shape(0) > std::numeric_limits<int>::max() ||
        raw.shape(1) > std::numeric_limits<int>::max() ||
        !bf16_q8_head_supported(ctx, static_cast<int>(raw.shape(1)), static_cast<int>(raw.shape(0))) ||
        !bf16_head_tensor_matches(ctx, raw, aila::DType::bf16, raw.numel()) ||
        !bf16_head_tensor_matches(ctx, q8, aila::DType::s8, raw.numel()) ||
        !bf16_head_tensor_matches(ctx, scales, aila::DType::f32, raw.numel() / 64) ||
        bf16_head_tensors_overlap(raw, q8) || bf16_head_tensors_overlap(raw, scales) || bf16_head_tensors_overlap(q8, scales))
        throw std::invalid_argument("quantize_bf16_weights_q8_64: unsupported Context, shape or tensors");
    return quantize_bf16_head_blocks(ctx, raw.data_as<bf16>(), q8.data_as<int8_t>(),
                                    scales.data_as<float>(), static_cast<size_t>(raw.numel() / 64));
}

void bf16_moe_front_fused(Context& ctx, const bf16* router_weight,
    const bf16* shared_gate_weight, const bf16* input, bf16* router_scores,
    bf16* shared_gate, int8_t* optional_xq, float* optional_xs, int hidden, int experts,
    bf16* optional_x_host, int rows) {
    if (hidden != 2560 || experts != 512 || rows < 1 || rows > 4 ||
        !router_weight || !shared_gate_weight || !input || !router_scores || !shared_gate ||
        bool(optional_xq) != bool(optional_xs) || (rows > 1 && optional_xq != nullptr)) {
        throw std::invalid_argument("bf16_moe_front_fused: unsupported decode shape or buffers");
    }
    using vec8 = sycl::vec<bf16, 8>;
    constexpr int SG = 16;
    constexpr int WG = 256;
    const int K = hidden;
    const int K8 = K / 8;
    const int rows_per_group = WG / SG;
    const int projection_groups = (experts + 1 + rows_per_group - 1) / rows_per_group;
    const int quantization_groups = optional_xq ? hidden / 64 : 0;
    static const bool s_fast_rte = aila::env::read_flag("AILA_Q4E_GPU_Q8_FAST_RTE", false);
    const bool fast_rte = s_fast_rte;

    if (rows == 1) {
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(projection_groups + quantization_groups) * WG, WG),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                    const int group = static_cast<int>(item.get_group(0));
                    if (group >= projection_groups) {
                        const int block = group - projection_groups;
                        const int lid = static_cast<int>(item.get_local_id(0));
                        const size_t index = static_cast<size_t>(block) * 64 + lid;
                        uint16_t bits = lid < 64 ? reinterpret_cast<const uint16_t*>(input)[index] : 0;
                        if ((bits & 0x7f80u) == 0x7f80u) bits = 0;
                        const float value = static_cast<float>(sycl::bit_cast<bf16>(bits));
                        const float magnitude = sycl::fabs(value);
                        const float maximum = sycl::reduce_over_group(item.get_group(), magnitude, sycl::maximum<float>());
                        const float scale = maximum / 127.0f;
                        if (lid == 0) optional_xs[block] = scale;
                        if (lid < 64) optional_xq[index] = quantize_moe_front_q8_value(value, maximum, fast_rte);
                        return;
                    }

                    auto sg = item.get_sub_group();
                    int sg_id = sg.get_group_linear_id();
                    int lane = sg.get_local_linear_id();
                    int row = group * rows_per_group + sg_id;
                    float acc = 0.0f;
                    if (row <= experts) {
                        const bf16* w_row = row < experts ? router_weight + row * K : shared_gate_weight;
                        for (int k8 = lane; k8 < K8; k8 += SG) {
                            int k = k8 * 8;
                            const vec8 w_vec = *reinterpret_cast<const vec8*>(w_row + k);
                            const vec8 x_vec = *reinterpret_cast<const vec8*>(input + k);
#pragma unroll
                            for (int v = 0; v < 8; v++) {
                                acc += static_cast<float>(w_vec[v]) *
                                       static_cast<float>(x_vec[v]);
                            }
                        }
                        int tail_start = K8 * 8;
                        for (int k = tail_start + lane; k < K; k += SG) {
                            acc += static_cast<float>(w_row[k]) *
                                   static_cast<float>(input[k]);
                        }
                    }
                    float total = sycl::reduce_over_group(sg, acc, sycl::plus<>());
                    if (lane == 0 && row < experts) router_scores[row] = bf16(total);
                    if (lane == 0 && row == experts) shared_gate[0] = bf16(total);
                    if (optional_x_host && group == projection_groups - 1) {
                        const int lid = static_cast<int>(item.get_local_id(0));
                        for (int k8 = lid; k8 < K8; k8 += WG) {
                            *reinterpret_cast<vec8*>(optional_x_host + k8 * 8) =
                                *reinterpret_cast<const vec8*>(input + k8 * 8);
                        }
                    }
                });
        });
        return;
    }

    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(projection_groups) * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                const int group = static_cast<int>(item.get_group(0));
                auto sg = item.get_sub_group();
                int sg_id = sg.get_group_linear_id();
                int lane = sg.get_local_linear_id();
                int row = group * rows_per_group + sg_id;
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                if (row <= experts) {
                    const bf16* w_row = row < experts ? router_weight + row * K : shared_gate_weight;
                    for (int k8 = lane; k8 < K8; k8 += SG) {
                        int k = k8 * 8;
                        const vec8 w_vec = *reinterpret_cast<const vec8*>(w_row + k);
                        const vec8 x0 = *reinterpret_cast<const vec8*>(input + k);
                        const vec8 x1 = *reinterpret_cast<const vec8*>(input + K + k);
#pragma unroll
                        for (int v = 0; v < 8; v++) {
                            const float wf = static_cast<float>(w_vec[v]);
                            acc0 += wf * static_cast<float>(x0[v]);
                            acc1 += wf * static_cast<float>(x1[v]);
                        }
                        if (rows >= 3) {
                            const vec8 x2 = *reinterpret_cast<const vec8*>(input + 2 * K + k);
#pragma unroll
                            for (int v = 0; v < 8; v++) {
                                acc2 += static_cast<float>(w_vec[v]) * static_cast<float>(x2[v]);
                            }
                        }
                        if (rows >= 4) {
                            const vec8 x3 = *reinterpret_cast<const vec8*>(input + 3 * K + k);
#pragma unroll
                            for (int v = 0; v < 8; v++) {
                                acc3 += static_cast<float>(w_vec[v]) * static_cast<float>(x3[v]);
                            }
                        }
                    }
                    int tail_start = K8 * 8;
                    for (int k = tail_start + lane; k < K; k += SG) {
                        const float wf = static_cast<float>(w_row[k]);
                        acc0 += wf * static_cast<float>(input[k]);
                        acc1 += wf * static_cast<float>(input[K + k]);
                        if (rows >= 3) acc2 += wf * static_cast<float>(input[2 * K + k]);
                        if (rows >= 4) acc3 += wf * static_cast<float>(input[3 * K + k]);
                    }
                }
                float total0 = sycl::reduce_over_group(sg, acc0, sycl::plus<>());
                float total1 = sycl::reduce_over_group(sg, acc1, sycl::plus<>());
                float total2 = rows >= 3 ? sycl::reduce_over_group(sg, acc2, sycl::plus<>()) : 0.0f;
                float total3 = rows >= 4 ? sycl::reduce_over_group(sg, acc3, sycl::plus<>()) : 0.0f;
                if (lane == 0 && row < experts) {
                    router_scores[row] = bf16(total0);
                    router_scores[experts + row] = bf16(total1);
                    if (rows >= 3) router_scores[2 * experts + row] = bf16(total2);
                    if (rows >= 4) router_scores[3 * experts + row] = bf16(total3);
                }
                if (lane == 0 && row == experts) {
                    shared_gate[0] = bf16(total0);
                    shared_gate[1] = bf16(total1);
                    if (rows >= 3) shared_gate[2] = bf16(total2);
                    if (rows >= 4) shared_gate[3] = bf16(total3);
                }
                if (optional_x_host && group >= projection_groups - rows) {
                    const int r = group - (projection_groups - rows);
                    const int lid = static_cast<int>(item.get_local_id(0));
                    const bf16* src = input + static_cast<size_t>(r) * K;
                    bf16* dst = optional_x_host + static_cast<size_t>(r) * K;
                    for (int k8 = lid; k8 < K8; k8 += WG) {
                        *reinterpret_cast<vec8*>(dst + k8 * 8) =
                            *reinterpret_cast<const vec8*>(src + k8 * 8);
                    }
                }
            });
    });
}

void bf16_gemv_bf16(Context& ctx,
                    Tensor& weight,
                    const bf16* input,
                    bf16* output,
                    int M, int K,
                    int rows) {
    if (rows <= 0 || M <= 0 || K <= 0) return;
    const auto w_view = aurex::TensorView::make_2d(
        weight.data(), M, K, aurex::DType::BF16, aurex::BLayout::ColMajorNT);
    int done = 0;
    while (done < rows) {
        const int take = std::min(4, rows - done);
        const bf16* in_chunk = input + static_cast<size_t>(done) * K;
        bf16* out_chunk = output + static_cast<size_t>(done) * M;
        const auto x_view = (take == 1)
            ? aurex::TensorView::make_1d(const_cast<bf16*>(in_chunk), K, aurex::DType::BF16)
            : aurex::TensorView::make_2d(const_cast<bf16*>(in_chunk), take, K, aurex::DType::BF16);
        const auto y_view = (take == 1)
            ? aurex::TensorView::make_1d(out_chunk, M, aurex::DType::BF16)
            : aurex::TensorView::make_2d(out_chunk, take, M, aurex::DType::BF16);
        aurex::gemv_bf16(ctx.aurex(), w_view, x_view, y_view);
        done += take;
    }
}

} // namespace ops

bool Bnb4GroupedMoE::ExpertWeightSet::init(Context& ctx,
                                           const Bnb4BitWeightRef& weight_ref,
                                           std::string* error_message) {
    (void)ctx;
    ref = weight_ref;
    if (!ref.valid() || !ref.absmax) {
        if (error_message) *error_message = "invalid MoE weight reference";
        return false;
    }
    ready = true;
    return true;
}

bool Bnb4GroupedMoE::init(Context& ctx, const Bnb4BitWeightRef& gate_up,
                          const Bnb4BitWeightRef& down, int hidden_size,
                          int moe_intermediate_size, int num_experts,
                          std::string* error_message) {
    hidden_ = hidden_size;
    moe_intermediate_ = moe_intermediate_size;
    num_experts_ = num_experts;
    if (hidden_ <= 0 || moe_intermediate_ <= 0 || num_experts_ <= 0) {
        if (error_message) *error_message = "invalid MoE dimensions";
        return false;
    }
    if (!gate_up_.init(ctx, gate_up, error_message) ||
        !down_.init(ctx, down, error_message)) {
        return false;
    }
    gate_up_in_features_ = static_cast<int>(gate_up.logical_in_features());
    gate_up_rows_per_expert_ =
        static_cast<int>(gate_up.logical_out_features() / num_experts_);
    down_in_features_ = static_cast<int>(down.logical_in_features());
    down_rows_per_expert_ =
        static_cast<int>(down.logical_out_features() / num_experts_);
    if (gate_up_in_features_ != hidden_ ||
        gate_up_rows_per_expert_ != 2 * moe_intermediate_ ||
        down_in_features_ != moe_intermediate_ ||
        down_rows_per_expert_ != hidden_) {
        if (error_message) {
            *error_message = "MoE weight shapes do not match config";
        }
        return false;
    }
    owned_scratch_.scratch_rows = 0;
    return true;
}

void Bnb4GroupedMoE::ensure_scratch(Context& ctx, int rows) {
    Bnb4GroupedMoEScratch& s = scratch();
    const bool dims_changed =
        (s.hidden != hidden_ || s.moe_intermediate != moe_intermediate_);
    if (!dims_changed && rows <= s.scratch_rows && s.gate_up_w.valid()) return;
    if (s.src.valid() || s.gate_up_w.valid()) {
        ctx.synchronize();
    }
    if (dims_changed || !s.gate_up_w.valid()) {
        s.hidden = hidden_;
        s.moe_intermediate = moe_intermediate_;
        s.gate_up_w = Tensor::allocate(
            ctx, {gate_up_in_features_, 2 * moe_intermediate_},
            aila::DType::bf16);
        s.down_w = Tensor::allocate(
            ctx, {down_in_features_, hidden_},
            aila::DType::bf16);
        s.scratch_rows = 0;
    }
    if (rows > s.scratch_rows) {
        s.scratch_rows = rows;
        s.src = Tensor::allocate(ctx, {s.scratch_rows, hidden_},
                                 aila::DType::bf16);
        s.gate_up_out = Tensor::allocate(
            ctx, {s.scratch_rows, 2 * moe_intermediate_},
            aila::DType::bf16);
        s.proj = Tensor::allocate(ctx, {s.scratch_rows, moe_intermediate_},
                                  aila::DType::bf16);
        s.down_out = Tensor::allocate(ctx, {s.scratch_rows, hidden_},
                                      aila::DType::bf16);
        s.tokens_dev = Tensor::allocate(ctx, {s.scratch_rows},
                                        aila::DType::s32);
        s.weights_dev = Tensor::allocate(ctx, {s.scratch_rows},
                                         aila::DType::f32);
    }
}

void Bnb4GroupedMoE::run_matmul(Context& ctx, int rows, int in_n, int out_n,
                                uint64_t /*prim_key*/, Tensor& src, Tensor& w,
                                Tensor& dst) {
    if (rows <= 0) return;
    const auto a_view = aurex::TensorView::make_2d(
        src.data(), rows, in_n, aurex::DType::BF16);
    const auto b_view = aurex::TensorView::make_2d(
        w.data(), in_n, out_n, aurex::DType::BF16, aurex::BLayout::RowMajor);
    const auto c_view = aurex::TensorView::make_2d(
        dst.data(), rows, out_n, aurex::DType::BF16);
    aurex::gemm_bf16(ctx.aurex(), a_view, b_view, c_view);
}

void Bnb4GroupedMoE::dequant_subset(Context& ctx, const ExpertWeightSet& set,
                                    int expert, int rows_per_expert,
                                    Tensor& out) {
    const Bnb4BitWeightRef& ref = set.ref;
    const int64_t in_features = ref.logical_in_features();
    const int64_t packed_per_row = in_features / 2;
    const int blocksize = ref.quant_state.blocksize;
    const int64_t blocks_per_row = in_features / blocksize;
    const int64_t row_start = static_cast<int64_t>(expert) * rows_per_expert;
    const uint8_t* packed =
        static_cast<const uint8_t*>(ref.packed_weight->data()) +
        row_start * packed_per_row;
    const float* qmap = static_cast<const float*>(ref.quant_map->data());
    const uint8_t* absmax_codes = nullptr;
    const float* absmax_f32 = nullptr;
    const float* nested_absmax = nullptr;
    const float* nested_qmap = nullptr;
    int nested_blocksize = 1;
    float nested_offset = 0.0f;
    if (ref.quant_state.nested) {
        absmax_codes = static_cast<const uint8_t*>(ref.absmax->data());
        nested_absmax =
            static_cast<const float*>(ref.nested_absmax->data());
        nested_qmap =
            static_cast<const float*>(ref.nested_quant_map->data());
        nested_blocksize = ref.quant_state.nested_blocksize;
        nested_offset = ref.quant_state.nested_offset;
    } else {
        absmax_f32 = static_cast<const float*>(ref.absmax->data());
    }
    bf16* out_ptr = static_cast<bf16*>(out.data());
    const int64_t packed_bytes =
        static_cast<int64_t>(rows_per_expert) * packed_per_row;

    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(packed_bytes)),
        [=](sycl::id<1> idx) {
            const int64_t byte_index = static_cast<int64_t>(idx[0]);
            // Map consecutive work-items to consecutive expert rows so the
            // two bf16 stores per byte (out[k*rows + n]) are fully coalesced.
            // The packed reads become strided (row stride K/2 bytes), which is
            // cheaper than striding 4x the bytes of bf16 stores.
            const int64_t row = byte_index % rows_per_expert;
            const int64_t byte_in_row = byte_index / rows_per_expert;
            const uint8_t packed_byte =
                packed[row * packed_per_row + byte_in_row];
            const int64_t block = (row_start + row) * blocks_per_row +
                                  byte_in_row / (blocksize / 2);
            float am = 0.0f;
            if (absmax_f32 != nullptr) {
                am = absmax_f32[block];
            } else {
                const uint8_t code = absmax_codes[block];
                am = nested_qmap[code] *
                         nested_absmax[block / nested_blocksize] +
                     nested_offset;
            }
            const int64_t col = byte_in_row * 2;
            out_ptr[col * rows_per_expert + row] =
                bf16(qmap[(packed_byte >> 4) & 0x0F] * am);
            if (col + 1 < in_features) {
                out_ptr[(col + 1) * rows_per_expert + row] =
                    bf16(qmap[packed_byte & 0x0F] * am);
            }
        });
}

void Bnb4GroupedMoE::build_route_layout(
    const std::vector<int>& expert_ids,
    const std::vector<float>& expert_weights,
    int tokens, int top_k) {
    const int total_rows = tokens * top_k;
    route_counts_.assign(static_cast<size_t>(num_experts_), 0);
    route_offsets_.assign(static_cast<size_t>(num_experts_) + 1, 0);
    route_cursors_.resize(static_cast<size_t>(num_experts_));
    route_token_ids_.resize(static_cast<size_t>(total_rows));
    route_weights_.resize(static_cast<size_t>(total_rows));
    active_experts_.clear();
    route_max_rows_ = 0;

    for (int i = 0; i < total_rows; ++i) {
        const int expert = expert_ids[static_cast<size_t>(i)];
        route_counts_[static_cast<size_t>(expert)]++;
    }

    int running_offset = 0;
    for (int e = 0; e < num_experts_; ++e) {
        const int count = route_counts_[static_cast<size_t>(e)];
        route_offsets_[static_cast<size_t>(e)] = running_offset;
        route_cursors_[static_cast<size_t>(e)] = running_offset;
        running_offset += count;
        route_max_rows_ = std::max(route_max_rows_, count);
        if (count > 0) {
            active_experts_.push_back(e);
        }
    }
    route_offsets_[static_cast<size_t>(num_experts_)] = running_offset;

    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int idx = t * top_k + k;
            const int expert = expert_ids[static_cast<size_t>(idx)];
            const int pos = route_cursors_[static_cast<size_t>(expert)]++;
            route_token_ids_[static_cast<size_t>(pos)] = t;
            route_weights_[static_cast<size_t>(pos)] = expert_weights[static_cast<size_t>(idx)];
        }
    }
}

void Bnb4GroupedMoE::forward(Context& ctx,
                             const std::vector<bf16>& input,
                             const std::vector<int>& expert_ids,
                             const std::vector<float>& expert_weights,
                             std::vector<bf16>& output,
                             int tokens, int top_k) {
    // Previous invocation's queue work was drained by its blocking d2h;
    // release the oneDNN memory handles from that run.
    static const bool diag = aila::env::read_flag("AILA_DG_MOE_DIAG", false);
    double diag_dequant_ms = 0.0;
    double diag_matmul_ms = 0.0;
    double diag_memcpy_ms = 0.0;
    double diag_host_ms = 0.0;
    double diag_other_ms = 0.0;
    auto diag_t0 = std::chrono::steady_clock::now();
    auto diag_mark = [&]() {
        if (!diag) return;
        const auto now = std::chrono::steady_clock::now();
        diag_other_ms += std::chrono::duration<double, std::milli>(now - diag_t0).count();
        diag_t0 = now;
    };
    auto diag_section = [&](double& bucket) {
        if (!diag) return;
        const auto now = std::chrono::steady_clock::now();
        bucket += std::chrono::duration<double, std::milli>(now - diag_t0).count();
        diag_t0 = now;
    };
    if (tokens <= 0 || top_k <= 0 ||
        static_cast<size_t>(tokens) * hidden_ != input.size() ||
        static_cast<size_t>(tokens) * top_k != expert_ids.size()) {
        throw std::runtime_error("Bnb4GroupedMoE::forward: shape mismatch");
    }
    diag_mark();

    build_route_layout(expert_ids, expert_weights, tokens, top_k);
    diag_mark();
    ensure_scratch(ctx, route_max_rows_);
    Bnb4GroupedMoEScratch& s = scratch();
    diag_mark();

    std::vector<bf16> acc(static_cast<size_t>(tokens) * hidden_, bf16(0.0f));
    std::vector<bf16> gather(static_cast<size_t>(route_max_rows_) * hidden_);
    std::vector<bf16> row_out(static_cast<size_t>(route_max_rows_) * hidden_);

    for (int expert : active_experts_) {
        const int count = route_counts_[static_cast<size_t>(expert)];
        const int offset = route_offsets_[static_cast<size_t>(expert)];
        const int* group_tokens = route_token_ids_.data() + offset;
        const float* group_weights = route_weights_.data() + offset;
        for (int r = 0; r < count; ++r) {
            const int token = group_tokens[r];
            std::memcpy(gather.data() + static_cast<size_t>(r) * hidden_,
                        input.data() + static_cast<size_t>(token) * hidden_,
                        static_cast<size_t>(hidden_) * sizeof(bf16));
        }
        ctx.memcpy_h2d(s.src.data(), gather.data(),
                       static_cast<size_t>(count) * hidden_ * sizeof(bf16));
        diag_section(diag_memcpy_ms);

        dequant_subset(ctx, gate_up_, expert, gate_up_rows_per_expert_,
                       s.gate_up_w);
        diag_section(diag_dequant_ms);
        run_matmul(ctx, count, gate_up_in_features_, 2 * moe_intermediate_,
                   static_cast<uint64_t>(count) * 2 + 0, s.src, s.gate_up_w,
                   s.gate_up_out);
        diag_section(diag_matmul_ms);
        moe_gelu_tanh_gate_up_mul(ctx, s.gate_up_out, s.proj, count,
                                  moe_intermediate_);
        diag_section(diag_matmul_ms);

        dequant_subset(ctx, down_, expert, down_rows_per_expert_, s.down_w);
        diag_section(diag_dequant_ms);
        run_matmul(ctx, count, down_in_features_, hidden_,
                   static_cast<uint64_t>(count) * 2 + 1, s.proj, s.down_w,
                   s.down_out);
        diag_section(diag_matmul_ms);
        ctx.memcpy_d2h(row_out.data(), s.down_out.data(),
                       static_cast<size_t>(count) * hidden_ * sizeof(bf16));
        diag_section(diag_memcpy_ms);

        for (int r = 0; r < count; ++r) {
            const int token = group_tokens[r];
            const float weight = group_weights[r];
            bf16* dst = acc.data() + static_cast<size_t>(token) * hidden_;
            const bf16* src_row =
                row_out.data() + static_cast<size_t>(r) * hidden_;
            for (int h = 0; h < hidden_; ++h) {
                const bf16 contribution =
                    bf16(static_cast<float>(src_row[h]) * weight);
                dst[h] = bf16(static_cast<float>(dst[h]) +
                              static_cast<float>(contribution));
            }
        }
        diag_section(diag_host_ms);
    }

    output = std::move(acc);
    diag_mark();
    if (diag) {
        std::fprintf(stderr,
            "[MoE diag] tokens=%d top_k=%d groups=%zu dequant=%.2f ms "
            "matmul=%.2f ms memcpy=%.2f ms host=%.2f ms other=%.2f ms\n",
            tokens, top_k, active_experts_.size(), diag_dequant_ms, diag_matmul_ms,
            diag_memcpy_ms, diag_host_ms, diag_other_ms);
    }
}

void Bnb4GroupedMoE::forward_batched(Context& ctx, Tensor& input,
                                     Tensor& transfer,
                                     Tensor& token_ids_dev,
                                     const std::vector<int>& expert_ids,
                                     const std::vector<float>& expert_weights,
                                     std::vector<bf16>& output,
                                     int tokens, int top_k) {
    try {
        forward_batched_impl(ctx, input, transfer, token_ids_dev, expert_ids,
                             expert_weights, output, tokens, top_k);
    } catch (const std::exception& error) {
        std::fprintf(stderr,
            "[MoE batched] EXCEPTION tokens=%d: %s\n", tokens, error.what());
        throw;
    }
}

void run_moe_accumulate_gpu(
    Context& ctx,
    const bf16* transfer,
    const int* dev_indices,
    const float* dev_weights,
    bf16* output,
    int tokens,
    int hidden,
    int top_k) {
    if (hidden % 8 == 0) {
        constexpr int WG_SIZE = 256;
        constexpr int VEC = 8;
        ctx.queue().submit([&](sycl::handler& cgh) {
            sycl::local_accessor<int, 1> s_indices(sycl::range<1>(8), cgh);
            sycl::local_accessor<float, 1> s_weights(sycl::range<1>(8), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(tokens) * WG_SIZE, WG_SIZE),
                [=](sycl::nd_item<1> item) {
                    const int t = static_cast<int>(item.get_group(0));
                    const int lid = static_cast<int>(item.get_local_id(0));

                    if (lid < 8) {
                        s_indices[lid] = (lid < top_k) ? dev_indices[t * top_k + lid] : 0;
                        s_weights[lid] = (lid < top_k) ? dev_weights[t * top_k + lid] : 0.0f;
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    int rows[8];
                    float weights[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        rows[k] = s_indices[k];
                        weights[k] = s_weights[k];
                    }

                    for (int h_vec = lid; h_vec < hidden / VEC; h_vec += WG_SIZE) {
                        const int h = h_vec * VEC;
                        sycl::vec<bf16, VEC> out_v;
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v) {
                            out_v[v] = bf16(0.0f);
                        }

                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            if (k < top_k) {
                                const size_t row_offset = static_cast<size_t>(rows[k]) * hidden + h;
                                auto in_v = *reinterpret_cast<const sycl::vec<bf16, VEC>*>(transfer + row_offset);
                                const float w = weights[k];
                                #pragma unroll
                                for (int v = 0; v < VEC; ++v) {
                                    const bf16 contribution = bf16(static_cast<float>(in_v[v]) * w);
                                    out_v[v] = bf16(static_cast<float>(out_v[v]) + static_cast<float>(contribution));
                                }
                            }
                        }

                        *reinterpret_cast<sycl::vec<bf16, VEC>*>(output + static_cast<size_t>(t) * hidden + h) = out_v;
                    }
                });
        });
        return;
    }
    ctx.queue().parallel_for(
        sycl::range<2>(static_cast<size_t>(tokens), static_cast<size_t>(hidden)),
        [=](sycl::item<2> item) {
            const int t = static_cast<int>(item.get_id(0));
            const int h = static_cast<int>(item.get_id(1));
            bf16 acc = bf16(0.0f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < top_k) {
                    const int row = dev_indices[t * top_k + k];
                    const float w = dev_weights[t * top_k + k];
                    const bf16 contribution = bf16(static_cast<float>(transfer[static_cast<size_t>(row) * hidden + h]) * w);
                    acc = bf16(static_cast<float>(acc) + static_cast<float>(contribution));
                }
            }
            output[static_cast<size_t>(t) * hidden + h] = acc;
        });
}

void Bnb4GroupedMoE::forward_batched_gpu(
    Context& ctx, Tensor& input, Tensor& transfer, Tensor& token_ids_dev,
    Tensor& output, const std::vector<int>& expert_ids,
    const std::vector<float>& expert_weights, int tokens, int top_k) {
    if (tokens <= 0 || top_k <= 0 ||
        static_cast<size_t>(tokens) * top_k != expert_ids.size()) {
        throw std::runtime_error("Bnb4GroupedMoE::forward_batched_gpu: shape mismatch");
    }
    const int total_rows = tokens * top_k;
    if (transfer.shape(0) < total_rows || transfer.shape(1) != hidden_ ||
        token_ids_dev.shape(0) < total_rows ||
        output.shape(0) < tokens || output.shape(1) != hidden_) {
        throw std::runtime_error(
            "Bnb4GroupedMoE::forward_batched_gpu: buffer too small");
    }

    build_route_layout(expert_ids, expert_weights, tokens, top_k);
        ensure_scratch(ctx, route_max_rows_);
        Bnb4GroupedMoEScratch& s = scratch();

        ctx.memcpy_h2d(token_ids_dev.data(), route_token_ids_.data(),
                       static_cast<size_t>(total_rows) * sizeof(int));

        const bf16* input_ptr = input.data_as<bf16>();
        bf16* transfer_ptr = transfer.data_as<bf16>();
        moe_gather_rows_flat(ctx, input_ptr, transfer_ptr,
                             static_cast<int*>(token_ids_dev.data()),
                             total_rows, hidden_);

        for (int expert : active_experts_) {
            const int count = route_counts_[static_cast<size_t>(expert)];
            const int offset = route_offsets_[static_cast<size_t>(expert)];
            Tensor src_view = Tensor::view(
                ctx, transfer_ptr + static_cast<size_t>(offset) * hidden_,
                {count, hidden_}, aila::DType::bf16);
            Tensor dst_view = Tensor::view(
                ctx, transfer_ptr + static_cast<size_t>(offset) * hidden_,
                {count, hidden_}, aila::DType::bf16);

            dequant_subset(ctx, gate_up_, expert, gate_up_rows_per_expert_,
                           s.gate_up_w);
            run_matmul(ctx, count, gate_up_in_features_, 2 * moe_intermediate_,
                       static_cast<uint64_t>(count) * 2 + 0, src_view,
                       s.gate_up_w, s.gate_up_out);
            moe_gelu_tanh_gate_up_mul(ctx, s.gate_up_out, s.proj, count,
                                      moe_intermediate_);

            dequant_subset(ctx, down_, expert, down_rows_per_expert_, s.down_w);
            run_matmul(ctx, count, down_in_features_, hidden_,
                       static_cast<uint64_t>(count) * 2 + 1, s.proj, s.down_w,
                       dst_view);
        }

        std::vector<int> token_transfer_indices(static_cast<size_t>(total_rows));
        std::vector<float> token_transfer_weights(static_cast<size_t>(total_rows));
        std::vector<int> token_counts(static_cast<size_t>(tokens), 0);
        for (int expert : active_experts_) {
            const int count = route_counts_[static_cast<size_t>(expert)];
            const int offset = route_offsets_[static_cast<size_t>(expert)];
            const int* group_tokens = route_token_ids_.data() + offset;
            const float* group_weights = route_weights_.data() + offset;
            for (int r = 0; r < count; ++r) {
                const int token = group_tokens[r];
                const int k = token_counts[static_cast<size_t>(token)]++;
                token_transfer_indices[static_cast<size_t>(token * top_k + k)] = offset + r;
                token_transfer_weights[static_cast<size_t>(token * top_k + k)] = group_weights[r];
            }
        }
        if (total_rows > s.accumulate_scratch_rows) {
            if (s.transfer_weights_dev.valid()) ctx.synchronize();
            s.accumulate_scratch_rows = total_rows;
            s.transfer_weights_dev = Tensor::allocate(
                ctx, {s.accumulate_scratch_rows},
                aila::DType::f32);
        }
        ctx.memcpy_h2d(token_ids_dev.data(), token_transfer_indices.data(),
                       static_cast<size_t>(total_rows) * sizeof(int));
        ctx.memcpy_h2d(s.transfer_weights_dev.data(),
                       token_transfer_weights.data(),
                       static_cast<size_t>(total_rows) * sizeof(float));

        run_moe_accumulate_gpu(
            ctx, transfer_ptr,
            static_cast<const int*>(token_ids_dev.data()),
            static_cast<const float*>(s.transfer_weights_dev.data()),
            output.data_as<bf16>(), tokens, hidden_, top_k);
}

void Bnb4GroupedMoE::forward_batched_impl(
    Context& ctx, Tensor& input, Tensor& transfer, Tensor& token_ids_dev,
    const std::vector<int>& expert_ids,
    const std::vector<float>& expert_weights, std::vector<bf16>& output,
    int tokens, int top_k) {
    static const bool moe_gpu =
        aila::env::read_flag("AILA_DG_MOE_GPU", false);
    if (moe_gpu) {
        Tensor dev_out = Tensor::allocate(ctx, {tokens, hidden_},
                                          aila::DType::bf16);
        forward_batched_gpu(ctx, input, transfer, token_ids_dev, dev_out,
                            expert_ids, expert_weights, tokens, top_k);
        output.resize(static_cast<size_t>(tokens) * hidden_);
        ctx.memcpy_d2h(output.data(), dev_out.data(),
                       output.size() * sizeof(bf16));
        return;
    }

    if (tokens <= 0 || top_k <= 0 ||
        static_cast<size_t>(tokens) * top_k != expert_ids.size()) {
        throw std::runtime_error("Bnb4GroupedMoE::forward_batched: shape mismatch");
    }
    const int total_rows = tokens * top_k;
    if (transfer.shape(0) < total_rows || transfer.shape(1) != hidden_ ||
        token_ids_dev.shape(0) < total_rows) {
        throw std::runtime_error(
            "Bnb4GroupedMoE::forward_batched: transfer buffer too small");
    }

    build_route_layout(expert_ids, expert_weights, tokens, top_k);
    ensure_scratch(ctx, route_max_rows_);
    Bnb4GroupedMoEScratch& s = scratch();

    ctx.memcpy_h2d(token_ids_dev.data(), route_token_ids_.data(),
                   static_cast<size_t>(total_rows) * sizeof(int));

    const bf16* input_ptr = input.data_as<bf16>();
    bf16* transfer_ptr = transfer.data_as<bf16>();
    moe_gather_rows_flat(ctx, input_ptr, transfer_ptr,
                         static_cast<int*>(token_ids_dev.data()),
                         total_rows, hidden_);

    std::vector<bf16> acc(static_cast<size_t>(tokens) * hidden_, bf16(0.0f));
    std::vector<bf16> host_out(static_cast<size_t>(total_rows) * hidden_);
    for (int expert : active_experts_) {
        const int count = route_counts_[static_cast<size_t>(expert)];
        const int offset = route_offsets_[static_cast<size_t>(expert)];
        Tensor src_view = Tensor::view(
            ctx, transfer_ptr + static_cast<size_t>(offset) * hidden_,
            {count, hidden_}, aila::DType::bf16);
        Tensor dst_view = Tensor::view(
            ctx, transfer_ptr + static_cast<size_t>(offset) * hidden_,
            {count, hidden_}, aila::DType::bf16);

        dequant_subset(ctx, gate_up_, expert, gate_up_rows_per_expert_,
                       s.gate_up_w);
        run_matmul(ctx, count, gate_up_in_features_, 2 * moe_intermediate_,
                   static_cast<uint64_t>(count) * 2 + 0, src_view,
                   s.gate_up_w, s.gate_up_out);
        moe_gelu_tanh_gate_up_mul(ctx, s.gate_up_out, s.proj, count,
                                  moe_intermediate_);

        dequant_subset(ctx, down_, expert, down_rows_per_expert_, s.down_w);
        run_matmul(ctx, count, down_in_features_, hidden_,
                   static_cast<uint64_t>(count) * 2 + 1, s.proj, s.down_w,
                   dst_view);
    }

    ctx.memcpy_d2h(host_out.data(), transfer.data(),
                   host_out.size() * sizeof(bf16));

    for (int expert : active_experts_) {
        const int count = route_counts_[static_cast<size_t>(expert)];
        const int offset = route_offsets_[static_cast<size_t>(expert)];
        const bf16* src_row =
            host_out.data() + static_cast<size_t>(offset) * hidden_;
        const int* group_tokens = route_token_ids_.data() + offset;
        const float* group_weights = route_weights_.data() + offset;
        for (int r = 0; r < count; ++r) {
            const int token = group_tokens[r];
            const float weight = group_weights[r];
            bf16* dst = acc.data() + static_cast<size_t>(token) * hidden_;
            for (int h = 0; h < hidden_; ++h) {
                const bf16 contribution =
                    bf16(static_cast<float>(src_row[static_cast<size_t>(r) * hidden_ + h]) *
                         weight);
                dst[h] = bf16(static_cast<float>(dst[h]) +
                              static_cast<float>(contribution));
            }
        }
    }

    output = std::move(acc);
}

Bnb4BitLinear::PrefillDispatchStats Bnb4BitLinear::get_prefill_dispatch_stats() {
    PrefillDispatchStats s;
    s.fused_gemm = g_prefill_dispatch_stats.fused_gemm.load(std::memory_order_relaxed);
    s.on_demand_dequant = g_prefill_dispatch_stats.on_demand_dequant.load(std::memory_order_relaxed);
    s.sync_wait = g_prefill_dispatch_stats.sync_wait.load(std::memory_order_relaxed);
    s.direct_io = g_prefill_dispatch_stats.direct_io.load(std::memory_order_relaxed);
    return s;
}
