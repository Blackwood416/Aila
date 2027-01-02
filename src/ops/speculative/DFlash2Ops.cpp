#include "DFlash2Ops.hpp"
#include <algorithm>
#if defined(__AVX2__) || defined(_M_AVX2) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_WIN32)
#include <intrin.h>
#endif
#endif
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ops {

namespace {

constexpr int kTopkChunkSize = 1024;
constexpr int kTopkMaxK = 32;

} // namespace

void dflash2_grouped_conv_bf16(
    Context& ctx,
    const bf16* hidden,
    const bf16* delta,
    const bf16* base,
    bf16* out,
    int rows,
    int hidden_size,
    int block_size,
    int taps,
    int group_size,
    int side,
    bf16* add_residual) {
    if (rows <= 0 || hidden_size <= 0) return;
    if (group_size <= 0 || (hidden_size % group_size) != 0) {
        throw std::invalid_argument("dflash2_grouped_conv_bf16: invalid group_size");
    }
    if (taps <= 0 || side < 0 || side > 1 || block_size <= 0) {
        throw std::invalid_argument("dflash2_grouped_conv_bf16: invalid conv parameters");
    }
    const int num_groups = hidden_size / group_size;
    const bool vec_ok =
        ((hidden_size & 7) == 0) && ((group_size & 7) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(hidden) |
          reinterpret_cast<std::uintptr_t>(base) |
          reinterpret_cast<std::uintptr_t>(out) |
          reinterpret_cast<std::uintptr_t>(add_residual)) & 15u) == 0;
    if (vec_ok) {
        const int h8 = hidden_size >> 3;
        const int gs8 = group_size >> 3;
        const size_t wg_c = 128;
        const size_t g_c = ((static_cast<size_t>(h8) + wg_c - 1) / wg_c) * wg_c;
        const size_t base_side_offset =
            static_cast<size_t>(side) * static_cast<size_t>(taps) * static_cast<size_t>(h8);
        const auto* hv = reinterpret_cast<const sycl::vec<bf16, 8>*>(hidden);
        const auto* bv = reinterpret_cast<const sycl::vec<bf16, 8>*>(base);
        auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(out);
        auto* rv = reinterpret_cast<sycl::vec<bf16, 8>*>(add_residual);
        ctx.queue().parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), g_c),
                              sycl::range<2>(1, wg_c)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int row = static_cast<int>(item.get_global_id(0));
                const int col8 = static_cast<int>(item.get_global_id(1));
                if (col8 >= h8) return;
                const int g = col8 / gs8;
                const int pos = row % block_size;
                const size_t delta_side_base =
                    (static_cast<size_t>(row) * 2u + static_cast<size_t>(side)) *
                    static_cast<size_t>(taps) * static_cast<size_t>(num_groups);
                float acc[8]{};
                const auto h0 = hv[static_cast<size_t>(row) * h8 + col8];
                for (int tap = 0; tap < taps; ++tap) {
                    const float d = static_cast<float>(
                        delta[delta_side_base + static_cast<size_t>(tap) * num_groups + g]);
                    const auto b = bv[base_side_offset + static_cast<size_t>(tap) * h8 + col8];
                    if (tap == 0) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc[e] += (static_cast<float>(b[e]) + d) * static_cast<float>(h0[e]);
                        }
                    } else if (pos >= tap) {
                        const auto hp = hv[static_cast<size_t>(row - tap) * h8 + col8];
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc[e] += (static_cast<float>(b[e]) + d) * static_cast<float>(hp[e]);
                        }
                    }
                }
                const size_t oidx = static_cast<size_t>(row) * h8 + col8;
                if (rv) {
                    const auto r0 = rv[oidx];
                    sycl::vec<bf16, 8> res;
#pragma unroll
                    for (int e = 0; e < 8; ++e) res[e] = bf16(static_cast<float>(r0[e]) + static_cast<float>(bf16(acc[e])));
                    rv[oidx] = res;
                } else {
                    sycl::vec<bf16, 8> res;
#pragma unroll
                    for (int e = 0; e < 8; ++e) res[e] = bf16(acc[e]);
                    ov[oidx] = res;
                }
            });
        return;
    }

    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(hidden_size);
    const size_t wg = 256;
    const size_t global = ((total + wg - 1) / wg) * wg;

    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t idx = item.get_global_id(0);
                if (idx >= total) return;
                const int row = static_cast<int>(idx / static_cast<size_t>(hidden_size));
                const int col = static_cast<int>(idx % static_cast<size_t>(hidden_size));
                const int g = col / group_size;
                const int pos = row % block_size;

                // delta layout: [rows, 2, taps, num_groups]
                const size_t delta_side_base =
                    (static_cast<size_t>(row) * 2u + static_cast<size_t>(side)) *
                    static_cast<size_t>(taps) * static_cast<size_t>(num_groups);
                // base layout: [2, taps, hidden_size]
                const size_t base_side_offset =
                    static_cast<size_t>(side) * static_cast<size_t>(taps) *
                    static_cast<size_t>(hidden_size);

                float acc = 0.0f;
                for (int tap = 0; tap < taps; ++tap) {
                    const float b = static_cast<float>(
                        base[base_side_offset + static_cast<size_t>(tap) * hidden_size + col]);
                    const float d = static_cast<float>(
                        delta[delta_side_base + static_cast<size_t>(tap) * num_groups + g]);
                    const float coef = b + d;
                    if (tap == 0) {
                        acc += coef * static_cast<float>(hidden[idx]);
                    } else if (pos >= tap) {
                        const float x_prev = static_cast<float>(
                            hidden[static_cast<size_t>(row - tap) * hidden_size + col]);
                        acc += coef * x_prev;
                    }
                }
                if (add_residual) {
                    add_residual[idx] = bf16(static_cast<float>(add_residual[idx]) + static_cast<float>(bf16(acc)));
                } else {
                    out[idx] = bf16(acc);
                }
            });
    });
}

bool dflash2_grouped_conv_add_rms_norm_bf16(
    Context& ctx,
    const bf16* hidden,
    const bf16* delta,
    const bf16* base,
    bf16* add_residual,
    const bf16* norm_weight,
    bf16* norm_out,
    int rows,
    int hidden_size,
    int block_size,
    int taps,
    int group_size,
    int side,
    float eps) {
    if (rows <= 0 || hidden_size <= 0 || !hidden || !delta || !base ||
        !add_residual || !norm_weight || !norm_out) {
        return false;
    }
    if (group_size <= 0 || (hidden_size % group_size) != 0 ||
        taps <= 0 || taps > 4 || side < 0 || side > 1 || block_size <= 0) {
        return false;
    }
    // 1 WG = 256 threads (SG=16), each thread caches up to 4 vec<bf16,8> = 32 elems -> H <= 8192.
    if ((hidden_size & 7) != 0 || (group_size & 7) != 0 || hidden_size > 8192) {
        return false;
    }
    if (((reinterpret_cast<std::uintptr_t>(hidden) |
          reinterpret_cast<std::uintptr_t>(base) |
          reinterpret_cast<std::uintptr_t>(add_residual) |
          reinterpret_cast<std::uintptr_t>(norm_weight) |
          reinterpret_cast<std::uintptr_t>(norm_out)) & 15u) != 0) {
        return false;
    }
    constexpr int kWg = 256;
    constexpr int kMaxV = 4;
    const int h8 = hidden_size >> 3;
    const int gs8 = group_size >> 3;
    const int num_groups = hidden_size / group_size;
    const size_t base_side_offset =
        static_cast<size_t>(side) * static_cast<size_t>(taps) * static_cast<size_t>(h8);
    const auto* hv = reinterpret_cast<const sycl::vec<bf16, 8>*>(hidden);
    const auto* bv = reinterpret_cast<const sycl::vec<bf16, 8>*>(base);
    const auto* wv = reinterpret_cast<const sycl::vec<bf16, 8>*>(norm_weight);
    auto* rv = reinterpret_cast<sycl::vec<bf16, 8>*>(add_residual);
    auto* ov = reinterpret_cast<sycl::vec<bf16, 8>*>(norm_out);
    const float inv_h = 1.0f / static_cast<float>(hidden_size);

    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int row = static_cast<int>(item.get_group(0));
                const int lid = static_cast<int>(item.get_local_id(0));
                const int pos = row % block_size;
                const size_t row_off8 = static_cast<size_t>(row) * static_cast<size_t>(h8);
                const size_t delta_side_base =
                    (static_cast<size_t>(row) * 2u + static_cast<size_t>(side)) *
                    static_cast<size_t>(taps) * static_cast<size_t>(num_groups);

                sycl::vec<bf16, 8> reg_h[kMaxV];
                float sum_sq = 0.0f;
#pragma unroll
                for (int t = 0; t < kMaxV; ++t) {
                    const int col8 = lid + t * kWg;
                    if (col8 < h8) {
                        const int g = col8 / gs8;
                        float acc[8]{};
                        const auto h0 = hv[row_off8 + col8];
                        for (int tap = 0; tap < taps; ++tap) {
                            const float d = static_cast<float>(
                                delta[delta_side_base + static_cast<size_t>(tap) * num_groups + g]);
                            const auto b = bv[base_side_offset + static_cast<size_t>(tap) * h8 + col8];
                            if (tap == 0) {
#pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    acc[e] += (static_cast<float>(b[e]) + d) * static_cast<float>(h0[e]);
                                }
                            } else if (pos >= tap) {
                                const auto hp = hv[static_cast<size_t>(row - tap) * h8 + col8];
#pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    acc[e] += (static_cast<float>(b[e]) + d) * static_cast<float>(hp[e]);
                                }
                            }
                        }
                        const auto r0 = rv[row_off8 + col8];
                        sycl::vec<bf16, 8> updated;
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const bf16 u = bf16(static_cast<float>(r0[e]) + static_cast<float>(bf16(acc[e])));
                            updated[e] = u;
                            const float fu = static_cast<float>(u);
                            sum_sq = sycl::fma(fu, fu, sum_sq);
                        }
                        reg_h[t] = updated;
                        rv[row_off8 + col8] = updated;
                    }
                }
                const float tot_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>{});
                const float inv_rms = sycl::rsqrt(tot_sq * inv_h + eps);
#pragma unroll
                for (int t = 0; t < kMaxV; ++t) {
                    const int col8 = lid + t * kWg;
                    if (col8 < h8) {
                        const auto w = wv[col8];
                        sycl::vec<bf16, 8> ny;
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            ny[e] = bf16(static_cast<float>(reg_h[t][e]) * inv_rms * static_cast<float>(w[e]));
                        }
                        ov[row_off8 + col8] = ny;
                    }
                }
            });
    });
    return true;
}

void dflash2_head_rmsnorm_rope_bf16(
    Context& ctx,
    const bf16* src,
    const bf16* norm_weight,
    bf16* dst,
    int rows,
    int num_heads,
    int head_dim,
    int start_pos,
    float rope_theta,
    float eps) {
    if (rows <= 0 || num_heads <= 0) return;
    if ((head_dim % 2) != 0 || head_dim <= 0 || head_dim > 512) {
        throw std::invalid_argument("dflash2_head_rmsnorm_rope_bf16: unsupported head_dim");
    }
    const int half = head_dim / 2;
    const size_t total_heads = static_cast<size_t>(rows) * static_cast<size_t>(num_heads);
    // One work-group of 128 threads per (row, head) so reduction is fast and clean.
    constexpr int kWg = 128;

    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_heads * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t group = item.get_group(0);
                const int lid = static_cast<int>(item.get_local_id(0));
                const int row = static_cast<int>(group / static_cast<size_t>(num_heads));
                const int pos = start_pos + row;
                const bf16* x_row = src + group * static_cast<size_t>(head_dim);
                bf16* y_row = dst + group * static_cast<size_t>(head_dim);

                float sum_sq = 0.0f;
                for (int d = lid; d < head_dim; d += kWg) {
                    const float v = static_cast<float>(x_row[d]);
                    sum_sq += v * v;
                }
                smem[lid] = sum_sq;
                item.barrier(sycl::access::fence_space::local_space);
                for (int stride = kWg / 2; stride > 0; stride >>= 1) {
                    if (lid < stride) smem[lid] += smem[lid + stride];
                    item.barrier(sycl::access::fence_space::local_space);
                }
                const float inv_rms = sycl::rsqrt(smem[0] / static_cast<float>(head_dim) + eps);

                const float log_theta = sycl::log(rope_theta);
                for (int i = lid; i < half; i += kWg) {
                    const float x0 = static_cast<float>(x_row[i]) * inv_rms *
                                     static_cast<float>(norm_weight[i]);
                    const float x1 = static_cast<float>(x_row[i + half]) * inv_rms *
                                     static_cast<float>(norm_weight[i + half]);
                    // Exact 1D NeoX RoPE: inv_freq = theta^(-2*i / head_dim)
                    const float inv_freq = sycl::exp(-log_theta * (2.0f * static_cast<float>(i) / static_cast<float>(head_dim)));
                    const float angle = static_cast<float>(pos) * inv_freq;
                    const float c = sycl::cos(angle);
                    const float s = sycl::sin(angle);
                    // Apply RMSNorm rounding before RoPE? Reference does bf16 after RMSNorm then float RoPE.
                    const float n0 = static_cast<float>(bf16(x0));
                    const float n1 = static_cast<float>(bf16(x1));
                    y_row[i] = bf16(n0 * c - n1 * s);
                    y_row[i + half] = bf16(n1 * c + n0 * s);
                }
            });
    });
}

void dflash2_write_ctx_kv_bf16(
    Context& ctx,
    const bf16* k_in,
    const bf16* v_in,
    const bf16* k_norm_weight,
    bf16* k_cache,
    bf16* v_cache,
    int rows,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int kv_capacity,
    float rope_theta,
    float eps) {
    if (rows <= 0 || num_kv_heads <= 0) return;
    if (kv_capacity <= 0 || (head_dim % 2) != 0 || head_dim > 512) {
        throw std::invalid_argument("dflash2_write_ctx_kv_bf16: invalid parameters");
    }
    const int half = head_dim / 2;
    const size_t total_heads = static_cast<size_t>(rows) * static_cast<size_t>(num_kv_heads);
    constexpr int kWg = 128;

    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_heads * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t group = item.get_group(0);
                const int lid = static_cast<int>(item.get_local_id(0));
                const int row = static_cast<int>(group / static_cast<size_t>(num_kv_heads));
                const int kh = static_cast<int>(group % static_cast<size_t>(num_kv_heads));
                const int pos = start_pos + row;
                const int slot = pos % kv_capacity;

                const bf16* k_src = k_in + group * static_cast<size_t>(head_dim);
                const bf16* v_src = v_in + group * static_cast<size_t>(head_dim);
                const size_t dst_head_offset =
                    (static_cast<size_t>(slot) * static_cast<size_t>(num_kv_heads) +
                     static_cast<size_t>(kh)) *
                    static_cast<size_t>(head_dim);
                bf16* k_dst = k_cache + dst_head_offset;
                bf16* v_dst = v_cache + dst_head_offset;

                float sum_sq = 0.0f;
                for (int d = lid; d < head_dim; d += kWg) {
                    const float kv = static_cast<float>(k_src[d]);
                    sum_sq += kv * kv;
                    v_dst[d] = v_src[d];
                }
                smem[lid] = sum_sq;
                item.barrier(sycl::access::fence_space::local_space);
                for (int stride = kWg / 2; stride > 0; stride >>= 1) {
                    if (lid < stride) smem[lid] += smem[lid + stride];
                    item.barrier(sycl::access::fence_space::local_space);
                }
                const float inv_rms = sycl::rsqrt(smem[0] / static_cast<float>(head_dim) + eps);
                const float log_theta = sycl::log(rope_theta);

                for (int i = lid; i < half; i += kWg) {
                    const float n0 = static_cast<float>(bf16(
                        static_cast<float>(k_src[i]) * inv_rms * static_cast<float>(k_norm_weight[i])));
                    const float n1 = static_cast<float>(bf16(
                        static_cast<float>(k_src[i + half]) * inv_rms * static_cast<float>(k_norm_weight[i + half])));
                    const float inv_freq = sycl::exp(-log_theta * (2.0f * static_cast<float>(i) / static_cast<float>(head_dim)));
                    const float angle = static_cast<float>(pos) * inv_freq;
                    const float c = sycl::cos(angle);
                    const float s = sycl::sin(angle);
                    k_dst[i] = bf16(n0 * c - n1 * s);
                    k_dst[i + half] = bf16(n1 * c + n0 * s);
                }
            });
    });
}

void dflash2_block_attention_bf16(
    Context& ctx,
    const bf16* q,
    const bf16* k_cur,
    const bf16* v_cur,
    const bf16* k_cache,
    const bf16* v_cache,
    bf16* out,
    int block_size,
    int prefix_len,
    int kv_capacity,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    bool is_causal,
    int sliding_window) {
    if (block_size <= 0 || num_heads <= 0 || num_kv_heads <= 0) return;
    if ((num_heads % num_kv_heads) != 0 || head_dim <= 0 || head_dim > 256) {
        throw std::invalid_argument("dflash2_block_attention_bf16: invalid geometry");
    }
    const int gqa_rep = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t total_qh = static_cast<size_t>(block_size) * static_cast<size_t>(num_heads);
    // One work-group of 128 (or 256 for head_dim==256) threads per (q_idx, head).
    // Each thread owns 1 element of head_dim (when wg == head_dim) or 2 elements.
    constexpr int kWg = 128;

    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_qh * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t group = item.get_group(0);
                const int lid = static_cast<int>(item.get_local_id(0));
                const int q_idx = static_cast<int>(group / static_cast<size_t>(num_heads));
                const int h = static_cast<int>(group % static_cast<size_t>(num_heads));
                const int kh = h / gqa_rep;
                const int q_pos = prefix_len + q_idx;

                const bf16* q_ptr = q + group * static_cast<size_t>(head_dim);
                bf16* out_ptr = out + group * static_cast<size_t>(head_dim);

                // Load Q vector in registers (head_dim <= 256 -> at most 2 floats/thread)
                float q0 = (lid < head_dim) ? static_cast<float>(q_ptr[lid]) : 0.0f;
                float q1 = (lid + kWg < head_dim) ? static_cast<float>(q_ptr[lid + kWg]) : 0.0f;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                float m_val = -1e30f;
                float l_val = 0.0f;

                // Determine prefix range [kv_start, prefix_len)
                int kv_start = 0;
                if (sliding_window > 0) {
                    const int win_min = q_pos - sliding_window + 1;
                    if (win_min > kv_start) kv_start = win_min;
                }
                const int block_end = is_causal ? (q_idx + 1) : block_size;
                const int prefix_count = (prefix_len > kv_start) ? (prefix_len - kv_start) : 0;
                const int total_steps = prefix_count + block_end;

                for (int step = 0; step < total_steps; ++step) {
                    const bf16* k_ptr = nullptr;
                    const bf16* v_ptr = nullptr;
                    if (step < prefix_count) {
                        const int kv_pos = kv_start + step;
                        const int slot = kv_pos % kv_capacity;
                        const size_t off = (static_cast<size_t>(slot) * num_kv_heads + kh) * head_dim;
                        k_ptr = k_cache + off;
                        v_ptr = v_cache + off;
                    } else {
                        const int b_idx = step - prefix_count;
                        const size_t off = (static_cast<size_t>(b_idx) * num_kv_heads + kh) * head_dim;
                        k_ptr = k_cur + off;
                        v_ptr = v_cur + off;
                    }

                    float dot = 0.0f;
                    if (lid < head_dim) dot += q0 * static_cast<float>(k_ptr[lid]);
                    if (lid + kWg < head_dim) dot += q1 * static_cast<float>(k_ptr[lid + kWg]);
                    smem[lid] = dot;
                    item.barrier(sycl::access::fence_space::local_space);
                    for (int stride = kWg / 2; stride > 0; stride >>= 1) {
                        if (lid < stride) smem[lid] += smem[lid + stride];
                        item.barrier(sycl::access::fence_space::local_space);
                    }
                    const float score = smem[0] * scale;
                    const float new_m = sycl::fmax(m_val, score);
                    const float exp_old = sycl::exp(m_val - new_m);
                    const float exp_cur = sycl::exp(score - new_m);
                    l_val = l_val * exp_old + exp_cur;
                    if (lid < head_dim) {
                        acc0 = acc0 * exp_old + exp_cur * static_cast<float>(v_ptr[lid]);
                    }
                    if (lid + kWg < head_dim) {
                        acc1 = acc1 * exp_old + exp_cur * static_cast<float>(v_ptr[lid + kWg]);
                    }
                    m_val = new_m;
                    item.barrier(sycl::access::fence_space::local_space);
                }

                const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
                if (lid < head_dim) out_ptr[lid] = bf16(acc0 * inv_l);
                if (lid + kWg < head_dim) out_ptr[lid + kWg] = bf16(acc1 * inv_l);
            });
    });
}

void dflash2_add_bf16(
    Context& ctx,
    const bf16* a,
    const bf16* b,
    bf16* dst,
    size_t count) {
    if (count == 0) return;
    const size_t wg = 256;
    const size_t global = ((count + wg - 1) / wg) * wg;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t i = item.get_global_id(0);
                if (i < count) {
                    dst[i] = bf16(static_cast<float>(a[i]) + static_cast<float>(b[i]));
                }
            });
    });
}

int dflash2_topk_num_chunks(int vocab_size) {
    return (vocab_size + kTopkChunkSize - 1) / kTopkChunkSize;
}

bool dflash2_head_rmsnorm_rope_qk_batch_d128_bf16(
    Context& ctx,
    bf16* q_all, const bf16* q_norm_weight,
    bf16* k_all, const bf16* k_norm_weight,
    int c, int block_size,
    int num_heads_q, int num_kv_heads,
    const DFlash2BatchRopeSlots& slots,
    float rope_theta, float eps,
    int q_ld, int k_ld) {
    if (!q_all || !k_all || !q_norm_weight || !k_norm_weight) return false;
    if (c < 1 || c > DFlash2BatchRopeSlots::kMaxSlots || block_size <= 0 ||
        num_heads_q <= 0 || num_kv_heads <= 0) {
        return false;
    }
    if (((reinterpret_cast<std::uintptr_t>(q_all) |
          reinterpret_cast<std::uintptr_t>(k_all) |
          reinterpret_cast<std::uintptr_t>(q_norm_weight) |
          reinterpret_cast<std::uintptr_t>(k_norm_weight)) & 7u) != 0) {
        return false;
    }
    const float log2_theta_over_64 = std::log2(rope_theta) * 0.015625f;
    const size_t q_stride = static_cast<size_t>(q_ld > 0 ? q_ld : (num_heads_q * 128));
    const size_t k_stride = static_cast<size_t>(k_ld > 0 ? k_ld : (num_kv_heads * 128));
    const int per_row_heads = num_heads_q + num_kv_heads;
    const size_t total_rows = static_cast<size_t>(c) * static_cast<size_t>(block_size);
    const size_t total_groups = total_rows * static_cast<size_t>(per_row_heads);
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(total_groups * 16u), sycl::range<1>(16u)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            using vec4 = sycl::vec<bf16, 4>;
            constexpr int kD = 128;
            constexpr int kHalf = 64;
            const auto sg = item.get_sub_group();
            const int lid = static_cast<int>(sg.get_local_linear_id());
            const int gid = static_cast<int>(item.get_group(0));
            const int global_row = gid / per_row_heads;
            const int local_h = gid - global_row * per_row_heads;
            const int s = global_row / block_size;
            const int row_in_blk = global_row - s * block_size;
            const float pos = static_cast<float>(slots.start_pos[s] + row_in_blk);

            const bool is_k = (local_h >= num_heads_q);
            const int head = is_k ? (local_h - num_heads_q) : local_h;
            bf16* ptr = is_k
                ? (k_all + static_cast<size_t>(global_row) * k_stride + static_cast<size_t>(head) * kD)
                : (q_all + static_cast<size_t>(global_row) * q_stride + static_cast<size_t>(head) * kD);
            const bf16* nw = is_k ? k_norm_weight : q_norm_weight;

            vec4 x0 = reinterpret_cast<const vec4*>(ptr)[lid];
            vec4 x1 = reinterpret_cast<const vec4*>(ptr + kHalf)[lid];
            float sum_sq = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float v0 = static_cast<float>(x0[kk]);
                const float v1 = static_cast<float>(x1[kk]);
                sum_sq = sycl::fma(v0, v0, sum_sq);
                sum_sq = sycl::fma(v1, v1, sum_sq);
            }
            const float inv_rms = sycl::rsqrt(
                sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>{}) * (1.0f / static_cast<float>(kD)) + eps);
            const vec4 w0 = reinterpret_cast<const vec4*>(nw)[lid];
            const vec4 w1 = reinterpret_cast<const vec4*>(nw + kHalf)[lid];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lid * 4 + kk;
                const float a = static_cast<float>(x0[kk]) * inv_rms * static_cast<float>(w0[kk]);
                const float b = static_cast<float>(x1[kk]) * inv_rms * static_cast<float>(w1[kk]);
                const float freq = sycl::native::exp2(-static_cast<float>(d) * log2_theta_over_64);
                const float ang = pos * freq;
                const float cs = sycl::native::cos(ang);
                const float sn = sycl::native::sin(ang);
                x0[kk] = bf16(a * cs - b * sn);
                x1[kk] = bf16(b * cs + a * sn);
            }
            reinterpret_cast<vec4*>(ptr)[lid] = x0;
            reinterpret_cast<vec4*>(ptr + kHalf)[lid] = x1;
        });
    return true;
}

void dflash2_row_topk_bf16(
    Context& ctx,
    const bf16* logits,
    int rows,
    int vocab_size,
    int k,
    float output_multiplier,
    float softcap,
    float* scratch_vals,
    int32_t* scratch_ids,
    int32_t* out_ids_dev,
    float* out_vals_dev) {
    if (rows <= 0 || vocab_size <= 0 || k <= 0) return;
    if (k > kTopkMaxK) {
        throw std::invalid_argument("dflash2_row_topk_bf16: k exceeds kTopkMaxK (32)");
    }
    const int num_chunks = dflash2_topk_num_chunks(vocab_size);
    constexpr int kWg = 256;
    constexpr int kNumSg = kWg / 16; // 16 subgroups

    // Stage 1: Per-(row, chunk) top-k over up to 1024 columns.
    // Subgroup-first register reduction cuts barriers 5x vs 8-step SLM tree!
    const size_t total_chunks = static_cast<size_t>(rows) * static_cast<size_t>(num_chunks);
    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sm_val(sycl::range<1>(kNumSg), cgh);
        sycl::local_accessor<int32_t, 1> sm_id(sycl::range<1>(kNumSg), cgh);
        sycl::local_accessor<float, 1> win_val_sm(sycl::range<1>(1), cgh);
        sycl::local_accessor<int32_t, 1> win_id_sm(sycl::range<1>(1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_chunks * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const size_t grp = item.get_group(0);
                const int lid = static_cast<int>(item.get_local_id(0));
                const int row = static_cast<int>(grp / static_cast<size_t>(num_chunks));
                const int chunk = static_cast<int>(grp % static_cast<size_t>(num_chunks));
                const int col_base = chunk * kTopkChunkSize;
                const bf16* row_ptr = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);

                // Each thread holds 4 elements (coalesced vec4 when aligned).
                float v[4];
                int32_t id[4];
                const int col0 = col_base + lid * 4;
                if (col0 + 3 < vocab_size && ((vocab_size & 3) == 0)) {
                    const auto qv = *reinterpret_cast<const sycl::vec<bf16, 4>*>(row_ptr + col0);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = static_cast<float>(qv[j]);
                        id[j] = col0 + j;
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = col0 + j;
                        if (col < vocab_size) {
                            v[j] = static_cast<float>(row_ptr[col]);
                            id[j] = col;
                        } else {
                            v[j] = -std::numeric_limits<float>::infinity();
                            id[j] = vocab_size;
                        }
                    }
                }

                const size_t out_off = grp * static_cast<size_t>(k);
                for (int t = 0; t < k; ++t) {
                    float best_v = -std::numeric_limits<float>::infinity();
                    int32_t best_id = vocab_size;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (v[j] > best_v || (v[j] == best_v && id[j] < best_id)) {
                            best_v = v[j];
                            best_id = id[j];
                        }
                    }
                    // Register-only subgroup argmax with lowest-ID tie-break.
                    const float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>{});
                    const int32_t sg_best_id = sycl::reduce_over_group(
                        sg, (best_v == sg_max) ? best_id : vocab_size, sycl::minimum<int32_t>{});
                    if (lane == 0) {
                        sm_val[sg_id] = sg_max;
                        sm_id[sg_id] = sg_best_id;
                    }
                    sycl::group_barrier(item.get_group(), sycl::memory_scope::work_group);
                    if (sg_id == 0) {
                        const float sv = sm_val[lane];
                        const int32_t si = sm_id[lane];
                        const float g_max = sycl::reduce_over_group(sg, sv, sycl::maximum<float>{});
                        const int32_t g_id = sycl::reduce_over_group(
                            sg, (sv == g_max) ? si : vocab_size, sycl::minimum<int32_t>{});
                        if (lane == 0) {
                            win_val_sm[0] = g_max;
                            win_id_sm[0] = g_id;
                            scratch_vals[out_off + t] = g_max;
                            scratch_ids[out_off + t] = g_id;
                        }
                    }
                    sycl::group_barrier(item.get_group(), sycl::memory_scope::work_group);
                    const int32_t win_id = win_id_sm[0];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (id[j] == win_id) {
                            v[j] = -std::numeric_limits<float>::infinity();
                        }
                    }
                }
            });
    });

    // Stage 2: Merge all num_chunks * k candidates per row -> final top-k with optional transform.
    // Subgroup-first register reduction cuts barriers 5x here too!
    const int n_cand = num_chunks * k;
    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sm_val(sycl::range<1>(kNumSg), cgh);
        sycl::local_accessor<int32_t, 1> sm_id(sycl::range<1>(kNumSg), cgh);
        sycl::local_accessor<float, 1> win_val_sm(sycl::range<1>(1), cgh);
        sycl::local_accessor<int32_t, 1> win_id_sm(sycl::range<1>(1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int row = static_cast<int>(item.get_group(0));
                const int lid = static_cast<int>(item.get_local_id(0));
                float* rv = scratch_vals + static_cast<size_t>(row) * static_cast<size_t>(n_cand);
                int32_t* ri = scratch_ids + static_cast<size_t>(row) * static_cast<size_t>(n_cand);

                for (int t = 0; t < k; ++t) {
                    float best_v = -std::numeric_limits<float>::infinity();
                    int32_t best_id = vocab_size;
                    int best_pos = -1;
                    for (int idx = lid; idx < n_cand; idx += kWg) {
                        const float cv = rv[idx];
                        const int32_t ci = ri[idx];
                        if (cv > best_v || (cv == best_v && ci < best_id)) {
                            best_v = cv;
                            best_id = ci;
                            best_pos = idx;
                        }
                    }
                    const float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>{});
                    const int32_t sg_best_id = sycl::reduce_over_group(
                        sg, (best_v == sg_max) ? best_id : vocab_size, sycl::minimum<int32_t>{});
                    if (lane == 0) {
                        sm_val[sg_id] = sg_max;
                        sm_id[sg_id] = sg_best_id;
                    }
                    sycl::group_barrier(item.get_group(), sycl::memory_scope::work_group);
                    if (sg_id == 0) {
                        const float sv = sm_val[lane];
                        const int32_t si = sm_id[lane];
                        const float g_max = sycl::reduce_over_group(sg, sv, sycl::maximum<float>{});
                        const int32_t g_id = sycl::reduce_over_group(
                            sg, (sv == g_max) ? si : vocab_size, sycl::minimum<int32_t>{});
                        if (lane == 0) {
                            win_val_sm[0] = g_max;
                            win_id_sm[0] = g_id;
                            float x = g_max * output_multiplier;
                            if (softcap > 0.0f) {
                                x = sycl::tanh(x / softcap) * softcap;
                            }
                            out_ids_dev[static_cast<size_t>(row) * k + t] = g_id;
                            out_vals_dev[static_cast<size_t>(row) * k + t] = x;
                        }
                    }
                    sycl::group_barrier(item.get_group(), sycl::memory_scope::work_group);
                    const int32_t win_id = win_id_sm[0];
                    if (best_pos >= 0 && best_id == win_id) {
                        rv[best_pos] = -std::numeric_limits<float>::infinity();
                    }
                }
            });
    });
}

namespace {

inline void prefetch_bf16_row(const bf16* ptr, int len) {
#if defined(__x86_64__) || defined(_M_X64)
    const char* p = reinterpret_cast<const char*>(ptr);
    const int bytes = len * 2;
    for (int b = 0; b < bytes; b += 64) {
        _mm_prefetch(p + b, _MM_HINT_T0);
    }
#else
    (void)ptr; (void)len;
#endif
}

#if (defined(__clang__) || defined(__INTEL_LLVM_COMPILER)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx2,fma")))
inline float dot_f32_bf16_host_avx2(const float* ctx_vec, const bf16* succ_row, int rank) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(succ_row);
    int r = 0;
    for (; r + 15 < rank; r += 16) {
        __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + r));
        __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + r + 8));
        __m256 s0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw0), 16));
        __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw1), 16));
        __m256 c0 = _mm256_loadu_ps(ctx_vec + r);
        __m256 c1 = _mm256_loadu_ps(ctx_vec + r + 8);
        acc0 = _mm256_fmadd_ps(c0, s0, acc0);
        acc1 = _mm256_fmadd_ps(c1, s1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    float dot = _mm_cvtss_f32(sum);
    for (; r < rank; ++r) {
        dot += ctx_vec[r] * static_cast<float>(succ_row[r]);
    }
    return dot;
}
#endif

inline float dot_f32_bf16_host(const float* ctx_vec, const bf16* succ_row, int rank) {
#if (defined(__clang__) || defined(__INTEL_LLVM_COMPILER)) && (defined(__x86_64__) || defined(_M_X64))
    static const bool s_has_avx2_fma = []() -> bool {
#if defined(_WIN32)
        int regs1[4] = {};
        __cpuid(regs1, 1);
        const bool osxsave = (regs1[2] & (1 << 27)) != 0;
        const bool fma = (regs1[2] & (1 << 12)) != 0;
        if (!osxsave || !fma) return false;
        const unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
        int regs7[4] = {};
        __cpuidex(regs7, 7, 0);
        return (regs7[1] & (1 << 5)) != 0;
#else
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    }();
    if (s_has_avx2_fma) {
        return dot_f32_bf16_host_avx2(ctx_vec, succ_row, rank);
    }
#endif
    float dot = 0.0f;
    for (int r = 0; r < rank; ++r) {
        dot += ctx_vec[r] * static_cast<float>(succ_row[r]);
    }
    return dot;
}

} // namespace

void dflash2_selector_greedy_host(
    const bf16* proj_h_host,
    const int32_t* cand_ids_host,
    const float* unary_vals_host,
    const bf16* pred_codebook_host,
    const bf16* succ_codebook_host,
    int slots,
    int top_k,
    int rank,
    int vocab_size,
    int anchor_token_id,
    int32_t* out_tokens_host,
    float* out_margins_host,
    const std::vector<int>* banned_tokens) {
    if (slots <= 0 || top_k <= 0 || rank <= 0) return;
    auto is_banned = [&](int32_t cid) -> bool {
        if (!banned_tokens || banned_tokens->empty()) return false;
        return std::find(banned_tokens->begin(), banned_tokens->end(), static_cast<int>(cid)) != banned_tokens->end();
    };
    alignas(32) float ctx_stack[512];
    std::vector<float> ctx_heap;
    float* ctx_vec = (rank <= 512) ? ctx_stack : (ctx_heap.resize(static_cast<size_t>(rank)), ctx_heap.data());
    int32_t prev_id = anchor_token_id;
    for (int e = 0; e < slots; ++e) {
        if (prev_id < 0 || prev_id >= vocab_size) {
            throw std::out_of_range("dflash2_selector_greedy_host: prev_id out of vocab range");
        }
        const int32_t* c_ids = cand_ids_host + static_cast<size_t>(e) * static_cast<size_t>(top_k);
        const float* u_vals = unary_vals_host + static_cast<size_t>(e) * static_cast<size_t>(top_k);
        // Issue DDR4 prefetches for all top_k candidate rows up front to overlap memory latency
        // with ctx_vec preparation (MLP across 16 random 512B rows).
        for (int c = 0; c < top_k; ++c) {
            const int32_t cid = c_ids[c];
            if (cid < 0 || cid >= vocab_size) {
                throw std::out_of_range("dflash2_selector_greedy_host: candidate_id out of vocab range");
            }
            prefetch_bf16_row(succ_codebook_host + static_cast<size_t>(cid) * static_cast<size_t>(rank), rank);
        }
        const bf16* pred_row = pred_codebook_host + static_cast<size_t>(prev_id) * static_cast<size_t>(rank);
        const bf16* h_row = proj_h_host + static_cast<size_t>(e) * static_cast<size_t>(rank);
        for (int r = 0; r < rank; ++r) {
            // Match sglang _score_edges: BF16 elementwise mul (predecessors * hidden) then FP32 dot.
            const bf16 prod = bf16(static_cast<float>(pred_row[r]) * static_cast<float>(h_row[r]));
            ctx_vec[static_cast<size_t>(r)] = static_cast<float>(prod);
        }

        float best_score = -std::numeric_limits<float>::infinity();
        float second_score = -std::numeric_limits<float>::infinity();
        int32_t best_tok = 0;
        float fallback_best = -std::numeric_limits<float>::infinity();
        int32_t fallback_tok = 0;
        for (int c = 0; c < top_k; ++c) {
            const int32_t cid = c_ids[c];
            const bf16* succ_row = succ_codebook_host + static_cast<size_t>(cid) * static_cast<size_t>(rank);
            const float dot = dot_f32_bf16_host(ctx_vec, succ_row, rank);
            const float score = u_vals[c] + dot;
            if (score > fallback_best) {
                fallback_best = score;
                fallback_tok = cid;
            }
            if (is_banned(cid)) continue;
            if (score > best_score) {
                second_score = best_score;
                best_score = score;
                best_tok = cid;
            } else if (score > second_score) {
                second_score = score;
            }
        }
        if (best_score == -std::numeric_limits<float>::infinity()) {
            best_tok = fallback_tok;
            best_score = fallback_best;
        }
        out_tokens_host[e] = best_tok;
        if (out_margins_host) {
            out_margins_host[e] = (second_score > -1e30f) ? (best_score - second_score) : 100.0f;
        }
        prev_id = best_tok;
    }
}

void dflash2_selector_tree_host(
    const bf16* proj_h_host,
    const int32_t* cand_ids_host,
    const float* unary_vals_host,
    const bf16* pred_codebook_host,
    const bf16* succ_codebook_host,
    int slots,
    int top_k,
    int rank,
    int vocab_size,
    int anchor_token_id,
    int max_nodes,
    DFlash2DraftTree& out_tree,
    const std::vector<int>* banned_tokens,
    int max_children_per_node,
    DFlash2TreeScratch* scratch) {
    out_tree = {};
    if (slots <= 0 || top_k <= 0 || rank <= 0 || max_nodes < 1) return;
    if (anchor_token_id < 0 || anchor_token_id >= vocab_size) {
        throw std::out_of_range("dflash2_selector_tree_host: anchor_token_id out of vocab range");
    }
    const int target_nodes = std::min({max_nodes, DFlash2DraftTree::kMaxNodes, slots + 1});
    const int child_cap = std::clamp(max_children_per_node, 1, top_k);

    auto is_banned = [&](int32_t cid) -> bool {
        if (!banned_tokens || banned_tokens->empty()) return false;
        return std::find(banned_tokens->begin(), banned_tokens->end(), static_cast<int>(cid)) != banned_tokens->end();
    };

    out_tree.num_nodes = 1;
    out_tree.tokens[0] = anchor_token_id;
    out_tree.parent[0] = -1;
    out_tree.depth[0] = 0;
    out_tree.anc_mask[0] = 1u;
    out_tree.cum_logp[0] = 0.0f;
    out_tree.margins[0] = 0.0f;
    if (target_nodes == 1) return;

    alignas(32) float ctx_stack[512];
    DFlash2TreeScratch local_scratch;
    DFlash2TreeScratch& sc = scratch ? *scratch : local_scratch;
    float* ctx_vec = (rank <= 512)
        ? ctx_stack
        : (sc.ctx_heap.resize(static_cast<size_t>(rank)), sc.ctx_heap.data());
    auto& scores = sc.scores;
    auto& order = sc.order;
    auto& frontier = sc.frontier;
    scores.resize(static_cast<size_t>(top_k));
    order.resize(static_cast<size_t>(top_k));
    frontier.clear();
    const size_t want_frontier = static_cast<size_t>(target_nodes) * static_cast<size_t>(child_cap);
    if (frontier.capacity() < want_frontier) frontier.reserve(want_frontier);
    using FrontierCand = DFlash2TreeScratch::FrontierCand;

    auto expand_node = [&](int node_idx) {
        const int e = static_cast<int>(out_tree.depth[node_idx]);
        if (e >= slots) return;
        const int32_t prev_id = out_tree.tokens[node_idx];
        const float parent_logp = out_tree.cum_logp[node_idx];
        const int32_t* c_ids = cand_ids_host + static_cast<size_t>(e) * static_cast<size_t>(top_k);
        const float* u_vals = unary_vals_host + static_cast<size_t>(e) * static_cast<size_t>(top_k);

        for (int c = 0; c < top_k; ++c) {
            const int32_t cid = c_ids[c];
            if (cid < 0 || cid >= vocab_size) {
                throw std::out_of_range("dflash2_selector_tree_host: candidate_id out of vocab range");
            }
            prefetch_bf16_row(succ_codebook_host + static_cast<size_t>(cid) * static_cast<size_t>(rank), rank);
        }
        const bf16* pred_row = pred_codebook_host + static_cast<size_t>(prev_id) * static_cast<size_t>(rank);
        const bf16* h_row = proj_h_host + static_cast<size_t>(e) * static_cast<size_t>(rank);
        for (int r = 0; r < rank; ++r) {
            const bf16 prod = bf16(static_cast<float>(pred_row[r]) * static_cast<float>(h_row[r]));
            ctx_vec[static_cast<size_t>(r)] = static_cast<float>(prod);
        }

        float max_s = -std::numeric_limits<float>::infinity();
        int valid_cnt = 0;
        for (int c = 0; c < top_k; ++c) {
            const int32_t cid = c_ids[c];
            const bf16* succ_row = succ_codebook_host + static_cast<size_t>(cid) * static_cast<size_t>(rank);
            const float s = u_vals[c] + dot_f32_bf16_host(ctx_vec, succ_row, rank);
            scores[static_cast<size_t>(c)] = s;
            if (!is_banned(cid)) {
                order[static_cast<size_t>(valid_cnt++)] = c;
                if (s > max_s) max_s = s;
            }
        }
        if (valid_cnt == 0) {
            for (int c = 0; c < top_k; ++c) {
                order[static_cast<size_t>(c)] = c;
                if (scores[static_cast<size_t>(c)] > max_s) max_s = scores[static_cast<size_t>(c)];
            }
            valid_cnt = top_k;
        }
        double sum_exp = 0.0;
        for (int i = 0; i < valid_cnt; ++i) {
            sum_exp += std::exp(static_cast<double>(scores[static_cast<size_t>(order[static_cast<size_t>(i)])] - max_s));
        }
        const float log_z = max_s + static_cast<float>(std::log(sum_exp > 0.0 ? sum_exp : 1.0));

        const int keep = std::min(child_cap, valid_cnt);
        std::partial_sort(
            order.begin(), order.begin() + keep, order.begin() + valid_cnt,
            [&](int a, int b) {
                return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
            });
        const float top_margin = (valid_cnt >= 2)
            ? (scores[static_cast<size_t>(order[0])] - scores[static_cast<size_t>(order[1])])
            : 100.0f;
        for (int i = 0; i < keep; ++i) {
            const int c = order[static_cast<size_t>(i)];
            const float logp = scores[static_cast<size_t>(c)] - log_z;
            const float m = (i == 0) ? top_margin : 0.0f;
            frontier.push_back(FrontierCand{
                parent_logp + logp, m, c_ids[c],
                static_cast<int8_t>(node_idx), static_cast<int8_t>(e + 1)});
        }
    };

    expand_node(0);
    while (out_tree.num_nodes < target_nodes && !frontier.empty()) {
        size_t best_i = 0;
        for (size_t i = 1; i < frontier.size(); ++i) {
            if (frontier[i].cum_logp > frontier[best_i].cum_logp) {
                best_i = i;
            }
        }
        const FrontierCand chosen = frontier[best_i];
        frontier[best_i] = frontier.back();
        frontier.pop_back();

        const int nid = out_tree.num_nodes++;
        out_tree.tokens[nid] = chosen.token;
        out_tree.parent[nid] = chosen.parent;
        out_tree.depth[nid] = chosen.depth;
        out_tree.anc_mask[nid] = static_cast<uint16_t>(
            out_tree.anc_mask[chosen.parent] | (1u << nid));
        out_tree.cum_logp[nid] = chosen.cum_logp;
        out_tree.margins[nid] = chosen.margin;
        if (out_tree.num_nodes < target_nodes && chosen.depth < slots) {
            expand_node(nid);
        }
    }
}

void dflash2_selector_sample_host(
    const bf16* proj_h_host,
    const int32_t* cand_ids_host,
    const float* unary_vals_host,
    const bf16* pred_codebook_host,
    const bf16* succ_codebook_host,
    int slots,
    int top_k,
    int rank,
    int vocab_size,
    int anchor_token_id,
    float inv_temperature,
    int eff_top_k,
    float top_p,
    const std::vector<int>* banned_tokens,
    std::mt19937& rng,
    int32_t* out_tokens_host,
    int32_t* out_dist_ids_host,
    float* out_dist_probs_host,
    int* out_dist_counts_host,
    float* out_confidences_host) {
    if (slots <= 0 || top_k <= 0 || rank <= 0) return;
    auto is_banned = [&](int32_t cid) -> bool {
        if (!banned_tokens || banned_tokens->empty()) return false;
        return std::find(banned_tokens->begin(), banned_tokens->end(), static_cast<int>(cid)) != banned_tokens->end();
    };
    struct CandEntry {
        int32_t id;
        float score;
    };
    std::vector<float> ctx_vec(static_cast<size_t>(rank));
    std::vector<CandEntry> entries;
    entries.reserve(static_cast<size_t>(top_k));
    std::vector<CandEntry> all_entries;
    all_entries.reserve(static_cast<size_t>(top_k));
    std::vector<float> probs(static_cast<size_t>(top_k), 0.0f);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const int k_cap = std::clamp(eff_top_k > 0 ? eff_top_k : top_k, 1, top_k);
    const float clamped_top_p = std::clamp(top_p, 1e-6f, 1.0f);

    int32_t prev_id = anchor_token_id;
    for (int e = 0; e < slots; ++e) {
        if (prev_id < 0 || prev_id >= vocab_size) {
            throw std::out_of_range("dflash2_selector_sample_host: prev_id out of vocab range");
        }
        const bf16* pred_row = pred_codebook_host + static_cast<size_t>(prev_id) * static_cast<size_t>(rank);
        const bf16* h_row = proj_h_host + static_cast<size_t>(e) * static_cast<size_t>(rank);
        for (int r = 0; r < rank; ++r) {
            const bf16 prod = bf16(static_cast<float>(pred_row[r]) * static_cast<float>(h_row[r]));
            ctx_vec[static_cast<size_t>(r)] = static_cast<float>(prod);
        }

        entries.clear();
        all_entries.clear();
        const int32_t* c_ids = cand_ids_host + static_cast<size_t>(e) * static_cast<size_t>(top_k);
        const float* u_vals = unary_vals_host + static_cast<size_t>(e) * static_cast<size_t>(top_k);
        for (int c = 0; c < top_k; ++c) {
            const int32_t cid = c_ids[c];
            if (cid < 0 || cid >= vocab_size) {
                throw std::out_of_range("dflash2_selector_sample_host: candidate_id out of vocab range");
            }
            prefetch_bf16_row(succ_codebook_host + static_cast<size_t>(cid) * static_cast<size_t>(rank), rank);
        }
        for (int c = 0; c < top_k; ++c) {
            const int32_t cid = c_ids[c];
            const bf16* succ_row = succ_codebook_host + static_cast<size_t>(cid) * static_cast<size_t>(rank);
            const float dot = dot_f32_bf16_host(ctx_vec.data(), succ_row, rank);
            float score = u_vals[c] + dot;
            if (!std::isfinite(score)) score = -1e30f;
            all_entries.push_back({cid, score});
            if (!is_banned(cid)) {
                entries.push_back({cid, score});
            }
        }
        if (entries.empty()) {
            entries = all_entries;
        }
        std::sort(entries.begin(), entries.end(), [](const CandEntry& a, const CandEntry& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.id < b.id;
        });
        const int n_k = std::min(k_cap, static_cast<int>(entries.size()));
        const float max_s = entries[0].score;
        double sum_w = 0.0;
        for (int i = 0; i < n_k; ++i) {
            const double w = std::exp(static_cast<double>(entries[static_cast<size_t>(i)].score - max_s) *
                                      static_cast<double>(inv_temperature));
            probs[static_cast<size_t>(i)] = static_cast<float>(w);
            sum_w += w;
        }
        if (sum_w <= 0.0 || !std::isfinite(sum_w)) {
            for (int i = 0; i < n_k; ++i) probs[static_cast<size_t>(i)] = (i == 0) ? 1.0f : 0.0f;
        } else {
            const float inv_sum = static_cast<float>(1.0 / sum_w);
            for (int i = 0; i < n_k; ++i) probs[static_cast<size_t>(i)] *= inv_sum;
        }

        // Top-P nucleus truncation + renormalization
        int n_keep = 0;
        double keep_sum = 0.0;
        for (int i = 0; i < n_k; ++i) {
            keep_sum += static_cast<double>(probs[static_cast<size_t>(i)]);
            n_keep = i + 1;
            if (keep_sum >= static_cast<double>(clamped_top_p)) break;
        }
        if (n_keep < 1) n_keep = 1;
        if (keep_sum > 0.0 && std::isfinite(keep_sum)) {
            const float inv_keep = static_cast<float>(1.0 / keep_sum);
            for (int i = 0; i < n_keep; ++i) probs[static_cast<size_t>(i)] *= inv_keep;
        } else {
            probs[0] = 1.0f;
            n_keep = 1;
        }

        const float u = uniform(rng);
        int chosen_idx = n_keep - 1;
        float cdf = 0.0f;
        for (int i = 0; i < n_keep; ++i) {
            cdf += probs[static_cast<size_t>(i)];
            if (u <= cdf) {
                chosen_idx = i;
                break;
            }
        }
        const int32_t chosen_tok = entries[static_cast<size_t>(chosen_idx)].id;
        out_tokens_host[e] = chosen_tok;
        if (out_dist_counts_host) out_dist_counts_host[e] = n_keep;
        if (out_dist_ids_host && out_dist_probs_host) {
            int32_t* d_ids = out_dist_ids_host + static_cast<size_t>(e) * static_cast<size_t>(top_k);
            float* d_probs = out_dist_probs_host + static_cast<size_t>(e) * static_cast<size_t>(top_k);
            for (int i = 0; i < n_keep; ++i) {
                d_ids[i] = entries[static_cast<size_t>(i)].id;
                d_probs[i] = probs[static_cast<size_t>(i)];
            }
        }
        if (out_confidences_host) {
            out_confidences_host[e] = probs[static_cast<size_t>(chosen_idx)];
        }
        prev_id = chosen_tok;
    }
}

void dflash2_selector_greedy_device(
    Context& ctx,
    const bf16* proj_h_dev,
    const int32_t* cand_ids_dev,
    const float* unary_vals_dev,
    const bf16* pred_codebook_dev,
    const bf16* succ_codebook_dev,
    int slots,
    int top_k,
    int rank,
    int vocab_size,
    int anchor_token_id,
    int32_t* out_tokens_dev,
    float* out_margins_dev) {
    if (slots <= 0 || top_k <= 0 || rank <= 0) return;
    if (top_k > kTopkMaxK || rank > 512) {
        throw std::invalid_argument("dflash2_selector_greedy_device: top_k or rank exceeds limits");
    }
    constexpr int kWg = 256;
    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sm_ctx(sycl::range<1>(512), cgh);
        sycl::local_accessor<float, 1> sm_red(sycl::range<1>(kWg), cgh);
        sycl::local_accessor<int32_t, 1> sm_prev(sycl::range<1>(1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int lid = static_cast<int>(item.get_local_id(0));
                if (lid == 0) sm_prev[0] = anchor_token_id;
                item.barrier(sycl::access::fence_space::local_space);

                for (int e = 0; e < slots; ++e) {
                    const int32_t prev_id = sm_prev[0];
                    const bf16* pred_row = pred_codebook_dev + static_cast<size_t>(prev_id) * static_cast<size_t>(rank);
                    const bf16* h_row = proj_h_dev + static_cast<size_t>(e) * static_cast<size_t>(rank);
                    for (int r = lid; r < rank; r += kWg) {
                        const bf16 prod = bf16(static_cast<float>(pred_row[r]) * static_cast<float>(h_row[r]));
                        sm_ctx[r] = static_cast<float>(prod);
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    float best_score = -std::numeric_limits<float>::infinity();
                    float second_score = -std::numeric_limits<float>::infinity();
                    int32_t best_tok = 0;
                    const int32_t* c_ids = cand_ids_dev + static_cast<size_t>(e) * static_cast<size_t>(top_k);
                    const float* u_vals = unary_vals_dev + static_cast<size_t>(e) * static_cast<size_t>(top_k);

                    for (int c = 0; c < top_k; ++c) {
                        const int32_t cid = c_ids[c];
                        const bf16* succ_row = succ_codebook_dev + static_cast<size_t>(cid) * static_cast<size_t>(rank);
                        float part = 0.0f;
                        for (int r = lid; r < rank; r += kWg) {
                            part += sm_ctx[r] * static_cast<float>(succ_row[r]);
                        }
                        sm_red[lid] = part;
                        item.barrier(sycl::access::fence_space::local_space);
                        for (int stride = kWg / 2; stride > 0; stride >>= 1) {
                            if (lid < stride) sm_red[lid] += sm_red[lid + stride];
                            item.barrier(sycl::access::fence_space::local_space);
                        }
                        if (lid == 0) {
                            const float sc = u_vals[c] + sm_red[0];
                            if (sc > best_score) {
                                second_score = best_score;
                                best_score = sc;
                                best_tok = cid;
                            } else if (sc > second_score) {
                                second_score = sc;
                            }
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }
                    if (lid == 0) {
                        out_tokens_dev[e] = best_tok;
                        if (out_margins_dev) {
                            out_margins_dev[e] = (second_score > -1e30f) ? (best_score - second_score) : 100.0f;
                        }
                        sm_prev[0] = best_tok;
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
}


void dflash2_scatter_tap_bf16(
    Context& ctx,
    const bf16* src_hidden,
    bf16* dst_concat,
    int rows,
    int hidden_size,
    int num_taps,
    int tap_idx) {
    if (rows <= 0 || hidden_size <= 0 || tap_idx < 0 || tap_idx >= num_taps) return;
    if (((hidden_size & 7) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(src_hidden) |
          reinterpret_cast<std::uintptr_t>(dst_concat)) & 15u) == 0) {
        const int h8 = hidden_size >> 3;
        const size_t dst_stride8 = static_cast<size_t>(num_taps) * static_cast<size_t>(h8);
        const size_t tap_off8 = static_cast<size_t>(tap_idx) * static_cast<size_t>(h8);
        const size_t wg_c = 128;
        const size_t g_c = ((static_cast<size_t>(h8) + wg_c - 1) / wg_c) * wg_c;
        const auto* sv = reinterpret_cast<const sycl::vec<bf16, 8>*>(src_hidden);
        auto* dv = reinterpret_cast<sycl::vec<bf16, 8>*>(dst_concat);
        ctx.queue().parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows), g_c),
                              sycl::range<2>(1, wg_c)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t row = item.get_global_id(0);
                const size_t col8 = item.get_global_id(1);
                if (col8 >= static_cast<size_t>(h8)) return;
                dv[row * dst_stride8 + tap_off8 + col8] = sv[row * static_cast<size_t>(h8) + col8];
            });
        return;
    }
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(hidden_size);
    const size_t wg = 256;
    const size_t global = ((total + wg - 1) / wg) * wg;
    const size_t dst_stride = static_cast<size_t>(num_taps) * static_cast<size_t>(hidden_size);
    const size_t tap_off = static_cast<size_t>(tap_idx) * static_cast<size_t>(hidden_size);
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t idx = item.get_global_id(0);
                if (idx >= total) return;
                const size_t row = idx / static_cast<size_t>(hidden_size);
                const size_t col = idx % static_cast<size_t>(hidden_size);
                dst_concat[row * dst_stride + tap_off + col] = src_hidden[idx];
            });
    });
}

void dflash2_pack_pred_rows_bf16(
    Context& ctx,
    const bf16* src_hidden,
    bf16* dst_pred,
    int c,
    int block_size,
    int hidden_size,
    int out_prop) {
    const int max_prop = block_size - 1;
    const int prop = (out_prop > 0 && out_prop < max_prop) ? out_prop : max_prop;
    if (c <= 0 || prop <= 0 || hidden_size <= 0) return;
    const int h8 = hidden_size >> 3;
    const size_t wg_c = 128;
    const size_t g_c = ((static_cast<size_t>(h8) + wg_c - 1) / wg_c) * wg_c;
    const auto* sv = reinterpret_cast<const sycl::vec<bf16, 8>*>(src_hidden);
    auto* dv = reinterpret_cast<sycl::vec<bf16, 8>*>(dst_pred);
    ctx.queue().parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(c * prop), g_c),
                          sycl::range<2>(1, wg_c)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const int dst_r = static_cast<int>(item.get_global_id(0));
            const int col8 = static_cast<int>(item.get_global_id(1));
            if (col8 >= h8) return;
            const int s = dst_r / prop;
            const int j = dst_r - s * prop;
            const int src_r = s * block_size + 1 + j;
            dv[static_cast<size_t>(dst_r) * h8 + col8] = sv[static_cast<size_t>(src_r) * h8 + col8];
        });
}

} // namespace ops
