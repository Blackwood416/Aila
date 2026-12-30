#include "MuseGlimmerOps.hpp"

#include <aurex/ops.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <sycl/sycl.hpp>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace ops {

void muse_glimmer_qk_norm_rope_kv_write(Context& ctx,
                                        const Tensor& qkvg,
                                        Tensor& q_out,
                                        Tensor& gate_out,
                                        Tensor& k_cache,
                                        Tensor& v_cache,
                                        int seq_len,
                                        int start_pos,
                                        int kv_cap,
                                        int num_heads,
                                        int num_kv_heads,
                                        int head_dim,
                                        float rms_norm_eps,
                                        float qk_scale_factor,
                                        float rope_theta,
                                        bool is_sliding) {
    if (seq_len <= 0) return;
    if (head_dim <= 0 || (head_dim % 2) != 0 || head_dim > 256) {
        throw std::invalid_argument("muse_glimmer_qk_norm_rope_kv_write: invalid head_dim");
    }
    if (kv_cap <= 0 || num_heads <= 0 || num_kv_heads <= 0) {
        throw std::invalid_argument("muse_glimmer_qk_norm_rope_kv_write: invalid geometry");
    }
    if (!is_sliding && start_pos + seq_len > kv_cap) {
        throw std::out_of_range("muse_glimmer_qk_norm_rope_kv_write: full KV cache overflow");
    }

    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int qkvg_stride = q_dim + q_dim + kv_dim + kv_dim;
    const int half_dim = head_dim / 2;
    const bool use_rope = (rope_theta > 0.0f);
    const float inv_hd = 1.0f / static_cast<float>(head_dim);

    const bf16* src = static_cast<const bf16*>(qkvg.data());
    bf16* q_dst = static_cast<bf16*>(q_out.data());
    bf16* g_dst = static_cast<bf16*>(gate_out.data());
    bf16* kc_dst = static_cast<bf16*>(k_cache.data());
    bf16* vc_dst = static_cast<bf16*>(v_cache.data());

    // One sub-group (16 lanes) per (seq, head) for Q, K, V, and Gate copy.
    // Total units: seq_len * (num_heads + num_kv_heads) heads; gate & v piggyback cleanly.
    const int qk_heads_per_tok = num_heads + num_kv_heads;
    const size_t total_heads = static_cast<size_t>(seq_len) * static_cast<size_t>(qk_heads_per_tok);
    constexpr int kSg = 16;

    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(total_heads * kSg, kSg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSg)]] {
                const int gid = static_cast<int>(item.get_group(0));
                const int lane = static_cast<int>(item.get_local_id(0));
                const int s = gid / qk_heads_per_tok;
                const int h_local = gid - s * qk_heads_per_tok;
                const int pos = start_pos + s;
                const int slot = is_sliding ? (pos % kv_cap) : pos;

                const bf16* row = src + static_cast<size_t>(s) * static_cast<size_t>(qkvg_stride);

                if (h_local < num_heads) {
                    const int h = h_local;
                    const bf16* q_in = row + h * head_dim;
                    const bf16* g_in = row + q_dim + h * head_dim;
                    bf16* q_o = q_dst + static_cast<size_t>(s) * q_dim + h * head_dim;
                    bf16* g_o = g_dst + static_cast<size_t>(s) * q_dim + h * head_dim;

                    float local_sq = 0.0f;
                    for (int d = lane; d < head_dim; d += kSg) {
                        const float qv = static_cast<float>(q_in[d]);
                        local_sq += qv * qv;
                        g_o[d] = g_in[d];
                    }
                    const float sum_sq = sycl::reduce_over_group(item.get_sub_group(), local_sq, sycl::plus<float>());
                    const float scale = sycl::rsqrt(sum_sq * inv_hd + rms_norm_eps) * qk_scale_factor;

                    if (use_rope) {
                        for (int d = lane; d < half_dim; d += kSg) {
                            const float x0 = static_cast<float>(q_in[d]) * scale;
                            const float x1 = static_cast<float>(q_in[d + half_dim]) * scale;
                            const float freq = sycl::pow(rope_theta, -static_cast<float>(2 * d) * inv_hd);
                            const float ang = static_cast<float>(pos) * freq;
                            const float c = sycl::cos(ang);
                            const float sn = sycl::sin(ang);
                            // NEOX / half-split layout
                            q_o[d] = bf16(x0 * c - x1 * sn);
                            q_o[d + half_dim] = bf16(x0 * sn + x1 * c);
                        }
                    } else {
                        for (int d = lane; d < head_dim; d += kSg) {
                            q_o[d] = bf16(static_cast<float>(q_in[d]) * scale);
                        }
                    }
                } else {
                    const int hk = h_local - num_heads;
                    const bf16* k_in = row + 2 * q_dim + hk * head_dim;
                    const bf16* v_in = row + 2 * q_dim + kv_dim + hk * head_dim;
                    bf16* k_o = kc_dst + (static_cast<size_t>(hk) * kv_cap + slot) * head_dim;
                    bf16* v_o = vc_dst + (static_cast<size_t>(hk) * kv_cap + slot) * head_dim;

                    float local_sq = 0.0f;
                    for (int d = lane; d < head_dim; d += kSg) {
                        const float kv = static_cast<float>(k_in[d]);
                        local_sq += kv * kv;
                        v_o[d] = v_in[d];
                    }
                    const float sum_sq = sycl::reduce_over_group(item.get_sub_group(), local_sq, sycl::plus<float>());
                    const float scale = sycl::rsqrt(sum_sq * inv_hd + rms_norm_eps);

                    if (use_rope) {
                        for (int d = lane; d < half_dim; d += kSg) {
                            const float x0 = static_cast<float>(k_in[d]) * scale;
                            const float x1 = static_cast<float>(k_in[d + half_dim]) * scale;
                            const float freq = sycl::pow(rope_theta, -static_cast<float>(2 * d) * inv_hd);
                            const float ang = static_cast<float>(pos) * freq;
                            const float c = sycl::cos(ang);
                            const float sn = sycl::sin(ang);
                            k_o[d] = bf16(x0 * c - x1 * sn);
                            k_o[d + half_dim] = bf16(x0 * sn + x1 * c);
                        }
                    } else {
                        for (int d = lane; d < head_dim; d += kSg) {
                            k_o[d] = bf16(static_cast<float>(k_in[d]) * scale);
                        }
                    }
                }
            });
    });
}

void muse_glimmer_attention(Context& ctx,
                            const Tensor& q,
                            const Tensor& gate,
                            const Tensor& k_cache,
                            const Tensor& v_cache,
                            Tensor& out,
                            int seq_len,
                            int start_pos,
                            int kv_cap,
                            int num_heads,
                            int num_kv_heads,
                            int head_dim,
                            int sliding_window) {
    if (seq_len <= 0) return;
    if (head_dim != 128) {
        // Generic path supports head_dim up to 256, but validate divisibility by 16.
        if (head_dim <= 0 || head_dim > 256 || (head_dim % 16) != 0) {
            throw std::invalid_argument("muse_glimmer_attention: unsupported head_dim");
        }
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 || kv_cap <= 0) {
        throw std::invalid_argument("muse_glimmer_attention: invalid head/cache geometry");
    }

    const int q_dim = num_heads * head_dim;
    const int gqa_group = num_heads / num_kv_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool is_sliding = (sliding_window > 0);

    const bf16* q_ptr = static_cast<const bf16*>(q.data());
    const bf16* g_ptr = static_cast<const bf16*>(gate.data());
    const bf16* kc_ptr = static_cast<const bf16*>(k_cache.data());
    const bf16* vc_ptr = static_cast<const bf16*>(v_cache.data());
    bf16* o_ptr = static_cast<bf16*>(out.data());

    // Fast ESIMD XMX dpas<8,8> Split-K GQA FlashDecoding path (symmetric with L0 ctrl path).
    const bool aligned_64 = ((reinterpret_cast<uintptr_t>(k_cache.data()) & 63u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(v_cache.data()) & 63u) == 0);
    if (head_dim == 128 && seq_len <= 16 && (gqa_group % 4) == 0 && aligned_64) {
        auto q_v = aurex::TensorView::make_2d(const_cast<void*>(q.data()), seq_len, q_dim, aurex::DType::BF16);
        auto g_v = aurex::TensorView::make_2d(const_cast<void*>(gate.data()), seq_len, q_dim, aurex::DType::BF16);
        auto k_v = aurex::TensorView::make_3d(const_cast<void*>(k_cache.data()), num_kv_heads, kv_cap, head_dim, aurex::DType::BF16);
        auto v_v = aurex::TensorView::make_3d(const_cast<void*>(v_cache.data()), num_kv_heads, kv_cap, head_dim, aurex::DType::BF16);
        auto o_v = aurex::TensorView::make_2d(out.data(), seq_len, q_dim, aurex::DType::BF16);
        aurex::sdpa_gqa_splitk_bf16(
            ctx.aurex(), q_v, k_v, v_v, o_v,
            num_heads, num_kv_heads, seq_len, start_pos, /*kv_stride=*/kv_cap,
            /*scale=*/0.0f, /*sliding_window=*/sliding_window, /*gate=*/&g_v);
        return;
    }

    // Fast path specialized for head_dim == 128 fallback (non-multiple-of-4 GQA or unaligned K/V).
    if (head_dim == 128 && seq_len <= 16) {
        constexpr int kSg = 16;
        constexpr int kSgs = 8; // 128 threads/WG splitting KV positions across SGs
        constexpr int kWg = kSg * kSgs;
        const int total_qh = seq_len * num_heads;
        ctx.queue().submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> sm_m(sycl::range<1>(kSgs), cgh);
            sycl::local_accessor<float, 1> sm_l(sycl::range<1>(kSgs), cgh);
            sycl::local_accessor<float, 1> sm_o(sycl::range<1>(kSgs * 128), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(total_qh) * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSg)]] {
                    const int qh = static_cast<int>(item.get_group(0));
                    const int sg_id = static_cast<int>(item.get_local_id(0)) / kSg;
                    const int lane = static_cast<int>(item.get_local_id(0)) % kSg;
                    const int s = qh / num_heads;
                    const int h = qh - s * num_heads;
                    const int hk = h / gqa_group;
                    const int q_pos = start_pos + s;
                    const int t_begin = is_sliding ? std::max(0, q_pos - sliding_window + 1) : 0;
                    const int t_end = q_pos + 1;

                    const bf16* q_vec = q_ptr + static_cast<size_t>(s) * q_dim + h * 128;
                    float qr[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        qr[i] = static_cast<float>(q_vec[lane + i * kSg]) * attn_scale;
                    }

                    const bf16* k_head = kc_ptr + static_cast<size_t>(hk) * kv_cap * 128;
                    const bf16* v_head = vc_ptr + static_cast<size_t>(hk) * kv_cap * 128;

                    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    float m_cur = -1e30f;
                    float l_cur = 0.0f;

                    auto sg = item.get_sub_group();
                    for (int t = t_begin + sg_id; t < t_end; t += kSgs) {
                        const int slot = is_sliding ? (t % kv_cap) : t;
                        const bf16* k_vec = k_head + static_cast<size_t>(slot) * 128;
                        const bf16* v_vec = v_head + static_cast<size_t>(slot) * 128;
                        float dot_part = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            dot_part += qr[i] * static_cast<float>(k_vec[lane + i * kSg]);
                        }
                        const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>());
                        const float m_new = sycl::max(m_cur, score);
                        const float alpha = (l_cur > 0.0f) ? sycl::exp(m_cur - m_new) : 0.0f;
                        const float p = sycl::exp(score - m_new);
                        l_cur = l_cur * alpha + p;
                        m_cur = m_new;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[i] = acc[i] * alpha + p * static_cast<float>(v_vec[lane + i * kSg]);
                        }
                    }

                    if (lane == 0) {
                        sm_m[sg_id] = m_cur;
                        sm_l[sg_id] = l_cur;
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sm_o[sg_id * 128 + lane + i * kSg] = acc[i];
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        float m_glob = -1e30f;
                        for (int g = 0; g < kSgs; ++g) {
                            if (sm_l[g] > 0.0f && sm_m[g] > m_glob) m_glob = sm_m[g];
                        }
                        float l_glob = 0.0f;
                        float out_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        for (int g = 0; g < kSgs; ++g) {
                            if (sm_l[g] > 0.0f) {
                                const float w = sycl::exp(sm_m[g] - m_glob);
                                l_glob += sm_l[g] * w;
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    out_r[i] += sm_o[g * 128 + lane + i * kSg] * w;
                                }
                            }
                        }
                        const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
                        const bf16* g_vec = g_ptr + static_cast<size_t>(s) * q_dim + h * 128;
                        bf16* o_vec = o_ptr + static_cast<size_t>(s) * q_dim + h * 128;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int d = lane + i * kSg;
                            const float gv = static_cast<float>(g_vec[d]);
                            const float sig = 1.0f / (1.0f + sycl::exp(-gv));
                            o_vec[d] = bf16((out_r[i] * inv_l) * sig);
                        }
                    }
                });
        });
        return;
    }

    // Fast ESIMD XMX dpas<8, GTile> FlashAttention prefill path for head_dim == 128, GQA % 4 == 0.
    if (head_dim == 128 && seq_len > 16 && (gqa_group % 4) == 0) {
        auto q_v = aurex::TensorView::make_2d(const_cast<void*>(q.data()), seq_len, q_dim, aurex::DType::BF16);
        auto g_v = aurex::TensorView::make_2d(const_cast<void*>(gate.data()), seq_len, q_dim, aurex::DType::BF16);
        auto k_v = aurex::TensorView::make_3d(const_cast<void*>(k_cache.data()), num_kv_heads, kv_cap, head_dim, aurex::DType::BF16);
        auto v_v = aurex::TensorView::make_3d(const_cast<void*>(v_cache.data()), num_kv_heads, kv_cap, head_dim, aurex::DType::BF16);
        auto o_v = aurex::TensorView::make_2d(out.data(), seq_len, q_dim, aurex::DType::BF16);
        aurex::sdpa_prefill_bf16(
            ctx.aurex(), q_v, k_v, v_v, o_v,
            num_heads, num_kv_heads, seq_len, start_pos + seq_len,
            /*causal=*/true, start_pos, /*kv_stride=*/kv_cap,
            /*scale=*/0.0f, /*sliding_window=*/sliding_window, /*gate=*/&g_v);
        return;
    }

    // Prefill / generic path: 1 sub-group (16 lanes) per (s, head) — massive parallelism
    // when seq_len > 16 (e.g., 512 * 32 = 16,384 sub-groups on A770!).
    constexpr int kSg = 16;
    const size_t total_qh = static_cast<size_t>(seq_len) * static_cast<size_t>(num_heads);
    const int d_iters = head_dim / kSg;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(total_qh * kSg, kSg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSg)]] {
                const int qh = static_cast<int>(item.get_group(0));
                const int lane = static_cast<int>(item.get_local_id(0));
                const int s = qh / num_heads;
                const int h = qh - s * num_heads;
                const int hk = h / gqa_group;
                const int q_pos = start_pos + s;
                const int t_begin = is_sliding ? std::max(0, q_pos - sliding_window + 1) : 0;
                const int t_end = q_pos + 1;

                const bf16* q_vec = q_ptr + static_cast<size_t>(s) * q_dim + h * head_dim;
                float qr[16];
                float acc[16];
                for (int i = 0; i < d_iters; ++i) {
                    qr[i] = static_cast<float>(q_vec[lane + i * kSg]) * attn_scale;
                    acc[i] = 0.0f;
                }

                const bf16* k_head = kc_ptr + static_cast<size_t>(hk) * kv_cap * head_dim;
                const bf16* v_head = vc_ptr + static_cast<size_t>(hk) * kv_cap * head_dim;

                float m_cur = -1e30f;
                float l_cur = 0.0f;
                auto sg = item.get_sub_group();
                for (int t = t_begin; t < t_end; ++t) {
                    const int slot = is_sliding ? (t % kv_cap) : t;
                    const bf16* k_vec = k_head + static_cast<size_t>(slot) * head_dim;
                    const bf16* v_vec = v_head + static_cast<size_t>(slot) * head_dim;
                    float dot_part = 0.0f;
                    for (int i = 0; i < d_iters; ++i) {
                        dot_part += qr[i] * static_cast<float>(k_vec[lane + i * kSg]);
                    }
                    const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>());
                    const float m_new = sycl::max(m_cur, score);
                    const float alpha = (l_cur > 0.0f) ? sycl::exp(m_cur - m_new) : 0.0f;
                    const float p = sycl::exp(score - m_new);
                    l_cur = l_cur * alpha + p;
                    m_cur = m_new;
                    for (int i = 0; i < d_iters; ++i) {
                        acc[i] = acc[i] * alpha + p * static_cast<float>(v_vec[lane + i * kSg]);
                    }
                }
                const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
                const bf16* g_vec = g_ptr + static_cast<size_t>(s) * q_dim + h * head_dim;
                bf16* o_vec = o_ptr + static_cast<size_t>(s) * q_dim + h * head_dim;
                for (int i = 0; i < d_iters; ++i) {
                    const int d = lane + i * kSg;
                    const float gv = static_cast<float>(g_vec[d]);
                    const float sig = 1.0f / (1.0f + sycl::exp(-gv));
                    o_vec[d] = bf16((acc[i] * inv_l) * sig);
                }
            });
    });
}

void muse_glimmer_scale_softcap_bf16(Context& ctx,
                                     Tensor& logits_bf16,
                                     float output_multiplier,
                                     float softcap,
                                     int n) {
    if (n <= 0) return;
    if (output_multiplier == 1.0f && softcap <= 0.0f) return;
    bf16* ptr = static_cast<bf16*>(logits_bf16.data());
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool use_cap = (softcap > 0.0f);
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            float x = static_cast<float>(ptr[i]) * output_multiplier;
            if (use_cap) {
                x = sycl::tanh(x * inv_cap) * softcap;
            }
            ptr[i] = bf16(x);
        });
    });
}

} // namespace ops
