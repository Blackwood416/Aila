#include "MistralLarge5Ops.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ops {

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + sycl::exp(-x));
}

inline float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return sycl::exp(x);
    return sycl::log1p(sycl::exp(x));
}

inline float tanh_safe_f32(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return -1.0f;
    const float ax = sycl::fabs(x);
    const float e = sycl::exp(-2.0f * ax);
    const float t = (1.0f - e) / (1.0f + e);
    return (x >= 0.0f) ? t : -t;
}

} // namespace

void wide_residual_init(Context& ctx,
                        const Tensor& embed_bf16,
                        Tensor& streams_bf16,
                        int tokens,
                        int num_streams,
                        int hidden) {
    if (tokens <= 0 || num_streams <= 0 || hidden <= 0) return;
    const auto* src = embed_bf16.data_as<bf16>();
    auto* dst = streams_bf16.data_as<bf16>();
    const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(num_streams) * static_cast<size_t>(hidden);
    const size_t wg = 256;
    const size_t global = ((total + wg - 1) / wg) * wg;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = static_cast<size_t>(it.get_global_linear_id());
            if (idx >= total) return;
            const size_t sh = static_cast<size_t>(num_streams) * static_cast<size_t>(hidden);
            const size_t t = idx / sh;
            const size_t d = idx % static_cast<size_t>(hidden);
            dst[idx] = src[t * static_cast<size_t>(hidden) + d];
        });
}

void wide_read_rms_norm(Context& ctx,
                        const Tensor& streams_bf16,
                        const Tensor& read_logit_bf16,
                        const Tensor& norm_w_bf16,
                        Tensor& out_bf16,
                        int tokens,
                        int num_streams,
                        int hidden,
                        float eps) {
    if (tokens <= 0 || num_streams <= 0 || hidden <= 0) return;
    if (num_streams > 8) {
        throw std::invalid_argument("wide_read_rms_norm supports num_streams <= 8");
    }
    const auto* st = streams_bf16.data_as<bf16>();
    const auto* rl = read_logit_bf16.data_as<bf16>();
    const auto* nw = norm_w_bf16.data_as<bf16>();
    auto* out = out_bf16.data_as<bf16>();

    constexpr int kWg = 256;
    constexpr int kSgs = kWg / 16;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(tokens) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
                const int t = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                auto sg = it.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                float factors[8];
                for (int s = 0; s < num_streams; ++s) {
                    const bf16 f_b = bf16(sigmoid_f32(static_cast<float>(rl[s])));
                    factors[s] = static_cast<float>(f_b);
                }
                const bf16* row_st = st + static_cast<size_t>(t) * num_streams * hidden;
                bf16* row_out = out + static_cast<size_t>(t) * hidden;

                float sum_sq = 0.0f;
                for (int d = lid; d < hidden; d += kWg) {
                    float acc = 0.0f;
                    for (int s = 0; s < num_streams; ++s) {
                        acc += static_cast<float>(row_st[s * hidden + d]) * factors[s];
                    }
                    const bf16 mix_b = bf16(acc);
                    row_out[d] = mix_b;
                    const float m = static_cast<float>(mix_b);
                    sum_sq += m * m;
                }
                const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
                if (lane == 0) smem[sg_id] = sg_sum;
                it.barrier(sycl::access::fence_space::local_space);

                float total_sq = 0.0f;
                if (sg_id == 0) {
                    const float v = (lane < kSgs) ? smem[lane] : 0.0f;
                    total_sq = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                    if (lane == 0) smem[0] = sycl::rsqrt(total_sq / static_cast<float>(hidden) + eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float inv = smem[0];
                for (int d = lid; d < hidden; d += kWg) {
                    const float m = static_cast<float>(row_out[d]);
                    const float w = static_cast<float>(nw[d]);
                    row_out[d] = bf16(m * inv * w);
                }
            });
    });
}

void wide_write_inplace(Context& ctx,
                        Tensor& streams_bf16,
                        const Tensor& upd_bf16,
                        const Tensor& write_logit_bf16,
                        const Tensor& ret_logit_bf16,
                        int tokens,
                        int num_streams,
                        int hidden,
                        float max_forget) {
    if (tokens <= 0 || num_streams <= 0 || hidden <= 0) return;
    auto* st = streams_bf16.data_as<bf16>();
    const auto* upd = upd_bf16.data_as<bf16>();
    const auto* wl = write_logit_bf16.data_as<bf16>();
    const auto* rl = ret_logit_bf16.data_as<bf16>();
    const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(num_streams) * static_cast<size_t>(hidden);
    const size_t wg = 256;
    const size_t global = ((total + wg - 1) / wg) * wg;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = static_cast<size_t>(it.get_global_linear_id());
            if (idx >= total) return;
            const size_t sh = static_cast<size_t>(num_streams) * static_cast<size_t>(hidden);
            const size_t t = idx / sh;
            const size_t rem = idx - t * sh;
            const int s = static_cast<int>(rem / static_cast<size_t>(hidden));
            const size_t d = rem - static_cast<size_t>(s) * static_cast<size_t>(hidden);
            const float w = 2.0f * sigmoid_f32(static_cast<float>(wl[s]));
            const float ret = 1.0f - max_forget * sigmoid_f32(-static_cast<float>(rl[s]));
            const float cur = static_cast<float>(st[idx]);
            const float u = static_cast<float>(upd[t * static_cast<size_t>(hidden) + d]);
            st[idx] = bf16(cur * ret + u * w);
        });
}

void clamped_relu2_bf16(Context& ctx,
                        const Tensor& x_bf16,
                        Tensor& out_bf16,
                        int64_t numel,
                        float clamp_scale) {
    if (numel <= 0) return;
    const auto* src = x_bf16.data_as<bf16>();
    auto* dst = out_bf16.data_as<bf16>();
    const size_t wg = 256;
    const size_t global = ((static_cast<size_t>(numel) + wg - 1) / wg) * wg;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
            if (idx >= numel) return;
            const float xf = static_cast<float>(src[idx]);
            if (!(xf > 0.0f)) {
                dst[idx] = bf16(0.0f);
                return;
            }
            const bf16 c = bf16(clamp_scale * tanh_safe_f32(xf / clamp_scale));
            const float r = static_cast<float>(c);
            dst[idx] = (r > 0.0f) ? bf16(r * r) : bf16(0.0f);
        });
}

void gdp_conv1d_silu(Context& ctx,
                     const Tensor& x_bf16,
                     const Tensor& w_bf16,
                     Tensor& state_bf16,
                     Tensor& out_bf16,
                     int tokens,
                     int C,
                     int K) {
    if (tokens <= 0 || C <= 0 || K <= 1) return;
    if (K > 8) {
        throw std::invalid_argument("gdp_conv1d_silu supports K <= 8");
    }
    const auto* x = x_bf16.data_as<bf16>();
    const auto* w = w_bf16.data_as<bf16>();
    auto* st = state_bf16.data_as<bf16>();
    auto* out = out_bf16.data_as<bf16>();
    const size_t wg = 256;
    const size_t global = ((static_cast<size_t>(C) + wg - 1) / wg) * wg;
    // One work-item per channel processes all tokens sequentially in registers/state
    // to safely read prior state and update state in-place without extra buffer!
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int c = static_cast<int>(it.get_global_linear_id());
            if (c >= C) return;
            const int hist = K - 1;
            float ring[8];
            float wt[8];
            for (int j = 0; j < hist; ++j) {
                ring[j] = static_cast<float>(st[static_cast<size_t>(j) * C + c]);
            }
            for (int j = 0; j < K; ++j) {
                wt[j] = static_cast<float>(w[static_cast<size_t>(c) * K + j]);
            }
            for (int t = 0; t < tokens; ++t) {
                const float xt = static_cast<float>(x[static_cast<size_t>(t) * C + c]);
                float acc = 0.0f;
                for (int j = 0; j < hist; ++j) {
                    acc += ring[j] * wt[j];
                }
                acc += xt * wt[hist];
                out[static_cast<size_t>(t) * C + c] = bf16(silu_f32(acc));
                for (int j = 0; j < hist - 1; ++j) ring[j] = ring[j + 1];
                ring[hist - 1] = xt;
            }
            for (int j = 0; j < hist; ++j) {
                st[static_cast<size_t>(j) * C + c] = bf16(ring[j]);
            }
        });
}

void gdp_householder_scan(Context& ctx,
                          const Tensor& q_c,
                          const Tensor& k_c,
                          const Tensor& v_c,
                          const Tensor& decay,
                          const Tensor& beta_raw,
                          const Tensor& A_log,
                          const Tensor& dt_bias,
                          Tensor& ssm_state_f32,
                          Tensor& out_bf16,
                          int tokens,
                          int H,
                          int nh,
                          int kd,
                          int vd,
                          bool has_decay_lb,
                          float decay_lb) {
    if (tokens <= 0 || H <= 0 || nh <= 0 || kd <= 0 || vd <= 0) return;
    if ((kd % 16) != 0 || kd > 256 || nh > 8) {
        throw std::invalid_argument("gdp_householder_scan: requires kd % 16 == 0, kd <= 256, nh <= 8");
    }
    const auto* qp = q_c.data_as<bf16>();
    const auto* kp = k_c.data_as<bf16>();
    const auto* vp = v_c.data_as<bf16>();
    const auto* ap = A_log.data_as<bf16>();
    const auto* dtp = dt_bias.data_as<bf16>();
    auto* state = ssm_state_f32.data_as<float>();
    auto* out = out_bf16.data_as<bf16>();
    const bool decay_f32 = (decay.dtype() == aila::DType::f32);
    const bool beta_f32 = (beta_raw.dtype() == aila::DType::f32);
    const void* decay_ptr = decay.data();
    const void* beta_ptr = beta_raw.data();

    const int q_stride = H * kd;
    const int k_stride = H * nh * kd;
    const int v_stride = H * nh * vd;
    const int o_stride = H * vd;
    const int kd_per_lane = kd / 16;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(kd));

    // One subgroup (16 lanes) per (head h, v_row v). Total subgroups = H * vd.
    // For Nano: H=24, vd=64 -> 1536 subgroups, each lane holds 8 FP32 elements of S[h, v, :].
    constexpr int kSgsPerWg = 8;
    constexpr int kWg = kSgsPerWg * 16;
    const size_t total_sgs = static_cast<size_t>(H) * static_cast<size_t>(vd);
    const size_t num_wgs = (total_sgs + kSgsPerWg - 1) / kSgsPerWg;

    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int sg_global = static_cast<int>(it.get_group(0)) * kSgsPerWg +
                                  static_cast<int>(sg.get_group_linear_id());
            if (sg_global >= H * vd) return;
            const int h = sg_global / vd;
            const int v_idx = sg_global - h * vd;
            const int lane = static_cast<int>(sg.get_local_linear_id());

            float s_reg[16];
            float* s_row = state + (static_cast<size_t>(h) * vd + v_idx) * kd;
            for (int j = 0; j < kd_per_lane; ++j) {
                s_reg[j] = s_row[j * 16 + lane];
            }

            const float neg_exp_a = -sycl::exp(static_cast<float>(ap[h]));
            const float dtb = static_cast<float>(dtp[h]);

            for (int t = 0; t < tokens; ++t) {
                const float dec_val = decay_f32
                    ? static_cast<const float*>(decay_ptr)[static_cast<size_t>(t) * H + h]
                    : static_cast<float>(static_cast<const bf16*>(decay_ptr)[static_cast<size_t>(t) * H + h]);
                float g = neg_exp_a * softplus_f32(dec_val + dtb);
                if (has_decay_lb && g < decay_lb) g = decay_lb;
                const float exp_g = sycl::exp(g);
                for (int j = 0; j < kd_per_lane; ++j) s_reg[j] *= exp_g;

                for (int u = 0; u < nh; ++u) {
                    const bf16* ku_ptr = kp + static_cast<size_t>(t) * k_stride +
                                         (static_cast<size_t>(h) * nh + u) * kd;
                    float k_reg[16];
                    float k_sq = 0.0f;
                    for (int j = 0; j < kd_per_lane; ++j) {
                        const float kv = static_cast<float>(ku_ptr[j * 16 + lane]);
                        k_reg[j] = kv;
                        k_sq += kv * kv;
                    }
                    const float k_norm_sq = sycl::reduce_over_group(sg, k_sq, sycl::plus<float>());
                    const float k_inv = sycl::rsqrt(k_norm_sq + 1e-12f);

                    float pred_part = 0.0f;
                    for (int j = 0; j < kd_per_lane; ++j) {
                        k_reg[j] *= k_inv;
                        pred_part += s_reg[j] * k_reg[j];
                    }
                    const float pred = sycl::reduce_over_group(sg, pred_part, sycl::plus<float>());

                    const bf16* vu_ptr = vp + static_cast<size_t>(t) * v_stride +
                                         (static_cast<size_t>(h) * nh + u) * vd;
                    const float vu = static_cast<float>(vu_ptr[v_idx]);
                    const size_t bi = (static_cast<size_t>(t) * H + h) * nh + u;
                    const float br = beta_f32
                        ? static_cast<const float*>(beta_ptr)[bi]
                        : static_cast<float>(static_cast<const bf16*>(beta_ptr)[bi]);
                    const float delta = (vu - pred) * sigmoid_f32(br);
                    for (int j = 0; j < kd_per_lane; ++j) {
                        s_reg[j] += delta * k_reg[j];
                    }
                }

                const bf16* q_ptr = qp + static_cast<size_t>(t) * q_stride + static_cast<size_t>(h) * kd;
                float q_reg[16];
                float q_sq = 0.0f;
                for (int j = 0; j < kd_per_lane; ++j) {
                    const float qv = static_cast<float>(q_ptr[j * 16 + lane]);
                    q_reg[j] = qv;
                    q_sq += qv * qv;
                }
                const float q_inv = sycl::rsqrt(sycl::reduce_over_group(sg, q_sq, sycl::plus<float>()) + 1e-12f);
                float o_part = 0.0f;
                for (int j = 0; j < kd_per_lane; ++j) {
                    o_part += s_reg[j] * (q_reg[j] * q_inv);
                }
                const float o_val = sycl::reduce_over_group(sg, o_part, sycl::plus<float>()) * q_scale;
                if (lane == 0) {
                    out[static_cast<size_t>(t) * o_stride + static_cast<size_t>(h) * vd + v_idx] = bf16(o_val);
                }
            }

            for (int j = 0; j < kd_per_lane; ++j) {
                s_row[j * 16 + lane] = s_reg[j];
            }
        });
}

void rms_norm_gated_group_bf16(Context& ctx,
                               const Tensor& o_bf16,
                               const Tensor& gate_bf16,
                               const Tensor& weight_bf16,
                               Tensor& out_bf16,
                               int tokens,
                               int H,
                               int vd,
                               float eps) {
    if (tokens <= 0 || H <= 0 || vd <= 0) return;
    const auto* op = o_bf16.data_as<bf16>();
    const auto* gp = gate_bf16.data_as<bf16>();
    const auto* wp = weight_bf16.data_as<bf16>();
    auto* out = out_bf16.data_as<bf16>();
    const int o_dim = H * vd;

    constexpr int kSgsPerWg = 8;
    constexpr int kWg = kSgsPerWg * 16;
    const size_t total_groups = static_cast<size_t>(tokens) * static_cast<size_t>(H);
    const size_t num_wgs = (total_groups + kSgsPerWg - 1) / kSgsPerWg;

    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const size_t gid = static_cast<size_t>(it.get_group(0)) * kSgsPerWg +
                               static_cast<size_t>(sg.get_group_linear_id());
            if (gid >= total_groups) return;
            const int t = static_cast<int>(gid / static_cast<size_t>(H));
            const int h = static_cast<int>(gid - static_cast<size_t>(t) * static_cast<size_t>(H));
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const size_t base = static_cast<size_t>(t) * o_dim + static_cast<size_t>(h) * vd;
            const size_t w_base = static_cast<size_t>(h) * vd;

            float sum_sq = 0.0f;
            for (int i = lane; i < vd; i += 16) {
                const float xf = static_cast<float>(op[base + i]) * silu_f32(static_cast<float>(gp[base + i]));
                sum_sq += xf * xf;
            }
            const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>()) /
                                          static_cast<float>(vd) + eps);
            for (int i = lane; i < vd; i += 16) {
                const float xf = static_cast<float>(op[base + i]) * silu_f32(static_cast<float>(gp[base + i]));
                out[base + i] = bf16(xf * inv * static_cast<float>(wp[w_base + i]));
            }
        });
}

void layer_norm_bf16(Context& ctx,
                     const Tensor& x_bf16,
                     const Tensor& weight_bf16,
                     const Tensor& bias_bf16,
                     Tensor& out_bf16,
                     int tokens,
                     int dim,
                     float eps) {
    if (tokens <= 0 || dim <= 0) return;
    const auto* xp = x_bf16.data_as<bf16>();
    const auto* wp = weight_bf16.data_as<bf16>();
    const auto* bp = bias_bf16.data_as<bf16>();
    auto* out = out_bf16.data_as<bf16>();

    constexpr int kWg = 256;
    constexpr int kSgs = kWg / 16;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(tokens) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2 * kSgs]>(it.get_group());
                const int t = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                auto sg = it.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const bf16* x_row = xp + static_cast<size_t>(t) * dim;
                bf16* o_row = out + static_cast<size_t>(t) * dim;

                float s1 = 0.0f;
                for (int d = lid; d < dim; d += kWg) s1 += static_cast<float>(x_row[d]);
                const float sg_s1 = sycl::reduce_over_group(sg, s1, sycl::plus<float>());
                if (lane == 0) smem[sg_id] = sg_s1;
                it.barrier(sycl::access::fence_space::local_space);
                if (sg_id == 0) {
                    const float tot = sycl::reduce_over_group(sg, (lane < kSgs) ? smem[lane] : 0.0f, sycl::plus<float>());
                    if (lane == 0) smem[0] = tot / static_cast<float>(dim);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float mean = smem[0];

                float s2 = 0.0f;
                for (int d = lid; d < dim; d += kWg) {
                    const float diff = static_cast<float>(x_row[d]) - mean;
                    s2 += diff * diff;
                }
                const float sg_s2 = sycl::reduce_over_group(sg, s2, sycl::plus<float>());
                if (lane == 0) smem[kSgs + sg_id] = sg_s2;
                it.barrier(sycl::access::fence_space::local_space);
                if (sg_id == 0) {
                    const float tot = sycl::reduce_over_group(sg, (lane < kSgs) ? smem[kSgs + lane] : 0.0f, sycl::plus<float>());
                    if (lane == 0) smem[kSgs] = sycl::rsqrt(tot / static_cast<float>(dim) + eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float inv = smem[kSgs];
                for (int d = lid; d < dim; d += kWg) {
                    const float v = (static_cast<float>(x_row[d]) - mean) * inv;
                    o_row[d] = bf16(v * static_cast<float>(wp[d]) + static_cast<float>(bp[d]));
                }
            });
    });
}

void dsa_indexer_cache_and_topk(Context& ctx,
                                const Tensor& q_idx_bf16,
                                const Tensor& k_idx_bf16,
                                const Tensor& weights_idx_f32,
                                Tensor& k_cache_bf16,
                                Tensor& topk_indices_i32,
                                int kv_pos,
                                int tokens,
                                int n_heads,
                                int head_dim,
                                int max_seq_len,
                                int index_topk) {
    if (tokens <= 0 || head_dim <= 0) return;
    if (kv_pos + tokens > max_seq_len) {
        throw std::out_of_range("dsa_indexer_cache_and_topk: kv_pos + tokens > max_seq_len");
    }
    const auto* k_new = k_idx_bf16.data_as<bf16>();
    auto* k_cache = k_cache_bf16.data_as<bf16>();
    const size_t copy_elems = static_cast<size_t>(tokens) * static_cast<size_t>(head_dim);
    ctx.queue().memcpy(k_cache + static_cast<size_t>(kv_pos) * head_dim,
                       k_new, copy_elems * sizeof(bf16));

    // Only run top-k scoring once causal history exceeds index_topk.
    if (kv_pos + tokens <= index_topk) return;

    const auto* q_ptr = q_idx_bf16.data_as<bf16>();
    const auto* w_ptr = weights_idx_f32.data_as<float>();
    auto* idx_out = topk_indices_i32.data_as<int32_t>();
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(head_dim) * static_cast<float>(n_heads));

    // Exact host-assisted selection for rare S > index_topk calls keeps kernel complexity tiny
    // and guarantees 100% deterministic top-k indices. (For S <= index_topk this never runs.)
    Tensor scores_dev = Tensor::allocate(ctx, {tokens, kv_pos + tokens}, aila::DType::f32);
    auto* scores_ptr = scores_dev.data_as<float>();
    const int seq_total = kv_pos + tokens;
    const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(seq_total);
    const size_t wg = 256;
    const size_t num_wgs = (total + wg - 1) / wg;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * wg), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t gid = static_cast<size_t>(it.get_global_linear_id());
            if (gid >= total) return;
            const int t = static_cast<int>(gid / static_cast<size_t>(seq_total));
            const int s = static_cast<int>(gid - static_cast<size_t>(t) * static_cast<size_t>(seq_total));
            if (s > kv_pos + t) {
                scores_ptr[gid] = -1e30f;
                return;
            }
            const bf16* ks = k_cache + static_cast<size_t>(s) * head_dim;
            float acc = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                const bf16* qh = q_ptr + (static_cast<size_t>(t) * n_heads + h) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<float>(qh[d]) * static_cast<float>(ks[d]);
                }
                if (dot > 0.0f) {
                    acc += dot * w_ptr[static_cast<size_t>(t) * n_heads + h] * w_scale;
                }
            }
            scores_ptr[gid] = acc;
        });

    std::vector<float> scores_h(total);
    ctx.memcpy_d2h(scores_h.data(), scores_ptr, total * sizeof(float));
    std::vector<int32_t> topk_h(static_cast<size_t>(tokens) * static_cast<size_t>(index_topk), -1);
    std::vector<int32_t> order;
    for (int t = 0; t < tokens; ++t) {
        const int valid = kv_pos + t + 1;
        int32_t* dst = topk_h.data() + static_cast<size_t>(t) * index_topk;
        if (valid <= index_topk) {
            for (int s = 0; s < valid; ++s) dst[s] = s;
        } else {
            order.resize(static_cast<size_t>(valid));
            for (int s = 0; s < valid; ++s) order[s] = s;
            const float* row = scores_h.data() + static_cast<size_t>(t) * seq_total;
            std::partial_sort(order.begin(), order.begin() + index_topk, order.end(),
                              [&](int32_t a, int32_t b) {
                                  return (row[a] != row[b]) ? (row[a] > row[b]) : (a < b);
                              });
            std::copy(order.begin(), order.begin() + index_topk, dst);
        }
    }
    ctx.memcpy_h2d(idx_out, topk_h.data(), topk_h.size() * sizeof(int32_t));
}

void dsa_nope_mqa_attention(Context& ctx,
                            const Tensor& q_bf16,
                            const Tensor& k_new_bf16,
                            const Tensor& v_new_bf16,
                            Tensor& k_cache_bf16,
                            Tensor& v_cache_bf16,
                            Tensor& out_bf16,
                            int kv_pos,
                            int tokens,
                            int nh,
                            int nkv,
                            int hd,
                            int max_seq_len,
                            const Tensor* topk_indices_i32,
                            int index_topk) {
    if (tokens <= 0 || nh <= 0 || nkv <= 0 || hd <= 0) return;
    if (kv_pos + tokens > max_seq_len) {
        throw std::out_of_range("dsa_nope_mqa_attention: kv_pos + tokens > max_seq_len");
    }
    const auto* qp = q_bf16.data_as<bf16>();
    const auto* kn = k_new_bf16.data_as<bf16>();
    const auto* vn = v_new_bf16.data_as<bf16>();
    auto* kc = k_cache_bf16.data_as<bf16>();
    auto* vc = v_cache_bf16.data_as<bf16>();
    auto* out = out_bf16.data_as<bf16>();

    // 1. Write K/V into [nkv, max_seq_len, hd] cache at kv_pos
    {
        const size_t total = static_cast<size_t>(tokens) * nkv * hd;
        const size_t wg = 256;
        const size_t global = ((total + wg - 1) / wg) * wg;
        ctx.queue().parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const size_t gid = static_cast<size_t>(it.get_global_linear_id());
                if (gid >= total) return;
                const int d = static_cast<int>(gid % hd);
                const size_t tmp = gid / hd;
                const int kh = static_cast<int>(tmp % nkv);
                const int t = static_cast<int>(tmp / nkv);
                const size_t dst_idx = (static_cast<size_t>(kh) * max_seq_len + (kv_pos + t)) * hd + d;
                kc[dst_idx] = kn[gid];
                vc[dst_idx] = vn[gid];
            });
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int heads_per_kv = nh / nkv;
    const bool use_sparse = (topk_indices_i32 != nullptr) && (kv_pos + tokens > index_topk);
    const int32_t* topk_ptr = use_sparse ? topk_indices_i32->data_as<int32_t>() : nullptr;

    // 2. Decode split-K (tokens == 1, dense, head_dim <= 256)
    if (tokens == 1 && !use_sparse && hd <= 256 && (hd % 16) == 0) {
        const int kv_len = kv_pos + 1;
        constexpr int kSgs = 8;
        constexpr int kWg = kSgs * 16;
        const int d_per_lane = hd / 16;
        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(nh) * kWg), sycl::range<1>(kWg)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    auto& smem_m = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
                    auto& smem_l = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
                    auto& smem_o = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs * 256]>(it.get_group());
                    const int h = static_cast<int>(it.get_group(0));
                    const int kh = h / heads_per_kv;
                    auto sg = it.get_sub_group();
                    const int sg_id = static_cast<int>(sg.get_group_linear_id());
                    const int lane = static_cast<int>(sg.get_local_linear_id());

                    const bf16* q_row = qp + static_cast<size_t>(h) * hd;
                    float q_reg[16];
                    float o_reg[16];
                    for (int j = 0; j < d_per_lane; ++j) {
                        q_reg[j] = static_cast<float>(q_row[j * 16 + lane]) * scale;
                        o_reg[j] = 0.0f;
                    }
                    float m_i = -1e30f;
                    float l_i = 0.0f;
                    const bf16* k_base = kc + static_cast<size_t>(kh) * max_seq_len * hd;
                    const bf16* v_base = vc + static_cast<size_t>(kh) * max_seq_len * hd;

                    for (int s = sg_id; s < kv_len; s += kSgs) {
                        const bf16* k_row = k_base + static_cast<size_t>(s) * hd;
                        const bf16* v_row = v_base + static_cast<size_t>(s) * hd;
                        float dot_part = 0.0f;
                        for (int j = 0; j < d_per_lane; ++j) {
                            dot_part += q_reg[j] * static_cast<float>(k_row[j * 16 + lane]);
                        }
                        const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>());
                        const float m_new = sycl::fmax(m_i, score);
                        const float alpha = (l_i == 0.0f) ? 0.0f : sycl::exp(m_i - m_new);
                        const float p = sycl::exp(score - m_new);
                        l_i = l_i * alpha + p;
                        for (int j = 0; j < d_per_lane; ++j) {
                            o_reg[j] = o_reg[j] * alpha + p * static_cast<float>(v_row[j * 16 + lane]);
                        }
                        m_i = m_new;
                    }
                    if (lane == 0) {
                        smem_m[sg_id] = m_i;
                        smem_l[sg_id] = l_i;
                    }
                    for (int j = 0; j < d_per_lane; ++j) {
                        smem_o[sg_id * 256 + j * 16 + lane] = o_reg[j];
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        float m_tot = -1e30f;
                        for (int u = 0; u < kSgs; ++u) {
                            if (smem_l[u] > 0.0f && smem_m[u] > m_tot) m_tot = smem_m[u];
                        }
                        float l_tot = 0.0f;
                        float w_u[kSgs];
                        for (int u = 0; u < kSgs; ++u) {
                            w_u[u] = (smem_l[u] > 0.0f) ? sycl::exp(smem_m[u] - m_tot) : 0.0f;
                            l_tot += smem_l[u] * w_u[u];
                        }
                        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                        bf16* o_dst = out + static_cast<size_t>(h) * hd;
                        for (int j = 0; j < d_per_lane; ++j) {
                            const int d = j * 16 + lane;
                            float acc = 0.0f;
                            for (int u = 0; u < kSgs; ++u) acc += smem_o[u * 256 + d] * w_u[u];
                            o_dst[d] = bf16(acc * inv_l);
                        }
                    }
                });
        });
        return;
    }

    // 3. General prefill & sparse MQA (1 subgroup per (token t, head h))
    if (hd > 256 || (hd % 16) != 0) {
        throw std::invalid_argument("dsa_nope_mqa_attention: requires hd % 16 == 0 and hd <= 256");
    }
    constexpr int kSgsPerWg = 8;
    constexpr int kWg = kSgsPerWg * 16;
    const int d_per_lane = hd / 16;
    const size_t total_sgs = static_cast<size_t>(tokens) * static_cast<size_t>(nh);
    const size_t num_wgs = (total_sgs + kSgsPerWg - 1) / kSgsPerWg;

    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const size_t gid = static_cast<size_t>(it.get_group(0)) * kSgsPerWg +
                               static_cast<size_t>(sg.get_group_linear_id());
            if (gid >= total_sgs) return;
            const int t = static_cast<int>(gid / static_cast<size_t>(nh));
            const int h = static_cast<int>(gid - static_cast<size_t>(t) * static_cast<size_t>(nh));
            const int kh = h / heads_per_kv;
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const bf16* q_row = qp + (static_cast<size_t>(t) * nh + h) * hd;
            float q_reg[16];
            float o_reg[16];
            for (int j = 0; j < d_per_lane; ++j) {
                q_reg[j] = static_cast<float>(q_row[j * 16 + lane]) * scale;
                o_reg[j] = 0.0f;
            }
            const bf16* k_base = kc + static_cast<size_t>(kh) * max_seq_len * hd;
            const bf16* v_base = vc + static_cast<size_t>(kh) * max_seq_len * hd;

            float m_i = -1e30f;
            float l_i = 0.0f;
            const int q_abs = kv_pos + t;
            const int limit = use_sparse ? index_topk : (q_abs + 1);
            const int32_t* tk_row = use_sparse ? (topk_ptr + static_cast<size_t>(t) * index_topk) : nullptr;

            for (int idx = 0; idx < limit; ++idx) {
                const int s = use_sparse ? tk_row[idx] : idx;
                if (s < 0 || s > q_abs) continue;
                const bf16* k_row = k_base + static_cast<size_t>(s) * hd;
                const bf16* v_row = v_base + static_cast<size_t>(s) * hd;
                float dot_part = 0.0f;
                for (int j = 0; j < d_per_lane; ++j) {
                    dot_part += q_reg[j] * static_cast<float>(k_row[j * 16 + lane]);
                }
                const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>());
                const float m_new = sycl::fmax(m_i, score);
                const float alpha = (l_i == 0.0f) ? 0.0f : sycl::exp(m_i - m_new);
                const float p = sycl::exp(score - m_new);
                l_i = l_i * alpha + p;
                for (int j = 0; j < d_per_lane; ++j) {
                    o_reg[j] = o_reg[j] * alpha + p * static_cast<float>(v_row[j * 16 + lane]);
                }
                m_i = m_new;
            }
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            bf16* o_dst = out + (static_cast<size_t>(t) * nh + h) * hd;
            for (int j = 0; j < d_per_lane; ++j) {
                o_dst[j * 16 + lane] = bf16(o_reg[j] * inv_l);
            }
        });
}

void moe_router_sigmoid_topk_f32(Context& ctx,
                                 const Tensor& router_logits_f32,
                                 const Tensor& router_biases_f32,
                                 Tensor& topk_ids_i32,
                                 Tensor& topk_weights_f32,
                                 int tokens,
                                 int num_experts,
                                 int top_k,
                                 float routed_scale,
                                 bool bias_on_logits) {
    if (tokens <= 0 || num_experts <= 0 || num_experts > 1024 || top_k <= 0 || top_k > 32) {
        throw std::invalid_argument("moe_router_sigmoid_topk_f32: invalid args (num_experts <= 1024, top_k <= 32)");
    }
    const auto* lp = router_logits_f32.data_as<float>();
    const auto* bp = router_biases_f32.data_as<float>();
    auto* id_out = topk_ids_i32.data_as<int32_t>();
    auto* w_out = topk_weights_f32.data_as<float>();

    constexpr int kWg = 256;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(tokens) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto& s_keys = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(it.get_group());
                auto& s_scores = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(it.get_group());
                const int t = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                auto sg = it.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const float* row = lp + static_cast<size_t>(t) * num_experts;
                for (int e = lid; e < num_experts; e += kWg) {
                    const float lg = row[e];
                    const float sc = sigmoid_f32(lg);
                    s_scores[e] = sc;
                    s_keys[e] = bias_on_logits ? (lg + bp[e]) : (sc + bp[e]);
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    int32_t* id_row = id_out + static_cast<size_t>(t) * top_k;
                    float* w_row = w_out + static_cast<size_t>(t) * top_k;
                    float w_sum = 0.0f;
                    for (int k = 0; k < top_k; ++k) {
                        float best_k = -1e30f;
                        int best_e = 0x7FFFFFFF;
                        for (int e = lane; e < num_experts; e += 16) {
                            const float kv = s_keys[e];
                            if (kv > best_k) {
                                best_k = kv;
                                best_e = e;
                            }
                        }
                        const float max_k = sycl::reduce_over_group(sg, best_k, sycl::maximum<float>());
                        const int cand_e = (best_k == max_k) ? best_e : 0x7FFFFFFF;
                        int win_e = sycl::reduce_over_group(sg, cand_e, sycl::minimum<int>());
                        if (win_e == 0x7FFFFFFF) win_e = 0;
                        if (lane == 0) {
                            s_keys[win_e] = -1e38f;
                            id_row[k] = win_e;
                            const float sc = s_scores[win_e];
                            w_row[k] = sc;
                            w_sum += sc;
                        }
                        sycl::group_barrier(sg);
                    }
                    if (lane == 0) {
                        const float inv_s = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;
                        for (int k = 0; k < top_k; ++k) {
                            w_row[k] *= inv_s;
                        }
                    }
                }
            });
    });
}

void moe_weighted_sum_rmsnorm_hetero_bf16(Context& ctx,
                                          const Tensor& rank_acc_f32,
                                          const float* cpu_rank_out_host,
                                          uint64_t cpu_rank_mask,
                                          const Tensor& topk_weights_f32,
                                          const Tensor& norm_w_bf16,
                                          Tensor& out_bf16,
                                          int tokens,
                                          int top_k,
                                          int L,
                                          float eps) {
    if (tokens <= 0 || top_k <= 0 || L <= 0) return;
    if (cpu_rank_mask != 0ULL && (!cpu_rank_out_host || tokens * top_k > 64)) {
        throw std::invalid_argument("moe_weighted_sum_rmsnorm_hetero_bf16: invalid host mask/pointer");
    }
    const auto* acc_p = rank_acc_f32.data_as<float>();
    const auto* wp = topk_weights_f32.data_as<float>();
    const auto* nw = norm_w_bf16.data_as<bf16>();
    auto* out = out_bf16.data_as<bf16>();

    constexpr int kWg = 256;
    constexpr int kSgs = kWg / 16;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(tokens) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSgs]>(it.get_group());
                const int t = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                auto sg = it.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                const int base_flat = t * top_k;
                const float* w_row = wp + static_cast<size_t>(base_flat);
                bf16* o_row = out + static_cast<size_t>(t) * L;

                float sum_sq = 0.0f;
                for (int l = lid; l < L; l += kWg) {
                    float s = 0.0f;
                    for (int r = 0; r < top_k; ++r) {
                        const int flat = base_flat + r;
                        const bool from_cpu = (cpu_rank_mask != 0ULL) && (flat < 64) &&
                                              (((cpu_rank_mask >> flat) & 1ULL) != 0ULL);
                        const float v = from_cpu
                            ? cpu_rank_out_host[static_cast<size_t>(flat) * L + l]
                            : acc_p[static_cast<size_t>(flat) * L + l];
                        s += v * w_row[r];
                    }
                    const bf16 yb = bf16(s);
                    o_row[l] = yb;
                    const float yf = static_cast<float>(yb);
                    sum_sq += yf * yf;
                }
                const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
                if (lane == 0) smem[sg_id] = sg_sum;
                it.barrier(sycl::access::fence_space::local_space);
                if (sg_id == 0) {
                    const float tot = sycl::reduce_over_group(sg, (lane < kSgs) ? smem[lane] : 0.0f, sycl::plus<float>());
                    if (lane == 0) smem[0] = sycl::rsqrt(tot / static_cast<float>(L) + eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float inv = smem[0];
                for (int l = lid; l < L; l += kWg) {
                    o_row[l] = bf16(static_cast<float>(o_row[l]) * inv * static_cast<float>(nw[l]));
                }
            });
    });
}

void moe_weighted_sum_rmsnorm_bf16(Context& ctx,
                                   const Tensor& rank_acc_f32,
                                   const Tensor& topk_weights_f32,
                                   const Tensor& norm_w_bf16,
                                   Tensor& out_bf16,
                                   int tokens,
                                   int top_k,
                                   int L,
                                   float eps) {
    moe_weighted_sum_rmsnorm_hetero_bf16(
        ctx, rank_acc_f32, nullptr, 0ULL, topk_weights_f32, norm_w_bf16, out_bf16,
        tokens, top_k, L, eps);
}

void mxfp4_gather_rows_bf16(Context& ctx,
                            const bf16* src_latent,
                            const int32_t* row_tok_dev,
                            bf16* dst_a,
                            int rows,
                            int L) {
    if (rows <= 0 || L <= 0) return;
    constexpr int kWg = 256;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(L);
    const size_t global = ((total + kWg - 1) / kWg) * kWg;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = static_cast<size_t>(it.get_global_linear_id());
            if (idx >= total) return;
            const int r = static_cast<int>(idx / static_cast<size_t>(L));
            const int d = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(L));
            const int tok = row_tok_dev[r];
            dst_a[idx] = src_latent[static_cast<size_t>(tok) * L + d];
        });
}

void mxfp4_scatter_rank_f32(Context& ctx,
                            const float* src_o,
                            const int32_t* row_tok_dev,
                            const int32_t* row_rank_dev,
                            float* dst_rank_acc,
                            int rows,
                            int top_k,
                            int L) {
    if (rows <= 0 || top_k <= 0 || L <= 0) return;
    constexpr int kWg = 256;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(L);
    const size_t global = ((total + kWg - 1) / kWg) * kWg;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = static_cast<size_t>(it.get_global_linear_id());
            if (idx >= total) return;
            const int r = static_cast<int>(idx / static_cast<size_t>(L));
            const int d = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(L));
            const int tok = row_tok_dev[r];
            const int rk = row_rank_dev[r];
            dst_rank_acc[(static_cast<size_t>(tok) * top_k + rk) * L + d] = src_o[idx];
        });
}

void bf16_add_out(Context& ctx,
                  const Tensor& a_bf16,
                  const Tensor& b_bf16,
                  Tensor& out_bf16,
                  int64_t numel) {
    if (numel <= 0) return;
    const auto* a = a_bf16.data_as<bf16>();
    const auto* b = b_bf16.data_as<bf16>();
    auto* o = out_bf16.data_as<bf16>();
    const size_t wg = 256;
    const size_t global = ((static_cast<size_t>(numel) + wg - 1) / wg) * wg;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
            if (idx >= numel) return;
            o[idx] = bf16(static_cast<float>(a[idx]) + static_cast<float>(b[idx]));
        });
}

void split_4way_bf16(Context& ctx,
                     const Tensor& src_bf16,
                     Tensor& out0, int d0,
                     Tensor& out1, int d1,
                     Tensor& out2, int d2,
                     Tensor& out3, int d3,
                     int tokens) {
    if (tokens <= 0) return;
    const int total_d = d0 + d1 + d2 + d3;
    const auto* src = src_bf16.data_as<bf16>();
    auto* p0 = out0.data_as<bf16>();
    auto* p1 = out1.data_as<bf16>();
    auto* p2 = out2.data_as<bf16>();
    auto* p3 = out3.data_as<bf16>();
    const int b0 = d0;
    const int b1 = d0 + d1;
    const int b2 = d0 + d1 + d2;
    const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(total_d);
    constexpr size_t wg = 256;
    const size_t global = ((total + wg - 1) / wg) * wg;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = static_cast<size_t>(it.get_global_linear_id());
            if (idx >= total) return;
            const int t = static_cast<int>(idx / static_cast<size_t>(total_d));
            const int c = static_cast<int>(idx - static_cast<size_t>(t) * static_cast<size_t>(total_d));
            const bf16 v = src[idx];
            if (c < b0) p0[static_cast<size_t>(t) * d0 + c] = v;
            else if (c < b1) p1[static_cast<size_t>(t) * d1 + (c - b0)] = v;
            else if (c < b2) p2[static_cast<size_t>(t) * d2 + (c - b1)] = v;
            else p3[static_cast<size_t>(t) * d3 + (c - b2)] = v;
        });
}

void split_2way_f32(Context& ctx,
                    const Tensor& src_f32,
                    Tensor& out0, int d0,
                    Tensor& out1, int d1,
                    int tokens) {
    if (tokens <= 0) return;
    const int total_d = d0 + d1;
    const auto* src = src_f32.data_as<float>();
    auto* p0 = out0.data_as<float>();
    auto* p1 = out1.data_as<float>();
    const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(total_d);
    constexpr size_t wg = 256;
    const size_t global = ((total + wg - 1) / wg) * wg;
    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = static_cast<size_t>(it.get_global_linear_id());
            if (idx >= total) return;
            const int t = static_cast<int>(idx / static_cast<size_t>(total_d));
            const int c = static_cast<int>(idx - static_cast<size_t>(t) * static_cast<size_t>(total_d));
            if (c < d0) p0[static_cast<size_t>(t) * d0 + c] = src[idx];
            else p1[static_cast<size_t>(t) * d1 + (c - d0)] = src[idx];
        });
}

void linear_bf16_w_out(Context& ctx,
                       const Tensor& x_bf16,
                       const Tensor& w_bf16,
                       Tensor& y,
                       int tokens,
                       int in_dim,
                       int out_dim) {
    if (tokens <= 0 || in_dim <= 0 || out_dim <= 0) return;
    const auto* xp = x_bf16.data_as<bf16>();
    const auto* wp = w_bf16.data_as<bf16>();
    const bool out_f32 = (y.dtype() == aila::DType::f32);
    void* yp = y.data();

    constexpr int kSgsPerWg = 8;
    constexpr int kWg = kSgsPerWg * 16;
    const size_t total_sgs = static_cast<size_t>(tokens) * static_cast<size_t>(out_dim);
    const size_t num_wgs = (total_sgs + kSgsPerWg - 1) / kSgsPerWg;

    ctx.queue().parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const size_t gid = static_cast<size_t>(it.get_group(0)) * kSgsPerWg +
                               static_cast<size_t>(sg.get_group_linear_id());
            if (gid >= total_sgs) return;
            const int t = static_cast<int>(gid / static_cast<size_t>(out_dim));
            const int n = static_cast<int>(gid - static_cast<size_t>(t) * static_cast<size_t>(out_dim));
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const bf16* xr = xp + static_cast<size_t>(t) * in_dim;
            const bf16* wr = wp + static_cast<size_t>(n) * in_dim;
            float acc = 0.0f;
            for (int k = lane; k < in_dim; k += 16) {
                acc += static_cast<float>(xr[k]) * static_cast<float>(wr[k]);
            }
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
                if (out_f32) static_cast<float*>(yp)[gid] = sum;
                else static_cast<bf16*>(yp)[gid] = bf16(sum);
            }
        });
}

} // namespace ops
