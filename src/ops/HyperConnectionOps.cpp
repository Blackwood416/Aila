#include "HyperConnectionOps.hpp"
#include "utils/EnvUtils.hpp"

#include <aurex/ops_hc_moe.hpp>

#include <chrono>
#include <stdexcept>

namespace ops {

namespace {

enum HcSubmitStage : int {
    kHcSubmitNormPending = 0,
    kHcSubmitNormFallback = 1,
    kHcSubmitDown = 2,
    kHcSubmitUp = 3,
    kHcSubmitStageCount = 4,
};

struct HcSubmitCounters {
    uint64_t count[kHcSubmitStageCount] = {};
    uint64_t total_ns[kHcSubmitStageCount] = {};
    uint64_t min_ns[kHcSubmitStageCount] = {};
    uint64_t max_ns[kHcSubmitStageCount] = {};
};

constexpr int kHcGapBucketCount = 4;

struct HcGapCounters {
    uint64_t count[kHcGapBucketCount] = {};
    uint64_t submit_ns[kHcGapBucketCount] = {};
    uint64_t max_ns = 0;
};

HcSubmitCounters g_hc_submit_totals;
HcSubmitCounters g_hc_submit_window;
HcGapCounters g_hc_gap_totals;
HcGapCounters g_hc_gap_window;

std::chrono::steady_clock::time_point g_hc_last_submit_end{};
int g_hc_pending_gap_bucket = -1;
uint64_t g_hc_pending_gap_ns = 0;

int hc_gap_bucket_of(uint64_t gap_ns) {
    if (gap_ns < 10000ull) return 0;
    if (gap_ns < 50000ull) return 1;
    if (gap_ns < 200000ull) return 2;
    return 3;
}

void hc_gap_record_sample(HcGapCounters& g, int bucket, uint64_t gap_ns, uint64_t submit_ns) {
    g.count[bucket] += 1;
    g.submit_ns[bucket] += submit_ns;
    if (gap_ns > g.max_ns) g.max_ns = gap_ns;
}

bool hc_submit_timing_enabled() {
    static const bool s_enabled =
        aila::env::read_int_raw("AILA_Q4E_HC_SUBMIT_TIMING", 0) != 0;
    return s_enabled;
}

std::chrono::steady_clock::time_point hc_submit_begin() {
    if (!hc_submit_timing_enabled()) return std::chrono::steady_clock::time_point{};
    const auto now = std::chrono::steady_clock::now();
    g_hc_pending_gap_bucket = -1;
    if (g_hc_last_submit_end != std::chrono::steady_clock::time_point{}) {
        const uint64_t gap_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - g_hc_last_submit_end).count());
        g_hc_pending_gap_bucket = hc_gap_bucket_of(gap_ns);
        g_hc_pending_gap_ns = gap_ns;
    }
    return now;
}

void hc_submit_record(HcSubmitCounters& c, int stage, uint64_t ns) {
    if (c.count[stage] == 0 || ns < c.min_ns[stage]) c.min_ns[stage] = ns;
    if (ns > c.max_ns[stage]) c.max_ns[stage] = ns;
    c.count[stage] += 1;
    c.total_ns[stage] += ns;
}

void hc_submit_end(int stage, std::chrono::steady_clock::time_point t0) {
    if (!hc_submit_timing_enabled()) return;
    const auto now = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - t0).count());
    hc_submit_record(g_hc_submit_totals, stage, ns);
    hc_submit_record(g_hc_submit_window, stage, ns);
    if (g_hc_pending_gap_bucket >= 0) {
        hc_gap_record_sample(g_hc_gap_totals, g_hc_pending_gap_bucket, g_hc_pending_gap_ns, ns);
        hc_gap_record_sample(g_hc_gap_window, g_hc_pending_gap_bucket, g_hc_pending_gap_ns, ns);
    }
    g_hc_pending_gap_bucket = -1;
    g_hc_last_submit_end = now;
}

HcSubmitTiming hc_submit_snapshot(const HcSubmitCounters& c, const HcGapCounters& g) {
    HcSubmitTiming out;
    HcSubmitTimingStage* dst[kHcSubmitStageCount] = {
        &out.norm_pending, &out.norm_fallback, &out.down, &out.up};
    for (int i = 0; i < kHcSubmitStageCount; ++i) {
        dst[i]->count = c.count[i];
        dst[i]->total_ns = c.total_ns[i];
        dst[i]->min_ns = c.min_ns[i];
        dst[i]->max_ns = c.max_ns[i];
    }
    HcGapBucket* gap_dst[kHcGapBucketCount] = {
        &out.gap_b0, &out.gap_b1, &out.gap_b2, &out.gap_b3};
    for (int i = 0; i < kHcGapBucketCount; ++i) {
        gap_dst[i]->count = g.count[i];
        gap_dst[i]->submit_total_ns = g.submit_ns[i];
    }
    out.gap_max_ns = g.max_ns;
    return out;
}

} // namespace

HcSubmitTiming HcSubmitTimingTotals() {
    return hc_submit_snapshot(g_hc_submit_totals, g_hc_gap_totals);
}

HcSubmitTiming HcSubmitTimingTakeWindow() {
    const HcSubmitTiming out = hc_submit_snapshot(g_hc_submit_window, g_hc_gap_window);
    g_hc_submit_window = HcSubmitCounters{};
    g_hc_gap_window = HcGapCounters{};
    return out;
}

void grouped_rms_norm(
    Context& ctx, const bf16* x, const float* w, float eps, bf16* out,
    int rows, int groups, int group_dim, bool plus_one) {
    if (rows <= 0 || groups <= 0 || group_dim <= 0) return;
    // y == nullptr && inj == nullptr guarantees Aurex never writes to x.
    aurex::hc_inject_add_grouped_rms_norm_bf16(
        ctx.aurex(), const_cast<bf16*>(x), nullptr, nullptr, w, out,
        eps, rows, groups, group_dim, plus_one);
}

void grouped_rms_norm(
    Context& ctx, Tensor& x, Tensor& w, float eps, Tensor& out,
    int rows, int groups, int group_dim, bool plus_one) {
    grouped_rms_norm(
        ctx, static_cast<const bf16*>(x.data()),
        w.valid() ? static_cast<const float*>(w.data()) : nullptr,
        eps, static_cast<bf16*>(out.data()),
        rows, groups, group_dim, plus_one);
}

void hc_mix_reduce(
    Context& ctx, const bf16* N, const bf16* mix, bf16* out,
    int rows, int group_dim, int groups, bool apply_sigmoid_to_mix) {
    if (rows <= 0 || group_dim <= 0 || groups <= 0) return;
    aurex::hc_mix_reduce_bf16(
        ctx.aurex(), N, mix, out, rows, group_dim, groups, apply_sigmoid_to_mix);
}

void hc_inject_add(
    Context& ctx, bf16* H, const bf16* y, const float* inj,
    int rows, int group_dim, int groups) {
    if (rows <= 0 || group_dim <= 0 || groups <= 0) return;
    aurex::hc_inject_add_bf16(
        ctx.aurex(), H, y, inj, aurex::DType::F32, rows, group_dim, groups);
}

void hc_inject_add(
    Context& ctx, bf16* H, const bf16* y, const bf16* inj,
    int rows, int group_dim, int groups) {
    if (rows <= 0 || group_dim <= 0 || groups <= 0) return;
    aurex::hc_inject_add_bf16(
        ctx.aurex(), H, y, inj, aurex::DType::BF16, rows, group_dim, groups);
}

void hc_inject_add_and_grouped_rms_norm(
    Context& ctx,
    bf16* H,
    const bf16* y,
    const float* inj,
    const float* norm_w,
    float eps,
    bf16* out_N,
    int rows,
    int groups,
    int group_dim,
    bool plus_one) {
    if (rows <= 0 || groups <= 0 || group_dim <= 0) return;
    const auto hc_t0 = hc_submit_begin();
    aurex::hc_inject_add_grouped_rms_norm_bf16(
        ctx.aurex(), H, y, inj, norm_w, out_N, eps, rows, groups, group_dim, plus_one);
    hc_submit_end(kHcSubmitNormFallback, hc_t0);
}

bool try_hc_decode_inject_add_and_grouped_rms_norm(
    Context& ctx, bf16* H, const bf16* y, const float* inj,
    const float* norm_w, float eps, bf16* out_N, int group_dim, bool plus_one, int rows) {
    if (rows < 1 || rows > 4 || group_dim <= 0 || (group_dim % 8) != 0 ||
        !H || !y || !inj || !out_N ||
        (reinterpret_cast<uintptr_t>(H) % 16u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) % 16u) != 0) {
        return false;
    }
    const auto hc_t0 = hc_submit_begin();
    aurex::hc_inject_add_grouped_rms_norm_bf16(
        ctx.aurex(), H, y, inj, norm_w, out_N, eps, rows, 4, group_dim, plus_one);
    hc_submit_end(kHcSubmitNormPending, hc_t0);
    return true;
}

void hc_decode_down_inject(
    Context& ctx, const bf16* N, const bf16* w_down, const bf16* w_inject,
    bf16* act, float* inj, int lowrank, int group_dim, int groups, int down_work_group) {
    if (down_work_group != 64 && down_work_group != 128 && down_work_group != 256)
        throw std::invalid_argument("hc_decode_down_inject: unsupported work-group size");
    const auto hc_t0 = hc_submit_begin();
    aurex::hc_decode_down_inject_bf16(
        ctx.aurex(), N, w_down, w_inject, act, inj, lowrank, group_dim, groups, 1);
    hc_submit_end(kHcSubmitDown, hc_t0);
}

sycl::event hc_decode_up_mix(
    Context& ctx, const bf16* act, const bf16* w_up, const bf16* N,
    bf16* x, int lowrank, int group_dim, int groups, bool parallel_streams) {
    (void)parallel_streams;
    const auto hc_t0 = hc_submit_begin();
    sycl::event ev = aurex::hc_decode_up_mix_bf16(
        ctx.aurex(), act, w_up, N, x, lowrank, group_dim, groups, 1);
    hc_submit_end(kHcSubmitUp, hc_t0);
    return ev;
}

void hc_decode_down_inject_rows(
    Context& ctx, const bf16* N, const bf16* w_down, const bf16* w_inject,
    bf16* act, float* inj, int lowrank, int group_dim, int groups, int rows, int down_work_group) {
    if (rows < 1 || rows > 4 || groups < 1 || groups > 8 || lowrank < 1 || group_dim < 1 ||
        (down_work_group != 64 && down_work_group != 128 && down_work_group != 256))
        throw std::invalid_argument("hc_decode_down_inject_rows: unsupported shape");
    const auto hc_t0 = hc_submit_begin();
    aurex::hc_decode_down_inject_bf16(
        ctx.aurex(), N, w_down, w_inject, act, inj, lowrank, group_dim, groups, rows);
    hc_submit_end(kHcSubmitDown, hc_t0);
}

void hc_decode_up_mix_rows(
    Context& ctx, const bf16* act, const bf16* w_up, const bf16* N,
    bf16* x, int lowrank, int group_dim, int groups, int rows, bool parallel_streams) {
    (void)parallel_streams;
    if (rows < 1 || rows > 4 || groups < 1 || groups > 8 || lowrank < 1 || group_dim < 1)
        throw std::invalid_argument("hc_decode_up_mix_rows: unsupported shape");
    const auto hc_t0 = hc_submit_begin();
    (void)aurex::hc_decode_up_mix_bf16(
        ctx.aurex(), act, w_up, N, x, lowrank, group_dim, groups, rows);
    hc_submit_end(kHcSubmitUp, hc_t0);
}

void ple_gate_value(
    Context& ctx, const bf16* K, const bf16* Q, const bf16* V, bf16* GV,
    int rows, int hc_count, int hidden_size) {
    constexpr int wg = 256;
    const int total_pairs = rows * hc_count;
    const float inv_sqrt_d = 1.0f / sycl::sqrt(static_cast<float>(hidden_size));

    ctx.queue().submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red_slm(sycl::range<1>(wg), cgh);
        sycl::local_accessor<float, 1> gate_slm(sycl::range<1>(1), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_pairs) * wg),
                              sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int pair_idx = static_cast<int>(item.get_group(0));
                const int lid = static_cast<int>(item.get_local_id(0));
                const int r = pair_idx / hc_count;
                const int s = pair_idx % hc_count;
                const size_t stream_stride = static_cast<size_t>(hc_count) * hidden_size;
                const size_t base = static_cast<size_t>(r) * stream_stride + static_cast<size_t>(s) * hidden_size;

                float dot = 0.0f;
                for (int d = lid; d < hidden_size; d += wg) {
                    dot += static_cast<float>(K[base + d]) * static_cast<float>(Q[base + d]);
                }
                red_slm[lid] = dot;
                item.barrier(sycl::access::fence_space::local_space);

                for (int stride = wg / 2; stride > 0; stride >>= 1) {
                    if (lid < stride) {
                        red_slm[lid] += red_slm[lid + stride];
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }

                if (lid == 0) {
                    float g_raw = red_slm[0] * inv_sqrt_d;
                    float sign = (g_raw >= 0.0f ? 1.0f : -1.0f);
                    float g_clamped = sycl::max(sycl::fabs(g_raw), 1.0e-6f);
                    float g = sign * sycl::sqrt(g_clamped);
                    gate_slm[0] = 1.0f / (1.0f + sycl::native::exp(-g));
                }
                item.barrier(sycl::access::fence_space::local_space);

                const float gate = gate_slm[0];
                const size_t v_base = static_cast<size_t>(r) * hidden_size;
                for (int d = lid; d < hidden_size; d += wg) {
                    GV[base + d] = bf16(gate * static_cast<float>(V[v_base + d]));
                }
            });
    });
}

void ple_dilated_conv_silu_add(
    Context& ctx, const bf16* gv_normed, const bf16* gv,
    float* conv_state, int& conv_head, const bf16* conv_w, bf16* out,
    int rows, int channels, int kernel_size, int dilation,
    bf16* residual) {
    const int state_len = (kernel_size - 1) * dilation;
    constexpr int wg = 256;
    const size_t num_wgs = (static_cast<size_t>(channels) + wg - 1) / wg;

    auto silu_dev = [](float x) {
        return x / (1.0f + sycl::native::exp(-x));
    };

    if (rows == 1) {
        const int row0 = conv_head;
        const int row1 = (conv_head + 3) % state_len;
        const int row2 = (conv_head + 6) % state_len;

        ctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_wgs * wg), sycl::range<1>(wg)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int c = static_cast<int>(item.get_global_id(0));
                    if (c < channels) {
                        const bf16* w = conv_w + static_cast<size_t>(c) * kernel_size;
                        float tap0 = conv_state[static_cast<size_t>(row0) * channels + c];
                        float tap1 = conv_state[static_cast<size_t>(row1) * channels + c];
                        float tap2 = conv_state[static_cast<size_t>(row2) * channels + c];
                        float tap3 = static_cast<float>(gv_normed[c]);
                        float conv_val = tap0 * static_cast<float>(w[0]) +
                                         tap1 * static_cast<float>(w[1]) +
                                         tap2 * static_cast<float>(w[2]) +
                                         tap3 * static_cast<float>(w[3]);
                        float silu_val = silu_dev(conv_val);
                        float res_val = static_cast<float>(gv[c]) + silu_val;
                        bf16 ple_elem = bf16(res_val);
                        if (out) out[c] = ple_elem;
                        if (residual) {
                            residual[c] = bf16(static_cast<float>(residual[c]) + static_cast<float>(ple_elem));
                        }
                        conv_state[static_cast<size_t>(conv_head) * channels + c] = tap3;
                    }
                });
        });
        conv_head = (conv_head + 1) % state_len;
        return;
    }

    const int initial_conv_head = conv_head;
    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(num_wgs * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int c = static_cast<int>(item.get_global_id(0));
                if (c < channels) {
                    const bf16* w = conv_w + static_cast<size_t>(c) * kernel_size;
                    auto history_val = [&](int t, int tap_idx) {
                        int prior = t - (3 - tap_idx) * 3;
                        if (prior >= 0) {
                            return static_cast<float>(gv_normed[static_cast<size_t>(prior) * channels + c]);
                        }
                        int hist_row = (initial_conv_head + prior + state_len * 100) % state_len;
                        return conv_state[static_cast<size_t>(hist_row) * channels + c];
                    };

                    for (int t = 0; t < rows; ++t) {
                        float tap0 = history_val(t, 0);
                        float tap1 = history_val(t, 1);
                        float tap2 = history_val(t, 2);
                        float tap3 = static_cast<float>(gv_normed[static_cast<size_t>(t) * channels + c]);
                        float conv_val = tap0 * static_cast<float>(w[0]) +
                                         tap1 * static_cast<float>(w[1]) +
                                         tap2 * static_cast<float>(w[2]) +
                                         tap3 * static_cast<float>(w[3]);
                        float silu_val = silu_dev(conv_val);
                        size_t out_idx = static_cast<size_t>(t) * channels + c;
                        float res_val = static_cast<float>(gv[out_idx]) + silu_val;
                        bf16 ple_elem = bf16(res_val);
                        if (out) out[out_idx] = ple_elem;
                        if (residual) {
                            residual[out_idx] = bf16(static_cast<float>(residual[out_idx]) + static_cast<float>(ple_elem));
                        }
                    }
                }
            });
    });

    const int rows_to_copy = std::min(rows, state_len);
    const int first_token = rows - rows_to_copy;
    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(rows_to_copy) * channels),
        [=](sycl::id<1> index) {
            const size_t c = index[0] % static_cast<size_t>(channels);
            const int token = first_token + static_cast<int>(index[0] / channels);
            const int row = (initial_conv_head + token % state_len) % state_len;
            conv_state[static_cast<size_t>(row) * channels + c] =
                static_cast<float>(gv_normed[static_cast<size_t>(token) * channels + c]);
        });

    conv_head = (initial_conv_head + rows) % state_len;
}

void ple_dilated_conv_silu_add_device_head(
    Context& ctx, const bf16* gv_normed, const bf16* gv,
    float* conv_state, int* conv_head_dev, const bf16* conv_w, bf16* out,
    int rows, int channels, int kernel_size, int dilation,
    bf16* residual) {
    if (rows != 1) {
        throw std::invalid_argument(
            "ple_dilated_conv_silu_add_device_head supports exactly one row");
    }
    if (!gv_normed || !gv || !conv_state || !conv_head_dev || !conv_w ||
        channels <= 0 || kernel_size < 2 || dilation <= 0) {
        throw std::invalid_argument(
            "ple_dilated_conv_silu_add_device_head: invalid arguments");
    }

    const int state_len = (kernel_size - 1) * dilation;
    constexpr int wg = 256;
    const size_t num_wgs = (static_cast<size_t>(channels) + wg - 1) / wg;

    auto silu_dev = [](float x) {
        return x / (1.0f + sycl::native::exp(-x));
    };

    ctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(num_wgs * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int head = conv_head_dev[0];
                const int row0 = head;
                const int row1 = (head + 3) % state_len;
                const int row2 = (head + 6) % state_len;
                const int c = static_cast<int>(item.get_global_id(0));
                if (c < channels) {
                    const bf16* w = conv_w + static_cast<size_t>(c) * kernel_size;
                    const float tap0 = conv_state[static_cast<size_t>(row0) * channels + c];
                    const float tap1 = conv_state[static_cast<size_t>(row1) * channels + c];
                    const float tap2 = conv_state[static_cast<size_t>(row2) * channels + c];
                    const float tap3 = static_cast<float>(gv_normed[c]);
                    const float conv_val = tap0 * static_cast<float>(w[0]) +
                                           tap1 * static_cast<float>(w[1]) +
                                           tap2 * static_cast<float>(w[2]) +
                                           tap3 * static_cast<float>(w[3]);
                    const bf16 ple_elem = bf16(static_cast<float>(gv[c]) + silu_dev(conv_val));
                    if (out) out[c] = ple_elem;
                    if (residual) {
                        residual[c] = bf16(static_cast<float>(residual[c]) +
                                           static_cast<float>(ple_elem));
                    }
                    conv_state[static_cast<size_t>(head) * channels + c] = tap3;
                }
            });
    });

    ctx.queue().single_task([=]() {
        const int head = conv_head_dev[0];
        conv_head_dev[0] = (head + 1) % state_len;
    });
}

} // namespace ops
