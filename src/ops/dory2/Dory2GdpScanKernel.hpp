#pragma once

#include <sycl/sycl.hpp>

namespace ops {
namespace dory2_detail {

using gdp_bf16 = sycl::ext::oneapi::bfloat16;

// Subgroup-parallel DeltaProduct scan for the Dory 2.0 4B geometry.
// One 16-lane subgroup owns one (value head, value dimension) column; lane l
// holds 4 contiguous DK entries (state layout [hv, dv, dk]) in 4 registers.
// Both the k dot product and the q readout use a hardware subgroup reduction,
// so the 64-wide inner loop is vectorised across lanes with coalesced loads
// and no private-memory spills.
template <int M, int HV, int HK, int DK, int DV>
struct Dory2GdpScanSubgroupKernel {
    const gdp_bf16* qp;
    const gdp_bf16* cp;
    const gdp_bf16* ap;
    const gdp_bf16* bp;
    const gdp_bf16* alp;
    const gdp_bf16* dtp;
    float* state;
    gdp_bf16* out;
    int tokens;

    static constexpr int conv_dim = M * HV * DV + M * HK * DK + HK * DK;
    static constexpr int qkn_row = M * HK * DK + HK * DK;
    static constexpr int hv_per_hk = HV / HK;
    static constexpr float scale = 0.125f;  // 1 / sqrt(DK)

    static inline float to_f32(gdp_bf16 v) { return static_cast<float>(v); }
    static inline gdp_bf16 to_bf16(float v) { return gdp_bf16(v); }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_id()[0]);
        const size_t wg = item.get_group(0);
        const int dv = static_cast<int>(wg % static_cast<size_t>(DV));
        const int hv = static_cast<int>(wg / static_cast<size_t>(DV));
        const int hk = hv / hv_per_hk;
        const int koff = lane * 4;

        const float neg_exp_a = -sycl::exp(to_f32(alp[hv]));
        const float dtb = to_f32(dtp[hv]);

        float* S = state + (static_cast<size_t>(hv) * DV + static_cast<size_t>(dv)) * DK;
        float s0 = S[koff];
        float s1 = S[koff + 1];
        float s2 = S[koff + 2];
        float s3 = S[koff + 3];

        for (int t = 0; t < tokens; ++t) {
            const float a_in = to_f32(ap[static_cast<size_t>(t) * HV + hv]) + dtb;
            const float sp = a_in > 20.0f
                                 ? a_in
                                 : (a_in < -20.0f ? sycl::exp(a_in) : sycl::log1p(sycl::exp(a_in)));
            const float g0 = sycl::exp(neg_exp_a * sp);

            const gdp_bf16* q_row = qp + static_cast<size_t>(t) * qkn_row + M * HK * DK +
                                    static_cast<size_t>(hk) * DK;
            const gdp_bf16* conv_v = cp + static_cast<size_t>(t) * conv_dim;  // v slice at offset 0

            float result = 0.0f;
            for (int s = 0; s < M; ++s) {
                const float beta = 1.0f / (1.0f + sycl::exp(-to_f32(
                    bp[static_cast<size_t>(t) * (M * HV) + static_cast<size_t>(s) * HV + hv])));
                const gdp_bf16* k_row = qp + static_cast<size_t>(t) * qkn_row +
                                        (static_cast<size_t>(s) * HK + hk) * DK;
                const float v_val = to_f32(
                    conv_v[(static_cast<size_t>(s) * HV + hv) * DV + dv]);
                if (s == 0) {
                    s0 *= g0;
                    s1 *= g0;
                    s2 *= g0;
                    s3 *= g0;
                }
                const float k0 = to_f32(k_row[koff]);
                const float k1 = to_f32(k_row[koff + 1]);
                const float k2 = to_f32(k_row[koff + 2]);
                const float k3 = to_f32(k_row[koff + 3]);
                const float acc = sycl::reduce_over_group(
                    sg, s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3, sycl::plus<float>());
                const float d = (v_val - acc) * beta;
                s0 += k0 * d;
                s1 += k1 * d;
                s2 += k2 * d;
                s3 += k3 * d;
                if (s == M - 1) {
                    const float q0 = to_f32(q_row[koff]);
                    const float q1 = to_f32(q_row[koff + 1]);
                    const float q2 = to_f32(q_row[koff + 2]);
                    const float q3 = to_f32(q_row[koff + 3]);
                    const float o = sycl::reduce_over_group(
                        sg, s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3, sycl::plus<float>());
                    result = o * scale;
                }
            }
            if (lane == 0) {
                out[(static_cast<size_t>(t) * HV + hv) * DV + dv] = to_bf16(result);
            }
        }
        S[koff] = s0;
        S[koff + 1] = s1;
        S[koff + 2] = s2;
        S[koff + 3] = s3;
    }
};

}  // namespace dory2_detail
}  // namespace ops
