#include "ops/dory2/Dory2Ops.hpp"

#include <stdexcept>

namespace ops {

namespace {

inline float bf16_to_f32(bf16 v) { return static_cast<float>(v); }
inline bf16 f32_to_bf16(float v) { return bf16(v); }

constexpr int kGdpM = 3;
constexpr int kGdpHv = 96;
constexpr int kGdpHk = 8;
constexpr int kGdpDk = 64;
constexpr int kGdpDv = 32;

}  // namespace

// ============================================================
// Loop conditioning / seam elementwise helpers
// ============================================================

void dory2_film(Context& ctx, const Tensor& x, const Tensor& gamma, const Tensor& beta,
                Tensor& out, int rows, int dim) {
    if (rows <= 0 || dim <= 0) return;
    const auto* xp = x.data_as<bf16>();
    const auto* gp = gamma.data_as<bf16>();
    const auto* bp = beta.data_as<bf16>();
    auto* op = out.data_as<bf16>();
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const int c = static_cast<int>(i % static_cast<size_t>(dim));
        const float scale = 1.0f + bf16_to_f32(gp[c]);
        const bf16 mul = f32_to_bf16(bf16_to_f32(xp[i]) * scale);
        op[i] = f32_to_bf16(bf16_to_f32(mul) + bf16_to_f32(bp[c]));
    });
}

void dory2_entry_mix(Context& ctx, const Tensor& normed, const Tensor& input_h,
                     const Tensor& gamma, const Tensor& beta, const Tensor& mix,
                     Tensor& out, int rows, int dim, bool has_mix) {
    if (rows <= 0 || dim <= 0) return;
    const auto* xp = normed.data_as<bf16>();
    const auto* ip = input_h.data_as<bf16>();
    const auto* gp = gamma.data_as<bf16>();
    const auto* bp = beta.data_as<bf16>();
    const auto* mp = has_mix ? mix.data_as<bf16>() : nullptr;
    auto* op = out.data_as<bf16>();
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const int c = static_cast<int>(i % static_cast<size_t>(dim));
        const float scale = 1.0f + bf16_to_f32(gp[c]);
        const bf16 mul = f32_to_bf16(bf16_to_f32(xp[i]) * scale);
        const bf16 shifted = f32_to_bf16(bf16_to_f32(mul) + bf16_to_f32(bp[c]));
        float v = bf16_to_f32(shifted);
        if (mp) {
            const bf16 mixed = f32_to_bf16(bf16_to_f32(ip[i]) * bf16_to_f32(mp[c]));
            v = bf16_to_f32(f32_to_bf16(v + bf16_to_f32(mixed)));
        }
        op[i] = f32_to_bf16(v);
    });
}

void dory2_scale_gate_inplace(Context& ctx, Tensor& inout, const Tensor& gate,
                              int rows, int dim) {
    if (rows <= 0 || dim <= 0) return;
    auto* xp = inout.data_as<bf16>();
    const auto* gp = gate.data_as<bf16>();
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const int c = static_cast<int>(i % static_cast<size_t>(dim));
        const float scale = 1.0f + bf16_to_f32(gp[c]);
        xp[i] = f32_to_bf16(bf16_to_f32(xp[i]) * scale);
    });
}

void dory2_mul_vec(Context& ctx, const Tensor& x, const Tensor& vec, Tensor& out,
                   int rows, int dim) {
    if (rows <= 0 || dim <= 0) return;
    const auto* xp = x.data_as<bf16>();
    const auto* vp = vec.data_as<bf16>();
    auto* op = out.data_as<bf16>();
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const int c = static_cast<int>(i % static_cast<size_t>(dim));
        op[i] = f32_to_bf16(bf16_to_f32(xp[i]) * bf16_to_f32(vp[c]));
    });
}

void dory2_state_beta(Context& ctx, const Tensor& proj, const Tensor& alpha_f32,
                      Tensor& beta, int rows, int dim) {
    if (rows <= 0 || dim <= 0) return;
    const auto* pp = proj.data_as<bf16>();
    const auto* ap = alpha_f32.data_as<float>();
    auto* bp = beta.data_as<bf16>();
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const int c = static_cast<int>(i % static_cast<size_t>(dim));
        const float sig = 1.0f / (1.0f + sycl::exp(-bf16_to_f32(pp[i])));
        bp[i] = f32_to_bf16(sig * ap[c]);
    });
}

void dory2_lerp_vec(Context& ctx, const Tensor& a, const Tensor& b, const Tensor& t_vec,
                    Tensor& out, int rows, int dim) {
    if (rows <= 0 || dim <= 0) return;
    const auto* ap = a.data_as<bf16>();
    const auto* bp = b.data_as<bf16>();
    const auto* tp = t_vec.data_as<bf16>();
    auto* op = out.data_as<bf16>();
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const int c = static_cast<int>(i % static_cast<size_t>(dim));
        const float av = bf16_to_f32(ap[i]);
        const float bv = bf16_to_f32(bp[i]);
        const float tv = bf16_to_f32(tp[c]);
        op[i] = f32_to_bf16(av + (bv - av) * tv);
    });
}

void dory2_lerp_rows(Context& ctx, const Tensor& a, const Tensor& b, const Tensor& t_rows,
                     Tensor& out, int rows, int dim) {
    if (rows <= 0 || dim <= 0) return;
    const auto* ap = a.data_as<bf16>();
    const auto* bp = b.data_as<bf16>();
    const auto* tp = t_rows.data_as<bf16>();
    auto* op = out.data_as<bf16>();
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const float av = bf16_to_f32(ap[i]);
        const float bv = bf16_to_f32(bp[i]);
        const float tv = bf16_to_f32(tp[i]);
        op[i] = f32_to_bf16(av + (bv - av) * tv);
    });
}

void dory2_add(Context& ctx, const Tensor& a, const Tensor& b, Tensor& out, int64_t n) {
    if (n <= 0) return;
    const auto* ap = a.data_as<bf16>();
    const auto* bp = b.data_as<bf16>();
    auto* op = out.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        op[i] = f32_to_bf16(bf16_to_f32(ap[i]) + bf16_to_f32(bp[i]));
    });
}

void dory2_relu2(Context& ctx, const Tensor& x, Tensor& out, int64_t n) {
    if (n <= 0) return;
    const auto* xp = x.data_as<bf16>();
    auto* op = out.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const float v = bf16_to_f32(xp[i]);
        const float r = v > 0.0f ? v : 0.0f;
        op[i] = f32_to_bf16(r * r);
    });
}

// ============================================================
// GDP operators (Dory 2.0 4B geometry: m=3, Hk=8, Hv=96, Dk=64, Dv=32)
// ============================================================

void dory2_gdp_conv1d_silu(Context& ctx, const Tensor& v, const Tensor& k, const Tensor& q,
                           const Tensor& conv_w, Tensor& conv_state, Tensor& conv_out,
                           int tokens, int vdim, int kdim, int qdim, int kernel) {
    const int conv_dim = vdim + kdim + qdim;
    const int rows = kernel - 1;
    if (tokens <= 0 || conv_dim <= 0 || rows <= 0) return;
    const auto* vp = v.data_as<bf16>();
    const auto* kp = k.data_as<bf16>();
    const auto* qp = q.data_as<bf16>();
    const auto* wp = conv_w.data_as<bf16>();
    auto* sp = conv_state.data_as<bf16>();
    auto* op = conv_out.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(conv_dim)),
                             [=](sycl::id<1> idx) {
        const int c = static_cast<int>(idx[0]);
        float w[8];
        if (kernel > 8) return;
        for (int j = 0; j < kernel; ++j) {
            w[j] = bf16_to_f32(wp[static_cast<size_t>(c) * kernel + j]);
        }
        const bf16* src = nullptr;
        int col = 0;
        if (c < vdim) { src = vp; col = c; }
        else if (c < vdim + kdim) { src = kp; col = c - vdim; }
        else { src = qp; col = c - vdim - kdim; }
        const int src_stride = (src == vp) ? vdim : (src == kp ? kdim : qdim);
        float hist[8];
        for (int r = 0; r < rows; ++r) {
            hist[r] = bf16_to_f32(sp[static_cast<size_t>(r) * conv_dim + c]);
        }
        for (int t = 0; t < tokens; ++t) {
            const float x = bf16_to_f32(src[static_cast<size_t>(t) * src_stride + col]);
            float acc = 0.0f;
            for (int r = 0; r < rows; ++r) acc += hist[r] * w[r];
            acc += x * w[rows];
            // SiLU
            const float y = acc / (1.0f + sycl::exp(-acc));
            op[static_cast<size_t>(t) * conv_dim + c] = f32_to_bf16(y);
            for (int r = 0; r + 1 < rows; ++r) hist[r] = hist[r + 1];
            hist[rows - 1] = x;
        }
        for (int r = 0; r < rows; ++r) {
            sp[static_cast<size_t>(r) * conv_dim + c] = f32_to_bf16(hist[r]);
        }
    });
}

void dory2_gdp_norm_qk(Context& ctx, const Tensor& conv_out, Tensor& qkn,
                       int tokens, int m, int vdim, int kdim, int qdim, int hk, int dk) {
    if (tokens <= 0) return;
    const int conv_dim = vdim + kdim + qdim;
    const int k_off = vdim;
    const int q_off = vdim + kdim;
    const int k_rows = m * hk;
    const int total_vecs = k_rows + hk;
    // qkn row layout: [k rows: m*hk rows of dk (= kdim elements)][q rows: hk*dk (= qdim)].
    const int qkn_row = kdim + qdim;
    const int q_kn_off = kdim;
    const auto* cp = conv_out.data_as<bf16>();
    auto* op = qkn.data_as<bf16>();
    ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(tokens) * total_vecs),
                             [=](sycl::id<1> idx) {
        const size_t id = idx[0];
        const int t = static_cast<int>(id / static_cast<size_t>(total_vecs));
        const int vec = static_cast<int>(id % static_cast<size_t>(total_vecs));
        const bool is_q = (vec >= k_rows);
        const int head_row = is_q ? (vec - k_rows) : vec;  // [s][hk] flattened or hk
        const bf16* src = is_q
            ? cp + static_cast<size_t>(t) * conv_dim + q_off + static_cast<size_t>(head_row) * dk
            : cp + static_cast<size_t>(t) * conv_dim + k_off + static_cast<size_t>(head_row) * dk;
        bf16* dst = op + static_cast<size_t>(t) * qkn_row +
                    (is_q ? (static_cast<size_t>(q_kn_off) + static_cast<size_t>(head_row) * dk)
                          : static_cast<size_t>(head_row) * dk);
        float sum_sq = 0.0f;
        for (int d = 0; d < dk; ++d) {
            const float v = bf16_to_f32(src[d]);
            sum_sq += v * v;
        }
        const float inv = sycl::rsqrt(sum_sq + 1e-6f);
        for (int d = 0; d < dk; ++d) {
            dst[d] = f32_to_bf16(bf16_to_f32(src[d]) * inv);
        }
    });
}

namespace {

// One work-item per (value head, value dimension) looping sequentially over
// tokens, with the DK state column kept in private registers.
template <int M, int HV, int HK, int DK, int DV>
void dory2_gdp_scan_impl(Context& ctx, const Tensor& qkn, const Tensor& conv_out,
                         const Tensor& a_out, const Tensor& b_out, const Tensor& a_log,
                         const Tensor& dt_bias, Tensor& state_f32, Tensor& out_bf16,
                         int tokens) {
    constexpr int conv_dim = M * HV * DV + M * HK * DK + HK * DK;
    constexpr int qkn_row = M * HK * DK + HK * DK;
    constexpr int hv_per_hk = HV / HK;
    constexpr float scale = 0.125f;  // 1 / sqrt(DK)

    const auto* qp = qkn.data_as<bf16>();
    const auto* cp = conv_out.data_as<bf16>();
    const auto* ap = a_out.data_as<bf16>();
    const auto* bp = b_out.data_as<bf16>();
    const auto* alp = a_log.data_as<bf16>();
    const auto* dtp = dt_bias.data_as<bf16>();
    auto* state = state_f32.data_as<float>();
    auto* out = out_bf16.data_as<bf16>();

    const size_t total = static_cast<size_t>(HV) * static_cast<size_t>(DV);
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> gid) {
        const size_t id = gid[0];
        const int dv = static_cast<int>(id % static_cast<size_t>(DV));
        const int hv = static_cast<int>(id / static_cast<size_t>(DV));
        const int hk = hv / hv_per_hk;

        const float neg_exp_a = -sycl::exp(bf16_to_f32(alp[hv]));
        const float dtb = bf16_to_f32(dtp[hv]);

        float* S = state + static_cast<size_t>(hv) * DK * DV;
        float s_col[DK];
        for (int k = 0; k < DK; ++k) {
            s_col[k] = S[k * DV + dv];
        }

        for (int t = 0; t < tokens; ++t) {
            const float a_in = bf16_to_f32(ap[static_cast<size_t>(t) * HV + hv]) + dtb;
            const float sp = a_in > 20.0f
                                 ? a_in
                                 : (a_in < -20.0f ? sycl::exp(a_in) : sycl::log1p(sycl::exp(a_in)));
            const float g0 = sycl::exp(neg_exp_a * sp);

            const bf16* q_row = qp + static_cast<size_t>(t) * qkn_row + M * HK * DK +
                                static_cast<size_t>(hk) * DK;
            const bf16* conv_v = cp + static_cast<size_t>(t) * conv_dim;  // v slice at offset 0

            float result = 0.0f;
            for (int s = 0; s < M; ++s) {
                const float beta = 1.0f / (1.0f + sycl::exp(-bf16_to_f32(
                    bp[static_cast<size_t>(t) * (M * HV) + static_cast<size_t>(s) * HV + hv])));
                const bf16* k_row = qp + static_cast<size_t>(t) * qkn_row +
                                    (static_cast<size_t>(s) * HK + hk) * DK;
                const float v_val = bf16_to_f32(
                    conv_v[(static_cast<size_t>(s) * HV + hv) * DV + dv]);
                if (s == 0) {
                    for (int k = 0; k < DK; ++k) s_col[k] *= g0;
                }
                float acc = 0.0f;
                for (int k = 0; k < DK; ++k) acc += s_col[k] * bf16_to_f32(k_row[k]);
                const float d = (v_val - acc) * beta;
                for (int k = 0; k < DK; ++k) s_col[k] += bf16_to_f32(k_row[k]) * d;
                if (s == M - 1) {
                    float o = 0.0f;
                    for (int k = 0; k < DK; ++k) o += s_col[k] * bf16_to_f32(q_row[k]);
                    result = o * scale;
                }
            }
            out[(static_cast<size_t>(t) * HV + hv) * DV + dv] = f32_to_bf16(result);
        }
        for (int k = 0; k < DK; ++k) {
            S[k * DV + dv] = s_col[k];
        }
    });
}

}  // namespace

void dory2_gdp_scan(Context& ctx, const Tensor& qkn, const Tensor& conv_out,
                    const Tensor& a_out, const Tensor& b_out, const Tensor& a_log,
                    const Tensor& dt_bias, Tensor& state_f32, Tensor& out_bf16,
                    int tokens, int m, int hv, int hk, int dk, int dv) {
    if (tokens <= 0) return;
    if (m != kGdpM || hv != kGdpHv || hk != kGdpHk || dk != kGdpDk || dv != kGdpDv) {
        throw std::invalid_argument("dory2_gdp_scan: unsupported GDP geometry");
    }
    dory2_gdp_scan_impl<kGdpM, kGdpHv, kGdpHk, kGdpDk, kGdpDv>(
        ctx, qkn, conv_out, a_out, b_out, a_log, dt_bias, state_f32, out_bf16, tokens);
}

void dory2_gdp_gate_norm(Context& ctx, const Tensor& scan_out, const Tensor& z,
                         const Tensor& norm_w, Tensor& out, int tokens, int groups,
                         int group_dim, float eps) {
    if (tokens <= 0 || groups <= 0 || group_dim <= 0) return;
    const auto* sp = scan_out.data_as<bf16>();
    const auto* zp = z.data_as<bf16>();
    const auto* wp = norm_w.data_as<bf16>();
    auto* op = out.data_as<bf16>();
    const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(groups);
    ctx.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> gid) {
        const size_t id = gid[0];
        const int g = static_cast<int>(id % static_cast<size_t>(groups));
        const int t = static_cast<int>(id / static_cast<size_t>(groups));
        const size_t base = (static_cast<size_t>(t) * groups + g) * static_cast<size_t>(group_dim);
        const size_t w_base = static_cast<size_t>(g) * static_cast<size_t>(group_dim);
        float sum_sq = 0.0f;
        for (int i = 0; i < group_dim; ++i) {
            const float o = bf16_to_f32(sp[base + i]);
            const float zv = bf16_to_f32(zp[base + i]);
            const float silu = zv / (1.0f + sycl::exp(-zv));
            const float xf = o * silu;
            sum_sq += xf * xf;
        }
        const float inv = sycl::rsqrt(sum_sq / static_cast<float>(group_dim) + eps);
        for (int i = 0; i < group_dim; ++i) {
            const float o = bf16_to_f32(sp[base + i]);
            const float zv = bf16_to_f32(zp[base + i]);
            const float silu = zv / (1.0f + sycl::exp(-zv));
            const float xf = o * silu;
            op[base + i] = f32_to_bf16(xf * inv * bf16_to_f32(wp[w_base + i]));
        }
    });
}

}  // namespace ops
