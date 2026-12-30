#include "../TestCommon.hpp"
#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "models/mistral_large5/MistralLarge5ExpertCache.hpp"
#include "ops/mistral_large5/MistralLarge5CpuExpertOps.hpp"
#include "ops/mistral_large5/MistralLarge5L0Ops.hpp"
#include "ops/mistral_large5/MistralLarge5Ops.hpp"
#include "ops/MlxAffineLinear.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/Tokenizer.hpp"
#include <aurex/ops_hc_moe.hpp>
#include <aurex/ops_mlx_quant.hpp>
#include <aurex/ops_mxfp4.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;

void check_close(const char* name, const std::vector<float>& got,
                 const std::vector<float>& ref, float atol, float rtol) {
    if (got.size() != ref.size()) {
        std::printf("[FAIL] %s: size %zu vs %zu\n", name, got.size(), ref.size());
        ++g_failures;
        return;
    }
    int mism = 0, nan_inf = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++nan_inf; continue; }
        const float d = std::abs(got[i] - ref[i]);
        max_abs = std::max(max_abs, d);
        if (d > atol + rtol * std::abs(ref[i])) ++mism;
    }
    if (mism > 0 || nan_inf > 0) {
        std::printf("[FAIL] %s: mism=%d/%zu nan_inf=%d max_abs=%.6f\n",
                    name, mism, got.size(), nan_inf, max_abs);
        ++g_failures;
    } else {
        std::printf("[PASS] %s: max_abs=%.6f\n", name, max_abs);
    }
}

void check_close_bf16(const char* name, const std::vector<bf16>& got,
                      const std::vector<float>& ref, float atol, float rtol) {
    std::vector<float> gf(got.size());
    for (size_t i = 0; i < got.size(); ++i) gf[i] = static_cast<float>(got[i]);
    check_close(name, gf, ref, atol, rtol);
}

inline float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x * sig(x); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void test_wide_and_clamped_relu2(Context& ctx) {
    const int T = 4, S = 3, D = 128;
    const float eps = 1e-5f, max_forget = 0.1f, clamp_scale = 16.0f;
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<bf16> emb(T * D), rl(S), wl(S), retl(S), nw(D), upd(T * D);
    for (auto& v : emb) v = bf16(dist(rng));
    for (auto& v : rl) v = bf16(dist(rng));
    for (auto& v : wl) v = bf16(dist(rng));
    for (auto& v : retl) v = bf16(dist(rng));
    for (auto& v : nw) v = bf16(0.5f + 0.5f * dist(rng));
    for (auto& v : upd) v = bf16(dist(rng));

    Tensor t_emb = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    Tensor t_st = Tensor::allocate(ctx, {T, S, D}, aila::DType::bf16);
    Tensor t_rl = Tensor::allocate(ctx, {S}, aila::DType::bf16);
    Tensor t_wl = Tensor::allocate(ctx, {S}, aila::DType::bf16);
    Tensor t_retl = Tensor::allocate(ctx, {S}, aila::DType::bf16);
    Tensor t_nw = Tensor::allocate(ctx, {D}, aila::DType::bf16);
    Tensor t_out = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    Tensor t_upd = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
    ctx.memcpy_h2d(t_emb.data(), emb.data(), emb.size() * 2);
    ctx.memcpy_h2d(t_rl.data(), rl.data(), rl.size() * 2);
    ctx.memcpy_h2d(t_wl.data(), wl.data(), wl.size() * 2);
    ctx.memcpy_h2d(t_retl.data(), retl.data(), retl.size() * 2);
    ctx.memcpy_h2d(t_nw.data(), nw.data(), nw.size() * 2);
    ctx.memcpy_h2d(t_upd.data(), upd.data(), upd.size() * 2);

    ops::wide_residual_init(ctx, t_emb, t_st, T, S, D);
    ops::wide_read_rms_norm(ctx, t_st, t_rl, t_nw, t_out, T, S, D, eps);
    ops::wide_write_inplace(ctx, t_st, t_upd, t_wl, t_retl, T, S, D, max_forget);
    ctx.synchronize();

    std::vector<bf16> got_out(T * D), got_st(T * S * D);
    ctx.memcpy_d2h(got_out.data(), t_out.data(), got_out.size() * 2);
    ctx.memcpy_d2h(got_st.data(), t_st.data(), got_st.size() * 2);

    std::vector<float> ref_out(T * D), ref_st(T * S * D);
    for (int t = 0; t < T; ++t) {
        std::vector<float> mix(D, 0.0f);
        float sq = 0.0f;
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) {
                float f = static_cast<float>(bf16(sig(static_cast<float>(rl[s]))));
                acc += static_cast<float>(emb[t * D + d]) * f;
                float w = 2.0f * sig(static_cast<float>(wl[s]));
                float r = 1.0f - max_forget * sig(-static_cast<float>(retl[s]));
                ref_st[(t * S + s) * D + d] = static_cast<float>(emb[t * D + d]) * r +
                                              static_cast<float>(upd[t * D + d]) * w;
            }
            float m = static_cast<float>(bf16(acc));
            mix[d] = m;
            sq += m * m;
        }
        float inv = 1.0f / std::sqrt(sq / D + eps);
        for (int d = 0; d < D; ++d) {
            ref_out[t * D + d] = mix[d] * inv * static_cast<float>(nw[d]);
        }
    }
    check_close_bf16("wide_read_rms_norm", got_out, ref_out, 2e-2f, 2e-2f);
    check_close_bf16("wide_write_inplace", got_st, ref_st, 2e-2f, 2e-2f);

    std::vector<bf16> cr_in = {bf16(-30.0f), bf16(-1.0f), bf16(0.0f), bf16(0.5f), bf16(5.0f), bf16(25.0f), bf16(200.0f)};
    Tensor t_ci = Tensor::allocate(ctx, {static_cast<int64_t>(cr_in.size())}, aila::DType::bf16);
    Tensor t_co = Tensor::allocate(ctx, {static_cast<int64_t>(cr_in.size())}, aila::DType::bf16);
    ctx.memcpy_h2d(t_ci.data(), cr_in.data(), cr_in.size() * 2);
    ops::clamped_relu2_bf16(ctx, t_ci, t_co, static_cast<int64_t>(cr_in.size()), clamp_scale);
    ctx.synchronize();
    std::vector<bf16> got_cr(cr_in.size());
    ctx.memcpy_d2h(got_cr.data(), t_co.data(), got_cr.size() * 2);
    std::vector<float> ref_cr(cr_in.size());
    for (size_t i = 0; i < cr_in.size(); ++i) {
        float c = static_cast<float>(bf16(clamp_scale * std::tanh(static_cast<float>(cr_in[i]) / clamp_scale)));
        float r = std::max(c, 0.0f);
        ref_cr[i] = static_cast<float>(bf16(r * r));
    }
    check_close_bf16("clamped_relu2_bf16", got_cr, ref_cr, 1e-2f, 2e-2f);
}

void test_gdp_conv_and_scan(Context& ctx) {
    const int T = 6, H = 4, nh = 3, kd = 128, vd = 64, K = 4;
    const int q_dim = H * kd, k_dim = H * nh * kd, v_dim = H * nh * vd, o_dim = H * vd;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<bf16> v(n);
        for (auto& x : v) x = bf16(dist(rng));
        return v;
    };
    auto q_in = rand_bf16(T * q_dim), k_in = rand_bf16(T * k_dim), v_in = rand_bf16(T * v_dim);
    auto qw = rand_bf16(q_dim * K), kw = rand_bf16(k_dim * K), vw = rand_bf16(v_dim * K);
    auto decay = rand_bf16(T * H), beta = rand_bf16(T * H * nh);
    auto a_log = rand_bf16(H), dt_bias = rand_bf16(H);
    auto gate = rand_bf16(T * o_dim), o_norm_w = rand_bf16(o_dim);

    auto alloc_up = [&](const std::vector<bf16>& h, std::vector<int64_t> sh) {
        Tensor t = Tensor::allocate(ctx, sh, aila::DType::bf16);
        ctx.memcpy_h2d(t.data(), h.data(), h.size() * 2);
        return t;
    };
    Tensor tq = alloc_up(q_in, {T, q_dim}), tk = alloc_up(k_in, {T, k_dim}), tv = alloc_up(v_in, {T, v_dim});
    Tensor tqw = alloc_up(qw, {q_dim, K}), tkw = alloc_up(kw, {k_dim, K}), tvw = alloc_up(vw, {v_dim, K});
    Tensor tdec = alloc_up(decay, {T, H}), tbet = alloc_up(beta, {T, H * nh});
    Tensor ta = alloc_up(a_log, {H}), tdt = alloc_up(dt_bias, {H});
    Tensor tg = alloc_up(gate, {T, o_dim}), tonw = alloc_up(o_norm_w, {o_dim});

    // Prefill run
    Tensor sq_p = Tensor::allocate(ctx, {K - 1, q_dim}, aila::DType::bf16);
    Tensor sk_p = Tensor::allocate(ctx, {K - 1, k_dim}, aila::DType::bf16);
    Tensor sv_p = Tensor::allocate(ctx, {K - 1, v_dim}, aila::DType::bf16);
    Tensor ssm_p = Tensor::allocate(ctx, {H, vd, kd}, aila::DType::f32);
    ctx.queue().memset(sq_p.data(), 0, sq_p.size_bytes());
    ctx.queue().memset(sk_p.data(), 0, sk_p.size_bytes());
    ctx.queue().memset(sv_p.data(), 0, sv_p.size_bytes());
    ctx.queue().memset(ssm_p.data(), 0, ssm_p.size_bytes());
    Tensor qc_p = Tensor::allocate(ctx, {T, q_dim}, aila::DType::bf16);
    Tensor kc_p = Tensor::allocate(ctx, {T, k_dim}, aila::DType::bf16);
    Tensor vc_p = Tensor::allocate(ctx, {T, v_dim}, aila::DType::bf16);
    Tensor o_p = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);
    Tensor on_p = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);

    ops::gdp_conv1d_silu(ctx, tq, tqw, sq_p, qc_p, T, q_dim, K);
    ops::gdp_conv1d_silu(ctx, tk, tkw, sk_p, kc_p, T, k_dim, K);
    ops::gdp_conv1d_silu(ctx, tv, tvw, sv_p, vc_p, T, v_dim, K);
    ops::gdp_householder_scan(ctx, qc_p, kc_p, vc_p, tdec, tbet, ta, tdt, ssm_p, o_p,
                              T, H, nh, kd, vd, false, 0.0f);
    ops::rms_norm_gated_group_bf16(ctx, o_p, tg, tonw, on_p, T, H, vd, 1e-5f);

    // Step-by-step decode run
    Tensor sq_d = Tensor::allocate(ctx, {K - 1, q_dim}, aila::DType::bf16);
    Tensor sk_d = Tensor::allocate(ctx, {K - 1, k_dim}, aila::DType::bf16);
    Tensor sv_d = Tensor::allocate(ctx, {K - 1, v_dim}, aila::DType::bf16);
    Tensor ssm_d = Tensor::allocate(ctx, {H, vd, kd}, aila::DType::f32);
    ctx.queue().memset(sq_d.data(), 0, sq_d.size_bytes());
    ctx.queue().memset(sk_d.data(), 0, sk_d.size_bytes());
    ctx.queue().memset(sv_d.data(), 0, sv_d.size_bytes());
    ctx.queue().memset(ssm_d.data(), 0, ssm_d.size_bytes());
    Tensor qc_d = Tensor::allocate(ctx, {T, q_dim}, aila::DType::bf16);
    Tensor kc_d = Tensor::allocate(ctx, {T, k_dim}, aila::DType::bf16);
    Tensor vc_d = Tensor::allocate(ctx, {T, v_dim}, aila::DType::bf16);
    Tensor o_d = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);
    Tensor on_d = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);
    for (int t = 0; t < T; ++t) {
        Tensor tq1 = Tensor::view(ctx, tq.data_as<bf16>() + t * q_dim, {1, q_dim}, aila::DType::bf16);
        Tensor tk1 = Tensor::view(ctx, tk.data_as<bf16>() + t * k_dim, {1, k_dim}, aila::DType::bf16);
        Tensor tv1 = Tensor::view(ctx, tv.data_as<bf16>() + t * v_dim, {1, v_dim}, aila::DType::bf16);
        Tensor tqc1 = Tensor::view(ctx, qc_d.data_as<bf16>() + t * q_dim, {1, q_dim}, aila::DType::bf16);
        Tensor tkc1 = Tensor::view(ctx, kc_d.data_as<bf16>() + t * k_dim, {1, k_dim}, aila::DType::bf16);
        Tensor tvc1 = Tensor::view(ctx, vc_d.data_as<bf16>() + t * v_dim, {1, v_dim}, aila::DType::bf16);
        Tensor td1 = Tensor::view(ctx, tdec.data_as<bf16>() + t * H, {1, H}, aila::DType::bf16);
        Tensor tb1 = Tensor::view(ctx, tbet.data_as<bf16>() + t * H * nh, {1, H * nh}, aila::DType::bf16);
        Tensor to1 = Tensor::view(ctx, o_d.data_as<bf16>() + t * o_dim, {1, o_dim}, aila::DType::bf16);
        Tensor tg1 = Tensor::view(ctx, tg.data_as<bf16>() + t * o_dim, {1, o_dim}, aila::DType::bf16);
        Tensor ton1 = Tensor::view(ctx, on_d.data_as<bf16>() + t * o_dim, {1, o_dim}, aila::DType::bf16);
        ops::gdp_conv1d_silu(ctx, tq1, tqw, sq_d, tqc1, 1, q_dim, K);
        ops::gdp_conv1d_silu(ctx, tk1, tkw, sk_d, tkc1, 1, k_dim, K);
        ops::gdp_conv1d_silu(ctx, tv1, tvw, sv_d, tvc1, 1, v_dim, K);
        ops::gdp_householder_scan(ctx, tqc1, tkc1, tvc1, td1, tb1, ta, tdt, ssm_d, to1,
                                  1, H, nh, kd, vd, false, 0.0f);
        ops::rms_norm_gated_group_bf16(ctx, to1, tg1, tonw, ton1, 1, H, vd, 1e-5f);
    }
    ctx.synchronize();
    std::vector<bf16> got_op(T * o_dim), got_od(T * o_dim);
    std::vector<float> got_op_f(T * o_dim), got_od_f(T * o_dim);
    ctx.memcpy_d2h(got_op.data(), on_p.data(), got_op.size() * 2);
    ctx.memcpy_d2h(got_od.data(), on_d.data(), got_od.size() * 2);
    for (size_t i = 0; i < got_op.size(); ++i) {
        got_op_f[i] = static_cast<float>(got_op[i]);
        got_od_f[i] = static_cast<float>(got_od[i]);
    }
    check_close("gdp_prefill_vs_decode_full", got_op_f, got_od_f, 1e-4f, 1e-4f);
}

void test_dsa_and_router(Context& ctx) {
    // 1. DSA dense split-K decode vs prefill + sparse branch
    const int nh = 16, nkv = 1, hd = 256, max_seq = 32, T = 10;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    std::vector<bf16> q(T * nh * hd), k(T * nkv * hd), v(T * nkv * hd);
    for (auto& x : q) x = bf16(dist(rng));
    for (auto& x : k) x = bf16(dist(rng));
    for (auto& x : v) x = bf16(dist(rng));

    Tensor tq = Tensor::allocate(ctx, {T, nh * hd}, aila::DType::bf16);
    Tensor tk = Tensor::allocate(ctx, {T, nkv * hd}, aila::DType::bf16);
    Tensor tv = Tensor::allocate(ctx, {T, nkv * hd}, aila::DType::bf16);
    Tensor kc = Tensor::allocate(ctx, {nkv, max_seq, hd}, aila::DType::bf16);
    Tensor vc = Tensor::allocate(ctx, {nkv, max_seq, hd}, aila::DType::bf16);
    Tensor op = Tensor::allocate(ctx, {T, nh * hd}, aila::DType::bf16);
    Tensor od = Tensor::allocate(ctx, {1, nh * hd}, aila::DType::bf16);
    ctx.memcpy_h2d(tq.data(), q.data(), q.size() * 2);
    ctx.memcpy_h2d(tk.data(), k.data(), k.size() * 2);
    ctx.memcpy_h2d(tv.data(), v.data(), v.size() * 2);

    ops::dsa_nope_mqa_attention(ctx, tq, tk, tv, kc, vc, op, 0, T, nh, nkv, hd, max_seq, nullptr, 2048);
    Tensor ql = Tensor::view(ctx, tq.data_as<bf16>() + (T - 1) * nh * hd, {1, nh * hd}, aila::DType::bf16);
    Tensor kl = Tensor::view(ctx, tk.data_as<bf16>() + (T - 1) * nkv * hd, {1, nkv * hd}, aila::DType::bf16);
    Tensor vl = Tensor::view(ctx, tv.data_as<bf16>() + (T - 1) * nkv * hd, {1, nkv * hd}, aila::DType::bf16);
    ops::dsa_nope_mqa_attention(ctx, ql, kl, vl, kc, vc, od, T - 1, 1, nh, nkv, hd, max_seq, nullptr, 2048);
    ctx.synchronize();
    std::vector<bf16> h_op(T * nh * hd), h_od(nh * hd);
    ctx.memcpy_d2h(h_op.data(), op.data(), h_op.size() * 2);
    ctx.memcpy_d2h(h_od.data(), od.data(), h_od.size() * 2);
    std::vector<float> ref_last(nh * hd);
    for (int i = 0; i < nh * hd; ++i) ref_last[i] = static_cast<float>(h_op[(T - 1) * nh * hd + i]);
    check_close_bf16("dsa_splitk_vs_prefill", h_od, ref_last, 2e-2f, 2e-2f);

    // 2. Sparse indexer + sparse MQA when S > index_topk (4)
    Tensor idx_q = Tensor::allocate(ctx, {T, 4 * 128}, aila::DType::bf16);
    Tensor idx_k = Tensor::allocate(ctx, {T, 128}, aila::DType::bf16);
    Tensor idx_w = Tensor::allocate(ctx, {T, 4}, aila::DType::f32);
    Tensor idx_kc = Tensor::allocate(ctx, {max_seq, 128}, aila::DType::bf16);
    Tensor idx_tk = Tensor::allocate(ctx, {T, 4}, aila::DType::s32);
    Tensor idx_sc = Tensor::allocate(ctx, {T, max_seq}, aila::DType::f32);
    std::vector<bf16> iq(T * 512, bf16(0.2f)), ik(T * 128, bf16(0.1f));
    std::vector<float> iw(T * 4, 1.0f);
    ctx.memcpy_h2d(idx_q.data(), iq.data(), iq.size() * 2);
    ctx.memcpy_h2d(idx_k.data(), ik.data(), ik.size() * 2);
    ctx.memcpy_h2d(idx_w.data(), iw.data(), iw.size() * 4);
    ops::dsa_indexer_cache_and_topk(ctx, idx_q, idx_k, idx_w, idx_kc, idx_tk, idx_sc, 0, T, 4, 128, max_seq, 4);
    ops::dsa_nope_mqa_attention(ctx, tq, tk, tv, kc, vc, op, 0, T, nh, nkv, hd, max_seq, &idx_tk, 4);
    ctx.synchronize();
    std::printf("[PASS] dsa_sparse_indexer_and_mqa\n");

    // 3. Router score vs logit bias space
    const int E = 16, TK = 4;
    std::vector<float> rl(E), rb(E);
    for (int e = 0; e < E; ++e) { rl[e] = (e - 8) * 0.25f; rb[e] = (E - e) * 0.05f; }
    Tensor t_rl = Tensor::allocate(ctx, {1, E}, aila::DType::f32);
    Tensor t_rb = Tensor::allocate(ctx, {E}, aila::DType::f32);
    Tensor t_id = Tensor::allocate(ctx, {1, TK}, aila::DType::s32);
    Tensor t_tw = Tensor::allocate(ctx, {1, TK}, aila::DType::f32);
    ctx.memcpy_h2d(t_rl.data(), rl.data(), E * 4);
    ctx.memcpy_h2d(t_rb.data(), rb.data(), E * 4);

    for (bool on_logit : {false, true}) {
        ops::moe_router_sigmoid_topk_f32(ctx, t_rl, t_rb, t_id, t_tw, 1, E, TK, 3.16f, on_logit);
        ctx.synchronize();
        std::vector<int32_t> gid(TK);
        std::vector<float> gw(TK);
        ctx.memcpy_d2h(gid.data(), t_id.data(), TK * 4);
        ctx.memcpy_d2h(gw.data(), t_tw.data(), TK * 4);
        std::vector<int32_t> order(E);
        for (int e = 0; e < E; ++e) order[e] = e;
        auto key = [&](int e) { return on_logit ? (rl[e] + rb[e]) : (sig(rl[e]) + rb[e]); };
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return (key(a) != key(b)) ? (key(a) > key(b)) : (a < b);
        });
        float sum = 0.0f;
        for (int k = 0; k < TK; ++k) sum += sig(rl[order[k]]);
        bool id_ok = true;
        std::vector<float> rw(TK);
        for (int k = 0; k < TK; ++k) {
            if (gid[k] != order[k]) id_ok = false;
            rw[k] = sig(rl[order[k]]) / sum * 3.16f;
        }
        if (!id_ok) {
            std::printf("[FAIL] router_%s ids mismatch\n", on_logit ? "logit" : "score");
            ++g_failures;
        } else {
            check_close(on_logit ? "router_logit_weights" : "router_score_weights", gw, rw, 1e-4f, 1e-4f);
        }
    }
}

void test_expert_cache_synthetic(Context& ctx) {
    aila::MistralLarge5CacheConfig cfg{};
    cfg.num_moe_layers = 1;
    cfg.num_experts_per_layer = 4;
    cfg.latent_size = 64;
    cfg.intermediate_size = 64;
    cfg.top_k = 2;
    cfg.clamp_scale = 16.0f;
    cfg.staging_slots = 2;
    cfg.enable_cpu_overlap = false;
    cfg.prefill_cpu_max_rows = 0;

    aila::MistralLarge5ExpertCache cache;
    std::string err;
    if (!cache.AllocateSynthetic(ctx, cfg, /*num_gpu_slots=*/2, &err)) {
        std::printf("[FAIL] expert_cache_alloc: %s\n", err.c_str());
        ++g_failures;
        return;
    }

    std::mt19937 rng(321);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    for (int e = 0; e < 4; ++e) {
        std::vector<float> w1(64 * 64), w2(64 * 64);
        for (auto& x : w1) x = dist(rng);
        for (auto& x : w2) x = dist(rng);
        std::vector<uint32_t> p1, p2;
        std::vector<uint8_t> s1, s2;
        aurex::quantize_mxfp4_host(w1.data(), 64, 64, p1, s1);
        aurex::quantize_mxfp4_host(w2.data(), 64, 64, p2, s2);
        cache.WriteSyntheticExpert(0, e, p1.data(), s1.data(), p2.data(), s2.data());
    }

    // Verify 0xFF E8M0 fail-closed rejection
    std::vector<uint8_t> bad_s(128, 127);
    bad_s[10] = 0xFFu;
    if (aila::MistralLarge5ExpertCache::ValidateNoE8m0NaN(bad_s.data(), bad_s.size())) {
        std::printf("[FAIL] e8m0_0xff_reject\n");
        ++g_failures;
    } else {
        std::printf("[PASS] e8m0_0xff_reject\n");
    }

    const int T = 6;
    std::vector<bf16> lat(T * 64);
    for (auto& x : lat) x = bf16(dist(rng) * 2.0f);
    std::vector<int32_t> ids = {0, 2, 1, 3, 0, 1, 2, 3, 1, 2, 0, 3}; // mix of GPU(0,1) and Host(2,3)
    Tensor t_lat = Tensor::allocate(ctx, {T, 64}, aila::DType::bf16);
    Tensor t_ids = Tensor::allocate(ctx, {T, 2}, aila::DType::s32);
    Tensor t_grp = Tensor::allocate(ctx, {T, 2, 64}, aila::DType::f32);
    Tensor t_dec = Tensor::allocate(ctx, {T, 2, 64}, aila::DType::f32);
    ctx.memcpy_h2d(t_lat.data(), lat.data(), lat.size() * 2);
    ctx.memcpy_h2d(t_ids.data(), ids.data(), ids.size() * 4);

    // Grouped prefill (T = 6 > 4)
    cache.ForwardLayer(ctx, 0, t_lat.data_as<bf16>(), t_ids.data_as<int32_t>(), t_grp.data_as<float>(), T);
    // Token-by-token decode (T = 1)
    for (int t = 0; t < T; ++t) {
        cache.ForwardLayer(ctx, 0,
                           t_lat.data_as<bf16>() + t * 64,
                           t_ids.data_as<int32_t>() + t * 2,
                           t_dec.data_as<float>() + t * 2 * 64, 1);
    }
    ctx.synchronize();
    std::vector<float> h_grp(T * 2 * 64), h_dec(T * 2 * 64);
    ctx.memcpy_d2h(h_grp.data(), t_grp.data(), h_grp.size() * 4);
    ctx.memcpy_d2h(h_dec.data(), t_dec.data(), h_dec.size() * 4);
    check_close("expert_cache_grouped_vs_decode", h_grp, h_dec, 1e-3f, 1e-3f);
}

bool test_real_metadata_and_tokenizer(const std::string& cli_model_dir) {
    const std::string model_dir =
        aila::test::resolve_fixture_path(cli_model_dir, "AILA_MISTRAL_LARGE5_MODEL_DIR");
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/config.json")) {
        std::printf("[SKIP] real_metadata_and_tokenizer (model dir absent; set AILA_MISTRAL_LARGE5_MODEL_DIR or pass --model <dir>)\n");
        return false;
    }
    ModelSpec spec;
    std::string err;
    if (!aila::modelspec::load_from_dir(model_dir, spec, &err)) {
        std::printf("[FAIL] modelspec: %s\n", err.c_str());
        ++g_failures;
        return true;
    }
    int n_gdp = 0, n_dsa = 0, n_moe = 0, n_dense = 0, n_none = 0;
    for (const auto& b : spec.mistral_large5.blocks) {
        if (b.mixer_type == "linear_attention") ++n_gdp;
        else if (b.mixer_type == "full_attention") ++n_dsa;
        if (b.ffn_type == "moe") ++n_moe;
        else if (b.ffn_type == "dense") ++n_dense;
        else ++n_none;
    }
    if (spec.family != ModelFamily::MistralLarge5 || !spec.is_mlx_mxfp4() ||
        n_gdp != 32 || n_dsa != 8 || n_moe != 28 || n_dense != 4 || n_none != 8 ||
        spec.mistral_large5.vocab_size != 262144) {
        std::printf("[FAIL] modelspec counts: gdp=%d dsa=%d moe=%d dense=%d none=%d vocab=%d\n",
                    n_gdp, n_dsa, n_moe, n_dense, n_none, spec.mistral_large5.vocab_size);
        ++g_failures;
    } else {
        std::printf("[PASS] modelspec: 40 layers (32 GDP, 8 DSA, 28 MoE, 4 Dense, 8 None) mxfp4\n");
    }

    Tokenizer tok;
    if (!tok.load(model_dir)) {
        std::printf("[FAIL] tekken tokenizer load failed\n");
        ++g_failures;
        return true;
    }
    if (tok.vocab_size() != 262144 || tok.special_token_id("<s>") != 1 ||
        tok.special_token_id("</s>") != 2 || tok.special_token_id("[INST]") != 3 ||
        tok.special_token_id("[/INST]") != 4 || tok.special_token_id("[THINK]") != 34 ||
        tok.special_token_id("[/THINK]") != 35 || tok.special_token_id("[MODEL_SETTINGS]") != 36 ||
        tok.special_token_id("[/MODEL_SETTINGS]") != 37) {
        std::printf("[FAIL] tekken special ids mismatch (vocab=%d)\n", tok.vocab_size());
        ++g_failures;
        return true;
    }
    const std::vector<std::string> samples = {
        "What is the capital of Australia?",
        "A car travels 180 km in 2.5 hours. 1234567890!",
        "def fib(n): return n if n < 2 else fib(n-1)+fib(n-2)",
        "今天天气很好，我们来测试中文分词！",
        "대한민국의 수도는 서울입니다."
    };
    for (const auto& s : samples) {
        auto ids = tok.encode(s);
        std::string dec = tok.decode(ids);
        if (dec != s) {
            std::printf("[FAIL] tekken roundtrip: '%s' -> '%s'\n", s.c_str(), dec.c_str());
            ++g_failures;
            return true;
        }
    }
    auto chat_ids = tok.apply_chat_template("", "What is the capital of Australia?");
    if (chat_ids.empty() || chat_ids.front() != 1 || chat_ids.back() != 4) {
        std::printf("[FAIL] tekken chat template boundaries\n");
        ++g_failures;
        return true;
    }
    std::printf("[PASS] tekken_v15: vocab=%d roundtrip=%zu chat_len=%zu\n",
                tok.vocab_size(), samples.size(), chat_ids.size());
    return true;
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 0.0) ? static_cast<float>(dot / den) : 0.0f;
}

void test_router_parallel_vs_ref(Context& ctx) {
    const int T = 4, E = 512, TK = 10;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> rl(T * E), rb(E);
    for (auto& v : rl) v = dist(rng);
    for (auto& v : rb) v = dist(rng) * 0.25f;
    // Inject exact tie at row 2 to test lower-ID tie-breaking.
    for (int e : {5, 19, 300, 501}) {
        rl[2 * E + e] = 10.0f;
        rb[e] = 0.0f;
    }
    // Inject exact all-equal row 3.
    for (int e = 0; e < E; ++e) rl[3 * E + e] = 1.5f;

    Tensor t_rl = Tensor::allocate(ctx, {T, E}, aila::DType::f32);
    Tensor t_rb = Tensor::allocate(ctx, {E}, aila::DType::f32);
    Tensor t_id = Tensor::allocate(ctx, {T, TK}, aila::DType::s32);
    Tensor t_tw = Tensor::allocate(ctx, {T, TK}, aila::DType::f32);
    ctx.memcpy_h2d(t_rl.data(), rl.data(), rl.size() * 4);
    ctx.memcpy_h2d(t_rb.data(), rb.data(), rb.size() * 4);

    for (bool on_logit : {false, true}) {
        ops::moe_router_sigmoid_topk_f32(ctx, t_rl, t_rb, t_id, t_tw, T, E, TK, 3.16f, on_logit);
        ctx.synchronize();
        std::vector<int32_t> gid(T * TK);
        std::vector<float> gw(T * TK);
        ctx.memcpy_d2h(gid.data(), t_id.data(), gid.size() * 4);
        ctx.memcpy_d2h(gw.data(), t_tw.data(), gw.size() * 4);

        bool id_ok = true;
        std::vector<float> rw(T * TK);
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> order(E);
            for (int e = 0; e < E; ++e) order[e] = e;
            auto key = [&](int e) {
                const float lg = rl[t * E + e];
                return on_logit ? (lg + rb[e]) : (sig(lg) + rb[e]);
            };
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const float ka = key(a), kb = key(b);
                return (ka != kb) ? (ka > kb) : (a < b);
            });
            float wsum = 0.0f;
            for (int k = 0; k < TK; ++k) wsum += sig(rl[t * E + order[k]]);
            for (int k = 0; k < TK; ++k) {
                if (gid[t * TK + k] != order[k]) id_ok = false;
                rw[t * TK + k] = sig(rl[t * E + order[k]]) / wsum * 3.16f;
            }
        }
        if (!id_ok) {
            std::printf("[FAIL] router_parallel_%s ids mismatch\n", on_logit ? "logit" : "score");
            ++g_failures;
        } else {
            check_close(on_logit ? "router_parallel_logit" : "router_parallel_score", gw, rw, 1e-4f, 1e-4f);
        }
    }
}

void test_mxfp4_cpu_vs_gpu(Context& ctx) {
    // 1. Realistic NemoChonk geometry (L=768, Eh=4096) with 3 tasks (2 tokens)
    const int L = 768, Eh = 4096, count = 3, tokens = 2;
    const float clamp_scale = 16.0f;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> wdist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    std::vector<std::vector<uint32_t>> p1s(count), p2s(count);
    std::vector<std::vector<uint8_t>> s1s(count), s2s(count);
    std::vector<aurex::MoeMxfp4SlotDesc> h_descs(count);
    std::vector<ops::cpu::Mxfp4CpuTask> tasks(count);
    std::vector<void*> dev_allocs;
    auto up = [&](const void* src, size_t bytes) -> void* {
        void* p = ctx.alloc_device(bytes);
        ctx.memcpy_h2d(p, src, bytes);
        dev_allocs.push_back(p);
        return p;
    };
    for (int i = 0; i < count; ++i) {
        std::vector<float> w1(static_cast<size_t>(Eh) * L), w2(static_cast<size_t>(L) * Eh);
        for (auto& v : w1) v = wdist(rng);
        for (auto& v : w2) v = wdist(rng);
        aurex::quantize_mxfp4_host(w1.data(), Eh, L, p1s[i], s1s[i]);
        aurex::quantize_mxfp4_host(w2.data(), L, Eh, p2s[i], s2s[i]);
        // Force a subnormal e=0 scale block to verify parity.
        if (i == 0) {
            s1s[i][0] = 0u;
            s2s[i][0] = 0u;
        }
        h_descs[i].w1_weight = static_cast<const uint32_t*>(up(p1s[i].data(), p1s[i].size() * 4));
        h_descs[i].w1_scales = static_cast<const uint8_t*>(up(s1s[i].data(), s1s[i].size()));
        h_descs[i].w2_weight = static_cast<const uint32_t*>(up(p2s[i].data(), p2s[i].size() * 4));
        h_descs[i].w2_scales = static_cast<const uint8_t*>(up(s2s[i].data(), s2s[i].size()));

        tasks[i].slot.w1_weight = p1s[i].data();
        tasks[i].slot.w1_scales = s1s[i].data();
        tasks[i].slot.w2_weight = p2s[i].data();
        tasks[i].slot.w2_scales = s2s[i].data();
        tasks[i].token = (i == 2) ? 1 : 0;
    }

    std::vector<bf16> x(tokens * L);
    for (auto& v : x) v = bf16(xdist(rng));
    std::vector<int> sel = {0, 1, 2}, ranks = {0, 1, 0}, toks = {0, 0, 1};

    Tensor t_x = Tensor::allocate(ctx, {tokens, L}, aila::DType::bf16);
    Tensor t_h = Tensor::allocate(ctx, {count, Eh}, aila::DType::bf16);
    Tensor t_out = Tensor::allocate(ctx, {tokens, 2, L}, aila::DType::f32);
    auto* d_descs = static_cast<aurex::MoeMxfp4SlotDesc*>(up(h_descs.data(), count * sizeof(aurex::MoeMxfp4SlotDesc)));
    auto* d_sel = static_cast<int*>(up(sel.data(), count * 4));
    auto* d_ranks = static_cast<int*>(up(ranks.data(), count * 4));
    auto* d_toks = static_cast<int*>(up(toks.data(), count * 4));
    ctx.memcpy_h2d(t_x.data(), x.data(), x.size() * 2);
    ctx.queue().memset(t_out.data(), 0, t_out.size_bytes());

    aurex::moe_mxfp4_w1_clamped_relu2_bf16(
        ctx.aurex(), d_descs, d_sel, d_toks, t_x.data_as<bf16>(), t_h.data_as<bf16>(), count, L, Eh, clamp_scale);
    aurex::moe_mxfp4_w2_to_rank_f32(
        ctx.aurex(), d_descs, d_sel, d_ranks, d_toks, t_h.data_as<bf16>(), t_out.data_as<float>(), count, 2, Eh, L);
    ctx.synchronize();

    std::vector<float> gpu_raw(tokens * 2 * L);
    ctx.memcpy_d2h(gpu_raw.data(), t_out.data(), gpu_raw.size() * 4);
    std::vector<float> gpu_ref(count * L);
    for (int i = 0; i < count; ++i) {
        const size_t src_off = (static_cast<size_t>(toks[i]) * 2 + ranks[i]) * L;
        std::copy(gpu_raw.begin() + src_off, gpu_raw.begin() + src_off + L, gpu_ref.begin() + static_cast<size_t>(i) * L);
    }

    ops::cpu::CpuTilePool pool(4, 3);
    std::vector<float> cpu_f32(count * L), cpu_q8(count * L);
    ops::cpu::mxfp4_cpu_expert_batch_forward(
        tasks.data(), count, x.data(), tokens, cpu_f32.data(), L, Eh, clamp_scale, &pool, /*exact_f32=*/true);
    ops::cpu::mxfp4_cpu_expert_batch_forward(
        tasks.data(), count, x.data(), tokens, cpu_q8.data(), L, Eh, clamp_scale, &pool, /*exact_f32=*/false);

    const float cos_f32 = cosine_sim(cpu_f32, gpu_ref);
    const float cos_q8 = cosine_sim(cpu_q8, gpu_ref);
    float max_f32 = 0.0f, max_q8 = 0.0f;
    for (size_t i = 0; i < gpu_ref.size(); ++i) {
        max_f32 = std::max(max_f32, std::abs(cpu_f32[i] - gpu_ref[i]));
        max_q8 = std::max(max_q8, std::abs(cpu_q8[i] - gpu_ref[i]));
    }
    if (cos_f32 < 0.9999f || max_f32 > 1e-2f) {
        std::printf("[FAIL] mxfp4_cpu_exact_f32_vs_gpu: cos=%.6f max_abs=%.6f\n", cos_f32, max_f32);
        ++g_failures;
    } else {
        std::printf("[PASS] mxfp4_cpu_exact_f32_vs_gpu: cos=%.6f max_abs=%.6f\n", cos_f32, max_f32);
    }
    if (cos_q8 < 0.999f) {
        std::printf("[FAIL] mxfp4_cpu_q8_vs_gpu: cos=%.6f max_abs=%.6f\n", cos_q8, max_q8);
        ++g_failures;
    } else {
        std::printf("[PASS] mxfp4_cpu_q8_vs_gpu: cos=%.6f max_abs=%.6f\n", cos_q8, max_q8);
    }

    // 2. Column-major W2 transpose roundtrip (bit-exact) + exact sparse CPU vs GPU parity
    bool rt_ok = true;
    std::vector<ops::cpu::Mxfp4CpuTask> col_tasks = tasks;
    std::vector<std::vector<uint8_t>> w2_col_w(count), w2_col_s(count);
    for (int i = 0; i < count; ++i) {
        const auto* sw = reinterpret_cast<const uint8_t*>(p2s[i].data());
        const size_t wb = p2s[i].size() * 4;
        const size_t sb = s2s[i].size();
        w2_col_w[i].resize(wb);
        w2_col_s[i].resize(sb);
        ops::cpu::transpose_mxfp4_w2_row_to_col(sw, s2s[i].data(), w2_col_w[i].data(), w2_col_s[i].data(), L, Eh);
        std::vector<uint8_t> rt_w(wb), rt_s(sb);
        ops::cpu::transpose_mxfp4_w2_col_to_row(w2_col_w[i].data(), w2_col_s[i].data(), rt_w.data(), rt_s.data(), L, Eh);
        if (std::memcmp(sw, rt_w.data(), wb) != 0 || std::memcmp(s2s[i].data(), rt_s.data(), sb) != 0) {
            rt_ok = false;
        }
        col_tasks[i].slot.w2_weight = reinterpret_cast<const uint32_t*>(w2_col_w[i].data());
        col_tasks[i].slot.w2_scales = w2_col_s[i].data();
        col_tasks[i].slot.w2_col_major = true;
    }
    if (!rt_ok) {
        std::printf("[FAIL] mxfp4_w2_transpose_roundtrip\n");
        ++g_failures;
    } else {
        std::printf("[PASS] mxfp4_w2_transpose_roundtrip: bit-exact\n");
    }
    std::vector<float> cpu_col(count * L);
    ops::cpu::mxfp4_cpu_expert_batch_forward(
        col_tasks.data(), count, x.data(), tokens, cpu_col.data(), L, Eh, clamp_scale, &pool, /*exact_f32=*/false);
    const float cos_col = cosine_sim(cpu_col, gpu_ref);
    float max_col = 0.0f;
    for (size_t i = 0; i < gpu_ref.size(); ++i) max_col = std::max(max_col, std::abs(cpu_col[i] - gpu_ref[i]));
    if (cos_col < 0.9999f) {
        std::printf("[FAIL] mxfp4_cpu_col_sparse_vs_gpu: cos=%.6f max_abs=%.6f\n", cos_col, max_col);
        ++g_failures;
    } else {
        std::printf("[PASS] mxfp4_cpu_col_sparse_vs_gpu: cos=%.6f max_abs=%.6f\n", cos_col, max_col);
    }

    // 3. Standalone CPU W2_col-only from GPU W1 BF16 h vs GPU W2
    std::vector<bf16> gpu_h(static_cast<size_t>(count) * Eh);
    ctx.memcpy_d2h(gpu_h.data(), t_h.data(), gpu_h.size() * 2);
    std::vector<float> cpu_w2_only(static_cast<size_t>(count) * L, 0.0f);
    std::vector<ops::cpu::Mxfp4CpuW2OnlyTask> w2_tasks(count);
    for (int i = 0; i < count; ++i) {
        w2_tasks[i].w2_weight = reinterpret_cast<const uint32_t*>(w2_col_w[i].data());
        w2_tasks[i].w2_scales = w2_col_s[i].data();
        w2_tasks[i].h_bf16 = gpu_h.data() + static_cast<size_t>(i) * Eh;
        w2_tasks[i].out_ptr = cpu_w2_only.data() + static_cast<size_t>(i) * L;
    }
    ops::cpu::mxfp4_cpu_w2_col_batch_forward(w2_tasks.data(), count, nullptr, L, Eh, &pool);
    const float cos_w2 = cosine_sim(cpu_w2_only, gpu_ref);
    float max_w2 = 0.0f;
    for (size_t i = 0; i < gpu_ref.size(); ++i) max_w2 = std::max(max_w2, std::abs(cpu_w2_only[i] - gpu_ref[i]));
    if (cos_w2 < 0.9999f) {
        std::printf("[FAIL] mxfp4_cpu_w2_col_only_vs_gpu: cos=%.6f max_abs=%.6f\n", cos_w2, max_w2);
        ++g_failures;
    } else {
        std::printf("[PASS] mxfp4_cpu_w2_col_only_vs_gpu: cos=%.6f max_abs=%.6f\n", cos_w2, max_w2);
    }

    for (void* p : dev_allocs) ctx.free_device(p);
}

void test_adaptive_swap_roundtrip(Context& ctx) {
    aila::MistralLarge5CacheConfig cfg{};
    cfg.num_moe_layers = 2;
    cfg.num_experts_per_layer = 6;
    cfg.latent_size = 64;
    cfg.intermediate_size = 64;
    cfg.top_k = 2;
    cfg.clamp_scale = 16.0f;
    cfg.staging_slots = 4;
    cfg.enable_cpu_overlap = false;
    cfg.use_large_pages = false;
    cfg.candidate_min_usage = 2.0f;
    cfg.hysteresis_threshold = 1.5f;

    aila::MistralLarge5ExpertCache cache;
    std::string err;
    if (!cache.AllocateSynthetic(ctx, cfg, /*num_gpu_slots=*/4, &err)) {
        std::printf("[FAIL] adaptive_swap_alloc: %s\n", err.c_str());
        ++g_failures;
        return;
    }
    std::mt19937 rng(555);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < 6; ++e) {
            std::vector<float> w1(64 * 64), w2(64 * 64);
            for (auto& v : w1) v = dist(rng);
            for (auto& v : w2) v = dist(rng);
            std::vector<uint32_t> p1, p2;
            std::vector<uint8_t> s1, s2;
            aurex::quantize_mxfp4_host(w1.data(), 64, 64, p1, s1);
            aurex::quantize_mxfp4_host(w2.data(), 64, 64, p2, s2);
            cache.WriteSyntheticExpert(l, e, p1.data(), s1.data(), p2.data(), s2.data());
        }
    }

    // Record baseline output for all 6 experts in layer 0.
    std::vector<bf16> lat(64);
    for (auto& v : lat) v = bf16(dist(rng) * 2.0f);
    Tensor t_lat = Tensor::allocate(ctx, {1, 64}, aila::DType::bf16);
    Tensor t_ids = Tensor::allocate(ctx, {1, 2}, aila::DType::s32);
    Tensor t_out = Tensor::allocate(ctx, {1, 2, 64}, aila::DType::f32);
    ctx.memcpy_h2d(t_lat.data(), lat.data(), lat.size() * 2);

    auto run_pair = [&](int e0, int e1) -> std::vector<float> {
        int32_t pair[2] = {e0, e1};
        ctx.memcpy_h2d(t_ids.data(), pair, 8);
        cache.ForwardLayer(ctx, 0, t_lat.data_as<bf16>(), t_ids.data_as<int32_t>(), t_out.data_as<float>(), 1);
        ctx.synchronize();
        std::vector<float> out(128);
        ctx.memcpy_d2h(out.data(), t_out.data(), out.size() * 4);
        return out;
    };
    const auto base01 = run_pair(0, 1);
    const auto base23 = run_pair(2, 3);
    const auto base45 = run_pair(4, 5);

    // Push cold experts 4 and 5 well above victims 0 and 1.
    for (int i = 0; i < 6; ++i) {
        int32_t hot[2] = {4, 5};
        cache.ObserveRouting(0, hot, 2, 1.0f);
    }
    cache.BeginSwapsAsync(/*max_per_layer=*/2, /*max_total=*/4);
    cache.CompletePendingSwaps();

    if (cache.GetSlot(0, 4) < 0 || cache.GetSlot(0, 5) < 0 ||
        cache.GetSlot(0, 0) >= 0 || cache.GetSlot(0, 1) >= 0) {
        std::printf("[FAIL] adaptive_swap_residency: s0=%d s1=%d s4=%d s5=%d\n",
                    cache.GetSlot(0, 0), cache.GetSlot(0, 1), cache.GetSlot(0, 4), cache.GetSlot(0, 5));
        ++g_failures;
        return;
    }

    const auto after01 = run_pair(0, 1); // evicted victims now served via full GPU staging
    const auto after23 = run_pair(2, 3);
    const auto after45 = run_pair(4, 5); // promoted W1 hits served via GPU W1 + CPU W2_col
    check_close("adaptive_swap_roundtrip_01", after01, base01, 1e-4f, 1e-4f);
    check_close("adaptive_swap_roundtrip_23", after23, base23, 1e-4f, 1e-4f);
    check_close("adaptive_swap_roundtrip_45", after45, base45, 1e-4f, 1e-4f);
}

void test_hetero_async_vs_sync_parity(Context& ctx) {
    aila::MistralLarge5CacheConfig cfg{};
    cfg.num_moe_layers = 2;
    cfg.num_experts_per_layer = 4;
    cfg.latent_size = 64;
    cfg.intermediate_size = 64;
    cfg.top_k = 2;
    cfg.clamp_scale = 16.0f;
    cfg.staging_slots = 2;
    cfg.use_large_pages = false;
    cfg.enable_adaptive_swap = false;
    cfg.enable_cpu_overlap = true;
    cfg.cpu_threads = 2;
    cfg.cpu_exact_f32 = true;

    aila::MistralLarge5ExpertCache cache_async;
    std::string err;
    if (!cache_async.AllocateSynthetic(ctx, cfg, /*num_gpu_slots=*/4, &err)) {
        std::printf("[FAIL] hetero_alloc: %s\n", err.c_str());
        ++g_failures;
        return;
    }

    std::mt19937 rng(888);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < 4; ++e) {
            std::vector<float> w1(64 * 64), w2(64 * 64);
            for (auto& v : w1) v = dist(rng);
            for (auto& v : w2) v = dist(rng);
            std::vector<uint32_t> p1, p2;
            std::vector<uint8_t> s1, s2;
            aurex::quantize_mxfp4_host(w1.data(), 64, 64, p1, s1);
            aurex::quantize_mxfp4_host(w2.data(), 64, 64, p2, s2);
            cache_async.WriteSyntheticExpert(l, e, p1.data(), s1.data(), p2.data(), s2.data());
        }
    }

    std::vector<bf16> lat(64), nw(64, bf16(1.0f));
    for (auto& v : lat) v = bf16(dist(rng) * 2.0f);
    std::vector<float> tw = {0.6f, 0.4f};
    Tensor t_lat = Tensor::allocate(ctx, {1, 64}, aila::DType::bf16);
    Tensor t_nw = Tensor::allocate(ctx, {64}, aila::DType::bf16);
    Tensor t_tw = Tensor::allocate(ctx, {1, 2}, aila::DType::f32);
    Tensor t_ids = Tensor::allocate(ctx, {1, 2}, aila::DType::s32);
    Tensor t_acc_s = Tensor::allocate(ctx, {1, 2, 64}, aila::DType::f32);
    Tensor t_acc_a = Tensor::allocate(ctx, {1, 2, 64}, aila::DType::f32);
    Tensor t_y_s = Tensor::allocate(ctx, {1, 64}, aila::DType::bf16);
    Tensor t_y_a = Tensor::allocate(ctx, {1, 64}, aila::DType::bf16);
    ctx.memcpy_h2d(t_lat.data(), lat.data(), lat.size() * 2);
    ctx.memcpy_h2d(t_nw.data(), nw.data(), nw.size() * 2);
    ctx.memcpy_h2d(t_tw.data(), tw.data(), tw.size() * 4);

    // Run 3 consecutive mixed-hit/miss layers to exercise both pinned CPU output banks.
    const int32_t seq_ids[3][2] = {{0, 2}, {1, 3}, {2, 3}};
    for (int step = 0; step < 3; ++step) {
        const int moe_idx = step & 1;
        ctx.memcpy_h2d(t_ids.data(), seq_ids[step], 8);
        cache_async.ForwardLayer(ctx, moe_idx, t_lat.data_as<bf16>(), t_ids.data_as<int32_t>(), t_acc_s.data_as<float>(), 1);
        ops::moe_weighted_sum_rmsnorm_bf16(ctx, t_acc_s, t_tw, t_nw, t_y_s, 1, 2, 64, 1e-5f);

        cache_async.StartDecodeLayerAsync(ctx, moe_idx, t_lat.data_as<bf16>(), t_ids.data_as<int32_t>(), 1);
        cache_async.SubmitDecodeGpuHits(ctx, moe_idx, t_lat.data_as<bf16>(), t_acc_a.data_as<float>());
        const float* cpu_host_ptr = nullptr;
        const uint64_t cpu_mask = cache_async.JoinDecodeCpuCold(&cpu_host_ptr);
        ops::moe_weighted_sum_rmsnorm_hetero_bf16(
            ctx, t_acc_a, cpu_host_ptr, cpu_mask, t_tw, t_nw, t_y_a, 1, 2, 64, 1e-5f);
        if (cpu_mask != 0ULL) cache_async.RecordCpuOutConsumer(ctx);
        ctx.synchronize();

        std::vector<bf16> hs(64), ha(64);
        ctx.memcpy_d2h(hs.data(), t_y_s.data(), 128);
        ctx.memcpy_d2h(ha.data(), t_y_a.data(), 128);
        std::vector<float> ref(64);
        for (int i = 0; i < 64; ++i) ref[i] = static_cast<float>(hs[i]);
        char label[64];
        std::snprintf(label, sizeof(label), "hetero_async_vs_sync_step%d", step);
        check_close_bf16(label, ha, ref, 2e-2f, 2e-2f);
    }
}

void test_mlx8_f16_vs_f32(Context& ctx) {
    const int N = 128, K = 256, gs = 64;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> w_f(static_cast<size_t>(N) * K);
    for (auto& v : w_f) v = dist(rng);

    std::vector<uint32_t> w_pack;
    std::vector<float> s_f32, b_f32;
    aurex::quantize_mlx_affine_host(w_f.data(), N, K, 8, gs, w_pack, s_f32, b_f32);

    std::vector<sycl::half> s_f16(s_f32.size()), b_f16(b_f32.size());
    std::vector<float> s_ref(s_f32.size()), b_ref(b_f32.size());
    for (size_t i = 0; i < s_f32.size(); ++i) {
        s_f16[i] = sycl::half(s_f32[i]);
        b_f16[i] = sycl::half(b_f32[i]);
        s_ref[i] = static_cast<float>(s_f16[i]);
        b_ref[i] = static_cast<float>(b_f16[i]);
    }

    const int k_words = K / 4;
    const int g_cols = K / gs;
    Tensor tw = Tensor::allocate(ctx, {N, k_words}, aila::DType::u32);
    Tensor ts16 = Tensor::allocate(ctx, {N, g_cols}, aila::DType::f16);
    Tensor tb16 = Tensor::allocate(ctx, {N, g_cols}, aila::DType::f16);
    Tensor ts32 = Tensor::allocate(ctx, {N, g_cols}, aila::DType::f32);
    Tensor tb32 = Tensor::allocate(ctx, {N, g_cols}, aila::DType::f32);
    ctx.memcpy_h2d(tw.data(), w_pack.data(), w_pack.size() * 4);
    ctx.memcpy_h2d(ts16.data(), s_f16.data(), s_f16.size() * 2);
    ctx.memcpy_h2d(tb16.data(), b_f16.data(), b_f16.size() * 2);
    ctx.memcpy_h2d(ts32.data(), s_ref.data(), s_ref.size() * 4);
    ctx.memcpy_h2d(tb32.data(), b_ref.data(), b_ref.size() * 4);

    MlxAffineWeightRef r16{"test_f16", &tw, &ts16, &tb16, 8, gs, N, K};
    MlxAffineWeightRef r32{"test_f32", &tw, &ts32, &tb32, 8, gs, N, K};
    MlxAffineLinear lin16, lin32;
    std::string err;
    if (!lin16.init(ctx, r16, &err) || !lin32.init(ctx, r32, &err)) {
        std::printf("[FAIL] mlx8_f16_init: %s\n", err.c_str());
        ++g_failures;
        return;
    }

    for (int T : {1, 4, 32}) {
        std::vector<bf16> x(static_cast<size_t>(T) * K);
        for (auto& v : x) v = bf16(dist(rng));
        Tensor tx = Tensor::allocate(ctx, {T, K}, aila::DType::bf16);
        Tensor ty16 = Tensor::allocate(ctx, {T, N}, aila::DType::bf16);
        Tensor ty32 = Tensor::allocate(ctx, {T, N}, aila::DType::bf16);
        ctx.memcpy_h2d(tx.data(), x.data(), x.size() * 2);
        lin16.forward(ctx, tx, ty16, T);
        lin32.forward(ctx, tx, ty32, T);
        ctx.synchronize();
        std::vector<bf16> h16(static_cast<size_t>(T) * N), h32(static_cast<size_t>(T) * N);
        ctx.memcpy_d2h(h16.data(), ty16.data(), h16.size() * 2);
        ctx.memcpy_d2h(h32.data(), ty32.data(), h32.size() * 2);
        std::vector<float> ref(h32.size());
        for (size_t i = 0; i < h32.size(); ++i) ref[i] = static_cast<float>(h32[i]);
        char label[64];
        std::snprintf(label, sizeof(label), "mlx8_f16_vs_f32_T%d", T);
        check_close_bf16(label, h16, ref, 1e-3f, 1e-3f);
    }
}

void test_ml5_l0_ops_vs_eager(Context& ctx) {
    auto& actx = ctx.aurex();
    ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    cl_desc.commandQueueGroupOrdinal = actx.compute_ordinal();
    ze_command_list_handle_t cl = nullptr;
    if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cl_desc, &cl) != ZE_RESULT_SUCCESS) {
        std::printf("[FAIL] ml5_l0_ops: zeCommandListCreate failed\n");
        ++g_failures;
        return;
    }

    auto make_rand_bf16 = [](size_t n, uint32_t seed, float amp = 0.5f) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> d(-amp, amp);
        std::vector<bf16> v(n);
        for (auto& x : v) x = bf16(d(rng));
        return v;
    };
    auto up_bf16 = [&](const std::vector<bf16>& h, std::vector<int64_t> sh) {
        Tensor t = Tensor::allocate(ctx, sh, aila::DType::bf16);
        ctx.memcpy_h2d(t.data(), h.data(), h.size() * 2);
        return t;
    };
    auto up_f32 = [&](const std::vector<float>& h, std::vector<int64_t> sh) {
        Tensor t = Tensor::allocate(ctx, sh, aila::DType::f32);
        ctx.memcpy_h2d(t.data(), h.data(), h.size() * 4);
        return t;
    };
    auto compare_t_bf16 = [&](const char* name, Tensor& got, Tensor& ref, float tol = 2e-2f) {
        const size_t n = static_cast<size_t>(ref.numel());
        std::vector<bf16> hg(n), hr(n);
        ctx.memcpy_d2h(hg.data(), got.data(), n * 2);
        ctx.memcpy_d2h(hr.data(), ref.data(), n * 2);
        std::vector<float> rf(n);
        for (size_t i = 0; i < n; ++i) rf[i] = static_cast<float>(hr[i]);
        check_close_bf16(name, hg, rf, tol, tol);
    };
    auto compare_t_f32 = [&](const char* name, Tensor& got, Tensor& ref, float tol = 1e-4f) {
        const size_t n = static_cast<size_t>(ref.numel());
        std::vector<float> hg(n), hr(n);
        ctx.memcpy_d2h(hg.data(), got.data(), n * 4);
        ctx.memcpy_d2h(hr.data(), ref.data(), n * 4);
        check_close(name, hg, hr, tol, tol);
    };
    auto bar = [&]() { zeCommandListAppendBarrier(cl, nullptr, 0, nullptr); };

    // 1. Wide residual init / read_rms_norm / write / add_wide_write / clamped_relu2
    const int S = 3, D = 128;
    const float eps = 1e-5f, mf = 0.1f, clamp_scale = 16.0f;
    Tensor t_emb = up_bf16(make_rand_bf16(D, 11), {1, D});
    Tensor t_rl = up_bf16(make_rand_bf16(S, 12), {S});
    Tensor t_wl = up_bf16(make_rand_bf16(S, 13), {S});
    Tensor t_ret = up_bf16(make_rand_bf16(S, 14), {S});
    Tensor t_nw = up_bf16(make_rand_bf16(D, 15, 0.3f), {D});
    Tensor t_a = up_bf16(make_rand_bf16(D, 16), {1, D});
    Tensor t_b = up_bf16(make_rand_bf16(D, 17), {1, D});
    Tensor st_e = Tensor::allocate(ctx, {1, S, D}, aila::DType::bf16);
    Tensor st_l = Tensor::allocate(ctx, {1, S, D}, aila::DType::bf16);
    Tensor rn_e = Tensor::allocate(ctx, {1, D}, aila::DType::bf16);
    Tensor rn_l = Tensor::allocate(ctx, {1, D}, aila::DType::bf16);
    Tensor ab_e = Tensor::allocate(ctx, {1, D}, aila::DType::bf16);
    Tensor cr_e = Tensor::allocate(ctx, {1, D}, aila::DType::bf16);
    Tensor cr_l = Tensor::allocate(ctx, {1, D}, aila::DType::bf16);

    ops::wide_residual_init(ctx, t_emb, st_e, 1, S, D);
    ops::wide_read_rms_norm(ctx, st_e, t_rl, t_nw, rn_e, 1, S, D, eps);
    ops::wide_write_inplace(ctx, st_e, t_a, t_wl, t_ret, 1, S, D, mf);
    ops::bf16_add_out(ctx, t_a, t_b, ab_e, D);
    ops::wide_write_inplace(ctx, st_e, ab_e, t_wl, t_ret, 1, S, D, mf);
    ops::clamped_relu2_bf16(ctx, t_a, cr_e, D, clamp_scale);

    // 2. GDP 3-in-1 qkv conv1d + scan + rms_norm_gated
    const int H = 4, nh = 2, kd = 64, vd = 32, K = 4;
    const int qd = H * kd, k_dim = H * nh * kd, v_dim = H * nh * vd, od = H * vd;
    const auto qkvg_h = make_rand_bf16(qd + k_dim + v_dim + od, 21);
    Tensor t_qkvg = up_bf16(qkvg_h, {1, qd + k_dim + v_dim + od});
    Tensor t_qw = up_bf16(make_rand_bf16(qd * K, 22), {qd, K});
    Tensor t_kw = up_bf16(make_rand_bf16(k_dim * K, 23), {k_dim, K});
    Tensor t_vw = up_bf16(make_rand_bf16(v_dim * K, 24), {v_dim, K});
    const auto sq0 = make_rand_bf16((K - 1) * qd, 25);
    const auto sk0 = make_rand_bf16((K - 1) * k_dim, 26);
    const auto sv0 = make_rand_bf16((K - 1) * v_dim, 27);
    Tensor sq_e = up_bf16(sq0, {K - 1, qd}), sq_l = up_bf16(sq0, {K - 1, qd});
    Tensor sk_e = up_bf16(sk0, {K - 1, k_dim}), sk_l = up_bf16(sk0, {K - 1, k_dim});
    Tensor sv_e = up_bf16(sv0, {K - 1, v_dim}), sv_l = up_bf16(sv0, {K - 1, v_dim});
    Tensor qc_e = Tensor::allocate(ctx, {1, qd}, aila::DType::bf16), qc_l = Tensor::allocate(ctx, {1, qd}, aila::DType::bf16);
    Tensor kc_e = Tensor::allocate(ctx, {1, k_dim}, aila::DType::bf16), kc_l = Tensor::allocate(ctx, {1, k_dim}, aila::DType::bf16);
    Tensor vc_e = Tensor::allocate(ctx, {1, v_dim}, aila::DType::bf16), vc_l = Tensor::allocate(ctx, {1, v_dim}, aila::DType::bf16);
    std::vector<float> db_h(H + H * nh);
    for (size_t i = 0; i < db_h.size(); ++i) db_h[i] = -0.3f + 0.07f * static_cast<float>(i);
    Tensor t_db = up_f32(db_h, {1, H + H * nh});
    Tensor t_alog = up_bf16(make_rand_bf16(H, 28, 0.2f), {H});
    Tensor t_dtb = up_bf16(make_rand_bf16(H, 29, 0.2f), {H});
    Tensor t_onw = up_bf16(make_rand_bf16(od, 30, 0.3f), {od});
    Tensor ssm_e = Tensor::allocate(ctx, {H, vd, kd}, aila::DType::f32);
    Tensor ssm_l = Tensor::allocate(ctx, {H, vd, kd}, aila::DType::f32);
    ctx.queue().memset(ssm_e.data(), 0, ssm_e.size_bytes());
    ctx.queue().memset(ssm_l.data(), 0, ssm_l.size_bytes());
    Tensor go_e = Tensor::allocate(ctx, {1, od}, aila::DType::bf16), go_l = Tensor::allocate(ctx, {1, od}, aila::DType::bf16);
    Tensor gon_e = Tensor::allocate(ctx, {1, od}, aila::DType::bf16), gon_l = Tensor::allocate(ctx, {1, od}, aila::DType::bf16);

    Tensor qv = Tensor::view(ctx, t_qkvg.data_as<bf16>(), {1, qd}, aila::DType::bf16);
    Tensor kv = Tensor::view(ctx, t_qkvg.data_as<bf16>() + qd, {1, k_dim}, aila::DType::bf16);
    Tensor vv = Tensor::view(ctx, t_qkvg.data_as<bf16>() + qd + k_dim, {1, v_dim}, aila::DType::bf16);
    Tensor gv = Tensor::view(ctx, t_qkvg.data_as<bf16>() + qd + k_dim + v_dim, {1, od}, aila::DType::bf16);
    Tensor decv = Tensor::view(ctx, t_db.data_as<float>(), {1, H}, aila::DType::f32);
    Tensor betv = Tensor::view(ctx, t_db.data_as<float>() + H, {1, H * nh}, aila::DType::f32);
    ops::gdp_conv1d_silu(ctx, qv, t_qw, sq_e, qc_e, 1, qd, K);
    ops::gdp_conv1d_silu(ctx, kv, t_kw, sk_e, kc_e, 1, k_dim, K);
    ops::gdp_conv1d_silu(ctx, vv, t_vw, sv_e, vc_e, 1, v_dim, K);
    ops::gdp_householder_scan(ctx, qc_e, kc_e, vc_e, decv, betv, t_alog, t_dtb, ssm_e, go_e,
                              1, H, nh, kd, vd, false, 0.0f);
    ops::rms_norm_gated_group_bf16(ctx, go_e, gv, t_onw, gon_e, 1, H, vd, eps);

    // 3. Linear BF16 + Router TopK
    const int E = 64, TK = 6;
    Tensor t_lw = up_bf16(make_rand_bf16(E * D, 31, 0.2f), {E, D});
    Tensor t_rb = up_f32(std::vector<float>(E, 0.05f), {E});
    Tensor rl_e = Tensor::allocate(ctx, {1, E}, aila::DType::f32), rl_l = Tensor::allocate(ctx, {1, E}, aila::DType::f32);
    Tensor tid_e = Tensor::allocate(ctx, {1, TK}, aila::DType::s32), tid_l = Tensor::allocate(ctx, {1, TK}, aila::DType::s32);
    Tensor tw_e = Tensor::allocate(ctx, {1, TK}, aila::DType::f32), tw_l = Tensor::allocate(ctx, {1, TK}, aila::DType::f32);
    ops::linear_bf16_w_out(ctx, t_a, t_lw, rl_e, 1, D, E);
    ops::moe_router_sigmoid_topk_f32(ctx, rl_e, t_rb, tid_e, tw_e, 1, E, TK, 2.5f, true);

    // 4. DSA ctrl KV write + split-K8 attn (pos = 9)
    const int d_nh = 8, d_nkv = 1, d_hd = 64, max_seq = 16, pos = 9;
    Tensor t_dq = up_bf16(make_rand_bf16(d_nh * d_hd, 41), {1, d_nh * d_hd});
    Tensor t_dk = up_bf16(make_rand_bf16(d_nkv * d_hd, 42), {1, d_nkv * d_hd});
    Tensor t_dv = up_bf16(make_rand_bf16(d_nkv * d_hd, 43), {1, d_nkv * d_hd});
    const auto kc0 = make_rand_bf16(d_nkv * max_seq * d_hd, 44);
    const auto vc0 = make_rand_bf16(d_nkv * max_seq * d_hd, 45);
    Tensor dkc_e = up_bf16(kc0, {d_nkv, max_seq, d_hd}), dkc_l = up_bf16(kc0, {d_nkv, max_seq, d_hd});
    Tensor dvc_e = up_bf16(vc0, {d_nkv, max_seq, d_hd}), dvc_l = up_bf16(vc0, {d_nkv, max_seq, d_hd});
    Tensor do_e = Tensor::allocate(ctx, {1, d_nh * d_hd}, aila::DType::bf16);
    Tensor do_l = Tensor::allocate(ctx, {1, d_nh * d_hd}, aila::DType::bf16);
    int32_t* d_pos = static_cast<int32_t*>(ctx.alloc_device(sizeof(int32_t)));
    ctx.memcpy_h2d(d_pos, &pos, sizeof(int32_t));
    ops::dsa_nope_mqa_attention(ctx, t_dq, t_dk, t_dv, dkc_e, dvc_e, do_e, pos, 1, d_nh, d_nkv, d_hd, max_seq, nullptr, 2048);

    // 4b. DSA ctrl KV write + split-K16 vectorized uint4 attn (nh=16, nkv=1, hd=256, pos=37)
    const int d2_nh = 16, d2_nkv = 1, d2_hd = 256, max_seq2 = 64, pos2 = 37;
    Tensor t_dq2 = up_bf16(make_rand_bf16(d2_nh * d2_hd, 141), {1, d2_nh * d2_hd});
    Tensor t_dk2 = up_bf16(make_rand_bf16(d2_nkv * d2_hd, 142), {1, d2_nkv * d2_hd});
    Tensor t_dv2 = up_bf16(make_rand_bf16(d2_nkv * d2_hd, 143), {1, d2_nkv * d2_hd});
    const auto kc02 = make_rand_bf16(d2_nkv * max_seq2 * d2_hd, 144);
    const auto vc02 = make_rand_bf16(d2_nkv * max_seq2 * d2_hd, 145);
    Tensor dkc2_e = up_bf16(kc02, {d2_nkv, max_seq2, d2_hd}), dkc2_l = up_bf16(kc02, {d2_nkv, max_seq2, d2_hd});
    Tensor dvc2_e = up_bf16(vc02, {d2_nkv, max_seq2, d2_hd}), dvc2_l = up_bf16(vc02, {d2_nkv, max_seq2, d2_hd});
    Tensor do2_e = Tensor::allocate(ctx, {1, d2_nh * d2_hd}, aila::DType::bf16);
    Tensor do2_l = Tensor::allocate(ctx, {1, d2_nh * d2_hd}, aila::DType::bf16);
    int32_t* d_pos2 = static_cast<int32_t*>(ctx.alloc_device(sizeof(int32_t)));
    ctx.memcpy_h2d(d_pos2, &pos2, sizeof(int32_t));
    ops::dsa_nope_mqa_attention(ctx, t_dq2, t_dk2, t_dv2, dkc2_e, dvc2_e, do2_e, pos2, 1, d2_nh, d2_nkv, d2_hd, max_seq2, nullptr, 2048);

    // 5. Indirect hetero weighted sum + RMSNorm
    const int L = 64;
    std::mt19937 rng5(55);
    std::uniform_real_distribution<float> dist5(-1.0f, 1.0f);
    std::vector<float> gpu_acc(TK * L);
    for (auto& v : gpu_acc) v = dist5(rng5);
    float* h_cpu_out = static_cast<float*>(sycl::malloc_host(static_cast<size_t>(TK) * L * sizeof(float), actx.sycl_queue()));
    uint64_t* h_cpu_mask = static_cast<uint64_t*>(sycl::malloc_host(sizeof(uint64_t), actx.sycl_queue()));
    *h_cpu_mask = (1ULL << 1) | (1ULL << 4);
    std::vector<float> merged_acc = gpu_acc;
    for (int r = 0; r < TK; ++r) {
        for (int l = 0; l < L; ++l) {
            const float cv = dist5(rng5);
            h_cpu_out[r * L + l] = cv;
            if (((*h_cpu_mask) >> r) & 1ULL) merged_acc[r * L + l] = cv;
        }
    }
    Tensor t_acc_g = up_f32(gpu_acc, {1, TK, L});
    Tensor t_acc_m = up_f32(merged_acc, {1, TK, L});
    Tensor t_rnw = up_bf16(make_rand_bf16(L, 56, 0.3f), {L});
    Tensor ms_e = Tensor::allocate(ctx, {1, L}, aila::DType::bf16);
    Tensor ms_l = Tensor::allocate(ctx, {1, L}, aila::DType::bf16);
    ops::moe_weighted_sum_rmsnorm_bf16(ctx, t_acc_m, tw_e, t_rnw, ms_e, 1, TK, L, eps);
    ctx.synchronize();

    // 6. L0 inline argmax (262144 vocab)
    const int vocab = 262144;
    std::mt19937 rng6(66);
    std::uniform_real_distribution<float> dist6(-5.0f, 5.0f);
    std::vector<bf16> logits_h(vocab);
    int ref_idx = 0;
    float ref_max = -1e30f;
    for (int i = 0; i < vocab; ++i) {
        logits_h[i] = bf16(dist6(rng6));
        if (i == 198765) logits_h[i] = bf16(12.5f);
        const float v = static_cast<float>(logits_h[i]);
        if (v > ref_max) { ref_max = v; ref_idx = i; }
    }
    Tensor t_logits = up_bf16(logits_h, {1, vocab});
    int32_t* d_am_scratch = static_cast<int32_t*>(ctx.alloc_device(320 * sizeof(int32_t)));
    auto* d_am_out = static_cast<aurex::ArgmaxMarginResult*>(
        ctx.alloc_device(sizeof(aurex::ArgmaxMarginResult)));
    auto* h_am_out = static_cast<aurex::ArgmaxMarginResult*>(
        sycl::malloc_host(sizeof(aurex::ArgmaxMarginResult), actx.sycl_queue()));

    // Record and execute all L0 kernels in one command list.
    ops::append_ml5_wide_residual_init_l0(actx, cl, t_emb.data_as<bf16>(), st_l.data_as<bf16>(), S, D);
    bar();
    ops::append_ml5_wide_read_rms_norm_l0(actx, cl, st_l.data_as<bf16>(), t_rl.data_as<bf16>(), t_nw.data_as<bf16>(), rn_l.data_as<bf16>(), S, D, eps);
    bar();
    ops::append_ml5_wide_write_inplace_l0(actx, cl, st_l.data_as<bf16>(), t_a.data_as<bf16>(), t_wl.data_as<bf16>(), t_ret.data_as<bf16>(), S, D, mf);
    bar();
    ops::append_ml5_add_wide_write_inplace_l0(actx, cl, st_l.data_as<bf16>(), t_a.data_as<bf16>(), t_b.data_as<bf16>(), t_wl.data_as<bf16>(), t_ret.data_as<bf16>(), S, D, mf);
    bar();
    ops::append_ml5_clamped_relu2_bf16_l0(actx, cl, t_a.data_as<bf16>(), cr_l.data_as<bf16>(), D, clamp_scale);
    bar();
    ops::append_ml5_gdp_qkv_conv1d_silu_l0(
        actx, cl, t_qkvg.data_as<bf16>(), t_qw.data_as<bf16>(), t_kw.data_as<bf16>(), t_vw.data_as<bf16>(),
        sq_l.data_as<bf16>(), sk_l.data_as<bf16>(), sv_l.data_as<bf16>(),
        qc_l.data_as<bf16>(), kc_l.data_as<bf16>(), vc_l.data_as<bf16>(), qd, k_dim, v_dim, K);
    bar();
    ops::append_ml5_gdp_householder_scan_l0(
        actx, cl, qc_l.data_as<bf16>(), kc_l.data_as<bf16>(), vc_l.data_as<bf16>(),
        t_db.data_as<float>(), t_db.data_as<float>() + H, t_alog.data_as<bf16>(), t_dtb.data_as<bf16>(),
        ssm_l.data_as<float>(), go_l.data_as<bf16>(), H, nh, kd, vd, false, 0.0f);
    bar();
    ops::append_ml5_rms_norm_gated_group_bf16_l0(
        actx, cl, go_l.data_as<bf16>(), t_qkvg.data_as<bf16>() + qd + k_dim + v_dim, t_onw.data_as<bf16>(),
        gon_l.data_as<bf16>(), H, vd, eps);
    bar();
    ops::append_ml5_linear_bf16_w_out_l0(actx, cl, t_a.data_as<bf16>(), t_lw.data_as<bf16>(), rl_l.data(), D, E, true);
    bar();
    ops::append_ml5_moe_router_sigmoid_topk_f32_l0(
        actx, cl, rl_l.data_as<float>(), t_rb.data_as<float>(), tid_l.data_as<int32_t>(), tw_l.data_as<float>(),
        E, TK, 2.5f, true);
    bar();
    ops::append_ml5_dsa_kv_write_and_attn_ctrl_l0(
        actx, cl, t_dq.data_as<bf16>(), t_dk.data_as<bf16>(), t_dv.data_as<bf16>(),
        dkc_l.data_as<bf16>(), dvc_l.data_as<bf16>(), do_l.data_as<bf16>(),
        d_pos, d_nh, d_nkv, d_hd, max_seq);
    bar();
    ops::append_ml5_dsa_kv_write_ctrl_l0(
        actx, cl, t_dk2.data_as<bf16>(), t_dv2.data_as<bf16>(),
        dkc2_l.data_as<bf16>(), dvc2_l.data_as<bf16>(), d_pos2, d2_nkv, d2_hd, max_seq2);
    bar();
    ops::append_ml5_dsa_attn_ctrl_l0(
        actx, cl, t_dq2.data_as<bf16>(),
        dkc2_l.data_as<bf16>(), dvc2_l.data_as<bf16>(), do2_l.data_as<bf16>(),
        d_pos2, d2_nh, d2_nkv, d2_hd, max_seq2);
    bar();
    ops::append_ml5_moe_weighted_sum_rmsnorm_hetero_indirect_bf16_l0(
        actx, cl, t_acc_g.data_as<float>(), h_cpu_out, h_cpu_mask,
        tw_l.data_as<float>(), t_rnw.data_as<bf16>(), ms_l.data_as<bf16>(), TK, L, eps);
    bar();
    (void)aurex::detail::append_argmax_margin_rows_bf16_l0(
        actx, cl, t_logits.data_as<bf16>(), d_am_scratch, d_am_out, h_am_out, 1, vocab);
    bar();

    // 7. Fused wide write + single/dual read RMSNorm, fused GDP scan+gated_norm, 512-expert register TopK
    Tensor t_rl2 = up_bf16(make_rand_bf16(S, 112), {S});
    Tensor t_nw2 = up_bf16(make_rand_bf16(D, 115, 0.3f), {D});
    Tensor fw_st_e = up_bf16(make_rand_bf16(S * D, 116), {S, D});
    Tensor fw_st_l = Tensor::allocate(ctx, {S, D}, aila::DType::bf16);
    ctx.queue().memcpy(fw_st_l.data(), fw_st_e.data(), S * D * 2).wait();
    Tensor fw_o0_e = Tensor::allocate(ctx, {1, D}, aila::DType::bf16);
    Tensor fw_o0_l = Tensor::allocate(ctx, {1, D}, aila::DType::bf16);
    Tensor fw_o1_e = Tensor::allocate(ctx, {1, D}, aila::DType::bf16);
    Tensor fw_o1_l = Tensor::allocate(ctx, {1, D}, aila::DType::bf16);
    ops::wide_write_inplace(ctx, fw_st_e, t_a, t_wl, t_ret, 1, S, D, mf);
    ops::wide_read_rms_norm(ctx, fw_st_e, t_rl, t_nw, fw_o0_e, 1, S, D, eps);
    ops::bf16_add_out(ctx, t_a, t_b, ab_e, D);
    ops::wide_write_inplace(ctx, fw_st_e, ab_e, t_wl, t_ret, 1, S, D, mf);
    ops::wide_read_rms_norm(ctx, fw_st_e, t_rl, t_nw, fw_o0_e, 1, S, D, eps);
    ops::wide_read_rms_norm(ctx, fw_st_e, t_rl2, t_nw2, fw_o1_e, 1, S, D, eps);

    ops::append_ml5_wide_write_and_read_rms_norm_l0(
        actx, cl, fw_st_l.data_as<bf16>(), t_a.data_as<bf16>(), t_wl.data_as<bf16>(), t_ret.data_as<bf16>(),
        t_rl.data_as<bf16>(), t_nw.data_as<bf16>(), fw_o0_l.data_as<bf16>(), S, D, mf, eps);
    bar();
    ops::append_ml5_add_wide_write_and_dual_read_rms_norm_l0(
        actx, cl, fw_st_l.data_as<bf16>(), t_a.data_as<bf16>(), t_b.data_as<bf16>(),
        t_wl.data_as<bf16>(), t_ret.data_as<bf16>(),
        t_rl.data_as<bf16>(), t_nw.data_as<bf16>(), fw_o0_l.data_as<bf16>(),
        t_rl2.data_as<bf16>(), t_nw2.data_as<bf16>(), fw_o1_l.data_as<bf16>(),
        S, D, mf, eps);
    bar();

    Tensor ssm_gn_e = Tensor::allocate(ctx, {H, vd, kd}, aila::DType::f32);
    Tensor ssm_gn_l = Tensor::allocate(ctx, {H, vd, kd}, aila::DType::f32);
    ctx.queue().memset(ssm_gn_e.data(), 0, ssm_gn_e.size_bytes());
    ctx.queue().memset(ssm_gn_l.data(), 0, ssm_gn_l.size_bytes());
    Tensor gno_e = Tensor::allocate(ctx, {1, od}, aila::DType::bf16);
    Tensor gnon_e = Tensor::allocate(ctx, {1, od}, aila::DType::bf16);
    Tensor gnon_l = Tensor::allocate(ctx, {1, od}, aila::DType::bf16);
    ops::gdp_householder_scan(ctx, qc_e, kc_e, vc_e, decv, betv, t_alog, t_dtb, ssm_gn_e, gno_e,
                              1, H, nh, kd, vd, false, 0.0f);
    ops::rms_norm_gated_group_bf16(ctx, gno_e, gv, t_onw, gnon_e, 1, H, vd, eps);
    ops::append_ml5_gdp_householder_scan_gated_norm_l0(
        actx, cl, qc_l.data_as<bf16>(), kc_l.data_as<bf16>(), vc_l.data_as<bf16>(),
        t_db.data_as<float>(), t_db.data_as<float>() + H, t_alog.data_as<bf16>(), t_dtb.data_as<bf16>(),
        t_qkvg.data_as<bf16>() + qd + k_dim + v_dim, t_onw.data_as<bf16>(),
        ssm_gn_l.data_as<float>(), gnon_l.data_as<bf16>(), H, nh, kd, vd, false, 0.0f, eps);
    bar();

    const int E512 = 512, TK10 = 10;
    std::mt19937 rng512(512);
    std::uniform_real_distribution<float> d512(-2.0f, 2.0f);
    std::vector<float> rl512_h(E512), rb512_h(E512);
    for (int i = 0; i < E512; ++i) { rl512_h[i] = d512(rng512); rb512_h[i] = d512(rng512) * 0.25f; }
    // Force exact tie between two experts across low/high register halves
    rl512_h[17] = 9.0f; rb512_h[17] = 0.0f;
    rl512_h[273] = 9.0f; rb512_h[273] = 0.0f;
    Tensor t_rl512 = up_f32(rl512_h, {1, E512});
    Tensor t_rb512 = up_f32(rb512_h, {E512});
    Tensor tid512_e = Tensor::allocate(ctx, {1, TK10}, aila::DType::s32);
    Tensor tid512_l = Tensor::allocate(ctx, {1, TK10}, aila::DType::s32);
    Tensor tw512_e = Tensor::allocate(ctx, {1, TK10}, aila::DType::f32);
    Tensor tw512_l = Tensor::allocate(ctx, {1, TK10}, aila::DType::f32);
    ops::moe_router_sigmoid_topk_f32(ctx, t_rl512, t_rb512, tid512_e, tw512_e, 1, E512, TK10, 3.16f, false);
    ops::append_ml5_moe_router_sigmoid_topk_f32_l0(
        actx, cl, t_rl512.data_as<float>(), t_rb512.data_as<float>(),
        tid512_l.data_as<int32_t>(), tw512_l.data_as<float>(), E512, TK10, 3.16f, false);
    bar();
    zeCommandListClose(cl);
    actx.execute_command_list(cl, true);
    zeCommandListDestroy(cl);

    compare_t_bf16("l0_wide_read_rms_norm", rn_l, rn_e, 1e-2f);
    compare_t_bf16("l0_add_wide_write", st_l, st_e, 1e-2f);
    compare_t_bf16("l0_add_wide_write_dual_read_st", fw_st_l, fw_st_e, 1e-2f);
    compare_t_bf16("l0_add_wide_write_dual_read_0", fw_o0_l, fw_o0_e, 1e-2f);
    compare_t_bf16("l0_add_wide_write_dual_read_1", fw_o1_l, fw_o1_e, 1e-2f);
    compare_t_bf16("l0_gdp_scan_gated_norm", gnon_l, gnon_e, 1e-2f);
    compare_t_f32("l0_gdp_scan_gated_norm_ssm", ssm_gn_l, ssm_gn_e, 1e-4f);
    compare_t_f32("l0_router_topk_512_w", tw512_l, tw512_e, 1e-4f);
    std::vector<int32_t> id512_e(TK10), id512_l(TK10);
    ctx.memcpy_d2h(id512_e.data(), tid512_e.data(), TK10 * 4);
    ctx.memcpy_d2h(id512_l.data(), tid512_l.data(), TK10 * 4);
    if (id512_e != id512_l) {
        std::printf("[FAIL] l0_router_topk_512_ids mismatch\n");
        ++g_failures;
    } else {
        std::printf("[PASS] l0_router_topk_512_ids exact match\n");
    }
    compare_t_bf16("l0_clamped_relu2", cr_l, cr_e, 1e-2f);
    compare_t_bf16("l0_gdp_qkv_conv_q", qc_l, qc_e, 1e-2f);
    compare_t_bf16("l0_gdp_qkv_conv_k", kc_l, kc_e, 1e-2f);
    compare_t_bf16("l0_gdp_qkv_conv_v", vc_l, vc_e, 1e-2f);
    compare_t_bf16("l0_gdp_scan_o", go_l, go_e, 1e-2f);
    compare_t_f32("l0_gdp_scan_ssm", ssm_l, ssm_e, 1e-4f);
    compare_t_bf16("l0_rms_norm_gated", gon_l, gon_e, 1e-2f);
    compare_t_f32("l0_linear_bf16_f32", rl_l, rl_e, 1e-4f);
    compare_t_f32("l0_router_weights", tw_l, tw_e, 1e-4f);
    compare_t_bf16("l0_dsa_kv_write_attn_ctrl", do_l, do_e, 2e-2f);
    compare_t_bf16("l0_dsa_kv_write_attn_ctrl_hd256", do2_l, do2_e, 2e-2f);
    compare_t_bf16("l0_moe_sum_norm_hetero_ind", ms_l, ms_e, 1e-2f);

    std::vector<int32_t> id_e(TK), id_l(TK);
    ctx.memcpy_d2h(id_e.data(), tid_e.data(), TK * 4);
    ctx.memcpy_d2h(id_l.data(), tid_l.data(), TK * 4);
    if (id_e != id_l) {
        std::printf("[FAIL] l0_router_ids mismatch\n");
        ++g_failures;
    } else {
        std::printf("[PASS] l0_router_ids exact match\n");
    }
    if (h_am_out->nonfinite != 0 || h_am_out->index != ref_idx) {
        std::printf("[FAIL] l0_argmax_262k: got=%d nonfinite=%d ref=%d\n",
                    h_am_out->index, h_am_out->nonfinite, ref_idx);
        ++g_failures;
    } else {
        std::printf("[PASS] l0_argmax_262k: index=%d top1=%.4f\n", h_am_out->index, h_am_out->top1);
    }

    ctx.free_device(d_pos);
    ctx.free_device(d_pos2);
    ctx.free_device(d_am_scratch);
    ctx.free_device(d_am_out);
    sycl::free(h_am_out, actx.sycl_queue());
    sycl::free(h_cpu_out, actx.sycl_queue());
    sycl::free(h_cpu_mask, actx.sycl_queue());
}

void test_prefill_cold_hetero_split(Context& ctx) {
    aila::MistralLarge5CacheConfig cfg_gpu{};
    cfg_gpu.num_moe_layers = 1;
    cfg_gpu.num_experts_per_layer = 8;
    cfg_gpu.latent_size = 64;
    cfg_gpu.intermediate_size = 64;
    cfg_gpu.top_k = 2;
    cfg_gpu.clamp_scale = 16.0f;
    cfg_gpu.staging_slots = 2;
    cfg_gpu.use_large_pages = false;
    cfg_gpu.enable_adaptive_swap = false;
    cfg_gpu.enable_cpu_overlap = false;
    cfg_gpu.prefill_cpu_max_rows = 0;

    aila::MistralLarge5CacheConfig cfg_het = cfg_gpu;
    cfg_het.enable_cpu_overlap = true;
    cfg_het.cpu_threads = 2;
    cfg_het.cpu_exact_f32 = true;
    cfg_het.prefill_cpu_max_rows = 2;

    aila::MistralLarge5ExpertCache c_gpu, c_het;
    std::string err;
    if (!c_gpu.AllocateSynthetic(ctx, cfg_gpu, 2, &err) ||
        !c_het.AllocateSynthetic(ctx, cfg_het, 2, &err)) {
        std::printf("[FAIL] prefill_hetero_alloc: %s\n", err.c_str());
        ++g_failures;
        return;
    }

    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    for (int e = 0; e < 8; ++e) {
        std::vector<float> w1(64 * 64), w2(64 * 64);
        for (auto& v : w1) v = dist(rng);
        for (auto& v : w2) v = dist(rng);
        std::vector<uint32_t> p1, p2;
        std::vector<uint8_t> s1, s2;
        aurex::quantize_mxfp4_host(w1.data(), 64, 64, p1, s1);
        aurex::quantize_mxfp4_host(w2.data(), 64, 64, p2, s2);
        c_gpu.WriteSyntheticExpert(0, e, p1.data(), s1.data(), p2.data(), s2.data());
        c_het.WriteSyntheticExpert(0, e, p1.data(), s1.data(), p2.data(), s2.data());
    }

    const int T = 10;
    std::vector<bf16> lat(T * 64);
    for (auto& v : lat) v = bf16(dist(rng) * 2.0f);
    // Mix GPU hits (0,1), small cold buckets (2:1, 3:2, 4:2, 6:1), and large cold bucket (5:4).
    std::vector<int32_t> ids = {
        0, 5,  1, 5,  2, 5,  3, 5,  3, 4,
        4, 6,  0, 1,  7, 7,  7, 0,  1, 0
    };
    Tensor t_lat = Tensor::allocate(ctx, {T, 64}, aila::DType::bf16);
    Tensor t_ids = Tensor::allocate(ctx, {T, 2}, aila::DType::s32);
    Tensor o_gpu = Tensor::allocate(ctx, {T, 2, 64}, aila::DType::f32);
    Tensor o_het = Tensor::allocate(ctx, {T, 2, 64}, aila::DType::f32);
    ctx.memcpy_h2d(t_lat.data(), lat.data(), lat.size() * 2);
    ctx.memcpy_h2d(t_ids.data(), ids.data(), ids.size() * 4);

    c_gpu.ForwardLayer(ctx, 0, t_lat.data_as<bf16>(), t_ids.data_as<int32_t>(), o_gpu.data_as<float>(), T);
    c_het.ForwardLayer(ctx, 0, t_lat.data_as<bf16>(), t_ids.data_as<int32_t>(), o_het.data_as<float>(), T);
    ctx.synchronize();

    std::vector<float> hg(T * 2 * 64), hh(T * 2 * 64);
    ctx.memcpy_d2h(hg.data(), o_gpu.data(), hg.size() * 4);
    ctx.memcpy_d2h(hh.data(), o_het.data(), hh.size() * 4);
    check_close("prefill_cold_hetero_vs_gpu", hh, hg, 2e-3f, 2e-3f);
}

void test_mxfp4_cpu_grouped_vs_single(Context& /*ctx*/) {
    const int L = 128, Eh = 192;
    const float clamp_scale = 16.0f;
    const std::vector<int> row_counts = {1, 2, 3, 4, 5, 8, 13};
    const int num_exp = static_cast<int>(row_counts.size());

    std::mt19937 rng(909);
    std::uniform_real_distribution<float> wdist(-0.3f, 0.3f);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    std::vector<std::vector<uint32_t>> p1(num_exp), p2(num_exp);
    std::vector<std::vector<uint8_t>> s1(num_exp), s2(num_exp);
    std::vector<std::vector<uint8_t>> w2_col_w(num_exp), w2_col_s(num_exp);
    std::vector<ops::cpu::Mxfp4CpuGroupedExpert> grp(num_exp);
    std::vector<int> row_tokens;
    std::vector<ops::cpu::Mxfp4CpuTask> single_tasks;

    int total_rows = 0;
    for (int e = 0; e < num_exp; ++e) {
        std::vector<float> wf1(static_cast<size_t>(Eh) * L), wf2(static_cast<size_t>(L) * Eh);
        for (auto& v : wf1) v = wdist(rng);
        for (auto& v : wf2) v = wdist(rng);
        aurex::quantize_mxfp4_host(wf1.data(), Eh, L, p1[e], s1[e]);
        aurex::quantize_mxfp4_host(wf2.data(), L, Eh, p2[e], s2[e]);
        w2_col_w[e].resize(p2[e].size() * 4);
        w2_col_s[e].resize(s2[e].size());
        ops::cpu::transpose_mxfp4_w2_row_to_col(
            reinterpret_cast<const uint8_t*>(p2[e].data()), s2[e].data(),
            w2_col_w[e].data(), w2_col_s[e].data(), L, Eh);

        grp[e].slot.w1_weight = p1[e].data();
        grp[e].slot.w1_scales = s1[e].data();
        grp[e].slot.w2_weight = reinterpret_cast<const uint32_t*>(w2_col_w[e].data());
        grp[e].slot.w2_scales = w2_col_s[e].data();
        grp[e].slot.w2_col_major = true;
        grp[e].row_start = total_rows;
        grp[e].row_count = row_counts[e];
        for (int r = 0; r < row_counts[e]; ++r) {
            const int tok = (e * 7 + r * 3) % 17;
            row_tokens.push_back(tok);
            ops::cpu::Mxfp4CpuTask tk{};
            tk.slot = grp[e].slot;
            tk.token = tok;
            single_tasks.push_back(tk);
        }
        total_rows += row_counts[e];
    }

    const int tokens = 17;
    std::vector<bf16> x(static_cast<size_t>(tokens) * L);
    for (auto& v : x) v = bf16(xdist(rng));

    ops::cpu::CpuTilePool pool(4, 3);
    for (bool exact_f32 : {false, true}) {
        std::vector<float> o_grp(static_cast<size_t>(total_rows) * L, 0.0f);
        std::vector<float> o_sng(static_cast<size_t>(total_rows) * L, 0.0f);
        ops::cpu::mxfp4_cpu_grouped_expert_batch_forward(
            grp.data(), num_exp, row_tokens.data(), total_rows,
            x.data(), tokens, o_grp.data(), L, Eh, clamp_scale, &pool, exact_f32);
        ops::cpu::mxfp4_cpu_expert_batch_forward(
            single_tasks.data(), total_rows,
            x.data(), tokens, o_sng.data(), L, Eh, clamp_scale, &pool, exact_f32);
        check_close(exact_f32 ? "mxfp4_cpu_grouped_vs_single_f32" : "mxfp4_cpu_grouped_vs_single_q8",
                    o_grp, o_sng, 1e-4f, 1e-4f);
    }
}

void test_prefill_linear_bf16_vec_vs_ref(Context& ctx) {
    const int T = 19, in_dim = 768, out_dim = 64;
    std::mt19937 rng(1001);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::vector<bf16> x(static_cast<size_t>(T) * in_dim), w(static_cast<size_t>(out_dim) * in_dim);
    for (auto& v : x) v = bf16(dist(rng));
    for (auto& v : w) v = bf16(dist(rng));
    Tensor tx = Tensor::allocate(ctx, {T, in_dim}, aila::DType::bf16);
    Tensor tw = Tensor::allocate(ctx, {out_dim, in_dim}, aila::DType::bf16);
    Tensor y_vec_f = Tensor::allocate(ctx, {T, out_dim}, aila::DType::f32);
    Tensor y_ref_f = Tensor::allocate(ctx, {T, out_dim}, aila::DType::f32);
    Tensor y_vec_b = Tensor::allocate(ctx, {T, out_dim}, aila::DType::bf16);
    Tensor y_ref_b = Tensor::allocate(ctx, {T, out_dim}, aila::DType::bf16);
    ctx.memcpy_h2d(tx.data(), x.data(), x.size() * 2);
    ctx.memcpy_h2d(tw.data(), w.data(), w.size() * 2);

    ops::linear_bf16_w_out(ctx, tx, tw, y_vec_f, T, in_dim, out_dim);
    ops::linear_bf16_w_out(ctx, tx, tw, y_vec_b, T, in_dim, out_dim);
    for (int t = 0; t < T; ++t) {
        Tensor xt = Tensor::view(ctx, tx.data_as<bf16>() + t * in_dim, {1, in_dim}, aila::DType::bf16);
        Tensor yft = Tensor::view(ctx, y_ref_f.data_as<float>() + t * out_dim, {1, out_dim}, aila::DType::f32);
        Tensor ybt = Tensor::view(ctx, y_ref_b.data_as<bf16>() + t * out_dim, {1, out_dim}, aila::DType::bf16);
        ops::linear_bf16_w_out(ctx, xt, tw, yft, 1, in_dim, out_dim);
        ops::linear_bf16_w_out(ctx, xt, tw, ybt, 1, in_dim, out_dim);
    }
    ctx.synchronize();
    std::vector<float> hvf(T * out_dim), hrf(T * out_dim), hrb_f(T * out_dim);
    std::vector<bf16> hvb(T * out_dim), hrb(T * out_dim);
    ctx.memcpy_d2h(hvf.data(), y_vec_f.data(), hvf.size() * 4);
    ctx.memcpy_d2h(hrf.data(), y_ref_f.data(), hrf.size() * 4);
    ctx.memcpy_d2h(hvb.data(), y_vec_b.data(), hvb.size() * 2);
    ctx.memcpy_d2h(hrb.data(), y_ref_b.data(), hrb.size() * 2);
    for (size_t i = 0; i < hrb.size(); ++i) hrb_f[i] = static_cast<float>(hrb[i]);
    check_close("prefill_linear_bf16_vec_f32", hvf, hrf, 1e-4f, 1e-4f);
    check_close_bf16("prefill_linear_bf16_vec_bf16", hvb, hrb_f, 1e-2f, 1e-2f);
}

void test_prefill_gdp_scan_gn_vs_ref(Context& ctx) {
    const int T = 64, H = 4, nh = 2, kd = 128, vd = 64, K = 4;
    const int qd = H * kd, k_dim = H * nh * kd, v_dim = H * nh * vd, od = H * vd;
    const int qkvg_dim = qd + k_dim + v_dim + od;
    const float eps = 1e-5f;
    std::mt19937 rng(1002);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    auto rand_bf16 = [&](size_t n) {
        std::vector<bf16> v(n);
        for (auto& x : v) x = bf16(dist(rng));
        return v;
    };
    auto up_bf16 = [&](const std::vector<bf16>& h, std::vector<int64_t> sh) {
        Tensor t = Tensor::allocate(ctx, sh, aila::DType::bf16);
        ctx.memcpy_h2d(t.data(), h.data(), h.size() * 2);
        return t;
    };

    const auto qkvg_h = rand_bf16(static_cast<size_t>(T) * qkvg_dim);
    std::vector<float> db_h(static_cast<size_t>(T) * (H + H * nh));
    for (auto& v : db_h) v = dist(rng);
    Tensor t_qkvg = up_bf16(qkvg_h, {T, qkvg_dim});
    Tensor t_qw = up_bf16(rand_bf16(qd * K), {qd, K});
    Tensor t_kw = up_bf16(rand_bf16(k_dim * K), {k_dim, K});
    Tensor t_vw = up_bf16(rand_bf16(v_dim * K), {v_dim, K});
    Tensor t_db = Tensor::allocate(ctx, {T, H + H * nh}, aila::DType::f32);
    ctx.memcpy_h2d(t_db.data(), db_h.data(), db_h.size() * 4);
    Tensor t_alog = up_bf16(rand_bf16(H), {H});
    Tensor t_dtb = up_bf16(rand_bf16(H), {H});
    Tensor t_onw = up_bf16(rand_bf16(od), {od});

    // Reference: split + separate conv1d + scan + gated norm
    Tensor q_r = Tensor::allocate(ctx, {T, qd}, aila::DType::bf16);
    Tensor k_r = Tensor::allocate(ctx, {T, k_dim}, aila::DType::bf16);
    Tensor v_r = Tensor::allocate(ctx, {T, v_dim}, aila::DType::bf16);
    Tensor g_r = Tensor::allocate(ctx, {T, od}, aila::DType::bf16);
    Tensor dec_r = Tensor::allocate(ctx, {T, H}, aila::DType::f32);
    Tensor bet_r = Tensor::allocate(ctx, {T, H * nh}, aila::DType::f32);
    ops::split_4way_bf16(ctx, t_qkvg, q_r, qd, k_r, k_dim, v_r, v_dim, g_r, od, T);
    ops::split_2way_f32(ctx, t_db, dec_r, H, bet_r, H * nh, T);

    Tensor sq_r = Tensor::allocate(ctx, {K - 1, qd}, aila::DType::bf16);
    Tensor sk_r = Tensor::allocate(ctx, {K - 1, k_dim}, aila::DType::bf16);
    Tensor sv_r = Tensor::allocate(ctx, {K - 1, v_dim}, aila::DType::bf16);
    Tensor sq_f = Tensor::allocate(ctx, {K - 1, qd}, aila::DType::bf16);
    Tensor sk_f = Tensor::allocate(ctx, {K - 1, k_dim}, aila::DType::bf16);
    Tensor sv_f = Tensor::allocate(ctx, {K - 1, v_dim}, aila::DType::bf16);
    Tensor ssm_r = Tensor::allocate(ctx, {H, vd, kd}, aila::DType::f32);
    Tensor ssm_f = Tensor::allocate(ctx, {H, vd, kd}, aila::DType::f32);
    for (Tensor* z : {&sq_r, &sk_r, &sv_r, &sq_f, &sk_f, &sv_f, &ssm_r, &ssm_f}) {
        ctx.queue().memset(z->data(), 0, z->size_bytes());
    }
    Tensor qc_r = Tensor::allocate(ctx, {T, qd}, aila::DType::bf16), qc_f = Tensor::allocate(ctx, {T, qd}, aila::DType::bf16);
    Tensor kc_r = Tensor::allocate(ctx, {T, k_dim}, aila::DType::bf16), kc_f = Tensor::allocate(ctx, {T, k_dim}, aila::DType::bf16);
    Tensor vc_r = Tensor::allocate(ctx, {T, v_dim}, aila::DType::bf16), vc_f = Tensor::allocate(ctx, {T, v_dim}, aila::DType::bf16);
    Tensor go_r = Tensor::allocate(ctx, {T, od}, aila::DType::bf16);
    Tensor gon_r = Tensor::allocate(ctx, {T, od}, aila::DType::bf16);
    Tensor gon_f = Tensor::allocate(ctx, {T, od}, aila::DType::bf16);

    ops::gdp_conv1d_silu(ctx, q_r, t_qw, sq_r, qc_r, T, qd, K);
    ops::gdp_conv1d_silu(ctx, k_r, t_kw, sk_r, kc_r, T, k_dim, K);
    ops::gdp_conv1d_silu(ctx, v_r, t_vw, sv_r, vc_r, T, v_dim, K);
    ops::gdp_householder_scan(ctx, qc_r, kc_r, vc_r, dec_r, bet_r, t_alog, t_dtb, ssm_r, go_r,
                              T, H, nh, kd, vd, false, 0.0f);
    ops::rms_norm_gated_group_bf16(ctx, go_r, g_r, t_onw, gon_r, T, H, vd, eps);

    // Fused prefill 3-in-1 conv + SLM scan_gated_norm
    ops::gdp_qkv_conv1d_silu_prefill(ctx, t_qkvg, t_qw, t_kw, t_vw, sq_f, sk_f, sv_f,
                                     qc_f, kc_f, vc_f, T, qd, k_dim, v_dim, od, K);
    ops::gdp_householder_scan_gated_norm(ctx, qc_f, kc_f, vc_f, t_db, t_alog, t_dtb,
                                         t_qkvg, qkvg_dim, qd + k_dim + v_dim, t_onw,
                                         ssm_f, gon_f, T, H, nh, kd, vd, false, 0.0f, eps);
    ctx.synchronize();

    std::vector<bf16> hr(T * od), hf(T * od);
    std::vector<float> hrf(T * od), sr(H * vd * kd), sf(H * vd * kd);
    ctx.memcpy_d2h(hr.data(), gon_r.data(), hr.size() * 2);
    ctx.memcpy_d2h(hf.data(), gon_f.data(), hf.size() * 2);
    ctx.memcpy_d2h(sr.data(), ssm_r.data(), sr.size() * 4);
    ctx.memcpy_d2h(sf.data(), ssm_f.data(), sf.size() * 4);
    for (size_t i = 0; i < hr.size(); ++i) hrf[i] = static_cast<float>(hr[i]);
    check_close_bf16("prefill_gdp_scan_gn_out", hf, hrf, 2e-2f, 2e-2f);
    check_close("prefill_gdp_scan_gn_ssm", sf, sr, 2e-4f, 2e-4f);
}

void test_gpu_dsa_indexer_topk_exact(Context& ctx) {
    const int n_heads = 4, hd = 64, max_seq = 8192, index_topk = 2048;
    const std::vector<int> seq_lens = {2048, 2049, 4096, 8192};
    std::mt19937 rng(1003);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    std::vector<bf16> kc_h(static_cast<size_t>(max_seq) * hd);
    for (auto& v : kc_h) v = bf16(dist(rng));
    // Force exact ties across distinct positions (and equal quantized values).
    for (int p : {7, 313, 1024, 2047, 2048, 3500, 6000}) {
        for (int d = 0; d < hd; ++d) kc_h[static_cast<size_t>(p) * hd + d] = bf16(0.25f);
    }
    Tensor t_kc = Tensor::allocate(ctx, {max_seq, hd}, aila::DType::bf16);
    ctx.memcpy_h2d(t_kc.data(), kc_h.data(), kc_h.size() * 2);
    Tensor t_sc = Tensor::allocate(ctx, {4, max_seq}, aila::DType::f32);

    for (int seq_len : seq_lens) {
        const int T = 3;
        const int kv_pos = seq_len - T;
        std::vector<bf16> q_h(static_cast<size_t>(T) * n_heads * hd);
        std::vector<bf16> k_new_h(static_cast<size_t>(T) * hd);
        std::vector<float> w_h(static_cast<size_t>(T) * n_heads);
        for (auto& v : q_h) v = bf16(dist(rng));
        for (int t = 0; t < T; ++t) {
            std::copy(kc_h.begin() + static_cast<size_t>(kv_pos + t) * hd,
                      kc_h.begin() + static_cast<size_t>(kv_pos + t + 1) * hd,
                      k_new_h.begin() + static_cast<size_t>(t) * hd);
        }
        for (auto& v : w_h) v = 0.5f + dist(rng);

        Tensor t_q = Tensor::allocate(ctx, {T, n_heads * hd}, aila::DType::bf16);
        Tensor t_kn = Tensor::allocate(ctx, {T, hd}, aila::DType::bf16);
        Tensor t_w = Tensor::allocate(ctx, {T, n_heads}, aila::DType::f32);
        Tensor t_tk = Tensor::allocate(ctx, {T, index_topk}, aila::DType::s32);
        ctx.memcpy_h2d(t_q.data(), q_h.data(), q_h.size() * 2);
        ctx.memcpy_h2d(t_kn.data(), k_new_h.data(), k_new_h.size() * 2);
        ctx.memcpy_h2d(t_w.data(), w_h.data(), w_h.size() * 4);

        ops::dsa_indexer_cache_and_topk(ctx, t_q, t_kn, t_w, t_kc, t_tk, t_sc,
                                        kv_pos, T, n_heads, hd, max_seq, index_topk);
        ctx.synchronize();

        if (kv_pos + T <= index_topk) {
            std::printf("[PASS] gpu_dsa_indexer_topk_exact_s%d (dense skip)\n", seq_len);
            continue;
        }

        std::vector<int32_t> got_tk(static_cast<size_t>(T) * index_topk);
        ctx.memcpy_d2h(got_tk.data(), t_tk.data(), got_tk.size() * 4);

        bool all_ok = true;
        for (int t = 0; t < T; ++t) {
            const int cur_len = kv_pos + t + 1;
            std::vector<float> scores(cur_len, 0.0f);
            for (int s = 0; s < cur_len; ++s) {
                float sum = 0.0f;
                for (int h = 0; h < n_heads; ++h) {
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) {
                        dot += static_cast<float>(q_h[(static_cast<size_t>(t) * n_heads + h) * hd + d]) *
                               static_cast<float>(kc_h[static_cast<size_t>(s) * hd + d]);
                    }
                    if (dot > 0.0f) sum += dot * w_h[static_cast<size_t>(t) * n_heads + h];
                }
                scores[s] = sum;
            }
            if (cur_len <= index_topk) {
                for (int k = 0; k < index_topk; ++k) {
                    const int exp_id = (k < cur_len) ? k : -1;
                    if (got_tk[static_cast<size_t>(t) * index_topk + k] != exp_id) all_ok = false;
                }
                continue;
            }
            std::vector<int32_t> order(cur_len);
            for (int s = 0; s < cur_len; ++s) order[s] = s;
            std::partial_sort(order.begin(), order.begin() + index_topk, order.end(),
                              [&](int32_t a, int32_t b) {
                                  if (scores[a] != scores[b]) return scores[a] > scores[b];
                                  return a < b;
                              });
            std::vector<int32_t> ref_set(order.begin(), order.begin() + index_topk);
            std::vector<int32_t> got_set(got_tk.begin() + static_cast<size_t>(t) * index_topk,
                                         got_tk.begin() + static_cast<size_t>(t + 1) * index_topk);
            std::sort(ref_set.begin(), ref_set.end());
            std::sort(got_set.begin(), got_set.end());
            if (got_set != ref_set) {
                // Allow boundary tie tolerance only for floating-point rounding across dot-product sums.
                const float kth = scores[order[index_topk - 1]];
                size_t bad = 0;
                for (int32_t g : got_set) {
                    if (g < 0 || g >= cur_len || scores[g] < kth - 1e-4f) ++bad;
                }
                if (bad > 0 || std::unique(got_set.begin(), got_set.end()) != got_set.end()) {
                    all_ok = false;
                    std::printf("[FAIL] gpu_dsa_topk_s%d_t%d bad=%zu kth=%.6f\n", seq_len, t, bad, kth);
                }
            }
        }
        if (!all_ok) {
            std::printf("[FAIL] gpu_dsa_indexer_topk_exact_s%d\n", seq_len);
            ++g_failures;
        } else {
            std::printf("[PASS] gpu_dsa_indexer_topk_exact_s%d\n", seq_len);
        }
    }
}

void test_prefill_dsa_mqa_slm_vs_ref(Context& ctx) {
    const int nh = 16, nkv = 1, hd = 256, max_seq = 64, T = 32, index_topk = 16;
    std::mt19937 rng(1004);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::vector<bf16> q(T * nh * hd), k(T * nkv * hd), v(T * nkv * hd);
    for (auto& x : q) x = bf16(dist(rng));
    for (auto& x : k) x = bf16(dist(rng));
    for (auto& x : v) x = bf16(dist(rng));

    Tensor tq = Tensor::allocate(ctx, {T, nh * hd}, aila::DType::bf16);
    Tensor tk = Tensor::allocate(ctx, {T, nkv * hd}, aila::DType::bf16);
    Tensor tv = Tensor::allocate(ctx, {T, nkv * hd}, aila::DType::bf16);
    Tensor kc_p = Tensor::allocate(ctx, {nkv, max_seq, hd}, aila::DType::bf16);
    Tensor vc_p = Tensor::allocate(ctx, {nkv, max_seq, hd}, aila::DType::bf16);
    Tensor kc_d = Tensor::allocate(ctx, {nkv, max_seq, hd}, aila::DType::bf16);
    Tensor vc_d = Tensor::allocate(ctx, {nkv, max_seq, hd}, aila::DType::bf16);
    Tensor op_dense = Tensor::allocate(ctx, {T, nh * hd}, aila::DType::bf16);
    Tensor od_dense = Tensor::allocate(ctx, {T, nh * hd}, aila::DType::bf16);
    ctx.memcpy_h2d(tq.data(), q.data(), q.size() * 2);
    ctx.memcpy_h2d(tk.data(), k.data(), k.size() * 2);
    ctx.memcpy_h2d(tv.data(), v.data(), v.size() * 2);

    // Dense prefill vs step-by-step decode
    ops::dsa_nope_mqa_attention(ctx, tq, tk, tv, kc_p, vc_p, op_dense, 0, T, nh, nkv, hd, max_seq, nullptr, 2048);
    for (int t = 0; t < T; ++t) {
        Tensor qt = Tensor::view(ctx, tq.data_as<bf16>() + t * nh * hd, {1, nh * hd}, aila::DType::bf16);
        Tensor kt = Tensor::view(ctx, tk.data_as<bf16>() + t * nkv * hd, {1, nkv * hd}, aila::DType::bf16);
        Tensor vt = Tensor::view(ctx, tv.data_as<bf16>() + t * nkv * hd, {1, nkv * hd}, aila::DType::bf16);
        Tensor ot = Tensor::view(ctx, od_dense.data_as<bf16>() + t * nh * hd, {1, nh * hd}, aila::DType::bf16);
        ops::dsa_nope_mqa_attention(ctx, qt, kt, vt, kc_d, vc_d, ot, t, 1, nh, nkv, hd, max_seq, nullptr, 2048);
    }

    // Sparse prefill vs step-by-step sparse decode.
    // Match dsa_indexer_cache_and_topk contract: for cur_len <= index_topk write [0..cur_len-1, -1..].
    std::vector<int32_t> topk_h(static_cast<size_t>(T) * index_topk, -1);
    for (int t = 0; t < T; ++t) {
        const int lim = t + 1;
        for (int j = 0; j < index_topk; ++j) {
            if (lim <= index_topk) {
                topk_h[static_cast<size_t>(t) * index_topk + j] = (j < lim) ? j : -1;
            } else {
                topk_h[static_cast<size_t>(t) * index_topk + j] = (j * 2) % lim;
            }
        }
    }
    Tensor t_tk = Tensor::allocate(ctx, {T, index_topk}, aila::DType::s32);
    Tensor op_sp = Tensor::allocate(ctx, {T, nh * hd}, aila::DType::bf16);
    Tensor od_sp = Tensor::allocate(ctx, {T, nh * hd}, aila::DType::bf16);
    ctx.memcpy_h2d(t_tk.data(), topk_h.data(), topk_h.size() * 4);
    ops::dsa_nope_mqa_attention(ctx, tq, tk, tv, kc_p, vc_p, op_sp, 0, T, nh, nkv, hd, max_seq, &t_tk, index_topk);
    for (int t = 0; t < T; ++t) {
        Tensor qt = Tensor::view(ctx, tq.data_as<bf16>() + t * nh * hd, {1, nh * hd}, aila::DType::bf16);
        Tensor kt = Tensor::view(ctx, tk.data_as<bf16>() + t * nkv * hd, {1, nkv * hd}, aila::DType::bf16);
        Tensor vt = Tensor::view(ctx, tv.data_as<bf16>() + t * nkv * hd, {1, nkv * hd}, aila::DType::bf16);
        Tensor ot = Tensor::view(ctx, od_sp.data_as<bf16>() + t * nh * hd, {1, nh * hd}, aila::DType::bf16);
        Tensor tkt = Tensor::view(ctx, t_tk.data_as<int32_t>() + t * index_topk, {1, index_topk}, aila::DType::s32);
        ops::dsa_nope_mqa_attention(ctx, qt, kt, vt, kc_d, vc_d, ot, t, 1, nh, nkv, hd, max_seq, &tkt, index_topk);
    }
    ctx.synchronize();

    std::vector<bf16> hpd(T * nh * hd), hdd(T * nh * hd), hps(T * nh * hd), hds(T * nh * hd);
    std::vector<float> r_d(T * nh * hd), r_s(T * nh * hd);
    ctx.memcpy_d2h(hpd.data(), op_dense.data(), hpd.size() * 2);
    ctx.memcpy_d2h(hdd.data(), od_dense.data(), hdd.size() * 2);
    ctx.memcpy_d2h(hps.data(), op_sp.data(), hps.size() * 2);
    ctx.memcpy_d2h(hds.data(), od_sp.data(), hds.size() * 2);
    for (size_t i = 0; i < r_d.size(); ++i) {
        r_d[i] = static_cast<float>(hdd[i]);
        r_s[i] = static_cast<float>(hds[i]);
    }
    check_close_bf16("prefill_dsa_mqa_slm_dense", hpd, r_d, 2e-2f, 2e-2f);
    check_close_bf16("prefill_dsa_mqa_slm_sparse", hps, r_s, 2e-2f, 2e-2f);
}

void test_l0_dsa_sparse_pipeline_ctrl(Context& ctx) {
    auto& actx = ctx.aurex();
    const int nh = 16, nkv = 1, hd = 256, idx_nh = 4, idx_hd = 128;
    const int max_seq = 2560, index_topk = 2048, pos = 2299;
    std::mt19937 rng(1005);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    auto make_bf16 = [&](size_t n) {
        std::vector<bf16> v(n);
        for (auto& x : v) x = bf16(dist(rng));
        return v;
    };
    auto up_bf16 = [&](const std::vector<bf16>& h, std::vector<int64_t> sh) {
        Tensor t = Tensor::allocate(ctx, sh, aila::DType::bf16);
        ctx.memcpy_h2d(t.data(), h.data(), h.size() * 2);
        return t;
    };

    const auto kc0 = make_bf16(static_cast<size_t>(nkv) * max_seq * hd);
    const auto vc0 = make_bf16(static_cast<size_t>(nkv) * max_seq * hd);
    const auto ikc0 = make_bf16(static_cast<size_t>(max_seq) * idx_hd);
    Tensor kc_e = up_bf16(kc0, {nkv, max_seq, hd}), kc_l = up_bf16(kc0, {nkv, max_seq, hd});
    Tensor vc_e = up_bf16(vc0, {nkv, max_seq, hd}), vc_l = up_bf16(vc0, {nkv, max_seq, hd});
    Tensor ikc_e = up_bf16(ikc0, {max_seq, idx_hd}), ikc_l = up_bf16(ikc0, {max_seq, idx_hd});
    Tensor t_q = up_bf16(make_bf16(nh * hd), {1, nh * hd});
    Tensor t_kn = up_bf16(make_bf16(nkv * hd), {1, nkv * hd});
    Tensor t_vn = up_bf16(make_bf16(nkv * hd), {1, nkv * hd});
    Tensor t_iq = up_bf16(make_bf16(idx_nh * idx_hd), {1, idx_nh * idx_hd});
    Tensor t_ikn = up_bf16(make_bf16(idx_hd), {1, idx_hd});
    std::vector<float> iw_h(idx_nh);
    for (auto& v : iw_h) v = 0.5f + dist(rng);
    Tensor t_iw = Tensor::allocate(ctx, {1, idx_nh}, aila::DType::f32);
    ctx.memcpy_h2d(t_iw.data(), iw_h.data(), iw_h.size() * 4);

    Tensor sc_e = Tensor::allocate(ctx, {1, max_seq}, aila::DType::f32);
    Tensor sc_l = Tensor::allocate(ctx, {1, max_seq}, aila::DType::f32);
    Tensor tk_e = Tensor::allocate(ctx, {1, index_topk}, aila::DType::s32);
    Tensor tk_l = Tensor::allocate(ctx, {1, index_topk}, aila::DType::s32);
    Tensor o_e = Tensor::allocate(ctx, {1, nh * hd}, aila::DType::bf16);
    Tensor o_l = Tensor::allocate(ctx, {1, nh * hd}, aila::DType::bf16);

    ops::dsa_indexer_cache_and_topk(ctx, t_iq, t_ikn, t_iw, ikc_e, tk_e, sc_e,
                                    pos, 1, idx_nh, idx_hd, max_seq, index_topk);
    ops::dsa_nope_mqa_attention(ctx, t_q, t_kn, t_vn, kc_e, vc_e, o_e,
                                pos, 1, nh, nkv, hd, max_seq, &tk_e, index_topk);
    ctx.synchronize();

    int32_t* d_pos = static_cast<int32_t*>(ctx.alloc_device(sizeof(int32_t)));
    ctx.memcpy_h2d(d_pos, &pos, sizeof(int32_t));
    ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    cl_desc.commandQueueGroupOrdinal = actx.compute_ordinal();
    ze_command_list_handle_t cl = nullptr;
    if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cl_desc, &cl) != ZE_RESULT_SUCCESS) {
        std::printf("[FAIL] l0_dsa_sparse_pipeline: zeCommandListCreate failed\n");
        ctx.free_device(d_pos);
        ++g_failures;
        return;
    }
    auto bar = [&]() { zeCommandListAppendBarrier(cl, nullptr, 0, nullptr); };
    ops::append_ml5_dsa_idx_k_write_ctrl_l0(actx, cl, t_ikn.data_as<bf16>(), ikc_l.data_as<bf16>(), d_pos, idx_hd);
    bar();
    ops::append_ml5_dsa_idx_score_ctrl_l0(actx, cl, t_iq.data_as<bf16>(), ikc_l.data_as<bf16>(),
                                          t_iw.data_as<float>(), sc_l.data_as<float>(), d_pos, idx_nh, idx_hd);
    bar();
    ops::append_ml5_dsa_idx_topk_ctrl_l0(actx, cl, sc_l.data_as<float>(), tk_l.data_as<int32_t>(), d_pos, index_topk);
    bar();
    ops::append_ml5_dsa_kv_write_ctrl_l0(actx, cl, t_kn.data_as<bf16>(), t_vn.data_as<bf16>(),
                                         kc_l.data_as<bf16>(), vc_l.data_as<bf16>(), d_pos, nkv, hd, max_seq);
    bar();
    ops::append_ml5_dsa_sparse_attn_ctrl_l0(actx, cl, t_q.data_as<bf16>(), kc_l.data_as<bf16>(), vc_l.data_as<bf16>(),
                                            tk_l.data_as<int32_t>(), o_l.data_as<bf16>(), d_pos,
                                            nh, nkv, hd, max_seq, index_topk);
    bar();
    zeCommandListClose(cl);
    actx.execute_command_list(cl, true);
    zeCommandListDestroy(cl);
    ctx.free_device(d_pos);

    std::vector<int32_t> htk_e(index_topk), htk_l(index_topk);
    ctx.memcpy_d2h(htk_e.data(), tk_e.data(), index_topk * 4);
    ctx.memcpy_d2h(htk_l.data(), tk_l.data(), index_topk * 4);
    std::sort(htk_e.begin(), htk_e.end());
    std::sort(htk_l.begin(), htk_l.end());
    if (htk_e != htk_l) {
        std::printf("[FAIL] l0_dsa_sparse_pipeline_topk_ids mismatch\n");
        ++g_failures;
    } else {
        std::printf("[PASS] l0_dsa_sparse_pipeline_topk_ids exact match\n");
    }

    std::vector<bf16> ho_e(nh * hd), ho_l(nh * hd);
    std::vector<float> ref_o(nh * hd);
    ctx.memcpy_d2h(ho_e.data(), o_e.data(), ho_e.size() * 2);
    ctx.memcpy_d2h(ho_l.data(), o_l.data(), ho_l.size() * 2);
    for (size_t i = 0; i < ref_o.size(); ++i) ref_o[i] = static_cast<float>(ho_e[i]);
    check_close_bf16("l0_dsa_sparse_pipeline_attn", ho_l, ref_o, 2e-2f, 2e-2f);
}

void test_grouped_cpu_w2_and_ce_direct_prefill(Context& ctx) {
    // 1. Grouped column-sparse CPU W2_col vs single-row CPU W2_col (exact parity across row_counts 1, 5, 16, 25)
    {
        const int L = 768, Eh = 256;
        const int row_counts[4] = {1, 5, 16, 25};
        int total_rows = 0;
        for (int rc : row_counts) total_rows += rc;
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        std::vector<std::vector<uint8_t>> w_cols(4), s_cols(4);
        std::vector<bf16> h_all(static_cast<size_t>(total_rows) * Eh);
        for (auto& v : h_all) {
            const float x = dist(rng);
            v = (x > 0.25f) ? bf16(x * 4.0f) : bf16(0.0f); // ~25% sparse non-negative
        }
        std::vector<float> out_ref(static_cast<size_t>(total_rows) * L, 0.0f);
        std::vector<float> out_grp(static_cast<size_t>(total_rows) * L, 0.0f);
        std::vector<ops::cpu::Mxfp4CpuW2OnlyTask> single_tasks;
        std::vector<ops::cpu::Mxfp4CpuGroupedW2Expert> grp_experts;

        int row_off = 0;
        for (int e = 0; e < 4; ++e) {
            std::vector<float> w2(static_cast<size_t>(L) * Eh);
            for (auto& v : w2) v = dist(rng);
            std::vector<uint32_t> p2;
            std::vector<uint8_t> s2;
            aurex::quantize_mxfp4_host(w2.data(), L, Eh, p2, s2);
            w_cols[e].resize(p2.size() * 4);
            s_cols[e].resize(s2.size());
            ops::cpu::transpose_mxfp4_w2_row_to_col(
                reinterpret_cast<const uint8_t*>(p2.data()), s2.data(),
                w_cols[e].data(), s_cols[e].data(), L, Eh);

            ops::cpu::Mxfp4CpuGroupedW2Expert ge{};
            ge.w2_weight = reinterpret_cast<const uint32_t*>(w_cols[e].data());
            ge.w2_scales = s_cols[e].data();
            ge.h_bf16 = h_all.data() + static_cast<size_t>(row_off) * Eh;
            ge.out_ptr = out_grp.data() + static_cast<size_t>(row_off) * L;
            ge.row_count = row_counts[e];
            grp_experts.push_back(ge);

            for (int r = 0; r < row_counts[e]; ++r) {
                ops::cpu::Mxfp4CpuW2OnlyTask t{};
                t.w2_weight = ge.w2_weight;
                t.w2_scales = ge.w2_scales;
                t.h_bf16 = ge.h_bf16 + static_cast<size_t>(r) * Eh;
                t.out_ptr = out_ref.data() + static_cast<size_t>(row_off + r) * L;
                single_tasks.push_back(t);
            }
            row_off += row_counts[e];
        }
        ops::cpu::CpuTilePool pool(4, 3);
        ops::cpu::mxfp4_cpu_w2_col_batch_forward(single_tasks.data(), total_rows, nullptr, L, Eh, &pool);
        ops::cpu::mxfp4_cpu_grouped_w2_col_batch_forward(grp_experts.data(), 4, L, Eh, &pool);
        check_close("mxfp4_cpu_grouped_w2_vs_single", out_grp, out_ref, 1e-4f, 1e-4f);
    }

    // 2. ExpertCache prefill with large_pages=true (ordinal-1 Copy Engine direct DMA + overlapped grouped cpu_w2)
    //    over 2 back-to-back layers vs pure-GPU reference.
    {
        const int L = 128, Eh = 128, E = 8, K = 2, T = 20;
        std::mt19937 rng(888);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

        aila::MistralLarge5CacheConfig cfg_ref{};
        cfg_ref.num_moe_layers = 2;
        cfg_ref.num_experts_per_layer = E;
        cfg_ref.latent_size = L;
        cfg_ref.intermediate_size = Eh;
        cfg_ref.top_k = K;
        cfg_ref.staging_slots = 2;
        cfg_ref.use_large_pages = false;
        cfg_ref.enable_cpu_overlap = false;
        cfg_ref.prefill_cpu_max_rows = 0;
        cfg_ref.enable_adaptive_swap = false;

        aila::MistralLarge5CacheConfig cfg_ce = cfg_ref;
        cfg_ce.use_large_pages = true; // exercises ordinal-1 CE direct DMA if large pages available!
        cfg_ce.enable_cpu_overlap = true;
        cfg_ce.cpu_threads = 4;
        cfg_ce.cpu_exact_f32 = true;
        cfg_ce.prefill_cpu_max_rows = 4;

        aila::MistralLarge5ExpertCache cache_ref, cache_ce;
        std::string err;
        if (!cache_ref.AllocateSynthetic(ctx, cfg_ref, /*num_gpu_slots=*/4, &err) ||
            !cache_ce.AllocateSynthetic(ctx, cfg_ce, /*num_gpu_slots=*/4, &err)) {
            std::printf("[FAIL] ce_direct_prefill alloc: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        for (int l = 0; l < 2; ++l) {
            for (int e = 0; e < E; ++e) {
                std::vector<float> w1(static_cast<size_t>(Eh) * L), w2(static_cast<size_t>(L) * Eh);
                for (auto& v : w1) v = dist(rng);
                for (auto& v : w2) v = dist(rng);
                std::vector<uint32_t> p1, p2;
                std::vector<uint8_t> s1, s2;
                aurex::quantize_mxfp4_host(w1.data(), Eh, L, p1, s1);
                aurex::quantize_mxfp4_host(w2.data(), L, Eh, p2, s2);
                cache_ref.WriteSyntheticExpert(l, e, p1.data(), s1.data(), p2.data(), s2.data());
                cache_ce.WriteSyntheticExpert(l, e, p1.data(), s1.data(), p2.data(), s2.data());
            }
        }

        std::vector<bf16> lat(static_cast<size_t>(T) * L);
        for (auto& v : lat) v = bf16(dist(rng) * 3.0f);
        // Mix small-hit, large-hit, small-cold (CPU), and large-cold (CE direct DMA + GPU XMX) across 2 layers!
        std::vector<int32_t> ids(static_cast<size_t>(T) * K);
        for (int t = 0; t < T; ++t) {
            ids[t * K + 0] = (t < 10) ? 0 : ((t < 15) ? 1 : (2 + (t % 2))); // hits (0,1) + small cold (2,3)
            ids[t * K + 1] = (t < 12) ? 4 : (5 + (t % 3));                  // large cold (4) + small cold (5,6,7)
        }
        Tensor t_lat = Tensor::allocate(ctx, {T, L}, aila::DType::bf16);
        Tensor t_ids = Tensor::allocate(ctx, {T, K}, aila::DType::s32);
        Tensor out_r = Tensor::allocate(ctx, {T, K, L}, aila::DType::f32);
        Tensor out_c = Tensor::allocate(ctx, {T, K, L}, aila::DType::f32);
        ctx.memcpy_h2d(t_lat.data(), lat.data(), lat.size() * 2);
        ctx.memcpy_h2d(t_ids.data(), ids.data(), ids.size() * 4);

        for (int l = 0; l < 2; ++l) {
            ctx.queue().memset(out_r.data(), 0, out_r.size_bytes());
            ctx.queue().memset(out_c.data(), 0, out_c.size_bytes());
            cache_ref.ForwardLayer(ctx, l, t_lat.data_as<bf16>(), t_ids.data_as<int32_t>(), out_r.data_as<float>(), T);
            cache_ce.BeginPrefillLayerAsync(ctx, l, t_lat.data_as<bf16>(), t_ids.data_as<int32_t>(), T);
            cache_ce.FinishPrefillLayer(ctx, l, t_lat.data_as<bf16>(), out_c.data_as<float>(), T);
            ctx.synchronize();
            std::vector<float> hr(static_cast<size_t>(T) * K * L), hc(static_cast<size_t>(T) * K * L);
            ctx.memcpy_d2h(hr.data(), out_r.data(), hr.size() * 4);
            ctx.memcpy_d2h(hc.data(), out_c.data(), hc.size() * 4);
            std::string label = "prefill_ce_direct_overlapped_L" + std::to_string(l) +
                                (cache_ce.UsingLargePages() ? "_lp1" : "_lp0");
            check_close(label.c_str(), hc, hr, 5e-3f, 5e-3f);
        }
    }
}

void run_prefill_microbench(Context& ctx) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::printf("=== ML5 Prefill Microbench (T=1024) ===\n");
    const int T = 1024, H = 24, nh = 4, kd = 128, vd = 64, S = 3, D = 3072;
    const int q_dim = H * kd, k_dim = H * nh * kd, v_dim = H * nh * vd, o_dim = H * vd;

    // 1. GDP scan_gated_norm vs gdp_householder_scan
    {
        Tensor qc = Tensor::allocate(ctx, {T, q_dim}, aila::DType::bf16);
        Tensor kc = Tensor::allocate(ctx, {T, k_dim}, aila::DType::bf16);
        Tensor vc = Tensor::allocate(ctx, {T, v_dim}, aila::DType::bf16);
        Tensor db = Tensor::allocate(ctx, {T, H + H * nh}, aila::DType::f32);
        Tensor dec = Tensor::allocate(ctx, {T, H}, aila::DType::f32);
        Tensor bet = Tensor::allocate(ctx, {T, H * nh}, aila::DType::f32);
        Tensor qkvg = Tensor::allocate(ctx, {T, q_dim + k_dim + v_dim + o_dim}, aila::DType::bf16);
        Tensor alog = Tensor::allocate(ctx, {H}, aila::DType::bf16);
        Tensor dtb = Tensor::allocate(ctx, {H}, aila::DType::bf16);
        Tensor onw = Tensor::allocate(ctx, {o_dim}, aila::DType::bf16);
        Tensor st = Tensor::allocate(ctx, {H, vd, kd}, aila::DType::f32);
        Tensor out = Tensor::allocate(ctx, {T, o_dim}, aila::DType::bf16);
        ctx.queue().memset(qc.data(), 0, qc.size_bytes());
        ctx.queue().memset(kc.data(), 0, kc.size_bytes());
        ctx.queue().memset(vc.data(), 0, vc.size_bytes());
        ctx.queue().memset(db.data(), 0, db.size_bytes());
        ctx.queue().memset(dec.data(), 0, dec.size_bytes());
        ctx.queue().memset(bet.data(), 0, bet.size_bytes());
        ctx.queue().memset(qkvg.data(), 0, qkvg.size_bytes());
        ctx.queue().memset(alog.data(), 0, alog.size_bytes());
        ctx.queue().memset(dtb.data(), 0, dtb.size_bytes());
        ctx.queue().memset(onw.data(), 0, onw.size_bytes());
        ctx.queue().memset(st.data(), 0, st.size_bytes());
        ctx.synchronize();

        // Warmup
        ops::gdp_householder_scan_gated_norm(
            ctx, qc, kc, vc, db, alog, dtb, qkvg, q_dim + k_dim + v_dim + o_dim, q_dim + k_dim + v_dim,
            onw, st, out, T, H, nh, kd, vd, false, -10.0f, 1e-5f);
        ctx.synchronize();

        auto t0 = clk::now();
        for (int i = 0; i < 32; ++i) {
            ops::gdp_householder_scan_gated_norm(
                ctx, qc, kc, vc, db, alog, dtb, qkvg, q_dim + k_dim + v_dim + o_dim, q_dim + k_dim + v_dim,
                onw, st, out, T, H, nh, kd, vd, false, -10.0f, 1e-5f);
        }
        ctx.synchronize();
        const double fused_ms = ms(t0, clk::now());

        ops::gdp_householder_scan(ctx, qc, kc, vc, dec, bet, alog, dtb, st, out, T, H, nh, kd, vd, false, -10.0f);
        ctx.synchronize();
        t0 = clk::now();
        for (int i = 0; i < 32; ++i) {
            ops::gdp_householder_scan(ctx, qc, kc, vc, dec, bet, alog, dtb, st, out, T, H, nh, kd, vd, false, -10.0f);
        }
        ctx.synchronize();
        const double unfused_ms = ms(t0, clk::now());
        std::printf("[Bench] GDP scan 32x (T=1024): fused_slm=%.2f ms (%.2f ms/L), unfused_1sg=%.2f ms (%.2f ms/L)\n",
                    fused_ms, fused_ms / 32.0, unfused_ms, unfused_ms / 32.0);
    }

    // 2. wide_read_rms_norm & wide_write_inplace
    {
        Tensor streams = Tensor::allocate(ctx, {T, S, D}, aila::DType::bf16);
        Tensor upd = Tensor::allocate(ctx, {T, D}, aila::DType::bf16);
        Tensor rl = Tensor::allocate(ctx, {S}, aila::DType::bf16);
        Tensor nw = Tensor::allocate(ctx, {D}, aila::DType::bf16);
        ctx.queue().memset(streams.data(), 0, streams.size_bytes());
        ctx.queue().memset(upd.data(), 0, upd.size_bytes());
        ctx.queue().memset(rl.data(), 0, rl.size_bytes());
        ctx.queue().memset(nw.data(), 0, nw.size_bytes());
        ctx.synchronize();
        ops::wide_read_rms_norm(ctx, streams, rl, nw, upd, T, S, D, 1e-5f);
        ops::wide_write_inplace(ctx, streams, upd, rl, rl, T, S, D, 0.5f);
        ctx.synchronize();
        auto t0 = clk::now();
        for (int i = 0; i < 100; ++i) ops::wide_read_rms_norm(ctx, streams, rl, nw, upd, T, S, D, 1e-5f);
        ctx.synchronize();
        const double r_ms = ms(t0, clk::now());
        t0 = clk::now();
        for (int i = 0; i < 72; ++i) ops::wide_write_inplace(ctx, streams, upd, rl, rl, T, S, D, 0.5f);
        ctx.synchronize();
        const double w_ms = ms(t0, clk::now());
        std::printf("[Bench] wide_read 100x=%.2f ms, wide_write 72x=%.2f ms\n", r_ms, w_ms);
    }

    // 3. Copy Engine DMA bandwidth: sycl::malloc_host vs alloc_large_host vs memcpy
    {
        const size_t bytes = 50ULL << 20; // 50 MiB (~16 cold experts)
        void* dev_buf = ctx.alloc_device(bytes);
        void* pin_buf = sycl::malloc_host(bytes, ctx.queue());
        void* large_buf = nullptr;
        aila::test::AlignedHostBuffer fallback_large_buf;
        bool is_large = false;
        try {
            large_buf = ctx.alloc_large_host(bytes);
            is_large = (large_buf != nullptr);
        } catch (...) {}
        if (!large_buf) {
            fallback_large_buf = aila::test::AlignedHostBuffer(bytes, 4096);
            large_buf = fallback_large_buf.data();
        }
        aila::test::require(large_buf != nullptr, "Failed to allocate aligned host buffer");
        std::memset(pin_buf, 1, bytes);
        std::memset(large_buf, 2, bytes);

        auto& actx = ctx.aurex();
        const int iters = 20;
        // 3a. SYCL queue memcpy from pinned
        ctx.queue().memcpy(dev_buf, pin_buf, bytes).wait();
        auto t0 = clk::now();
        for (int i = 0; i < iters; ++i) ctx.queue().memcpy(dev_buf, pin_buf, bytes);
        ctx.queue().wait();
        double sycl_pin_ms = ms(t0, clk::now());

        // 3b. Aurex Copy Engine (ordinal 1) from pinned
        actx.copy_sync(dev_buf, pin_buf, bytes);
        t0 = clk::now();
        for (int i = 0; i < iters; ++i) actx.copy_async(dev_buf, pin_buf, bytes);
        actx.sync_copy();
        double ce_pin_ms = ms(t0, clk::now());

        // 3c. Aurex Copy Engine (ordinal 1) DIRECTLY from large-page / pageable host!
        double ce_direct_ms = -1.0;
        try {
            actx.copy_sync(dev_buf, large_buf, bytes);
            t0 = clk::now();
            for (int i = 0; i < iters; ++i) actx.copy_async(dev_buf, large_buf, bytes);
            actx.sync_copy();
            ce_direct_ms = ms(t0, clk::now());
        } catch (const std::exception& e) {
            std::printf("[Bench] CE direct from large_host failed: %s\n", e.what());
        }

        // 3d. Single-thread vs 8-thread memcpy large_buf -> pin_buf
        std::memcpy(pin_buf, large_buf, bytes);
        t0 = clk::now();
        for (int i = 0; i < iters; ++i) std::memcpy(pin_buf, large_buf, bytes);
        double mc1_ms = ms(t0, clk::now());

        ops::cpu::CpuTilePool pool(8, 3);
        t0 = clk::now();
        for (int i = 0; i < iters; ++i) {
            pool.ParallelFor(16, [&](int first, int last) {
                const size_t chunk = bytes / 16;
                for (int c = first; c < last; ++c) {
                    std::memcpy(static_cast<uint8_t*>(pin_buf) + c * chunk,
                                static_cast<const uint8_t*>(large_buf) + c * chunk, chunk);
                }
            });
        }
        double mc8_ms = ms(t0, clk::now());

        const double total_gb = (static_cast<double>(bytes) * iters) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[Bench] H2D 1.0 GiB (large_pages=%d, has_ce=%d): sycl_pin=%.2f GB/s (%.1fms), ce_pin=%.2f GB/s (%.1fms), ce_direct=%.2f GB/s (%.1fms), memcpy1T=%.2f GB/s, memcpy8T=%.2f GB/s\n",
                    is_large ? 1 : 0, actx.device_info().has_dedicated_copy_engine ? 1 : 0,
                    total_gb / (sycl_pin_ms / 1000.0), sycl_pin_ms,
                    total_gb / (ce_pin_ms / 1000.0), ce_pin_ms,
                    (ce_direct_ms > 0.0) ? (total_gb / (ce_direct_ms / 1000.0)) : 0.0, ce_direct_ms,
                    total_gb / (mc1_ms / 1000.0),
                    total_gb / (mc8_ms / 1000.0));

        ctx.free_device(dev_buf);
        sycl::free(pin_buf, ctx.queue());
        if (is_large) ctx.free_host(large_buf);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool bench_only = false;
    bool real_only = false;
    std::string cli_model_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--bench") bench_only = true;
        else if (arg == "--real-only") real_only = true;
        else if (arg == "--model" && i + 1 < argc) cli_model_dir = argv[++i];
    }
    try {
        if (real_only) {
            const bool ran = test_real_metadata_and_tokenizer(cli_model_dir);
            if (g_failures > 0) {
                std::printf("[FAILED] %d failures\n", g_failures);
                return 1;
            }
            if (!ran) {
                return aila::test::kSkipReturnCode;
            }
            std::printf("[ALL PASS] AilaMistralLarge5Tests (--real-only)\n");
            return 0;
        }
        auto ctx = Context::make_primary_context();
        if (bench_only) {
            run_prefill_microbench(*ctx);
            return 0;
        }
        test_wide_and_clamped_relu2(*ctx);
        test_gdp_conv_and_scan(*ctx);
        test_dsa_and_router(*ctx);
        test_router_parallel_vs_ref(*ctx);
        test_mxfp4_cpu_vs_gpu(*ctx);
        test_expert_cache_synthetic(*ctx);
        test_adaptive_swap_roundtrip(*ctx);
        test_hetero_async_vs_sync_parity(*ctx);
        test_mlx8_f16_vs_f32(*ctx);
        test_ml5_l0_ops_vs_eager(*ctx);
        test_prefill_cold_hetero_split(*ctx);
        test_mxfp4_cpu_grouped_vs_single(*ctx);
        test_prefill_linear_bf16_vec_vs_ref(*ctx);
        test_prefill_gdp_scan_gn_vs_ref(*ctx);
        test_gpu_dsa_indexer_topk_exact(*ctx);
        test_prefill_dsa_mqa_slm_vs_ref(*ctx);
        test_l0_dsa_sparse_pipeline_ctrl(*ctx);
        test_grouped_cpu_w2_and_ce_direct_prefill(*ctx);
        (void)test_real_metadata_and_tokenizer(cli_model_dir);
        if (g_failures > 0) {
            std::printf("[FAILED] %d failures\n", g_failures);
            return 1;
        }
        std::printf("[ALL PASS] AilaMistralLarge5Tests\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("[EXCEPTION] %s\n", e.what());
        return 2;
    }
}
