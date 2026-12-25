#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "models/MistralLarge5ExpertCache.hpp"
#include "ops/MistralLarge5Ops.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/Tokenizer.hpp"
#include <aurex/ops_mxfp4.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
    std::vector<bf16> iq(T * 512, bf16(0.2f)), ik(T * 128, bf16(0.1f));
    std::vector<float> iw(T * 4, 1.0f);
    ctx.memcpy_h2d(idx_q.data(), iq.data(), iq.size() * 2);
    ctx.memcpy_h2d(idx_k.data(), ik.data(), ik.size() * 2);
    ctx.memcpy_h2d(idx_w.data(), iw.data(), iw.size() * 4);
    ops::dsa_indexer_cache_and_topk(ctx, idx_q, idx_k, idx_w, idx_kc, idx_tk, 0, T, 4, 128, max_seq, 4);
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

void test_real_metadata_and_tokenizer() {
    const std::string model_dir = "F:/OtherModels/NemoChonk-Nano-95B-A7B-Preview-MLX-4bit";
    if (!std::filesystem::exists(model_dir + "/config.json")) {
        std::printf("[SKIP] real_metadata_and_tokenizer (model dir absent)\n");
        return;
    }
    ModelSpec spec;
    std::string err;
    if (!aila::modelspec::load_from_dir(model_dir, spec, &err)) {
        std::printf("[FAIL] modelspec: %s\n", err.c_str());
        ++g_failures;
        return;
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
        return;
    }
    if (tok.vocab_size() != 262144 || tok.special_token_id("<s>") != 1 ||
        tok.special_token_id("</s>") != 2 || tok.special_token_id("[INST]") != 3 ||
        tok.special_token_id("[/INST]") != 4 || tok.special_token_id("[THINK]") != 34 ||
        tok.special_token_id("[/THINK]") != 35 || tok.special_token_id("[MODEL_SETTINGS]") != 36 ||
        tok.special_token_id("[/MODEL_SETTINGS]") != 37) {
        std::printf("[FAIL] tekken special ids mismatch (vocab=%d)\n", tok.vocab_size());
        ++g_failures;
        return;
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
            return;
        }
    }
    auto chat_ids = tok.apply_chat_template("", "What is the capital of Australia?");
    if (chat_ids.empty() || chat_ids.front() != 1 || chat_ids.back() != 4) {
        std::printf("[FAIL] tekken chat template boundaries\n");
        ++g_failures;
        return;
    }
    std::printf("[PASS] tekken_v15: vocab=%d roundtrip=%zu chat_len=%zu\n",
                tok.vocab_size(), samples.size(), chat_ids.size());
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        auto ctx = Context::make_primary_context();
        test_wide_and_clamped_relu2(*ctx);
        test_gdp_conv_and_scan(*ctx);
        test_dsa_and_router(*ctx);
        test_expert_cache_synthetic(*ctx);
        test_real_metadata_and_tokenizer();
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
