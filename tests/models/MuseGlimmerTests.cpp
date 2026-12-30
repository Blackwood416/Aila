#include "../TestCommon.hpp"
#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "ops/MlxAffineCpuOps.hpp"
#include "ops/MlxAffineLinear.hpp"
#include "ops/muse_glimmer/MuseGlimmerL0Ops.hpp"
#include "ops/muse_glimmer/MuseGlimmerOps.hpp"
#include "models/muse_glimmer/MuseGlimmerBackend.hpp"
#include "ops/Ops.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"
#include "utils/Tokenizer.hpp"

#include <aurex/memory.hpp>
#include <aurex/ops.hpp>
#include <aurex/ops_mlx_quant.hpp>

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

void test_rms_norm_unit_offset(Context& ctx) {
    std::cout << "\n=== Test 1: ops::rms_norm_unit_offset (eps=1e-5 & 1e-8) ===\n";
    const int rows = 5;
    const int hidden = 6656;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    std::vector<bf16> hx(rows * hidden), hw(hidden), hy_gpu(rows * hidden);
    for (auto& v : hx) v = bf16(dist(rng));
    for (auto& v : hw) v = bf16(dist(rng) * 0.5f);

    Tensor x = Tensor::allocate(ctx, {rows, hidden}, aila::DType::bf16);
    Tensor w = Tensor::allocate(ctx, {hidden}, aila::DType::bf16);
    Tensor y = Tensor::allocate(ctx, {rows, hidden}, aila::DType::bf16);
    ctx.memcpy_h2d(x.data(), hx.data(), hx.size() * sizeof(bf16));
    ctx.memcpy_h2d(w.data(), hw.data(), hw.size() * sizeof(bf16));

    for (float eps : {1e-5f, 1e-8f}) {
        ops::rms_norm_unit_offset(ctx, x, w, eps, y, rows, hidden);
        ctx.memcpy_d2h(hy_gpu.data(), y.data(), hy_gpu.size() * sizeof(bf16));

        float max_err = 0.0f;
        for (int r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (int c = 0; c < hidden; ++c) {
                double v = static_cast<float>(hx[r * hidden + c]);
                sq += v * v;
            }
            float inv = 1.0f / std::sqrt(static_cast<float>(sq / hidden) + eps);
            for (int c = 0; c < hidden; ++c) {
                float ref = static_cast<float>(hx[r * hidden + c]) * inv * (1.0f + static_cast<float>(hw[c]));
                float diff = std::abs(static_cast<float>(hy_gpu[r * hidden + c]) - static_cast<float>(bf16(ref)));
                if (diff > max_err) max_err = diff;
            }
        }
        std::cout << "  eps=" << eps << " max_abs_err=" << max_err << "\n";
        check(max_err <= 2e-2f, "rms_norm_unit_offset matches FP32 reference");
    }
}

void test_qk_norm_rope_and_swa_attention(Context& ctx) {
    std::cout << "\n=== Test 2: muse_glimmer_qk_norm_rope_kv_write + attention (NoPE + SWA ring wrap) ===\n";
    const int num_heads = 32;
    const int num_kv_heads = 2;
    const int head_dim = 128;
    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int qkvg_dim = 2 * q_dim + 2 * kv_dim;
    const int sw = 12;
    const int kv_cap = 16; // triggers ring wraparound!
    const int seq_len = 20; // > kv_cap to wrap
    const float eps = 1e-5f;
    const float qk_scale = 3.87f;
    const float theta = 500000.0f;

    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<bf16> h_qkvg(seq_len * qkvg_dim);
    for (auto& v : h_qkvg) v = bf16(dist(rng));

    Tensor qkvg = Tensor::allocate(ctx, {seq_len, qkvg_dim}, aila::DType::bf16);
    Tensor q_out = Tensor::allocate(ctx, {seq_len, q_dim}, aila::DType::bf16);
    Tensor g_out = Tensor::allocate(ctx, {seq_len, q_dim}, aila::DType::bf16);
    Tensor k_cache = Tensor::allocate(ctx, {num_kv_heads, kv_cap, head_dim}, aila::DType::bf16);
    Tensor v_cache = Tensor::allocate(ctx, {num_kv_heads, kv_cap, head_dim}, aila::DType::bf16);
    Tensor attn_out = Tensor::allocate(ctx, {seq_len, q_dim}, aila::DType::bf16);
    ctx.memcpy_h2d(qkvg.data(), h_qkvg.data(), h_qkvg.size() * sizeof(bf16));

    // Process in two steps: first 15 tokens (prefill), then 5 tokens (decode/verify crossing wrap)
    auto run_step = [&](int start_pos, int len, float rope_t, int win, bool is_sliding) {
        Tensor qkvg_s = Tensor::view(ctx, qkvg.data_as<bf16>() + start_pos * qkvg_dim, {len, qkvg_dim}, aila::DType::bf16);
        Tensor q_s = Tensor::view(ctx, q_out.data_as<bf16>() + start_pos * q_dim, {len, q_dim}, aila::DType::bf16);
        Tensor g_s = Tensor::view(ctx, g_out.data_as<bf16>() + start_pos * q_dim, {len, q_dim}, aila::DType::bf16);
        Tensor o_s = Tensor::view(ctx, attn_out.data_as<bf16>() + start_pos * q_dim, {len, q_dim}, aila::DType::bf16);
        ops::muse_glimmer_qk_norm_rope_kv_write(
            ctx, qkvg_s, q_s, g_s, k_cache, v_cache,
            len, start_pos, kv_cap, num_heads, num_kv_heads, head_dim,
            eps, qk_scale, rope_t, is_sliding);
        ops::muse_glimmer_attention(
            ctx, q_s, g_s, k_cache, v_cache, o_s,
            len, start_pos, kv_cap, num_heads, num_kv_heads, head_dim, win);
    };

    // Sliding window + RoPE crossing ring wraparound
    run_step(0, 15, theta, sw, true);
    run_step(15, 5, theta, sw, true);
    ctx.synchronize();

    std::vector<bf16> h_o_gpu(seq_len * q_dim);
    ctx.memcpy_d2h(h_o_gpu.data(), attn_out.data(), h_o_gpu.size() * sizeof(bf16));

    // Reference for last position (pos=19, attends to [8..19] in ring)
    auto ref_q = [&](int pos, int h) {
        std::vector<float> q(head_dim);
        double sq = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            float v = static_cast<float>(h_qkvg[pos * qkvg_dim + h * head_dim + d]);
            q[d] = v; sq += v * v;
        }
        float s = (1.0f / std::sqrt(static_cast<float>(sq / head_dim) + eps)) * qk_scale;
        for (int d = 0; d < head_dim; ++d) q[d] *= s;
        for (int d = 0; d < head_dim / 2; ++d) {
            float freq = std::pow(theta, -2.0f * d / head_dim);
            float c = std::cos(pos * freq), sn = std::sin(pos * freq);
            float x0 = q[d], x1 = q[d + head_dim / 2];
            q[d] = x0 * c - x1 * sn;
            q[d + head_dim / 2] = x0 * sn + x1 * c;
        }
        return q;
    };
    auto ref_k = [&](int pos, int hk) {
        std::vector<float> k(head_dim);
        double sq = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            float v = static_cast<float>(h_qkvg[pos * qkvg_dim + 2 * q_dim + hk * head_dim + d]);
            k[d] = v; sq += v * v;
        }
        float s = 1.0f / std::sqrt(static_cast<float>(sq / head_dim) + eps);
        for (int d = 0; d < head_dim; ++d) k[d] *= s;
        for (int d = 0; d < head_dim / 2; ++d) {
            float freq = std::pow(theta, -2.0f * d / head_dim);
            float c = std::cos(pos * freq), sn = std::sin(pos * freq);
            float x0 = k[d], x1 = k[d + head_dim / 2];
            k[d] = x0 * c - x1 * sn;
            k[d + head_dim / 2] = x0 * sn + x1 * c;
        }
        return k;
    };
    float max_err = 0.0f;
    const int pos = 19;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int h = 0; h < num_heads; ++h) {
        const int hk = h / (num_heads / num_kv_heads);
        auto qv = ref_q(pos, h);
        std::vector<float> scores;
        float mx = -1e30f;
        for (int t = pos - sw + 1; t <= pos; ++t) {
            auto kv = ref_k(t, hk);
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += qv[d] * kv[d] * inv_sqrt_hd;
            scores.push_back(dot);
            mx = std::max(mx, dot);
        }
        float denom = 0.0f;
        for (auto& sc : scores) { sc = std::exp(sc - mx); denom += sc; }
        for (int d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            for (size_t i = 0; i < scores.size(); ++i) {
                int t = pos - sw + 1 + static_cast<int>(i);
                float vv = static_cast<float>(h_qkvg[t * qkvg_dim + 2 * q_dim + kv_dim + hk * head_dim + d]);
                acc += (scores[i] / denom) * vv;
            }
            float gv = static_cast<float>(h_qkvg[pos * qkvg_dim + q_dim + h * head_dim + d]);
            float ref = acc * (1.0f / (1.0f + std::exp(-gv)));
            float got = static_cast<float>(h_o_gpu[pos * q_dim + h * head_dim + d]);
            max_err = std::max(max_err, std::abs(got - ref));
        }
    }
    std::cout << "  SWA ring wrap (pos=19) max_abs_err=" << max_err << "\n";
    check(max_err < 0.05f, "muse_glimmer SWA RoPE ring attention matches FP32 reference");

    // Test decode path (len=1) after wrap
    run_step(19, 1, theta, sw, true);
    std::vector<bf16> h_o_dec(q_dim);
    ctx.memcpy_d2h(h_o_dec.data(), attn_out.data_as<bf16>() + 19 * q_dim, q_dim * sizeof(bf16));
    float dec_diff = 0.0f;
    for (int i = 0; i < q_dim; ++i) {
        dec_diff = std::max(dec_diff, std::abs(static_cast<float>(h_o_dec[i]) - static_cast<float>(h_o_gpu[19 * q_dim + i])));
    }
    std::cout << "  decode(len=1) vs prefill(pos=19) max_diff=" << dec_diff << "\n";
    check(dec_diff < 0.03f, "muse_glimmer split-K decode matches prefill path");

    // Test NoPE full attention (no wrap)
    Tensor k_full = Tensor::allocate(ctx, {num_kv_heads, seq_len, head_dim}, aila::DType::bf16);
    Tensor v_full = Tensor::allocate(ctx, {num_kv_heads, seq_len, head_dim}, aila::DType::bf16);
    ops::muse_glimmer_qk_norm_rope_kv_write(
        ctx, qkvg, q_out, g_out, k_full, v_full,
        seq_len, 0, seq_len, num_heads, num_kv_heads, head_dim,
        eps, qk_scale, 0.0f, false);
    ops::muse_glimmer_attention(
        ctx, q_out, g_out, k_full, v_full, attn_out,
        seq_len, 0, seq_len, num_heads, num_kv_heads, head_dim, 0);
    ctx.synchronize();
    check(true, "muse_glimmer NoPE full attention executes cleanly");
}

void test_scale_softcap(Context& ctx) {
    std::cout << "\n=== Test 3: muse_glimmer_scale_softcap_bf16 ===\n";
    const float mult = 0.19611613513818404f;
    const float cap = 20.0f;
    std::vector<bf16> vals = {bf16(-500.0f), bf16(-100.0f), bf16(0.0f), bf16(10.0f), bf16(200.0f), bf16(500.0f)};
    Tensor t = Tensor::allocate(ctx, {static_cast<int64_t>(vals.size())}, aila::DType::bf16);
    ctx.memcpy_h2d(t.data(), vals.data(), vals.size() * sizeof(bf16));
    ops::muse_glimmer_scale_softcap_bf16(ctx, t, mult, cap, static_cast<int>(vals.size()));
    std::vector<bf16> got(vals.size());
    ctx.memcpy_d2h(got.data(), t.data(), got.size() * sizeof(bf16));
    float max_err = 0.0f;
    for (size_t i = 0; i < vals.size(); ++i) {
        float ref = std::tanh(static_cast<float>(vals[i]) * mult / cap) * cap;
        max_err = std::max(max_err, std::abs(static_cast<float>(got[i]) - ref));
    }
    std::cout << "  softcap max_abs_err=" << max_err << "\n";
    check(max_err < 0.2f, "muse_glimmer_scale_softcap_bf16 matches tanh softcap reference");
}

bool test_modelspec_and_tokenizer(const std::string& cli_model_dir) {
    std::cout << "\n=== Test 4: MuseGlimmer ModelSpec & Tokenizer multi-EOS ===\n";
    const std::string model_dir =
        aila::test::resolve_fixture_path(cli_model_dir, "AILA_MUSE_GLIMMER_MODEL_DIR");
    if (model_dir.empty() || !fs::exists(model_dir) || !fs::exists(model_dir + "/config.json")) {
        std::cout << "  [SKIP] Muse-Glimmer model dir not present (set AILA_MUSE_GLIMMER_MODEL_DIR or pass --model <dir>)\n";
        return false;
    }
    ModelSpec spec;
    std::string err;
    check(aila::modelspec::load_from_dir(model_dir, spec, &err), "load_from_dir succeeds: " + err);
    check(spec.family == ModelFamily::MuseGlimmer, "family == ModelFamily::MuseGlimmer");
    check(spec.muse_glimmer.num_hidden_layers == 52, "num_hidden_layers == 52");
    check(spec.muse_glimmer.hidden_size == 6656, "hidden_size == 6656");
    check(std::abs(spec.muse_glimmer.qk_scale_factor - 3.87f) < 1e-4f, "qk_scale_factor == 3.87");
    check(!spec.muse_glimmer.is_sliding_layer(3) && spec.muse_glimmer.rope_theta_for_layer(3) == 0.0f,
          "layer 3 is full_attention NoPE");
    check(spec.muse_glimmer.is_sliding_layer(0) && spec.muse_glimmer.rope_theta_for_layer(0) == 500000.0f,
          "layer 0 is sliding_attention RoPE");
    check(spec.muse_glimmer.eos_token_ids.size() >= 2, "parsed multiple eos_token_ids");

    Tokenizer tok;
    check(tok.load(model_dir), "Tokenizer::load succeeds on Muse-Glimmer");
    for (int eos_id : spec.muse_glimmer.eos_token_ids) tok.register_eos_token(eos_id);
    check(tok.is_eos(200001), "token 200001 (<|end_of_text|>) is EOS");
    check(tok.is_eos(200008), "token 200008 (<|eot|>) is EOS");
    auto ids = tok.encode("def fibonacci(n):\n    return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)");
    std::string rt = tok.decode(ids);
    std::cout << "  encoded len=" << ids.size() << " decoded=[" << rt << "]\n";
    check(!ids.empty() && rt.find("fibonacci") != std::string::npos, "Tokenizer round-trip preserves Python code");
    return true;
}

void test_mlx4_gate_up_swiglu_rows(Context& ctx) {
    std::cout << "\n=== Test 5: MlxAffineLinear::try_forward_decode_gate_up_swiglu (rows=1,4,8,15,16) ===\n";
    constexpr int H = 512;
    constexpr int I = 256;
    constexpr int bits = 4;
    constexpr int gs = 64;
    constexpr int packed_cols = (H * bits) / 32;
    constexpr int ng = H / gs;

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    std::vector<float> hw(static_cast<size_t>(2 * I) * H);
    for (auto& v : hw) v = dist(rng);

    std::vector<uint32_t> wp;
    std::vector<float> sf, bf;
    aurex::quantize_mlx_affine_host(hw.data(), 2 * I, H, bits, gs, wp, sf, bf);
    std::vector<bf16> sb(sf.size()), bb(bf.size());
    for (size_t i = 0; i < sf.size(); ++i) {
        sb[i] = bf16(sf[i]);
        bb[i] = bf16(bf[i]);
    }

    Tensor wt = Tensor::allocate(ctx, {2 * I, packed_cols}, aila::DType::u32);
    Tensor st = Tensor::allocate(ctx, {2 * I, ng}, aila::DType::bf16);
    Tensor bt = Tensor::allocate(ctx, {2 * I, ng}, aila::DType::bf16);
    ctx.memcpy_h2d(wt.data(), wp.data(), wp.size() * sizeof(uint32_t));
    ctx.memcpy_h2d(st.data(), sb.data(), sb.size() * sizeof(bf16));
    ctx.memcpy_h2d(bt.data(), bb.data(), bb.size() * sizeof(bf16));

    MlxAffineWeightRef ref{};
    ref.name = "test_gu";
    ref.packed_weight = &wt;
    ref.scales = &st;
    ref.biases = &bt;
    ref.bits = bits;
    ref.group_size = gs;
    ref.out_features = 2 * I;
    ref.in_features = H;
    MlxAffineLinear gu;
    std::string err;
    check(gu.init(ctx, ref, &err), "MlxAffineLinear::init test_gu: " + err);

    for (int rows : {1, 4, 8, 15, 16}) {
        std::vector<bf16> hx(static_cast<size_t>(rows) * H);
        for (auto& v : hx) v = bf16(dist(rng));
        Tensor x = Tensor::allocate(ctx, {rows, H}, aila::DType::bf16);
        Tensor y_fused = Tensor::allocate(ctx, {rows, I}, aila::DType::bf16);
        Tensor y_gu = Tensor::allocate(ctx, {rows, 2 * I}, aila::DType::bf16);
        Tensor y_g = Tensor::allocate(ctx, {rows, I}, aila::DType::bf16);
        Tensor y_u = Tensor::allocate(ctx, {rows, I}, aila::DType::bf16);
        Tensor y_ref = Tensor::allocate(ctx, {rows, I}, aila::DType::bf16);
        ctx.memcpy_h2d(x.data(), hx.data(), hx.size() * sizeof(bf16));

        const bool ok = MlxAffineLinear::try_forward_decode_gate_up_swiglu(ctx, gu, x, y_fused, I, rows);
        check(ok, "try_forward_decode_gate_up_swiglu dispatched rows=" + std::to_string(rows));

        gu.forward(ctx, x, y_gu, rows);
        ops::split_gate_up(ctx, y_gu, y_g, y_u, rows, I);
        ops::swiglu(ctx, y_g, y_u, y_ref, rows * I);

        std::vector<bf16> hf(static_cast<size_t>(rows) * I), hr(static_cast<size_t>(rows) * I);
        ctx.memcpy_d2h(hf.data(), y_fused.data(), hf.size() * sizeof(bf16));
        ctx.memcpy_d2h(hr.data(), y_ref.data(), hr.size() * sizeof(bf16));

        // Compare fused kernel directly against CPU FP32 reference (no intermediate BF16 rounding of gate/up).
        auto deq = [&](int row, int k) -> float {
            const int g = k / gs;
            const uint32_t word = wp[static_cast<size_t>(row) * packed_cols + (k / 8)];
            const uint32_t q = (word >> ((k & 7) * 4)) & 0xFu;
            return static_cast<float>(q) * static_cast<float>(sb[static_cast<size_t>(row) * ng + g]) +
                   static_cast<float>(bb[static_cast<size_t>(row) * ng + g]);
        };
        float max_err = 0.0f;
        float max_rel = 0.0f;
        float max_val = 0.0f;
        float max_unfused_diff = 0.0f;
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < I; ++c) {
                float gv = 0.0f, uv = 0.0f;
                for (int k = 0; k < H; ++k) {
                    const float xv = static_cast<float>(hx[static_cast<size_t>(r) * H + k]);
                    gv += xv * deq(c, k);
                    uv += xv * deq(I + c, k);
                }
                const float ref_f = (gv / (1.0f + std::exp(-gv))) * uv;
                const float a = static_cast<float>(hf[static_cast<size_t>(r) * I + c]);
                const float b = static_cast<float>(hr[static_cast<size_t>(r) * I + c]);
                const float diff = std::abs(a - ref_f);
                max_err = std::max(max_err, diff);
                max_val = std::max(max_val, std::abs(ref_f));
                max_rel = std::max(max_rel, diff / std::max(1.0f, std::abs(ref_f)));
                max_unfused_diff = std::max(max_unfused_diff, std::abs(a - b));
                dot += static_cast<double>(a) * ref_f;
                n1 += static_cast<double>(a) * a;
                n2 += static_cast<double>(ref_f) * ref_f;
            }
        }
        const double cos_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;
        std::cout << "  rows=" << rows << " max_abs_vs_f32=" << max_err
                  << " max_val=" << max_val << " max_rel_vs_f32=" << max_rel
                  << " max_vs_unfused=" << max_unfused_diff
                  << " cos_vs_f32=" << cos_sim << "\n";
        check(max_err <= 0.25f && cos_sim > 0.9999,
              "fused gate_up_swiglu matches FP32 ref rows=" + std::to_string(rows));
    }
}

void test_mlx4_cpu_mlp_and_split(Context& ctx, bool run_bench) {
    std::cout << "\n=== Test 6: MlxAffineCpuOps (exact_f32, Q8-AVX2, GPU+CPU split) ===\n";
    constexpr int H = 6656;
    constexpr int I = 2048;
    constexpr int I_gpu = 1280;
    constexpr int I_cpu = I - I_gpu;
    constexpr int bits = 4;
    constexpr int gs = 64;
    constexpr int packed_h = (H * bits) / 32;
    constexpr int ng_h = H / gs;
    constexpr int packed_i = (I * bits) / 32;
    constexpr int ng_i = I / gs;

    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.08f);

    std::vector<float> h_gu(static_cast<size_t>(2 * I) * H);
    std::vector<float> h_dn(static_cast<size_t>(H) * I);
    for (auto& v : h_gu) v = dist(rng);
    for (auto& v : h_dn) v = dist(rng);

    std::vector<uint32_t> gu_wp, dn_wp;
    std::vector<float> gu_sf, gu_bf, dn_sf, dn_bf;
    aurex::quantize_mlx_affine_host(h_gu.data(), 2 * I, H, bits, gs, gu_wp, gu_sf, gu_bf);
    aurex::quantize_mlx_affine_host(h_dn.data(), H, I, bits, gs, dn_wp, dn_sf, dn_bf);
    std::vector<bf16> gu_sb(gu_sf.size()), gu_bb(gu_bf.size()), dn_sb(dn_sf.size()), dn_bb(dn_bf.size());
    for (size_t i = 0; i < gu_sf.size(); ++i) { gu_sb[i] = bf16(gu_sf[i]); gu_bb[i] = bf16(gu_bf[i]); }
    for (size_t i = 0; i < dn_sf.size(); ++i) { dn_sb[i] = bf16(dn_sf[i]); dn_bb[i] = bf16(dn_bf[i]); }

    // Pack two chunks for the full I=2048 CPU check: [1280, 768]
    struct OwnedChunk {
        std::vector<uint32_t> gu_w, dn_w;
        std::vector<bf16> gu_s, gu_b, dn_s, dn_b;
        int inter = 0;
        ops::cpu::Mlx4CpuChunkDesc desc() const {
            return {gu_w.data(), gu_s.data(), gu_b.data(),
                    dn_w.data(), dn_s.data(), dn_b.data(), inter, H};
        }
    };
    auto slice_chunk = [&](int i0, int ci) -> OwnedChunk {
        OwnedChunk c;
        c.inter = ci;
        const size_t p_ci = static_cast<size_t>(ci) / 8;
        const size_t g_ci = static_cast<size_t>(ci) / gs;
        c.gu_w.resize(static_cast<size_t>(2 * ci) * packed_h);
        c.gu_s.resize(static_cast<size_t>(2 * ci) * ng_h);
        c.gu_b.resize(static_cast<size_t>(2 * ci) * ng_h);
        for (int r = 0; r < ci; ++r) {
            std::memcpy(c.gu_w.data() + static_cast<size_t>(r) * packed_h,
                        gu_wp.data() + static_cast<size_t>(i0 + r) * packed_h, packed_h * sizeof(uint32_t));
            std::memcpy(c.gu_s.data() + static_cast<size_t>(r) * ng_h,
                        gu_sb.data() + static_cast<size_t>(i0 + r) * ng_h, ng_h * sizeof(bf16));
            std::memcpy(c.gu_b.data() + static_cast<size_t>(r) * ng_h,
                        gu_bb.data() + static_cast<size_t>(i0 + r) * ng_h, ng_h * sizeof(bf16));
            std::memcpy(c.gu_w.data() + static_cast<size_t>(ci + r) * packed_h,
                        gu_wp.data() + static_cast<size_t>(I + i0 + r) * packed_h, packed_h * sizeof(uint32_t));
            std::memcpy(c.gu_s.data() + static_cast<size_t>(ci + r) * ng_h,
                        gu_sb.data() + static_cast<size_t>(I + i0 + r) * ng_h, ng_h * sizeof(bf16));
            std::memcpy(c.gu_b.data() + static_cast<size_t>(ci + r) * ng_h,
                        gu_bb.data() + static_cast<size_t>(I + i0 + r) * ng_h, ng_h * sizeof(bf16));
        }
        c.dn_w.resize(static_cast<size_t>(H) * p_ci);
        c.dn_s.resize(static_cast<size_t>(H) * g_ci);
        c.dn_b.resize(static_cast<size_t>(H) * g_ci);
        for (int r = 0; r < H; ++r) {
            std::memcpy(c.dn_w.data() + static_cast<size_t>(r) * p_ci,
                        dn_wp.data() + static_cast<size_t>(r) * packed_i + (i0 / 8), p_ci * sizeof(uint32_t));
            std::memcpy(c.dn_s.data() + static_cast<size_t>(r) * g_ci,
                        dn_sb.data() + static_cast<size_t>(r) * ng_i + (i0 / gs), g_ci * sizeof(bf16));
            std::memcpy(c.dn_b.data() + static_cast<size_t>(r) * g_ci,
                        dn_bb.data() + static_cast<size_t>(r) * ng_i + (i0 / gs), g_ci * sizeof(bf16));
        }
        return c;
    };
    OwnedChunk c0 = slice_chunk(0, I_gpu);
    OwnedChunk c1 = slice_chunk(I_gpu, I_cpu);
    std::vector<ops::cpu::Mlx4CpuChunkDesc> both_descs = {c0.desc(), c1.desc()};
    ops::cpu::Mlx4CpuChunkDesc tail_desc = c1.desc();

    // GPU full & GPU partial (first I_gpu neurons)
    auto init_gpu_pair = [&](const OwnedChunk& src, Tensor& gw, Tensor& gs_t, Tensor& gb_t,
                             Tensor& dw, Tensor& ds_t, Tensor& db_t,
                             MlxAffineLinear& gu_lin, MlxAffineLinear& dn_lin) {
        const int ci = src.inter;
        gw = Tensor::allocate(ctx, {2 * ci, packed_h}, aila::DType::u32);
        gs_t = Tensor::allocate(ctx, {2 * ci, ng_h}, aila::DType::bf16);
        gb_t = Tensor::allocate(ctx, {2 * ci, ng_h}, aila::DType::bf16);
        dw = Tensor::allocate(ctx, {H, ci / 8}, aila::DType::u32);
        ds_t = Tensor::allocate(ctx, {H, ci / gs}, aila::DType::bf16);
        db_t = Tensor::allocate(ctx, {H, ci / gs}, aila::DType::bf16);
        ctx.memcpy_h2d(gw.data(), src.gu_w.data(), src.gu_w.size() * sizeof(uint32_t));
        ctx.memcpy_h2d(gs_t.data(), src.gu_s.data(), src.gu_s.size() * sizeof(bf16));
        ctx.memcpy_h2d(gb_t.data(), src.gu_b.data(), src.gu_b.size() * sizeof(bf16));
        ctx.memcpy_h2d(dw.data(), src.dn_w.data(), src.dn_w.size() * sizeof(uint32_t));
        ctx.memcpy_h2d(ds_t.data(), src.dn_s.data(), src.dn_s.size() * sizeof(bf16));
        ctx.memcpy_h2d(db_t.data(), src.dn_b.data(), src.dn_b.size() * sizeof(bf16));
        MlxAffineWeightRef gref{"gu", &gw, &gs_t, &gb_t, bits, gs, 2 * ci, H};
        MlxAffineWeightRef dref{"dn", &dw, &ds_t, &db_t, bits, gs, H, ci};
        std::string err;
        check(gu_lin.init(ctx, gref, &err), "init gu: " + err);
        check(dn_lin.init(ctx, dref, &err), "init dn: " + err);
    };
    Tensor fgw = Tensor::allocate(ctx, {2 * I, packed_h}, aila::DType::u32);
    Tensor fgs = Tensor::allocate(ctx, {2 * I, ng_h}, aila::DType::bf16);
    Tensor fgb = Tensor::allocate(ctx, {2 * I, ng_h}, aila::DType::bf16);
    Tensor fdw = Tensor::allocate(ctx, {H, packed_i}, aila::DType::u32);
    Tensor fds = Tensor::allocate(ctx, {H, ng_i}, aila::DType::bf16);
    Tensor fdb = Tensor::allocate(ctx, {H, ng_i}, aila::DType::bf16);
    ctx.memcpy_h2d(fgw.data(), gu_wp.data(), gu_wp.size() * sizeof(uint32_t));
    ctx.memcpy_h2d(fgs.data(), gu_sb.data(), gu_sb.size() * sizeof(bf16));
    ctx.memcpy_h2d(fgb.data(), gu_bb.data(), gu_bb.size() * sizeof(bf16));
    ctx.memcpy_h2d(fdw.data(), dn_wp.data(), dn_wp.size() * sizeof(uint32_t));
    ctx.memcpy_h2d(fds.data(), dn_sb.data(), dn_sb.size() * sizeof(bf16));
    ctx.memcpy_h2d(fdb.data(), dn_bb.data(), dn_bb.size() * sizeof(bf16));
    MlxAffineLinear full_gu, full_dn, part_gu, part_dn;
    {
        std::string err;
        MlxAffineWeightRef gr{"fgu", &fgw, &fgs, &fgb, bits, gs, 2 * I, H};
        MlxAffineWeightRef dr{"fdn", &fdw, &fds, &fdb, bits, gs, H, I};
        check(full_gu.init(ctx, gr, &err), "init full_gu: " + err);
        check(full_dn.init(ctx, dr, &err), "init full_dn: " + err);
    }
    Tensor pgw, pgs, pgb, pdw, pds, pdb;
    init_gpu_pair(c0, pgw, pgs, pgb, pdw, pds, pdb, part_gu, part_dn);

    ops::cpu::CpuTilePool pool(std::max(1, std::min(12, ops::cpu::PhysicalCoreCount())), 3);
    ops::cpu::Mlx4CpuMlpScratch scratch;

    auto metrics = [](const std::vector<bf16>& a, const std::vector<bf16>& b, float& max_abs, double& cos_sim) {
        max_abs = 0.0f;
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const float fa = static_cast<float>(a[i]);
            const float fb = static_cast<float>(b[i]);
            max_abs = std::max(max_abs, std::abs(fa - fb));
            dot += static_cast<double>(fa) * fb;
            n1 += static_cast<double>(fa) * fa;
            n2 += static_cast<double>(fb) * fb;
        }
        cos_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;
    };

    for (int rows : {1, 4, 6, 8, 12, 16}) {
        std::vector<bf16> hx(static_cast<size_t>(rows) * H);
        for (auto& v : hx) v = bf16(dist(rng) * 3.0f);

        std::vector<bf16> out_f32(static_cast<size_t>(rows) * H);
        std::vector<bf16> out_q8(static_cast<size_t>(rows) * H);
        std::vector<bf16> out_tail_q8(static_cast<size_t>(rows) * H);
        ops::cpu::mlx4_cpu_mlp_chunks_forward(both_descs.data(), 2, hx.data(), rows, out_f32.data(), scratch, &pool, true);
        ops::cpu::mlx4_cpu_mlp_chunks_forward(both_descs.data(), 2, hx.data(), rows, out_q8.data(), scratch, &pool, false);
        ops::cpu::mlx4_cpu_mlp_chunks_forward(&tail_desc, 1, hx.data(), rows, out_tail_q8.data(), scratch, &pool, false);

        // GPU full and GPU part
        Tensor x_dev = Tensor::allocate(ctx, {rows, H}, aila::DType::bf16);
        Tensor act_full = Tensor::allocate(ctx, {rows, I}, aila::DType::bf16);
        Tensor act_part = Tensor::allocate(ctx, {rows, I_gpu}, aila::DType::bf16);
        Tensor y_full_dev = Tensor::allocate(ctx, {rows, H}, aila::DType::bf16);
        Tensor y_part_dev = Tensor::allocate(ctx, {rows, H}, aila::DType::bf16);
        ctx.memcpy_h2d(x_dev.data(), hx.data(), hx.size() * sizeof(bf16));
        check(MlxAffineLinear::try_forward_decode_gate_up_swiglu(ctx, full_gu, x_dev, act_full, I, rows), "full_gu fused");
        full_dn.forward(ctx, act_full, y_full_dev, rows);
        check(MlxAffineLinear::try_forward_decode_gate_up_swiglu(ctx, part_gu, x_dev, act_part, I_gpu, rows), "part_gu fused");
        part_dn.forward(ctx, act_part, y_part_dev, rows);

        std::vector<bf16> y_gpu_full(static_cast<size_t>(rows) * H), y_gpu_part(static_cast<size_t>(rows) * H);
        ctx.memcpy_d2h(y_gpu_full.data(), y_full_dev.data(), y_gpu_full.size() * sizeof(bf16));
        ctx.memcpy_d2h(y_gpu_part.data(), y_part_dev.data(), y_gpu_part.size() * sizeof(bf16));

        // Combine GPU(1280) + CPU(768)
        std::vector<bf16> y_split(static_cast<size_t>(rows) * H);
        for (size_t i = 0; i < y_split.size(); ++i) {
            y_split[i] = bf16(static_cast<float>(y_gpu_part[i]) + static_cast<float>(out_tail_q8[i]));
        }

        float err_f32_gpu = 0.0f, err_q8_f32 = 0.0f, err_split = 0.0f;
        double cos_f32_gpu = 0.0, cos_q8_f32 = 0.0, cos_split = 0.0;
        metrics(out_f32, y_gpu_full, err_f32_gpu, cos_f32_gpu);
        metrics(out_q8, out_f32, err_q8_f32, cos_q8_f32);
        metrics(y_split, y_gpu_full, err_split, cos_split);

        std::cout << "  rows=" << rows
                  << " | f32_vs_gpu(max=" << err_f32_gpu << ", cos=" << cos_f32_gpu << ")"
                  << " | q8_vs_f32(max=" << err_q8_f32 << ", cos=" << cos_q8_f32 << ")"
                  << " | split_vs_gpu(max=" << err_split << ", cos=" << cos_split << ")\n";
        check(err_f32_gpu <= 0.25f && cos_f32_gpu > 0.9999,
              "CPU exact_f32 matches GPU full rows=" + std::to_string(rows));
        check(cos_q8_f32 > 0.995,
              "CPU Q8-AVX2 matches exact_f32 rows=" + std::to_string(rows));
        check(cos_split > 0.999,
              "GPU+CPU split matches GPU full rows=" + std::to_string(rows));
    }

    if (!run_bench) return;

    std::cout << "\n=== CPU MLX4 MLP Microbenchmark (H=6656, I=19968, 213.9 MB) ===\n";
    constexpr int IB = 19968;
    constexpr int kChunk = 4096;
    std::vector<OwnedChunk> chunks;
    std::vector<ops::cpu::Mlx4CpuChunkDesc> descs;
    std::mt19937 brng(99);
    std::uniform_int_distribution<int> bdist(0, 15);
    for (int i0 = 0; i0 < IB; i0 += kChunk) {
        const int ci = std::min(kChunk, IB - i0);
        OwnedChunk c;
        c.inter = ci;
        c.gu_w.resize(static_cast<size_t>(2 * ci) * (H / 8));
        for (auto& w : c.gu_w) {
            uint32_t v = 0;
            for (int n = 0; n < 8; ++n) v |= (static_cast<uint32_t>(bdist(brng)) << (n * 4));
            w = v;
        }
        c.gu_s.assign(static_cast<size_t>(2 * ci) * (H / gs), bf16(0.004f));
        c.gu_b.assign(static_cast<size_t>(2 * ci) * (H / gs), bf16(-0.030f));
        c.dn_w.assign(static_cast<size_t>(H) * (ci / 8), 0x76543210u);
        c.dn_s.assign(static_cast<size_t>(H) * (ci / gs), bf16(0.004f));
        c.dn_b.assign(static_cast<size_t>(H) * (ci / gs), bf16(-0.030f));
        chunks.push_back(std::move(c));
    }
    for (const auto& c : chunks) descs.push_back(c.desc());
    const double weight_mb = (static_cast<double>(3) * IB * H * 0.5 +
                              static_cast<double>(3) * IB * (H / gs) * 4.0) / (1024.0 * 1024.0);
    const double weight_gb = weight_mb / 1024.0;

    std::normal_distribution<float> xdist(0.0f, 0.35f);
    for (int n_threads : {16}) {
        if (n_threads > ops::cpu::PhysicalCoreCount()) continue;
        ops::cpu::CpuTilePool bp(n_threads, 3);
        ops::cpu::Mlx4CpuMlpScratch bscratch;
        for (int rows : {1, 4, 6, 8, 12, 16}) {
            std::vector<bf16> bx(static_cast<size_t>(rows) * H);
            for (auto& v : bx) v = bf16(xdist(brng));
            std::vector<bf16> by(static_cast<size_t>(rows) * H);
            ops::cpu::mlx4_cpu_mlp_chunks_forward(descs.data(), static_cast<int>(descs.size()),
                                                  bx.data(), rows, by.data(), bscratch, &bp, false);
            const int iters = (rows == 1) ? 10 : 5;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                ops::cpu::mlx4_cpu_mlp_chunks_forward(descs.data(), static_cast<int>(descs.size()),
                                                      bx.data(), rows, by.data(), bscratch, &bp, false);
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            const double gbps = weight_gb / (ms * 1e-3);
            const double gops = (2.0 * 3.0 * rows * H * IB) / (ms * 1e-3) / 1e9;
            std::cout << "  threads=" << n_threads << " rows=" << rows
                      << " time=" << ms << " ms"
                      << " eff_bw=" << gbps << " GB/s"
                      << " eff_gops=" << gops << " GOPS"
                      << " (weight=" << weight_mb << " MB)\n";
        }
    }
}

void test_prefill_attention_xmx(Context& ctx) {
    constexpr int Hq = 32, Hkv = 2, D = 128;
    struct Case { int seq_len, start_pos, kv_cap, sw; const char* name; };
    const Case cases[] = {
        {48,  64, 128,  0, "full_prefill_d128"},
        {48, 120,  96, 80, "sw_ring_prefill_d128"},
    };
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.4f);
    for (const auto& c : cases) {
        std::vector<bf16> hq(static_cast<size_t>(c.seq_len) * Hq * D);
        std::vector<bf16> hg(hq.size());
        std::vector<bf16> hk(static_cast<size_t>(Hkv) * c.kv_cap * D);
        std::vector<bf16> hv(hk.size());
        for (auto& v : hq) v = bf16(dist(rng));
        for (auto& v : hg) v = bf16(dist(rng));
        for (auto& v : hk) v = bf16(dist(rng));
        for (auto& v : hv) v = bf16(dist(rng));

        Tensor q = Tensor::allocate(ctx, {c.seq_len, Hq * D}, aila::DType::bf16);
        Tensor g = Tensor::allocate(ctx, {c.seq_len, Hq * D}, aila::DType::bf16);
        Tensor k = Tensor::allocate(ctx, {Hkv, c.kv_cap, D}, aila::DType::bf16);
        Tensor v = Tensor::allocate(ctx, {Hkv, c.kv_cap, D}, aila::DType::bf16);
        Tensor o = Tensor::allocate(ctx, {c.seq_len, Hq * D}, aila::DType::bf16);
        ctx.memcpy_h2d(q.data(), hq.data(), hq.size() * sizeof(bf16));
        ctx.memcpy_h2d(g.data(), hg.data(), hg.size() * sizeof(bf16));
        ctx.memcpy_h2d(k.data(), hk.data(), hk.size() * sizeof(bf16));
        ctx.memcpy_h2d(v.data(), hv.data(), hv.size() * sizeof(bf16));

        ops::muse_glimmer_attention(ctx, q, g, k, v, o,
                                    c.seq_len, c.start_pos, c.kv_cap,
                                    Hq, Hkv, D, c.sw);
        ctx.synchronize();
        std::vector<bf16> got(hq.size());
        ctx.memcpy_d2h(got.data(), o.data(), got.size() * sizeof(bf16));

        const double scale = 1.0 / std::sqrt(static_cast<double>(D));
        double max_abs = 0.0;
        int errs = 0;
        for (int s = 0; s < c.seq_len; ++s) {
            const int q_pos = c.start_pos + s;
            const int t_begin = (c.sw > 0) ? std::max(0, q_pos - c.sw + 1) : 0;
            const int t_end = q_pos + 1;
            const int n_tok = t_end - t_begin;
            for (int h = 0; h < Hq; ++h) {
                const int hk_idx = h / (Hq / Hkv);
                std::vector<double> sc(static_cast<size_t>(n_tok));
                double mx = -1e30;
                for (int i = 0; i < n_tok; ++i) {
                    const int slot = (c.sw > 0) ? ((t_begin + i) % c.kv_cap) : (t_begin + i);
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(static_cast<float>(hq[(s * Hq + h) * D + d])) *
                               static_cast<double>(static_cast<float>(hk[(hk_idx * c.kv_cap + slot) * D + d]));
                    }
                    sc[static_cast<size_t>(i)] = dot * scale;
                    mx = std::max(mx, sc[static_cast<size_t>(i)]);
                }
                double denom = 0.0;
                for (auto& x : sc) { x = std::exp(x - mx); denom += x; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < n_tok; ++i) {
                        const int slot = (c.sw > 0) ? ((t_begin + i) % c.kv_cap) : (t_begin + i);
                        acc += (sc[static_cast<size_t>(i)] / denom) *
                               static_cast<double>(static_cast<float>(hv[(hk_idx * c.kv_cap + slot) * D + d]));
                    }
                    const float gv = static_cast<float>(hg[(s * Hq + h) * D + d]);
                    const float sig = 1.0f / (1.0f + std::exp(-gv));
                    const float ref = static_cast<float>(acc) * sig;
                    const float val = static_cast<float>(got[(s * Hq + h) * D + d]);
                    const double err = std::abs(val - ref);
                    max_abs = std::max(max_abs, err);
                    if (!(err <= 3e-2 + 3e-2 * std::abs(ref)) || std::isnan(val)) ++errs;
                }
            }
        }
        std::cout << "  prefill " << c.name << " max_abs=" << max_abs << " errs=" << errs << "\n";
        check(errs == 0, std::string("muse_glimmer_attention XMX ") + c.name);
    }
}

void test_decode_attention_splitk_l0_and_eager(Context& ctx) {
    std::cout << "\n=== Test: Split-K GQA FlashDecoding Eager vs L0 parity ===\n";
    constexpr int Hq = 32, Hkv = 2, D = 128;
    struct Case { int seq_len, start_pos, kv_cap, sw; const char* name; };
    const Case cases[] = {
        {1,     5,  128,    0, "s1_sp5_full"},
        {1,  2048, 2064,    0, "s1_sp2048_full"},
        {4,     5,  128,    0, "s4_sp5_full"},
        {4,  2048, 2080,    0, "s4_sp2048_full"},
        {8,  2048, 2080,    0, "s8_sp2048_full"},
        {12, 2048, 2080,    0, "s12_sp2048_full"},
        {16, 2048, 2080,    0, "s16_sp2048_full"},
        {4,  2060, 2080, 2048, "s4_sp2060_sw2048"},
        {16, 2060, 2080, 2048, "s16_sp2060_sw2048"},
    };
    auto& actx = ctx.aurex();
    const size_t max_scratch = std::max({
        aurex::detail::sdpa_gqa_splitk_scratch_bytes(Hq, 1, 64),
        aurex::detail::sdpa_gqa_splitk_scratch_bytes(Hq, 4, 32),
        aurex::detail::sdpa_gqa_splitk_scratch_bytes(Hq, 16, 16)
    });
    Tensor scratch = Tensor::allocate(ctx, {static_cast<int64_t>(max_scratch)}, aila::DType::u8);
    int32_t* d_start_pos = sycl::malloc_device<int32_t>(1, ctx.queue());
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    for (const auto& c : cases) {
        std::vector<bf16> hq(static_cast<size_t>(c.seq_len) * Hq * D);
        std::vector<bf16> hg(hq.size());
        std::vector<bf16> hk(static_cast<size_t>(Hkv) * c.kv_cap * D);
        std::vector<bf16> hv(hk.size());
        for (auto& v : hq) v = bf16(dist(rng));
        for (auto& v : hg) v = bf16(dist(rng));
        for (auto& v : hk) v = bf16(dist(rng));
        for (auto& v : hv) v = bf16(dist(rng));

        Tensor q = Tensor::allocate(ctx, {c.seq_len, Hq * D}, aila::DType::bf16);
        Tensor g = Tensor::allocate(ctx, {c.seq_len, Hq * D}, aila::DType::bf16);
        Tensor k = Tensor::allocate(ctx, {Hkv, c.kv_cap, D}, aila::DType::bf16);
        Tensor v = Tensor::allocate(ctx, {Hkv, c.kv_cap, D}, aila::DType::bf16);
        Tensor oe = Tensor::allocate(ctx, {c.seq_len, Hq * D}, aila::DType::bf16);
        Tensor ol = Tensor::allocate(ctx, {c.seq_len, Hq * D}, aila::DType::bf16);
        ctx.memcpy_h2d(q.data(), hq.data(), hq.size() * sizeof(bf16));
        ctx.memcpy_h2d(g.data(), hg.data(), hg.size() * sizeof(bf16));
        ctx.memcpy_h2d(k.data(), hk.data(), hk.size() * sizeof(bf16));
        ctx.memcpy_h2d(v.data(), hv.data(), hv.size() * sizeof(bf16));
        ctx.memcpy_h2d(d_start_pos, &c.start_pos, sizeof(int32_t));

        ops::muse_glimmer_attention(ctx, q, g, k, v, oe, c.seq_len, c.start_pos, c.kv_cap, Hq, Hkv, D, c.sw);
        ctx.synchronize();

        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        ze_command_list_handle_t cl = nullptr;
        check(zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &cl) == ZE_RESULT_SUCCESS, "zeCommandListCreate");
        ops::append_muse_glimmer_attention_ctrl_l0(
            actx, cl, q.data_as<bf16>(), g.data_as<bf16>(),
            k.data_as<bf16>(), v.data_as<bf16>(), ol.data_as<bf16>(),
            d_start_pos, c.seq_len, c.kv_cap, Hq, Hkv, D, c.sw, scratch.data());
        check(zeCommandListClose(cl) == ZE_RESULT_SUCCESS, "zeCommandListClose");
        ze_command_queue_handle_t cq = actx.ze_compute_queue();
        check(zeCommandQueueExecuteCommandLists(cq, 1, &cl, nullptr) == ZE_RESULT_SUCCESS, "zeCommandQueueExecuteCommandLists");
        actx.sync_all();
        (void)zeCommandListDestroy(cl);

        std::vector<bf16> got_e(hq.size()), got_l(hq.size());
        ctx.memcpy_d2h(got_e.data(), oe.data(), got_e.size() * sizeof(bf16));
        ctx.memcpy_d2h(got_l.data(), ol.data(), got_l.size() * sizeof(bf16));

        float max_el_diff = 0.0f;
        for (size_t i = 0; i < got_e.size(); ++i) {
            uint16_t be = 0, bl = 0;
            std::memcpy(&be, &got_e[i], 2);
            std::memcpy(&bl, &got_l[i], 2);
            if (be != bl) {
                max_el_diff = std::max(max_el_diff, std::abs(static_cast<float>(got_e[i]) - static_cast<float>(got_l[i])));
            }
        }
        bool bitwise_eq = (std::memcmp(got_e.data(), got_l.data(), got_e.size() * sizeof(bf16)) == 0);

        const double scale = 1.0 / std::sqrt(static_cast<double>(D));
        int errs = 0;
        double max_abs = 0.0;
        for (int s = 0; s < c.seq_len; ++s) {
            const int q_pos = c.start_pos + s;
            const int t_begin = (c.sw > 0) ? std::max(0, q_pos - c.sw + 1) : 0;
            const int t_end = q_pos + 1;
            const int n_tok = t_end - t_begin;
            for (int h = 0; h < Hq; ++h) {
                const int hk_idx = h / (Hq / Hkv);
                std::vector<double> sc(static_cast<size_t>(n_tok));
                double mx = -1e30;
                for (int i = 0; i < n_tok; ++i) {
                    const int slot = (c.sw > 0) ? ((t_begin + i) % c.kv_cap) : (t_begin + i);
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(static_cast<float>(hq[(s * Hq + h) * D + d])) *
                               static_cast<double>(static_cast<float>(hk[(hk_idx * c.kv_cap + slot) * D + d]));
                    }
                    sc[static_cast<size_t>(i)] = dot * scale;
                    mx = std::max(mx, sc[static_cast<size_t>(i)]);
                }
                double denom = 0.0;
                for (auto& x : sc) { x = std::exp(x - mx); denom += x; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < n_tok; ++i) {
                        const int slot = (c.sw > 0) ? ((t_begin + i) % c.kv_cap) : (t_begin + i);
                        acc += (sc[static_cast<size_t>(i)] / denom) *
                               static_cast<double>(static_cast<float>(hv[(hk_idx * c.kv_cap + slot) * D + d]));
                    }
                    const float gv = static_cast<float>(hg[(s * Hq + h) * D + d]);
                    const float sig = 1.0f / (1.0f + std::exp(-gv));
                    const float ref = static_cast<float>(acc) * sig;
                    const float val = static_cast<float>(got_e[(s * Hq + h) * D + d]);
                    const double err = std::abs(val - ref);
                    max_abs = std::max(max_abs, err);
                    if (!(err <= 3e-2 + 3e-2 * std::abs(ref)) || std::isnan(val)) ++errs;
                }
            }
        }
        std::cout << "  splitk " << c.name << " errs=" << errs << " max_abs=" << max_abs
                  << " bitwise_eq=" << bitwise_eq << " max_el_diff=" << max_el_diff << "\n";
        check(errs == 0 && bitwise_eq, std::string("splitk eager==l0 ") + c.name);
    }
    sycl::free(d_start_pos, ctx.queue());
}

// ============================================================================
// Test 8: End-to-End MuseGlimmerBackend Continuous Batch Decode (B=1..4)
//   - Synthetic 4-layer 4-bit MLX model (3 Sliding W=16 kv_cap=48 + 1 Full)
//   - Full-GPU mode + Host-Split CPU+GPU MLP mode
//   - Heterogeneous lengths crossing sliding-window wrap-around boundary
//   - Rejected batches leave session lengths & device allocations untouched
//   - Session destruction (OnSessionDestroy) & ABA slot reuse
// ============================================================================
void write_synthetic_muse_glimmer_safetensors(const fs::path& file_path,
                                              const MuseGlimmerTextConfig& cfg) {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> entries;
    std::mt19937 rng(20261229);
    std::normal_distribution<float> norm_dist(0.0f, 0.05f);

    auto add_bf16 = [&](const std::string& name, const std::vector<int64_t>& shape, float base_val, float noise) {
        size_t n = 1;
        for (auto d : shape) n *= static_cast<size_t>(d);
        std::vector<bf16> vals(n);
        for (size_t i = 0; i < n; ++i) {
            vals[i] = bf16(base_val + noise * norm_dist(rng));
        }
        Entry e{name, "BF16", shape, std::vector<uint8_t>(n * sizeof(bf16))};
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
        entries.push_back(std::move(e));
    };

    auto add_mlx4 = [&](const std::string& base, int out_f, int in_f) {
        std::vector<float> w_f32(static_cast<size_t>(out_f) * static_cast<size_t>(in_f));
        for (auto& v : w_f32) v = norm_dist(rng);
        std::vector<uint32_t> wp;
        std::vector<float> sf, bf;
        aurex::quantize_mlx_affine_host(w_f32.data(), out_f, in_f, 4, 64, wp, sf, bf);
        const int64_t packed_in = in_f / 8;
        const int64_t ng = in_f / 64;
        {
            Entry ew{base + ".weight", "U32", {out_f, packed_in},
                     std::vector<uint8_t>(wp.size() * sizeof(uint32_t))};
            std::memcpy(ew.bytes.data(), wp.data(), ew.bytes.size());
            entries.push_back(std::move(ew));
        }
        std::vector<bf16> sb(sf.size()), bb(bf.size());
        for (size_t i = 0; i < sf.size(); ++i) {
            sb[i] = bf16(sf[i]);
            bb[i] = bf16(bf[i]);
        }
        {
            Entry es{base + ".scales", "BF16", {out_f, ng},
                     std::vector<uint8_t>(sb.size() * sizeof(bf16))};
            std::memcpy(es.bytes.data(), sb.data(), es.bytes.size());
            entries.push_back(std::move(es));
        }
        {
            Entry eb{base + ".biases", "BF16", {out_f, ng},
                     std::vector<uint8_t>(bb.size() * sizeof(bf16))};
            std::memcpy(eb.bytes.data(), bb.data(), eb.bytes.size());
            entries.push_back(std::move(eb));
        }
    };

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    add_mlx4("model.embed_tokens", cfg.vocab_size, H);
    add_bf16("model.norm.weight", {H}, 1.0f, 0.1f);
    add_mlx4("lm_head", cfg.vocab_size, H);

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        add_bf16(p + "input_layernorm.weight", {H}, 0.0f, 0.2f);
        add_bf16(p + "post_attention_layernorm.weight", {H}, 0.0f, 0.2f);
        add_bf16(p + "pre_feedforward_layernorm.weight", {H}, 0.0f, 0.2f);
        add_bf16(p + "post_feedforward_layernorm.weight", {H}, 0.0f, 0.2f);

        add_mlx4(p + "self_attn.q_proj", q_dim, H);
        add_mlx4(p + "self_attn.gate_proj", q_dim, H);
        add_mlx4(p + "self_attn.k_proj", kv_dim, H);
        add_mlx4(p + "self_attn.v_proj", kv_dim, H);
        add_mlx4(p + "self_attn.o_proj", H, q_dim);

        add_mlx4(p + "mlp.gate_proj", I, H);
        add_mlx4(p + "mlp.up_proj", I, H);
        add_mlx4(p + "mlp.down_proj", H, I);
    }

    size_t offset = 0;
    std::string header = "{";
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i > 0) header += ",";
        header += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0) header += ",";
            header += std::to_string(e.shape[d]);
        }
        const size_t end_off = offset + e.bytes.size();
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end_off) + "]}";
        offset = end_off;
    }
    header += "}";
    while ((header.size() % 8) != 0) header.push_back(' ');

    const uint64_t hdr_len = static_cast<uint64_t>(header.size());
    std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Failed to open synthetic safetensors file for write");
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    }
    ofs.flush();
    if (!ofs) throw std::runtime_error("Failed to write synthetic safetensors payload");
}

void run_muse_glimmer_batch_suite(Context& ctx, const fs::path& model_dir,
                                  const ModelSpec& spec, const char* mode_tag) {
    constexpr int kMaxSeqLen = 64;
    auto weights = LoadModelWeightsLazy(model_dir.string(), ctx, false);
    MuseGlimmerBackend backend;
    std::string err;
    const bool loaded = backend.load(ctx, weights, spec, kMaxSeqLen, &err);
    check(loaded, std::string(mode_tag) + ": load synthetic MuseGlimmer failed: " + err);
    if (!loaded) return;

    check(backend.AsBatchDecodeCapability() != nullptr, std::string(mode_tag) + ": AsBatchDecodeCapability non-null");
    check(backend.SupportsDecodeBatch(), std::string(mode_tag) + ": SupportsDecodeBatch must be true");
    check(!backend.NeedsDeviceTokenIdsH2D(), std::string(mode_tag) + ": NeedsDeviceTokenIdsH2D must be false");
    check(backend.MaxBatchSize() == 4, std::string(mode_tag) + ": MaxBatchSize must be 4");

    // 4 heterogeneous prompt lengths crossing W=16 and kv_cap=min(64, 16+32)=48 wrap boundary
    const std::array<int, 4> init_lens = {3, 12, 22, 49};
    std::vector<std::unique_ptr<MuseGlimmerBackend::Session>> batch_sessions(4);
    std::vector<std::unique_ptr<MuseGlimmerBackend::Session>> ref_sessions(4);
    for (int r = 0; r < 4; ++r) {
        batch_sessions[static_cast<size_t>(r)] = backend.CreateSession(ctx);
        ref_sessions[static_cast<size_t>(r)] = backend.CreateSession(ctx);
        check(batch_sessions[static_cast<size_t>(r)]->SessionInstanceId() != 0,
              std::string(mode_tag) + ": SessionInstanceId non-zero");
        check(batch_sessions[static_cast<size_t>(r)]->BatchSlotId() != aila::memory::kInvalidBatchSlot,
              std::string(mode_tag) + ": BatchSlotId valid");

        std::vector<int> prompt(static_cast<size_t>(init_lens[static_cast<size_t>(r)]));
        for (int t = 0; t < init_lens[static_cast<size_t>(r)]; ++t) {
            prompt[static_cast<size_t>(t)] = (r * 19 + t * 7 + 3) % spec.muse_glimmer.vocab_size;
        }
        ForwardOptions opts{};
        opts.need_logits = false;
        opts.host_token_ids = prompt.data();
        backend.Forward(ctx, *batch_sessions[static_cast<size_t>(r)], nullptr, static_cast<int>(prompt.size()), opts);
        backend.Forward(ctx, *ref_sessions[static_cast<size_t>(r)], nullptr, static_cast<int>(prompt.size()), opts);
    }
    ctx.synchronize();

    const int V = spec.muse_glimmer.vocab_size;
    std::vector<bf16> got_batch(static_cast<size_t>(4 * V));
    std::vector<bf16> got_ref(static_cast<size_t>(V));

    auto compare_row = [&](const bf16* b_row, const bf16* r_row, const std::string& label) {
        double dot = 0.0, n1 = 0.0, n2 = 0.0, max_abs = 0.0;
        int argmax_b = 0, argmax_r = 0;
        float best_b = -1e30f, best_r = -1e30f;
        for (int v = 0; v < V; ++v) {
            const float fb = static_cast<float>(b_row[v]);
            const float fr = static_cast<float>(r_row[v]);
            if (fb > best_b) { best_b = fb; argmax_b = v; }
            if (fr > best_r) { best_r = fr; argmax_r = v; }
            max_abs = std::max(max_abs, static_cast<double>(std::abs(fb - fr)));
            dot += static_cast<double>(fb) * fr;
            n1 += static_cast<double>(fb) * fb;
            n2 += static_cast<double>(fr) * fr;
        }
        const double cos_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;
        check(cos_sim > 0.999 && max_abs <= 0.15 && argmax_b == argmax_r,
              label + " cos=" + std::to_string(cos_sim) + " max_abs=" + std::to_string(max_abs) +
              " argmax_b=" + std::to_string(argmax_b) + " argmax_r=" + std::to_string(argmax_r));
    };

    // 4 continuous decode steps: mix B=2 then B=4 across sliding-window wrap boundary (49 -> 50 -> 51 -> 52 -> 53)
    for (int step = 0; step < 4; ++step) {
        const int B = (step == 0) ? 2 : 4;
        std::vector<MuseGlimmerBackend::Session*> b_ptrs(static_cast<size_t>(B));
        std::array<int, 4> step_toks{};
        for (int r = 0; r < B; ++r) {
            b_ptrs[static_cast<size_t>(r)] = batch_sessions[static_cast<size_t>(r)].get();
            step_toks[static_cast<size_t>(r)] = (step * 23 + r * 11 + 5) % V;
        }
        Tensor& out = backend.ForwardDecodeBatch(ctx, b_ptrs, nullptr, step_toks.data());
        ctx.memcpy_d2h(got_batch.data(), out.data(), static_cast<size_t>(B * V) * sizeof(bf16));

        for (int r = 0; r < B; ++r) {
            ForwardOptions opts{};
            opts.need_logits = true;
            opts.host_token_ids = &step_toks[static_cast<size_t>(r)];
            Tensor& ref_out = backend.Forward(ctx, *ref_sessions[static_cast<size_t>(r)], nullptr, 1, opts);
            ctx.memcpy_d2h(got_ref.data(), ref_out.data(), static_cast<size_t>(V) * sizeof(bf16));
            compare_row(got_batch.data() + static_cast<size_t>(r) * V, got_ref.data(),
                        std::string(mode_tag) + " step=" + std::to_string(step) + " B=" + std::to_string(B) + " row=" + std::to_string(r));
        }
    }

    // Rejected groups: empty, >4, null, duplicate, capacity overflow must throw invalid_argument with zero side effects
    {
        auto full_sess = backend.CreateSession(ctx);
        std::vector<int> full_prompt(kMaxSeqLen, 1);
        ForwardOptions fopts{};
        fopts.need_logits = false;
        fopts.host_token_ids = full_prompt.data();
        backend.Forward(ctx, *full_sess, nullptr, kMaxSeqLen, fopts);
        ctx.synchronize();

        const int dummy_toks[5] = {1, 2, 3, 4, 5};
        auto expect_rejected = [&](const std::vector<MuseGlimmerBackend::Session*>& grp, const char* why) {
            const int before0 = batch_sessions[0]->CurrentLength();
            const size_t bytes_before = ctx.current_allocated_bytes();
            bool caught = false;
            try {
                (void)backend.ForwardDecodeBatch(ctx, grp, nullptr, dummy_toks);
            } catch (const std::invalid_argument&) {
                caught = true;
            }
            check(caught, std::string(mode_tag) + ": expected invalid_argument for " + why);
            check(batch_sessions[0]->CurrentLength() == before0,
                  std::string(mode_tag) + ": rejected batch mutated length (" + why + ")");
            check(ctx.current_allocated_bytes() == bytes_before,
                  std::string(mode_tag) + ": rejected batch allocated device memory (" + why + ")");
        };
        expect_rejected({}, "empty");
        expect_rejected({batch_sessions[0].get(), batch_sessions[1].get(), batch_sessions[2].get(),
                         batch_sessions[3].get(), full_sess.get()}, "B=5");
        expect_rejected({batch_sessions[0].get(), nullptr}, "null session");
        expect_rejected({batch_sessions[0].get(), batch_sessions[0].get()}, "duplicate session");
        expect_rejected({batch_sessions[0].get(), full_sess.get()}, "capacity exceeded");
    }

    // Destroy session 1, invoke OnSessionDestroy (L0 plan cleanup), recreate and verify slot ABA reuse
    {
        const uint64_t old_sid = batch_sessions[1]->SessionInstanceId();
        const uint32_t old_slot = batch_sessions[1]->BatchSlotId();
        batch_sessions[1].reset();
        backend.OnSessionDestroy(old_sid);
        auto fresh = backend.CreateSession(ctx);
        check(fresh->SessionInstanceId() > old_sid,
              std::string(mode_tag) + ": recreated session must have strictly larger SessionInstanceId");
        check(fresh->BatchSlotId() == old_slot,
              std::string(mode_tag) + ": freed slot must be reused (ABA-safe)");
        std::vector<MuseGlimmerBackend::Session*> pair = {batch_sessions[0].get(), fresh.get()};
        const int pair_toks[2] = {7, 9};
        Tensor& out2 = backend.ForwardDecodeBatch(ctx, pair, nullptr, pair_toks);
        ctx.synchronize();
        check(out2.shape(0) == 2 && out2.shape(1) == V,
              std::string(mode_tag) + ": post-recreate B=2 logits shape mismatch");
    }
    std::cout << "  [PASS] MuseGlimmer continuous batch decode (" << mode_tag
              << "): gpu_layers=" << backend.NumGpuLayers()
              << " split_layers=" << backend.NumSplitLayers() << "\n";
}

void test_muse_glimmer_batch_decode(Context& ctx) {
    std::cout << "\n=== Test 8: MuseGlimmerBackend Continuous Batch Decode (Full-GPU + Host-Split) ===\n";
    ModelSpec spec{};
    spec.family = ModelFamily::MuseGlimmer;
    spec.quantization.quant_method = "mlx_affine";
    spec.quantization.mode = "affine";
    spec.quantization.bits = 4;
    spec.quantization.group_size = 64;
    auto& cfg = spec.muse_glimmer;
    cfg.hidden_size = 256;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 4;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.vocab_size = 128;
    cfg.max_position_embeddings = 1024;
    cfg.sliding_window = 16;
    cfg.rms_norm_eps = 1e-5f;
    cfg.post_norm_eps = 1e-8f;
    cfg.qk_scale_factor = 1.0f;
    cfg.rope_theta = 500000.0f;
    cfg.output_multiplier = 1.0f;
    cfg.final_logit_softcapping = 20.0f;
    cfg.layer_types = {"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"};
    cfg.layer_rope_theta = {500000.0f, 500000.0f, 500000.0f, 0.0f};

    const fs::path tmp_dir = fs::temp_directory_path() / "aila_mg_synth_batch_test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    const fs::path st_path = tmp_dir / "model.safetensors";
    write_synthetic_muse_glimmer_safetensors(st_path, cfg);

    auto set_env = [](const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v && v[0] != '\0') setenv(k, v, 1);
        else unsetenv(k);
#endif
    };

    try {
        set_env("AILA_GPU_LAYERS", "4");
        run_muse_glimmer_batch_suite(ctx, tmp_dir, spec, "full_gpu");

        set_env("AILA_GPU_LAYERS", "2");
        run_muse_glimmer_batch_suite(ctx, tmp_dir, spec, "host_split");
    } catch (...) {
        set_env("AILA_GPU_LAYERS", "");
        fs::remove_all(tmp_dir, ec);
        throw;
    }
    set_env("AILA_GPU_LAYERS", "");
    fs::remove_all(tmp_dir, ec);
}
} // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    bool real_only = false;
    std::string cli_model_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--bench-cpu") run_bench = true;
        else if (arg == "--real-only") real_only = true;
        else if (arg == "--model" && i + 1 < argc) cli_model_dir = argv[++i];
    }
    if (real_only) {
        const bool ran = test_modelspec_and_tokenizer(cli_model_dir);
        if (g_failures > 0) {
            std::cerr << "\nMuseGlimmerTests (--real-only) FAILED (" << g_failures << ")\n";
            return 1;
        }
        if (!ran) {
            return aila::test::kSkipReturnCode;
        }
        std::cout << "\nALL MuseGlimmerTests (--real-only) PASSED!\n";
        return 0;
    }
    Context ctx;
    test_rms_norm_unit_offset(ctx);
    test_qk_norm_rope_and_swa_attention(ctx);
    test_prefill_attention_xmx(ctx);
    test_decode_attention_splitk_l0_and_eager(ctx);
    test_scale_softcap(ctx);
    (void)test_modelspec_and_tokenizer(cli_model_dir);
    test_mlx4_gate_up_swiglu_rows(ctx);
    test_mlx4_cpu_mlp_and_split(ctx, run_bench);
    test_muse_glimmer_batch_decode(ctx);
    if (g_failures > 0) {
        std::cerr << "\nMuseGlimmerTests FAILED (" << g_failures << ")\n";
        return 1;
    }
    std::cout << "\nALL MuseGlimmerTests PASSED!\n";
    return 0;
}
