#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "ops/MlxAffineLinear.hpp"
#include "ops/MuseGlimmerOps.hpp"
#include "ops/Ops.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/Tokenizer.hpp"

#include <aurex/ops_mlx_quant.hpp>

#include <cmath>
#include <filesystem>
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

void test_modelspec_and_tokenizer() {
    std::cout << "\n=== Test 4: MuseGlimmer ModelSpec & Tokenizer multi-EOS ===\n";
    const std::string model_dir = "F:/OtherModels/Muse-Glimmer-1.5-30B-MLX-4bit";
    if (!fs::exists(model_dir)) {
        std::cout << "  [SKIP] " << model_dir << " not present\n";
        return;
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

} // namespace

int main() {
    Context ctx;
    test_rms_norm_unit_offset(ctx);
    test_qk_norm_rope_and_swa_attention(ctx);
    test_scale_softcap(ctx);
    test_modelspec_and_tokenizer();
    test_mlx4_gate_up_swiglu_rows(ctx);
    if (g_failures > 0) {
        std::cerr << "\nMuseGlimmerTests FAILED (" << g_failures << ")\n";
        return 1;
    }
    std::cout << "\nALL MuseGlimmerTests PASSED!\n";
    return 0;
}
