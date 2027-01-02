#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "models/muse_glimmer/MuseGlimmerW4A8Prefill.hpp"
#include "types/Types.hpp"

#include <aurex/ops.hpp>
#include <aurex/ops_hc_moe.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using aurex::bf16;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("MuseGlimmerW4A8PrefillTests FAILED: " + msg);
    }
}

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    float max_abs = 0.0f;
    int non_finite = 0;
};

Metrics compare_bf16(const std::vector<bf16>& a, const std::vector<bf16>& b) {
    require(a.size() == b.size(), "size mismatch in compare_bf16");
    double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0;
    Metrics m{};
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = static_cast<float>(a[i]);
        const float fb = static_cast<float>(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            ++m.non_finite;
            continue;
        }
        dot += static_cast<double>(fa) * static_cast<double>(fb);
        na += static_cast<double>(fa) * static_cast<double>(fa);
        nb += static_cast<double>(fb) * static_cast<double>(fb);
        const double d = static_cast<double>(fa) - static_cast<double>(fb);
        diff_sq += d * d;
        const float ad = std::fabs(fa - fb);
        if (ad > m.max_abs) m.max_abs = ad;
    }
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.rel_l2 = (nb > 0.0) ? std::sqrt(diff_sq / nb) : 0.0;
    return m;
}

void fill_random_bf16(std::vector<bf16>& v, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) {
        x = bf16(dist(rng));
    }
}

void make_int4sym_weights(Context& ctx, int N, int K, bool bf16_scales, uint32_t seed,
                          Tensor& w_packed, Tensor& w_scales) {
    std::vector<bf16> w_host(static_cast<size_t>(N) * static_cast<size_t>(K));
    fill_random_bf16(w_host, seed, 0.25f);
    Tensor w_bf16 = Tensor::allocate(ctx, {N, K}, aila::DType::bf16);
    ctx.memcpy_h2d(w_bf16.data(), w_host.data(), w_host.size() * sizeof(bf16));

    w_packed = Tensor::allocate(ctx, {N, K / 2}, aila::DType::u8);
    w_scales = Tensor::allocate(ctx, {N, K / 64},
                                bf16_scales ? aila::DType::bf16 : aila::DType::f32);
    aurex::quantize_bf16_to_int4_sym_64(
        ctx.aurex(), w_bf16.data_as<bf16>(),
        w_packed.data_as<uint8_t>(), w_scales.data(),
        bf16_scales ? aurex::DType::BF16 : aurex::DType::F32,
        N, K);
    ctx.synchronize();
}

void test_gemm_case(Context& ctx, aila::muse::W4A8Scratch& scratch,
                    int M, int N, int K, bool bf16_scales, uint32_t seed) {
    std::vector<bf16> x_host(static_cast<size_t>(M) * static_cast<size_t>(K));
    fill_random_bf16(x_host, seed, 0.6f);
    Tensor x = Tensor::allocate(ctx, {M, K}, aila::DType::bf16);
    ctx.memcpy_h2d(x.data(), x_host.data(), x_host.size() * sizeof(bf16));

    Tensor w_packed, w_scales;
    make_int4sym_weights(ctx, N, K, bf16_scales, seed + 17, w_packed, w_scales);

    Tensor y_ref = Tensor::allocate(ctx, {M, N}, aila::DType::bf16);
    Tensor y_w4a8 = Tensor::allocate(ctx, {M, N}, aila::DType::bf16);

    const auto x_v = aurex::TensorView::make_2d(x.data(), M, K, aurex::DType::BF16);
    const auto w_v = aurex::TensorView::make_2d(w_packed.data(), N, K / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        w_scales.data(), N, K / 64, bf16_scales ? aurex::DType::BF16 : aurex::DType::F32);
    const auto yr_v = aurex::TensorView::make_2d(y_ref.data(), M, N, aurex::DType::BF16);

    aurex::gemm_int4_bf16(ctx.aurex(), x_v, w_v, s_v, yr_v, 64, false);
    const bool used = aila::muse::try_w4a8_int4sym_gemm(
        ctx, scratch, x, w_packed, w_scales, y_w4a8, M, N, K, 64,
        /*reuse_quantized_src=*/false, /*min_rows=*/16);
    require(used, "try_w4a8_int4sym_gemm returned false on eligible shape");
    ctx.synchronize();

    std::vector<bf16> h_ref(static_cast<size_t>(M) * static_cast<size_t>(N));
    std::vector<bf16> h_got(static_cast<size_t>(M) * static_cast<size_t>(N));
    ctx.memcpy_d2h(h_ref.data(), y_ref.data(), h_ref.size() * sizeof(bf16));
    ctx.memcpy_d2h(h_got.data(), y_w4a8.data(), h_got.size() * sizeof(bf16));

    const Metrics m = compare_bf16(h_got, h_ref);
    std::cout << "[PASS] GEMM M=" << M << " N=" << N << " K=" << K
              << " sc=" << (bf16_scales ? "bf16" : "f32")
              << " cos=" << m.cos_sim << " rel_l2=" << m.rel_l2
              << " max_abs=" << m.max_abs << "\n";
    require(m.non_finite == 0, "non-finite output in GEMM");
    require(m.cos_sim > 0.999, "cosine similarity below 0.999 in GEMM");
    require(m.rel_l2 < 0.03, "rel_l2 above 0.03 in GEMM");
}

void test_reuse_quantized_src(Context& ctx, aila::muse::W4A8Scratch& scratch) {
    const int M = 48, N1 = 512, N2 = 384, K = 512;
    std::vector<bf16> x_host(static_cast<size_t>(M) * static_cast<size_t>(K));
    fill_random_bf16(x_host, 404, 0.7f);
    Tensor x = Tensor::allocate(ctx, {M, K}, aila::DType::bf16);
    ctx.memcpy_h2d(x.data(), x_host.data(), x_host.size() * sizeof(bf16));

    Tensor w1, s1, w2, s2;
    make_int4sym_weights(ctx, N1, K, true, 501, w1, s1);
    make_int4sym_weights(ctx, N2, K, true, 502, w2, s2);

    Tensor y1 = Tensor::allocate(ctx, {M, N1}, aila::DType::bf16);
    Tensor y2_fresh = Tensor::allocate(ctx, {M, N2}, aila::DType::bf16);
    Tensor y2_reused = Tensor::allocate(ctx, {M, N2}, aila::DType::bf16);

    require(aila::muse::try_w4a8_int4sym_gemm(ctx, scratch, x, w1, s1, y1, M, N1, K, 64, false, 16),
            "first GEMM failed");
    require(aila::muse::try_w4a8_int4sym_gemm(ctx, scratch, x, w2, s2, y2_reused, M, N2, K, 64, true, 16),
            "reused GEMM failed");
    require(aila::muse::try_w4a8_int4sym_gemm(ctx, scratch, x, w2, s2, y2_fresh, M, N2, K, 64, false, 16),
            "fresh GEMM failed");
    ctx.synchronize();

    std::vector<bf16> h_reused(static_cast<size_t>(M) * static_cast<size_t>(N2));
    std::vector<bf16> h_fresh(static_cast<size_t>(M) * static_cast<size_t>(N2));
    ctx.memcpy_d2h(h_reused.data(), y2_reused.data(), h_reused.size() * sizeof(bf16));
    ctx.memcpy_d2h(h_fresh.data(), y2_fresh.data(), h_fresh.size() * sizeof(bf16));

    for (size_t i = 0; i < h_fresh.size(); ++i) {
        require(h_reused[i] == h_fresh[i], "reuse_quantized_src output must be bit-exact with fresh quant");
    }
    std::cout << "[PASS] reuse_quantized_src bit-exact across M=" << M << " N2=" << N2 << " K=" << K << "\n";
}

void test_fused_swiglu(Context& ctx, aila::muse::W4A8Scratch& scratch,
                       int M, int FF, int K, bool bf16_scales, uint32_t seed) {
    std::vector<bf16> x_host(static_cast<size_t>(M) * static_cast<size_t>(K));
    fill_random_bf16(x_host, seed, 0.5f);
    Tensor x = Tensor::allocate(ctx, {M, K}, aila::DType::bf16);
    ctx.memcpy_h2d(x.data(), x_host.data(), x_host.size() * sizeof(bf16));

    Tensor w_gu, s_gu;
    make_int4sym_weights(ctx, 2 * FF, K, bf16_scales, seed + 31, w_gu, s_gu);

    Tensor y_ref = Tensor::allocate(ctx, {M, FF}, aila::DType::bf16);
    Tensor y_w4a8 = Tensor::allocate(ctx, {M, FF}, aila::DType::bf16);

    const auto x_v = aurex::TensorView::make_2d(x.data(), M, K, aurex::DType::BF16);
    const auto w_v = aurex::TensorView::make_2d(w_gu.data(), 2 * FF, K / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        s_gu.data(), 2 * FF, K / 64, bf16_scales ? aurex::DType::BF16 : aurex::DType::F32);
    const auto yr_v = aurex::TensorView::make_2d(y_ref.data(), M, FF, aurex::DType::BF16);

    aurex::gemm_int4_gate_up_swiglu_bf16(ctx.aurex(), x_v, w_v, s_v, yr_v, 64, false);
    const bool used = aila::muse::try_w4a8_int4sym_gate_up_swiglu(
        ctx, scratch, x, w_gu, s_gu, y_w4a8, M, FF, K, 64, false, 16);
    require(used, "try_w4a8_int4sym_gate_up_swiglu returned false");
    ctx.synchronize();

    std::vector<bf16> h_ref(static_cast<size_t>(M) * static_cast<size_t>(FF));
    std::vector<bf16> h_got(static_cast<size_t>(M) * static_cast<size_t>(FF));
    ctx.memcpy_d2h(h_ref.data(), y_ref.data(), h_ref.size() * sizeof(bf16));
    ctx.memcpy_d2h(h_got.data(), y_w4a8.data(), h_got.size() * sizeof(bf16));

    const Metrics m = compare_bf16(h_got, h_ref);
    std::cout << "[PASS] FusedSwiGLU M=" << M << " FF=" << FF << " K=" << K
              << " sc=" << (bf16_scales ? "bf16" : "f32")
              << " cos=" << m.cos_sim << " rel_l2=" << m.rel_l2
              << " max_abs=" << m.max_abs << "\n";
    require(m.non_finite == 0, "non-finite output in FusedSwiGLU");
    require(m.cos_sim > 0.998, "cosine similarity below 0.998 in FusedSwiGLU");
    require(m.rel_l2 < 0.05, "rel_l2 above 0.05 in FusedSwiGLU");
}

void bench_muse_shapes(Context& ctx, aila::muse::W4A8Scratch& scratch) {
    std::cout << "\n=== Muse-Glimmer 30B Real-Shape Microbench (Aurex W4A8 vs W4A16) ===\n";
    auto run_gemm_bench = [&](const char* label, int M, int N, int K, bool swiglu) {
        Tensor x = Tensor::allocate(ctx, {M, K}, aila::DType::bf16);
        Tensor w_p, w_s;
        make_int4sym_weights(ctx, swiglu ? 2 * N : N, K, true, 900, w_p, w_s);
        Tensor y = Tensor::allocate(ctx, {M, N}, aila::DType::bf16);

        const auto x_v = aurex::TensorView::make_2d(x.data(), M, K, aurex::DType::BF16);
        const auto w_v = aurex::TensorView::make_2d(w_p.data(), swiglu ? 2 * N : N, K / 2, aurex::DType::U8);
        const auto s_v = aurex::TensorView::make_2d(w_s.data(), swiglu ? 2 * N : N, K / 64, aurex::DType::BF16);
        const auto y_v = aurex::TensorView::make_2d(y.data(), M, N, aurex::DType::BF16);

        // Warmup
        for (int i = 0; i < 2; ++i) {
            if (swiglu) {
                aurex::gemm_int4_gate_up_swiglu_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, false);
                aila::muse::try_w4a8_int4sym_gate_up_swiglu(ctx, scratch, x, w_p, w_s, y, M, N, K, 64, false, 16);
            } else {
                aurex::gemm_int4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, false);
                aila::muse::try_w4a8_int4sym_gemm(ctx, scratch, x, w_p, w_s, y, M, N, K, 64, false, 16);
            }
        }
        ctx.synchronize();

        constexpr int iters = 8;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            if (swiglu) aurex::gemm_int4_gate_up_swiglu_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, false);
            else aurex::gemm_int4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, false);
        }
        ctx.synchronize();
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            if (swiglu) aila::muse::try_w4a8_int4sym_gate_up_swiglu(ctx, scratch, x, w_p, w_s, y, M, N, K, 64, false, 16);
            else aila::muse::try_w4a8_int4sym_gemm(ctx, scratch, x, w_p, w_s, y, M, N, K, 64, false, 16);
        }
        ctx.synchronize();
        auto t2 = std::chrono::steady_clock::now();

        const double w4a16_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        const double w4a8_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / iters;
        std::cout << "  " << label << " (M=" << M << ", K=" << K << ", N=" << N << "): "
                  << "W4A16=" << w4a16_ms << " ms | W4A8=" << w4a8_ms
                  << " ms | speedup=" << (w4a16_ms / w4a8_ms) << "x\n";
    };

    run_gemm_bench("qkv_proj  ", 1024, 6144,  6656, false);
    run_gemm_bench("gate_up_sw", 1024, 19968, 6656, true);
    run_gemm_bench("down_proj ", 1024, 6656, 19968, false);
    run_gemm_bench("vb_qkv    ",   48, 6144,  6656, false);
    run_gemm_bench("vb_gu_sw48",   48, 19968, 6656, true);
    run_gemm_bench("vb_gu_sw64",   64, 19968, 6656, true);
    run_gemm_bench("vb_gu_sw96",   96, 19968, 6656, true);
    run_gemm_bench("vb_down48 ",   48, 6656, 19968, false);
    run_gemm_bench("df_conv48 ",   48, 1664,  6656, false);
}

} // namespace

int main() {
    try {
        Context ctx;
        aila::muse::W4A8Scratch scratch;

        // 1. Guard checks
        Tensor dummy_x = Tensor::allocate(ctx, {8, 64}, aila::DType::bf16);
        Tensor dummy_w = Tensor::allocate(ctx, {64, 32}, aila::DType::u8);
        Tensor dummy_s = Tensor::allocate(ctx, {64, 1}, aila::DType::bf16);
        Tensor dummy_y = Tensor::allocate(ctx, {8, 64}, aila::DType::bf16);
        require(!aila::muse::try_w4a8_int4sym_gemm(ctx, scratch, dummy_x, dummy_w, dummy_s, dummy_y,
                                                   8, 64, 64, 64, false, 16),
                "rows < min_rows must return false");
        require(!aila::muse::try_w4a8_int4sym_gemm(ctx, scratch, dummy_x, dummy_w, dummy_s, dummy_y,
                                                   16, 64, 64, 32, false, 16),
                "group_size != 64 must return false");
        std::cout << "[PASS] Eligibility guards OK\n";

        // 2. Accuracy across VerifyBatch, tail, and Prefill shapes + BF16/F32 scales
        test_gemm_case(ctx, scratch, 16, 512, 512, true, 101);
        test_gemm_case(ctx, scratch, 37, 640, 512, true, 102);
        test_gemm_case(ctx, scratch, 48, 1024, 1024, false, 103);
        test_gemm_case(ctx, scratch, 259, 1024, 1024, true, 104);
        test_gemm_case(ctx, scratch, 512, 1024, 2048, true, 105);
        // Narrow-N large-K Split-K=2 and Split-K=4 parity (s4_ba=false, bf16 & f32 scales)
        test_gemm_case(ctx, scratch, 24, 2048, 6144, true, 106);
        test_gemm_case(ctx, scratch, 48, 2048, 6144, false, 107);
        test_gemm_case(ctx, scratch, 48, 2048, 12288, true, 108);
        test_gemm_case(ctx, scratch, 24, 2048, 12288, false, 109);

        // 3. Quantized activation reuse (bit-exact)
        test_reuse_quantized_src(ctx, scratch);

        // 4. Fused Gate+Up+SwiGLU accuracy
        test_fused_swiglu(ctx, scratch, 48, 512, 512, true, 201);
        test_fused_swiglu(ctx, scratch, 256, 1024, 1024, true, 202);
        test_fused_swiglu(ctx, scratch, 128, 512, 1024, false, 203);

        // 5. Real Muse-Glimmer 30B shape microbench
        bench_muse_shapes(ctx, scratch);

        // 6. Clean reset & re-use after reset
        scratch.reset();
        test_gemm_case(ctx, scratch, 32, 256, 256, true, 301);
        scratch.reset();

        std::cout << "\nALL MuseGlimmerW4A8PrefillTests PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
