#include "ops/Projection.hpp"
#include "core/Context.hpp"
#include "core/Tensor.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("ProjectionTests FAILED: " + msg);
    }
}

float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

void test_bf16_projection(Context& ctx) {
    constexpr int K = 128;
    constexpr int N = 64;
    constexpr int FF = 64;

    // 1. Test preprocessed=true ([K, N]) and preprocessed=false ([N, K])
    std::vector<bf16> h_w_nk(static_cast<size_t>(N) * K);
    std::vector<bf16> h_w_kn(static_cast<size_t>(K) * N);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const float v = 0.03f * static_cast<float>(((n * 7 + k * 5) % 23) - 11);
            h_w_nk[static_cast<size_t>(n) * K + k] = bf16(v);
            h_w_kn[static_cast<size_t>(k) * N + n] = bf16(v);
        }
    }

    Tensor w_nk = Tensor::allocate(ctx, {N, K}, aila::DType::bf16);
    Tensor w_kn = Tensor::allocate(ctx, {K, N}, aila::DType::bf16);
    ctx.memcpy_h2d(w_nk.data(), h_w_nk.data(), h_w_nk.size() * sizeof(bf16));
    ctx.memcpy_h2d(w_kn.data(), h_w_kn.data(), h_w_kn.size() * sizeof(bf16));

    Projection proj_kn;
    expect(proj_kn.InitBf16(ctx, w_kn, K, N, /*preprocessed=*/true, /*prepare_gemv=*/true),
           "InitBf16 preprocessed=true failed");
    expect(proj_kn.Valid() && proj_kn.IsBf16() && !proj_kn.IsNf4(), "InitBf16 state mismatch");
    expect(proj_kn.InFeatures() == K && proj_kn.OutFeatures() == N, "InitBf16 dims mismatch");

    Projection proj_nk;
    expect(proj_nk.InitBf16(ctx, w_nk, K, N, /*preprocessed=*/false, /*prepare_gemv=*/false),
           "InitBf16 preprocessed=false failed");

    ProjectionScratch scratch;
    constexpr int kMaxRows = 16;
    std::vector<bf16> h_x(static_cast<size_t>(kMaxRows) * K);
    for (int r = 0; r < kMaxRows; ++r) {
        for (int k = 0; k < K; ++k) {
            h_x[static_cast<size_t>(r) * K + k] =
                bf16(0.05f * static_cast<float>(((r * 13 + k * 3) % 19) - 9));
        }
    }
    Tensor x_dev = Tensor::allocate(ctx, {kMaxRows, K}, aila::DType::bf16);
    Tensor y_kn = Tensor::allocate(ctx, {kMaxRows, N}, aila::DType::bf16);
    Tensor y_nk = Tensor::allocate(ctx, {kMaxRows, N}, aila::DType::bf16);
    ctx.memcpy_h2d(x_dev.data(), h_x.data(), h_x.size() * sizeof(bf16));

    auto check_mat = [&](const std::vector<bf16>& got, int rows, const char* tag) {
        double max_diff = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<double>(static_cast<float>(h_x[static_cast<size_t>(r) * K + k])) *
                           static_cast<double>(static_cast<float>(h_w_nk[static_cast<size_t>(n) * K + k]));
                }
                const double g = static_cast<float>(got[static_cast<size_t>(r) * N + n]);
                const double diff = std::abs(g - ref);
                max_diff = std::max(max_diff, diff);
                expect(diff <= 0.05 + 0.02 * std::abs(ref),
                       std::string(tag) + " mismatch at (" + std::to_string(r) + "," +
                           std::to_string(n) + "): got=" + std::to_string(g) +
                           " ref=" + std::to_string(ref));
            }
        }
        std::cout << "[PASS] " << tag << " rows=" << rows << " max_diff=" << max_diff << "\n";
    };

    for (int seq : {1, 16}) {
        proj_kn.Forward(ctx, scratch, x_dev, y_kn, seq);
        proj_nk.Forward(ctx, scratch, x_dev, y_nk, seq);
        ctx.synchronize();
        std::vector<bf16> h_ykn(static_cast<size_t>(seq) * N);
        std::vector<bf16> h_ynk(static_cast<size_t>(seq) * N);
        ctx.memcpy_d2h(h_ykn.data(), y_kn.data(), h_ykn.size() * sizeof(bf16));
        ctx.memcpy_d2h(h_ynk.data(), y_nk.data(), h_ynk.size() * sizeof(bf16));
        check_mat(h_ykn, seq, "BF16 Forward(preprocessed=true)");
        check_mat(h_ynk, seq, "BF16 Forward(preprocessed=false)");
    }

    for (int rows : {1, 2, 3, 4}) {
        proj_kn.ForwardDecodeRows(ctx, scratch, x_dev, y_kn, rows);
        ctx.synchronize();
        std::vector<bf16> h_y(static_cast<size_t>(rows) * N);
        ctx.memcpy_d2h(h_y.data(), y_kn.data(), h_y.size() * sizeof(bf16));
        check_mat(h_y, rows, "BF16 ForwardDecodeRows");
    }

    // 2. Test BF16 TryForwardSwiGLU threshold (< 128 returns false; >= 128 fused matches ref)
    std::vector<bf16> h_gu_kn(static_cast<size_t>(K) * (2 * FF));
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < 2 * FF; ++n) {
            h_gu_kn[static_cast<size_t>(k) * (2 * FF) + n] =
                bf16(0.025f * static_cast<float>(((k * 11 + n * 7) % 21) - 10));
        }
    }
    Tensor w_gu = Tensor::allocate(ctx, {K, 2 * FF}, aila::DType::bf16);
    ctx.memcpy_h2d(w_gu.data(), h_gu_kn.data(), h_gu_kn.size() * sizeof(bf16));
    Projection gu_proj;
    expect(gu_proj.InitBf16(ctx, w_gu, K, 2 * FF, /*preprocessed=*/true, /*prepare_gemv=*/false),
           "InitBf16 gate_up failed");

    constexpr int kSwigluRows = 128;
    std::vector<bf16> h_xs(static_cast<size_t>(kSwigluRows) * K);
    for (size_t i = 0; i < h_xs.size(); ++i) {
        h_xs[i] = bf16(0.04f * static_cast<float>(static_cast<int>(i % 25) - 12));
    }
    Tensor xs_dev = Tensor::allocate(ctx, {kSwigluRows, K}, aila::DType::bf16);
    Tensor out_sw = Tensor::allocate(ctx, {kSwigluRows, FF}, aila::DType::bf16);
    ctx.memcpy_h2d(xs_dev.data(), h_xs.data(), h_xs.size() * sizeof(bf16));

    expect(!gu_proj.TryForwardSwiGLU(ctx, xs_dev, out_sw, FF, 16),
           "BF16 TryForwardSwiGLU must return false below seq_len=128");
    expect(gu_proj.TryForwardSwiGLU(ctx, xs_dev, out_sw, FF, kSwigluRows),
           "BF16 TryForwardSwiGLU must succeed at seq_len=128");
    ctx.synchronize();

    std::vector<bf16> h_sw(static_cast<size_t>(kSwigluRows) * FF);
    ctx.memcpy_d2h(h_sw.data(), out_sw.data(), h_sw.size() * sizeof(bf16));
    double max_sw_diff = 0.0;
    for (int r = 0; r < kSwigluRows; ++r) {
        for (int n = 0; n < FF; ++n) {
            double g_acc = 0.0, u_acc = 0.0;
            for (int k = 0; k < K; ++k) {
                const double xv = static_cast<float>(h_xs[static_cast<size_t>(r) * K + k]);
                g_acc += xv * static_cast<float>(h_gu_kn[static_cast<size_t>(k) * (2 * FF) + n]);
                u_acc += xv * static_cast<float>(h_gu_kn[static_cast<size_t>(k) * (2 * FF) + FF + n]);
            }
            const double ref = static_cast<double>(silu_f32(static_cast<float>(g_acc))) * u_acc;
            const double got = static_cast<float>(h_sw[static_cast<size_t>(r) * FF + n]);
            const double diff = std::abs(got - ref);
            max_sw_diff = std::max(max_sw_diff, diff);
            expect(diff <= 0.08 + 0.03 * std::abs(ref), "BF16 TryForwardSwiGLU numeric mismatch");
        }
    }
    std::cout << "[PASS] BF16 TryForwardSwiGLU seq=128 max_diff=" << max_sw_diff << "\n";
}

void test_nf4_projection(Context& ctx) {
    constexpr int K = 512;
    constexpr int N = 64;
    constexpr int Block = 64;
    constexpr int blocks_per_row = K / Block;

    std::vector<float> qmap(16);
    for (int i = 0; i < 16; ++i) {
        qmap[static_cast<size_t>(i)] = (static_cast<float>(i) - 7.5f) * 0.125f;
    }

    auto make_nf4_tensor = [&](int seed,
                               std::vector<uint8_t>& packed_out,
                               std::vector<float>& absmax_out,
                               Tensor& packed_dev,
                               Tensor& absmax_dev,
                               Tensor& qmap_dev,
                               Bnb4BitWeightRef& ref) {
        packed_out.resize(static_cast<size_t>(N) * (K / 2));
        absmax_out.resize(static_cast<size_t>(N) * blocks_per_row);
        for (int n = 0; n < N; ++n) {
            for (int kh = 0; kh < K / 2; ++kh) {
                const uint8_t hi = static_cast<uint8_t>((n * 3 + kh * 5 + seed) & 0x0F);
                const uint8_t lo = static_cast<uint8_t>((n * 7 + kh * 2 + seed + 1) & 0x0F);
                packed_out[static_cast<size_t>(n) * (K / 2) + kh] = static_cast<uint8_t>((hi << 4) | lo);
            }
            for (int b = 0; b < blocks_per_row; ++b) {
                absmax_out[static_cast<size_t>(n) * blocks_per_row + b] =
                    0.5f + 0.04f * static_cast<float>((n + b + seed) % 9);
            }
        }
        packed_dev = Tensor::allocate(ctx, {static_cast<int64_t>(packed_out.size())}, aila::DType::u8);
        absmax_dev = Tensor::allocate(ctx, {static_cast<int64_t>(absmax_out.size())}, aila::DType::f32);
        qmap_dev = Tensor::allocate(ctx, {16}, aila::DType::f32);
        ctx.memcpy_h2d(packed_dev.data(), packed_out.data(), packed_out.size());
        ctx.memcpy_h2d(absmax_dev.data(), absmax_out.data(), absmax_out.size() * sizeof(float));
        ctx.memcpy_h2d(qmap_dev.data(), qmap.data(), qmap.size() * sizeof(float));

        ref = Bnb4BitWeightRef{};
        ref.packed_weight = &packed_dev;
        ref.absmax = &absmax_dev;
        ref.quant_map = &qmap_dev;
        ref.quant_state.quant_type = "nf4";
        ref.quant_state.dtype = "bfloat16";
        ref.quant_state.shape = {N, K};
        ref.quant_state.blocksize = Block;
        ref.quant_state.nested = false;
    };

    auto dequant_nf4 = [&](const std::vector<uint8_t>& packed,
                           const std::vector<float>& absmax,
                           int n, int k) -> double {
        const uint8_t byte = packed[static_cast<size_t>(n) * (K / 2) + (k / 2)];
        const uint8_t code = (k % 2 == 0) ? static_cast<uint8_t>(byte >> 4)
                                          : static_cast<uint8_t>(byte & 0x0F);
        return static_cast<float>(bf16(qmap[code] * absmax[static_cast<size_t>(n) * blocks_per_row + k / Block]));
    };

    std::vector<uint8_t> h_p1, h_p2;
    std::vector<float> h_a1, h_a2;
    Tensor p1_dev, a1_dev, q1_dev, p2_dev, a2_dev, q2_dev;
    Bnb4BitWeightRef ref1, ref2;
    make_nf4_tensor(1, h_p1, h_a1, p1_dev, a1_dev, q1_dev, ref1);
    make_nf4_tensor(5, h_p2, h_a2, p2_dev, a2_dev, q2_dev, ref2);

    Projection proj1, proj2, fused_gu;
    std::string err;
    expect(proj1.InitNf4(ctx, ref1, &err), "InitNf4 proj1 failed: " + err);
    expect(proj2.InitNf4(ctx, ref2, &err), "InitNf4 proj2 failed: " + err);
    expect(proj1.Valid() && proj1.IsNf4() && !proj1.IsBf16(), "InitNf4 state mismatch");
    expect(proj1.InFeatures() == K && proj1.OutFeatures() == N, "InitNf4 dims mismatch");
    expect(fused_gu.InitNf4FusedRows(ctx, proj1, proj2, &err),
           "InitNf4FusedRows failed: " + err);
    expect(fused_gu.InFeatures() == K && fused_gu.OutFeatures() == 2 * N,
           "InitNf4FusedRows dims mismatch");

    constexpr int kRows = 16;
    std::vector<bf16> h_x(static_cast<size_t>(kRows) * K);
    for (int r = 0; r < kRows; ++r) {
        for (int k = 0; k < K; ++k) {
            h_x[static_cast<size_t>(r) * K + k] =
                bf16(0.03f * static_cast<float>(((r * 9 + k * 7) % 17) - 8));
        }
    }
    Tensor x_dev = Tensor::allocate(ctx, {kRows, K}, aila::DType::bf16);
    Tensor y_dev = Tensor::allocate(ctx, {kRows, N}, aila::DType::bf16);
    ctx.memcpy_h2d(x_dev.data(), h_x.data(), h_x.size() * sizeof(bf16));

    ProjectionScratch scratch;
    // Test Forward (seq=1 and seq=16) and ForwardDecodeRows (rows=1..4)
    for (int seq : {1, 16}) {
        proj1.Forward(ctx, scratch, x_dev, y_dev, seq);
        ctx.synchronize();
        std::vector<bf16> h_y(static_cast<size_t>(seq) * N);
        ctx.memcpy_d2h(h_y.data(), y_dev.data(), h_y.size() * sizeof(bf16));
        double max_diff = 0.0;
        for (int r = 0; r < seq; ++r) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<float>(h_x[static_cast<size_t>(r) * K + k]) *
                           dequant_nf4(h_p1, h_a1, n, k);
                }
                const double diff = std::abs(static_cast<float>(h_y[static_cast<size_t>(r) * N + n]) - ref);
                max_diff = std::max(max_diff, diff);
                expect(diff <= 0.1 + 0.03 * std::abs(ref), "NF4 Forward mismatch");
            }
        }
        std::cout << "[PASS] NF4 Forward seq=" << seq << " max_diff=" << max_diff << "\n";
    }

    for (int rows : {1, 2, 3, 4}) {
        proj1.ForwardDecodeRows(ctx, scratch, x_dev, y_dev, rows);
        ctx.synchronize();
        std::vector<bf16> h_y(static_cast<size_t>(rows) * N);
        ctx.memcpy_d2h(h_y.data(), y_dev.data(), h_y.size() * sizeof(bf16));
        double max_diff = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<float>(h_x[static_cast<size_t>(r) * K + k]) *
                           dequant_nf4(h_p1, h_a1, n, k);
                }
                const double diff = std::abs(static_cast<float>(h_y[static_cast<size_t>(r) * N + n]) - ref);
                max_diff = std::max(max_diff, diff);
                expect(diff <= 0.1 + 0.03 * std::abs(ref), "NF4 ForwardDecodeRows mismatch");
            }
        }
        std::cout << "[PASS] NF4 ForwardDecodeRows rows=" << rows << " max_diff=" << max_diff << "\n";
    }

    // Also verify move-semantics preserve fused NF4 internal packed_weight pointer!
    Projection moved_gu = std::move(fused_gu);
    expect(moved_gu.Valid() && moved_gu.IsNf4() && moved_gu.OutFeatures() == 2 * N,
           "Moved fused NF4 Projection state mismatch");

    // Test NF4 TryForwardSwiGLU (rows=1..4 true, rows=8 false)
    expect(!moved_gu.TryForwardSwiGLU(ctx, x_dev, y_dev, N, 8),
           "NF4 TryForwardSwiGLU must return false for rows > 4");
    for (int rows : {1, 2, 3, 4}) {
        expect(moved_gu.TryForwardSwiGLU(ctx, x_dev, y_dev, N, rows),
               "NF4 TryForwardSwiGLU failed for rows=" + std::to_string(rows));
        ctx.synchronize();
        std::vector<bf16> h_y(static_cast<size_t>(rows) * N);
        ctx.memcpy_d2h(h_y.data(), y_dev.data(), h_y.size() * sizeof(bf16));
        double max_diff = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < N; ++n) {
                double g_acc = 0.0, u_acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double xv = static_cast<float>(h_x[static_cast<size_t>(r) * K + k]);
                    g_acc += xv * dequant_nf4(h_p1, h_a1, n, k);
                    u_acc += xv * dequant_nf4(h_p2, h_a2, n, k);
                }
                const double ref = static_cast<double>(silu_f32(static_cast<float>(g_acc))) * u_acc;
                const double diff = std::abs(static_cast<float>(h_y[static_cast<size_t>(r) * N + n]) - ref);
                max_diff = std::max(max_diff, diff);
                expect(diff <= 0.15 + 0.03 * std::abs(ref), "NF4 TryForwardSwiGLU mismatch");
            }
        }
        std::cout << "[PASS] NF4 TryForwardSwiGLU rows=" << rows << " max_diff=" << max_diff << "\n";
    }
}

void test_mlx_affine_projection(Context& ctx) {
    constexpr int K = 512;
    constexpr int N = 64;
    constexpr int GroupSize = 64;
    constexpr int GroupsPerRow = K / GroupSize;

    for (int bits : {4, 8}) {
        const int vals_per_u32 = 32 / bits;
        const int packed_cols = K / vals_per_u32;
        const uint32_t mask = (bits == 4) ? 0xFu : 0xFFu;

        auto make_mlx_tensor = [&](int seed,
                                   std::vector<uint32_t>& packed_out,
                                   std::vector<bf16>& scales_out,
                                   std::vector<bf16>& biases_out,
                                   Tensor& packed_dev,
                                   Tensor& scales_dev,
                                   Tensor& biases_dev,
                                   MlxAffineWeightRef& ref) {
            packed_out.assign(static_cast<size_t>(N) * packed_cols, 0u);
            scales_out.resize(static_cast<size_t>(N) * GroupsPerRow);
            biases_out.resize(static_cast<size_t>(N) * GroupsPerRow);
            for (int n = 0; n < N; ++n) {
                for (int g = 0; g < GroupsPerRow; ++g) {
                    const float sc = (bits == 4 ? 0.04f : 0.004f) *
                                     (1.0f + 0.1f * static_cast<float>((n + g + seed) % 7));
                    const float bi = -0.3f + 0.05f * static_cast<float>((n * 3 + g + seed) % 11);
                    scales_out[static_cast<size_t>(n) * GroupsPerRow + g] = bf16(sc);
                    biases_out[static_cast<size_t>(n) * GroupsPerRow + g] = bf16(bi);
                }
                for (int k = 0; k < K; ++k) {
                    const uint32_t q = static_cast<uint32_t>((n * 7 + k * 5 + seed * 3) & mask);
                    const int word = k / vals_per_u32;
                    const int shift = (k % vals_per_u32) * bits;
                    packed_out[static_cast<size_t>(n) * packed_cols + word] |= (q << shift);
                }
            }
            packed_dev = Tensor::allocate(ctx, {N, packed_cols}, aila::DType::u32);
            scales_dev = Tensor::allocate(ctx, {N, GroupsPerRow}, aila::DType::bf16);
            biases_dev = Tensor::allocate(ctx, {N, GroupsPerRow}, aila::DType::bf16);
            ctx.memcpy_h2d(packed_dev.data(), packed_out.data(), packed_out.size() * sizeof(uint32_t));
            ctx.memcpy_h2d(scales_dev.data(), scales_out.data(), scales_out.size() * sizeof(bf16));
            ctx.memcpy_h2d(biases_dev.data(), biases_out.data(), biases_out.size() * sizeof(bf16));

            ref = MlxAffineWeightRef{};
            ref.name = "test_mlx_" + std::to_string(bits) + "b_" + std::to_string(seed);
            ref.packed_weight = &packed_dev;
            ref.scales = &scales_dev;
            ref.biases = &biases_dev;
            ref.bits = bits;
            ref.group_size = GroupSize;
            ref.out_features = N;
            ref.in_features = K;
        };

        auto dequant_mlx = [&](const std::vector<uint32_t>& packed,
                               const std::vector<bf16>& scales,
                               const std::vector<bf16>& biases,
                               int n, int k) -> double {
            const uint32_t w = packed[static_cast<size_t>(n) * packed_cols + (k / vals_per_u32)];
            const uint32_t q = (w >> ((k % vals_per_u32) * bits)) & mask;
            const int g = k / GroupSize;
            const float sc = static_cast<float>(scales[static_cast<size_t>(n) * GroupsPerRow + g]);
            const float bi = static_cast<float>(biases[static_cast<size_t>(n) * GroupsPerRow + g]);
            return static_cast<double>(q) * static_cast<double>(sc) + static_cast<double>(bi);
        };

        std::vector<uint32_t> hp1, hp2, hp3;
        std::vector<bf16> hs1, hb1, hs2, hb2, hs3, hb3;
        Tensor p1, s1, b1, p2, s2, b2, p3, s3, b3;
        MlxAffineWeightRef ref1, ref2, ref3;
        make_mlx_tensor(1, hp1, hs1, hb1, p1, s1, b1, ref1);
        make_mlx_tensor(4, hp2, hs2, hb2, p2, s2, b2, ref2);
        make_mlx_tensor(9, hp3, hs3, hb3, p3, s3, b3, ref3);

        Projection proj1, proj2, proj3, fused2, fused3;
        std::string err;
        expect(proj1.InitMlxAffine(ctx, ref1, &err), "InitMlxAffine proj1 failed: " + err);
        expect(proj2.InitMlxAffine(ctx, ref2, &err), "InitMlxAffine proj2 failed: " + err);
        expect(proj3.InitMlxAffine(ctx, ref3, &err), "InitMlxAffine proj3 failed: " + err);
        expect(proj1.Valid() && proj1.IsMlxAffine() && !proj1.IsNf4() && !proj1.IsBf16(),
               "InitMlxAffine state mismatch");
        expect(proj1.InFeatures() == K && proj1.OutFeatures() == N, "InitMlxAffine dims mismatch");
        expect(fused2.InitMlxAffineFusedRows(ctx, proj1, proj2, &err),
               "InitMlxAffineFusedRows(2) failed: " + err);
        expect(fused3.InitMlxAffineFusedRows(ctx, proj1, proj2, proj3, &err),
               "InitMlxAffineFusedRows(3) failed: " + err);
        expect(fused3.OutFeatures() == 3 * N, "InitMlxAffineFusedRows(3) out_features mismatch");

        constexpr int kRows = 16;
        std::vector<bf16> h_x(static_cast<size_t>(kRows) * K);
        for (int r = 0; r < kRows; ++r) {
            for (int k = 0; k < K; ++k) {
                h_x[static_cast<size_t>(r) * K + k] =
                    bf16(0.03f * static_cast<float>(((r * 11 + k * 7) % 19) - 9));
            }
        }
        Tensor x_dev = Tensor::allocate(ctx, {kRows, K}, aila::DType::bf16);
        Tensor y_dev = Tensor::allocate(ctx, {kRows, N}, aila::DType::bf16);
        Tensor y3_dev = Tensor::allocate(ctx, {kRows, 3 * N}, aila::DType::bf16);
        ctx.memcpy_h2d(x_dev.data(), h_x.data(), h_x.size() * sizeof(bf16));

        ProjectionScratch scratch;
        for (int seq : {1, 16}) {
            proj1.Forward(ctx, scratch, x_dev, y_dev, seq);
            ctx.synchronize();
            std::vector<bf16> h_y(static_cast<size_t>(seq) * N);
            ctx.memcpy_d2h(h_y.data(), y_dev.data(), h_y.size() * sizeof(bf16));
            double max_diff = 0.0;
            for (int r = 0; r < seq; ++r) {
                for (int n = 0; n < N; ++n) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += static_cast<float>(h_x[static_cast<size_t>(r) * K + k]) *
                               dequant_mlx(hp1, hs1, hb1, n, k);
                    }
                    const double diff = std::abs(static_cast<float>(h_y[static_cast<size_t>(r) * N + n]) - ref);
                    max_diff = std::max(max_diff, diff);
                    expect(diff <= 0.1 + 0.03 * std::abs(ref),
                           "MLX-" + std::to_string(bits) + "b Forward mismatch");
                }
            }
            std::cout << "[PASS] MLX-" << bits << "b Forward seq=" << seq << " max_diff=" << max_diff << "\n";
        }

        for (int rows : {1, 2, 3, 4}) {
            fused3.ForwardDecodeRows(ctx, scratch, x_dev, y3_dev, rows);
            ctx.synchronize();
            std::vector<bf16> h_y(static_cast<size_t>(rows) * 3 * N);
            ctx.memcpy_d2h(h_y.data(), y3_dev.data(), h_y.size() * sizeof(bf16));
            double max_diff = 0.0;
            for (int r = 0; r < rows; ++r) {
                for (int seg = 0; seg < 3; ++seg) {
                    const auto& hp = (seg == 0) ? hp1 : (seg == 1 ? hp2 : hp3);
                    const auto& hs = (seg == 0) ? hs1 : (seg == 1 ? hs2 : hs3);
                    const auto& hb = (seg == 0) ? hb1 : (seg == 1 ? hb2 : hb3);
                    for (int n = 0; n < N; ++n) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) {
                            ref += static_cast<float>(h_x[static_cast<size_t>(r) * K + k]) *
                                   dequant_mlx(hp, hs, hb, n, k);
                        }
                        const double got = static_cast<float>(h_y[static_cast<size_t>(r) * (3 * N) + seg * N + n]);
                        const double diff = std::abs(got - ref);
                        max_diff = std::max(max_diff, diff);
                        expect(diff <= 0.1 + 0.03 * std::abs(ref),
                               "MLX-" + std::to_string(bits) + "b Fused3 ForwardDecodeRows mismatch");
                    }
                }
            }
            std::cout << "[PASS] MLX-" << bits << "b Fused3 ForwardDecodeRows rows=" << rows
                      << " max_diff=" << max_diff << "\n";
        }

        // Verify move semantics preserve owned fused tensor pointers.
        Projection moved_gu = std::move(fused2);
        expect(moved_gu.Valid() && moved_gu.IsMlxAffine() && moved_gu.OutFeatures() == 2 * N,
               "Moved fused MLX Projection state mismatch");
        expect(!moved_gu.TryForwardSwiGLU(ctx, x_dev, y_dev, N, 8),
               "MLX TryForwardSwiGLU must return false for rows > 4");
        for (int rows : {1, 2, 3, 4}) {
            expect(moved_gu.TryForwardSwiGLU(ctx, x_dev, y_dev, N, rows),
                   "MLX TryForwardSwiGLU failed for rows=" + std::to_string(rows));
            ctx.synchronize();
            std::vector<bf16> h_y(static_cast<size_t>(rows) * N);
            ctx.memcpy_d2h(h_y.data(), y_dev.data(), h_y.size() * sizeof(bf16));
            double max_diff = 0.0;
            for (int r = 0; r < rows; ++r) {
                for (int n = 0; n < N; ++n) {
                    double g_acc = 0.0, u_acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double xv = static_cast<float>(h_x[static_cast<size_t>(r) * K + k]);
                        g_acc += xv * dequant_mlx(hp1, hs1, hb1, n, k);
                        u_acc += xv * dequant_mlx(hp2, hs2, hb2, n, k);
                    }
                    const double ref = static_cast<double>(silu_f32(static_cast<float>(g_acc))) * u_acc;
                    const double diff = std::abs(static_cast<float>(h_y[static_cast<size_t>(r) * N + n]) - ref);
                    max_diff = std::max(max_diff, diff);
                    expect(diff <= 0.15 + 0.03 * std::abs(ref),
                           "MLX-" + std::to_string(bits) + "b TryForwardSwiGLU mismatch");
                }
            }
            std::cout << "[PASS] MLX-" << bits << "b TryForwardSwiGLU rows=" << rows
                      << " max_diff=" << max_diff << "\n";
        }
    }
}

} // namespace

int main() {
    try {
        Context ctx;
        const size_t before_bytes = ctx.current_allocated_bytes();
        {
            test_bf16_projection(ctx);
            test_nf4_projection(ctx);
            test_mlx_affine_projection(ctx);
            ctx.synchronize();
        }
        const size_t after_bytes = ctx.current_allocated_bytes();
        expect(after_bytes == before_bytes,
               "USM leak detected: before=" + std::to_string(before_bytes) +
                   " after=" + std::to_string(after_bytes));
        std::cout << "AilaProjectionTests: passed (teardown USM zero)\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
