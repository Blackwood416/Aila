#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "ops/Ops.hpp"
#include "ops/Bnb4BitLinear.hpp"
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <random>

using bf16 = sycl::ext::oneapi::bfloat16;

static bool approx_equal(float a, float b, float tol = 0.05f) {
    return std::abs(a - b) <= tol * (std::abs(a) + std::abs(b) + 1.0e-3f);
}

void test_prefetch_compilation(Context& ctx) {
    Tensor t = Tensor::allocate(ctx, {1024}, aila::DType::f32);
    ctx.queue().submit([&](sycl::handler& cgh) {
        float* ptr = static_cast<float*>(t.data());
        cgh.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> item) {
            const int lid = static_cast<int>(item.get_local_id(0));
            // 1D raw prefetch
            sycl::ext::oneapi::experimental::prefetch(ptr + lid);
            // Simulated 2D Block Prefetch: [16, 64] float tile with pitch 64
            ops::Prefetch2D<float, 16, 64>::prefetch(ptr, 64, lid, 256);
            ptr[lid] = 1.0f;
        });
    });
    ctx.synchronize();
    std::cout << "[Test] 1D & Simulated 2D Block Prefetch verified!" << std::endl;
}

void test_fused_qkv_norm_rope(Context& ctx) {
    std::cout << "[Test] Fused Head RMSNorm + RoPE QKV..." << std::endl;
    const int seq_len = 256;
    const int start_pos = 0;
    const int num_heads = 16;
    const int num_kv_heads = 8;
    const int head_dim = 176;
    const int rotary_dim = 176;
    const float theta = 10000.0f;
    const float eps = 1e-6f;

    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<bf16> q_host(seq_len * q_dim);
    std::vector<bf16> k_host(seq_len * kv_dim);
    std::vector<bf16> v_host(seq_len * kv_dim);
    std::vector<bf16> q_norm_w(head_dim, bf16(1.0f));
    std::vector<bf16> k_norm_w(head_dim, bf16(1.0f));
    std::vector<bf16> ones_w(head_dim, bf16(1.0f));

    for (auto& x : q_host) x = bf16(dist(rng));
    for (auto& x : k_host) x = bf16(dist(rng));
    for (auto& x : v_host) x = bf16(dist(rng));

    Tensor q_dev = Tensor::allocate(ctx, {seq_len, q_dim}, aila::DType::bf16);
    Tensor k_dev = Tensor::allocate(ctx, {seq_len, kv_dim}, aila::DType::bf16);
    Tensor v_dev = Tensor::allocate(ctx, {seq_len, kv_dim}, aila::DType::bf16);
    Tensor q_ref = Tensor::allocate(ctx, {seq_len, q_dim}, aila::DType::bf16);
    Tensor k_ref = Tensor::allocate(ctx, {seq_len, kv_dim}, aila::DType::bf16);
    Tensor v_ref = Tensor::allocate(ctx, {seq_len, kv_dim}, aila::DType::bf16);

    Tensor q_norm_t = Tensor::allocate(ctx, {head_dim}, aila::DType::bf16);
    Tensor k_norm_t = Tensor::allocate(ctx, {head_dim}, aila::DType::bf16);
    Tensor ones_t = Tensor::allocate(ctx, {head_dim}, aila::DType::bf16);

    ctx.memcpy_h2d(q_dev.data(), q_host.data(), q_host.size() * sizeof(bf16));
    ctx.memcpy_h2d(k_dev.data(), k_host.data(), k_host.size() * sizeof(bf16));
    ctx.memcpy_h2d(v_dev.data(), v_host.data(), v_host.size() * sizeof(bf16));
    ctx.memcpy_h2d(q_ref.data(), q_host.data(), q_host.size() * sizeof(bf16));
    ctx.memcpy_h2d(k_ref.data(), k_host.data(), k_host.size() * sizeof(bf16));
    ctx.memcpy_h2d(v_ref.data(), v_host.data(), v_host.size() * sizeof(bf16));

    ctx.memcpy_h2d(q_norm_t.data(), q_norm_w.data(), q_norm_w.size() * sizeof(bf16));
    ctx.memcpy_h2d(k_norm_t.data(), k_norm_w.data(), k_norm_w.size() * sizeof(bf16));
    ctx.memcpy_h2d(ones_t.data(), ones_w.data(), ones_w.size() * sizeof(bf16));

    // Baseline:
    ops::head_rms_norm(ctx, q_ref, q_norm_t, eps, seq_len, num_heads, head_dim);
    ops::head_rms_norm(ctx, k_ref, k_norm_t, eps, seq_len, num_kv_heads, head_dim);
    ops::head_rms_norm(ctx, v_ref, ones_t, eps, seq_len, num_kv_heads, head_dim);
    ops::apply_rope_partial(ctx, q_ref, k_ref, seq_len, start_pos, num_heads,
                            num_kv_heads, head_dim, rotary_dim, theta,
                            false, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, true);

    // Fused:
    ops::fused_head_rms_norm_rope_qkv(ctx, q_dev, k_dev, v_dev, q_norm_t, k_norm_t,
                                     ones_t, seq_len, start_pos, num_heads,
                                     num_kv_heads, head_dim, rotary_dim, theta,
                                     eps, true);

    ctx.synchronize();

    std::vector<bf16> q_res(q_host.size()), q_ref_h(q_host.size());
    std::vector<bf16> k_res(k_host.size()), k_ref_h(k_host.size());
    std::vector<bf16> v_res(v_host.size()), v_ref_h(v_host.size());

    ctx.memcpy_d2h(q_res.data(), q_dev.data(), q_res.size() * sizeof(bf16));
    ctx.memcpy_d2h(q_ref_h.data(), q_ref.data(), q_ref_h.size() * sizeof(bf16));
    ctx.memcpy_d2h(k_res.data(), k_dev.data(), k_res.size() * sizeof(bf16));
    ctx.memcpy_d2h(k_ref_h.data(), k_ref.data(), k_ref_h.size() * sizeof(bf16));
    ctx.memcpy_d2h(v_res.data(), v_dev.data(), v_res.size() * sizeof(bf16));
    ctx.memcpy_d2h(v_ref_h.data(), v_ref.data(), v_ref_h.size() * sizeof(bf16));

    for (size_t i = 0; i < q_res.size(); ++i) {
        if (!approx_equal(static_cast<float>(q_res[i]), static_cast<float>(q_ref_h[i]))) {
            std::cerr << "Mismatch in Q at index " << i << ": fused="
                      << static_cast<float>(q_res[i]) << " ref="
                      << static_cast<float>(q_ref_h[i]) << std::endl;
            exit(1);
        }
    }
    for (size_t i = 0; i < k_res.size(); ++i) {
        if (!approx_equal(static_cast<float>(k_res[i]), static_cast<float>(k_ref_h[i]))) {
            std::cerr << "Mismatch in K at index " << i << ": fused="
                      << static_cast<float>(k_res[i]) << " ref="
                      << static_cast<float>(k_ref_h[i]) << std::endl;
            exit(1);
        }
    }
    for (size_t i = 0; i < v_res.size(); ++i) {
        if (!approx_equal(static_cast<float>(v_res[i]), static_cast<float>(v_ref_h[i]))) {
            std::cerr << "Mismatch in V at index " << i << ": fused="
                      << static_cast<float>(v_res[i]) << " ref="
                      << static_cast<float>(v_ref_h[i]) << std::endl;
            exit(1);
        }
    }
    std::cout << "[Test] Fused Head RMSNorm + RoPE QKV PASSED!" << std::endl;
}

static void test_fused_post_logits(Context& ctx) {
    constexpr int rows = 8;
    constexpr int vocab = 2048;
    constexpr float cap = 30.0f;
    constexpr float temperature = 0.8f;

    std::vector<bf16> logits_bf16(rows * vocab);
    std::vector<float> ref_logits_f32(rows * vocab);
    std::vector<int> ref_argmax(rows);
    std::vector<float> ref_entropy(rows);
    std::vector<float> ref_row_max(rows);
    std::vector<float> ref_row_inv_sum(rows);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < vocab; ++c) {
            float val = std::sin(static_cast<float>(r * vocab + c) * 0.05f) * 15.0f;
            logits_bf16[r * vocab + c] = bf16(val);
        }
        float max_v = -1e30f;
        int argm = 0;
        for (int c = 0; c < vocab; ++c) {
            float raw = static_cast<float>(logits_bf16[r * vocab + c]);
            float capped = std::tanh(raw / cap) * cap / temperature;
            ref_logits_f32[r * vocab + c] = capped;
            if (capped > max_v) {
                max_v = capped;
                argm = c;
            }
        }
        ref_row_max[r] = max_v;
        ref_argmax[r] = argm;

        float sum_e = 0.0f;
        float sum_le = 0.0f;
        for (int c = 0; c < vocab; ++c) {
            float e = std::exp(ref_logits_f32[r * vocab + c] - max_v);
            sum_e += e;
            sum_le += ref_logits_f32[r * vocab + c] * e;
        }
        ref_row_inv_sum[r] = 1.0f / sum_e;
        ref_entropy[r] = max_v + std::log(sum_e) - sum_le * ref_row_inv_sum[r];
    }

    Tensor d_bf16 = Tensor::allocate(ctx, {rows, vocab}, aila::DType::bf16);
    Tensor d_f32 = Tensor::allocate(ctx, {rows, vocab}, aila::DType::f32);
    Tensor d_argmax = Tensor::allocate(ctx, {rows}, aila::DType::s32);
    Tensor d_entropy = Tensor::allocate(ctx, {rows}, aila::DType::f32);
    Tensor d_row_max = Tensor::allocate(ctx, {rows}, aila::DType::f32);
    Tensor d_row_inv_sum = Tensor::allocate(ctx, {rows}, aila::DType::f32);

    ctx.memcpy_h2d(d_bf16.data(), logits_bf16.data(), logits_bf16.size() * sizeof(bf16));

    ops::fused_post_logits_transform_stats_argmax(
        ctx, static_cast<const bf16*>(d_bf16.data()),
        static_cast<float*>(d_f32.data()),
        static_cast<int*>(d_argmax.data()),
        static_cast<float*>(d_entropy.data()),
        static_cast<float*>(d_row_max.data()),
        static_cast<float*>(d_row_inv_sum.data()),
        cap, temperature, rows, vocab);
    ctx.synchronize();

    std::vector<float> dev_f32(rows * vocab);
    std::vector<int> dev_argmax(rows);
    std::vector<float> dev_entropy(rows);
    std::vector<float> dev_row_max(rows);
    std::vector<float> dev_row_inv_sum(rows);

    ctx.memcpy_d2h(dev_f32.data(), d_f32.data(), dev_f32.size() * sizeof(float));
    ctx.memcpy_d2h(dev_argmax.data(), d_argmax.data(), dev_argmax.size() * sizeof(int));
    ctx.memcpy_d2h(dev_entropy.data(), d_entropy.data(), dev_entropy.size() * sizeof(float));
    ctx.memcpy_d2h(dev_row_max.data(), d_row_max.data(), dev_row_max.size() * sizeof(float));
    ctx.memcpy_d2h(dev_row_inv_sum.data(), d_row_inv_sum.data(), dev_row_inv_sum.size() * sizeof(float));

    for (int r = 0; r < rows; ++r) {
        if (dev_argmax[r] != ref_argmax[r]) {
            std::cerr << "Argmax mismatch at row " << r << ": dev=" << dev_argmax[r] << " ref=" << ref_argmax[r] << std::endl;
            exit(1);
        }
        if (!approx_equal(dev_row_max[r], ref_row_max[r], 1e-2f)) {
            std::cerr << "Row max mismatch at row " << r << ": dev=" << dev_row_max[r] << " ref=" << ref_row_max[r] << std::endl;
            exit(1);
        }
        if (!approx_equal(dev_entropy[r], ref_entropy[r], 2e-2f)) {
            std::cerr << "Entropy mismatch at row " << r << ": dev=" << dev_entropy[r] << " ref=" << ref_entropy[r] << std::endl;
            exit(1);
        }
    }
    std::cout << "[Test] Fused Post-Logits Transform Stats Argmax PASSED!" << std::endl;
}

void test_diffusion_accept_renoise(Context& ctx) {
    constexpr int canvas_len = 256;
    constexpr int vocab = 262144;
    const float entropy_bound = 0.1f;

    std::vector<float> entropy(canvas_len);
    std::vector<int> denoiser(canvas_len);
    std::vector<int> prev_canvas(canvas_len);
    std::vector<uint8_t> ref_accept(canvas_len);

    for (int i = 0; i < canvas_len; ++i) {
        entropy[i] = (i < 10) ? 0.001f * static_cast<float>(i + 1) : 0.5f + 0.01f * static_cast<float>(i);
        denoiser[i] = 1000 + i;
        prev_canvas[i] = 2000 + i;
    }

    ops::diffusion_accept_mask(entropy.data(), 1, canvas_len, entropy_bound, ref_accept.data());

    Tensor d_ent = Tensor::allocate(ctx, {canvas_len}, aila::DType::f32);
    Tensor d_den = Tensor::allocate(ctx, {canvas_len}, aila::DType::s32);
    Tensor d_can = Tensor::allocate(ctx, {canvas_len}, aila::DType::s32);

    ctx.memcpy_h2d(d_ent.data(), entropy.data(), canvas_len * sizeof(float));
    ctx.memcpy_h2d(d_den.data(), denoiser.data(), canvas_len * sizeof(int));
    ctx.memcpy_h2d(d_can.data(), prev_canvas.data(), canvas_len * sizeof(int));

    ops::diffusion_accept_renoise_device(
        ctx, static_cast<const float*>(d_ent.data()),
        static_cast<const int*>(d_den.data()),
        static_cast<const int*>(d_can.data()),
        static_cast<int*>(d_can.data()),
        nullptr, entropy_bound, vocab, 1, canvas_len);
    ctx.synchronize();

    std::vector<int> dev_canvas(canvas_len);
    ctx.memcpy_d2h(dev_canvas.data(), d_can.data(), canvas_len * sizeof(int));

    int accepted_count = 0;
    for (int i = 0; i < canvas_len; ++i) {
        if (ref_accept[i]) {
            ++accepted_count;
            if (dev_canvas[i] != denoiser[i]) {
                std::cerr << "Accepted token mismatch at " << i << ": got " << dev_canvas[i] << " expected " << denoiser[i] << std::endl;
                exit(1);
            }
        } else {
            if (dev_canvas[i] < 0 || dev_canvas[i] >= vocab) {
                std::cerr << "Invalid renoised token at " << i << ": " << dev_canvas[i] << std::endl;
                exit(1);
            }
        }
    }

    if (accepted_count == 0) {
        std::cerr << "Expected some tokens to be accepted under entropy bound!" << std::endl;
        exit(1);
    }

    std::cout << "[Test] Diffusion Accept Renoise Device (" << accepted_count << " tokens accepted) PASSED!" << std::endl;
}

void run_prefetch_benchmark(Context& ctx) {
    std::cout << "\n========================================================" << std::endl;
    std::cout << "  Microbenchmark: 1D vs Simulated 2D Block Prefetch      " << std::endl;
    std::cout << "========================================================" << std::endl;

    const int K = 131072;
    const int N = 2816;
    const size_t total_elements = static_cast<size_t>(K) * N;
    const size_t total_bytes = total_elements * sizeof(bf16);
    double total_gb = static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0);

    std::cout << "Benchmarking 2D Matrix Streaming (" << (total_bytes / (1024 * 1024))
              << " MB, K=" << K << ", N=" << N << ")..." << std::endl;

    Tensor matrix = Tensor::allocate(ctx, {static_cast<int64_t>(total_elements)}, aila::DType::bf16);
    Tensor output = Tensor::allocate(ctx, {256, 2816}, aila::DType::bf16);
    ctx.queue().memset(matrix.data(), 0, total_bytes).wait();

    const bf16* mat_ptr = matrix.data_as<bf16>();
    bf16* out_ptr = output.data_as<bf16>();

    constexpr int BK = 16, BN = 64, WG_SIZE = 256;
    const int grid_n = (N + BN - 1) / BN;
    const int total_wgs = grid_n;

    auto run_kernel = [&](int mode) -> double {
        constexpr int iters = 20;
        constexpr int warmup = 5;

        for (int i = 0; i < warmup; ++i) {
            ctx.queue().submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(total_wgs * WG_SIZE, WG_SIZE), [=](sycl::nd_item<1> item) {
                    const int wg_idx = static_cast<int>(item.get_group(0));
                    const int lid = static_cast<int>(item.get_local_id(0));
                    const int n0 = wg_idx * BN;
                    float acc = 0.0f;
                    for (int kb = 0; kb < K; kb += BK) {
                        if (mode == 1 && kb + BK < K) {
                            if (lid < (BN * BK) / 8) {
                                const int kh = lid / (BN / 8);
                                const int col8 = lid % (BN / 8);
                                const int src_n = n0 + col8 * 8;
                                if (src_n < N) {
                                    sycl::ext::oneapi::experimental::prefetch(
                                        mat_ptr + static_cast<size_t>(kb + BK + kh) * N + src_n);
                                }
                            }
                        } else if (mode == 2 && kb + BK < K) {
                            ops::Prefetch2D<bf16, BK, BN>::prefetch(
                                mat_ptr + static_cast<size_t>(kb + BK) * N + n0, N, lid, WG_SIZE);
                        }
                        if (lid < (BN * BK) / 8) {
                            const int kh = lid / (BN / 8);
                            const int col8 = lid % (BN / 8);
                            const int src_n = n0 + col8 * 8;
                            if (src_n < N && kb + kh < K) {
                                auto v = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                                    mat_ptr + static_cast<size_t>(kb + kh) * N + src_n);
                                acc += static_cast<float>(v[0]);
                            }
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }
                    if (lid == 0 && wg_idx < 256) {
                        out_ptr[wg_idx] = bf16(acc);
                    }
                });
            });
        }
        ctx.synchronize();

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i) {
            ctx.queue().submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(total_wgs * WG_SIZE, WG_SIZE), [=](sycl::nd_item<1> item) {
                    const int wg_idx = static_cast<int>(item.get_group(0));
                    const int lid = static_cast<int>(item.get_local_id(0));
                    const int n0 = wg_idx * BN;
                    float acc = 0.0f;
                    for (int kb = 0; kb < K; kb += BK) {
                        if (mode == 1 && kb + BK < K) {
                            if (lid < (BN * BK) / 8) {
                                const int kh = lid / (BN / 8);
                                const int col8 = lid % (BN / 8);
                                const int src_n = n0 + col8 * 8;
                                if (src_n < N) {
                                    sycl::ext::oneapi::experimental::prefetch(
                                        mat_ptr + static_cast<size_t>(kb + BK + kh) * N + src_n);
                                }
                            }
                        } else if (mode == 2 && kb + BK < K) {
                            ops::Prefetch2D<bf16, BK, BN>::prefetch(
                                mat_ptr + static_cast<size_t>(kb + BK) * N + n0, N, lid, WG_SIZE);
                        }
                        if (lid < (BN * BK) / 8) {
                            const int kh = lid / (BN / 8);
                            const int col8 = lid % (BN / 8);
                            const int src_n = n0 + col8 * 8;
                            if (src_n < N && kb + kh < K) {
                                auto v = *reinterpret_cast<const sycl::vec<bf16, 8>*>(
                                    mat_ptr + static_cast<size_t>(kb + kh) * N + src_n);
                                acc += static_cast<float>(v[0]);
                            }
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }
                    if (lid == 0 && wg_idx < 256) {
                        out_ptr[wg_idx] = bf16(acc);
                    }
                });
            });
        }
        ctx.synchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        return ms;
    };

    double ms_none = run_kernel(0);
    double bw_none = (total_gb / (ms_none / 1000.0));
    std::cout << "  [Variant 0: No Prefetch]                 " << ms_none << " ms (" << bw_none << " GB/s)" << std::endl;

    double ms_1d = run_kernel(1);
    double bw_1d = (total_gb / (ms_1d / 1000.0));
    std::cout << "  [Variant 1: 1D Naive Prefetch]           " << ms_1d << " ms (" << bw_1d << " GB/s, "
              << (ms_none / ms_1d) << "x vs baseline)" << std::endl;

    double ms_2d = run_kernel(2);
    double bw_2d = (total_gb / (ms_2d / 1000.0));
    std::cout << "  [Variant 2: Simulated 2D Block Prefetch]   " << ms_2d << " ms (" << bw_2d << " GB/s, "
              << (ms_none / ms_2d) << "x vs baseline, " << (ms_1d / ms_2d) << "x vs 1D)" << std::endl;
    std::cout << "--------------------------------------------------------" << std::endl;

    std::cout << "========================================================\n" << std::endl;
}

static void test_fused_post_attn_hidden_gt_intermediate(Context& ctx) {
    // Regression test for DiffusionGemma-26B VL geometry where
    // seq_len (282) > canvas_length (256) and hidden_size (2816) > intermediate_size (2112).
    constexpr int seq_len = 282;
    constexpr int hidden_size = 2816;
    constexpr float eps = 1e-6f;

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<bf16> hidden_h(static_cast<size_t>(seq_len) * hidden_size);
    std::vector<bf16> attn_o_h(static_cast<size_t>(seq_len) * hidden_size);
    std::vector<bf16> post_ln_h(hidden_size), pre_ff_h(hidden_size), pre_ff2_h(hidden_size), rscale_h(hidden_size);
    for (auto& v : hidden_h) v = bf16(dist(rng));
    for (auto& v : attn_o_h) v = bf16(dist(rng));
    for (int i = 0; i < hidden_size; ++i) {
        post_ln_h[i] = bf16(0.5f + 0.5f * dist(rng));
        pre_ff_h[i] = bf16(0.5f + 0.5f * dist(rng));
        pre_ff2_h[i] = bf16(0.5f + 0.5f * dist(rng));
        rscale_h[i] = bf16(0.5f + 0.5f * dist(rng));
    }

    Tensor hidden_dev = Tensor::allocate(ctx, {seq_len, hidden_size}, aila::DType::bf16);
    Tensor attn_o_dev = Tensor::allocate(ctx, {seq_len, hidden_size}, aila::DType::bf16);
    Tensor post_ln = Tensor::allocate(ctx, {hidden_size}, aila::DType::bf16);
    Tensor pre_ff = Tensor::allocate(ctx, {hidden_size}, aila::DType::bf16);
    Tensor pre_ff2 = Tensor::allocate(ctx, {hidden_size}, aila::DType::bf16);
    Tensor rscale = Tensor::allocate(ctx, {hidden_size}, aila::DType::bf16);
    Tensor mlp_normed = Tensor::allocate(ctx, {seq_len, hidden_size}, aila::DType::bf16);
    Tensor moe_normed = Tensor::allocate(ctx, {seq_len, hidden_size}, aila::DType::bf16);
    Tensor router_in = Tensor::allocate(ctx, {seq_len, hidden_size}, aila::DType::bf16);

    ctx.memcpy_h2d(hidden_dev.data(), hidden_h.data(), hidden_h.size() * sizeof(bf16));
    ctx.memcpy_h2d(attn_o_dev.data(), attn_o_h.data(), attn_o_h.size() * sizeof(bf16));
    ctx.memcpy_h2d(post_ln.data(), post_ln_h.data(), post_ln_h.size() * sizeof(bf16));
    ctx.memcpy_h2d(pre_ff.data(), pre_ff_h.data(), pre_ff_h.size() * sizeof(bf16));
    ctx.memcpy_h2d(pre_ff2.data(), pre_ff2_h.data(), pre_ff2_h.size() * sizeof(bf16));
    ctx.memcpy_h2d(rscale.data(), rscale_h.data(), rscale_h.size() * sizeof(bf16));

    ops::fused_post_attn_residual_norms(
        ctx, hidden_dev, attn_o_dev, post_ln, pre_ff, pre_ff2, rscale,
        mlp_normed, moe_normed, router_in, seq_len, hidden_size, eps);
    ctx.synchronize();

    std::vector<bf16> router_out(static_cast<size_t>(seq_len) * hidden_size);
    ctx.memcpy_d2h(router_out.data(), router_in.data(), router_out.size() * sizeof(bf16));

    // Spot-check first and last row against scalar reference.
    const float root_size = 1.0f / std::sqrt(static_cast<float>(hidden_size));
    for (int row : {0, seq_len - 1}) {
        float sum_sq_post = 0.0f;
        for (int h = 0; h < hidden_size; ++h) {
            float v = static_cast<float>(attn_o_h[static_cast<size_t>(row) * hidden_size + h]);
            sum_sq_post += v * v;
        }
        float inv_post = 1.0f / std::sqrt(sum_sq_post / static_cast<float>(hidden_size) + eps);
        std::vector<float> h_new(hidden_size);
        float sum_sq_h = 0.0f;
        for (int h = 0; h < hidden_size; ++h) {
            float v = static_cast<float>(hidden_h[static_cast<size_t>(row) * hidden_size + h]) +
                      static_cast<float>(attn_o_h[static_cast<size_t>(row) * hidden_size + h]) *
                          inv_post * static_cast<float>(post_ln_h[h]);
            h_new[h] = v;
            sum_sq_h += v * v;
        }
        float inv_h = 1.0f / std::sqrt(sum_sq_h / static_cast<float>(hidden_size) + eps);
        for (int h = 0; h < hidden_size; ++h) {
            float ref = static_cast<float>(bf16(static_cast<float>(bf16(h_new[h] * inv_h * static_cast<float>(rscale_h[h]))) * root_size));
            float got = static_cast<float>(router_out[static_cast<size_t>(row) * hidden_size + h]);
            if (!approx_equal(got, ref, 0.05f)) {
                std::cerr << "Mismatch in fused_post_attn_residual_norms row=" << row
                          << " h=" << h << " got=" << got << " ref=" << ref << std::endl;
                exit(1);
            }
        }
    }
    std::cout << "[Test] Fused Post-Attn Residual Norms (seq=282, hidden=2816) PASSED!" << std::endl;
}

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") {
            run_bench = true;
        }
    }
    Context ctx;
    std::cout << "Running DiffusionGemma Fusion Unit Tests on: "
              << ctx.queue().get_device().get_info<sycl::info::device::name>() << std::endl;

    test_prefetch_compilation(ctx);
    test_fused_qkv_norm_rope(ctx);
    test_fused_post_attn_hidden_gt_intermediate(ctx);
    test_fused_post_logits(ctx);
    test_diffusion_accept_renoise(ctx);

    if (run_bench) {
        run_prefetch_benchmark(ctx);
    }

    std::cout << "All DiffusionGemma Fusion Unit Tests PASSED!" << std::endl;
    return 0;
}
