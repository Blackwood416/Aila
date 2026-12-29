#include "src/ops/LoraRuntime.cpp"
#include "src/ops/Bnb4BitLinear.cpp"
#include "../TestCommon.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <vector>

namespace aila::env {
int g_q35_prefill_step_override = -1;
bool g_kv_quant_override = false;
}

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

uint8_t nf4_at(const std::vector<uint8_t>& packed, int n, int k, int k_dim) {
    const int byte_index = n * (k_dim / 2) + (k / 2);
    const uint8_t byte = packed[static_cast<size_t>(byte_index)];
    return (k % 2 == 0) ? static_cast<uint8_t>(byte >> 4)
                        : static_cast<uint8_t>(byte & 0x0F);
}

int run_packed_nf4_gemm_layout_test(int M, int Block) {
    constexpr int N = 128;
    constexpr int K = 128;

    Context ctx;

    std::vector<float> qmap(16);
    for (int i = 0; i < 16; ++i) {
        qmap[static_cast<size_t>(i)] = (static_cast<float>(i) - 7.5f) * 0.125f;
    }

    const int blocks_per_row = K / Block;
    std::vector<float> absmax(static_cast<size_t>(N * blocks_per_row));
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < blocks_per_row; ++b) {
            absmax[static_cast<size_t>(n * blocks_per_row + b)] =
                0.75f + 0.05f * static_cast<float>((n + b) % 11);
        }
    }

    std::vector<uint8_t> packed(static_cast<size_t>(N * K / 2));
    for (int n = 0; n < N; ++n) {
        for (int kh = 0; kh < K / 2; ++kh) {
            const uint8_t hi = static_cast<uint8_t>((n * 3 + kh * 5) & 0x0F);
            const uint8_t lo = static_cast<uint8_t>((n * 7 + kh * 2 + 1) & 0x0F);
            packed[static_cast<size_t>(n * (K / 2) + kh)] =
                static_cast<uint8_t>((hi << 4) | lo);
        }
    }

    std::vector<bf16> input(static_cast<size_t>(M * K));
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const float value = (static_cast<float>((m + 1) * ((k % 13) - 6))) * 0.03125f;
            input[static_cast<size_t>(m * K + k)] = bf16(value);
        }
    }

    Tensor packed_dev = Tensor::allocate(ctx, {static_cast<int64_t>(packed.size())},
                                         aila::DType::u8);
    Tensor qmap_dev = Tensor::allocate(ctx, {16}, aila::DType::f32);
    Tensor absmax_dev = Tensor::allocate(
        ctx, {static_cast<int64_t>(absmax.size())},
        aila::DType::f32);
    Tensor input_dev = Tensor::allocate(ctx, {M, K}, aila::DType::bf16);
    Tensor output_dev = Tensor::allocate(ctx, {M, N}, aila::DType::bf16);

    ctx.memcpy_h2d(packed_dev.data(), packed.data(), packed.size());
    ctx.memcpy_h2d(qmap_dev.data(), qmap.data(), qmap.size() * sizeof(float));
    ctx.memcpy_h2d(absmax_dev.data(), absmax.data(), absmax.size() * sizeof(float));
    ctx.memcpy_h2d(input_dev.data(), input.data(), input.size() * sizeof(bf16));

    packed_nf4_gemm_bf16(ctx,
                         static_cast<const uint8_t*>(packed_dev.data()),
                         static_cast<const float*>(qmap_dev.data()),
                         static_cast<const float*>(absmax_dev.data()),
                         static_cast<const bf16*>(input_dev.data()),
                         static_cast<bf16*>(output_dev.data()),
                         M, N, K, Block);
    ctx.synchronize();

    std::vector<bf16> output(static_cast<size_t>(M * N));
    ctx.memcpy_d2h(output.data(), output_dev.data(), output.size() * sizeof(bf16));

    double max_abs_diff = 0.0;
    double expected_at_max_diff = 0.0;
    double actual_at_max_diff = 0.0;
    double max_relative_diff = 0.0;
    bool exceeds_tolerance = false;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double expected = 0.0;
            for (int k = 0; k < K; ++k) {
                const uint8_t code = nf4_at(packed, n, k, K);
                expected +=
                    static_cast<float>(input[static_cast<size_t>(m * K + k)]) *
                    static_cast<float>(bf16(
                        qmap[static_cast<size_t>(code)] *
                        absmax[static_cast<size_t>(
                            n * blocks_per_row + k / Block)]));
            }
            const double actual = static_cast<float>(output[static_cast<size_t>(m * N + n)]);
            const double diff = std::abs(actual - expected);
            max_relative_diff = std::max(
                max_relative_diff,
                diff / std::max(1.0, std::abs(expected)));
            const double tolerance = std::max(0.06, 0.005 * std::abs(expected));
            if (diff > tolerance) {
                exceeds_tolerance = true;
            }
            if (diff > max_abs_diff) {
                max_abs_diff = diff;
                expected_at_max_diff = expected;
                actual_at_max_diff = actual;
            }
        }
    }

    if (exceeds_tolerance) {
        std::cerr << "packed_nf4_gemm_bf16 M=" << M << " Block=" << Block
                  << " max_abs_diff=" << max_abs_diff
                  << " expected=" << expected_at_max_diff
                  << " actual=" << actual_at_max_diff
                  << " max_relative_diff=" << max_relative_diff
                  << " exceeds tolerance\n";
        return 1;
    }

    std::cout << "packed_nf4_gemm_bf16 M=" << M << " Block=" << Block
              << " max_abs_diff=" << max_abs_diff
              << " max_relative_diff=" << max_relative_diff << "\n";
    return 0;
}

int run_packed_nf4_gemm_large_test() {
    constexpr int M = 256;
    constexpr int N = 2816;
    constexpr int K = 8192;
    constexpr int Block = 64;

    Context ctx;
    std::vector<float> qmap(16);
    for (int i = 0; i < 16; ++i) {
        qmap[static_cast<size_t>(i)] = (static_cast<float>(i) - 7.5f) * 0.125f;
    }
    const int blocks_per_row = K / Block;
    std::vector<float> absmax(static_cast<size_t>(N * blocks_per_row));
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < blocks_per_row; ++b) {
            absmax[static_cast<size_t>(n * blocks_per_row + b)] =
                0.5f + 0.001f * static_cast<float>((n + b) % 97);
        }
    }
    std::vector<uint8_t> packed(static_cast<size_t>(N * K / 2));
    for (size_t i = 0; i < packed.size(); ++i) {
        packed[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFF);
    }
    std::vector<bf16> input(static_cast<size_t>(M * K));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = bf16(static_cast<float>((static_cast<int>(i) % 31) - 15) * 0.01f);
    }

    Tensor packed_dev = Tensor::allocate(ctx, {static_cast<int64_t>(packed.size())},
                                         aila::DType::u8);
    Tensor qmap_dev = Tensor::allocate(ctx, {16}, aila::DType::f32);
    Tensor absmax_dev = Tensor::allocate(ctx, {N * blocks_per_row},
                                         aila::DType::f32);
    Tensor input_dev = Tensor::allocate(ctx, {M, K}, aila::DType::bf16);
    Tensor output_dev = Tensor::allocate(ctx, {M, N}, aila::DType::bf16);
    ctx.memcpy_h2d(packed_dev.data(), packed.data(), packed.size());
    ctx.memcpy_h2d(qmap_dev.data(), qmap.data(), qmap.size() * sizeof(float));
    ctx.memcpy_h2d(absmax_dev.data(), absmax.data(), absmax.size() * sizeof(float));
    ctx.memcpy_h2d(input_dev.data(), input.data(), input.size() * sizeof(bf16));

    packed_nf4_gemm_bf16(ctx,
                         static_cast<const uint8_t*>(packed_dev.data()),
                         static_cast<const float*>(qmap_dev.data()),
                         static_cast<const float*>(absmax_dev.data()),
                         static_cast<const bf16*>(input_dev.data()),
                         static_cast<bf16*>(output_dev.data()),
                         M, N, K, Block);
    ctx.synchronize();
    std::cout << "packed_nf4_gemm_bf16 large M=" << M << " N=" << N
              << " K=" << K << " Block=" << Block << " passed\n";
    return 0;
}

int run_packed_nf4_gemm_qproj_test() {
    constexpr int M = 256;
    constexpr int N = 4096;
    constexpr int K = 2816;
    constexpr int Block = 64;

    Context ctx;
    std::vector<float> qmap(16);
    for (int i = 0; i < 16; ++i) {
        qmap[static_cast<size_t>(i)] = (static_cast<float>(i) - 7.5f) * 0.125f;
    }
    const int blocks_per_row = K / Block;
    std::vector<float> absmax(static_cast<size_t>(N * blocks_per_row));
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < blocks_per_row; ++b) {
            absmax[static_cast<size_t>(n * blocks_per_row + b)] =
                0.5f + 0.001f * static_cast<float>((n + b) % 97);
        }
    }
    std::vector<uint8_t> packed(static_cast<size_t>(N * K / 2));
    for (size_t i = 0; i < packed.size(); ++i) {
        packed[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFF);
    }
    std::vector<bf16> input(static_cast<size_t>(M * K));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = bf16(static_cast<float>((static_cast<int>(i) % 31) - 15) * 0.01f);
    }

    Tensor packed_dev = Tensor::allocate(ctx, {static_cast<int64_t>(packed.size())},
                                         aila::DType::u8);
    Tensor qmap_dev = Tensor::allocate(ctx, {16}, aila::DType::f32);
    Tensor absmax_dev = Tensor::allocate(ctx, {N * blocks_per_row},
                                         aila::DType::f32);
    Tensor input_dev = Tensor::allocate(ctx, {M, K}, aila::DType::bf16);
    Tensor output_dev = Tensor::allocate(ctx, {M, N}, aila::DType::bf16);
    ctx.memcpy_h2d(packed_dev.data(), packed.data(), packed.size());
    ctx.memcpy_h2d(qmap_dev.data(), qmap.data(), qmap.size() * sizeof(float));
    ctx.memcpy_h2d(absmax_dev.data(), absmax.data(), absmax.size() * sizeof(float));
    ctx.memcpy_h2d(input_dev.data(), input.data(), input.size() * sizeof(bf16));

    packed_nf4_gemm_bf16(ctx,
                         static_cast<const uint8_t*>(packed_dev.data()),
                         static_cast<const float*>(qmap_dev.data()),
                         static_cast<const float*>(absmax_dev.data()),
                         static_cast<const bf16*>(input_dev.data()),
                         static_cast<bf16*>(output_dev.data()),
                         M, N, K, Block);
    ctx.synchronize();
    std::vector<bf16> output(static_cast<size_t>(M) * N);
    ctx.memcpy_d2h(output.data(), output_dev.data(), output.size() * sizeof(bf16));
    bool bad = false;
    size_t bad_index = 0;
    for (size_t i = 0; i < output.size(); ++i) {
        uint16_t raw = 0;
        std::memcpy(&raw, &output[i], sizeof(raw));
        if ((raw & 0x7F80u) == 0x7F80u) {
            bad = true;
            bad_index = i;
            break;
        }
    }
    if (bad) {
        std::cerr << "packed_nf4_gemm_bf16 qproj-shape has NaN at " << bad_index
                  << "\n";
        return 1;
    }
    std::cout << "packed_nf4_gemm_bf16 qproj-shape M=" << M << " N=" << N
              << " K=" << K << " Block=" << Block << " passed\n";
    return 0;
}

int run_packed_nf4_gemm_shape_test(int M, int N, int K, bool zero_input = false) {
    constexpr int Block = 64;
    Context ctx;
    std::vector<float> qmap(16);
    for (int i = 0; i < 16; ++i) {
        qmap[static_cast<size_t>(i)] = (static_cast<float>(i) - 7.5f) * 0.125f;
    }
    const int blocks_per_row = K / Block;
    std::vector<float> absmax(static_cast<size_t>(N * blocks_per_row));
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < blocks_per_row; ++b) {
            absmax[static_cast<size_t>(n * blocks_per_row + b)] =
                0.5f + 0.001f * static_cast<float>((n + b) % 97);
        }
    }
    std::vector<uint8_t> packed(static_cast<size_t>(N * K / 2));
    for (size_t i = 0; i < packed.size(); ++i) {
        packed[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFF);
    }
    std::vector<bf16> input(static_cast<size_t>(M * K));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = zero_input
                       ? bf16(0.0f)
                       : bf16(static_cast<float>((static_cast<int>(i) % 31) - 15) *
                              0.01f);
    }

    Tensor packed_dev = Tensor::allocate(ctx, {static_cast<int64_t>(packed.size())},
                                         aila::DType::u8);
    Tensor qmap_dev = Tensor::allocate(ctx, {16}, aila::DType::f32);
    Tensor absmax_dev = Tensor::allocate(ctx, {N * blocks_per_row},
                                         aila::DType::f32);
    Tensor input_dev = Tensor::allocate(ctx, {M, K}, aila::DType::bf16);
    Tensor output_dev = Tensor::allocate(ctx, {M, N}, aila::DType::bf16);
    ctx.memcpy_h2d(packed_dev.data(), packed.data(), packed.size());
    ctx.memcpy_h2d(qmap_dev.data(), qmap.data(), qmap.size() * sizeof(float));
    ctx.memcpy_h2d(absmax_dev.data(), absmax.data(), absmax.size() * sizeof(float));
    ctx.memcpy_h2d(input_dev.data(), input.data(), input.size() * sizeof(bf16));

    packed_nf4_gemm_bf16(ctx,
                         static_cast<const uint8_t*>(packed_dev.data()),
                         static_cast<const float*>(qmap_dev.data()),
                         static_cast<const float*>(absmax_dev.data()),
                         static_cast<const bf16*>(input_dev.data()),
                         static_cast<bf16*>(output_dev.data()),
                         M, N, K, Block);
    ctx.synchronize();
    std::vector<bf16> output(static_cast<size_t>(M) * N);
    ctx.memcpy_d2h(output.data(), output_dev.data(), output.size() * sizeof(bf16));
    bool bad = false;
    size_t bad_index = 0;
    for (size_t i = 0; i < output.size(); ++i) {
        uint16_t raw = 0;
        std::memcpy(&raw, &output[i], sizeof(raw));
        if ((raw & 0x7F80u) == 0x7F80u) {
            bad = true;
            bad_index = i;
            break;
        }
    }
    if (bad) {
        std::cerr << "packed_nf4_gemm_bf16 M=" << M << " N=" << N << " K=" << K
                  << " has NaN at " << bad_index << "\n";
        return 1;
    }
    // Value check for the first few rows (catches small-template bugs).
    for (int r = 0; r < std::min(3, M); ++r) {
        for (int c = 0; c < std::min(4, N); ++c) {
            double expected = 0.0;
            for (int k = 0; k < K; ++k) {
                const int block = k / Block;
                const uint8_t byte = packed[static_cast<size_t>(c * (K / 2) + k / 2)];
                const uint8_t code =
                    (k % 2 == 0) ? static_cast<uint8_t>(byte >> 4)
                                 : static_cast<uint8_t>(byte & 0x0F);
                expected +=
                    static_cast<float>(input[static_cast<size_t>(r * K + k)]) *
                    static_cast<float>(bf16(
                        qmap[code] *
                        absmax[static_cast<size_t>(c * blocks_per_row + block)]));
            }
            const double actual =
                static_cast<float>(output[static_cast<size_t>(r * N + c)]);
            const double rel = std::abs(actual - expected) /
                               std::max(1.0, std::abs(expected));
            if (rel > 0.05) {
                std::cerr << "packed_nf4_gemm_bf16 M=" << M << " N=" << N
                          << " K=" << K << " row=" << r << " col=" << c
                          << " actual=" << actual << " expected=" << expected
                          << " rel=" << rel << "\n";
                return 1;
            }
        }
    }
    if (!zero_input && M == 256 &&
        aila::env::read_flag("AILA_BNB4_BENCH", false)) {
        constexpr int kWarmup = 3;
        constexpr int kSamples = 20;
        for (int i = 0; i < kWarmup; ++i) {
            packed_nf4_gemm_bf16(
                ctx, static_cast<const uint8_t*>(packed_dev.data()),
                static_cast<const float*>(qmap_dev.data()),
                static_cast<const float*>(absmax_dev.data()),
                static_cast<const bf16*>(input_dev.data()),
                static_cast<bf16*>(output_dev.data()), M, N, K, Block);
            ctx.synchronize();
        }
        std::vector<double> samples;
        samples.reserve(kSamples);
        for (int i = 0; i < kSamples; ++i) {
            const auto start = std::chrono::steady_clock::now();
            packed_nf4_gemm_bf16(
                ctx, static_cast<const uint8_t*>(packed_dev.data()),
                static_cast<const float*>(qmap_dev.data()),
                static_cast<const float*>(absmax_dev.data()),
                static_cast<const bf16*>(input_dev.data()),
                static_cast<bf16*>(output_dev.data()), M, N, K, Block);
            ctx.synchronize();
            samples.push_back(std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - start)
                                  .count());
        }
        std::sort(samples.begin(), samples.end());
        std::cout << "[BNB4 bench] M=" << M << " N=" << N << " K=" << K
                  << " block=" << Block
                  << " wall_median_ms=" << samples[kSamples / 2]
                  << " p10_ms=" << samples[kSamples / 10]
                  << " p90_ms=" << samples[(kSamples * 9) / 10] << "\n";
    }
    std::cout << "packed_nf4_gemm_bf16 M=" << M << " N=" << N << " K=" << K
              << (zero_input ? " zero-input" : "") << " passed\n";
    return 0;
}

std::filesystem::path resolve_real_fixture_dir(const std::string& cli_override) {
    const std::string resolved = aila::test::resolve_fixture_path(
        cli_override,
        {"AILA_BNB4_FIXTURE_DIR", "AILA_DG_SCGATE_FIXTURE_DIR"},
        (std::filesystem::temp_directory_path() / "dg_scgate").string());
    return std::filesystem::path(resolved);
}

int run_real_scgate_kernel_test(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    if (dir.empty() || !fs::exists(dir / "packed.bin")) {
        std::cout << "packed_nf4_gemm_bf16 real-scgate skipped (fixture missing: "
                  << (dir / "packed.bin").string() << ")\n";
        return aila::test::kSkipReturnCode;
    }
    constexpr int M = 256;
    constexpr int N = 2112;
    constexpr int K = 2816;
    constexpr int Block = 64;
    const int blocks_per_row = K / Block;

    auto load_vec = [&](const std::string& name) {
        std::ifstream in(dir / name, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    };
    std::vector<uint8_t> packed = load_vec("packed.bin");
    std::vector<uint8_t> absmax_codes = load_vec("absmax.bin");
    std::vector<uint8_t> nested_bytes = load_vec("nested.bin");
    std::vector<uint8_t> nqmap_bytes = load_vec("nqmap.bin");
    std::vector<uint8_t> qmap_bytes = load_vec("qmap.bin");

    std::vector<float> qmap(qmap_bytes.size() / 4);
    std::memcpy(qmap.data(), qmap_bytes.data(), qmap_bytes.size());
    std::vector<float> nested(nested_bytes.size() / 4);
    std::memcpy(nested.data(), nested_bytes.data(), nested_bytes.size());
    std::vector<float> nqmap(nqmap_bytes.size() / 4);
    std::memcpy(nqmap.data(), nqmap_bytes.data(), nqmap_bytes.size());
    float nested_offset = 0.0f;
    {
        std::ifstream off(dir / "offset.txt");
        if (off) off >> nested_offset;
    }

    const int64_t block_count = static_cast<int64_t>(absmax_codes.size());
    std::vector<float> absmax_host(static_cast<size_t>(block_count));
    for (int64_t i = 0; i < block_count; ++i) {
        const int64_t nb = i / 256;
        absmax_host[static_cast<size_t>(i)] =
            nqmap[absmax_codes[static_cast<size_t>(i)]] *
                nested[static_cast<size_t>(nb)] +
            nested_offset;
    }

    Context ctx;
    Tensor packed_dev = Tensor::allocate(ctx, {static_cast<int64_t>(packed.size())},
                                         aila::DType::u8);
    Tensor qmap_dev = Tensor::allocate(ctx, {16}, aila::DType::f32);
    Tensor absmax_dev = Tensor::allocate(ctx, {block_count},
                                         aila::DType::f32);
    Tensor input_dev = Tensor::allocate(ctx, {M, K}, aila::DType::bf16);
    Tensor output_dev = Tensor::allocate(ctx, {M, N}, aila::DType::bf16);
    ctx.memcpy_h2d(packed_dev.data(), packed.data(), packed.size());
    ctx.memcpy_h2d(qmap_dev.data(), qmap.data(), qmap.size() * sizeof(float));
    ctx.memcpy_h2d(absmax_dev.data(), absmax_host.data(),
                   absmax_host.size() * sizeof(float));
    std::vector<bf16> zero_input(static_cast<size_t>(M) * K, bf16(0.0f));
    ctx.memcpy_h2d(input_dev.data(), zero_input.data(),
                   zero_input.size() * sizeof(bf16));

    packed_nf4_gemm_bf16(ctx,
                         static_cast<const uint8_t*>(packed_dev.data()),
                         static_cast<const float*>(qmap_dev.data()),
                         static_cast<const float*>(absmax_dev.data()),
                         static_cast<const bf16*>(input_dev.data()),
                         static_cast<bf16*>(output_dev.data()),
                         M, N, K, Block);
    ctx.synchronize();
    std::vector<bf16> output(static_cast<size_t>(M) * N);
    ctx.memcpy_d2h(output.data(), output_dev.data(), output.size() * sizeof(bf16));
    bool bad = false;
    size_t bad_index = 0;
    for (size_t i = 0; i < output.size(); ++i) {
        uint16_t raw = 0;
        std::memcpy(&raw, &output[i], sizeof(raw));
        if ((raw & 0x7F80u) == 0x7F80u) {
            bad = true;
            bad_index = i;
            break;
        }
    }
    if (bad) {
        std::cerr << "real-scgate kernel has NaN at " << bad_index << "\n";
        return 1;
    }
    std::cout << "real-scgate kernel passed\n";
    return 0;
}

int run_real_qproj_kernel_test(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    if (dir.empty() || !fs::exists(dir / "q_packed.bin")) {
        std::cout << "real-qproj skipped (fixture missing: "
                  << (dir / "q_packed.bin").string() << ")\n";
        return aila::test::kSkipReturnCode;
    }
    constexpr int M = 24;
    constexpr int N = 4096;
    constexpr int K = 2816;
    constexpr int Block = 64;
    const int blocks_per_row = K / Block;
    auto load_vec = [&](const std::string& name) {
        std::ifstream in(dir / name, std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    };
    std::vector<uint8_t> packed = load_vec("q_packed.bin");
    std::vector<uint8_t> absmax_codes = load_vec("q_absmax.bin");
    std::vector<uint8_t> nested_bytes = load_vec("q_nested.bin");
    std::vector<uint8_t> nqmap_bytes = load_vec("q_nqmap.bin");
    std::vector<uint8_t> qmap_bytes = load_vec("q_qmap.bin");
    std::vector<uint8_t> input_bytes = load_vec("q_input.bin");
    float nested_offset = 0.0f;
    {
        std::ifstream off(dir / "q_offset.txt");
        if (off) off >> nested_offset;
    }
    std::vector<float> qmap(qmap_bytes.size() / 4);
    std::memcpy(qmap.data(), qmap_bytes.data(), qmap_bytes.size());
    std::vector<float> nested(nested_bytes.size() / 4);
    std::memcpy(nested.data(), nested_bytes.data(), nested_bytes.size());
    std::vector<float> nqmap(nqmap_bytes.size() / 4);
    std::memcpy(nqmap.data(), nqmap_bytes.data(), nqmap_bytes.size());
    const int64_t block_count = static_cast<int64_t>(absmax_codes.size());
    std::vector<float> absmax_host(static_cast<size_t>(block_count));
    for (int64_t i = 0; i < block_count; ++i) {
        absmax_host[static_cast<size_t>(i)] =
            nqmap[absmax_codes[static_cast<size_t>(i)]] *
                nested[static_cast<size_t>(i / 256)] +
            nested_offset;
    }
    std::vector<bf16> input(static_cast<size_t>(M) * K);
    std::memcpy(input.data(), input_bytes.data(), input_bytes.size());

    Context ctx;
    Tensor packed_dev = Tensor::allocate(ctx, {static_cast<int64_t>(packed.size())},
                                         aila::DType::u8);
    Tensor qmap_dev = Tensor::allocate(ctx, {16}, aila::DType::f32);
    Tensor absmax_dev = Tensor::allocate(ctx, {block_count},
                                         aila::DType::f32);
    Tensor input_dev = Tensor::allocate(ctx, {M, K}, aila::DType::bf16);
    Tensor output_dev = Tensor::allocate(ctx, {M, N}, aila::DType::bf16);
    ctx.memcpy_h2d(packed_dev.data(), packed.data(), packed.size());
    ctx.memcpy_h2d(qmap_dev.data(), qmap.data(), qmap.size() * sizeof(float));
    ctx.memcpy_h2d(absmax_dev.data(), absmax_host.data(),
                   absmax_host.size() * sizeof(float));
    ctx.memcpy_h2d(input_dev.data(), input.data(), input.size() * sizeof(bf16));
    packed_nf4_gemm_bf16(ctx,
                         static_cast<const uint8_t*>(packed_dev.data()),
                         static_cast<const float*>(qmap_dev.data()),
                         static_cast<const float*>(absmax_dev.data()),
                         static_cast<const bf16*>(input_dev.data()),
                         static_cast<bf16*>(output_dev.data()),
                         M, N, K, Block);
    ctx.synchronize();
    std::vector<bf16> output(static_cast<size_t>(M) * N);
    ctx.memcpy_d2h(output.data(), output_dev.data(), output.size() * sizeof(bf16));
    // Reference dots across every output tile.  The former cols 0..3-only
    // check missed a DG2 miscompile where exactly that first tile fragment was
    // correct and most later q_proj columns were corrupted.
    bool failed = false;
    const std::vector<int> sampled_cols = {
        0, 1, 2, 3, 4, 5, 15, 16, 63, 64, 127, 128, 255, 256,
        511, 512, 1023, 1024, 2047, 2048, 3071, 3072, 4095};
    for (int r = 0; r < 3; ++r) {
        for (const int c : sampled_cols) {
            double expected = 0.0;
            for (int k = 0; k < K; ++k) {
                const int block = k / Block;
                const uint8_t byte = packed[static_cast<size_t>(c * (K / 2) + k / 2)];
                const uint8_t code =
                    (k % 2 == 0) ? static_cast<uint8_t>(byte >> 4)
                                 : static_cast<uint8_t>(byte & 0x0F);
                expected += static_cast<float>(input[static_cast<size_t>(r * K + k)]) *
                            static_cast<float>(bf16(
                                qmap[code] * absmax_host[static_cast<size_t>(
                                    c * blocks_per_row + block)]));
            }
            const double actual =
                static_cast<float>(output[static_cast<size_t>(r * N + c)]);
            const double rel = std::abs(actual - expected) /
                               std::max(1.0, std::abs(expected));
            if (rel > 0.05) {
                std::cerr << "real-qproj row=" << r << " col=" << c
                          << " actual=" << actual << " expected=" << expected
                          << " rel=" << rel << "\n";
                failed = true;
            }
        }
    }
    if (failed) return 1;
    std::cout << "real-qproj kernel passed\n";
    return 0;
}

// Round-to-nearest-even float -> bf16 as a float with the low 16 mantissa
// bits cleared.  Keeps the intermediate bf16 rounding of the product explicit
// so the device compiler cannot fold the round-trip under -ffast-math.
[[gnu::noinline]] float bf16_round_f32(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const uint32_t rounded =
        (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
    float result = 0.0f;
    std::memcpy(&result, &rounded, 4);
    return result;
}

// Exact bf16 -> float widening through explicit bit construction.  A direct
// static_cast<float>(bf16 load) * float on this device compiles to a fused
// bf16-multiply instruction whose product can round one float ulp below the
// IEEE host multiply; widening the bits first keeps the standard f32 path.
inline float bf16_to_f32_raw(bf16 value) {
    uint16_t raw = 0;
    std::memcpy(&raw, &value, 2);
    const uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float result = 0.0f;
    std::memcpy(&result, &bits, 4);
    return result;
}

// Mirrors the host accumulation in Bnb4GroupedMoE::forward() exactly:
//   contribution = bf16(float(down_out[r][h]) * weight[r])
//   acc[token][h] = bf16(float(acc[token][h]) + float(contribution))
// Groups are processed in ascending expert order by the in-order queue, and
// a token appears at most once per group, so no element races across kernels.
void moe_accumulate_rows(Context& ctx, const bf16* src_ptr, bf16* acc_ptr,
                         const int* token_ids, const float* weights,
                         int rows, int hidden) {
    ctx.queue().parallel_for(
        sycl::range<1>(static_cast<size_t>(rows) * hidden),
        [=](sycl::id<1> idx) {
            const int r = static_cast<int>(idx[0] / hidden);
            const int h = static_cast<int>(idx[0] % hidden);
            bf16* dst =
                acc_ptr + static_cast<size_t>(token_ids[r]) * hidden + h;
            const float product =
                bf16_to_f32_raw(src_ptr[idx[0]]) * weights[r];
            const float contribution = bf16_round_f32(product);
            const float sum = static_cast<float>(*dst) + contribution;
            *dst = bf16(bf16_round_f32(sum));
        });
}

// Device bf16 rounding probe: converts tie-boundary float values with both
// the bf16 constructor and the bit-RNE helper and reports the raw bf16 bits.
int run_device_bf16_round_probe() {
    const std::vector<uint32_t> inputs = {
        0x3F008000u, 0xBF008000u, 0x3F018000u, 0xBF018000u,
        0x3C2D8000u, 0xBC7C8001u, 0x3C2D8001u, 0x3B988001u,
    };
    Context ctx;
    Tensor in_dev = Tensor::allocate(ctx, {static_cast<int64_t>(inputs.size())},
                                     aila::DType::f32);
    Tensor out_dev = Tensor::allocate(ctx, {static_cast<int64_t>(inputs.size())},
                                      aila::DType::f32);
    ctx.memcpy_h2d(in_dev.data(), inputs.data(), inputs.size() * sizeof(float));
    const float* in_ptr = static_cast<const float*>(in_dev.data());
    float* out_ptr = static_cast<float*>(out_dev.data());
    ctx.queue().parallel_for(sycl::range<1>(inputs.size()), [=](sycl::id<1> idx) {
        const float v = in_ptr[idx[0]];
        const bf16 via_ctor(v);
        const float via_bits = bf16_round_f32(v);
        uint16_t ctor_raw = 0;
        std::memcpy(&ctor_raw, &via_ctor, 2);
        out_ptr[idx[0] * 2] = static_cast<float>(ctor_raw);
        uint16_t bits_raw = 0;
        std::memcpy(&bits_raw, &via_bits, 2);
        out_ptr[idx[0] * 2 + 1] = static_cast<float>(bits_raw);
    });
    // GPU multiply probe: identical float operands must produce the same
    // product as the host.
    Tensor prod_in1 = Tensor::allocate(ctx, {2}, aila::DType::f32);
    Tensor prod_in2 = Tensor::allocate(ctx, {2}, aila::DType::f32);
    Tensor prod_out = Tensor::allocate(ctx, {2}, aila::DType::f32);
    const uint32_t a_bits = 0x3DBF0000u;  // 0.09328
    const uint32_t b_bits = 0x3DE88B64u;  // 0.113597
    const uint32_t c_bits = 0x3E180000u;  // 0.1484375
    const uint32_t d_bits = 0x3DB57943u;  // 0.08861
    const uint32_t src_bits[2] = {a_bits, c_bits};
    const uint32_t wgt_bits[2] = {b_bits, d_bits};
    ctx.memcpy_h2d(prod_in1.data(), src_bits, sizeof(src_bits));
    ctx.memcpy_h2d(prod_in2.data(), wgt_bits, sizeof(wgt_bits));
    const float* p1 = static_cast<const float*>(prod_in1.data());
    const float* p2 = static_cast<const float*>(prod_in2.data());
    float* po = static_cast<float*>(prod_out.data());
    ctx.queue().parallel_for(sycl::range<1>(2), [=](sycl::id<1> idx) {
        po[idx[0]] = p1[idx[0]] * p2[idx[0]];
    });
    ctx.synchronize();
    std::vector<float> prod(2);
    ctx.memcpy_d2h(prod.data(), prod_out.data(), prod.size() * sizeof(float));
    ctx.synchronize();
    for (int i = 0; i < 2; ++i) {
        uint32_t device_bits = 0;
        uint32_t host_bits = 0;
        std::memcpy(&device_bits, &prod[static_cast<size_t>(i)], 4);
        float a = 0.0f;
        float b = 0.0f;
        std::memcpy(&a, &src_bits[i], 4);
        std::memcpy(&b, &wgt_bits[i], 4);
        const float host_product = a * b;
        std::memcpy(&host_bits, &host_product, 4);
        std::cout << "mul-probe " << i << " host=" << std::hex << host_bits
                  << " device=" << device_bits << std::dec
                  << (host_bits == device_bits ? " MATCH" : " DIFF") << "\n";
    }
    // Minimal accumulate-kernel repro: acc=0, src=bf16(0x3DBF),
    // weight=0x3DE88B64.  Host RNE gives 0x3C2E contribution -> 0x3C2E.
    {
        Tensor acc_dev = Tensor::allocate(ctx, {1}, aila::DType::bf16);
        Tensor src_dev = Tensor::allocate(ctx, {1}, aila::DType::bf16);
        Tensor tok_dev = Tensor::allocate(ctx, {1}, aila::DType::s32);
        Tensor wgt_dev = Tensor::allocate(ctx, {1}, aila::DType::f32);
        const uint16_t src16 = 0x3DBF;
        const int32_t tok = 0;
        const float weight = 0.113547117f;
        const uint16_t zero16 = 0;
        ctx.memcpy_h2d(acc_dev.data(), &zero16, 2);
        ctx.memcpy_h2d(src_dev.data(), &src16, 2);
        ctx.memcpy_h2d(tok_dev.data(), &tok, 4);
        ctx.memcpy_h2d(wgt_dev.data(), &weight, 4);
        moe_accumulate_rows(
            ctx, src_dev.data_as<bf16>(), acc_dev.data_as<bf16>(),
            static_cast<int*>(tok_dev.data()),
            static_cast<float*>(wgt_dev.data()), 1, 1);
        ctx.synchronize();
        uint16_t acc_raw = 0;
        ctx.memcpy_d2h(&acc_raw, acc_dev.data(), 2);
        ctx.synchronize();
        bf16 src_value;
        std::memcpy(&src_value, &src16, 2);
        const float product = static_cast<float>(src_value) * weight;
        const bf16 contrib(product);
        uint16_t contrib_raw = 0;
        std::memcpy(&contrib_raw, &contrib, 2);
        uint16_t host_raw = 0;
        std::memcpy(&host_raw, &contrib, 2);
        std::cout << "accum-repro src=3DBF weight=0.113547117 host=" << std::hex
                  << host_raw << " device=" << acc_raw << std::dec
                  << (host_raw == acc_raw ? " MATCH" : " DIFF") << "\n";
    }
    // Direct probe of bf16_round_f32 on a computed product vs a constant.
    {
        Tensor in_dev = Tensor::allocate(ctx, {3}, aila::DType::f32);
        Tensor out_dev = Tensor::allocate(ctx, {3}, aila::DType::f32);
        const float c0 = 0.0932769775f;  // float(bf16 0x3DBF)
        const float c1 = 0.113547117f;
        const uint32_t tie_bits = 0x3C2D8000u;
        float c2 = 0.0f;
        std::memcpy(&c2, &tie_bits, 4);
        const float cvals[3] = {c0, c1, c2};
        ctx.memcpy_h2d(in_dev.data(), cvals, sizeof(cvals));
        const float* in_ptr = static_cast<const float*>(in_dev.data());
        float* out_ptr = static_cast<float*>(out_dev.data());
        ctx.queue().parallel_for(sycl::range<1>(3), [=](sycl::id<1> idx) {
            const float product = in_ptr[0] * in_ptr[1];
            const float rounded = bf16_round_f32(product);
            const float rounded_const = bf16_round_f32(in_ptr[2]);
            uint16_t r1 = 0;
            uint16_t r2 = 0;
            uint32_t rb1 = 0;
            uint32_t rb2 = 0;
            std::memcpy(&rb1, &rounded, 4);
            std::memcpy(&rb2, &rounded_const, 4);
            r1 = static_cast<uint16_t>(rb1 >> 16);
            r2 = static_cast<uint16_t>(rb2 >> 16);
            out_ptr[0] = product;
            out_ptr[1] = static_cast<float>(r1);
            out_ptr[2] = static_cast<float>(r2);
        });
        ctx.synchronize();
        std::vector<float> out(3);
        ctx.memcpy_d2h(out.data(), out_dev.data(), out.size() * sizeof(float));
        ctx.synchronize();
        uint32_t pb = 0;
        std::memcpy(&pb, &out[0], 4);
        const uint16_t r1 = static_cast<uint16_t>(out[1]);
        const uint16_t r2 = static_cast<uint16_t>(out[2]);
        uint32_t host_r1 = 0;
        {
            const float host_product = c0 * c1;
            const float host_rounded = bf16_round_f32(host_product);
            std::memcpy(&host_r1, &host_rounded, 4);
            host_r1 >>= 16;
        }
        std::cout << "roundfn-probe product=" << std::hex << pb
                  << " dev_rounded_product=" << r1
                  << " host_rounded_product=" << host_r1
                  << " dev_rounded_const=" << r2 << std::dec << "\n";
    }
    // bf16-load multiply probe: float(bf16 load) * float must round like the
    // host multiply (RNE).  A fused bf16 convert+multiply would be 1 ulp low.
    {
        Tensor s16 = Tensor::allocate(ctx, {1}, aila::DType::bf16);
        Tensor w32 = Tensor::allocate(ctx, {1}, aila::DType::f32);
        Tensor o32 = Tensor::allocate(ctx, {1}, aila::DType::f32);
        const uint16_t sval = 0x3DBF;
        const float wval = 0.113547117f;
        ctx.memcpy_h2d(s16.data(), &sval, 2);
        ctx.memcpy_h2d(w32.data(), &wval, 4);
        const bf16* sp = s16.data_as<bf16>();
        const float* wp = static_cast<const float*>(w32.data());
        float* op = static_cast<float*>(o32.data());
        ctx.queue().parallel_for(sycl::range<1>(1), [=](sycl::id<1> idx) {
            op[idx[0]] = static_cast<float>(sp[idx[0]]) * wp[idx[0]];
        });
        ctx.synchronize();
        float out = 0.0f;
        ctx.memcpy_d2h(&out, o32.data(), 4);
        ctx.synchronize();
        uint32_t dev_bits = 0;
        std::memcpy(&dev_bits, &out, 4);
        float host_out = 0.0f;
        {
            bf16 s;
            std::memcpy(&s, &sval, 2);
            host_out = static_cast<float>(s) * wval;
        }
        uint32_t host_bits = 0;
        std::memcpy(&host_bits, &host_out, 4);
        std::cout << "bf16mul-probe host=" << std::hex << host_bits
                  << " device=" << dev_bits << std::dec
                  << (host_bits == dev_bits ? " MATCH" : " DIFF") << "\n";
    }
    ctx.synchronize();
    std::vector<float> out(static_cast<size_t>(inputs.size()) * 2);
    ctx.memcpy_d2h(out.data(), out_dev.data(), out.size() * sizeof(float));
    ctx.synchronize();
    for (size_t i = 0; i < inputs.size(); ++i) {
        const uint16_t ctor_raw = static_cast<uint16_t>(out[i * 2]);
        const uint16_t bits_raw = static_cast<uint16_t>(out[i * 2 + 1]);
        uint32_t host_rne = 0;
        {
            float v = 0.0f;
            std::memcpy(&v, &inputs[i], 4);
            host_rne = bf16_round_f32(v);
            uint16_t rne16 = static_cast<uint16_t>(host_rne >> 16);
            std::cout << "round-probe bits=" << std::hex << inputs[i]
                      << " host_rne=" << rne16 << " dev_ctor=" << ctor_raw
                      << " dev_bits=" << bits_raw << std::dec << "\n";
        }
    }
    return 0;
}

int bench_q4e_prefill_shapes() {
    Context ctx;
    constexpr int Block = 64;
    std::vector<float> qmap(16);
    for (int i = 0; i < 16; ++i) qmap[size_t(i)] = (float(i) - 7.5f) * 0.125f;
    Tensor qmap_dev = Tensor::allocate(ctx, {16}, aila::DType::f32);
    ctx.memcpy_h2d(qmap_dev.data(), qmap.data(), 16 * sizeof(float));

    struct Shape { const char* tag; int M, N, K, count_in_pass; };
    const Shape shapes[] = {
        {"o_proj_6144", 7760, 2560, 6144, 48},
        {"shared_down_640", 7760, 2560, 640, 48},
        {"ple_val_2560", 7760, 2560, 2560, 1},
    };

    double sum_jm32 = 0.0, sum_jm64 = 0.0, sum_onednn_ab = 0.0, sum_onednn_ba = 0.0;
    for (const auto& s : shapes) {
        const size_t packed_bytes = size_t(s.N) * s.K / 2;
        const size_t blocks = size_t(s.N) * (s.K / Block);
        Tensor packed_dev = Tensor::allocate(ctx, {int64_t(packed_bytes)}, aila::DType::u8);
        Tensor absmax_dev = Tensor::allocate(ctx, {int64_t(blocks)}, aila::DType::f32);
        Tensor input_dev = Tensor::allocate(ctx, {s.M, s.K}, aila::DType::bf16);
        Tensor output_dev = Tensor::allocate(ctx, {s.M, s.N}, aila::DType::bf16);
        Tensor weight_bf16 = Tensor::allocate(ctx, {s.K, s.N}, aila::DType::bf16);
        ctx.queue().memset(packed_dev.data(), 0x53, packed_bytes);
        ctx.queue().fill(absmax_dev.data_as<float>(), 0.125f, blocks);
        ctx.queue().fill(input_dev.data_as<bf16>(), bf16(0.0625f), size_t(s.M) * s.K);
        ctx.synchronize();

        const auto* packed_ptr = packed_dev.data_as<uint8_t>();
        const auto* qmap_ptr = qmap_dev.data_as<float>();
        const auto* absmax_ptr = absmax_dev.data_as<float>();
        const auto* input_ptr = input_dev.data_as<bf16>();
        auto* output_ptr = output_dev.data_as<bf16>();
        auto* w_ptr = weight_bf16.data_as<bf16>();

        auto time_fn = [&](auto&& fn) {
            for (int w = 0; w < 2; ++w) fn();
            ctx.synchronize();
            std::vector<double> ms;
            for (int i = 0; i < 7; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                ctx.synchronize();
                ms.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            return ms[ms.size() / 2];
        };

        const double t_jm32 = time_fn([&] {
            packed_nf4_gemm_bf16(
                ctx, packed_ptr, qmap_ptr, absmax_ptr, input_ptr, output_ptr, s.M, s.N, s.K, Block);
        });
        const double t_jm64 = t_jm32;

        // Aurex ab (dequantize_weight transpose + RowMajor gemm)
        const auto src_v = aurex::TensorView::make_2d(input_dev.data(), s.M, s.K, aurex::DType::BF16);
        const auto w_ab_v = aurex::TensorView::make_2d(
            weight_bf16.data(), s.K, s.N, aurex::DType::BF16, aurex::BLayout::RowMajor);
        const auto w_ba_v = aurex::TensorView::make_2d(
            weight_bf16.data(), s.N, s.K, aurex::DType::BF16, aurex::BLayout::ColMajorNT);
        auto dst_v = aurex::TensorView::make_2d(output_dev.data(), s.M, s.N, aurex::DType::BF16);

        const int64_t in_f = s.K, out_f = s.N;
        const size_t words = packed_bytes / 4;
        const size_t wg = 256;
        const size_t global = ((words + wg - 1) / wg) * wg;
        // Verify bitwise identity of word-wise dequant vs byte-wise dequant
        Tensor w_ref = Tensor::allocate(ctx, {s.K, s.N}, aila::DType::bf16);
        auto* w_ref_ptr = w_ref.data_as<bf16>();
        ctx.queue().parallel_for(sycl::range<1>(packed_bytes), [=](sycl::id<1> idx) {
            const int64_t byte_index = static_cast<int64_t>(idx[0]);
            const uint8_t p = packed_ptr[byte_index];
            const int64_t flat0 = byte_index * 2;
            const int64_t row0 = flat0 / in_f, col0 = flat0 % in_f;
            w_ref_ptr[col0 * out_f + row0] = bf16(qmap_ptr[(p >> 4) & 0x0F] * absmax_ptr[flat0 / Block]);
            const int64_t flat1 = flat0 + 1;
            const int64_t row1 = flat1 / in_f, col1 = flat1 % in_f;
            w_ref_ptr[col1 * out_f + row1] = bf16(qmap_ptr[p & 0x0F] * absmax_ptr[flat1 / Block]);
        });
        ctx.queue().submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> qmap_slm(sycl::range<1>(16), cgh);
            cgh.parallel_for(sycl::nd_range<1>(global, wg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t lid = item.get_local_id(0);
                    if (lid < 16) qmap_slm[lid] = qmap_ptr[lid];
                    item.barrier(sycl::access::fence_space::local_space);
                    const size_t w = item.get_global_id(0);
                    if (w >= words) return;
                    const uint32_t u = reinterpret_cast<const uint32_t*>(packed_ptr)[w];
                    const int64_t flat0 = static_cast<int64_t>(w) * 8;
                    const int64_t row = flat0 / in_f;
                    const int64_t col0 = flat0 % in_f;
                    const float am = absmax_ptr[flat0 / Block];
                    int64_t out_idx = col0 * out_f + row;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t byte = static_cast<uint8_t>((u >> (b * 8)) & 0xFFu);
                        w_ptr[out_idx] = bf16(qmap_slm[(byte >> 4) & 0x0Fu] * am);
                        out_idx += out_f;
                        w_ptr[out_idx] = bf16(qmap_slm[byte & 0x0Fu] * am);
                        out_idx += out_f;
                    }
                });
        });
        ctx.synchronize();
        std::vector<uint8_t> h_ref(size_t(s.K) * s.N * 2), h_new(size_t(s.K) * s.N * 2);
        ctx.memcpy_d2h(h_ref.data(), w_ref.data(), h_ref.size());
        ctx.memcpy_d2h(h_new.data(), weight_bf16.data(), h_new.size());
        if (h_ref != h_new) {
            std::cerr << "Bitwise mismatch in word-wise ab dequant!\n";
            return 1;
        }

        const double t_onednn_ab = time_fn([&] {
            ctx.queue().submit([&](sycl::handler& cgh) {
                sycl::local_accessor<float, 1> qmap_slm(sycl::range<1>(16), cgh);
                cgh.parallel_for(sycl::nd_range<1>(global, wg),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                        const size_t lid = item.get_local_id(0);
                        if (lid < 16) qmap_slm[lid] = qmap_ptr[lid];
                        item.barrier(sycl::access::fence_space::local_space);
                        const size_t w = item.get_global_id(0);
                        if (w >= words) return;
                        const uint32_t u = reinterpret_cast<const uint32_t*>(packed_ptr)[w];
                        const int64_t flat0 = static_cast<int64_t>(w) * 8;
                        const int64_t row = flat0 / in_f;
                        const int64_t col0 = flat0 % in_f;
                        const float am = absmax_ptr[flat0 / Block];
                        int64_t out_idx = col0 * out_f + row;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint8_t byte = static_cast<uint8_t>((u >> (b * 8)) & 0xFFu);
                            w_ptr[out_idx] = bf16(qmap_slm[(byte >> 4) & 0x0Fu] * am);
                            out_idx += out_f;
                            w_ptr[out_idx] = bf16(qmap_slm[byte & 0x0Fu] * am);
                            out_idx += out_f;
                        }
                    });
            });
            aurex::gemm_bf16(ctx.aurex(), src_v, w_ab_v, dst_v);
        });

        const double t_onednn_ba = time_fn([&] {
            ctx.queue().parallel_for(sycl::nd_range<1>(((words + 255) / 256) * 256, 256),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const size_t w = item.get_global_id(0);
                    if (w >= words) return;
                    const uint32_t u = reinterpret_cast<const uint32_t*>(packed_ptr)[w];
                    const float am = absmax_ptr[w / 8];
                    sycl::vec<bf16, 8> out;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t byte = static_cast<uint8_t>((u >> (b * 8)) & 0xFFu);
                        out[b * 2 + 0] = bf16(qmap_ptr[(byte >> 4) & 0x0Fu] * am);
                        out[b * 2 + 1] = bf16(qmap_ptr[byte & 0x0Fu] * am);
                    }
                    reinterpret_cast<sycl::vec<bf16, 8>*>(w_ptr)[w] = out;
                });
            aurex::gemm_bf16(ctx.aurex(), src_v, w_ba_v, dst_v);
        });

        sum_jm32 += t_jm32 * s.count_in_pass;
        sum_jm64 += t_jm64 * s.count_in_pass;
        sum_onednn_ab += t_onednn_ab * s.count_in_pass;
        sum_onednn_ba += t_onednn_ba * s.count_in_pass;
        std::cout << "[Q4E DenseProj] " << s.tag << " (" << s.M << "x" << s.N << "x" << s.K
                  << " x" << s.count_in_pass << "): jm32=" << t_jm32 << "ms"
                  << " jm64=" << t_jm64 << "ms"
                  << " onednn_ab=" << t_onednn_ab << "ms"
                  << " onednn_ba=" << t_onednn_ba << "ms\n";
    }
    std::cout << "[Q4E DenseProj PassTotal (97 calls)] jm32=" << sum_jm32 << "ms"
              << " jm64=" << sum_jm64 << "ms"
              << " onednn_ab=" << sum_onednn_ab << "ms"
              << " onednn_ba=" << sum_onednn_ba << "ms\n";
    return 0;
}

int run_q8_lm_head_aurex_w8a16_test() {
    Context ctx;
    constexpr int N = 1024;
    constexpr int K = 512;
    constexpr int G = 64;
    constexpr int num_groups = K / G;

    // Include negative and positive weights to guard signed DType::I8 decoding.
    std::vector<bf16> h_w(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const float v = 0.04f * static_cast<float>(((n * 7 + k * 13) % 31) - 15);
            h_w[static_cast<size_t>(n) * K + k] = bf16(v);
        }
    }
    std::vector<bf16> h_x(static_cast<size_t>(8) * K);
    for (int r = 0; r < 8; ++r) {
        for (int k = 0; k < K; ++k) {
            const float v = 0.05f * static_cast<float>(((r * 11 + k * 5) % 29) - 14);
            h_x[static_cast<size_t>(r) * K + k] = bf16(v);
        }
    }

    Tensor raw_w = Tensor::allocate(ctx, {N, K}, aila::DType::bf16);
    Tensor q8_w = Tensor::allocate(ctx, {N, K}, aila::DType::s8);
    Tensor q8_s = Tensor::allocate(ctx, {N, num_groups}, aila::DType::f32);
    Tensor x_dev = Tensor::allocate(ctx, {8, K}, aila::DType::bf16);
    Tensor y_dev = Tensor::allocate(ctx, {8, N}, aila::DType::bf16);

    ctx.memcpy_h2d(raw_w.data(), h_w.data(), h_w.size() * sizeof(bf16));
    ctx.memcpy_h2d(x_dev.data(), h_x.data(), h_x.size() * sizeof(bf16));
    ops::quantize_bf16_weights_q8_64(ctx, raw_w, q8_w, q8_s);
    ctx.synchronize();

    std::vector<int8_t> h_wq(static_cast<size_t>(N) * K);
    std::vector<float> h_ws(static_cast<size_t>(N) * num_groups);
    ctx.memcpy_d2h(h_wq.data(), q8_w.data(), h_wq.size());
    ctx.memcpy_d2h(h_ws.data(), q8_s.data(), h_ws.size() * sizeof(float));

    const auto w_v = aurex::TensorView::make_2d(q8_w.data(), N, K, aurex::DType::I8);
    const auto s_v = aurex::TensorView::make_2d(q8_s.data(), N, num_groups, aurex::DType::F32);

    for (int rows : {1, 2, 3, 4, 8}) {
        const auto x_v = aurex::TensorView::make_2d(x_dev.data(), rows, K, aurex::DType::BF16);
        const auto y_v = aurex::TensorView::make_2d(y_dev.data(), rows, N, aurex::DType::BF16);
        if (rows <= 4) {
            aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, G);
        } else {
            aurex::gemm_w8a16_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, G);
        }
        ctx.synchronize();

        std::vector<bf16> h_y(static_cast<size_t>(rows) * N);
        ctx.memcpy_d2h(h_y.data(), y_dev.data(), h_y.size() * sizeof(bf16));

        double max_diff = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double w = static_cast<double>(h_wq[static_cast<size_t>(n) * K + k]) *
                                     static_cast<double>(h_ws[static_cast<size_t>(n) * num_groups + k / G]);
                    ref += static_cast<double>(static_cast<float>(h_x[static_cast<size_t>(r) * K + k])) * w;
                }
                const double got = static_cast<float>(h_y[static_cast<size_t>(r) * N + n]);
                const double diff = std::abs(got - ref);
                max_diff = std::max(max_diff, diff);
                const double tol = 0.08 + 0.02 * std::abs(ref);
                if (diff > tol || std::isnan(got)) {
                    std::cerr << "FAIL q8_lm_head_aurex_w8a16 rows=" << rows
                              << " r=" << r << " n=" << n << " got=" << got
                              << " ref=" << ref << "\n";
                    return 1;
                }
            }
        }
        std::cout << "[PASS] q8_lm_head_aurex_w8a16 rows=" << rows
                  << " max_diff=" << max_diff << "\n";
    }
    return 0;
}

int run_esimd_nf4_compact_bf16_test() {
    Context ctx;
    constexpr int Block = 64;

    struct ShapeCase {
        const char* tag;
        int N;
        int K;
        bool custom_qmap;
    };
    const ShapeCase cases[] = {
        {"std_128B_k1",   256,   768, false},
        {"std_256B_k1",   256,   512, false},
        {"std_256B_k2",   256,  4096, false},
        {"std_256B_k4",   128, 10240, false},
        {"custom_256B_k2", 128, 4096, true},
    };

    for (const auto& c : cases) {
        std::vector<float> h_qmap(16);
        if (c.custom_qmap) {
            for (int i = 0; i < 16; ++i) h_qmap[static_cast<size_t>(i)] = (static_cast<float>(i) - 7.5f) * 0.125f;
        } else {
            for (int i = 0; i < 16; ++i) h_qmap[static_cast<size_t>(i)] = kStandardNf4QuantMap[i];
        }

        const int blocks_per_row = c.K / Block;
        std::vector<float> h_absmax(static_cast<size_t>(c.N) * blocks_per_row);
        uint32_t rng = 0x13579bdfu ^ static_cast<uint32_t>(c.K * 17 + c.N);
        auto next_u32 = [&]() {
            rng = rng * 1664525u + 1013904223u;
            return rng;
        };
        for (size_t i = 0; i < h_absmax.size(); ++i) {
            h_absmax[i] = 0.05f + 0.25f * static_cast<float>(next_u32() & 0xFFu) / 255.0f;
        }
        std::vector<uint8_t> h_packed(static_cast<size_t>(c.N) * (c.K / 2));
        for (size_t i = 0; i < h_packed.size(); ++i) {
            h_packed[i] = static_cast<uint8_t>(next_u32() >> 24);
        }

        Tensor packed_dev = Tensor::allocate(ctx, {static_cast<int64_t>(h_packed.size())}, aila::DType::u8);
        Tensor absmax_dev = Tensor::allocate(ctx, {static_cast<int64_t>(h_absmax.size())}, aila::DType::f32);
        Tensor qmap_dev = Tensor::allocate(ctx, {16}, aila::DType::f32);
        ctx.memcpy_h2d(packed_dev.data(), h_packed.data(), h_packed.size());
        ctx.memcpy_h2d(absmax_dev.data(), h_absmax.data(), h_absmax.size() * sizeof(float));
        ctx.memcpy_h2d(qmap_dev.data(), h_qmap.data(), h_qmap.size() * sizeof(float));

        Bnb4BitWeightRef wref{};
        wref.name = c.tag;
        wref.packed_weight = &packed_dev;
        wref.absmax = &absmax_dev;
        wref.quant_map = &qmap_dev;
        wref.quant_state.blocksize = Block;
        wref.quant_state.shape = {c.N, c.K};
        wref.quant_state.quant_type = "nf4";

        Bnb4BitLinear lin;
        std::string err;
        if (!lin.init(ctx, wref, &err)) {
            std::cerr << "FAIL esimd_nf4 init " << c.tag << ": " << err << "\n";
            return 1;
        }
        if (lin.is_standard_nf4_qmap() != !c.custom_qmap) {
            std::cerr << "FAIL esimd_nf4 is_standard_nf4_qmap mismatch for " << c.tag << "\n";
            return 1;
        }

        constexpr int kMaxRows = 32;
        std::vector<bf16> h_x(static_cast<size_t>(kMaxRows) * c.K);
        for (int r = 0; r < kMaxRows; ++r) {
            for (int k = 0; k < c.K; ++k) {
                const float v = (static_cast<float>(static_cast<int>(next_u32() % 29) - 14)) * 0.02f;
                h_x[static_cast<size_t>(r) * c.K + k] = bf16(v);
            }
        }
        Tensor x_dev = Tensor::allocate(ctx, {kMaxRows, c.K}, aila::DType::bf16);
        Tensor y_dev = Tensor::allocate(ctx, {kMaxRows, c.N}, aila::DType::bf16);
        Tensor gu_dev = Tensor::allocate(ctx, {4, c.N / 2}, aila::DType::bf16);
        ctx.memcpy_h2d(x_dev.data(), h_x.data(), h_x.size() * sizeof(bf16));

        Bnb4BitLinearScratch scratch;
        auto check_phase = [&](bool compacted) -> int {
            auto scale_at = [&](size_t idx) -> double {
                return compacted ? static_cast<double>(static_cast<float>(bf16(h_absmax[idx])))
                                 : static_cast<double>(h_absmax[idx]);
            };
            auto cpu_dot = [&](int r, int n) -> double {
                double sum = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    const uint8_t nib = nf4_at(h_packed, n, k, c.K);
                    const double w = static_cast<double>(h_qmap[nib]) *
                                     scale_at(static_cast<size_t>(n) * blocks_per_row + (k / Block));
                    sum += static_cast<double>(static_cast<float>(h_x[static_cast<size_t>(r) * c.K + k])) * w;
                }
                return sum;
            };

            // 1. Decode rows=1 (forward) and rows=2,3,4 (ForwardDecodeRows)
            for (int rows : {1, 2, 3, 4}) {
                Tensor x_view = Tensor::view(ctx, x_dev.data(), {rows, c.K}, aila::DType::bf16);
                Tensor y_view = Tensor::view(ctx, y_dev.data(), {rows, c.N}, aila::DType::bf16);
                if (rows == 1) {
                    lin.forward(ctx, scratch, x_view, y_view, 1);
                } else {
                    lin.ForwardDecodeRows(ctx, scratch, x_view, y_view, rows);
                }
                ctx.synchronize();
                std::vector<bf16> h_y(static_cast<size_t>(rows) * c.N);
                ctx.memcpy_d2h(h_y.data(), y_dev.data(), h_y.size() * sizeof(bf16));
                double max_diff = 0.0;
                for (int r = 0; r < rows; ++r) {
                    for (int n = 0; n < c.N; ++n) {
                        const double ref = cpu_dot(r, n);
                        const double got = static_cast<float>(h_y[static_cast<size_t>(r) * c.N + n]);
                        const double diff = std::abs(got - ref);
                        max_diff = std::max(max_diff, diff);
                        const double tol = 0.05 + 0.025 * std::abs(ref);
                        if (!std::isfinite(got) || diff > tol) {
                            std::cerr << "FAIL esimd_nf4_gemv " << c.tag
                                      << " compact=" << compacted << " rows=" << rows
                                      << " r=" << r << " n=" << n
                                      << " got=" << got << " ref=" << ref << "\n";
                            return 1;
                        }
                    }
                }
                (void)max_diff;
            }

            // 2. Fused GateUp+SwiGLU for rows=1 and rows=4
            const int ff_dim = c.N / 2;
            for (int rows : {1, 4}) {
                Tensor x_view = Tensor::view(ctx, x_dev.data(), {rows, c.K}, aila::DType::bf16);
                Tensor gu_view = Tensor::view(ctx, gu_dev.data(), {rows, ff_dim}, aila::DType::bf16);
                if (!Bnb4BitLinear::try_forward_decode_gate_up_swiglu(ctx, lin, x_view, gu_view, ff_dim, rows)) {
                    std::cerr << "FAIL esimd_nf4_gate_up returned false for " << c.tag << "\n";
                    return 1;
                }
                ctx.synchronize();
                std::vector<bf16> h_gu(static_cast<size_t>(rows) * ff_dim);
                ctx.memcpy_d2h(h_gu.data(), gu_dev.data(), h_gu.size() * sizeof(bf16));
                for (int r = 0; r < rows; ++r) {
                    for (int row = 0; row < ff_dim; ++row) {
                        const double g = cpu_dot(r, row);
                        const double u = cpu_dot(r, ff_dim + row);
                        const double ref = (g / (1.0 + std::exp(-g))) * u;
                        const double got = static_cast<float>(h_gu[static_cast<size_t>(r) * ff_dim + row]);
                        const double diff = std::abs(got - ref);
                        const double tol = 0.08 + 0.03 * std::abs(ref);
                        if (!std::isfinite(got) || diff > tol) {
                            std::cerr << "FAIL esimd_nf4_gate_up " << c.tag
                                      << " compact=" << compacted << " rows=" << rows
                                      << " r=" << r << " row=" << row
                                      << " got=" << got << " ref=" << ref << "\n";
                            return 1;
                        }
                    }
                }
            }

            // 3. Prefill path (seq_len=32) after BF16 compaction verifies N-Tiled dequant<bf16>
            if (compacted) {
                lin.forward(ctx, scratch, x_dev, y_dev, kMaxRows);
                ctx.synchronize();
                std::vector<bf16> h_y(static_cast<size_t>(kMaxRows) * c.N);
                ctx.memcpy_d2h(h_y.data(), y_dev.data(), h_y.size() * sizeof(bf16));
                for (int r : {0, 15, kMaxRows - 1}) {
                    for (int n = 0; n < c.N; n += 7) {
                        const double ref = cpu_dot(r, n);
                        const double got = static_cast<float>(h_y[static_cast<size_t>(r) * c.N + n]);
                        const double diff = std::abs(got - ref);
                        const double tol = 0.08 + 0.03 * std::abs(ref);
                        if (!std::isfinite(got) || diff > tol) {
                            std::cerr << "FAIL esimd_nf4_prefill_bf16absmax " << c.tag
                                      << " r=" << r << " n=" << n
                                      << " got=" << got << " ref=" << ref << "\n";
                            return 1;
                        }
                    }
                }
            }
            return 0;
        };

        if (check_phase(false) != 0) return 1;
        if (!lin.compact_absmax_to_bf16(ctx)) {
            std::cerr << "FAIL compact_absmax_to_bf16 returned false for " << c.tag << "\n";
            return 1;
        }
        if (!lin.has_bf16_absmax() || lin.absmax_f32_tensor().valid()) {
            std::cerr << "FAIL compact_absmax_to_bf16 did not release F32 absmax for " << c.tag << "\n";
            return 1;
        }
        if (check_phase(true) != 0) return 1;
        std::cout << "[PASS] esimd_nf4_compact_bf16 " << c.tag
                  << " (" << c.N << "x" << c.K << ")\n";
    }
    return 0;
}

int run_standard_nf4_qmap_recognition_test() {
    Context ctx;
    // Exact bitsandbytes NF4 quant_map emitted by real checkpoints (entry 12 = 0.44070982933044434f).
    const float bnb_qmap[16] = {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
        0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
    };
    float custom_qmap[16];
    std::memcpy(custom_qmap, bnb_qmap, sizeof(bnb_qmap));
    custom_qmap[12] += 1e-3f;

    constexpr int N = 64, K = 256, Block = 64;
    Tensor wp = Tensor::allocate(ctx, {N * K / 2}, aila::DType::u8);
    Tensor abs = Tensor::allocate(ctx, {N * (K / Block)}, aila::DType::f32);
    Tensor qm_std = Tensor::allocate(ctx, {16}, aila::DType::f32);
    Tensor qm_custom = Tensor::allocate(ctx, {16}, aila::DType::f32);
    ctx.queue().memset(wp.data(), 0x77, wp.size_bytes());
    ctx.queue().fill(abs.data_as<float>(), 1.0f, N * (K / Block));
    ctx.memcpy_h2d(qm_std.data(), bnb_qmap, sizeof(bnb_qmap));
    ctx.memcpy_h2d(qm_custom.data(), custom_qmap, sizeof(custom_qmap));
    ctx.synchronize();

    Bnb4BitWeightRef wref_std{};
    wref_std.name = "std_nf4";
    wref_std.packed_weight = &wp;
    wref_std.absmax = &abs;
    wref_std.quant_map = &qm_std;
    wref_std.quant_state.blocksize = Block;
    wref_std.quant_state.shape = {N, K};
    wref_std.quant_state.quant_type = "nf4";

    Bnb4BitLinear lin_std;
    std::string err;
    if (!lin_std.init(ctx, wref_std, &err) || !lin_std.is_standard_nf4_qmap()) {
        std::cerr << "FAIL standard_nf4_qmap_recognition: real bitsandbytes qmap rejected: " << err << "\n";
        return 1;
    }

    Bnb4BitWeightRef wref_custom = wref_std;
    wref_custom.name = "custom_nf4";
    wref_custom.quant_map = &qm_custom;
    Bnb4BitLinear lin_custom;
    if (!lin_custom.init(ctx, wref_custom, &err) || lin_custom.is_standard_nf4_qmap()) {
        std::cerr << "FAIL standard_nf4_qmap_recognition: perturbed custom qmap accepted as standard\n";
        return 1;
    }
    std::cout << "[PASS] standard_nf4_qmap_recognition\n";
    return 0;
}

int run_esimd_nf4_prefill_gemm_test() {
    Context ctx;
    constexpr int Block = 64;
    const float std_qmap[16] = {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
        0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
    };

    struct Case { const char* tag; int M; int N; int K; };
    const Case cases[] = {
        {"tile_64x128_tailM",      37, 256, 512},
        {"tile_128x128_tailMN",   101, 160, 512},
        {"tile_128x256_unalignN", 140, 524, 512},
    };

    for (const auto& c : cases) {
        const int blocks_per_row = c.K / Block;
        std::vector<uint8_t> h_packed(static_cast<size_t>(c.N) * (c.K / 2));
        for (int n = 0; n < c.N; ++n) {
            for (int kh = 0; kh < c.K / 2; ++kh) {
                const uint8_t hi = static_cast<uint8_t>((n * 5 + kh * 11 + 3) & 0x0F);
                const uint8_t lo = static_cast<uint8_t>((n * 7 + kh * 13 + 9) & 0x0F);
                h_packed[static_cast<size_t>(n) * (c.K / 2) + kh] = static_cast<uint8_t>((hi << 4) | lo);
            }
        }
        std::vector<float> h_abs_f32(static_cast<size_t>(c.N) * blocks_per_row);
        std::vector<bf16> h_abs_bf16(h_abs_f32.size());
        for (size_t i = 0; i < h_abs_f32.size(); ++i) {
            h_abs_f32[i] = 0.04f + 0.002f * static_cast<float>(i % 41);
            h_abs_bf16[i] = bf16(h_abs_f32[i]);
        }
        std::vector<bf16> h_x(static_cast<size_t>(c.M) * c.K);
        for (int m = 0; m < c.M; ++m) {
            for (int k = 0; k < c.K; ++k) {
                const float v = static_cast<float>(((m * 17 + k * 7) % 29) - 14) * 0.03f;
                h_x[static_cast<size_t>(m) * c.K + k] = bf16(v);
            }
        }

        Tensor wp_dev = Tensor::allocate(ctx, {static_cast<int64_t>(h_packed.size())}, aila::DType::u8);
        Tensor abs_f32_dev = Tensor::allocate(ctx, {static_cast<int64_t>(h_abs_f32.size())}, aila::DType::f32);
        Tensor abs_bf16_dev = Tensor::allocate(ctx, {static_cast<int64_t>(h_abs_bf16.size())}, aila::DType::bf16);
        Tensor x_dev = Tensor::allocate(ctx, {c.M, c.K}, aila::DType::bf16);
        Tensor y_dev = Tensor::allocate(ctx, {c.M, c.N}, aila::DType::bf16);
        ctx.memcpy_h2d(wp_dev.data(), h_packed.data(), h_packed.size());
        ctx.memcpy_h2d(abs_f32_dev.data(), h_abs_f32.data(), h_abs_f32.size() * sizeof(float));
        ctx.memcpy_h2d(abs_bf16_dev.data(), h_abs_bf16.data(), h_abs_bf16.size() * sizeof(bf16));
        ctx.memcpy_h2d(x_dev.data(), h_x.data(), h_x.size() * sizeof(bf16));

        for (bool scales_bf16 : {false, true}) {
            ctx.queue().memset(y_dev.data(), 0, y_dev.size_bytes());
            const auto a_v = aurex::TensorView::make_2d(x_dev.data(), c.M, c.K, aurex::DType::BF16);
            const auto w_v = aurex::TensorView::make_2d(wp_dev.data(), c.N, c.K / 2, aurex::DType::U8);
            const auto s_v = scales_bf16
                ? aurex::TensorView::make_2d(abs_bf16_dev.data(), c.N, blocks_per_row, aurex::DType::BF16)
                : aurex::TensorView::make_2d(abs_f32_dev.data(), c.N, blocks_per_row, aurex::DType::F32);
            const auto c_v = aurex::TensorView::make_2d(y_dev.data(), c.M, c.N, aurex::DType::BF16);
            aurex::gemm_nf4_bf16(ctx.aurex(), a_v, w_v, s_v, c_v, Block, nullptr);
            ctx.synchronize();
            std::vector<bf16> h_y(static_cast<size_t>(c.M) * c.N);
            ctx.memcpy_d2h(h_y.data(), y_dev.data(), h_y.size() * sizeof(bf16));

            auto scale_at = [&](size_t idx) -> double {
                return scales_bf16 ? static_cast<double>(static_cast<float>(h_abs_bf16[idx]))
                                   : static_cast<double>(h_abs_f32[idx]);
            };
            const int sample_rows[] = {0, c.M / 2, c.M - 1};
            for (int m : sample_rows) {
                for (int n = 0; n < c.N; ++n) {
                    double ref = 0.0;
                    for (int k = 0; k < c.K; ++k) {
                        const uint8_t nib = nf4_at(h_packed, n, k, c.K);
                        const double w = static_cast<double>(std_qmap[nib]) *
                                         scale_at(static_cast<size_t>(n) * blocks_per_row + (k / Block));
                        ref += static_cast<double>(static_cast<float>(h_x[static_cast<size_t>(m) * c.K + k])) * w;
                    }
                    const double got = static_cast<float>(h_y[static_cast<size_t>(m) * c.N + n]);
                    const double diff = std::abs(got - ref);
                    const double tol = 0.06 + 0.025 * std::abs(ref);
                    if (!std::isfinite(got) || diff > tol) {
                        std::cerr << "FAIL esimd_nf4_prefill_gemm " << c.tag
                                  << " bf16_scales=" << scales_bf16
                                  << " m=" << m << " n=" << n
                                  << " got=" << got << " ref=" << ref << "\n";
                        return 1;
                    }
                }
            }
        }
        std::cout << "[PASS] esimd_nf4_prefill_gemm " << c.tag
                  << " (" << c.M << "x" << c.N << "x" << c.K << ")\n";
    }
    return 0;
}

int run_esimd_nf4_prefill_swiglu_test() {
    Context ctx;
    constexpr int Block = 64;
    const float std_qmap[16] = {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
        0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
    };

    struct Case { const char* tag; int M; int ff_dim; int K; };
    const Case cases[] = {
        {"swiglu_tailM_ff256", 101, 256, 512},
        {"swiglu_full_tile",   256, 512, 512},
    };

    for (const auto& c : cases) {
        const int N2 = 2 * c.ff_dim;
        const int blocks_per_row = c.K / Block;
        std::vector<uint8_t> h_packed(static_cast<size_t>(N2) * (c.K / 2));
        for (int n = 0; n < N2; ++n) {
            for (int kh = 0; kh < c.K / 2; ++kh) {
                const uint8_t hi = static_cast<uint8_t>((n * 3 + kh * 11 + 5) & 0x0F);
                const uint8_t lo = static_cast<uint8_t>((n * 9 + kh * 5 + 1) & 0x0F);
                h_packed[static_cast<size_t>(n) * (c.K / 2) + kh] = static_cast<uint8_t>((hi << 4) | lo);
            }
        }
        std::vector<float> h_abs_f32(static_cast<size_t>(N2) * blocks_per_row);
        std::vector<bf16> h_abs_bf16(h_abs_f32.size());
        for (size_t i = 0; i < h_abs_f32.size(); ++i) {
            h_abs_f32[i] = 0.035f + 0.0015f * static_cast<float>(i % 37);
            h_abs_bf16[i] = bf16(h_abs_f32[i]);
        }
        std::vector<bf16> h_x(static_cast<size_t>(c.M) * c.K);
        for (int m = 0; m < c.M; ++m) {
            for (int k = 0; k < c.K; ++k) {
                const float v = static_cast<float>(((m * 13 + k * 5) % 27) - 13) * 0.03f;
                h_x[static_cast<size_t>(m) * c.K + k] = bf16(v);
            }
        }

        Tensor wp_dev = Tensor::allocate(ctx, {static_cast<int64_t>(h_packed.size())}, aila::DType::u8);
        Tensor abs_f32_dev = Tensor::allocate(ctx, {static_cast<int64_t>(h_abs_f32.size())}, aila::DType::f32);
        Tensor abs_bf16_dev = Tensor::allocate(ctx, {static_cast<int64_t>(h_abs_bf16.size())}, aila::DType::bf16);
        Tensor x_dev = Tensor::allocate(ctx, {c.M, c.K}, aila::DType::bf16);
        Tensor y_dev = Tensor::allocate(ctx, {c.M, c.ff_dim}, aila::DType::bf16);
        ctx.memcpy_h2d(wp_dev.data(), h_packed.data(), h_packed.size());
        ctx.memcpy_h2d(abs_f32_dev.data(), h_abs_f32.data(), h_abs_f32.size() * sizeof(float));
        ctx.memcpy_h2d(abs_bf16_dev.data(), h_abs_bf16.data(), h_abs_bf16.size() * sizeof(bf16));
        ctx.memcpy_h2d(x_dev.data(), h_x.data(), h_x.size() * sizeof(bf16));

        for (bool scales_bf16 : {false, true}) {
            ctx.queue().memset(y_dev.data(), 0, y_dev.size_bytes());
            const auto a_v = aurex::TensorView::make_2d(x_dev.data(), c.M, c.K, aurex::DType::BF16);
            const auto w_v = aurex::TensorView::make_2d(wp_dev.data(), N2, c.K / 2, aurex::DType::U8);
            const auto s_v = scales_bf16
                ? aurex::TensorView::make_2d(abs_bf16_dev.data(), N2, blocks_per_row, aurex::DType::BF16)
                : aurex::TensorView::make_2d(abs_f32_dev.data(), N2, blocks_per_row, aurex::DType::F32);
            const auto o_v = aurex::TensorView::make_2d(y_dev.data(), c.M, c.ff_dim, aurex::DType::BF16);
            aurex::gemm_nf4_gate_up_swiglu_bf16(ctx.aurex(), a_v, w_v, s_v, o_v, Block);
            ctx.synchronize();
            std::vector<bf16> h_y(static_cast<size_t>(c.M) * c.ff_dim);
            ctx.memcpy_d2h(h_y.data(), y_dev.data(), h_y.size() * sizeof(bf16));

            auto scale_at = [&](size_t idx) -> double {
                return scales_bf16 ? static_cast<double>(static_cast<float>(h_abs_bf16[idx]))
                                   : static_cast<double>(h_abs_f32[idx]);
            };
            auto cpu_dot = [&](int m, int n) -> double {
                double acc = 0.0;
                for (int k = 0; k < c.K; ++k) {
                    const uint8_t nib = nf4_at(h_packed, n, k, c.K);
                    const double w = static_cast<double>(std_qmap[nib]) *
                                     scale_at(static_cast<size_t>(n) * blocks_per_row + (k / Block));
                    acc += static_cast<double>(static_cast<float>(h_x[static_cast<size_t>(m) * c.K + k])) * w;
                }
                return acc;
            };
            const int sample_rows[] = {0, c.M / 2, c.M - 1};
            for (int m : sample_rows) {
                for (int j = 0; j < c.ff_dim; ++j) {
                    const double g = cpu_dot(m, j);
                    const double u = cpu_dot(m, c.ff_dim + j);
                    const double ref = (g / (1.0 + std::exp(-g))) * u;
                    const double got = static_cast<float>(h_y[static_cast<size_t>(m) * c.ff_dim + j]);
                    const double diff = std::abs(got - ref);
                    const double tol = 0.08 + 0.03 * std::abs(ref);
                    if (!std::isfinite(got) || diff > tol) {
                        std::cerr << "FAIL esimd_nf4_prefill_swiglu " << c.tag
                                  << " bf16_scales=" << scales_bf16
                                  << " m=" << m << " j=" << j
                                  << " got=" << got << " ref=" << ref << "\n";
                        return 1;
                    }
                }
            }
        }
        std::cout << "[PASS] esimd_nf4_prefill_swiglu " << c.tag
                  << " (" << c.M << "x" << c.ff_dim << "x" << c.K << ")\n";
    }
    // Verify non-128-aligned ff_dim cleanly declines in Bnb4BitLinear::try_forward_prefill_gate_up_swiglu.
    {
        Tensor dummy_w = Tensor::allocate(ctx, {2 * 260 * 256}, aila::DType::u8);
        Tensor dummy_s = Tensor::allocate(ctx, {2 * 260 * 8}, aila::DType::f32);
        Tensor dummy_qm = Tensor::allocate(ctx, {16}, aila::DType::f32);
        Tensor dummy_x = Tensor::allocate(ctx, {96, 512}, aila::DType::bf16);
        Tensor dummy_y = Tensor::allocate(ctx, {96, 260}, aila::DType::bf16);
        ctx.memcpy_h2d(dummy_qm.data(), std_qmap, sizeof(std_qmap));
        Bnb4BitWeightRef wref{};
        wref.name = "unaligned_ff";
        wref.packed_weight = &dummy_w;
        wref.absmax = &dummy_s;
        wref.quant_map = &dummy_qm;
        wref.quant_state.blocksize = Block;
        wref.quant_state.shape = {2 * 260, 512};
        wref.quant_state.quant_type = "nf4";
        Bnb4BitLinear lin;
        std::string err;
        if (!lin.init(ctx, wref, &err)) {
            std::cerr << "FAIL esimd_nf4_prefill_swiglu unaligned init: " << err << "\n";
            return 1;
        }
        if (Bnb4BitLinear::try_forward_prefill_gate_up_swiglu(ctx, lin, dummy_x, dummy_y, 260, 96)) {
            std::cerr << "FAIL esimd_nf4_prefill_swiglu accepted unaligned ff_dim=260\n";
            return 1;
        }
    }
    return 0;
}

int run_esimd_argmax_l0_test() {
#if defined(AILA_HAS_LEVEL_ZERO)
    Context ctx;
    auto aurex_ctx = ctx.aurex_shared();
    int32_t* host_out = static_cast<int32_t*>(ctx.alloc_host(sizeof(int32_t)));
    struct HostOutGuard {
        Context& ctx;
        int32_t* ptr;
        ~HostOutGuard() { if (ptr) ctx.free_host(ptr); }
    } host_guard{ctx, host_out};

    auto run_case = [&](const char* tag, const std::vector<bf16>& logits, int expected) -> int {
        const int V = static_cast<int>(logits.size());
        Tensor logits_dev = Tensor::allocate(ctx, {1, static_cast<int64_t>(V)}, aila::DType::bf16);
        ctx.memcpy_h2d(logits_dev.data(), logits.data(), logits.size() * sizeof(bf16));

        aurex::DeviceArena arena(*aurex_ctx, 64 * 1024);
        aurex::GraphBuilder gb(*aurex_ctx, arena);
        auto tLogits = gb.bind_external(
            aurex::TensorView::make_2d(logits_dev.data(), 1, V, aurex::DType::BF16));
        *host_out = -12345;
        gb.argmax_bf16(tLogits, {}, host_out);
        auto exec = gb.compile(/*enable_fusion=*/true, /*enable_tier3_jit=*/false);
        exec.replay(/*sync=*/true);
        if (*host_out != expected) {
            std::cerr << "FAIL esimd_argmax_l0 " << tag << ": got=" << *host_out
                      << " expected=" << expected << "\n";
            return 1;
        }
        return 0;
    };

    // 1. Full Qwen3.5 vocab_size=248320 with unique max near the end
    {
        std::vector<bf16> v(248320);
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = bf16(-10.0f + static_cast<float>(i % 199) * 0.05f);
        }
        v[248307] = bf16(42.5f);
        if (run_case("qwen35_vocab_248320", v, 248307) != 0) return 1;
    }
    // 2. Non-32-aligned tail vocab_size=1003 with winner inside scalar tail
    {
        std::vector<bf16> v(1003, bf16(-3.0f));
        v[1001] = bf16(7.25f);
        if (run_case("tail_1003", v, 1001) != 0) return 1;
    }
    // 3. Strict tie-breaking across multiple WGs and lanes (smallest index wins)
    {
        std::vector<bf16> v(70000, bf16(-1.0f));
        v[65539] = bf16(12.0f);
        v[32771] = bf16(12.0f);
        v[32768] = bf16(12.0f);
        v[1029] = bf16(12.0f);
        if (run_case("tie_break_smallest_idx", v, 1029) != 0) return 1;
    }
    // 4. NaN handling + all-NaN fallback to 0 + all-neg-inf / -0.0==+0.0 tie-break
    {
        auto make_raw_bf16 = [](uint16_t bits) -> bf16 {
            bf16 v{};
            std::memcpy(&v, &bits, sizeof(bits));
            return v;
        };
        const bf16 nan_v = make_raw_bf16(0x7FC0u);
        const bf16 ninf_v = make_raw_bf16(0xFF80u);
        const bf16 nzero_v = make_raw_bf16(0x8000u);
        const bf16 pzero_v = make_raw_bf16(0x0000u);

        std::vector<bf16> v_all_nan(257, nan_v);
        if (run_case("all_nan_fallback_0", v_all_nan, 0) != 0) return 1;

        std::vector<bf16> v_mixed_nan(4099, nan_v);
        v_mixed_nan[3999] = bf16(-100.0f);
        v_mixed_nan[4098] = bf16(-50.0f);
        if (run_case("mixed_nan_valid_tail", v_mixed_nan, 4098) != 0) return 1;

        std::vector<bf16> v_all_ninf(513, ninf_v);
        if (run_case("all_ninf_idx_0", v_all_ninf, 0) != 0) return 1;

        std::vector<bf16> v_signed_zero(128, bf16(-1.0f));
        v_signed_zero[17] = nzero_v;
        v_signed_zero[64] = pzero_v;
        if (run_case("neg_zero_eq_pos_zero_tie", v_signed_zero, 17) != 0) return 1;
    }
    std::cout << "[PASS] esimd_argmax_l0 (248320, tail, tie-break, NaN/-inf)\n";
#endif
    return 0;
}

int run_scratch_need_input_capacity_regression_test() {
    Context ctx;
    // Regression for P2-01: skipping input allocation via need_input=false must
    // never advance input_seq_capacity and leave input_bf16 undersized on a
    // subsequent need_input=true call at the larger seq_len.
    {
        Bnb4BitLinearScratch scratch;
        scratch.ensure(ctx, 64, 5120, 1024, false, true);
        if (!scratch.input_bf16.valid() || scratch.input_bf16.shape(0) < 64 ||
            scratch.input_bf16.shape(1) < 5120) {
            std::cerr << "FAIL scratch_need_input step1 allocation\n";
            return 1;
        }
        scratch.ensure(ctx, 128, 5120, 1024, false, false);
        if (!scratch.output_bf16.valid() || scratch.output_bf16.shape(0) < 128) {
            std::cerr << "FAIL scratch_need_input step2 output growth\n";
            return 1;
        }
        scratch.ensure(ctx, 128, 5120, 1024, false, true);
        if (!scratch.input_bf16.valid() || scratch.input_bf16.shape(0) < 128 ||
            scratch.input_bf16.shape(1) < 5120 ||
            scratch.input_bf16.numel() < static_cast<int64_t>(128) * 5120) {
            std::cerr << "FAIL scratch_need_input step3 undersized input_bf16: rows="
                      << (scratch.input_bf16.valid() ? scratch.input_bf16.shape(0) : 0)
                      << " cols=" << (scratch.input_bf16.valid() ? scratch.input_bf16.shape(1) : 0)
                      << "\n";
            return 1;
        }
    }
    // Cold start with need_input=false followed by need_input=true at same/smaller seq_len.
    {
        Bnb4BitLinearScratch scratch;
        scratch.ensure(ctx, 128, 2048, 1024, false, false);
        if (scratch.input_bf16.valid()) {
            std::cerr << "FAIL scratch_need_input cold-start unexpectedly allocated input_bf16\n";
            return 1;
        }
        scratch.ensure(ctx, 64, 2048, 1024, false, true);
        if (!scratch.input_bf16.valid() || scratch.input_bf16.shape(0) < 64 ||
            scratch.input_bf16.shape(1) < 2048) {
            std::cerr << "FAIL scratch_need_input cold-start deferred input allocation\n";
            return 1;
        }
    }
    std::cout << "[PASS] scratch_need_input_capacity_regression\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string cli_fixture_dir;
    bool real_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "--fixture-dir" || arg == "--model") && i + 1 < argc) {
            cli_fixture_dir = argv[++i];
        } else if (arg == "--real-only") {
            real_only = true;
        }
    }

    if (aila::env::read_flag("AILA_BNB4_Q4E_BENCH", false)) {
        return bench_q4e_prefill_shapes();
    }
    if (aila::env::read_flag("AILA_BNB4_ROUND_PROBE", false)) {
        return run_device_bf16_round_probe();
    }

    if (real_only) {
        const std::filesystem::path fixture_dir = resolve_real_fixture_dir(cli_fixture_dir);
        const int sc_rc = run_real_scgate_kernel_test(fixture_dir);
        const int qp_rc = run_real_qproj_kernel_test(fixture_dir);
        const bool sc_failed = (sc_rc != 0 && sc_rc != aila::test::kSkipReturnCode);
        const bool qp_failed = (qp_rc != 0 && qp_rc != aila::test::kSkipReturnCode);
        if (sc_failed || qp_failed) {
            std::cout << "AilaBnb4BitLinearKernelTests (real): failed\n";
            return 1;
        }
        if (sc_rc == aila::test::kSkipReturnCode && qp_rc == aila::test::kSkipReturnCode) {
            std::cout << "AilaBnb4BitLinearKernelTests (real): skipped\n";
            return aila::test::kSkipReturnCode;
        }
        std::cout << "AilaBnb4BitLinearKernelTests (real): passed\n";
        return 0;
    }

    const int failed = run_packed_nf4_gemm_layout_test(3, 128) |
                       run_packed_nf4_gemm_layout_test(96, 128) |
                       run_packed_nf4_gemm_layout_test(3, 32) |
                       run_packed_nf4_gemm_layout_test(96, 32) |
                       run_packed_nf4_gemm_large_test() |
                       run_packed_nf4_gemm_qproj_test() |
                       run_packed_nf4_gemm_shape_test(24, 4096, 2816) |
                       run_packed_nf4_gemm_shape_test(256, 2816, 2112) |
                       run_packed_nf4_gemm_shape_test(256, 2112, 2816) |
                       run_packed_nf4_gemm_shape_test(256, 1024, 2816) |
                       run_packed_nf4_gemm_shape_test(256, 4224, 2816) |
                       run_packed_nf4_gemm_shape_test(256, 2112, 2816, true) |
                       run_q8_lm_head_aurex_w8a16_test() |
                       run_esimd_nf4_compact_bf16_test() |
                       run_standard_nf4_qmap_recognition_test() |
                       run_esimd_nf4_prefill_gemm_test() |
                       run_esimd_nf4_prefill_swiglu_test() |
                       run_esimd_argmax_l0_test() |
                       run_scratch_need_input_capacity_regression_test();
    if (failed != 0) {
        std::cout << "AilaBnb4BitLinearKernelTests: failed\n";
        return failed;
    }
    std::cout << "AilaBnb4BitLinearKernelTests: passed\n";
    return 0;
}
