#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "ops/Bnb4BitLinear.hpp"
#include "ops/MlxAffineLinear.hpp"
#include "ops/Ops.hpp"
#include "ops/Projection.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using bf16 = sycl::ext::oneapi::bfloat16;
using DataType = aila::DType;
constexpr int kInput = 128, kOutput = 128, kBlock = 64;

void Expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}

struct DrainQueue {
    Context& context;
    ~DrainQueue() { try { context.synchronize(); } catch (...) {} }
};

struct Adapter {
    int rank, offset, rows;
    float scale;
    std::vector<bf16> a, b;
};

Adapter MakeAdapter(int rank, int offset, int rows, float scale, int salt) {
    Adapter result{rank, offset, rows, scale};
    result.a.resize(static_cast<size_t>(rank) * kInput);
    result.b.resize(static_cast<size_t>(rows) * rank);
    for (size_t i = 0; i < result.a.size(); ++i)
        result.a[i] = bf16((static_cast<int>((i * 7 + salt) % 13) - 6) / 16.0f);
    for (size_t i = 0; i < result.b.size(); ++i)
        result.b[i] = bf16((static_cast<int>((i * 3 + salt) % 11) - 5) / 16.0f);
    return result;
}

LoraAttachment Upload(Context& context, const Adapter& adapter) {
    LoraAttachment result;
    result.lora_a = Tensor::allocate(context, {adapter.rank, kInput});
    result.lora_b = Tensor::allocate(context, {adapter.rows, adapter.rank});
    context.memcpy_h2d(result.lora_a.data(), adapter.a.data(), adapter.a.size() * sizeof(bf16));
    context.memcpy_h2d(result.lora_b.data(), adapter.b.data(), adapter.b.size() * sizeof(bf16));
    result.scaling = adapter.scale;
    result.output_offset = adapter.offset;
    result.output_rows = adapter.rows;
    return result;
}

std::vector<bf16> Reference(const std::vector<bf16>& input, int rows,
                            const std::vector<uint8_t>& packed,
                            const std::vector<float>& map,
                            const std::vector<Adapter>& adapters) {
    std::vector<bf16> result(static_cast<size_t>(rows) * kOutput);
    for (int row = 0; row < rows; ++row) {
        for (int out = 0; out < kOutput; ++out) {
            float sum = 0;
            for (int in = 0; in < kInput; ++in) {
                const auto byte = packed[out * (kInput / 2) + in / 2];
                const int code = in % 2 ? byte & 15 : byte >> 4;
                sum += static_cast<float>(input[row * kInput + in]) * map[code];
            }
            result[row * kOutput + out] = bf16(sum);
        }
        for (const auto& adapter : adapters) {
            std::vector<float> intermediate(adapter.rank, 0);
            for (int r = 0; r < adapter.rank; ++r)
                for (int in = 0; in < kInput; ++in)
                    intermediate[r] += static_cast<float>(adapter.a[r * kInput + in]) *
                                       static_cast<float>(input[row * kInput + in]);
            for (int out = 0; out < adapter.rows; ++out) {
                float update = 0;
                for (int r = 0; r < adapter.rank; ++r)
                    update += static_cast<float>(adapter.b[out * adapter.rank + r]) * intermediate[r];
                auto& value = result[row * kOutput + adapter.offset + out];
                value = bf16(static_cast<float>(value) + update * adapter.scale);
            }
        }
    }
    return result;
}

void CheckOutput(Context& context, Tensor& output, const std::vector<bf16>& expected) {
    std::vector<bf16> actual(expected.size());
    context.memcpy_d2h(actual.data(), output.data(), actual.size() * sizeof(bf16));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float value = static_cast<float>(actual[i]);
        const float reference = static_cast<float>(expected[i]);
        // CPU/device BF16 conversion can differ at a tie. Two BF16 ULPs
        // cover the base projection and overlapping adapter additions.
        const float tolerance = 0.002f + 0.016f * std::abs(reference);
        Expect(std::isfinite(value) && std::abs(value - reference) <= tolerance,
               "LoRA output mismatch at " + std::to_string(i) + ": " +
               std::to_string(value) + " vs " + std::to_string(reference));
    }
}

std::vector<bf16> SwigluReference(const std::vector<bf16>& projected, int rows) {
    constexpr int width = kOutput / 2;
    std::vector<bf16> result(static_cast<size_t>(rows) * width);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < width; ++column) {
            const float gate = static_cast<float>(projected[row * kOutput + column]);
            const float up = static_cast<float>(projected[row * kOutput + width + column]);
            result[row * width + column] = bf16(gate / (1.0f + std::exp(-gate)) * up);
        }
    }
    return result;
}

void CheckGateUpAdapters(Context& context, const Bnb4BitWeightRef& weight,
                         const std::vector<uint8_t>& packed, const std::vector<float>& map) {
    constexpr int width = kOutput / 2;
    constexpr int rows = 4;
    Bnb4BitLinear projection;
    Bnb4BitLinearScratch scratch;
    Tensor input = Tensor::allocate(context, {rows, kInput});
    Tensor singleProjection = Tensor::allocate(context, {1, kOutput});
    Tensor singleOutput = Tensor::allocate(context, {1, width});
    Tensor batchProjection = Tensor::allocate(context, {rows, kOutput});
    Tensor batchGate = Tensor::allocate(context, {rows, width});
    Tensor batchUp = Tensor::allocate(context, {rows, width});
    std::vector<bf16> hostInput(static_cast<size_t>(rows) * kInput);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < kInput; ++column) {
            hostInput[row * kInput + column] = bf16((row + 1) * (1 + column % 17) / 128.0f);
        }
    }
    DrainQueue drain{context};
    context.memcpy_h2d(input.data(), hostInput.data(), hostInput.size() * sizeof(bf16));
    std::string error;
    Expect(projection.init(context, weight, &error), "Gate/up fixture initialization failed: " + error);
    auto singleInput = Tensor::view(context, input.data(), {1, kInput}, DataType::bf16);
    // The base-only kernel remains eligible. Adapter cases below must execute
    // the real projection and activation fallback, with an independent scalar
    // oracle that includes the BF16 projection boundary.
    Expect(Bnb4BitLinear::try_forward_decode_gate_up_swiglu(
               context, projection, singleInput, singleOutput, width),
           "An unadapted gate/up projection lost its fused decode path");
    context.synchronize();

    auto makeAdapter = [](int rank, int offset, float scale) {
        Adapter adapter{rank, offset, width, scale};
        adapter.a.resize(static_cast<size_t>(rank) * kInput);
        adapter.b.resize(static_cast<size_t>(width) * rank);
        // Positive A/B with distinct scales gives each adapter a visible
        // signal; omitting it must fail the numerical check, not round away.
        for (size_t i = 0; i < adapter.a.size(); ++i) adapter.a[i] = bf16((1 + i % 5) / 32.0f);
        for (size_t i = 0; i < adapter.b.size(); ++i) adapter.b[i] = bf16((1 + i % 3) / 16.0f);
        return adapter;
    };
    const auto gate = makeAdapter(2, 0, 0.75f);
    const auto up = makeAdapter(3, width, -0.5f);
    struct Case {
        const char* name;
        std::vector<Adapter> adapters;
    };
    const std::vector<Case> cases{{"gate-only", {gate}}, {"up-only", {up}}, {"gate-and-up", {gate, up}}};
    const auto base = SwigluReference(Reference(hostInput, rows, packed, map, {}), rows);
    for (const auto& test : cases) {
        std::vector<LoraAttachment> attachments;
        for (const auto& adapter : test.adapters) attachments.push_back(Upload(context, adapter));
        projection.set_lora(std::move(attachments));
        const auto expected = SwigluReference(Reference(hostInput, rows, packed, map, test.adapters), rows);
        bool visibleAdapter = false;
        for (size_t i = 0; i < expected.size(); ++i) {
            const float value = static_cast<float>(expected[i]);
            visibleAdapter |= std::abs(value - static_cast<float>(base[i])) >
                2.0f * (0.002f + 0.016f * std::abs(value));
        }
        Expect(visibleAdapter, std::string(test.name) + ": fixture adapter has no observable signal");
        Expect(!Bnb4BitLinear::try_forward_decode_gate_up_swiglu(
                   context, projection, singleInput, singleOutput, width),
               std::string(test.name) + ": fused decode bypassed an adapter");
        projection.forward(context, scratch, singleInput, singleProjection, 1);
        ops::fused_gate_up_swiglu(context, singleProjection, singleOutput, width);
        CheckOutput(context, singleOutput, std::vector<bf16>(expected.begin(), expected.begin() + width));

        projection.forward(context, scratch, input, batchProjection, rows);
        ops::split_gate_up(context, batchProjection, batchGate, batchUp, rows, width);
        ops::swiglu(context, batchGate, batchUp, batchGate, rows * width);
        CheckOutput(context, batchGate, expected);
        std::cout << "[PASS] LoRA gate/up " << test.name << " B1=fallback B4=projection rows=" << rows << '\n';
    }
}


template <typename WeightT>
std::vector<bf16> ReferenceDense(const std::vector<bf16>& input, int rows,
                                 const std::vector<WeightT>& weight_out_in,
                                 const std::vector<Adapter>& adapters,
                                 const std::vector<bf16>* bias = nullptr,
                                 bool gelu_tanh = false) {
    std::vector<bf16> result(static_cast<size_t>(rows) * kOutput);
    for (int row = 0; row < rows; ++row) {
        for (int out = 0; out < kOutput; ++out) {
            float sum = 0.0f;
            for (int in = 0; in < kInput; ++in) {
                sum += static_cast<float>(input[static_cast<size_t>(row) * kInput + in]) *
                       static_cast<float>(weight_out_in[static_cast<size_t>(out) * kInput + in]);
            }
            result[static_cast<size_t>(row) * kOutput + out] = bf16(sum);
        }
        for (const auto& adapter : adapters) {
            std::vector<float> inter(static_cast<size_t>(adapter.rank), 0.0f);
            for (int r = 0; r < adapter.rank; ++r) {
                for (int in = 0; in < kInput; ++in) {
                    inter[r] += static_cast<float>(adapter.a[static_cast<size_t>(r) * kInput + in]) *
                                static_cast<float>(input[static_cast<size_t>(row) * kInput + in]);
                }
            }
            for (int out = 0; out < adapter.rows; ++out) {
                float acc = 0.0f;
                for (int r = 0; r < adapter.rank; ++r) {
                    acc += static_cast<float>(adapter.b[static_cast<size_t>(out) * adapter.rank + r]) * inter[r];
                }
                auto& dst = result[static_cast<size_t>(row) * kOutput + adapter.offset + out];
                dst = bf16(static_cast<float>(dst) + acc * adapter.scale);
            }
        }
        if (bias) {
            for (int out = 0; out < kOutput; ++out) {
                float v = static_cast<float>(result[static_cast<size_t>(row) * kOutput + out]) +
                          static_cast<float>((*bias)[out]);
                if (gelu_tanh) {
                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                    const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
                    v = 0.5f * v * (1.0f + std::tanh(inner));
                }
                result[static_cast<size_t>(row) * kOutput + out] = bf16(v);
            }
        }
    }
    return result;
}

void CheckLinearAndProjectionLora(Context& context) {
    DrainQueue drain{context};
    std::vector<bf16> w_host(static_cast<size_t>(kOutput) * kInput);
    for (size_t i = 0; i < w_host.size(); ++i) {
        w_host[i] = bf16((static_cast<int>((i * 5 + 3) % 17) - 8) / 32.0f);
    }
    std::vector<bf16> b_host(kOutput);
    for (int i = 0; i < kOutput; ++i) {
        b_host[i] = bf16((static_cast<int>((i * 3 + 1) % 11) - 5) / 16.0f);
    }

    Tensor w_dev = Tensor::allocate(context, {kOutput, kInput}, DataType::bf16);
    Tensor b_dev = Tensor::allocate(context, {kOutput}, DataType::bf16);
    context.memcpy_h2d(w_dev.data(), w_host.data(), w_host.size() * sizeof(bf16));
    context.memcpy_h2d(b_dev.data(), b_host.data(), b_host.size() * sizeof(bf16));

    Projection proj;
    Expect(proj.InitBf16(context, w_dev, kInput, kOutput, /*preprocessed=*/false, /*prepare_gemv=*/false),
           "BF16 Projection init failed");
    Expect(!proj.HasLora() && proj.SupportsDecodeGraph(), "BF16 Projection baseline state mismatch");

    ProjectionScratch pscratch;
    const std::vector<Adapter> adapters{
        MakeAdapter(4, 0, 64, 0.75f, 2),
        MakeAdapter(3, 64, 64, -0.5f, 5),
    };
    const std::vector<int> shapes{1, 3, 17};
    for (int rows : shapes) {
        std::vector<bf16> x_host(static_cast<size_t>(rows) * kInput);
        for (size_t i = 0; i < x_host.size(); ++i) {
            x_host[i] = bf16((static_cast<int>((i * 7 + rows) % 19) - 9) / 16.0f);
        }
        Tensor x_dev = Tensor::allocate(context, {rows, kInput}, DataType::bf16);
        Tensor y_dev = Tensor::allocate(context, {rows, kOutput}, DataType::bf16);
        Tensor y_clear = Tensor::allocate(context, {rows, kOutput}, DataType::bf16);
        context.memcpy_h2d(x_dev.data(), x_host.data(), x_host.size() * sizeof(bf16));

        // 1. Baseline without LoRA
        proj.ClearLora();
        proj.Forward(context, pscratch, x_dev, y_dev, rows);
        context.synchronize();
        std::vector<bf16> base_out(static_cast<size_t>(rows) * kOutput);
        context.memcpy_d2h(base_out.data(), y_dev.data(), base_out.size() * sizeof(bf16));

        // 2. Attach LoRA via Projection
        std::vector<LoraAttachment> atts;
        for (const auto& a : adapters) atts.push_back(Upload(context, a));
        proj.SetLora(std::move(atts));
        Expect(proj.HasLora() && !proj.SupportsDecodeGraph(), "BF16 Projection LoRA gates failed");
        Expect(!proj.TryForwardSwiGLU(context, x_dev, y_dev, kOutput / 2, rows),
               "BF16 Projection TryForwardSwiGLU must decline when LoRA active");

        if (rows <= 4) {
            proj.ForwardDecodeRows(context, pscratch, x_dev, y_dev, rows);
        } else {
            proj.Forward(context, pscratch, x_dev, y_dev, rows);
        }
        context.synchronize();
        CheckOutput(context, y_dev, ReferenceDense(x_host, rows, w_host, adapters));

        // 3. forward_bias and forward_bias_gelu_tanh (LoRA MUST be applied before GELU!)
        proj.AsBf16()->forward_bias(context, x_dev, b_dev, y_dev, rows);
        context.synchronize();
        CheckOutput(context, y_dev, ReferenceDense(x_host, rows, w_host, adapters, &b_host, false));

        proj.AsBf16()->forward_bias_gelu_tanh(context, x_dev, b_dev, y_dev, rows);
        context.synchronize();
        CheckOutput(context, y_dev, ReferenceDense(x_host, rows, w_host, adapters, &b_host, true));

        // 4. ClearLora restores SupportsDecodeGraph and bitwise baseline output
        proj.ClearLora();
        Expect(!proj.HasLora() && proj.SupportsDecodeGraph(), "ClearLora failed to restore BF16 gates");
        proj.Forward(context, pscratch, x_dev, y_clear, rows);
        context.synchronize();
        std::vector<bf16> after_clear(base_out.size());
        context.memcpy_d2h(after_clear.data(), y_clear.data(), after_clear.size() * sizeof(bf16));
        Expect(after_clear == base_out, "ClearLora output must match baseline bitwise");
    }
    std::cout << "[PASS] Linear & Projection BF16 dynamic LoRA (decode/prefill/bias/bias_gelu_tanh/clear)\n";
}

void CheckMlxAffineLora(Context& context) {
    DrainQueue drain{context};
    constexpr int kGs = 64;
    for (int bits : {4, 8}) {
        const int vals_per_u32 = 32 / bits;
        const int packed_cols = kInput / vals_per_u32;
        const int num_groups = kInput / kGs;
        const uint32_t mask = (1u << bits) - 1u;

        std::vector<uint32_t> packed_host(static_cast<size_t>(kOutput) * packed_cols, 0u);
        std::vector<bf16> scales_host(static_cast<size_t>(kOutput) * num_groups);
        std::vector<bf16> biases_host(static_cast<size_t>(kOutput) * num_groups);
        std::vector<float> dequant_host(static_cast<size_t>(kOutput) * kInput);

        for (int n = 0; n < kOutput; ++n) {
            for (int g = 0; g < num_groups; ++g) {
                const float unit = (bits == 8) ? (1.0f / 256.0f) : (1.0f / 16.0f);
                const float sc = unit * (1.0f + 0.25f * static_cast<float>((n + g) % 5));
                const float bi = -0.25f + 0.0625f * static_cast<float>((n * 3 + g) % 7);
                scales_host[static_cast<size_t>(n) * num_groups + g] = bf16(sc);
                biases_host[static_cast<size_t>(n) * num_groups + g] = bf16(bi);
            }
            for (int k = 0; k < kInput; ++k) {
                const uint32_t q = static_cast<uint32_t>((n * 7 + k * 5 + bits) & mask);
                const int word = k / vals_per_u32;
                const int shift = (k % vals_per_u32) * bits;
                packed_host[static_cast<size_t>(n) * packed_cols + word] |= (q << shift);
                const int g = k / kGs;
                const float sc = static_cast<float>(scales_host[static_cast<size_t>(n) * num_groups + g]);
                const float bi = static_cast<float>(biases_host[static_cast<size_t>(n) * num_groups + g]);
                dequant_host[static_cast<size_t>(n) * kInput + k] = static_cast<float>(q) * sc + bi;
            }
        }

        Tensor p_dev = Tensor::allocate(context, {kOutput, packed_cols}, DataType::u32);
        Tensor s_dev = Tensor::allocate(context, {kOutput, num_groups}, DataType::bf16);
        Tensor b_dev = Tensor::allocate(context, {kOutput, num_groups}, DataType::bf16);
        context.memcpy_h2d(p_dev.data(), packed_host.data(), packed_host.size() * sizeof(uint32_t));
        context.memcpy_h2d(s_dev.data(), scales_host.data(), scales_host.size() * sizeof(bf16));
        context.memcpy_h2d(b_dev.data(), biases_host.data(), biases_host.size() * sizeof(bf16));

        MlxAffineWeightRef ref{};
        ref.name = "mlx-lora-fixture";
        ref.packed_weight = &p_dev;
        ref.scales = &s_dev;
        ref.biases = &b_dev;
        ref.in_features = kInput;
        ref.out_features = kOutput;
        ref.bits = bits;
        ref.group_size = kGs;

        Projection proj;
        std::string err;
        Expect(proj.InitMlxAffine(context, ref, &err), "MLX Projection init failed: " + err);
        Expect(!proj.HasLora() && proj.SupportsDecodeGraph(), "MLX Projection baseline gate mismatch");

        ProjectionScratch pscratch;
        const std::vector<Adapter> adapters{
            MakeAdapter(4, 16, 48, 0.5f, bits),
            MakeAdapter(2, 64, 64, -0.75f, bits + 3),
        };

        for (int rows : {1, 4, 5, 17}) {
            std::vector<bf16> x_host(static_cast<size_t>(rows) * kInput);
            for (size_t i = 0; i < x_host.size(); ++i) {
                x_host[i] = bf16((static_cast<int>((i * 13 + rows) % 21) - 10) / 32.0f);
            }
            Tensor x_dev = Tensor::allocate(context, {rows, kInput}, DataType::bf16);
            Tensor y_base = Tensor::allocate(context, {rows, kOutput}, DataType::bf16);
            Tensor y_lora = Tensor::allocate(context, {rows, kOutput}, DataType::bf16);
            context.memcpy_h2d(x_dev.data(), x_host.data(), x_host.size() * sizeof(bf16));

            // 1. Capture exact base MLX projection output without LoRA.
            proj.ClearLora();
            if (rows <= 4) {
                proj.ForwardDecodeRows(context, pscratch, x_dev, y_base, rows);
            } else {
                proj.Forward(context, pscratch, x_dev, y_base, rows);
            }
            context.synchronize();
            std::vector<bf16> base_out(static_cast<size_t>(rows) * kOutput);
            context.memcpy_d2h(base_out.data(), y_base.data(), base_out.size() * sizeof(bf16));

            // 2. Attach LoRA and verify:
            //    - decode graph & fused SwiGLU fastpaths are gated off;
            //    - untouched slices [0..16) are bitwise identical to base_out;
            //    - touched slices [16..128) match base_out + exact CPU LoRA delta within 2 BF16 ULP.
            std::vector<LoraAttachment> atts;
            for (const auto& a : adapters) atts.push_back(Upload(context, a));
            proj.SetLora(std::move(atts));
            Expect(proj.HasLora() && !proj.SupportsDecodeGraph(), "MLX LoRA must disable decode graph");

            if (rows <= 4) {
                Expect(!MlxAffineLinear::try_forward_decode_gate_up_swiglu(
                           context, *proj.AsMlxAffine(), x_dev, y_lora, kOutput / 2, rows),
                       "MLX fused SwiGLU must decline when LoRA active");
                proj.ForwardDecodeRows(context, pscratch, x_dev, y_lora, rows);
            } else {
                proj.Forward(context, pscratch, x_dev, y_lora, rows);
            }
            context.synchronize();

            std::vector<bf16> expected = base_out;
            for (int row = 0; row < rows; ++row) {
                for (const auto& adapter : adapters) {
                    std::vector<float> inter(static_cast<size_t>(adapter.rank), 0.0f);
                    for (int r = 0; r < adapter.rank; ++r) {
                        for (int in = 0; in < kInput; ++in) {
                            inter[r] += static_cast<float>(adapter.a[static_cast<size_t>(r) * kInput + in]) *
                                        static_cast<float>(x_host[static_cast<size_t>(row) * kInput + in]);
                        }
                    }
                    for (int out = 0; out < adapter.rows; ++out) {
                        float acc = 0.0f;
                        for (int r = 0; r < adapter.rank; ++r) {
                            acc += static_cast<float>(adapter.b[static_cast<size_t>(out) * adapter.rank + r]) * inter[r];
                        }
                        auto& dst = expected[static_cast<size_t>(row) * kOutput + adapter.offset + out];
                        dst = bf16(static_cast<float>(dst) + acc * adapter.scale);
                    }
                }
            }
            CheckOutput(context, y_lora, expected);

            // Verify untouched columns [0..16) match base_out bitwise.
            std::vector<bf16> actual(expected.size());
            context.memcpy_d2h(actual.data(), y_lora.data(), actual.size() * sizeof(bf16));
            for (int row = 0; row < rows; ++row) {
                for (int col = 0; col < 16; ++col) {
                    const size_t idx = static_cast<size_t>(row) * kOutput + col;
                    Expect(actual[idx] == base_out[idx], "MLX LoRA modified untouched output slice");
                }
            }
            (void)dequant_host;
        }

        proj.ClearLora();
        Expect(!proj.HasLora() && proj.SupportsDecodeGraph(), "MLX ClearLora failed to restore gates");
        std::cout << "[PASS] MlxAffineLinear & Projection " << bits << "-bit dynamic LoRA\n";
    }
}

void CheckInPlaceOverlapBnb4Lora(Context& context, const Bnb4BitWeightRef& weight,
                                 const std::vector<uint8_t>& packed,
                                 const std::vector<float>& map) {
    DrainQueue drain{context};
    Bnb4BitLinear projection;
    Bnb4BitLinearScratch scratch;
    std::string error;
    Expect(projection.init(context, weight, &error), "NF4 overlap fixture init failed: " + error);
    const std::vector<Adapter> adapters{MakeAdapter(4, 0, kOutput, 0.5f, 9)};
    std::vector<LoraAttachment> atts;
    for (const auto& a : adapters) atts.push_back(Upload(context, a));
    projection.set_lora(std::move(atts));

    constexpr int rows = 17; // > 1 to hit fused NF4 GEMM non-disjoint path
    std::vector<bf16> x_host(static_cast<size_t>(rows) * kInput);
    for (size_t i = 0; i < x_host.size(); ++i) {
        x_host[i] = bf16((static_cast<int>((i * 9 + 2) % 19) - 9) / 24.0f);
    }
    Tensor shared = Tensor::allocate(context, {rows, kInput}, DataType::bf16);
    context.memcpy_h2d(shared.data(), x_host.data(), x_host.size() * sizeof(bf16));

    // input == output aliases the exact same USM span (!disjoint)!
    projection.forward(context, scratch, shared, shared, rows);
    context.synchronize();
    CheckOutput(context, shared, Reference(x_host, rows, packed, map, adapters));
    std::cout << "[PASS] Bnb4BitLinear in-place overlapping input==output LoRA regression\n";
}

void Run() {
    Context context;
    {
        std::vector<float> map(16), absmax(kInput * kOutput / kBlock, 1.0f);
        std::vector<uint8_t> packed(kInput * kOutput / 2);
        for (int i = 0; i < 16; ++i) map[i] = (i - 7) / 8.0f;
        for (size_t i = 0; i < packed.size(); ++i)
            packed[i] = static_cast<uint8_t>(((i * 7 + 3) % 16) * 16 + (i * 5 + 1) % 16);
        Tensor packedDevice = Tensor::allocate(context, {static_cast<int64_t>(packed.size())}, DataType::u8);
        Tensor mapDevice = Tensor::allocate(context, {16}, DataType::f32);
        Tensor absmaxDevice = Tensor::allocate(context, {static_cast<int64_t>(absmax.size())}, DataType::f32);
        context.memcpy_h2d(packedDevice.data(), packed.data(), packed.size());
        context.memcpy_h2d(mapDevice.data(), map.data(), map.size() * sizeof(float));
        context.memcpy_h2d(absmaxDevice.data(), absmax.data(), absmax.size() * sizeof(float));
        Bnb4BitWeightRef weight;
        weight.name = "lora-lifetime-fixture";
        weight.packed_weight = &packedDevice;
        weight.quant_map = &mapDevice;
        weight.absmax = &absmaxDevice;
        weight.quant_state.quant_type = "nf4";
        weight.quant_state.dtype = "bfloat16";
        weight.quant_state.shape = {kOutput, kInput};
        weight.quant_state.blocksize = kBlock;
        Bnb4BitLinear projection;
        Bnb4BitLinearScratch scratch;
        std::vector<Tensor> inputs, outputs;
        std::vector<std::vector<bf16>> hostInputs;
        const std::vector<int> shapes{1, 3, 17, 5, 33};
        DrainQueue drain{context};
        std::string error;
        Expect(projection.init(context, weight, &error), "NF4 fixture initialization failed: " + error);
        for (int rows : shapes) {
            auto& input = inputs.emplace_back(Tensor::allocate(context, {rows, kInput}));
            outputs.emplace_back(Tensor::allocate(context, {rows, kOutput}));
            auto& host = hostInputs.emplace_back(static_cast<size_t>(rows) * kInput);
            for (size_t i = 0; i < host.size(); ++i)
                host[i] = bf16((static_cast<int>((i * 11 + rows) % 23) - 11) / 32.0f);
            context.memcpy_h2d(input.data(), host.data(), host.size() * sizeof(bf16));
        }
        // Warm base projection shapes before counting the additional LoRA
        // allocation. This also verifies the CPU reference without adapters.
        for (size_t i = 0; i < shapes.size(); ++i) {
            projection.forward(context, scratch, inputs[i], outputs[i], shapes[i]);
            context.synchronize();
            CheckOutput(context, outputs[i], Reference(hostInputs[i], shapes[i], packed, map, {}));
        }
        const std::vector<Adapter> adapters{
            MakeAdapter(3, 5, 47, 0.5f, 1),
            MakeAdapter(7, 32, 65, -0.25f, 4)};
        std::vector<LoraAttachment> attachments;
        for (const auto& adapter : adapters) attachments.push_back(Upload(context, adapter));
        projection.set_lora(std::move(attachments));
        const size_t beforeBytes = context.current_allocated_bytes();
        const size_t beforeCount = context.device_allocation_count();
        size_t capacity = 0;
        std::vector<std::vector<bf16>> expected;
        for (size_t i = 0; i < shapes.size(); ++i) {
            expected.push_back(Reference(hostInputs[i], shapes[i], packed, map, adapters));
            projection.forward(context, scratch, inputs[i], outputs[i], shapes[i]);
            capacity = std::max(capacity, static_cast<size_t>(shapes[i]) * 7);
            // This check occurs before drain. The intermediate must remain
            // owned after forward returns, even if its kernels are unfinished.
            Expect(context.current_allocated_bytes() == beforeBytes + capacity * sizeof(float) &&
                   context.device_allocation_count() == beforeCount + 1,
                   "LoRA intermediate was freed before completion or not reused");
        }
        context.synchronize();
        for (size_t i = 0; i < shapes.size(); ++i) CheckOutput(context, outputs[i], expected[i]);
        const size_t stableBytes = context.current_allocated_bytes();
        const size_t stableCount = context.device_allocation_count();
        // Submit repeated mixed decode/prefill shapes without caller drains.
        // Different ranks and overlapping rows share one in-order intermediate.
        for (int round = 0; round < 12; ++round)
            for (size_t i = shapes.size(); i-- > 0;)
                projection.forward(context, scratch, inputs[i], outputs[i], shapes[i]);
        Expect(context.current_allocated_bytes() == stableBytes &&
               context.device_allocation_count() == stableCount,
               "Steady LoRA execution kept allocating temporaries");
        context.synchronize();
        for (size_t i = 0; i < shapes.size(); ++i) CheckOutput(context, outputs[i], expected[i]);
        CheckGateUpAdapters(context, weight, packed, map);
        CheckInPlaceOverlapBnb4Lora(context, weight, packed, map);
        CheckLinearAndProjectionLora(context);
        CheckMlxAffineLora(context);
    }
    context.synchronize();
    context.release_execution_resources();
    Expect(context.current_allocated_bytes() == 0 && context.device_allocation_count() == 0,
           "LoRA/model execution resources survived destruction");
}
} // namespace

int main(int argc, char** argv) {
    try {
        Expect(argc == 2 && (std::string(argv[1]) == "fused" || std::string(argv[1]) == "dnnl"),
               "Usage: AilaLoraExecutionTests fused|dnnl");
        const char* fused = std::string(argv[1]) == "fused" ? "1" : "0";
#ifdef _WIN32
        Expect(_putenv_s("AILA_BNB4_FUSED_PREFILL", fused) == 0, "Cannot select NF4 prefill fixture");
#else
        Expect(setenv("AILA_BNB4_FUSED_PREFILL", fused, 1) == 0, "Cannot select NF4 prefill fixture");
#endif
        Run();
        std::cout << "LoRA " << argv[1] << " execution: GPU/scalar-reference numerics, gate/up fallback, retained scratch, growth/reuse and teardown passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "LoRA execution failed: " << error.what() << '\n';
        return 1;
    }
}
