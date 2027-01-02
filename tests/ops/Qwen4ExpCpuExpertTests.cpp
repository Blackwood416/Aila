#include "../TestCommon.hpp"
#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "models/qwen4_exp/Qwen4ExpHostArena.hpp"
#include "models/qwen4_exp/Qwen4ExpHotsetPolicy.hpp"
#include "models/qwen4_exp/Qwen4ExpHotExperts.hpp"
#include "ops/moe/MoeExpertOps.hpp"
#include "ops/qwen4_exp/Qwen4ExpCpuExpertOps.hpp"
#include "ops/CpuTilePool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <future>
#include <immintrin.h>
#include <tbb/task_arena.h>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <set>
#include <thread>
#endif

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Test failure: " + msg);
    }
}

struct SyntheticExpertData {
    static constexpr int in_features = ops::cpu::kHiddenDim;             // 2560
    static constexpr int intermediate_size = ops::cpu::kIntermediateDim; // 640
    static constexpr int out_features = ops::cpu::kHiddenDim;            // 2560
    static constexpr int blocksize = ops::cpu::kBlockSize;               // 64
    static constexpr int nested_blocksize = 256;

    const size_t gu_packed_bytes = static_cast<size_t>(2 * intermediate_size) * (in_features / 2); // 1,638,400 B
    const size_t gu_absmax_count = static_cast<size_t>(2 * intermediate_size) * (in_features / blocksize); // 51,200
    const size_t down_packed_bytes = static_cast<size_t>(out_features) * (intermediate_size / 2); // 819,200 B
    const size_t down_absmax_count = static_cast<size_t>(out_features) * (intermediate_size / blocksize); // 25,600

    std::vector<uint8_t> gu_packed;
    std::vector<uint8_t> gu_codes;
    std::vector<float> gu_nested_absmax;
    std::vector<float> gu_nested_qmap;
    std::vector<float> gu_absmax_unnested;

    std::vector<uint8_t> dn_packed;
    std::vector<uint8_t> dn_codes;
    std::vector<float> dn_nested_absmax;
    std::vector<float> dn_nested_qmap;
    std::vector<float> dn_absmax_unnested;

    std::vector<float> qmap;

    ops::MoeExpertSlotHost host_slot_nested{};
    ops::MoeExpertSlotHost host_slot_unnested{};

    explicit SyntheticExpertData(unsigned seed = 1337) {
        gu_packed.resize(gu_packed_bytes);
        gu_codes.resize(gu_absmax_count);
        gu_nested_absmax.assign((gu_absmax_count + nested_blocksize - 1) / nested_blocksize, 0.05f);
        gu_nested_qmap.resize(256);
        gu_absmax_unnested.resize(gu_absmax_count);

        dn_packed.resize(down_packed_bytes);
        dn_codes.resize(down_absmax_count);
        dn_nested_absmax.assign((down_absmax_count + nested_blocksize - 1) / nested_blocksize, 0.04f);
        dn_nested_qmap.resize(256);
        dn_absmax_unnested.resize(down_absmax_count);

        qmap = {
            -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
            -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
            0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
            0.4407079219818115f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
        };

        for (int i = 0; i < 256; ++i) {
            gu_nested_qmap[i] = static_cast<float>(i - 128) / 128.0f;
            dn_nested_qmap[i] = static_cast<float>(i - 128) / 128.0f;
        }

        std::mt19937 rng(seed);
        for (auto& v : gu_packed) v = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& v : gu_codes) v = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& v : dn_packed) v = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& v : dn_codes) v = static_cast<uint8_t>(rng() & 0xFF);

        for (size_t i = 0; i < gu_absmax_count; ++i) {
            float p = gu_nested_qmap[gu_codes[i]] * gu_nested_absmax[i / nested_blocksize];
            gu_absmax_unnested[i] = p + 0.02f;
        }
        for (size_t i = 0; i < down_absmax_count; ++i) {
            float p = dn_nested_qmap[dn_codes[i]] * dn_nested_absmax[i / nested_blocksize];
            dn_absmax_unnested[i] = p + 0.01f;
        }

        // Setup host nested slot
        host_slot_nested.gate_up_packed = gu_packed.data();
        host_slot_nested.down_packed = dn_packed.data();
        host_slot_nested.gate_up_nested.codes = gu_codes.data();
        host_slot_nested.gate_up_nested.nested_absmax = gu_nested_absmax.data();
        host_slot_nested.gate_up_nested.nested_quant_map = gu_nested_qmap.data();
        host_slot_nested.gate_up_nested.offset = 0.02f;
        host_slot_nested.gate_up_nested.blocksize = nested_blocksize;

        host_slot_nested.down_nested.codes = dn_codes.data();
        host_slot_nested.down_nested.nested_absmax = dn_nested_absmax.data();
        host_slot_nested.down_nested.nested_quant_map = dn_nested_qmap.data();
        host_slot_nested.down_nested.offset = 0.01f;
        host_slot_nested.down_nested.blocksize = nested_blocksize;

        // Setup host unnested slot
        host_slot_unnested.gate_up_packed = gu_packed.data();
        host_slot_unnested.down_packed = dn_packed.data();
        host_slot_unnested.gate_up_absmax = gu_absmax_unnested.data();
        host_slot_unnested.down_absmax = dn_absmax_unnested.data();
    }
};

void test_nf4_q8_batch(bool row4 = false, unsigned case_seed = 20261003, bool block64 = false) {
    constexpr int H = ops::cpu::kHiddenDim, I = ops::cpu::kIntermediateDim;
    constexpr int count = ops::cpu::kMaxExpertBatchTasks;
    const bool candidate = row4 || block64;
    const auto approximate = block64 ? ops::cpu::CpuKernelBackend::Nf4Q8Block64Avx2
                            : row4 ? ops::cpu::CpuKernelBackend::Nf4Q8Row4Avx2
                                   : ops::cpu::CpuKernelBackend::Nf4Q8Avx2;
    std::vector<std::unique_ptr<SyntheticExpertData>> experts;
    const int expert_count = candidate ? 10 : 4;
    for (int c = 0; c < expert_count; ++c)
        experts.push_back(std::make_unique<SyntheticExpertData>(1337 + c + (case_seed - 20261003) * 17));
    // Include values where nested scale contraction differs from two-step FP32.
    std::mt19937 rng(case_seed);
    std::uniform_real_distribution<float> scale_dist(0.013f, 0.087f);
    for (auto& expert : experts) {
        for (auto& value : expert->gu_nested_absmax) value = scale_dist(rng);
        for (auto& value : expert->dn_nested_absmax) value = scale_dist(rng);
        auto expand = [](const ops::MoeNestedScaleHost& nested, std::vector<float>& output) {
            for (size_t i = 0; i < output.size(); ++i) {
                volatile float product = nested.nested_quant_map[nested.codes[i]] *
                    nested.nested_absmax[i / nested.blocksize];
                output[i] = product + nested.offset;
            }
        };
        expand(expert->host_slot_nested.gate_up_nested, expert->gu_absmax_unnested);
        expand(expert->host_slot_nested.down_nested, expert->dn_absmax_unnested);
    }
    std::vector<bf16> x(4 * H), h(count * I), expected_h(count * I), flat_h(count * I);
    std::vector<float> output(count * H), expected(count * H), flat_output(count * H), reference(count * H);
    std::vector<bf16> h8_h(count * I), h8_flat_h(count * I);
    std::vector<float> h8_output(count * H), h8_flat_output(count * H);
    std::normal_distribution<float> input_dist(0.0f, 1.0f);
    for (int t = 0; t < 4; ++t) {
        // Include small SwiGLU outputs near BF16 boundaries as well as wider
        // gates. A vector exp substitution can be invisible at ordinary scales.
        constexpr float amplitudes[4] = {0.03125f, 0.125f, 1.0f, 4.0f};
        const float amplitude = candidate ? amplitudes[t] : 1.0f;
        for (int col = 0; col < H; ++col) x[t * H + col] = bf16(amplitude * input_dist(rng));
    }
    ops::cpu::CpuExpertTask tasks[count], flat_tasks[count];
    for (int c = 0; c < count; ++c) {
        const int expert = c % expert_count, token = (c / expert_count) % 4;
        tasks[c] = {experts[expert]->host_slot_nested, token};
        flat_tasks[c] = {experts[expert]->host_slot_unnested, token};
    }
    for (int threads : {1, 4, 12}) {
        tbb::task_arena arena(threads);
        arena.execute([&] {
            ops::cpu::cpu_expert_batch_forward(tasks, count, x.data(), 4, h.data(), output.data(), nullptr, approximate);
            for (int c = 0; c < count; ++c) {
                auto single = tasks[c];
                single.token = 0;
                ops::cpu::cpu_expert_batch_forward(&single, 1, x.data() + tasks[c].token * H, 1,
                    expected_h.data() + c * I, expected.data() + c * H, nullptr, approximate);
            }
            ops::cpu::cpu_expert_batch_forward(flat_tasks, count, x.data(), 4,
                flat_h.data(), flat_output.data(), nullptr, approximate);
            if (candidate) {
                ops::cpu::cpu_expert_batch_forward(tasks, count, x.data(), 4,
                    h8_h.data(), h8_output.data(), nullptr, ops::cpu::CpuKernelBackend::Nf4Q8Avx2);
                ops::cpu::cpu_expert_batch_forward(flat_tasks, count, x.data(), 4,
                    h8_flat_h.data(), h8_flat_output.data(), nullptr, ops::cpu::CpuKernelBackend::Nf4Q8Avx2);
            }
        });
        expect(std::memcmp(h.data(), expected_h.data(), h.size() * sizeof(bf16)) == 0,
            "NF4Q8 mixed-token batch intermediate differs from single-task execution");
        expect(std::memcmp(output.data(), expected.data(), output.size() * sizeof(float)) == 0,
            "NF4Q8 mixed-token batch output differs from single-task execution");
        expect(std::memcmp(h.data(), flat_h.data(), h.size() * sizeof(bf16)) == 0 &&
               std::memcmp(output.data(), flat_output.data(), output.size() * sizeof(float)) == 0,
            "NF4Q8 nested scales differ from expanded two-step scales");
        if (candidate) {
            expect(std::memcmp(h.data(), h8_h.data(), h.size() * sizeof(bf16)) == 0 &&
                   std::memcmp(output.data(), h8_output.data(), output.size() * sizeof(float)) == 0,
                "NF4Q8 candidate nested h/out differs bitwise from H8");
            expect(std::memcmp(flat_h.data(), h8_flat_h.data(), flat_h.size() * sizeof(bf16)) == 0 &&
                   std::memcmp(flat_output.data(), h8_flat_output.data(), flat_output.size() * sizeof(float)) == 0,
                "NF4Q8 candidate flat h/out differs bitwise from H8");
            ops::cpu::CpuExpertPhaseTimings phases;
            arena.execute([&] {
                ops::cpu::cpu_expert_batch_forward(tasks, count, x.data(), 4,
                    expected_h.data(), expected.data(), nullptr, approximate, &phases);
            });
            expect(std::memcmp(h.data(), expected_h.data(), h.size() * sizeof(bf16)) == 0 &&
                   std::memcmp(output.data(), expected.data(), output.size() * sizeof(float)) == 0,
                "NF4Q8 candidate phase instrumentation changes h/out bits");
            expect(phases.gate_up_ns > 0 && phases.quantize_ns > 0 && phases.down_ns > 0,
                "NF4Q8 candidate requested phase instrumentation is empty");
            expect(phases.gate_chunks >= 0 && phases.gate_chunks <= count * (I / 16) &&
                   phases.down_chunks >= 0 && phases.down_chunks <= count * (H / 32),
                "NF4Q8 candidate coarse chunks exceed available tiles");
        }
    }
    // Compare complete nonlinear expert outputs with the existing unquantized
    // activation / FP32-dot backend. A 3% NRMSE budget catches nibble ordering,
    // sign/saturation, and block-scale errors without requiring exact arithmetic.
    tbb::task_arena arena(12);
    arena.execute([&] {
        ops::cpu::cpu_expert_batch_forward(tasks, count, x.data(), 4, expected_h.data(), reference.data(),
            nullptr, ops::cpu::CpuKernelBackend::GpuOrderPreparedAvx2);
    });
    double squared_error = 0.0, squared_reference = 0.0;
    for (size_t i = 0; i < output.size(); ++i) {
        expect(std::isfinite(output[i]) && std::isfinite(reference[i]), "NF4Q8 full-expert output is non-finite");
        const double difference = double(output[i]) - reference[i];
        squared_error += difference * difference;
        squared_reference += double(reference[i]) * reference[i];
    }
    expect(squared_reference > 0.0, "NF4Q8 approximation fixture has no reference signal");
    const double nrmse = std::sqrt(squared_error / squared_reference);
    expect(nrmse < 0.03, "NF4Q8 full-expert NRMSE exceeds 3% synthetic error budget");
    // Exact zero must hold even with non-zero weight scales and prior outputs.
    std::fill(x.begin(), x.end(), bf16(0.0f));
    for (int threads : {1, 4, 12}) {
        std::fill(h.begin(), h.end(), bf16(123.0f));
        std::fill(output.begin(), output.end(), 123.0f);
        tbb::task_arena zero_arena(threads);
        zero_arena.execute([&] {
            ops::cpu::cpu_expert_batch_forward(tasks, count, x.data(), 4, h.data(), output.data(), nullptr, approximate);
            if (candidate) {
                ops::cpu::cpu_expert_batch_forward(tasks, count, x.data(), 4,
                    h8_h.data(), h8_output.data(), nullptr, ops::cpu::CpuKernelBackend::Nf4Q8Avx2);
                ops::cpu::cpu_expert_batch_forward(flat_tasks, count, x.data(), 4,
                    flat_h.data(), flat_output.data(), nullptr, approximate);
            }
        });
        for (auto value : h) expect(static_cast<float>(value) == 0.0f, "NF4Q8 zero activation intermediate is non-zero");
        for (auto value : output) expect(value == 0.0f, "NF4Q8 zero activation output is non-zero");
        if (candidate) {
            expect(std::memcmp(h.data(), h8_h.data(), h.size() * sizeof(bf16)) == 0 &&
                   std::memcmp(output.data(), h8_output.data(), output.size() * sizeof(float)) == 0 &&
                   std::memcmp(h.data(), flat_h.data(), h.size() * sizeof(bf16)) == 0 &&
                   std::memcmp(output.data(), flat_output.data(), output.size() * sizeof(float)) == 0,
                "NF4Q8 candidate zero h/out differs bitwise from H8 or flat scales");
        }
    }
    std::cout << "[PASS] NF4Q8" << (block64 ? " block64 H8-bitwise," : row4 ? " row4 H8-bitwise," : "")
              << " zero, mixed 4-token/max40-task batch, nested/flat scales, 1/4/12 threads, batch/single partition parity, NRMSE="
              << nrmse << " seed=" << case_seed << " (<0.03; full-model teacher KL gate remains separate)\n";
}

// Independent scalar A64 oracle. It decodes each NF4 nibble individually and
// adds eight signed integer products per lane; no packed SIMD dot operations.
int a64_reference_nearest_even(float value) {
    const float magnitude = std::abs(value);
    const int lower = static_cast<int>(std::floor(magnitude));
    const float fraction = magnitude - static_cast<float>(lower);
    const int rounded = lower + (fraction > 0.5f || (fraction == 0.5f && (lower & 1)) ? 1 : 0);
    return value < 0.0f ? -rounded : rounded;
}

bf16 a64_reference_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t rounded = static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    bf16 result;
    std::memcpy(&result, &rounded, sizeof(rounded));
    return result;
}

void a64_reference_quantize(const bf16* input, int columns, std::vector<int8_t>& codes, std::vector<float>& scales) {
    codes.resize(columns); scales.resize(columns / 64);
    for (int begin = 0; begin < columns; begin += 64) {
        float maximum = 0.0f;
        for (int i = 0; i < 64; ++i) maximum = std::max(maximum, std::abs(static_cast<float>(input[begin + i])));
        scales[begin / 64] = maximum / 127.0f;
        const float inverse = maximum > 0.0f ? 127.0f / maximum : 0.0f;
        for (int i = 0; i < 64; ++i) {
            volatile float normalized = static_cast<float>(input[begin + i]) * inverse;
            codes[begin + i] = static_cast<int8_t>(std::clamp(a64_reference_nearest_even(normalized), -127, 127));
        }
    }
}

float a64_reference_dot(const uint8_t* packed, const float* absmax, const ops::MoeNestedScaleHost& nested,
                        int row, int columns, const std::vector<int8_t>& activation,
                        const std::vector<float>& activation_scales, const int8_t* lut, float lut_scale) {
    volatile float lanes[8] = {};
    for (int block = 0; block < columns / 64; ++block) {
        const size_t scale_index = size_t(row) * (columns / 64) + block;
        float scale = absmax ? absmax[scale_index] : 1.0f;
        if (nested.codes) {
            const int bs = nested.blocksize > 0 ? nested.blocksize : 256;
            volatile float product = nested.nested_quant_map[nested.codes[scale_index]] *
                nested.nested_absmax[scale_index / bs];
            scale = product + nested.offset;
        }
        volatile float first_factor = scale * activation_scales[block];
        const float factor = first_factor * lut_scale;
        for (int lane = 0; lane < 8; ++lane) {
            int integer_dot = 0;
            for (int half = 0; half < 2; ++half) {
                for (int j = 0; j < 4; ++j) {
                    const int col = block * 64 + half * 32 + lane * 4 + j;
                    const uint8_t byte = packed[size_t(row) * (columns / 2) + col / 2];
                    const int code = col % 2 == 0 ? byte >> 4 : byte & 15;
                    integer_dot += int(lut[code]) * int(activation[col]);
                }
            }
            expect(std::abs(integer_dot) <= 129032, "A64 integer lane dot exceeds its int32 contract");
            lanes[lane] = std::fma(static_cast<float>(integer_dot), factor, lanes[lane]);
        }
    }
    // Explicit scalar tree matches eight-lane hsum, with each addition rounded.
    volatile float s0 = lanes[0] + lanes[4], s1 = lanes[1] + lanes[5];
    volatile float s2 = lanes[2] + lanes[6], s3 = lanes[3] + lanes[7];
    volatile float even = s0 + s2, odd = s1 + s3;
    return even + odd;
}

void a64_reference_forward(const ops::MoeExpertSlotHost& slot, const bf16* input,
                           const float* quant_map, bf16* h, float* out) {
    constexpr int H = ops::cpu::kHiddenDim, I = ops::cpu::kIntermediateDim;
    float maximum = 0.0f;
    for (int i = 0; i < 16; ++i) maximum = std::max(maximum, std::abs(quant_map[i]));
    const float lut_scale = maximum / 127.0f;
    int8_t lut[16];
    for (int i = 0; i < 16; ++i) {
        volatile float normalized = maximum > 0.0f ? quant_map[i] * (127.0f / maximum) : 0.0f;
        lut[i] = static_cast<int8_t>(a64_reference_nearest_even(normalized));
    }
    std::vector<int8_t> activation;
    std::vector<float> activation_scales;
    a64_reference_quantize(input, H, activation, activation_scales);
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
    for (int row = 0; row < I; ++row) {
        const float gate = a64_reference_dot(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested,
            row, H, activation, activation_scales, lut, lut_scale);
        const float up = a64_reference_dot(slot.gate_up_packed, slot.gate_up_absmax, slot.gate_up_nested,
            row + I, H, activation, activation_scales, lut, lut_scale);
        const float denominator = 1.0f + std::exp(-gate);
        // Scalar division intrinsic prevents test fast-math from substituting
        // an approximate reciprocal; the independent dot oracle stays scalar.
        const float silu = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(gate), _mm_set_ss(denominator)));
        volatile float value = silu * up;
        h[row] = a64_reference_bf16(value);
    }
    a64_reference_quantize(h, I, activation, activation_scales);
    for (int row = 0; row < H; ++row)
        out[row] = a64_reference_dot(slot.down_packed, slot.down_absmax, slot.down_nested,
            row, I, activation, activation_scales, lut, lut_scale);
}

void test_nf4_q8_activation64() {
    std::cout << "[Test] NF4Q8 A64 independent scalar/integer reference...\n";
    constexpr int H = ops::cpu::kHiddenDim, I = ops::cpu::kIntermediateDim;
    constexpr int count = ops::cpu::kMaxExpertBatchTasks;
    constexpr auto backend = ops::cpu::CpuKernelBackend::Nf4Q8Activation64Avx2;
    expect(a64_reference_nearest_even(0.5f) == 0 && a64_reference_nearest_even(-0.5f) == 0 &&
        a64_reference_nearest_even(1.5f) == 2 && a64_reference_nearest_even(-2.5f) == -2 &&
        a64_reference_nearest_even(126.5f) == 126, "A64 oracle nearest-even tie contract");
    for (const auto boundary : {std::pair<float, uint16_t>{1.00390625f, 0x3f80},
                               {1.01171875f, 0x3f82}, {-1.00390625f, 0xbf80}}) {
        const bf16 value = a64_reference_bf16(boundary.first);
        uint16_t bits = 0; std::memcpy(&bits, &value, sizeof(bits));
        expect(bits == boundary.second, "A64 oracle BF16 nearest-even boundary contract");
    }
    SyntheticExpertData expert(7319);
    std::mt19937 rng(20261004);
    std::uniform_real_distribution<float> scale_dist(0.013f, 0.087f);
    std::normal_distribution<float> input_dist(0.0f, 1.0f);
    std::vector<bf16> x(4 * H), reference_h(4 * I), actual_h(count * I), flat_h(count * I);
    std::vector<float> reference_out(4 * H), actual_out(count * H), flat_out(count * H);
    constexpr float tie_values[] = {127.0f, -127.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 126.5f, -126.5f};
    for (int col = 0; col < H; ++col) {
        x[col] = bf16(tie_values[col % 10]);
        x[H + col] = bf16(0.0f);
        x[2 * H + col] = bf16(0.03125f * input_dist(rng));
        x[3 * H + col] = bf16(col % 64 < 32 ? input_dist(rng) : 4.0f * input_dist(rng));
    }
    // Each 64-block has max127 and exact quantization ties. All-positive and
    // all-negative weight rows force worst-case signed maddubs pairs; remaining
    // random rows exercise every NF4 code and lane order.
    for (int block = 0; block < H / 64; ++block) {
        for (int half = 0; half < 2; ++half) {
            for (int j = 0; j < 4; ++j) {
                x[block * 64 + half * 32 + j] = bf16(127.0f);
                x[block * 64 + half * 32 + 4 + j] = bf16(-127.0f);
            }
        }
    }
    std::fill(expert.gu_packed.begin(), expert.gu_packed.begin() + H / 2, uint8_t(0xff));
    std::fill(expert.gu_packed.begin() + H / 2, expert.gu_packed.begin() + H, uint8_t(0x00));
    for (const int bs : {256, 255}) {
        auto prepare = [&](ops::MoeNestedScaleHost& nested, std::vector<float>& scales, std::vector<float>& flat) {
            scales.resize((flat.size() + bs - 1) / bs);
            for (float& value : scales) value = scale_dist(rng);
            nested.nested_absmax = scales.data(); nested.blocksize = bs;
            for (size_t index = 0; index < flat.size(); ++index) {
                volatile float product = nested.nested_quant_map[nested.codes[index]] * scales[index / bs];
                flat[index] = product + nested.offset;
            }
        };
        prepare(expert.host_slot_nested.gate_up_nested, expert.gu_nested_absmax, expert.gu_absmax_unnested);
        prepare(expert.host_slot_nested.down_nested, expert.dn_nested_absmax, expert.dn_absmax_unnested);
        for (int token = 0; token < 4; ++token)
            a64_reference_forward(expert.host_slot_nested, x.data() + token * H, expert.qmap.data(),
                reference_h.data() + token * I, reference_out.data() + token * H);
        for (const int tokens : {1, 2, 3, 4}) {
            ops::cpu::CpuExpertTask tasks[count], flat_tasks[count];
            for (int c = 0; c < count; ++c) {
                tasks[c] = {expert.host_slot_nested, c % tokens};
                flat_tasks[c] = {expert.host_slot_unnested, c % tokens};
            }
            for (const int threads : {1, 4, 12}) {
                tbb::task_arena arena(threads);
                for (const bool shift : {false, true}) for (const bool specialize : {false, true})
                    for (const bool row2 : {false, true}) {
                    arena.execute([&] {
                        ops::cpu::cpu_expert_batch_forward(tasks, count, x.data(), tokens, actual_h.data(),
                            actual_out.data(), expert.qmap.data(), backend, nullptr, shift, specialize, row2);
                        ops::cpu::cpu_expert_batch_forward(flat_tasks, count, x.data(), tokens, flat_h.data(),
                            flat_out.data(), expert.qmap.data(), backend, nullptr, shift, specialize, row2);
                    });
                    for (int c = 0; c < count; ++c) {
                        const int token = c % tokens;
                        expect(std::memcmp(actual_h.data() + c * I, reference_h.data() + token * I, I * sizeof(bf16)) == 0,
                            "A64 BF16 h differs from scalar oracle: bs=" + std::to_string(bs) + " task=" + std::to_string(c));
                        expect(std::memcmp(actual_out.data() + c * H, reference_out.data() + token * H, H * sizeof(float)) == 0,
                            "A64 F32 out differs from scalar oracle: bs=" + std::to_string(bs) + " task=" + std::to_string(c));
                    }
                    expect(std::memcmp(actual_h.data(), flat_h.data(), actual_h.size() * sizeof(bf16)) == 0 &&
                        std::memcmp(actual_out.data(), flat_out.data(), actual_out.size() * sizeof(float)) == 0,
                        "A64 nested/flat scale arithmetic differs bitwise");
                }
            }
        }
        for (int row = 0; row < I; ++row) expect(float(reference_h[I + row]) == 0.0f, "A64 zero reference h nonzero");
        for (int row = 0; row < H; ++row) expect(reference_out[H + row] == 0.0f, "A64 zero reference out nonzero");
    }
    std::cout << "[PASS] A64 all h/out scalar-bitwise, 1..4 tokens/40 tasks, 1/4/12 threads, signed/ties/saturation/zero, bs256/255, shift/specialization/row2 independently on/off.\n";
}

void test_nf4_q8_per_expert_dag() {
    constexpr int H=ops::cpu::kHiddenDim,I=ops::cpu::kIntermediateDim,Guard=11;
    constexpr auto Backend=ops::cpu::CpuKernelBackend::Nf4Q8Activation64Avx2;
    SyntheticExpertData expert0(73011),expert1(73129);
    // A non-power-of-two nested block exercises the generic scale path while
    // expert0 exercises Nested256 and flat entries exercise FlatF32.
    auto prepare_generic=[](ops::MoeNestedScaleHost& nested,std::vector<float>& scales,
                            std::vector<float>& flat) {
        nested.blocksize=255;scales.resize((flat.size()+254)/255);
        for(size_t j=0;j<scales.size();++j)scales[j]=0.021f+float(j%19)*0.0007f;
        nested.nested_absmax=scales.data();
        for(size_t j=0;j<flat.size();++j) {
            volatile float product=nested.nested_quant_map[nested.codes[j]]*scales[j/255];
            flat[j]=product+nested.offset;
        }
    };
    prepare_generic(expert1.host_slot_nested.gate_up_nested,expert1.gu_nested_absmax,expert1.gu_absmax_unnested);
    prepare_generic(expert1.host_slot_nested.down_nested,expert1.dn_nested_absmax,expert1.dn_absmax_unnested);
    std::vector<bf16> x(4*H);
    std::mt19937 rng(20261005);
    for(auto& value:x)value=bf16(float(int(rng()%2049)-1024)/256.0f);
    std::fill_n(x.data()+H,H,bf16(0.0f));
    constexpr float ties[]={127.0f,-127.0f,0.5f,-0.5f,1.5f,-2.5f,126.5f};
    for(int row=0;row<H;++row)x[row]=bf16(ties[row%7]);
    for(int block=0;block<H/64;++block)x[block*64]=bf16(127.0f);
    const auto immutableX=x;
    std::vector<ops::cpu::CpuExpertTask> tasks(40);
    for(int c=0;c<40;++c)tasks[c]={c%3==0?expert0.host_slot_nested:
        c%3==1?expert0.host_slot_unnested:expert1.host_slot_nested,(c*3+1)%4};
    struct Buffers {
        std::vector<bf16> h;
        std::vector<float> out;
        explicit Buffers(int count):h(count*I+2*Guard,bf16(-98.5f)),out(count*H+2*Guard,-9876.5f){}
    };
    auto forward=[&](Buffers& output,int count,bool dag,bool specialize,bool row2,bool shift,
                     const ops::cpu::CpuExpertDagTestHooks* hooks=nullptr,
                     ops::cpu::CpuExpertPhaseTimings* timings=nullptr) {
        ops::cpu::cpu_expert_batch_forward(tasks.data(),count,x.data(),4,output.h.data()+Guard,
            output.out.data()+Guard,nullptr,Backend,timings,shift,specialize,row2,dag,hooks);
    };
    auto matched=[](const Buffers& baseline,const Buffers& candidate) {
        expect(std::memcmp(baseline.h.data(),candidate.h.data(),baseline.h.size()*sizeof(bf16))==0,
            "per-expert DAG changed BF16 h or canaries");
        expect(std::memcmp(baseline.out.data(),candidate.out.data(),baseline.out.size()*sizeof(float))==0,
            "per-expert DAG changed FP32 down or canaries");
    };
    for(int count:{1,3,10,40})for(bool specialize:{false,true})for(bool row2:{false,true})for(bool shift:{false,true}) {
        Buffers baseline(count);
        tbb::task_arena referenceArena(1);
        referenceArena.execute([&] {forward(baseline,count,false,specialize,row2,shift);});
        for(int threads:{1,4,18}) {
            Buffers candidate(count);
            std::atomic<int> active{0};
            ops::cpu::CpuExpertDagTestHooks hooks{-1,&active};
            tbb::task_arena arena(threads);
            arena.execute([&] {forward(candidate,count,true,specialize,row2,shift,&hooks);});
            expect(active.load()==0,"per-expert DAG returned with an active descendant");
            matched(baseline,candidate);
            for(int j=0;j<Guard;++j) {
                expect(float(candidate.h[j])==-98.5f && float(candidate.h[Guard+count*I+j])==-98.5f,
                    "per-expert DAG h canary changed");
                expect(candidate.out[j]==-9876.5f && candidate.out[Guard+count*H+j]==-9876.5f,
                    "per-expert DAG output canary changed");
            }
        }
    }
    // Reentrant batches share immutable input/weights, but no counters, scratch
    // or cancellation context. Inject an asynchronous error in just one batch.
    constexpr int Count=10;
    Buffers expected(Count),good(Count),failed(Count);
    tbb::task_arena referenceArena(1);
    referenceArena.execute([&] {forward(expected,Count,false,true,true,true);});
    std::atomic<int> goodActive{0},failedActive{0};
    ops::cpu::CpuExpertDagTestHooks goodHooks{-1,&goodActive},failureHooks{79,&failedActive};
    auto survivor=std::async(std::launch::async,[&] {
        tbb::task_arena arena(4);arena.execute([&] {forward(good,Count,true,true,true,true,&goodHooks);});
    });
    auto faulted=std::async(std::launch::async,[&] {
        tbb::task_arena arena(4);arena.execute([&] {forward(failed,Count,true,true,true,true,&failureHooks);});
    });
    bool faultObserved=false;
    try {faulted.get();}catch(const std::runtime_error& error) {
        faultObserved=std::string(error.what())=="Injected CPU expert DAG gate failure";
    }
    survivor.get();
    expect(faultObserved,"per-expert DAG did not propagate descendant failure");
    expect(goodActive.load()==0 && failedActive.load()==0,"per-expert DAG exception did not drain descendants");
    matched(expected,good);
    // Reuse the failed call's buffers immediately: no old task may write them.
    tbb::task_arena recoveryArena(18);
    recoveryArena.execute([&] {forward(failed,Count,true,true,true,true,&goodHooks);});
    matched(expected,failed);
    // Serial diagnostic fields retain their original semantics and deliberately
    // select the old path, even when the DAG flag/override requests the candidate.
    ops::cpu::CpuExpertPhaseTimings phases;
    Buffers diagnostic(Count);
    recoveryArena.execute([&] {forward(diagnostic,Count,true,true,true,true,&failureHooks,&phases);});
    matched(expected,diagnostic);
    expect(phases.gate_up_ns>0 && phases.down_ns>0,"DAG diagnostic fallback lost serial phase timings");
    // The opt-in must leave every non-A64 Q8 backend on its original path.
    for(auto backend:{ops::cpu::CpuKernelBackend::Nf4Q8Avx2,
                      ops::cpu::CpuKernelBackend::Nf4Q8Row4Avx2,
                      ops::cpu::CpuKernelBackend::Nf4Q8Block64Avx2}) {
        Buffers baseline(3),candidate(3);
        auto nonA64=[&](Buffers& output,bool dag) {
            ops::cpu::cpu_expert_batch_forward(tasks.data(),3,x.data(),4,output.h.data()+Guard,
                output.out.data()+Guard,nullptr,backend,nullptr,true,true,true,dag,&failureHooks);
        };
        referenceArena.execute([&] {nonA64(baseline,false);});
        recoveryArena.execute([&] {nonA64(candidate,true);});
        matched(baseline,candidate);
    }
    expect(std::memcmp(x.data(),immutableX.data(),x.size()*sizeof(bf16))==0,"per-expert DAG changed shared inputs");
    for (int threads : {1, 4, 18}) {
        ops::cpu::CpuTilePool pool(threads);
        for (int pass = 0; pass < 100; ++pass) {
            std::array<std::atomic<int>, 93> visits{};
            const int tiles = 1 + pass % 93;
            pool.ParallelFor(tiles, [&](int first, int last) {
                for (int tile = first; tile < last; ++tile) ++visits[tile];
            });
            for (int tile = 0; tile < 93; ++tile)
                expect(visits[tile] == int(tile < tiles), "tile pool missed or repeated a tile");
        }
        bool injected = false;
        std::atomic<int> active{0};
        try {
            pool.ParallelFor(93, [&](int first, int last) {
                struct Guard { std::atomic<int>& n; Guard(std::atomic<int>& v) : n(v) { ++n; } ~Guard() { --n; } } guard(active);
                if (first <= 44 && last > 44) throw std::runtime_error("pool test fault");
            });
        } catch (const std::runtime_error& error) { injected = std::string(error.what()) == "pool test fault"; }
        expect(injected && active == 0, "tile pool did not propagate and drain failure");
        for (int count : {1, 3, 10, 40}) {
            Buffers baseline(count), candidate(count);
            referenceArena.execute([&] { forward(baseline, count, false, true, true, true); });
            ops::cpu::CpuTilePoolScope scope(&pool);
            forward(candidate, count, false, true, true, true);
            matched(baseline, candidate);
        }
    }
    std::cout << "[PASS] Persistent tile pool exact coverage, 100 generations, exception drain/reuse, 1/4/18 threads and A64 h/out bits.\n";
    std::cout<<"[PASS] Per-expert A64 DAG old-path h/out bits, flat/nested256/generic255, row2/spec/shift independently on/off, 1/3/10/40 tasks, 1/4/18 threads, canaries, reentrancy, exception drain, immediate reuse and non-A64 fallback.\n";
}

void test_nf4_q8_scale_shift() {
    std::cout << "[Test] NF4Q8 scale shift: explicit on/off BF16/F32 bitwise shadows...\n";
    constexpr int H = ops::cpu::kHiddenDim, I = ops::cpu::kIntermediateDim;
    constexpr int count = ops::cpu::kMaxExpertBatchTasks;
    SyntheticExpertData expert0(2307), expert1(7619);
    SyntheticExpertData* experts[] = {&expert0, &expert1};
    std::mt19937 rng(20261004);
    std::uniform_real_distribution<float> scale_dist(0.013f, 0.087f);
    std::uniform_real_distribution<float> map_dist(-1.0f, 1.0f);
    std::normal_distribution<float> input_dist(0.0f, 1.0f);
    std::vector<bf16> x(4 * H), baseline_h(count * I), shifted_h(count * I), flat_h(count * I);
    std::vector<float> baseline_out(count * H), shifted_out(count * H), flat_out(count * H);
    for (int token = 0; token < 4; ++token) {
        constexpr float amplitudes[4] = {0.03125f, 0.125f, 1.0f, 4.0f};
        for (int col = 0; col < H; ++col) x[token * H + col] = bf16(amplitudes[token] * input_dist(rng));
    }
    // Non-power-of-two, other powers-of-two, and nonpositive metadata (effective
    // default 256). Different gate/down sizes exercise independent slot fields.
    for (const int blocksize : {256, 255, 128, 512, 0, -7}) {
        for (int e = 0; e < 2; ++e) {
            auto& expert = *experts[e];
            const int down_blocksize = e == 0 ? blocksize : 255;
            auto prepare = [&](ops::MoeNestedScaleHost& nested, std::vector<float>& scales,
                               std::vector<float>& map, std::vector<float>& flat, int bs) {
                const size_t effective_bs = bs > 0 ? static_cast<size_t>(bs) : 256;
                scales.resize((flat.size() + effective_bs - 1) / effective_bs);
                for (float& value : scales) value = scale_dist(rng);
                for (float& value : map) value = map_dist(rng);
                nested.nested_absmax = scales.data();
                nested.nested_quant_map = map.data();
                nested.blocksize = bs;
                for (size_t index = 0; index < flat.size(); ++index) {
                    volatile float product = map[nested.codes[index]] * scales[index / effective_bs];
                    flat[index] = product + nested.offset;
                }
            };
            prepare(expert.host_slot_nested.gate_up_nested, expert.gu_nested_absmax,
                    expert.gu_nested_qmap, expert.gu_absmax_unnested, blocksize);
            prepare(expert.host_slot_nested.down_nested, expert.dn_nested_absmax,
                    expert.dn_nested_qmap, expert.dn_absmax_unnested, down_blocksize);
        }
        ops::cpu::CpuExpertTask tasks[count], flat_tasks[count];
        for (int c = 0; c < count; ++c) {
            const int e = c % 2, token = (c / 2) % 4;
            tasks[c] = {experts[e]->host_slot_nested, token};
            flat_tasks[c] = {experts[e]->host_slot_unnested, token};
        }
        for (const auto backend : {ops::cpu::CpuKernelBackend::Nf4Q8Avx2,
                                   ops::cpu::CpuKernelBackend::Nf4Q8Row4Avx2,
                                   ops::cpu::CpuKernelBackend::Nf4Q8Block64Avx2}) {
            tbb::task_arena baseline_arena(1);
            baseline_arena.execute([&] {
                // Omitted bool retains the division path for Executor shadows.
                ops::cpu::cpu_expert_batch_forward(tasks, count, x.data(), 4,
                    baseline_h.data(), baseline_out.data(), nullptr, backend);
            });
            for (const int threads : {1, 4, 12}) {
                tbb::task_arena arena(threads);
                arena.execute([&] {
                    ops::cpu::cpu_expert_batch_forward(tasks, count, x.data(), 4,
                        shifted_h.data(), shifted_out.data(), nullptr, backend, nullptr, true);
                    ops::cpu::cpu_expert_batch_forward(flat_tasks, count, x.data(), 4,
                        flat_h.data(), flat_out.data(), nullptr, backend, nullptr, true);
                });
                const bool matched = std::memcmp(baseline_h.data(), shifted_h.data(), baseline_h.size() * sizeof(bf16)) == 0 &&
                    std::memcmp(baseline_out.data(), shifted_out.data(), baseline_out.size() * sizeof(float)) == 0 &&
                    std::memcmp(baseline_h.data(), flat_h.data(), baseline_h.size() * sizeof(bf16)) == 0 &&
                    std::memcmp(baseline_out.data(), flat_out.data(), baseline_out.size() * sizeof(float)) == 0;
                expect(matched, "NF4Q8 scale shift changes BF16/F32 bits: blocksize=" + std::to_string(blocksize) +
                    " backend=" + std::to_string(static_cast<int>(backend)) + " threads=" + std::to_string(threads));
            }
        }
    }
    std::cout << "[PASS] NF4Q8 scale shift/default division/expanded scales, mixed40 tasks, three Q8 backends, 1/4/12 threads.\n";
}

void test_batch_scale(bool benchmark) {
    constexpr int H = ops::cpu::kHiddenDim, I = ops::cpu::kIntermediateDim;
    std::vector<std::unique_ptr<SyntheticExpertData>> experts;
    for (int c = 0; c < 40; ++c) experts.push_back(std::make_unique<SyntheticExpertData>(1337 + c));
    std::vector<bf16> x(4 * H), expected_h(40 * I), actual_h(40 * I);
    std::vector<float> expected(40 * H), actual(40 * H);
    std::mt19937 rng(20260928);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& value : x) value = bf16(dist(rng));
    ops::cpu::CpuExpertTask tasks[40];
    for (auto backend : {ops::cpu::CpuKernelBackend::TbbAvx2, ops::cpu::CpuKernelBackend::GpuOrderAvx2,
                         ops::cpu::CpuKernelBackend::GpuOrderPreparedAvx2}) {
        const auto reference = backend == ops::cpu::CpuKernelBackend::GpuOrderPreparedAvx2
            ? ops::cpu::CpuKernelBackend::GpuOrderAvx2 : backend;
        for (int count : {1, 4, 10, 40}) {
            const int tokens = count == 40 ? 4 : 1;
            for (int c = 0; c < count; ++c)
                tasks[c] = {c % 2 ? experts[c]->host_slot_nested : experts[c]->host_slot_unnested, c % tokens};
            auto sequential = [&] {
                for (int c = 0; c < count; ++c)
                    ops::cpu::cpu_expert_forward(tasks[c].slot, x.data() + tasks[c].token * H,
                        expected.data() + c * H, 1, expected_h.data() + c * I, nullptr,
                        1.0f, false, H, I, H, 64, reference);
            };
            auto batch = [&] { ops::cpu::cpu_expert_batch_forward(tasks, count, x.data(), tokens,
                actual_h.data(), actual.data(), nullptr, backend); };
            for (int threads : {4, 12}) {
                tbb::task_arena arena(threads);
                arena.execute([&] { sequential(); batch(); });
                expect(std::memcmp(expected_h.data(), actual_h.data(), count * I * sizeof(bf16)) == 0,
                    "batch intermediate differs from per-expert reference");
                expect(std::memcmp(expected.data(), actual.data(), count * H * sizeof(float)) == 0,
                    "batch output differs from per-expert reference");
                if (!benchmark) continue;
                for (int warm = 0; warm < 3; ++warm) arena.execute([&] { sequential(); batch(); });
                for (int rep = 0; rep < 3; ++rep) {
                    std::vector<double> timings[2];
                    for (int sample = 0; sample < 20; ++sample) {
                        for (int step = 0; step < 2; ++step) {
                            const int mode = (sample + step + rep) % 2;
                            const auto begin = std::chrono::steady_clock::now();
                            arena.execute([&] { if (mode) batch(); else sequential(); });
                            timings[mode].push_back(std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - begin).count());
                        }
                    }
                    for (int mode = 0; mode < 2; ++mode) {
                        auto& times = timings[mode];
                        std::sort(times.begin(), times.end());
                        const double median = (times[9] + times[10]) * 0.5;
                        std::cout << std::fixed << std::setprecision(4)
                            << "[CPU scale] backend=" << static_cast<int>(backend) << " tasks=" << count
                            << " tokens=" << tokens << " threads=" << threads << " batch=" << mode
                            << " rep=" << rep << " samples=20 median_ms=" << median
                            << " p10_ms=" << times[1] << " p90_ms=" << times[17]
                            << " per_task_ms=" << median / count << '\n';
                    }
                }
            }
        }
    }
    auto reject = [&](const ops::cpu::CpuExpertTask* list, int count, int tokens) {
        bool caught = false;
        try { ops::cpu::cpu_expert_batch_forward(list, count, x.data(), tokens, actual_h.data(), actual.data()); }
        catch (const std::invalid_argument&) { caught = true; }
        expect(caught, "invalid CPU batch must be rejected before reading/writing buffers");
    };
    reject(tasks, 41, 4); reject(tasks, -1, 4); reject(tasks, 1, 5); reject(nullptr, 1, 1);
    tasks[0].token = 4; reject(tasks, 1, 4);
    ops::cpu::cpu_expert_batch_forward(nullptr, 0, nullptr, 1, nullptr, nullptr);
    std::cout << "[PASS] CPU batch 1/4/10/40 distinct experts, nested/expanded, 4/12 threads, bit-exact\n";
}

void test_nested_rounding_contract() {
    SyntheticExpertData synth;
    std::mt19937 rng(20260928);
    auto vary = [&](std::vector<float>& values, float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        for (auto& value : values) value = dist(rng);
    };
    vary(synth.gu_nested_absmax, 0.013f, 0.087f);
    vary(synth.dn_nested_absmax, 0.017f, 0.093f);
    vary(synth.gu_nested_qmap, -1.0f, 1.0f);
    vary(synth.dn_nested_qmap, -1.0f, 1.0f);
    size_t contraction_differences = 0;
    auto expand = [&](const ops::MoeNestedScaleHost& nested, std::vector<float>& out) {
        for (size_t i = 0; i < out.size(); ++i) {
            const float a = nested.nested_quant_map[nested.codes[i]];
            const float b = nested.nested_absmax[i / nested.blocksize];
            volatile float product = a * b;
            out[i] = product + nested.offset;
            if (out[i] != std::fma(a, b, nested.offset)) ++contraction_differences;
        }
    };
    expand(synth.host_slot_nested.gate_up_nested, synth.gu_absmax_unnested);
    expand(synth.host_slot_nested.down_nested, synth.dn_absmax_unnested);
    expect(contraction_differences > 0, "fixture must distinguish FMA from two-step scales");
    for (int tokens : {1, 4}) {
        std::vector<bf16> x(tokens * synth.in_features), h(tokens * synth.intermediate_size);
        std::vector<bf16> nested_h(h.size()), expanded_h(h.size());
        std::vector<float> nested_out(tokens * synth.out_features), expanded_out(nested_out.size());
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        for (auto& value : x) value = bf16(dist(rng));
        for (auto& value : h) value = bf16(dist(rng));
        for (auto backend : {ops::cpu::CpuKernelBackend::Scalar, ops::cpu::CpuKernelBackend::Avx2,
                             ops::cpu::CpuKernelBackend::TbbAvx2, ops::cpu::CpuKernelBackend::GpuOrderAvx2}) {
            ops::cpu::cpu_expert_gate_up_swiglu(synth.host_slot_nested, x.data(), nested_h.data(), tokens,
                synth.qmap.data(), synth.in_features, synth.intermediate_size, synth.blocksize, backend);
            ops::cpu::cpu_expert_gate_up_swiglu(synth.host_slot_unnested, x.data(), expanded_h.data(), tokens,
                synth.qmap.data(), synth.in_features, synth.intermediate_size, synth.blocksize, backend);
            expect(std::memcmp(nested_h.data(), expanded_h.data(), h.size() * sizeof(bf16)) == 0,
                   "nested gate/up must equal explicitly expanded two-step scales bitwise");
            ops::cpu::cpu_expert_down(synth.host_slot_nested, h.data(), nested_out.data(), tokens, synth.qmap.data(),
                1.0f, false, synth.intermediate_size, synth.out_features, synth.blocksize, backend);
            ops::cpu::cpu_expert_down(synth.host_slot_unnested, h.data(), expanded_out.data(), tokens, synth.qmap.data(),
                1.0f, false, synth.intermediate_size, synth.out_features, synth.blocksize, backend);
            expect(std::memcmp(nested_out.data(), expanded_out.data(), nested_out.size() * sizeof(float)) == 0,
                   "nested down must equal explicitly expanded two-step scales bitwise");
        }
    }
    const auto gpu_order = ops::cpu::CpuKernelBackend::GpuOrderAvx2;
    std::vector<bf16> x(synth.in_features, bf16(0.0f)), h(synth.intermediate_size);
    std::vector<float> out(synth.out_features, 3.0f);
    ops::cpu::cpu_expert_down(synth.host_slot_nested, h.data(), out.data(), 1, nullptr, 0.0f, true,
        synth.intermediate_size, synth.out_features, synth.blocksize, gpu_order);
    expect(out.front() == 3.0f && out.back() == 3.0f, "zero-weight accumulate must be a no-op");
    ops::cpu::cpu_expert_down(synth.host_slot_nested, h.data(), out.data(), 1, nullptr, 0.0f, false,
        synth.intermediate_size, synth.out_features, synth.blocksize, gpu_order);
    expect(std::all_of(out.begin(), out.end(), [](float value) { return value == 0.0f; }), "zero weight must clear output");
    ops::cpu::cpu_expert_forward({}, nullptr, nullptr, 1, nullptr, nullptr, 1.0f, false,
        synth.in_features, synth.intermediate_size, synth.out_features, synth.blocksize, gpu_order);
    bool rejected = false;
    try {
        ops::cpu::cpu_expert_forward(synth.host_slot_nested, x.data(), out.data(), 5, h.data(), nullptr, 1.0f, false,
            synth.in_features, synth.intermediate_size, synth.out_features, synth.blocksize, gpu_order);
    } catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected, "GPU-order path must reject unsupported token capacity before reading buffers");
    std::cout << "[PASS] Two-step nested scales, scalar/AVX2/TBB/GPU-order, m=1/4: bit-exact\n";
}

void test_cpu_self_consistency() {
    std::cout << "\n=== [Test 1] CPU Self-Consistency: Scalar vs AVX2 vs TBB_AVX2 ===\n";
    SyntheticExpertData synth;

    const std::vector<int> test_tokens = {1, 2, 4};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> in_dist(-0.05f, 0.05f);

    for (int tokens : test_tokens) {
        std::vector<bf16> x(tokens * synth.in_features);
        for (auto& v : x) v = bf16(in_dist(rng));

        // 1. Nested scale testing: standard forward (weight=1.0, accumulate=false)
        std::vector<bf16> h_scalar(tokens * synth.intermediate_size);
        std::vector<bf16> h_avx2(tokens * synth.intermediate_size);
        std::vector<bf16> h_tbb(tokens * synth.intermediate_size);

        std::vector<float> out_scalar(tokens * synth.out_features);
        std::vector<float> out_avx2(tokens * synth.out_features);
        std::vector<float> out_tbb(tokens * synth.out_features);

        // Run Scalar
        ops::cpu::cpu_expert_gate_up_swiglu_scalar(
            synth.host_slot_nested, x.data(), h_scalar.data(), tokens, synth.qmap.data());
        ops::cpu::cpu_expert_down_scalar(
            synth.host_slot_nested, h_scalar.data(), out_scalar.data(), tokens, synth.qmap.data());

        // Run AVX2
        ops::cpu::cpu_expert_gate_up_swiglu_avx2(
            synth.host_slot_nested, x.data(), h_avx2.data(), tokens, synth.qmap.data());
        ops::cpu::cpu_expert_down_avx2(
            synth.host_slot_nested, h_avx2.data(), out_avx2.data(), tokens, synth.qmap.data());

        // Run TbbAvx2
        ops::cpu::cpu_expert_gate_up_swiglu_tbb_avx2(
            synth.host_slot_nested, x.data(), h_tbb.data(), tokens, synth.qmap.data());
        ops::cpu::cpu_expert_down_tbb_avx2(
            synth.host_slot_nested, h_tbb.data(), out_tbb.data(), tokens, synth.qmap.data());

        // Compare intermediate h
        float max_diff_h_avx2 = 0.0f;
        float max_diff_h_tbb = 0.0f;
        for (size_t i = 0; i < h_scalar.size(); ++i) {
            float s = static_cast<float>(h_scalar[i]);
            float a = static_cast<float>(h_avx2[i]);
            float t = static_cast<float>(h_tbb[i]);
            max_diff_h_avx2 = std::max(max_diff_h_avx2, std::abs(s - a));
            max_diff_h_tbb = std::max(max_diff_h_tbb, std::abs(s - t));
        }

        // Compare out
        float max_diff_out_avx2 = 0.0f;
        float max_diff_out_tbb = 0.0f;
        for (size_t i = 0; i < out_scalar.size(); ++i) {
            max_diff_out_avx2 = std::max(max_diff_out_avx2, std::abs(out_scalar[i] - out_avx2[i]));
            max_diff_out_tbb = std::max(max_diff_out_tbb, std::abs(out_scalar[i] - out_tbb[i]));
        }

        std::cout << "  [Nested m=" << tokens << "] Intermediate h max_diff: AVX2="
                  << max_diff_h_avx2 << ", TBB=" << max_diff_h_tbb << "\n";
        std::cout << "  [Nested m=" << tokens << "] Output out max_diff: AVX2="
                  << max_diff_out_avx2 << ", TBB=" << max_diff_out_tbb << "\n";

        expect(max_diff_h_avx2 < 5e-4f, "AVX2 h diff exceeded threshold");
        expect(max_diff_h_tbb < 5e-4f, "TBB h diff exceeded threshold");
        expect(max_diff_out_avx2 < 5e-4f, "AVX2 out diff exceeded threshold");
        expect(max_diff_out_tbb < 5e-4f, "TBB out diff exceeded threshold");

        // 2. Nested scale testing: weighted accumulate (weight=0.42, accumulate=true)
        std::vector<float> acc_scalar(tokens * synth.out_features, 1.25f);
        std::vector<float> acc_avx2(tokens * synth.out_features, 1.25f);
        std::vector<float> acc_tbb(tokens * synth.out_features, 1.25f);
        ops::cpu::cpu_expert_down_scalar(
            synth.host_slot_nested, h_scalar.data(), acc_scalar.data(), tokens, synth.qmap.data(),
            0.42f, true);
        ops::cpu::cpu_expert_down_avx2(
            synth.host_slot_nested, h_avx2.data(), acc_avx2.data(), tokens, synth.qmap.data(),
            0.42f, true);
        ops::cpu::cpu_expert_down_tbb_avx2(
            synth.host_slot_nested, h_tbb.data(), acc_tbb.data(), tokens, synth.qmap.data(),
            0.42f, true);

        float max_diff_acc_avx2 = 0.0f;
        float max_diff_acc_tbb = 0.0f;
        for (size_t i = 0; i < acc_scalar.size(); ++i) {
            max_diff_acc_avx2 = std::max(max_diff_acc_avx2, std::abs(acc_scalar[i] - acc_avx2[i]));
            max_diff_acc_tbb = std::max(max_diff_acc_tbb, std::abs(acc_scalar[i] - acc_tbb[i]));
        }
        std::cout << "  [Nested m=" << tokens << "] Accumulate(0.42) out max_diff: AVX2="
                  << max_diff_acc_avx2 << ", TBB=" << max_diff_acc_tbb << "\n";
        expect(max_diff_acc_avx2 < 5e-4f, "AVX2 accumulate out diff exceeded threshold");
        expect(max_diff_acc_tbb < 5e-4f, "TBB accumulate out diff exceeded threshold");

        // 3. Zero weight testing
        std::vector<float> zero_scalar(tokens * synth.out_features, 9.9f);
        std::vector<float> zero_tbb(tokens * synth.out_features, 9.9f);
        ops::cpu::cpu_expert_down_scalar(
            synth.host_slot_nested, h_scalar.data(), zero_scalar.data(), tokens, synth.qmap.data(),
            0.0f, false);
        ops::cpu::cpu_expert_down_tbb_avx2(
            synth.host_slot_nested, h_tbb.data(), zero_tbb.data(), tokens, synth.qmap.data(),
            0.0f, false);
        for (size_t i = 0; i < zero_scalar.size(); ++i) {
            expect(zero_scalar[i] == 0.0f, "Scalar weight=0 should zero output");
            expect(zero_tbb[i] == 0.0f, "TBB weight=0 should zero output");
        }

        // 4. Unnested scale testing
        std::vector<bf16> h_un_scalar(tokens * synth.intermediate_size);
        std::vector<bf16> h_un_tbb(tokens * synth.intermediate_size);
        std::vector<float> out_un_scalar(tokens * synth.out_features);
        std::vector<float> out_un_tbb(tokens * synth.out_features);

        ops::cpu::cpu_expert_gate_up_swiglu_scalar(
            synth.host_slot_unnested, x.data(), h_un_scalar.data(), tokens, synth.qmap.data());
        ops::cpu::cpu_expert_down_scalar(
            synth.host_slot_unnested, h_un_scalar.data(), out_un_scalar.data(), tokens, synth.qmap.data());

        ops::cpu::cpu_expert_gate_up_swiglu_tbb_avx2(
            synth.host_slot_unnested, x.data(), h_un_tbb.data(), tokens, synth.qmap.data());
        ops::cpu::cpu_expert_down_tbb_avx2(
            synth.host_slot_unnested, h_un_tbb.data(), out_un_tbb.data(), tokens, synth.qmap.data());

        float max_diff_un_h = 0.0f;
        for (size_t i = 0; i < h_un_scalar.size(); ++i) {
            max_diff_un_h = std::max(max_diff_un_h, std::abs(static_cast<float>(h_un_scalar[i]) - static_cast<float>(h_un_tbb[i])));
        }
        float max_diff_un_out = 0.0f;
        for (size_t i = 0; i < out_un_scalar.size(); ++i) {
            max_diff_un_out = std::max(max_diff_un_out, std::abs(out_un_scalar[i] - out_un_tbb[i]));
        }
        expect(max_diff_un_h < 5e-4f, "Unnested TBB h diff exceeded threshold");
        expect(max_diff_un_out < 5e-4f, "Unnested TBB out diff exceeded threshold");

        // Verify cpu_expert_forward matches direct gate_up + down
        std::vector<float> out_fwd(tokens * synth.out_features);
        ops::cpu::cpu_expert_forward(
            synth.host_slot_nested, x.data(), out_fwd.data(), tokens, nullptr,
            synth.qmap.data(), 1.0f, false, synth.in_features, synth.intermediate_size,
            synth.out_features, synth.blocksize, ops::cpu::CpuKernelBackend::TbbAvx2);

        float max_diff_fwd = 0.0f;
        for (size_t i = 0; i < out_fwd.size(); ++i) {
            max_diff_fwd = std::max(max_diff_fwd, std::abs(out_tbb[i] - out_fwd[i]));
        }
        expect(max_diff_fwd < 1e-6f, "cpu_expert_forward mismatch with separate calls");
    }
    std::cout << "  => PASSED: CPU Self-Consistency tests.\n";
}

void test_cpu_gpu_equivalence(Context& ctx) {
    std::cout << "\n=== [Test 2] CPU vs GPU Equivalence (Assert max_diff < 1e-3) ===\n";
    SyntheticExpertData synth;

    // Allocate GPU buffers for expert weights
    Tensor gu_packed_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.gu_packed_bytes)}, aila::DType::u8);
    Tensor gu_codes_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.gu_absmax_count)}, aila::DType::u8);
    Tensor gu_nested_absmax_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.gu_nested_absmax.size())}, aila::DType::f32);
    Tensor gu_nested_qmap_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.gu_nested_qmap.size())}, aila::DType::f32);
    Tensor gu_absmax_unnested_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.gu_absmax_unnested.size())}, aila::DType::f32);

    Tensor dn_packed_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.down_packed_bytes)}, aila::DType::u8);
    Tensor dn_codes_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.dn_codes.size())}, aila::DType::u8);
    Tensor dn_nested_absmax_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.dn_nested_absmax.size())}, aila::DType::f32);
    Tensor dn_nested_qmap_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.dn_nested_qmap.size())}, aila::DType::f32);
    Tensor dn_absmax_unnested_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.dn_absmax_unnested.size())}, aila::DType::f32);

    Tensor qmap_dev = Tensor::allocate(ctx, {static_cast<int64_t>(synth.qmap.size())}, aila::DType::f32);

    ctx.memcpy_h2d(gu_packed_dev.data(), synth.gu_packed.data(), synth.gu_packed_bytes);
    ctx.memcpy_h2d(gu_codes_dev.data(), synth.gu_codes.data(), synth.gu_absmax_count);
    ctx.memcpy_h2d(gu_nested_absmax_dev.data(), synth.gu_nested_absmax.data(), synth.gu_nested_absmax.size() * sizeof(float));
    ctx.memcpy_h2d(gu_nested_qmap_dev.data(), synth.gu_nested_qmap.data(), synth.gu_nested_qmap.size() * sizeof(float));
    ctx.memcpy_h2d(gu_absmax_unnested_dev.data(), synth.gu_absmax_unnested.data(), synth.gu_absmax_unnested.size() * sizeof(float));

    ctx.memcpy_h2d(dn_packed_dev.data(), synth.dn_packed.data(), synth.down_packed_bytes);
    ctx.memcpy_h2d(dn_codes_dev.data(), synth.dn_codes.data(), synth.dn_codes.size());
    ctx.memcpy_h2d(dn_nested_absmax_dev.data(), synth.dn_nested_absmax.data(), synth.dn_nested_absmax.size() * sizeof(float));
    ctx.memcpy_h2d(dn_nested_qmap_dev.data(), synth.dn_nested_qmap.data(), synth.dn_nested_qmap.size() * sizeof(float));
    ctx.memcpy_h2d(dn_absmax_unnested_dev.data(), synth.dn_absmax_unnested.data(), synth.dn_absmax_unnested.size() * sizeof(float));

    ctx.memcpy_h2d(qmap_dev.data(), synth.qmap.data(), synth.qmap.size() * sizeof(float));

    ops::MoeExpertSlotDev dev_slot{};
    dev_slot.gate_up_packed = static_cast<const uint8_t*>(gu_packed_dev.data());
    dev_slot.down_packed = static_cast<const uint8_t*>(dn_packed_dev.data());

    dev_slot.gate_up_nested.codes = static_cast<const uint8_t*>(gu_codes_dev.data());
    dev_slot.gate_up_nested.nested_absmax = static_cast<const float*>(gu_nested_absmax_dev.data());
    dev_slot.gate_up_nested.nested_quant_map = static_cast<const float*>(gu_nested_qmap_dev.data());
    dev_slot.gate_up_nested.offset = 0.02f;
    dev_slot.gate_up_nested.blocksize = synth.nested_blocksize;

    dev_slot.down_nested.codes = static_cast<const uint8_t*>(dn_codes_dev.data());
    dev_slot.down_nested.nested_absmax = static_cast<const float*>(dn_nested_absmax_dev.data());
    dev_slot.down_nested.nested_quant_map = static_cast<const float*>(dn_nested_qmap_dev.data());
    dev_slot.down_nested.offset = 0.01f;
    dev_slot.down_nested.blocksize = synth.nested_blocksize;

    ops::MoeExpertSlotDev dev_slot_unnested{};
    dev_slot_unnested.gate_up_packed = static_cast<const uint8_t*>(gu_packed_dev.data());
    dev_slot_unnested.down_packed = static_cast<const uint8_t*>(dn_packed_dev.data());
    dev_slot_unnested.gate_up_absmax = static_cast<const float*>(gu_absmax_unnested_dev.data());
    dev_slot_unnested.down_absmax = static_cast<const float*>(dn_absmax_unnested_dev.data());

    const std::vector<int> test_batches = {1, 2, 3, 4};
    std::mt19937 rng(999);
    // Typical normalized LLM hidden state distribution
    std::uniform_real_distribution<float> in_dist(-0.03f, 0.03f);

    for (int m : test_batches) {
        std::vector<bf16> x_host(m * synth.in_features);
        for (auto& v : x_host) v = bf16(in_dist(rng));

        Tensor x_dev = Tensor::allocate(ctx, {m, synth.in_features}, aila::DType::bf16);
        Tensor h_dev = Tensor::allocate(ctx, {m, synth.intermediate_size}, aila::DType::bf16);
        Tensor out_dev = Tensor::allocate(ctx, {m, synth.out_features}, aila::DType::f32);
        ctx.memcpy_h2d(x_dev.data(), x_host.data(), x_host.size() * sizeof(bf16));

        // 1. GPU Computation (nested, unweighted)
        std::vector<float> gpu_out_host(m * synth.out_features);
        std::vector<bf16> gpu_h_host(m * synth.intermediate_size);

        for (int t = 0; t < m; ++t) {
            const auto* x_t = static_cast<const bf16*>(x_dev.data()) + t * synth.in_features;
            auto* h_t = static_cast<bf16*>(h_dev.data()) + t * synth.intermediate_size;
            auto* out_f32_t = static_cast<float*>(out_dev.data()) + t * synth.out_features;

            // Zero out acc buffer
            std::vector<float> zero_buf(synth.out_features, 0.0f);
            ctx.memcpy_h2d(out_f32_t, zero_buf.data(), synth.out_features * sizeof(float));

            ops::moe_decode_gate_up_swiglu_grouped(
                ctx, &dev_slot, static_cast<const float*>(qmap_dev.data()),
                x_t, h_t, 1, synth.in_features, synth.intermediate_size, synth.blocksize);

            const float weight = 1.0f;
            ops::moe_decode_down_weighted_accumulate(
                ctx, &dev_slot, static_cast<const float*>(qmap_dev.data()),
                &weight, h_t, out_f32_t, nullptr, 1, synth.intermediate_size, synth.out_features, synth.blocksize);
        }
        ctx.synchronize();

        ctx.memcpy_d2h(gpu_h_host.data(), h_dev.data(), gpu_h_host.size() * sizeof(bf16));
        ctx.memcpy_d2h(gpu_out_host.data(), out_dev.data(), gpu_out_host.size() * sizeof(float));

        // 2. CPU Computation (testing TbbAvx2)
        std::vector<bf16> cpu_h_host(m * synth.intermediate_size);
        std::vector<float> cpu_out_host(m * synth.out_features);

        ops::cpu::cpu_expert_gate_up_swiglu_tbb_avx2(
            synth.host_slot_nested, x_host.data(), cpu_h_host.data(), m, synth.qmap.data(),
            synth.in_features, synth.intermediate_size, synth.blocksize);
        ops::cpu::cpu_expert_down_tbb_avx2(
            synth.host_slot_nested, cpu_h_host.data(), cpu_out_host.data(), m, synth.qmap.data(),
            1.0f, false, synth.intermediate_size, synth.out_features, synth.blocksize);

        // 3. Precision Verification
        float max_diff_h = 0.0f;
        for (size_t i = 0; i < cpu_h_host.size(); ++i) {
            float g = static_cast<float>(gpu_h_host[i]);
            float c = static_cast<float>(cpu_h_host[i]);
            max_diff_h = std::max(max_diff_h, std::abs(g - c));
        }

        float max_diff_out = 0.0f;
        for (size_t i = 0; i < cpu_out_host.size(); ++i) {
            float g = gpu_out_host[i];
            float c = cpu_out_host[i];
            max_diff_out = std::max(max_diff_out, std::abs(g - c));
        }

        std::cout << "  [Nested m=" << m << "] Intermediate h max_diff: "
                  << max_diff_h << " (target < 1e-3)\n";
        std::cout << "  [Nested m=" << m << "] Output out max_diff: "
                  << max_diff_out << " (target < 1e-3)\n";

        expect(max_diff_h < 1e-3f, "m=" + std::to_string(m) + " intermediate h max_diff >= 1e-3");
        expect(max_diff_out < 1e-3f, "m=" + std::to_string(m) + " output out max_diff >= 1e-3");

        std::vector<float> ordered_out(gpu_out_host.size());
        ops::cpu::cpu_expert_down(synth.host_slot_nested, gpu_h_host.data(), ordered_out.data(), m,
            synth.qmap.data(), 1.0f, false, synth.intermediate_size, synth.out_features, synth.blocksize,
            ops::cpu::CpuKernelBackend::GpuOrderAvx2);
        expect(std::memcmp(gpu_out_host.data(), ordered_out.data(), ordered_out.size() * sizeof(float)) == 0,
               "GPU-order down must match GPU bitwise on the same BF16 intermediate");

        // 4. Test GPU vs CPU with fractional weight & accumulate=true
        const float test_weight = 0.35f;
        std::vector<float> gpu_acc_host(m * synth.out_features);
        std::vector<float> cpu_acc_host(m * synth.out_features);
        for (int i = 0; i < m * synth.out_features; ++i) {
            float init_v = 0.5f * static_cast<float>((i * 13) % 17) / 17.0f;
            gpu_acc_host[i] = init_v;
            cpu_acc_host[i] = init_v;
        }
        ctx.memcpy_h2d(out_dev.data(), gpu_acc_host.data(), gpu_acc_host.size() * sizeof(float));
        for (int t = 0; t < m; ++t) {
            auto* h_t = static_cast<bf16*>(h_dev.data()) + t * synth.intermediate_size;
            auto* out_f32_t = static_cast<float*>(out_dev.data()) + t * synth.out_features;
            ops::moe_decode_down_weighted_accumulate(
                ctx, &dev_slot, static_cast<const float*>(qmap_dev.data()),
                &test_weight, h_t, out_f32_t, nullptr, 1, synth.intermediate_size, synth.out_features, synth.blocksize);
        }
        ctx.synchronize();
        ctx.memcpy_d2h(gpu_acc_host.data(), out_dev.data(), gpu_acc_host.size() * sizeof(float));

        ops::cpu::cpu_expert_down_tbb_avx2(
            synth.host_slot_nested, cpu_h_host.data(), cpu_acc_host.data(), m, synth.qmap.data(),
            test_weight, true, synth.intermediate_size, synth.out_features, synth.blocksize);

        float max_diff_acc = 0.0f;
        for (size_t i = 0; i < cpu_acc_host.size(); ++i) {
            max_diff_acc = std::max(max_diff_acc, std::abs(gpu_acc_host[i] - cpu_acc_host[i]));
        }
        std::cout << "  [Nested m=" << m << "] Accumulate(0.35) out max_diff: "
                  << max_diff_acc << " (target < 1e-3)\n";
        expect(max_diff_acc < 1e-3f, "Accumulate GPU vs CPU max_diff >= 1e-3");
    }

    // 5. Unnested scale GPU vs CPU equivalence (m=1, 2)
    for (int m : {1, 2}) {
        std::vector<bf16> x_host(m * synth.in_features);
        for (auto& v : x_host) v = bf16(in_dist(rng));

        Tensor x_dev = Tensor::allocate(ctx, {m, synth.in_features}, aila::DType::bf16);
        Tensor h_dev = Tensor::allocate(ctx, {m, synth.intermediate_size}, aila::DType::bf16);
        Tensor out_dev = Tensor::allocate(ctx, {m, synth.out_features}, aila::DType::f32);
        ctx.memcpy_h2d(x_dev.data(), x_host.data(), x_host.size() * sizeof(bf16));

        std::vector<float> gpu_out_host(m * synth.out_features);
        std::vector<bf16> gpu_h_host(m * synth.intermediate_size);

        for (int t = 0; t < m; ++t) {
            const auto* x_t = static_cast<const bf16*>(x_dev.data()) + t * synth.in_features;
            auto* h_t = static_cast<bf16*>(h_dev.data()) + t * synth.intermediate_size;
            auto* out_f32_t = static_cast<float*>(out_dev.data()) + t * synth.out_features;

            std::vector<float> zero_buf(synth.out_features, 0.0f);
            ctx.memcpy_h2d(out_f32_t, zero_buf.data(), synth.out_features * sizeof(float));

            ops::moe_decode_gate_up_swiglu_grouped(
                ctx, &dev_slot_unnested, static_cast<const float*>(qmap_dev.data()),
                x_t, h_t, 1, synth.in_features, synth.intermediate_size, synth.blocksize);

            const float weight = 1.0f;
            ops::moe_decode_down_weighted_accumulate(
                ctx, &dev_slot_unnested, static_cast<const float*>(qmap_dev.data()),
                &weight, h_t, out_f32_t, nullptr, 1, synth.intermediate_size, synth.out_features, synth.blocksize);
        }
        ctx.synchronize();

        ctx.memcpy_d2h(gpu_h_host.data(), h_dev.data(), gpu_h_host.size() * sizeof(bf16));
        ctx.memcpy_d2h(gpu_out_host.data(), out_dev.data(), gpu_out_host.size() * sizeof(float));

        std::vector<bf16> cpu_h_host(m * synth.intermediate_size);
        std::vector<float> cpu_out_host(m * synth.out_features);

        ops::cpu::cpu_expert_gate_up_swiglu_tbb_avx2(
            synth.host_slot_unnested, x_host.data(), cpu_h_host.data(), m, synth.qmap.data(),
            synth.in_features, synth.intermediate_size, synth.blocksize);
        ops::cpu::cpu_expert_down_tbb_avx2(
            synth.host_slot_unnested, cpu_h_host.data(), cpu_out_host.data(), m, synth.qmap.data(),
            1.0f, false, synth.intermediate_size, synth.out_features, synth.blocksize);

        float max_diff_h = 0.0f;
        for (size_t i = 0; i < cpu_h_host.size(); ++i) {
            max_diff_h = std::max(max_diff_h, std::abs(static_cast<float>(gpu_h_host[i]) - static_cast<float>(cpu_h_host[i])));
        }
        float max_diff_out = 0.0f;
        for (size_t i = 0; i < cpu_out_host.size(); ++i) {
            max_diff_out = std::max(max_diff_out, std::abs(gpu_out_host[i] - cpu_out_host[i]));
        }

        std::cout << "  [Unnested m=" << m << "] Intermediate h max_diff: "
                  << max_diff_h << " (target < 1e-3)\n";
        std::cout << "  [Unnested m=" << m << "] Output out max_diff: "
                  << max_diff_out << " (target < 1e-3)\n";

        expect(max_diff_h < 1e-3f, "Unnested GPU vs CPU h diff >= 1e-3");
        expect(max_diff_out < 1e-3f, "Unnested GPU vs CPU out diff >= 1e-3");
    }

    std::cout << "  => PASSED: CPU vs GPU Equivalence tests (max_diff < 1e-3 confirmed).\n";
}

void test_edge_cases_and_robustness() {
    std::cout << "\n=== [Test 3] Edge Cases and Robustness Verification ===\n";
    SyntheticExpertData synth;

    // 1. Boundary: tokens <= 0 (must not crash, no-op)
    bf16 dummy_x[16]{};
    bf16 dummy_h[16]{};
    float dummy_out[16]{};
    ops::cpu::cpu_expert_gate_up_swiglu(synth.host_slot_nested, dummy_x, dummy_h, 0);
    ops::cpu::cpu_expert_down(synth.host_slot_nested, dummy_h, dummy_out, 0);
    ops::cpu::cpu_expert_forward(synth.host_slot_nested, dummy_x, dummy_out, 0);
    ops::cpu::cpu_expert_gate_up_swiglu_avx2(synth.host_slot_nested, dummy_x, dummy_h, -1);
    ops::cpu::cpu_expert_down_avx2(synth.host_slot_nested, dummy_h, dummy_out, -1);
    std::cout << "  [Passed] tokens <= 0 no-op verification\n";

    // 2. Boundary: nullptr checks (must safely no-op instead of segfaulting)
    ops::MoeExpertSlotHost null_slot{};
    ops::cpu::cpu_expert_gate_up_swiglu(null_slot, dummy_x, dummy_h, 1);
    ops::cpu::cpu_expert_down(null_slot, dummy_h, dummy_out, 1);
    ops::cpu::cpu_expert_forward(null_slot, dummy_x, dummy_out, 1);
    ops::cpu::cpu_expert_gate_up_swiglu(synth.host_slot_nested, nullptr, dummy_h, 1);
    ops::cpu::cpu_expert_gate_up_swiglu(synth.host_slot_nested, dummy_x, nullptr, 1);
    ops::cpu::cpu_expert_down(synth.host_slot_nested, nullptr, dummy_out, 1);
    ops::cpu::cpu_expert_down(synth.host_slot_nested, dummy_h, nullptr, 1);
    std::cout << "  [Passed] nullptr safely handled without crash\n";

    // 3. Robustness: Non-standard dimensions fallback to scalar
    // e.g., in_features=128, intermediate_size=64, blocksize=64
    const int custom_H = 128;
    const int custom_I = 64;
    const int custom_bs = 64;
    const size_t c_gu_bytes = static_cast<size_t>(2 * custom_I) * (custom_H / 2);
    const size_t c_gu_blocks = static_cast<size_t>(2 * custom_I) * (custom_H / custom_bs);
    const size_t c_dn_bytes = static_cast<size_t>(custom_H) * (custom_I / 2);
    const size_t c_dn_blocks = static_cast<size_t>(custom_H) * (custom_I / custom_bs);

    std::vector<uint8_t> c_gu_packed(c_gu_bytes, 0x12);
    std::vector<float> c_gu_absmax(c_gu_blocks, 0.05f);
    std::vector<uint8_t> c_dn_packed(c_dn_bytes, 0x34);
    std::vector<float> c_dn_absmax(c_dn_blocks, 0.04f);

    ops::MoeExpertSlotHost custom_slot{};
    custom_slot.gate_up_packed = c_gu_packed.data();
    custom_slot.down_packed = c_dn_packed.data();
    custom_slot.gate_up_absmax = c_gu_absmax.data();
    custom_slot.down_absmax = c_dn_absmax.data();

    std::vector<bf16> c_x(custom_H, bf16(0.01f));
    std::vector<bf16> c_h_scalar(custom_I);
    std::vector<bf16> c_h_avx2(custom_I);
    std::vector<bf16> c_h_tbb(custom_I);
    std::vector<float> c_out_scalar(custom_H);
    std::vector<float> c_out_avx2(custom_H);
    std::vector<float> c_out_tbb(custom_H);

    ops::cpu::cpu_expert_forward_scalar(custom_slot, c_x.data(), c_out_scalar.data(), 1, c_h_scalar.data(),
                                        synth.qmap.data(), 1.0f, false, custom_H, custom_I, custom_H, custom_bs);
    ops::cpu::cpu_expert_forward_avx2(custom_slot, c_x.data(), c_out_avx2.data(), 1, c_h_avx2.data(),
                                      synth.qmap.data(), 1.0f, false, custom_H, custom_I, custom_H, custom_bs);
    ops::cpu::cpu_expert_forward_tbb_avx2(custom_slot, c_x.data(), c_out_tbb.data(), 1, c_h_tbb.data(),
                                          synth.qmap.data(), 1.0f, false, custom_H, custom_I, custom_H, custom_bs);

    for (int i = 0; i < custom_H; ++i) {
        expect(c_out_scalar[i] == c_out_avx2[i], "Custom shape AVX2 fallback did not match scalar");
        expect(c_out_scalar[i] == c_out_tbb[i], "Custom shape TBB fallback did not match scalar");
    }
    std::cout << "  [Passed] Non-standard dimension fallback gracefully executes scalar and matches bitwise\n";
    std::cout << "  => PASSED: Edge Cases and Robustness tests.\n";
}

void run_microbenchmark() {
    std::cout << "\n=================================================================\n";
    std::cout << "            H2a CPU Expert Microbenchmark & Feasibility            \n";
    std::cout << "=================================================================\n";
    SyntheticExpertData synth;

    std::mt19937 rng(555);
    std::uniform_real_distribution<float> in_dist(-0.03f, 0.03f);

    auto benchmark_run = [&](int m, ops::cpu::CpuKernelBackend backend, const std::string& name) {
        std::vector<bf16> x(m * synth.in_features);
        for (auto& v : x) v = bf16(in_dist(rng));
        std::vector<bf16> h(m * synth.intermediate_size);
        std::vector<float> out(m * synth.out_features);

        // Warmup
        for (int i = 0; i < 5; ++i) {
            ops::cpu::cpu_expert_forward(
                synth.host_slot_nested, x.data(), out.data(), m, h.data(), synth.qmap.data(),
                1.0f, false, synth.in_features, synth.intermediate_size, synth.out_features,
                synth.blocksize, backend);
        }

        // Benchmark runs
        const int iters = (backend == ops::cpu::CpuKernelBackend::Scalar) ? 10 : 50;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i) {
            ops::cpu::cpu_expert_forward(
                synth.host_slot_nested, x.data(), out.data(), m, h.data(), synth.qmap.data(),
                1.0f, false, synth.in_features, synth.intermediate_size, synth.out_features,
                synth.blocksize, backend);
        }
        auto t1 = std::chrono::high_resolution_clock::now();

        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        double per_token_ms = elapsed_ms / m;
        double throughput_tok_s = 1000.0 / per_token_ms;

        std::cout << "  | " << std::setw(3) << m
                  << " | " << std::setw(12) << name
                  << " | " << std::fixed << std::setprecision(4) << std::setw(9) << elapsed_ms << " ms"
                  << " | " << std::setw(9) << per_token_ms << " ms/tok"
                  << " | " << std::setprecision(1) << std::setw(9) << throughput_tok_s << " tok/s |\n";
    };

    std::cout << "  +-----+--------------+--------------+---------------+--------------+\n";
    std::cout << "  |  m  | Backend      | Latency (ms) | Time/tok (ms) | Throughput   |\n";
    std::cout << "  +-----+--------------+--------------+---------------+--------------+\n";

    benchmark_run(1, ops::cpu::CpuKernelBackend::Scalar, "Scalar");
    benchmark_run(1, ops::cpu::CpuKernelBackend::Avx2, "AVX2 (1T)");
    benchmark_run(1, ops::cpu::CpuKernelBackend::TbbAvx2, "TBB+AVX2");
    benchmark_run(1, ops::cpu::CpuKernelBackend::GpuOrderAvx2, "GPU-order");

    benchmark_run(2, ops::cpu::CpuKernelBackend::Avx2, "AVX2 (1T)");
    benchmark_run(2, ops::cpu::CpuKernelBackend::TbbAvx2, "TBB+AVX2");

    benchmark_run(4, ops::cpu::CpuKernelBackend::Avx2, "AVX2 (1T)");
    benchmark_run(4, ops::cpu::CpuKernelBackend::TbbAvx2, "TBB+AVX2");

    std::cout << "  +-----+--------------+--------------+---------------+--------------+\n";
    std::cout << "  Reference PCIe H2D Slot Transfer: ~0.39 ms (~2.53 MB at 6.5 GB/s)\n";
    std::cout << "=================================================================\n\n";
}

void test_qwen38_hotset_overflow_and_merge() {
    std::cout << "\n=== [Test Qwen38] Overflow Hotset, PP Merge, Arena Prefetch Bounds ===\n";

    // 1. HostArena async prefetch start boundary helper.
    expect(aila::Qwen4ExpArenaInitialPrefetchTarget(0) == 1,
           "stage 0 prefetch target starts at layer 1");
    expect(aila::Qwen4ExpArenaInitialPrefetchTarget(24) == 25,
           "stage 1 prefetch target starts at stage begin + 1");
    expect(aila::Qwen4ExpArenaInitialPrefetchTarget(8) == 9,
           "generic stage prefetch target starts at begin + 1");

    // 2. Calibrated overflow hot key table validity and stage fill coverage.
    constexpr int kLayers = 48;
    constexpr int kExperts = 512;
    constexpr int kTotal = kLayers * kExperts;
    expect(aila::kDefaultHotExpertsPerLayer == 72, "default per-layer count == 72");
    expect(aila::kDefaultHotExperts512OverflowCount == 8832,
           "overflow count == 8832 (total 12,288 = 50% of 48x512)");
    std::vector<uint8_t> in_default(kTotal, 0), in_overflow(kTotal, 0);
    for (int l = 0; l < kLayers; ++l) {
        for (int r = 0; r < aila::kDefaultHotExpertsPerLayer; ++r) {
            const int e = aila::kQwen4ExpDefaultHotExperts[l][r];
            expect(e >= 0 && e < kExperts, "default hot expert in range");
            const int key = l * kExperts + e;
            expect(!in_default[key], "default hot table has no duplicates");
            in_default[key] = 1;
        }
    }
    int stage_overflow[2] = {0, 0};
    for (int idx = 0; idx < aila::kDefaultHotExperts512OverflowCount; ++idx) {
        const int key = aila::kQwen4Exp512OverflowHotKeys[idx];
        expect(key >= 0 && key < kTotal, "overflow hot key in 48x512 range");
        expect(!in_overflow[key], "overflow hot table has no internal duplicates");
        expect(!in_default[key], "overflow hot table is disjoint from default table");
        in_overflow[key] = 1;
        ++stage_overflow[(key / kExperts) < 24 ? 0 : 1];
    }
    expect(stage_overflow[0] > 0 && stage_overflow[1] > 0,
           "both PP stages have overflow hot keys");
    // Simulate the exact default->overflow admission order for typical PP stage
    // capacities. Each stage must fill every slot from the two curated tables
    // before the blind ascending expert loop is needed.
    const int capacities[2] = {3834, 3735};
    for (int stage = 0; stage < 2; ++stage) {
        const int cap = capacities[stage];
        const int default_per_stage = 24 * aila::kDefaultHotExpertsPerLayer;
        expect(stage_overflow[stage] >= cap - default_per_stage,
               "stage overflow list covers slots beyond default table");
        std::vector<uint8_t> chosen(kTotal, 0);
        int slot = 0;
        for (int r = 0; r < aila::kDefaultHotExpertsPerLayer && slot < cap; ++r) {
            for (int l = 0; l < kLayers && slot < cap; ++l) {
                if (((l < 24) ? 0 : 1) != stage) continue;
                const int key = l * kExperts + aila::kQwen4ExpDefaultHotExperts[l][r];
                if (!chosen[key]) { chosen[key] = 1; ++slot; }
            }
        }
        expect(slot == default_per_stage, "default table fills 72 experts per stage layer");
        for (int idx = 0; idx < aila::kDefaultHotExperts512OverflowCount && slot < cap; ++idx) {
            const int key = aila::kQwen4Exp512OverflowHotKeys[idx];
            if (((key / kExperts) < 24 ? 0 : 1) != stage) continue;
            if (!chosen[key]) { chosen[key] = 1; ++slot; }
        }
        expect(slot == cap, "overflow table fills PP stage slots before blind fallback");
    }

    // 3. MergeFrom combines two PP stage counters and Save ranks the merged counts.
    Qwen4ExpHotsetPolicy head, peer;
    head.Init(kLayers, kExperts);
    peer.Init(kLayers, kExperts);
    int ids[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    head.Observe(0, ids, 1, 10, false);   // decode += 1 for layer 0 keys
    head.Observe(0, ids, 1, 10, true);    // prefill += 1 per key for layer 0
    head.Observe(0, ids, 1, 10, true);    // prefill += 1 again -> total 2
    peer.Observe(24, ids, 1, 10, false);  // decode += 1 for layer 24 keys
    peer.Observe(24, ids, 1, 10, true);   // prefill += 1 per key for layer 24
    peer.Observe(24, ids, 1, 10, true);   // prefill += 1 again -> total 2
    expect(head.MergeFrom(peer), "MergeFrom accepts matching 48x512 policies");
    expect(head.decode[0 * kExperts + 1] == 1 && head.prefill[0 * kExperts + 1] == 2 &&
           head.unique[0 * kExperts + 1] == 3, "layer 0 counts preserved after merge");
    expect(head.decode[24 * kExperts + 1] == 1 && head.prefill[24 * kExperts + 1] == 2 &&
           head.unique[24 * kExperts + 1] == 3, "layer 24 counts merged into head");
    Qwen4ExpHotsetPolicy wrong;
    wrong.Init(kLayers, 256);
    expect(!head.MergeFrom(wrong), "MergeFrom rejects mismatched dimensions");

    aila::test::ScopedTempDir temp_dir("aila_q4e_hotset_merge_test");
    const auto tmp_path = temp_dir.path() / "hotset.txt";
    head.Save(tmp_path.string(), "test-identity");
    std::ifstream in(tmp_path);
    expect(static_cast<bool>(in), "merged hotset export file opens");
    std::string magic, identity;
    int version = 0, layers = 0, experts = 0, count = 0;
    in >> magic >> version >> identity >> layers >> experts >> count;
    expect(magic == "AILA_Q4E_HOTSET" && version == 1 &&
           identity == "test-identity" && layers == kLayers &&
           experts == kExperts && count == kTotal, "merged export header matches");
    std::vector<int64_t> saved_decode(kTotal, -1), saved_prefill(kTotal, -1);
    uint64_t prev_d = ~0ULL, prev_p = ~0ULL;
    int prev_k = -1;
    for (int i = 0; i < count; ++i) {
        int k = -1;
        uint64_t d = 0, p = 0, u = 0;
        in >> k >> d >> p >> u;
        expect(k >= 0 && k < kTotal && saved_decode[k] < 0, "export keys valid and unique");
        if (i > 0) {
            const bool ordered = (d < prev_d) ||
                (d == prev_d && (p < prev_p || (p == prev_p && k > prev_k)));
            expect(ordered, "merged export sorted by decode/prefill/key");
        }
        saved_decode[k] = static_cast<int64_t>(d);
        saved_prefill[k] = static_cast<int64_t>(p);
        prev_d = d; prev_p = p; prev_k = k;
    }
    expect(saved_decode[0 * kExperts + 1] == 1 && saved_prefill[0 * kExperts + 1] == 2 &&
           saved_decode[24 * kExperts + 1] == 1 && saved_prefill[24 * kExperts + 1] == 2,
           "merged export contains both PP stage counts");
    in.close();
    std::cout << "  => PASSED: Qwen3.8 overflow hotset, PP merge, prefetch bounds.\n";
}

void test_cpu_tile_pool_topology_and_pinning() {
    std::cout << "\n=== [Test Topology] Physical Core Ordering & Thread Pinning ===\n";

    // 1. ParseCpuList
    expect(ops::cpu::detail::ParseCpuList("0-11") == std::vector<int>({0,1,2,3,4,5,6,7,8,9,10,11}),
           "ParseCpuList range");
    expect(ops::cpu::detail::ParseCpuList("0,2,4-7\n") == std::vector<int>({0,2,4,5,6,7}),
           "ParseCpuList mixed");
    expect(ops::cpu::detail::ParseCpuList("").empty(), "ParseCpuList empty");
    expect(ops::cpu::detail::ParseCpuList("12") == std::vector<int>({12}), "ParseCpuList single");

    // 2. Hybrid 6P (2-way SMT) + 8E with PMU core_tier
    std::vector<ops::cpu::detail::CpuTopologyEntry> hybrid_pmu;
    for (int p = 0; p < 6; ++p) {
        for (int sib = 0; sib < 2; ++sib) {
            hybrid_pmu.push_back({p * 2 + sib, 0, p * 4, 2, 1024, (p == 2 || p == 3) ? 4700000ULL : 4600000ULL});
        }
    }
    for (int e = 0; e < 8; ++e) {
        hybrid_pmu.push_back({12 + e, 0, 24 + e, 1, 1024, 3500000ULL});
    }
    const auto pmu_layout = ops::cpu::detail::BuildPhysicalCoreOrder(hybrid_pmu);
    expect(pmu_layout.core_ids.size() == 14, "hybrid PMU physical core count == 14");
    expect(pmu_layout.performance_core_count == 6, "hybrid PMU P-core count == 6");
    for (int i = 0; i < 6; ++i) {
        expect(pmu_layout.core_ids[size_t(i)] < 12 && (pmu_layout.core_ids[size_t(i)] % 2) == 0,
               "P-cores placed first with lowest SMT sibling");
    }
    for (int i = 6; i < 14; ++i) {
        expect(pmu_layout.core_ids[size_t(i)] >= 12, "E-cores placed after P-cores");
    }

    // 3. Hybrid 6P+8E without PMU core_tier (freq fallback, e.g. container)
    auto hybrid_freq = hybrid_pmu;
    for (auto& entry : hybrid_freq) entry.core_tier = 1;
    const auto freq_layout = ops::cpu::detail::BuildPhysicalCoreOrder(hybrid_freq);
    expect(freq_layout.core_ids.size() == 14, "freq-fallback core count == 14");
    expect(freq_layout.performance_core_count == 6, "freq-fallback P-core count == 6");
    for (int i = 0; i < 6; ++i) {
        expect(freq_layout.core_ids[size_t(i)] < 12, "freq-fallback P-cores first");
    }

    // 4. Heterogeneous capacity (ARM big.LITTLE)
    std::vector<ops::cpu::detail::CpuTopologyEntry> big_little = {
        {0, 0, 0, 1, 512, 0},
        {1, 0, 1, 1, 512, 0},
        {2, 0, 2, 1, 1024, 0},
        {3, 0, 3, 1, 1024, 0},
    };
    const auto bl_layout = ops::cpu::detail::BuildPhysicalCoreOrder(big_little);
    expect(bl_layout.core_ids == std::vector<int>({2, 3, 0, 1}), "big.LITTLE ordering");
    expect(bl_layout.performance_core_count == 2, "big.LITTLE P-core count == 2");

    // 5. Two-socket homogeneous (overlapping core_id across packages)
    std::vector<ops::cpu::detail::CpuTopologyEntry> two_socket;
    int lcpu = 0;
    for (int pkg = 0; pkg < 2; ++pkg) {
        for (int core = 0; core < 4; ++core) {
            two_socket.push_back({lcpu++, pkg, core, 1, 1024, 3800000ULL});
            two_socket.push_back({lcpu++, pkg, core, 1, 1024, 3800000ULL});
        }
    }
    const auto sock_layout = ops::cpu::detail::BuildPhysicalCoreOrder(two_socket);
    expect(sock_layout.core_ids.size() == 8, "2-socket physical cores == 8");
    expect(sock_layout.performance_core_count == 8, "2-socket homogeneous P-cores == 8");

    // 6. AMD multi-CCD (16C/32T across 2 CCDs/dies inside package 0 with repeating core_id 0..7)
    std::vector<ops::cpu::detail::CpuTopologyEntry> amd_ccd_sibs;
    std::vector<ops::cpu::detail::CpuTopologyEntry> amd_ccd_die;
    for (int ccd = 0; ccd < 2; ++ccd) {
        for (int core = 0; core < 8; ++core) {
            const int c0 = ccd * 8 + core;
            const int c1 = c0 + 16;
            amd_ccd_sibs.push_back({c0, 0, core, 1, 1024, 5700000ULL, ccd, c0});
            amd_ccd_sibs.push_back({c1, 0, core, 1, 1024, 5700000ULL, ccd, c0});
            amd_ccd_die.push_back({c0, 0, core, 1, 1024, 5700000ULL, ccd, -1});
            amd_ccd_die.push_back({c1, 0, core, 1, 1024, 5700000ULL, ccd, -1});
        }
    }
    const auto amd_sibs_layout = ops::cpu::detail::BuildPhysicalCoreOrder(amd_ccd_sibs);
    const auto amd_die_layout = ops::cpu::detail::BuildPhysicalCoreOrder(amd_ccd_die);
    expect(amd_sibs_layout.core_ids.size() == 16, "AMD multi-CCD (core_group_id) physical cores == 16");
    expect(amd_sibs_layout.performance_core_count == 16, "AMD multi-CCD (core_group_id) P-cores == 16");
    expect(amd_die_layout.core_ids.size() == 16, "AMD multi-CCD (die_id fallback) physical cores == 16");
    expect(amd_die_layout.performance_core_count == 16, "AMD multi-CCD (die_id fallback) P-cores == 16");

    // 7. Intel i7-13700K (8P x 2 SMT + 8E = 24 logical CPUs, 16 physical cores)
    std::vector<ops::cpu::detail::CpuTopologyEntry> raptor_13700k;
    for (int p = 0; p < 8; ++p) {
        for (int sib = 0; sib < 2; ++sib) {
            raptor_13700k.push_back({p * 2 + sib, 0, p * 4, 2, 1024, 5400000ULL, 0, p * 2});
        }
    }
    for (int e = 0; e < 8; ++e) {
        raptor_13700k.push_back({16 + e, 0, 32 + e, 1, 1024, 4200000ULL, 0, 16 + e});
    }
    const auto rpl_layout = ops::cpu::detail::BuildPhysicalCoreOrder(raptor_13700k);
    expect(rpl_layout.core_ids.size() == 16, "13700K physical cores == 16");
    expect(rpl_layout.performance_core_count == 8, "13700K P-cores == 8");
    for (int i = 0; i < 8; ++i) {
        expect(rpl_layout.core_ids[size_t(i)] < 16 && (rpl_layout.core_ids[size_t(i)] % 2) == 0,
               "13700K P-cores ordered first");
    }
    for (int i = 8; i < 16; ++i) {
        expect(rpl_layout.core_ids[size_t(i)] >= 16, "13700K E-cores ordered after P-cores");
    }

    // 8. Multi-worker exclusive CPU core partition planning
    {
        using ops::cpu::detail::ResolveCpuCorePartition;
        using ops::cpu::detail::CpuWorkerCoreForPlan;
        using ops::cpu::detail::TilePoolWorkerCoreForPlan;
        using ops::cpu::detail::DefaultTilePoolThreadsForPlan;
        const auto unpart = ResolveCpuCorePartition(16, 0, 0);
        expect(!unpart.partitioned, "partition disabled by default");
        expect(CpuWorkerCoreForPlan(unpart, 16) == 2, "unpartitioned worker core == 2");
        expect(TilePoolWorkerCoreForPlan(unpart, 0, 3, 16) == 3 &&
               TilePoolWorkerCoreForPlan(unpart, 12, 3, 16) == 15 &&
               TilePoolWorkerCoreForPlan(unpart, 13, 3, 16) == 3,
               "unpartitioned tile cores start at 3 and wrap");
        expect(DefaultTilePoolThreadsForPlan(unpart, 16) == 8,
               "unpartitioned default tile threads == clamp(total/2,1,8)");
        const auto p0 = ResolveCpuCorePartition(16, 0, 8);
        const auto p1 = ResolveCpuCorePartition(16, 8, 8);
        expect(p0.partitioned && p0.base == 0 && p0.end == 8 && p0.count == 8,
               "partition 0=[0,8)");
        expect(p1.partitioned && p1.base == 8 && p1.end == 16 && p1.count == 8,
               "partition 1=[8,16)");
        expect(CpuWorkerCoreForPlan(p0, 16) == 2 && CpuWorkerCoreForPlan(p1, 16) == 10,
               "partition worker cores are base+2 for count>=6");
        expect(TilePoolWorkerCoreForPlan(p0, 0, 3, 16) == 3 &&
               TilePoolWorkerCoreForPlan(p0, 4, 3, 16) == 7 &&
               TilePoolWorkerCoreForPlan(p0, 5, 3, 16) == 3,
               "tile cores stay inside [worker+1,end) and wrap");
        expect(TilePoolWorkerCoreForPlan(p1, 0, 3, 16) == 11 &&
               TilePoolWorkerCoreForPlan(p1, 4, 3, 16) == 15 &&
               TilePoolWorkerCoreForPlan(p1, 5, 3, 16) == 11,
               "second partition tile cores stay inside [11,16)");
        expect(DefaultTilePoolThreadsForPlan(p0, 16) == 6 &&
               DefaultTilePoolThreadsForPlan(p1, 16) == 6,
               "partitioned tile threads == count-2 clamped");
        const auto p4 = ResolveCpuCorePartition(16, 12, 8);
        expect(p4.partitioned && p4.base == 12 && p4.count == 4 && p4.end == 16,
               "partition count clamps to total");
        expect(CpuWorkerCoreForPlan(p4, 16) == 13 &&
               TilePoolWorkerCoreForPlan(p4, 0, 3, 16) == 14 &&
               TilePoolWorkerCoreForPlan(p4, 1, 3, 16) == 15 &&
               TilePoolWorkerCoreForPlan(p4, 2, 3, 16) == 14 &&
               DefaultTilePoolThreadsForPlan(p4, 16) == 3,
               "count=4 partition uses base+1 worker core and 3 tile threads");
        const auto p6 = ResolveCpuCorePartition(16, 8, 6);
        expect(p6.partitioned && CpuWorkerCoreForPlan(p6, 16) == 10 &&
               TilePoolWorkerCoreForPlan(p6, 0, 3, 16) == 11 &&
               TilePoolWorkerCoreForPlan(p6, 2, 3, 16) == 13 &&
               TilePoolWorkerCoreForPlan(p6, 3, 3, 16) == 11 &&
               DefaultTilePoolThreadsForPlan(p6, 16) == 4,
               "count=6 partition uses base+2 worker core and 4 tile threads");
        expect(!ResolveCpuCorePartition(16, 0, 3).partitioned &&
               !ResolveCpuCorePartition(16, 14, 8).partitioned &&
               !ResolveCpuCorePartition(16, 16, 4).partitioned,
               "invalid or too-small partitions fall back to unpartitioned");
        const auto base_only = ResolveCpuCorePartition(16, 8, 0);
        expect(base_only.partitioned && base_only.base == 8 && base_only.count == 8 && base_only.end == 16,
               "base-only partition extends to total");
    }

    // 9. PP per-stage exclusive core partitions (Wave 1)
    {
        using ops::cpu::detail::ResolvePpStageCorePartitionRange;
        using ops::cpu::detail::CpuWorkerCoreForPlan;
        using ops::cpu::detail::TilePoolWorkerCoreForPlan;
        using ops::cpu::detail::DefaultTilePoolThreadsForPlan;
        using ops::cpu::detail::ReservedCoordinatorCoresForPlan;
        const auto pp0 = ResolvePpStageCorePartitionRange(0, 2, 0, 16, 16);
        const auto pp1 = ResolvePpStageCorePartitionRange(1, 2, 0, 16, 16);
        expect(pp0.partitioned && pp0.base == 0 && pp0.end == 8 && pp0.count == 8 &&
               pp0.reserved_coordinator_cores == 1,
               "PP stage 0 partition [0,8) reserves 1 coordinator core");
        expect(pp1.partitioned && pp1.base == 8 && pp1.end == 16 && pp1.count == 8 &&
               pp1.reserved_coordinator_cores == 1,
               "PP stage 1 partition [8,16) reserves 1 coordinator core");
        expect(ReservedCoordinatorCoresForPlan(pp0) == 1 &&
               CpuWorkerCoreForPlan(pp0, 16) == 1 &&
               CpuWorkerCoreForPlan(pp1, 16) == 9,
               "PP worker cores are base+1 (1 and 9)");
        expect(DefaultTilePoolThreadsForPlan(pp0, 16) == 7 &&
               DefaultTilePoolThreadsForPlan(pp1, 16) == 7,
               "PP tile pool threads == count-reserve (7)");
        expect(TilePoolWorkerCoreForPlan(pp0, 0, 3, 16) == 2 &&
               TilePoolWorkerCoreForPlan(pp0, 5, 3, 16) == 7 &&
               TilePoolWorkerCoreForPlan(pp1, 0, 3, 16) == 10 &&
               TilePoolWorkerCoreForPlan(pp1, 5, 3, 16) == 15,
               "PP tile cores cover 2..7 and 10..15 exactly");
        expect(CpuWorkerCoreForPlan(pp0, 16) < TilePoolWorkerCoreForPlan(pp0, 0, 3, 16) &&
               TilePoolWorkerCoreForPlan(pp0, 5, 3, 16) < pp1.base &&
               CpuWorkerCoreForPlan(pp1, 16) < TilePoolWorkerCoreForPlan(pp1, 0, 3, 16),
               "PP stage core ranges are disjoint");
        expect(!ResolvePpStageCorePartitionRange(0, 5, 0, 16, 16).partitioned &&
               !ResolvePpStageCorePartitionRange(0, 2, 0, 7, 7).partitioned &&
               !ResolvePpStageCorePartitionRange(0, 2, 16, 16, 16).partitioned,
               "PP stage fallback when fewer than 4 cores/stage are available");
        const int live_total = ops::cpu::PhysicalCoreCount();
        const auto live_process = ops::cpu::CpuCorePartitionInfo();
        if (live_total == 16 && !live_process.partitioned) {
            const auto pub0 = ops::cpu::ResolvePpStageCorePartition(0, 2);
            const auto pub1 = ops::cpu::ResolvePpStageCorePartition(1, 2);
            expect(pub0.partitioned && pub0.base == 0 && pub0.end == 8 &&
                   pub0.count == 8 && pub0.reserved_coordinator_cores == 1 &&
                   pub1.partitioned && pub1.base == 8 && pub1.end == 16 &&
                   pub1.count == 8 && pub1.reserved_coordinator_cores == 1,
                   "ResolvePpStageCorePartition splits 16 cores into [0,8) and [8,16)");
        }
        const auto fb = ops::cpu::ResolvePpStageCorePartition(0, 1);
        expect(fb.partitioned == live_process.partitioned &&
               fb.base == live_process.base && fb.count == live_process.count &&
               fb.end == live_process.end,
               "ResolvePpStageCorePartition falls back to process partition");
    }

#ifdef __linux__
    const auto& live_ids = ops::cpu::PhysicalCoreIds();
    const int live_total = ops::cpu::PhysicalCoreCount();
    const int live_p = ops::cpu::PerformanceCoreCount();
    expect(live_total > 0 && live_total <= int(std::thread::hardware_concurrency()),
           "live PhysicalCoreCount bounds");
    expect(live_p >= 1 && live_p <= live_total, "live PerformanceCoreCount bounds");
    std::set<int> uniq(live_ids.begin(), live_ids.end());
    expect(static_cast<int>(uniq.size()) == live_total, "live core IDs unique");
    std::cout << "  Live Linux topology: physical_cores=" << live_total
              << ", performance_cores=" << live_p << ", ordered_ids=[";
    for (int i = 0; i < live_total; ++i) {
        if (i > 0) std::cout << ",";
        std::cout << live_ids[size_t(i)];
    }
    std::cout << "]\n";

    if (live_total >= 3) {
        std::thread worker([&] {
            ops::cpu::PinCurrentThreadToCore(2);
            cpu_set_t mask{};
            CPU_ZERO(&mask);
            expect(pthread_getaffinity_np(pthread_self(), sizeof(mask), &mask) == 0,
                   "pthread_getaffinity_np(PinCurrentThreadToCore)");
            expect(CPU_COUNT(&mask) == 1, "PinCurrentThreadToCore sets exactly 1 CPU");
            expect(CPU_ISSET(live_ids[2], &mask), "PinCurrentThreadToCore targets core[2]");
        });
        worker.join();
    }

    if (live_total >= 6) {
        std::thread host_t([&] {
            ops::cpu::PinCurrentThreadToNonWorkerCores(2, 4);
            cpu_set_t mask{};
            CPU_ZERO(&mask);
            expect(pthread_getaffinity_np(pthread_self(), sizeof(mask), &mask) == 0,
                   "pthread_getaffinity_np(PinCurrentThreadToNonWorkerCores)");
            expect(CPU_ISSET(live_ids[0], &mask) && CPU_ISSET(live_ids[1], &mask),
                   "non-worker mask includes cores 0 and 1");
            for (int i = 2; i < 6; ++i) {
                expect(!CPU_ISSET(live_ids[size_t(i)], &mask),
                       "non-worker mask excludes reserved worker cores");
            }
            const bool hybrid_live = (live_p > 0 && live_p < live_total);
            int non_worker_p = 0;
            for (int i = 0; i < live_p; ++i) {
                if (i < 2 || i >= 6) ++non_worker_p;
            }
            if (hybrid_live && non_worker_p >= 2) {
                for (int i = live_p; i < live_total; ++i) {
                    expect(!CPU_ISSET(live_ids[size_t(i)], &mask),
                           "non-worker mask excludes E-cores when >=2 P-cores remain");
                }
            }
        });
        host_t.join();
    }
#endif
    std::cout << "  => PASSED: Topology & thread pinning tests.\n";
}

void test_awq_g128_cpu() {
    std::cout << "[Test] Native AWQ g128 CPU expert batch (AVX2/grouped)...\n";
    constexpr int H = ops::cpu::kHiddenDim;
    constexpr int I = ops::cpu::kIntermediateDim;
    static_assert(H % 128 == 0 && I % 128 == 0, "AWQ test geometry must be g128-aligned");
    const size_t gu_words = size_t(2 * I) * (H / 8);
    const size_t dn_words = size_t(H) * (I / 8);
    const int x_groups = H / 128;
    const int h_groups = I / 128;
    std::vector<uint32_t> gu_w(gu_words), dn_w(dn_words);
    std::vector<bf16> gu_s(size_t(2 * I) * x_groups), dn_s(size_t(H) * h_groups);
    std::mt19937 rng(20261006);
    for (auto& w : gu_w) w = rng();
    for (auto& w : dn_w) w = rng();
    std::uniform_real_distribution<float> scale_dist(0.004f, 0.02f);
    for (auto& s : gu_s) s = bf16(scale_dist(rng));
    for (auto& s : dn_s) s = bf16(scale_dist(rng));
    ops::MoeExpertSlotHost slot{};
    slot.gate_up_packed = reinterpret_cast<const uint8_t*>(gu_w.data());
    slot.down_packed = reinterpret_cast<const uint8_t*>(dn_w.data());
    slot.gate_up_nested.codes = reinterpret_cast<const uint8_t*>(gu_s.data());
    slot.gate_up_nested.blocksize = ops::kMoeAwqG128SentinelBlocksize;
    slot.down_nested.codes = reinterpret_cast<const uint8_t*>(dn_s.data());
    slot.down_nested.blocksize = ops::kMoeAwqG128SentinelBlocksize;
    ops::cpu::CpuExpertTask tasks[2] = {{slot, 0}, {slot, 1}};
    std::vector<bf16> x(2 * H);
    std::normal_distribution<float> input_dist(0.0f, 1.0f);
    for (auto& v : x) v = bf16(input_dist(rng));
    std::vector<bf16> h(2 * I);
    std::vector<float> out(2 * H);
    ops::cpu::cpu_expert_batch_forward(tasks, 2, x.data(), 2, h.data(), out.data(), nullptr,
                                       ops::cpu::CpuKernelBackend::Auto);
    std::vector<bf16> grouped_h(2 * I);
    std::vector<float> grouped_out(2 * H);
    const ops::cpu::CpuExpertGroup group{slot, 0, 2};
    const int members[2] = {0, 1};
    ops::cpu::cpu_expert_batch_forward_groups(&group, 1, members, tasks, 2, x.data(), 2,
                                              grouped_h.data(), grouped_out.data(), nullptr,
                                              ops::cpu::CpuKernelBackend::Auto);
    expect(std::memcmp(h.data(), grouped_h.data(), h.size() * sizeof(bf16)) == 0,
           "AWQ g128 grouped h differs from ungrouped execution");
    expect(std::memcmp(out.data(), grouped_out.data(), out.size() * sizeof(float)) == 0,
           "AWQ g128 grouped out differs from ungrouped execution");

    // Independent dequantized reference: w = (stored_nibble - 8) * g128_scale.
    auto nibble = [](const std::vector<uint32_t>& words, int row, int k, int row_words) -> float {
        const uint32_t w = words[size_t(row) * size_t(row_words) + size_t(k >> 3)];
        return static_cast<float>(static_cast<int>((w >> ((k & 7) * 4)) & 0xFu) - 8);
    };
    std::vector<float> ref_h(2 * I, 0.0f), ref_out(2 * H, 0.0f);
    for (int t = 0; t < 2; ++t) {
        for (int r = 0; r < I; ++r) {
            double gate = 0.0, up = 0.0;
            for (int k = 0; k < H; ++k) {
                const double xv = static_cast<double>(static_cast<float>(x[t * H + k]));
                gate += static_cast<double>(nibble(gu_w, r, k, H / 8)) *
                        static_cast<double>(static_cast<float>(gu_s[size_t(r) * x_groups + k / 128])) * xv;
                up += static_cast<double>(nibble(gu_w, r + I, k, H / 8)) *
                      static_cast<double>(static_cast<float>(gu_s[size_t(r + I) * x_groups + k / 128])) * xv;
            }
            const float sw = static_cast<float>(gate / (1.0 + std::exp(-gate)) * up);
            ref_h[t * I + r] = static_cast<float>(bf16(sw));
        }
        for (int o = 0; o < H; ++o) {
            double acc = 0.0;
            for (int r = 0; r < I; ++r) {
                acc += static_cast<double>(nibble(dn_w, o, r, I / 8)) *
                       static_cast<double>(static_cast<float>(dn_s[size_t(o) * h_groups + r / 128])) *
                       static_cast<double>(ref_h[t * I + r]);
            }
            ref_out[t * H + o] = static_cast<float>(acc);
        }
    }
    double squared_error = 0.0, squared_reference = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        expect(std::isfinite(out[i]), "AWQ g128 CPU output is non-finite");
        const double diff = static_cast<double>(out[i]) - ref_out[i];
        squared_error += diff * diff;
        squared_reference += double(ref_out[i]) * ref_out[i];
    }
    expect(squared_reference > 0.0, "AWQ g128 fixture has no reference signal");
    const double nrmse = std::sqrt(squared_error / squared_reference);
    expect(nrmse < 0.03, "AWQ g128 CPU output NRMSE exceeds 3% synthetic error budget");

    std::fill(x.begin(), x.end(), bf16(0.0f));
    std::vector<bf16> zero_h(2 * I, bf16(123.0f));
    std::vector<float> zero_out(2 * H, 123.0f);
    ops::cpu::cpu_expert_batch_forward(tasks, 2, x.data(), 2, zero_h.data(), zero_out.data(), nullptr,
                                       ops::cpu::CpuKernelBackend::Auto);
    for (const auto v : zero_h) expect(static_cast<float>(v) == 0.0f, "AWQ g128 x=0 h must be zero");
    for (const auto v : zero_out) expect(v == 0.0f, "AWQ g128 x=0 out must be zero");
}

} // namespace

int main(int argc, char** argv) {
    std::cout << "Starting Qwen4Exp CPU Expert H2a Verification Suite...\n";
    try {
        if (argc == 2 && std::string(argv[1]) == "--topology") {
            test_cpu_tile_pool_topology_and_pinning();
            test_qwen38_hotset_overflow_and_merge();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--nf4-q8") {
            test_nf4_q8_batch();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--nf4-q8-row4") {
            for (unsigned seed : {20261003u, 20261004u, 20261005u}) test_nf4_q8_batch(true, seed);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--nf4-q8-block64") {
            for (unsigned seed : {20261003u, 20261004u, 20261005u}) test_nf4_q8_batch(false, seed, true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--batch-scale") {
            test_batch_scale(true);
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--nf4-q8-scale-shift") {
            test_nf4_q8_scale_shift();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--nf4-q8-activation64") {
            test_nf4_q8_activation64();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--nf4-q8-dag") {
            test_nf4_q8_per_expert_dag();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--awq-g128") {
            test_awq_g128_cpu();
            return 0;
        }
        test_batch_scale(false);
        test_nf4_q8_batch();
        for (unsigned seed : {20261003u, 20261004u, 20261005u}) test_nf4_q8_batch(true, seed);
        for (unsigned seed : {20261003u, 20261004u, 20261005u}) test_nf4_q8_batch(false, seed, true);
        test_nf4_q8_scale_shift();
        test_nf4_q8_activation64();
        test_nf4_q8_per_expert_dag();
        test_cpu_tile_pool_topology_and_pinning();
        test_qwen38_hotset_overflow_and_merge();
        test_edge_cases_and_robustness();
        test_nested_rounding_contract();
        test_cpu_self_consistency();
        test_awq_g128_cpu();

        Context ctx;
        test_cpu_gpu_equivalence(ctx);

        run_microbenchmark();

        std::cout << "All H2a CPU Expert tests and benchmarks completed successfully!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED with exception: " << e.what() << "\n";
        return 1;
    }
}
