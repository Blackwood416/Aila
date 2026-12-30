#include "lora/LoraApplier.hpp"
#include "lora/LoraLoader.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct TestResults {
    int passed = 0;
    int failed = 0;
};

void expect_eq(TestResults& results,
               const std::string& actual,
               const std::string& expected,
               const char* expression,
               const char* file,
               int line) {
    if (actual == expected) {
        ++results.passed;
        return;
    }
    ++results.failed;
    std::cerr << file << ':' << line << ": expected " << expression
              << " == \"" << expected << "\", got \"" << actual << "\"\n";
}

void expect_true(TestResults& results,
                 bool cond,
                 const char* expression,
                 const char* file,
                 int line) {
    if (cond) {
        ++results.passed;
        return;
    }
    ++results.failed;
    std::cerr << file << ':' << line << ": expected true for " << expression << "\n";
}

#define AILA_EXPECT_EQ(results, expression, expected) \
    expect_eq((results), (expression), (expected), #expression, __FILE__, __LINE__)
#define AILA_EXPECT_TRUE(results, expression) \
    expect_true((results), (expression), #expression, __FILE__, __LINE__)

uint16_t f32_to_bf16_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

uint16_t f32_to_fp16_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | static_cast<uint16_t>(mant >> 13));
}

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& name)
        : dir(std::filesystem::temp_directory_path() / name) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void write_synthetic_adapter(const std::filesystem::path& dir,
                             const std::string& dtype,
                             const std::vector<float>& a_vals,
                             const std::vector<float>& b_vals) {
    // adapter_config.json
    {
        std::ofstream cfg(dir / "adapter_config.json", std::ios::binary);
        cfg << R"({"r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]})";
    }

    std::vector<uint8_t> payload;
    auto append_vals = [&](const std::vector<float>& vals) -> std::pair<size_t, size_t> {
        const size_t start = payload.size();
        if (dtype == "F32") {
            const size_t nbytes = vals.size() * sizeof(float);
            payload.resize(start + nbytes);
            std::memcpy(payload.data() + start, vals.data(), nbytes);
        } else if (dtype == "BF16") {
            payload.resize(start + vals.size() * sizeof(uint16_t));
            for (size_t i = 0; i < vals.size(); ++i) {
                uint16_t u = f32_to_bf16_bits(vals[i]);
                std::memcpy(payload.data() + start + i * 2, &u, 2);
            }
        } else if (dtype == "F16") {
            payload.resize(start + vals.size() * sizeof(uint16_t));
            for (size_t i = 0; i < vals.size(); ++i) {
                uint16_t u = f32_to_fp16_bits(vals[i]);
                std::memcpy(payload.data() + start + i * 2, &u, 2);
            }
        } else {
            payload.resize(start + vals.size(), 0);
        }
        return {start, payload.size()};
    };

    const auto a_off = append_vals(a_vals);
    const auto b_off = append_vals(b_vals);
    const std::string header =
        "{\"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight\":"
        "{\"dtype\":\"" + dtype + "\",\"shape\":[2,4],\"data_offsets\":[" +
        std::to_string(a_off.first) + "," + std::to_string(a_off.second) + "]},"
        "\"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight\":"
        "{\"dtype\":\"" + dtype + "\",\"shape\":[3,2],\"data_offsets\":[" +
        std::to_string(b_off.first) + "," + std::to_string(b_off.second) + "]}}";

    std::ofstream st(dir / "adapter_model.safetensors", std::ios::binary);
    const uint64_t hdr_len = static_cast<uint64_t>(header.size());
    st.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    st.write(header.data(), static_cast<std::streamsize>(header.size()));
    st.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

void normalizes_supported_peft_prefixes(TestResults& results) {
    AILA_EXPECT_EQ(
        results,
        aila::lora::LoraLoader::peft_key_to_base_name(
            "base_model.model.model.language_model.layers.11.self_attn.q_proj.lora_A.weight"),
        "model.layers.11.self_attn.q_proj.weight");
    AILA_EXPECT_EQ(
        results,
        aila::lora::LoraLoader::peft_key_to_base_name(
            "base_model.model.model.encoder.language_model.layers.4.self_attn.k_proj.lora_A.weight"),
        "model.layers.4.self_attn.k_proj.weight");
    AILA_EXPECT_EQ(
        results,
        aila::lora::LoraLoader::peft_key_to_base_name(
            "base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight"),
        "model.layers.3.self_attn.o_proj.weight");
    AILA_EXPECT_EQ(
        results,
        aila::lora::LoraLoader::peft_key_to_base_name(
            "base_model.model.layers.7.mlp.down_proj.lora_A.weight"),
        "model.layers.7.mlp.down_proj.weight");
    AILA_EXPECT_EQ(
        results,
        aila::lora::LoraLoader::peft_key_to_base_name(
            "base_model.model.thinker.model.layers.2.self_attn.v_proj.lora_B.weight"),
        "thinker.model.layers.2.self_attn.v_proj.weight");
}

void rejects_non_lora_or_unknown_keys(TestResults& results) {
    AILA_EXPECT_EQ(
        results,
        aila::lora::LoraLoader::peft_key_to_base_name(
            "other.model.layers.0.self_attn.q_proj.lora_A.weight"),
        "");
    AILA_EXPECT_EQ(
        results,
        aila::lora::LoraLoader::peft_key_to_base_name(
            "base_model.model.model.layers.0.self_attn.q_proj.weight"),
        "");
}

void parses_structured_weight_keys(TestResults& results) {
    using aila::lora::ParseWeightKey;
    auto k1 = ParseWeightKey("model.layers.12.self_attn.q_proj.weight");
    AILA_EXPECT_TRUE(results, k1.valid && k1.layer_index == 12);
    AILA_EXPECT_EQ(results, k1.module_suffix, "self_attn.q_proj");

    auto k2 = ParseWeightKey("model.language_model.layers.5.linear_attn.in_proj_qkv.weight");
    AILA_EXPECT_TRUE(results, k2.valid && k2.layer_index == 5);
    AILA_EXPECT_EQ(results, k2.module_suffix, "linear_attn.in_proj_qkv");

    auto k3 = ParseWeightKey("thinker.model.layers.0.mlp.gate_proj.weight");
    AILA_EXPECT_TRUE(results, k3.valid && k3.layer_index == 0);
    AILA_EXPECT_EQ(results, k3.module_suffix, "mlp.gate_proj");

    auto k4 = ParseWeightKey("model.encoder.language_model.layers.7.self_attn.o_proj.weight");
    AILA_EXPECT_TRUE(results, k4.valid && k4.layer_index == 7);
    AILA_EXPECT_EQ(results, k4.module_suffix, "self_attn.o_proj");

    auto k5 = ParseWeightKey("lm_head.weight");
    AILA_EXPECT_TRUE(results, k5.valid && !k5.layer_index.has_value());
    AILA_EXPECT_EQ(results, k5.module_suffix, "lm_head");

    auto k_bad = ParseWeightKey("model.layers.abc.self_attn.q_proj.weight");
    AILA_EXPECT_TRUE(results, !k_bad.valid);
}

void loads_f32_bf16_f16_and_rejects_unknown_dtype(TestResults& results) {
    const std::vector<float> a_vals{0.5f, -0.25f, 1.0f, 0.125f, -0.5f, 0.75f, 0.0f, 2.0f};
    const std::vector<float> b_vals{0.25f, -0.5f, 1.5f, -1.0f, 0.5f, 0.25f};

    for (const std::string& dt : {std::string("F32"), std::string("BF16"), std::string("F16")}) {
        TempDirGuard tmp("aila_lora_dtype_" + dt);
        write_synthetic_adapter(tmp.dir, dt, a_vals, b_vals);
        aila::lora::LoraAdapter adapter;
        std::string err;
        AILA_EXPECT_TRUE(results, aila::lora::LoraLoader::load(tmp.dir.string(), adapter, &err));
        AILA_EXPECT_TRUE(results, adapter.pairs.size() == 1);
        AILA_EXPECT_TRUE(results, adapter.pairs[0].r == 2 &&
                                  adapter.pairs[0].in_features == 4 &&
                                  adapter.pairs[0].out_features == 3);
        bool all_close = (adapter.pairs[0].lora_a.size() == a_vals.size() &&
                          adapter.pairs[0].lora_b.size() == b_vals.size());
        for (size_t i = 0; all_close && i < a_vals.size(); ++i) {
            all_close &= (std::abs(adapter.pairs[0].lora_a[i] - a_vals[i]) < 1e-3f);
        }
        for (size_t i = 0; all_close && i < b_vals.size(); ++i) {
            all_close &= (std::abs(adapter.pairs[0].lora_b[i] - b_vals[i]) < 1e-3f);
        }
        AILA_EXPECT_TRUE(results, all_close);
    }

    TempDirGuard tmp_bad("aila_lora_dtype_I8");
    write_synthetic_adapter(tmp_bad.dir, "I8", a_vals, b_vals);
    aila::lora::LoraAdapter bad_adapter;
    std::string err;
    AILA_EXPECT_TRUE(results, !aila::lora::LoraLoader::load(tmp_bad.dir.string(), bad_adapter, &err));
    AILA_EXPECT_TRUE(results, err.find("Unsupported LoRA tensor dtype") != std::string::npos);
}

void plans_registry_offsets_validation_and_rejection(TestResults& results) {
    using namespace aila::lora;
    LoraTargetRegistry reg;
    reg.AddMockFused(0, 64, 160, {
        {"self_attn.q_proj", 64},
        {"self_attn.gate_proj", 64},
        {"self_attn.k_proj", 16},
        {"self_attn.v_proj", 16},
    });
    reg.AddMockSingle(0, "self_attn.o_proj", 64, 64);
    reg.RejectSlice(0, "mlp.gate_proj", "split GPU/CPU MLP does not support LoRA");

    // 1. Valid multi-slice fused match
    LoraAdapter adapter;
    adapter.config.r = 4;
    adapter.config.lora_alpha = 8;
    adapter.config.scaling = 2.0f;
    auto make_pair = [](const std::string& name, int r, int in_f, int out_f) {
        LoraPair p;
        p.weight_name = name;
        p.r = r;
        p.in_features = in_f;
        p.out_features = out_f;
        p.lora_a.assign(static_cast<size_t>(r) * in_f, 0.1f);
        p.lora_b.assign(static_cast<size_t>(out_f) * r, 0.1f);
        return p;
    };
    adapter.pairs.push_back(make_pair("model.layers.0.self_attn.gate_proj.weight", 4, 64, 64));
    adapter.pairs.push_back(make_pair("model.layers.0.self_attn.v_proj.weight", 4, 64, 16));
    adapter.pairs.push_back(make_pair("model.layers.99.self_attn.q_proj.weight", 4, 64, 64)); // skipped

    LoraApplyPlan plan;
    std::string err;
    LoraApplyOptions opts;
    opts.require_at_least_one = true;
    AILA_EXPECT_TRUE(results, LoraApplier::PlanApply(adapter, reg, opts, plan, &err));
    AILA_EXPECT_TRUE(results, plan.attachments.size() == 2);
    AILA_EXPECT_TRUE(results, plan.skipped_pairs == 1 && plan.touched_targets == 1);
    AILA_EXPECT_TRUE(results, plan.attachments[0].output_offset == 64 && plan.attachments[0].output_rows == 64);
    AILA_EXPECT_TRUE(results, plan.attachments[1].output_offset == 144 && plan.attachments[1].output_rows == 16);

    // 2. Shape mismatch fails closed
    LoraAdapter bad_shape = adapter;
    bad_shape.pairs[0].out_features = 32;
    AILA_EXPECT_TRUE(results, !LoraApplier::PlanApply(bad_shape, reg, opts, plan, &err));
    AILA_EXPECT_TRUE(results, err.find("shape mismatch") != std::string::npos);

    // 3. Rejected slice fails closed (MuseGlimmer split MLP contract)
    LoraAdapter rejected = adapter;
    rejected.pairs.push_back(make_pair("model.layers.0.mlp.gate_proj.weight", 4, 64, 64));
    AILA_EXPECT_TRUE(results, !LoraApplier::PlanApply(rejected, reg, opts, plan, &err));
    AILA_EXPECT_TRUE(results, err.find("split GPU/CPU MLP") != std::string::npos);

    // 4. Zero matching pairs fails when require_at_least_one=true
    LoraAdapter empty_match;
    empty_match.config = adapter.config;
    empty_match.pairs.push_back(make_pair("model.layers.5.self_attn.q_proj.weight", 4, 64, 64));
    AILA_EXPECT_TRUE(results, !LoraApplier::PlanApply(empty_match, reg, opts, plan, &err));
}

}  // namespace

int main() {
    TestResults results;
    normalizes_supported_peft_prefixes(results);
    rejects_non_lora_or_unknown_keys(results);
    parses_structured_weight_keys(results);
    loads_f32_bf16_f16_and_rejects_unknown_dtype(results);
    plans_registry_offsets_validation_and_rejection(results);

    // Reject malformed / truncated safetensors headers & invalid data_offsets cleanly (no crash)
    {
        auto write_raw = [](const std::filesystem::path& dir, const std::string& bytes) {
            {
                std::ofstream cfg(dir / "adapter_config.json", std::ios::binary);
                cfg << R"({"r": 4, "lora_alpha": 8})";
            }
            std::ofstream st(dir / "adapter_model.safetensors", std::ios::binary);
            st.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        };

        // Case A: truncated < 8 bytes
        {
            TempDirGuard tmp("aila_lora_trunc_lt8");
            write_raw(tmp.dir, std::string("abc", 3));
            aila::lora::LoraAdapter adapter;
            std::string err;
            AILA_EXPECT_TRUE(results, !aila::lora::LoraLoader::load(tmp.dir.string(), adapter, &err));
            AILA_EXPECT_TRUE(results, !err.empty());
        }

        // Case B: header_size exceeds file bounds (and UINT64_MAX overflow guard)
        {
            TempDirGuard tmp("aila_lora_oob_hdr");
            uint64_t bad_len = ~uint64_t(0);
            std::string raw(16, '\0');
            std::memcpy(raw.data(), &bad_len, sizeof(bad_len));
            write_raw(tmp.dir, raw);
            aila::lora::LoraAdapter adapter;
            std::string err;
            AILA_EXPECT_TRUE(results, !aila::lora::LoraLoader::load(tmp.dir.string(), adapter, &err));
            AILA_EXPECT_TRUE(results, !err.empty());
        }

        // Case C: malformed data_offsets (single element)
        {
            TempDirGuard tmp("aila_lora_bad_offsets1");
            const std::string hdr = R"({"model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0]}})";
            uint64_t hlen = hdr.size();
            std::string raw(8, '\0');
            std::memcpy(raw.data(), &hlen, 8);
            raw += hdr;
            write_raw(tmp.dir, raw);
            aila::lora::LoraAdapter adapter;
            std::string err;
            AILA_EXPECT_TRUE(results, !aila::lora::LoraLoader::load(tmp.dir.string(), adapter, &err));
            AILA_EXPECT_TRUE(results, !err.empty());
        }

        // Case D: negative data_offsets
        {
            TempDirGuard tmp("aila_lora_neg_offsets");
            const std::string hdr = R"({"model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[-4,64]}})";
            uint64_t hlen = hdr.size();
            std::string raw(8, '\0');
            std::memcpy(raw.data(), &hlen, 8);
            raw += hdr + std::string(64, '\0');
            write_raw(tmp.dir, raw);
            aila::lora::LoraAdapter adapter;
            std::string err;
            AILA_EXPECT_TRUE(results, !aila::lora::LoraLoader::load(tmp.dir.string(), adapter, &err));
            AILA_EXPECT_TRUE(results, !err.empty());
        }
    }

    std::cout << "AilaLoraLoaderTests: " << results.passed
              << " passed, " << results.failed << " failed\n";
    return results.failed == 0 ? 0 : 1;
}
