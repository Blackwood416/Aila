#include "../TestCommon.hpp"
#include "utils/SafeTensors.hpp"
#include "core/Context.hpp"

#include <iostream>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>

namespace fs = std::filesystem;

namespace {

struct TestResults {
    int passed = 0;
    int failed = 0;
};

void expect_true(
    TestResults& results,
    bool value,
    const char* expression,
    const char* file,
    int line) {
    if (value) {
        ++results.passed;
        return;
    }
    ++results.failed;
    std::cerr << file << ':' << line << ": expected " << expression << '\n';
}

void expect_eq_size(
    TestResults& results,
    size_t actual,
    size_t expected,
    const char* expression,
    const char* file,
    int line) {
    if (actual == expected) {
        ++results.passed;
        return;
    }
    ++results.failed;
    std::cerr << file << ':' << line << ": expected " << expression
              << " == " << expected << ", got " << actual << '\n';
}

#define AILA_EXPECT_TRUE(results, expression) \
    expect_true((results), (expression), #expression, __FILE__, __LINE__)

#define AILA_EXPECT_EQ_SIZE(results, expression, expected) \
    expect_eq_size((results), static_cast<size_t>(expression), \
                   static_cast<size_t>(expected), #expression, __FILE__, __LINE__)

void erase_with_prefix_removes_only_matching_weights(TestResults& results) {
    ModelWeights weights;
    weights.put("unused.encoder.blocks.0.conv.weight", Tensor{});
    weights.put("unused.encoder.fc.bias", Tensor{});
    weights.put("talker.model.norm.weight", Tensor{});

    const ModelWeightsEraseStats stats = weights.erase_with_prefix("unused.encoder.");

    AILA_EXPECT_EQ_SIZE(results, stats.count, 2);
    AILA_EXPECT_EQ_SIZE(results, stats.bytes, 0);
    AILA_EXPECT_EQ_SIZE(results, weights.size(), 1);
    AILA_EXPECT_TRUE(results, !weights.has("unused.encoder.blocks.0.conv.weight"));
    AILA_EXPECT_TRUE(results, !weights.has("unused.encoder.fc.bias"));
    AILA_EXPECT_TRUE(results, weights.has("talker.model.norm.weight"));
}

void erase_with_prefix_ignores_empty_prefix(TestResults& results) {
    ModelWeights weights;
    weights.put("unused.encoder.fc.bias", Tensor{});
    weights.put("talker.model.norm.weight", Tensor{});

    const ModelWeightsEraseStats stats = weights.erase_with_prefix("");

    AILA_EXPECT_EQ_SIZE(results, stats.count, 0);
    AILA_EXPECT_EQ_SIZE(results, stats.bytes, 0);
    AILA_EXPECT_EQ_SIZE(results, weights.size(), 2);
    AILA_EXPECT_TRUE(results, weights.has("unused.encoder.fc.bias"));
    AILA_EXPECT_TRUE(results, weights.has("talker.model.norm.weight"));
}

void test_lazy_loading_synthetic(TestResults& results) {
    fs::path temp_dir = fs::temp_directory_path() / "aila_safetensors_lazy_test";
    fs::remove_all(temp_dir);
    fs::create_directories(temp_dir);

    const std::string qstate_json = "{\"quant_type\":\"nf4\",\"dtype\":\"bfloat16\",\"blocksize\":64,\"shape\":[8,8]}";
    const size_t qstate_bytes = qstate_json.size();

    size_t offset = 0;
    size_t o1_start = offset; offset += 32; size_t o1_end = offset;
    size_t o2_start = offset; offset += 32; size_t o2_end = offset;
    size_t o3_start = offset; offset += 4;  size_t o3_end = offset;
    size_t o4_start = offset; offset += 64; size_t o4_end = offset;
    size_t o5_start = offset; offset += qstate_bytes; size_t o5_end = offset;

    std::string header = "{"
        "\"sample_weight\":{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[" + std::to_string(o1_start) + "," + std::to_string(o1_end) + "]},"
        "\"linear.weight\":{\"dtype\":\"U8\",\"shape\":[8,4],\"data_offsets\":[" + std::to_string(o2_start) + "," + std::to_string(o2_end) + "]},"
        "\"linear.weight.absmax\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[" + std::to_string(o3_start) + "," + std::to_string(o3_end) + "]},"
        "\"linear.weight.quant_map\":{\"dtype\":\"F32\",\"shape\":[16],\"data_offsets\":[" + std::to_string(o4_start) + "," + std::to_string(o4_end) + "]},"
        "\"linear.weight.quant_state.bitsandbytes__nf4\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(qstate_bytes) + "],\"data_offsets\":[" + std::to_string(o5_start) + "," + std::to_string(o5_end) + "]}"
    "}";

    size_t unpadded_len = header.size();
    size_t padded_len = ((unpadded_len + 7) / 8) * 8;
    header.append(padded_len - unpadded_len, ' ');

    uint64_t header_len = header.size();
    std::vector<uint8_t> payload(offset, 0);

    float* sample_floats = reinterpret_cast<float*>(payload.data() + o1_start);
    for (int i = 0; i < 8; ++i) {
        sample_floats[i] = static_cast<float>(i + 1);
    }
    std::memcpy(payload.data() + o5_start, qstate_json.data(), qstate_bytes);

    fs::path safetensors_path = temp_dir / "model.safetensors";
    {
        std::ofstream out(safetensors_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&header_len), 8);
        out.write(header.data(), header.size());
        out.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    }

    try {
        Context ctx;
        {
            ModelWeights weights = LoadModelWeightsLazy(temp_dir.string(), &ctx);
            AILA_EXPECT_EQ_SIZE(results, weights.size(), 0);
            AILA_EXPECT_EQ_SIZE(results, weights.host_size(), 5);
            AILA_EXPECT_TRUE(results, weights.has_host("sample_weight"));
            AILA_EXPECT_TRUE(results, !weights.has("sample_weight"));

            HostTensorView v = weights.host_view("sample_weight");
            AILA_EXPECT_TRUE(results, v.valid());
            AILA_EXPECT_EQ_SIZE(results, v.shape.size(), 2);
            AILA_EXPECT_EQ_SIZE(results, v.shape[0], 2);
            AILA_EXPECT_EQ_SIZE(results, v.shape[1], 4);
            AILA_EXPECT_EQ_SIZE(results, v.bytes, 32);
            const float* v_floats = reinterpret_cast<const float*>(v.data());
            AILA_EXPECT_TRUE(results, v_floats != nullptr);
            if (v_floats) {
                AILA_EXPECT_TRUE(results, v_floats[0] == 1.0f);
                AILA_EXPECT_TRUE(results, v_floats[7] == 8.0f);
            }

            Bnb4BitHostWeightRef bnb_ref;
            std::string bnb_err;
            bool bnb_ok = LoadBnb4BitHostRef(weights, "linear.weight", bnb_ref, &bnb_err);
            AILA_EXPECT_TRUE(results, bnb_ok);
            AILA_EXPECT_TRUE(results, bnb_ref.valid());
            AILA_EXPECT_TRUE(results, bnb_ref.quant_state.quant_type == "nf4");
            AILA_EXPECT_EQ_SIZE(results, bnb_ref.quant_state.blocksize, 64);
            AILA_EXPECT_EQ_SIZE(results, bnb_ref.quant_state.shape.size(), 2);
            AILA_EXPECT_EQ_SIZE(results, bnb_ref.quant_state.shape[0], 8);
            AILA_EXPECT_EQ_SIZE(results, bnb_ref.quant_state.shape[1], 8);

            Tensor& uploaded = weights.upload("sample_weight");
            AILA_EXPECT_EQ_SIZE(results, weights.size(), 1);
            AILA_EXPECT_TRUE(results, weights.has("sample_weight"));
            AILA_EXPECT_TRUE(results, &uploaded == &weights.get("sample_weight"));
            AILA_EXPECT_EQ_SIZE(results, uploaded.shape().size(), 2);
            AILA_EXPECT_EQ_SIZE(results, uploaded.shape()[0], 2);
            AILA_EXPECT_EQ_SIZE(results, uploaded.shape()[1], 4);
        }
    } catch (const std::exception& e) {
        std::cout << "[SafeTensorsTests] Note: GPU context / upload test skipped: " << e.what() << "\n";
    }

    fs::remove_all(temp_dir);
}

static std::string resolve_qwen4exp_model_dir(const std::string& cli_model_dir = {}) {
    return aila::test::resolve_fixture_path(cli_model_dir, "AILA_QWEN4EXP_MODEL_DIR");
}

bool test_lazy_loading_real_qwen4exp_if_present(TestResults& results, const std::string& cli_model_dir) {
    const std::string model_dir = resolve_qwen4exp_model_dir(cli_model_dir);
    if (model_dir.empty() || !fs::exists(model_dir) || !fs::exists(model_dir + "/model.safetensors.index.json")) {
        std::cout << "[SafeTensorsTests] Real model directory not found, skipping real model lazy load\n";
        return false;
    }

    ModelWeights weights = LoadModelWeightsLazy(model_dir);
    AILA_EXPECT_EQ_SIZE(results, weights.size(), 0);
    AILA_EXPECT_TRUE(results, weights.host_size() == 4997);
    AILA_EXPECT_TRUE(results, weights.mmaps().size() == 131);

    const std::string test_tensor = "model.language_model.layers.0.linear_attn.in_proj_a.weight";
    AILA_EXPECT_TRUE(results, weights.has_host(test_tensor));
    AILA_EXPECT_TRUE(results, !weights.has(test_tensor));

    Bnb4BitHostWeightRef ref;
    std::string err;
    bool ok = LoadBnb4BitHostRef(weights, test_tensor, ref, &err);
    AILA_EXPECT_TRUE(results, ok);
    AILA_EXPECT_TRUE(results, ref.valid());
    AILA_EXPECT_TRUE(results, ref.quant_state.quant_type == "nf4");
    AILA_EXPECT_TRUE(results, ref.quant_state.nested);
    AILA_EXPECT_EQ_SIZE(results, ref.quant_state.blocksize, 64);
    AILA_EXPECT_TRUE(results, ref.absmax_codes_ptr() != nullptr);
    AILA_EXPECT_TRUE(results, ref.quant_map_ptr() != nullptr);

    std::cout << "[SafeTensorsTests] Real Qwen4Exp lazy loading verified: 131 shards, "
              << weights.host_size() << " tensors indexed without uploading to GPU.\n";
    return true;
}

struct ScopedTempDir {
    fs::path path;
    explicit ScopedTempDir(const std::string& name)
        : path(fs::temp_directory_path() / name) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_raw_file(const fs::path& file_path, const void* data, size_t size) {
    std::ofstream out(file_path, std::ios::binary);
    if (size > 0) {
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
}

void write_safetensors_file(const fs::path& file_path,
                            const std::string& header_json,
                            const std::vector<uint8_t>& payload,
                            uint64_t* header_size_override = nullptr) {
    const uint64_t header_len =
        header_size_override ? *header_size_override : static_cast<uint64_t>(header_json.size());
    std::ofstream out(file_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    if (!header_json.empty()) {
        out.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    }
    if (!payload.empty()) {
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
}

std::string json_escape_string(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (char c : input) {
        if (c == '\\') {
            out += "\\\\";
        } else if (c == '"') {
            out += "\\\"";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

template <typename Fn>
bool throws_runtime_error(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

std::unique_ptr<Context> try_create_context() {
    try {
        return std::make_unique<Context>();
    } catch (const std::exception&) {
        return nullptr;
    }
}

void test_parse_header_validation(TestResults& results) {
    {
        std::unordered_map<std::string, TensorMeta> meta;
        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            ParseHeader("{\"w\":{\"dtype\":\"F32\",\"shape\":[-1,4],\"data_offsets\":[0,16]}}",
                        meta);
        }));
        AILA_EXPECT_EQ_SIZE(results, meta.size(), 0);
    }

    {
        std::unordered_map<std::string, TensorMeta> meta;
        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            ParseHeader(
                "{\"w\":{\"dtype\":\"F32\",\"shape\":[1,1,1,1,1,1,1,1,1],\"data_offsets\":[0,4]}}",
                meta);
        }));
        AILA_EXPECT_EQ_SIZE(results, meta.size(), 0);
    }

    {
        std::unordered_map<std::string, TensorMeta> meta;
        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            ParseHeader("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-4,0]}}", meta);
        }));
    }

    {
        std::unordered_map<std::string, TensorMeta> meta;
        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            ParseHeader("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,4]}}", meta);
        }));
    }

    {
        std::unordered_map<std::string, TensorMeta> meta;
        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            ParseHeader("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0]}}", meta);
        }));
    }

    {
        std::unordered_map<std::string, TensorMeta> meta;
        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            ParseHeader("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4,8]}}", meta);
        }));
    }
}

void test_header_bounds_validation(TestResults& results) {
    auto ctx = try_create_context();

    // 1. Zero-byte (empty) file
    {
        ScopedTempDir dir("aila_st_empty_file");
        const fs::path st_path = dir.path / "model.safetensors";
        write_raw_file(st_path, nullptr, 0);

        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(dir.path.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadSafetensors(st_path.string(), *ctx);
            }));
        }
    }

    // 2. Truncated (< 8 bytes) file
    {
        ScopedTempDir dir("aila_st_truncated_file");
        const fs::path st_path = dir.path / "model.safetensors";
        const uint8_t bytes[4] = {1, 2, 3, 4};
        write_raw_file(st_path, bytes, sizeof(bytes));

        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(dir.path.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadSafetensors(st_path.string(), *ctx);
            }));
        }
    }

    // 3. Unsigned wrap header_size (UINT64_MAX - 3)
    {
        ScopedTempDir dir("aila_st_wrap_header");
        const fs::path st_path = dir.path / "model.safetensors";
        uint64_t bad_size = std::numeric_limits<uint64_t>::max() - 3ULL;
        write_safetensors_file(st_path, "{}", {}, &bad_size);

        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(dir.path.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadSafetensors(st_path.string(), *ctx);
            }));
        }
    }

    // 4. header_size larger than remaining file bytes
    {
        ScopedTempDir dir("aila_st_oob_header");
        const fs::path st_path = dir.path / "model.safetensors";
        uint64_t bad_size = 4096;
        write_safetensors_file(st_path, "{}", {}, &bad_size);

        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(dir.path.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadSafetensors(st_path.string(), *ctx);
            }));
        }
    }

    // 5. header_size exceeding maximum allowed cap (100 MiB)
    {
        ScopedTempDir dir("aila_st_huge_header");
        const fs::path st_path = dir.path / "model.safetensors";
        uint64_t bad_size = 100ULL * 1024ULL * 1024ULL + 1ULL;
        write_safetensors_file(st_path, "{}", {}, &bad_size);

        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(dir.path.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadSafetensors(st_path.string(), *ctx);
            }));
        }
    }
}

void test_tensor_span_and_shape_validation(TestResults& results) {
    auto ctx = try_create_context();

    // 1. data_offsets end beyond mapped file size
    {
        ScopedTempDir dir("aila_st_oob_offsets");
        const fs::path st_path = dir.path / "model.safetensors";
        write_safetensors_file(
            st_path,
            "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}",
            std::vector<uint8_t>(8, 0));

        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(dir.path.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadSafetensors(st_path.string(), *ctx);
            }));
        }
    }

    // 2. Shape-to-offset byte mismatch (span larger than shape * dtype)
    {
        ScopedTempDir dir("aila_st_mismatch_larger");
        const fs::path st_path = dir.path / "model.safetensors";
        write_safetensors_file(
            st_path,
            "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,16]}}",
            std::vector<uint8_t>(16, 0));

        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(dir.path.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadSafetensors(st_path.string(), *ctx);
            }));
        }
    }

    // 3. Shape-to-offset byte mismatch (span smaller than shape * dtype)
    {
        ScopedTempDir dir("aila_st_mismatch_smaller");
        const fs::path st_path = dir.path / "model.safetensors";
        write_safetensors_file(
            st_path,
            "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,8]}}",
            std::vector<uint8_t>(16, 0));

        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(dir.path.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadSafetensors(st_path.string(), *ctx);
            }));
        }
    }

    // 4. Shape product overflow
    {
        ScopedTempDir dir("aila_st_shape_overflow");
        const fs::path st_path = dir.path / "model.safetensors";
        write_safetensors_file(
            st_path,
            "{\"w\":{\"dtype\":\"F32\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,16]}}",
            std::vector<uint8_t>(16, 0));

        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(dir.path.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadSafetensors(st_path.string(), *ctx);
            }));
        }
    }

    // 5. Over-rank shape (> MAX_DIMS)
    {
        ScopedTempDir dir("aila_st_over_rank");
        const fs::path st_path = dir.path / "model.safetensors";
        write_safetensors_file(
            st_path,
            "{\"w\":{\"dtype\":\"F32\",\"shape\":[1,1,1,1,1,1,1,1,1],\"data_offsets\":[0,4]}}",
            std::vector<uint8_t>(4, 0));

        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(dir.path.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadSafetensors(st_path.string(), *ctx);
            }));
        }
    }

    // 6. Zero-byte metadata tensors (shape [0] and shape []) remain supported
    {
        ScopedTempDir dir("aila_st_zero_byte_meta");
        const fs::path st_path = dir.path / "model.safetensors";
        write_safetensors_file(
            st_path,
            "{"
            "\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
            "\"w.quant_state.bitsandbytes__nf4\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[8,8]},"
            "\"w.empty_marker\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[8,8]}"
            "}",
            std::vector<uint8_t>(8, 0));

        ModelWeights lazy = LoadModelWeightsLazy(dir.path.string());
        AILA_EXPECT_EQ_SIZE(results, lazy.host_size(), 3);
        AILA_EXPECT_EQ_SIZE(results, lazy.host_view("w").bytes, 8);
        AILA_EXPECT_EQ_SIZE(results, lazy.host_view("w.quant_state.bitsandbytes__nf4").bytes, 0);
        AILA_EXPECT_EQ_SIZE(results, lazy.host_view("w.empty_marker").bytes, 0);

        if (ctx) {
            ModelWeights eager = LoadSafetensors(st_path.string(), *ctx);
            AILA_EXPECT_EQ_SIZE(results, eager.size(), 1);
            AILA_EXPECT_TRUE(results, eager.has("w"));
        }
    }
}

void test_shard_path_containment(TestResults& results) {
    auto ctx = try_create_context();

    ScopedTempDir root("aila_st_shard_containment");
    const fs::path model_dir = root.path / "model";
    fs::create_directories(model_dir);

    const std::string valid_header =
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    const std::vector<uint8_t> valid_payload(8, 0);

    const fs::path outside_shard = root.path / "outside.safetensors";
    write_safetensors_file(outside_shard, valid_header, valid_payload);

    const fs::path inside_shard = model_dir / "model-00001-of-00001.safetensors";
    write_safetensors_file(inside_shard, valid_header, valid_payload);

    auto write_index = [&](const std::string& shard_entry) {
        const std::string index_json =
            "{\"weight_map\":{\"w\":\"" + json_escape_string(shard_entry) + "\"}}";
        const fs::path index_path = model_dir / "model.safetensors.index.json";
        write_raw_file(index_path, index_json.data(), index_json.size());
    };

    // 1. Parent directory traversal (../outside.safetensors)
    {
        write_index("../outside.safetensors");
        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(model_dir.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadModelWeightsFromDir(model_dir.string(), *ctx);
            }));
        }
    }

    // 2. Absolute shard path
    {
        write_index(outside_shard.string());
        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(model_dir.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadModelWeightsFromDir(model_dir.string(), *ctx);
            }));
        }
    }

    // 3. Empty shard name
    {
        write_index("");
        AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
            (void)LoadModelWeightsLazy(model_dir.string());
        }));
        if (ctx) {
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadModelWeightsFromDir(model_dir.string(), *ctx);
            }));
        }
    }

    // 4. Symlink inside model_dir pointing outside model_dir
    {
        const fs::path escape_link = model_dir / "escape_link.safetensors";
        std::error_code ec;
        fs::create_symlink(outside_shard, escape_link, ec);
        if (!ec) {
            write_index("escape_link.safetensors");
            AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                (void)LoadModelWeightsLazy(model_dir.string());
            }));
            if (ctx) {
                AILA_EXPECT_TRUE(results, throws_runtime_error([&] {
                    (void)LoadModelWeightsFromDir(model_dir.string(), *ctx);
                }));
            }
            fs::remove(escape_link, ec);
        }
    }

    // 5. Valid sharded model inside model_dir (absolute and relative model_dir)
    {
        write_index("model-00001-of-00001.safetensors");
        ModelWeights lazy_abs = LoadModelWeightsLazy(model_dir.string());
        AILA_EXPECT_EQ_SIZE(results, lazy_abs.host_size(), 1);
        AILA_EXPECT_TRUE(results, lazy_abs.has_host("w"));

        if (ctx) {
            ModelWeights eager_abs = LoadModelWeightsFromDir(model_dir.string(), *ctx);
            AILA_EXPECT_EQ_SIZE(results, eager_abs.size(), 1);
            AILA_EXPECT_TRUE(results, eager_abs.has("w"));
        }

        // Relative model_dir path
        const fs::path orig_cwd = fs::current_path();
        fs::current_path(root.path);
        try {
            ModelWeights lazy_rel = LoadModelWeightsLazy("model");
            AILA_EXPECT_EQ_SIZE(results, lazy_rel.host_size(), 1);
            AILA_EXPECT_TRUE(results, lazy_rel.has_host("w"));
            if (ctx) {
                ModelWeights eager_rel = LoadModelWeightsFromDir("model", *ctx);
                AILA_EXPECT_EQ_SIZE(results, eager_rel.size(), 1);
                AILA_EXPECT_TRUE(results, eager_rel.has("w"));
            }
        } catch (...) {
            fs::current_path(orig_cwd);
            throw;
        }
        fs::current_path(orig_cwd);
    }
}

} // namespace

void test_mlx_affine_synthetic(TestResults& results) {
    fs::path temp_dir = fs::temp_directory_path() / "aila_safetensors_mlx_test";
    fs::remove_all(temp_dir);
    fs::create_directories(temp_dir);

    // 4-bit MLX affine: N=4, K=128, group_size=64 -> weight U32 [4,16] (256B), scales/biases BF16 [4,2] (16B each)
    size_t offset = 0;
    size_t w_start = offset; offset += 4 * 16 * 4; size_t w_end = offset;
    size_t s_start = offset; offset += 4 * 2 * 2;  size_t s_end = offset;
    size_t b_start = offset; offset += 4 * 2 * 2;  size_t b_end = offset;

    std::string header = "{"
        "\"model.layers.0.mlp.down_proj.weight\":{\"dtype\":\"U32\",\"shape\":[4,16],\"data_offsets\":[" + std::to_string(w_start) + "," + std::to_string(w_end) + "]},"
        "\"model.layers.0.mlp.down_proj.scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[" + std::to_string(s_start) + "," + std::to_string(s_end) + "]},"
        "\"model.layers.0.mlp.down_proj.biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[" + std::to_string(b_start) + "," + std::to_string(b_end) + "]}"
    "}";
    size_t unpadded_len = header.size();
    size_t padded_len = ((unpadded_len + 7) / 8) * 8;
    header.append(padded_len - unpadded_len, ' ');

    uint64_t header_len = header.size();
    std::vector<uint8_t> payload(offset, 0);
    auto* w_u32 = reinterpret_cast<uint32_t*>(payload.data() + w_start);
    for (int i = 0; i < 4 * 16; ++i) {
        w_u32[i] = 0x76543210u ^ static_cast<uint32_t>(i);
    }

    fs::path safetensors_path = temp_dir / "model.safetensors";
    {
        std::ofstream out(safetensors_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&header_len), 8);
        out.write(header.data(), header.size());
        out.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    }

    try {
        Context ctx;
        {
            ModelWeights weights = LoadModelWeightsLazy(temp_dir.string(), &ctx);
            AILA_EXPECT_EQ_SIZE(results, weights.host_size(), 3);
            AILA_EXPECT_TRUE(results, weights.has_host("model.layers.0.mlp.down_proj.weight"));
            AILA_EXPECT_TRUE(results, weights.host_view("model.layers.0.mlp.down_proj.weight").dtype == DT_U32);

            MlxAffineWeightRef ref;
            std::string err;
            bool ok = LoadMlxAffineWeightRef(
                ctx, weights, "model.layers.0.mlp.down_proj.weight", ref,
                /*default_bits=*/4, /*default_group_size=*/64, &err);
            AILA_EXPECT_TRUE(results, ok);
            AILA_EXPECT_TRUE(results, ref.valid());
            AILA_EXPECT_EQ_SIZE(results, ref.bits, 4);
            AILA_EXPECT_EQ_SIZE(results, ref.group_size, 64);
            AILA_EXPECT_EQ_SIZE(results, ref.out_features, 4);
            AILA_EXPECT_EQ_SIZE(results, ref.in_features, 128);
            AILA_EXPECT_TRUE(results, ref.packed_weight->dtype() == aila::DType::u32);
            AILA_EXPECT_TRUE(results, ref.scales->dtype() == aila::DType::bf16);
            AILA_EXPECT_TRUE(results, ref.biases->dtype() == aila::DType::bf16);
        }
    } catch (const std::exception& e) {
        std::cout << "[SafeTensorsTests] Note: MLX GPU upload test skipped: " << e.what() << "\n";
    }

    fs::remove_all(temp_dir);
}

int main(int argc, char** argv) {
    std::string cli_model_dir;
    bool real_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            cli_model_dir = argv[++i];
        } else if (arg == "--real-only") {
            real_only = true;
        }
    }

    TestResults results;
    bool ran_real = false;
    if (real_only) {
        ran_real = test_lazy_loading_real_qwen4exp_if_present(results, cli_model_dir);
    } else {
        erase_with_prefix_removes_only_matching_weights(results);
        erase_with_prefix_ignores_empty_prefix(results);
        test_lazy_loading_synthetic(results);
        test_mlx_affine_synthetic(results);
        test_parse_header_validation(results);
        test_header_bounds_validation(results);
        test_tensor_span_and_shape_validation(results);
        test_shard_path_containment(results);
        ran_real = test_lazy_loading_real_qwen4exp_if_present(results, cli_model_dir);
    }


    std::cout << "AilaSafeTensorsTests: " << results.passed
              << " passed, " << results.failed << " failed\n";
    if (results.failed > 0) {
        return 1;
    }
    if (real_only && !ran_real) {
        return aila::test::kSkipReturnCode;
    }
    return 0;
}
