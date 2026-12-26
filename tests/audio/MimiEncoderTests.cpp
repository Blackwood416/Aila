#include "../TestCommon.hpp"
#include "audio/MimiEncoder.hpp"
#include "simdjson.h"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <vector>
#include <string>
#include <cmath>
#include <cstdlib>

namespace fs = std::filesystem;

namespace {

struct TestContext {
    int passed = 0;
    int failed = 0;
};

TestContext g_ctx;

#define EXPECT_TRUE(cond) \
    do { \
        if (cond) { \
            g_ctx.passed++; \
        } else { \
            g_ctx.failed++; \
            std::cerr << __FILE__ << ":" << __LINE__ << ": EXPECT_TRUE failed: " << #cond << std::endl; \
        } \
    } while (0)

#define EXPECT_EQ(a, b) \
    do { \
        if ((a) == (b)) { \
            g_ctx.passed++; \
        } else { \
            g_ctx.failed++; \
            std::cerr << __FILE__ << ":" << __LINE__ << ": EXPECT_EQ failed: " << #a << " (" << (a) << ") != " << #b << " (" << (b) << ")" << std::endl; \
        } \
    } while (0)

std::string resolve_mimi_weights_path(const std::string& cli_model) {
    const std::string resolved = aila::test::resolve_fixture_path(
        cli_model,
        {"AILA_MIMI_MODEL_PATH", "AILA_TTS_MODEL_DIR"},
        "models/Qwen3-TTS-12Hz-0.6B-Base/speech_tokenizer/model.safetensors");
    if (resolved.empty()) {
        return {};
    }
    const fs::path path(resolved);
    if (fs::is_directory(path)) {
        return (path / "speech_tokenizer" / "model.safetensors").string();
    }
    return resolved;
}

} // anonymous namespace

bool test_error_handling(const std::string& model_safetensors) {
    std::cout << "[Test] MimiEncoder: error handling..." << std::endl;
    aila::audio::MimiEncoder enc;
    TTSReferenceCodes codes;
    std::string err;

    // 1. Encode before loading weights
    std::vector<float> dummy(2048, 0.0f);
    EXPECT_TRUE(!enc.encode(dummy.data(), dummy.size(), codes, &err));

    // 2. Load from invalid path
    EXPECT_TRUE(!enc.loadWeights("invalid_path/model.safetensors", &err));

    if (model_safetensors.empty() || !fs::exists(model_safetensors)) {
        std::cout << "[SKIP] Mimi model weights not found at '" << model_safetensors
                  << "' (set AILA_MIMI_MODEL_PATH or AILA_TTS_MODEL_DIR, or pass --model <path>)."
                  << std::endl;
        return false;
    }

    // 3. Load actual model weights
    bool loaded = enc.loadWeights(model_safetensors, &err);
    if (!loaded) {
        std::cerr << "Failed to load " << model_safetensors << ": " << err << std::endl;
    }
    EXPECT_TRUE(loaded);
    EXPECT_TRUE(enc.isLoaded());

    // 4. Short audio (< 1024 samples)
    std::vector<float> short_audio(500, 0.0f);
    EXPECT_TRUE(!enc.encode(short_audio.data(), short_audio.size(), codes, &err));
    return true;
}

bool test_golden_alignment(const std::string& model_safetensors,
                           const std::string& golden_path,
                           const std::string& wav24k_path,
                           const std::string& ref_wav_path) {
    std::cout << "[Test] MimiEncoder: golden codes 368/368 alignment..." << std::endl;
    if (model_safetensors.empty() || !fs::exists(model_safetensors)) {
        std::cout << "[SKIP] Mimi model weights not found: " << model_safetensors << std::endl;
        return false;
    }
    if (wav24k_path.empty() || !fs::exists(wav24k_path)) {
        std::cout << "[SKIP] 24kHz PCM oracle fixture not found at '" << wav24k_path
                  << "' (set AILA_MIMI_WAV24K_PATH or pass --wav24k <path>)." << std::endl;
        return false;
    }
    if (ref_wav_path.empty() || !fs::exists(ref_wav_path)) {
        std::cout << "[SKIP] Reference WAV fixture not found at '" << ref_wav_path
                  << "' (set AILA_TTS_REF_WAV or pass --ref-wav <path>)." << std::endl;
        return false;
    }

    aila::audio::MimiEncoder enc;
    std::string err;
    if (!enc.loadWeights(model_safetensors, &err)) {
        std::cerr << "Failed to load weights: " << err << std::endl;
        g_ctx.failed++;
        return true;
    }

    // Load golden json
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    auto json_err = parser.load(golden_path).get(doc);
    if (json_err) {
        std::cerr << "CRITICAL: Failed to load golden json " << golden_path << ": " << simdjson::error_message(json_err) << std::endl;
        g_ctx.failed++;
        return true;
    }

    simdjson::dom::element root_elem;
    if (doc["ref_test.wav"].get(root_elem)) {
        std::cerr << "CRITICAL: Malformed golden json (missing ref_test.wav key)" << std::endl;
        g_ctx.failed++;
        return true;
    }

    int64_t expected_frames = 0;
    int64_t expected_codebooks = 0;
    if (root_elem["frames"].get(expected_frames) || root_elem["codebooks"].get(expected_codebooks)) {
        std::cerr << "CRITICAL: Malformed golden json" << std::endl;
        g_ctx.failed++;
        return true;
    }
    EXPECT_EQ(expected_frames, 23);
    EXPECT_EQ(expected_codebooks, 16);

    std::vector<int32_t> golden_codes;
    golden_codes.reserve(expected_frames * expected_codebooks);
    for (simdjson::dom::element frame_elem : root_elem["codes"]) {
        for (simdjson::dom::element code_elem : frame_elem) {
            int64_t c = 0;
            if (!code_elem.get(c)) {
                golden_codes.push_back(static_cast<int32_t>(c));
            }
        }
    }
    EXPECT_EQ(golden_codes.size(), 368);

    // 1. Test with exact 24kHz samples (PCM direct)
    std::ifstream bin_file(wav24k_path, std::ios::binary);
    if (bin_file.is_open()) {
        std::vector<float> wav24k(43200);
        bin_file.read(reinterpret_cast<char*>(wav24k.data()), 43200 * sizeof(float));
        TTSReferenceCodes exact_codes;
        bool ok_exact = enc.encode(wav24k.data(), wav24k.size(), exact_codes, &err);
        EXPECT_TRUE(ok_exact);
        EXPECT_EQ(exact_codes.frames, 23);
        EXPECT_EQ(exact_codes.codebooks, 16);
        EXPECT_EQ(exact_codes.codes.size(), 368);
        int mismatch_count = 0;
        for (size_t i = 0; i < 368 && i < exact_codes.codes.size() && i < golden_codes.size(); ++i) {
            if (exact_codes.codes[i] != golden_codes[i]) {
                mismatch_count++;
            }
        }
        EXPECT_EQ(mismatch_count, 0);
    } else {
        std::cerr << "Could not open " << wav24k_path << std::endl;
        g_ctx.failed++;
    }

    // 2. Test encodeFromFile with 32kHz ref_test.wav
    TTSReferenceCodes file_codes;
    bool ok_file = enc.encodeFromFile(ref_wav_path, file_codes, &err);
    if (!ok_file) {
        std::cerr << "Failed to encode " << ref_wav_path << ": " << err << std::endl;
        g_ctx.failed++;
        return true;
    }
    EXPECT_EQ(file_codes.frames, 23);
    EXPECT_EQ(file_codes.codebooks, 16);
    EXPECT_EQ(file_codes.codes.size(), 368);

    int file_mismatch_count = 0;
    for (size_t i = 0; i < 368 && i < file_codes.codes.size() && i < golden_codes.size(); ++i) {
        if (file_codes.codes[i] != golden_codes[i]) {
            file_mismatch_count++;
        }
    }
    std::cout << "[Test] " << ref_wav_path << " (32k -> 24k) mismatch vs golden: " << file_mismatch_count << " / 368" << std::endl;
    EXPECT_EQ(file_mismatch_count, 0);
    return true;
}

int main(int argc, char** argv) {
    std::string cli_model;
    std::string cli_golden;
    std::string cli_wav24k;
    std::string cli_ref_wav;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            cli_model = argv[++i];
        } else if (arg == "--golden" && i + 1 < argc) {
            cli_golden = argv[++i];
        } else if (arg == "--wav24k" && i + 1 < argc) {
            cli_wav24k = argv[++i];
        } else if (arg == "--ref-wav" && i + 1 < argc) {
            cli_ref_wav = argv[++i];
        }
    }

    const std::string model_safetensors = resolve_mimi_weights_path(cli_model);
    const std::string golden_path = aila::test::resolve_fixture_path(
        cli_golden, "AILA_MIMI_GOLDEN_PATH", "tests/audio/data/ref_codes_golden.json");
    const std::string wav24k_path = aila::test::resolve_fixture_path(
        cli_wav24k, "AILA_MIMI_WAV24K_PATH", "tmp/icl_oracle/ref_test_wav24k.bin");
    const std::string ref_wav_path = aila::test::resolve_fixture_path(
        cli_ref_wav, "AILA_TTS_REF_WAV", "ref_test.wav");

    const bool ran_model_error_handling = test_error_handling(model_safetensors);
    if (g_ctx.failed > 0) {
        std::cout << "AilaMimiEncoderTests: " << g_ctx.passed << " passed, " << g_ctx.failed << " failed" << std::endl;
        return 1;
    }
    const bool ran_golden = ran_model_error_handling &&
                            test_golden_alignment(model_safetensors, golden_path, wav24k_path, ref_wav_path);

    std::cout << "AilaMimiEncoderTests: " << g_ctx.passed << " passed, " << g_ctx.failed << " failed" << std::endl;
    if (g_ctx.failed > 0) {
        return 1;
    }
    if (!ran_model_error_handling || !ran_golden) {
        return aila::test::kSkipReturnCode;
    }
    return 0;
}
