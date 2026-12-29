#include "../TestCommon.hpp"
#include "engine/Engine.hpp"
#include "core/Context.hpp"
#include "models/audio/Qwen3TTSBackend.hpp"
#include "utils/ModelSpec.hpp"
#include "audio/AudioPreprocessor.hpp"
#include <filesystem>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <numeric>
#include <mutex>
#include <memory>
#include <string_view>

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
            std::cerr << __FILE__ << ":" << __LINE__ << ": EXPECT_EQ failed: " << #a << " != " << #b << std::endl; \
        } \
    } while (0)

#define EXPECT_GE(a, b) \
    do { \
        if ((a) >= (b)) { \
            g_ctx.passed++; \
        } else { \
            g_ctx.failed++; \
            std::cerr << __FILE__ << ":" << __LINE__ << ": EXPECT_GE failed: " << #a << " (" << (a) << ") < " << #b << " (" << (b) << ")" << std::endl; \
        } \
    } while (0)

struct TraceCounts {
    size_t copy_h2d_wait = 0;
    size_t queue_wait = 0;
    size_t usm_free = 0;

    void reset() {
        copy_h2d_wait = 0;
        queue_wait = 0;
        usm_free = 0;
    }
};

class CountingTraceSink final : public aila::diagnostics::ExecutionTraceSink {
public:
    explicit CountingTraceSink(std::shared_ptr<TraceCounts> counts)
        : counts_(std::move(counts)) {}

    void WriteAndFlush(std::string_view record) override {
        if (!counts_) return;
        // Count scope-begin events only so each operation is counted once.
        if (record.find("\"event\":\"begin\"") == std::string_view::npos) return;
        if (record.find("\"operation\":\"copy_h2d_wait\"") != std::string_view::npos) {
            counts_->copy_h2d_wait++;
        } else if (record.find("\"operation\":\"queue_wait\"") != std::string_view::npos) {
            counts_->queue_wait++;
        } else if (record.find("\"operation\":\"usm_free\"") != std::string_view::npos) {
            counts_->usm_free++;
        }
    }

private:
    std::shared_ptr<TraceCounts> counts_;
};

} // anonymous namespace

void test_tokenization_helper(const std::string& model_dir) {
    std::cout << "[Test] TTS Tokenization helper purity..." << std::endl;
    InferenceEngine engine;
    bool ok = engine.init(model_dir, 4096);
    EXPECT_TRUE(ok);
    if (!ok) return;

    std::string text = "你好，世界。";
    std::string ref_text = "这是一个错事。";

    std::vector<int> tokens = engine.tokenize_tts_text(text);
    std::vector<int> ref_tokens = engine.tokenize_tts_text(ref_text);

    EXPECT_EQ(tokens.size(), static_cast<size_t>(4));
    EXPECT_EQ(ref_tokens.size(), static_cast<size_t>(4));

    // Ensure no ChatML tags (151644, 151645) are embedded
    for (int t : tokens) {
        EXPECT_TRUE(t != 151644 && t != 151645);
    }
    for (int t : ref_tokens) {
        EXPECT_TRUE(t != 151644 && t != 151645);
    }
}

void test_blocking_streaming_e2e_parity_and_rms(const std::string& model_dir,
                                                const std::string& ref_wav_path) {
    std::cout << "[Test] TTS E2E Blocking vs Streaming parity and RMS validation..." << std::endl;
    InferenceEngine engine;
    bool ok = engine.init(model_dir, 4096);
    EXPECT_TRUE(ok);
    if (!ok) return;

    GenerationConfig gen_cfg;
    gen_cfg.do_sample = true;
    gen_cfg.temperature = 0.7f;
    gen_cfg.top_k = 15;
    gen_cfg.top_p = 0.95f;
    gen_cfg.repetition_penalty = 1.05f;
    gen_cfg.use_fixed_seed = true;
    gen_cfg.sampling_seed = 42;

    // 1. Run Blocking ICL
    std::vector<float> blocking_samples;
    bool b_ok = engine.synthesizeSpeech(
        "你好，世界。",
        ref_wav_path,
        "", // speaker_name
        "", // instruct
        "chinese",
        gen_cfg,
        blocking_samples,
        "这是一个错事。",
        VoiceCloneMode::Icl
    );
    EXPECT_TRUE(b_ok);
    EXPECT_TRUE(!blocking_samples.empty());

    // 2. Run Streaming ICL with fixed seed
    std::vector<float> streaming_samples;
    std::mutex stream_mtx;
    auto worker = engine.synthesizeSpeechStream(
        "你好，世界。",
        ref_wav_path,
        "", // speaker_name
        "", // instruct
        "chinese",
        gen_cfg,
        [&](const float* chunk, int count) {
            if (count > 0) {
                std::lock_guard<std::mutex> lock(stream_mtx);
                streaming_samples.insert(streaming_samples.end(), chunk, chunk + count);
            }
        },
        4, // batch frames
        "这是一个错事。",
        VoiceCloneMode::Icl
    );
    worker.join();

    EXPECT_TRUE(!streaming_samples.empty());
    EXPECT_EQ(blocking_samples.size(), streaming_samples.size());

    // 3. Verify sample correlation between blocking and streaming
    double dot_prod = 0.0, norm_b = 0.0, norm_s = 0.0;
    for (size_t i = 0; i < blocking_samples.size(); ++i) {
        dot_prod += static_cast<double>(blocking_samples[i]) * static_cast<double>(streaming_samples[i]);
        norm_b += static_cast<double>(blocking_samples[i]) * static_cast<double>(blocking_samples[i]);
        norm_s += static_cast<double>(streaming_samples[i]) * static_cast<double>(streaming_samples[i]);
    }
    double correlation = dot_prod / (std::sqrt(norm_b) * std::sqrt(norm_s));
    std::cout << "  Blocking vs Streaming Cosine Similarity / Correlation: " << correlation << std::endl;
    EXPECT_GE(correlation, 0.95);

    // 4. Duration and RMS validation
    double duration_s = static_cast<double>(blocking_samples.size()) / 24000.0;
    std::cout << "  Output samples: " << blocking_samples.size() << " (" << duration_s << "s)" << std::endl;
    EXPECT_GE(blocking_samples.size(), static_cast<size_t>(48000));
    EXPECT_TRUE(blocking_samples.size() <= static_cast<size_t>(65000));

    double sum_sq = 0.0;
    float max_peak = 0.0f;
    for (float s : blocking_samples) {
        sum_sq += static_cast<double>(s * s);
        float abs_s = std::abs(s);
        if (abs_s > max_peak) max_peak = abs_s;
    }
    double rms = std::sqrt(sum_sq / blocking_samples.size());
    std::cout << "  RMS Energy: " << rms << ", Peak Amplitude: " << max_peak << std::endl;
    EXPECT_GE(rms, 0.08);
    EXPECT_GE(max_peak, 0.5f);
}

void test_decode_loop_zero_allocs_and_determinism(const std::string& model_dir) {
    std::cout << "[Test] TTS Decode Loop zero allocations, trace invariants, and determinism..." << std::endl;

    auto trace_counts = std::make_shared<TraceCounts>();
    aila::diagnostics::ExecutionTrace trace(
        std::make_unique<CountingTraceSink>(trace_counts));
    Context ctx(&trace);

    ModelSpec spec;
    std::string spec_error;
    bool spec_ok = aila::modelspec::load_from_dir(model_dir, spec, &spec_error);
    EXPECT_TRUE(spec_ok);
    if (!spec_ok) return;

    ModelWeights weights = LoadModelWeightsFromDir(model_dir, ctx);
    Qwen3TTSBackend backend;
    std::string load_error;
    bool load_ok = backend.load(ctx, weights, spec, 4096, &load_error);
    EXPECT_TRUE(load_ok);
    if (!load_ok) return;

    // Minimal valid text token sequence (prefix + body)
    const std::vector<int> text_tokens = {151644, 77091, 198, 108386, 3837, 99489, 1773, 151645};

    GenerationConfig gen_cfg;
    gen_cfg.do_sample = true;
    gen_cfg.temperature = 0.7f;
    gen_cfg.top_k = 15;
    gen_cfg.top_p = 0.95f;
    gen_cfg.repetition_penalty = 1.05f;
    gen_cfg.use_fixed_seed = true;
    gen_cfg.sampling_seed = 42;
    gen_cfg.max_new_tokens = 8;

    const size_t allocs_before_run1 = ctx.device_allocation_count();
    trace_counts->reset();
    std::vector<int32_t> codes_run1;
    int frames_run1 = 0;
    bool ok1 = backend.synthesize_codes(ctx, text_tokens, {}, 0, {}, 0, gen_cfg, codes_run1, frames_run1);
    const size_t allocs_after_run1 = ctx.device_allocation_count();
    const TraceCounts counts_run1 = *trace_counts;
    const auto metrics_run1 = backend.last_decode_metrics();

    EXPECT_TRUE(ok1);
    EXPECT_GE(frames_run1, 1);
    EXPECT_EQ(metrics_run1.alloc_count_before, metrics_run1.alloc_count_after);
    EXPECT_EQ(metrics_run1.alloc_bytes_before, metrics_run1.alloc_bytes_after);
    EXPECT_EQ(allocs_before_run1, allocs_after_run1);
    // Only the 2 prefill H2D uploads (text_ids_dev, codec_ids_dev) and 1 post-loop synchronize().
    EXPECT_EQ(counts_run1.copy_h2d_wait, static_cast<size_t>(2));
    EXPECT_EQ(counts_run1.queue_wait, static_cast<size_t>(1));

    // Second consecutive run with identical fixed seed must produce bit-identical codes
    // and must not leak or reallocate persistent scratch tensors across reset().
    trace_counts->reset();
    std::vector<int32_t> codes_run2;
    int frames_run2 = 0;
    bool ok2 = backend.synthesize_codes(ctx, text_tokens, {}, 0, {}, 0, gen_cfg, codes_run2, frames_run2);
    const size_t allocs_after_run2 = ctx.device_allocation_count();
    const auto metrics_run2 = backend.last_decode_metrics();

    EXPECT_TRUE(ok2);
    EXPECT_EQ(frames_run1, frames_run2);
    EXPECT_EQ(codes_run1, codes_run2);
    EXPECT_EQ(metrics_run2.alloc_count_before, metrics_run2.alloc_count_after);
    EXPECT_EQ(metrics_run2.alloc_bytes_before, metrics_run2.alloc_bytes_after);
    EXPECT_EQ(allocs_after_run1, allocs_after_run2);

    // Run with a different max_new_tokens (4 vs 8) and confirm usm_free and copy_h2d_wait
    // counts do not scale with generated frame count (zero per-frame allocs/frees/waits).
    gen_cfg.max_new_tokens = 4;
    trace_counts->reset();
    std::vector<int32_t> codes_short;
    int frames_short = 0;
    bool ok_short = backend.synthesize_codes(ctx, text_tokens, {}, 0, {}, 0, gen_cfg, codes_short, frames_short);
    const TraceCounts counts_short = *trace_counts;

    EXPECT_TRUE(ok_short);
    EXPECT_EQ(counts_short.copy_h2d_wait, counts_run1.copy_h2d_wait);
    EXPECT_EQ(counts_short.queue_wait, counts_run1.queue_wait);
    EXPECT_EQ(counts_short.usm_free, counts_run1.usm_free);
}

int main(int argc, char** argv) {
    std::string cli_model_dir;
    std::string cli_ref_wav;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            cli_model_dir = argv[++i];
        } else if (arg == "--ref-wav" && i + 1 < argc) {
            cli_ref_wav = argv[++i];
        }
    }

    const std::string model_dir = aila::test::resolve_fixture_path(
        cli_model_dir, "AILA_TTS_MODEL_DIR", "models/Qwen3-TTS-12Hz-0.6B-Base");
    const std::string ref_wav_path = aila::test::resolve_fixture_path(
        cli_ref_wav, "AILA_TTS_REF_WAV", "ref_test.wav");

    if (model_dir.empty() || !fs::exists(model_dir)) {
        std::cout << "[SKIP] TTS model directory not found at '" << model_dir
                  << "' (set AILA_TTS_MODEL_DIR or pass --model <dir>)." << std::endl;
        return aila::test::kSkipReturnCode;
    }
    if (ref_wav_path.empty() || !fs::exists(ref_wav_path)) {
        std::cout << "[SKIP] Reference WAV fixture not found at '" << ref_wav_path
                  << "' (set AILA_TTS_REF_WAV or pass --ref-wav <path>)." << std::endl;
        return aila::test::kSkipReturnCode;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "  Running TTS Voice Clone Alignment Tests" << std::endl;
    std::cout << "========================================" << std::endl;

    test_tokenization_helper(model_dir);
    test_decode_loop_zero_allocs_and_determinism(model_dir);
    test_blocking_streaming_e2e_parity_and_rms(model_dir, ref_wav_path);

    std::cout << "========================================" << std::endl;
    std::cout << "  Alignment Tests: " << g_ctx.passed << " passed, " << g_ctx.failed << " failed" << std::endl;
    std::cout << "========================================" << std::endl;

    return (g_ctx.failed == 0) ? 0 : 1;
}
