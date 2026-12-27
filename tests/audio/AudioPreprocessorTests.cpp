// CPU-only unit tests for AudioPreprocessor::compute_mel_spectrogram.
//
// Validates:
//   1. Empty-input error handling and null-error safety.
//   2. Numerical parity of the fixed-size 400-point real-to-complex FFT
//      against a naive reference DFT across diverse signals.
//   3. Ultra-short and boundary clip lengths (1..401 samples), preserving
//      reflect_idx and boundary clamp behavior.
//   4. Thread safety across concurrent worker threads.
//   5. Runtime performance on 30s and 60s 16 kHz audio.

#include "audio/AudioPreprocessor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

// Include the same pre-computed Slaney mel filterbank used by AudioPreprocessor.cpp
// so the reference naive DFT computes the exact end-to-end mel spectrogram.
#include "audio/mel_fb_data.inc"

struct TestResults {
    int passed = 0;
    int failed = 0;
};

void report_failure(TestResults& results, const std::string& message, const char* file, int line) {
    ++results.failed;
    std::cerr << file << ':' << line << ": FAIL: " << message << '\n';
}

void expect_true(TestResults& results, bool cond, const std::string& message, const char* file, int line) {
    if (cond) {
        ++results.passed;
    } else {
        report_failure(results, message, file, line);
    }
}

#define EXPECT_TRUE(cond, msg) expect_true(results, (cond), (msg), __FILE__, __LINE__)

// Reference implementation matching the original naive O(n_frames * n_fft^2) DFT
// (computed in double precision for trig/accumulation to verify mathematical accuracy).
bool compute_mel_spectrogram_reference_dft(const std::vector<float>& samples_16k,
                                           MelSpectrogram& mel) {
    const int n_fft = 400;
    const int hop_length = 160;
    const int n_mels = 128;
    const int n_freq = n_fft / 2 + 1;
    const size_t n_samples = samples_16k.size();
    if (n_samples == 0) {
        return false;
    }

    const int n_frames = static_cast<int>(n_samples / hop_length + 1);
    std::vector<float> hann(n_fft);
    for (int i = 0; i < n_fft; ++i) {
        hann[i] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * M_PI * i / n_fft)));
    }

    auto reflect_idx = [&](int idx) -> int {
        if (idx < 0) return -idx;
        if (idx >= static_cast<int>(n_samples)) {
            int over = idx - static_cast<int>(n_samples);
            return static_cast<int>(n_samples) - over - 2;
        }
        return idx;
    };

    std::vector<float> power_spec(n_freq);
    std::vector<float> mel_full(static_cast<size_t>(n_mels) * n_frames);

    for (int frm = 0; frm < n_frames; ++frm) {
        const int center = frm * hop_length;
        const int start = center - n_fft / 2;

        for (int k = 0; k < n_freq; ++k) {
            double real_sum = 0.0;
            double imag_sum = 0.0;
            const double angle_step = -2.0 * M_PI * k / n_fft;
            for (int n = 0; n < n_fft; ++n) {
                int idx = reflect_idx(start + n);
                if (idx < 0) idx = 0;
                else if (idx >= static_cast<int>(n_samples)) idx = static_cast<int>(n_samples) - 1;

                const double sample = static_cast<double>(samples_16k[idx] * hann[n]);
                const double angle = angle_step * n;
                real_sum += sample * std::cos(angle);
                imag_sum += sample * std::sin(angle);
            }
            power_spec[k] = static_cast<float>(real_sum * real_sum + imag_sum * imag_sum);
        }

        for (int m = 0; m < n_mels; ++m) {
            float mel_energy = 0.0f;
            for (int f = 0; f < n_freq; ++f) {
                mel_energy += power_spec[f] * kMelFbData[f * kMelFbMels + m];
            }
            mel_energy = std::max(mel_energy, 1e-10f);
            mel_full[static_cast<size_t>(frm) * n_mels + m] = std::log10(mel_energy);
        }
    }

    float mel_max = -1e30f;
    for (size_t i = 0; i < mel_full.size(); ++i) {
        mel_max = std::max(mel_max, mel_full[i]);
    }
    const float mel_min = mel_max - 8.0f;
    for (size_t i = 0; i < mel_full.size(); ++i) {
        mel_full[i] = std::max(mel_full[i], mel_min);
        mel_full[i] = (mel_full[i] + 4.0f) / 4.0f;
    }

    mel.n_frames = n_frames;
    mel.n_mels = n_mels;
    mel.actual_frames = n_frames;
    mel.data = std::move(mel_full);
    return true;
}

std::vector<float> make_test_signal(size_t n_samples, uint32_t seed = 1337u) {
    std::vector<float> out(n_samples);
    uint32_t state = seed;
    auto next_unit = [&]() -> float {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>((state >> 8) & 0x00FFFFFFu) / static_cast<float>(0x00800000u) - 1.0f;
    };
    for (size_t i = 0; i < n_samples; ++i) {
        const double t = static_cast<double>(i) / 16000.0;
        const double chirp = std::sin(2.0 * M_PI * (220.0 * t + 900.0 * t * t));
        const double tone1 = 0.45 * std::sin(2.0 * M_PI * 440.0 * t);
        const double tone2 = 0.25 * std::cos(2.0 * M_PI * 2750.0 * t);
        const double noise = 0.15 * next_unit();
        out[i] = static_cast<float>(0.35 * chirp + tone1 + tone2 + noise);
    }
    return out;
}

void verify_parity(TestResults& results,
                   const std::string& label,
                   const std::vector<float>& samples,
                   float max_abs_tol) {
    MelSpectrogram got;
    MelSpectrogram ref;
    std::string err;

    const bool ok = compute_mel_spectrogram(samples, got, &err);
    EXPECT_TRUE(ok, label + ": compute_mel_spectrogram failed: " + err);
    if (!ok) return;

    const bool ref_ok = compute_mel_spectrogram_reference_dft(samples, ref);
    EXPECT_TRUE(ref_ok, label + ": reference DFT failed");
    if (!ref_ok) return;

    EXPECT_TRUE(got.n_frames == ref.n_frames, label + ": n_frames mismatch");
    EXPECT_TRUE(got.actual_frames == ref.actual_frames, label + ": actual_frames mismatch");
    EXPECT_TRUE(got.n_mels == ref.n_mels, label + ": n_mels mismatch");
    EXPECT_TRUE(got.data.size() == ref.data.size(), label + ": data.size() mismatch");
    if (got.data.size() != ref.data.size()) return;

    float max_diff = 0.0f;
    size_t max_idx = 0;
    bool all_finite = true;
    for (size_t i = 0; i < got.data.size(); ++i) {
        if (!std::isfinite(got.data[i])) {
            all_finite = false;
            break;
        }
        const float diff = std::fabs(got.data[i] - ref.data[i]);
        if (diff > max_diff) {
            max_diff = diff;
            max_idx = i;
        }
    }

    EXPECT_TRUE(all_finite, label + ": non-finite value in mel output");
    std::ostringstream oss;
    oss << label << ": max_abs_diff=" << max_diff << " at index " << max_idx
        << " (got=" << got.data[max_idx] << ", ref=" << ref.data[max_idx]
        << ", tol=" << max_abs_tol << ")";
    EXPECT_TRUE(max_diff <= max_abs_tol, oss.str());
}

void test_empty_input(TestResults& results) {
    MelSpectrogram mel;
    std::string error;
    const std::vector<float> empty;

    EXPECT_TRUE(!compute_mel_spectrogram(empty, mel, &error),
                "empty input must return false");
    EXPECT_TRUE(!error.empty(),
                "empty input must populate error string");
    EXPECT_TRUE(!compute_mel_spectrogram(empty, mel, nullptr),
                "empty input with null error pointer must return false");
}

void test_signal_parity(TestResults& results) {
    // 1. Multi-tone + chirp + noise (1.5 seconds = 24,000 samples)
    verify_parity(results, "chirp_multitone_noise_1.5s", make_test_signal(24000, 42u), 1e-4f);

    // 2. Silence (all zeros -> log10(1e-10) = -10 -> normalized (-10 + 4) / 4 = -1.5)
    {
        const std::vector<float> silence(1600, 0.0f);
        verify_parity(results, "silence", silence, 1e-6f);
        MelSpectrogram mel;
        EXPECT_TRUE(compute_mel_spectrogram(silence, mel, nullptr), "silence succeeded");
        bool exact_floor = true;
        for (float v : mel.data) {
            if (std::fabs(v - (-1.5f)) > 1e-6f) {
                exact_floor = false;
                break;
            }
        }
        EXPECT_TRUE(exact_floor, "silence must normalize to -1.5 across all bins");
    }

    // 3. DC constant signal
    verify_parity(results, "dc_constant", std::vector<float>(1600, 0.75f), 1e-4f);

    // 4. Nyquist alternating +1/-1 signal
    {
        std::vector<float> nyq(1600);
        for (size_t i = 0; i < nyq.size(); ++i) {
            nyq[i] = (i % 2 == 0) ? 1.0f : -1.0f;
        }
        verify_parity(results, "nyquist_8khz", nyq, 1e-4f);
    }

    // 5. Pure 440 Hz and 4000 Hz tones
    for (double freq : {440.0, 4000.0}) {
        std::vector<float> tone(3200);
        for (size_t i = 0; i < tone.size(); ++i) {
            tone[i] = static_cast<float>(std::sin(2.0 * M_PI * freq * i / 16000.0));
        }
        verify_parity(results, "pure_tone_" + std::to_string(static_cast<int>(freq)) + "hz", tone, 1e-4f);
    }

    // 6. Unit impulse at start and middle
    {
        std::vector<float> imp0(800, 0.0f);
        imp0[0] = 1.0f;
        verify_parity(results, "impulse_start", imp0, 1e-4f);

        std::vector<float> imp_mid(800, 0.0f);
        imp_mid[400] = 1.0f;
        verify_parity(results, "impulse_mid", imp_mid, 1e-4f);
    }
}

void test_boundary_lengths(TestResults& results) {
    const std::vector<size_t> lengths = {
        1, 2, 3, 10, 159, 160, 161, 199, 200, 201, 399, 400, 401
    };
    for (size_t len : lengths) {
        const auto samples = make_test_signal(len, static_cast<uint32_t>(100 + len));
        verify_parity(results, "boundary_len_" + std::to_string(len), samples, 1e-4f);

        MelSpectrogram mel;
        EXPECT_TRUE(compute_mel_spectrogram(samples, mel, nullptr),
                    "boundary len " + std::to_string(len) + " succeeded");
        const int expected_frames = static_cast<int>(len / 160 + 1);
        EXPECT_TRUE(mel.n_frames == expected_frames,
                    "boundary len " + std::to_string(len) + " n_frames");
        EXPECT_TRUE(mel.actual_frames == expected_frames,
                    "boundary len " + std::to_string(len) + " actual_frames");
        EXPECT_TRUE(mel.n_mels == 128,
                    "boundary len " + std::to_string(len) + " n_mels");
        EXPECT_TRUE(mel.data.size() == static_cast<size_t>(expected_frames) * 128,
                    "boundary len " + std::to_string(len) + " data.size()");
    }
}

void test_reuses_mel_struct(TestResults& results) {
    MelSpectrogram mel;
    mel.n_frames = 999;
    mel.actual_frames = 888;
    mel.n_mels = 64;
    mel.data.assign(10, 42.0f);

    const auto samples = make_test_signal(320, 77u);
    EXPECT_TRUE(compute_mel_spectrogram(samples, mel, nullptr), "reuse mel struct succeeded");
    EXPECT_TRUE(mel.n_frames == 3, "reuse mel struct updated n_frames");
    EXPECT_TRUE(mel.actual_frames == 3, "reuse mel struct updated actual_frames");
    EXPECT_TRUE(mel.n_mels == 128, "reuse mel struct updated n_mels");
    EXPECT_TRUE(mel.data.size() == 3u * 128u, "reuse mel struct updated data.size()");
}

void test_thread_safety(TestResults& results) {
    constexpr int kNumThreads = 8;
    const std::vector<size_t> lengths = {1, 10, 199, 400, 8000, 16000, 1234, 4321};

    std::vector<std::vector<float>> inputs(kNumThreads);
    std::vector<MelSpectrogram> expected(kNumThreads);
    for (int i = 0; i < kNumThreads; ++i) {
        inputs[i] = make_test_signal(lengths[i], static_cast<uint32_t>(500 + i));
        EXPECT_TRUE(compute_mel_spectrogram(inputs[i], expected[i], nullptr),
                    "single-thread baseline for thread " + std::to_string(i));
    }

    std::vector<MelSpectrogram> actual(kNumThreads);
    std::vector<uint8_t> ok_flags(kNumThreads, 0);
    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);

    for (int i = 0; i < kNumThreads; ++i) {
        threads.emplace_back([&, i]() {
            uint8_t all_ok = 1;
            for (int iter = 0; iter < 4; ++iter) {
                MelSpectrogram tmp;
                if (!compute_mel_spectrogram(inputs[i], tmp, nullptr)) {
                    all_ok = 0;
                }
                if (iter == 3) {
                    actual[i] = std::move(tmp);
                }
            }
            ok_flags[i] = all_ok;
        });
    }
    for (auto& t : threads) {
        t.join();
    }

    for (int i = 0; i < kNumThreads; ++i) {
        EXPECT_TRUE(ok_flags[i] != 0, "thread " + std::to_string(i) + " succeeded");
        EXPECT_TRUE(actual[i].n_frames == expected[i].n_frames &&
                    actual[i].n_mels == expected[i].n_mels &&
                    actual[i].data == expected[i].data,
                    "thread " + std::to_string(i) + " bit-exact match with single-thread baseline");
    }
}

bool is_sanitizer_build() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

void test_performance_30s_and_60s(TestResults& results) {
    for (int secs : {30, 60}) {
        const auto samples = make_test_signal(static_cast<size_t>(secs) * 16000, static_cast<uint32_t>(secs));
        MelSpectrogram mel;
        std::string err;

        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = compute_mel_spectrogram(samples, mel, &err);
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "[perf] " << secs << "s audio (" << mel.n_frames
                  << " frames): " << elapsed_ms << " ms\n";

        EXPECT_TRUE(ok, std::to_string(secs) + "s audio failed: " + err);
        EXPECT_TRUE(mel.n_frames == secs * 100 + 1, std::to_string(secs) + "s audio n_frames");
        EXPECT_TRUE(mel.data.size() == static_cast<size_t>(mel.n_frames) * 128,
                    std::to_string(secs) + "s audio data.size()");

        // Guard against regression back to the multi-second naive DFT (~3.8s / ~7.6s)
        // in optimized non-sanitizer builds.
        if (!is_sanitizer_build()) {
#if defined(NDEBUG) || defined(__OPTIMIZE__)
            const double max_ms = (secs == 30) ? 1000.0 : 2000.0;
            EXPECT_TRUE(elapsed_ms < max_ms,
                        std::to_string(secs) + "s audio took " + std::to_string(elapsed_ms) +
                        " ms (limit " + std::to_string(max_ms) + " ms)");
#endif
        }
    }
}

} // namespace

int main() {
    TestResults results;

    test_empty_input(results);
    test_signal_parity(results);
    test_boundary_lengths(results);
    test_reuses_mel_struct(results);
    test_thread_safety(results);
    test_performance_30s_and_60s(results);

    std::cout << "AudioPreprocessorTests: " << results.passed << " passed, "
              << results.failed << " failed\n";
    return results.failed == 0 ? 0 : 1;
}
