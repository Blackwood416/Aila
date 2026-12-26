#include "ops/HostSampling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void Expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

uint16_t FloatToBf16Bits(float v) {
    return ops::detail::f32_to_bf16_bits_rne(v);
}

float Bf16BitsToFloat(uint16_t raw) {
    const uint32_t fbits = static_cast<uint32_t>(raw) << 16;
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
}

// ============================================================
// Legacy Baseline Reference (exact pre-optimization algorithm)
// ============================================================

inline bool legacy_is_finite_f32(float v) {
    volatile float vf = v;
    float copy = vf;
    uint32_t bits = 0;
    std::memcpy(&bits, &copy, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

inline bool legacy_bf16_to_finite_f32(uint16_t raw, float& out) {
    if ((raw & 0x7F80u) == 0x7F80u) return false;
    const uint32_t fbits = static_cast<uint32_t>(raw) << 16;
    std::memcpy(&out, &fbits, sizeof(out));
    return true;
}

struct LegacyTopCandidate {
    float logit;
    int id;
};

struct LegacyMinHeapByLogit {
    bool operator()(const LegacyTopCandidate& a, const LegacyTopCandidate& b) const {
        return a.logit > b.logit;
    }
};

struct LegacyWorkspace {
    std::vector<LegacyTopCandidate> heap, sorted;
    std::vector<float> probabilities, penalized_logits;
    std::vector<uint16_t> bf16_scratch;
};

template <typename LogitGetter>
int legacy_sample_topk_topp(LegacyWorkspace& ws, int vocab_size, int top_k, float top_p,
                            LogitGetter get_logit, std::mt19937& rng) {
    if (vocab_size <= 0) return 0;

    int k = top_k;
    if (k <= 0 || k > vocab_size) k = vocab_size;

    if (k <= 64) {
        constexpr float neg_inf = -1.0e30f;
        float sorted_logits[64];
        int sorted_ids[64];
        float probs[64];

        for (int i = 0; i < 64; ++i) {
            sorted_logits[i] = neg_inf;
            sorted_ids[i] = -1;
            probs[i] = 0.0f;
        }

        auto insert_sorted = [&](float logit, int id) {
            if (!legacy_is_finite_f32(logit)) return;
            if (logit <= sorted_logits[k - 1]) return;
            int pos = k - 1;
            while (pos > 0 && logit > sorted_logits[pos - 1]) {
                sorted_logits[pos] = sorted_logits[pos - 1];
                sorted_ids[pos] = sorted_ids[pos - 1];
                --pos;
            }
            sorted_logits[pos] = logit;
            sorted_ids[pos] = id;
        };

        for (int i = 0; i < vocab_size; ++i) {
            insert_sorted(get_logit(i), i);
        }

        if (sorted_ids[0] < 0) return -1;
        int valid_k = 0;
        while (valid_k < k && sorted_ids[valid_k] >= 0) ++valid_k;
        k = valid_k;

        float max_val = sorted_logits[0];
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            float p = std::exp(sorted_logits[i] - max_val);
            probs[i] = p;
            sum += p;
        }
        if (sum <= 0.0f || !legacy_is_finite_f32(sum)) return sorted_ids[0];
        for (int i = 0; i < k; ++i) probs[i] /= sum;

        float p_cut = std::clamp(top_p, 1e-6f, 1.0f);
        int keep = k;
        if (p_cut < 0.999999f) {
            float cdf = 0.0f;
            keep = 0;
            for (int i = 0; i < k; ++i) {
                cdf += probs[i];
                keep = i + 1;
                if (cdf >= p_cut) break;
            }
            if (keep == 0) keep = 1;
            float kept_sum = 0.0f;
            for (int i = 0; i < keep; ++i) kept_sum += probs[i];
            if (kept_sum > 0.0f) {
                for (int i = 0; i < keep; ++i) probs[i] /= kept_sum;
            }
        }

        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng);
        float cumsum = 0.0f;
        for (int i = 0; i < keep; ++i) {
            cumsum += probs[i];
            if (r <= cumsum) return sorted_ids[i];
        }
        return sorted_ids[keep - 1];
    }

    auto& heap = ws.heap;
    auto& sorted = ws.sorted;
    auto& probs = ws.probabilities;
    heap.clear();
    heap.reserve(static_cast<size_t>(k));

    LegacyMinHeapByLogit cmp;
    bool heap_ready = false;

    for (int i = 0; i < vocab_size; ++i) {
        float v = get_logit(i);
        if (!legacy_is_finite_f32(v)) continue;
        if (static_cast<int>(heap.size()) < k) {
            heap.push_back({v, i});
            if (static_cast<int>(heap.size()) == k) {
                std::make_heap(heap.begin(), heap.end(), cmp);
                heap_ready = true;
            }
        } else if (v > heap.front().logit) {
            std::pop_heap(heap.begin(), heap.end(), cmp);
            heap.back() = {v, i};
            std::push_heap(heap.begin(), heap.end(), cmp);
        }
    }

    if (!heap_ready && !heap.empty()) {
        std::make_heap(heap.begin(), heap.end(), cmp);
        heap_ready = true;
    }
    if (heap.empty()) return -1;

    sorted = heap;
    std::sort(sorted.begin(), sorted.end(),
              [](const LegacyTopCandidate& a, const LegacyTopCandidate& b) {
                  return a.logit > b.logit;
              });

    float max_val = sorted[0].logit;
    probs.resize(sorted.size());
    float sum = 0.0f;
    for (size_t i = 0; i < sorted.size(); ++i) {
        float p = std::exp(sorted[i].logit - max_val);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0f || !legacy_is_finite_f32(sum)) return sorted[0].id;
    for (float& p : probs) p /= sum;

    float p_cut = std::clamp(top_p, 1e-6f, 1.0f);
    size_t keep = probs.size();
    if (p_cut < 0.999999f) {
        float cdf = 0.0f;
        keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cdf += probs[i];
            keep = i + 1;
            if (cdf >= p_cut) break;
        }
        if (keep == 0) keep = 1;
        float kept_sum = 0.0f;
        for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
        if (kept_sum > 0.0f) {
            for (size_t i = 0; i < keep; ++i) probs[i] /= kept_sum;
        }
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float cumsum = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        cumsum += probs[i];
        if (r <= cumsum) return sorted[i].id;
    }
    return sorted[keep - 1].id;
}

void legacy_apply_penalties(float* logits_f, int vocab_size,
                            const std::vector<int>& generated_ids,
                            float repetition_penalty,
                            float presence_penalty,
                            float frequency_penalty) {
    if (generated_ids.empty()) return;
    if (repetition_penalty == 1.0f && presence_penalty == 0.0f && frequency_penalty == 0.0f) return;

    std::unordered_map<int, int> freq_map;
    for (int id : generated_ids) {
        if (id >= 0 && id < vocab_size) {
            freq_map[id]++;
        }
    }

    for (auto& [token_id, count] : freq_map) {
        if (repetition_penalty != 1.0f) {
            if (logits_f[token_id] > 0.0f) {
                logits_f[token_id] /= repetition_penalty;
            } else {
                logits_f[token_id] *= repetition_penalty;
            }
        }
        logits_f[token_id] -= presence_penalty;
        logits_f[token_id] -= frequency_penalty * static_cast<float>(count);
    }
}

int legacy_sample_bf16_bits(LegacyWorkspace& ws, const uint16_t* raw_bf16, int vocab_size,
                            const GenerationConfig& gen_config,
                            const std::vector<int>& generated_ids,
                            std::mt19937& rng,
                            const std::vector<int>* banned_ids = nullptr) {
    const bool has_banned = banned_ids != nullptr && !banned_ids->empty();
    float inv_temperature = 1.0f / std::max(gen_config.temperature, 1e-6f);
    int top_k = std::min(gen_config.top_k, vocab_size);

    ws.bf16_scratch.assign(raw_bf16, raw_bf16 + vocab_size);
    if (has_banned) {
        const uint16_t mask_val = FloatToBf16Bits(-1.0e30f);
        for (int id : *banned_ids) {
            if (id >= 0 && id < vocab_size) {
                ws.bf16_scratch[static_cast<size_t>(id)] = mask_val;
            }
        }
    }

    if (!gen_config.do_sample) {
        int best_id = -1;
        float best_val = 0.0f;
        for (int i = 0; i < vocab_size; ++i) {
            float v = 0.0f;
            if (!legacy_bf16_to_finite_f32(ws.bf16_scratch[static_cast<size_t>(i)], v)) continue;
            if (best_id < 0 || v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        return best_id;
    }

    if (!gen_config.has_penalties()) {
        return legacy_sample_topk_topp(
            ws, vocab_size, top_k, gen_config.top_p,
            [&](int i) {
                float v = 0.0f;
                if (!legacy_bf16_to_finite_f32(ws.bf16_scratch[static_cast<size_t>(i)], v)) {
                    uint32_t qnan_bits = 0x7FC00000u;
                    float qnan = 0.0f;
                    std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
                    return qnan;
                }
                return v * inv_temperature;
            },
            rng);
    }

    auto& logits_f = ws.penalized_logits;
    logits_f.resize(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        logits_f[static_cast<size_t>(i)] = Bf16BitsToFloat(ws.bf16_scratch[static_cast<size_t>(i)]);
    }
    legacy_apply_penalties(logits_f.data(), vocab_size, generated_ids,
                           gen_config.repetition_penalty,
                           gen_config.presence_penalty,
                           gen_config.frequency_penalty);
    if (has_banned) {
        for (int id : *banned_ids) {
            if (id >= 0 && id < vocab_size) {
                logits_f[static_cast<size_t>(id)] = -1.0e30f;
            }
        }
    }
    for (int i = 0; i < vocab_size; ++i) {
        logits_f[static_cast<size_t>(i)] *= inv_temperature;
    }
    return legacy_sample_topk_topp(
        ws, vocab_size, top_k, gen_config.top_p,
        [&](int i) { return logits_f[static_cast<size_t>(i)]; }, rng);
}

std::vector<uint16_t> MakeRandomBf16Logits(int vocab_size, uint32_t seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<uint16_t> out(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        out[static_cast<size_t>(i)] = FloatToBf16Bits(dist(gen));
    }
    return out;
}

// ============================================================
// Unit Tests
// ============================================================

void TestTrackerOperationsAndResetTruncate() {
    ops::TokenFrequencyTracker tracker;
    Expect(tracker.empty() && tracker.unique_count() == 0 && tracker.total_count() == 0,
           "New tracker must be empty");

    // Negative IDs are ignored.
    tracker.record(-1);
    tracker.record(-42);
    Expect(tracker.empty(), "Negative token IDs must be ignored");

    tracker.record(10);
    tracker.record(20);
    tracker.record(10);
    tracker.record(30);
    tracker.record(10);
    Expect(tracker.unique_count() == 3 && tracker.total_count() == 5,
           "Unexpected unique/total counts after record");
    Expect(tracker.count(10) == 3 && tracker.count(20) == 1 && tracker.count(30) == 1 &&
               tracker.count(99) == 0,
           "Unexpected per-token counts");

    // Unrecord / truncation clears stale counts.
    Expect(tracker.unrecord(20), "unrecord(20) should succeed");
    Expect(tracker.count(20) == 0 && tracker.unique_count() == 2 && tracker.total_count() == 4,
           "unrecord(20) should remove zero-count entry");
    Expect(!tracker.unrecord(20), "unrecord of absent token should return false");
    Expect(tracker.unrecord(10) && tracker.count(10) == 2 && tracker.total_count() == 3,
           "unrecord(10) should decrement count");

    // Verify entries() exposes only unique observed entries.
    int sum = 0;
    for (const auto& e : tracker.entries()) {
        Expect(e.count > 0, "Entry count must be positive");
        sum += e.count;
    }
    Expect(sum == 3, "Sum of entry counts must match total_count");

    // Rebuild (e.g. after truncation to a prefix) clears stale tokens.
    tracker.rebuild({5, 6, 5});
    Expect(tracker.unique_count() == 2 && tracker.total_count() == 3,
           "rebuild should replace previous counts");
    Expect(tracker.count(10) == 0 && tracker.count(30) == 0 &&
               tracker.count(5) == 2 && tracker.count(6) == 1,
           "rebuild left stale counts behind");

    // Clear resets everything.
    tracker.clear();
    Expect(tracker.empty() && tracker.unique_count() == 0 && tracker.total_count() == 0 &&
               tracker.count(5) == 0,
           "clear must empty tracker");
}

void TestApplyPenaltiesExactParity() {
    const int vocab = 1024;
    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<float> base_logits(static_cast<size_t>(vocab));
    for (float& v : base_logits) v = dist(gen);
    base_logits[0] = 0.0f; // Boundary at 0.0f

    std::vector<int> history = {-5, 0, 7, 7, 7, 42, 1024, 999, 42, 512};
    ops::TokenFrequencyTracker tracker(history);

    std::vector<float> legacy_logits = base_logits;
    std::vector<float> fast_logits = base_logits;

    legacy_apply_penalties(legacy_logits.data(), vocab, history, 1.12f, 0.05f, 0.10f);
    ops::detail::apply_penalties_host(fast_logits.data(), vocab, tracker, 1.12f, 0.05f, 0.10f);

    for (int i = 0; i < vocab; ++i) {
        Expect(std::fabs(legacy_logits[static_cast<size_t>(i)] - fast_logits[static_cast<size_t>(i)]) <= 1e-6f,
               "apply_penalties mismatch at token " + std::to_string(i));
    }
}

void TestParityAcrossTopKPenaltiesBannedAndSeeds() {
    const int vocab = 4096;
    auto logits = MakeRandomBf16Logits(vocab, 777);

    // Inject ties across penalized and unpenalized tokens.
    const uint16_t tie_val = FloatToBf16Bits(8.5f);
    logits[10] = tie_val;
    logits[50] = tie_val;
    logits[100] = tie_val;
    logits[200] = tie_val;

    std::vector<int> history;
    ops::TokenFrequencyTracker tracker;
    for (int i = 0; i < 600; ++i) {
        int tok = (i * 37) % 300;
        history.push_back(tok);
        tracker.record(tok);
    }

    const std::vector<int> banned = {50, 200, 200, 10, -1, vocab + 5};
    const std::vector<int> top_ks = {1, 20, 64, 65, 128, 0, vocab};
    const std::vector<float> temps = {0.6f, 1.0f, 1.5f};
    const std::vector<uint32_t> seeds = {42u, 1337u, 99999u};

    LegacyWorkspace legacy_ws;
    ops::detail::HostSamplingBuffers fast_ws;

    for (int top_k : top_ks) {
        for (float temp : temps) {
            for (int mode = 0; mode < 4; ++mode) {
                GenerationConfig cfg{};
                cfg.do_sample = (mode != 3);
                cfg.temperature = temp;
                cfg.top_k = top_k;
                cfg.top_p = (mode == 2) ? 1.0f : 0.92f;
                if (mode == 0 || mode == 2) {
                    cfg.repetition_penalty = 1.12f;
                    cfg.presence_penalty = 0.05f;
                    cfg.frequency_penalty = 0.10f;
                }
                const std::vector<int>* banned_ptr = (mode == 0 || mode == 1 || mode == 3) ? &banned : nullptr;

                for (uint32_t seed : seeds) {
                    std::mt19937 rng_legacy(seed);
                    std::mt19937 rng_fast(seed);

                    const int legacy_id = legacy_sample_bf16_bits(
                        legacy_ws, logits.data(), vocab, cfg, history, rng_legacy, banned_ptr);
                    const int fast_id = ops::detail::sample_bf16_bits_host(
                        fast_ws, logits.data(), vocab, cfg, tracker, rng_fast, banned_ptr);

                    Expect(legacy_id == fast_id,
                           "Sampled ID mismatch (top_k=" + std::to_string(top_k) +
                           ", temp=" + std::to_string(temp) +
                           ", mode=" + std::to_string(mode) +
                           ", seed=" + std::to_string(seed) +
                           "): legacy=" + std::to_string(legacy_id) +
                           " fast=" + std::to_string(fast_id));
                    Expect(rng_legacy() == rng_fast(),
                           "RNG state diverged between legacy and fast path");
                }
            }
        }
    }
}

void TestNonFiniteAndOverflowParity() {
    const int vocab = 256;
    const uint16_t kQNaN = 0x7FC0u;
    const uint16_t kPosInf = 0x7F80u;
    const uint16_t kNegInf = 0xFF80u;

    LegacyWorkspace legacy_ws;
    ops::detail::HostSamplingBuffers fast_ws;

    // 1. All non-finite logits must return -1 for both k <= 64 and k > 64.
    std::vector<uint16_t> all_bad(static_cast<size_t>(vocab), kQNaN);
    all_bad[1] = kPosInf;
    all_bad[2] = kNegInf;

    std::vector<int> history = {1, 2, 3};
    ops::TokenFrequencyTracker tracker(history);

    for (int top_k : {1, 20, 64, 65, 200}) {
        for (bool penalized : {false, true}) {
            GenerationConfig cfg{};
            cfg.do_sample = true;
            cfg.temperature = 0.7f;
            cfg.top_k = top_k;
            cfg.top_p = 0.95f;
            if (penalized) {
                cfg.repetition_penalty = 1.15f;
                cfg.presence_penalty = 0.1f;
                cfg.frequency_penalty = 0.05f;
            }
            std::mt19937 rng_legacy(42), rng_fast(42);
            const int legacy_id = legacy_sample_bf16_bits(
                legacy_ws, all_bad.data(), vocab, cfg, history, rng_legacy);
            const int fast_id = ops::detail::sample_bf16_bits_host(
                fast_ws, all_bad.data(), vocab, cfg, tracker, rng_fast);
            Expect(legacy_id == -1 && fast_id == -1,
                   "All non-finite logits must return -1");
        }
    }

    // 2. Mixed non-finite + finite logits (including penalized non-finite token).
    std::vector<uint16_t> mixed = all_bad;
    mixed[137] = FloatToBf16Bits(2.5f);
    mixed[42] = FloatToBf16Bits(1.0f);
    for (int top_k : {1, 20, 64, 65, 200}) {
        GenerationConfig cfg{};
        cfg.do_sample = true;
        cfg.temperature = 0.6f;
        cfg.top_k = top_k;
        cfg.top_p = 0.95f;
        cfg.repetition_penalty = 1.12f;
        cfg.presence_penalty = 0.05f;
        std::mt19937 rng_legacy(77), rng_fast(77);
        const int legacy_id = legacy_sample_bf16_bits(
            legacy_ws, mixed.data(), vocab, cfg, history, rng_legacy);
        const int fast_id = ops::detail::sample_bf16_bits_host(
            fast_ws, mixed.data(), vocab, cfg, tracker, rng_fast);
        Expect(legacy_id == fast_id && (fast_id == 137 || fast_id == 42),
               "Mixed non-finite sampling mismatch");
    }

    // 3. Finite bf16 that overflows to +Inf when multiplied by inv_temperature (temp < 1.0).
    // Must not evict valid finite candidates!
    std::vector<uint16_t> overflow_logits(static_cast<size_t>(vocab), FloatToBf16Bits(-2.0f));
    overflow_logits[5] = 0x7F7Fu; // max finite bf16 (~3.3895e38f), overflows at temp=0.5
    overflow_logits[77] = FloatToBf16Bits(9.0f);
    for (int top_k : {1, 20, 65}) {
        GenerationConfig cfg{};
        cfg.do_sample = true;
        cfg.temperature = 0.5f;
        cfg.top_k = top_k;
        cfg.top_p = 0.95f;
        cfg.repetition_penalty = 1.1f;
        std::mt19937 rng_legacy(99), rng_fast(99);
        const int legacy_id = legacy_sample_bf16_bits(
            legacy_ws, overflow_logits.data(), vocab, cfg, history, rng_legacy);
        const int fast_id = ops::detail::sample_bf16_bits_host(
            fast_ws, overflow_logits.data(), vocab, cfg, tracker, rng_fast);
        Expect(legacy_id == fast_id && fast_id == 77,
               "Overflowing finite bf16 must match legacy and select valid finite candidate 77");
    }
}

void TestMultiStepResetAndTruncationBehavior() {
    const int vocab = 512;
    std::vector<uint16_t> logits(static_cast<size_t>(vocab), FloatToBf16Bits(-2.0f));
    logits[12] = FloatToBf16Bits(12.0f);
    logits[34] = FloatToBf16Bits(10.0f);

    GenerationConfig cfg{};
    cfg.do_sample = true;
    cfg.temperature = 0.1f;
    cfg.top_k = 20;
    cfg.top_p = 0.95f;
    cfg.repetition_penalty = 1.5f;
    cfg.presence_penalty = 2.0f;
    cfg.frequency_penalty = 1.0f;

    ops::detail::HostSamplingBuffers ws;
    ops::TokenFrequencyTracker tracker;

    // Step 0: empty history -> token 12 dominates.
    std::mt19937 rng0(42);
    const int tok0 = ops::detail::sample_bf16_bits_host(ws, logits.data(), vocab, cfg, tracker, rng0);
    Expect(tok0 == 12, "Expected token 12 before penalties");

    // Record token 12 multiple times -> heavily penalized, so token 34 wins.
    tracker.record(12);
    tracker.record(12);
    tracker.record(12);
    std::mt19937 rng1(42);
    const int tok1 = ops::detail::sample_bf16_bits_host(ws, logits.data(), vocab, cfg, tracker, rng1);
    Expect(tok1 == 34, "Expected token 34 after penalizing token 12");

    // Reset tracker -> stale counts cleared -> token 12 wins again.
    tracker.clear();
    std::mt19937 rng2(42);
    const int tok2 = ops::detail::sample_bf16_bits_host(ws, logits.data(), vocab, cfg, tracker, rng2);
    Expect(tok2 == 12, "Expected token 12 after tracker.clear()");

    // Truncate back to history without token 12 -> stale count cleared.
    tracker.record(12);
    tracker.record(12);
    tracker.record(99);
    tracker.rebuild({99});
    std::mt19937 rng3(42);
    const int tok3 = ops::detail::sample_bf16_bits_host(ws, logits.data(), vocab, cfg, tracker, rng3);
    Expect(tok3 == 12, "Expected token 12 after tracker.rebuild({99})");
}

void RunBenchmark() {
    constexpr int kVocabSize = 248320;
    constexpr int kSteps4K = 4096;
    constexpr int kSteps16K = 16384;
    constexpr int kBenchIters = 100;

    auto logits = MakeRandomBf16Logits(kVocabSize, 4242);
    GenerationConfig cfg{};
    cfg.do_sample = true;
    cfg.temperature = 0.6f;
    cfg.top_k = 20;
    cfg.top_p = 0.95f;
    cfg.repetition_penalty = 1.12f;
    cfg.presence_penalty = 0.05f;
    cfg.frequency_penalty = 0.10f;

    // Build realistic N=4096 and N=16384 histories (~1200 and ~2500 unique tokens).
    std::mt19937 hist_rng(101);
    std::uniform_int_distribution<int> tok_dist_4k(0, 1499);
    std::uniform_int_distribution<int> tok_dist_16k(0, 2999);

    std::vector<int> hist_4k;
    hist_4k.reserve(kSteps4K);
    ops::TokenFrequencyTracker tracker_4k;
    for (int i = 0; i < kSteps4K; ++i) {
        const int id = tok_dist_4k(hist_rng);
        hist_4k.push_back(id);
        tracker_4k.record(id);
    }

    std::vector<int> hist_16k;
    hist_16k.reserve(kSteps16K);
    ops::TokenFrequencyTracker tracker_16k;
    for (int i = 0; i < kSteps16K; ++i) {
        const int id = tok_dist_16k(hist_rng);
        hist_16k.push_back(id);
        tracker_16k.record(id);
    }

    LegacyWorkspace legacy_ws;
    ops::detail::HostSamplingBuffers fast_ws;

    auto bench_pair = [&](const char* label, const std::vector<int>& hist,
                          const ops::TokenFrequencyTracker& tracker) {
        // Warmup
        std::mt19937 w1(42), w2(42);
        const int check_legacy = legacy_sample_bf16_bits(legacy_ws, logits.data(), kVocabSize, cfg, hist, w1);
        const int check_fast = ops::detail::sample_bf16_bits_host(fast_ws, logits.data(), kVocabSize, cfg, tracker, w2);
        Expect(check_legacy == check_fast, "Benchmark parity check failed");

        volatile int sink = 0;
        std::mt19937 rng_legacy(42);
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kBenchIters; ++it) {
            sink += legacy_sample_bf16_bits(legacy_ws, logits.data(), kVocabSize, cfg, hist, rng_legacy);
        }
        auto t1 = std::chrono::steady_clock::now();

        std::mt19937 rng_fast(42);
        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < kBenchIters; ++it) {
            sink += ops::detail::sample_bf16_bits_host(fast_ws, logits.data(), kVocabSize, cfg, tracker, rng_fast);
        }
        auto t3 = std::chrono::steady_clock::now();
        (void)sink;

        const double legacy_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count() / kBenchIters;
        const double fast_us =
            std::chrono::duration<double, std::micro>(t3 - t2).count() / kBenchIters;
        std::cout << std::fixed << std::setprecision(1)
                  << "[Bench] " << label
                  << " (vocab=" << kVocabSize
                  << ", N=" << hist.size()
                  << ", U=" << tracker.unique_count() << "): "
                  << "legacy=" << legacy_us << " us/step, "
                  << "fused_inc=" << fast_us << " us/step, "
                  << "speedup=" << std::setprecision(2) << (legacy_us / fast_us) << "x\n";
    };

    bench_pair("N=4096", hist_4k, tracker_4k);
    bench_pair("N=16384", hist_16k, tracker_16k);

    // Measure incremental tracker O(1) update cost over 4096 and 16384 steps.
    auto bench_record = [](const std::vector<int>& hist) -> double {
        ops::TokenFrequencyTracker t;
        auto s0 = std::chrono::steady_clock::now();
        for (int id : hist) t.record(id);
        auto s1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(s1 - s0).count() /
               static_cast<double>(hist.size());
    };
    const double ns_4k = bench_record(hist_4k);
    const double ns_16k = bench_record(hist_16k);
    std::cout << std::fixed << std::setprecision(1)
              << "[Bench] TokenFrequencyTracker::record: N=4096 -> " << ns_4k
              << " ns/token, N=16384 -> " << ns_16k << " ns/token\n";
}

} // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") {
            run_bench = true;
        }
    }

    const std::vector<std::pair<const char*, void (*)()>> tests{
        {"TokenFrequencyTracker record, unrecord, rebuild and clear", TestTrackerOperationsAndResetTruncate},
        {"apply_penalties exact fp32 parity", TestApplyPenaltiesExactParity},
        {"fused single-pass parity across top_k, penalties, banned tokens and seeds", TestParityAcrossTopKPenaltiesBannedAndSeeds},
        {"non-finite logits and temperature overflow parity", TestNonFiniteAndOverflowParity},
        {"multi-step reset and truncation clear stale counts", TestMultiStepResetAndTruncationBehavior},
    };

    int failures = 0;
    for (const auto& test : tests) {
        try {
            test.second();
            std::cout << "PASS: " << test.first << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "FAIL: " << test.first << ": " << error.what() << '\n';
        }
    }

    if (run_bench && failures == 0) {
        RunBenchmark();
    }

    std::cout << "AilaHostSamplingTests: " << tests.size() - static_cast<size_t>(failures)
              << " passed, " << failures << " failed\n";
    return failures == 0 ? 0 : 1;
}
