#pragma once

#include "engine/Types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace ops {

// Incremental per-request / per-session token frequency tracker.
// Maintains O(1) amortized updates and O(U) memory where U is the number of
// unique observed token IDs, exposing dense (token_id, count) entries for
// sparse penalty application without rebuilding a hash map every decode step.
class TokenFrequencyTracker {
public:
    struct Entry {
        int token_id = 0;
        int count = 0;
    };

    TokenFrequencyTracker() = default;

    explicit TokenFrequencyTracker(const std::vector<int>& token_ids) {
        rebuild(token_ids);
    }

    void reserve(size_t unique_hint) {
        entries_.reserve(unique_hint);
        index_by_token_.reserve(unique_hint);
    }

    void record(int token_id) {
        if (token_id < 0) return;
        auto it = index_by_token_.find(token_id);
        if (it != index_by_token_.end()) {
            ++entries_[it->second].count;
        } else {
            index_by_token_.emplace(token_id, entries_.size());
            entries_.push_back(Entry{token_id, 1});
        }
        ++total_count_;
    }

    // Decrement count for a previously recorded token (e.g. when truncating
    // history). Removes the entry in O(1) via swap-and-pop when count hits 0.
    bool unrecord(int token_id) {
        if (token_id < 0) return false;
        auto it = index_by_token_.find(token_id);
        if (it == index_by_token_.end()) return false;

        const size_t idx = it->second;
        --total_count_;
        if (--entries_[idx].count == 0) {
            const size_t last = entries_.size() - 1;
            if (idx != last) {
                entries_[idx] = entries_[last];
                index_by_token_[entries_[idx].token_id] = idx;
            }
            entries_.pop_back();
            index_by_token_.erase(it);
        }
        return true;
    }

    void clear() noexcept {
        entries_.clear();
        index_by_token_.clear();
        total_count_ = 0;
    }

    void rebuild(const int* token_ids, size_t count) {
        clear();
        if (!token_ids || count == 0) return;
        for (size_t i = 0; i < count; ++i) {
            record(token_ids[i]);
        }
    }

    void rebuild(const std::vector<int>& token_ids) {
        rebuild(token_ids.data(), token_ids.size());
    }

    bool empty() const noexcept { return entries_.empty(); }
    size_t unique_count() const noexcept { return entries_.size(); }
    size_t total_count() const noexcept { return total_count_; }
    const std::vector<Entry>& entries() const noexcept { return entries_; }

    int count(int token_id) const noexcept {
        if (token_id < 0) return 0;
        auto it = index_by_token_.find(token_id);
        return it != index_by_token_.end() ? entries_[it->second].count : 0;
    }

private:
    std::vector<Entry> entries_;
    std::unordered_map<int, size_t> index_by_token_;
    size_t total_count_ = 0;
};

namespace detail {

// Barrier against -ffast-math / -ffinite-math-only folding float finite checks away.
// Used only on sparse overrides, the final k selected candidates, and softmax sum —
// never per vocabulary element on the hot scan.
inline bool is_finite_f32(float v) {
    volatile float vf = v;
    float copy = vf;
    uint32_t bits = 0;
    std::memcpy(&bits, &copy, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

// Bit-level bf16 finiteness check + fp32 conversion (zero volatile spills,
// immune to -ffast-math / -ffinite-math-only because exponent test is integer).
inline bool bf16_bits_to_finite_f32(uint16_t raw, float& out) {
    if ((raw & 0x7F80u) == 0x7F80u) return false;
    const uint32_t fbits = static_cast<uint32_t>(raw) << 16;
    std::memcpy(&out, &fbits, sizeof(out));
    return true;
}

inline uint16_t f32_to_bf16_bits_rne(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        // Inf or NaN
        if ((bits & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

struct TopCandidate {
    float logit;
    int id;
};

struct MinHeapByLogit {
    bool operator()(const TopCandidate& a, const TopCandidate& b) const {
        // std::make_heap with this comparator forms a min-heap (front = smallest logit)
        return a.logit > b.logit;
    }
};

struct SparseLogitOverride {
    int id = 0;
    float logit = 0.0f;
    bool finite = false;
    bool is_banned = false;
};

struct HostSamplingBuffers {
    std::vector<TopCandidate> heap;
    std::vector<TopCandidate> sorted;
    std::vector<float> probabilities;
    std::vector<SparseLogitOverride> overrides;
    TokenFrequencyTracker scratch_tracker;
};

inline void apply_penalties_host(float* logits_f, int vocab_size,
                                 const TokenFrequencyTracker& tracker,
                                 float repetition_penalty,
                                 float presence_penalty,
                                 float frequency_penalty) {
    if (tracker.empty() || vocab_size <= 0 || !logits_f) return;
    if (repetition_penalty == 1.0f && presence_penalty == 0.0f && frequency_penalty == 0.0f) return;

    for (const auto& entry : tracker.entries()) {
        const int token_id = entry.token_id;
        if (token_id < 0 || token_id >= vocab_size) continue;

        // Repetition penalty (multiplicative)
        if (repetition_penalty != 1.0f) {
            if (logits_f[token_id] > 0.0f) {
                logits_f[token_id] /= repetition_penalty;
            } else {
                logits_f[token_id] *= repetition_penalty;
            }
        }

        // Presence penalty (additive, flat)
        logits_f[token_id] -= presence_penalty;

        // Frequency penalty (additive, proportional to count)
        logits_f[token_id] -= frequency_penalty * static_cast<float>(entry.count);
    }
}

template <bool CheckPostScaleFinite, typename ProcessFn>
inline void scan_bf16_with_overrides(const uint16_t* raw_bf16, int vocab_size,
                                     float inv_temperature,
                                     const std::vector<SparseLogitOverride>& overrides,
                                     ProcessFn&& process) {
    int prev = 0;
    for (const auto& ov : overrides) {
        for (int i = prev; i < ov.id; ++i) {
            float v = 0.0f;
            if (bf16_bits_to_finite_f32(raw_bf16[i], v)) {
                const float scaled = v * inv_temperature;
                if constexpr (CheckPostScaleFinite) {
                    if (!is_finite_f32(scaled)) continue;
                }
                process(scaled, i);
            }
        }
        if (ov.finite) {
            process(ov.logit, ov.id);
        }
        prev = ov.id + 1;
    }
    for (int i = prev; i < vocab_size; ++i) {
        float v = 0.0f;
        if (bf16_bits_to_finite_f32(raw_bf16[i], v)) {
            const float scaled = v * inv_temperature;
            if constexpr (CheckPostScaleFinite) {
                if (!is_finite_f32(scaled)) continue;
            }
            process(scaled, i);
        }
    }
}

// Single-pass top-k / top-p sampling over raw bf16 logits with optional sparse
// overrides (penalties and/or banned tokens). Zero per-element volatile spills
// on the hot path; post-selection finiteness check on the final k candidates.
inline int sample_bf16_bits_topk_topp(HostSamplingBuffers& buffers,
                                      const uint16_t* raw_bf16, int vocab_size,
                                      int top_k, float top_p,
                                      float inv_temperature,
                                      const std::vector<SparseLogitOverride>& overrides,
                                      std::mt19937& rng) {
    if (vocab_size <= 0) return 0;

    int k = top_k;
    if (k <= 0 || k > vocab_size) k = vocab_size;

    if (k <= 64) {
        constexpr float neg_inf = -1.0e30f;
        float sorted_logits[64];
        int sorted_ids[64];
        float probs[64];

        auto run_scan = [&](auto check_tag) {
            constexpr bool kCheck = decltype(check_tag)::value;
            for (int i = 0; i < 64; ++i) {
                sorted_logits[i] = neg_inf;
                sorted_ids[i] = -1;
                probs[i] = 0.0f;
            }
            float threshold = neg_inf;
            scan_bf16_with_overrides<kCheck>(
                raw_bf16, vocab_size, inv_temperature, overrides,
                [&](float logit, int id) {
                    if (logit <= threshold) return;
                    int pos = k - 1;
                    while (pos > 0 && logit > sorted_logits[pos - 1]) {
                        sorted_logits[pos] = sorted_logits[pos - 1];
                        sorted_ids[pos] = sorted_ids[pos - 1];
                        --pos;
                    }
                    sorted_logits[pos] = logit;
                    sorted_ids[pos] = id;
                    threshold = sorted_logits[k - 1];
                });
        };

        run_scan(std::false_type{});

        int valid_k = 0;
        bool any_nonfinite = false;
        while (valid_k < k && sorted_ids[valid_k] >= 0) {
            if (!is_finite_f32(sorted_logits[valid_k])) {
                any_nonfinite = true;
                break;
            }
            ++valid_k;
        }
        if (any_nonfinite) {
            // Pathological overflow case (e.g. finite bf16 ~3e38 * inv_temp -> +Inf):
            // re-scan with per-element finiteness check so overflowed logits never
            // evict valid finite candidates.
            run_scan(std::true_type{});
            valid_k = 0;
            while (valid_k < k && sorted_ids[valid_k] >= 0) ++valid_k;
        }

        if (valid_k == 0) {
            return -1;
        }
        k = valid_k;

        const float max_val = sorted_logits[0];
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            const float p = std::exp(sorted_logits[i] - max_val);
            probs[i] = p;
            sum += p;
        }
        if (sum <= 0.0f || !is_finite_f32(sum)) {
            return sorted_ids[0];
        }
        for (int i = 0; i < k; ++i) {
            probs[i] /= sum;
        }

        const float p_cut = std::clamp(top_p, 1e-6f, 1.0f);
        int keep = k;
        if (p_cut < 0.999999f) {
            float cdf = 0.0f;
            keep = 0;
            for (int i = 0; i < k; ++i) {
                cdf += probs[i];
                keep = i + 1;
                if (cdf >= p_cut) {
                    break;
                }
            }
            if (keep == 0) keep = 1;

            float kept_sum = 0.0f;
            for (int i = 0; i < keep; ++i) {
                kept_sum += probs[i];
            }
            if (kept_sum > 0.0f) {
                for (int i = 0; i < keep; ++i) {
                    probs[i] /= kept_sum;
                }
            }
        }

        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        const float r = dist(rng);

        float cumsum = 0.0f;
        for (int i = 0; i < keep; ++i) {
            cumsum += probs[i];
            if (r <= cumsum) {
                return sorted_ids[i];
            }
        }
        return sorted_ids[keep - 1];
    }

    auto& heap = buffers.heap;
    auto& sorted = buffers.sorted;
    auto& probs = buffers.probabilities;
    MinHeapByLogit cmp;

    auto run_heap_scan = [&](auto check_tag) {
        constexpr bool kCheck = decltype(check_tag)::value;
        heap.clear();
        heap.reserve(static_cast<size_t>(k));
        bool heap_ready = false;

        scan_bf16_with_overrides<kCheck>(
            raw_bf16, vocab_size, inv_temperature, overrides,
            [&](float v, int i) {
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
            });

        if (!heap_ready && !heap.empty()) {
            std::make_heap(heap.begin(), heap.end(), cmp);
        }
    };

    run_heap_scan(std::false_type{});

    bool any_nonfinite = false;
    for (const auto& cand : heap) {
        if (!is_finite_f32(cand.logit)) {
            any_nonfinite = true;
            break;
        }
    }
    if (any_nonfinite) {
        run_heap_scan(std::true_type{});
    }

    if (heap.empty()) return -1;

    sorted = heap;
    std::sort(sorted.begin(), sorted.end(),
              [](const TopCandidate& a, const TopCandidate& b) {
                  return a.logit > b.logit;
              });

    const float max_val = sorted[0].logit;
    probs.resize(sorted.size());
    float sum = 0.0f;
    for (size_t i = 0; i < sorted.size(); ++i) {
        const float p = std::exp(sorted[i].logit - max_val);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0f || !is_finite_f32(sum)) {
        return sorted[0].id;
    }
    for (float& p : probs) {
        p /= sum;
    }

    const float p_cut = std::clamp(top_p, 1e-6f, 1.0f);
    size_t keep = probs.size();
    if (p_cut < 0.999999f) {
        float cdf = 0.0f;
        keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cdf += probs[i];
            keep = i + 1;
            if (cdf >= p_cut) {
                break;
            }
        }
        if (keep == 0) keep = 1;

        float kept_sum = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            kept_sum += probs[i];
        }
        if (kept_sum > 0.0f) {
            for (size_t i = 0; i < keep; ++i) {
                probs[i] /= kept_sum;
            }
        }
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float r = dist(rng);

    float cumsum = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        cumsum += probs[i];
        if (r <= cumsum) {
            return sorted[i].id;
        }
    }
    return sorted[keep - 1].id;
}

// Fused single-pass host sampling over raw bf16 logits.
// Combines bf16->f32 conversion, sparse repetition/presence/frequency penalties,
// banned token masking, temperature scaling, and top-k/top-p selection into a
// single pass over raw_bf16[0..vocab_size).
inline int sample_bf16_bits_host(HostSamplingBuffers& buffers,
                                 const uint16_t* raw_bf16, int vocab_size,
                                 const GenerationConfig& gen_config,
                                 const TokenFrequencyTracker& tracker,
                                 std::mt19937& rng,
                                 const std::vector<int>* banned_ids = nullptr) {
    if (vocab_size <= 0) return 0;

    const bool has_banned = banned_ids != nullptr && !banned_ids->empty();
    const bool has_penalties = gen_config.has_penalties();
    const float inv_temperature = 1.0f / std::max(gen_config.temperature, 1e-6f);
    const int top_k = std::min(gen_config.top_k, vocab_size);

    auto& overrides = buffers.overrides;
    overrides.clear();

    if (!gen_config.do_sample) {
        if (has_banned) {
            const uint16_t mask_bf16_bits = f32_to_bf16_bits_rne(-1.0e30f);
            float mask_f32 = 0.0f;
            const bool mask_finite = bf16_bits_to_finite_f32(mask_bf16_bits, mask_f32);
            overrides.reserve(banned_ids->size());
            for (int id : *banned_ids) {
                if (id >= 0 && id < vocab_size) {
                    overrides.push_back(SparseLogitOverride{id, mask_f32, mask_finite, true});
                }
            }
            if (overrides.size() > 1) {
                std::sort(overrides.begin(), overrides.end(),
                          [](const SparseLogitOverride& a, const SparseLogitOverride& b) {
                              return a.id < b.id;
                          });
                overrides.erase(
                    std::unique(overrides.begin(), overrides.end(),
                                [](const SparseLogitOverride& a, const SparseLogitOverride& b) {
                                    return a.id == b.id;
                                }),
                    overrides.end());
            }
        }
        int best_id = -1;
        float best_val = 0.0f;
        scan_bf16_with_overrides<false>(
            raw_bf16, vocab_size, /*inv_temperature=*/1.0f, overrides,
            [&](float v, int i) {
                if (best_id < 0 || v > best_val) {
                    best_val = v;
                    best_id = i;
                }
            });
        return best_id;
    }

    const size_t expected_overrides =
        (has_penalties ? tracker.unique_count() : 0) +
        (has_banned ? banned_ids->size() : 0);
    if (expected_overrides > 0) {
        overrides.reserve(expected_overrides);
    }

    if (has_penalties && !tracker.empty()) {
        const float rep = gen_config.repetition_penalty;
        const float pres = gen_config.presence_penalty;
        const float freq = gen_config.frequency_penalty;
        for (const auto& entry : tracker.entries()) {
            const int id = entry.token_id;
            if (id < 0 || id >= vocab_size) continue;
            float v = 0.0f;
            if (!bf16_bits_to_finite_f32(raw_bf16[id], v)) {
                overrides.push_back(SparseLogitOverride{id, 0.0f, false, false});
                continue;
            }
            if (rep != 1.0f) {
                if (v > 0.0f) {
                    v /= rep;
                } else {
                    v *= rep;
                }
            }
            v -= pres;
            v -= freq * static_cast<float>(entry.count);
            v *= inv_temperature;
            overrides.push_back(SparseLogitOverride{id, v, is_finite_f32(v), false});
        }
    }

    if (has_banned) {
        float masked_val = -1.0e30f;
        if (!has_penalties) {
            const uint16_t mask_bf16_bits = f32_to_bf16_bits_rne(-1.0e30f);
            bf16_bits_to_finite_f32(mask_bf16_bits, masked_val);
        }
        const float scaled_masked = masked_val * inv_temperature;
        const bool masked_finite = is_finite_f32(scaled_masked);
        for (int id : *banned_ids) {
            if (id >= 0 && id < vocab_size) {
                overrides.push_back(SparseLogitOverride{id, scaled_masked, masked_finite, true});
            }
        }
    }

    if (overrides.size() > 1) {
        std::sort(overrides.begin(), overrides.end(),
                  [](const SparseLogitOverride& a, const SparseLogitOverride& b) {
                      if (a.id != b.id) return a.id < b.id;
                      // Banned mask always takes precedence over penalized logit.
                      return a.is_banned && !b.is_banned;
                  });
        overrides.erase(
            std::unique(overrides.begin(), overrides.end(),
                        [](const SparseLogitOverride& a, const SparseLogitOverride& b) {
                            return a.id == b.id;
                        }),
            overrides.end());
    }

    return sample_bf16_bits_topk_topp(
        buffers, raw_bf16, vocab_size, top_k, gen_config.top_p,
        inv_temperature, overrides, rng);
}

} // namespace detail
} // namespace ops
