#pragma once

#include "types/Types.hpp"
#include "ops/HostSampling.hpp"

#include <array>
#include <functional>
#include <optional>
#include <random>
#include <vector>

namespace aila::inference {

// Borrowed only for the duration of a synchronous execution step. The RNG
// belongs to the request, even when the execution slot is shared.
struct SamplingInput {
    const GenerationConfig& config;
    const std::vector<int>& generatedIds;
    std::mt19937& rng;
    bool forceHost = false;
    bool legacyPrefillLogits = false;
    const std::vector<int>* bannedTokenIds = nullptr;
    const ops::TokenFrequencyTracker* tokenFrequencies = nullptr;
};

// A single-sequence two-position window. The incoming pending token is always
// consumed. An accepted first output may also be cached; the bonus never is.
// The selector runs synchronously before prefix commit, under execution locks.
struct DecodeWindowResult {
    int tokenId = -1;
    std::optional<int> bonusTokenId;
    int consumedInputs = 1;
    int cacheLength = 0;
    bool firstTokenCached = false;
    static constexpr int kMaxExtraBonus = 16;
    std::array<int, kMaxExtraBonus> extraBonusTokenIds{{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}};
    int extraBonusCount = 0;
};
using DecodeWindowSelector = std::function<bool(int)>;

} // namespace aila::inference
