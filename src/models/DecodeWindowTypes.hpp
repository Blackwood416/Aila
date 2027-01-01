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

namespace aila {

// POD descriptor of a target model's LM head weight layout for DFlash2 L0 draft graph fusion.
struct DFlash2LmHeadL0Desc {
    enum class Kind { None = 0, W8A16 = 1, NF4 = 2, BF16_NT = 3, MLX = 4, INT4Sym = 5 };
    Kind kind = Kind::None;
    const void* weight_ptr = nullptr;
    const void* scale_ptr = nullptr;
    const void* bias_ptr = nullptr;
    bool weight_is_u8 = false;  // for W8A16 (false = I8, true = U8)
    bool scale_is_bf16 = false;
    bool s4_ba = false;         // for INT4Sym (in-place oneDNN s4 format_tag::ba)
    int group_size = 64;
    int bits = 4;               // for MLX affine
};

} // namespace aila
