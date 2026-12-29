#pragma once

#include <string_view>

namespace aila {

// Three-tier governance classification for all Aila configuration knobs.
//   Standard     - Stable end-user surface (CLI / config.json / WebUI / main docs).
//   Experimental - Opt-in or evolving tuning knobs (may change between releases).
//   Test         - Developer diagnostics, profiling, dumps, and kernel ablations.
enum class ConfigTier {
    Standard = 0,
    Experimental = 1,
    Test = 2,
};

inline constexpr std::string_view ConfigTierToString(ConfigTier tier) noexcept {
    switch (tier) {
        case ConfigTier::Standard:     return "standard";
        case ConfigTier::Experimental: return "experimental";
        case ConfigTier::Test:         return "test";
    }
    return "experimental";
}

inline bool ParseConfigTier(std::string_view value, ConfigTier* out) noexcept {
    if (!out) return false;
    if (value == "standard") {
        *out = ConfigTier::Standard;
        return true;
    }
    if (value == "experimental") {
        *out = ConfigTier::Experimental;
        return true;
    }
    if (value == "test") {
        *out = ConfigTier::Test;
        return true;
    }
    return false;
}

} // namespace aila
