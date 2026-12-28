#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace aila::server::detail {
// One immutable, independent host checkpoint. It is not an ordinary session,
// an LCP candidate, or an LRU entry. The release callback owns backing lifetime.
struct PinnedSystemPrefix final {
    std::vector<int32_t> tokens;
    std::string epoch;
    uint64_t modelId = 0;
    std::string key;
    uint64_t bytes = 0;
    std::function<void()> release;
    PinnedSystemPrefix() = default;
    PinnedSystemPrefix(const PinnedSystemPrefix&) = delete;
    PinnedSystemPrefix& operator=(const PinnedSystemPrefix&) = delete;
    ~PinnedSystemPrefix() { if (release) { try { release(); } catch (...) {} } }
    bool Matches(const std::string& workerEpoch, const std::vector<int32_t>& systemTokens,
                 const std::vector<int32_t>& prompt) const noexcept {
        return epoch == workerEpoch && !tokens.empty() && tokens == systemTokens &&
               tokens.size() < prompt.size() &&
               std::equal(tokens.begin(), tokens.end(), prompt.begin());
    }
};
} // namespace aila::server::detail
