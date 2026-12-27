#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace aila::generation {

// Optional engine-side guard that suppresses stop tokens (EOS) while the model
// is inside an unclosed <tool_call>...</tool_call> block, preventing premature
// mid-argument termination on long single-turn generations without full grammar
// overhead. Bounded by maxToolTokens so a stray prose marker cannot loop.
struct ToolCallGuardOptions {
    int32_t openTokenId = -1;
    int32_t closeTokenId = -1;
    int32_t thinkOpenTokenId = -1;
    int32_t thinkCloseTokenId = -1;
    bool promptOpensThink = false;
    uint32_t maxToolTokens = 32768;
};

inline const char* ValidateToolCallGuard(const ToolCallGuardOptions& options,
                                         uint32_t vocabSize,
                                         const std::vector<int32_t>& stopTokenIds) {
    const auto validId = [vocabSize](int32_t id) {
        return id >= 0 && static_cast<uint32_t>(id) < vocabSize;
    };
    const auto isStop = [&stopTokenIds](int32_t id) {
        return std::find(stopTokenIds.begin(), stopTokenIds.end(), id) != stopTokenIds.end();
    };
    if (!validId(options.openTokenId) || !validId(options.closeTokenId) ||
        options.openTokenId == options.closeTokenId) {
        return "Tool call guard markers must be distinct valid token IDs";
    }
    if (isStop(options.openTokenId) || isStop(options.closeTokenId)) {
        return "Tool call guard markers must not be stop tokens";
    }
    if (options.thinkOpenTokenId >= 0 || options.thinkCloseTokenId >= 0) {
        if (!validId(options.thinkOpenTokenId) || !validId(options.thinkCloseTokenId) ||
            options.thinkOpenTokenId == options.thinkCloseTokenId) {
            return "Tool call guard thinking markers must be distinct valid token IDs";
        }
        if (isStop(options.thinkOpenTokenId) || isStop(options.thinkCloseTokenId)) {
            return "Tool call guard thinking markers must not be stop tokens";
        }
    }
    return nullptr;
}

} // namespace aila::generation
