#pragma once

#include "chat/ChatTypes.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace aila::chat {

struct ChatTemplateRenderInput {
    std::string template_source;
    const ChatRequest* request = nullptr;
    bool add_generation_prompt = true;
    std::string bos_token;
    std::string eos_token;
    // Optional non-owning overrides to avoid copying ChatRequest or large template
    // strings in callers such as ChatFormatter.
    std::string_view template_source_view;
    const ChatTemplateOptions* template_options_override = nullptr;
    const std::vector<ChatTool>* tools_override = nullptr;
};

struct ChatTemplateRenderOutput {
    std::string text;
    bool has_generation_prompt_guard = false;
};

struct ChatTemplateCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t parses = 0;
    uint64_t evictions = 0;
    size_t entries = 0;
    size_t capacity = 0;
};

class ChatTemplateEngine {
public:
    bool render(const ChatTemplateRenderInput& input,
                ChatTemplateRenderOutput& output,
                std::string* error_message = nullptr) const;

    static ChatTemplateCacheStats cache_stats();
    static void clear_cache_for_testing();
};

} // namespace aila::chat
