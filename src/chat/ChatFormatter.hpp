#pragma once

#include "chat/ChatTemplateEngine.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace aila::chat {

struct ChatFormatInput {
    const ChatRequest* request = nullptr;
    ModelFamily family = ModelFamily::Unknown;
    bool is_qwen35_0p8b = false;
    std::string tokenizer_chat_template;
    std::string bos_token;
    std::string eos_token;
    // Hosts with an isolated CRT can provide the current process environment.
    // An explicit empty string means unset; nullopt uses the local CRT lookup.
    std::optional<std::string> environment_template_text;
    std::optional<std::string> environment_template_path;
};

struct ChatFormatTextResult {
    std::string text;
    std::string template_name;
    bool has_generation_prompt_guard = false;
};

struct RecurrentPrefillAnchorResult {
    size_t anchor = 0;
    bool used_single_pass = false;
};

class ChatFormatter {
public:
    bool render_text(const ChatFormatInput& input,
                     bool add_generation_prompt,
                     ChatFormatTextResult& output,
                     std::string* error_message = nullptr) const;
};

// Derives the recurrent prefill snapshot anchor from the single rendered prompt
// and token sequence when the template exposes a recognized generation-prompt
// suffix boundary. Falls back to a two-pass render_text(..., false, ...) check
// for custom templates with unrecognized boundaries.
RecurrentPrefillAnchorResult resolve_recurrent_prefill_anchor(
    const ChatFormatter& formatter,
    const ChatFormatInput& format_input,
    const ChatFormatTextResult& rendered,
    const std::vector<int>& full_ids,
    int im_start_id,
    const std::function<std::vector<int>(const std::string&)>& encode_fn,
    std::string* fallback_error = nullptr);

} // namespace aila::chat
