#pragma once

#include "chat/ChatTypes.hpp"

#include <string>
#include <unordered_set>

namespace aila::chat {

bool parse_tool_call_content(const std::string& content, ChatToolCall& tool_call);
bool parse_tool_call_content(const std::string& content,
                             ChatToolCall& tool_call,
                             const std::unordered_set<std::string>& string_param_names);
AssistantChatResult parse_assistant_output(const std::string& raw_text);
std::string strip_thinking_blocks(const std::string& raw_text);

} // namespace aila::chat
