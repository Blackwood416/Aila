#include "chat/StructuredStreamParser.hpp"

#include "chat/AssistantOutputParser.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <utility>

namespace aila::chat {
namespace {

constexpr const char* kThinkOpen = "<think>";
constexpr const char* kThinkClose = "</think>";
constexpr const char* kToolOpen = "<tool_call>";
constexpr const char* kToolClose = "</tool_call>";

std::string trim(const std::string& value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }

    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return value.substr(begin, end - begin);
}

void trim_left_in_place(std::string& value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }
    value.erase(0, begin);
}

size_t longest_suffix_matching_prefix(const std::string& value, const std::string& marker) {
    const size_t max_len = std::min(value.size(), marker.size() - 1);
    for (size_t len = max_len; len > 0; --len) {
        if (value.compare(value.size() - len, len, marker, 0, len) == 0) {
            return len;
        }
    }
    return 0;
}

size_t longest_content_marker_prefix_suffix(const std::string& value) {
    const std::string markers[] = {kThinkOpen, kThinkClose, kToolOpen};
    size_t best = 0;
    for (const auto& marker : markers) {
        best = std::max(best, longest_suffix_matching_prefix(value, marker));
    }
    return best;
}

std::string unwrap_tool_call_block(const std::string& text) {
    const std::string trimmed = trim(text);
    const std::string open = kToolOpen;
    const std::string close = kToolClose;
    if (trimmed.rfind(open, 0) != 0) {
        return trimmed;
    }

    const size_t inner_begin = open.size();
    const size_t close_pos = trimmed.rfind(close);
    if (close_pos == std::string::npos || close_pos < inner_begin) {
        return trimmed.substr(inner_begin);
    }
    return trimmed.substr(inner_begin, close_pos - inner_begin);
}

} // namespace

void StructuredStreamParser::push(const std::string& text,
                                  std::vector<StructuredStreamEvent>& out_events) {
    buffer_ += text;
    process(out_events, false);
}

void StructuredStreamParser::finish(std::vector<StructuredStreamEvent>& out_events) {
    process(out_events, true);
    if (buffer_.empty()) {
        scan_offset_ = 0;
        return;
    }

    if (state_ == State::Reasoning) {
        emit(StructuredStreamEventType::ReasoningDelta, trim(buffer_), out_events);
    } else if (state_ == State::ToolCall) {
        emit(StructuredStreamEventType::ToolCallDelta, buffer_, out_events);
    } else {
        emit(StructuredStreamEventType::ContentDelta, buffer_, out_events);
    }
    buffer_.clear();
    scan_offset_ = 0;
}

void StructuredStreamParser::process(std::vector<StructuredStreamEvent>& out_events, bool final) {
    constexpr size_t kThinkOpenLen = 7;   // "<think>"
    constexpr size_t kThinkCloseLen = 8;  // "</think>"
    constexpr size_t kToolCloseLen = 12;  // "</tool_call>"
    while (!buffer_.empty()) {
        if (state_ == State::Reasoning) {
            const size_t close = buffer_.find(kThinkClose, scan_offset_);
            if (close == std::string::npos) {
                const size_t keep = final ? 0 : longest_suffix_matching_prefix(buffer_, kThinkClose);
                if (buffer_.size() <= keep) {
                    scan_offset_ = buffer_.size() > (kThinkCloseLen - 1)
                        ? buffer_.size() - (kThinkCloseLen - 1)
                        : 0;
                    return;
                }
                emit(StructuredStreamEventType::ReasoningDelta,
                     buffer_.substr(0, buffer_.size() - keep),
                     out_events);
                buffer_.erase(0, buffer_.size() - keep);
                scan_offset_ = 0;
                return;
            }

            emit(StructuredStreamEventType::ReasoningDelta, trim(buffer_.substr(0, close)), out_events);
            buffer_.erase(0, close + kThinkCloseLen);
            trim_left_in_place(buffer_);
            scan_offset_ = 0;
            state_ = State::Content;
            continue;
        }

        if (state_ == State::ToolCall) {
            const size_t close = buffer_.find(kToolClose, scan_offset_);
            if (close == std::string::npos) {
                scan_offset_ = buffer_.size() > (kToolCloseLen - 1)
                    ? buffer_.size() - (kToolCloseLen - 1)
                    : 0;
                return;
            }

            const size_t block_end = close + kToolCloseLen;
            emit(StructuredStreamEventType::ToolCallDelta, buffer_.substr(0, block_end), out_events);
            buffer_.erase(0, block_end);
            scan_offset_ = 0;
            state_ = State::Content;
            continue;
        }

        const size_t think_pos = buffer_.find(kThinkOpen);
        const size_t think_close_pos = buffer_.find(kThinkClose);
        const size_t tool_pos = buffer_.find(kToolOpen);
        size_t marker_pos = std::string::npos;
        bool marker_is_think = false;
        bool marker_is_orphan_think_close = false;
        if (think_pos != std::string::npos && (tool_pos == std::string::npos || think_pos < tool_pos)) {
            marker_pos = think_pos;
            marker_is_think = true;
        } else if (tool_pos != std::string::npos) {
            marker_pos = tool_pos;
        }
        if (think_close_pos != std::string::npos &&
            (marker_pos == std::string::npos || think_close_pos < marker_pos)) {
            marker_pos = think_close_pos;
            marker_is_think = false;
            marker_is_orphan_think_close = true;
        }

        if (marker_pos == std::string::npos) {
            const size_t keep = final ? 0 : longest_content_marker_prefix_suffix(buffer_);
            if (buffer_.size() <= keep) {
                return;
            }
            emit(StructuredStreamEventType::ContentDelta,
                 buffer_.substr(0, buffer_.size() - keep),
                 out_events);
            buffer_.erase(0, buffer_.size() - keep);
            return;
        }

        if (marker_is_orphan_think_close) {
            emit(StructuredStreamEventType::ReasoningDelta, trim(buffer_.substr(0, marker_pos)), out_events);
            buffer_.erase(0, marker_pos + kThinkCloseLen);
            trim_left_in_place(buffer_);
            continue;
        }

        if (marker_pos > 0) {
            emit(StructuredStreamEventType::ContentDelta, buffer_.substr(0, marker_pos), out_events);
            buffer_.erase(0, marker_pos);
            continue;
        }

        if (marker_is_think) {
            buffer_.erase(0, kThinkOpenLen);
            trim_left_in_place(buffer_);
            scan_offset_ = 0;
            state_ = State::Reasoning;
        } else {
            scan_offset_ = 0;
            state_ = State::ToolCall;
        }
    }
}

void StructuredStreamParser::emit(StructuredStreamEventType type,
                                  const std::string& text,
                                  std::vector<StructuredStreamEvent>& out_events) {
    if (text.empty()) {
        return;
    }

    StructuredStreamEvent event;
    event.type = type;
    event.text = text;

    if (type == StructuredStreamEventType::ToolCallDelta) {
        ChatToolCall call;
        if (parse_tool_call_content(unwrap_tool_call_block(text), call)) {
            call.id = "call_" + std::to_string(next_tool_call_index_++);
            event.tool_call_id = call.id;
            event.tool_name = call.function.name;
            event.arguments_delta = call.function.arguments_json;
            event.tool_calls.push_back(std::move(call));
        } else {
            event.warnings.emplace_back("Malformed tool_call block: leaving raw text in stream");
        }
    }

    out_events.push_back(std::move(event));
}

} // namespace aila::chat
