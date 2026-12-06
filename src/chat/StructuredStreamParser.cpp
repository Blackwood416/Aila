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

void StructuredStreamParser::FenceQuoteTracker::reset() noexcept {
    in_fence = false;
    fence_char = '\0';
    fence_len = 0;
    line_phase = LineFencePhase::LeadingSpace;
    line_marker_char = '\0';
    line_marker_len = 0;
    line_has_backtick_in_info = false;
    tracked_offset = 0;
    last_char = '\0';
    has_last_char = false;
}

void StructuredStreamParser::FenceQuoteTracker::advance(std::string_view text) noexcept {
    for (const char ch : text) {
        if (ch == '\n') {
            if (!in_fence) {
                if ((line_phase == LineFencePhase::MarkerRun ||
                     line_phase == LineFencePhase::TrailingSpace ||
                     line_phase == LineFencePhase::InfoOrTrailing) &&
                    line_marker_len >= 3 &&
                    (line_marker_char != '`' || !line_has_backtick_in_info)) {
                    in_fence = true;
                    fence_char = line_marker_char;
                    fence_len = line_marker_len;
                }
            } else if ((line_phase == LineFencePhase::MarkerRun ||
                        line_phase == LineFencePhase::TrailingSpace) &&
                       line_marker_char == fence_char &&
                       line_marker_len >= fence_len) {
                in_fence = false;
                fence_char = '\0';
                fence_len = 0;
            }
            line_phase = LineFencePhase::LeadingSpace;
            line_marker_char = '\0';
            line_marker_len = 0;
            line_has_backtick_in_info = false;
            continue;
        }

        switch (line_phase) {
        case LineFencePhase::LeadingSpace:
            if (ch == ' ' || ch == '\t') {
                // Allow leading indentation before fence markers.
            } else if (ch == '`' || ch == '~') {
                if (!in_fence || ch == fence_char) {
                    line_phase = LineFencePhase::MarkerRun;
                    line_marker_char = ch;
                    line_marker_len = 1;
                } else {
                    line_phase = LineFencePhase::NotFence;
                }
            } else {
                line_phase = LineFencePhase::NotFence;
            }
            break;
        case LineFencePhase::MarkerRun:
            if (ch == line_marker_char) {
                ++line_marker_len;
            } else if (line_marker_len >= 3) {
                if (ch == ' ' || ch == '\t' || ch == '\r') {
                    line_phase = LineFencePhase::TrailingSpace;
                } else {
                    line_phase = LineFencePhase::InfoOrTrailing;
                    if (ch == '`') {
                        line_has_backtick_in_info = true;
                    }
                }
            } else {
                line_phase = LineFencePhase::NotFence;
            }
            break;
        case LineFencePhase::TrailingSpace:
            if (ch != ' ' && ch != '\t' && ch != '\r') {
                line_phase = LineFencePhase::InfoOrTrailing;
                if (ch == '`') {
                    line_has_backtick_in_info = true;
                }
            }
            break;
        case LineFencePhase::InfoOrTrailing:
            if (ch == '`') {
                line_has_backtick_in_info = true;
            }
            break;
        case LineFencePhase::NotFence:
            break;
        }
    }
}

void StructuredStreamParser::FenceQuoteTracker::record_emitted(std::string_view emitted) noexcept {
    if (emitted.empty()) {
        return;
    }
    if (emitted.size() > tracked_offset) {
        advance(emitted.substr(tracked_offset));
    }
    last_char = emitted.back();
    has_last_char = true;
}

void StructuredStreamParser::push(const std::string& text,
                                  std::vector<StructuredStreamEvent>& out_events) {
    push_with_tool_sink(text, out_events, {});
}

void StructuredStreamParser::push_with_tool_sink(const std::string& text,
                                                 std::vector<StructuredStreamEvent>& out_events,
                                                 const ToolChunkSink& tool_sink) {
    buffer_ += text;
    process(out_events, false, tool_sink);
}

void StructuredStreamParser::finish(std::vector<StructuredStreamEvent>& out_events) {
    finish_with_tool_sink(out_events, {});
}

void StructuredStreamParser::finish_with_tool_sink(std::vector<StructuredStreamEvent>& out_events,
                                                   const ToolChunkSink& tool_sink) {
    process(out_events, true, tool_sink);
    if (buffer_.empty()) {
        scan_offset_ = 0;
        reasoning_tracker_.reset();
        content_tracker_.reset();
        return;
    }

    if (state_ == State::Reasoning) {
        emit(StructuredStreamEventType::ReasoningDelta, trim(buffer_), out_events);
    } else if (state_ == State::ToolCall) {
        if (tool_sink) {
            tool_sink(std::string_view(buffer_), false);
        } else {
            emit(StructuredStreamEventType::ToolCallDelta, buffer_, out_events);
        }
    } else {
        emit(StructuredStreamEventType::ContentDelta, buffer_, out_events);
    }
    buffer_.clear();
    scan_offset_ = 0;
    reasoning_tracker_.reset();
    content_tracker_.reset();
}

void StructuredStreamParser::process(std::vector<StructuredStreamEvent>& out_events,
                                     bool final,
                                     const ToolChunkSink& tool_sink) {
    constexpr size_t kThinkOpenLen = 7;   // "<think>"
    constexpr size_t kThinkCloseLen = 8;  // "</think>"
    constexpr size_t kToolOpenLen = 11;   // "<tool_call>"
    constexpr size_t kToolCloseLen = 12;  // "</tool_call>"
    while (!buffer_.empty()) {
        if (state_ == State::Reasoning) {
            size_t search_pos = scan_offset_;
            size_t real_close = std::string::npos;
            bool hold_for_quote_lookahead = false;
            size_t hold_from = std::string::npos;

            while (search_pos < buffer_.size()) {
                const size_t close = buffer_.find(kThinkClose, search_pos);
                if (close == std::string::npos) {
                    break;
                }
                if (close > reasoning_tracker_.tracked_offset) {
                    reasoning_tracker_.advance(std::string_view(buffer_).substr(
                        reasoning_tracker_.tracked_offset, close - reasoning_tracker_.tracked_offset));
                    reasoning_tracker_.tracked_offset = close;
                }
                if (reasoning_tracker_.in_fence) {
                    search_pos = close + kThinkCloseLen;
                    continue;
                }
                const bool has_before = (close > 0) || reasoning_tracker_.has_last_char;
                const char before = (close > 0) ? buffer_[close - 1] : reasoning_tracker_.last_char;
                if (has_before && (before == '`' || before == '"' || before == '\'')) {
                    const size_t after_idx = close + kThinkCloseLen;
                    if (after_idx >= buffer_.size()) {
                        if (!final) {
                            hold_for_quote_lookahead = true;
                            hold_from = (close > 0) ? (close - 1) : 0;
                            break;
                        }
                    } else if (buffer_[after_idx] == before) {
                        search_pos = after_idx + 1;
                        continue;
                    }
                }
                real_close = close;
                break;
            }

            if (hold_for_quote_lookahead) {
                if (hold_from > 0) {
                    const std::string emitted = buffer_.substr(0, hold_from);
                    reasoning_tracker_.record_emitted(emitted);
                    emit(StructuredStreamEventType::ReasoningDelta, emitted, out_events);
                    buffer_.erase(0, hold_from);
                    reasoning_tracker_.tracked_offset = reasoning_tracker_.tracked_offset > hold_from
                        ? (reasoning_tracker_.tracked_offset - hold_from)
                        : 0;
                }
                scan_offset_ = 0;
                return;
            }

            if (real_close == std::string::npos) {
                const size_t keep = final ? 0 : longest_suffix_matching_prefix(buffer_, kThinkClose);
                if (buffer_.size() <= keep) {
                    scan_offset_ = buffer_.size() > (kThinkCloseLen - 1)
                        ? buffer_.size() - (kThinkCloseLen - 1)
                        : 0;
                    return;
                }
                const size_t emit_len = buffer_.size() - keep;
                const std::string emitted = buffer_.substr(0, emit_len);
                reasoning_tracker_.record_emitted(emitted);
                emit(StructuredStreamEventType::ReasoningDelta, emitted, out_events);
                buffer_.erase(0, emit_len);
                reasoning_tracker_.tracked_offset = 0;
                scan_offset_ = 0;
                return;
            }

            emit(StructuredStreamEventType::ReasoningDelta, trim(buffer_.substr(0, real_close)), out_events);
            buffer_.erase(0, real_close + kThinkCloseLen);
            trim_left_in_place(buffer_);
            reasoning_tracker_.reset();
            content_tracker_.reset();
            scan_offset_ = 0;
            state_ = State::Content;
            continue;
        }

        if (state_ == State::ToolCall) {
            const size_t close = buffer_.find(kToolClose, scan_offset_);
            if (close == std::string::npos) {
                if (tool_sink) {
                    const size_t keep = final ? 0 : longest_suffix_matching_prefix(buffer_, kToolClose);
                    if (buffer_.size() > keep) {
                        const size_t emit_len = buffer_.size() - keep;
                        tool_sink(std::string_view(buffer_.data(), emit_len), false);
                        buffer_.erase(0, emit_len);
                    }
                    scan_offset_ = 0;
                    return;
                }
                scan_offset_ = buffer_.size() > (kToolCloseLen - 1)
                    ? buffer_.size() - (kToolCloseLen - 1)
                    : 0;
                return;
            }

            if (tool_sink) {
                tool_sink(std::string_view(buffer_.data(), close), true);
                buffer_.erase(0, close + kToolCloseLen);
                content_tracker_.reset();
                scan_offset_ = 0;
                state_ = State::Content;
                continue;
            }

            const size_t block_end = close + kToolCloseLen;
            emit(StructuredStreamEventType::ToolCallDelta, buffer_.substr(0, block_end), out_events);
            buffer_.erase(0, block_end);
            content_tracker_.reset();
            scan_offset_ = 0;
            state_ = State::Content;
            continue;
        }

        size_t search_pos = scan_offset_;
        size_t marker_pos = std::string::npos;
        size_t marker_len = 0;
        bool marker_is_think = false;
        bool marker_is_orphan_think_close = false;
        bool hold_for_quote_lookahead = false;
        size_t hold_from = std::string::npos;

        while (search_pos < buffer_.size()) {
            const size_t think_pos = buffer_.find(kThinkOpen, search_pos);
            const size_t think_close_pos = buffer_.find(kThinkClose, search_pos);
            const size_t tool_pos = buffer_.find(kToolOpen, search_pos);
            size_t cand_pos = std::string::npos;
            size_t cand_len = 0;
            bool cand_is_think = false;
            bool cand_is_orphan_think_close = false;
            if (think_pos != std::string::npos && (tool_pos == std::string::npos || think_pos < tool_pos)) {
                cand_pos = think_pos;
                cand_len = kThinkOpenLen;
                cand_is_think = true;
            } else if (tool_pos != std::string::npos) {
                cand_pos = tool_pos;
                cand_len = kToolOpenLen;
            }
            if (think_close_pos != std::string::npos &&
                (cand_pos == std::string::npos || think_close_pos < cand_pos)) {
                cand_pos = think_close_pos;
                cand_len = kThinkCloseLen;
                cand_is_think = false;
                cand_is_orphan_think_close = true;
            }
            if (cand_pos == std::string::npos) {
                break;
            }
            if (cand_pos > content_tracker_.tracked_offset) {
                content_tracker_.advance(std::string_view(buffer_).substr(
                    content_tracker_.tracked_offset, cand_pos - content_tracker_.tracked_offset));
                content_tracker_.tracked_offset = cand_pos;
            }
            if (content_tracker_.in_fence) {
                search_pos = cand_pos + cand_len;
                continue;
            }
            const bool has_before = (cand_pos > 0) || content_tracker_.has_last_char;
            const char before = (cand_pos > 0) ? buffer_[cand_pos - 1] : content_tracker_.last_char;
            if (has_before && (before == '`' || before == '"' || before == '\'')) {
                const size_t after_idx = cand_pos + cand_len;
                if (after_idx >= buffer_.size()) {
                    if (!final) {
                        hold_for_quote_lookahead = true;
                        hold_from = (cand_pos > 0) ? (cand_pos - 1) : 0;
                        break;
                    }
                } else if (buffer_[after_idx] == before) {
                    search_pos = after_idx + 1;
                    continue;
                }
            }
            marker_pos = cand_pos;
            marker_len = cand_len;
            marker_is_think = cand_is_think;
            marker_is_orphan_think_close = cand_is_orphan_think_close;
            break;
        }
        (void)marker_len;

        if (hold_for_quote_lookahead) {
            if (hold_from > 0) {
                const std::string emitted = buffer_.substr(0, hold_from);
                content_tracker_.record_emitted(emitted);
                emit(StructuredStreamEventType::ContentDelta, emitted, out_events);
                buffer_.erase(0, hold_from);
                content_tracker_.tracked_offset = content_tracker_.tracked_offset > hold_from
                    ? (content_tracker_.tracked_offset - hold_from)
                    : 0;
            }
            scan_offset_ = 0;
            return;
        }

        if (marker_pos == std::string::npos) {
            const size_t keep = final ? 0 : longest_content_marker_prefix_suffix(buffer_);
            if (buffer_.size() <= keep) {
                scan_offset_ = 0;
                return;
            }
            const size_t emit_len = buffer_.size() - keep;
            const std::string emitted = buffer_.substr(0, emit_len);
            content_tracker_.record_emitted(emitted);
            emit(StructuredStreamEventType::ContentDelta, emitted, out_events);
            buffer_.erase(0, emit_len);
            content_tracker_.tracked_offset = 0;
            scan_offset_ = 0;
            return;
        }

        if (marker_is_orphan_think_close) {
            emit(StructuredStreamEventType::ReasoningDelta, trim(buffer_.substr(0, marker_pos)), out_events);
            buffer_.erase(0, marker_pos + kThinkCloseLen);
            trim_left_in_place(buffer_);
            content_tracker_.reset();
            scan_offset_ = 0;
            continue;
        }

        if (marker_pos > 0) {
            const std::string emitted = buffer_.substr(0, marker_pos);
            content_tracker_.record_emitted(emitted);
            emit(StructuredStreamEventType::ContentDelta, emitted, out_events);
            buffer_.erase(0, marker_pos);
            content_tracker_.tracked_offset = 0;
            scan_offset_ = 0;
            continue;
        }

        if (marker_is_think) {
            buffer_.erase(0, kThinkOpenLen);
            trim_left_in_place(buffer_);
            reasoning_tracker_.reset();
            content_tracker_.reset();
            scan_offset_ = 0;
            state_ = State::Reasoning;
        } else {
            if (tool_sink) {
                buffer_.erase(0, kToolOpenLen);
                tool_sink(std::string_view{}, false);
            }
            content_tracker_.reset();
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
