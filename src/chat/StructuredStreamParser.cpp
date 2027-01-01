#include "chat/StructuredStreamParser.hpp"

#include "chat/AssistantOutputParser.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <string>
#include <utility>

namespace aila::chat {
namespace {

constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kMistralThinkOpen = "[THINK]";
constexpr std::string_view kMistralThinkClose = "[/THINK]";
constexpr std::string_view kToolOpen = "<tool_call>";
constexpr std::string_view kToolClose = "</tool_call>";
constexpr std::string_view kAtemToolOpen = "<atem:function_calls>";
constexpr std::string_view kAtemToolClose = "</atem:function_calls>";
constexpr std::string_view kMuseStart = "<|start|>";
constexpr std::string_view kMuseMsg = "<|message|>";
constexpr std::string_view kMuseEom = "<|eom|>";

std::string_view trim(std::string_view value) noexcept {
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

size_t longest_suffix_matching_prefix(std::string_view value, std::string_view marker) noexcept {
    if (marker.size() <= 1) {
        return 0;
    }
    const size_t max_len = std::min(value.size(), marker.size() - 1);
    for (size_t len = max_len; len > 0; --len) {
        if (value.compare(value.size() - len, len, marker, 0, len) == 0) {
            return len;
        }
    }
    return 0;
}

size_t longest_content_marker_prefix_suffix(std::string_view value) noexcept {
    static constexpr std::array<std::string_view, 8> kMarkers = {
        kThinkOpen, kThinkClose,
        kMistralThinkOpen, kMistralThinkClose,
        kToolOpen, kAtemToolOpen,
        kMuseStart, kMuseEom
    };
    static constexpr size_t kMaxPrefixLen = []() constexpr {
        size_t max_len = 0;
        for (const std::string_view marker : kMarkers) {
            if (marker.size() > 1 && marker.size() - 1 > max_len) {
                max_len = marker.size() - 1;
            }
        }
        return max_len;
    }();
    if (value.empty()) {
        return 0;
    }
    const size_t tail_len = std::min(value.size(), kMaxPrefixLen);
    const std::string_view tail = value.substr(value.size() - tail_len);
    if (tail.find_first_of("<[") == std::string_view::npos) {
        return 0;
    }
    size_t best = 0;
    for (const std::string_view marker : kMarkers) {
        best = std::max(best, longest_suffix_matching_prefix(tail, marker));
    }
    return best;
}

std::string unwrap_tool_call_block(std::string_view text) {
    const std::string_view trimmed = trim(text);
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 2> kPairs = {{
        {kToolOpen, kToolClose},
        {kAtemToolOpen, kAtemToolClose},
    }};
    for (const auto& [open, close] : kPairs) {
        if (trimmed.rfind(open, 0) == 0) {
            const size_t inner_begin = open.size();
            const size_t close_pos = trimmed.rfind(close);
            if (close_pos == std::string_view::npos || close_pos < inner_begin) {
                return std::string(trimmed.substr(inner_begin));
            }
            return std::string(trimmed.substr(inner_begin, close_pos - inner_begin));
        }
    }
    return std::string(trimmed);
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

void StructuredStreamParser::push(std::string_view text,
                                  std::vector<StructuredStreamEvent>& out_events) {
    push_with_tool_sink(text, out_events, {});
}

void StructuredStreamParser::push_with_tool_sink(std::string_view text,
                                                 std::vector<StructuredStreamEvent>& out_events,
                                                 const ToolChunkSink& tool_sink) {
    buffer_.append(text.data(), text.size());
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
    enum class ContentMarkerKind {
        None,
        ThinkOpen,
        OrphanThinkClose,
        ToolOpen,
        MuseStart,
        MuseEom
    };

    auto parse_muse_recipient = [](std::string_view header) -> std::string {
        const size_t to_pos = header.rfind("to=");
        if (to_pos == std::string_view::npos) return {};
        size_t r_end = to_pos + 3;
        while (r_end < header.size() && !std::isspace(static_cast<unsigned char>(header[r_end]))) {
            ++r_end;
        }
        return std::string(header.substr(to_pos + 3, r_end - (to_pos + 3)));
    };

    while (!buffer_.empty()) {
        if (state_ == State::Reasoning) {
            const std::string_view close_tag = active_think_close_;
            const size_t close_tag_len = close_tag.size();
            const bool is_control_close = (close_tag == kMuseEom);
            size_t search_pos = scan_offset_;
            size_t real_close = std::string::npos;
            bool hold_for_quote_lookahead = false;
            size_t hold_from = std::string::npos;

            while (search_pos < buffer_.size()) {
                const size_t close = buffer_.find(close_tag, search_pos);
                if (close == std::string::npos) {
                    break;
                }
                if (!is_control_close) {
                    if (close > reasoning_tracker_.tracked_offset) {
                        reasoning_tracker_.advance(std::string_view(buffer_).substr(
                            reasoning_tracker_.tracked_offset, close - reasoning_tracker_.tracked_offset));
                        reasoning_tracker_.tracked_offset = close;
                    }
                    if (reasoning_tracker_.in_fence) {
                        search_pos = close + close_tag_len;
                        continue;
                    }
                    const bool has_before = (close > 0) || reasoning_tracker_.has_last_char;
                    const char before = (close > 0) ? buffer_[close - 1] : reasoning_tracker_.last_char;
                    if (has_before && (before == '`' || before == '"' || before == '\'')) {
                        const size_t after_idx = close + close_tag_len;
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
                }
                real_close = close;
                break;
            }

            if (hold_for_quote_lookahead) {
                if (hold_from > 0) {
                    const std::string_view emitted(buffer_.data(), hold_from);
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
                const size_t keep = final ? 0 : longest_suffix_matching_prefix(buffer_, close_tag);
                if (buffer_.size() <= keep) {
                    scan_offset_ = buffer_.size() > (close_tag_len - 1)
                        ? buffer_.size() - (close_tag_len - 1)
                        : 0;
                    return;
                }
                const size_t emit_len = buffer_.size() - keep;
                const std::string_view emitted(buffer_.data(), emit_len);
                reasoning_tracker_.record_emitted(emitted);
                emit(StructuredStreamEventType::ReasoningDelta, emitted, out_events);
                buffer_.erase(0, emit_len);
                reasoning_tracker_.tracked_offset = 0;
                scan_offset_ = 0;
                return;
            }

            emit(StructuredStreamEventType::ReasoningDelta, trim(std::string_view(buffer_.data(), real_close)), out_events);
            buffer_.erase(0, real_close + close_tag_len);
            if (!is_control_close) {
                trim_left_in_place(buffer_);
            } else {
                at_turn_boundary_ = true;
            }
            reasoning_tracker_.reset();
            content_tracker_.reset();
            scan_offset_ = 0;
            state_ = State::Content;
            continue;
        }

        if (state_ == State::ToolCall) {
            const std::string_view close_tag = active_tool_close_;
            const size_t close_tag_len = close_tag.size();
            const size_t close = buffer_.find(close_tag, scan_offset_);
            if (close == std::string::npos) {
                if (tool_sink) {
                    const size_t keep = final ? 0 : longest_suffix_matching_prefix(buffer_, close_tag);
                    if (buffer_.size() > keep) {
                        const size_t emit_len = buffer_.size() - keep;
                        tool_sink(std::string_view(buffer_.data(), emit_len), false);
                        buffer_.erase(0, emit_len);
                    }
                    scan_offset_ = 0;
                    return;
                }
                scan_offset_ = buffer_.size() > (close_tag_len - 1)
                    ? buffer_.size() - (close_tag_len - 1)
                    : 0;
                return;
            }

            if (tool_sink) {
                tool_sink(std::string_view(buffer_.data(), close), true);
                buffer_.erase(0, close + close_tag_len);
                content_tracker_.reset();
                scan_offset_ = 0;
                state_ = State::Content;
                continue;
            }

            const size_t block_end = close + close_tag_len;
            emit(StructuredStreamEventType::ToolCallDelta, std::string_view(buffer_.data(), block_end), out_events);
            buffer_.erase(0, block_end);
            content_tracker_.reset();
            scan_offset_ = 0;
            state_ = State::Content;
            continue;
        }

        // State::Content: handle MuseGlimmer recipient header at turn boundary or <|start|>
        {
            const bool starts_with_muse = (buffer_.rfind(kMuseStart, 0) == 0);
            size_t lead_ws = 0;
            if (at_turn_boundary_) {
                while (lead_ws < buffer_.size() && (buffer_[lead_ws] == ' ' || buffer_[lead_ws] == '\t')) {
                    ++lead_ws;
                }
            }
            const std::string_view trimmed_head = std::string_view(buffer_).substr(lead_ws);
            const bool at_boundary_to_header = at_turn_boundary_ && (trimmed_head.rfind("to=", 0) == 0);
            const bool at_boundary_to_prefix = at_turn_boundary_ && !final && !trimmed_head.empty() &&
                trimmed_head.size() < 3 && std::string_view("to=").rfind(trimmed_head, 0) == 0;
            const bool at_boundary_only_ws = at_turn_boundary_ && !final && trimmed_head.empty() && buffer_.size() <= 2;

            if (at_boundary_to_prefix || at_boundary_only_ws) {
                scan_offset_ = 0;
                return;
            }

            if (starts_with_muse || at_boundary_to_header) {
                const size_t msg_pos = buffer_.find(kMuseMsg);
                if (msg_pos == std::string::npos) {
                    if (!final && buffer_.size() < 128) {
                        scan_offset_ = 0;
                        return;
                    }
                    // Fallback if header never closes before EOF or 128 bytes
                    if (starts_with_muse && buffer_.size() >= std::string_view(kMuseStart).size()) {
                        buffer_.erase(0, std::string_view(kMuseStart).size());
                        at_turn_boundary_ = false;
                        continue;
                    }
                    at_turn_boundary_ = false;
                } else {
                    const std::string recipient = parse_muse_recipient(std::string_view(buffer_).substr(0, msg_pos));
                    buffer_.erase(0, msg_pos + std::string_view(kMuseMsg).size());
                    at_turn_boundary_ = false;
                    content_tracker_.reset();
                    scan_offset_ = 0;
                    if (recipient == "self") {
                        active_think_close_ = kMuseEom;
                        reasoning_tracker_.reset();
                        state_ = State::Reasoning;
                    }
                    continue;
                }
            }
        }

        size_t search_pos = scan_offset_;
        size_t marker_pos = std::string::npos;
        size_t marker_len = 0;
        ContentMarkerKind marker_kind = ContentMarkerKind::None;
        std::string_view marker_open_tag;
        std::string_view marker_close_tag;
        bool hold_for_quote_lookahead = false;
        size_t hold_from = std::string::npos;

        while (search_pos < buffer_.size()) {
            const size_t delim = buffer_.find_first_of("<[", search_pos);
            if (delim == std::string::npos) {
                break;
            }

            const std::string_view rem(buffer_.data() + delim, buffer_.size() - delim);
            size_t cand_len = 0;
            ContentMarkerKind cand_kind = ContentMarkerKind::None;
            std::string_view cand_open_tag;
            std::string_view cand_close_tag;
            bool cand_check_fq = true;

            auto match_prefix = [&](std::string_view tag, ContentMarkerKind kind,
                                    std::string_view close_tag, bool check_fq) -> bool {
                if (rem.size() >= tag.size() && rem.compare(0, tag.size(), tag) == 0) {
                    cand_len = tag.size();
                    cand_kind = kind;
                    cand_open_tag = tag;
                    cand_close_tag = close_tag;
                    cand_check_fq = check_fq;
                    return true;
                }
                return false;
            };

            bool matched = false;
            if (buffer_[delim] == '<') {
                matched =
                    match_prefix(kThinkOpen, ContentMarkerKind::ThinkOpen, kThinkClose, true) ||
                    match_prefix(kThinkClose, ContentMarkerKind::OrphanThinkClose, {}, true) ||
                    match_prefix(kToolOpen, ContentMarkerKind::ToolOpen, kToolClose, true) ||
                    match_prefix(kAtemToolOpen, ContentMarkerKind::ToolOpen, kAtemToolClose, true) ||
                    match_prefix(kMuseStart, ContentMarkerKind::MuseStart, {}, false) ||
                    match_prefix(kMuseEom, ContentMarkerKind::MuseEom, {}, false);
            } else {
                matched =
                    match_prefix(kMistralThinkOpen, ContentMarkerKind::ThinkOpen, kMistralThinkClose, true) ||
                    match_prefix(kMistralThinkClose, ContentMarkerKind::OrphanThinkClose, {}, true);
            }

            if (!matched) {
                search_pos = delim + 1;
                continue;
            }

            if (cand_check_fq) {
                if (delim > content_tracker_.tracked_offset) {
                    content_tracker_.advance(std::string_view(buffer_).substr(
                        content_tracker_.tracked_offset, delim - content_tracker_.tracked_offset));
                    content_tracker_.tracked_offset = delim;
                }
                if (content_tracker_.in_fence) {
                    search_pos = delim + cand_len;
                    continue;
                }
                const bool has_before = (delim > 0) || content_tracker_.has_last_char;
                const char before = (delim > 0) ? buffer_[delim - 1] : content_tracker_.last_char;
                if (has_before && (before == '`' || before == '"' || before == '\'')) {
                    const size_t after_idx = delim + cand_len;
                    if (after_idx >= buffer_.size()) {
                        if (!final) {
                            hold_for_quote_lookahead = true;
                            hold_from = (delim > 0) ? (delim - 1) : 0;
                            break;
                        }
                    } else if (buffer_[after_idx] == before) {
                        search_pos = after_idx + 1;
                        continue;
                    }
                }
            }
            marker_pos = delim;
            marker_len = cand_len;
            marker_kind = cand_kind;
            marker_open_tag = cand_open_tag;
            marker_close_tag = cand_close_tag;
            break;
        }

        if (hold_for_quote_lookahead) {
            if (hold_from > 0) {
                const std::string_view emitted(buffer_.data(), hold_from);
                content_tracker_.record_emitted(emitted);
                emit(StructuredStreamEventType::ContentDelta, emitted, out_events);
                buffer_.erase(0, hold_from);
                at_turn_boundary_ = false;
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
            const std::string_view emitted(buffer_.data(), emit_len);
            content_tracker_.record_emitted(emitted);
            emit(StructuredStreamEventType::ContentDelta, emitted, out_events);
            buffer_.erase(0, emit_len);
            at_turn_boundary_ = false;
            content_tracker_.tracked_offset = 0;
            scan_offset_ = 0;
            return;
        }

        if (marker_kind == ContentMarkerKind::OrphanThinkClose) {
            emit(StructuredStreamEventType::ReasoningDelta, trim(std::string_view(buffer_.data(), marker_pos)), out_events);
            buffer_.erase(0, marker_pos + marker_len);
            trim_left_in_place(buffer_);
            at_turn_boundary_ = false;
            content_tracker_.reset();
            scan_offset_ = 0;
            continue;
        }

        if (marker_pos > 0) {
            const std::string_view emitted(buffer_.data(), marker_pos);
            content_tracker_.record_emitted(emitted);
            emit(StructuredStreamEventType::ContentDelta, emitted, out_events);
            buffer_.erase(0, marker_pos);
            at_turn_boundary_ = false;
            content_tracker_.tracked_offset = 0;
            scan_offset_ = 0;
            continue;
        }

        if (marker_kind == ContentMarkerKind::ThinkOpen) {
            buffer_.erase(0, marker_len);
            trim_left_in_place(buffer_);
            active_think_close_ = marker_close_tag;
            at_turn_boundary_ = false;
            reasoning_tracker_.reset();
            content_tracker_.reset();
            scan_offset_ = 0;
            state_ = State::Reasoning;
        } else if (marker_kind == ContentMarkerKind::ToolOpen) {
            active_tool_open_ = marker_open_tag;
            active_tool_close_ = marker_close_tag;
            at_turn_boundary_ = false;
            if (tool_sink) {
                buffer_.erase(0, marker_len);
                tool_sink(std::string_view{}, false);
            }
            content_tracker_.reset();
            scan_offset_ = 0;
            state_ = State::ToolCall;
        } else if (marker_kind == ContentMarkerKind::MuseEom) {
            buffer_.erase(0, marker_len);
            at_turn_boundary_ = true;
            content_tracker_.reset();
            scan_offset_ = 0;
        } else if (marker_kind == ContentMarkerKind::MuseStart) {
            // Handled at top of loop on next iteration
            at_turn_boundary_ = true;
            scan_offset_ = 0;
        }
    }
}

void StructuredStreamParser::emit(StructuredStreamEventType type,
                                  std::string_view text,
                                  std::vector<StructuredStreamEvent>& out_events) {
    if (text.empty()) {
        return;
    }

    StructuredStreamEvent event;
    event.type = type;
    event.text.assign(text.data(), text.size());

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
