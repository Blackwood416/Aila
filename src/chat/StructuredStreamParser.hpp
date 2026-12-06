#pragma once

#include "chat/ChatTypes.hpp"

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace aila::chat {

enum class StructuredStreamEventType {
    ReasoningDelta,
    ContentDelta,
    ToolCallDelta,
    Warning,
    Final
};

struct StructuredStreamEvent {
    StructuredStreamEventType type = StructuredStreamEventType::ContentDelta;
    std::string text;
    std::string tool_call_id;
    std::string tool_name;
    std::string arguments_delta;
    std::string finish_reason;
    std::vector<std::string> warnings;
    std::vector<ChatToolCall> tool_calls;
};

class StructuredStreamParser {
public:
    using ToolChunkSink = std::function<void(std::string_view chunk, bool closed)>;

    void push(const std::string& text, std::vector<StructuredStreamEvent>& out_events);
    void finish(std::vector<StructuredStreamEvent>& out_events);
    void push_with_tool_sink(const std::string& text,
                             std::vector<StructuredStreamEvent>& out_events,
                             const ToolChunkSink& tool_sink);
    void finish_with_tool_sink(std::vector<StructuredStreamEvent>& out_events,
                               const ToolChunkSink& tool_sink);
    bool in_reasoning() const noexcept { return state_ == State::Reasoning; }
    bool in_tool_call() const noexcept { return state_ == State::ToolCall; }

private:
    enum class State {
        Content,
        Reasoning,
        ToolCall
    };

    enum class LineFencePhase {
        LeadingSpace,
        MarkerRun,
        TrailingSpace,
        InfoOrTrailing,
        NotFence
    };

    void process(std::vector<StructuredStreamEvent>& out_events,
                 bool final,
                 const ToolChunkSink& tool_sink = {});
    void emit(StructuredStreamEventType type,
              const std::string& text,
              std::vector<StructuredStreamEvent>& out_events);
    void reset_reasoning_tracking() noexcept;
    void advance_fence_tracking(std::string_view text) noexcept;
    void record_emitted_reasoning(std::string_view emitted) noexcept;

    State state_ = State::Content;
    std::string buffer_;
    size_t scan_offset_ = 0;
    size_t next_tool_call_index_ = 0;

    // B3-2: Fenced code block & inline quoted </think> protection inside State::Reasoning.
    bool in_fence_ = false;
    char fence_char_ = '\0';
    size_t fence_len_ = 0;
    LineFencePhase line_phase_ = LineFencePhase::LeadingSpace;
    char line_marker_char_ = '\0';
    size_t line_marker_len_ = 0;
    bool line_has_backtick_in_info_ = false;
    size_t fence_tracked_offset_ = 0;
    char last_reasoning_char_ = '\0';
    bool has_last_reasoning_char_ = false;
};

} // namespace aila::chat
