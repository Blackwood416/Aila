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

    void push(std::string_view text, std::vector<StructuredStreamEvent>& out_events);
    void finish(std::vector<StructuredStreamEvent>& out_events);
    void push_with_tool_sink(std::string_view text,
                             std::vector<StructuredStreamEvent>& out_events,
                             const ToolChunkSink& tool_sink);
    void finish_with_tool_sink(std::vector<StructuredStreamEvent>& out_events,
                               const ToolChunkSink& tool_sink);
    bool in_reasoning() const noexcept { return state_ == State::Reasoning; }
    bool in_tool_call() const noexcept { return state_ == State::ToolCall; }
    std::string_view active_tool_open() const noexcept { return active_tool_open_; }
    std::string_view active_tool_close() const noexcept { return active_tool_close_; }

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

    struct FenceQuoteTracker {
        bool in_fence = false;
        char fence_char = '\0';
        size_t fence_len = 0;
        LineFencePhase line_phase = LineFencePhase::LeadingSpace;
        char line_marker_char = '\0';
        size_t line_marker_len = 0;
        bool line_has_backtick_in_info = false;
        size_t tracked_offset = 0;
        char last_char = '\0';
        bool has_last_char = false;

        void reset() noexcept;
        void advance(std::string_view text) noexcept;
        void record_emitted(std::string_view emitted) noexcept;
    };

    void process(std::vector<StructuredStreamEvent>& out_events,
                 bool final,
                 const ToolChunkSink& tool_sink = {});
    void emit(StructuredStreamEventType type,
              std::string_view text,
              std::vector<StructuredStreamEvent>& out_events);

    State state_ = State::Content;
    std::string buffer_;
    size_t scan_offset_ = 0;
    size_t next_tool_call_index_ = 0;
    std::string_view active_think_close_ = "</think>";
    std::string_view active_tool_open_ = "<tool_call>";
    std::string_view active_tool_close_ = "</tool_call>";
    bool at_turn_boundary_ = true;

    // Fenced code block & inline quoted marker protection inside State::Reasoning and State::Content.
    FenceQuoteTracker reasoning_tracker_;
    FenceQuoteTracker content_tracker_;
};

} // namespace aila::chat
