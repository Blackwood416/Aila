#include "ChatTest.hpp"
#include "chat/StructuredStreamParser.hpp"

#include <string>
#include <vector>

namespace aila::chat::test {

namespace {

std::string collect_text(const std::vector<StructuredStreamEvent>& events,
                         StructuredStreamEventType type) {
    std::string text;
    for (const auto& event : events) {
        if (event.type == type) {
            text += event.text;
        }
    }
    return text;
}

} // namespace

void run_structured_stream_parser_tests() {
    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("<think>\nplan", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string("plan"));

        parser.push("\n</think>\nanswer", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string("plan"));
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("answer"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("<think>\nfirst sentence. second", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string("first sentence. second"));

        events.clear();
        parser.push(" sentence.</thi", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string(" sentence."));

        parser.push("nk>\nanswer", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("answer"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("hello <thi", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("hello "));

        parser.push("nk>\nsecret\n</think>\nworld", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string("secret"));
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("hello world"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("\nThe model already thought.\n</think>\n\nHello!", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ReasoningDelta),
            std::string("The model already thought."));
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("Hello!"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("<tool_call>\n<function=search>\n", events);
        AILA_CHAT_EXPECT_TRUE(events.empty());

        parser.push("<parameter=query>hello</parameter>\n</function>\n</tool_call>", events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ToolCallDelta),
            std::string("<tool_call>\n<function=search>\n<parameter=query>hello</parameter>\n</function>\n</tool_call>"));
        AILA_CHAT_EXPECT_EQ(events.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(events[0].tool_call_id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(events[0].tool_name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(events[0].arguments_delta, std::string(R"({"query":"hello"})"));
        AILA_CHAT_EXPECT_EQ(events[0].tool_calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(events[0].tool_calls[0].id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(events[0].tool_calls[0].function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(events[0].tool_calls[0].function.arguments_json, std::string(R"({"query":"hello"})"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push(
            "<tool_call>\n<function=search>\n<parameter=query>cats</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=lookup>\n<parameter=id>42</parameter>\n</function>\n</tool_call>",
            events);

        AILA_CHAT_EXPECT_EQ(events.size(), static_cast<size_t>(2));
        AILA_CHAT_EXPECT_EQ(events[0].tool_call_id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(events[1].tool_call_id, std::string("call_1"));
        AILA_CHAT_EXPECT_EQ(events[1].tool_name, std::string("lookup"));
        AILA_CHAT_EXPECT_EQ(events[1].arguments_delta, std::string(R"({"id":42})"));
    }

    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("answer", events);
        parser.finish(events);
        AILA_CHAT_EXPECT_EQ(
            collect_text(events, StructuredStreamEventType::ContentDelta),
            std::string("answer"));
        AILA_CHAT_EXPECT_TRUE(!parser.in_reasoning());
    }

    // P0-2: Cross-chunk </tool_call> marker split & linear-time large tool_call parsing.
    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("<think>\nstill thinking", events);
        AILA_CHAT_EXPECT_TRUE(parser.in_reasoning());
        parser.push("</thi", events);
        AILA_CHAT_EXPECT_TRUE(parser.in_reasoning());
        parser.push("nk>\n", events);
        AILA_CHAT_EXPECT_TRUE(!parser.in_reasoning());

        events.clear();
        const std::string body(256 * 1024, 'a');
        const std::string full = "<tool_call><function=write><parameter=content>" + body + "</parameter></function></tool_call>";
        constexpr size_t kStep = 16;
        for (size_t off = 0; off < full.size(); off += kStep) {
            parser.push(full.substr(off, kStep), events);
        }
        // Also test exact split inside </tool_call>
        const std::string second = "<tool_call><function=ping></function></tool";
        parser.push(second, events);
        AILA_CHAT_EXPECT_EQ(events.size(), static_cast<size_t>(1));
        parser.push("_call>", events);
        parser.finish(events);

        AILA_CHAT_EXPECT_EQ(events.size(), static_cast<size_t>(2));
        AILA_CHAT_EXPECT_TRUE(events[0].type == StructuredStreamEventType::ToolCallDelta);
        AILA_CHAT_EXPECT_EQ(events[0].tool_name, std::string("write"));
        AILA_CHAT_EXPECT_EQ(events[0].text.size(), full.size());
        AILA_CHAT_EXPECT_TRUE(events[1].type == StructuredStreamEventType::ToolCallDelta);
        AILA_CHAT_EXPECT_EQ(events[1].tool_name, std::string("ping"));
    }

    // B3-2: Fenced code block (``` / ~~~) and quoted </think> protection in State::Reasoning.
    {
        // 1. </think> inside a ```html fenced code block stays in ReasoningDelta,
        //    followed by real </think> transitioning to ContentDelta (across 1-byte and full chunks).
        const std::string fencedText =
            "<think>"
            "Example:\n"
            "```html\n"
            "</think>\n"
            "```\n"
            "Done."
            "</think>"
            "Final answer";
        for (size_t step : {size_t(1), size_t(3), size_t(7), fencedText.size()}) {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            for (size_t off = 0; off < fencedText.size(); off += step) {
                parser.push(fencedText.substr(off, step), events);
            }
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("Example:\n```html\n</think>\n```\nDone."));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Final answer"));
            AILA_CHAT_EXPECT_TRUE(!parser.in_reasoning());
        }

        // Also verify newline-padded <think>\n...\n</think>\n in standard tag-aligned chunks.
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            parser.push("<think>\n```html\n</think>\n```\nDone.\n</think>\nFinal answer", events);
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("```html\n</think>\n```\nDone."));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Final answer"));
        }

        // 2. Tilde fence (~~~), indented fence, and 4-backtick fence containing 3-backtick inner fence.
        const std::string nestedFence =
            "<think>"
            "~~~~markdown\n"
            "```\n"
            "</think>\n"
            "```\n"
            "~~~~\n"
            "   ~~~\r\n"
            "</think>\r\n"
            "   ~~~\r\n"
            "Done."
            "</think>"
            "Visible";
        for (size_t step : {size_t(1), size_t(5), nestedFence.size()}) {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            for (size_t off = 0; off < nestedFence.size(); off += step) {
                parser.push(nestedFence.substr(off, step), events);
            }
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("~~~~markdown\n```\n</think>\n```\n~~~~\n   ~~~\r\n</think>\r\n   ~~~\r\nDone."));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Visible"));
        }

        // 3. Inline ```</think>``` on one line must NOT open a permanent fence.
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            parser.push("<think>\n```</think>``` is inline.\n</think>\nAfter", events);
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("```</think>``` is inline."));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("After"));
        }

        // 4. Inline quoted </think> (`</think>`, "</think>", '</think>') across arbitrary chunk splits.
        const std::string quotedText =
            "<think>"
            "Mention `</think>`, \"</think>\", and '</think>' safely."
            "</think>"
            "Out";
        for (size_t step : {size_t(1), size_t(2), size_t(4), quotedText.size()}) {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            for (size_t off = 0; off < quotedText.size(); off += step) {
                parser.push(quotedText.substr(off, step), events);
            }
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("Mention `</think>`, \"</think>\", and '</think>' safely."));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Out"));
        }

        // 5. Explicit chunk boundary right before/after quoted </think>.
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            parser.push("<think>\nUse `", events);
            parser.push("</think>", events);
            AILA_CHAT_EXPECT_TRUE(parser.in_reasoning());
            parser.push("` to finish\n</think>\nAnswer", events);
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("Use `</think>` to finish"));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Answer"));
        }
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            parser.push("<think>\nUse \"</think>", events);
            AILA_CHAT_EXPECT_TRUE(parser.in_reasoning());
            parser.push("\" next\n</think>\nAnswer", events);
            parser.finish(events);
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("Use \"</think>\" next"));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("Answer"));
        }

        // 6. A closing sentence quote immediately before </think> MUST still exit reasoning.
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            parser.push("<think>\nHe said \"Reply only.\"", events);
            parser.push("</think>", events);
            AILA_CHAT_EXPECT_TRUE(parser.in_reasoning());
            parser.push("\n42", events);
            parser.finish(events);
            AILA_CHAT_EXPECT_TRUE(!parser.in_reasoning());
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ReasoningDelta),
                std::string("He said \"Reply only.\""));
            AILA_CHAT_EXPECT_EQ(
                collect_text(events, StructuredStreamEventType::ContentDelta),
                std::string("42"));
        }
    }

    // NemoChonk streaming [THINK]...[/THINK]
    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push("[THI", events);
        parser.push("NK]calc 2+2[/TH", events);
        parser.push("INK]\n4", events);
        parser.finish(events);
        AILA_CHAT_EXPECT_EQ(collect_text(events, StructuredStreamEventType::ReasoningDelta), std::string("calc 2+2"));
        AILA_CHAT_EXPECT_EQ(collect_text(events, StructuredStreamEventType::ContentDelta), std::string("4"));
    }
    // MuseGlimmer streaming recipient segments
    {
        StructuredStreamParser parser;
        std::vector<StructuredStreamEvent> events;
        parser.push(" to=", events);
        parser.push("self<|message|>think", events);
        parser.push("ing hard<|eom|><|start|>assistant ", events);
        parser.push("to=user<|message|>Hello world!", events);
        parser.finish(events);
        AILA_CHAT_EXPECT_EQ(collect_text(events, StructuredStreamEventType::ReasoningDelta), std::string("thinking hard"));
        AILA_CHAT_EXPECT_EQ(collect_text(events, StructuredStreamEventType::ContentDelta), std::string("Hello world!"));
    }

    // MuseGlimmer <atem:function_calls> in push/finish mode (with chunk splits)
    {
        const std::string raw =
            " to=self<|message|>Need weather.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Shanghai</atem:parameter>\n"
            "<atem:parameter name=\"days\">3</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eom|>";
        for (size_t step : {size_t(1), size_t(5), size_t(17), raw.size()}) {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            bool sawAtemEnvelope = false;
            for (size_t off = 0; off < raw.size(); off += step) {
                parser.push(raw.substr(off, step), events);
                if (parser.in_tool_call()) {
                    AILA_CHAT_EXPECT_EQ(std::string(parser.active_tool_open()), std::string("<atem:function_calls>"));
                    AILA_CHAT_EXPECT_EQ(std::string(parser.active_tool_close()), std::string("</atem:function_calls>"));
                    sawAtemEnvelope = true;
                }
            }
            parser.finish(events);
            if (step < raw.size()) {
                AILA_CHAT_EXPECT_TRUE(sawAtemEnvelope);
            }
            AILA_CHAT_EXPECT_EQ(collect_text(events, StructuredStreamEventType::ReasoningDelta), std::string("Need weather."));
            std::vector<StructuredStreamEvent> toolEvents;
            for (const auto& ev : events) {
                if (ev.type == StructuredStreamEventType::ToolCallDelta) {
                    toolEvents.push_back(ev);
                }
            }
            AILA_CHAT_EXPECT_EQ(toolEvents.size(), static_cast<size_t>(1));
            AILA_CHAT_EXPECT_EQ(toolEvents[0].tool_name, std::string("get_weather"));
            AILA_CHAT_EXPECT_EQ(toolEvents[0].arguments_delta, std::string(R"({"city":"Shanghai","days":3})"));
            AILA_CHAT_EXPECT_EQ(toolEvents[0].tool_calls.size(), static_cast<size_t>(1));
            AILA_CHAT_EXPECT_TRUE(toolEvents[0].text.rfind("<atem:function_calls>", 0) == 0);
            AILA_CHAT_EXPECT_TRUE(toolEvents[0].text.size() >= 22 &&
                                  toolEvents[0].text.substr(toolEvents[0].text.size() - 22) == "</atem:function_calls>");
        }
    }

    // MuseGlimmer <atem:function_calls> in push_with_tool_sink/finish_with_tool_sink mode
    {
        const std::string body =
            "\n<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Beijing</atem:parameter>\n"
            "</atem:invoke>\n";
        const std::string raw =
            "Prefix <atem:function_calls>" + body + "</atem:function_calls>"
            " mid <tool_call><function=ping></function></tool_call> suffix";
        for (size_t step : {size_t(1), size_t(4), size_t(13), raw.size()}) {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            struct SinkBlock {
                std::string open;
                std::string close;
                std::string body;
                bool closed = false;
            };
            std::vector<SinkBlock> blocks;
            bool inBlock = false;
            auto sink = [&](std::string_view chunk, bool closed) {
                if (!inBlock) {
                    blocks.push_back(SinkBlock{
                        std::string(parser.active_tool_open()),
                        std::string(parser.active_tool_close()),
                        {},
                        false
                    });
                    inBlock = true;
                }
                blocks.back().body.append(chunk.data(), chunk.size());
                if (closed) {
                    blocks.back().closed = true;
                    inBlock = false;
                }
            };
            for (size_t off = 0; off < raw.size(); off += step) {
                parser.push_with_tool_sink(raw.substr(off, step), events, sink);
            }
            parser.finish_with_tool_sink(events, sink);
            AILA_CHAT_EXPECT_EQ(collect_text(events, StructuredStreamEventType::ContentDelta), std::string("Prefix  mid  suffix"));
            AILA_CHAT_EXPECT_EQ(blocks.size(), static_cast<size_t>(2));
            AILA_CHAT_EXPECT_EQ(blocks[0].open, std::string("<atem:function_calls>"));
            AILA_CHAT_EXPECT_EQ(blocks[0].close, std::string("</atem:function_calls>"));
            AILA_CHAT_EXPECT_EQ(blocks[0].body, body);
            AILA_CHAT_EXPECT_TRUE(blocks[0].closed);
            AILA_CHAT_EXPECT_EQ(blocks[1].open, std::string("<tool_call>"));
            AILA_CHAT_EXPECT_EQ(blocks[1].close, std::string("</tool_call>"));
            AILA_CHAT_EXPECT_EQ(blocks[1].body, std::string("<function=ping></function>"));
            AILA_CHAT_EXPECT_TRUE(blocks[1].closed);
        }

        // Unclosed <atem:function_calls> flushes remaining body with closed=false on finish_with_tool_sink
        {
            StructuredStreamParser parser;
            std::vector<StructuredStreamEvent> events;
            std::string capturedOpen;
            std::string capturedClose;
            std::string capturedBody;
            bool sawClosed = false;
            auto sink = [&](std::string_view chunk, bool closed) {
                if (capturedOpen.empty()) {
                    capturedOpen = std::string(parser.active_tool_open());
                    capturedClose = std::string(parser.active_tool_close());
                }
                capturedBody.append(chunk.data(), chunk.size());
                if (closed) sawClosed = true;
            };
            parser.push_with_tool_sink("<atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:func", events, sink);
            parser.finish_with_tool_sink(events, sink);
            AILA_CHAT_EXPECT_EQ(capturedOpen, std::string("<atem:function_calls>"));
            AILA_CHAT_EXPECT_EQ(capturedClose, std::string("</atem:function_calls>"));
            AILA_CHAT_EXPECT_EQ(capturedBody, std::string("<atem:invoke name=\"get_weather\"></atem:invoke></atem:func"));
            AILA_CHAT_EXPECT_TRUE(!sawClosed);
        }
    }
}

} // namespace aila::chat::test

void run_structured_stream_parser_tests() {
    aila::chat::test::run_structured_stream_parser_tests();
}
