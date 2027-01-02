#include "ChatTest.hpp"
#include "chat/AssistantOutputParser.hpp"

#include <string>

namespace aila::chat::test {

void run_assistant_output_parser_tests() {
    {
        const auto result = parse_assistant_output("hello");
        AILA_CHAT_EXPECT_EQ(result.raw_text, std::string("hello"));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("hello"));
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string(""));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output("<think>\nplan\n</think>\n\nanswer");
        AILA_CHAT_EXPECT_EQ(result.raw_text, std::string("<think>\nplan\n</think>\n\nanswer"));
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string("plan"));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("answer"));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output("\n</think>\n\nHello!");
        AILA_CHAT_EXPECT_EQ(result.raw_text, std::string("\n</think>\n\nHello!"));
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("Hello!"));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output(
            "\nThe user wants a short English sentence.\n"
            "I should answer directly.\n"
            "</think>\n\n"
            "Hello there.");
        AILA_CHAT_EXPECT_EQ(result.reasoning_content,
                            std::string("The user wants a short English sentence.\nI should answer directly."));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("Hello there."));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
    }

    {
        const auto result = parse_assistant_output("\nHello!\n</think>\n\nHello!");
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.content, std::string("Hello!"));
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
    }

    {
        const auto result = parse_assistant_output(
            "<think>\nplan\n</think>\n"
            "<tool_call>\n"
            "<function=search>\n"
            "<parameter=query>cats</parameter>\n"
            "</function>\n"
            "</tool_call>");
        AILA_CHAT_EXPECT_EQ(result.reasoning_content, std::string("plan"));
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(static_cast<int>(result.tool_calls.size()), 1);
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].type, std::string("function"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json, std::string(R"({"query":"cats"})"));
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        ChatToolCall call;
        AILA_CHAT_EXPECT_TRUE(parse_tool_call_content(
            "<function=search>\n<parameter=query>cats</parameter>\n</function>",
            call));
        AILA_CHAT_EXPECT_EQ(call.type, std::string("function"));
        AILA_CHAT_EXPECT_EQ(call.function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(call.function.arguments_json, std::string(R"({"query":"cats"})"));
    }

    {
        const auto result = parse_assistant_output(
            "<tool_call>\n"
            "<function=add>\n"
            "<parameter=a>1</parameter>\n"
            "<parameter=b>{\"x\":2}</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=ping>\n"
            "</function>\n"
            "</tool_call>");
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(static_cast<int>(result.tool_calls.size()), 2);
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].id, std::string("call_0"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("add"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json, std::string(R"({"a":1,"b":{"x":2}})"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[1].id, std::string("call_1"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[1].function.name, std::string("ping"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[1].function.arguments_json, std::string("{}"));
        AILA_CHAT_EXPECT_TRUE(result.warnings.empty());
    }

    {
        const std::string raw = "<tool_call>\nnot xml\n</tool_call>";
        const auto result = parse_assistant_output(raw);
        AILA_CHAT_EXPECT_EQ(result.raw_text, raw);
        AILA_CHAT_EXPECT_EQ(result.content, raw);
        AILA_CHAT_EXPECT_TRUE(result.tool_calls.empty());
        AILA_CHAT_EXPECT_TRUE(!result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output(
            "\n<tool_call>\n"
            "<function=search>\n"
            "<parameter=query>\nhello\n</parameter>\n"
            "</function>\n");
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json, std::string(R"({"query":"hello"})"));
        AILA_CHAT_EXPECT_TRUE(!result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output(
            "\n<tool_call>\n"
            "<search query=\"hello\">\n"
            "</search>\n");
        AILA_CHAT_EXPECT_EQ(result.content, std::string(""));
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.name, std::string("search"));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json, std::string(R"({"query":"hello"})"));
        AILA_CHAT_EXPECT_TRUE(!result.warnings.empty());
    }

    {
        const auto result = parse_assistant_output(
            "<tool_call>\n"
            "<function=search>\n"
            "<parameter=query>{not json}</parameter>\n"
            "</function>\n"
            "</tool_call>");
        AILA_CHAT_EXPECT_EQ(result.tool_calls.size(), static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(result.tool_calls[0].function.arguments_json, std::string(R"({"query":"{not json}"})"));
    }

    {
        const std::string text = "<think>\nStep 1: plan\n</think>\nHello, world!";
        AILA_CHAT_EXPECT_EQ(strip_thinking_blocks(text), std::string("Hello, world!"));
    }

    {
        const std::string text = "Pre-text\n<think>inner reasoning</think>\nPost-text";
        AILA_CHAT_EXPECT_EQ(strip_thinking_blocks(text), std::string("Pre-text\n\nPost-text"));
    }

    {
        const std::string text = "</think>\n\nDirect answer without open tag";
        AILA_CHAT_EXPECT_EQ(strip_thinking_blocks(text), std::string("Direct answer without open tag"));
    }

    // P0-5a: RFC 8259 numbers, code indentation preservation, and schema-aware string preservation.
    {
        ChatToolCall call;
        AILA_CHAT_EXPECT_TRUE(parse_tool_call_content(
            "<function=math>\n"
            "<parameter=i>\n42\n</parameter>\n"
            "<parameter=neg>-1</parameter>\n"
            "<parameter=flt>\n3.14\n</parameter>\n"
            "<parameter=sci>1.5e-3</parameter>\n"
            "<parameter=zero>0</parameter>\n"
            "<parameter=leading_zero>007</parameter>\n"
            "<parameter=plus>+1</parameter>\n"
            "<parameter=overflow>1e999</parameter>\n"
            "</function>",
            call));
        AILA_CHAT_EXPECT_EQ(
            call.function.arguments_json,
            std::string(R"({"i":42,"neg":-1,"flt":3.14,"sci":1.5e-3,"zero":0,"leading_zero":"007","plus":"+1","overflow":"1e999"})"));
    }

    {
        ChatToolCall call;
        AILA_CHAT_EXPECT_TRUE(parse_tool_call_content(
            "<function=write_file>\n"
            "<parameter=code>\n    def foo():\n        return 42\n\n</parameter>\n"
            "<parameter=crlf>\r\n  indented\r\n</parameter>\n"
            "</function>",
            call));
        AILA_CHAT_EXPECT_EQ(
            call.function.arguments_json,
            std::string(R"({"code":"    def foo():\n        return 42\n","crlf":"  indented"})"));
    }

    {
        ChatToolCall call;
        const std::unordered_set<std::string> string_params = {"text_num", "text_bool", "text_null", "text_json"};
        AILA_CHAT_EXPECT_TRUE(parse_tool_call_content(
            "<function=edit>\n"
            "<parameter=text_num>\n42\n</parameter>\n"
            "<parameter=text_bool>\ntrue\n</parameter>\n"
            "<parameter=text_null>\nnull\n</parameter>\n"
            "<parameter=text_json>\n{\"k\":1}\n</parameter>\n"
            "<parameter=line>\n42\n</parameter>\n"
            "</function>",
            call,
            string_params));
        const std::string expected_args_json =
            R"({"text_num":"42","text_bool":"true","text_null":"null","text_json":"{\"k\":1}","line":42})";
        AILA_CHAT_EXPECT_EQ(call.function.arguments_json, expected_args_json);
    }

    // NemoChonk / MistralLarge5 [THINK]...[/THINK]
    {
        const AssistantChatResult r = parse_assistant_output("[THINK]step 1 + 1 = 2[/THINK]\nAnswer is 2.");
        AILA_CHAT_EXPECT_EQ(r.reasoning_content, std::string("step 1 + 1 = 2"));
        AILA_CHAT_EXPECT_EQ(r.content, std::string("Answer is 2."));
    }
    // MuseGlimmer recipient segments + <atem:function_calls>
    {
        const std::string raw =
            " to=self<|message|>Let me think.<|eom|>"
            "<|start|>assistant to=user<|message|>Final answer.";
        const AssistantChatResult r = parse_assistant_output(raw);
        AILA_CHAT_EXPECT_EQ(r.reasoning_content, std::string("Let me think."));
        AILA_CHAT_EXPECT_EQ(r.content, std::string("Final answer."));
    }
    {
        const std::string raw =
            " to=self<|message|>Need weather.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Shanghai</atem:parameter>\n"
            "<atem:parameter name=\"days\">3</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eom|>";
        const AssistantChatResult r = parse_assistant_output(raw);
        AILA_CHAT_EXPECT_EQ(r.reasoning_content, std::string("Need weather."));
        AILA_CHAT_EXPECT_EQ(r.tool_calls.size(), size_t{1});
        if (!r.tool_calls.empty()) {
            AILA_CHAT_EXPECT_EQ(r.tool_calls[0].function.name, std::string("get_weather"));
            AILA_CHAT_EXPECT_EQ(r.tool_calls[0].function.arguments_json, std::string(R"({"city":"Shanghai","days":3})"));
        }
    }
}

} // namespace aila::chat::test

void run_assistant_output_parser_tests() {
    aila::chat::test::run_assistant_output_parser_tests();
}
