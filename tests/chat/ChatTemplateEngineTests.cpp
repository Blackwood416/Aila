#include "ChatTest.hpp"
#include "chat/BuiltinTemplates.hpp"
#include "chat/ChatTemplateEngine.hpp"

namespace aila::chat::test {

void run_chat_template_engine_tests() {
    {
        const std::string& tmpl = qwen35_fixed_chat_template();
        AILA_CHAT_EXPECT_TRUE(tmpl.find("qwen3.6-froggeric-v20") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(tmpl.find("enable_thinking") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(tmpl.find("<tool_call>") != std::string::npos);
    }

    ChatRequest req;
    ChatMessage sys;
    sys.role = ChatRole::System;
    sys.content.push_back(ChatContentPart::text_part("Be exact."));
    req.messages.push_back(sys);
    ChatMessage user;
    user.role = ChatRole::User;
    user.content.push_back(ChatContentPart::text_part("Hello <|think_off|>"));
    req.messages.push_back(user);

    ChatTool tool;
    tool.name = "search";
    tool.description = "Search";
    tool.parameters_json = R"({"type":"object","properties":{"query":{"type":"string"}}})";
    req.tools.push_back(tool);
    req.template_options.enable_thinking = true;

    ChatTemplateEngine engine;
    ChatTemplateRenderInput input;
    input.template_source = qwen35_fixed_chat_template();
    input.request = &req;
    input.add_generation_prompt = true;
    input.bos_token = "";
    input.eos_token = "<|im_end|>";

    std::string error;
    ChatTemplateRenderOutput output;
    AILA_CHAT_EXPECT_TRUE(engine.render(input, output, &error));
    AILA_CHAT_EXPECT_TRUE(output.text.find("<|im_start|>system") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("Be exact.") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("Hello") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("<|think_off|>") == std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("<tools>") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("\"parameters\": {\"type\": \"object\"") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("\"parameters\":\"{") == std::string::npos);
    AILA_CHAT_EXPECT_TRUE(output.text.find("<think>") != std::string::npos);

    auto render_template = [&](const std::string& template_source,
                               std::string& out_text,
                               std::string& out_error) -> bool {
        ChatTemplateRenderInput tmpl_input;
        tmpl_input.template_source = template_source;
        tmpl_input.request = &req;
        tmpl_input.add_generation_prompt = false;
        tmpl_input.bos_token = "";
        tmpl_input.eos_token = "";
        ChatTemplateRenderOutput tmpl_output;
        out_text.clear();
        out_error.clear();
        const bool ok = engine.render(tmpl_input, tmpl_output, &out_error);
        if (ok) {
            out_text = tmpl_output.text;
        }
        return ok;
    };

    // split / rsplit empty delimiter rejection and normal behavior
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 'abc'.split('') | join(',') }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("empty") != std::string::npos);

        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 'abc'.split('', 0) | join(',') }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("empty") != std::string::npos);

        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 'abc'.rsplit('') | join(',') }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("empty") != std::string::npos);

        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 'abc'.rsplit('', 0) | join(',') }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("empty") != std::string::npos);

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a,b,c'.split(',', 1) | join('|') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a|b,c"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a,b,c'.rsplit(',', 1) | join('|') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a,b|c"));
    }

    // replace with empty old_str and normal cases
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abc'.replace('', '-') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("-a-b-c-"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ ''.replace('', '-') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("-"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abc'.replace('', '') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("abc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abc'.replace('b', 'BB') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("aBBc"));
    }

    // divisibleby zero divisor error and INT64_MIN % -1 overflow guard
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 10 is divisibleby(0) }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("zero") != std::string::npos);

        AILA_CHAT_EXPECT_TRUE(render_template("{{ (-9223372036854775807 - 1) is divisibleby(-1) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("True"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 12 is divisibleby(3) }}:{{ 12 is divisibleby(5) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("True:False"));
    }

    // indent with negative, zero, and positive widths
    {
        std::string text;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a\nb' | indent(-4) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a\nb"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a\nb' | indent(-4, true) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a\nb"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a\nb' | indent(0) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a\nb"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a\nb' | indent(2) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("a\n  b"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'a\nb' | indent(2, true) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("  a\n  b"));
    }

    // string and array slice: 1/2/3-arg method calls and negative/positive step subscript slicing
    {
        std::string text;
        std::string err;

        // String method calls (1, 2, 3 arguments)
        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'.slice(3) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("abc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'.slice(1, 4) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("bcd"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'.slice(0, 5, 2) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("ace"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'.slice(4, 1, -1) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'.slice(none, none, -1) }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edcba"));

        // String subscript slicing with omitted and explicit bounds
        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[::-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edcba"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[3:1:-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("dc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[3::-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("dcba"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[:1:-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[0:5:-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string(""));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ 'abcde'[-1:-4:-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{{ ''[::-1] }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string(""));

        AILA_CHAT_EXPECT_TRUE(!render_template("{{ 'abcde'[::0] }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("zero") != std::string::npos);

        // Array method calls (1, 2, 3 arguments)
        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a.slice(3) | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("abc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a.slice(1, 4) | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("bcd"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a.slice(4, 1, -1) | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edc"));

        // Array subscript slicing with omitted and explicit bounds
        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[::-1] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edcba"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[3:1:-1] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("dc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[3::-1] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("dcba"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[:1:-1] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("edc"));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[0:5:-1] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string(""));

        AILA_CHAT_EXPECT_TRUE(render_template("{% set a = ['a', 'b', 'c', 'd', 'e'] %}{{ a[1:4] | join('') }}", text, err));
        AILA_CHAT_EXPECT_EQ(text, std::string("bcd"));

        AILA_CHAT_EXPECT_TRUE(!render_template("{% set a = ['a', 'b', 'c'] %}{{ a[::0] | join('') }}", text, err));
        AILA_CHAT_EXPECT_TRUE(err.find("zero") != std::string::npos);
    }
}

} // namespace aila::chat::test

void run_chat_template_engine_tests() {
    aila::chat::test::run_chat_template_engine_tests();
}
