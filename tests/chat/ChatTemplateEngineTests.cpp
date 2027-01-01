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

    // ChatTemplateOptions.reasoning_effort must reach the Jinja context, and
    // an unset or empty option must stay undefined so template defaults apply.
    {
        ChatRequest effort_req;
        effort_req.template_options.reasoning_effort = "low";
        ChatTemplateRenderInput effort_input;
        effort_input.template_source =
            "{{- reasoning_effort | default('xhigh', true) -}}";
        effort_input.request = &effort_req;
        std::string effort_error;
        ChatTemplateRenderOutput effort_output;
        AILA_CHAT_EXPECT_TRUE(engine.render(effort_input, effort_output, &effort_error));
        AILA_CHAT_EXPECT_EQ(effort_output.text, std::string("low"));

        effort_req.template_options.reasoning_effort.reset();
        effort_output = ChatTemplateRenderOutput{};
        AILA_CHAT_EXPECT_TRUE(engine.render(effort_input, effort_output, &effort_error));
        AILA_CHAT_EXPECT_EQ(effort_output.text, std::string("xhigh"));

        ChatRequest empty_effort;
        empty_effort.template_options.reasoning_effort = "";
        effort_input.request = &empty_effort;
        effort_output = ChatTemplateRenderOutput{};
        AILA_CHAT_EXPECT_TRUE(engine.render(effort_input, effort_output, &effort_error));
        AILA_CHAT_EXPECT_EQ(effort_output.text, std::string("xhigh"));
    }

    // Native `is [not] sameas false` and `unique(case_sensitive=true)` coverage.
    {
        ChatRequest compat_req;
        ChatTemplateRenderInput compat_input;
        compat_input.template_source =
            "{%- set deferred = none -%}"
            "{%- set flag = false -%}"
            "{%- if deferred is not sameas false -%}A{%- endif -%}"
            "{%- if deferred is sameas false -%}B{%- endif -%}"
            "{%- if flag is sameas false -%}C{%- endif -%}"
            "{%- if flag is not sameas false -%}D{%- endif -%}"
            "{%- if nothing_here is not sameas false -%}E{%- endif -%}"
            "{%- if nothing_here is sameas false -%}F{%- endif -%}"
            "{%- if 1 is sameas true -%}G{%- endif -%}"
            "{%- for name in ['search', 'read', 'search', 'Read'] | unique(case_sensitive=true) | sort(case_sensitive=true) -%}"
            "{{- name -}},"
            "{%- endfor -%}"
            "|"
            "{%- for name in ['Search', 'search', 'read'] | unique | sort -%}"
            "{{- name -}},"
            "{%- endfor -%}";
        compat_input.request = &compat_req;
        std::string compat_error;
        ChatTemplateRenderOutput compat_output;
        AILA_CHAT_EXPECT_TRUE(engine.render(compat_input, compat_output, &compat_error));
        AILA_CHAT_EXPECT_EQ(compat_output.text, std::string("ACERead,read,search,|Search,read,"));
    }
}

} // namespace aila::chat::test

void run_chat_template_engine_tests() {
    aila::chat::test::run_chat_template_engine_tests();
}
