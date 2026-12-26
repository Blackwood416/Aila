#include "ChatTest.hpp"
#include "chat/BuiltinTemplates.hpp"
#include "chat/ChatFormatter.hpp"
#include "chat/ChatTemplateEngine.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

namespace aila::chat::test {
namespace {

constexpr int kImStartId = 151644;
constexpr int kImEndId = 151645;
constexpr int kThinkOpenId = 151667;
constexpr int kThinkCloseId = 151668;

std::vector<int> encode_qwen_mock(const std::string& text) {
    std::vector<int> ids;
    ids.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        if (text.compare(i, 12, "<|im_start|>") == 0) {
            ids.push_back(kImStartId);
            i += 12;
        } else if (text.compare(i, 10, "<|im_end|>") == 0) {
            ids.push_back(kImEndId);
            i += 10;
        } else if (text.compare(i, 7, "<think>") == 0) {
            ids.push_back(kThinkOpenId);
            i += 7;
        } else if (text.compare(i, 8, "</think>") == 0) {
            ids.push_back(kThinkCloseId);
            i += 8;
        } else {
            ids.push_back(static_cast<unsigned char>(text[i]));
            ++i;
        }
    }
    return ids;
}

size_t legacy_two_pass_anchor(const ChatFormatter& formatter,
                              const ChatFormatInput& input,
                              const std::vector<int>& full_ids) {
    ChatFormatTextResult stable;
    std::string err;
    if (!formatter.render_text(input, false, stable, &err)) {
        return 0;
    }
    const auto stable_ids = encode_qwen_mock(stable.text);
    if (stable_ids.empty() || stable_ids.size() >= full_ids.size() ||
        !std::equal(stable_ids.begin(), stable_ids.end(), full_ids.begin())) {
        return 0;
    }
    size_t anchor = stable_ids.size();
    std::vector<int> header;
    header.push_back(kImStartId);
    const auto header_text = encode_qwen_mock("assistant\n");
    header.insert(header.end(), header_text.begin(), header_text.end());
    if (anchor + header.size() < full_ids.size() &&
        std::equal(header.begin(), header.end(),
                   full_ids.begin() + static_cast<std::ptrdiff_t>(anchor))) {
        anchor += header.size();
    }
    return anchor;
}

ChatRequest make_multi_turn_tool_request() {
    ChatRequest req;
    ChatMessage sys;
    sys.role = ChatRole::System;
    sys.content.push_back(ChatContentPart::text_part("Be concise and exact."));
    req.messages.push_back(sys);

    ChatMessage u1;
    u1.role = ChatRole::User;
    u1.content.push_back(ChatContentPart::text_part("Check weather in Seattle and Tokyo."));
    req.messages.push_back(u1);

    ChatMessage a1;
    a1.role = ChatRole::Assistant;
    a1.reasoning_content = "Need to call get_weather.";
    ChatToolCall tc;
    tc.id = "call_1";
    tc.function.name = "get_weather";
    tc.function.arguments_json = R"({"city":"Seattle","unit":"c"})";
    a1.tool_calls.push_back(tc);
    req.messages.push_back(a1);

    ChatMessage t1;
    t1.role = ChatRole::Tool;
    t1.tool_call_id = "call_1";
    t1.content.push_back(ChatContentPart::text_part(R"({"temp":14,"cond":"rain"})"));
    req.messages.push_back(t1);

    ChatMessage u2;
    u2.role = ChatRole::User;
    u2.content.push_back(ChatContentPart::text_part("Now check Tokyo too."));
    req.messages.push_back(u2);

    ChatTool weather_tool;
    weather_tool.name = "get_weather";
    weather_tool.description = "Get current weather";
    weather_tool.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}}})";
    req.tools.push_back(weather_tool);

    ChatTool time_tool;
    time_tool.name = "get_time";
    time_tool.description = "Get local time";
    time_tool.parameters_json = R"({"type":"object","properties":{"tz":{"type":"string"}}})";
    req.tools.push_back(time_tool);

    return req;
}

const std::string& qwen4_effort_template() {
    static const std::string tpl =
        "{%- set enable_thinking = enable_thinking | default(none) -%}"
        "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
        "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
        "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}"
        "{%- endif -%}"
        "{%- if enable_thinking is none -%}"
        "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}"
        "{%- elif enable_thinking -%}"
        "{%- if reasoning_effort == 'off' -%}{{- raise_exception('conflict') -}}{%- endif -%}"
        "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}"
        "{%- else -%}"
        "{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}{{- raise_exception('conflict') -}}{%- endif -%}"
        "{%- set effort = 'off' -%}"
        "{%- endif -%}"
        "{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}"
        "{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}";
    return tpl;
}

const std::string& qwen38_effort_template() {
    static const std::string tpl =
        "{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}"
        "{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\\n\\n</think>\\n\\n' -}}"
        "{%- else -%}{{- '<think>\\n' -}}{%- endif -%}{%- endif -%}";
    return tpl;
}

void verify_anchor_parity(const ChatFormatInput& input, bool expect_single_pass) {
    ChatFormatter formatter;
    ChatFormatTextResult rendered;
    std::string err;
    AILA_CHAT_EXPECT_TRUE(formatter.render_text(input, true, rendered, &err));

    size_t full_history_encodes = 0;
    size_t anchor_helper_non_suffix_encodes = 0;
    bool in_anchor_helper = false;
    auto counting_encode = [&](const std::string& text) {
        if (!in_anchor_helper) {
            ++full_history_encodes;
        } else if (text != "assistant\n" &&
                   text.rfind("<|im_start|>assistant\n", 0) != 0) {
            ++anchor_helper_non_suffix_encodes;
        }
        return encode_qwen_mock(text);
    };

    const auto full_ids = counting_encode(rendered.text);
    const auto stats_before = ChatTemplateEngine::cache_stats();
    std::string fallback_err;
    in_anchor_helper = true;
    const auto single_pass = resolve_recurrent_prefill_anchor(
        formatter, input, rendered, full_ids, kImStartId, counting_encode, &fallback_err);
    in_anchor_helper = false;
    const auto stats_after = ChatTemplateEngine::cache_stats();

    const size_t expected_anchor = legacy_two_pass_anchor(formatter, input, full_ids);
    AILA_CHAT_EXPECT_EQ(single_pass.anchor, expected_anchor);
    AILA_CHAT_EXPECT_EQ(single_pass.used_single_pass, expect_single_pass);
    AILA_CHAT_EXPECT_TRUE(fallback_err.empty());
    if (expect_single_pass) {
        // Hybrid single-pass must not trigger a second full-history tokenization
        // or a second template render.
        AILA_CHAT_EXPECT_EQ(full_history_encodes, static_cast<size_t>(1));
        AILA_CHAT_EXPECT_EQ(anchor_helper_non_suffix_encodes, static_cast<size_t>(0));
        AILA_CHAT_EXPECT_EQ(stats_after.hits, stats_before.hits);
        AILA_CHAT_EXPECT_EQ(stats_after.misses, stats_before.misses);
    }
}

void test_single_pass_anchor_parity() {
    // 1. Qwen35Hybrid: thinking enabled, thinking disabled, forced tool choice (Required & Function), ToolChoice::None
    {
        ChatRequest req = make_multi_turn_tool_request();
        req.template_options.enable_thinking = true;
        ChatFormatInput input;
        input.request = &req;
        input.family = ModelFamily::Qwen35Hybrid;
        input.is_qwen35_0p8b = false;
        input.eos_token = "<|im_end|>";
        verify_anchor_parity(input, true);

        req.template_options.enable_thinking = false;
        verify_anchor_parity(input, true);

        req.template_options.enable_thinking = true;
        req.tool_choice = ToolChoice::Required;
        verify_anchor_parity(input, true);

        req.tool_choice = ToolChoice::Function;
        req.tool_choice_function_name = "get_weather";
        verify_anchor_parity(input, true);

        req.tool_choice = ToolChoice::None;
        verify_anchor_parity(input, true);
    }

    // 2. Qwen4Exp: thinking enabled, thinking disabled, forced tool choice
    {
        ChatRequest req;
        ChatMessage user;
        user.role = ChatRole::User;
        user.content.push_back(ChatContentPart::text_part("Solve x^2 = 9."));
        req.messages.push_back(user);
        ChatTool calc;
        calc.name = "calc";
        calc.description = "Evaluate expression";
        calc.parameters_json = R"({"type":"object"})";
        req.tools.push_back(calc);

        ChatFormatInput input;
        input.request = &req;
        input.family = ModelFamily::Qwen4Exp;
        input.tokenizer_chat_template = qwen4_effort_template();
        input.eos_token = "<|im_end|>";

        req.template_options.enable_thinking = true;
        req.template_options.reasoning_effort = "high";
        verify_anchor_parity(input, true);

        req.template_options.enable_thinking = false;
        req.template_options.reasoning_effort = "high";
        verify_anchor_parity(input, true);

        req.template_options.enable_thinking = true;
        req.template_options.reasoning_effort = "xhigh";
        req.tool_choice = ToolChoice::Required;
        verify_anchor_parity(input, true);

        req.tool_choice = ToolChoice::Function;
        req.tool_choice_function_name = "calc";
        verify_anchor_parity(input, true);
    }

    // 3. Qwen3.8 style template (<think>\n\n</think>\n\n) & ChatML fallback (<|im_start|>assistant\n)
    {
        ChatRequest req;
        ChatMessage user;
        user.role = ChatRole::User;
        user.content.push_back(ChatContentPart::text_part("Hello"));
        req.messages.push_back(user);

        ChatFormatInput input;
        input.request = &req;
        input.family = ModelFamily::Qwen4Exp;
        input.tokenizer_chat_template = qwen38_effort_template();
        input.eos_token = "<|im_end|>";

        req.template_options.enable_thinking = true;
        verify_anchor_parity(input, true);

        req.template_options.enable_thinking = false;
        verify_anchor_parity(input, true);

        input.tokenizer_chat_template.clear();
        verify_anchor_parity(input, true);
    }

    // 4. Custom template fallback: unrecognized generation suffix boundary
    {
        ChatRequest req;
        ChatMessage user;
        user.role = ChatRole::User;
        user.content.push_back(ChatContentPart::text_part("Hello custom"));
        req.messages.push_back(user);
        req.template_options.template_override_text =
            "{%- for m in messages -%}{{- '[' + m.role + ']:' + m.content + '\\n' -}}{%- endfor -%}"
            "{%- if add_generation_prompt -%}{{- '[assistant]:\\n' -}}{%- endif -%}";

        ChatFormatInput input;
        input.request = &req;
        input.family = ModelFamily::Qwen35Hybrid;
        verify_anchor_parity(input, false);
    }

    // 5. Custom template fallback: ignores add_generation_prompt (always emits assistant suffix)
    {
        ChatRequest req;
        ChatMessage user;
        user.role = ChatRole::User;
        user.content.push_back(ChatContentPart::text_part("Always assistant"));
        req.messages.push_back(user);
        req.template_options.template_override_text =
            "{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}"
            "{{- '<|im_start|>assistant\\n<think>\\n' -}}";

        ChatFormatInput input;
        input.request = &req;
        input.family = ModelFamily::Qwen35Hybrid;
        verify_anchor_parity(input, false);
    }
}

void test_compiled_template_cache_hits_and_eviction() {
    ChatTemplateEngine::clear_cache_for_testing();

    ChatRequest req = make_multi_turn_tool_request();
    ChatFormatInput input;
    input.request = &req;
    input.family = ModelFamily::Qwen35Hybrid;
    input.eos_token = "<|im_end|>";

    std::string baseline_text;
    for (int i = 0; i < 10; ++i) {
        // Use a fresh temporary ChatFormatter each time (matching PrepareChat in ChatCodec.cpp).
        ChatFormatTextResult out;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(ChatFormatter{}.render_text(input, true, out, &err));
        if (i == 0) {
            baseline_text = out.text;
        } else {
            AILA_CHAT_EXPECT_EQ(out.text, baseline_text);
        }
    }

    const auto stats = ChatTemplateEngine::cache_stats();
    AILA_CHAT_EXPECT_EQ(stats.parses, static_cast<uint64_t>(1));
    AILA_CHAT_EXPECT_EQ(stats.misses, static_cast<uint64_t>(1));
    AILA_CHAT_EXPECT_EQ(stats.hits, static_cast<uint64_t>(9));
    AILA_CHAT_EXPECT_EQ(stats.entries, static_cast<size_t>(1));

    // Bounded LRU eviction: insert more templates than capacity.
    ChatRequest custom_req;
    ChatMessage u;
    u.role = ChatRole::User;
    u.content.push_back(ChatContentPart::text_part("ping"));
    custom_req.messages.push_back(u);

    const size_t total_custom = stats.capacity + 16;
    for (size_t i = 0; i < total_custom; ++i) {
        custom_req.template_options.template_override_text =
            "{%- for m in messages -%}{{- 'T" + std::to_string(i) + ":' + m.content -}}{%- endfor -%}";
        ChatFormatInput custom_in;
        custom_in.request = &custom_req;
        custom_in.family = ModelFamily::Qwen35Hybrid;
        ChatFormatTextResult out;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(ChatFormatter{}.render_text(custom_in, true, out, &err));
        AILA_CHAT_EXPECT_EQ(out.text, std::string("T") + std::to_string(i) + ":ping");
    }

    const auto after_evict = ChatTemplateEngine::cache_stats();
    AILA_CHAT_EXPECT_TRUE(after_evict.entries <= after_evict.capacity);
    AILA_CHAT_EXPECT_TRUE(after_evict.evictions >= static_cast<uint64_t>(16));
}

void test_concurrent_shared_cache_renders() {
    ChatTemplateEngine::clear_cache_for_testing();

    const std::string filter_stmt_tpl =
        "{%- for m in messages -%}"
        "{{- '<|im_start|>' + m.role + '\\n' -}}"
        "{%- filter upper -%}{{- m.content -}}{%- endfilter -%}"
        "{{- '<|im_end|>\\n' -}}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}";

    // Compute deterministic reference outputs on a single thread first.
    ChatRequest q35_req = make_multi_turn_tool_request();
    q35_req.template_options.enable_thinking = true;
    ChatFormatInput q35_in;
    q35_in.request = &q35_req;
    q35_in.family = ModelFamily::Qwen35Hybrid;
    q35_in.eos_token = "<|im_end|>";
    ChatFormatTextResult expected_q35;
    std::string err;
    AILA_CHAT_EXPECT_TRUE(ChatFormatter{}.render_text(q35_in, true, expected_q35, &err));

    ChatRequest q4_req;
    ChatMessage u;
    u.role = ChatRole::User;
    u.content.push_back(ChatContentPart::text_part("hello concurrency"));
    q4_req.messages.push_back(u);
    q4_req.template_options.enable_thinking = true;
    q4_req.template_options.reasoning_effort = "medium";
    ChatFormatInput q4_in;
    q4_in.request = &q4_req;
    q4_in.family = ModelFamily::Qwen4Exp;
    q4_in.tokenizer_chat_template = qwen4_effort_template();
    ChatFormatTextResult expected_q4;
    AILA_CHAT_EXPECT_TRUE(ChatFormatter{}.render_text(q4_in, true, expected_q4, &err));

    ChatRequest filter_req;
    filter_req.messages.push_back(u);
    filter_req.template_options.template_override_text = filter_stmt_tpl;
    ChatFormatInput filter_in;
    filter_in.request = &filter_req;
    filter_in.family = ModelFamily::Qwen35Hybrid;
    ChatFormatTextResult expected_filter;
    AILA_CHAT_EXPECT_TRUE(ChatFormatter{}.render_text(filter_in, true, expected_filter, &err));
    AILA_CHAT_EXPECT_TRUE(expected_filter.text.find("HELLO CONCURRENCY") != std::string::npos);

    constexpr int kThreads = 8;
    constexpr int kItersPerThread = 25;
    std::atomic<int> mismatches{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            for (int iter = 0; iter < kItersPerThread; ++iter) {
                ChatFormatTextResult out;
                std::string local_err;
                const int mode = (t + iter) % 3;
                if (mode == 0) {
                    if (!ChatFormatter{}.render_text(q35_in, true, out, &local_err) ||
                        out.text != expected_q35.text) {
                        ++mismatches;
                    }
                } else if (mode == 1) {
                    if (!ChatFormatter{}.render_text(q4_in, true, out, &local_err) ||
                        out.text != expected_q4.text) {
                        ++mismatches;
                    }
                } else {
                    if (!ChatFormatter{}.render_text(filter_in, true, out, &local_err) ||
                        out.text != expected_filter.text) {
                        ++mismatches;
                    }
                }
            }
        });
    }

    for (auto& w : workers) {
        w.join();
    }

    AILA_CHAT_EXPECT_EQ(mismatches.load(), 0);
    const auto stats = ChatTemplateEngine::cache_stats();
    AILA_CHAT_EXPECT_EQ(stats.parses, static_cast<uint64_t>(3));
}

} // namespace

void run_chat_cache_and_anchor_tests() {
    test_single_pass_anchor_parity();
    test_compiled_template_cache_hits_and_eviction();
    test_concurrent_shared_cache_renders();
}

} // namespace aila::chat::test

void run_chat_cache_and_anchor_tests() {
    aila::chat::test::run_chat_cache_and_anchor_tests();
}
