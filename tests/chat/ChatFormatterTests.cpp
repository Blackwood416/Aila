#include "ChatTest.hpp"
#include "chat/ChatFormatter.hpp"
#include "chat/BuiltinTemplates.hpp"
#include "chat/ChatSessionState.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>

namespace aila::chat::test {

namespace {

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return "";
    }
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
}

std::string load_muse_reference_template() {
    const std::filesystem::path path =
        std::filesystem::path(__FILE__).parent_path() / "fixtures" /
        "muse_glimmer_chat_template.jinja";
    std::string text = read_text_file(path);
    if (text.empty()) {
        std::cerr << "[SKIP] Muse Glimmer fixture not found: " << path.string()
                  << " (Muse Glimmer chat formatter checks will fail)\n";
    }
    return text;
}

} // namespace

void run_chat_formatter_tests() {
    ChatRequest req;
    ChatMessage user;
    user.role = ChatRole::User;
    user.content.push_back(ChatContentPart::text_part("hello"));
    req.messages.push_back(user);

    ChatFormatter formatter;
    ChatFormatInput input;
    input.request = &req;
    input.family = ModelFamily::Qwen35Hybrid;
    input.is_qwen35_0p8b = true;
    input.tokenizer_chat_template = "bad official template should not win";
    input.bos_token = "";
    input.eos_token = "<|im_end|>";

    ChatFormatTextResult rendered;
    std::string error;
    AILA_CHAT_EXPECT_TRUE(formatter.render_text(input, true, rendered, &error));
    AILA_CHAT_EXPECT_TRUE(rendered.text.find("qwen3.6-froggeric-v20") == std::string::npos);
    AILA_CHAT_EXPECT_TRUE(rendered.text.find("<|im_start|>user") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(rendered.text.find("<think>\n</think>") != std::string::npos);
    AILA_CHAT_EXPECT_EQ(rendered.template_name, std::string("qwen35-fixed-v20"));

    ChatFormatTextResult stable;
    AILA_CHAT_EXPECT_TRUE(formatter.render_text(input, false, stable, &error));
    AILA_CHAT_EXPECT_TRUE(rendered.text.rfind(stable.text, 0) == 0);

    ChatFormatInput diffusion_input;
    diffusion_input.request = &req;
    diffusion_input.family = ModelFamily::DiffusionGemma;
    diffusion_input.tokenizer_chat_template = "incorrect checkpoint template";
    diffusion_input.bos_token = "<bos>";
    diffusion_input.eos_token = "<eos>";
    ChatFormatTextResult diffusion_rendered;
    AILA_CHAT_EXPECT_TRUE(
        formatter.render_text(diffusion_input, true, diffusion_rendered, &error));
    AILA_CHAT_EXPECT_EQ(
        diffusion_rendered.text,
        std::string("<bos><|turn>user\nhello<turn|>\n<|turn>model\n"));
    AILA_CHAT_EXPECT_EQ(diffusion_rendered.template_name,
                        std::string("diffusion-gemma-text"));

    ChatSessionState session;
    session.set_system_prompt("Be brief.");
    session.add_user_text("What is 1+1?");
    AssistantChatResult assistant;
    assistant.content = "2";
    assistant.reasoning_content = "simple arithmetic";
    session.add_assistant_result(assistant, true);

    ChatRequest preserved = session.to_request();
    AILA_CHAT_EXPECT_EQ(preserved.messages.size(), static_cast<size_t>(3));
    AILA_CHAT_EXPECT_EQ(preserved.messages[0].content[0].text, std::string("Be brief."));
    AILA_CHAT_EXPECT_EQ(preserved.messages[2].reasoning_content, std::string("simple arithmetic"));
    AILA_CHAT_EXPECT_EQ(session.message_count_without_system(), static_cast<size_t>(2));
    AILA_CHAT_EXPECT_EQ(session.turn_count(), static_cast<size_t>(1));

    ChatRequest stripped = session.to_request_without_reasoning();
    AILA_CHAT_EXPECT_EQ(stripped.messages[2].reasoning_content, std::string(""));

    session.add_user_text("next");
    AILA_CHAT_EXPECT_EQ(session.message_count_without_system(), static_cast<size_t>(3));
    AILA_CHAT_EXPECT_TRUE(session.drop_oldest_turn());
    ChatRequest after_drop = session.to_request();
    AILA_CHAT_EXPECT_EQ(after_drop.messages.size(), static_cast<size_t>(2));
    AILA_CHAT_EXPECT_EQ(after_drop.messages[1].content[0].text, std::string("next"));
    AILA_CHAT_EXPECT_TRUE(session.remove_last_user_message());
    AILA_CHAT_EXPECT_EQ(session.message_count_without_system(), static_cast<size_t>(0));
    AILA_CHAT_EXPECT_TRUE(!session.drop_oldest_turn());

    ChatRequest tool_none_req;
    ChatMessage tool_user;
    tool_user.role = ChatRole::User;
    tool_user.content.push_back(ChatContentPart::text_part("hello"));
    tool_none_req.messages.push_back(tool_user);
    ChatTool search_tool;
    search_tool.name = "search";
    search_tool.description = "Search external data";
    search_tool.parameters_json = R"({"type":"object"})";
    tool_none_req.tools.push_back(search_tool);
    tool_none_req.tool_choice = ToolChoice::None;

    ChatFormatInput tool_none_input;
    tool_none_input.request = &tool_none_req;
    tool_none_input.family = ModelFamily::Qwen35Hybrid;
    tool_none_input.is_qwen35_0p8b = false;
    tool_none_input.tokenizer_chat_template = "";
    tool_none_input.bos_token = "";
    tool_none_input.eos_token = "<|im_end|>";

    ChatFormatTextResult tool_none_rendered;
    AILA_CHAT_EXPECT_TRUE(formatter.render_text(tool_none_input, true, tool_none_rendered, &error));
    AILA_CHAT_EXPECT_TRUE(tool_none_rendered.text.find("<tools>") == std::string::npos);
    AILA_CHAT_EXPECT_TRUE(tool_none_rendered.text.find("search") == std::string::npos);

    ChatRequest tool_required_req = tool_none_req;
    tool_required_req.tool_choice = ToolChoice::Required;

    ChatFormatInput tool_required_input = tool_none_input;
    tool_required_input.request = &tool_required_req;

    ChatFormatTextResult tool_required_rendered;
    AILA_CHAT_EXPECT_TRUE(formatter.render_text(tool_required_input, true, tool_required_rendered, &error));
    AILA_CHAT_EXPECT_TRUE(
        tool_required_rendered.text.find("You MUST call at least one available tool.") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(
        tool_required_rendered.text.find("If you have gathered all necessary data and do not need to call a tool") ==
        std::string::npos);
    const std::string forced_tool_suffix = "<|im_start|>assistant\n<think>\n</think>\n";
    AILA_CHAT_EXPECT_TRUE(
        tool_required_rendered.text.size() >= forced_tool_suffix.size() &&
        tool_required_rendered.text.compare(
            tool_required_rendered.text.size() - forced_tool_suffix.size(),
            forced_tool_suffix.size(),
            forced_tool_suffix) == 0);

    ChatRequest tool_function_req = tool_none_req;
    tool_function_req.tool_choice = ToolChoice::Function;
    tool_function_req.tool_choice_function_name = "search";

    ChatFormatInput tool_function_input = tool_none_input;
    tool_function_input.request = &tool_function_req;

    ChatFormatTextResult tool_function_rendered;
    AILA_CHAT_EXPECT_TRUE(formatter.render_text(tool_function_input, true, tool_function_rendered, &error));
    AILA_CHAT_EXPECT_TRUE(
        tool_function_rendered.text.find("You MUST call the search tool.") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(
        tool_function_rendered.text.size() >= forced_tool_suffix.size() &&
        tool_function_rendered.text.compare(
            tool_function_rendered.text.size() - forced_tool_suffix.size(),
            forced_tool_suffix.size(),
            forced_tool_suffix) == 0);

    ChatRequest budget_zero_req;
    ChatMessage budget_user;
    budget_user.role = ChatRole::User;
    budget_user.content.push_back(ChatContentPart::text_part("hello"));
    budget_zero_req.messages.push_back(budget_user);
    budget_zero_req.generation_config.thinking_budget_tokens = 0;

    ChatFormatInput budget_input;
    budget_input.request = &budget_zero_req;
    budget_input.family = ModelFamily::Qwen35Hybrid;
    budget_input.is_qwen35_0p8b = false;
    budget_input.tokenizer_chat_template = "";
    budget_input.bos_token = "";
    budget_input.eos_token = "<|im_end|>";

    ChatFormatTextResult budget_rendered;
    AILA_CHAT_EXPECT_TRUE(formatter.render_text(budget_input, true, budget_rendered, &error));
    AILA_CHAT_EXPECT_TRUE(budget_rendered.text.find("<think>\n</think>") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(budget_rendered.text.rfind("<think>\n") !=
                          budget_rendered.text.size() - std::string("<think>\n").size());

    // Reasoning effort capability detection & resolution across Qwen4, Qwen3.8, and plain templates.
    const std::string qwen4_effort_tpl =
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

    const std::string qwen38_effort_tpl =
        "{%- set reasoning_instructions = '' -%}"
        "{%- if enable_thinking is undefined or enable_thinking is true -%}"
        "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}"
        "{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') -%}"
        "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}"
        "{%- endif -%}"
        "{%- if resolved_reasoning_effort == 'xhigh' -%}{%- set reasoning_instructions = 'EFFORT:XHIGH' -%}"
        "{%- elif resolved_reasoning_effort == 'low' -%}{%- set reasoning_instructions = 'EFFORT:LOW' -%}{%- endif -%}"
        "{%- endif -%}"
        "{%- if reasoning_instructions -%}{{- '<|im_start|>system\\n' + reasoning_instructions + '<|im_end|>\\n' -}}{%- endif -%}"
        "{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\\n\\n</think>\\n\\n' -}}{%- else -%}{{- '<think>\\n' -}}{%- endif -%}{%- endif -%}";

    const auto q4_caps = inspect_reasoning_effort_capabilities(qwen4_effort_tpl);
    AILA_CHAT_EXPECT_TRUE(q4_caps.supported);
    AILA_CHAT_EXPECT_TRUE(q4_caps.accepts_off_in_template);
    AILA_CHAT_EXPECT_EQ(q4_caps.default_level, std::string("high"));
    AILA_CHAT_EXPECT_EQ(q4_caps.levels.size(), size_t(3));
    AILA_CHAT_EXPECT_EQ(q4_caps.levels[0], std::string("low"));
    AILA_CHAT_EXPECT_EQ(q4_caps.levels[1], std::string("high"));
    AILA_CHAT_EXPECT_EQ(q4_caps.levels[2], std::string("xhigh"));
    AILA_CHAT_EXPECT_EQ(resolve_template_reasoning_effort(q4_caps, "medium").value_or(""), std::string("high"));
    AILA_CHAT_EXPECT_EQ(resolve_template_reasoning_effort(q4_caps, "minimal").value_or(""), std::string("low"));
    AILA_CHAT_EXPECT_EQ(resolve_template_reasoning_effort(q4_caps, "max").value_or(""), std::string("xhigh"));
    AILA_CHAT_EXPECT_TRUE(!resolve_template_reasoning_effort(q4_caps, "off").has_value());

    const auto q38_caps = inspect_reasoning_effort_capabilities(qwen38_effort_tpl);
    AILA_CHAT_EXPECT_TRUE(q38_caps.supported);
    AILA_CHAT_EXPECT_TRUE(!q38_caps.accepts_off_in_template);
    AILA_CHAT_EXPECT_EQ(q38_caps.default_level, std::string("xhigh"));
    AILA_CHAT_EXPECT_EQ(q38_caps.levels.size(), size_t(3));
    AILA_CHAT_EXPECT_EQ(q38_caps.levels[0], std::string("low"));
    AILA_CHAT_EXPECT_EQ(q38_caps.levels[1], std::string("medium"));
    AILA_CHAT_EXPECT_EQ(q38_caps.levels[2], std::string("xhigh"));
    AILA_CHAT_EXPECT_EQ(resolve_template_reasoning_effort(q38_caps, "high").value_or(""), std::string("xhigh"));
    AILA_CHAT_EXPECT_EQ(resolve_template_reasoning_effort(q38_caps, "medium").value_or(""), std::string("medium"));

    const auto plain_caps = inspect_reasoning_effort_capabilities(qwen35_fixed_chat_template());
    AILA_CHAT_EXPECT_TRUE(!plain_caps.supported);
    AILA_CHAT_EXPECT_TRUE(plain_caps.levels.empty());

    // Render Qwen4 template across low / xhigh / medium(->high) / off / disabled-conflict-safe
    auto render_effort = [&](const std::string& tpl, std::optional<bool> enable_thinking,
                             std::optional<std::string> effort, int budget = -1) -> std::string {
        ChatRequest r;
        r.messages.push_back(budget_user);
        r.template_options.enable_thinking = enable_thinking;
        r.template_options.reasoning_effort = effort;
        r.template_options.template_override_text = tpl;
        r.generation_config.thinking_budget_tokens = budget;
        ChatFormatInput in;
        in.request = &r;
        in.family = ModelFamily::Qwen4Exp;
        in.tokenizer_chat_template = tpl;
        ChatFormatTextResult out;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(formatter.render_text(in, true, out, &err));
        return out.text;
    };

    AILA_CHAT_EXPECT_TRUE(render_effort(qwen4_effort_tpl, true, "low").find("Reasoning effort is set to low.") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(render_effort(qwen4_effort_tpl, true, "xhigh").find("Reasoning effort is set to xhigh.") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(render_effort(qwen4_effort_tpl, true, "medium").find("Reasoning effort is set to high.") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(render_effort(qwen4_effort_tpl, std::nullopt, "off").find("Reasoning effort is set to off.") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(render_effort(qwen4_effort_tpl, false, "high").find("Reasoning effort is set to off.") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(render_effort(qwen4_effort_tpl, true, "xhigh", 0).find("Reasoning effort is set to off.") != std::string::npos);

    AILA_CHAT_EXPECT_TRUE(render_effort(qwen38_effort_tpl, true, "low").find("EFFORT:LOW") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(render_effort(qwen38_effort_tpl, true, "medium").find("EFFORT:") == std::string::npos);
    AILA_CHAT_EXPECT_TRUE(render_effort(qwen38_effort_tpl, true, "high").find("EFFORT:XHIGH") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(render_effort(qwen38_effort_tpl, true, std::nullopt).find("EFFORT:XHIGH") != std::string::npos);
    AILA_CHAT_EXPECT_TRUE(render_effort(qwen38_effort_tpl, false, "xhigh").find("<think>\n\n</think>\n\n") != std::string::npos);

    // MuseGlimmer reasoning_effort_map dictionary detection
    {
        const std::string mg_tpl =
            "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}"
            "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
            "{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}"
            "{{- raise_exception('bad effort') -}}{%- endif -%}"
            "STRENGTH={{ reasoning_effort_map[reasoning_effort] }}";
        const auto caps = inspect_reasoning_effort_capabilities(mg_tpl);
        AILA_CHAT_EXPECT_TRUE(caps.supported);
        AILA_CHAT_EXPECT_EQ(caps.levels.size(), size_t{4});
        AILA_CHAT_EXPECT_TRUE(render_effort(mg_tpl, true, "minimal").find("STRENGTH=8") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(render_effort(mg_tpl, true, "medium").find("STRENGTH=32") != std::string::npos);
    }

    // Muse Glimmer full template rendering, missing-template rejection, and
    // enable_thinking=false passthrough when no enable_thinking gate exists.
    {
        const std::string muse_template = load_muse_reference_template();
        AILA_CHAT_EXPECT_TRUE(!muse_template.empty());

        const auto caps = inspect_reasoning_effort_capabilities(muse_template);
        AILA_CHAT_EXPECT_TRUE(caps.supported);
        AILA_CHAT_EXPECT_TRUE(!caps.accepts_off_in_template);
        AILA_CHAT_EXPECT_EQ(caps.default_level, std::string("xhigh"));
        AILA_CHAT_EXPECT_EQ(caps.levels.size(), static_cast<size_t>(4));
        if (caps.levels.size() == 4) {
            AILA_CHAT_EXPECT_EQ(caps.levels[0], std::string("low"));
            AILA_CHAT_EXPECT_EQ(caps.levels[1], std::string("medium"));
            AILA_CHAT_EXPECT_EQ(caps.levels[2], std::string("high"));
            AILA_CHAT_EXPECT_EQ(caps.levels[3], std::string("xhigh"));
        }

        ChatRequest base;
        ChatMessage user;
        user.role = ChatRole::User;
        user.content.push_back(ChatContentPart::text_part("Hello"));
        base.messages.push_back(user);

        // Missing checkpoint template must be rejected instead of falling back to ChatML.
        {
            ChatFormatter fmt;
            ChatFormatInput in;
            in.request = &base;
            in.family = ModelFamily::MuseGlimmer;
            ChatFormatTextResult out;
            std::string err;
            AILA_CHAT_EXPECT_TRUE(!fmt.render_text(in, true, out, &err));
            AILA_CHAT_EXPECT_TRUE(err.find("ATEM") != std::string::npos);
        }

        auto render_muse = [&](const std::optional<std::string>& effort,
                               const ChatRequest& source,
                               bool add_generation_prompt = true) {
            ChatFormatter fmt;
            ChatRequest request = source;
            request.template_options.template_override_text = muse_template;
            request.template_options.reasoning_effort = effort;
            ChatFormatInput input;
            input.request = &request;
            input.family = ModelFamily::MuseGlimmer;
            input.tokenizer_chat_template = muse_template;
            input.bos_token = "<|begin_of_text|>";
            input.eos_token = "<|eot|>";
            ChatFormatTextResult out;
            std::string error;
            AILA_CHAT_EXPECT_TRUE(fmt.render_text(input, add_generation_prompt, out, &error));
            return out.text;
        };

        AILA_CHAT_EXPECT_TRUE(render_muse("low", base).find("Reasoning strength: 8.") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(render_muse("xhigh", base).find("Reasoning strength: 512.") != std::string::npos);
        ChatRequest disabled = base;
        disabled.template_options.enable_thinking = false;
        AILA_CHAT_EXPECT_TRUE(render_muse("low", disabled).find("Reasoning strength: 8.") != std::string::npos);
    }

    // Dict-style effort detection: escaped quotes, reassignments, and trailing decoys.
    {
        const std::string escaped_tpl =
            "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}"
            "{%- set decoy = {'nope': 1} -%}"
            "{%- set reasoning_effort_map = {'note': 'it\\'s {curly}', 'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
            "{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}"
            "{{- raise_exception('bad') -}}{%- endif -%}";
        const auto escaped_caps = inspect_reasoning_effort_capabilities(escaped_tpl);
        AILA_CHAT_EXPECT_TRUE(escaped_caps.supported);
        AILA_CHAT_EXPECT_EQ(escaped_caps.levels.size(), size_t{4});

        const std::string reassigned_tpl =
            "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}"
            "{%- set reasoning_effort_map = {'legacy': 1} -%}"
            "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
            "{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}"
            "{{- raise_exception('bad') -}}{%- endif -%}";
        const auto reassigned_caps = inspect_reasoning_effort_capabilities(reassigned_tpl);
        AILA_CHAT_EXPECT_TRUE(reassigned_caps.supported);
        AILA_CHAT_EXPECT_EQ(reassigned_caps.levels.size(), size_t{4});

        const std::string trailing_decoy_tpl =
            "{%- set reasoning_effort = reasoning_effort | default('high') -%}"
            "{%- set reasoning_effort_map = {'low': 8, 'high': 256} -%}"
            "{%- if not (reasoning_effort in reasoning_effort_map) -%}{{- raise_exception('bad') -}}{%- endif -%}"
            "{%- set other_map = {'minimal': 2, 'maximal': 1024} -%}";
        const auto trailing_caps = inspect_reasoning_effort_capabilities(trailing_decoy_tpl);
        AILA_CHAT_EXPECT_TRUE(trailing_caps.supported);
        AILA_CHAT_EXPECT_EQ(trailing_caps.levels.size(), size_t{2});
    }
    // MistralLarge5 built-in Tekken v15 template with tools & reasoning_effort
    {
        ChatFormatter formatter;
        ChatRequest req;
        ChatMessage sys_msg; sys_msg.role = ChatRole::System; sys_msg.content.push_back(ChatContentPart::text_part("Be concise."));
        ChatMessage usr_msg; usr_msg.role = ChatRole::User; usr_msg.content.push_back(ChatContentPart::text_part("What is 2+2?"));
        req.messages.push_back(sys_msg);
        req.messages.push_back(usr_msg);
        req.template_options.reasoning_effort = "high";
        ChatTool tool;
        tool.name = "calc";
        tool.description = "math";
        tool.parameters_json = R"({"type":"object"})";
        req.tools.push_back(tool);
        ChatFormatInput in;
        in.family = ModelFamily::MistralLarge5;
        in.request = &req;
        ChatFormatTextResult out;
        std::string err;
        AILA_CHAT_EXPECT_TRUE(formatter.render_text(in, true, out, &err));
        AILA_CHAT_EXPECT_EQ(out.template_name, std::string("mistral-tekken-v15"));
        AILA_CHAT_EXPECT_TRUE(out.text.find("[MODEL_SETTINGS]") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(out.text.find("\"high\"") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(out.text.find("[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(out.text.find("[AVAILABLE_TOOLS]") != std::string::npos);
        AILA_CHAT_EXPECT_TRUE(out.text.find("[INST]What is 2+2?[/INST]") != std::string::npos);
    }
}

} // namespace aila::chat::test

void run_chat_formatter_tests() {
    aila::chat::test::run_chat_formatter_tests();
}
