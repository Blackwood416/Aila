#include "chat/ChatFormatter.hpp"

#include "chat/BuiltinTemplates.hpp"
#include "utils/EnvUtils.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iterator>
#include <unordered_set>

namespace aila::chat {
namespace {

void set_error(std::string* error, const std::string& message) {
    if (error) {
        *error = message;
    }
}

std::string read_file_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return "";
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::string chatml_fallback_template() {
    return "{%- for message in messages -%}\n"
           "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}\n"
           "{%- endfor -%}\n"
           "{%- if add_generation_prompt -%}\n"
           "{{- '<|im_start|>assistant\\n' -}}\n"
           "{%- endif -%}";
}

std::string to_lower_ascii(std::string value) {
    for (char& ch : value) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return value;
}

bool is_known_effort_token(const std::string& value) {
    return value == "off" || value == "none" || value == "minimal" ||
           value == "low" || value == "medium" || value == "high" ||
           value == "xhigh" || value == "max";
}

} // namespace

ReasoningEffortCapabilities inspect_reasoning_effort_capabilities(const std::string& template_source) {
    ReasoningEffortCapabilities caps;
    if (template_source.find("reasoning_effort") == std::string::npos) {
        return caps;
    }

    std::unordered_set<std::string> found;
    // Scan quoted effort tokens inside tuples like `not in ('xhigh', 'high', 'low', 'off')`
    // or `not in ('xhigh', 'medium', 'low')` near reasoning_effort checks.
    size_t search_pos = 0;
    while (true) {
        const size_t hit = template_source.find("reasoning_effort", search_pos);
        if (hit == std::string::npos) break;
        const size_t window_end = std::min(template_source.size(), hit + 320);
        const std::string_view window(template_source.data() + hit, window_end - hit);

        const size_t in_pos = window.find(" in (");
        if (in_pos != std::string_view::npos) {
            const size_t close_pos = window.find(')', in_pos + 5);
            if (close_pos != std::string_view::npos) {
                const std::string_view tuple_sv = window.substr(in_pos + 5, close_pos - (in_pos + 5));
                size_t i = 0;
                while (i < tuple_sv.size()) {
                    const char q = tuple_sv[i];
                    if (q == '\'' || q == '"') {
                        const size_t j = tuple_sv.find(q, i + 1);
                        if (j == std::string_view::npos) break;
                        const std::string tok = to_lower_ascii(std::string(tuple_sv.substr(i + 1, j - i - 1)));
                        if (is_known_effort_token(tok)) {
                            found.insert(tok);
                        }
                        i = j + 1;
                    } else {
                        ++i;
                    }
                }
            }
        }

        // Detect default level from `default('xhigh')` or `else 'high'`.
        if (caps.default_level.empty()) {
            const size_t def_pos = window.find("default(");
            if (def_pos != std::string_view::npos) {
                const size_t close_pos = window.find(')', def_pos + 8);
                if (close_pos != std::string_view::npos) {
                    const std::string_view arg = window.substr(def_pos + 8, close_pos - (def_pos + 8));
                    for (char q : {'\'', '"'}) {
                        const size_t s = arg.find(q);
                        const size_t e = (s != std::string_view::npos) ? arg.find(q, s + 1) : std::string_view::npos;
                        if (s != std::string_view::npos && e != std::string_view::npos) {
                            const std::string tok = to_lower_ascii(std::string(arg.substr(s + 1, e - s - 1)));
                            if (is_known_effort_token(tok) && tok != "off" && tok != "none") {
                                caps.default_level = tok;
                            }
                            break;
                        }
                    }
                }
            }
        }
        if (caps.default_level.empty()) {
            const size_t else_pos = window.find("else '");
            if (else_pos != std::string_view::npos) {
                const size_t end_q = window.find('\'', else_pos + 6);
                if (end_q != std::string_view::npos) {
                    const std::string tok = to_lower_ascii(std::string(window.substr(else_pos + 6, end_q - (else_pos + 6))));
                    if (is_known_effort_token(tok) && tok != "off" && tok != "none") {
                        caps.default_level = tok;
                    }
                }
            }
        }

        search_pos = hit + 16;
    }

    if (found.count("off") || found.count("none")) {
        caps.accepts_off_in_template = true;
    }
    static const char* const kOrderedLevels[] = {"minimal", "low", "medium", "high", "xhigh", "max"};
    for (const char* lvl : kOrderedLevels) {
        if (found.count(lvl)) {
            caps.levels.emplace_back(lvl);
        }
    }
    caps.supported = !caps.levels.empty();
    if (caps.supported && caps.default_level.empty()) {
        caps.default_level = caps.levels.back();
    }
    return caps;
}

std::optional<std::string> resolve_template_reasoning_effort(
    const ReasoningEffortCapabilities& caps,
    const std::string& requested_effort) {
    const std::string req = to_lower_ascii(requested_effort);
    if (req.empty() || req == "off" || req == "none") {
        return std::nullopt;
    }
    if (!caps.supported || caps.levels.empty()) {
        return std::nullopt;
    }
    auto has_level = [&](const char* candidate) {
        return std::find(caps.levels.begin(), caps.levels.end(), candidate) != caps.levels.end();
    };
    if (std::find(caps.levels.begin(), caps.levels.end(), req) != caps.levels.end()) {
        return req;
    }
    auto pick_first = [&](std::initializer_list<const char*> candidates) -> std::optional<std::string> {
        for (const char* c : candidates) {
            if (has_level(c)) return std::string(c);
        }
        return std::nullopt;
    };
    if (req == "minimal") return pick_first({"minimal", "low", "medium", "high", "xhigh", "max"});
    if (req == "low")     return pick_first({"low", "minimal", "medium", "high", "xhigh", "max"});
    if (req == "medium")  return pick_first({"medium", "high", "low", "xhigh", "max", "minimal"});
    if (req == "high")    return pick_first({"high", "xhigh", "medium", "max", "low", "minimal"});
    if (req == "xhigh")   return pick_first({"xhigh", "high", "max", "medium", "low", "minimal"});
    if (req == "max")     return pick_first({"max", "xhigh", "high", "medium", "low", "minimal"});
    if (!caps.default_level.empty()) return caps.default_level;
    return std::nullopt;
}

bool ChatFormatter::render_text(const ChatFormatInput& input,
                                bool add_generation_prompt,
                                ChatFormatTextResult& output,
                                std::string* error_message) const {
    output = ChatFormatTextResult{};
    if (!input.request) {
        set_error(error_message, "ChatFormatter input.request is null");
        return false;
    }

    ChatRequest request_copy = *input.request;
    if (request_copy.tool_choice == ToolChoice::None) {
        request_copy.tools.clear();
    } else if (request_copy.tool_choice == ToolChoice::Function &&
               !request_copy.tool_choice_function_name.empty()) {
        auto keep = [&](const ChatTool& tool) {
            return tool.name == request_copy.tool_choice_function_name;
        };
        request_copy.tools.erase(
            std::remove_if(request_copy.tools.begin(), request_copy.tools.end(),
                           [&](const ChatTool& tool) { return !keep(tool); }),
            request_copy.tools.end());
    }

    if (request_copy.generation_config.thinking_budget_tokens == 0) {
        request_copy.template_options.enable_thinking = false;
    }

    if (!request_copy.template_options.enable_thinking.has_value() &&
        input.family == ModelFamily::Qwen35Hybrid) {
        request_copy.template_options.enable_thinking = !input.is_qwen35_0p8b;
    }

    std::string source;
    std::string name;
    if (!request_copy.template_options.template_override_text.empty()) {
        source = request_copy.template_options.template_override_text;
        name = "request-override";
    } else if (!request_copy.template_options.template_override_path.empty()) {
        source = read_file_text(request_copy.template_options.template_override_path);
        name = request_copy.template_options.template_override_path;
    } else {
        const std::string env_template = input.environment_template_text
            ? *input.environment_template_text : aila::env::read_string("AILA_CHAT_TEMPLATE", "");
        const std::string env_path = input.environment_template_path
            ? *input.environment_template_path : aila::env::read_string("AILA_CHAT_TEMPLATE_PATH", "");
        if (!env_template.empty()) {
            source = env_template;
            name = "AILA_CHAT_TEMPLATE";
        } else if (!env_path.empty()) {
            source = read_file_text(env_path);
            name = env_path;
        } else if (input.family == ModelFamily::Qwen35Hybrid) {
            source = qwen35_fixed_chat_template();
            name = "qwen35-fixed-v20";
        } else if (input.family == ModelFamily::DiffusionGemma) {
            source = diffusion_gemma_text_chat_template();
            name = "diffusion-gemma-text";
        } else if (!input.tokenizer_chat_template.empty()) {
            source = input.tokenizer_chat_template;
            name = "tokenizer_config";
        } else {
            source = chatml_fallback_template();
            name = "chatml-fallback";
        }
    }

    if (source.empty()) {
        set_error(error_message, "selected chat template is empty");
        return false;
    }

    if (request_copy.template_options.reasoning_effort.has_value()) {
        const std::string req_effort = to_lower_ascii(*request_copy.template_options.reasoning_effort);
        if (req_effort.empty()) {
            request_copy.template_options.reasoning_effort.reset();
        } else if (req_effort == "off" || req_effort == "none") {
            request_copy.template_options.enable_thinking = false;
            request_copy.template_options.reasoning_effort.reset();
        } else if (request_copy.template_options.enable_thinking.has_value() &&
                   !*request_copy.template_options.enable_thinking) {
            // Thinking is explicitly disabled (e.g. enable_thinking=false or thinking_budget=0);
            // drop the effort level so strict templates (e.g. Qwen4) do not raise a conflict error.
            request_copy.template_options.reasoning_effort.reset();
        } else {
            const auto caps = inspect_reasoning_effort_capabilities(source);
            request_copy.template_options.reasoning_effort =
                resolve_template_reasoning_effort(caps, req_effort);
        }
    }

    ChatTemplateRenderInput render_input;
    render_input.template_source = source;
    render_input.request = &request_copy;
    render_input.add_generation_prompt = add_generation_prompt;
    render_input.bos_token = input.bos_token;
    render_input.eos_token = input.eos_token;

    ChatTemplateRenderOutput render_output;
    ChatTemplateEngine engine;
    if (!engine.render(render_input, render_output, error_message)) {
        return false;
    }

    output.text = render_output.text;
    output.template_name = name;
    return true;
}

} // namespace aila::chat
