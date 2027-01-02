#include "chat/ChatFormatter.hpp"

#include "chat/BuiltinTemplates.hpp"
#include "base/EnvUtils.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <list>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace aila::chat {
namespace {

constexpr size_t kMaxCachedCapabilities = 64;

uint64_t fnv1a_hash(std::string_view text) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char ch : text) {
        hash ^= static_cast<uint64_t>(ch);
        hash *= 1099511628211ULL;
    }
    return hash;
}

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

const std::string& chatml_fallback_template() {
    static const std::string tmpl =
        "{%- for message in messages -%}\n"
        "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}\n"
        "{{- '<|im_start|>assistant\\n' -}}\n"
        "{%- endif -%}";
    return tmpl;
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

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool is_effort_identifier_char(char ch) {
    return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_';
}

size_t skip_effort_whitespace(std::string_view text, size_t pos, size_t limit) {
    while (pos < limit && std::isspace(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
    return pos;
}

// Finds `identifier = {...}` / `identifier = [...]` literals such as Muse's
// `reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}`.
// `before_pos` is the offset of the `in <identifier>` use; the closest
// assignment before it wins, so a later (or unrelated) dictionary is not picked
// up when the same name is assigned more than once.
std::string_view find_identifier_literal(std::string_view source,
                                         std::string_view identifier,
                                         size_t before_pos) {
    if (identifier.empty()) {
        return {};
    }
    std::string_view nearest_before;
    std::string_view first_after;
    size_t pos = 0;
    while ((pos = source.find(identifier, pos)) != std::string_view::npos) {
        const size_t match_pos = pos;
        const size_t after = pos + identifier.size();
        const bool left_ok = pos == 0 || !is_effort_identifier_char(source[pos - 1]);
        const bool right_ok =
            after >= source.size() || !is_effort_identifier_char(source[after]);
        pos = after;
        if (!left_ok || !right_ok) {
            continue;
        }
        size_t i = skip_effort_whitespace(source, after, source.size());
        if (i >= source.size() || source[i] != '=') {
            continue;
        }
        if (i + 1 < source.size() && source[i + 1] == '=') {
            continue;
        }
        i = skip_effort_whitespace(source, i + 1, source.size());
        if (i >= source.size() || (source[i] != '{' && source[i] != '[')) {
            continue;
        }
        const char open = source[i];
        const char close = open == '{' ? '}' : ']';
        int depth = 0;
        char quote = '\0';
        for (size_t j = i; j < source.size(); ++j) {
            const char ch = source[j];
            if (quote != '\0') {
                if (ch == '\\' && j + 1 < source.size()) {
                    ++j;
                    continue;
                }
                if (ch == quote) {
                    quote = '\0';
                }
                continue;
            }
            if (ch == '\'' || ch == '"') {
                quote = ch;
            } else if (ch == open) {
                ++depth;
            } else if (ch == close) {
                --depth;
                if (depth == 0) {
                    if (match_pos < before_pos) {
                        nearest_before = source.substr(i, j - i + 1);
                    } else if (first_after.empty()) {
                        first_after = source.substr(i, j - i + 1);
                    }
                    break;
                }
            }
        }
    }
    return !nearest_before.empty() ? nearest_before : first_after;
}

void collect_effort_tokens_from_literal(std::string_view literal,
                                        std::unordered_set<std::string>& found) {
    if (literal.size() < 2) {
        return;
    }
    const bool object_literal = literal.front() == '{';
    size_t i = 1;
    while (i + 1 < literal.size()) {
        const char quote = literal[i];
        if (quote != '\'' && quote != '"') {
            ++i;
            continue;
        }
        size_t end = i + 1;
        while (end < literal.size() && literal[end] != quote) {
            if (literal[end] == '\\' && end + 1 < literal.size()) {
                ++end;
            }
            ++end;
        }
        if (end >= literal.size()) {
            break;
        }
        const std::string token =
            to_lower_ascii(std::string(literal.substr(i + 1, end - i - 1)));
        size_t after = end + 1;
        while (after < literal.size() &&
               std::isspace(static_cast<unsigned char>(literal[after]))) {
            ++after;
        }
        const bool is_key =
            !object_literal || (after < literal.size() && literal[after] == ':');
        if (is_key && is_known_effort_token(token)) {
            found.insert(token);
        }
        i = end + 1;
    }
}

// Scan `... in <identifier>` membership checks and collect levels from the
// backing object/array literal (handling escaped quotes, reassignments, and
// trailing unrelated dicts).
void collect_membership_effort_levels(std::string_view source,
                                      std::string_view window,
                                      size_t window_offset,
                                      std::unordered_set<std::string>& found) {
    size_t scan = 0;
    while (scan < window.size()) {
        const size_t in_pos = window.find("in", scan);
        if (in_pos == std::string_view::npos) {
            break;
        }
        const bool left_ok = in_pos > 0 &&
            std::isspace(static_cast<unsigned char>(window[in_pos - 1]));
        const bool right_ok = in_pos + 2 < window.size() &&
            std::isspace(static_cast<unsigned char>(window[in_pos + 2]));
        if (!left_ok || !right_ok) {
            scan = in_pos + 2;
            continue;
        }
        size_t p = in_pos + 2;
        while (p < window.size() &&
               std::isspace(static_cast<unsigned char>(window[p]))) {
            ++p;
        }
        if (p < window.size() && (window[p] == '{' || window[p] == '[')) {
            const char open = window[p];
            const char close = open == '{' ? '}' : ']';
            int depth = 0;
            char quote = '\0';
            for (size_t j = p; j < window.size(); ++j) {
                const char ch = window[j];
                if (quote != '\0') {
                    if (ch == '\\' && j + 1 < window.size()) {
                        ++j;
                        continue;
                    }
                    if (ch == quote) {
                        quote = '\0';
                    }
                    continue;
                }
                if (ch == '\'' || ch == '"') {
                    quote = ch;
                } else if (ch == open) {
                    ++depth;
                } else if (ch == close && --depth == 0) {
                    collect_effort_tokens_from_literal(
                        window.substr(p, j - p + 1), found);
                    break;
                }
            }
        } else if (p < window.size() &&
                   is_effort_identifier_char(window[p]) &&
                   !std::isdigit(static_cast<unsigned char>(window[p]))) {
            size_t end = p;
            while (end < window.size() &&
                   is_effort_identifier_char(window[end])) {
                ++end;
            }
            const std::string_view identifier = window.substr(p, end - p);
            const std::string_view literal =
                find_identifier_literal(source, identifier, window_offset + p);
            if (!literal.empty()) {
                collect_effort_tokens_from_literal(literal, found);
            }
            p = end;
        }
        scan = p > in_pos ? p : in_pos + 2;
    }
}

ReasoningEffortCapabilities compute_reasoning_effort_capabilities(std::string_view template_source) {
    ReasoningEffortCapabilities caps;
    if (template_source.find("reasoning_effort") == std::string_view::npos) {
        return caps;
    }

    std::unordered_set<std::string> found;
    // Scan quoted effort tokens inside tuples like `not in ('xhigh', 'high', 'low', 'off')`
    // or `not in ('xhigh', 'medium', 'low')` near reasoning_effort checks.
    size_t search_pos = 0;
    while (true) {
        const size_t hit = template_source.find("reasoning_effort", search_pos);
        if (hit == std::string_view::npos) break;
        const size_t window_end = std::min(template_source.size(), hit + 320);
        const std::string_view window(template_source.data() + hit, window_end - hit);

        auto scan_quoted_tokens = [&](std::string_view sv) {
            size_t i = 0;
            while (i < sv.size()) {
                const char q = sv[i];
                if (q == '\'' || q == '"') {
                    const size_t j = sv.find(q, i + 1);
                    if (j == std::string_view::npos) break;
                    const std::string tok = to_lower_ascii(std::string(sv.substr(i + 1, j - i - 1)));
                    if (is_known_effort_token(tok)) {
                        found.insert(tok);
                    }
                    i = j + 1;
                } else {
                    ++i;
                }
            }
        };
        const size_t in_pos = window.find(" in (");
        if (in_pos != std::string_view::npos) {
            const size_t close_pos = window.find(')', in_pos + 5);
            if (close_pos != std::string_view::npos) {
                scan_quoted_tokens(window.substr(in_pos + 5, close_pos - (in_pos + 5)));
            }
        }
        const size_t in_list_pos = window.find(" in [");
        if (in_list_pos != std::string_view::npos) {
            const size_t close_pos = window.find(']', in_list_pos + 5);
            if (close_pos != std::string_view::npos) {
                scan_quoted_tokens(window.substr(in_list_pos + 5, close_pos - (in_list_pos + 5)));
            }
        }
        const size_t map_eq_pos = window.find("= {");
        if (map_eq_pos != std::string_view::npos && map_eq_pos < 40) {
            const size_t close_pos = window.find('}', map_eq_pos + 3);
            if (close_pos != std::string_view::npos) {
                scan_quoted_tokens(window.substr(map_eq_pos + 3, close_pos - (map_eq_pos + 3)));
            }
        }
        collect_membership_effort_levels(template_source, window, hit, found);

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

class ReasoningCapabilitiesCache {
public:
    ReasoningEffortCapabilities get_or_compute(std::string_view template_source) {
        const uint64_t hash = fnv1a_hash(template_source);
        ReasoningEffortCapabilities result;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (auto found = find_locked(hash, template_source)) {
                result = *found;
            } else {
                result = compute_reasoning_effort_capabilities(template_source);
                if (lru_.size() >= kMaxCachedCapabilities) {
                    const auto& victim = lru_.back();
                    auto range = index_.equal_range(victim.hash);
                    for (auto it = range.first; it != range.second; ++it) {
                        if (it->second == std::prev(lru_.end())) {
                            index_.erase(it);
                            break;
                        }
                    }
                    lru_.pop_back();
                }
                lru_.push_front(Entry{hash, std::string(template_source), result});
                index_.emplace(hash, lru_.begin());
            }
        }
        // Honor AILA_DEFAULT_REASONING_EFFORT if set and supported by the template.
        if (result.supported) {
            const std::string env_default = aila::env::read_string("AILA_DEFAULT_REASONING_EFFORT", "");
            if (!env_default.empty() &&
                std::find(result.levels.begin(), result.levels.end(), env_default) != result.levels.end()) {
                result.default_level = env_default;
            }
        }
        return result;
    }

private:
    struct Entry {
        uint64_t hash = 0;
        std::string source;
        ReasoningEffortCapabilities caps;
    };
    using ListType = std::list<Entry>;

    const ReasoningEffortCapabilities* find_locked(uint64_t hash, std::string_view source) {
        auto range = index_.equal_range(hash);
        for (auto it = range.first; it != range.second; ++it) {
            auto list_it = it->second;
            if (list_it->source == source) {
                if (list_it != lru_.begin()) {
                    lru_.splice(lru_.begin(), lru_, list_it);
                }
                return &list_it->caps;
            }
        }
        return nullptr;
    }

    std::mutex mu_;
    ListType lru_;
    std::unordered_multimap<uint64_t, ListType::iterator> index_;
};

ReasoningEffortCapabilities inspect_reasoning_effort_capabilities_view(std::string_view template_source) {
    static ReasoningCapabilitiesCache cache;
    return cache.get_or_compute(template_source);
}

std::string_view match_recognized_generation_suffix(std::string_view rendered_text) {
    // Ordered longest-first so suffixes sharing a prefix match the most specific form.
    static constexpr std::string_view kRecognizedSuffixes[] = {
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>assistant\n<think>\n</think>\n\n",
        "<|im_start|>assistant\n<think>\r\n</think>\r\n",
        "<|im_start|>assistant\n<think>\n</think>\n",
        "<|im_start|>assistant\n<think></think>\n",
        "<|im_start|>assistant\n<think></think>",
        "<|im_start|>assistant\n<think>\r\n",
        "<|im_start|>assistant\n<think>\n",
        "<|im_start|>assistant\n<think>",
        "<|im_start|>assistant\n",
    };

    for (std::string_view suffix : kRecognizedSuffixes) {
        if (rendered_text.size() > suffix.size() && ends_with(rendered_text, suffix)) {
            const std::string_view prefix = rendered_text.substr(0, rendered_text.size() - suffix.size());
            if (ends_with(prefix, "<|im_end|>\n") ||
                ends_with(prefix, "<|im_end|>\r\n") ||
                ends_with(prefix, "<|im_end|>")) {
                return suffix;
            }
        }
    }
    return {};
}

size_t advance_anchor_over_assistant_header(
    size_t stable_len,
    const std::vector<int>& full_ids,
    int im_start_id,
    const std::function<std::vector<int>(const std::string&)>& encode_fn) {
    size_t anchor = stable_len;
    std::vector<int> assistant_header;
    assistant_header.push_back(im_start_id);
    const std::vector<int> assistant_header_text = encode_fn("assistant\n");
    assistant_header.insert(assistant_header.end(),
                            assistant_header_text.begin(),
                            assistant_header_text.end());
    if (stable_len + assistant_header.size() < full_ids.size() &&
        std::equal(assistant_header.begin(), assistant_header.end(),
                   full_ids.begin() + static_cast<std::ptrdiff_t>(stable_len))) {
        anchor += assistant_header.size();
    }
    return anchor;
}

} // namespace

ReasoningEffortCapabilities inspect_reasoning_effort_capabilities(const std::string& template_source) {
    return inspect_reasoning_effort_capabilities_view(template_source);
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

    const ChatRequest& req = *input.request;
    static const std::vector<ChatTool> kEmptyTools;
    std::vector<ChatTool> filtered_tools;
    const std::vector<ChatTool>* tools_override = nullptr;
    if (req.tool_choice == ToolChoice::None) {
        tools_override = &kEmptyTools;
    } else if (req.tool_choice == ToolChoice::Function &&
               !req.tool_choice_function_name.empty()) {
        for (const auto& tool : req.tools) {
            if (tool.name == req.tool_choice_function_name) {
                filtered_tools.push_back(tool);
            }
        }
        tools_override = &filtered_tools;
    }

    ChatTemplateOptions resolved_options;
    resolved_options.enable_thinking = req.template_options.enable_thinking;
    resolved_options.reasoning_effort = req.template_options.reasoning_effort;
    resolved_options.preserve_thinking = req.template_options.preserve_thinking;
    resolved_options.auto_disable_thinking_with_tools = req.template_options.auto_disable_thinking_with_tools;
    resolved_options.max_tool_arg_chars = req.template_options.max_tool_arg_chars;
    resolved_options.max_tool_response_chars = req.template_options.max_tool_response_chars;

    if (req.generation_config.thinking_budget_tokens == 0) {
        resolved_options.enable_thinking = false;
    }

    if (!resolved_options.enable_thinking.has_value() &&
        input.family == ModelFamily::Qwen35Hybrid) {
        resolved_options.enable_thinking = !input.is_qwen35_0p8b;
    }

    std::string owned_source;
    std::string_view source_view;
    std::string name;
    if (!req.template_options.template_override_text.empty()) {
        source_view = req.template_options.template_override_text;
        name = "request-override";
    } else if (!req.template_options.template_override_path.empty()) {
        owned_source = read_file_text(req.template_options.template_override_path);
        source_view = owned_source;
        name = req.template_options.template_override_path;
    } else {
        const std::string env_template = input.environment_template_text
            ? *input.environment_template_text : aila::env::read_string("AILA_CHAT_TEMPLATE", "");
        const std::string env_path = input.environment_template_path
            ? *input.environment_template_path : aila::env::read_string("AILA_CHAT_TEMPLATE_PATH", "");
        if (!env_template.empty()) {
            owned_source = env_template;
            source_view = owned_source;
            name = "AILA_CHAT_TEMPLATE";
        } else if (!env_path.empty()) {
            owned_source = read_file_text(env_path);
            source_view = owned_source;
            name = env_path;
        } else if (input.family == ModelFamily::Qwen35Hybrid) {
            source_view = qwen35_fixed_chat_template();
            name = "qwen35-fixed-v20";
        } else if (input.family == ModelFamily::DiffusionGemma) {
            source_view = diffusion_gemma_text_chat_template();
            name = "diffusion-gemma-text";
        } else if (input.family == ModelFamily::MistralLarge5 && input.tokenizer_chat_template.empty()) {
            source_view = mistral_tekken_v15_chat_template();
            name = "mistral-tekken-v15";
        } else if (!input.tokenizer_chat_template.empty()) {
            source_view = input.tokenizer_chat_template;
            name = "tokenizer_config";
        } else {
            if (input.family == ModelFamily::MuseGlimmer) {
                set_error(error_message,
                    "Muse Glimmer requires the checkpoint chat_template (ATEM markup); "
                    "the ChatML/tool fallback is incompatible with it");
                return false;
            }
            source_view = chatml_fallback_template();
            name = "chatml-fallback";
        }
    }

    if (source_view.empty()) {
        set_error(error_message, "selected chat template is empty");
        return false;
    }

    if (resolved_options.reasoning_effort.has_value()) {
        const std::string req_effort = to_lower_ascii(*resolved_options.reasoning_effort);
        if (req_effort.empty()) {
            resolved_options.reasoning_effort.reset();
        } else if (req_effort == "off" || req_effort == "none") {
            resolved_options.enable_thinking = false;
            resolved_options.reasoning_effort.reset();
        } else if (resolved_options.enable_thinking.has_value() &&
                   !*resolved_options.enable_thinking &&
                   source_view.find("enable_thinking") != std::string_view::npos) {
            // Thinking is explicitly disabled (e.g. enable_thinking=false or thinking_budget=0);
            // drop the effort level so strict templates (e.g. Qwen4) do not raise a conflict error.
            // Templates without an enable_thinking gate (e.g. Muse Glimmer ATEM) keep the
            // requested effort level instead of silently dropping it.
            resolved_options.reasoning_effort.reset();
        } else {
            const auto caps = inspect_reasoning_effort_capabilities_view(source_view);
            resolved_options.reasoning_effort =
                resolve_template_reasoning_effort(caps, req_effort);
        }
    }

    ChatTemplateRenderInput render_input;
    render_input.template_source_view = source_view;
    render_input.request = &req;
    render_input.add_generation_prompt = add_generation_prompt;
    render_input.bos_token = input.bos_token;
    render_input.eos_token = input.eos_token;
    render_input.template_options_override = &resolved_options;
    render_input.tools_override = tools_override;

    ChatTemplateRenderOutput render_output;
    ChatTemplateEngine engine;
    if (!engine.render(render_input, render_output, error_message)) {
        return false;
    }

    output.text = std::move(render_output.text);
    output.template_name = std::move(name);
    output.has_generation_prompt_guard = render_output.has_generation_prompt_guard;
    return true;
}

RecurrentPrefillAnchorResult resolve_recurrent_prefill_anchor(
    const ChatFormatter& formatter,
    const ChatFormatInput& format_input,
    const ChatFormatTextResult& rendered,
    const std::vector<int>& full_ids,
    int im_start_id,
    const std::function<std::vector<int>(const std::string&)>& encode_fn,
    std::string* fallback_error) {
    RecurrentPrefillAnchorResult result;
    if (fallback_error) {
        fallback_error->clear();
    }
    if (rendered.text.empty() || full_ids.empty() || !encode_fn) {
        return result;
    }

    if (rendered.has_generation_prompt_guard && im_start_id >= 0) {
        const std::string_view suffix = match_recognized_generation_suffix(rendered.text);
        if (!suffix.empty()) {
            const std::vector<int> suffix_ids = encode_fn(std::string(suffix));
            if (!suffix_ids.empty() &&
                suffix_ids.size() < full_ids.size() &&
                suffix_ids.front() == im_start_id &&
                std::equal(suffix_ids.begin(), suffix_ids.end(),
                           full_ids.end() - static_cast<std::ptrdiff_t>(suffix_ids.size()))) {
                const size_t stable_len = full_ids.size() - suffix_ids.size();
                result.used_single_pass = true;
                if (suffix == "<|im_start|>assistant\n") {
                    result.anchor = stable_len;
                } else {
                    result.anchor = advance_anchor_over_assistant_header(
                        stable_len, full_ids, im_start_id, encode_fn);
                }
                return result;
            }
        }
    }

    // Fallback for custom templates that do not expose a recognized generation-prompt
    // suffix boundary (or when tokenization crosses the suffix boundary).
    ChatFormatTextResult stable_rendered;
    if (formatter.render_text(format_input, false, stable_rendered, fallback_error)) {
        const std::vector<int> stable_ids = encode_fn(stable_rendered.text);
        if (!stable_ids.empty() && stable_ids.size() < full_ids.size() &&
            std::equal(stable_ids.begin(), stable_ids.end(), full_ids.begin())) {
            result.anchor = advance_anchor_over_assistant_header(
                stable_ids.size(), full_ids, im_start_id, encode_fn);
        }
    }
    return result;
}

} // namespace aila::chat
