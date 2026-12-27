#include "chat/AssistantOutputParser.hpp"

#include "simdjson.h"

#include <cctype>
#include <string>
#include <utility>
#include <vector>

namespace aila::chat {
namespace {

std::string trim(const std::string& value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }

    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }

    return value.substr(begin, end - begin);
}

std::string escape_json_string_impl(std::string_view value) {
    std::string escaped;
    escaped.reserve(value.size() + 2);
    for (char c : value) {
        switch (c) {
        case '\\':
            escaped += "\\\\";
            break;
        case '"':
            escaped += "\\\"";
            break;
        case '\b':
            escaped += "\\b";
            break;
        case '\f':
            escaped += "\\f";
            break;
        case '\n':
            escaped += "\\n";
            break;
        case '\r':
            escaped += "\\r";
            break;
        case '\t':
            escaped += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                constexpr char hex[] = "0123456789abcdef";
                escaped += "\\u00";
                escaped += hex[(static_cast<unsigned char>(c) >> 4) & 0xf];
                escaped += hex[static_cast<unsigned char>(c) & 0xf];
            } else {
                escaped += c;
            }
            break;
        }
    }
    return escaped;
}

bool is_json_number(const std::string& value) {
    if (value.empty()) {
        return false;
    }
    size_t i = 0;
    if (value[i] == '-') {
        ++i;
        if (i >= value.size()) {
            return false;
        }
    }
    if (value[i] == '0') {
        ++i;
    } else if (value[i] >= '1' && value[i] <= '9') {
        while (i < value.size() && value[i] >= '0' && value[i] <= '9') {
            ++i;
        }
    } else {
        return false;
    }
    if (i < value.size() && value[i] == '.') {
        ++i;
        if (i >= value.size() || value[i] < '0' || value[i] > '9') {
            return false;
        }
        while (i < value.size() && value[i] >= '0' && value[i] <= '9') {
            ++i;
        }
    }
    if (i < value.size() && (value[i] == 'e' || value[i] == 'E')) {
        ++i;
        if (i < value.size() && (value[i] == '+' || value[i] == '-')) {
            ++i;
        }
        if (i >= value.size() || value[i] < '0' || value[i] > '9') {
            return false;
        }
        while (i < value.size() && value[i] >= '0' && value[i] <= '9') {
            ++i;
        }
    }
    return i == value.size();
}

std::string strip_xml_parameter_bookend_newlines_impl(std::string_view value) {
    size_t begin = 0;
    size_t end = value.size();
    if (begin < end && value[begin] == '\r') {
        if (begin + 1 < end && value[begin + 1] == '\n') {
            begin += 2;
        } else {
            ++begin;
        }
    } else if (begin < end && value[begin] == '\n') {
        ++begin;
    }
    if (end > begin && value[end - 1] == '\n') {
        --end;
        if (end > begin && value[end - 1] == '\r') {
            --end;
        }
    } else if (end > begin && value[end - 1] == '\r') {
        --end;
    }
    return std::string(value.substr(begin, end - begin));
}

bool is_raw_json_value(const std::string& value) {
    if (value.empty()) {
        return false;
    }

    const char first = value.front();
    const char last = value.back();
    const bool candidate =
        (first == '{' && last == '}') ||
        (first == '[' && last == ']') ||
        (first == '"' && last == '"') ||
        value == "true" ||
        value == "false" ||
        value == "null" ||
        is_json_number(value);
    if (!candidate) {
        return false;
    }

    simdjson::dom::parser parser;
    simdjson::dom::element parsed;
    return parser.parse(value).get(parsed) == simdjson::SUCCESS;
}

std::string json_argument_value(std::string_view value, bool force_string) {
    const std::string unwrapped = strip_xml_parameter_bookend_newlines_impl(value);
    if (!force_string && is_raw_json_value(unwrapped)) {
        return unwrapped;
    }
    return "\"" + escape_json_string_impl(unwrapped) + "\"";
}

std::string build_arguments_json(const std::vector<std::pair<std::string, std::string>>& parameters,
                                 const std::unordered_set<std::string>& string_param_names) {
    std::string json = "{";
    for (size_t i = 0; i < parameters.size(); ++i) {
        if (i != 0) {
            json += ",";
        }
        const std::string param_name = trim(parameters[i].first);
        const bool force_string = string_param_names.count(param_name) > 0;
        json += "\"";
        json += escape_json_string_impl(param_name);
        json += "\":";
        json += json_argument_value(parameters[i].second, force_string);
    }
    json += "}";
    return json;
}

std::vector<std::pair<std::string, std::string>> parse_xml_like_attributes(const std::string& value) {
    std::vector<std::pair<std::string, std::string>> attributes;
    size_t pos = 0;
    while (pos < value.size()) {
        while (pos < value.size() && std::isspace(static_cast<unsigned char>(value[pos]))) {
            ++pos;
        }
        if (pos >= value.size()) {
            break;
        }

        const size_t name_begin = pos;
        while (pos < value.size() &&
               (std::isalnum(static_cast<unsigned char>(value[pos])) ||
                value[pos] == '_' ||
                value[pos] == '-' ||
                value[pos] == '.')) {
            ++pos;
        }
        if (pos == name_begin) {
            return {};
        }

        std::string name = value.substr(name_begin, pos - name_begin);
        while (pos < value.size() && std::isspace(static_cast<unsigned char>(value[pos]))) {
            ++pos;
        }
        if (pos >= value.size() || value[pos] != '=') {
            return {};
        }
        ++pos;
        while (pos < value.size() && std::isspace(static_cast<unsigned char>(value[pos]))) {
            ++pos;
        }
        if (pos >= value.size()) {
            return {};
        }

        std::string attr_value;
        const char quote = value[pos];
        if (quote == '"' || quote == '\'') {
            ++pos;
            const size_t value_begin = pos;
            const size_t value_end = value.find(quote, value_begin);
            if (value_end == std::string::npos) {
                return {};
            }
            attr_value = value.substr(value_begin, value_end - value_begin);
            pos = value_end + 1;
        } else {
            const size_t value_begin = pos;
            while (pos < value.size() && !std::isspace(static_cast<unsigned char>(value[pos]))) {
                ++pos;
            }
            attr_value = value.substr(value_begin, pos - value_begin);
        }

        attributes.emplace_back(std::move(name), std::move(attr_value));
    }
    return attributes;
}

std::string extract_muse_glimmer_segments(const std::string& raw_text, std::string& reasoning_content) {
    static constexpr std::string_view kMsgTag = "<|message|>";
    static constexpr std::string_view kStartTag = "<|start|>";
    static constexpr std::string_view kEomTag = "<|eom|>";
    if (raw_text.find(kMsgTag) == std::string::npos) {
        return raw_text;
    }

    std::string content;
    size_t pos = 0;
    while (pos < raw_text.size()) {
        const size_t msg_pos = raw_text.find(kMsgTag, pos);
        if (msg_pos == std::string::npos) {
            std::string tail = raw_text.substr(pos);
            // Strip any stray trailing control markers
            for (std::string_view tok : {kEomTag, kStartTag}) {
                size_t p = 0;
                while ((p = tail.find(tok, p)) != std::string::npos) {
                    tail.erase(p, tok.size());
                }
            }
            content += tail;
            break;
        }

        // Parse header before <|message|>: e.g. " to=self", "<|start|>assistant to=user", etc.
        std::string header = raw_text.substr(pos, msg_pos - pos);
        std::string recipient;
        const size_t to_pos = header.rfind("to=");
        if (to_pos != std::string::npos) {
            size_t r_end = to_pos + 3;
            while (r_end < header.size() && !std::isspace(static_cast<unsigned char>(header[r_end]))) {
                ++r_end;
            }
            recipient = header.substr(to_pos + 3, r_end - (to_pos + 3));
        }

        const size_t body_start = msg_pos + kMsgTag.size();
        const size_t next_eom = raw_text.find(kEomTag, body_start);
        const size_t next_start = raw_text.find(kStartTag, body_start);
        size_t body_end = raw_text.size();
        size_t next_pos = raw_text.size();
        if (next_eom != std::string::npos && (next_start == std::string::npos || next_eom < next_start)) {
            body_end = next_eom;
            next_pos = next_eom + kEomTag.size();
        } else if (next_start != std::string::npos) {
            body_end = next_start;
            next_pos = next_start;
        }

        std::string body = raw_text.substr(body_start, body_end - body_start);
        if (recipient == "self") {
            const std::string t = trim(body);
            if (!t.empty()) {
                if (!reasoning_content.empty()) reasoning_content += "\n";
                reasoning_content += t;
            }
        } else {
            if (!content.empty() && !body.empty()) content += "\n";
            content += body;
        }
        pos = next_pos;
    }
    return content;
}

std::string extract_thinking(const std::string& raw_text, std::string& reasoning_content) {
    const std::string pre = extract_muse_glimmer_segments(raw_text, reasoning_content);
    std::string content;
    size_t pos = 0;
    while (pos < pre.size()) {
        const size_t q_begin = pre.find("<think>", pos);
        const size_t m_begin = pre.find("[THINK]", pos);
        size_t begin = std::string::npos;
        std::string_view open_tag;
        std::string_view close_tag;
        if (q_begin != std::string::npos && (m_begin == std::string::npos || q_begin < m_begin)) {
            begin = q_begin;
            open_tag = "<think>";
            close_tag = "</think>";
        } else if (m_begin != std::string::npos) {
            begin = m_begin;
            open_tag = "[THINK]";
            close_tag = "[/THINK]";
        }
        if (begin == std::string::npos) {
            content += pre.substr(pos);
            break;
        }

        const size_t inner_begin = begin + open_tag.size();
        const size_t end = pre.find(close_tag, inner_begin);
        if (end == std::string::npos) {
            content += pre.substr(pos);
            break;
        }

        content += pre.substr(pos, begin - pos);
        if (!reasoning_content.empty()) {
            reasoning_content += "\n";
        }
        reasoning_content += trim(pre.substr(inner_begin, end - inner_begin));
        pos = end + close_tag.size();
    }
    return content;
}

bool find_first_think_close(const std::string& content, size_t& pos, std::string& tag) {
    const std::string close_tags[] = {
        "</think>",
        "</thinking>",
        "</think >",
        "[/THINK]",
    };

    pos = std::string::npos;
    tag.clear();
    for (const auto& candidate : close_tags) {
        const size_t found = content.find(candidate);
        if (found != std::string::npos && (pos == std::string::npos || found < pos)) {
            pos = found;
            tag = candidate;
        }
    }
    return pos != std::string::npos;
}

std::string recover_orphan_think_close(std::string content, std::string& reasoning_content) {
    size_t close_pos = std::string::npos;
    std::string close_tag;
    if (!find_first_think_close(content, close_pos, close_tag)) {
        return content;
    }

    const std::string before = trim(content.substr(0, close_pos));
    const std::string after = trim(content.substr(close_pos + close_tag.size()));
    if (after.empty()) {
        return content;
    }
    if (before.empty() || before == after) {
        return after;
    }

    if (!reasoning_content.empty()) {
        reasoning_content += "\n";
    }
    reasoning_content += before;
    return after;
}

bool parse_tool_call_block(const std::string& block,
                           ChatToolCall& tool_call,
                           const std::unordered_set<std::string>& string_param_names) {
    const size_t function_begin = block.find("<function=");
    if (function_begin == std::string::npos) {
        return false;
    }

    const size_t name_begin = function_begin + std::string("<function=").size();
    const size_t open_end = block.find('>', name_begin);
    if (open_end == std::string::npos) {
        return false;
    }

    const std::string function_name = trim(block.substr(name_begin, open_end - name_begin));
    if (function_name.empty()) {
        return false;
    }

    const size_t function_close = block.find("</function>", open_end + 1);
    if (function_close == std::string::npos) {
        return false;
    }

    const std::string body = block.substr(open_end + 1, function_close - open_end - 1);
    std::vector<std::pair<std::string, std::string>> parameters;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t parameter_begin = body.find("<parameter=", pos);
        if (parameter_begin == std::string::npos) {
            if (!trim(body.substr(pos)).empty()) {
                return false;
            }
            break;
        }

        if (!trim(body.substr(pos, parameter_begin - pos)).empty()) {
            return false;
        }

        const size_t parameter_name_begin = parameter_begin + std::string("<parameter=").size();
        const size_t parameter_open_end = body.find('>', parameter_name_begin);
        if (parameter_open_end == std::string::npos) {
            return false;
        }

        const std::string parameter_name =
            trim(body.substr(parameter_name_begin, parameter_open_end - parameter_name_begin));
        const size_t parameter_close = body.find("</parameter>", parameter_open_end + 1);
        if (parameter_name.empty() || parameter_close == std::string::npos) {
            return false;
        }

        parameters.emplace_back(parameter_name, body.substr(parameter_open_end + 1, parameter_close - parameter_open_end - 1));
        pos = parameter_close + std::string("</parameter>").size();
    }

    tool_call.type = "function";
    tool_call.function.name = function_name;
    tool_call.function.arguments_json = build_arguments_json(parameters, string_param_names);
    return true;
}

bool parse_named_xml_tool_call_block(const std::string& block,
                                     ChatToolCall& tool_call,
                                     const std::unordered_set<std::string>& string_param_names) {
    std::string text = trim(block);
    if (text.empty() || text[0] != '<' || text.rfind("</", 0) == 0 || text.rfind("<function=", 0) == 0) {
        return false;
    }

    const size_t open_end = text.find('>');
    if (open_end == std::string::npos) {
        return false;
    }

    std::string header = trim(text.substr(1, open_end - 1));
    bool self_closing = false;
    if (!header.empty() && header.back() == '/') {
        self_closing = true;
        header.pop_back();
        header = trim(header);
    }

    size_t name_end = 0;
    while (name_end < header.size() &&
           (std::isalnum(static_cast<unsigned char>(header[name_end])) ||
            header[name_end] == '_' ||
            header[name_end] == '-' ||
            header[name_end] == '.')) {
        ++name_end;
    }
    if (name_end == 0) {
        return false;
    }

    const std::string function_name = header.substr(0, name_end);
    const std::string attr_text = trim(header.substr(name_end));
    std::vector<std::pair<std::string, std::string>> parameters =
        parse_xml_like_attributes(attr_text);
    if (!attr_text.empty() && parameters.empty()) {
        return false;
    }

    if (!self_closing) {
        const std::string close_tag = "</" + function_name + ">";
        const size_t close_pos = text.find(close_tag, open_end + 1);
        if (close_pos == std::string::npos) {
            return false;
        }
        const std::string body = trim(text.substr(open_end + 1, close_pos - open_end - 1));
        const std::string suffix = trim(text.substr(close_pos + close_tag.size()));
        if (!body.empty() || !suffix.empty()) {
            return false;
        }
    }

    tool_call.type = "function";
    tool_call.function.name = function_name;
    tool_call.function.arguments_json = build_arguments_json(parameters, string_param_names);
    return true;
}

std::string extract_tool_calls(
    const std::string& content,
    std::vector<ChatToolCall>& tool_calls,
    std::vector<std::string>& warnings) {
    std::string remaining;
    size_t pos = 0;
    while (pos < content.size()) {
        const size_t tc_begin = content.find("<tool_call>", pos);
        const size_t atem_begin = content.find("<atem:function_calls>", pos);
        size_t begin = std::string::npos;
        std::string open_tc;
        std::string close_tc;
        if (tc_begin != std::string::npos && (atem_begin == std::string::npos || tc_begin < atem_begin)) {
            begin = tc_begin;
            open_tc = "<tool_call>";
            close_tc = "</tool_call>";
        } else if (atem_begin != std::string::npos) {
            begin = atem_begin;
            open_tc = "<atem:function_calls>";
            close_tc = "</atem:function_calls>";
        }
        if (begin == std::string::npos) {
            remaining += content.substr(pos);
            break;
        }

        const size_t inner_begin = begin + open_tc.size();
        const size_t end = content.find(close_tc, inner_begin);
        if (end == std::string::npos) {
            remaining += content.substr(pos, begin - pos);
            ChatToolCall tool_call;
            const std::string block = content.substr(inner_begin);
            if (parse_tool_call_content(block, tool_call)) {
                tool_call.id = "call_" + std::to_string(tool_calls.size());
                tool_calls.push_back(std::move(tool_call));
                warnings.emplace_back("Recovered tool_call block: missing closing </tool_call>");
            } else {
                remaining += content.substr(begin);
                warnings.emplace_back("Malformed tool_call block: missing closing tag");
            }
            break;
        }

        remaining += content.substr(pos, begin - pos);
        const size_t block_end = end + close_tc.size();
        const std::string block = content.substr(inner_begin, end - inner_begin);

        ChatToolCall tool_call;
        if (parse_tool_call_content(block, tool_call)) {
            tool_call.id = "call_" + std::to_string(tool_calls.size());
            tool_calls.push_back(std::move(tool_call));
        } else {
            warnings.emplace_back("Malformed tool_call block: leaving raw text in content");
            remaining += content.substr(begin, block_end - begin);
        }

        pos = block_end;
    }

    return remaining;
}

std::string strip_leading_think_close_artifacts(std::string content) {
    content = trim(content);
    const std::string close_tags[] = {
        "</think>",
        "</thinking>",
        "</think >",
        "[/THINK]",
    };

    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto& tag : close_tags) {
            if (content.rfind(tag, 0) == 0) {
                content.erase(0, tag.size());
                content = trim(content);
                changed = true;
                break;
            }
        }
    }
    return content;
}

} // namespace

std::string escape_json_string(std::string_view value) {
    return escape_json_string_impl(value);
}

std::string strip_xml_parameter_bookend_newlines(std::string_view value) {
    return strip_xml_parameter_bookend_newlines_impl(value);
}

std::string format_xml_parameter_json_value(std::string_view value, bool force_string) {
    return json_argument_value(value, force_string);
}

bool parse_tool_call_content(const std::string& content, ChatToolCall& tool_call) {
    static const std::unordered_set<std::string> kEmpty;
    return parse_tool_call_content(content, tool_call, kEmpty);
}

bool parse_atem_tool_call_block(const std::string& block,
                                ChatToolCall& tool_call,
                                const std::unordered_set<std::string>& string_param_names) {
    const size_t inv_begin = block.find("<atem:invoke");
    if (inv_begin == std::string::npos) return false;
    const size_t inv_tag_end = block.find('>', inv_begin);
    if (inv_tag_end == std::string::npos) return false;
    const auto attrs = parse_xml_like_attributes(block.substr(inv_begin + 12, inv_tag_end - (inv_begin + 12)));
    std::string fn_name;
    for (const auto& kv : attrs) {
        if (kv.first == "name") { fn_name = trim(kv.second); break; }
    }
    if (fn_name.empty()) return false;
    const size_t inv_close = block.find("</atem:invoke>", inv_tag_end + 1);
    const std::string body = (inv_close != std::string::npos)
        ? block.substr(inv_tag_end + 1, inv_close - (inv_tag_end + 1))
        : block.substr(inv_tag_end + 1);

    std::string args_json = "{";
    bool first = true;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t p_open = body.find("<atem:parameter", pos);
        if (p_open == std::string::npos) break;
        const size_t p_tag_end = body.find('>', p_open);
        if (p_tag_end == std::string::npos) break;
        const auto p_attrs = parse_xml_like_attributes(body.substr(p_open + 15, p_tag_end - (p_open + 15)));
        std::string p_name;
        for (const auto& kv : p_attrs) {
            if (kv.first == "name") { p_name = trim(kv.second); break; }
        }
        const size_t p_close = body.find("</atem:parameter>", p_tag_end + 1);
        if (p_close == std::string::npos) break;
        const std::string raw_val = body.substr(p_tag_end + 1, p_close - (p_tag_end + 1));
        if (!p_name.empty()) {
            if (!first) args_json += ",";
            first = false;
            const bool force_str = string_param_names.count(p_name) > 0;
            args_json += "\"" + escape_json_string_impl(p_name) + "\":" + json_argument_value(raw_val, force_str);
        }
        pos = p_close + 17;
    }
    args_json += "}";
    tool_call.function.name = std::move(fn_name);
    tool_call.function.arguments_json = std::move(args_json);
    return true;
}

bool parse_tool_call_content(const std::string& content,
                             ChatToolCall& tool_call,
                             const std::unordered_set<std::string>& string_param_names) {
    tool_call = ChatToolCall{};
    return parse_tool_call_block(content, tool_call, string_param_names) ||
           parse_named_xml_tool_call_block(content, tool_call, string_param_names) ||
           parse_atem_tool_call_block(content, tool_call, string_param_names);
}

AssistantChatResult parse_assistant_output(const std::string& raw_text) {
    AssistantChatResult result;
    result.raw_text = raw_text;

    std::string without_thinking = extract_thinking(raw_text, result.reasoning_content);
    without_thinking = recover_orphan_think_close(std::move(without_thinking), result.reasoning_content);
    result.content = strip_leading_think_close_artifacts(
        extract_tool_calls(without_thinking, result.tool_calls, result.warnings));
    return result;
}

std::string strip_thinking_blocks(const std::string& raw_text) {
    std::string reasoning;
    std::string without_thinking = extract_thinking(raw_text, reasoning);
    without_thinking = recover_orphan_think_close(std::move(without_thinking), reasoning);
    return strip_leading_think_close_artifacts(without_thinking);
}

} // namespace aila::chat
