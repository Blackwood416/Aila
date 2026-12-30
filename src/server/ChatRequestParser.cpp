#include "server/ChatCodec.hpp"

#include "server/ChatCodecInternal.hpp"
#include "server/ServerJson.hpp"

#include "base/EnvUtils.hpp"
#include "chat/BuiltinTemplates.hpp"
#include "chat/ChatFormatter.hpp"
#include "chat/ChatJson.hpp"
#include "utils/Tokenizer.hpp"

#include <json/json.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace aila::server {
namespace {
namespace wire = ipc::v2;
using namespace chat_detail;

uint32_t EffectiveMaxVisionImages(const ChatSettings& settings) noexcept {
    if (settings.maxVisionImages == 0) return wire::kLegacyMaxVisionImages;
    return std::min<uint32_t>(settings.maxVisionImages, wire::kMaxVisionImages);
}

constexpr size_t kMaxRecordedIgnoredFields = 24;

void RecordIgnoredField(std::vector<std::string>& ignored, const std::string& name) {
    if (name.empty() || ignored.size() >= kMaxRecordedIgnoredFields) return;
    if (std::find(ignored.begin(), ignored.end(), name) == ignored.end()) {
        ignored.push_back(name);
    }
}

void RecordUnknownFields(const Json::Value& object, std::initializer_list<std::string_view> known,
                         const std::string& prefix, std::vector<std::string>& ignored) {
    if (!object.isObject()) Invalid(prefix, "Expected a JSON object");
    for (const auto& name : object.getMemberNames()) {
        if (std::find(known.begin(), known.end(), name) == known.end()) {
            const auto parameter = prefix.empty() ? name : prefix + "." + name;
            RecordIgnoredField(ignored, parameter);
        }
    }
}

bool Boolean(const Json::Value& value, const std::string& param) {
    if (!value.isBool()) Invalid(param, "Expected a boolean");
    return value.asBool();
}

uint64_t Unsigned(const Json::Value& value, const std::string& param, uint64_t maximum, bool zero = true) {
    if ((value.type() != Json::intValue && value.type() != Json::uintValue) || !value.isUInt64()) {
        Invalid(param, "Expected an unsigned integer without a fractional part");
    }
    const auto number = value.asUInt64();
    if ((!zero && number == 0) || number > maximum) Invalid(param, "Integer is outside the supported range");
    return number;
}

double Number(const Json::Value& value, const std::string& param) {
    if (!value.isNumeric() || value.isBool()) Invalid(param, "Expected a finite number");
    const double number = value.asDouble();
    if (!std::isfinite(number) || std::abs(number) > static_cast<double>((std::numeric_limits<float>::max)())) {
        Invalid(param, "Number cannot be represented by the inference engine");
    }
    return number;
}

std::vector<std::string> ValidateTools(const Json::Value& root, std::vector<std::string>& ignored) {
    std::unordered_set<std::string> names;
    if (root.isMember("tools") && !root["tools"].isNull()) {
        const auto& tools = root["tools"];
        if (!tools.isArray() || tools.size() > kMaxTools) Invalid("tools", "Expected at most 512 function tools");
        for (Json::ArrayIndex index = 0; index < tools.size(); ++index) {
            const auto& tool = tools[index];
            const auto prefix = "tools[" + std::to_string(index) + "]";
            RecordUnknownFields(tool, {"type", "function"}, prefix, ignored);
            if (String(tool["type"], prefix + ".type") != "function") Invalid(prefix + ".type", "Only function tools are supported");
            const auto& function = tool["function"];
            const auto fn = prefix + ".function";
            RecordUnknownFields(function, {"name", "description", "parameters", "strict"}, fn, ignored);
            if (!names.insert(Identifier(function["name"], fn + ".name")).second) Invalid(fn + ".name", "Tool names must be unique");
            if (function.isMember("description") && !function["description"].isNull()) {
                String(function["description"], fn + ".description", true, kMaxToolDescriptionBytes);
            }
            if (function.isMember("parameters") && (!function["parameters"].isObject() ||
                EstimateCompactJsonBytes(function["parameters"], kMaxToolArgumentBytes) > kMaxToolArgumentBytes)) {
                Invalid(fn + ".parameters", "Function parameters must be a JSON object of at most 4 MiB");
            }
            if (function.isMember("strict") && !function["strict"].isNull()) {
                (void)Boolean(function["strict"], fn + ".strict");
            }
        }
    }
    if (!root.isMember("tool_choice") || root["tool_choice"].isNull()) return {};
    const auto& choice = root["tool_choice"];
    if (choice.isString()) {
        const auto text = choice.asString();
        if (text != "auto" && text != "none" && text != "required") Invalid("tool_choice", "Expected auto, none, required, or a tool choice object");
        if (text == "required" && names.empty()) Invalid("tool_choice", "A required call needs at least one declared tool");
        return {};
    }
    if (!choice.isObject()) Invalid("tool_choice", "Expected auto, none, required, or a tool choice object");
    const auto type = String(choice["type"], "tool_choice.type");
    if (type == "function") {
        RecordUnknownFields(choice, {"type", "function"}, "tool_choice", ignored);
        RecordUnknownFields(choice["function"], {"name"}, "tool_choice.function", ignored);
        const auto name = Identifier(choice["function"]["name"], "tool_choice.function.name");
        if (!names.count(name)) Invalid("tool_choice.function.name", "The chosen function must be declared in tools");
        return {};
    }
    if (type == "allowed_tools") {
        RecordUnknownFields(choice, {"type", "allowed_tools"}, "tool_choice", ignored);
        const auto& allowed = choice["allowed_tools"];
        RecordUnknownFields(allowed, {"mode", "tools"}, "tool_choice.allowed_tools", ignored);
        const auto mode = String(allowed["mode"], "tool_choice.allowed_tools.mode", false, 16);
        if (mode != "auto" && mode != "required") {
            Invalid("tool_choice.allowed_tools.mode", "Expected auto or required");
        }
        const auto& allowedArr = allowed["tools"];
        if (!allowedArr.isArray() || allowedArr.empty() || allowedArr.size() > kMaxTools) {
            Invalid("tool_choice.allowed_tools.tools", "Expected between 1 and 512 allowed tools");
        }
        std::vector<std::string> allowedNames;
        std::unordered_set<std::string> seen;
        for (Json::ArrayIndex index = 0; index < allowedArr.size(); ++index) {
            const auto path = "tool_choice.allowed_tools.tools[" + std::to_string(index) + "]";
            const auto& entry = allowedArr[index];
            RecordUnknownFields(entry, {"type", "function"}, path, ignored);
            if (String(entry["type"], path + ".type") != "function") {
                Invalid(path + ".type", "Only function tools are supported");
            }
            RecordUnknownFields(entry["function"], {"name"}, path + ".function", ignored);
            const auto name = Identifier(entry["function"]["name"], path + ".function.name");
            if (!names.count(name)) {
                Invalid(path + ".function.name", "Every allowed tool must be declared in tools");
            }
            if (seen.insert(name).second) {
                allowedNames.push_back(name);
            }
        }
        return allowedNames;
    }
    Invalid("tool_choice.type", "Only function and allowed_tools choices are supported");
}

ChatVisionImage DecodeImageDataUri(std::string_view uri, const std::string& param) {
    constexpr std::string_view kPrefix = "data:image/";
    if (uri.size() <= kPrefix.size() || uri.compare(0, kPrefix.size(), kPrefix) != 0) {
        Invalid(param, "Only data:image/...;base64,... image URIs are supported");
    }
    const size_t comma = uri.find(',', kPrefix.size());
    if (comma == std::string_view::npos) {
        Invalid(param, "Malformed image data URI (missing comma separator)");
    }
    const std::string_view meta = uri.substr(kPrefix.size(), comma - kPrefix.size());
    const size_t semi = meta.find(';');
    if (semi == std::string_view::npos) {
        Invalid(param, "Image data URI must specify ;base64");
    }
    std::string subtype(meta.substr(0, semi));
    for (char& ch : subtype) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
    }
    std::string_view rest = meta.substr(semi + 1);
    bool hasBase64 = false;
    while (!rest.empty()) {
        const size_t nextSemi = rest.find(';');
        std::string_view token = nextSemi == std::string_view::npos ? rest : rest.substr(0, nextSemi);
        std::string lowerToken(token);
        for (char& ch : lowerToken) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
        }
        if (lowerToken == "base64") hasBase64 = true;
        if (nextSemi == std::string_view::npos) break;
        rest.remove_prefix(nextSemi + 1);
    }
    if (!hasBase64) {
        Invalid(param, "Image data URI must use base64 encoding");
    }
    std::string ext;
    if (subtype == "jpeg" || subtype == "jpg") ext = ".jpg";
    else if (subtype == "png") ext = ".png";
    else if (subtype == "webp") ext = ".webp";
    else if (subtype == "bmp") ext = ".bmp";
    else if (subtype == "gif") ext = ".gif";
    else Invalid(param, "Unsupported image MIME subtype (supported: jpeg, png, webp, bmp, gif)");

    const std::string_view payload = uri.substr(comma + 1);
    std::string bytes;
    bytes.reserve((payload.size() / 4) * 3);
    int val = 0;
    int valb = -8;
    int padCount = 0;
    for (const unsigned char ch : payload) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch == '=') {
            ++padCount;
            if (padCount > 2) Invalid(param, "Invalid base64 padding in image data URI");
            continue;
        }
        if (padCount > 0) Invalid(param, "Unexpected characters after base64 padding in image data URI");
        int d = -1;
        if (ch >= 'A' && ch <= 'Z') d = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') d = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') d = ch - '0' + 52;
        else if (ch == '+') d = 62;
        else if (ch == '/') d = 63;
        else Invalid(param, "Invalid base64 character in image data URI");
        val = (val << 6) | d;
        valb += 6;
        if (valb >= 0) {
            if (bytes.size() >= kMaxSingleImageBytes) {
                throw ApiError(413, "image_too_large", "Decoded image exceeds the 16 MiB limit", param);
            }
            bytes.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    if (bytes.empty()) {
        Invalid(param, "Image data URI decoded to empty payload");
    }
    return {std::move(bytes), std::move(ext)};
}

struct ExtractedImages {
    std::vector<ChatVisionImage> images;
    size_t totalUriBytes = 0;
};

void ValidateImageUrlField(const Json::Value& imgField, std::string& uri, std::string& uriParam, std::vector<std::string>& ignored) {
    if (imgField.isString()) {
        uri = String(imgField, uriParam, false, kMaxVisionBodyBytes);
    } else if (imgField.isObject()) {
        RecordUnknownFields(imgField, {"url", "detail"}, uriParam, ignored);
        uri = String(imgField["url"], uriParam + ".url", false, kMaxVisionBodyBytes);
        if (imgField.isMember("detail")) {
            const auto detail = String(imgField["detail"], uriParam + ".detail", false, 16);
            if (detail != "auto" && detail != "low" && detail != "high") {
                Invalid(uriParam + ".detail", "detail must be auto, low, or high");
            }
        }
        uriParam += ".url";
    } else {
        Invalid(uriParam, "image_url must be a data URI string or {url} object");
    }
}

void ValidateMessages(const Json::Value& messages, bool allowVision, uint32_t maxVisionImages,
                      ExtractedImages& extracted, std::vector<std::string>& ignored) {
    if (!messages.isArray() || messages.empty() || messages.size() > kMaxMessages) {
        Invalid("messages", "Expected between 1 and 16384 text messages");
    }
    // Clients such as OpenCode can reuse short tool-call IDs (for example
    // "call_0") across separate turns. Because every pending call must receive
    // a tool result before the next non-tool message, pendingCalls is empty at
    // each assistant turn and enforces uniqueness within that message.
    std::unordered_map<std::string, std::string> pendingCalls;
    for (Json::ArrayIndex index = 0; index < messages.size(); ++index) {
        const auto& message = messages[index];
        const std::string prefix = "messages[" + std::to_string(index) + "]";
        RecordUnknownFields(message, {"role", "content", "name", "reasoning_content", "reasoning", "tool_calls", "tool_call_id"}, prefix, ignored);
        const auto role = String(message["role"], prefix + ".role", false, 16);
        if (role != "system" && role != "developer" && role != "user" && role != "assistant" && role != "tool") {
            throw ApiError(400, "unsupported_message_role", "Only system, developer, user, assistant and tool messages are supported", prefix + ".role");
        }
        if (role != "tool" && !pendingCalls.empty()) Invalid(prefix + ".role", "All pending tool calls require results before the next message");
        if (message.isMember("name") && !message["name"].isNull()) String(message["name"], prefix + ".name", false, 64);
        std::optional<std::string> reasoningContentValue;
        std::optional<std::string> reasoningAliasValue;
        if (message.isMember("reasoning_content")) {
            if (role != "assistant") Invalid(prefix + ".reasoning_content", "Only assistant messages may carry reasoning_content");
            if (!message["reasoning_content"].isNull()) {
                reasoningContentValue = String(message["reasoning_content"], prefix + ".reasoning_content");
            }
        }
        if (message.isMember("reasoning")) {
            if (role != "assistant") Invalid(prefix + ".reasoning", "Only assistant messages may carry reasoning");
            if (!message["reasoning"].isNull()) {
                if (message["reasoning"].isString()) {
                    reasoningAliasValue = String(message["reasoning"], prefix + ".reasoning");
                } else if (message["reasoning"].isObject()) {
                    if (message["reasoning"].isMember("text") && message["reasoning"]["text"].isString()) {
                        reasoningAliasValue = String(message["reasoning"]["text"], prefix + ".reasoning.text");
                    } else {
                        RecordIgnoredField(ignored, prefix + ".reasoning");
                    }
                } else {
                    Invalid(prefix + ".reasoning", "Expected a string, object, or null");
                }
            }
        }
        if (reasoningContentValue && reasoningAliasValue && *reasoningContentValue != *reasoningAliasValue) {
            Invalid(prefix + ".reasoning", "Conflicting reasoning and reasoning_content values");
        }
        if (role == "tool") {
            const auto id = ToolCallId(message["tool_call_id"], prefix + ".tool_call_id", kMaxToolCallIdBytes);
            const auto found = pendingCalls.find(id);
            if (found == pendingCalls.end()) Invalid(prefix + ".tool_call_id", "Tool result must match one pending assistant call");
            if (message.isMember("name") && !message["name"].isNull() && message["name"].asString() != found->second) {
                Invalid(prefix + ".name", "Tool result name differs from its call");
            }
            pendingCalls.erase(found);
        } else if (message.isMember("tool_call_id") && !message["tool_call_id"].isNull()) {
            Invalid(prefix + ".tool_call_id", "Only tool messages may carry tool_call_id");
        }
        const bool hasCalls = message.isMember("tool_calls") && !message["tool_calls"].isNull();
        if (hasCalls) {
            const auto parameter = prefix + ".tool_calls";
            const auto& calls = message["tool_calls"];
            if (role != "assistant" || !calls.isArray() || calls.empty() || calls.size() > kMaxTools) {
                Invalid(parameter, "Only assistant messages may carry between 1 and 512 function calls");
            }
            for (Json::ArrayIndex callIndex = 0; callIndex < calls.size(); ++callIndex) {
                const auto& call = calls[callIndex];
                const auto path = parameter + "[" + std::to_string(callIndex) + "]";
                RecordUnknownFields(call, {"id", "type", "function"}, path, ignored);
                const auto id = ToolCallId(call["id"], path + ".id", kMaxToolCallIdBytes);
                if (pendingCalls.find(id) != pendingCalls.end()) {
                    Invalid(path + ".id", "Tool call IDs must be unique within one assistant message");
                }
                if (String(call["type"], path + ".type") != "function") Invalid(path + ".type", "Only function calls are supported");
                RecordUnknownFields(call["function"], {"name", "arguments"}, path + ".function", ignored);
                const auto name = Identifier(call["function"]["name"], path + ".function.name");
                ToolArguments(call["function"]["arguments"], path + ".function.arguments");
                pendingCalls.emplace(id, name);
            }
        }
        const auto& content = message["content"];
        if (hasCalls && content.isNull()) continue;
        if (content.isString()) continue;
        if (!content.isArray() || content.empty() || content.size() > kMaxContentParts) {
            Invalid(prefix + ".content", "Message content must be text or an array of content parts");
        }
        for (Json::ArrayIndex partIndex = 0; partIndex < content.size(); ++partIndex) {
            const auto& part = content[partIndex];
            const auto parameter = prefix + ".content[" + std::to_string(partIndex) + "]";
            if (!part.isObject()) Invalid(parameter, "Expected a JSON object");
            const auto partType = String(part["type"], parameter + ".type", false, 32);
            if (!allowVision) {
                if (partType != "text" && partType != "input_text" && partType != "output_text") {
                    throw ApiError(400, "unsupported_content_type", "Only text content parts are supported", parameter + ".type");
                }
                RecordUnknownFields(part, {"type", "text"}, parameter, ignored);
                String(part["text"], parameter + ".text");
                continue;
            }
            if (partType == "text" || partType == "input_text" || partType == "output_text") {
                RecordUnknownFields(part, {"type", "text"}, parameter, ignored);
                String(part["text"], parameter + ".text");
            } else if (partType == "image_url" || partType == "image") {
                if (role != "user") {
                    Invalid(parameter, "Only user messages may contain image parts");
                }
                if (extracted.images.size() >= maxVisionImages) {
                    Invalid(parameter,
                            "At most " + std::to_string(maxVisionImages) +
                            " images are supported per chat request");
                }
                std::string uri;
                std::string uriParam = parameter + ".image_url";
                if (partType == "image_url") {
                    RecordUnknownFields(part, {"type", "image_url"}, parameter, ignored);
                    ValidateImageUrlField(part["image_url"], uri, uriParam, ignored);
                } else {
                    RecordUnknownFields(part, {"type", "image", "image_url"}, parameter, ignored);
                    if (part.isMember("image") && part["image"].isString()) {
                        uriParam = parameter + ".image";
                        uri = String(part["image"], uriParam, false, kMaxVisionBodyBytes);
                    } else if (part.isMember("image_url")) {
                        ValidateImageUrlField(part["image_url"], uri, uriParam, ignored);
                    } else {
                        Invalid(parameter, "image content part must provide image or image_url");
                    }
                }
                extracted.totalUriBytes += uri.size();
                extracted.images.push_back(DecodeImageDataUri(uri, uriParam));
            } else {
                throw ApiError(400, "unsupported_content_type",
                               "Only text and image_url/image content parts are supported", parameter + ".type");
            }
        }
    }
    if (!pendingCalls.empty()) Invalid("messages", "Tool history ends with unresolved assistant calls");
}

GenerationConfig GenerationConfigFor(const wire::GenerationOptions& wireOptions) {
    GenerationConfig result;
    result.max_new_tokens = static_cast<int>(wireOptions.maxNewTokens);
    result.do_sample = wireOptions.doSample;
    result.temperature = static_cast<float>(wireOptions.temperature);
    result.top_k = static_cast<int>(wireOptions.topK);
    result.top_p = static_cast<float>(wireOptions.topP);
    result.use_fixed_seed = wireOptions.useFixedSeed;
    result.sampling_seed = wireOptions.samplingSeed;
    result.repetition_penalty = static_cast<float>(wireOptions.repetitionPenalty);
    result.presence_penalty = static_cast<float>(wireOptions.presencePenalty);
    result.frequency_penalty = static_cast<float>(wireOptions.frequencyPenalty);
    result.thinking_budget_tokens = -1;
    return result;
}

const char* FallbackTemplate() {
    return "{%- for message in messages -%}"
           "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}"
           "{%- endfor -%}"
           "{%- if add_generation_prompt -%}"
           "{{- '<|im_start|>assistant\\n' -}}"
           "{%- if enable_thinking -%}{{- '<think>\\n' -}}"
           "{%- else -%}{{- '<think>\\n</think>\\n' -}}{%- endif -%}"
           "{%- endif -%}";
}

const char* ToolFallbackTemplate() {
    return R"JINJA(
{%- if tools -%}
{{- '<|im_start|>system\n# Tools\n\n<tools>' -}}
{%- for tool in tools -%}{{- '\n' + (tool | tojson) -}}{%- endfor -%}
{{- '\n</tools>\nReturn each function call as <tool_call>{"name":"function_name","arguments":{}}</tool_call>. Use only declared functions.\n' -}}
{%- if tool_choice == 'required' -%}{{- 'You must call at least one tool.\n' -}}
{%- elif tool_choice == 'function' -%}{{- 'You must call ' + tool_choice_function_name + '.\n' -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
{{- '<|im_start|>' + message.role + '\n' -}}
{%- if message.role == 'tool' -%}
{{- '<tool_response>\n{"tool_call_id":' + (message.tool_call_id | tojson) + ',"content":' + (message.content | tojson) + '}\n</tool_response>' -}}
{%- else -%}
{{- message.content -}}
{%- if message.tool_calls is defined -%}
{%- for call in message.tool_calls -%}
{{- '\n<tool_call>\n{"id":' + (call.id | tojson) + ',"name":' + (call.function.name | tojson) + ',"arguments":' + (call.function.arguments | tojson) + '}\n</tool_call>' -}}
{%- endfor -%}{%- endif -%}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking -%}{{- '<think>\n' -}}
{%- else -%}{{- '<think>\n</think>\n' -}}{%- endif -%}
{%- endif -%}
)JINJA";
}

std::optional<wire::ThinkingBudgetOptions> BuildThinkingBudget(
    uint32_t maxTokens,
    bool promptOpensThink,
    const Tokenizer& tokenizer,
    const std::vector<int32_t>& stopTokenIds) {
    wire::ThinkingBudgetOptions budget;
    budget.maxTokens = maxTokens;
    budget.openTokenId = tokenizer.special_token_id("<think>");
    budget.closeTokenId = tokenizer.special_token_id("</think>");
    budget.promptOpensThink = promptOpensThink;
    if (budget.openTokenId < 0 || budget.closeTokenId < 0) {
        return std::nullopt;
    }
    budget.closeTokenIds.push_back(budget.closeTokenId);
    const auto suffix = tokenizer.encode("\n\n");
    budget.closeTokenIds.insert(budget.closeTokenIds.end(), suffix.begin(), suffix.end());
    if (aila::generation::ValidateThinkingBudget(budget, static_cast<uint32_t>(tokenizer.vocab_size()),
                                                 stopTokenIds) != nullptr) {
        return std::nullopt;
    }
    return budget;
}

bool StartsInReasoning(const std::string& prompt) {
    const auto open = prompt.rfind("<think>");
    const auto close = prompt.rfind("</think>");
    if (open == std::string::npos || (close != std::string::npos && close > open)) return false;
    return prompt.find_first_not_of(" \t\r\n", open + 7) == std::string::npos;
}

void NormalizeBillingHeaderInSystemMessage(std::string& text) {
    constexpr std::string_view kPrefix = "x-anthropic-billing-header:";
    size_t searchPos = 0;
    while (searchPos < text.size()) {
        const size_t headerPos = text.find(kPrefix, searchPos);
        if (headerPos == std::string::npos) break;
        const size_t lineEnd = text.find_first_of("\r\n", headerPos + kPrefix.size());
        const size_t scanEnd = (lineEnd == std::string::npos) ? text.size() : lineEnd;
        const size_t cchPos = text.find("cch=", headerPos + kPrefix.size());
        if (cchPos != std::string::npos && cchPos + 4 < scanEnd) {
            const bool boundaryOk = (cchPos == headerPos + kPrefix.size()) ||
                text[cchPos - 1] == ' ' || text[cchPos - 1] == ';' || text[cchPos - 1] == '\t';
            if (boundaryOk) {
                const size_t hexStart = cchPos + 4;
                size_t hexEnd = hexStart;
                auto isHex = [](unsigned char ch) {
                    return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
                };
                while (hexEnd < scanEnd && isHex(static_cast<unsigned char>(text[hexEnd]))) {
                    ++hexEnd;
                }
                if (hexEnd > hexStart &&
                    (hexEnd == scanEnd || text[hexEnd] == ';' || text[hexEnd] == ' ' || text[hexEnd] == '\t')) {
                    text.replace(hexStart, hexEnd - hexStart, "fffff");
                    searchPos = hexStart + 5;
                    continue;
                }
            }
        }
        searchPos = scanEnd;
    }
}

class StableToolOrderCache {
public:
    static constexpr size_t kCapacity = 64;

    std::vector<std::string> Canonicalize(const std::vector<chat::ChatTool>& tools) {
        std::vector<std::string> names;
        names.reserve(tools.size());
        for (const auto& tool : tools) names.push_back(tool.name);
        std::vector<std::string> sorted = names;
        std::sort(sorted.begin(), sorted.end());
        std::string key;
        for (const auto& name : sorted) {
            key.append(name);
            key.push_back('\0');
        }
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = map_.find(key);
        if (it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            return it->second->order;
        }
        if (lru_.size() >= kCapacity) {
            map_.erase(lru_.back().key);
            lru_.pop_back();
        }
        lru_.push_front(Entry{key, names});
        map_[std::move(key)] = lru_.begin();
        return names;
    }

private:
    struct Entry {
        std::string key;
        std::vector<std::string> order;
    };
    std::mutex mutex_;
    std::list<Entry> lru_;
    std::unordered_map<std::string, std::list<Entry>::iterator> map_;
};

} // namespace

struct ParsedChatCore {
    PreparedChat prepared;
    ExtractedImages extracted;
    std::string sentinelPrefix;
    std::optional<uint32_t> thinkingBudget;
    const char* budgetField = nullptr;
    bool thinking = false;
    bool hasTools = false;
    bool hasToolChoice = false;
    bool hasParallelToolCalls = false;
};

void ValidateSettings(const ChatSettings& settings) {
    // The published absolute profile is the elementwise maximum of both
    // optional extensions, so a server may be configured for either or both.
    const auto absolute = wire::absolute_limits();
    if (settings.modelId.empty() || settings.modelId.size() > 256 || !ValidUtf8(settings.modelId) ||
        settings.maxContextTokens == 0 || settings.maxContextTokens > static_cast<uint32_t>((std::numeric_limits<int>::max)()) ||
        settings.maxPromptTokens == 0 || settings.maxPromptTokens > absolute.maxPromptTokens ||
        settings.maxNewTokens == 0 || settings.maxNewTokens > absolute.maxGeneratedTokens ||
        settings.prefillChunkSize == 0 || settings.prefillChunkSize > absolute.maxPrefillChunkSize ||
        settings.maxBodyBytes < kMinimumBodyBytes || settings.maxBodyBytes > kProtocolMaxBodyBytes ||
        settings.maxOutputBytes < kMinimumOutputBytes) {
        throw ApiError(500, "invalid_server_configuration", "Server chat limits or model identity are invalid");
    }
}

void ParseCommonGenerationAndStreamParams(const Json::Value& root, const ChatSettings& settings,
                                          PreparedChat& prepared, bool allowMaxCompletionTokens) {
    if (root.isMember("stop") && !root["stop"].isNull()) {
        const auto& stopVal = root["stop"];
        auto addStop = [&](std::string seq) {
            if (std::find(prepared.stopSequences.begin(), prepared.stopSequences.end(), seq) ==
                prepared.stopSequences.end()) {
                prepared.stopSequences.push_back(std::move(seq));
            }
        };
        if (stopVal.isString()) {
            addStop(String(stopVal, "stop", false, kMaxStopSequenceBytes));
        } else if (stopVal.isArray()) {
            if (stopVal.empty() || stopVal.size() > kMaxStopSequences) {
                Invalid("stop", "Expected between 1 and 4 non-empty stop sequences");
            }
            for (Json::ArrayIndex index = 0; index < stopVal.size(); ++index) {
                addStop(String(stopVal[index], "stop[" + std::to_string(index) + "]", false, kMaxStopSequenceBytes));
            }
        } else {
            Invalid("stop", "stop must be a string, an array of up to 4 strings, or null");
        }
    }
    if (root.isMember("stream") && !root["stream"].isNull()) {
        prepared.stream = Boolean(root["stream"], "stream");
    }
    if (root.isMember("stream_options") && !root["stream_options"].isNull()) {
        if (!root["stream_options"].isObject()) {
            Invalid("stream_options", "Expected a JSON object");
        }
        RecordUnknownFields(root["stream_options"], {"include_usage", "include_obfuscation"},
                            "stream_options", prepared.ignoredFields);
        if (!prepared.stream) {
            // Clients frequently send stream_options even when stream=false; ignore tolerantly.
            RecordIgnoredField(prepared.ignoredFields, "stream_options");
        } else {
            if (root["stream_options"].isMember("include_usage") && !root["stream_options"]["include_usage"].isNull()) {
                prepared.includeUsage = Boolean(root["stream_options"]["include_usage"], "stream_options.include_usage");
            }
            if (root["stream_options"].isMember("include_obfuscation") && !root["stream_options"]["include_obfuscation"].isNull()) {
                (void)Boolean(root["stream_options"]["include_obfuscation"], "stream_options.include_obfuscation");
            }
        }
    }
    if (root.isMember("n") && !root["n"].isNull()) {
        const uint64_t n = Unsigned(root["n"], "n", (std::numeric_limits<uint64_t>::max)(), false);
        if (n > 1) {
            // Degrade gracefully to a single completion choice rather than rejecting the whole request.
            RecordIgnoredField(prepared.ignoredFields, "n");
        }
    }
    if (root.isMember("cache_prompt") && !root["cache_prompt"].isNull()) {
        prepared.cachePrompt = Boolean(root["cache_prompt"], "cache_prompt");
    }
    auto& generation = prepared.options.generation;
    generation.maxNewTokens = settings.maxNewTokens;
    prepared.autoMaxNewTokens = true;
    const bool hasMaxTokens = root.isMember("max_tokens") && !root["max_tokens"].isNull();
    const bool hasMaxCompletionTokens = allowMaxCompletionTokens &&
        root.isMember("max_completion_tokens") && !root["max_completion_tokens"].isNull();
    if (hasMaxCompletionTokens) {
        generation.maxNewTokens = static_cast<uint32_t>(
            Unsigned(root["max_completion_tokens"], "max_completion_tokens", settings.maxNewTokens, false));
        prepared.autoMaxNewTokens = false;
        if (hasMaxTokens) {
            RecordIgnoredField(prepared.ignoredFields, "max_tokens");
        }
    } else if (hasMaxTokens) {
        generation.maxNewTokens = static_cast<uint32_t>(
            Unsigned(root["max_tokens"], "max_tokens", settings.maxNewTokens, false));
        prepared.autoMaxNewTokens = false;
    }
    generation.temperature = settings.defaultTemperature;
    generation.topP = settings.defaultTopP;
    generation.topK = settings.defaultTopK;
    if (root.isMember("temperature") && !root["temperature"].isNull()) generation.temperature = Number(root["temperature"], "temperature");
    if (generation.temperature < 0 || (generation.temperature > 0 && static_cast<float>(generation.temperature) <= 0)) {
        Invalid("temperature", "Temperature must be nonnegative and representable as a float");
    }
    generation.doSample = generation.temperature != 0;
    if (root.isMember("top_p") && !root["top_p"].isNull()) generation.topP = Number(root["top_p"], "top_p");
    if (generation.topP <= 0 || generation.topP > 1 || static_cast<float>(generation.topP) <= 0) Invalid("top_p", "top_p must be in (0, 1]");
    if (root.isMember("top_k") && !root["top_k"].isNull()) generation.topK = static_cast<uint32_t>(Unsigned(root["top_k"], "top_k", (std::numeric_limits<int32_t>::max)()));
    if (root.isMember("seed") && !root["seed"].isNull()) {
        generation.samplingSeed = Unsigned(root["seed"], "seed", (std::numeric_limits<uint64_t>::max)());
        generation.useFixedSeed = true;
    }
    if (root.isMember("repetition_penalty") && !root["repetition_penalty"].isNull()) generation.repetitionPenalty = Number(root["repetition_penalty"], "repetition_penalty");
    if (generation.repetitionPenalty <= 0 || static_cast<float>(generation.repetitionPenalty) <= 0) {
        Invalid("repetition_penalty", "repetition_penalty must be positive");
    }
    if (root.isMember("presence_penalty") && !root["presence_penalty"].isNull()) generation.presencePenalty = Number(root["presence_penalty"], "presence_penalty");
    if (root.isMember("frequency_penalty") && !root["frequency_penalty"].isNull()) generation.frequencyPenalty = Number(root["frequency_penalty"], "frequency_penalty");
}

ParsedChatCore PrepareChatCore(std::string_view body, const ChatSettings& settings) {
    ValidateSettings(settings);
    const size_t parseLimit = settings.allowVision ? kMaxVisionBodyBytes : settings.maxBodyBytes;
    const auto root = ParseBody(body, parseLimit);
    ParsedChatCore core;
    auto& prepared = core.prepared;
    // OpenAI-compatible tolerant parsing: record any unrecognized or unsupported
    // compatibility fields (response_format, logprobs, top_logprobs, logit_bias,
    // audio, prediction, echo, suffix, etc.) rather than rejecting the request.
    // Template override fields are ignored here and never reach normalized JSON.
    RecordUnknownFields(
        root,
        {"model", "messages", "stream", "stream_options", "max_tokens", "max_completion_tokens",
         "temperature", "top_p", "top_k", "seed", "repetition_penalty", "presence_penalty",
         "frequency_penalty", "n", "enable_thinking", "max_thinking_tokens",
         "thinking_budget", "thinking_budget_tokens", "tools", "tool_choice", "parallel_tool_calls",
         "store", "reasoning_effort", "reasoning", "user", "metadata", "prompt_cache_key",
         "service_tier", "safety_identifier", "modalities", "stop", "cache_prompt"},
        "", prepared.ignoredFields);
    // Benign OpenAI/gateway passthrough fields accept null as omitted.
    for (const char* field : {"user", "prompt_cache_key", "service_tier", "safety_identifier"}) {
        if (root.isMember(field) && !root[field].isNull()) {
            (void)String(root[field], field, true, kProtocolMaxBodyBytes);
        }
    }
    if (root.isMember("metadata") && !root["metadata"].isNull() && !root["metadata"].isObject()) {
        Invalid("metadata", "Expected a JSON object");
    }
    if (root.isMember("modalities") && !root["modalities"].isNull()) {
        const auto& modalities = root["modalities"];
        if (!modalities.isArray() || modalities.empty()) {
            Invalid("modalities", "Expected a non-empty array of modalities");
        }
        bool hasText = false;
        bool hasNonText = false;
        for (Json::ArrayIndex index = 0; index < modalities.size(); ++index) {
            const auto mod = String(modalities[index], "modalities[" + std::to_string(index) + "]", false, 32);
            if (mod == "text") hasText = true;
            else hasNonText = true;
        }
        if (!hasText || hasNonText) {
            RecordIgnoredField(prepared.ignoredFields, "modalities");
        }
    }
    if (root.isMember("store") && !root["store"].isNull() && Boolean(root["store"], "store")) {
        RecordIgnoredField(prepared.ignoredFields, "store");
    }
    static const std::unordered_set<std::string> kEfforts = {
        "off", "none", "minimal", "low", "medium", "high", "xhigh", "max"};
    std::string requestedEffort;
    if (root.isMember("reasoning_effort") && !root["reasoning_effort"].isNull()) {
        requestedEffort = String(root["reasoning_effort"], "reasoning_effort", false, 16);
        if (!kEfforts.count(requestedEffort)) {
            Invalid("reasoning_effort", "Expected off, none, minimal, low, medium, high, xhigh or max");
        }
    }
    std::optional<bool> reasoningObjEnabled;
    std::optional<uint32_t> reasoningObjMaxTokens;
    if (root.isMember("reasoning") && !root["reasoning"].isNull()) {
        const auto& r = root["reasoning"];
        if (r.isObject()) {
            RecordUnknownFields(r, {"effort", "enabled", "max_tokens"}, "reasoning", prepared.ignoredFields);
            if (requestedEffort.empty() && r.isMember("effort") && !r["effort"].isNull() && r["effort"].isString()) {
                const auto eff = r["effort"].asString();
                if (kEfforts.count(eff)) requestedEffort = eff;
                else RecordIgnoredField(prepared.ignoredFields, "reasoning.effort");
            }
            if (r.isMember("enabled") && r["enabled"].isBool()) {
                reasoningObjEnabled = r["enabled"].asBool();
            }
            if (r.isMember("max_tokens") && !r["max_tokens"].isNull() &&
                (r["max_tokens"].type() == Json::intValue || r["max_tokens"].type() == Json::uintValue) &&
                r["max_tokens"].isUInt64()) {
                const uint64_t val = r["max_tokens"].asUInt64();
                reasoningObjMaxTokens = static_cast<uint32_t>(std::min<uint64_t>(val, settings.maxNewTokens));
            }
        } else if (r.isString()) {
            const auto eff = r.asString();
            if (requestedEffort.empty() && kEfforts.count(eff)) requestedEffort = eff;
            else RecordIgnoredField(prepared.ignoredFields, "reasoning");
        } else if (r.isBool()) {
            reasoningObjEnabled = r.asBool();
        } else {
            RecordIgnoredField(prepared.ignoredFields, "reasoning");
        }
    }
    const auto requestedModel = String(root["model"], "model", false, 256);
    if (requestedModel != settings.modelId) throw ApiError(404, "model_not_found", "Requested model is not served by this process", "model");
    ValidateMessages(root["messages"], settings.allowVision, EffectiveMaxVisionImages(settings),
                     core.extracted, prepared.ignoredFields);
    const size_t nonImageBodyBytes = body.size() > core.extracted.totalUriBytes ? (body.size() - core.extracted.totalUriBytes) : 0;
    if ((core.extracted.images.empty() && body.size() > settings.maxBodyBytes) ||
        (!core.extracted.images.empty() && nonImageBodyBytes > settings.maxBodyBytes)) {
        throw ApiError(413, "request_too_large", "Chat request body exceeds the configured byte limit");
    }
    auto allowedTools = ValidateTools(root, prepared.ignoredFields);
    core.hasTools = root.isMember("tools") && root["tools"].isArray() && !root["tools"].empty();
    core.hasToolChoice = root.isMember("tool_choice") && !root["tool_choice"].isNull();
    core.hasParallelToolCalls = root.isMember("parallel_tool_calls") && !root["parallel_tool_calls"].isNull();
    prepared.allowedTools = std::move(allowedTools);
    if (root.isMember("parallel_tool_calls") && !root["parallel_tool_calls"].isNull()) {
        prepared.parallelToolCalls = Boolean(root["parallel_tool_calls"], "parallel_tool_calls");
    }
    ParseCommonGenerationAndStreamParams(root, settings, prepared, true);
    auto& generation = prepared.options.generation;
    for (const char* field : {"max_thinking_tokens", "thinking_budget", "thinking_budget_tokens"}) {
        if (!root.isMember(field) || root[field].isNull()) continue;
        if (core.budgetField) Invalid(field, "Supply only one thinking budget field");
        core.budgetField = field;
        const auto& value = root[field];
        if (value.type() == Json::intValue && value.isInt64() && value.asInt64() == -1) continue;
        core.thinkingBudget = static_cast<uint32_t>(Unsigned(value, field, settings.maxNewTokens));
    }
    if (!core.budgetField && reasoningObjMaxTokens) {
        core.budgetField = "reasoning.max_tokens";
        core.thinkingBudget = *reasoningObjMaxTokens;
    }
    const bool explicitEnableThinking = (root.isMember("enable_thinking") && !root["enable_thinking"].isNull()) ||
        reasoningObjEnabled.has_value();
    const bool enableThinkingVal = (root.isMember("enable_thinking") && !root["enable_thinking"].isNull())
        ? Boolean(root["enable_thinking"], "enable_thinking")
        : (reasoningObjEnabled ? *reasoningObjEnabled : false);
    bool thinking = explicitEnableThinking ? enableThinkingVal
        : core.thinkingBudget && *core.thinkingBudget > 0;
    const bool effortIsOff = (requestedEffort == "off" || requestedEffort == "none");
    if (explicitEnableThinking && thinking && effortIsOff) {
        Invalid("reasoning_effort", "Conflicting enable_thinking=true and reasoning_effort=" + requestedEffort);
    }
    // An explicit request effort enables reasoning unless it is explicitly off,
    // matching the checkpoint template's enable_thinking gate.
    if (!explicitEnableThinking && !requestedEffort.empty()) {
        thinking = !effortIsOff;
    }
    if (core.thinkingBudget && *core.thinkingBudget == 0) thinking = false;
    core.thinking = thinking;

    if (!core.extracted.images.empty()) {
        core.sentinelPrefix = "<<AILA_VISION_IMG_";
        while (body.find(core.sentinelPrefix) != std::string_view::npos) {
            core.sentinelPrefix.push_back('_');
        }
    }
    size_t nextImageIndex = 0;

    // Populate chat::ChatRequest directly from the validated DOM without building
    // a second normalized DOM or re-serializing and re-parsing JSON; request-provided
    // template kwargs and overrides are never forwarded.
    auto generationConfig = GenerationConfigFor(generation);
    if (core.thinkingBudget) generationConfig.thinking_budget_tokens = static_cast<int>(*core.thinkingBudget);
    prepared.chatRequest = chat::ChatRequest{};
    prepared.chatRequest.generation_config = generationConfig;
    const auto& srcMessages = root["messages"];
    prepared.chatRequest.messages.reserve(srcMessages.size());
    for (const auto& srcMsg : srcMessages) {
        chat::ChatMessage message;
        message.role = chat::role_from_string(srcMsg["role"].asString());
        if (message.role == chat::ChatRole::Unknown) {
            throw ApiError(400, "invalid_messages", "Could not parse validated chat messages", "messages");
        }
        if (srcMsg.isMember("name") && !srcMsg["name"].isNull()) {
            message.name = srcMsg["name"].asString();
        }
        if (srcMsg.isMember("tool_call_id") && !srcMsg["tool_call_id"].isNull()) {
            message.tool_call_id = srcMsg["tool_call_id"].asString();
        }
        if (srcMsg.isMember("tool_calls") && !srcMsg["tool_calls"].isNull()) {
            const auto& srcCalls = srcMsg["tool_calls"];
            message.tool_calls.reserve(srcCalls.size());
            for (const auto& srcCall : srcCalls) {
                chat::ChatToolCall call;
                call.id = srcCall["id"].asString();
                call.type = srcCall["type"].asString();
                if (call.type.empty()) call.type = "function";
                const auto& srcFn = srcCall["function"];
                call.function.name = srcFn["name"].asString();
                call.function.arguments_json = srcFn["arguments"].asString();
                message.tool_calls.push_back(std::move(call));
            }
        }
        if (srcMsg.isMember("reasoning_content") && !srcMsg["reasoning_content"].isNull()) {
            message.reasoning_content = srcMsg["reasoning_content"].asString();
        } else if (srcMsg.isMember("reasoning") && !srcMsg["reasoning"].isNull()) {
            if (srcMsg["reasoning"].isString()) {
                message.reasoning_content = srcMsg["reasoning"].asString();
            } else if (srcMsg["reasoning"].isObject() &&
                       srcMsg["reasoning"].isMember("text") &&
                       srcMsg["reasoning"]["text"].isString()) {
                message.reasoning_content = srcMsg["reasoning"]["text"].asString();
            }
        }
        const auto& srcContent = srcMsg["content"];
        if (srcContent.isNull()) {
            message.content.push_back(chat::ChatContentPart::text_part({}));
        } else if (srcContent.isArray()) {
            std::string content;
            for (const auto& part : srcContent) {
                const auto partType = part["type"].asString();
                if (partType == "text" || partType == "input_text" || partType == "output_text") {
                    content += part["text"].asString();
                } else if (partType == "image_url" || partType == "image") {
                    content += core.sentinelPrefix + std::to_string(nextImageIndex++) + ">>";
                }
            }
            // Qwen's text templates expect message.content to be one string.
            message.content.push_back(chat::ChatContentPart::text_part(std::move(content)));
        } else {
            message.content.push_back(chat::ChatContentPart::text_part(srcContent.asString()));
        }
        prepared.chatRequest.messages.push_back(std::move(message));
    }
    if (root.isMember("tools") && !root["tools"].isNull()) {
        const auto& srcTools = root["tools"];
        prepared.chatRequest.tools.reserve(srcTools.size());
        for (const auto& srcTool : srcTools) {
            chat::ChatTool tool;
            tool.type = srcTool["type"].asString();
            if (tool.type.empty()) tool.type = "function";
            const auto& srcFn = srcTool["function"];
            tool.name = srcFn["name"].asString();
            const bool hasDesc = srcFn.isMember("description") && !srcFn["description"].isNull();
            if (hasDesc) tool.description = srcFn["description"].asString();
            const bool hasParams = srcFn.isMember("parameters") && !srcFn["parameters"].isNull();
            if (hasParams) {
                tool.parameters_json = JsonText(srcFn["parameters"]);
            }
            const bool hasStrict = srcFn.isMember("strict") && !srcFn["strict"].isNull();
            // Build compact clean tool raw_json directly (matching previous normalized DOM key order).
            std::string raw;
            raw.reserve(64 + tool.name.size() + tool.description.size() + (hasParams ? tool.parameters_json.size() : 0));
            raw.append("{\"function\":{");
            bool firstFnField = true;
            if (hasDesc) {
                raw.append("\"description\":");
                AppendJsonEscapedString(raw, tool.description);
                firstFnField = false;
            }
            if (!firstFnField) raw.push_back(',');
            raw.append("\"name\":");
            AppendJsonEscapedString(raw, tool.name);
            if (hasParams) {
                raw.append(",\"parameters\":");
                raw.append(tool.parameters_json);
            }
            if (hasStrict) {
                raw.append(",\"strict\":");
                raw.append(srcFn["strict"].asBool() ? "true" : "false");
            }
            raw.append("},\"type\":");
            AppendJsonEscapedString(raw, tool.type);
            raw.push_back('}');
            tool.raw_json = std::move(raw);
            prepared.chatRequest.tools.push_back(std::move(tool));
        }
    }
    if (root.isMember("tool_choice") && !root["tool_choice"].isNull()) {
        const auto& choice = root["tool_choice"];
        if (choice.isString()) {
            const auto mode = choice.asString();
            if (mode == "none") prepared.chatRequest.tool_choice = chat::ToolChoice::None;
            else if (mode == "required") prepared.chatRequest.tool_choice = chat::ToolChoice::Required;
            else prepared.chatRequest.tool_choice = chat::ToolChoice::Auto;
        } else if (choice.isObject()) {
            const auto type = choice["type"].asString();
            if (type == "allowed_tools") {
                const auto mode = choice["allowed_tools"]["mode"].asString();
                prepared.chatRequest.tool_choice = (mode == "required") ? chat::ToolChoice::Required : chat::ToolChoice::Auto;
            } else if (type == "function") {
                prepared.chatRequest.tool_choice = chat::ToolChoice::Function;
                prepared.chatRequest.tool_choice_function_name = choice["function"]["name"].asString();
            }
        }
    }
    prepared.chatRequest.template_options.enable_thinking = thinking;
    if (thinking && !requestedEffort.empty() && !effortIsOff) {
        prepared.chatRequest.template_options.reasoning_effort = requestedEffort;
    }
    // Leading "developer" acts as the system instruction. Any interior
    // "developer" or "system" message is normalized in-place to "user" so
    // strict templates never reject mid-conversation system instructions and
    // prefix KV cache stays intact.
    for (size_t i = 0; i < prepared.chatRequest.messages.size(); ++i) {
        auto& role = prepared.chatRequest.messages[i].role;
        if (i == 0) {
            if (role == chat::ChatRole::Developer) {
                role = chat::ChatRole::System;
            }
        } else if (role == chat::ChatRole::Developer || role == chat::ChatRole::System) {
            role = chat::ChatRole::User;
        }
    }
    return core;
}

PreparedChat PrepareDiffusionChat(std::string_view body, const ChatSettings& settings) {
    auto core = PrepareChatCore(body, settings);
    if (core.hasTools || !core.prepared.chatRequest.tools.empty()) {
        throw ApiError(400, "unsupported_parameter",
                       "DiffusionGemma does not support tool definitions", "tools");
    }
    if (core.hasToolChoice) {
        throw ApiError(400, "unsupported_parameter",
                       "DiffusionGemma does not support tool_choice", "tool_choice");
    }
    if (core.hasParallelToolCalls) {
        throw ApiError(400, "unsupported_parameter",
                       "DiffusionGemma does not support parallel_tool_calls", "parallel_tool_calls");
    }
    if (core.thinkingBudget.has_value()) {
        throw ApiError(400, "unsupported_parameter",
                       "DiffusionGemma does not support thinking budget limits",
                       core.budgetField ? core.budgetField : "thinking_budget");
    }
    for (const auto& msg : core.prepared.chatRequest.messages) {
        if (msg.role == chat::ChatRole::Tool || !msg.tool_calls.empty() || !msg.tool_call_id.empty()) {
            throw ApiError(400, "unsupported_parameter",
                           "DiffusionGemma does not support tool messages or tool_calls history",
                           "messages");
        }
    }
    core.prepared.images = std::move(core.extracted.images);
    core.prepared.visionSentinelPrefix = std::move(core.sentinelPrefix);
    core.prepared.workerTokenized = true;
    return std::move(core.prepared);
}

std::string BuildDiffusionMessagesJson(const PreparedChat& prepared,
                                       const std::vector<std::string>& stagedImagePaths) {
    if (stagedImagePaths.size() != prepared.images.size()) {
        throw ApiError(500, "vision_segment_mismatch", "Staged vision image count does not match prepared chat");
    }
    Json::Value arr(Json::arrayValue);
    const auto roleName = [](chat::ChatRole role) -> const char* {
        switch (role) {
            case chat::ChatRole::System: return "system";
            case chat::ChatRole::Developer: return "system";
            case chat::ChatRole::User: return "user";
            case chat::ChatRole::Assistant: return "assistant";
            case chat::ChatRole::Tool: return "tool";
            case chat::ChatRole::Unknown: break;
        }
        return "user";
    };
    const std::string& prefix = prepared.visionSentinelPrefix;
    for (const auto& msg : prepared.chatRequest.messages) {
        Json::Value entry(Json::objectValue);
        entry["role"] = roleName(msg.role);
        std::string text;
        for (const auto& part : msg.content) {
            if (part.type == ::ContentType::Text) {
                text += part.text;
            }
        }
        if (prefix.empty() || text.find(prefix) == std::string::npos) {
            entry["content"] = text;
        } else {
            Json::Value parts(Json::arrayValue);
            size_t pos = 0;
            while (pos < text.size()) {
                const size_t hit = text.find(prefix, pos);
                if (hit == std::string::npos) {
                    Json::Value p(Json::objectValue);
                    p["type"] = "text";
                    p["text"] = text.substr(pos);
                    parts.append(std::move(p));
                    break;
                }
                if (hit > pos) {
                    Json::Value p(Json::objectValue);
                    p["type"] = "text";
                    p["text"] = text.substr(pos, hit - pos);
                    parts.append(std::move(p));
                }
                const size_t numStart = hit + prefix.size();
                const size_t endMarker = text.find(">>", numStart);
                if (endMarker == std::string::npos) {
                    throw ApiError(500, "vision_prompt_state_invalid", "Malformed vision image sentinel");
                }
                const std::string idxStr = text.substr(numStart, endMarker - numStart);
                const size_t imgIdx = static_cast<size_t>(std::stoull(idxStr));
                if (imgIdx >= stagedImagePaths.size()) {
                    throw ApiError(500, "vision_prompt_state_invalid", "Vision image sentinel index out of range");
                }
                Json::Value imgPart(Json::objectValue);
                imgPart["type"] = "image";
                imgPart["image"] = stagedImagePaths[imgIdx];
                parts.append(std::move(imgPart));
                pos = endMarker + 2;
            }
            entry["content"] = std::move(parts);
        }
        arr.append(std::move(entry));
    }
    return JsonText(arr);
}

PreparedChat PrepareChat(std::string_view body, const Tokenizer& tokenizer, const ChatSettings& settings) {
    auto core = PrepareChatCore(body, settings);
    auto& prepared = core.prepared;
    auto& extracted = core.extracted;
    auto& sentinelPrefix = core.sentinelPrefix;
    auto& thinkingBudget = core.thinkingBudget;
    const char* budgetField = core.budgetField;
    auto& generation = prepared.options.generation;
    std::string error;
    if (tokenizer.vocab_size() <= 0) throw ApiError(500, "tokenizer_unavailable", "Server tokenizer is not loaded");

    // Select the trusted checkpoint template (or the fixed service fallback)
    // explicitly so environment/request paths cannot override the HTTP route.
    auto renderRequest = prepared.chatRequest;
    for (auto& msg : renderRequest.messages) {
        if (msg.role != chat::ChatRole::System) continue;
        for (auto& part : msg.content) {
            if (part.type == ::ContentType::Text &&
                part.text.find("x-anthropic-billing-header:") != std::string::npos) {
                NormalizeBillingHeaderInSystemMessage(part.text);
            }
        }
    }
    if (renderRequest.tools.size() > 1 && renderRequest.tool_choice != chat::ToolChoice::None) {
        static StableToolOrderCache sToolOrderCache;
        const auto canonicalOrder = sToolOrderCache.Canonicalize(renderRequest.tools);
        std::unordered_map<std::string, size_t> byName;
        byName.reserve(renderRequest.tools.size());
        for (size_t i = 0; i < renderRequest.tools.size(); ++i) {
            byName.emplace(renderRequest.tools[i].name, i);
        }
        std::vector<chat::ChatTool> reordered;
        reordered.reserve(renderRequest.tools.size());
        for (const auto& name : canonicalOrder) {
            const auto found = byName.find(name);
            if (found != byName.end()) {
                reordered.push_back(std::move(renderRequest.tools[found->second]));
            }
        }
        if (reordered.size() == renderRequest.tools.size()) {
            renderRequest.tools = std::move(reordered);
        }
    }
    if (!prepared.allowedTools.empty()) {
        std::unordered_set<std::string> allowed(prepared.allowedTools.begin(), prepared.allowedTools.end());
        renderRequest.tools.erase(
            std::remove_if(renderRequest.tools.begin(), renderRequest.tools.end(),
                           [&](const chat::ChatTool& tool) { return !allowed.count(tool.name); }),
            renderRequest.tools.end());
    }
    const bool hasToolHistory = std::any_of(renderRequest.messages.begin(), renderRequest.messages.end(),
        [](const chat::ChatMessage& message) { return !message.tool_calls.empty() || message.role == chat::ChatRole::Tool; });
    const bool useToolFallback = hasToolHistory || (!renderRequest.tools.empty() && renderRequest.tool_choice != chat::ToolChoice::None);
    // Qwen4Exp requires its checkpoint template; there is no service fallback.
    if (settings.family == ModelFamily::Qwen4Exp && tokenizer.chat_template().empty())
        throw ApiError(500, "invalid_server_configuration",
                       "Qwen4Exp requires the checkpoint chat_template; the service has no Qwen4Exp fallback");
    renderRequest.template_options.template_override_text = !tokenizer.chat_template().empty() ? tokenizer.chat_template()
        : settings.family == ModelFamily::Qwen35Hybrid ? chat::qwen35_fixed_chat_template()
        : settings.family == ModelFamily::MistralLarge5 ? chat::mistral_tekken_v15_chat_template()
        : useToolFallback ? ToolFallbackTemplate() : FallbackTemplate();
    chat::ChatFormatInput input;
    input.request = &renderRequest;
    input.family = settings.family;
    input.tokenizer_chat_template = tokenizer.chat_template();
    input.bos_token = tokenizer.bos_token();
    input.eos_token = tokenizer.eos_token();
    chat::ChatFormatTextResult rendered;
    if (!chat::ChatFormatter{}.render_text(input, true, rendered, &error) || !ValidUtf8(rendered.text)) {
        throw ApiError(500, "chat_template_failed", "The model chat template could not render this text request");
    }
    if (rendered.text.size() > settings.maxBodyBytes) throw ApiError(413, "prompt_too_large", "Rendered prompt exceeds the server byte limit", "messages");
    prepared.startsInReasoning = StartsInReasoning(rendered.text);
    if (extracted.images.empty()) {
        const auto ids = tokenizer.encode(rendered.text);
        if (ids.empty() || ids.size() > settings.maxPromptTokens) {
            Invalid("messages", "Rendered prompt token count exceeds the server limit or is empty");
        }
        if (prepared.autoMaxNewTokens) {
            if (ids.size() >= settings.maxContextTokens) {
                throw ApiError(400, "context_length_exceeded", "Prompt fills or exceeds the configured context", "messages");
            }
            const uint32_t remaining = settings.maxContextTokens - static_cast<uint32_t>(ids.size());
            generation.maxNewTokens = std::min(settings.maxNewTokens, remaining);
        } else if (ids.size() > settings.maxContextTokens || generation.maxNewTokens > settings.maxContextTokens - ids.size()) {
            throw ApiError(400, "context_length_exceeded", "Prompt and requested completion do not fit the configured context", "max_completion_tokens");
        }
        prepared.promptIds.reserve(ids.size());
        for (const int token : ids) {
            if (token < 0 || token >= tokenizer.vocab_size()) throw ApiError(500, "tokenizer_failed", "Tokenizer returned an invalid prompt token");
            prepared.promptIds.push_back(static_cast<int32_t>(token));
        }
    } else {
        prepared.images = std::move(extracted.images);
        prepared.renderedPromptTemplate = std::move(rendered.text);
        prepared.visionSentinelPrefix = std::move(sentinelPrefix);
    }
    for (const int candidate : {tokenizer.eos_id(), tokenizer.im_end_id(), tokenizer.special_token_id("<|endoftext|>"), tokenizer.special_token_id("<|end_of_text|>"), tokenizer.special_token_id("<|eot|>")}) {
        if (candidate >= 0 && candidate < tokenizer.vocab_size() && tokenizer.is_eos(candidate) &&
            std::find(prepared.options.stopTokenIds.begin(), prepared.options.stopTokenIds.end(), candidate) == prepared.options.stopTokenIds.end()) {
            prepared.options.stopTokenIds.push_back(candidate);
        }
    }
    if (prepared.options.stopTokenIds.empty()) throw ApiError(500, "tokenizer_failed", "Model tokenizer has no valid EOS token");
    if (thinkingBudget) {
        auto built = BuildThinkingBudget(*thinkingBudget, prepared.startsInReasoning, tokenizer,
                                         prepared.options.stopTokenIds);
        if (!built) {
            throw ApiError(400, "unsupported_thinking_budget",
                           "Model tokenizer cannot encode the required thinking markers", budgetField);
        }
        prepared.options.thinkingBudget = std::move(*built);
    } else if (!core.budgetField && core.thinking && generation.maxNewTokens >= 4096 &&
               aila::env::read_int_raw("AILA_SERVER_AUTO_THINKING_RESERVE", 1) != 0) {
        const uint32_t reserve = std::clamp<uint32_t>(generation.maxNewTokens / 4, 1024u, 8192u);
        auto built = BuildThinkingBudget(generation.maxNewTokens - reserve, prepared.startsInReasoning,
                                         tokenizer, prepared.options.stopTokenIds);
        if (built) {
            prepared.options.thinkingBudget = std::move(*built);
            prepared.chatRequest.generation_config.thinking_budget_tokens =
                static_cast<int>(prepared.options.thinkingBudget->maxTokens);
            prepared.autoThinkingReserve = true;
        }
    }
    if (!prepared.chatRequest.tools.empty() &&
        prepared.chatRequest.tool_choice != chat::ToolChoice::None &&
        aila::env::read_int_raw("AILA_SERVER_TOOL_EOS_GUARD", 1) != 0) {
        const int toolOpenId = tokenizer.special_token_id("<tool_call>");
        const int toolCloseId = tokenizer.special_token_id("</tool_call>");
        if (toolOpenId >= 0 && toolCloseId >= 0 && toolOpenId != toolCloseId) {
            wire::ToolCallGuardOptions guard;
            guard.openTokenId = toolOpenId;
            guard.closeTokenId = toolCloseId;
            guard.promptOpensThink = prepared.startsInReasoning;
            const int maxGuardTokens = aila::env::read_int_raw("AILA_SERVER_TOOL_EOS_GUARD_MAX_TOKENS", 32768);
            guard.maxToolTokens = maxGuardTokens > 0 ? static_cast<uint32_t>(maxGuardTokens) : 0u;
            const int thinkOpenId = tokenizer.special_token_id("<think>");
            const int thinkCloseId = tokenizer.special_token_id("</think>");
            const auto isStop = [&](int id) {
                return std::find(prepared.options.stopTokenIds.begin(),
                                 prepared.options.stopTokenIds.end(), id) != prepared.options.stopTokenIds.end();
            };
            if (thinkOpenId >= 0 && thinkCloseId >= 0 && thinkOpenId != thinkCloseId &&
                thinkOpenId < tokenizer.vocab_size() && thinkCloseId < tokenizer.vocab_size() &&
                !isStop(thinkOpenId) && !isStop(thinkCloseId)) {
                guard.thinkOpenTokenId = thinkOpenId;
                guard.thinkCloseTokenId = thinkCloseId;
            }
            if (aila::generation::ValidateToolCallGuard(
                    guard, static_cast<uint32_t>(tokenizer.vocab_size()), prepared.options.stopTokenIds) == nullptr) {
                prepared.options.toolCallGuard = guard;
            }
        }
    }
    prepared.options.prefillChunkSize = std::min(settings.prefillChunkSize, settings.maxPromptTokens);
    return prepared;
}

PreparedChat PrepareCompletion(std::string_view body, const Tokenizer& tokenizer,
                               const ChatSettings& settings) {
    ValidateSettings(settings);
    const auto root = ParseBody(body, settings.maxBodyBytes);
    PreparedChat prepared;
    prepared.isTextCompletion = true;
    RecordUnknownFields(
        root,
        {"model", "prompt", "stream", "stream_options", "max_tokens", "temperature", "top_p",
         "top_k", "seed", "repetition_penalty", "presence_penalty", "frequency_penalty",
         "n", "stop", "echo", "user", "metadata", "prompt_cache_key", "service_tier",
         "safety_identifier", "cache_prompt"},
        "", prepared.ignoredFields);
    for (const char* field : {"user", "prompt_cache_key", "service_tier", "safety_identifier"}) {
        if (root.isMember(field) && !root[field].isNull()) {
            (void)String(root[field], field, true, kProtocolMaxBodyBytes);
        }
    }
    if (root.isMember("metadata") && !root["metadata"].isNull() && !root["metadata"].isObject()) {
        Invalid("metadata", "Expected a JSON object");
    }
    const auto requestedModel = String(root["model"], "model", false, 256);
    if (requestedModel != settings.modelId) {
        throw ApiError(404, "model_not_found", "Requested model is not served by this process", "model");
    }
    if (root.isMember("echo") && !root["echo"].isNull()) {
        prepared.echoPrompt = Boolean(root["echo"], "echo");
    }
    ParseCommonGenerationAndStreamParams(root, settings, prepared, false);
    auto& generation = prepared.options.generation;

    if (!root.isMember("prompt") || root["prompt"].isNull()) {
        Invalid("prompt", "prompt is required");
    }
    const auto& promptVal = root["prompt"];
    std::vector<int> ids;
    if (promptVal.isString()) {
        const auto promptText = String(promptVal, "prompt", true, settings.maxBodyBytes);
        if (prepared.echoPrompt) prepared.rawPromptText = promptText;
        ids = tokenizer.encode(promptText);
    } else if (promptVal.isArray()) {
        if (promptVal.empty()) {
            Invalid("prompt", "prompt array must not be empty");
        }
        if (promptVal[0].isString()) {
            const auto promptText = String(promptVal[0], "prompt[0]", true, settings.maxBodyBytes);
            if (promptVal.size() > 1) {
                RecordIgnoredField(prepared.ignoredFields, "prompt[1..]");
            }
            if (prepared.echoPrompt) prepared.rawPromptText = promptText;
            ids = tokenizer.encode(promptText);
        } else if (promptVal[0].type() == Json::intValue || promptVal[0].type() == Json::uintValue) {
            if (promptVal.size() > settings.maxPromptTokens) {
                Invalid("prompt", "Prompt token array exceeds the server prompt limit");
            }
            ids.reserve(promptVal.size());
            const int vocab = tokenizer.vocab_size();
            for (Json::ArrayIndex i = 0; i < promptVal.size(); ++i) {
                const uint64_t tok = Unsigned(promptVal[i], "prompt[" + std::to_string(i) + "]",
                                              vocab > 0 ? static_cast<uint64_t>(vocab - 1) : 0u);
                ids.push_back(static_cast<int>(tok));
            }
            if (prepared.echoPrompt) {
                prepared.rawPromptText = tokenizer.decode(ids);
            }
        } else {
            Invalid("prompt", "prompt must be a string, an array of strings, or an array of token IDs");
        }
    } else {
        Invalid("prompt", "prompt must be a string, an array of strings, or an array of token IDs");
    }
    if (ids.empty() && !tokenizer.bos_token().empty()) {
        const int bosId = tokenizer.special_token_id(tokenizer.bos_token());
        if (bosId >= 0 && bosId < tokenizer.vocab_size()) {
            ids.push_back(bosId);
        }
    }
    if (ids.empty() || ids.size() > settings.maxPromptTokens) {
        Invalid("prompt", "Prompt token count exceeds the server limit or is empty");
    }
    if (prepared.autoMaxNewTokens) {
        if (ids.size() >= settings.maxContextTokens) {
            throw ApiError(400, "context_length_exceeded", "Prompt fills or exceeds the configured context", "prompt");
        }
        const uint32_t remaining = settings.maxContextTokens - static_cast<uint32_t>(ids.size());
        generation.maxNewTokens = std::min(settings.maxNewTokens, remaining);
    } else if (ids.size() > settings.maxContextTokens || generation.maxNewTokens > settings.maxContextTokens - ids.size()) {
        throw ApiError(400, "context_length_exceeded", "Prompt and requested completion do not fit the configured context", "max_tokens");
    }
    prepared.promptIds.reserve(ids.size());
    for (const int token : ids) {
        if (token < 0 || token >= tokenizer.vocab_size()) {
            throw ApiError(500, "tokenizer_failed", "Tokenizer returned an invalid prompt token");
        }
        prepared.promptIds.push_back(static_cast<int32_t>(token));
    }
    for (const int candidate : {tokenizer.eos_id(), tokenizer.im_end_id(), tokenizer.special_token_id("<|endoftext|>"), tokenizer.special_token_id("<|end_of_text|>"), tokenizer.special_token_id("<|eot|>")}) {
        if (candidate >= 0 && candidate < tokenizer.vocab_size() && tokenizer.is_eos(candidate) &&
            std::find(prepared.options.stopTokenIds.begin(), prepared.options.stopTokenIds.end(), candidate) == prepared.options.stopTokenIds.end()) {
            prepared.options.stopTokenIds.push_back(candidate);
        }
    }
    if (prepared.options.stopTokenIds.empty()) {
        throw ApiError(500, "tokenizer_failed", "Model tokenizer has no valid EOS token");
    }
    prepared.options.prefillChunkSize = std::min(settings.prefillChunkSize, settings.maxPromptTokens);
    return prepared;
}

} // namespace aila::server
