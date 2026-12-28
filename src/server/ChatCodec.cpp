#include "server/ChatCodec.hpp"

#include "chat/AssistantOutputParser.hpp"
#include "chat/BuiltinTemplates.hpp"
#include "chat/ChatFormatter.hpp"
#include "chat/ChatJson.hpp"
#include "chat/StructuredStreamParser.hpp"
#include "base/Profiling.hpp"
#include "base/EnvUtils.hpp"
#include "utils/Tokenizer.hpp"

#include <json/json.h>
#include <simdjson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace aila::server {
namespace {
namespace wire = ipc::v2;

// Absolute protocol-floor ceiling for a request body and its rendered prompt.
// The per-request limit is ChatSettings::maxBodyBytes, which defaults to an
// auto context-scaled budget (2 MiB..32 MiB) and may be overridden explicitly
// in [64 KiB, 32 MiB].
constexpr size_t kProtocolMaxBodyBytes = 32 * 1024 * 1024;
constexpr size_t kMaxVisionBodyBytes = 64 * 1024 * 1024;

uint32_t EffectiveMaxVisionImages(const ChatSettings& settings) noexcept {
    if (settings.maxVisionImages == 0) return wire::kLegacyMaxVisionImages;
    return std::min<uint32_t>(settings.maxVisionImages, wire::kMaxVisionImages);
}
constexpr size_t kMaxSingleImageBytes = 16 * 1024 * 1024;
constexpr size_t kMinimumBodyBytes = 64 * 1024;
constexpr size_t kMaxMessages = 16384;
constexpr size_t kMaxTools = 512;
constexpr size_t kMaxToolDescriptionBytes = 131072;
constexpr size_t kMaxContentParts = 2048;
constexpr size_t kMaxIdentifierBytes = 128;
constexpr size_t kMaxToolCallIdBytes = 256;
constexpr size_t kMaxStopSequences = 4;
constexpr size_t kMaxStopSequenceBytes = 256;
constexpr size_t kMaxToolArgumentBytes = 4 * 1024 * 1024;
constexpr size_t kToolArgumentDeltaBytes = 4096;
constexpr size_t kMaxTextDeltaBytes = 8 * 1024;
constexpr size_t kErrorReserveBytes = 2048;
constexpr size_t kMinimumOutputBytes = 4096;
constexpr const char* kDoneFrame = "data: [DONE]\n\n";

[[noreturn]] void Invalid(const std::string& param, const std::string& message) {
    throw ApiError(400, "invalid_parameter", message, param);
}

// Returns a scalar's length, zero for a valid incomplete suffix, or -1 for an
// invalid sequence. Surrogates, overlong encodings and values above U+10FFFF
// are rejected before JsonCpp or the structured output parser sees them.
int ScalarLength(std::string_view value, size_t offset) {
    const auto first = static_cast<unsigned char>(value[offset]);
    if (first < 0x80) return 1;
    const int length = first >= 0xc2 && first <= 0xdf ? 2 : first >= 0xe0 && first <= 0xef ? 3
        : first >= 0xf0 && first <= 0xf4 ? 4 : -1;
    if (length < 0) return -1;
    for (int index = 1; index < length; ++index) {
        if (offset + static_cast<size_t>(index) >= value.size()) return 0;
        const auto byte = static_cast<unsigned char>(value[offset + index]);
        if (byte < 0x80 || byte > 0xbf) return -1;
        if (index == 1 && ((first == 0xe0 && byte < 0xa0) || (first == 0xed && byte > 0x9f) ||
                           (first == 0xf0 && byte < 0x90) || (first == 0xf4 && byte > 0x8f))) return -1;
    }
    return length;
}

bool ValidUtf8(std::string_view value) {
    for (size_t offset = 0; offset < value.size();) {
        const int length = ScalarLength(value, offset);
        if (length <= 0) return false;
        offset += static_cast<size_t>(length);
    }
    return true;
}

std::string SafeDiagnostic(std::string_view value, size_t maximum) {
    std::string output;
    output.reserve(std::min(value.size(), maximum));
    for (size_t offset = 0; offset < value.size();) {
        const int length = ScalarLength(value, offset);
        if (length <= 0) {
            if (output.size() == maximum) break;
            output.push_back('?');
            ++offset;
            continue;
        }
        if (static_cast<size_t>(length) > maximum - output.size()) break;
        if (length == 1 && static_cast<unsigned char>(value[offset]) < 0x20) output.push_back(' ');
        else output.append(value.data() + offset, static_cast<size_t>(length));
        offset += static_cast<size_t>(length);
    }
    return output;
}

std::string JsonText(const Json::Value& value) {
    Json::StreamWriterBuilder builder;
    builder["indentation"] = "";
    builder["commentStyle"] = "None";
    builder["emitUTF8"] = true;
    builder["useSpecialFloats"] = false;
    return Json::writeString(builder, value);
}

void ValidateJsonScalars(const Json::Value& value) {
    if (value.isString()) {
        if (!ValidUtf8(value.asString())) throw ApiError(400, "invalid_json", "JSON strings must contain valid Unicode");
    } else if (value.type() == Json::realValue) {
        if (!std::isfinite(value.asDouble())) throw ApiError(400, "invalid_json", "JSON numbers must be finite");
    } else if (value.isArray()) {
        for (const auto& child : value) ValidateJsonScalars(child);
    } else if (value.isObject()) {
        for (const auto& name : value.getMemberNames()) {
            if (!ValidUtf8(name)) throw ApiError(400, "invalid_json", "JSON member names must contain valid Unicode");
            ValidateJsonScalars(value[name]);
        }
    }
}

Json::Value ParseBody(std::string_view body, size_t maxBytes = kProtocolMaxBodyBytes) {
    if (body.size() > maxBytes) throw ApiError(413, "request_too_large", "Chat request body exceeds the configured byte limit");
    if (body.empty() || !ValidUtf8(body)) throw ApiError(400, "invalid_json", "Request body must be a UTF-8 JSON object");
    // JsonCpp's strict settings still accept some non-JSON lexical forms,
    // including unescaped controls in strings and leading-zero numbers.
    // The engine's existing simdjson dependency validates the entire grammar;
    // JsonCpp below additionally rejects duplicate keys after unescaping.
    simdjson::dom::parser syntaxParser;
    simdjson::dom::element syntaxRoot;
    if (syntaxParser.parse(body.data(), body.size()).get(syntaxRoot) != simdjson::SUCCESS) {
        throw ApiError(400, "invalid_json", "Request body must contain valid JSON strings, numbers and structure");
    }
    Json::CharReaderBuilder builder;
    builder["collectComments"] = false;
    builder["allowComments"] = false;
    builder["allowTrailingCommas"] = false;
    builder["strictRoot"] = true;
    builder["allowDroppedNullPlaceholders"] = false;
    builder["allowNumericKeys"] = false;
    builder["allowSingleQuotes"] = false;
    builder["stackLimit"] = 64;
    builder["failIfExtra"] = true;
    builder["rejectDupKeys"] = true;
    builder["allowSpecialFloats"] = false;
    builder["skipBom"] = false;
    const std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Json::Value root;
    std::string errors;
    bool parsed = false;
    try { parsed = reader->parse(body.data(), body.data() + body.size(), &root, &errors); }
    catch (const Json::Exception&) { throw ApiError(400, "invalid_json", "Request body exceeds the JSON structure limits"); }
    if (!parsed || !root.isObject()) {
        throw ApiError(400, "invalid_json", "Request body must be one strict JSON object without duplicate keys");
    }
    ValidateJsonScalars(root);
    return root;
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

void Fields(const Json::Value& object, std::initializer_list<std::string_view> allowed, const std::string& prefix = {}) {
    if (!object.isObject()) Invalid(prefix, "Expected a JSON object");
    for (const auto& name : object.getMemberNames()) {
        if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
            const auto parameter = prefix.empty() ? name : prefix + "." + name;
            throw ApiError(400, "unsupported_parameter",
                           "Unsupported parameter: '" + parameter + "'", parameter);
        }
    }
}

std::string String(const Json::Value& value, const std::string& param, bool empty = true, size_t maxBytes = kProtocolMaxBodyBytes) {
    if (!value.isString()) Invalid(param, "Expected a string");
    auto text = value.asString();
    if ((!empty && text.empty()) || text.size() > maxBytes) Invalid(param, "String is empty or exceeds its allowed length");
    return text;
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

std::string Identifier(const Json::Value& value, const std::string& param, size_t maximum = kMaxIdentifierBytes) {
    auto name = String(value, param, false, maximum);
    for (const unsigned char character : name) {
        if (!(character >= 'a' && character <= 'z') && !(character >= 'A' && character <= 'Z') &&
            !(character >= '0' && character <= '9') && character != '_' && character != '-' &&
            character != '.' && character != '/' && character != ':') {
            Invalid(param, "Identifiers may contain only ASCII letters, digits, underscores, hyphens, dots, slashes and colons");
        }
    }
    return name;
}

std::string ToolCallId(const Json::Value& value, const std::string& param, size_t maximum = kMaxToolCallIdBytes) {
    return String(value, param, false, maximum);
}

std::string ToolArguments(const Json::Value& value, const std::string& param) {
    const auto text = String(value, param, false, kMaxToolArgumentBytes);
    try { (void)ParseBody(text); return text; }
    catch (const ApiError&) { Invalid(param, "Function arguments must encode one strict JSON object"); }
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
                JsonText(function["parameters"]).size() > kMaxToolArgumentBytes)) {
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

std::string Trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    return std::string(text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1));
}

size_t LongestSuffixMatchingPrefix(std::string_view value, std::string_view marker) {
    if (marker.size() <= 1) return 0;
    const size_t maxLen = std::min(value.size(), marker.size() - 1);
    for (size_t len = maxLen; len > 0; --len) {
        if (value.compare(value.size() - len, len, marker.data(), len) == 0) {
            return len;
        }
    }
    return 0;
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

chat::ChatToolCall ParseToolEvent(
    const chat::StructuredStreamEvent& event,
    const std::string& requestId,
    const std::unordered_map<std::string, std::unordered_set<std::string>>& toolStringParams) {
    try {
        // The legacy parser deliberately recovers missing outer tags. HTTP
        // requires a complete block before publishing a callable object.
        constexpr std::string_view open = "<tool_call>", close = "</tool_call>";
        const auto& text = event.text;
        if (text.size() < open.size() + close.size() || text.compare(0, open.size(), open) != 0 ||
            text.compare(text.size() - close.size(), close.size(), close) != 0) Invalid("", "Incomplete tool block");
        const auto inner = Trim(std::string_view(text).substr(open.size(), text.size() - open.size() - close.size()));
        chat::ChatToolCall call;
        if (!inner.empty() && inner.front() == '{') {
            const auto json = ParseBody(inner, kProtocolMaxBodyBytes);
            Fields(json, {"id", "name", "arguments"});
            if (json.isMember("id")) ToolCallId(json["id"], "id", kMaxToolCallIdBytes);
            call.function.name = Identifier(json["name"], "name");
            // Qwen JSON templates use object arguments. Also accept a string
            // containing that object, as in a Chat Completions history call.
            if (json["arguments"].isObject()) {
                // Validate with the strict reader, but forward the original
                // object bytes. Re-serializing a DOM would round decimal
                // arguments to double precision or normalize signed zero.
                simdjson::ondemand::parser rawParser;
                const simdjson::padded_string padded(inner);
                simdjson::ondemand::document document;
                std::string_view arguments;
                if (rawParser.iterate(padded).get(document) != simdjson::SUCCESS ||
                    document["arguments"].raw_json().get(arguments) != simdjson::SUCCESS) Invalid("arguments", "Missing raw arguments");
                call.function.arguments_json = ToolArguments(Json::Value(std::string(arguments)), "arguments");
            } else {
                call.function.arguments_json = ToolArguments(json["arguments"], "arguments");
            }
        } else {
            if (event.tool_calls.size() != 1) Invalid("", "Malformed XML tool block");
            call = event.tool_calls.front();
            Identifier(Json::Value(call.function.name), "name");
            if (inner.rfind("<function=", 0) == 0) {
                const auto end = inner.find("</function>");
                if (end == std::string::npos || end + 11 != inner.size()) Invalid("", "Extra content in XML tool block");
            } else {
                // Reject permissive legacy prefix/suffix recovery, including
                // text after a self-closing named tag.
                const auto start = "<" + call.function.name;
                const auto end = inner.find('>');
                if (inner.rfind(start, 0) != 0 || end == std::string::npos ||
                    (end > 0 && inner[end - 1] == '/' && end + 1 != inner.size())) Invalid("", "Extra content in XML tool block");
            }
            if (const auto schemaIt = toolStringParams.find(call.function.name);
                schemaIt != toolStringParams.end() && !schemaIt->second.empty()) {
                chat::ChatToolCall typedCall;
                if (chat::parse_tool_call_content(inner, typedCall, schemaIt->second)) {
                    call.function.arguments_json = std::move(typedCall.function.arguments_json);
                }
            }
            call.function.arguments_json = ToolArguments(Json::Value(call.function.arguments_json), "arguments");
        }
        return call;
    } catch (const ApiError& error) {
        static const bool diagnostics = aila::env::read_int_raw("AILA_SERVER_TOOL_DIAGNOSTICS", 0) != 0;
        const size_t cap = diagnostics ? 4096u : 256u;
        const auto tailSrc = event.text.size() > cap ? event.text.substr(event.text.size() - cap) : event.text;
        const auto block = SafeDiagnostic(JsonText(Json::Value(tailSrc)), cap);
        AILA_LOG_WARN("[HTTP tools] request=%s reason=%s block_bytes=%zu tail=%s",
                      requestId.c_str(), error.what(), event.text.size(), block.c_str());
        throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: " + SafeDiagnostic(error.what(), 256));
    }
}

bool StartsInReasoning(const std::string& prompt) {
    const auto open = prompt.rfind("<think>");
    const auto close = prompt.rfind("</think>");
    if (open == std::string::npos || (close != std::string::npos && close > open)) return false;
    return prompt.find_first_not_of(" \t\r\n", open + 7) == std::string::npos;
}

Json::Value Usage(uint64_t prompt, uint64_t generated, uint64_t cached, uint64_t reasoningTokens) {
    Json::Value usage(Json::objectValue);
    usage["prompt_tokens"] = Json::UInt64(prompt);
    usage["completion_tokens"] = Json::UInt64(generated);
    usage["total_tokens"] = Json::UInt64(prompt + generated);
    if (cached) usage["prompt_tokens_details"]["cached_tokens"] = Json::UInt64(cached);
    usage["completion_tokens_details"]["reasoning_tokens"] = Json::UInt64(reasoningTokens);
    return usage;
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

class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {}

    bool Matched() const noexcept { return matched_; }

    std::string Push(std::string_view text) {
        if (stops_.empty()) return std::string(text);
        if (matched_ || text.empty()) return {};
        buffer_.append(text.data(), text.size());
        size_t earliestPos = std::string::npos;
        for (const auto& stop : stops_) {
            const size_t pos = buffer_.find(stop);
            if (pos != std::string::npos && (earliestPos == std::string::npos || pos < earliestPos)) {
                earliestPos = pos;
            }
        }
        if (earliestPos != std::string::npos) {
            matched_ = true;
            std::string prefix = buffer_.substr(0, earliestPos);
            buffer_.clear();
            return prefix;
        }
        size_t keep = 0;
        for (const auto& stop : stops_) {
            if (stop.size() <= 1) continue;
            const size_t maxPrefix = std::min(buffer_.size(), stop.size() - 1);
            for (size_t len = maxPrefix; len > keep; --len) {
                if (buffer_.compare(buffer_.size() - len, len, stop, 0, len) == 0) {
                    keep = len;
                    break;
                }
            }
        }
        const size_t emitLen = buffer_.size() - keep;
        std::string emitted = buffer_.substr(0, emitLen);
        buffer_.erase(0, emitLen);
        return emitted;
    }

    std::string Flush() {
        if (matched_ || buffer_.empty()) {
            buffer_.clear();
            return {};
        }
        std::string tail = std::move(buffer_);
        buffer_.clear();
        return tail;
    }

private:
    std::vector<std::string> stops_;
    std::string buffer_;
    bool matched_ = false;
};

ApiError CompletionError(const wire::Summary& summary, bool localFailure) {
    if (localFailure) return ApiError(502, "worker_connection_failed", "Inference output was interrupted or abandoned");
    const auto message = summary.message.empty() ? "Inference did not complete successfully" : summary.message;
    if (summary.endReason == wire::EndReason::RuntimeFault) return ApiError(503, "runtime_fault", message);
    if (summary.endReason == wire::EndReason::SchedulerStopped) return ApiError(503, "server_stopping", message);
    if (summary.endReason == wire::EndReason::OutputBackpressure) return ApiError(503, "output_backpressure", message);
    if (summary.status == wire::RequestStatus::Cancelled) return ApiError(409, "request_cancelled", message);
    return ApiError(500, "generation_failed", message);
}
} // namespace

ApiError::ApiError(int status, std::string errorCode, std::string message, std::string parameter)
    : std::runtime_error(std::move(message)), httpStatus(status), code(std::move(errorCode)), param(std::move(parameter)) {}

std::string ApiError::ToJson() const {
    Json::Value result(Json::objectValue);
    Json::Value error(Json::objectValue);
    error["message"] = SafeDiagnostic(what(), 512);
    const char* type = "invalid_request_error";
    if (httpStatus >= 500) {
        type = "server_error";
    } else if (httpStatus == 429) {
        type = "rate_limit_error";
    } else if (httpStatus == 401 || httpStatus == 403) {
        type = "authentication_error";
    } else if (httpStatus == 404) {
        type = "not_found_error";
    }
    error["type"] = type;
    error["code"] = SafeDiagnostic(code, 64);
    if (param.empty()) error["param"] = Json::nullValue;
    else error["param"] = SafeDiagnostic(param, 128);
    result["error"] = std::move(error);
    return JsonText(result);
}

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

    // Only this normalized object reaches the existing permissive ChatJson
    // reader; request-provided template kwargs and overrides never do.
    Json::Value normalized(Json::objectValue);
    Json::Value cleanMessages(Json::arrayValue);
    for (const auto& srcMsg : root["messages"]) {
        Json::Value message(Json::objectValue);
        message["role"] = srcMsg["role"];
        if (srcMsg.isMember("name") && !srcMsg["name"].isNull()) message["name"] = srcMsg["name"];
        if (srcMsg.isMember("tool_call_id") && !srcMsg["tool_call_id"].isNull()) {
            message["tool_call_id"] = srcMsg["tool_call_id"];
        }
        if (srcMsg.isMember("tool_calls") && !srcMsg["tool_calls"].isNull()) {
            Json::Value cleanCalls(Json::arrayValue);
            for (const auto& srcCall : srcMsg["tool_calls"]) {
                Json::Value call(Json::objectValue);
                call["id"] = srcCall["id"];
                call["type"] = srcCall["type"];
                Json::Value fn(Json::objectValue);
                fn["name"] = srcCall["function"]["name"];
                fn["arguments"] = srcCall["function"]["arguments"];
                call["function"] = std::move(fn);
                cleanCalls.append(std::move(call));
            }
            message["tool_calls"] = std::move(cleanCalls);
        }
        if (srcMsg.isMember("reasoning_content") && !srcMsg["reasoning_content"].isNull()) {
            message["reasoning_content"] = srcMsg["reasoning_content"];
        } else if (srcMsg.isMember("reasoning") && !srcMsg["reasoning"].isNull()) {
            if (srcMsg["reasoning"].isString()) {
                message["reasoning_content"] = srcMsg["reasoning"];
            } else if (srcMsg["reasoning"].isObject() &&
                       srcMsg["reasoning"].isMember("text") &&
                       srcMsg["reasoning"]["text"].isString()) {
                message["reasoning_content"] = srcMsg["reasoning"]["text"];
            }
        }
        const auto& srcContent = srcMsg["content"];
        if (srcContent.isNull()) {
            message["content"] = "";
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
            message["content"] = std::move(content);
        } else {
            message["content"] = srcContent;
        }
        cleanMessages.append(std::move(message));
    }
    normalized["messages"] = std::move(cleanMessages);
    if (root.isMember("tools") && !root["tools"].isNull()) {
        Json::Value cleanTools(Json::arrayValue);
        for (const auto& srcTool : root["tools"]) {
            Json::Value tool(Json::objectValue);
            tool["type"] = srcTool["type"];
            Json::Value fn(Json::objectValue);
            const auto& srcFn = srcTool["function"];
            fn["name"] = srcFn["name"];
            if (srcFn.isMember("description") && !srcFn["description"].isNull()) fn["description"] = srcFn["description"];
            if (srcFn.isMember("parameters") && !srcFn["parameters"].isNull()) fn["parameters"] = srcFn["parameters"];
            if (srcFn.isMember("strict") && !srcFn["strict"].isNull()) fn["strict"] = srcFn["strict"];
            tool["function"] = std::move(fn);
            cleanTools.append(std::move(tool));
        }
        normalized["tools"] = std::move(cleanTools);
    }
    if (root.isMember("tool_choice") && !root["tool_choice"].isNull()) {
        const auto& choice = root["tool_choice"];
        if (choice.isObject() && choice["type"].asString() == "allowed_tools") {
            normalized["tool_choice"] = choice["allowed_tools"]["mode"];
        } else if (choice.isObject() && choice["type"].asString() == "function") {
            Json::Value cleanChoice(Json::objectValue);
            cleanChoice["type"] = "function";
            cleanChoice["function"]["name"] = choice["function"]["name"];
            normalized["tool_choice"] = std::move(cleanChoice);
        } else {
            normalized["tool_choice"] = choice;
        }
    }
    normalized["chat_template_kwargs"]["enable_thinking"] = thinking;
    if (thinking && !requestedEffort.empty() && !effortIsOff) {
        normalized["chat_template_kwargs"]["reasoning_effort"] = requestedEffort;
    }
    std::string error;
    auto generationConfig = GenerationConfigFor(generation);
    if (core.thinkingBudget) generationConfig.thinking_budget_tokens = static_cast<int>(*core.thinkingBudget);
    if (!chat::parse_chat_request_json(JsonText(normalized), generationConfig, prepared.chatRequest, &error)) {
        throw ApiError(400, "invalid_messages", "Could not parse validated chat messages", "messages");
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
        if (settings.family == ModelFamily::Qwen4Exp &&
            aila::env::read_flag("AILA_Q4E_SYSTEM_TOOLS_CACHE", false)) {
            auto prefixRequest = renderRequest;
            auto boundary = std::find_if(prefixRequest.messages.begin(), prefixRequest.messages.end(),
                [](const chat::ChatMessage& m) {
                    return m.role != chat::ChatRole::System && m.role != chat::ChatRole::Developer;
                });
            // A nonempty explicit leading system block is required. Never infer a
            // boundary by matching two conversations or a user-controlled sentinel.
            if (boundary != prefixRequest.messages.begin()) {
                prefixRequest.messages.erase(boundary, prefixRequest.messages.end());
                auto prefixInput = input;
                prefixInput.request = &prefixRequest;
                chat::ChatFormatTextResult prefixRendered;
                std::string prefixError;
                if (chat::ChatFormatter{}.render_text(prefixInput, false, prefixRendered, &prefixError) &&
                    !prefixRendered.text.empty() &&
                    rendered.text.compare(0, prefixRendered.text.size(), prefixRendered.text) == 0) {
                    const auto prefixIds = tokenizer.encode(prefixRendered.text);
                    // Full token equality protects against BPE boundary merges.
                    // Admission is separate: small auxiliary requests cannot pin,
                    // while the audited host budget permits real 25k prefixes.
                    if (!prefixIds.empty() && prefixIds.size() <= 32768 && prefixIds.size() < ids.size() &&
                        std::equal(prefixIds.begin(), prefixIds.end(), ids.begin())) {
                        prepared.systemToolsPrefixIds.assign(prefixIds.begin(), prefixIds.end());
                    }
                }
            }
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

void FinalizeVisionChat(PreparedChat& prepared, const std::vector<uint32_t>& tokenCounts,
                        const Tokenizer& tokenizer, const ChatSettings& settings) {
    if (prepared.images.empty() || prepared.renderedPromptTemplate.empty() || prepared.visionSentinelPrefix.empty()) {
        throw ApiError(500, "vision_prompt_state_invalid", "Prepared chat does not contain pending vision images");
    }
    if (tokenCounts.size() != prepared.images.size()) {
        throw ApiError(500, "vision_segment_mismatch", "Encoded vision segment count does not match request image count");
    }
    std::string expanded = prepared.renderedPromptTemplate;
    for (size_t i = 0; i < tokenCounts.size(); ++i) {
        if (tokenCounts[i] == 0) {
            throw ApiError(500, "vision_segment_empty", "Encoded vision segment produced zero tokens");
        }
        const std::string sentinel = prepared.visionSentinelPrefix + std::to_string(i) + ">>";
        const size_t pos = expanded.find(sentinel);
        if (pos == std::string::npos) {
            throw ApiError(500, "vision_sentinel_missing", "Image placeholder missing from rendered chat template");
        }
        std::string replacement;
        replacement.reserve(32 + static_cast<size_t>(tokenCounts[i]) * 13);
        replacement += "<|vision_start|>";
        for (uint32_t t = 0; t < tokenCounts[i]; ++t) {
            replacement += "<|image_pad|>";
        }
        replacement += "<|vision_end|>";
        expanded.replace(pos, sentinel.size(), replacement);
    }
    const auto ids = tokenizer.encode(expanded);
    if (ids.empty() || ids.size() > settings.maxPromptTokens) {
        Invalid("messages", "Rendered multimodal prompt token count exceeds the server limit or is empty");
    }
    if (prepared.autoMaxNewTokens) {
        if (ids.size() >= settings.maxContextTokens) {
            throw ApiError(400, "context_length_exceeded",
                           "Multimodal prompt fills or exceeds the configured context",
                           "messages");
        }
        const uint32_t remaining = settings.maxContextTokens - static_cast<uint32_t>(ids.size());
        prepared.options.generation.maxNewTokens = std::min(settings.maxNewTokens, remaining);
        if (prepared.autoThinkingReserve && prepared.options.thinkingBudget) {
            const uint32_t maxNew = prepared.options.generation.maxNewTokens;
            if (maxNew < 4096) {
                prepared.options.thinkingBudget.reset();
                prepared.chatRequest.generation_config.thinking_budget_tokens = -1;
                prepared.autoThinkingReserve = false;
            } else {
                const uint32_t reserve = std::clamp<uint32_t>(maxNew / 4, 1024u, 8192u);
                prepared.options.thinkingBudget->maxTokens = maxNew - reserve;
                prepared.chatRequest.generation_config.thinking_budget_tokens =
                    static_cast<int>(prepared.options.thinkingBudget->maxTokens);
            }
        }
    } else if (ids.size() > settings.maxContextTokens ||
        prepared.options.generation.maxNewTokens > settings.maxContextTokens - ids.size()) {
        throw ApiError(400, "context_length_exceeded",
                       "Multimodal prompt and requested completion do not fit the configured context",
                       "max_completion_tokens");
    }
    prepared.promptIds.clear();
    prepared.promptIds.reserve(ids.size());
    for (const int token : ids) {
        if (token < 0 || token >= tokenizer.vocab_size()) {
            throw ApiError(500, "tokenizer_failed", "Tokenizer returned an invalid multimodal prompt token");
        }
        prepared.promptIds.push_back(static_cast<int32_t>(token));
    }
    prepared.visionTokenSpans.clear();
    const int imagePadId = tokenizer.special_token_id("<|image_pad|>");
    if (imagePadId >= 0) {
        std::vector<std::pair<size_t, size_t>> spans;
        spans.reserve(tokenCounts.size());
        for (size_t i = 0; i < prepared.promptIds.size();) {
            if (prepared.promptIds[i] != imagePadId) {
                ++i;
                continue;
            }
            size_t j = i + 1;
            while (j < prepared.promptIds.size() && prepared.promptIds[j] == imagePadId) ++j;
            spans.emplace_back(i, j);
            i = j;
        }
        bool spansValid = (spans.size() == tokenCounts.size());
        for (size_t i = 0; spansValid && i < spans.size(); ++i) {
            spansValid = ((spans[i].second - spans[i].first) == tokenCounts[i]);
        }
        if (spansValid) {
            prepared.visionTokenSpans = std::move(spans);
        }
    }
    prepared.renderedPromptTemplate.clear();
    prepared.renderedPromptTemplate.shrink_to_fit();
}

std::string ComputeSha256Hex(std::string_view data) {
    static constexpr std::array<uint32_t, 64> kRound = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    auto rotr = [](uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); };
    std::array<uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto compress = [&](const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + kRound[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
    size_t remaining = data.size();
    size_t offset = 0;
    while (remaining >= 64) {
        compress(bytes + offset);
        offset += 64;
        remaining -= 64;
    }
    uint8_t tail[128] = {};
    if (remaining > 0) std::memcpy(tail, bytes + offset, remaining);
    tail[remaining] = 0x80u;
    const size_t totalBlocks = (remaining + 1 + 8 <= 64) ? 1u : 2u;
    const uint64_t bitLen = static_cast<uint64_t>(data.size()) * 8ull;
    const size_t lenOffset = totalBlocks * 64 - 8;
    for (int i = 0; i < 8; ++i) {
        tail[lenOffset + static_cast<size_t>(i)] = static_cast<uint8_t>((bitLen >> (56 - i * 8)) & 0xffu);
    }
    compress(tail);
    if (totalBlocks == 2u) compress(tail + 64);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[static_cast<size_t>(i * 8 + j)] = kHex[(h[static_cast<size_t>(i)] >> (28 - j * 4)) & 0xfu];
        }
    }
    return out;
}

size_t ComputeMultimodalPrefixLcp(const std::vector<int32_t>& cachedTokens,
                                  const std::vector<VisionTokenSpan>& cachedSpans,
                                  const std::vector<int32_t>& promptTokens,
                                  const std::vector<VisionTokenSpan>& promptSpans,
                                  size_t maxPrefix) {
    const size_t limit = std::min({cachedTokens.size(), promptTokens.size(), maxPrefix});
    size_t lcp = 0;
    while (lcp < limit && cachedTokens[lcp] == promptTokens[lcp]) ++lcp;
    if (lcp == 0) return 0;

    size_t ci = 0;
    size_t pi = 0;
    while (true) {
        const bool hasC = (ci < cachedSpans.size() && cachedSpans[ci].startToken < lcp);
        const bool hasP = (pi < promptSpans.size() && promptSpans[pi].startToken < lcp);
        if (!hasC && !hasP) break;
        if (!hasC) {
            lcp = std::min(lcp, promptSpans[pi].startToken);
            break;
        }
        if (!hasP) {
            lcp = std::min(lcp, cachedSpans[ci].startToken);
            break;
        }
        const auto& cs = cachedSpans[ci];
        const auto& ps = promptSpans[pi];
        if (cs.startToken != ps.startToken || cs.endToken != ps.endToken || cs.sha256 != ps.sha256) {
            lcp = std::min(lcp, std::min(cs.startToken, ps.startToken));
            break;
        }
        if (cs.endToken > lcp) {
            // Never allow prefix reuse to terminate in the middle of an image span.
            lcp = std::min(lcp, cs.startToken);
            break;
        }
        ++ci;
        ++pi;
    }
    return lcp;
}

bool ExtractVisionProbePrefix(const PreparedChat& prepared,
                              const std::vector<std::string>& imageHashes,
                              const std::vector<std::optional<uint32_t>>& cachedTokenCounts,
                              const Tokenizer& tokenizer,
                              std::vector<int32_t>& outPromptIds,
                              std::vector<VisionTokenSpan>& outSpans) {
    outPromptIds.clear();
    outSpans.clear();
    if (prepared.images.empty() || prepared.renderedPromptTemplate.empty() ||
        prepared.visionSentinelPrefix.empty() ||
        imageHashes.size() != prepared.images.size() ||
        cachedTokenCounts.size() != prepared.images.size()) {
        return false;
    }
    size_t earliestMissPos = std::string::npos;
    for (size_t i = 0; i < prepared.images.size(); ++i) {
        if (cachedTokenCounts[i].has_value()) continue;
        const std::string sentinel = prepared.visionSentinelPrefix + std::to_string(i) + ">>";
        const size_t pos = prepared.renderedPromptTemplate.find(sentinel);
        if (pos == std::string::npos) return false;
        if (earliestMissPos == std::string::npos || pos < earliestMissPos) {
            earliestMissPos = pos;
        }
    }
    if (earliestMissPos == std::string::npos || earliestMissPos == 0) {
        return false;
    }
    std::string prefix = prepared.renderedPromptTemplate.substr(0, earliestMissPos);
    std::vector<std::pair<size_t, uint32_t>> prefixImages; // (imageIdx, tokenCount)
    for (size_t i = 0; i < prepared.images.size(); ++i) {
        const std::string sentinel = prepared.visionSentinelPrefix + std::to_string(i) + ">>";
        const size_t pos = prefix.find(sentinel);
        if (pos == std::string::npos) continue;
        if (!cachedTokenCounts[i].has_value() || *cachedTokenCounts[i] == 0) {
            return false;
        }
        const uint32_t count = *cachedTokenCounts[i];
        std::string replacement;
        replacement.reserve(32 + static_cast<size_t>(count) * 13);
        replacement += "<|vision_start|>";
        for (uint32_t t = 0; t < count; ++t) replacement += "<|image_pad|>";
        replacement += "<|vision_end|>";
        prefix.replace(pos, sentinel.size(), replacement);
        prefixImages.emplace_back(i, count);
    }
    if (prefix.empty()) return false;
    const auto ids = tokenizer.encode(prefix);
    if (ids.empty()) return false;
    outPromptIds.reserve(ids.size());
    for (const int token : ids) {
        if (token < 0 || token >= tokenizer.vocab_size()) {
            outPromptIds.clear();
            return false;
        }
        outPromptIds.push_back(static_cast<int32_t>(token));
    }
    if (!prefixImages.empty()) {
        const int imagePadId = tokenizer.special_token_id("<|image_pad|>");
        if (imagePadId < 0) {
            outPromptIds.clear();
            return false;
        }
        std::vector<std::pair<size_t, size_t>> runs;
        runs.reserve(prefixImages.size());
        for (size_t i = 0; i < outPromptIds.size();) {
            if (outPromptIds[i] != imagePadId) { ++i; continue; }
            size_t j = i + 1;
            while (j < outPromptIds.size() && outPromptIds[j] == imagePadId) ++j;
            runs.emplace_back(i, j);
            i = j;
        }
        if (runs.size() != prefixImages.size()) {
            outPromptIds.clear();
            return false;
        }
        outSpans.reserve(runs.size());
        for (size_t i = 0; i < runs.size(); ++i) {
            if (runs[i].second - runs[i].first != prefixImages[i].second) {
                outPromptIds.clear();
                outSpans.clear();
                return false;
            }
            outSpans.push_back(VisionTokenSpan{
                runs[i].first, runs[i].second, imageHashes[prefixImages[i].first]
            });
        }
    }
    return true;
}

std::string DecodeChatToken(const Tokenizer& tokenizer, const PreparedChat& prepared, int32_t tokenId) {
    if (!prepared.chatRequest.tools.empty() && prepared.chatRequest.tool_choice != chat::ToolChoice::None) {
        for (const char* marker : {"<tool_call>", "</tool_call>"}) {
            const int markerId = tokenizer.special_token_id(marker);
            if (markerId >= 0 && tokenId == markerId) return marker;
        }
    }
    return tokenizer.decode(tokenId);
}

struct ChatOutput::State {
    struct IncrementalToolState {
        enum class Mode {
            Inactive,
            Undecided,
            XmlStreaming,
            BufferedFallback
        };
        enum class XmlState {
            BetweenParams,
            ParamName,
            StringParamLeadingNewline,
            StringParamBody,
            BufferedParamBody,
            AfterFunction
        };

        Mode mode = Mode::Inactive;
        XmlState xmlState = XmlState::BetweenParams;
        std::string rawBlock;
        std::string buf;
        size_t paramScanOffset = 0;

        Json::ArrayIndex callIndex = 0;
        std::string callId;
        std::string funcName;
        const std::unordered_set<std::string>* stringParams = nullptr;
        std::unordered_set<std::string> seenParams;
        std::string pendingParamName;
        bool firstParam = true;
        std::string accumulatedArgs;
        std::string pendingArgDelta;
        bool emittedInitialDelta = false;

        bool Active() const noexcept { return mode != Mode::Inactive; }

        void Reset() {
            mode = Mode::Inactive;
            xmlState = XmlState::BetweenParams;
            rawBlock.clear();
            buf.clear();
            paramScanOffset = 0;
            callIndex = 0;
            callId.clear();
            funcName.clear();
            stringParams = nullptr;
            seenParams.clear();
            pendingParamName.clear();
            firstParam = true;
            accumulatedArgs.clear();
            pendingArgDelta.clear();
            emittedInitialDelta = false;
        }
    };

    ChatIdentity identity;
    bool stream;
    bool includeUsage;
    bool startsInReasoning;
    bool workerTokenized;
    uint64_t promptTokens;
    uint64_t cachedPromptTokens;
    uint32_t maxGenerated;
    size_t maximum;
    size_t normalLimit;
    size_t emittedBytes = 0;
    bool begun = false;
    bool roleEmitted = false;
    bool finished = false;
    bool isTextCompletion = false;
    bool echoPrompt = false;
    std::string rawPromptText;
    bool toolBlockSeen = false;
    bool extractTools;
    bool parallelToolCalls;
    bool requireTool;
    std::string forcedFunction;
    std::unordered_set<std::string> declaredTools;
    std::unordered_set<std::string> allowedTools;
    std::unordered_map<std::string, std::unordered_set<std::string>> toolStringParams;
    Json::Value toolCalls{Json::arrayValue};
    IncrementalToolState activeTool;
    std::optional<ApiError> failure;
    chat::StructuredStreamParser parser;
    StopMatcher stopMatcher;
    bool explicitTokenMode = false;
    uint64_t reasoningTokens = 0;
    std::string pendingUtf8;
    std::string rawText;
    std::string content;
    std::string reasoning;
    std::vector<std::string> warnings;
    ChatCompletion finalResult;

    State(ChatIdentity value, const PreparedChat& prepared, size_t limit)
        : identity(std::move(value)), stream(prepared.stream), includeUsage(prepared.includeUsage),
          startsInReasoning(!prepared.isTextCompletion && prepared.startsInReasoning),
          workerTokenized(prepared.workerTokenized),
          promptTokens(prepared.promptIds.size()),
          cachedPromptTokens(prepared.cachedPromptTokens),
          maxGenerated(prepared.options.generation.maxNewTokens), maximum(limit), normalLimit(limit - kErrorReserveBytes),
          isTextCompletion(prepared.isTextCompletion),
          echoPrompt(prepared.echoPrompt),
          rawPromptText(prepared.rawPromptText),
          extractTools(!prepared.isTextCompletion && !prepared.chatRequest.tools.empty() &&
                       prepared.chatRequest.tool_choice != chat::ToolChoice::None),
          parallelToolCalls(prepared.parallelToolCalls),
          requireTool(prepared.chatRequest.tool_choice == chat::ToolChoice::Required || prepared.chatRequest.tool_choice == chat::ToolChoice::Function),
          forcedFunction(prepared.chatRequest.tool_choice == chat::ToolChoice::Function ? prepared.chatRequest.tool_choice_function_name : ""),
          allowedTools(prepared.allowedTools.begin(), prepared.allowedTools.end()),
          stopMatcher(prepared.stopSequences) {
        for (const auto& tool : prepared.chatRequest.tools) {
            declaredTools.insert(tool.name);
            if (!tool.parameters_json.empty()) {
                Json::CharReaderBuilder builder;
                const std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
                Json::Value schema;
                std::string parseErr;
                if (reader->parse(tool.parameters_json.data(),
                                  tool.parameters_json.data() + tool.parameters_json.size(),
                                  &schema, &parseErr) &&
                    schema.isObject() && schema.isMember("properties") && schema["properties"].isObject()) {
                    std::unordered_set<std::string> stringProps;
                    const auto& props = schema["properties"];
                    for (const auto& propName : props.getMemberNames()) {
                        const auto& propDef = props[propName];
                        if (propDef.isObject() && propDef.isMember("type") &&
                            propDef["type"].isString() && propDef["type"].asString() == "string") {
                            stringProps.insert(propName);
                        }
                    }
                    if (!stringProps.empty()) {
                        toolStringParams.emplace(tool.name, std::move(stringProps));
                    }
                }
            }
        }
        if (startsInReasoning) {
            std::vector<chat::StructuredStreamEvent> ignored;
            parser.push("<think>", ignored);
        }
    }

    Json::Value Envelope(bool chunk) const {
        Json::Value result(Json::objectValue);
        result["id"] = identity.id;
        result["object"] = isTextCompletion
            ? "text_completion"
            : (chunk ? "chat.completion.chunk" : "chat.completion");
        result["created"] = Json::Int64(identity.createdUnixSeconds);
        result["model"] = identity.model;
        result["choices"] = Json::arrayValue;
        if (chunk && includeUsage) result["usage"] = Json::nullValue;
        return result;
    }

    void AddCompletionChunk(std::string_view text, std::vector<std::string>& frames, const char* finishReason = nullptr) {
        if (!stream) return;
        auto value = Envelope(true);
        Json::Value choice(Json::objectValue);
        choice["text"] = std::string(text);
        choice["index"] = 0;
        choice["logprobs"] = Json::nullValue;
        if (finishReason) choice["finish_reason"] = finishReason;
        else choice["finish_reason"] = Json::nullValue;
        value["choices"].append(std::move(choice));
        AddFrame(value, frames);
    }

    void EmitCompletionText(std::string_view text, std::vector<std::string>& frames) {
        if (text.empty()) return;
        for (size_t offset = 0; offset < text.size();) {
            size_t end = offset;
            while (end < text.size()) {
                const int length = ScalarLength(text, end);
                if (length <= 0) break;
                const size_t step = static_cast<size_t>(length);
                if (end > offset && end + step - offset > kMaxTextDeltaBytes) break;
                end += step;
            }
            if (end == offset) end = std::min(text.size(), offset + kMaxTextDeltaBytes);
            AddCompletionChunk(text.substr(offset, end - offset), frames);
            offset = end;
        }
    }

    void AddFrame(const Json::Value& value, std::vector<std::string>& frames) {
        auto frame = "data: " + JsonText(value) + "\n\n";
        if (frame.size() > normalLimit - emittedBytes) throw ApiError(502, "output_limit_exceeded", "Serialized chat output exceeds the configured byte limit");
        emittedBytes += frame.size();
        frames.push_back(std::move(frame));
    }

    void AddDelta(Json::Value delta, std::vector<std::string>& frames, const char* finishReason = nullptr) {
        if (!stream) return;
        if (!roleEmitted) {
            if (finishReason) {
                Json::Value roleDelta(Json::objectValue);
                roleDelta["role"] = "assistant";
                roleDelta["content"] = "";
                AddDelta(std::move(roleDelta), frames);
            } else {
                delta["role"] = "assistant";
                roleEmitted = true;
            }
        }
        auto value = Envelope(true);
        Json::Value choice(Json::objectValue);
        choice["index"] = 0;
        choice["delta"] = std::move(delta);
        if (finishReason) choice["finish_reason"] = finishReason;
        else choice["finish_reason"] = Json::nullValue;
        value["choices"].append(std::move(choice));
        AddFrame(value, frames);
    }

    std::vector<std::string> Begin() {
        std::vector<std::string> frames;
        if (begun || finished) return frames;
        if (failure) throw *failure;
        if (isTextCompletion) {
            if (stream && echoPrompt && !rawPromptText.empty()) {
                EmitCompletionText(rawPromptText, frames);
            }
            begun = true;
            return frames;
        }
        // #52: Defer assistant role to the first real content/reasoning/tool delta so
        // prefill latency is not masked by an immediate role-only SSE chunk. Empty
        // completions emit the role frame immediately before the terminal delta.
        begun = true;
        return frames;
    }

    void FlushDelta(std::string& text, const std::string& field, std::vector<std::string>& frames) {
        if (text.empty()) return;
        if (!stream) {
            text.clear();
            return;
        }
        // Split large deltas on UTF-8 scalar boundaries so a single SSE frame
        // never approaches MaxFrameBytes even when unextracted tool blocks flush.
        for (size_t offset = 0; offset < text.size();) {
            size_t end = offset;
            while (end < text.size()) {
                const int length = ScalarLength(text, end);
                if (length <= 0) break;
                const size_t step = static_cast<size_t>(length);
                if (end > offset && end + step - offset > kMaxTextDeltaBytes) break;
                end += step;
            }
            if (end == offset) {
                end = std::min(text.size(), offset + kMaxTextDeltaBytes);
            }
            Json::Value delta(Json::objectValue);
            delta[field] = text.substr(offset, end - offset);
            AddDelta(delta, frames);
            offset = end;
        }
        text.clear();
    }

    void FlushContentBeforeToolCall(std::string& deltaText,
                                    std::string& deltaField,
                                    std::vector<std::string>& frames) {
        const std::string tail = stopMatcher.Flush();
        if (!tail.empty()) {
            if (!deltaText.empty() && deltaField != "content") FlushDelta(deltaText, deltaField, frames);
            deltaField = "content";
            deltaText += tail;
            content += tail;
        }
        FlushDelta(deltaText, deltaField, frames);
    }

    void ValidateToolCallName(const std::string& name) const {
        try {
            Identifier(Json::Value(name), "name");
        } catch (const ApiError& error) {
            throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: " + SafeDiagnostic(error.what(), 256));
        }
        if (!declaredTools.count(name)) {
            throw ApiError(502, "invalid_tool_call", "Model called a function that was not declared in tools");
        }
        if ((!allowedTools.empty() && !allowedTools.count(name)) ||
            (!forcedFunction.empty() && name != forcedFunction) ||
            (!parallelToolCalls && !toolCalls.empty())) {
            throw ApiError(502, "tool_choice_violation", "Model output violates tool_choice or parallel_tool_calls");
        }
        if (toolCalls.size() >= kMaxTools) {
            throw ApiError(502, "tool_call_limit_exceeded", "Model returned more than 512 function calls");
        }
    }

    void FlushToolArgDeltas(std::vector<std::string>& frames) {
        if (!stream || activeTool.pendingArgDelta.empty()) return;
        const auto& pending = activeTool.pendingArgDelta;
        for (size_t offset = 0; offset < pending.size();) {
            size_t end = offset;
            while (end < pending.size()) {
                const int length = ScalarLength(pending, end);
                if (length <= 0) break;
                const size_t step = static_cast<size_t>(length);
                if (end > offset && end + step - offset > kToolArgumentDeltaBytes) break;
                if (end == offset && step > kToolArgumentDeltaBytes) break;
                end += step;
            }
            if (end == offset) {
                end = std::min(pending.size(), offset + kToolArgumentDeltaBytes);
            }
            Json::Value deltaCall(Json::objectValue);
            deltaCall["index"] = activeTool.callIndex;
            if (!activeTool.emittedInitialDelta) {
                deltaCall["id"] = activeTool.callId;
                deltaCall["type"] = "function";
                deltaCall["function"]["name"] = activeTool.funcName;
                activeTool.emittedInitialDelta = true;
            }
            deltaCall["function"]["arguments"] = pending.substr(offset, end - offset);
            Json::Value delta(Json::objectValue);
            delta["tool_calls"].append(std::move(deltaCall));
            AddDelta(delta, frames);
            offset = end;
        }
        activeTool.pendingArgDelta.clear();
    }

    void QueueToolArgBytes(std::string_view bytes, std::vector<std::string>& frames) {
        if (bytes.size() > kMaxToolArgumentBytes - activeTool.accumulatedArgs.size()) {
            throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Function arguments exceed the 4 MiB limit");
        }
        activeTool.accumulatedArgs.append(bytes.data(), bytes.size());
        if (stream) {
            activeTool.pendingArgDelta.append(bytes.data(), bytes.size());
            if (activeTool.pendingArgDelta.size() >= kToolArgumentDeltaBytes) {
                FlushToolArgDeltas(frames);
            }
        }
    }

    void EmitBufferedToolBlock(std::string&& rawBlock,
                               std::string& deltaText,
                               std::string& deltaField,
                               std::vector<std::string>& frames) {
        chat::StructuredStreamEvent syntheticEvent;
        syntheticEvent.type = chat::StructuredStreamEventType::ToolCallDelta;
        syntheticEvent.text = std::move(rawBlock);
        constexpr std::string_view kOpen = "<tool_call>", kClose = "</tool_call>";
        if (syntheticEvent.text.size() >= kOpen.size() + kClose.size() &&
            syntheticEvent.text.compare(0, kOpen.size(), kOpen) == 0 &&
            syntheticEvent.text.compare(syntheticEvent.text.size() - kClose.size(), kClose.size(), kClose) == 0) {
            const auto inner = Trim(std::string_view(syntheticEvent.text).substr(
                kOpen.size(), syntheticEvent.text.size() - kOpen.size() - kClose.size()));
            chat::ChatToolCall parsedCall;
            if (!inner.empty() && inner.front() != '{' &&
                chat::parse_tool_call_content(std::string(inner), parsedCall)) {
                syntheticEvent.tool_calls.push_back(std::move(parsedCall));
            }
        }
        FlushContentBeforeToolCall(deltaText, deltaField, frames);
        AddTool(syntheticEvent, frames);
    }

    void AdvanceXmlToolBody(std::vector<std::string>& frames, bool closed) {
        constexpr std::string_view kParamOpen = "<parameter=";
        constexpr std::string_view kParamClose = "</parameter>";
        constexpr std::string_view kFuncClose = "</function>";

        auto trimLeadingAsciiWs = [](std::string& text) {
            size_t ws = 0;
            while (ws < text.size() &&
                   (text[ws] == ' ' || text[ws] == '\t' || text[ws] == '\r' || text[ws] == '\n')) {
                ++ws;
            }
            if (ws > 0) text.erase(0, ws);
        };

        for (;;) {
            switch (activeTool.xmlState) {
            case IncrementalToolState::XmlState::BetweenParams: {
                trimLeadingAsciiWs(activeTool.buf);
                if (activeTool.buf.empty()) {
                    if (closed) {
                        throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Missing </function> in XML tool block");
                    }
                    return;
                }
                if (activeTool.buf.size() < kFuncClose.size() &&
                    kFuncClose.compare(0, activeTool.buf.size(), activeTool.buf) == 0) {
                    if (closed) {
                        throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Missing </function> in XML tool block");
                    }
                    return;
                }
                if (activeTool.buf.size() < kParamOpen.size() &&
                    kParamOpen.compare(0, activeTool.buf.size(), activeTool.buf) == 0) {
                    if (closed) {
                        throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Missing </function> in XML tool block");
                    }
                    return;
                }
                if (activeTool.buf.compare(0, kFuncClose.size(), kFuncClose) == 0) {
                    activeTool.buf.erase(0, kFuncClose.size());
                    activeTool.xmlState = IncrementalToolState::XmlState::AfterFunction;
                    continue;
                }
                if (activeTool.buf.compare(0, kParamOpen.size(), kParamOpen) == 0) {
                    activeTool.buf.erase(0, kParamOpen.size());
                    activeTool.paramScanOffset = 0;
                    activeTool.xmlState = IncrementalToolState::XmlState::ParamName;
                    continue;
                }
                throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Malformed XML tool block");
            }
            case IncrementalToolState::XmlState::ParamName: {
                const size_t gt = activeTool.buf.find('>');
                if (gt == std::string::npos) {
                    if (closed) {
                        throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Unclosed <parameter> tag");
                    }
                    if (activeTool.buf.size() > kMaxToolArgumentBytes) {
                        throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Parameter name exceeds maximum length");
                    }
                    return;
                }
                std::string paramName = Trim(std::string_view(activeTool.buf.data(), gt));
                if (paramName.empty()) {
                    throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Empty XML parameter name");
                }
                activeTool.buf.erase(0, gt + 1);
                activeTool.paramScanOffset = 0;
                const bool isDuplicate = !activeTool.seenParams.insert(paramName).second;
                const bool isStringParam = activeTool.stringParams && activeTool.stringParams->count(paramName) > 0;
                if (!isDuplicate && isStringParam) {
                    std::string prefix;
                    prefix.reserve(paramName.size() + 6);
                    if (!activeTool.firstParam) prefix.push_back(',');
                    prefix.push_back('"');
                    prefix += chat::escape_json_string(paramName);
                    prefix += "\":\"";
                    activeTool.firstParam = false;
                    QueueToolArgBytes(prefix, frames);
                    activeTool.xmlState = IncrementalToolState::XmlState::StringParamLeadingNewline;
                } else {
                    activeTool.pendingParamName = std::move(paramName);
                    activeTool.xmlState = IncrementalToolState::XmlState::BufferedParamBody;
                }
                continue;
            }
            case IncrementalToolState::XmlState::StringParamLeadingNewline: {
                if (activeTool.buf.empty()) {
                    if (closed) {
                        throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Unclosed <parameter> in XML tool block");
                    }
                    return;
                }
                if (activeTool.buf[0] == '\n') {
                    activeTool.buf.erase(0, 1);
                } else if (activeTool.buf[0] == '\r') {
                    if (activeTool.buf.size() == 1 && !closed) {
                        return;
                    }
                    if (activeTool.buf.size() >= 2 && activeTool.buf[1] == '\n') {
                        activeTool.buf.erase(0, 2);
                    } else {
                        activeTool.buf.erase(0, 1);
                    }
                }
                activeTool.paramScanOffset = 0;
                activeTool.xmlState = IncrementalToolState::XmlState::StringParamBody;
                continue;
            }
            case IncrementalToolState::XmlState::StringParamBody: {
                const size_t close = activeTool.buf.find(kParamClose, activeTool.paramScanOffset);
                if (close != std::string::npos) {
                    std::string_view rawVal(activeTool.buf.data(), close);
                    if (!rawVal.empty() && rawVal.back() == '\n') {
                        rawVal.remove_suffix(1);
                        if (!rawVal.empty() && rawVal.back() == '\r') {
                            rawVal.remove_suffix(1);
                        }
                    } else if (!rawVal.empty() && rawVal.back() == '\r') {
                        rawVal.remove_suffix(1);
                    }
                    const std::string escaped = chat::escape_json_string(rawVal);
                    QueueToolArgBytes(escaped, frames);
                    QueueToolArgBytes("\"", frames);
                    activeTool.buf.erase(0, close + kParamClose.size());
                    activeTool.paramScanOffset = 0;
                    activeTool.xmlState = IncrementalToolState::XmlState::BetweenParams;
                    continue;
                }
                if (closed) {
                    throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Unclosed <parameter> in XML tool block");
                }
                const size_t tagHold = LongestSuffixMatchingPrefix(activeTool.buf, kParamClose);
                size_t safeEnd = activeTool.buf.size() - tagHold;
                if (safeEnd >= 2 && activeTool.buf[safeEnd - 2] == '\r' && activeTool.buf[safeEnd - 1] == '\n') {
                    safeEnd -= 2;
                } else if (safeEnd >= 1 && (activeTool.buf[safeEnd - 1] == '\n' || activeTool.buf[safeEnd - 1] == '\r')) {
                    safeEnd -= 1;
                }
                if (safeEnd > 0) {
                    const std::string escaped = chat::escape_json_string(std::string_view(activeTool.buf.data(), safeEnd));
                    QueueToolArgBytes(escaped, frames);
                    activeTool.buf.erase(0, safeEnd);
                }
                activeTool.paramScanOffset = 0;
                return;
            }
            case IncrementalToolState::XmlState::BufferedParamBody: {
                const size_t close = activeTool.buf.find(kParamClose, activeTool.paramScanOffset);
                if (close == std::string::npos) {
                    if (closed) {
                        throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Unclosed <parameter> in XML tool block");
                    }
                    if (activeTool.accumulatedArgs.size() + activeTool.buf.size() > kMaxToolArgumentBytes + 64) {
                        throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Function arguments exceed the 4 MiB limit");
                    }
                    activeTool.paramScanOffset = activeTool.buf.size() > (kParamClose.size() - 1)
                        ? activeTool.buf.size() - (kParamClose.size() - 1)
                        : 0;
                    return;
                }
                const std::string_view rawVal(activeTool.buf.data(), close);
                const bool forceString = activeTool.stringParams && activeTool.stringParams->count(activeTool.pendingParamName) > 0;
                const std::string jsonVal = chat::format_xml_parameter_json_value(rawVal, forceString);
                std::string delta;
                delta.reserve(activeTool.pendingParamName.size() + jsonVal.size() + 8);
                if (!activeTool.firstParam) delta.push_back(',');
                delta.push_back('"');
                delta += chat::escape_json_string(activeTool.pendingParamName);
                delta += "\":";
                delta += jsonVal;
                activeTool.firstParam = false;
                QueueToolArgBytes(delta, frames);
                activeTool.buf.erase(0, close + kParamClose.size());
                activeTool.paramScanOffset = 0;
                activeTool.pendingParamName.clear();
                activeTool.xmlState = IncrementalToolState::XmlState::BetweenParams;
                continue;
            }
            case IncrementalToolState::XmlState::AfterFunction: {
                trimLeadingAsciiWs(activeTool.buf);
                if (!activeTool.buf.empty()) {
                    throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Extra content in XML tool block");
                }
                if (!closed) {
                    return;
                }
                QueueToolArgBytes("}", frames);
                FlushToolArgDeltas(frames);
                std::string validatedArgs;
                try {
                    validatedArgs = ToolArguments(Json::Value(activeTool.accumulatedArgs), "arguments");
                } catch (const ApiError& error) {
                    throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: " + SafeDiagnostic(error.what(), 256));
                }
                Json::Value value(Json::objectValue);
                value["id"] = activeTool.callId;
                value["type"] = "function";
                value["function"]["name"] = activeTool.funcName;
                value["function"]["arguments"] = std::move(validatedArgs);
                toolCalls.append(std::move(value));
                activeTool.Reset();
                return;
            }
            }
        }
    }

    void HandleToolSinkChunk(std::string_view chunk,
                             bool closed,
                             std::string& deltaText,
                             std::string& deltaField,
                             std::vector<std::string>& frames) {
        if (!activeTool.Active()) {
            activeTool.mode = IncrementalToolState::Mode::Undecided;
            activeTool.rawBlock = "<tool_call>";
        }

        if (activeTool.mode == IncrementalToolState::Mode::BufferedFallback) {
            if (!chunk.empty()) activeTool.rawBlock.append(chunk.data(), chunk.size());
            if (closed) {
                activeTool.rawBlock += "</tool_call>";
                std::string block = std::move(activeTool.rawBlock);
                activeTool.Reset();
                EmitBufferedToolBlock(std::move(block), deltaText, deltaField, frames);
            }
            return;
        }

        if (activeTool.mode == IncrementalToolState::Mode::XmlStreaming) {
            if (!chunk.empty()) activeTool.buf.append(chunk.data(), chunk.size());
            AdvanceXmlToolBody(frames, closed);
            return;
        }

        // Mode::Undecided
        if (!chunk.empty()) {
            activeTool.rawBlock.append(chunk.data(), chunk.size());
            activeTool.buf.append(chunk.data(), chunk.size());
        }
        size_t pos = 0;
        while (pos < activeTool.buf.size() &&
               (activeTool.buf[pos] == ' ' || activeTool.buf[pos] == '\t' ||
                activeTool.buf[pos] == '\r' || activeTool.buf[pos] == '\n')) {
            ++pos;
        }
        if (pos > 0) {
            activeTool.buf.erase(0, pos);
        }
        if (activeTool.buf.empty()) {
            if (closed) {
                activeTool.rawBlock += "</tool_call>";
                std::string block = std::move(activeTool.rawBlock);
                activeTool.Reset();
                EmitBufferedToolBlock(std::move(block), deltaText, deltaField, frames);
            }
            return;
        }

        constexpr std::string_view kFuncOpen = "<function=";
        if (activeTool.buf.size() < kFuncOpen.size()) {
            if (kFuncOpen.compare(0, activeTool.buf.size(), activeTool.buf) == 0 && !closed) {
                return;
            }
            activeTool.buf.clear();
            activeTool.mode = IncrementalToolState::Mode::BufferedFallback;
            if (closed) {
                activeTool.rawBlock += "</tool_call>";
                std::string block = std::move(activeTool.rawBlock);
                activeTool.Reset();
                EmitBufferedToolBlock(std::move(block), deltaText, deltaField, frames);
            }
            return;
        }

        if (activeTool.buf.compare(0, kFuncOpen.size(), kFuncOpen) != 0) {
            activeTool.buf.clear();
            activeTool.mode = IncrementalToolState::Mode::BufferedFallback;
            if (closed) {
                activeTool.rawBlock += "</tool_call>";
                std::string block = std::move(activeTool.rawBlock);
                activeTool.Reset();
                EmitBufferedToolBlock(std::move(block), deltaText, deltaField, frames);
            }
            return;
        }

        const size_t gt = activeTool.buf.find('>', kFuncOpen.size());
        if (gt == std::string::npos) {
            if (closed) {
                activeTool.buf.clear();
                activeTool.rawBlock += "</tool_call>";
                std::string block = std::move(activeTool.rawBlock);
                activeTool.Reset();
                EmitBufferedToolBlock(std::move(block), deltaText, deltaField, frames);
            }
            return;
        }

        std::string funcName = Trim(std::string_view(activeTool.buf.data() + kFuncOpen.size(), gt - kFuncOpen.size()));
        ValidateToolCallName(funcName);

        FlushContentBeforeToolCall(deltaText, deltaField, frames);

        activeTool.mode = IncrementalToolState::Mode::XmlStreaming;
        activeTool.xmlState = IncrementalToolState::XmlState::BetweenParams;
        activeTool.rawBlock.clear();
        activeTool.buf.erase(0, gt + 1);
        activeTool.paramScanOffset = 0;
        activeTool.callIndex = toolCalls.size();
        activeTool.callId = "call_" + identity.id + "_" + std::to_string(activeTool.callIndex);
        activeTool.funcName = std::move(funcName);
        if (const auto it = toolStringParams.find(activeTool.funcName); it != toolStringParams.end()) {
            activeTool.stringParams = &it->second;
        } else {
            activeTool.stringParams = nullptr;
        }
        activeTool.seenParams.clear();
        activeTool.pendingParamName.clear();
        activeTool.firstParam = true;
        activeTool.accumulatedArgs.clear();
        activeTool.pendingArgDelta.clear();
        activeTool.emittedInitialDelta = false;
        QueueToolArgBytes("{", frames);
        // Emit initial metadata delta immediately when <function=NAME> closes.
        FlushToolArgDeltas(frames);
        AdvanceXmlToolBody(frames, closed);
    }

    void AddTool(const chat::StructuredStreamEvent& event, std::vector<std::string>& frames) {
        const auto call = ParseToolEvent(event, identity.id, toolStringParams);
        ValidateToolCallName(call.function.name);
        const auto index = toolCalls.size();
        Json::Value value(Json::objectValue);
        value["id"] = "call_" + identity.id + "_" + std::to_string(index);
        value["type"] = "function";
        value["function"]["name"] = call.function.name;
        value["function"]["arguments"] = call.function.arguments_json;
        toolCalls.append(value);
        if (!stream) return;
        // Validate the complete arguments before streaming. Bound each delta
        // independently of model tokenization and JSON escaping so it fits
        // the HTTP handoff's 16 KiB frame limit. Only the first carries ID/name.
        const auto& arguments = call.function.arguments_json;
        for (size_t offset = 0; offset < arguments.size();) {
            size_t end = offset;
            while (end < arguments.size()) {
                const auto length = static_cast<size_t>(ScalarLength(arguments, end));
                if (end + length - offset > kToolArgumentDeltaBytes) break;
                end += length;
            }
            Json::Value deltaCall(Json::objectValue);
            deltaCall["index"] = index;
            if (offset == 0) {
                deltaCall["id"] = value["id"];
                deltaCall["type"] = "function";
                deltaCall["function"]["name"] = call.function.name;
            }
            deltaCall["function"]["arguments"] = arguments.substr(offset, end - offset);
            Json::Value delta(Json::objectValue);
            delta["tool_calls"].append(std::move(deltaCall));
            AddDelta(delta, frames);
            offset = end;
        }
    }

    bool AppendEvents(const std::vector<chat::StructuredStreamEvent>& events, std::string& deltaText,
                      std::string& deltaField, std::vector<std::string>& frames, bool& sawReasoningDelta) {
        for (const auto& event : events) {
            if (event.type != chat::StructuredStreamEventType::ContentDelta &&
                event.type != chat::StructuredStreamEventType::ReasoningDelta &&
                event.type != chat::StructuredStreamEventType::ToolCallDelta) continue;
            if (event.type == chat::StructuredStreamEventType::ToolCallDelta && extractTools) {
                FlushContentBeforeToolCall(deltaText, deltaField, frames);
                AddTool(event, frames);
                continue;
            }
            const bool isReasoning = event.type == chat::StructuredStreamEventType::ReasoningDelta;
            if (isReasoning) {
                sawReasoningDelta = true;
                if (!deltaText.empty() && deltaField != "reasoning_content") FlushDelta(deltaText, deltaField, frames);
                deltaField = "reasoning_content";
                deltaText += event.text;
                reasoning += event.text;
                continue;
            }
            if (event.type == chat::StructuredStreamEventType::ToolCallDelta) toolBlockSeen = true;
            const std::string emitted = stopMatcher.Push(event.text);
            if (!emitted.empty()) {
                if (!deltaText.empty() && deltaField != "content") FlushDelta(deltaText, deltaField, frames);
                deltaField = "content";
                deltaText += emitted;
                content += emitted;
            }
            if (stopMatcher.Matched()) {
                return true;
            }
        }
        return false;
    }

    std::vector<std::string> Push(std::string_view bytes, bool singleToken = false) {
        if (finished) throw ApiError(500, "completion_finished", "Chat output has already finished");
        if (failure) throw *failure;
        if (singleToken) explicitTokenMode = true;
        if (stopMatcher.Matched()) return {};
        if (bytes.size() > normalLimit - rawText.size()) throw ApiError(502, "output_limit_exceeded", "Generated text exceeds the configured byte limit");
        if (!bytes.empty()) rawText.append(bytes.data(), bytes.size());
        std::string input = std::move(pendingUtf8);
        pendingUtf8.clear();
        if (!bytes.empty()) input.append(bytes.data(), bytes.size());
        auto frames = Begin();
        if (isTextCompletion) {
            std::string validChunk;
            for (size_t offset = 0; offset < input.size();) {
                const int length = ScalarLength(input, offset);
                if (length < 0) throw ApiError(502, "invalid_utf8_output", "Model output contains invalid UTF-8");
                if (length == 0) { pendingUtf8.assign(input, offset, std::string::npos); break; }
                validChunk.append(input, offset, static_cast<size_t>(length));
                offset += static_cast<size_t>(length);
            }
            if (!validChunk.empty()) {
                const std::string emitted = stopMatcher.Push(validChunk);
                if (!emitted.empty()) {
                    content += emitted;
                    if (stream) EmitCompletionText(emitted, frames);
                }
            }
            return frames;
        }
        std::vector<chat::StructuredStreamEvent> events;
        std::string deltaText;
        std::string deltaField;
        const bool wasInReasoning = parser.in_reasoning();
        bool sawReasoningDelta = false;
        const bool useToolSink = stream && extractTools;
        auto toolSink = [&](std::string_view chunk, bool closed) {
            HandleToolSinkChunk(chunk, closed, deltaText, deltaField, frames);
        };
        // Isolate each tag delimiter so completing a marker never also strips
        // whitespace from the following tokenizer fragment. Ordinary UTF-8
        // runs are batched to avoid quadratic rescans of a long tool block.
        for (size_t offset = 0; offset < input.size();) {
            const int length = ScalarLength(input, offset);
            if (length < 0) throw ApiError(502, "invalid_utf8_output", "Model output contains invalid UTF-8");
            if (length == 0) { pendingUtf8.assign(input, offset, std::string::npos); break; }
            size_t end = offset + static_cast<size_t>(length);
            if (input[offset] != '<' && input[offset] != '>') {
                while (end < input.size() && input[end] != '<' && input[end] != '>') {
                    const int nextLength = ScalarLength(input, end);
                    if (nextLength < 0) throw ApiError(502, "invalid_utf8_output", "Model output contains invalid UTF-8");
                    if (nextLength == 0) break;
                    end += static_cast<size_t>(nextLength);
                }
            }
            events.clear();
            if (useToolSink) {
                parser.push_with_tool_sink(input.substr(offset, end - offset), events, toolSink);
            } else {
                parser.push(input.substr(offset, end - offset), events);
            }
            const bool stopHit = AppendEvents(events, deltaText, deltaField, frames, sawReasoningDelta);
            if (stopHit) break;
            offset = end;
        }
        if (singleToken && !bytes.empty() && (wasInReasoning || parser.in_reasoning() || sawReasoningDelta)) {
            ++reasoningTokens;
        }
        FlushDelta(deltaText, deltaField, frames);
        if (activeTool.mode == IncrementalToolState::Mode::XmlStreaming) {
            FlushToolArgDeltas(frames);
        }
        return frames;
    }

    ChatCompletion Snapshot() const {
        auto result = finalResult;
        result.sseFrames.clear();
        return result;
    }

    ChatCompletion Fail(const ApiError& error) {
        if (finished) return Snapshot();
        ChatCompletion result;
        result.json = error.ToJson();
        result.httpStatus = error.httpStatus;
        result.failed = true;
        result.errorSummary = error.code + ": " + error.what();
        result.warnings = warnings;
        if (result.json.size() + 8 + std::char_traits<char>::length(kDoneFrame) > kErrorReserveBytes) {
            result.json = ApiError(500, "server_error", "Chat generation failed").ToJson();
        }
        if (stream) {
            result.sseFrames.push_back("data: " + result.json + "\n\n");
            result.sseFrames.emplace_back(kDoneFrame);
            for (const auto& frame : result.sseFrames) emittedBytes += frame.size();
        }
        finished = true;
        finalResult = result;
        finalResult.sseFrames.clear();
        return result;
    }

    ChatCompletion Finish(const wire::Summary& summary, bool localFailure) {
        if (finished) return Snapshot();
        if (failure) return Fail(*failure);
        const bool stopSuccess = stopMatcher.Matched() && !localFailure &&
            (summary.status == wire::RequestStatus::Completed ||
             (summary.status == wire::RequestStatus::Cancelled &&
              summary.endReason == wire::EndReason::Cancelled &&
              !summary.errorCode && summary.message.empty()));
        if (localFailure || (summary.status != wire::RequestStatus::Completed && !stopSuccess)) {
            return Fail(CompletionError(summary, localFailure));
        }
        wire::ValidationError validation;
        // A long-context request exceeds the default/hello wire bounds, so the
        // summary is validated against the prepared prompt and generation
        // capacities instead of the legacy 4096/1024 defaults.
        const uint64_t effectivePromptTokens =
            workerTokenized ? static_cast<uint64_t>(summary.promptTokensProcessed) : promptTokens;
        wire::Limits summaryLimits;
        if (workerTokenized) {
            const auto absolute = wire::absolute_limits();
            if (effectivePromptTokens > absolute.maxPromptTokens) {
                return Fail(ApiError(502, "invalid_completion_summary", "Worker completion counts or status do not match the request"));
            }
            summaryLimits.maxPromptTokens = static_cast<uint32_t>(std::max<uint64_t>(1, effectivePromptTokens));
        } else {
            summaryLimits.maxPromptTokens = static_cast<uint32_t>(std::min<uint64_t>(promptTokens,
                (std::numeric_limits<uint32_t>::max)()));
        }
        summaryLimits.maxGeneratedTokens = maxGenerated;
        if (!wire::validate_summary(summary, validation, summaryLimits) ||
            (!workerTokenized && summary.promptTokensProcessed != promptTokens) ||
            summary.generatedTokens > maxGenerated) {
            return Fail(ApiError(502, "invalid_completion_summary", "Worker completion counts or status do not match the request"));
        }
        if (!stopMatcher.Matched() && !pendingUtf8.empty() && summary.endReason != wire::EndReason::Length) {
            return Fail(ApiError(502, "invalid_utf8_output", "Model output ended inside a UTF-8 character"));
        }
        try {
            auto frames = Begin();
            bool truncatedStreamedToolCall = false;
            if (isTextCompletion) {
                if (!stopMatcher.Matched() && !pendingUtf8.empty()) {
                    rawText.resize(rawText.size() - pendingUtf8.size());
                    pendingUtf8.clear();
                    auto replacementFrames = Push("\xef\xbf\xbd");
                    for (auto& frame : replacementFrames) frames.push_back(std::move(frame));
                }
                if (!stopMatcher.Matched()) {
                    const std::string tail = stopMatcher.Flush();
                    if (!tail.empty()) {
                        content += tail;
                        if (stream) EmitCompletionText(tail, frames);
                    }
                }
                const char* reason = stopMatcher.Matched() ? "stop"
                    : summary.endReason == wire::EndReason::Length ? "length" : "stop";
                auto value = Envelope(false);
                Json::Value choice(Json::objectValue);
                choice["text"] = echoPrompt ? (rawPromptText + content) : content;
                choice["index"] = 0;
                choice["logprobs"] = Json::nullValue;
                choice["finish_reason"] = reason;
                value["choices"].append(std::move(choice));
                value["usage"] = Usage(effectivePromptTokens, summary.generatedTokens, cachedPromptTokens, 0);
                ChatCompletion result;
                result.json = JsonText(value);
                if (!stream && result.json.size() > normalLimit) {
                    throw ApiError(502, "output_limit_exceeded", "Serialized completion output exceeds the configured byte limit");
                }
                if (stream) {
                    AddCompletionChunk("", frames, reason);
                    if (includeUsage) {
                        auto usageChunk = Envelope(true);
                        usageChunk["usage"] = Usage(effectivePromptTokens, summary.generatedTokens, cachedPromptTokens, 0);
                        AddFrame(usageChunk, frames);
                    }
                    const size_t doneBytes = std::char_traits<char>::length(kDoneFrame);
                    if (doneBytes > normalLimit - emittedBytes) {
                        throw ApiError(502, "output_limit_exceeded", "Serialized completion output exceeds the configured byte limit");
                    }
                    emittedBytes += doneBytes;
                    frames.emplace_back(kDoneFrame);
                }
                result.sseFrames = std::move(frames);
                result.warnings = warnings;
                finished = true;
                finalResult = result;
                finalResult.sseFrames.clear();
                return result;
            }
            if (!stopMatcher.Matched()) {
                if (!pendingUtf8.empty()) {
                    // A token limit can stop byte-level BPE halfway through a
                    // valid scalar. Replace that suffix once, without inventing a
                    // token, and use the regular parser/quota path for both SSE
                    // and the final JSON. Invalid sequences already failed Push.
                    rawText.resize(rawText.size() - pendingUtf8.size());
                    pendingUtf8.clear();
                    auto replacementFrames = Push("\xef\xbf\xbd");
                    for (auto& frame : replacementFrames) frames.push_back(std::move(frame));
                }
                if (!stopMatcher.Matched()) {
                    std::vector<chat::StructuredStreamEvent> events;
                    std::string tailText;
                    std::string tailField;
                    const bool endedInReasoning = parser.in_reasoning();
                    if (stream && extractTools &&
                        activeTool.mode == IncrementalToolState::Mode::XmlStreaming &&
                        summary.endReason == wire::EndReason::Length) {
                        FlushToolArgDeltas(frames);
                        activeTool.Reset();
                        truncatedStreamedToolCall = true;
                        if (warnings.size() < 4) {
                            warnings.emplace_back("Truncated streamed XML tool_call block at token limit");
                        }
                    } else {
                        if (stream && extractTools) {
                            auto finishSink = [&](std::string_view chunk, bool closed) {
                                // StructuredStreamParser only holds a partial prefix of "</tool_call>"
                                // in State::ToolCall. When StopToken arrives mid-closing-tag after
                                // a parameter or </function>, retain the fragment for the incomplete-block
                                // handler below instead of throwing a mid-stream malformed XML error.
                                constexpr std::string_view kToolCloseTag = "</tool_call>";
                                if (!closed &&
                                    activeTool.mode == IncrementalToolState::Mode::XmlStreaming &&
                                    (activeTool.xmlState == IncrementalToolState::XmlState::BetweenParams ||
                                     activeTool.xmlState == IncrementalToolState::XmlState::AfterFunction) &&
                                    !chunk.empty() && chunk.size() < kToolCloseTag.size() &&
                                    kToolCloseTag.compare(0, chunk.size(), chunk) == 0) {
                                    activeTool.buf.append(chunk.data(), chunk.size());
                                    return;
                                }
                                HandleToolSinkChunk(chunk, closed, tailText, tailField, frames);
                            };
                            parser.finish_with_tool_sink(events, finishSink);
                        } else {
                            parser.finish(events);
                        }
                        if (extractTools && summary.endReason == wire::EndReason::StopToken) {
                            constexpr std::string_view kOpenTag = "<tool_call>", kCloseTag = "</tool_call>";
                            constexpr std::string_view kFuncOpen = "<function=", kFuncClose = "</function>";
                            constexpr std::string_view kParamClose = "</parameter>";
                            for (auto& event : events) {
                                if (event.type != chat::StructuredStreamEventType::ToolCallDelta) continue;
                                if (event.text.size() < kOpenTag.size() ||
                                    event.text.compare(0, kOpenTag.size(), kOpenTag) != 0) continue;
                                if (event.text.size() >= kOpenTag.size() + kCloseTag.size() &&
                                    event.text.compare(event.text.size() - kCloseTag.size(), kCloseTag.size(), kCloseTag) == 0) {
                                    continue;
                                }
                                const std::string inner = Trim(std::string_view(event.text).substr(kOpenTag.size()));
                                if (inner.rfind(kFuncOpen, 0) == 0 &&
                                    inner.size() >= kFuncClose.size() &&
                                    inner.compare(inner.size() - kFuncClose.size(), kFuncClose.size(), kFuncClose) == 0) {
                                    chat::ChatToolCall parsedCall;
                                    if (chat::parse_tool_call_content(inner, parsedCall)) {
                                        event.text = std::string(kOpenTag) + inner + std::string(kCloseTag);
                                        event.tool_calls.clear();
                                        event.tool_calls.push_back(std::move(parsedCall));
                                        if (warnings.size() < 4) {
                                            warnings.emplace_back("Recovered complete XML tool_call block missing closing </tool_call> at stop_token");
                                        }
                                    }
                                } else if (inner.rfind(kFuncOpen, 0) == 0 &&
                                           inner.size() >= kParamClose.size() &&
                                           inner.compare(inner.size() - kParamClose.size(), kParamClose.size(), kParamClose) == 0) {
                                    const std::string closedInner = inner + std::string(kFuncClose);
                                    chat::ChatToolCall parsedCall;
                                    if (chat::parse_tool_call_content(closedInner, parsedCall)) {
                                        event.text = std::string(kOpenTag) + closedInner + std::string(kCloseTag);
                                        event.tool_calls.clear();
                                        event.tool_calls.push_back(std::move(parsedCall));
                                        if (warnings.size() < 4) {
                                            warnings.emplace_back("Recovered complete XML tool_call block missing closing </function></tool_call> at stop_token");
                                        }
                                    }
                                } else if (inner.size() >= 2 && inner.front() == '{' && inner.back() == '}') {
                                    try {
                                        (void)ParseBody(inner, kProtocolMaxBodyBytes);
                                        event.text = std::string(kOpenTag) + inner + std::string(kCloseTag);
                                        if (warnings.size() < 4) {
                                            warnings.emplace_back("Recovered complete JSON tool_call block missing closing </tool_call> at stop_token");
                                        }
                                    } catch (...) {
                                        // Malformed JSON stays unclosed and fails strict validation below.
                                    }
                                }
                            }
                        }
                        if ((summary.endReason == wire::EndReason::Length ||
                             (summary.endReason == wire::EndReason::StopToken && !requireTool)) &&
                            extractTools) {
                            constexpr std::string_view kCloseTag = "</tool_call>";
                            for (auto& event : events) {
                                if (event.type == chat::StructuredStreamEventType::ToolCallDelta &&
                                    (event.text.size() < kCloseTag.size() ||
                                     event.text.compare(event.text.size() - kCloseTag.size(), kCloseTag.size(), kCloseTag) != 0)) {
                                    if (summary.endReason == wire::EndReason::StopToken) {
                                        const std::string tailRaw = event.text.size() > 256
                                            ? event.text.substr(event.text.size() - 256)
                                            : event.text;
                                        AILA_LOG_WARN(
                                            "[HTTP tools] request=%s reason=Incomplete tool block mode=0 stop_token_id=%d block_bytes=%zu degraded=content tail=%s",
                                            identity.id.c_str(),
                                            summary.stopTokenId.value_or(-1),
                                            event.text.size(),
                                            JsonText(Json::Value(SafeDiagnostic(tailRaw, 256))).c_str());
                                    }
                                    event.type = chat::StructuredStreamEventType::ContentDelta;
                                    event.tool_calls.clear();
                                    if (warnings.size() < 4) {
                                        warnings.emplace_back(summary.endReason == wire::EndReason::Length
                                            ? "Truncated unclosed tool_call block at token limit; retained as content"
                                            : "Truncated unclosed tool_call block at stop_token; retained as content");
                                    }
                                }
                            }
                        }
                        bool ignoredReasoning = false;
                        AppendEvents(events, tailText, tailField, frames, ignoredReasoning);
                        if (stream && extractTools && activeTool.Active()) {
                            if (summary.endReason == wire::EndReason::Length) {
                                if (!activeTool.emittedInitialDelta) {
                                    const std::string unclosedText = std::move(activeTool.rawBlock);
                                    activeTool.Reset();
                                    if (!unclosedText.empty()) {
                                        const std::string emitted = stopMatcher.Push(unclosedText);
                                        if (!emitted.empty()) {
                                            if (!tailText.empty() && tailField != "content") {
                                                FlushDelta(tailText, tailField, frames);
                                            }
                                            tailField = "content";
                                            tailText += emitted;
                                            content += emitted;
                                        }
                                    }
                                    if (warnings.size() < 4) {
                                        warnings.emplace_back("Truncated unclosed tool_call block at token limit; retained as content");
                                    }
                                } else {
                                    FlushToolArgDeltas(frames);
                                    activeTool.Reset();
                                    truncatedStreamedToolCall = true;
                                    if (warnings.size() < 4) {
                                        warnings.emplace_back("Truncated streamed XML tool_call block at token limit");
                                    }
                                }
                            } else {
                                // On StopToken, recover if the model finished a complete, valid
                                // tool call and only omitted the trailing </tool_call> (or
                                // </function></tool_call> after closed parameters) right before EOS.
                                bool recovered = false;
                                if (summary.endReason == wire::EndReason::StopToken &&
                                    activeTool.mode == IncrementalToolState::Mode::XmlStreaming) {
                                    const std::string trimmedBuf = Trim(activeTool.buf);
                                    if (activeTool.xmlState == IncrementalToolState::XmlState::AfterFunction &&
                                        trimmedBuf.empty()) {
                                        activeTool.buf.clear();
                                        AdvanceXmlToolBody(frames, true);
                                        if (warnings.size() < 4) {
                                            warnings.emplace_back("Recovered complete XML tool_call block missing closing </tool_call> at stop_token");
                                        }
                                        recovered = true;
                                    } else if (activeTool.xmlState == IncrementalToolState::XmlState::BetweenParams &&
                                               !activeTool.firstParam && trimmedBuf.empty()) {
                                        activeTool.buf.clear();
                                        activeTool.xmlState = IncrementalToolState::XmlState::AfterFunction;
                                        AdvanceXmlToolBody(frames, true);
                                        if (warnings.size() < 4) {
                                            warnings.emplace_back("Recovered complete XML tool_call block missing closing </function></tool_call> at stop_token");
                                        }
                                        recovered = true;
                                    }
                                } else if (summary.endReason == wire::EndReason::StopToken &&
                                           activeTool.mode == IncrementalToolState::Mode::BufferedFallback) {
                                    constexpr std::string_view kOpenTag = "<tool_call>";
                                    if (activeTool.rawBlock.size() > kOpenTag.size() &&
                                        activeTool.rawBlock.compare(0, kOpenTag.size(), kOpenTag) == 0) {
                                        const std::string inner = Trim(std::string_view(activeTool.rawBlock).substr(kOpenTag.size()));
                                        if (inner.size() >= 2 && inner.front() == '{' && inner.back() == '}') {
                                            bool validJson = false;
                                            try {
                                                (void)ParseBody(inner, kProtocolMaxBodyBytes);
                                                validJson = true;
                                            } catch (...) {}
                                            if (validJson) {
                                                std::string block = std::string(kOpenTag) + inner + "</tool_call>";
                                                activeTool.Reset();
                                                EmitBufferedToolBlock(std::move(block), tailText, tailField, frames);
                                                if (warnings.size() < 4) {
                                                    warnings.emplace_back("Recovered complete JSON tool_call block missing closing </tool_call> at stop_token");
                                                }
                                                recovered = true;
                                            }
                                        }
                                    }
                                }
                                if (!recovered) {
                                    const std::string& diagSrc = !activeTool.buf.empty()
                                        ? activeTool.buf
                                        : (!activeTool.rawBlock.empty() ? activeTool.rawBlock : activeTool.accumulatedArgs);
                                    const std::string tailRaw = diagSrc.size() > 256
                                        ? diagSrc.substr(diagSrc.size() - 256)
                                        : diagSrc;
                                    const bool degradeOnStop = !requireTool && summary.endReason == wire::EndReason::StopToken;
                                    const char* degradeMode = !degradeOnStop ? "error"
                                        : (!activeTool.emittedInitialDelta ? "content" : "stop");
                                    AILA_LOG_WARN(
                                        "[HTTP tools] request=%s reason=Incomplete tool block mode=%d xml_state=%d func=%s emitted_initial=%d stop_token_id=%d buf_bytes=%zu args_bytes=%zu degraded=%s tail=%s",
                                        identity.id.c_str(),
                                        static_cast<int>(activeTool.mode),
                                        static_cast<int>(activeTool.xmlState),
                                        activeTool.funcName.empty() ? "-" : activeTool.funcName.c_str(),
                                        activeTool.emittedInitialDelta ? 1 : 0,
                                        summary.stopTokenId.value_or(-1),
                                        activeTool.buf.size(),
                                        activeTool.accumulatedArgs.size(),
                                        degradeMode,
                                        JsonText(Json::Value(SafeDiagnostic(tailRaw, 256))).c_str());
                                    if (degradeOnStop) {
                                        if (!activeTool.emittedInitialDelta) {
                                            const std::string unclosedText = std::move(activeTool.rawBlock);
                                            activeTool.Reset();
                                            if (!unclosedText.empty()) {
                                                const std::string emitted = stopMatcher.Push(unclosedText);
                                                if (!emitted.empty()) {
                                                    if (!tailText.empty() && tailField != "content") {
                                                        FlushDelta(tailText, tailField, frames);
                                                    }
                                                    tailField = "content";
                                                    tailText += emitted;
                                                    content += emitted;
                                                }
                                            }
                                            if (warnings.size() < 4) {
                                                warnings.emplace_back("Truncated unclosed tool_call block at stop_token; retained as content");
                                            }
                                        } else {
                                            FlushToolArgDeltas(frames);
                                            activeTool.Reset();
                                            truncatedStreamedToolCall = true;
                                            if (warnings.size() < 4) {
                                                warnings.emplace_back("Truncated streamed XML tool_call block at stop_token");
                                            }
                                        }
                                    } else {
                                        activeTool.Reset();
                                        throw ApiError(502, "invalid_tool_call", "Model tool output is invalid: Incomplete tool block");
                                    }
                                }
                            }
                        }
                    }
                    if (!stopMatcher.Matched()) {
                        const std::string held = stopMatcher.Flush();
                        if (!held.empty()) {
                            if (!tailText.empty() && tailField != "content") FlushDelta(tailText, tailField, frames);
                            tailField = "content";
                            tailText += held;
                            content += held;
                        }
                    }
                    FlushDelta(tailText, tailField, frames);
                    if (endedInReasoning && content.empty() && toolCalls.empty() && !stopMatcher.Matched()) {
                        if (warnings.size() < 4) {
                            warnings.emplace_back("unclosed_thinking=true: generation ended inside <think> with no visible content or tool calls");
                        }
                    }
                }
            }
            if (requireTool && toolCalls.empty() && !truncatedStreamedToolCall) {
                throw ApiError(502, "tool_choice_violation", "Model did not return the required function call");
            }
            if (!extractTools) {
                // Preserve the existing no-tools/none response, including raw
                // unsolicited tool blocks and bounded recovery diagnostics.
                auto parsed = chat::parse_assistant_output(startsInReasoning ? "<think>" + rawText : rawText);
                if (toolBlockSeen || !parsed.tool_calls.empty()) warnings.emplace_back("Unsolicited tool_call output was retained as text; no tool was executed");
                for (const auto& warning : parsed.warnings) {
                    if (warnings.size() == 4) break;
                    warnings.push_back(SafeDiagnostic(warning, 256));
                }
            }
            const char* reason = stopMatcher.Matched() ? "stop"
                : summary.endReason == wire::EndReason::Length ? "length"
                : truncatedStreamedToolCall ? "stop"
                : !toolCalls.empty() ? "tool_calls" : "stop";
            uint64_t finalReasoningTokens = 0;
            if (explicitTokenMode) {
                finalReasoningTokens = std::min<uint64_t>(reasoningTokens, summary.generatedTokens);
            } else if (!reasoning.empty() && summary.generatedTokens > 0) {
                const uint64_t visibleBytes = static_cast<uint64_t>(reasoning.size() + content.size());
                if (visibleBytes == static_cast<uint64_t>(reasoning.size()) && toolCalls.empty()) {
                    finalReasoningTokens = summary.generatedTokens;
                } else {
                    const uint64_t denom = std::max<uint64_t>(1, static_cast<uint64_t>(rawText.size()));
                    finalReasoningTokens = (summary.generatedTokens * static_cast<uint64_t>(reasoning.size()) + denom / 2) / denom;
                    if (finalReasoningTokens == 0) finalReasoningTokens = 1;
                    finalReasoningTokens = std::min<uint64_t>(finalReasoningTokens, summary.generatedTokens);
                }
            }
            auto value = Envelope(false);
            Json::Value message(Json::objectValue);
            message["role"] = "assistant";
            message["content"] = content.empty() && !toolCalls.empty() ? Json::Value(Json::nullValue) : Json::Value(content);
            message["reasoning_content"] = reasoning;
            if (!toolCalls.empty()) message["tool_calls"] = toolCalls;
            Json::Value choice(Json::objectValue);
            choice["index"] = 0;
            choice["message"] = std::move(message);
            choice["finish_reason"] = reason;
            value["choices"].append(std::move(choice));
            value["usage"] = Usage(effectivePromptTokens, summary.generatedTokens, cachedPromptTokens, finalReasoningTokens);
            ChatCompletion result;
            result.json = JsonText(value);
            if (!stream && result.json.size() > normalLimit) throw ApiError(502, "output_limit_exceeded", "Serialized chat output exceeds the configured byte limit");
            if (stream) {
                AddDelta(Json::Value(Json::objectValue), frames, reason);
                if (includeUsage) {
                    auto usageChunk = Envelope(true);
                    usageChunk["usage"] = Usage(effectivePromptTokens, summary.generatedTokens, cachedPromptTokens, finalReasoningTokens);
                    AddFrame(usageChunk, frames);
                }
                const size_t doneBytes = std::char_traits<char>::length(kDoneFrame);
                if (doneBytes > normalLimit - emittedBytes) throw ApiError(502, "output_limit_exceeded", "Serialized chat output exceeds the configured byte limit");
                emittedBytes += doneBytes;
                frames.emplace_back(kDoneFrame);
            }
            result.sseFrames = std::move(frames);
            result.warnings = warnings;
            finished = true;
            finalResult = result;
            finalResult.sseFrames.clear();
            return result;
        } catch (const ApiError& error) { return Fail(error); }
    }
};

ChatOutput::ChatOutput(ChatIdentity identity, const PreparedChat& prepared, size_t maxOutputBytes) {
    if (maxOutputBytes < kMinimumOutputBytes || identity.id.empty() || identity.id.size() > 128 ||
        identity.model.empty() || identity.model.size() > 256 || identity.createdUnixSeconds < 0 ||
        !ValidUtf8(identity.id) || !ValidUtf8(identity.model) ||
        (!prepared.workerTokenized && prepared.promptIds.empty())) {
        throw ApiError(500, "invalid_server_configuration", "Invalid chat response identity or output budget");
    }
    state_ = std::make_unique<State>(std::move(identity), prepared, maxOutputBytes);
}
ChatOutput::~ChatOutput() = default;
ChatOutput::ChatOutput(ChatOutput&&) noexcept = default;
ChatOutput& ChatOutput::operator=(ChatOutput&&) noexcept = default;

std::vector<std::string> ChatOutput::Begin() {
    try { return state_->Begin(); }
    catch (const ApiError& error) { state_->failure = error; throw; }
}
std::vector<std::string> ChatOutput::PushText(std::string_view bytes) {
    try { return state_->Push(bytes, false); }
    catch (const ApiError& error) { state_->failure = error; throw; }
}
std::vector<std::string> ChatOutput::PushToken(std::string_view bytes) {
    try { return state_->Push(bytes, true); }
    catch (const ApiError& error) { state_->failure = error; throw; }
}
bool ChatOutput::StopSequenceMatched() const noexcept { return state_ && state_->stopMatcher.Matched(); }
ChatCompletion ChatOutput::Finish(const wire::Summary& summary, bool localFailure) { return state_->Finish(summary, localFailure); }
ChatCompletion ChatOutput::Fail(const ApiError& error) { return state_->Fail(error); }

} // namespace aila::server
