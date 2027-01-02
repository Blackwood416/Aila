#include "../TestEnvUtils.hpp"
#include "server/ChatCodec.hpp"
#include "server/ServerJson.hpp"
#include "utils/Tokenizer.hpp"

#include <json/json.h>
#include <simdjson.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace aila::server;
namespace wire = aila::ipc::v2;
namespace fs = std::filesystem;

void Expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Function>
ApiError ExpectError(Function function, int status, const std::string& code = {},
                     const std::string& param = {}) {
    try { function(); }
    catch (const ApiError& error) {
        Expect(error.httpStatus == status, "Unexpected HTTP status for " + error.code + ": " + error.what());
        Expect(code.empty() || error.code == code, "Unexpected API error code: " + error.code + ", expected " + code);
        Expect(param.empty() || error.param == param, "Unexpected error parameter: " + error.param);
        return error;
    }
    throw std::runtime_error("Expected ApiError was not thrown");
}

std::string Serialize(const Json::Value& value) {
    Json::StreamWriterBuilder builder;
    builder["indentation"] = "";
    builder["emitUTF8"] = true;
    return Json::writeString(builder, value);
}

Json::Value Parse(std::string_view text) {
    simdjson::dom::parser syntax;
    simdjson::dom::element element;
    Expect(syntax.parse(text.data(), text.size()).get(element) == simdjson::SUCCESS,
           "Output is not valid UTF-8 JSON");
    Json::CharReaderBuilder builder;
    builder["failIfExtra"] = true;
    builder["rejectDupKeys"] = true;
    const std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Json::Value value;
    std::string error;
    Expect(reader->parse(text.data(), text.data() + text.size(), &value, &error), "Could not read output JSON: " + error);
    return value;
}

std::string Utf8(unsigned codepoint) {
    std::string text;
    if (codepoint <= 0x7f) text.push_back(static_cast<char>(codepoint));
    else if (codepoint <= 0x7ff) {
        text.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
        text.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else if (codepoint <= 0xffff) {
        text.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
        text.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
        text.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else {
        text.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
        text.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
        text.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
        text.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    }
    return text;
}

std::string Bytes(std::initializer_list<unsigned> bytes) {
    std::string result;
    for (unsigned byte : bytes) result.push_back(static_cast<char>(byte));
    return result;
}

class TempDirectory {
public:
    TempDirectory() : parent_(fs::canonical(fs::temp_directory_path())) {
        std::random_device random;
        for (int attempt = 0; attempt < 32; ++attempt) {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            const auto candidate = parent_ / ("aila-chat-codec-" + std::to_string(stamp) + "-" + std::to_string(random()));
            if (fs::create_directory(candidate)) {
                path = fs::canonical(candidate);
                return;
            }
        }
        throw std::runtime_error("Could not create an isolated tokenizer test directory");
    }
    ~TempDirectory() {
        // Only remove the uniquely created, owned directory under the resolved
        // temp root; never derive deletion targets from model/request paths.
        std::error_code error;
        if (!path.empty() && path.is_absolute() && path.parent_path() == parent_ &&
            path.filename().string().rfind("aila-chat-codec-", 0) == 0) fs::remove_all(path, error);
    }
    TempDirectory(const TempDirectory&) = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;
    fs::path path;
private:
    fs::path parent_;
};

void Write(const fs::path& path, const std::string& text) {
    std::ofstream output(path, std::ios::binary);
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    Expect(output.good(), "Could not write tokenizer fixture " + path.string());
}

const char* TrustedTemplate() {
    return "TRUSTED|{%- for message in messages -%}"
           "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}"
           "{%- endfor -%}{%- if add_generation_prompt -%}"
           "{{- '<|im_start|>assistant\\n' -}}"
           "{%- if enable_thinking -%}{{- '<think>\\n' -}}"
           "{%- else -%}{{- '<think>\\n</think>\\n' -}}{%- endif -%}{%- endif -%}";
}

void WriteTokenizer(const fs::path& path, const std::string& chatTemplate, bool withEos = true) {
    fs::create_directory(path);
    Json::Value vocab(Json::objectValue);
    unsigned extra = 256;
    for (unsigned byte = 0; byte < 256; ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        vocab[Utf8(visible ? byte : extra++)] = byte;
    }
    Json::Value tokenizer(Json::objectValue);
    tokenizer["added_tokens"] = Json::arrayValue;
    const std::vector<std::string> special = {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"};
    for (size_t index = 0; index < special.size(); ++index) {
        if (!withEos && (index == 1 || index == 2)) continue;
        Json::Value token(Json::objectValue);
        token["content"] = special[index];
        token["id"] = static_cast<Json::UInt>(256 + index);
        token["special"] = true;
        tokenizer["added_tokens"].append(std::move(token));
    }
    Json::Value config(Json::objectValue);
    config["chat_template"] = chatTemplate;
    config["eos_token"] = "<|im_end|>";
    config["added_tokens_decoder"] = Json::objectValue;
    Write(path / "vocab.json", Serialize(vocab));
    Write(path / "merges.txt", "#version: 0.2\n");
    Write(path / "tokenizer.json", Serialize(tokenizer));
    Write(path / "tokenizer_config.json", Serialize(config));
}

void WriteHybridTokenizer(const fs::path& path, bool withVision) {
    WriteTokenizer(path, "");
    // Retain the real Qwen3.5-0.8B/4B marker IDs in an otherwise tiny byte
    // vocabulary. This catches accidental use of Qwen3's hard-coded IDs
    // without requiring checkpoints or a GPU in the CPU test suite.
    Json::Value tokenizer(Json::objectValue);
    tokenizer["added_tokens"] = Json::arrayValue;
    const std::vector<std::pair<const char*, int>> markers = {
        {"<|endoftext|>", 248044}, {"<|im_start|>", 248045}, {"<|im_end|>", 248046},
        {"<|vision_start|>", 248053}, {"<|vision_end|>", 248054}, {"<|image_pad|>", 248056},
        {"<tool_call>", 248058}, {"</tool_call>", 248059},
        {"<think>", 248068}, {"</think>", 248069}
    };
    for (const auto& [content, id] : markers) {
        Json::Value token(Json::objectValue);
        token["content"] = content;
        token["id"] = id;
        token["special"] = id != 248068 && id != 248069 && id != 248058 && id != 248059;
        tokenizer["added_tokens"].append(std::move(token));
    }
    Write(path / "tokenizer.json", Serialize(tokenizer));

    // Metadata mirrors the text-only and vision-dense export layouts. These
    // tests cover the tokenizer/HTTP boundary, not Worker weight loading.
    Json::Value textConfig(Json::objectValue);
    textConfig["model_type"] = "qwen3_5_text";
    textConfig["eos_token_id"] = 248044;
    Json::Value config = textConfig;
    if (withVision) {
        config = Json::objectValue;
        config["model_type"] = "qwen3_5";
        config["architectures"].append("Qwen3_5ForConditionalGeneration");
        config["text_config"] = textConfig;
        config["vision_config"]["model_type"] = "qwen3_5_vision";
    } else {
        config["architectures"].append("Qwen3_5ForCausalLM");
    }
    Write(path / "config.json", Serialize(config));
}

struct Fixture {
    TempDirectory directory;
    Tokenizer tokenizer;
    Tokenizer fallback;
    Tokenizer noEos;
    Tokenizer brokenTemplate;
    Tokenizer hybrid;
    Tokenizer hybridVision;
    ChatSettings settings;

    Fixture() {
        settings.modelId = "tiny-qwen";
        WriteTokenizer(directory.path / "trusted", TrustedTemplate());
        WriteTokenizer(directory.path / "fallback", "");
        WriteTokenizer(directory.path / "no-eos", "safe", false);
        WriteTokenizer(directory.path / "broken", "{{");
        WriteHybridTokenizer(directory.path / "hybrid-text", false);
        WriteHybridTokenizer(directory.path / "hybrid-vision", true);
        Expect(tokenizer.load((directory.path / "trusted").string()), "Could not load trusted tokenizer fixture");
        Expect(fallback.load((directory.path / "fallback").string()), "Could not load fallback tokenizer fixture");
        Expect(noEos.load((directory.path / "no-eos").string()), "Could not load tokenizer without EOS");
        Expect(brokenTemplate.load((directory.path / "broken").string()), "Could not load tokenizer with invalid template");
        Expect(hybrid.load((directory.path / "hybrid-text").string()), "Could not load Hybrid text tokenizer fixture");
        Expect(hybridVision.load((directory.path / "hybrid-vision").string()), "Could not load Hybrid vision tokenizer fixture");
        Expect(tokenizer.vocab_size() == 261, "Byte tokenizer fixture has the wrong vocabulary size");
    }

    PreparedChat Prepare(const Json::Value& body) const { return PrepareChat(Serialize(body), tokenizer, settings); }
    PreparedChat Raw(std::string_view body) const { return PrepareChat(body, tokenizer, settings); }
};

Json::Value Request() {
    Json::Value root(Json::objectValue);
    root["model"] = "tiny-qwen";
    Json::Value message(Json::objectValue);
    message["role"] = "user";
    message["content"] = "Hi";
    root["messages"].append(std::move(message));
    return root;
}

std::string RawRequest(const std::string& fields = {}) {
    return std::string("{\"model\":\"tiny-qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]") +
        (fields.empty() ? "" : "," + fields) + "}";
}

std::string RawContent(const std::string& text) {
    auto body = RawRequest();
    body.replace(body.find("Hi"), 2, text);
    return body;
}

PreparedChat OutputRequest(bool stream = true, bool usage = false, bool reasoning = false) {
    PreparedChat prepared;
    prepared.stream = stream;
    prepared.includeUsage = usage;
    prepared.startsInReasoning = reasoning;
    prepared.promptIds = {10, 20, 30};
    prepared.options.generation.maxNewTokens = 32;
    return prepared;
}

ChatIdentity Identity() { return {"chatcmpl-fixture", "tiny-qwen", 1800000000}; }

wire::Summary Summary(const PreparedChat& prepared, uint64_t generated = 5,
                      wire::EndReason reason = wire::EndReason::StopToken) {
    wire::Summary summary;
    summary.status = wire::RequestStatus::Completed;
    summary.endReason = reason;
    summary.promptTokensProcessed = prepared.promptIds.size();
    summary.generatedTokens = generated;
    summary.eventCount = generated + 1;
    return summary;
}

void Append(std::vector<std::string>& destination, std::vector<std::string> source) {
    for (auto& frame : source) destination.push_back(std::move(frame));
}

size_t FrameBytes(const std::vector<std::string>& frames) {
    size_t bytes = 0;
    for (const auto& frame : frames) bytes += frame.size();
    return bytes;
}

struct StreamView {
    std::string content;
    std::string reasoning;
    std::string finishReason;
    size_t done = 0;
    size_t roles = 0;
    size_t finishes = 0;
    size_t usageChunks = 0;
    size_t errors = 0;
    Json::Value usage;
    Json::Value error;
    Json::Value toolCalls{Json::arrayValue};
    size_t toolDeltas = 0;
};

StreamView Inspect(const std::vector<std::string>& frames, bool includeUsage, bool allowTools = false) {
    StreamView result;
    for (const auto& frame : frames) {
        Expect(result.done == 0, "An SSE frame was emitted after [DONE]");
        if (frame == "data: [DONE]\n\n") { ++result.done; continue; }
        Expect(frame.size() >= 8 && frame.rfind("data: ", 0) == 0 && frame.substr(frame.size() - 2) == "\n\n",
               "Malformed SSE event framing");
        const auto value = Parse(std::string_view(frame).substr(6, frame.size() - 8));
        if (value.isMember("error")) {
            ++result.errors;
            result.error = value["error"];
            Expect(!value.isMember("choices") && !value.isMember("usage"), "Error frame fabricated choices or usage");
            continue;
        }
        const auto identity = Identity();
        Expect(value["id"].asString() == identity.id && value["model"].asString() == identity.model &&
               value["created"].asInt64() == identity.createdUnixSeconds &&
               value["object"].asString() == "chat.completion.chunk", "SSE identity changed between chunks");
        Expect(value["choices"].isArray(), "SSE choices must be an array");
        if (value["choices"].empty()) {
            Expect(includeUsage && result.finishes == 1 && value["usage"].isObject(), "Unexpected usage-only SSE chunk");
            result.usage = value["usage"];
            ++result.usageChunks;
            continue;
        }
        Expect(result.finishes == 0, "A non-usage chunk followed the finish chunk");
        Expect(value["choices"].size() == 1, "Text chat must have exactly one choice");
        const auto& choice = value["choices"][0];
        Expect(choice["index"].asInt() == 0 && choice["delta"].isObject() && !choice.isMember("message"),
               "Stream choice must contain a delta, not a message");
        const auto& delta = choice["delta"];
        if (delta.isMember("tool_calls")) {
            Expect(allowTools && delta["tool_calls"].isArray() && !delta["tool_calls"].empty(), "Unexpected SSE tool invocation");
            for (const auto& call : delta["tool_calls"]) {
                Expect(call["index"].isUInt(), "Tool delta has no unsigned index");
                const auto index = call["index"].asUInt();
                Expect(index <= result.toolCalls.size() && call["function"].isObject(), "Tool delta skipped an index");
                if (index == result.toolCalls.size()) {
                    Expect(call["id"].isString() && !call["id"].asString().empty() && call["type"].asString() == "function" &&
                        call["function"]["name"].isString() && !call["function"]["name"].asString().empty(), "Initial tool delta is incomplete");
                    auto assembled = call;
                    assembled.removeMember("index");
                    assembled["function"]["arguments"] = "";
                    result.toolCalls.append(std::move(assembled));
                } else {
                    Expect(!call.isMember("id") && !call.isMember("type") && !call["function"].isMember("name"), "Tool metadata was repeated");
                }
                Expect(call["function"]["arguments"].isString(), "Tool argument delta is not a string");
                auto& arguments = result.toolCalls[index]["function"]["arguments"];
                arguments = arguments.asString() + call["function"]["arguments"].asString();
                ++result.toolDeltas;
            }
        }
        if (delta.isMember("role")) {
            Expect(result.roles == 0 && result.content.empty() && result.reasoning.empty(), "Assistant role was not first");
            Expect(delta["role"].asString() == "assistant", "Invalid initial role delta");
            ++result.roles;
        }
        if (delta.isMember("content")) result.content += delta["content"].asString();
        if (delta.isMember("reasoning_content")) result.reasoning += delta["reasoning_content"].asString();
        if (!choice["finish_reason"].isNull()) {
            Expect(delta.empty(), "Finish chunk must have an empty delta");
            result.finishReason = choice["finish_reason"].asString();
            ++result.finishes;
        }
        if (includeUsage) Expect(value.isMember("usage") && value["usage"].isNull(), "Ordinary SSE chunks require usage:null");
        else Expect(!value.isMember("usage"), "Unrequested SSE usage was emitted");
    }
    return result;
}

void CheckFailure(const ChatCompletion& completion, const std::vector<std::string>& frames,
                  const std::string& code, int status, bool includeUsage = false, bool allowTools = false) {
    Expect(completion.failed && completion.httpStatus == status, "Failed generation was reported as successful");
    const auto value = Parse(completion.json);
    Expect(value["error"]["code"].asString() == code && !value.isMember("choices") && !value.isMember("usage"),
           "Failure JSON has the wrong schema/code");
    const auto stream = Inspect(frames, includeUsage, allowTools);
    Expect(stream.done == 1 && stream.errors == 1 && stream.finishes == 0 && stream.usageChunks == 0,
           "Failed SSE must contain one error and [DONE], without a success finish or usage");
    Expect(stream.error["code"].asString() == code, "SSE and nonstream error codes differ");
}

struct OutputRun {
    ChatCompletion completion;
    std::vector<std::string> frames;
};

OutputRun RunOutput(const PreparedChat& prepared, const std::string& text, size_t chunkSize,
                    wire::EndReason reason = wire::EndReason::StopToken) {
    ChatOutput output(Identity(), prepared);
    OutputRun run;
    Append(run.frames, output.Begin());
    for (size_t offset = 0; offset < text.size(); offset += chunkSize) {
        Append(run.frames, output.PushText(std::string_view(text).substr(offset, chunkSize)));
    }
    run.completion = output.Finish(Summary(prepared, 5, reason));
    Append(run.frames, run.completion.sseFrames);
    Expect(!run.completion.failed && run.completion.httpStatus == 200, "Valid output failed: " + run.completion.json);
    return run;
}

OutputRun RunOutput(const std::string& text, size_t chunkSize, bool stream = true,
                    bool usage = true, bool reasoning = false) {
    return RunOutput(OutputRequest(stream, usage, reasoning), text, chunkSize);
}

void DefaultsAndTemplate(const Fixture& fixture) {
    const auto prepared = fixture.Prepare(Request());
    const auto& generation = prepared.options.generation;
    Expect(!prepared.stream && !prepared.includeUsage && !prepared.startsInReasoning, "Wrong default stream/thinking behavior");
    // Omitting max_tokens adapts to min(settings.maxNewTokens, remaining_context).
    Expect(prepared.autoMaxNewTokens, "Omitted max_tokens should set autoMaxNewTokens");
    Expect(generation.maxNewTokens == fixture.settings.maxNewTokens && generation.doSample && generation.temperature == 0.6 &&
           generation.topP == 0.95 && generation.topK == 20 && !generation.useFixedSeed &&
           generation.repetitionPenalty == 1 && generation.presencePenalty == 0 && generation.frequencyPenalty == 0,
           "HTTP defaults differ from the generation contract");
    Expect(prepared.chatRequest.template_options.enable_thinking == false &&
           prepared.chatRequest.generation_config.thinking_budget_tokens == -1, "Thinking defaults were not explicit");
    Expect(prepared.chatRequest.template_options.template_override_text.empty() &&
           prepared.chatRequest.template_options.template_override_path.empty(), "Internal template override escaped into the request");
    const std::string expected = "TRUSTED|<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
    const auto ids = fixture.tokenizer.encode(expected);
    Expect(std::vector<int32_t>(ids.begin(), ids.end()) == prepared.promptIds, "Trusted checkpoint template was not used exactly");
    Expect(prepared.options.stopTokenIds == std::vector<int32_t>({257, 258}), "EOS IDs were not validated/deduplicated");
    Expect(prepared.options.prefillChunkSize == 512, "Prefill chunk exceeds the wire limit");
    const auto whitespace = fixture.Raw(" \r\n\t" + RawRequest() + "\n");
    Expect(whitespace.promptIds == prepared.promptIds, "Legal JSON whitespace changed the request");
}

void DefaultTemperatureOverride(const Fixture& fixture) {
    ChatSettings greedy = fixture.settings;
    greedy.defaultTemperature = 0.0;
    const auto omitted = PrepareChat(Serialize(Request()), fixture.tokenizer, greedy);
    Expect(omitted.options.generation.temperature == 0.0, "Omitted temperature should inherit settings.defaultTemperature");
    Expect(!omitted.options.generation.doSample, "Zero defaultTemperature should disable sampling");
    auto body = Request();
    body["temperature"] = 0.7;
    const auto explicitTemp = PrepareChat(Serialize(body), fixture.tokenizer, greedy);
    Expect(std::abs(explicitTemp.options.generation.temperature - 0.7) < 1e-6,
           "Explicit request temperature should override settings.defaultTemperature");
    Expect(explicitTemp.options.generation.doSample, "Non-zero request temperature should enable sampling");
}

void SupportedParameters(const Fixture& fixture) {
    auto body = Request();
    body["stream"] = true;
    body["stream_options"]["include_usage"] = true;
    body["max_completion_tokens"] = 17;
    body["temperature"] = 0;
    body["top_p"] = 0.875;
    body["top_k"] = 0;
    body["seed"] = Json::UInt64((std::numeric_limits<uint64_t>::max)());
    body["repetition_penalty"] = 1.5;
    body["presence_penalty"] = -2.25;
    body["frequency_penalty"] = 3.25;
    body["n"] = 1;
    body["enable_thinking"] = true;
    const auto prepared = fixture.Prepare(body);
    const auto& generation = prepared.options.generation;
    Expect(prepared.stream && prepared.includeUsage && prepared.startsInReasoning, "Stream or prompt-open reasoning flags were lost");
    Expect(generation.maxNewTokens == 17 && !generation.doSample && generation.temperature == 0 &&
           generation.topP == 0.875 && generation.topK == 0 && generation.useFixedSeed &&
           generation.samplingSeed == (std::numeric_limits<uint64_t>::max)() && generation.repetitionPenalty == 1.5 &&
           generation.presencePenalty == -2.25 && generation.frequencyPenalty == 3.25, "Generation options were not mapped exactly");
    const auto& config = prepared.chatRequest.generation_config;
    Expect(config.sampling_seed == generation.samplingSeed && config.use_fixed_seed && !config.do_sample &&
           config.max_new_tokens == 17 && config.top_k == 0 && config.repetition_penalty == 1.5f,
           "Legacy ChatRequest lost the uint64 seed or explicit generation settings");
    body.removeMember("max_completion_tokens");
    body["max_tokens"] = 1;
    body["seed"] = 0;
    body["top_k"] = (std::numeric_limits<int32_t>::max)();
    body["top_p"] = 1;
    body["temperature"] = 3;
    const auto zeroSeed = fixture.Prepare(body);
    Expect(zeroSeed.options.generation.useFixedSeed && zeroSeed.options.generation.samplingSeed == 0 &&
           zeroSeed.options.generation.maxNewTokens == 1 && zeroSeed.options.generation.doSample,
           "Zero seed, legacy token limit, or valid engine sampling range was rejected");
    auto settings = fixture.settings;
    settings.maxNewTokens = 16;
    Expect(PrepareChat(Serialize(Request()), fixture.tokenizer, settings).options.generation.maxNewTokens == 16,
           "Default generation length did not obey the service cap");
}

void MessagesAndContentParts(const Fixture& fixture) {
    auto body = Request();
    body["messages"] = Json::arrayValue;
    for (const char* role : {"system", "developer", "user", "assistant"}) {
        Json::Value message(Json::objectValue);
        message["role"] = role;
        message["content"] = std::string(role) + " text";
        if (std::string(role) == "assistant") message["reasoning_content"] = "previous reasoning";
        body["messages"].append(message);
    }
    auto& user = body["messages"][2];
    user["name"] = "visitor";
    user["content"] = Json::arrayValue;
    Json::Value part(Json::objectValue);
    part["type"] = "text";
    part["text"] = "hello ";
    user["content"].append(part);
    part["text"] = Utf8(0x4e16) + Utf8(0x754c);
    user["content"].append(part);
    const auto prepared = fixture.Prepare(body);
    Expect(prepared.chatRequest.messages.size() == 4 && prepared.chatRequest.messages[1].role == aila::chat::ChatRole::User,
           "Interior developer message was not normalized to user");
    const auto& normalized = prepared.chatRequest.messages[2];
    Expect(normalized.name == "visitor" && normalized.content.size() == 1 &&
           normalized.content[0].text == "hello " + Utf8(0x4e16) + Utf8(0x754c),
           "Text parts were not concatenated for the text-only template");
    Expect(prepared.chatRequest.messages[3].reasoning_content == "previous reasoning", "Assistant reasoning history was lost");
    const auto escaped = fixture.Raw(RawContent("\\ud83d\\ude42"));
    Expect(escaped.chatRequest.messages[0].content[0].text == Utf8(0x1f642), "Valid surrogate pair did not decode to one scalar");
    auto empty = Request();
    empty["messages"][0]["content"] = "";
    Expect(!fixture.Prepare(empty).promptIds.empty(), "Empty text content should still produce a generation prompt");
}

void StrictJson(const Fixture& fixture) {
    std::vector<std::string> invalid = {
        "", "null", "[]", "true", RawRequest() + "{}", RawRequest() + " garbage",
        RawRequest("\"model\":\"tiny-qwen\""), RawRequest("\"\\u006dodel\":\"tiny-qwen\""),
        RawRequest("\"temperature\":NaN"), RawRequest("\"temperature\":Infinity"),
        RawRequest("\"temperature\":01"), RawRequest("\"temperature\":+1"),
        RawRequest("\"temperature\":1."), RawRequest("\"temperature\":.5"),
        RawRequest("\"temperature\":1e999"), RawRequest("\"seed\":18446744073709551616"),
        RawContent("\\ud800"), RawContent("\\udc00"), RawContent("\\ud800\\u0041"),
        RawContent("\\x41"), RawContent("line\nbreak"), RawContent("tab\tcharacter"),
        RawContent(std::string(1, '\0')), RawContent(Bytes({0xed, 0xa0, 0x80})),
        RawContent(Bytes({0xc0, 0xaf})), Bytes({0xef, 0xbb, 0xbf}) + RawRequest(),
        RawRequest("\"top_k\":" + std::string(80, '[') + "0" + std::string(80, ']')),
        "{\"model\":\"tiny-qwen\",\"messages\":[{\"role\":\"user\",\"role\":\"assistant\",\"content\":\"Hi\"}]}",
        "{\"model\":\"tiny-qwen\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\",\"\\u0074ext\":\"b\"}]}]}"
    };
    auto comments = RawRequest(); comments.insert(1, "/* comment */"); invalid.push_back(comments);
    auto trailingComma = RawRequest(); trailingComma.insert(trailingComma.size() - 1, ","); invalid.push_back(trailingComma);
    auto singleQuotes = RawRequest(); std::replace(singleQuotes.begin(), singleQuotes.end(), '"', '\''); invalid.push_back(singleQuotes);
    for (size_t index = 0; index < invalid.size(); ++index) {
        try { ExpectError([&] { fixture.Raw(invalid[index]); }, 400, "invalid_json"); }
        catch (const std::exception& error) { throw std::runtime_error("Strict JSON case " + std::to_string(index) + ": " + error.what()); }
    }
    ExpectError([&] { fixture.Raw(std::string(fixture.settings.maxBodyBytes + 1, ' ')); }, 413, "request_too_large");
}

void ThinkingBudgetParameters(const Fixture& fixture) {
    for (const char* field : {"max_thinking_tokens", "thinking_budget", "thinking_budget_tokens"}) {
        auto body = Request(); body[field] = 2;
        const auto prepared = fixture.Prepare(body);
        Expect(prepared.startsInReasoning && prepared.options.thinkingBudget &&
                   prepared.options.thinkingBudget->maxTokens == 2 && prepared.options.thinkingBudget->promptOpensThink &&
                   prepared.options.thinkingBudget->openTokenId == 259 && prepared.options.thinkingBudget->closeTokenId == 260 &&
                   fixture.tokenizer.decode(std::vector<int>(prepared.options.thinkingBudget->closeTokenIds.begin(),
                                                            prepared.options.thinkingBudget->closeTokenIds.end())) == "</think>\n\n",
               "Budget did not use the trusted template/tokenizer closing sequence");
        body[field] = 0; body["enable_thinking"] = true;
        const auto zero = fixture.Prepare(body);
        Expect(!zero.startsInReasoning && zero.options.thinkingBudget && zero.options.thinkingBudget->maxTokens == 0,
               "Zero budget did not select a no-think prompt");
        body[field] = -1;
        Expect(!fixture.Prepare(body).options.thinkingBudget, "Disabled budget changed the IPC schema");
        body[field] = Json::nullValue;
        Expect(!fixture.Prepare(body).options.thinkingBudget, "Null budget was not treated as omitted");
        for (const auto& bad : {Json::Value(-2), Json::Value(1.5), Json::Value(true), Json::Value(1025)}) {
            body[field] = bad;
            ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", field);
        }
    }
    auto duplicate = Request(); duplicate["max_thinking_tokens"] = 2; duplicate["thinking_budget"] = 2;
    ExpectError([&] { fixture.Prepare(duplicate); }, 400, "invalid_parameter");
    auto body = Request(); body["max_thinking_tokens"] = 1;
    auto settings = fixture.settings; settings.family = ModelFamily::Qwen35Hybrid;
    const auto hybrid = PrepareChat(Serialize(body), fixture.hybrid, settings);
    Expect(hybrid.options.thinkingBudget && hybrid.options.thinkingBudget->openTokenId == 248068 &&
               hybrid.options.thinkingBudget->closeTokenId == 248069 && hybrid.startsInReasoning,
           "Hybrid budget hard-coded Qwen3 thinking IDs");
}

void UnsupportedFields(const Fixture& fixture) {
    // OpenAI/client compatibility fields and unknown extensions must be ignored
    // rather than rejected with 400 unsupported_parameter, while template overrides
    // must never influence the rendered prompt tokens.
    const auto baseline = fixture.Prepare(Request());
    for (const char* field : {"chat_template_kwargs", "template_override", "template_override_path",
                              "response_format", "logprobs", "top_logprobs", "logit_bias",
                              "audio", "prediction", "echo", "suffix"}) {
        auto body = Request();
        body[field] = (std::string(field) == "response_format") ? Parse(R"({"type":"json_object"})")
                    : (std::string(field) == "chat_template_kwargs") ? Parse(R"({"enable_thinking":true})")
                    : (std::string(field) == "template_override") ? Json::Value("INJECTED")
                    : (std::string(field) == "template_override_path") ? Json::Value("/etc/passwd")
                    : Json::Value(true);
        const auto prepared = fixture.Prepare(body);
        Expect(prepared.promptIds == baseline.promptIds,
               std::string("Ignored field ") + field + " altered rendered promptIds");
        Expect(std::find(prepared.ignoredFields.begin(), prepared.ignoredFields.end(), field) != prepared.ignoredFields.end(),
               std::string("Ignored field ") + field + " was not recorded");
    }
    {
        auto body = Request();
        body["messages"][0]["extra"] = "ignored";
        body["messages"][0]["cache_control"]["type"] = "ephemeral";
        const auto prepared = fixture.Prepare(body);
        Expect(prepared.promptIds == baseline.promptIds, "Extra message fields altered promptIds");
    }
    {
        auto body = Request();
        body["stream"] = true;
        body["stream_options"]["extra"] = false;
        const auto prepared = fixture.Prepare(body);
        Expect(prepared.stream, "stream_options extra key should be ignored");
    }
    auto body = Request();
    body["messages"][0]["content"] = Json::arrayValue;
    Json::Value part(Json::objectValue); part["type"] = "image"; part["text"] = "payload";
    body["messages"][0]["content"].append(part);
    ExpectError([&] { fixture.Prepare(body); }, 400, "unsupported_content_type");
    body["messages"][0]["content"][0]["type"] = "text";
    body["messages"][0]["content"][0]["image_url"] = "https://example.invalid/image.png";
    Expect(!fixture.Prepare(body).promptIds.empty(), "Extra property on text content part should be ignored");
}

void InvalidMessages(const Fixture& fixture) {
    std::vector<Json::Value> invalidMessages = {Json::Value(), Json::Value("text"), Json::Value(Json::arrayValue)};
    Json::Value tooMany(Json::arrayValue);
    for (size_t index = 0; index < 16385; ++index) tooMany.append(Request()["messages"][0]);
    invalidMessages.push_back(std::move(tooMany));
    for (const auto& invalid : invalidMessages) {
        auto body = Request(); body["messages"] = invalid;
        ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "messages");
    }
    {
        // Multi-turn coding-agent conversations routinely exceed 256 messages.
        auto body = Request();
        body["messages"] = Json::arrayValue;
        for (size_t index = 0; index < 300; ++index) {
            Json::Value msg(Json::objectValue);
            msg["role"] = (index % 2 == 0) ? "user" : "assistant";
            msg["content"] = "ok";
            body["messages"].append(std::move(msg));
        }
        auto longSettings = fixture.settings;
        longSettings.maxContextTokens = 8192;
        longSettings.maxPromptTokens = 8192;
        const auto prep = PrepareChat(Serialize(body), fixture.tokenizer, longSettings);
        Expect(prep.chatRequest.messages.size() == 300, "300-message agent history should be accepted");
    }
    for (const char* role : {"invalid", "USER"}) {
        auto body = Request(); body["messages"][0]["role"] = role;
        ExpectError([&] { fixture.Prepare(body); }, 400, "unsupported_message_role", "messages[0].role");
    }
    for (const Json::Value& invalid : {Json::Value(), Json::Value(7), Json::Value(Json::objectValue), Json::Value(Json::arrayValue)}) {
        auto body = Request(); body["messages"][0]["content"] = invalid;
        ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "messages[0].content");
    }
    auto body = Request(); body["messages"][0]["reasoning_content"] = "not an assistant";
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "messages[0].reasoning_content");
    body = Request(); body["messages"][0]["name"] = std::string(65, 'x');
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "messages[0].name");
    body = Request(); body["messages"][0].removeMember("role");
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "messages[0].role");
    body = Request(); body["messages"][0] = "not an object";
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "messages[0]");
    body = Request(); body["messages"][0]["content"] = Json::arrayValue;
    Json::Value part(Json::objectValue); part["type"] = "text";
    body["messages"][0]["content"].append(part);
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "messages[0].content[0].text");
}

void InvalidParameters(const Fixture& fixture) {
    const std::vector<std::pair<const char*, std::string>> invalid = {
        {"stream", "1"}, {"enable_thinking", "\"false\""},
        {"max_tokens", "0"}, {"max_tokens", "-1"}, {"max_tokens", "1.5"}, {"max_tokens", "1.0"}, {"max_tokens", "1025"},
        {"max_completion_tokens", "false"}, {"temperature", "-1"}, {"temperature", "1e39"}, {"temperature", "1e-50"},
        {"temperature", "\"0.5\""}, {"top_p", "0"}, {"top_p", "1.01"}, {"top_p", "1e-50"},
        {"top_k", "-1"}, {"top_k", "2147483648"}, {"top_k", "1.0"},
        {"seed", "-1"}, {"seed", "1.5"}, {"seed", "1e2"},
        {"repetition_penalty", "0"}, {"repetition_penalty", "-0.5"}, {"repetition_penalty", "1e-50"},
        {"presence_penalty", "1e39"}, {"frequency_penalty", "false"}, {"n", "0"}
    };
    for (const auto& [field, raw] : invalid) {
        ExpectError([&] { fixture.Raw(RawRequest("\"" + std::string(field) + "\":" + raw)); }, 400, {}, field);
    }
    {
        auto nMulti = Request(); nMulti["n"] = 3;
        const auto prep = fixture.Prepare(nMulti);
        Expect(!prep.promptIds.empty() &&
               std::find(prep.ignoredFields.begin(), prep.ignoredFields.end(), "n") != prep.ignoredFields.end(),
               "n>1 should degrade gracefully to n=1 and record n as ignored");
    }
    auto body = Request(); body["max_tokens"] = 10; body["max_completion_tokens"] = 5;
    {
        const auto prep = fixture.Prepare(body);
        Expect(prep.options.generation.maxNewTokens == 5,
               "max_completion_tokens should take precedence when both max_tokens and max_completion_tokens are supplied");
    }
    body = Request(); body["stream_options"]["include_usage"] = true;
    {
        const auto prep = fixture.Prepare(body);
        Expect(!prep.stream && !prep.includeUsage,
               "stream_options with stream=false should be ignored gracefully");
    }
    body["stream"] = true; body["stream_options"]["include_usage"] = "true";
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "stream_options.include_usage");
    body["stream_options"] = Json::nullValue;
    Expect(!fixture.Prepare(body).includeUsage, "stream_options=null should be treated as omitted");
    body = Request(); body["model"] = "another-model";
    ExpectError([&] { fixture.Prepare(body); }, 404, "model_not_found", "model");
    body.removeMember("model");
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "model");
}

void PromptAndServerLimits(const Fixture& fixture) {
    auto body = Request(); body["max_tokens"] = 1;
    const auto baseline = fixture.Prepare(body);
    auto settings = fixture.settings;
    settings.maxPromptTokens = static_cast<uint32_t>(baseline.promptIds.size());
    settings.maxContextTokens = settings.maxPromptTokens + 1;
    const auto exact = PrepareChat(Serialize(body), fixture.tokenizer, settings);
    Expect(exact.promptIds == baseline.promptIds, "Exact prompt/context boundary should be accepted without truncation");
    --settings.maxContextTokens;
    ExpectError([&] { PrepareChat(Serialize(body), fixture.tokenizer, settings); }, 400, "context_length_exceeded");
    // When max_tokens is omitted, remaining context < settings.maxNewTokens auto-shrinks cleanly
    // instead of failing, and >32K max_tokens is accepted when context and server ceiling allow it.
    settings.maxContextTokens = settings.maxPromptTokens + 5;
    settings.maxNewTokens = 1024;
    const auto autoFit = PrepareChat(Serialize(Request()), fixture.tokenizer, settings);
    Expect(autoFit.autoMaxNewTokens && autoFit.options.generation.maxNewTokens == 5,
           "Omitted max_tokens should adapt to remaining context when smaller than settings.maxNewTokens");
    settings.maxContextTokens = settings.maxPromptTokens;
    ExpectError([&] { PrepareChat(Serialize(Request()), fixture.tokenizer, settings); }, 400, "context_length_exceeded");
    {
        auto longSettings = fixture.settings;
        longSettings.maxContextTokens = 131072;
        longSettings.maxPromptTokens = 131072;
        longSettings.maxNewTokens = 131071;
        auto longBody = Request();
        longBody["max_tokens"] = 65536;
        const auto longPrep = PrepareChat(Serialize(longBody), fixture.tokenizer, longSettings);
        Expect(!longPrep.autoMaxNewTokens && longPrep.options.generation.maxNewTokens == 65536,
               "Explicit >32K max_tokens should be accepted within 128K context");
        const auto longAuto = PrepareChat(Serialize(Request()), fixture.tokenizer, longSettings);
        const uint32_t expectedRem = longSettings.maxContextTokens - static_cast<uint32_t>(longAuto.promptIds.size());
        Expect(longAuto.autoMaxNewTokens && longAuto.options.generation.maxNewTokens == expectedRem,
               "Omitted max_tokens in 128K context should adapt to full remaining context");
        // Clients (e.g. OpenAI-compatible agents) often echo /v1/models max_completion_tokens
        // (= context_length - 1). Clamp cleanly to remaining context instead of returning 400.
        auto agentBody = Request();
        agentBody["max_completion_tokens"] = longSettings.maxNewTokens;
        const auto agentPrep = PrepareChat(Serialize(agentBody), fixture.tokenizer, longSettings);
        Expect(!agentPrep.autoMaxNewTokens && agentPrep.options.generation.maxNewTokens == expectedRem,
               "Explicit max_completion_tokens exceeding remaining context should clamp cleanly");
        Json::Value compBody(Json::objectValue);
        compBody["model"] = longSettings.modelId;
        compBody["prompt"] = "hello";
        compBody["max_tokens"] = longSettings.maxNewTokens;
        const auto compPrep = PrepareCompletion(Serialize(compBody), fixture.tokenizer, longSettings);
        const uint32_t expectedCompRem = longSettings.maxContextTokens - static_cast<uint32_t>(compPrep.promptIds.size());
        Expect(!compPrep.autoMaxNewTokens && compPrep.options.generation.maxNewTokens == expectedCompRem,
               "Explicit /v1/completions max_tokens exceeding remaining context should clamp cleanly");
    }
    settings.maxContextTokens = 4096; --settings.maxPromptTokens;
    ExpectError([&] { PrepareChat(Serialize(body), fixture.tokenizer, settings); }, 400, "invalid_parameter", "messages");
    const std::vector<std::function<void(ChatSettings&)>> invalid = {
        [](auto& s) { s.modelId.clear(); }, [](auto& s) { s.modelId = std::string(257, 'x'); },
        [](auto& s) { s.modelId = Bytes({0x80}); }, [](auto& s) { s.maxContextTokens = 0; },
        [](auto& s) { s.maxContextTokens = (std::numeric_limits<uint32_t>::max)(); },
        [](auto& s) { s.maxPromptTokens = 0; }, [](auto& s) { s.maxNewTokens = 0; },
        [](auto& s) { s.maxPromptTokens = wire::absolute_limits().maxPromptTokens + 1; },
        [](auto& s) { s.maxNewTokens = wire::absolute_limits().maxGeneratedTokens + 1; },
        [](auto& s) { s.prefillChunkSize = 0; },
        [](auto& s) { s.prefillChunkSize = wire::absolute_limits().maxPrefillChunkSize + 1; },
        [](auto& s) { s.maxBodyBytes = 65536 - 1; }, [](auto& s) { s.maxBodyBytes = 32 * 1024 * 1024 + 1; },
        [](auto& s) { s.maxOutputBytes = 4095; }
    };
    for (const auto& mutate : invalid) {
        settings = fixture.settings; mutate(settings);
        ExpectError([&] { PrepareChat(Serialize(body), fixture.tokenizer, settings); }, 500, "invalid_server_configuration");
    }
    Tokenizer unloaded;
    ExpectError([&] { PrepareChat(Serialize(body), unloaded, fixture.settings); }, 500, "tokenizer_unavailable");
    ExpectError([&] { PrepareChat(Serialize(body), fixture.noEos, fixture.settings); }, 500, "tokenizer_failed");
    ExpectError([&] { PrepareChat(Serialize(body), fixture.brokenTemplate, fixture.settings); }, 500, "chat_template_failed");
    const auto fallback = PrepareChat(Serialize(body), fixture.fallback, fixture.settings);
    const auto expected = fixture.fallback.encode("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");
    Expect(fallback.promptIds == std::vector<int32_t>(expected.begin(), expected.end()), "Fixed fallback template was not applied");
}

void PiClientCompatibility(const Fixture& fixture) {
    // The PI coding agent's openai-completions client always sends store:false.
    auto body = Request(); body["store"] = false;
    Expect(!fixture.Prepare(body).promptIds.empty(), "store:false must be accepted and ignored");
    body["store"] = true;
    {
        const auto storePrep = fixture.Prepare(body);
        Expect(!storePrep.promptIds.empty() &&
               std::find(storePrep.ignoredFields.begin(), storePrep.ignoredFields.end(), "store") != storePrep.ignoredFields.end(),
               "store:true should be tolerated and recorded as ignored");
    }
    // reasoning_effort only selects the thinking channel, never a token budget.
    body = Request(); body["reasoning_effort"] = "low";
    Expect(fixture.Prepare(body).startsInReasoning, "reasoning_effort must open the thinking channel");
    body["reasoning_effort"] = "off";
    Expect(!fixture.Prepare(body).startsInReasoning, "reasoning_effort=off must suppress thinking");
    body["reasoning_effort"] = "extreme";
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "reasoning_effort");
    // PI labels its leading instruction message "developer"; it must render as
    // the template's system instruction instead of raising on the role.
    body = Request();
    body["messages"].insert(0, Json::Value(Json::objectValue));
    body["messages"][0]["role"] = "developer";
    body["messages"][0]["content"] = "You are terse.";
    const auto developer_first = fixture.Prepare(body);
    auto system_body = body; system_body["messages"][0]["role"] = "system";
    const auto system_first = fixture.Prepare(system_body);
    Expect(developer_first.chatRequest.messages.front().role == aila::chat::ChatRole::System,
           "A leading developer message must be normalized to system");
    Expect(developer_first.promptIds == system_first.promptIds,
           "A leading developer message must render exactly like a system message");
    // This fixture tokenizes one byte per token, so both byte and token
    // capacities must permit a long message.
    auto settings = fixture.settings; settings.maxBodyBytes = 65536;
    settings.maxPromptTokens = settings.maxContextTokens = 65536;
    settings.prefillChunkSize = 2048;
    const auto long_content = std::string(80 * 1024, 'y');
    ExpectError([&] { PrepareChat(RawContent(long_content), fixture.tokenizer, settings); }, 413, "request_too_large");
    auto longPrepared = PrepareChat(RawContent(std::string(48 * 1024, 'x')), fixture.tokenizer, settings);
    longPrepared.cachedPromptTokens = 32000;
    Expect(longPrepared.promptIds.size() > 4096 && longPrepared.options.prefillChunkSize == 2048,
           "A large message must retain its tokens and configured prefill chunk");
    ChatOutput longOutput({"chatcmpl-long", settings.modelId, 1}, longPrepared);
    wire::Summary summary;
    summary.status = wire::RequestStatus::Completed;
    summary.endReason = wire::EndReason::StopToken;
    summary.promptTokensProcessed = longPrepared.promptIds.size();
    summary.eventCount = 1;
    const auto completion = longOutput.Finish(summary);
    Expect(!completion.failed, "Long prompt failed terminal summary validation");
    const auto usage = Parse(completion.json)["usage"];
    Expect(usage["prompt_tokens"].asUInt64() == longPrepared.promptIds.size() &&
           usage["prompt_tokens_details"]["cached_tokens"].asUInt64() == 32000,
           "Cached prefix usage must retain the full prompt token count");
}

ChatSettings HybridSettings(const Fixture& fixture) {
    auto settings = fixture.settings;
    settings.family = ModelFamily::Qwen35Hybrid;
    return settings;
}

ChatSettings Qwen4ExpSettings(const Fixture& fixture) {
    auto settings = fixture.settings;
    settings.family = ModelFamily::Qwen4Exp;
    return settings;
}

void Qwen4ExpTemplateRequirement(const Fixture& fixture) {
    const auto settings = Qwen4ExpSettings(fixture);
    // A trusted checkpoint template is accepted and used verbatim.
    const auto body = Request();
    const auto trusted = PrepareChat(Serialize(body), fixture.tokenizer, settings);
    Expect(!trusted.promptIds.empty(), "Qwen4Exp trusted template produced no prompt tokens");
    // Without a checkpoint template there is no Qwen4Exp fallback; the request
    // must fail instead of silently rendering as Qwen3.5 Hybrid or ChatML.
    Expect(fixture.hybrid.chat_template().empty(), "Qwen4Exp rejection fixture unexpectedly has a template");
    const auto error = ExpectError([&] { PrepareChat(Serialize(body), fixture.hybrid, settings); },
                                   500, "invalid_server_configuration");
    Expect(std::string(error.what()).find("chat_template") != std::string::npos,
           "Qwen4Exp missing-template diagnostic did not name the chat template");
}

std::string HybridGenerationPrompt(bool thinking) {
    return std::string("<|im_start|>assistant\n") + (thinking ? "<think>\n" : "<think>\n</think>\n");
}

void ExpectPrompt(const Tokenizer& tokenizer, const PreparedChat& prepared, const std::string& expected,
                  const std::string& message) {
    const auto ids = tokenizer.encode(expected);
    if (prepared.promptIds == std::vector<int32_t>(ids.begin(), ids.end())) return;
    std::string actual;
    for (const int32_t id : prepared.promptIds) {
        const auto raw = tokenizer.raw_token(id);
        actual += tokenizer.special_token_id(raw) == id ? raw : tokenizer.decode(id);
    }
    throw std::runtime_error(message + "\nExpected prompt: " + Serialize(Json::Value(expected)) +
                             "\nActual prompt: " + Serialize(Json::Value(actual)));
}

void ReasoningEffortTierRouting(const Fixture& fixture) {
    const std::string q4Tpl =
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

    const std::string q38Tpl =
        "{%- set reasoning_instructions = '' -%}"
        "{%- if enable_thinking is undefined or enable_thinking is true -%}"
        "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}"
        "{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') -%}"
        "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}"
        "{%- endif -%}"
        "{%- if resolved_reasoning_effort == 'xhigh' -%}{%- set reasoning_instructions = 'XHIGH_MODE' -%}"
        "{%- elif resolved_reasoning_effort == 'low' -%}{%- set reasoning_instructions = 'LOW_MODE' -%}{%- endif -%}"
        "{%- endif -%}"
        "{%- if reasoning_instructions -%}{{- '<|im_start|>system\\n' + reasoning_instructions + '<|im_end|>\\n' -}}{%- endif -%}"
        "{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\\n\\n</think>\\n\\n' -}}{%- else -%}{{- '<think>\\n' -}}{%- endif -%}{%- endif -%}";

    TempDirectory dir;
    WriteTokenizer(dir.path / "q4", q4Tpl);
    WriteTokenizer(dir.path / "q38", q38Tpl);
    Tokenizer q4Tok, q38Tok;
    Expect(q4Tok.load((dir.path / "q4").string()), "Could not load Qwen4 effort tokenizer");
    Expect(q38Tok.load((dir.path / "q38").string()), "Could not load Qwen3.8 effort tokenizer");

    auto q4Settings = Qwen4ExpSettings(fixture);
    q4Settings.reasoningEffort = aila::chat::inspect_reasoning_effort_capabilities(q4Tok.chat_template());
    Expect(q4Settings.reasoningEffort.supported && q4Settings.reasoningEffort.default_level == "high",
           "Qwen4 effort capability detection mismatch");

    auto body = Request();
    body["reasoning_effort"] = "low";
    auto prepared = PrepareChat(Serialize(body), q4Tok, q4Settings);
    Expect(prepared.startsInReasoning, "Qwen4 reasoning_effort=low must open thinking");
    ExpectPrompt(q4Tok, prepared,
                 "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
                 "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>",
                 "Qwen4 reasoning_effort=low did not reach template");

    body["reasoning_effort"] = "xhigh";
    prepared = PrepareChat(Serialize(body), q4Tok, q4Settings);
    ExpectPrompt(q4Tok, prepared,
                 "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
                 "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>",
                 "Qwen4 reasoning_effort=xhigh did not reach template");

    // OpenAI "medium" maps to Qwen4's "high" instead of raising in the template.
    body["reasoning_effort"] = "medium";
    prepared = PrepareChat(Serialize(body), q4Tok, q4Settings);
    ExpectPrompt(q4Tok, prepared,
                 "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                 "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>",
                 "Qwen4 reasoning_effort=medium should map to high");

    // Explicit enable_thinking=true with reasoning_effort=off is rejected cleanly with 400.
    body = Request();
    body["enable_thinking"] = true;
    body["reasoning_effort"] = "off";
    ExpectError([&] { PrepareChat(Serialize(body), q4Tok, q4Settings); }, 400, "invalid_parameter", "reasoning_effort");

    // Explicit enable_thinking=false suppresses reasoning_effort without triggering template conflict.
    body = Request();
    body["enable_thinking"] = false;
    body["reasoning_effort"] = "xhigh";
    prepared = PrepareChat(Serialize(body), q4Tok, q4Settings);
    Expect(!prepared.startsInReasoning, "enable_thinking=false must keep thinking off");
    ExpectPrompt(q4Tok, prepared,
                 "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                 "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>",
                 "Qwen4 enable_thinking=false with effort must resolve cleanly to off");

    // Qwen3.8 template: low / medium / high(->xhigh) / off
    auto q38Settings = Qwen4ExpSettings(fixture);
    q38Settings.reasoningEffort = aila::chat::inspect_reasoning_effort_capabilities(q38Tok.chat_template());
    Expect(q38Settings.reasoningEffort.supported && q38Settings.reasoningEffort.default_level == "xhigh",
           "Qwen3.8 effort capability detection mismatch");

    body = Request();
    body["reasoning_effort"] = "low";
    prepared = PrepareChat(Serialize(body), q38Tok, q38Settings);
    Expect(prepared.startsInReasoning, "Qwen3.8 reasoning_effort=low must open thinking");
    ExpectPrompt(q38Tok, prepared,
                 "<|im_start|>system\nLOW_MODE<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
                 "Qwen3.8 reasoning_effort=low did not inject LOW_MODE");

    body["reasoning_effort"] = "medium";
    prepared = PrepareChat(Serialize(body), q38Tok, q38Settings);
    ExpectPrompt(q38Tok, prepared,
                 "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
                 "Qwen3.8 reasoning_effort=medium should omit extra system instruction");

    body["reasoning_effort"] = "high";
    prepared = PrepareChat(Serialize(body), q38Tok, q38Settings);
    ExpectPrompt(q38Tok, prepared,
                 "<|im_start|>system\nXHIGH_MODE<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
                 "Qwen3.8 reasoning_effort=high should map to xhigh");

    body["reasoning_effort"] = "off";
    prepared = PrepareChat(Serialize(body), q38Tok, q38Settings);
    Expect(!prepared.startsInReasoning, "Qwen3.8 reasoning_effort=off must disable thinking");
    ExpectPrompt(q38Tok, prepared,
                 "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                 "Qwen3.8 reasoning_effort=off prompt mismatch");
}

void HybridFallbackAndEos(const Fixture& fixture) {
    const auto settings = HybridSettings(fixture);
    Expect(fixture.settings.family == ModelFamily::Qwen3Dense, "Existing service settings no longer default to Qwen3");
    Expect(fixture.hybrid.chat_template().empty(), "Hybrid fallback fixture unexpectedly has a checkpoint template");
    Expect(fixture.hybrid.decode(248068) == "<think>" && fixture.hybrid.decode(248069) == "</think>" &&
           fixture.hybrid.decode(248044).empty() && fixture.hybrid.decode(248046).empty(),
           "Hybrid tokenizer must expose reasoning markers to ChatOutput and suppress terminal tokens");
    auto body = Request();
    body["messages"][0]["content"] = "  Hi  ";
    const auto omitted = PrepareChat(Serialize(body), fixture.hybrid, settings);
    Expect(!omitted.startsInReasoning && omitted.chatRequest.template_options.enable_thinking == false,
           "Hybrid HTTP thinking must default to false independent of model size");
    for (bool thinking : {false, true}) {
        body["enable_thinking"] = thinking;
        const auto prepared = PrepareChat(Serialize(body), fixture.hybrid, settings);
        ExpectPrompt(fixture.hybrid, prepared, "<|im_start|>user\nHi<|im_end|>\n" + HybridGenerationPrompt(thinking),
                     "Hybrid fallback did not render the fixed family template exactly");
        Expect(prepared.startsInReasoning == thinking && prepared.chatRequest.template_options.enable_thinking == thinking,
               "Hybrid thinking option and generation prefix disagree");
        if (!thinking) Expect(prepared.promptIds == omitted.promptIds, "Omitted and false Hybrid thinking differ");
        Expect(prepared.options.stopTokenIds == std::vector<int32_t>({248046, 248044}),
               "Hybrid must stop on both im_end and endoftext using checkpoint marker IDs");
        Expect(std::find(prepared.promptIds.begin(), prepared.promptIds.end(), 248068) != prepared.promptIds.end(),
               "Hybrid opening marker was split despite being an added token");
        Expect((std::find(prepared.promptIds.begin(), prepared.promptIds.end(), 248069) == prepared.promptIds.end()) == thinking,
               "Hybrid closing marker did not follow the thinking flag");
        Expect(prepared.chatRequest.template_options.template_override_text.empty() &&
               prepared.chatRequest.template_options.template_override_path.empty(), "Trusted Hybrid fallback leaked into public request options");
    }
}

void HybridHistoryAndTextParts(const Fixture& fixture) {
    const auto settings = HybridSettings(fixture);
    auto body = Request();
    body["messages"] = Json::arrayValue;
    const auto addMessage = [&](const char* role, const std::string& content) {
        Json::Value message(Json::objectValue);
        message["role"] = role;
        message["content"] = content;
        body["messages"].append(std::move(message));
    };
    addMessage("developer", "  Be brief.  ");
    addMessage("user", " First ");
    addMessage("assistant", "<think>\nprevious reasoning\n</think>\n\nFirst answer");
    addMessage("user", "Next");
    addMessage("assistant", "Partial answer");
    body["messages"][4]["reasoning_content"] = "current reasoning";
    const auto unicode = Utf8(0x4e16) + Utf8(0x754c);
    auto& parts = body["messages"][3]["content"];
    parts = Json::arrayValue;
    Json::Value part(Json::objectValue);
    part["type"] = "text";
    part["text"] = "  Next ";
    parts.append(part);
    part["text"] = unicode + "  ";
    parts.append(part);
    const std::string expectedHistory =
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nFirst<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nprevious reasoning\n</think>\n\nFirst answer<|im_end|>\n"
        "<|im_start|>user\nNext " + unicode + "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\ncurrent reasoning\n</think>\n\nPartial answer<|im_end|>\n";
    for (bool thinking : {false, true}) {
        body["enable_thinking"] = thinking;
        const auto prepared = PrepareChat(Serialize(body), fixture.hybrid, settings);
        ExpectPrompt(fixture.hybrid, prepared, expectedHistory + HybridGenerationPrompt(thinking),
                     "Hybrid history must preserve supplied assistant reasoning and normalize developer/text parts");
        // ChatTemplateOptions defaults to preserving history, and the engine
        // always passes that value to Jinja. The template's undefined-variable
        // fallback does not override the HTTP/CLI request default.
        Expect(prepared.chatRequest.template_options.preserve_thinking,
               "Hybrid HTTP history no longer follows the shared preserve_thinking default");
        Expect(prepared.chatRequest.messages[2].content[0].text.find("previous reasoning") != std::string::npos &&
               prepared.chatRequest.messages[3].content[0].text == "  Next " + unicode + "  " &&
               prepared.chatRequest.messages[4].reasoning_content == "current reasoning",
               "Rendering must not mutate normalized input history");
        Expect(prepared.startsInReasoning == thinking, "Historical reasoning changed the next generation channel");
    }
    body["messages"][2]["content"] = "First answer";
    body["messages"][2]["reasoning_content"] = "previous reasoning";
    const auto separate = PrepareChat(Serialize(body), fixture.hybrid, settings);
    ExpectPrompt(fixture.hybrid, separate, expectedHistory + HybridGenerationPrompt(true),
                 "Inline and separate assistant reasoning history must produce the same complete prompt");

    auto literal = Request();
    literal["messages"][0]["content"] = "Quote <think>user text</think> exactly.";
    const auto quoted = PrepareChat(Serialize(literal), fixture.hybrid, settings);
    ExpectPrompt(fixture.hybrid, quoted,
                 "<|im_start|>user\nQuote <think>user text</think> exactly.<|im_end|>\n" + HybridGenerationPrompt(false),
                 "Hybrid history rendering altered literal tags in a user message");
    Expect(!quoted.startsInReasoning, "A user-quoted reasoning marker became the output channel");
}

void HybridTrustedTemplate(const Fixture& fixture) {
    const auto settings = HybridSettings(fixture);
    for (bool thinking : {false, true}) {
        auto body = Request();
        body["enable_thinking"] = thinking;
        const auto prepared = PrepareChat(Serialize(body), fixture.tokenizer, settings);
        ExpectPrompt(fixture.tokenizer, prepared,
                     "TRUSTED|<|im_start|>user\nHi<|im_end|>\n" + HybridGenerationPrompt(thinking),
                     "A trusted checkpoint template must take precedence over the Hybrid fallback");
    }

    const std::string templatePrefix =
        "{%- for message in messages -%}"
        "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}"
        "{%- endfor -%}{{- '<|im_start|>assistant\\n' -}}";
    struct Suffix {
        const char* source;
        const char* rendered;
        bool thinking;
        bool startsInReasoning;
    };
    const std::vector<Suffix> suffixes = {
        {"{{- '<think>\\n' -}}", "<think>\n", false, true},
        {"{{- '<think>\\n</think>\\n' -}}", "<think>\n</think>\n", true, false},
        {"", "", true, false}
    };
    TempDirectory directory;
    for (size_t index = 0; index < suffixes.size(); ++index) {
        const auto& suffix = suffixes[index];
        const auto path = directory.path / std::to_string(index);
        WriteTokenizer(path, templatePrefix + suffix.source);
        Tokenizer tokenizer;
        Expect(tokenizer.load(path.string()), "Could not load checkpoint generation-prefix fixture");
        auto body = Request();
        body["messages"][0]["content"] = "literal <think>";
        body["enable_thinking"] = suffix.thinking;
        const auto prepared = PrepareChat(Serialize(body), tokenizer, settings);
        ExpectPrompt(tokenizer, prepared,
                     std::string("<|im_start|>user\nliteral <think><|im_end|>\n<|im_start|>assistant\n") + suffix.rendered,
                     "Checkpoint generation suffix changed during Hybrid preparation");
        Expect(prepared.startsInReasoning == suffix.startsInReasoning,
               "Output reasoning state must come from the rendered suffix, not the request flag or a history marker");
    }
}

void HybridPreparedOutputParity(const Fixture& fixture) {
    const auto settings = HybridSettings(fixture);
    const std::string thought = "\n" + Utf8(0x63a8) + Utf8(0x7406) + Utf8(0x1f642) + "  \n";
    const std::string visible = "\n" + Utf8(0x7b54) + Utf8(0x6848) + " <tag>ok</tag>";
    struct Scenario {
        bool thinking;
        const char* control;
        bool startsInReasoning;
        std::string output;
        std::string reasoning;
        std::string content;
        wire::EndReason reason = wire::EndReason::StopToken;
    };
    const std::vector<Scenario> scenarios = {
        {false, "", false, visible, "", visible},
        {true, "", true, thought + "</think>" + visible, thought, visible},
        {false, "<|think_on|>", true, thought + "</think>" + visible, thought, visible},
        {true, "<|think_off|>", false, visible, "", visible},
        {true, "", true, thought, thought, "", wire::EndReason::Length}
    };
    for (const auto& scenario : scenarios) {
        auto body = Request();
        body["max_tokens"] = 32;
        body["enable_thinking"] = scenario.thinking;
        body["messages"][0]["content"] = std::string("Hi ") + scenario.control;
        const auto plainRequest = PrepareChat(Serialize(body), fixture.hybrid, settings);
        body["stream"] = true;
        body["stream_options"]["include_usage"] = true;
        const auto streamRequest = PrepareChat(Serialize(body), fixture.hybrid, settings);
        Expect(plainRequest.startsInReasoning == scenario.startsInReasoning &&
               streamRequest.startsInReasoning == scenario.startsInReasoning && plainRequest.promptIds == streamRequest.promptIds,
               "Prepared Hybrid stream/plain requests disagree on the rendered reasoning state");
        const auto nonstream = RunOutput(plainRequest, scenario.output, scenario.output.size(), scenario.reason);
        Expect(nonstream.frames.empty(), "Nonstream Hybrid completion emitted SSE");
        const auto expected = Parse(nonstream.completion.json);
        const auto& message = expected["choices"][0]["message"];
        Expect(message["content"].asString() == scenario.content && message["reasoning_content"].asString() == scenario.reasoning,
               "Hybrid generation prefix leaked reasoning into visible content or discarded text");
        for (size_t chunk : {size_t(1), size_t(2), size_t(7), scenario.output.size()}) {
            const auto streamed = RunOutput(streamRequest, scenario.output, chunk, scenario.reason);
            const auto view = Inspect(streamed.frames, true);
            Expect(view.content == scenario.content && view.reasoning == scenario.reasoning &&
                   view.roles == 1 && view.done == 1 && view.finishes == 1 && view.usageChunks == 1 && view.errors == 0,
                   "Token-fragmented Hybrid output differs from its prepared reasoning contract");
            Expect(view.finishReason == (scenario.reason == wire::EndReason::Length ? "length" : "stop") &&
                   view.usage == expected["usage"] && Parse(streamed.completion.json) == expected,
                   "Hybrid JSON and SSE completion, finish reason, or usage disagree");
        }
    }
}

void HybridVisionTextBoundary(const Fixture& fixture) {
    const auto settings = HybridSettings(fixture);
    auto body = Request();
    body["messages"][0]["content"] = Json::arrayValue;
    Json::Value text(Json::objectValue);
    text["type"] = "text";
    text["text"] = "Describe this text.";
    body["messages"][0]["content"].append(text);
    const auto textOnly = PrepareChat(Serialize(body), fixture.hybrid, settings);
    const auto visionExport = PrepareChat(Serialize(body), fixture.hybridVision, settings);
    Expect(visionExport.promptIds == textOnly.promptIds && visionExport.options.stopTokenIds == textOnly.options.stopTokenIds,
           "Vision architecture metadata changed the pure-text HTTP tokenizer path");
    for (const int marker : {248053, 248054, 248056}) {
        Expect(std::find(visionExport.promptIds.begin(), visionExport.promptIds.end(), marker) == visionExport.promptIds.end(),
               "Pure-text Hybrid request received an implicit vision marker");
    }
    for (const char* type : {"image", "image_url", "video", "audio", "input_audio"}) {
        auto media = body;
        media["messages"][0]["content"][0]["type"] = type;
        ExpectError([&] { PrepareChat(Serialize(media), fixture.hybridVision, settings); },
                    400, "unsupported_content_type", "messages[0].content[0].type");
    }
    auto image = body;
    image["messages"][0]["content"][0].removeMember("text");
    image["messages"][0]["content"][0]["type"] = "image_url";
    image["messages"][0]["content"][0]["image_url"]["url"] = "file:///not-loaded.png";
    ExpectError([&] { PrepareChat(Serialize(image), fixture.hybridVision, settings); },
                400, "unsupported_content_type", "messages[0].content[0].type");
}

void HybridLimitsAndTemplateFailures(const Fixture& fixture) {
    auto settings = HybridSettings(fixture);
    auto body = Request();
    body["max_tokens"] = 1;
    const auto baseline = PrepareChat(Serialize(body), fixture.hybrid, settings);
    settings.maxPromptTokens = static_cast<uint32_t>(baseline.promptIds.size());
    settings.maxContextTokens = settings.maxPromptTokens + 1;
    Expect(PrepareChat(Serialize(body), fixture.hybrid, settings).promptIds == baseline.promptIds,
           "Exact Hybrid prompt/context boundary was rejected");
    --settings.maxContextTokens;
    ExpectError([&] { PrepareChat(Serialize(body), fixture.hybrid, settings); }, 400, "context_length_exceeded");
    settings = HybridSettings(fixture);
    ExpectError([&] { PrepareChat(Serialize(body), fixture.brokenTemplate, settings); }, 500, "chat_template_failed");
    ExpectError([&] { PrepareChat(Serialize(body), fixture.noEos, settings); }, 500, "tokenizer_failed");
    body["chat_template_kwargs"]["enable_thinking"] = true;
    {
        const auto ignoredKwargs = PrepareChat(Serialize(body), fixture.hybrid, settings);
        Expect(ignoredKwargs.promptIds == baseline.promptIds,
               "chat_template_kwargs must be ignored and never alter rendered promptIds");
    }
    body.removeMember("chat_template_kwargs");
    body["enable_thinking"] = 1;
    ExpectError([&] { PrepareChat(Serialize(body), fixture.hybrid, settings); },
                400, "invalid_parameter", "enable_thinking");
}

void NonstreamAndSseSchema() {
    const auto nonstream = RunOutput("hello", 1, false, false);
    Expect(nonstream.frames.empty(), "Nonstream output emitted SSE");
    const auto value = Parse(nonstream.completion.json);
    const auto& choice = value["choices"][0];
    Expect(value["id"].asString() == Identity().id && value["object"].asString() == "chat.completion" &&
           value["created"].asInt64() == Identity().createdUnixSeconds && value["model"].asString() == Identity().model,
           "Nonstream response identity/schema is incorrect");
    Expect(value["choices"].size() == 1 && choice["index"].asInt() == 0 && choice["finish_reason"].asString() == "stop" &&
           choice["message"]["role"].asString() == "assistant" && choice["message"]["content"].asString() == "hello" &&
           choice["message"]["reasoning_content"].asString().empty() && !choice.isMember("delta"), "Nonstream message is incorrect");
    Expect(value["usage"]["prompt_tokens"].asUInt64() == 3 && value["usage"]["completion_tokens"].asUInt64() == 5 &&
           value["usage"]["total_tokens"].asUInt64() == 8, "Usage must come from prompt IDs and verified summary counts");
    for (bool usage : {false, true}) {
        const auto streamed = RunOutput("hello", 2, true, usage);
        const auto view = Inspect(streamed.frames, usage);
        Expect(view.roles == 1 && view.done == 1 && view.finishes == 1 && view.finishReason == "stop" && view.errors == 0 &&
               view.content == "hello" && view.reasoning.empty() && view.usageChunks == (usage ? 1 : 0), "SSE sequence is incorrect");
        if (usage) Expect(view.usage == value["usage"], "SSE and nonstream usage differ");
        Expect(Parse(streamed.completion.json) == value, "Stream aggregation differs from nonstream output");
    }
}

void FragmentationAndReasoning() {
    const std::string thought = "\n" + Utf8(0x63a8) + Utf8(0x7406) + Utf8(0x1f642) + "  \n";
    const std::string visible = "\nB <tag>" + Utf8(0x4fdd) + Utf8(0x7559) + "</tag> <thi";
    const std::string text = "A <think>" + thought + "</think>" + visible;
    for (size_t chunk : {size_t(1), size_t(2), size_t(5), size_t(17), text.size()}) {
        const auto run = RunOutput(text, chunk);
        const auto stream = Inspect(run.frames, true);
        const auto value = Parse(run.completion.json);
        Expect(stream.content == "A " + visible && stream.reasoning == thought, "UTF-8/marker splitting changed visible whitespace or channels");
        Expect(value["choices"][0]["message"]["content"].asString() == stream.content &&
               value["choices"][0]["message"]["reasoning_content"].asString() == stream.reasoning,
               "Canonical stream and final message disagree");
        const auto initial = RunOutput(thought + "</think>" + visible, chunk, true, true, true);
        const auto initialView = Inspect(initial.frames, true);
        Expect(initialView.content == visible && initialView.reasoning == thought, "Prompt-open reasoning leaked into content");
    }
    const auto partial = RunOutput("literal <thi", 1);
    Expect(Inspect(partial.frames, true).content == "literal <thi", "Incomplete marker suffix was dropped at finish");
    const auto unfinished = RunOutput("prefix <think>\nunfinished ", 2);
    const auto view = Inspect(unfinished.frames, true);
    Expect(view.content == "prefix " && view.reasoning == "\nunfinished ", "Unclosed thinking did not preserve its complete text");
    const std::string scalars = Utf8(0x80) + Utf8(0x7ff) + Utf8(0x800) + Utf8(0xd7ff) + Utf8(0xe000) + Utf8(0x10000) + Utf8(0x10ffff);
    Expect(Inspect(RunOutput(scalars, 1).frames, true).content == scalars, "Valid UTF-8 boundary scalars were altered");
}

Json::Value Tool(const std::string& name) {
    Json::Value tool(Json::objectValue);
    tool["type"] = "function";
    tool["function"]["name"] = name;
    tool["function"]["description"] = "Look up a city";
    tool["function"]["parameters"] = Parse(R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})");
    return tool;
}

Json::Value ToolRequest() {
    auto body = Request();
    body["tools"].append(Tool("weather"));
    body["tools"].append(Tool("calc"));
    return body;
}

Json::Value HistoryCall(const std::string& id, const std::string& name = "weather") {
    Json::Value call(Json::objectValue);
    call["id"] = id;
    call["type"] = "function";
    call["function"]["name"] = name;
    call["function"]["arguments"] = R"({"city":"北京"})";
    return call;
}

Json::Value ToolHistory() {
    auto body = ToolRequest();
    Json::Value assistant(Json::objectValue);
    assistant["role"] = "assistant";
    assistant["content"] = Json::nullValue;
    assistant["tool_calls"].append(HistoryCall("call_a"));
    assistant["tool_calls"].append(HistoryCall("call_b", "old_tool"));
    body["messages"].append(assistant);
    Json::Value response(Json::objectValue);
    response["role"] = "tool";
    response["content"] = "Result for old_tool";
    response["tool_call_id"] = "call_b";
    body["messages"].append(response);
    response["content"] = "晴天";
    response["name"] = "weather";
    response["tool_call_id"] = "call_a";
    body["messages"].append(response);
    return body;
}

PreparedChat ToolOutputRequest(bool stream = true, aila::chat::ToolChoice choice = aila::chat::ToolChoice::Auto) {
    auto prepared = OutputRequest(stream, true);
    prepared.chatRequest.tool_choice = choice;
    for (const auto* name : {"weather", "calc"}) {
        aila::chat::ChatTool tool;
        tool.name = name;
        prepared.chatRequest.tools.push_back(std::move(tool));
    }
    return prepared;
}

void ToolDefinitionsAndChoice(const Fixture& fixture) {
    auto body = ToolRequest();
    auto prepared = fixture.Prepare(body);
    Expect(prepared.chatRequest.tools.size() == 2 && prepared.parallelToolCalls &&
        prepared.chatRequest.tool_choice == aila::chat::ToolChoice::Auto, "Tool defaults were lost");
    Expect(prepared.chatRequest.tools[0].name == "weather" &&
        Parse(prepared.chatRequest.tools[0].parameters_json) == body["tools"][0]["function"]["parameters"], "Tool schema was altered");
    body["parallel_tool_calls"] = false;
    body["tools"][0]["function"]["strict"] = false;
    for (const auto& choice : {"none", "auto", "required"}) {
        body["tool_choice"] = choice;
        Expect(!fixture.Prepare(body).parallelToolCalls, "parallel_tool_calls was ignored");
    }
    body["tool_choice"] = Parse(R"({"type":"function","function":{"name":"calc"}})");
    prepared = fixture.Prepare(body);
    Expect(prepared.chatRequest.tool_choice == aila::chat::ToolChoice::Function &&
        prepared.chatRequest.tool_choice_function_name == "calc", "Named tool choice was lost");
    body["tools"][0]["function"].removeMember("parameters");
    Expect(fixture.Prepare(body).chatRequest.tools[0].parameters_json == "{}", "Omitted parameters did not default to an object");
    body = Request(); body["tools"] = Json::arrayValue; body["tool_choice"] = "none";
    Expect(fixture.Prepare(body).chatRequest.tools.empty(), "Empty tools changed the text contract");
}

void InvalidToolDefinitions(const Fixture& fixture) {
    for (const auto& invalid : {Json::Value(4), Json::Value(Json::objectValue)}) {
        auto body = ToolRequest(); body["tools"] = invalid;
        ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "tools");
    }
    auto body = ToolRequest();
    body["tools"] = Json::arrayValue;
    for (size_t index = 0; index < 513; ++index) body["tools"].append(Tool("t" + std::to_string(index)));
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "tools");
    for (const auto& name : std::vector<std::string>{"", "with space", "工具", "bad\nname", std::string(129, 'a')}) {
        body = ToolRequest(); body["tools"][0]["function"]["name"] = name;
        ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "tools[0].function.name");
    }
    body = ToolRequest(); body["tools"][1] = body["tools"][0];
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "tools[1].function.name");
    for (const char* field : {"type", "function"}) {
        body = ToolRequest(); body["tools"][0].removeMember(field);
        ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", std::string("tools[0].") + field);
    }
    body = ToolRequest(); body["tools"][0]["function"]["strict"] = true;
    Expect(fixture.Prepare(body).chatRequest.tools.size() == 2, "strict=true should be accepted");
    body["tools"][0]["function"]["strict"] = Json::nullValue;
    Expect(fixture.Prepare(body).chatRequest.tools.size() == 2, "strict=null should be accepted");
    body["tools"][0]["function"]["strict"] = "false";
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "tools[0].function.strict");
    for (const auto& invalid : {Json::Value(), Json::Value("{}"), Json::Value(Json::arrayValue)}) {
        body = ToolRequest(); body["tools"][0]["function"]["parameters"] = invalid;
        ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "tools[0].function.parameters");
    }
    // P0-3: Tool schemas up to 4 MiB are accepted; > 4 MiB is rejected.
    {
        auto bigSettings = fixture.settings;
        bigSettings.maxBodyBytes = 8 * 1024 * 1024;
        bigSettings.maxContextTokens = 262144;
        bigSettings.maxPromptTokens = 262144;
        body = ToolRequest();
        body["tools"][0]["function"]["parameters"]["description"] = std::string(128 * 1024, 'x');
        Expect(!PrepareChat(Serialize(body), fixture.tokenizer, bigSettings).promptIds.empty(),
               "128 KiB tool parameter schema should be accepted under raised 4 MiB cap");
        body["tools"][0]["function"]["parameters"]["description"] = std::string(4 * 1024 * 1024, 'x');
        ExpectError([&] { PrepareChat(Serialize(body), fixture.tokenizer, bigSettings); },
                    400, "invalid_parameter", "tools[0].function.parameters");
    }
    body = ToolRequest(); body["tools"][0]["function"]["description"] = std::string(131073, 'x');
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "tools[0].function.description");
    body = ToolRequest(); body["tools"][0]["function"]["extra"] = false;
    Expect(!fixture.Prepare(body).promptIds.empty(), "Extra field on tool function should be ignored");
    for (const auto& invalid : {Json::Value("sometimes"), Json::Value(false), Json::Value(Json::arrayValue)}) {
        body = ToolRequest(); body["tool_choice"] = invalid;
        ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "tool_choice");
    }
    body = Request(); body["tool_choice"] = "required";
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "tool_choice");
    body = ToolRequest(); body["tool_choice"] = Parse(R"({"type":"function","function":{"name":"missing"}})");
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "tool_choice.function.name");
    body = ToolRequest(); body["parallel_tool_calls"] = 0;
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "parallel_tool_calls");
}

void ToolHistoryValidation(const Fixture& fixture) {
    auto body = ToolHistory();
    auto prepared = fixture.Prepare(body);
    Expect(prepared.chatRequest.messages[1].tool_calls.size() == 2 &&
        prepared.chatRequest.messages[2].tool_call_id == "call_b", "Tool history correlation was lost");
    // Reusing one call id across separate assistant turns is valid and binds
    // each tool result to that turn's function name.
    {
        auto repeatedBody = ToolRequest();
        const std::array<const char*, 2> turnNames{"weather", "calc"};
        for (const char* name : turnNames) {
            Json::Value assistant(Json::objectValue);
            assistant["role"] = "assistant";
            assistant["content"] = Json::nullValue;
            assistant["tool_calls"].append(HistoryCall("call_0", name));
            repeatedBody["messages"].append(assistant);
            Json::Value toolResult(Json::objectValue);
            toolResult["role"] = "tool";
            toolResult["name"] = name;
            toolResult["content"] = "ok";
            toolResult["tool_call_id"] = "call_0";
            repeatedBody["messages"].append(toolResult);
        }
        auto repeated = fixture.Prepare(repeatedBody);
        Expect(repeated.chatRequest.messages.size() == 5 &&
            repeated.chatRequest.messages[2].tool_call_id == "call_0" &&
            repeated.chatRequest.messages[4].tool_call_id == "call_0",
            "Repeated tool call ids across turns should correlate in order");
        repeatedBody["messages"][4]["name"] = "weather";
        ExpectError([&] { fixture.Prepare(repeatedBody); }, 400, "invalid_parameter", "messages[4].name");
    }
    body["messages"][1].removeMember("content");
    fixture.Prepare(body);
    body["tools"] = Json::arrayValue;
    fixture.Prepare(body); // Historical functions need not be currently offered.
    const std::vector<std::pair<std::string, std::function<void(Json::Value&)>>> invalid = {
        {"messages[1].tool_calls[1].id", [](auto& b) { b["messages"][1]["tool_calls"][1]["id"] = "call_a"; }},
        {"messages[2].tool_call_id", [](auto& b) { b["messages"][2]["tool_call_id"] = "unknown"; }},
        {"messages[3].tool_call_id", [](auto& b) { b["messages"][3]["tool_call_id"] = "call_b"; }},
        {"messages[2].role", [](auto& b) { b["messages"][2] = Request()["messages"][0]; }},
        {"messages[3].name", [](auto& b) { b["messages"][3]["name"] = "calc"; }},
        {"messages[1].tool_calls", [](auto& b) { b["messages"][1]["tool_calls"] = Json::arrayValue; }},
        {"messages[1].tool_calls[0].type", [](auto& b) { b["messages"][1]["tool_calls"][0]["type"] = "custom"; }},
        {"messages[0].tool_calls", [](auto& b) { b["messages"][0]["tool_calls"] = b["messages"][1]["tool_calls"]; }},
        {"messages[0].tool_call_id", [](auto& b) { b["messages"][0]["tool_call_id"] = "call_a"; }},
        {"messages", [](auto& b) { b["messages"].resize(3); }},
        {"messages[3].content", [](auto& b) { b["messages"][3]["content"] = Json::nullValue; }},
    };
    for (const auto& [parameter, mutate] : invalid) {
        body = ToolHistory(); mutate(body);
        ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", parameter);
    }
    for (const auto& arguments : std::vector<std::string>{"", "[]", "null", "{\"x\":1,\"x\":2}", "{\"x\":01}", "{\"x\":\"\\ud800\"}",
                                  "{} {}", "{\"x\":"}) {
        body = ToolHistory(); body["messages"][1]["tool_calls"][0]["function"]["arguments"] = arguments;
        ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "messages[1].tool_calls[0].function.arguments");
    }
    {
        auto bigSettings = fixture.settings;
        bigSettings.maxBodyBytes = 8 * 1024 * 1024;
        body = ToolHistory();
        body["messages"][1]["tool_calls"][0]["function"]["arguments"] = std::string(4 * 1024 * 1024 + 1, ' ');
        ExpectError([&] { PrepareChat(Serialize(body), fixture.tokenizer, bigSettings); },
                    400, "invalid_parameter", "messages[1].tool_calls[0].function.arguments");
    }
    // Re-appending the assistant message is rejected because its calls have no
    // results, not because the (now repeated) ids are duplicated.
    body = ToolHistory(); body["messages"].append(body["messages"][1]);
    ExpectError([&] { fixture.Prepare(body); }, 400, "invalid_parameter", "messages");
}

void ToolTemplates(const Fixture& fixture) {
    auto body = ToolHistory(); body["tool_choice"] = "required";
    const auto dense = PrepareChat(Serialize(body), fixture.fallback, fixture.settings);
    const auto prompt = fixture.fallback.decode(std::vector<int>(dense.promptIds.begin(), dense.promptIds.end()));
    Expect(prompt.find("<tools>") != std::string::npos && prompt.find("You must call at least one tool") != std::string::npos &&
        prompt.find("call_a") != std::string::npos && prompt.find("call_b") != std::string::npos &&
        prompt.find("old_tool") != std::string::npos && prompt.find("晴天") != std::string::npos &&
        prompt.find("\"city\"") != std::string::npos, "Fallback lost tool definitions, history, or choice");
    body = ToolRequest(); body["tool_choice"] = Parse(R"({"type":"function","function":{"name":"calc"}})");
    const auto named = PrepareChat(Serialize(body), fixture.fallback, fixture.settings);
    const auto namedPrompt = fixture.fallback.decode(std::vector<int>(named.promptIds.begin(), named.promptIds.end()));
    Expect(namedPrompt.find("weather") == std::string::npos && namedPrompt.find("You must call calc") != std::string::npos,
        "Named choice did not filter fallback tools");
    body["tool_choice"] = "none";
    const auto none = PrepareChat(Serialize(body), fixture.fallback, fixture.settings);
    Expect(none.promptIds == PrepareChat(Serialize(Request()), fixture.fallback, fixture.settings).promptIds,
        "Disabled tools changed the no-tool fallback prompt");
    auto settings = fixture.settings; settings.family = ModelFamily::Qwen35Hybrid;
    body = ToolHistory(); body["tool_choice"] = "required";
    const auto hybrid = PrepareChat(Serialize(body), fixture.hybrid, settings);
    const auto hybridPrompt = fixture.hybrid.decode(std::vector<int>(hybrid.promptIds.begin(), hybrid.promptIds.end()));
    Expect(hybridPrompt.find("<tools>") != std::string::npos && hybridPrompt.find("<function=weather>") != std::string::npos &&
        hybridPrompt.find("晴天") != std::string::npos && hybridPrompt.find("MUST call at least one") != std::string::npos,
        "Hybrid fixed template lost tool definitions/history/choice");
}

void ToolOutputFormatsAndFragmentation() {
    const std::vector<std::pair<std::string, std::string>> blocks = {
        {R"(<tool_call>{"name":"weather","arguments":{"city":"北京","flags":[true,null,2]}}</tool_call>)", R"({"city":"北京","flags":[true,null,2]})"},
        {R"(<tool_call>{"name":"weather","arguments":"{\"city\":\"北京\"}"}</tool_call>)", R"({"city":"北京"})"},
        {"<tool_call>\n<function=weather>\n<parameter=city>北京</parameter>\n</function>\n</tool_call>", R"({"city":"北京"})"},
        {R"(<tool_call><weather city="北京" /></tool_call>)", R"({"city":"北京"})"},
        {R"(<tool_call><weather city="北京"></weather></tool_call>)", R"({"city":"北京"})"},
    };
    for (const auto& [block, expected] : blocks) {
        const auto plain = RunOutput(ToolOutputRequest(false), block, block.size());
        const auto message = Parse(plain.completion.json)["choices"][0]["message"];
        Expect(message["content"].isNull() && message["tool_calls"].size() == 1 &&
            Parse(message["tool_calls"][0]["function"]["arguments"].asString()) == Parse(expected), "JSON tool result is malformed");
        Expect(plain.completion.warnings.empty(), "Valid tool output emitted legacy diagnostics");
        for (const auto size : {size_t(1), size_t(7), block.size()}) {
            const auto stream = RunOutput(ToolOutputRequest(), block, size);
            const auto view = Inspect(stream.frames, true, true);
            Expect(view.content.empty() && view.reasoning.empty() && view.toolCalls == message["tool_calls"] &&
                view.finishReason == "tool_calls" && view.done == 1 && view.finishes == 1 && view.usageChunks == 1,
                "Fragmented SSE differs from the tool completion");
            Expect(stream.completion.json == plain.completion.json, "Stream/nonstream tool JSON changed");
        }
    }
    const std::string first = blocks[0].first;
    const std::string second = R"(<tool_call>{"name":"calc","arguments":{"x":3}}</tool_call>)";
    const auto run = RunOutput(ToolOutputRequest(), "<think>Plan</think>Before " + first + "\n" + second + " after", 1);
    const auto view = Inspect(run.frames, true, true);
    Expect(view.toolCalls.size() == 2 && view.toolCalls[0]["id"] != view.toolCalls[1]["id"] &&
        view.content == "Before \n after" && view.reasoning == "Plan", "Mixed tool/reasoning/text output lost order or IDs");
    const auto length = RunOutput(ToolOutputRequest(), first, 2, wire::EndReason::Length);
    Expect(Inspect(length.frames, true, true).finishReason == "length", "Tools hid a token length termination");
    auto prepared = ToolOutputRequest(); prepared.chatRequest.tool_choice = aila::chat::ToolChoice::None;
    const auto none = RunOutput(prepared, first, 1);
    Expect(Inspect(none.frames, true).content == first && !none.completion.warnings.empty(), "tool_choice=none changed raw text behavior");
    const auto automatic = RunOutput(ToolOutputRequest(), "No tool needed.", 2);
    Expect(Inspect(automatic.frames, true, true).finishReason == "stop", "Auto requires a spurious tool call");
}

void ExpectToolFailure(const PreparedChat& prepared, const std::string& text, const std::string& code,
                       wire::EndReason reason = wire::EndReason::StopToken) {
    ChatOutput output(Identity(), prepared);
    auto frames = output.Begin();
    try {
        for (const char byte : text) Append(frames, output.PushText(std::string_view(&byte, 1)));
    } catch (const ApiError& error) { Expect(error.code == code, "Unexpected early tool failure: " + error.code); }
    const auto result = output.Finish(Summary(prepared, 5, reason));
    Append(frames, result.sseFrames);
    CheckFailure(result, frames, code, 502, true, true);
    Expect(output.Finish(Summary(prepared)).sseFrames.empty() && output.Fail(ApiError(500, "later", "later")).sseFrames.empty(),
        "Tool failure emitted a second terminal");
}

void ToolOutputPolicyAndErrors() {
    const std::string call = R"(<tool_call>{"name":"weather","arguments":{"city":"北京"}}</tool_call>)";
    auto prepared = ToolOutputRequest(); prepared.chatRequest.tool_choice = aila::chat::ToolChoice::Required;
    ExpectToolFailure(prepared, "No tool.", "tool_choice_violation");
    ExpectToolFailure(prepared, "", "tool_choice_violation", wire::EndReason::Length);
    RunOutput(prepared, call, 1);
    prepared.chatRequest.tool_choice = aila::chat::ToolChoice::Function;
    prepared.chatRequest.tool_choice_function_name = "calc";
    ExpectToolFailure(prepared, call, "tool_choice_violation");
    prepared.chatRequest.tool_choice_function_name = "weather";
    RunOutput(prepared, call, 1);
    prepared = ToolOutputRequest(); prepared.parallelToolCalls = false;
    RunOutput(prepared, call, 1);
    ExpectToolFailure(prepared, call + call, "tool_choice_violation");
    const std::vector<std::string> malformedClosed = {
        "<tool_call>broken</tool_call>",
        R"(<tool_call>{"name":"missing","arguments":{}}</tool_call>)",
        R"(<tool_call>{"name":"weather","arguments":[]}</tool_call>)",
        R"(<tool_call>{"name":"weather","arguments":{"x":1,"x":2}}</tool_call>)",
        R"(<tool_call>{"name":"weather","name":"calc","arguments":{}}</tool_call>)",
        R"(<tool_call>{"name":"weather","arguments":"{\"x\":01}"}</tool_call>)",
        R"(<tool_call>{"name":"weather","arguments":{"x":"\ud800"}}</tool_call>)",
        "<tool_call>prefix<function=weather></function></tool_call>",
        "<tool_call><function=weather></function>suffix</tool_call>",
        "<tool_call><function=weather></function><function=calc></function></tool_call>",
        "<tool_call><function=weather><parameter=x>one</parameter><parameter=x>two</parameter></function></tool_call>",
        "<tool_call><weather/>suffix</tool_call>",
    };
    for (const auto& text : malformedClosed) {
        ExpectToolFailure(ToolOutputRequest(), text, "invalid_tool_call");
        ExpectToolFailure(ToolOutputRequest(), text, "invalid_tool_call", wire::EndReason::Length);
    }
    // Unclosed <tool_call> that is genuinely truncated degrades gracefully to content
    // under tool_choice=auto on both StopToken and Length (matching Strata/vLLM), while
    // tool_choice=required still fails strictly with 502 invalid_tool_call on StopToken.
    const std::vector<std::string> trulyIncompleteBlocks = {
        "<tool_call><function=wea",
        R"(<tool_call>{"name":"weather","arguments":{)",
    };
    for (const auto& text : trulyIncompleteBlocks) {
        ExpectToolFailure(ToolOutputRequest(true, aila::chat::ToolChoice::Required), text, "invalid_tool_call", wire::EndReason::StopToken);
        {
            const auto reqPrep = ToolOutputRequest(false, aila::chat::ToolChoice::Required);
            ChatOutput out(Identity(), reqPrep);
            for (const char byte : text) (void)out.PushText(std::string_view(&byte, 1));
            const auto done = out.Finish(Summary(reqPrep, 7, wire::EndReason::StopToken));
            Expect(done.failed && done.httpStatus == 502 &&
                   Parse(done.json)["error"]["code"].asString() == "invalid_tool_call",
                   "Non-streaming unclosed <tool_call> under required must still fail 502 invalid_tool_call");
        }
        for (const auto endReason : {wire::EndReason::StopToken, wire::EndReason::Length}) {
            const std::string expectedFinish = (endReason == wire::EndReason::Length) ? "length" : "stop";
            for (bool streaming : {false, true}) {
                const auto run = RunOutput(ToolOutputRequest(streaming), text, 7, endReason);
                const auto parsed = Parse(run.completion.json);
                Expect(!run.completion.failed && run.completion.httpStatus == 200 &&
                       parsed["choices"][0]["finish_reason"].asString() == expectedFinish &&
                       parsed["choices"][0]["message"]["content"].asString() == text &&
                       !parsed["choices"][0]["message"].isMember("tool_calls") &&
                       !run.completion.warnings.empty(),
                       "Unclosed <tool_call> under auto did not degrade cleanly to content");
                if (streaming) {
                    const auto view = Inspect(run.frames, true, true);
                    Expect(view.content == text && view.toolCalls.empty() && view.finishReason == expectedFinish && view.errors == 0,
                           "Streamed unclosed <tool_call> under auto did not degrade cleanly to content");
                }
            }
        }
    }
    // Complete XML/JSON tool calls missing only trailing </tool_call> at StopToken recover
    // cleanly as valid tool_calls with a warning instead of failing with HTTP 502, while
    // Length still preserves the exact truncation semantics.
    const std::vector<std::string> missingClosingTagBlocks = {
        "<tool_call><function=weather></function>",
        R"(<tool_call>{"name":"weather","arguments":{}})",
    };
    for (const auto& text : missingClosingTagBlocks) {
        for (bool streaming : {false, true}) {
            const auto stopRun = RunOutput(ToolOutputRequest(streaming), text, 7, wire::EndReason::StopToken);
            const auto stopParsed = Parse(stopRun.completion.json);
            Expect(!stopRun.completion.failed && stopRun.completion.httpStatus == 200 &&
                   stopParsed["choices"][0]["finish_reason"].asString() == "tool_calls" &&
                   stopParsed["choices"][0]["message"]["tool_calls"].size() == 1 &&
                   stopParsed["choices"][0]["message"]["tool_calls"][0]["function"]["name"].asString() == "weather" &&
                   !stopRun.completion.warnings.empty(),
                   "Complete tool_call missing only </tool_call> at StopToken did not recover cleanly");
            if (streaming) {
                const auto view = Inspect(stopRun.frames, true, true);
                Expect(view.finishReason == "tool_calls" && view.errors == 0 &&
                       view.toolCalls.size() == 1 &&
                       view.toolCalls[0]["function"]["name"].asString() == "weather" &&
                       view.toolCalls[0]["function"]["arguments"].asString() == "{}",
                       "Streamed complete tool_call missing only </tool_call> at StopToken broke SSE");
            }
        }
        const bool alreadyStreamedXml = (text == "<tool_call><function=weather></function>");
        for (bool streaming : {false, true}) {
            const auto run = RunOutput(ToolOutputRequest(streaming), text, 7, wire::EndReason::Length);
            const auto parsed = Parse(run.completion.json);
            if (streaming && alreadyStreamedXml) {
                Expect(parsed["choices"][0]["finish_reason"].asString() == "length" &&
                       !parsed["choices"][0]["message"].isMember("tool_calls") &&
                       !run.completion.warnings.empty(),
                       "Streamed unclosed XML <tool_call> on Length did not converge cleanly");
                const auto view = Inspect(run.frames, true, true);
                Expect(view.finishReason == "length" && view.errors == 0 &&
                       view.toolCalls.size() == 1 &&
                       view.toolCalls[0]["function"]["name"].asString() == "weather",
                       "Streamed unclosed XML <tool_call> on Length lost streamed delta or failed");
            } else {
                Expect(parsed["choices"][0]["finish_reason"].asString() == "length" &&
                       parsed["choices"][0]["message"]["content"].asString() == text &&
                       !parsed["choices"][0]["message"].isMember("tool_calls") &&
                       !run.completion.warnings.empty(),
                       "Unclosed <tool_call> on Length did not degrade cleanly to content");
            }
        }
    }
    // Literal <tool_call> inside Markdown fenced code blocks or inline backticks/quotes in Content
    // must remain plain content instead of triggering Incomplete tool block 502.
    {
        const std::vector<std::string> literalToolMentions = {
            "Use `<tool_call>` to invoke a tool.",
            "Example:\n```xml\n<tool_call>\n<function=example>\n```\nDone.",
            "Quoted \"<tool_call>\" marker in prose.",
        };
        for (const auto& text : literalToolMentions) {
            for (bool streaming : {false, true}) {
                const auto run = RunOutput(ToolOutputRequest(streaming), text, 1, wire::EndReason::StopToken);
                const auto parsed = Parse(run.completion.json);
                Expect(!run.completion.failed && run.completion.httpStatus == 200 &&
                       parsed["choices"][0]["finish_reason"].asString() == "stop" &&
                       parsed["choices"][0]["message"]["content"].asString() == text &&
                       !parsed["choices"][0]["message"].isMember("tool_calls"),
                       "Literal fenced/quoted <tool_call> in content was falsely treated as a tool block");
            }
        }
    }
    std::string tooMany;
    for (size_t index = 0; index < 513; ++index) tooMany += call;
    ExpectToolFailure(ToolOutputRequest(), tooMany, "tool_call_limit_exceeded");
    ChatOutput cancelled(Identity(), ToolOutputRequest());
    auto frames = cancelled.Begin(); Append(frames, cancelled.PushText(call));
    auto summary = Summary(ToolOutputRequest()); summary.status = wire::RequestStatus::Cancelled; summary.endReason = wire::EndReason::Cancelled;
    const auto result = cancelled.Finish(summary); Append(frames, result.sseFrames);
    CheckFailure(result, frames, "request_cancelled", 409, true, true);
}

void HybridToolMarkerTokens(const Fixture& fixture) {
    auto settings = fixture.settings; settings.family = ModelFamily::Qwen35Hybrid;
    auto prepared = PrepareChat(Serialize(ToolRequest()), fixture.hybrid, settings);
    prepared.stream = true; prepared.includeUsage = true;
    Expect(fixture.hybrid.special_token_id("<tool_call>") == 248058 &&
        fixture.hybrid.special_token_id("</tool_call>") == 248059, "Hybrid tool fixture lost real added-token IDs");
    Expect(fixture.hybrid.decode(248058) == "<tool_call>" && fixture.hybrid.decode(248059) == "</tool_call>",
        "Non-special added tool markers should decode directly");
    const auto inner = fixture.hybrid.encode(R"({"name":"weather","arguments":{"city":"北京"}})");
    for (const bool atomicOpen : {false, true}) for (const bool atomicClose : {false, true}) {
        std::vector<int> tokens;
        if (atomicOpen) tokens.push_back(248058);
        else for (const unsigned char byte : std::string("<tool_call>")) tokens.push_back(byte);
        tokens.insert(tokens.end(), inner.begin(), inner.end());
        if (atomicClose) tokens.push_back(248059);
        else for (const unsigned char byte : std::string("</tool_call>")) tokens.push_back(byte);
        ChatOutput output(Identity(), prepared);
        auto frames = output.Begin();
        for (const int token : tokens) Append(frames, output.PushText(DecodeChatToken(fixture.hybrid, prepared, token)));
        const auto completion = output.Finish(Summary(prepared)); Append(frames, completion.sseFrames);
        const auto view = Inspect(frames, true, true);
        Expect(!completion.failed && view.toolCalls.size() == 1 && view.finishReason == "tool_calls" &&
            Parse(view.toolCalls[0]["function"]["arguments"].asString()) == Parse(R"({"city":"北京"})"),
            "Atomic or mixed-BPE tool markers were lost or duplicated in the HTTP decode path");
    }
    prepared.chatRequest.tool_choice = aila::chat::ToolChoice::None;
    Expect(DecodeChatToken(fixture.hybrid, prepared, 248058) == "<tool_call>",
           "special:false tool marker should decode as literal text when tool_choice=none");
    prepared.chatRequest.tool_choice = aila::chat::ToolChoice::Auto; prepared.chatRequest.tools.clear();
    Expect(DecodeChatToken(fixture.hybrid, prepared, 248059) == "</tool_call>",
           "special:false tool marker should decode as literal text when tools are absent");

    // When a tokenizer marks <tool_call>/</tool_call> with special:true, DecodeChatToken
    // must still expose them only when tools are active and suppress them otherwise.
    TempDirectory specialToolDir;
    WriteTokenizer(specialToolDir.path / "tok", "");
    Json::Value tokJson(Json::objectValue);
    tokJson["added_tokens"] = Json::arrayValue;
    for (const auto& [name, id] : std::vector<std::pair<const char*, int>>{
             {"<|im_start|>", 256}, {"<|im_end|>", 257}, {"<|endoftext|>", 258},
             {"<think>", 259}, {"</think>", 260}, {"<tool_call>", 261}, {"</tool_call>", 262}}) {
        Json::Value t(Json::objectValue);
        t["content"] = name;
        t["id"] = id;
        t["special"] = true;
        tokJson["added_tokens"].append(std::move(t));
    }
    Write(specialToolDir.path / "tok" / "tokenizer.json", Serialize(tokJson));
    Tokenizer specialToolTok;
    Expect(specialToolTok.load((specialToolDir.path / "tok").string()), "Failed to load special tool marker tokenizer");
    auto specialPrepared = PrepareChat(Serialize(ToolRequest()), specialToolTok, fixture.settings);
    Expect(specialToolTok.decode(261).empty() && DecodeChatToken(specialToolTok, specialPrepared, 261) == "<tool_call>",
           "DecodeChatToken did not expose special:true <tool_call> when tools enabled");
    specialPrepared.chatRequest.tool_choice = aila::chat::ToolChoice::None;
    Expect(DecodeChatToken(specialToolTok, specialPrepared, 261).empty(),
           "special:true tool marker leaked under tool_choice=none");
    specialPrepared.chatRequest.tool_choice = aila::chat::ToolChoice::Auto;
    specialPrepared.chatRequest.tools.clear();
    Expect(DecodeChatToken(specialToolTok, specialPrepared, 262).empty(),
           "special:true tool marker leaked when tools absent");
}

void ToolArgumentPrecision() {
    const std::string arguments = R"({ "large":18446744073709551615, "decimal":0.123456789012345678901234, "zero":-0.0, "tiny":1e-100 })";
    for (const bool stringArguments : {false, true}) {
        const auto raw = "<tool_call>{\"name\":\"calc\",\"arguments\":" +
            (stringArguments ? Serialize(Json::Value(arguments)) : arguments) + "}</tool_call>";
        const auto run = RunOutput(ToolOutputRequest(), raw, 1);
        const auto view = Inspect(run.frames, true, true);
        Expect(view.toolCalls[0]["function"]["arguments"].asString() == arguments,
            "Tool argument precision or original JSON spelling was changed");
        const auto message = Parse(run.completion.json)["choices"][0]["message"];
        Expect(message["tool_calls"] == view.toolCalls, "Argument precision differs between JSON and SSE");
    }
}

void ToolOutputFrameAndByteBounds() {
    std::string payload;
    for (size_t index = 0; index < 2200; ++index) payload += "北京🙂\x01";
    Json::Value raw(Json::objectValue);
    raw["name"] = "weather"; raw["arguments"]["city"] = payload;
    const auto text = "<tool_call>" + Serialize(raw) + "</tool_call>";
    const auto plain = RunOutput(ToolOutputRequest(false), text, text.size());
    const auto run = RunOutput(ToolOutputRequest(), text, 31);
    const auto view = Inspect(run.frames, true, true);
    Expect(view.toolDeltas >= 8 && view.toolCalls == Parse(plain.completion.json)["choices"][0]["message"]["tool_calls"],
        "Large tool arguments were not reassembled exactly");
    for (const auto& frame : run.frames) Expect(frame.size() <= 16384, "Tool delta exceeds the HTTP handoff frame limit");
    Expect(Parse(view.toolCalls[0]["function"]["arguments"].asString())["city"].asString() == payload, "Argument chunks split a Unicode scalar or escape");
    // 128 KiB tool arguments now succeed under the 4 MiB cap; > 4 MiB is rejected.
    {
        raw["arguments"]["city"] = std::string(128 * 1024, 'x');
        const std::string bigTool = "<tool_call>" + Serialize(raw) + "</tool_call>";
        ChatOutput bigOut(Identity(), ToolOutputRequest(true), 1024 * 1024);
        auto bigFrames = bigOut.Begin();
        Append(bigFrames, bigOut.PushText(bigTool));
        const auto bigDone = bigOut.Finish(Summary(ToolOutputRequest(true)));
        Append(bigFrames, bigDone.sseFrames);
        Expect(!bigDone.failed && bigDone.httpStatus == 200, "128 KiB tool call should succeed under 4 MiB limit");
        const auto bigView = Inspect(bigFrames, true, true);
        Expect(Parse(bigView.toolCalls[0]["function"]["arguments"].asString())["city"].asString().size() == 128 * 1024,
               "128 KiB tool call content was altered");

        raw["arguments"]["city"] = std::string(4 * 1024 * 1024, 'x');
        const std::string hugeTool = "<tool_call>" + Serialize(raw) + "</tool_call>";
        ChatOutput hugeOut(Identity(), ToolOutputRequest(true), 16 * 1024 * 1024);
        auto hugeFrames = hugeOut.Begin();
        try { Append(hugeFrames, hugeOut.PushText(hugeTool)); }
        catch (const ApiError& err) { Expect(err.code == "invalid_tool_call", "Unexpected error for >4MiB tool call: " + err.code); }
        const auto hugeDone = hugeOut.Finish(Summary(ToolOutputRequest(true)));
        Append(hugeFrames, hugeDone.sseFrames);
        CheckFailure(hugeDone, hugeFrames, "invalid_tool_call", 502, true, true);
    }
    ChatOutput bounded(Identity(), ToolOutputRequest(), 4096);
    auto frames = bounded.Begin();
    ExpectError([&] { bounded.PushText(text); }, 502, "output_limit_exceeded");
    const auto failed = bounded.Finish(Summary(ToolOutputRequest())); Append(frames, failed.sseFrames);
    CheckFailure(failed, frames, "output_limit_exceeded", 502, true, true);
    Expect(FrameBytes(frames) <= 4096, "Tool quota failure exhausted its error reserve");
    raw["arguments"]["city"] = std::string(650, '\\');
    const auto escaped = "<tool_call>" + Serialize(raw) + "</tool_call>";
    Expect(escaped.size() < 2048, "Serialized tool quota fixture hit the raw quota first");
    for (const bool streaming : {false, true}) {
        auto prepared = ToolOutputRequest(streaming);
        ChatOutput serialized(Identity(), prepared, 4096);
        auto emitted = serialized.Begin();
        try { Append(emitted, serialized.PushText(escaped)); }
        catch (const ApiError& error) { Expect(streaming && error.code == "output_limit_exceeded", "Unexpected tool quota exception"); }
        const auto failure = serialized.Finish(Summary(prepared)); Append(emitted, failure.sseFrames);
        Expect(failure.failed && Parse(failure.json)["error"]["code"].asString() == "output_limit_exceeded",
            "Serialized tool arguments escaped the output quota");
        if (streaming) CheckFailure(failure, emitted, "output_limit_exceeded", 502, true, true);
        Expect(FrameBytes(emitted) <= 4096, "Serialized tool quota failure exceeded its reserve");
    }
}

void ToolBlocksRemainText() {
    const std::vector<std::string> blocks = {
        "<tool_call><function=calc><parameter=x>1</parameter></function></tool_call>",
        "<tool_call>{\"name\":\"calc\",\"arguments\":{\"x\":1}}</tool_call>",
        "<tool_call>malformed</tool_call>", "<tool_call>unfinished",
        "<tool_call>{\"text\":\"<think>literal</think>\"}</tool_call>"
    };
    for (const auto& block : blocks) {
        const std::string text = "before " + block + " after";
        for (size_t chunk : {size_t(1), size_t(7), text.size()}) {
            const auto run = RunOutput(text, chunk);
            Expect(Inspect(run.frames, true).content == text, "Tool-like output was dropped, modified, or executed");
            const auto message = Parse(run.completion.json)["choices"][0]["message"];
            Expect(message["content"].asString() == text && !message.isMember("tool_calls"), "Tool output escaped the text-only response contract");
            Expect(!run.completion.warnings.empty() && run.completion.warnings.size() <= 4, "Tool recovery warnings are missing or unbounded");
            for (const auto& warning : run.completion.warnings) Expect(warning.size() <= 256, "Tool diagnostic exceeded its limit");
        }
    }
}

void OutputUtf8Errors() {
    const std::vector<std::string> invalid = {
        Bytes({0x80}), Bytes({0xc0, 0xaf}), Bytes({0xc2, 0x20}), Bytes({0xe0, 0x80, 0xaf}),
        Bytes({0xed, 0xa0, 0x80}), Bytes({0xf0, 0x80, 0x80, 0x80}), Bytes({0xf4, 0x90, 0x80, 0x80}),
        Bytes({0xf5, 0x80, 0x80, 0x80}), Bytes({0xff})
    };
    for (const auto& bad : invalid) {
        const auto prepared = OutputRequest();
        ChatOutput output(Identity(), prepared);
        auto frames = output.Begin();
        ExpectError([&] { output.PushText(bad); }, 502, "invalid_utf8_output");
        const auto completion = output.Finish(Summary(prepared, 5, wire::EndReason::Length));
        Append(frames, completion.sseFrames);
        CheckFailure(completion, frames, "invalid_utf8_output", 502);
    }
    for (const auto& suffix : {Bytes({0xc2}), Bytes({0xe4, 0xb8}), Bytes({0xf0, 0x9f, 0x99})}) {
        const auto prepared = OutputRequest();
        ChatOutput output(Identity(), prepared);
        auto frames = output.PushText("prefix " + suffix);
        const auto completion = output.Finish(Summary(prepared));
        Append(frames, completion.sseFrames);
        CheckFailure(completion, frames, "invalid_utf8_output", 502);
        Expect(Inspect(frames, false).content == "prefix ", "Incomplete UTF-8 leaked into a delta");
    }
    const std::string controls = std::string("A\0", 2) + "\"\\\n\tB";
    const auto run = RunOutput(controls, 1);
    Expect(Inspect(run.frames, true).content == controls, "Legal output controls were not JSON-escaped losslessly");
}

void LengthTruncatedUtf8() {
    const std::string replacement = Utf8(0xfffd);
    const std::vector<std::string> suffixes = {
        Bytes({0xe4}), Bytes({0xe4, 0xb8}), Bytes({0xf0}), Bytes({0xf0, 0x9f}), Bytes({0xf0, 0x9f, 0x99})
    };
    for (const auto& suffix : suffixes) {
        for (bool streaming : {false, true}) {
            for (bool reasoning : {false, true}) {
                for (size_t chunk : {size_t(1), suffix.size()}) {
                    auto prepared = OutputRequest(streaming, true, reasoning);
                    prepared.options.generation.maxNewTokens = 8;
                    ChatOutput output(Identity(), prepared);
                    auto frames = output.PushText("prefix ");
                    for (size_t offset = 0; offset < suffix.size(); offset += chunk) {
                        Append(frames, output.PushText(std::string_view(suffix).substr(offset, chunk)));
                    }
                    const auto completion = output.Finish(Summary(prepared, 8, wire::EndReason::Length));
                    Append(frames, completion.sseFrames);
                    Expect(!completion.failed, "A valid UTF-8 prefix at the token limit should not fail");
                    const auto value = Parse(completion.json);
                    const std::string expectedContent = reasoning ? "" : "prefix " + replacement;
                    const std::string expectedReasoning = reasoning ? "prefix " + replacement : "";
                    Expect(value["choices"][0]["finish_reason"].asString() == "length" &&
                           value["choices"][0]["message"]["content"].asString() == expectedContent &&
                           value["choices"][0]["message"]["reasoning_content"].asString() == expectedReasoning &&
                           value["usage"]["completion_tokens"].asUInt64() == 8,
                           "Length replacement changed its channel, finish reason, or actual token count");
                    if (streaming) {
                        const auto view = Inspect(frames, true);
                        Expect(view.content == expectedContent && view.reasoning == expectedReasoning &&
                               view.finishes == 1 && view.finishReason == "length" && view.done == 1 &&
                               view.usage["completion_tokens"].asUInt64() == 8,
                               "Length-truncated UTF-8 differs between SSE and final JSON");
                    } else Expect(frames.empty(), "Nonstream length replacement emitted SSE");
                    Expect(output.Finish(Summary(prepared, 8, wire::EndReason::Length)).sseFrames.empty(),
                           "Repeated finish emitted another replacement character");
                }
            }
        }
    }
    const auto prepared = OutputRequest();
    ChatOutput interrupted(Identity(), prepared);
    auto frames = interrupted.PushText("prefix " + suffixes.back());
    const auto completion = interrupted.Finish(Summary(prepared, 32, wire::EndReason::Length), true);
    Append(frames, completion.sseFrames);
    CheckFailure(completion, frames, "worker_connection_failed", 502);
    Expect(Inspect(frames, false).content == "prefix ", "Interrupted delivery must not become a successful replacement");
}

void LengthReplacementQuotas() {
    const auto prepared = OutputRequest();
    const auto summary = Summary(prepared, 32, wire::EndReason::Length);
    {
        // Hide most of the raw text in empty marker pairs so the final visible
        // output would fit; the additional replacement bytes alone exceed raw
        // capacity. Both modes must enforce that bound before serialization.
        std::string hidden;
        while (hidden.size() + 15 <= 2047) hidden += "<think></think>";
        hidden.append(2047 - hidden.size(), 'x');
        for (bool stream : {false, true}) {
            const auto request = OutputRequest(stream);
            ChatOutput output(Identity(), request, 4096);
            auto frames = output.PushText(hidden + Bytes({0xe4}));
            const auto completion = output.Finish(Summary(request, 32, wire::EndReason::Length));
            Append(frames, completion.sseFrames);
            Expect(completion.failed && Parse(completion.json)["error"]["code"].asString() == "output_limit_exceeded",
                   "UTF-8 replacement bypassed the raw output limit");
            if (stream) CheckFailure(completion, frames, "output_limit_exceeded", 502);
            Expect(FrameBytes(frames) <= 4096, "Length replacement overflow escaped the reserved error budget");
        }
    }
    {
        const auto prefixFrames = [](ChatOutput& output) {
            auto frames = output.Begin();
            for (char character : std::string("0123456789abcdef")) {
                Append(frames, output.PushText(std::string(1, character)));
            }
            return frames;
        };
        ChatOutput reference(Identity(), prepared);
        auto referenceFrames = prefixFrames(reference);
        const auto referenceCompletion = reference.Finish(summary);
        Expect(!referenceCompletion.failed, "SSE quota reference unexpectedly failed");
        Append(referenceFrames, referenceCompletion.sseFrames);
        const size_t exactBudget = FrameBytes(referenceFrames) + 2048;
        Expect(exactBudget >= 4096, "SSE quota fixture must exceed the minimum output budget");
        ChatOutput output(Identity(), prepared, exactBudget);
        auto frames = prefixFrames(output);
        Append(frames, output.PushText(Bytes({0xf0, 0x9f})));
        const auto completion = output.Finish(summary);
        Append(frames, completion.sseFrames);
        CheckFailure(completion, frames, "output_limit_exceeded", 502);
        Expect(FrameBytes(frames) <= exactBudget, "Replacement SSE frame was omitted from quota accounting");
    }
    {
        const auto request = OutputRequest(false);
        ChatOutput reference(Identity(), request);
        reference.PushText(std::string(2000, 'x'));
        const auto baseline = reference.Finish(summary);
        Expect(!baseline.failed, "JSON quota reference unexpectedly failed");
        const size_t exactBudget = baseline.json.size() + 2048;
        Expect(exactBudget >= 4096, "JSON quota fixture must exceed the minimum output budget");
        ChatOutput output(Identity(), request, exactBudget);
        output.PushText(std::string(2000, 'x') + Bytes({0xe4, 0xb8}));
        const auto completion = output.Finish(summary);
        Expect(completion.failed && completion.sseFrames.empty() && completion.json.size() <= exactBudget &&
               Parse(completion.json)["error"]["code"].asString() == "output_limit_exceeded",
               "Replacement UTF-8 bytes were omitted from JSON quota accounting");
    }
}

void RawAndSerializedQuotas() {
    const auto prepared = OutputRequest();
    {
        ChatOutput output(Identity(), prepared, 4096);
        auto frames = output.Begin();
        ExpectError([&] { output.PushText(std::string(3000, 'x')); }, 502, "output_limit_exceeded");
        const auto completion = output.Finish(Summary(prepared));
        Append(frames, completion.sseFrames);
        CheckFailure(completion, frames, "output_limit_exceeded", 502);
        Expect(FrameBytes(frames) <= 4096, "Raw overflow error escaped the reserved SSE budget");
    }
    {
        ChatOutput output(Identity(), prepared, 4096);
        auto frames = output.Begin();
        size_t pushes = 0;
        bool failed = false;
        for (; pushes < 100; ++pushes) {
            try { Append(frames, output.PushText("x")); }
            catch (const ApiError& error) { Expect(error.code == "output_limit_exceeded", "Unexpected quota failure"); failed = true; break; }
        }
        Expect(failed && pushes > 1, "Serialized SSE quota did not count envelope overhead");
        const auto completion = output.Finish(Summary(prepared));
        Append(frames, completion.sseFrames);
        CheckFailure(completion, frames, "output_limit_exceeded", 502);
        Expect(FrameBytes(frames) <= 4096, "SSE total bytes exceed the configured cap including failure and [DONE]");
    }
    {
        ChatOutput output(Identity(), OutputRequest(false), 4096);
        Expect(output.PushText(std::string(500, '\1')).empty(), "Nonstream quota test emitted SSE");
        const auto completion = output.Finish(Summary(prepared));
        Expect(completion.failed && completion.sseFrames.empty() && completion.json.size() <= 4096 &&
               Parse(completion.json)["error"]["code"].asString() == "output_limit_exceeded",
               "Nonstream quota ignored JSON escaping expansion");
    }
    {
        ChatOutput output(Identity(), prepared, 4096);
        auto frames = output.Begin();
        const ApiError huge(503, std::string(20000, '"'), Bytes({0xff}) + std::string(20000, '\1'), std::string(20000, '\\'));
        const auto completion = output.Fail(huge);
        Append(frames, completion.sseFrames);
        const auto error = Parse(completion.json)["error"];
        Expect(error["message"].asString().size() <= 512 && error["code"].asString().size() <= 64 &&
               error["param"].asString().size() <= 128 && FrameBytes(frames) <= 4096,
               "Failure diagnostics did not stay inside the sanitized error reserve");
        Expect(Inspect(frames, false).errors == 1, "Sanitized error is not a valid SSE JSON frame");
    }
}

void RemoteAndLocalFailures() {
    struct FailureCase { wire::RequestStatus status; wire::EndReason reason; std::optional<wire::ErrorCode> wireCode; const char* apiCode; int http; };
    const std::vector<FailureCase> cases = {
        {wire::RequestStatus::Cancelled, wire::EndReason::Cancelled, {}, "request_cancelled", 409},
        {wire::RequestStatus::Cancelled, wire::EndReason::OutputBackpressure, wire::ErrorCode::ResourceLimit, "output_backpressure", 503},
        {wire::RequestStatus::Cancelled, wire::EndReason::SchedulerStopped, wire::ErrorCode::SchedulerStopped, "server_stopping", 503},
        {wire::RequestStatus::Failed, wire::EndReason::RuntimeFault, wire::ErrorCode::RuntimeFault, "runtime_fault", 503},
        {wire::RequestStatus::Failed, wire::EndReason::Failed, wire::ErrorCode::RequestFailed, "generation_failed", 500}
    };
    const auto prepared = OutputRequest(true, true);
    for (const auto& failure : cases) {
        ChatOutput output(Identity(), prepared);
        auto frames = output.PushText("partial");
        auto summary = Summary(prepared);
        summary.status = failure.status; summary.endReason = failure.reason; summary.errorCode = failure.wireCode;
        const auto completion = output.Finish(summary);
        Append(frames, completion.sseFrames);
        CheckFailure(completion, frames, failure.apiCode, failure.http, true);
    }
    ChatOutput output(Identity(), prepared);
    auto frames = output.PushText("partial");
    const auto completion = output.Finish(Summary(prepared), true);
    Append(frames, completion.sseFrames);
    CheckFailure(completion, frames, "worker_connection_failed", 502, true);
}

void InvalidCompletionSummaries() {
    const auto prepared = OutputRequest();
    const std::vector<std::function<void(wire::Summary&)>> mutations = {
        [](auto& s) { ++s.promptTokensProcessed; }, [](auto& s) { --s.promptTokensProcessed; },
        [](auto& s) { s.generatedTokens = 33; s.eventCount = 34; }, [](auto& s) { ++s.eventCount; },
        [](auto& s) { s.endReason = wire::EndReason::None; }, [](auto& s) { s.errorCode = wire::ErrorCode::RuntimeFault; },
        [](auto& s) { s.message = "unexpected error on success"; }
    };
    for (const auto& mutate : mutations) {
        ChatOutput output(Identity(), prepared);
        auto frames = output.PushText("partial");
        auto summary = Summary(prepared); mutate(summary);
        const auto completion = output.Finish(summary);
        Append(frames, completion.sseFrames);
        CheckFailure(completion, frames, "invalid_completion_summary", 502);
    }
}

void EmptyLengthAndIdempotence() {
    auto prepared = OutputRequest(true, true);
    ChatOutput empty(Identity(), prepared);
    const auto zero = empty.Finish(Summary(prepared, 0));
    const auto zeroView = Inspect(zero.sseFrames, true);
    Expect(!zero.failed && zeroView.content.empty() && zeroView.roles == 1 && zeroView.done == 1 &&
           zeroView.usage["completion_tokens"].asUInt64() == 0, "Empty successful output did not complete correctly");
    Expect(empty.Finish(Summary(prepared, 0)).sseFrames.empty() && empty.Begin().empty(), "Repeated finish/begin duplicated SSE");
    const auto afterSuccess = empty.Fail(ApiError(500, "later", "later"));
    Expect(afterSuccess.json == zero.json && !afterSuccess.failed && afterSuccess.sseFrames.empty(), "Late failure rewrote a completed result");
    prepared.options.generation.maxNewTokens = 5;
    ChatOutput length(Identity(), prepared);
    auto frames = length.PushText("abc");
    const auto complete = length.Finish(Summary(prepared, 5, wire::EndReason::Length));
    Append(frames, complete.sseFrames);
    Expect(Inspect(frames, true).finishReason == "length", "Length termination was reported as a stop token");
    ExpectError([&] { length.PushText("late"); }, 500, "completion_finished");
    Expect(length.Finish(Summary(prepared, 5)).json == complete.json, "Repeated finish changed the cached result");
    ChatOutput failed(Identity(), prepared);
    const auto first = failed.Fail(ApiError(503, "unavailable", "worker missing"));
    const auto second = failed.Fail(ApiError(500, "different", "different"));
    Expect(first.failed && second.json == first.json && second.sseFrames.empty() &&
           failed.Finish(Summary(prepared)).sseFrames.empty(), "Repeated errors duplicated terminal SSE");
}

void MoveAndConstruction() {
    const auto prepared = OutputRequest();
    ChatOutput original(Identity(), prepared);
    auto frames = original.PushText("a");
    ChatOutput moved(std::move(original));
    Append(frames, moved.PushText("b"));
    const auto completion = moved.Finish(Summary(prepared));
    Append(frames, completion.sseFrames);
    Expect(Inspect(frames, false).content == "ab", "Moving the output adapter lost parser state");
    ExpectError([&] { ChatOutput output(Identity(), prepared, 4095); }, 500, "invalid_server_configuration");
    auto identity = Identity(); identity.id.clear();
    ExpectError([&] { ChatOutput output(identity, prepared); }, 500, "invalid_server_configuration");
    identity = Identity(); identity.model = Bytes({0x80});
    ExpectError([&] { ChatOutput output(identity, prepared); }, 500, "invalid_server_configuration");
    identity = Identity(); identity.createdUnixSeconds = -1;
    ExpectError([&] { ChatOutput output(identity, prepared); }, 500, "invalid_server_configuration");
    auto noPrompt = prepared; noPrompt.promptIds.clear();
    ExpectError([&] { ChatOutput output(Identity(), noPrompt); }, 500, "invalid_server_configuration");
}

void VisionChatPrepareAndFinalize(const Fixture& fixture) {
    auto visionSettings = fixture.settings;
    visionSettings.family = ModelFamily::Qwen35Hybrid;
    visionSettings.allowVision = true;

    // 1x1 PNG encoded as base64 data URI
    const std::string dataUri =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
    Json::Value body = Request();
    body["messages"][0]["content"] = Json::arrayValue;
    Json::Value imgPart(Json::objectValue);
    imgPart["type"] = "image_url";
    imgPart["image_url"]["url"] = dataUri;
    imgPart["image_url"]["detail"] = "auto";
    Json::Value txtPart(Json::objectValue);
    txtPart["type"] = "text";
    txtPart["text"] = "What is this?";
    body["messages"][0]["content"].append(imgPart);
    body["messages"][0]["content"].append(txtPart);

    auto prepared = PrepareChat(Serialize(body), fixture.hybrid, visionSettings);
    Expect(prepared.images.size() == 1 && prepared.images[0].ext == ".png" && !prepared.images[0].bytes.empty(),
           "Vision image was not extracted");
    Expect(prepared.promptIds.empty() && !prepared.renderedPromptTemplate.empty(),
           "Vision prompt should defer tokenization until FinalizeVisionChat");

    FinalizeVisionChat(prepared, {4}, fixture.hybrid, visionSettings);
    Expect(!prepared.promptIds.empty() && prepared.renderedPromptTemplate.empty(),
           "FinalizeVisionChat did not produce promptIds");

    // Verify piecewise token splicing matches legacy string-expansion reference bit-for-bit
    // across single-image, multi-image, adjacent-image, literal-pad, and cached-prefix prompts.
    {
        auto referenceExpandAndEncode = [](const std::string& tmpl,
                                           const std::string& sentinelPrefix,
                                           const std::vector<std::optional<uint32_t>>& counts,
                                           const Tokenizer& tok,
                                           std::vector<int32_t>& refIds,
                                           std::vector<std::pair<size_t, size_t>>& refSpans) {
            std::string expanded = tmpl;
            const bool muse = tok.special_token_id("<|image_start|>") >= 0 &&
                              tok.special_token_id("<|patch|>") >= 0 &&
                              tok.special_token_id("<|image_end|>") >= 0;
            const char* tStart = muse ? "<|image_start|>" : "<|vision_start|>";
            const char* tPad = muse ? "<|patch|>" : "<|image_pad|>";
            const char* tEnd = muse ? "<|image_end|>" : "<|vision_end|>";
            std::vector<uint32_t> presentCounts;
            for (size_t i = 0; i < counts.size(); ++i) {
                const std::string sentinel = sentinelPrefix + std::to_string(i) + ">>";
                const size_t pos = expanded.find(sentinel);
                if (pos == std::string::npos || !counts[i].has_value()) continue;
                std::string rep = tStart;
                for (uint32_t t = 0; t < *counts[i]; ++t) rep += tPad;
                rep += tEnd;
                expanded.replace(pos, sentinel.size(), rep);
                presentCounts.push_back(*counts[i]);
            }
            const auto raw = tok.encode(expanded);
            refIds.assign(raw.begin(), raw.end());
            refSpans.clear();
            const int padId = tok.special_token_id(tPad);
            if (padId >= 0) {
                std::vector<std::pair<size_t, size_t>> runs;
                for (size_t i = 0; i < refIds.size();) {
                    if (refIds[i] != padId) { ++i; continue; }
                    size_t j = i + 1;
                    while (j < refIds.size() && refIds[j] == padId) ++j;
                    runs.emplace_back(i, j);
                    i = j;
                }
                bool ok = (runs.size() == presentCounts.size());
                for (size_t i = 0; ok && i < runs.size(); ++i) {
                    ok = (runs[i].second - runs[i].first == presentCounts[i]);
                }
                if (ok) refSpans = std::move(runs);
            }
        };

        // 1. Single-image parity
        {
            auto p = PrepareChat(Serialize(body), fixture.hybrid, visionSettings);
            std::vector<int32_t> refIds;
            std::vector<std::pair<size_t, size_t>> refSpans;
            referenceExpandAndEncode(p.renderedPromptTemplate, p.visionSentinelPrefix, {17},
                                     fixture.hybrid, refIds, refSpans);
            FinalizeVisionChat(p, {17}, fixture.hybrid, visionSettings);
            Expect(p.promptIds == refIds, "Single-image spliced promptIds diverged from reference");
            Expect(p.visionTokenSpans == refSpans, "Single-image spliced spans diverged from reference");
        }

        // 2. Multi-image with interleaved text parity
        {
            Json::Value multi = Request();
            multi["messages"][0]["content"] = Json::arrayValue;
            multi["messages"][0]["content"].append(txtPart);
            multi["messages"][0]["content"].append(imgPart);
            Json::Value midTxt(Json::objectValue);
            midTxt["type"] = "text";
            midTxt["text"] = " compare with ";
            multi["messages"][0]["content"].append(midTxt);
            multi["messages"][0]["content"].append(imgPart);
            Json::Value endTxt(Json::objectValue);
            endTxt["type"] = "text";
            endTxt["text"] = " in detail.";
            multi["messages"][0]["content"].append(endTxt);

            auto p = PrepareChat(Serialize(multi), fixture.hybrid, visionSettings);
            std::vector<int32_t> refIds;
            std::vector<std::pair<size_t, size_t>> refSpans;
            referenceExpandAndEncode(p.renderedPromptTemplate, p.visionSentinelPrefix, {12, 35},
                                     fixture.hybrid, refIds, refSpans);
            FinalizeVisionChat(p, {12, 35}, fixture.hybrid, visionSettings);
            Expect(p.promptIds == refIds, "Multi-image spliced promptIds diverged from reference");
            Expect(p.visionTokenSpans == refSpans, "Multi-image spliced spans diverged from reference");
        }

        // 3. Adjacent images (no text between images) + ExtractVisionProbePrefix cached-prefix parity
        {
            Json::Value adj = Request();
            adj["messages"][0]["content"] = Json::arrayValue;
            adj["messages"][0]["content"].append(imgPart);
            adj["messages"][0]["content"].append(imgPart);
            adj["messages"][0]["content"].append(imgPart);
            adj["messages"][0]["content"].append(txtPart);

            auto p = PrepareChat(Serialize(adj), fixture.hybrid, visionSettings);
            const std::vector<std::string> hashes = {
                ComputeVisionImageHashHex("img-0"),
                ComputeVisionImageHashHex("img-1"),
                ComputeVisionImageHashHex("img-2"),
            };

            // Probe with first 2 images cached, 3rd image uncached
            std::vector<int32_t> probeIds;
            std::vector<VisionTokenSpan> probeSpans;
            const bool probeOk = ExtractVisionProbePrefix(
                p, hashes, {uint32_t{9}, uint32_t{14}, std::nullopt}, fixture.hybrid, probeIds, probeSpans);
            Expect(probeOk, "ExtractVisionProbePrefix failed on adjacent cached images");

            const std::string thirdSentinel = p.visionSentinelPrefix + "2>>";
            const size_t missPos = p.renderedPromptTemplate.find(thirdSentinel);
            Expect(missPos != std::string::npos, "Missing 3rd sentinel in renderedPromptTemplate");
            std::vector<int32_t> refProbeIds;
            std::vector<std::pair<size_t, size_t>> refProbeRawSpans;
            referenceExpandAndEncode(p.renderedPromptTemplate.substr(0, missPos), p.visionSentinelPrefix,
                                     {uint32_t{9}, uint32_t{14}, std::nullopt},
                                     fixture.hybrid, refProbeIds, refProbeRawSpans);
            Expect(probeIds == refProbeIds, "ExtractVisionProbePrefix promptIds diverged from reference");
            Expect(probeSpans.size() == 2 && refProbeRawSpans.size() == 2 &&
                   probeSpans[0].startToken == refProbeRawSpans[0].first &&
                   probeSpans[0].endToken == refProbeRawSpans[0].second &&
                   probeSpans[0].sha256 == hashes[0] &&
                   probeSpans[1].startToken == refProbeRawSpans[1].first &&
                   probeSpans[1].endToken == refProbeRawSpans[1].second &&
                   probeSpans[1].sha256 == hashes[1],
                   "ExtractVisionProbePrefix spans diverged from reference");

            // Full FinalizeVisionChat parity for adjacent images
            std::vector<int32_t> refIds;
            std::vector<std::pair<size_t, size_t>> refSpans;
            referenceExpandAndEncode(p.renderedPromptTemplate, p.visionSentinelPrefix, {9, 14, 21},
                                     fixture.hybrid, refIds, refSpans);
            FinalizeVisionChat(p, {9, 14, 21}, fixture.hybrid, visionSettings);
            Expect(p.promptIds == refIds, "Adjacent-image spliced promptIds diverged from reference");
            Expect(p.visionTokenSpans == refSpans, "Adjacent-image spliced spans diverged from reference");
        }
    }

    // Reject remote HTTP URLs (SSRF guard)
    auto ssrf = body;
    ssrf["messages"][0]["content"][0]["image_url"]["url"] = "https://example.com/a.png";
    ExpectError([&] { PrepareChat(Serialize(ssrf), fixture.hybrid, visionSettings); },
                400, "invalid_parameter", "messages[0].content[0].image_url.url");

    // Reject invalid base64
    auto badB64 = body;
    badB64["messages"][0]["content"][0]["image_url"]["url"] = "data:image/jpeg;base64,@@@not_base64@@@";
    ExpectError([&] { PrepareChat(Serialize(badB64), fixture.hybrid, visionSettings); },
                400, "invalid_parameter", "messages[0].content[0].image_url.url");

    // Whitespace interleaving, single padding, double padding, and unpadded data URIs
    {
        auto wsUri = body;
        wsUri["messages"][0]["content"][0]["image_url"]["url"] =
            "data:image/png;base64, S G \t V s \r\n b G 8 h ";
        auto res = PrepareChat(Serialize(wsUri), fixture.hybrid, visionSettings);
        Expect(res.images.size() == 1 && res.images[0].bytes == "Hello!",
               "Whitespace-interleaved image data URI decode mismatch");

        auto singlePad = body;
        singlePad["messages"][0]["content"][0]["image_url"]["url"] = "data:image/png;base64,Zm8=";
        res = PrepareChat(Serialize(singlePad), fixture.hybrid, visionSettings);
        Expect(res.images.size() == 1 && res.images[0].bytes == "fo",
               "Single-padded image data URI decode mismatch");

        auto doublePad = body;
        doublePad["messages"][0]["content"][0]["image_url"]["url"] = "data:image/png;base64,Zg==";
        res = PrepareChat(Serialize(doublePad), fixture.hybrid, visionSettings);
        Expect(res.images.size() == 1 && res.images[0].bytes == "f",
               "Double-padded image data URI decode mismatch");

        auto unpadded = body;
        unpadded["messages"][0]["content"][0]["image_url"]["url"] = "data:image/png;base64,SGVsbG8";
        res = PrepareChat(Serialize(unpadded), fixture.hybrid, visionSettings);
        Expect(res.images.size() == 1 && res.images[0].bytes == "Hello",
               "Unpadded image data URI decode mismatch");

        // String image_url form and "image" part form (zero-copy view paths)
        auto stringForm = body;
        stringForm["messages"][0]["content"][0]["image_url"] = "data:image/png;base64,SGVsbG8h";
        res = PrepareChat(Serialize(stringForm), fixture.hybrid, visionSettings);
        Expect(res.images.size() == 1 && res.images[0].bytes == "Hello!",
               "String image_url form decode mismatch");

        auto imagePartForm = body;
        imagePartForm["messages"][0]["content"][0] = Json::Value(Json::objectValue);
        imagePartForm["messages"][0]["content"][0]["type"] = "image";
        imagePartForm["messages"][0]["content"][0]["image"] = "data:image/png;base64,Zm8=";
        res = PrepareChat(Serialize(imagePartForm), fixture.hybrid, visionSettings);
        Expect(res.images.size() == 1 && res.images[0].bytes == "fo",
               "Image part form decode mismatch");
    }

    // Reject excess padding, trailing characters after padding, and empty decoded payloads
    {
        auto excessPad = body;
        excessPad["messages"][0]["content"][0]["image_url"]["url"] = "data:image/png;base64,Zg===";
        ExpectError([&] { PrepareChat(Serialize(excessPad), fixture.hybrid, visionSettings); },
                    400, "invalid_parameter", "messages[0].content[0].image_url.url");

        auto trailingAfterPad = body;
        trailingAfterPad["messages"][0]["content"][0]["image_url"]["url"] = "data:image/png;base64,Zg==AAAA";
        ExpectError([&] { PrepareChat(Serialize(trailingAfterPad), fixture.hybrid, visionSettings); },
                    400, "invalid_parameter", "messages[0].content[0].image_url.url");

        auto emptyPayload = body;
        emptyPayload["messages"][0]["content"][0]["image_url"]["url"] = "data:image/png;base64, \t\r\n ";
        ExpectError([&] { PrepareChat(Serialize(emptyPayload), fixture.hybrid, visionSettings); },
                    400, "invalid_parameter", "messages[0].content[0].image_url.url");

        auto padOnlyPayload = body;
        padOnlyPayload["messages"][0]["content"][0]["image_url"]["url"] = "data:image/png;base64,==";
        ExpectError([&] { PrepareChat(Serialize(padOnlyPayload), fixture.hybrid, visionSettings); },
                    400, "invalid_parameter", "messages[0].content[0].image_url.url");
    }

    // 16 MiB exact boundary succeeds; 16 MiB + 1 byte rejects with HTTP 413 image_too_large
    {
        constexpr size_t k16MiB = 16 * 1024 * 1024;
        // 16777216 = 5592405 * 3 + 1
        constexpr size_t kFullQuartets = k16MiB / 3;
        std::string exactUri;
        exactUri.reserve(22 + kFullQuartets * 4 + 4);
        exactUri.append("data:image/png;base64,");
        exactUri.append(kFullQuartets * 4, 'A');
        exactUri.append("AA==");
        auto exactBody = body;
        exactBody["messages"][0]["content"][0]["image_url"]["url"] = exactUri;
        auto exactRes = PrepareChat(Serialize(exactBody), fixture.hybrid, visionSettings);
        Expect(exactRes.images.size() == 1 && exactRes.images[0].bytes.size() == k16MiB,
               "Exact 16 MiB image data URI should succeed");

        std::string overUri;
        overUri.reserve(22 + kFullQuartets * 4 + 4);
        overUri.append("data:image/png;base64,");
        overUri.append(kFullQuartets * 4, 'A');
        overUri.append("AAA="); // 16 MiB + 1 byte
        auto overBody = body;
        overBody["messages"][0]["content"][0]["image_url"]["url"] = overUri;
        ExpectError([&] { PrepareChat(Serialize(overBody), fixture.hybrid, visionSettings); },
                    413, "image_too_large", "messages[0].content[0].image_url.url");
    }

    // Reject images in system role
    auto sysImg = body;
    sysImg["messages"][0]["role"] = "system";
    ExpectError([&] { PrepareChat(Serialize(sysImg), fixture.hybrid, visionSettings); },
                400, "invalid_parameter", "messages[0].content[0]");

    // Text-only request exceeding maxBodyBytes must still get 413 even when allowVision=true
    auto bigText = Request();
    bigText["messages"][0]["content"] = std::string(visionSettings.maxBodyBytes + 128, 'a');
    ExpectError([&] { PrepareChat(Serialize(bigText), fixture.hybrid, visionSettings); },
                413, "request_too_large");
}
void DiffusionChatPrepareAndMessagesJson() {
    ChatSettings settings;
    settings.modelId = "diffusion-gemma";
    settings.family = ModelFamily::DiffusionGemma;
    settings.maxContextTokens = 2048;
    settings.maxPromptTokens = 2048;
    settings.maxNewTokens = 512;
    settings.allowVision = true;

    // 1x1 PNG base64
    const std::string dataUri =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=";
    Json::Value body(Json::objectValue);
    body["model"] = "diffusion-gemma";
    body["stream"] = true;
    body["max_tokens"] = 64;
    body["temperature"] = 0.0;
    Json::Value msg(Json::objectValue);
    msg["role"] = "user";
    Json::Value parts(Json::arrayValue);
    Json::Value pImg(Json::objectValue);
    pImg["type"] = "image_url";
    pImg["image_url"]["url"] = dataUri;
    parts.append(pImg);
    Json::Value pText(Json::objectValue);
    pText["type"] = "text";
    pText["text"] = "Describe this image.";
    parts.append(pText);
    msg["content"] = parts;
    body["messages"].append(msg);

    const auto prepared = PrepareDiffusionChat(Serialize(body), settings);
    Expect(prepared.stream && prepared.workerTokenized && prepared.promptIds.empty() &&
               prepared.images.size() == 1 && prepared.images[0].ext == ".png",
           "PrepareDiffusionChat did not extract data-URI image");
    const std::string messagesJson = BuildDiffusionMessagesJson(prepared, {"C:/tmp/test.png"});
    Expect(messagesJson.find("\"type\":\"image\"") != std::string::npos &&
           messagesJson.find("C:/tmp/test.png") != std::string::npos &&
           messagesJson.find("Describe this image.") != std::string::npos,
           "BuildDiffusionMessagesJson did not reconstruct multimodal message parts");

    // ChatOutput must accept workerTokenized PreparedChat with empty promptIds.
    ChatOutput out({"chatcmpl-dg-1", "diffusion-gemma", 1700000000}, prepared, 65536);
    const auto beginFrames = out.Begin();
    const auto chunkFrames = out.PushText("Two men near a bus.");
    wire::Summary dgSummary;
    dgSummary.status = wire::RequestStatus::Completed;
    dgSummary.endReason = wire::EndReason::StopToken;
    dgSummary.promptTokensProcessed = 0;
    dgSummary.generatedTokens = 5;
    dgSummary.eventCount = 6;
    const auto completion = out.Finish(dgSummary, false);
    Expect(!completion.failed && completion.httpStatus == 200 && beginFrames.empty() &&
               !chunkFrames.empty() && completion.json.find("Two men near a bus.") != std::string::npos,
           "ChatOutput failed to finalize DiffusionGemma workerTokenized response");

    // Worker-tokenized DiffusionGemma completion must preserve worker-reported
    // prompt_tokens, generated_tokens, and finish_reason (stop/length) in both
    // nonstream JSON and SSE usage chunks.
    {
        auto idSettings = settings;
        idSettings.modelId = Identity().model;
        auto seededBody = Request();
        seededBody["model"] = Identity().model;
        seededBody["seed"] = Json::UInt64(9876543210123ULL);
        seededBody["max_tokens"] = 16;
        seededBody["stream"] = true;
        seededBody["stream_options"]["include_usage"] = true;
        const auto seededPrepared = PrepareDiffusionChat(Serialize(seededBody), idSettings);
        Expect(seededPrepared.options.generation.useFixedSeed &&
                   seededPrepared.options.generation.samplingSeed == 9876543210123ULL,
               "PrepareDiffusionChat lost fixed seed");

        ChatOutput dgOut(Identity(), seededPrepared, 65536);
        auto frames = dgOut.Begin();
        Append(frames, dgOut.PushText("truncated output"));
        wire::Summary lenSummary;
        lenSummary.status = wire::RequestStatus::Completed;
        lenSummary.endReason = wire::EndReason::Length;
        lenSummary.promptTokensProcessed = 42;
        lenSummary.generatedTokens = 16;
        lenSummary.eventCount = 17;
        const auto lenDone = dgOut.Finish(lenSummary, false);
        Append(frames, lenDone.sseFrames);
        Expect(!lenDone.failed && lenDone.httpStatus == 200,
               "ChatOutput rejected non-zero worker-tokenized promptTokensProcessed");
        const auto parsed = Parse(lenDone.json);
        Expect(parsed["choices"][0]["finish_reason"].asString() == "length" &&
                   parsed["usage"]["prompt_tokens"].asUInt64() == 42 &&
                   parsed["usage"]["completion_tokens"].asUInt64() == 16 &&
                   parsed["usage"]["total_tokens"].asUInt64() == 58,
               "DiffusionGemma nonstream JSON lost real prompt_tokens or length finish_reason");
        const auto view = Inspect(frames, true);
        Expect(view.finishReason == "length" && view.usage == parsed["usage"] &&
                   view.usageChunks == 1 && view.done == 1 && view.errors == 0,
               "DiffusionGemma SSE stream lost real prompt_tokens or length finish_reason");
    }

    // Unsupported tool calling & thinking budget fields must be rejected with 400
    // before entering the DiffusionGemma worker.
    {
        auto withTools = ToolRequest();
        withTools["model"] = "diffusion-gemma";
        ExpectError([&] { (void)PrepareDiffusionChat(Serialize(withTools), settings); },
                    400, "unsupported_parameter", "tools");

        auto withChoice = Request();
        withChoice["model"] = "diffusion-gemma";
        withChoice["tool_choice"] = "none";
        ExpectError([&] { (void)PrepareDiffusionChat(Serialize(withChoice), settings); },
                    400, "unsupported_parameter", "tool_choice");

        auto withParallel = Request();
        withParallel["model"] = "diffusion-gemma";
        withParallel["parallel_tool_calls"] = false;
        ExpectError([&] { (void)PrepareDiffusionChat(Serialize(withParallel), settings); },
                    400, "unsupported_parameter", "parallel_tool_calls");

        auto withToolHistory = ToolHistory();
        withToolHistory["model"] = "diffusion-gemma";
        withToolHistory["tools"] = Json::arrayValue;
        ExpectError([&] { (void)PrepareDiffusionChat(Serialize(withToolHistory), settings); },
                    400, "unsupported_parameter", "messages");

        auto withBudget = Request();
        withBudget["model"] = "diffusion-gemma";
        withBudget["thinking_budget"] = 32;
        ExpectError([&] { (void)PrepareDiffusionChat(Serialize(withBudget), settings); },
                    400, "unsupported_parameter", "thinking_budget");
    }

    // SSRF rejection must still apply to DiffusionGemma VL requests.
    body["messages"][0]["content"][0]["image_url"]["url"] = "http://127.0.0.1/secret.png";
    ExpectError([&] { (void)PrepareDiffusionChat(Serialize(body), settings); },
                400, "invalid_parameter", "messages[0].content[0].image_url.url");
}

void Batch1P0StreamingAndXmlToolFixes() {
    // P0-1: > 20K streamed SSE tokens succeed under the 256 B/token auto output budget (32K -> 8 MiB).
    {
        auto prepared = OutputRequest(true, true, false);
        prepared.options.generation.maxNewTokens = 32768;
        const size_t autoBudget = size_t(32768) * 256ULL; // 8 MiB
        ChatOutput output(Identity(), prepared, autoBudget);
        size_t totalFrames = 0;
        size_t totalBytes = 0;
        for (const auto& f : output.Begin()) { ++totalFrames; totalBytes += f.size(); }
        constexpr uint64_t kTokens = 22000;
        for (uint64_t i = 0; i < kTokens; ++i) {
            for (const auto& f : output.PushText("tok ")) { ++totalFrames; totalBytes += f.size(); }
        }
        const auto done = output.Finish(Summary(prepared, kTokens, wire::EndReason::StopToken));
        for (const auto& f : done.sseFrames) { ++totalFrames; totalBytes += f.size(); }
        Expect(!done.failed && done.httpStatus == 200, "22K-token SSE stream failed under auto 8 MiB budget: " + done.json);
        Expect(totalFrames > kTokens && totalBytes < autoBudget, "22K-token SSE stream accounting mismatch");
    }

    // P0-3: Oversized text / unextracted <tool_call> delta (> 32 KiB) auto-splits into bounded UTF-8-safe frames.
    {
        auto prepared = OutputRequest(true, false, false); // extractTools == false
        std::string payload;
        for (size_t i = 0; i < 4000; ++i) payload += "代码🙂"; // 10 bytes * 4000 = 40,000 bytes
        const std::string unextracted = "<tool_call>" + payload + "</tool_call>";
        ChatOutput output(Identity(), prepared, 256 * 1024);
        auto frames = output.Begin();
        Append(frames, output.PushText(unextracted));
        const auto done = output.Finish(Summary(prepared));
        Append(frames, done.sseFrames);
        Expect(!done.failed && done.httpStatus == 200, "Oversized unextracted tool block failed");
        Expect(frames.size() >= 6, "Oversized text delta was not auto-split into multiple SSE frames");
        for (const auto& f : frames) {
            Expect(f.size() <= 16384, "Auto-split text delta frame exceeded 16 KiB");
        }
        Expect(Inspect(frames, false).content == unextracted, "Auto-split text delta altered UTF-8 content");
    }

    // P0-5a: Schema-aware XML tool parsing preserves string-typed fields and parses typed numbers/booleans + indentation.
    {
        auto prepared = OutputRequest(true, true, false);
        aila::chat::ChatTool writeTool;
        writeTool.name = "write_file";
        writeTool.parameters_json = R"({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "flag_str": {"type": "string"},
                "line": {"type": "integer"},
                "ratio": {"type": "number"},
                "create": {"type": "boolean"}
            }
        })";
        prepared.chatRequest.tools.push_back(std::move(writeTool));
        const std::string xmlCall =
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>\n42\n</parameter>\n"
            "<parameter=content>\n    def foo():\n        return 1\n\n</parameter>\n"
            "<parameter=flag_str>\ntrue\n</parameter>\n"
            "<parameter=line>\n120\n</parameter>\n"
            "<parameter=ratio>\n0.75\n</parameter>\n"
            "<parameter=create>\ntrue\n</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const auto run = RunOutput(prepared, xmlCall, 13);
        const auto view = Inspect(run.frames, true, true);
        Expect(view.toolCalls.size() == 1, "Expected one schema-aware XML tool call");
        const auto args = Parse(view.toolCalls[0]["function"]["arguments"].asString());
        Expect(args["path"].isString() && args["path"].asString() == "42",
               "String-typed XML parameter '42' was coerced to number");
        Expect(args["flag_str"].isString() && args["flag_str"].asString() == "true",
               "String-typed XML parameter 'true' was coerced to boolean");
        Expect(args["content"].isString() && args["content"].asString() == "    def foo():\n        return 1\n",
               "XML parameter indentation or trailing newline was stripped");
        Expect(args["line"].isInt() && args["line"].asInt() == 120,
               "Integer-typed XML parameter was not parsed as integer");
        Expect(args["ratio"].isDouble() && std::abs(args["ratio"].asDouble() - 0.75) < 1e-6,
               "Float-typed XML parameter was not parsed as number");
        Expect(args["create"].isBool() && args["create"].asBool() == true,
               "Boolean-typed XML parameter was not parsed as boolean");
    }

    // P0-5c: Ending inside <think> with empty content and no tool calls records unclosed_thinking=true warning.
    {
        auto prepared = OutputRequest(true, true, true); // startsInReasoning == true
        const auto run = RunOutput(prepared, "still pondering without closing tag", 5, wire::EndReason::Length);
        bool sawUnclosedWarning = false;
        for (const auto& w : run.completion.warnings) {
            if (w.rfind("unclosed_thinking=true", 0) == 0) sawUnclosedWarning = true;
        }
        Expect(sawUnclosedWarning, "Missing unclosed_thinking=true diagnostic warning when generation ended inside <think>");
    }
}

void Batch2P1OpenAiCompatibilityAndHygiene(const Fixture& fixture) {
    // P1-1: Benign OpenAI passthrough fields, null optional parameters, stream_options.include_obfuscation, and error.type.
    {
        auto body = Request();
        body["user"] = "end-user-123";
        body["metadata"]["trace_id"] = "abc";
        body["prompt_cache_key"] = "cache-key-1";
        body["service_tier"] = "default";
        body["safety_identifier"] = "safe-1";
        body["modalities"] = Json::arrayValue;
        body["modalities"].append("text");
        body["stream"] = true;
        body["stream_options"]["include_usage"] = true;
        body["stream_options"]["include_obfuscation"] = true;
        body["max_tokens"] = 10;
        body["max_completion_tokens"] = Json::nullValue;
        const auto prep = fixture.Prepare(body);
        Expect(prep.stream && prep.includeUsage && prep.options.generation.maxNewTokens == 10,
               "Benign passthrough fields or include_obfuscation broke request preparation");

        auto nullBody = Request();
        for (const char* f : {"temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens", "seed",
                              "stream", "stream_options", "tool_choice", "tools", "parallel_tool_calls",
                              "repetition_penalty", "presence_penalty", "frequency_penalty",
                              "enable_thinking", "max_thinking_tokens", "thinking_budget",
                              "thinking_budget_tokens", "reasoning_effort", "stop", "user",
                              "metadata", "prompt_cache_key", "service_tier", "safety_identifier", "modalities"}) {
            nullBody[f] = Json::nullValue;
        }
        const auto nullPrep = fixture.Prepare(nullBody);
        const auto defaultPrep = fixture.Prepare(Request());
        Expect(nullPrep.promptIds == defaultPrep.promptIds &&
                   nullPrep.options.generation.temperature == defaultPrep.options.generation.temperature &&
                   nullPrep.options.generation.maxNewTokens == defaultPrep.options.generation.maxNewTokens &&
                   !nullPrep.stream && !nullPrep.options.generation.useFixedSeed,
               "Null optional parameters did not match omitted defaults");

        auto audioMod = Request();
        audioMod["modalities"].append("audio");
        const auto audioModPrep = fixture.Prepare(audioMod);
        Expect(!audioModPrep.promptIds.empty() &&
               std::find(audioModPrep.ignoredFields.begin(), audioModPrep.ignoredFields.end(), "modalities") != audioModPrep.ignoredFields.end(),
               "Non-text modalities should be ignored rather than rejected");

        Expect(Parse(ApiError(400, "bad", "msg").ToJson())["error"]["type"].asString() == "invalid_request_error" &&
               Parse(ApiError(401, "auth", "msg").ToJson())["error"]["type"].asString() == "authentication_error" &&
               Parse(ApiError(403, "forbid", "msg").ToJson())["error"]["type"].asString() == "authentication_error" &&
               Parse(ApiError(404, "missing", "msg").ToJson())["error"]["type"].asString() == "not_found_error" &&
               Parse(ApiError(429, "busy", "msg").ToJson())["error"]["type"].asString() == "rate_limit_error" &&
               Parse(ApiError(503, "down", "msg").ToJson())["error"]["type"].asString() == "server_error",
               "ApiError::ToJson produced wrong error.type mapping");
    }

    // P1-2: OpenAI stop sequences (single string, array up to 4, split across chunks, no-match flush, cancel-on-stop).
    {
        auto singleStop = Request();
        singleStop["stop"] = "STOP";
        const auto prepSingle = fixture.Prepare(singleStop);
        Expect(prepSingle.stopSequences == std::vector<std::string>{"STOP"}, "Single stop sequence not parsed");

        auto multiStop = Request();
        multiStop["stop"].append("END");
        multiStop["stop"].append("\nUser:");
        multiStop["stop"].append("END");
        const auto prepMulti = fixture.Prepare(multiStop);
        Expect(prepMulti.stopSequences == std::vector<std::string>{"END", "\nUser:"},
               "Multi-stop deduplication mismatch");

        for (const auto& bad : {Json::Value(""), Json::Value(123), Json::Value(Json::arrayValue),
                                Json::Value(std::string(257, 'x'))}) {
            auto badStop = Request();
            badStop["stop"] = bad;
            ExpectError([&] { fixture.Prepare(badStop); }, 400, "invalid_parameter", "stop");
        }
        auto fiveStops = Request();
        for (int i = 0; i < 5; ++i) fiveStops["stop"].append("s" + std::to_string(i));
        ExpectError([&] { fixture.Prepare(fiveStops); }, 400, "invalid_parameter", "stop");

        // Split stop sequence across 1-byte chunks; stop sequence itself must NOT be emitted.
        for (bool streamMode : {false, true}) {
            auto prep = OutputRequest(streamMode, true, false);
            prep.stopSequences = {"STOP", "\nUser:"};
            ChatOutput out(Identity(), prep);
            std::vector<std::string> frames;
            Append(frames, out.Begin());
            const std::string text = "Hello ST";
            for (const char ch : text) {
                Append(frames, out.PushText(std::string_view(&ch, 1)));
                Expect(!out.StopSequenceMatched(), "Stop matched prematurely on prefix");
            }
            Append(frames, out.PushText("OP trailing text"));
            Expect(out.StopSequenceMatched(), "StopSequenceMatched did not latch after match");
            // Subsequent PushText after match should be a no-op.
            Expect(out.PushText("more").empty(), "PushText after stop match emitted frames");
            auto cancelSummary = Summary(prep, 6, wire::EndReason::Cancelled);
            cancelSummary.status = wire::RequestStatus::Cancelled;
            const auto completion = out.Finish(cancelSummary);
            Append(frames, completion.sseFrames);
            Expect(!completion.failed && completion.httpStatus == 200,
                   "Stop-matched completion with cancelled worker summary failed: " + completion.json);
            const auto parsed = Parse(completion.json);
            Expect(parsed["choices"][0]["finish_reason"].asString() == "stop" &&
                   parsed["choices"][0]["message"]["content"].asString() == "Hello ",
                   "Stop match emitted wrong content or finish_reason: " + completion.json);
            if (streamMode) {
                const auto view = Inspect(frames, true);
                Expect(view.content == "Hello " && view.finishReason == "stop" && view.done == 1 && view.errors == 0,
                       "Streamed stop-match output mismatch");
            }
        }

        // Non-matching held suffix must flush cleanly on Finish.
        {
            auto prep = OutputRequest(true, true, false);
            prep.stopSequences = {"STOP"};
            const auto run = RunOutput(prep, "Hello ST", 1);
            const auto view = Inspect(run.frames, true);
            Expect(view.content == "Hello ST" && view.finishReason == "stop",
                   "Non-matching held suffix was lost on Finish");
        }

        // Streaming early stop matches "BC" as soon as "\nxxABC" completes before "D" arrives,
        // while single-chunk matching picks earliest start offset ("ABCD" over "BC"),
        // and "\n\n" inside reasoning is unaffected by content stop.
        {
            auto prep = OutputRequest(true, true, true);
            prep.stopSequences = {"ABCD", "BC", "\n\n"};
            const auto runChunked = RunOutput(prep, "thought\n\nline</think>\nxxABCDefg", 3);
            const auto viewChunked = Inspect(runChunked.frames, true);
            Expect(viewChunked.reasoning == "thought\n\nline" && viewChunked.content == "\nxxA" &&
                       viewChunked.finishReason == "stop",
                   "Streaming early stop on BC or reasoning isolation failed");

            const auto runWhole = RunOutput(prep, "thought\n\nline</think>\nxxABCDefg", 100);
            const auto viewWhole = Inspect(runWhole.frames, true);
            Expect(viewWhole.reasoning == "thought\n\nline" && viewWhole.content == "\nxx" &&
                       viewWhole.finishReason == "stop",
                   "Earliest stop sequence match failed");
        }
    }

    // P1-3: MCP dotted tool names, image detail validation, and tool_choice.allowed_tools.
    {
        auto mcp = Request();
        mcp["stream"] = true;
        mcp["stream_options"]["include_usage"] = true;
        mcp["tools"].append(Tool("mcp.fs.read_file"));
        mcp["tools"].append(Tool("mcp.git.status"));
        mcp["tools"][0]["function"]["strict"] = true;
        mcp["tools"][0]["function"]["description"] = std::string(131072, 'd');
        mcp["tool_choice"] = Parse(R"({"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"function","function":{"name":"mcp.fs.read_file"}}]}})");
        auto bigSettings = fixture.settings;
        bigSettings.maxBodyBytes = 1024 * 1024;
        bigSettings.maxContextTokens = 262144;
        bigSettings.maxPromptTokens = 262144;
        const auto mcpPrep = PrepareChat(Serialize(mcp), fixture.fallback, bigSettings);
        const auto rendered = fixture.fallback.decode(std::vector<int>(mcpPrep.promptIds.begin(), mcpPrep.promptIds.end()));
        Expect(rendered.find("mcp.fs.read_file") != std::string::npos &&
               rendered.find("mcp.git.status") == std::string::npos &&
               rendered.find("You must call at least one tool") != std::string::npos,
               "allowed_tools did not filter template tools or set required mode");

        // allowed_tools enforcement in ChatOutput:
        // 1) mode="required" rejects plain text with tool_choice_violation.
        ExpectToolFailure(mcpPrep, "No tool.", "tool_choice_violation");
        // 2) Disallowed declared tool fails with tool_choice_violation.
        const std::string disallowedCall = R"(<tool_call>{"name":"mcp.git.status","arguments":{"city":"BJ"}}</tool_call>)";
        ExpectToolFailure(mcpPrep, disallowedCall, "tool_choice_violation");
        // 3) Allowed dotted tool succeeds (JSON and XML).
        const std::string allowedJsonCall = R"(<tool_call>{"name":"mcp.fs.read_file","arguments":{"city":"BJ"}}</tool_call>)";
        const auto okJson = RunOutput(mcpPrep, allowedJsonCall, 5);
        Expect(Inspect(okJson.frames, true, true).toolCalls[0]["function"]["name"].asString() == "mcp.fs.read_file",
               "Dotted MCP JSON tool call failed");
        const std::string allowedXmlCall = "<tool_call><function=mcp.fs.read_file><parameter=city>BJ</parameter></function></tool_call>";
        const auto okXml = RunOutput(mcpPrep, allowedXmlCall, 5);
        Expect(Inspect(okXml.frames, true, true).toolCalls[0]["function"]["name"].asString() == "mcp.fs.read_file",
               "Dotted MCP XML tool call failed");

        // mode="auto" allows plain text without tool call, still blocks disallowed tool.
        mcp["tool_choice"]["allowed_tools"]["mode"] = "auto";
        const auto autoPrep = PrepareChat(Serialize(mcp), fixture.fallback, bigSettings);
        Expect(Inspect(RunOutput(autoPrep, "Plain text.", 4).frames, true, true).finishReason == "stop",
               "allowed_tools mode=auto required a tool call");
        ExpectToolFailure(autoPrep, disallowedCall, "tool_choice_violation");

        // Undeclared tool in allowed_tools must fail validation.
        mcp["tool_choice"]["allowed_tools"]["tools"][0]["function"]["name"] = "undeclared.tool";
        ExpectError([&] { PrepareChat(Serialize(mcp), fixture.fallback, bigSettings); },
                    400, "invalid_parameter", "tool_choice.allowed_tools.tools[0].function.name");

        // image part with image_url.detail validation when allowVision=true.
        auto visionSettings = fixture.settings;
        visionSettings.allowVision = true;
        auto imgBody = Request();
        imgBody["messages"][0]["content"] = Json::arrayValue;
        Json::Value imgPart(Json::objectValue);
        imgPart["type"] = "image";
        imgPart["image_url"]["url"] = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        imgPart["image_url"]["detail"] = "ultra";
        imgBody["messages"][0]["content"].append(imgPart);
        ExpectError([&] { PrepareChat(Serialize(imgBody), fixture.hybrid, visionSettings); },
                    400, "invalid_parameter", "messages[0].content[0].image_url.detail");
    }

    // P1-4: Mid-conversation developer/system -> user, x-anthropic-billing-header cch pinning, stable tool order.
    {
        const std::string strictSystemTpl =
            "{%- for m in messages -%}"
            "{%- if not loop.first and (m.role == 'system' or m.role == 'developer') -%}"
            "{{- raise_exception('System message must be at the beginning.') -}}"
            "{%- endif -%}"
            "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>\\n</think>\\n' -}}{%- endif -%}";
        TempDirectory dir;
        WriteTokenizer(dir.path / "strict-sys", strictSystemTpl);
        Tokenizer strictTok;
        Expect(strictTok.load((dir.path / "strict-sys").string()), "Failed to load strict system template tokenizer");

        auto midBody = Request();
        midBody["messages"] = Json::arrayValue;
        for (const auto& [role, text] : std::vector<std::pair<const char*, const char*>>{
                 {"developer", "Lead instruction"},
                 {"user", "Turn 1"},
                 {"system", "Injected sys"},
                 {"developer", "Injected dev"}}) {
            Json::Value m(Json::objectValue);
            m["role"] = role;
            m["content"] = text;
            midBody["messages"].append(std::move(m));
        }
        const auto midPrep = PrepareChat(Serialize(midBody), strictTok, fixture.settings);
        Expect(midPrep.chatRequest.messages[0].role == aila::chat::ChatRole::System &&
                   midPrep.chatRequest.messages[2].role == aila::chat::ChatRole::User &&
                   midPrep.chatRequest.messages[3].role == aila::chat::ChatRole::User,
               "Mid-conversation system/developer normalization failed");

        // Billing header cch pinning
        auto bill1 = Request();
        bill1["messages"].insert(0, Json::Value(Json::objectValue));
        bill1["messages"][0]["role"] = "system";
        bill1["messages"][0]["content"] = "x-anthropic-billing-header: cc_version=2.1.72; cc_entrypoint=cli; cch=8a4f2;\nSystem rule.";
        auto bill2 = bill1;
        bill2["messages"][0]["content"] = "x-anthropic-billing-header: cc_version=2.1.72; cc_entrypoint=cli; cch=19de0;\nSystem rule.";
        const auto p1 = fixture.Prepare(bill1);
        const auto p2 = fixture.Prepare(bill2);
        Expect(p1.promptIds == p2.promptIds, "Rotating cch in x-anthropic-billing-header busted prompt prefix");
        Expect(p1.chatRequest.messages[0].content[0].text.find("cch=8a4f2;") != std::string::npos,
               "Billing header normalization mutated chatRequest instead of render copy");

        // Stable tool ordering
        auto toolsA = Request();
        toolsA["tools"].append(Tool("mcp.z_last"));
        toolsA["tools"].append(Tool("mcp.a_first"));
        toolsA["tools"].append(Tool("mcp.m_mid"));
        auto toolsB = Request();
        toolsB["tools"].append(Tool("mcp.m_mid"));
        toolsB["tools"].append(Tool("mcp.z_last"));
        toolsB["tools"].append(Tool("mcp.a_first"));
        const auto t1 = PrepareChat(Serialize(toolsA), fixture.fallback, fixture.settings);
        const auto t2 = PrepareChat(Serialize(toolsB), fixture.fallback, fixture.settings);
        Expect(t1.promptIds == t2.promptIds, "Shuffled identical tool set produced different promptIds");
        Expect(t2.chatRequest.tools[0].name == "mcp.m_mid", "Stable tool ordering mutated chatRequest.tools");
    }

    // P1-5: completion_tokens_details.reasoning_tokens populated for thinking and 0 for non-thinking.
    {
        auto thinkReq = OutputRequest(true, true, true);
        ChatOutput thinkOut(Identity(), thinkReq);
        auto frames = thinkOut.Begin();
        Append(frames, thinkOut.PushToken("step 1 "));
        Append(frames, thinkOut.PushToken("step 2"));
        Append(frames, thinkOut.PushToken("</think>"));
        Append(frames, thinkOut.PushToken("final answer"));
        Append(frames, thinkOut.PushToken(""));
        const auto thinkDone = thinkOut.Finish(Summary(thinkReq, 5));
        Append(frames, thinkDone.sseFrames);
        const auto thinkJson = Parse(thinkDone.json);
        Expect(thinkJson["usage"]["completion_tokens_details"]["reasoning_tokens"].asUInt64() == 3,
               "Thinking output reported wrong reasoning_tokens");
        Expect(Inspect(frames, true).usage["completion_tokens_details"]["reasoning_tokens"].asUInt64() == 3,
               "SSE usage chunk reported wrong reasoning_tokens");

        const auto plainDone = RunOutput("plain answer", 4, true, true, false);
        const auto plainJson = Parse(plainDone.completion.json);
        Expect(plainJson["usage"]["completion_tokens_details"]["reasoning_tokens"].asUInt64() == 0 &&
               Inspect(plainDone.frames, true).usage["completion_tokens_details"]["reasoning_tokens"].asUInt64() == 0,
               "Non-thinking output should report reasoning_tokens == 0");
    }
}

void Batch3IncrementalXmlToolStreaming() {
    auto makeWriteRequest = [](bool stream, aila::chat::ToolChoice choice = aila::chat::ToolChoice::Auto) {
        auto prepared = OutputRequest(stream, true, false);
        prepared.options.generation.maxNewTokens = 16384;
        prepared.chatRequest.tool_choice = choice;
        if (choice == aila::chat::ToolChoice::Function) {
            prepared.chatRequest.tool_choice_function_name = "write_file";
        }
        aila::chat::ChatTool writeTool;
        writeTool.name = "write_file";
        writeTool.parameters_json = R"({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "line": {"type": "integer"},
                "overwrite": {"type": "boolean"},
                "meta": {"type": "object"}
            }
        })";
        prepared.chatRequest.tools.push_back(std::move(writeTool));
        aila::chat::ChatTool pingTool;
        pingTool.name = "ping";
        pingTool.parameters_json = R"({"type":"object","properties":{"count":{"type":"integer"}}})";
        prepared.chatRequest.tools.push_back(std::move(pingTool));
        return prepared;
    };

    // 1. True incremental SSE tool_calls deltas during PushToken() BEFORE </tool_call> closes.
    {
        const auto nonStreamPrep = makeWriteRequest(false);
        const auto streamPrep = makeWriteRequest(true);
        const std::vector<std::string> tokens = {
            "<tool_call>\n",
            "<function=write_file>",
            "\n<parameter=path>\n",
            "src/app.py\n",
            "</parameter>\n",
            "<parameter=content>\n",
            "    def greet():\n",
            "        # 代码🙂 \"quoted\" \\\\ </para",
            "graph>\n",
            "        return 42\r",
            "\n\n",
            "</parameter>\n",
            "<parameter=line>\n",
            "120\n",
            "</parameter>\n",
            "<parameter=overwrite>\n",
            "true\n",
            "</parameter>\n",
            "<parameter=meta>\n",
            "{\"k\":1}\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>"
        };
        std::string fullXml;
        for (const auto& t : tokens) fullXml += t;

        const auto baseline = RunOutput(nonStreamPrep, fullXml, fullXml.size());
        const auto baselineArgs = Parse(
            Parse(baseline.completion.json)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].asString());

        ChatOutput output(Identity(), streamPrep, 1024 * 1024);
        auto frames = output.Begin();
        size_t framesBeforeClose = 0;
        bool sawInitialMeta = false;
        bool sawMidStringDelta = false;
        bool sawLineParamBeforeToolClose = false;
        for (size_t i = 0; i < tokens.size(); ++i) {
            auto stepFrames = output.PushToken(tokens[i]);
            if (i + 1 < tokens.size()) {
                framesBeforeClose += stepFrames.size();
                for (const auto& f : stepFrames) {
                    if (f.find("\"write_file\"") != std::string::npos && f.find("\"call_") != std::string::npos) {
                        sawInitialMeta = true;
                    }
                    if (f.find("greet()") != std::string::npos) {
                        sawMidStringDelta = true;
                    }
                    if (f.find("120") != std::string::npos) {
                        sawLineParamBeforeToolClose = true;
                    }
                }
            }
            Append(frames, std::move(stepFrames));
        }
        const auto done = output.Finish(Summary(streamPrep, static_cast<uint64_t>(tokens.size())));
        Append(frames, done.sseFrames);

        Expect(!done.failed && done.httpStatus == 200, "Incremental XML tool stream failed: " + done.json);
        Expect(framesBeforeClose >= 6, "Expected incremental SSE tool_calls deltas before </tool_call>");
        Expect(sawInitialMeta, "Initial tool_calls metadata delta was not emitted when <function=...> closed");
        Expect(sawMidStringDelta, "String parameter content did not stream incrementally before </parameter>");
        Expect(sawLineParamBeforeToolClose, "Non-string parameter did not stream immediately when </parameter> closed");

        const auto view = Inspect(frames, true, true);
        Expect(view.toolCalls.size() == 1 && view.finishReason == "tool_calls" && view.errors == 0,
               "Incremental XML SSE view mismatch");
        const auto streamedArgs = Parse(view.toolCalls[0]["function"]["arguments"].asString());
        Expect(streamedArgs == baselineArgs, "Incremental XML arguments differ from non-stream baseline");
        Expect(streamedArgs["content"].asString() ==
                   "    def greet():\n        # 代码🙂 \"quoted\" \\\\ </paragraph>\n        return 42\r\n",
               "Incremental XML string content (newlines/UTF-8/escapes) mismatch");
        Expect(streamedArgs["line"].asInt() == 120 && streamedArgs["overwrite"].asBool() &&
                   streamedArgs["meta"]["k"].asInt() == 1,
               "Incremental XML typed parameters mismatch");
    }

    // 2. Multi-KB write_file payload (~24 KiB) streams in bounded <=4 KiB arg deltas & <=16 KiB SSE frames.
    {
        std::string largeCode;
        for (int i = 0; i < 600; ++i) {
            largeCode += "    val_" + std::to_string(i) + " = \"代码🙂\\\\" + std::to_string(i) + "\"\n";
        }
        const std::string xml =
            "<tool_call>\n<function=write_file>\n<parameter=path>\nbig.py\n</parameter>\n"
            "<parameter=content>\n" + largeCode + "\n</parameter>\n</function>\n</tool_call>";

        const auto baseline = RunOutput(makeWriteRequest(false), xml, xml.size());
        const auto expectedArgs = Parse(
            Parse(baseline.completion.json)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].asString());

        const auto streamPrep = makeWriteRequest(true);
        ChatOutput out(Identity(), streamPrep, 2 * 1024 * 1024);
        auto frames = out.Begin();
        size_t earlyToolFrames = 0;
        const size_t bodyCutoff = xml.size() - 30; // well before </parameter></function></tool_call>
        for (size_t off = 0; off < xml.size(); off += 19) {
            auto step = out.PushToken(std::string_view(xml).substr(off, 19));
            if (off + 19 < bodyCutoff) earlyToolFrames += step.size();
            Append(frames, std::move(step));
        }
        const auto done = out.Finish(Summary(streamPrep, 500));
        Append(frames, done.sseFrames);
        Expect(!done.failed && done.httpStatus == 200, "Multi-KB XML tool call failed");
        Expect(earlyToolFrames >= 5, "Multi-KB XML tool call did not emit bounded incremental deltas mid-body");
        for (const auto& f : frames) {
            Expect(f.size() <= 16384, "Incremental XML SSE frame exceeded 16 KiB limit");
        }
        const auto view = Inspect(frames, true, true);
        Expect(Parse(view.toolCalls[0]["function"]["arguments"].asString()) == expectedArgs,
               "Multi-KB incremental XML tool arguments mismatch");
    }

    // 3. Bookend newline edge cases (\n\n, \r\n split byte-by-byte, empty parameter, trailing \r before \n</parameter>).
    {
        const std::vector<std::pair<std::string, std::string>> edgeCases = {
            {"<tool_call><function=write_file><parameter=content>\n</parameter></function></tool_call>", ""},
            {"<tool_call><function=write_file><parameter=content>\n\n</parameter></function></tool_call>", ""},
            {"<tool_call><function=write_file><parameter=content>\r\n</parameter></function></tool_call>", ""},
            {"<tool_call><function=write_file><parameter=content></parameter></function></tool_call>", ""},
            {"<tool_call><function=write_file><parameter=content>\nline1\r\n</parameter></function></tool_call>", "line1"},
            {"<tool_call><function=write_file><parameter=content>\nline1\r\n\r\n</parameter></function></tool_call>", "line1\r\n"},
            {"<tool_call><function=write_file><parameter=content>\n\n\n</parameter></function></tool_call>", "\n"},
        };
        for (const auto& [xml, expectedVal] : edgeCases) {
            for (size_t chunk : {size_t(1), size_t(3), xml.size()}) {
                const auto run = RunOutput(makeWriteRequest(true), xml, chunk);
                const auto view = Inspect(run.frames, true, true);
                const auto args = Parse(view.toolCalls[0]["function"]["arguments"].asString());
                Expect(args["content"].isString() && args["content"].asString() == expectedVal,
                       "Bookend newline edge case mismatch for chunk=" + std::to_string(chunk));
            }
        }
    }

    // 4. EndReason::Length truncation BEFORE vs AFTER initial tool_calls delta, and EndReason::StopToken errors.
    {
        // 4a. Truncated BEFORE <function=NAME> closes -> ContentDelta + warning + finish_reason="length".
        for (const std::string prefix : {"<tool_call>", "<tool_call>\n<function=write_f"}) {
            const auto prep = makeWriteRequest(true);
            const auto run = RunOutput(prep, prefix, 3, wire::EndReason::Length);
            const auto parsed = Parse(run.completion.json);
            const auto view = Inspect(run.frames, true, true);
            Expect(parsed["choices"][0]["finish_reason"].asString() == "length" &&
                   parsed["choices"][0]["message"]["content"].asString() == prefix &&
                   !parsed["choices"][0]["message"].isMember("tool_calls") &&
                   view.content == prefix && view.toolCalls.empty() && view.finishReason == "length" &&
                   view.errors == 0 && !run.completion.warnings.empty(),
                   "Length truncation before <function=NAME> did not degrade cleanly to content");
        }

        // 4b. Truncated AFTER initial tool_calls delta -> NO 502! Warning + finish_reason="length" (even with required!).
        const std::vector<std::string> midStreamTruncations = {
            "<tool_call>\n<function=write_file>",
            "<tool_call>\n<function=write_file>\n<parameter=content>\nhello world\n",
            "<tool_call>\n<function=write_file>\n<parameter=content>\nhello</para",
            "<tool_call>\n<function=write_file>\n<parameter=line>\n42",
            "<tool_call>\n<function=write_file>\n<parameter=content>ok</parameter></tool",
            "<tool_call>\n<function=write_file>\n<parameter=content>ok</parameter>\n</function>\n</tool"
        };
        for (const auto choice : {aila::chat::ToolChoice::Auto, aila::chat::ToolChoice::Required}) {
            for (const auto& text : midStreamTruncations) {
                const auto prep = makeWriteRequest(true, choice);
                const auto run = RunOutput(prep, text, 5, wire::EndReason::Length);
                const auto parsed = Parse(run.completion.json);
                const auto view = Inspect(run.frames, true, true);
                Expect(!run.completion.failed && run.completion.httpStatus == 200,
                       "Mid-stream XML Length truncation crashed: " + run.completion.json);
                Expect(parsed["choices"][0]["finish_reason"].asString() == "length" &&
                       !parsed["choices"][0]["message"].isMember("tool_calls") &&
                       !run.completion.warnings.empty(),
                       "Mid-stream XML Length truncation lost finish_reason/warning");
                Expect(view.finishReason == "length" && view.done == 1 && view.errors == 0 &&
                       view.toolCalls.size() == 1 &&
                       view.toolCalls[0]["function"]["name"].asString() == "write_file",
                       "Mid-stream XML Length truncation broke SSE stream convergence");
            }
        }

        // 4c. StopToken mid-unclosed <tool_call>:
        //   - Under tool_choice=auto: gracefully converges with finish_reason="stop" + warning (no 502, never finish_reason="tool_calls").
        //   - Under tool_choice=required: still fails strictly with 502 invalid_tool_call.
        for (const auto& text : midStreamTruncations) {
            const auto autoRun = RunOutput(makeWriteRequest(true, aila::chat::ToolChoice::Auto), text, 5, wire::EndReason::StopToken);
            const auto autoParsed = Parse(autoRun.completion.json);
            const auto autoView = Inspect(autoRun.frames, true, true);
            Expect(!autoRun.completion.failed && autoRun.completion.httpStatus == 200 &&
                   autoParsed["choices"][0]["finish_reason"].asString() == "stop" &&
                   !autoParsed["choices"][0]["message"].isMember("tool_calls") &&
                   !autoRun.completion.warnings.empty() &&
                   autoView.finishReason == "stop" && autoView.done == 1 && autoView.errors == 0,
                   "Mid-stream XML StopToken truncation under auto did not degrade cleanly to stop");
            ExpectToolFailure(makeWriteRequest(true, aila::chat::ToolChoice::Required), text, "invalid_tool_call", wire::EndReason::StopToken);
        }
        // 4d. StopToken after all XML parameters closed (missing only </function></tool_call> or </tool_call>)
        // recovers cleanly into a valid tool call.
        for (const std::string& completeMissingClose : {
                 std::string("<tool_call>\n<function=write_file>\n<parameter=content>\nok\n</parameter>\n</function>"),
                 std::string("<tool_call>\n<function=write_file>\n<parameter=content>\nok\n</parameter>\n")}) {
            for (bool streaming : {false, true}) {
                const auto run = RunOutput(makeWriteRequest(streaming), completeMissingClose, 3, wire::EndReason::StopToken);
                const auto parsed = Parse(run.completion.json);
                Expect(!run.completion.failed && run.completion.httpStatus == 200 &&
                       parsed["choices"][0]["finish_reason"].asString() == "tool_calls" &&
                       parsed["choices"][0]["message"]["tool_calls"].size() == 1 &&
                       parsed["choices"][0]["message"]["tool_calls"][0]["function"]["name"].asString() == "write_file" &&
                       Parse(parsed["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].asString())["content"].asString() == "ok",
                       "Complete XML tool call missing closing tag at StopToken did not recover");
            }
        }
    }

    // 5. Validation, duplicate keys, extra trailing text, 4 MiB cap, and output quota in incremental XML mode.
    {
        ExpectToolFailure(makeWriteRequest(true),
                          "<tool_call><function=unknown><parameter=x>1</parameter></function></tool_call>",
                          "invalid_tool_call");
        ExpectToolFailure(makeWriteRequest(true, aila::chat::ToolChoice::Function),
                          "<tool_call><function=ping><parameter=count>1</parameter></function></tool_call>",
                          "tool_choice_violation");
        ExpectToolFailure(makeWriteRequest(true),
                          "<tool_call><function=write_file><parameter=content>a</parameter><parameter=content>b</parameter></function></tool_call>",
                          "invalid_tool_call");
        ExpectToolFailure(makeWriteRequest(true),
                          "<tool_call><function=write_file><parameter=content>a</parameter></function>extra</tool_call>",
                          "invalid_tool_call");

        auto noParallel = makeWriteRequest(true);
        noParallel.parallelToolCalls = false;
        ExpectToolFailure(noParallel,
                          "<tool_call><function=ping></function></tool_call><tool_call><function=ping></function></tool_call>",
                          "tool_choice_violation");

        // > 4 MiB argument limit in incremental XML streaming.
        const std::string hugeXml = "<tool_call><function=write_file><parameter=content>" +
            std::string(4 * 1024 * 1024, 'x') + "</parameter></function></tool_call>";
        ChatOutput hugeOut(Identity(), makeWriteRequest(true), 16 * 1024 * 1024);
        auto hugeFrames = hugeOut.Begin();
        try { Append(hugeFrames, hugeOut.PushText(hugeXml)); }
        catch (const ApiError& err) { Expect(err.code == "invalid_tool_call", "Expected invalid_tool_call for >4MiB XML args"); }
        const auto hugeDone = hugeOut.Finish(Summary(makeWriteRequest(true)));
        Append(hugeFrames, hugeDone.sseFrames);
        CheckFailure(hugeDone, hugeFrames, "invalid_tool_call", 502, true, true);

        // Small output quota (4096 bytes) during incremental XML streaming.
        const std::string quotaXml = "<tool_call><function=write_file><parameter=content>" +
            std::string(3000, 'y') + "</parameter></function></tool_call>";
        ChatOutput quotaOut(Identity(), makeWriteRequest(true), 4096);
        auto quotaFrames = quotaOut.Begin();
        ExpectError([&] { quotaOut.PushText(quotaXml); }, 502, "output_limit_exceeded");
        const auto quotaDone = quotaOut.Finish(Summary(makeWriteRequest(true)));
        Append(quotaFrames, quotaDone.sseFrames);
        CheckFailure(quotaDone, quotaFrames, "output_limit_exceeded", 502, true, true);
        Expect(FrameBytes(quotaFrames) <= 4096, "Incremental XML quota failure exceeded reserved error budget");
    }

    // 6. Parallel calls + stop sequences + JSON/legacy XML fallback parity.
    {
        auto prep = makeWriteRequest(true);
        prep.stopSequences = {"STOP"};
        const std::string mixed =
            "<think>plan</think>Before S"
            "<tool_call><function=write_file><parameter=path>a.txt</parameter><parameter=content>hi</parameter></function></tool_call>"
            " middle "
            "<tool_call>{\"name\":\"ping\",\"arguments\":{\"count\":7}}</tool_call>"
            " after";
        const auto run = RunOutput(prep, mixed, 4);
        const auto view = Inspect(run.frames, true, true);
        Expect(view.reasoning == "plan" && view.content == "Before S middle  after" &&
               view.toolCalls.size() == 2 &&
               view.toolCalls[0]["function"]["name"].asString() == "write_file" &&
               view.toolCalls[1]["function"]["name"].asString() == "ping" &&
               Parse(view.toolCalls[0]["function"]["arguments"].asString()) == Parse(R"({"path":"a.txt","content":"hi"})") &&
               Parse(view.toolCalls[1]["function"]["arguments"].asString()) == Parse(R"({"count":7})"),
               "Mixed incremental XML + JSON parallel tool calls with stopMatcher mismatch");
    }
}

void Batch3AutoThinkingBudgetReserve(const Fixture& fixture) {
    struct EnvRestore {
        ~EnvRestore() { aila::test::set_env("AILA_SERVER_AUTO_THINKING_RESERVE", ""); }
    } envRestore;
    aila::test::set_env("AILA_SERVER_AUTO_THINKING_RESERVE", "");

    auto longSettings = fixture.settings;
    longSettings.maxContextTokens = 131072;
    longSettings.maxPromptTokens = 131072;
    longSettings.maxNewTokens = 16384;

    // 1. max_tokens=16384 + reasoning_effort="xhigh" -> 12288 thinking + 4096 answer room.
    {
        auto body = Request();
        body["max_tokens"] = 16384;
        body["reasoning_effort"] = "xhigh";
        const auto prep = PrepareChat(Serialize(body), fixture.tokenizer, longSettings);
        Expect(prep.autoThinkingReserve && prep.options.thinkingBudget.has_value() &&
               prep.options.thinkingBudget->maxTokens == 12288u &&
               prep.options.thinkingBudget->openTokenId == 259 &&
               prep.options.thinkingBudget->closeTokenId == 260,
               "Auto reserve mismatch for max_tokens=16384 with reasoning_effort=xhigh");
    }

    // 2. max_tokens=16384 + enable_thinking=true -> 12288.
    {
        auto body = Request();
        body["max_tokens"] = 16384;
        body["enable_thinking"] = true;
        const auto prep = PrepareChat(Serialize(body), fixture.tokenizer, longSettings);
        Expect(prep.autoThinkingReserve && prep.options.thinkingBudget &&
               prep.options.thinkingBudget->maxTokens == 12288u,
               "Auto reserve mismatch for enable_thinking=true");
    }

    // 3. Clamp boundaries: max_tokens=4096 -> reserve=1024 (3072); max_tokens=65536 -> reserve=8192 (57344).
    {
        auto bigSettings = longSettings;
        bigSettings.maxNewTokens = 65536;
        auto b4k = Request();
        b4k["max_tokens"] = 4096;
        b4k["enable_thinking"] = true;
        const auto p4k = PrepareChat(Serialize(b4k), fixture.tokenizer, bigSettings);
        Expect(p4k.options.thinkingBudget && p4k.options.thinkingBudget->maxTokens == 3072u,
               "Auto reserve clamp min 1024 failed at max_tokens=4096");

        auto b64k = Request();
        b64k["max_tokens"] = 65536;
        b64k["enable_thinking"] = true;
        const auto p64k = PrepareChat(Serialize(b64k), fixture.tokenizer, bigSettings);
        Expect(p64k.options.thinkingBudget && p64k.options.thinkingBudget->maxTokens == 57344u,
               "Auto reserve clamp max 8192 failed at max_tokens=65536");
    }

    // 4. Omitted max_tokens (autoMaxNewTokens) adapts to settings.maxNewTokens=16384 and triggers reserve.
    {
        auto body = Request();
        body["reasoning_effort"] = "high";
        const auto prep = PrepareChat(Serialize(body), fixture.tokenizer, longSettings);
        Expect(prep.autoMaxNewTokens && prep.autoThinkingReserve &&
               prep.options.thinkingBudget && prep.options.thinkingBudget->maxTokens == 12288u,
               "Auto reserve did not engage for autoMaxNewTokens >= 4096");
    }

    // 5. Stays OFF for max_tokens < 4096 (e.g. 1024 or 4095) and when thinking is off.
    {
        auto b1k = Request();
        b1k["max_tokens"] = 1024;
        b1k["reasoning_effort"] = "xhigh";
        const auto p1k = PrepareChat(Serialize(b1k), fixture.tokenizer, longSettings);
        Expect(!p1k.autoThinkingReserve && !p1k.options.thinkingBudget.has_value(),
               "Auto reserve unexpectedly engaged for max_tokens=1024");

        auto b4095 = Request();
        b4095["max_tokens"] = 4095;
        b4095["enable_thinking"] = true;
        const auto p4095 = PrepareChat(Serialize(b4095), fixture.tokenizer, longSettings);
        Expect(!p4095.autoThinkingReserve && !p4095.options.thinkingBudget.has_value(),
               "Auto reserve unexpectedly engaged for max_tokens=4095");

        auto bOff = Request();
        bOff["max_tokens"] = 16384;
        bOff["reasoning_effort"] = "off";
        const auto pOff = PrepareChat(Serialize(bOff), fixture.tokenizer, longSettings);
        Expect(!pOff.autoThinkingReserve && !pOff.options.thinkingBudget.has_value(),
               "Auto reserve unexpectedly engaged when thinking is off");
    }

    // 6. Explicit thinking_budget=-1 (unlimited) or thinking_budget=1000 overrides auto reserve.
    {
        auto bUnlim = Request();
        bUnlim["max_tokens"] = 16384;
        bUnlim["reasoning_effort"] = "xhigh";
        bUnlim["thinking_budget"] = -1;
        const auto pUnlim = PrepareChat(Serialize(bUnlim), fixture.tokenizer, longSettings);
        Expect(!pUnlim.autoThinkingReserve && !pUnlim.options.thinkingBudget.has_value(),
               "Explicit thinking_budget=-1 did not override auto reserve");

        auto bExplicit = Request();
        bExplicit["max_tokens"] = 16384;
        bExplicit["reasoning_effort"] = "xhigh";
        bExplicit["thinking_budget"] = 1000;
        const auto pExplicit = PrepareChat(Serialize(bExplicit), fixture.tokenizer, longSettings);
        Expect(!pExplicit.autoThinkingReserve && pExplicit.options.thinkingBudget &&
               pExplicit.options.thinkingBudget->maxTokens == 1000u,
               "Explicit thinking_budget=1000 did not override auto reserve");
    }

    // 7. AILA_SERVER_AUTO_THINKING_RESERVE=0 disables auto reserve.
    {
        aila::test::set_env("AILA_SERVER_AUTO_THINKING_RESERVE", "0");
        auto body = Request();
        body["max_tokens"] = 16384;
        body["reasoning_effort"] = "xhigh";
        const auto prep = PrepareChat(Serialize(body), fixture.tokenizer, longSettings);
        Expect(!prep.autoThinkingReserve && !prep.options.thinkingBudget.has_value(),
               "AILA_SERVER_AUTO_THINKING_RESERVE=0 did not disable auto reserve");
        aila::test::set_env("AILA_SERVER_AUTO_THINKING_RESERVE", "1");
    }

    // 8. Tokenizer without <think>/</think> special tokens skips auto reserve cleanly without 400.
    {
        TempDirectory noThinkDir;
        WriteTokenizer(noThinkDir.path / "tok", TrustedTemplate());
        Json::Value tokJson(Json::objectValue);
        tokJson["added_tokens"] = Json::arrayValue;
        const std::vector<std::pair<const char*, int>> baseTokens = {
            {"<|im_start|>", 256}, {"<|im_end|>", 257}, {"<|endoftext|>", 258}
        };
        for (const auto& [name, id] : baseTokens) {
            Json::Value t(Json::objectValue);
            t["content"] = name;
            t["id"] = id;
            t["special"] = true;
            tokJson["added_tokens"].append(std::move(t));
        }
        Write(noThinkDir.path / "tok" / "tokenizer.json", Serialize(tokJson));
        Tokenizer noThinkTok;
        Expect(noThinkTok.load((noThinkDir.path / "tok").string()), "Failed loading no-think tokenizer");

        auto body = Request();
        body["max_tokens"] = 16384;
        body["enable_thinking"] = true;
        const auto prep = PrepareChat(Serialize(body), noThinkTok, longSettings);
        Expect(!prep.autoThinkingReserve && !prep.options.thinkingBudget.has_value(),
               "Missing <think>/</think> tokens should gracefully skip auto reserve");
    }
}

void MuseGlimmerAtemToolEnvelope() {
    auto makeAtemRequest = [](bool stream, aila::chat::ToolChoice choice = aila::chat::ToolChoice::Auto) {
        auto prepared = OutputRequest(stream, true, false);
        prepared.chatRequest.tool_choice = choice;
        if (choice == aila::chat::ToolChoice::Function) {
            prepared.chatRequest.tool_choice_function_name = "get_weather";
        }
        aila::chat::ChatTool weatherTool;
        weatherTool.name = "get_weather";
        weatherTool.parameters_json = R"({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "zip": {"type": "string"},
                "flag_text": {"type": "string"},
                "days": {"type": "integer"}
            }
        })";
        prepared.chatRequest.tools.push_back(std::move(weatherTool));
        aila::chat::ChatTool calcTool;
        calcTool.name = "calc";
        calcTool.parameters_json = R"({"type":"object","properties":{"x":{"type":"integer"}}})";
        prepared.chatRequest.tools.push_back(std::move(calcTool));
        return prepared;
    };

    // 1. Non-streaming and streaming <atem:function_calls> with toolStringParams coercion and MuseGlimmer segments.
    {
        const std::string block =
            "<atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Shanghai</atem:parameter>\n"
            "<atem:parameter name=\"zip\">42</atem:parameter>\n"
            "<atem:parameter name=\"flag_text\">true</atem:parameter>\n"
            "<atem:parameter name=\"days\">3</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls>";
        const std::string rawWithReasoning =
            " to=self<|message|>Need weather.<|eom|>"
            "<|start|>assistant to=user<|message|>Checking... " + block + "<|eom|>";

        const auto plain = RunOutput(makeAtemRequest(false), rawWithReasoning, rawWithReasoning.size());
        const auto plainJson = Parse(plain.completion.json);
        const auto& plainChoice = plainJson["choices"][0];
        const auto& plainMsg = plainChoice["message"];
        Expect(plainChoice["finish_reason"].asString() == "tool_calls", "Non-streaming MuseGlimmer finish_reason mismatch");
        Expect(plainMsg["reasoning_content"].asString() == "Need weather.", "Non-streaming MuseGlimmer reasoning mismatch");
        Expect(plainMsg["content"].asString() == "Checking... ", "Non-streaming MuseGlimmer content mismatch");
        Expect(plainMsg["tool_calls"].size() == 1, "Non-streaming MuseGlimmer tool_calls count mismatch");
        Expect(plainMsg["tool_calls"][0]["function"]["name"].asString() == "get_weather", "Non-streaming MuseGlimmer tool name mismatch");
        const auto args = Parse(plainMsg["tool_calls"][0]["function"]["arguments"].asString());
        Expect(args["city"].isString() && args["city"].asString() == "Shanghai" &&
               args["zip"].isString() && args["zip"].asString() == "42" &&
               args["flag_text"].isString() && args["flag_text"].asString() == "true" &&
               args["days"].isInt() && args["days"].asInt() == 3,
               "MuseGlimmer toolStringParams coercion mismatch");
        Expect(plain.completion.warnings.empty(), "Valid MuseGlimmer tool output emitted unexpected warnings");

        for (size_t chunk : {size_t(1), size_t(7), rawWithReasoning.size()}) {
            const auto streamed = RunOutput(makeAtemRequest(true), rawWithReasoning, chunk);
            const auto view = Inspect(streamed.frames, true, true);
            Expect(view.finishReason == "tool_calls" && view.errors == 0 &&
                   view.done == 1 && view.finishes == 1 && view.usageChunks == 1 &&
                   view.reasoning == "Need weather." && view.content == "Checking... " &&
                   view.toolCalls == plainMsg["tool_calls"],
                   "Streaming MuseGlimmer SSE differs from non-streaming baseline for chunk=" + std::to_string(chunk));
            Expect(streamed.completion.json == plain.completion.json,
                   "Streaming MuseGlimmer final JSON differs from non-streaming baseline");
        }
    }

    // 2. tool_choice enforcement (required, function, none, parallel_tool_calls=false, undeclared).
    {
        const std::string weatherCall =
            "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Beijing</atem:parameter></atem:invoke></atem:function_calls>";
        const std::string calcCall =
            "<atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"x\">7</atem:parameter></atem:invoke></atem:function_calls>";

        for (bool streaming : {false, true}) {
            auto req = makeAtemRequest(streaming, aila::chat::ToolChoice::Required);
            const auto okReq = RunOutput(req, weatherCall, 5);
            Expect(Parse(okReq.completion.json)["choices"][0]["finish_reason"].asString() == "tool_calls",
                   "MuseGlimmer tool_choice=required did not accept valid call");

            auto fnMatch = makeAtemRequest(streaming, aila::chat::ToolChoice::Function);
            const auto okFn = RunOutput(fnMatch, weatherCall, 5);
            Expect(Parse(okFn.completion.json)["choices"][0]["finish_reason"].asString() == "tool_calls",
                   "MuseGlimmer tool_choice=function did not accept matching tool");

            auto nonePrep = makeAtemRequest(streaming, aila::chat::ToolChoice::None);
            const auto noneRun = RunOutput(nonePrep, weatherCall, 5);
            const auto noneJson = Parse(noneRun.completion.json);
            Expect(noneJson["choices"][0]["message"]["content"].asString() == weatherCall &&
                   !noneJson["choices"][0]["message"].isMember("tool_calls") &&
                   !noneRun.completion.warnings.empty(),
                   "MuseGlimmer tool_choice=none did not retain raw text");
        }

        auto fnMismatch = makeAtemRequest(true, aila::chat::ToolChoice::Function);
        ExpectToolFailure(fnMismatch, calcCall, "tool_choice_violation");

        auto noParallel = makeAtemRequest(true, aila::chat::ToolChoice::Auto);
        noParallel.parallelToolCalls = false;
        ExpectToolFailure(noParallel, weatherCall + calcCall, "tool_choice_violation");

        const std::string undeclaredCall =
            "<atem:function_calls><atem:invoke name=\"unknown_tool\"><atem:parameter name=\"x\">1</atem:parameter></atem:invoke></atem:function_calls>";
        ExpectToolFailure(makeAtemRequest(true), undeclaredCall, "invalid_tool_call");
    }

    // 3. StopToken recovery for complete <atem:invoke>...</atem:invoke> missing only </atem:function_calls>.
    {
        const std::string missingClose =
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n"
            "<atem:parameter name=\"zip\">100</atem:parameter>\n"
            "</atem:invoke>";
        for (bool streaming : {false, true}) {
            const auto run = RunOutput(makeAtemRequest(streaming), missingClose, 7, wire::EndReason::StopToken);
            const auto parsed = Parse(run.completion.json);
            Expect(!run.completion.failed && run.completion.httpStatus == 200 &&
                   parsed["choices"][0]["finish_reason"].asString() == "tool_calls" &&
                   parsed["choices"][0]["message"]["tool_calls"].size() == 1 &&
                   parsed["choices"][0]["message"]["tool_calls"][0]["function"]["name"].asString() == "get_weather" &&
                   !run.completion.warnings.empty(),
                   "Complete <atem:invoke> missing </atem:function_calls> at StopToken did not recover");
            const auto args = Parse(parsed["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].asString());
            Expect(args["city"].asString() == "Tokyo" && args["zip"].isString() && args["zip"].asString() == "100",
                   "Recovered <atem:invoke> arguments or toolStringParams mismatch");
            if (streaming) {
                const auto view = Inspect(run.frames, true, true);
                Expect(view.finishReason == "tool_calls" && view.errors == 0 &&
                       view.toolCalls.size() == 1 &&
                       view.toolCalls[0]["function"]["name"].asString() == "get_weather",
                       "Streamed StopToken recovery for <atem:function_calls> broke SSE");
            }
        }
    }

    // 4. Truncation degradation on EndReason::Length and StopToken (!requireTool) preserves original <atem:function_calls>.
    {
        const std::vector<std::string> unclosedBlocks = {
            "<atem:function_calls><atem:invoke name=\"get_wea",
            "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Shang",
        };
        for (const auto& text : unclosedBlocks) {
            ExpectToolFailure(makeAtemRequest(true, aila::chat::ToolChoice::Required), text, "invalid_tool_call", wire::EndReason::StopToken);
            {
                const auto reqPrep = makeAtemRequest(false, aila::chat::ToolChoice::Required);
                ChatOutput out(Identity(), reqPrep);
                for (const char byte : text) (void)out.PushText(std::string_view(&byte, 1));
                const auto done = out.Finish(Summary(reqPrep, 7, wire::EndReason::StopToken));
                Expect(done.failed && done.httpStatus == 502 &&
                       Parse(done.json)["error"]["code"].asString() == "invalid_tool_call",
                       "Non-streaming unclosed <atem:function_calls> under required must fail 502");
            }
            for (const auto endReason : {wire::EndReason::StopToken, wire::EndReason::Length}) {
                const std::string expectedFinish = (endReason == wire::EndReason::Length) ? "length" : "stop";
                for (bool streaming : {false, true}) {
                    const auto run = RunOutput(makeAtemRequest(streaming), text, 5, endReason);
                    const auto parsed = Parse(run.completion.json);
                    Expect(!run.completion.failed && run.completion.httpStatus == 200 &&
                           parsed["choices"][0]["finish_reason"].asString() == expectedFinish &&
                           parsed["choices"][0]["message"]["content"].asString() == text &&
                           !parsed["choices"][0]["message"].isMember("tool_calls") &&
                           !run.completion.warnings.empty(),
                           "Unclosed <atem:function_calls> did not degrade to content with original prefix");
                    if (streaming) {
                        const auto view = Inspect(run.frames, true, true);
                        Expect(view.content == text && view.toolCalls.empty() &&
                               view.finishReason == expectedFinish && view.errors == 0,
                               "Streamed unclosed <atem:function_calls> did not preserve original prefix in SSE");
                    }
                }
            }
        }
    }

    // 5. Malformed closed <atem:function_calls> blocks fail with HTTP 502 invalid_tool_call.
    {
        const std::vector<std::string> malformed = {
            "<atem:function_calls>broken</atem:function_calls>",
            R"(<atem:function_calls>{"name":"get_weather","arguments":{}}</atem:function_calls>)",
            "<atem:function_calls><atem:invoke></atem:invoke></atem:function_calls>",
            "<atem:function_calls><atem:invoke name=\"\"></atem:invoke></atem:function_calls>",
            "<atem:function_calls><atem:invoke name=\"get_weather\" broken></atem:invoke></atem:function_calls>",
            "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Beijing</atem:parameter></atem:function_calls>",
            "<atem:function_calls>prefix<atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls>",
            "<atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke>trailing</atem:function_calls>",
            "<atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke><atem:invoke name=\"calc\"></atem:invoke></atem:function_calls>",
            "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">a</atem:parameter><atem:parameter name=\"city\">b</atem:parameter></atem:invoke></atem:function_calls>",
        };
        for (const auto& text : malformed) {
            ExpectToolFailure(makeAtemRequest(true), text, "invalid_tool_call");
            const auto nonStreamPrep = makeAtemRequest(false);
            ChatOutput out(Identity(), nonStreamPrep);
            bool failedEarly = false;
            try {
                (void)out.PushText(text);
            } catch (const ApiError& error) {
                Expect(error.httpStatus == 502 && error.code == "invalid_tool_call",
                       "Non-streaming malformed <atem:function_calls> threw unexpected error: " + error.code);
                failedEarly = true;
            }
            const auto done = out.Finish(Summary(nonStreamPrep, 5, wire::EndReason::StopToken));
            Expect(done.failed && done.httpStatus == 502 &&
                   Parse(done.json)["error"]["code"].asString() == "invalid_tool_call",
                   "Non-streaming malformed <atem:function_calls> did not fail 502 invalid_tool_call: " + text);
            (void)failedEarly;
        }
    }
}

} // namespace

int main() {
    try {
        const Fixture fixture;
        const std::vector<std::pair<const char*, std::function<void()>>> tests = {
            {"defaults and trusted template", [&] { DefaultsAndTemplate(fixture); }},
            {"default temperature override", [&] { DefaultTemperatureOverride(fixture); }},
            {"supported parameters and uint64 seeds", [&] { SupportedParameters(fixture); }},
            {"thinking budget aliases, bounds and model token metadata", [&] { ThinkingBudgetParameters(fixture); }},
            {"message roles and text parts", [&] { MessagesAndContentParts(fixture); }},
            {"strict JSON and Unicode input", [&] { StrictJson(fixture); }},
            {"unsupported feature rejection", [&] { UnsupportedFields(fixture); }},
            {"message shape validation", [&] { InvalidMessages(fixture); }},
            {"sampling and option validation", [&] { InvalidParameters(fixture); }},
            {"prompt and service configuration limits", [&] { PromptAndServerLimits(fixture); }},
            {"PI client field and body compatibility", [&] { PiClientCompatibility(fixture); }},
            {"Hybrid fallback, thinking, and checkpoint EOS IDs", [&] { HybridFallbackAndEos(fixture); }},
            {"Hybrid history and text parts", [&] { HybridHistoryAndTextParts(fixture); }},
            {"Hybrid trusted templates and rendered reasoning state", [&] { HybridTrustedTemplate(fixture); }},
            {"Hybrid prepared JSON and SSE parity", [&] { HybridPreparedOutputParity(fixture); }},
            {"Hybrid vision metadata and text-only boundary", [&] { HybridVisionTextBoundary(fixture); }},
            {"Hybrid limits and template failures", [&] { HybridLimitsAndTemplateFailures(fixture); }},
            {"Qwen4Exp trusted template and missing-template rejection", [&] { Qwen4ExpTemplateRequirement(fixture); }},
            {"reasoning_effort tier detection, routing and conflict handling", [&] { ReasoningEffortTierRouting(fixture); }},
            {"nonstream and SSE schema", NonstreamAndSseSchema},
            {"fragmentation and reasoning channels", FragmentationAndReasoning},
            {"tool definitions and call choices", [&] { ToolDefinitionsAndChoice(fixture); }},
            {"strict tool definition validation", [&] { InvalidToolDefinitions(fixture); }},
            {"tool history correlation and arguments", [&] { ToolHistoryValidation(fixture); }},
            {"tool-aware dense and Hybrid templates", [&] { ToolTemplates(fixture); }},
            {"tool output JSON/XML, fragmentation and SSE parity", ToolOutputFormatsAndFragmentation},
            {"tool output policy, malformed calls and cancellation", ToolOutputPolicyAndErrors},
            {"tool output frame and byte bounds", ToolOutputFrameAndByteBounds},
            {"tool argument decimal precision and original spelling", ToolArgumentPrecision},
            {"Hybrid added-token and mixed-BPE tool delimiters", [&] { HybridToolMarkerTokens(fixture); }},
            {"unsolicited tools retained as text", ToolBlocksRemainText},
            {"UTF-8 output validation", OutputUtf8Errors},
            {"UTF-8 length-boundary replacement", LengthTruncatedUtf8},
            {"UTF-8 replacement output quotas", LengthReplacementQuotas},
            {"raw and serialized output quotas", RawAndSerializedQuotas},
            {"remote and local failures", RemoteAndLocalFailures},
            {"completion summary validation", InvalidCompletionSummaries},
            {"empty output, length, and idempotence", EmptyLengthAndIdempotence},
            {"move and construction invariants", MoveAndConstruction},
            {"vision chat multimodal prepare and finalize", [&] { VisionChatPrepareAndFinalize(fixture); }},
            {"diffusion gemma multimodal prepare and messages json", DiffusionChatPrepareAndMessagesJson},
            {"batch 1 P0 long SSE, delta splitting, schema-aware XML tools and unclosed thinking", Batch1P0StreamingAndXmlToolFixes},
            {"batch 2 P1 OpenAI compatibility, stop sequences, MCP tools, cache hygiene and reasoning_tokens", [&] { Batch2P1OpenAiCompatibilityAndHygiene(fixture); }},
            {"batch 3 B3-1 incremental XML tool streaming and truncation safety", Batch3IncrementalXmlToolStreaming},
            {"MuseGlimmer <atem:function_calls> multi-envelope tool support", MuseGlimmerAtemToolEnvelope},
            {"batch 3 B3-3 automatic answer-room thinking budget reserve", [&] { Batch3AutoThinkingBudgetReserve(fixture); }},
            {"issue #13 unified vision image limits (16/17 and legacy 8/9)", [&] {
                const std::string dataUri =
                    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
                auto makeMultiTurnBody = [&](size_t turn1, size_t turn2) {
                    Json::Value b = Request();
                    b["messages"] = Json::Value(Json::arrayValue);
                    auto pushUser = [&](size_t n, const char* label) {
                        Json::Value m(Json::objectValue);
                        m["role"] = "user";
                        m["content"] = Json::Value(Json::arrayValue);
                        for (size_t i = 0; i < n; ++i) {
                            Json::Value p(Json::objectValue);
                            p["type"] = "image_url";
                            p["image_url"]["url"] = dataUri;
                            m["content"].append(p);
                        }
                        Json::Value t(Json::objectValue);
                        t["type"] = "text";
                        t["text"] = label;
                        m["content"].append(t);
                        b["messages"].append(m);
                    };
                    pushUser(turn1, "first turn");
                    if (turn2 > 0) {
                        Json::Value asst(Json::objectValue);
                        asst["role"] = "assistant";
                        asst["content"] = "ok";
                        b["messages"].append(asst);
                        pushUser(turn2, "second turn");
                    }
                    return b;
                };
                // Default 16-image limit: 8+8=16 passes, 8+9=17 returns 400.
                ChatSettings s16 = fixture.settings;
                s16.allowVision = true;
                s16.maxVisionImages = 16;
                const auto p16 = PrepareChat(Serialize(makeMultiTurnBody(8, 8)), fixture.hybridVision, s16);
                Expect(p16.images.size() == 16, "Expected 16 images across two turns to be accepted");
                ExpectError([&] { PrepareChat(Serialize(makeMultiTurnBody(8, 9)), fixture.hybridVision, s16); },
                            400, "invalid_parameter", "messages[2].content[8]");
                // Legacy 8-image worker compatibility: 4+4=8 passes, 5+4=9 returns 400.
                ChatSettings s8 = fixture.settings;
                s8.allowVision = true;
                s8.maxVisionImages = 8;
                const auto p8 = PrepareChat(Serialize(makeMultiTurnBody(4, 4)), fixture.hybridVision, s8);
                Expect(p8.images.size() == 8, "Expected 8 images for legacy worker cap to be accepted");
                ExpectError([&] { PrepareChat(Serialize(makeMultiTurnBody(5, 4)), fixture.hybridVision, s8); },
                            400, "invalid_parameter", "messages[2].content[3]");
            }},
            {"assistant_reasoning_alias", [&] {
                auto makeBody = [&](const Json::Value& assistantMsg) {
                    Json::Value b(Json::objectValue);
                    b["model"] = fixture.settings.modelId;
                    b["max_tokens"] = 16;
                    b["messages"] = Json::Value(Json::arrayValue);
                    Json::Value u1(Json::objectValue);
                    u1["role"] = "user";
                    u1["content"] = "hi";
                    b["messages"].append(u1);
                    b["messages"].append(assistantMsg);
                    Json::Value u2(Json::objectValue);
                    u2["role"] = "user";
                    u2["content"] = "next";
                    b["messages"].append(u2);
                    return b;
                };

                Json::Value asstAlias(Json::objectValue);
                asstAlias["role"] = "assistant";
                asstAlias["content"] = "hello";
                asstAlias["reasoning"] = "thinking here";

                Json::Value asstCanonical(Json::objectValue);
                asstCanonical["role"] = "assistant";
                asstCanonical["content"] = "hello";
                asstCanonical["reasoning_content"] = "thinking here";

                const auto pAlias = PrepareChat(Serialize(makeBody(asstAlias)), fixture.tokenizer, fixture.settings);
                const auto pCanonical = PrepareChat(Serialize(makeBody(asstCanonical)), fixture.tokenizer, fixture.settings);
                Expect(pAlias.chatRequest.messages.size() == 3 &&
                       pAlias.chatRequest.messages[1].reasoning_content == "thinking here",
                       "Assistant message reasoning alias must map to reasoning_content");
                Expect(pAlias.promptIds == pCanonical.promptIds,
                       "reasoning alias must render identically to reasoning_content");

                // Both fields equal -> accepted
                Json::Value asstBothEqual = asstCanonical;
                asstBothEqual["reasoning"] = "thinking here";
                const auto pBoth = PrepareChat(Serialize(makeBody(asstBothEqual)), fixture.tokenizer, fixture.settings);
                Expect(pBoth.chatRequest.messages[1].reasoning_content == "thinking here",
                       "Matching reasoning and reasoning_content must be accepted");

                // Null alias -> accepted as empty
                Json::Value asstNull(Json::objectValue);
                asstNull["role"] = "assistant";
                asstNull["content"] = "hello";
                asstNull["reasoning"] = Json::Value(Json::nullValue);
                const auto pNull = PrepareChat(Serialize(makeBody(asstNull)), fixture.tokenizer, fixture.settings);
                Expect(pNull.chatRequest.messages[1].reasoning_content.empty(),
                       "Null reasoning alias must be accepted as empty");

                // Conflicting reasoning and reasoning_content -> 400
                Json::Value asstConflict = asstCanonical;
                asstConflict["reasoning"] = "different thought";
                ExpectError([&] { PrepareChat(Serialize(makeBody(asstConflict)), fixture.tokenizer, fixture.settings); },
                            400, "invalid_parameter", "messages[1].reasoning");

                // Non-string reasoning -> 400
                Json::Value asstBadType(Json::objectValue);
                asstBadType["role"] = "assistant";
                asstBadType["content"] = "hello";
                asstBadType["reasoning"] = 123;
                ExpectError([&] { PrepareChat(Serialize(makeBody(asstBadType)), fixture.tokenizer, fixture.settings); },
                            400, "invalid_parameter", "messages[1].reasoning");

                // Non-assistant role with reasoning -> 400
                Json::Value badRoleBody(Json::objectValue);
                badRoleBody["model"] = fixture.settings.modelId;
                badRoleBody["messages"] = Json::Value(Json::arrayValue);
                Json::Value badUser(Json::objectValue);
                badUser["role"] = "user";
                badUser["content"] = "hi";
                badUser["reasoning"] = "forbidden";
                badRoleBody["messages"].append(badUser);
                ExpectError([&] { PrepareChat(Serialize(badRoleBody), fixture.tokenizer, fixture.settings); },
                            400, "invalid_parameter", "messages[0].reasoning");
            }},
            {"Issue #47 trailing space and punctuation before im_end", [&] {
                const int imEndId = fixture.hybrid.im_end_id();
                Expect(imEndId == 248046, "Hybrid fixture im_end_id mismatch");
                const auto settings = HybridSettings(fixture);
                for (const std::string& content : {"Hello ", "Hello  ", "Hello !", "Hello .", "Hello ?!"}) {
                    auto body = Request();
                    body["messages"][0]["content"] = content;
                    const auto prepared = PrepareChat(Serialize(body), fixture.hybrid, settings);
                    const bool hasImEnd = std::find(prepared.promptIds.begin(), prepared.promptIds.end(), imEndId) != prepared.promptIds.end();
                    Expect(hasImEnd, "User message '" + content + "' lost <|im_end|> special token ID");
                }
            }},
            {"OpenAI tolerant parameters & reasoning object mapping", [&] {
                auto body = Request();
                body["response_format"] = Parse(R"({"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object"}}})");
                body["logprobs"] = true;
                body["top_logprobs"] = 5;
                body["logit_bias"] = Parse(R"({"42":-10})");
                body["audio"] = Parse(R"({"voice":"alloy","format":"wav"})");
                body["prediction"] = Parse(R"({"type":"content","content":"hint"})");
                body["echo"] = true;
                body["suffix"] = "END";
                body["n"] = 2;
                body["reasoning"] = Parse(R"({"effort":"high","max_tokens":64,"exclude":false})");
                const auto prep = fixture.Prepare(body);
                Expect(prep.startsInReasoning, "reasoning object with effort=high should enable thinking");
                Expect(prep.options.thinkingBudget.has_value() && prep.options.thinkingBudget->maxTokens == 64,
                       "reasoning.max_tokens should map to thinkingBudget");
                Expect(prep.ignoredFields.size() >= 8, "Unsupported OpenAI compat fields should be recorded");

                auto offBody = Request();
                offBody["reasoning"] = Parse(R"({"enabled":false})");
                const auto offPrep = fixture.Prepare(offBody);
                Expect(!offPrep.startsInReasoning, "reasoning.enabled=false should disable thinking");
            }},
            {"Legacy /v1/completions codec (non-stream, stream, echo, stop, raw text)", [&] {
                // 1. Non-stream with echo + ignored OpenAI fields
                Json::Value req(Json::objectValue);
                req["model"] = fixture.settings.modelId;
                req["prompt"] = "Hello ";
                req["max_tokens"] = 16;
                req["echo"] = true;
                req["logprobs"] = 2;
                req["suffix"] = "!";
                req["n"] = 3;
                const auto prep = PrepareCompletion(Serialize(req), fixture.tokenizer, fixture.settings);
                Expect(prep.isTextCompletion && prep.echoPrompt && prep.rawPromptText == "Hello ",
                       "PrepareCompletion flags mismatch");
                Expect(!prep.promptIds.empty(), "PrepareCompletion produced empty promptIds");
                ChatOutput out(ChatIdentity{"cmpl-test-1", fixture.settings.modelId, 1700000000}, prep, fixture.settings.maxOutputBytes);
                (void)out.PushToken("<think>raw</think>world");
                auto summary = Summary(prep, 1, wire::EndReason::StopToken);
                const auto done = out.Finish(summary, false);
                Expect(!done.failed && done.httpStatus == 200, "Completion Finish failed");
                const auto json = Parse(done.json);
                Expect(json["object"].asString() == "text_completion", "object must be text_completion");
                Expect(json["choices"][0]["text"].asString() == "Hello <think>raw</think>world",
                       "echo + raw text preservation mismatch: " + json["choices"][0]["text"].asString());
                Expect(json["choices"][0]["logprobs"].isNull(), "logprobs must be null");
                Expect(json["choices"][0]["finish_reason"].asString() == "stop", "finish_reason mismatch");

                // 2. Streaming SSE with stop sequence & include_usage
                Json::Value sreq(Json::objectValue);
                sreq["model"] = fixture.settings.modelId;
                sreq["prompt"] = Json::arrayValue;
                sreq["prompt"].append("Prefix:");
                sreq["stream"] = true;
                sreq["stream_options"]["include_usage"] = true;
                sreq["echo"] = true;
                sreq["stop"] = "STOP";
                const auto sprep = PrepareCompletion(Serialize(sreq), fixture.tokenizer, fixture.settings);
                ChatOutput sout(ChatIdentity{"cmpl-test-2", fixture.settings.modelId, 1700000000}, sprep, fixture.settings.maxOutputBytes);
                auto frames = sout.Begin();
                auto f1 = sout.PushToken("abcST");
                frames.insert(frames.end(), f1.begin(), f1.end());
                auto f2 = sout.PushToken("OPtail");
                frames.insert(frames.end(), f2.begin(), f2.end());
                Expect(sout.StopSequenceMatched(), "Completion stop sequence did not trigger");
                auto ssum = Summary(sprep, 2, wire::EndReason::Cancelled);
                ssum.status = wire::RequestStatus::Cancelled;
                const auto sdone = sout.Finish(ssum, false);
                Expect(!sdone.failed, "Streaming completion Finish failed");
                frames.insert(frames.end(), sdone.sseFrames.begin(), sdone.sseFrames.end());
                Expect(!frames.empty() && frames.back() == "data: [DONE]\n\n", "Missing [DONE] frame");
                std::string combined;
                bool sawUsage = false;
                bool sawFinishStop = false;
                for (const auto& frame : frames) {
                    if (frame == "data: [DONE]\n\n") continue;
                    const auto chunk = Parse(frame.substr(6));
                    Expect(chunk["object"].asString() == "text_completion", "SSE chunk object must be text_completion");
                    if (!chunk["choices"].empty()) {
                        combined += chunk["choices"][0]["text"].asString();
                        if (chunk["choices"][0]["finish_reason"].isString() &&
                            chunk["choices"][0]["finish_reason"].asString() == "stop") {
                            sawFinishStop = true;
                        }
                    }
                    if (!chunk["usage"].isNull()) sawUsage = true;
                }
                Expect(combined == "Prefix:abc", "Streamed completion text mismatch: " + combined);
                Expect(sawFinishStop && sawUsage, "Missing finish_reason=stop or usage chunk in streaming completion");

                // 3. Token ID array prompt
                Json::Value treq(Json::objectValue);
                treq["model"] = fixture.settings.modelId;
                treq["prompt"] = Json::arrayValue;
                treq["prompt"].append(static_cast<Json::Int>(prep.promptIds[0]));
                const auto tprep = PrepareCompletion(Serialize(treq), fixture.tokenizer, fixture.settings);
                Expect(tprep.promptIds.size() == 1 && tprep.promptIds[0] == prep.promptIds[0],
                       "Token ID prompt array not preserved");
            }},
            {"tool_call_id_cache_prompt_and_deferred_role", [&] {
                // #51: Tool call IDs with slashes/colons & MCP function names with slashes/colons.
                auto req = Request();
                Json::Value tool(Json::objectValue);
                tool["type"] = "function";
                tool["function"]["name"] = "mcp:fs/read_file";
                tool["function"]["parameters"]["type"] = "object";
                req["tools"] = Json::arrayValue;
                req["tools"].append(tool);
                Json::Value assistant(Json::objectValue);
                assistant["role"] = "assistant";
                assistant["content"] = Json::nullValue;
                Json::Value call(Json::objectValue);
                call["id"] = "call_abc/123:xyz";
                call["type"] = "function";
                call["function"]["name"] = "mcp:fs/read_file";
                call["function"]["arguments"] = "{}";
                assistant["tool_calls"] = Json::arrayValue;
                assistant["tool_calls"].append(call);
                req["messages"].append(assistant);
                Json::Value toolMsg(Json::objectValue);
                toolMsg["role"] = "tool";
                toolMsg["tool_call_id"] = "call_abc/123:xyz";
                toolMsg["content"] = "ok";
                req["messages"].append(toolMsg);
                req["cache_prompt"] = false;
                req["stream"] = true;
                const auto prep = PrepareChat(Serialize(req), fixture.tokenizer, fixture.settings);
                Expect(!prep.cachePrompt, "cache_prompt=false was not parsed into PreparedChat");
                Expect(std::find(prep.ignoredFields.begin(), prep.ignoredFields.end(), "cache_prompt") == prep.ignoredFields.end(),
                       "cache_prompt should be handled, not recorded as ignored");

                // cache_prompt=false on /v1/completions as well
                Json::Value creq(Json::objectValue);
                creq["model"] = fixture.settings.modelId;
                creq["prompt"] = "hello";
                creq["cache_prompt"] = false;
                const auto cprep = PrepareCompletion(Serialize(creq), fixture.tokenizer, fixture.settings);
                Expect(!cprep.cachePrompt, "cache_prompt=false was not parsed for /v1/completions");

                // Invalid cache_prompt type must fail 400
                creq["cache_prompt"] = "false";
                ExpectError([&] { (void)PrepareCompletion(Serialize(creq), fixture.tokenizer, fixture.settings); },
                            400, "invalid_parameter", "cache_prompt");

                // #52: Begin() must not emit a role-only SSE frame before the first token.
                ChatOutput out(ChatIdentity{"chatcmpl-defer-1", fixture.settings.modelId, 1700000000}, prep, fixture.settings.maxOutputBytes);
                const auto beginFrames = out.Begin();
                Expect(beginFrames.empty(), "Begin() must defer assistant role until first real delta");
                const auto tokFrames = out.PushToken("Hi");
                Expect(tokFrames.size() == 1, "First token should emit one merged role+content frame");
                const auto firstChunk = Parse(tokFrames[0].substr(6));
                Expect(firstChunk["choices"][0]["delta"]["role"].asString() == "assistant" &&
                       firstChunk["choices"][0]["delta"]["content"].asString() == "Hi",
                       "First delta did not merge role and content");

                // #52 empty completion must still emit assistant role before terminal delta.
                ChatOutput emptyOut(Identity(), prep, fixture.settings.maxOutputBytes);
                Expect(emptyOut.Begin().empty(), "Begin() must be empty for empty stream");
                auto sum = Summary(prep, 0, wire::EndReason::StopToken);
                const auto done = emptyOut.Finish(sum, false);
                Expect(!done.failed, "Empty stream Finish failed");
                const auto view = Inspect(done.sseFrames, false, true);
                Expect(view.roles == 1 && view.finishes == 1 && view.done == 1 && view.content.empty(),
                       "Empty stream did not emit role frame before terminal delta");
            }},
            {"server_json_strict_parsing_and_serialization", [&] {
                // ScalarLength & ValidUtf8
                Expect(ScalarLength("a", 0) == 1, "ASCII scalar length must be 1");
                Expect(ScalarLength("\xC3\xA9", 0) == 2, "2-byte UTF-8 scalar length must be 2");
                Expect(ScalarLength("\xE4\xB8\xAD", 0) == 3, "3-byte UTF-8 scalar length must be 3");
                Expect(ScalarLength("\xF0\x9F\x98\x80", 0) == 4, "4-byte UTF-8 scalar length must be 4");
                Expect(ScalarLength("\xE4\xB8", 0) == 0, "Incomplete multi-byte UTF-8 suffix must return 0");
                Expect(ScalarLength("\xED\xA0\x80", 0) == -1, "UTF-8 surrogate must return -1");
                Expect(ScalarLength("\xC0\xAF", 0) == -1, "Overlong UTF-8 must return -1");
                Expect(ValidUtf8("hello \xE4\xB8\xAD \xF0\x9F\x98\x80"), "Valid UTF-8 rejected");
                Expect(!ValidUtf8(std::string_view("\xED\xA0\x80", 3)), "Surrogate accepted as valid UTF-8");

                // ParseStrictJsonObject: byte limit (413), invalid UTF-8 (400), duplicate keys (400), trailing comma (400), stackLimit
                StrictJsonParseOptions opts;
                opts.maxBytes = 32;
                opts.stackLimit = 4;
                const auto ok = ParseStrictJsonObject(R"({"a":1,"b":"ok"})", opts);
                Expect(ok["a"].asInt() == 1 && ok["b"].asString() == "ok", "Strict parse valid object failed");

                ExpectError([&] { (void)ParseStrictJsonObject(std::string(40, ' '), opts); },
                            413, "request_too_large", "");
                ExpectError([&] { (void)ParseStrictJsonObject("{\"a\":\"\xFF\"}", opts); },
                            400, "invalid_json", "");
                ExpectError([&] { (void)ParseStrictJsonObject(R"({"a":1,"a":2})", opts); },
                            400, "invalid_json", "");
                ExpectError([&] { (void)ParseStrictJsonObject(R"({"a":1,})", opts); },
                            400, "invalid_json", "");
                ExpectError([&] { (void)ParseStrictJsonObject(R"([1,2,3])", opts); },
                            400, "invalid_json", "");
                // Stack limit exceeded (depth > 4)
                ExpectError([&] { (void)ParseStrictJsonObject(R"({"a":{"b":{"c":{"d":{"e":1}}}}})", opts); },
                            400, "invalid_json", "");

                // JsonText compact UTF-8 output without indentation
                Json::Value obj(Json::objectValue);
                obj["msg"] = "hi \xE4\xB8\xAD";
                const auto serialized = JsonText(obj);
                Expect(serialized == "{\"msg\":\"hi \xE4\xB8\xAD\"}", "JsonText unexpected output: " + serialized);
            }}
        };
        size_t failed = 0;
        for (const auto& [name, test] : tests) {
            try { test(); std::cout << "[PASS] " << name << '\n'; }
            catch (const std::exception& error) { ++failed; std::cerr << "[FAIL] " << name << ": " << error.what() << '\n'; }
        }
        std::cout << "Chat codec: " << tests.size() - failed << '/' << tests.size() << " groups passed\n";
        return failed == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Chat codec fixture failed: " << error.what() << '\n';
        return 1;
    }
}
