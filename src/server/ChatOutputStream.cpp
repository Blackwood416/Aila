#include "server/ChatCodec.hpp"

#include "server/ChatCodecInternal.hpp"
#include "server/ServerJson.hpp"

#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include "chat/AssistantOutputParser.hpp"
#include "chat/StructuredStreamParser.hpp"

#include <json/json.h>
#include <simdjson.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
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

struct ToolEnvelope {
    std::string_view open;
    std::string_view close;
};

constexpr ToolEnvelope kToolCallEnvelope{"<tool_call>", "</tool_call>"};
constexpr ToolEnvelope kAtemFunctionCallsEnvelope{"<atem:function_calls>", "</atem:function_calls>"};
constexpr ToolEnvelope kSupportedToolEnvelopes[] = {
    kToolCallEnvelope,
    kAtemFunctionCallsEnvelope,
};

std::optional<ToolEnvelope> MatchToolEnvelopeOpen(std::string_view text) noexcept {
    for (const auto& envelope : kSupportedToolEnvelopes) {
        if (text.size() >= envelope.open.size() &&
            text.compare(0, envelope.open.size(), envelope.open) == 0) {
            return envelope;
        }
    }
    return std::nullopt;
}

std::optional<ToolEnvelope> MatchCompleteToolEnvelope(std::string_view text) noexcept {
    const auto envelope = MatchToolEnvelopeOpen(text);
    if (!envelope) return std::nullopt;
    if (text.size() < envelope->open.size() + envelope->close.size() ||
        text.compare(text.size() - envelope->close.size(), envelope->close.size(), envelope->close) != 0) {
        return std::nullopt;
    }
    return envelope;
}

std::optional<std::string_view> UnwrapToolEnvelope(std::string_view text, ToolEnvelope* matched = nullptr) noexcept {
    const auto envelope = MatchCompleteToolEnvelope(text);
    if (!envelope) return std::nullopt;
    if (matched) *matched = *envelope;
    return text.substr(envelope->open.size(), text.size() - envelope->open.size() - envelope->close.size());
}

ToolEnvelope EnvelopeFromTags(std::string_view open, std::string_view close) noexcept {
    for (const auto& envelope : kSupportedToolEnvelopes) {
        if (envelope.open == open && envelope.close == close) {
            return envelope;
        }
    }
    return kToolCallEnvelope;
}

bool IsStrictAtemInvokeBlock(std::string_view inner) noexcept {
    constexpr std::string_view kOpen = "<atem:invoke";
    constexpr std::string_view kClose = "</atem:invoke>";
    if (inner.size() <= kOpen.size() + kClose.size() ||
        inner.compare(0, kOpen.size(), kOpen) != 0) {
        return false;
    }
    const char afterOpen = inner[kOpen.size()];
    if (afterOpen != ' ' && afterOpen != '\t' && afterOpen != '\r' && afterOpen != '\n' && afterOpen != '>') {
        return false;
    }
    const size_t openTagEnd = inner.find('>', kOpen.size());
    if (openTagEnd == std::string_view::npos) {
        return false;
    }
    const size_t closePos = inner.find(kClose, openTagEnd + 1);
    return closePos != std::string_view::npos && closePos + kClose.size() == inner.size();
}

chat::ChatToolCall ParseToolEvent(
    const chat::StructuredStreamEvent& event,
    const std::string& requestId,
    const std::unordered_map<std::string, std::unordered_set<std::string>>& toolStringParams) {
    try {
        // The legacy parser deliberately recovers missing outer tags. HTTP
        // requires a complete block before publishing a callable object.
        ToolEnvelope envelope{};
        const auto unwrapped = UnwrapToolEnvelope(event.text, &envelope);
        if (!unwrapped) Invalid("", "Incomplete tool block");
        const auto inner = Trim(*unwrapped);
        const bool isAtemEnvelope = (envelope.open == kAtemFunctionCallsEnvelope.open);
        chat::ChatToolCall call;
        if (!isAtemEnvelope && !inner.empty() && inner.front() == '{') {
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
            if (isAtemEnvelope || inner.rfind("<atem:invoke", 0) == 0) {
                if (!IsStrictAtemInvokeBlock(inner)) Invalid("", "Extra content in XML tool block");
            } else if (inner.rfind("<function=", 0) == 0) {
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

Json::Value Usage(uint64_t prompt, uint64_t generated, uint64_t cached, uint64_t reasoningTokens) {
    Json::Value usage(Json::objectValue);
    usage["prompt_tokens"] = Json::UInt64(prompt);
    usage["completion_tokens"] = Json::UInt64(generated);
    usage["total_tokens"] = Json::UInt64(prompt + generated);
    if (cached) usage["prompt_tokens_details"]["cached_tokens"] = Json::UInt64(cached);
    usage["completion_tokens_details"]["reasoning_tokens"] = Json::UInt64(reasoningTokens);
    return usage;
}

class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {}

    bool Empty() const noexcept { return stops_.empty(); }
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
        ToolEnvelope envelope = kToolCallEnvelope;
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
            envelope = kToolCallEnvelope;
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
    std::vector<chat::StructuredStreamEvent> scratchEvents;
    StopMatcher stopMatcher;
    bool explicitTokenMode = false;
    uint64_t reasoningTokens = 0;
    std::string pendingUtf8;
    std::string sseChatChunkTail;
    std::string sseTextChunkTail;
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
        if (stream) {
            // Pre-format invariant SSE envelope tails (keys in lexicographical order
            // to stay byte-identical with Json::Value compact serialization).
            std::string commonTail;
            commonTail.reserve(128 + identity.id.size() + identity.model.size());
            commonTail.append(",\"created\":");
            commonTail.append(std::to_string(identity.createdUnixSeconds));
            commonTail.append(",\"id\":");
            AppendJsonEscapedString(commonTail, identity.id);
            commonTail.append(",\"model\":");
            AppendJsonEscapedString(commonTail, identity.model);
            commonTail.append(",\"object\":");
            AppendJsonEscapedString(commonTail, isTextCompletion ? "text_completion" : "chat.completion.chunk");
            if (includeUsage) {
                commonTail.append(",\"usage\":null");
            }
            commonTail.append("}\n\n");

            sseChatChunkTail.reserve(40 + commonTail.size());
            sseChatChunkTail.append("},\"finish_reason\":null,\"index\":0}]");
            sseChatChunkTail.append(commonTail);

            sseTextChunkTail.reserve(8 + commonTail.size());
            sseTextChunkTail.append("}]");
            sseTextChunkTail.append(commonTail);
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

    void AddRawFrame(std::string frame, std::vector<std::string>& frames) {
        if (frame.size() > normalLimit - emittedBytes) {
            throw ApiError(502, "output_limit_exceeded", "Serialized chat output exceeds the configured byte limit");
        }
        emittedBytes += frame.size();
        frames.push_back(std::move(frame));
    }

    void AddCompletionChunk(std::string_view text, std::vector<std::string>& frames, const char* finishReason = nullptr) {
        if (!stream) return;
        if (!finishReason) {
            static constexpr std::string_view kPrefix =
                "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"logprobs\":null,\"text\":";
            std::string frame;
            frame.reserve(kPrefix.size() + text.size() + 16 + sseTextChunkTail.size());
            frame.append(kPrefix);
            AppendJsonEscapedString(frame, text);
            frame.append(sseTextChunkTail);
            AddRawFrame(std::move(frame), frames);
            return;
        }
        auto value = Envelope(true);
        Json::Value choice(Json::objectValue);
        choice["text"] = std::string(text);
        choice["index"] = 0;
        choice["logprobs"] = Json::nullValue;
        choice["finish_reason"] = finishReason;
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
        const std::string json = JsonText(value);
        std::string frame;
        frame.reserve(8 + json.size());
        frame.append("data: ", 6);
        frame.append(json);
        frame.append("\n\n", 2);
        AddRawFrame(std::move(frame), frames);
    }

    void AddSimpleDelta(std::string_view field, std::string_view text, std::vector<std::string>& frames) {
        if (!stream) return;
        static constexpr std::string_view kPrefix = "data: {\"choices\":[{\"delta\":{";
        const bool emitRole = !roleEmitted;
        if (emitRole) roleEmitted = true;
        std::string frame;
        frame.reserve(kPrefix.size() + field.size() + text.size() + (emitRole ? 32 : 16) + sseChatChunkTail.size());
        frame.append(kPrefix);
        if (emitRole && field > std::string_view("role")) {
            frame.append("\"role\":\"assistant\",");
        }
        AppendJsonEscapedString(frame, field);
        frame.push_back(':');
        AppendJsonEscapedString(frame, text);
        if (emitRole && field < std::string_view("role")) {
            frame.append(",\"role\":\"assistant\"");
        }
        frame.append(sseChatChunkTail);
        AddRawFrame(std::move(frame), frames);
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
            AddSimpleDelta(field, std::string_view(text.data() + offset, end - offset), frames);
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
        ToolEnvelope envelope{};
        if (const auto unwrapped = UnwrapToolEnvelope(syntheticEvent.text, &envelope)) {
            const auto inner = Trim(*unwrapped);
            const bool isAtemEnvelope = (envelope.open == kAtemFunctionCallsEnvelope.open);
            chat::ChatToolCall parsedCall;
            if (!inner.empty() && (isAtemEnvelope || inner.front() != '{') &&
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
            activeTool.envelope = EnvelopeFromTags(parser.active_tool_open(), parser.active_tool_close());
            activeTool.rawBlock = std::string(activeTool.envelope.open);
            activeTool.mode = (activeTool.envelope.open == kToolCallEnvelope.open)
                ? IncrementalToolState::Mode::Undecided
                : IncrementalToolState::Mode::BufferedFallback;
        }

        if (activeTool.mode == IncrementalToolState::Mode::BufferedFallback) {
            if (!chunk.empty()) activeTool.rawBlock.append(chunk.data(), chunk.size());
            if (closed) {
                activeTool.rawBlock.append(activeTool.envelope.close.data(), activeTool.envelope.close.size());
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
                activeTool.rawBlock.append(activeTool.envelope.close.data(), activeTool.envelope.close.size());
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
                activeTool.rawBlock.append(activeTool.envelope.close.data(), activeTool.envelope.close.size());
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
                activeTool.rawBlock.append(activeTool.envelope.close.data(), activeTool.envelope.close.size());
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
                activeTool.rawBlock.append(activeTool.envelope.close.data(), activeTool.envelope.close.size());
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
            if (stopMatcher.Empty()) {
                if (!event.text.empty()) {
                    if (!deltaText.empty() && deltaField != "content") FlushDelta(deltaText, deltaField, frames);
                    deltaField = "content";
                    deltaText += event.text;
                    content += event.text;
                }
                continue;
            }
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
        std::string combinedInput;
        std::string_view input = bytes;
        if (!pendingUtf8.empty()) {
            combinedInput = std::move(pendingUtf8);
            pendingUtf8.clear();
            if (!bytes.empty()) combinedInput.append(bytes.data(), bytes.size());
            input = combinedInput;
        }
        auto frames = Begin();
        if (isTextCompletion) {
            size_t validEnd = 0;
            for (size_t offset = 0; offset < input.size();) {
                const int length = ScalarLength(input, offset);
                if (length < 0) throw ApiError(502, "invalid_utf8_output", "Model output contains invalid UTF-8");
                if (length == 0) { pendingUtf8.assign(input.substr(offset)); break; }
                offset += static_cast<size_t>(length);
                validEnd = offset;
            }
            const std::string_view validChunk = input.substr(0, validEnd);
            if (!validChunk.empty()) {
                if (stopMatcher.Empty()) {
                    content.append(validChunk.data(), validChunk.size());
                    if (stream) EmitCompletionText(validChunk, frames);
                } else {
                    const std::string emitted = stopMatcher.Push(validChunk);
                    if (!emitted.empty()) {
                        content += emitted;
                        if (stream) EmitCompletionText(emitted, frames);
                    }
                }
            }
            return frames;
        }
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
            if (length == 0) { pendingUtf8.assign(input.substr(offset)); break; }
            size_t end = offset + static_cast<size_t>(length);
            if (input[offset] != '<' && input[offset] != '>') {
                while (end < input.size() && input[end] != '<' && input[end] != '>') {
                    const int nextLength = ScalarLength(input, end);
                    if (nextLength < 0) throw ApiError(502, "invalid_utf8_output", "Model output contains invalid UTF-8");
                    if (nextLength == 0) break;
                    end += static_cast<size_t>(nextLength);
                }
            }
            scratchEvents.clear();
            const std::string_view slice = input.substr(offset, end - offset);
            if (useToolSink) {
                parser.push_with_tool_sink(slice, scratchEvents, toolSink);
            } else {
                parser.push(slice, scratchEvents);
            }
            const bool stopHit = AppendEvents(scratchEvents, deltaText, deltaField, frames, sawReasoningDelta);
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
                                // StructuredStreamParser only holds a partial prefix of the active
                                // closing tag in State::ToolCall. When StopToken arrives mid-closing-tag
                                // after a parameter or </function>, retain the fragment for the
                                // incomplete-block handler below instead of throwing a mid-stream
                                // malformed XML error.
                                const std::string_view closeTag = activeTool.Active()
                                    ? activeTool.envelope.close
                                    : parser.active_tool_close();
                                if (!closed &&
                                    activeTool.mode == IncrementalToolState::Mode::XmlStreaming &&
                                    (activeTool.xmlState == IncrementalToolState::XmlState::BetweenParams ||
                                     activeTool.xmlState == IncrementalToolState::XmlState::AfterFunction) &&
                                    !chunk.empty() && chunk.size() < closeTag.size() &&
                                    closeTag.compare(0, chunk.size(), chunk) == 0) {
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
                            constexpr std::string_view kFuncOpen = "<function=", kFuncClose = "</function>";
                            constexpr std::string_view kParamClose = "</parameter>";
                            for (auto& event : events) {
                                if (event.type != chat::StructuredStreamEventType::ToolCallDelta) continue;
                                const auto envelope = MatchToolEnvelopeOpen(event.text);
                                if (!envelope || MatchCompleteToolEnvelope(event.text).has_value()) continue;
                                const std::string inner = Trim(std::string_view(event.text).substr(envelope->open.size()));
                                if (envelope->open == kAtemFunctionCallsEnvelope.open) {
                                    if (IsStrictAtemInvokeBlock(inner)) {
                                        chat::ChatToolCall parsedCall;
                                        if (chat::parse_tool_call_content(inner, parsedCall)) {
                                            event.text = std::string(envelope->open) + inner + std::string(envelope->close);
                                            event.tool_calls.clear();
                                            event.tool_calls.push_back(std::move(parsedCall));
                                            if (warnings.size() < 4) {
                                                warnings.emplace_back("Recovered complete XML tool_call block missing closing </atem:function_calls> at stop_token");
                                            }
                                        }
                                    }
                                } else if (inner.rfind(kFuncOpen, 0) == 0 &&
                                    inner.size() >= kFuncClose.size() &&
                                    inner.compare(inner.size() - kFuncClose.size(), kFuncClose.size(), kFuncClose) == 0) {
                                    chat::ChatToolCall parsedCall;
                                    if (chat::parse_tool_call_content(inner, parsedCall)) {
                                        event.text = std::string(envelope->open) + inner + std::string(envelope->close);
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
                                        event.text = std::string(envelope->open) + closedInner + std::string(envelope->close);
                                        event.tool_calls.clear();
                                        event.tool_calls.push_back(std::move(parsedCall));
                                        if (warnings.size() < 4) {
                                            warnings.emplace_back("Recovered complete XML tool_call block missing closing </function></tool_call> at stop_token");
                                        }
                                    }
                                } else if (inner.size() >= 2 && inner.front() == '{' && inner.back() == '}') {
                                    try {
                                        (void)ParseBody(inner, kProtocolMaxBodyBytes);
                                        event.text = std::string(envelope->open) + inner + std::string(envelope->close);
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
                            for (auto& event : events) {
                                if (event.type == chat::StructuredStreamEventType::ToolCallDelta &&
                                    !MatchCompleteToolEnvelope(event.text).has_value()) {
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
                                    const auto envelope = activeTool.envelope;
                                    if (activeTool.rawBlock.size() > envelope.open.size() &&
                                        activeTool.rawBlock.compare(0, envelope.open.size(), envelope.open) == 0) {
                                        const std::string inner = Trim(std::string_view(activeTool.rawBlock).substr(envelope.open.size()));
                                        if (envelope.open == kAtemFunctionCallsEnvelope.open) {
                                            if (IsStrictAtemInvokeBlock(inner)) {
                                                chat::ChatToolCall parsedCall;
                                                if (chat::parse_tool_call_content(inner, parsedCall)) {
                                                    std::string block = std::string(envelope.open) + inner + std::string(envelope.close);
                                                    activeTool.Reset();
                                                    EmitBufferedToolBlock(std::move(block), tailText, tailField, frames);
                                                    if (warnings.size() < 4) {
                                                        warnings.emplace_back("Recovered complete XML tool_call block missing closing </atem:function_calls> at stop_token");
                                                    }
                                                    recovered = true;
                                                }
                                            }
                                        } else if (inner.size() >= 2 && inner.front() == '{' && inner.back() == '}') {
                                            bool validJson = false;
                                            try {
                                                (void)ParseBody(inner, kProtocolMaxBodyBytes);
                                                validJson = true;
                                            } catch (...) {}
                                            if (validJson) {
                                                std::string block = std::string(envelope.open) + inner + std::string(envelope.close);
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
