#include "ipc/InferenceProtocol.hpp"
#include "ipc/SharedMemorySegment.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace wire = aila::ipc::v2;
using aila::ipc::Frame;

namespace {

constexpr const char* Epoch = "0123456789abcdef0123456789abcdef";

void Expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void Success(bool condition, const wire::ValidationError& error) {
    Expect(condition, error.message.empty() ? "Expected success" : error.message);
}
void Replace(std::string& text, const std::string& from, const std::string& to) {
    const size_t position = text.find(from);
    Expect(position != std::string::npos, "Test replacement target was absent: " + from);
    text.replace(position, from.size(), to);
}
void NumberField(std::string& text, const char* key, const char* value) {
    const std::string prefix = std::string("\"") + key + "\":";
    const size_t begin = text.find(prefix);
    Expect(begin != std::string::npos, "Test numeric field was absent");
    const size_t number = begin + prefix.size();
    const size_t end = text.find_first_of(",}", number);
    Expect(end != std::string::npos, "Test numeric field has no delimiter");
    text.replace(number, end - number, value);
}
std::vector<std::byte> RawFrame(const std::string& header, const std::vector<std::byte>& attachment = {}) {
    std::vector<std::byte> bytes(8 + header.size() + attachment.size());
    aila::ipc::write_u32_le(bytes.data(), static_cast<uint32_t>(header.size()));
    aila::ipc::write_u32_le(bytes.data() + 4, static_cast<uint32_t>(attachment.size()));
    std::memcpy(bytes.data() + 8, header.data(), header.size());
    if (!attachment.empty()) std::memcpy(bytes.data() + 8 + header.size(), attachment.data(), attachment.size());
    return bytes;
}
std::string Header(const std::vector<std::byte>& bytes) {
    return {reinterpret_cast<const char*>(bytes.data() + 8), aila::ipc::read_u32_le(bytes.data())};
}
wire::Command Command(wire::Method method) {
    wire::Command command;
    command.method = method;
    command.rpcId = 77;
    command.epoch = Epoch;
    command.requiredCapabilities = wire::default_capabilities();
    command.modelDirectory = "C:\\models\\qwen3";
    command.modelId = 3;
    command.sessionId = 7;
    command.inferenceId = 21;
    command.promptIds = {2, 17, 42};
    command.stopTokenIds = {9, 12};
    command.prefillChunkSize = 2;
    command.generation.maxNewTokens = 8;
    command.generation.useFixedSeed = true;
    command.generation.samplingSeed = (std::numeric_limits<uint64_t>::max)();
    command.objectType = wire::ObjectType::Session;
    command.objectId = 7;
    command.consumedSequence = 3;
    command.graceMs = 1000;
    return command;
}
Frame Make(const wire::Command& command) {
    Frame frame;
    wire::ValidationError error;
    Success(wire::make_command(command, frame, error), error);
    return frame;
}
wire::Summary CompleteSummary() {
    wire::Summary summary;
    summary.status = wire::RequestStatus::Completed;
    summary.endReason = wire::EndReason::Length;
    summary.promptTokensProcessed = 3;
    summary.generatedTokens = 4;
    summary.eventCount = 5;
    return summary;
}
wire::Response Final(const wire::Summary& summary = CompleteSummary()) {
    wire::Response response;
    response.method = wire::Method::RequestSubmit;
    response.rpcId = 21;
    response.epoch = Epoch;
    response.kind = summary.status == wire::RequestStatus::Failed ? wire::ResponseKind::Error : wire::ResponseKind::Result;
    response.phase = wire::SubmissionPhase::Completed;
    response.identity = {21, 3, 7};
    response.summary = summary;
    return response;
}
wire::Event Terminal(const wire::Summary& summary = CompleteSummary()) {
    wire::Event event;
    event.kind = wire::EventKind::Terminal;
    event.epoch = Epoch;
    event.identity = {21, 3, 7};
    event.sequence = summary.eventCount;
    event.eventOrdinal = 16;
    event.summary = summary;
    return event;
}
void RejectCommand(const Frame& frame) {
    wire::Command parsed;
    parsed.rpcId = 999;
    wire::ValidationError error;
    Expect(!wire::parse_command(frame, parsed, error), "Malformed command was accepted");
    Expect(!error.message.empty(), "Rejected command omitted an error message");
    Expect(parsed.rpcId == 999, "Failed command parse partly changed output");
}

void TestVersionsAndNames() {
    static_assert(aila::ipc::kProtocolVersion == 1);
    static_assert(wire::kProtocolVersion == 2 && wire::kPublicAbiVersion == 1);
    Expect(wire::to_string(wire::EndReason::OutputBackpressure) == "output_backpressure", "Unstable end reason spelling");
    Expect(wire::to_string(wire::ErrorCode::RuntimeFault) == "RuntimeFault", "Unstable error spelling");
    wire::Method method;
    Expect(wire::parse_method("request.ack", method) && method == wire::Method::RequestAck, "ACK method mapping failed");
    Expect(!wire::parse_method("request.step", method), "Unimplemented method was accepted");
    wire::RequestStatus status;
    Expect(!wire::parse_request_status("Completed", status), "Status parsing was not case sensitive");
    Expect(wire::valid_epoch(Epoch), "Valid epoch rejected");
    Expect(!wire::valid_epoch("0123456789ABCDEF0123456789abcdef") && !wire::valid_epoch("1"), "Malformed epoch accepted");

    Frame legacy;
    legacy.header.request_id = 1;
    legacy.header.kind = "request";
    legacy.header.method = "engine.init";
    const auto bytes = aila::ipc::encode_frame(legacy);
    Frame decoded;
    std::string legacyError;
    Expect(aila::ipc::decode_frame(bytes, decoded, legacyError), "Existing v1 codec stopped working");
    wire::ValidationError error;
    Expect(!wire::decode_frame(bytes, decoded, error) && error.code == wire::ErrorCode::UnsupportedProtocol,
           "v2 silently accepted a v1 frame");
    legacy.header.kind = "handshake";
    legacy.header.method.clear();
    legacy.header.request_id = 0;
    wire::Hello hello;
    Expect(!wire::parse_hello(legacy, hello, error) && error.code == wire::ErrorCode::UnsupportedProtocol,
           "Direct handshake parsing lost the v1 rejection reason");
}

void TestLimitsAndNegotiation() {
    wire::ValidationError error;
    wire::Limits defaults;
    Success(wire::validate_limits(defaults, error), error);
    Expect(defaults.maxActiveRequests == 4 && defaults.maxOutstandingRequests == 64 && defaults.tokenWindow == 32,
           "Scheduler/transport defaults changed");
    Expect(defaults.maxShutdownGraceMs == 30000 && defaults.connectionWriteTimeoutMs == 10000, "Timeout defaults changed");
    wire::Limits lower = defaults;
    lower.maxActiveRequests = 1;
    lower.maxSessions = 2;
    lower.maxOutstandingRequests = 8;
    lower.tokenWindow = 4;
    lower.maxSessionCacheBytes = UINT64_C(123456789);
    wire::Limits selected;
    Success(wire::negotiate(lower, {"token_requests_v1"}, defaults, wire::default_capabilities(), selected, error), error);
    Expect(selected.maxActiveRequests == 1 && selected.maxSessionCacheBytes == lower.maxSessionCacheBytes, "Negotiation silently changed limits");
    const auto preserved = selected;
    Expect(!wire::negotiate(lower, {"continuous_batching_v1"}, defaults, wire::default_capabilities(), selected, error) &&
           error.code == wire::ErrorCode::UnsupportedCapability, "Missing capability was not rejected");
    Expect(selected.maxActiveRequests == preserved.maxActiveRequests, "Failed negotiation changed selected limits");
    Expect(!wire::negotiate(lower, {"token_requests_v1", "token_requests_v1"}, defaults, wire::default_capabilities(), selected, error),
           "Duplicate required capabilities accepted");

    std::vector<wire::Limits> invalid;
    auto value = defaults; value.maxActiveRequests = 5; invalid.push_back(value);
    value = defaults; value.tokenWindow = 0; invalid.push_back(value);
    value = defaults; value.reservedControlCommands = value.maxPendingCommands; invalid.push_back(value);
    value = defaults; value.maxOutstandingRequests = 1; invalid.push_back(value);
    value = defaults; value.maxRetainedRequestHandles = 8; invalid.push_back(value);
    value = defaults; value.maxAttachmentBytes = 4; invalid.push_back(value);
    value = defaults; value.maxIngressBytes = 1; invalid.push_back(value);
    value = defaults; value.maxTransportBytes = 1; invalid.push_back(value);
    value = defaults; value.connectionWriteTimeoutMs = 10001; invalid.push_back(value);
    value = defaults; value.maxShutdownGraceMs = 0; invalid.push_back(value);
    for (const auto& bad : invalid) Expect(!wire::validate_limits(bad, error), "Inconsistent limits accepted");
    wire::Limits finite = defaults;
    finite.maxSessionCacheBytes = 10;
    Expect(!wire::validate_limits(defaults, error, finite), "Unlimited requested cache escaped a finite ceiling");
    wire::Limits widenedCeiling = defaults;
    widenedCeiling.maxSessions = wire::kExtendedMaxSessions + 1;
    Expect(!wire::validate_limits(widenedCeiling, error, widenedCeiling), "A caller-supplied ceiling bypassed absolute hard limits");
    const wire::Limits extSess = wire::configure_limits_ceiling(
        defaults, {std::string(wire::kExtendedSessionsCapability)});
    Expect(extSess.maxSessions == wire::kExtendedMaxSessions &&
           extSess.maxActiveRequests == wire::kExtendedMaxActiveRequests &&
           extSess.maxOutstandingTokens == wire::kExtendedSessionsMaxOutstandingTokens &&
           extSess.maxPromptTokens == defaults.maxPromptTokens,
           "extended_sessions_v1 ceiling mismatch");
    wire::Limits sessReq = defaults;
    sessReq.maxSessions = wire::kExtendedMaxSessions;
    sessReq.maxActiveRequests = wire::kExtendedMaxActiveRequests;
    Expect(wire::validate_limits(sessReq, error, extSess), "extended_sessions_v1 rejected valid 8-session request");
    Expect(!wire::validate_limits(sessReq, error, defaults), "default ceiling accepted 8-session request without capability");
}

void TestPrefixAndEnvelope() {
    wire::ValidationError error;
    std::array<std::byte, 8> prefix{};
    aila::ipc::write_u32_le(prefix.data(), 65537);
    wire::FrameSizes sizes;
    sizes.totalBytes = 999;
    Expect(!wire::inspect_prefix(prefix.data(), prefix.size(), sizes, error), "Oversized header prefix accepted");
    Expect(sizes.totalBytes == 999, "Prefix failure changed output");
    aila::ipc::write_u32_le(prefix.data(), 10);
    aila::ipc::write_u32_le(prefix.data() + 4, 16385);
    Expect(!wire::inspect_prefix(prefix.data(), prefix.size(), sizes, error), "Oversized attachment prefix accepted");
    Expect(!wire::inspect_prefix(prefix.data(), 7, sizes, error), "Partial prefix accepted");
    aila::ipc::write_u32_le(prefix.data() + 4, 4);
    Expect(!wire::inspect_prefix(prefix.data(), prefix.size(), sizes, error, wire::frame_bounds(wire::Channel::Response)),
           "Response pipe accepted attachment bytes");

    const Frame command = Make(Command(wire::Method::WorkerQuery));
    std::vector<std::byte> bytes;
    Success(wire::encode_frame(command, bytes, error), error);
    const std::string goodHeader = Header(bytes);
    std::vector<std::string> invalid;
    auto header = goodHeader; Replace(header, "\"requestId\":77", "\"requestId\":77,\"requestId\":78"); invalid.push_back(header);
    header = goodHeader; Replace(header, "\"requestId\":77", "\"requestId\":77,\"request\\u0049d\":78"); invalid.push_back(header);
    header = goodHeader; header.insert(header.size() - 1, ",\"extension\":true"); invalid.push_back(header);
    header = goodHeader; Replace(header, "\"abi\":1", "\"abi\":2"); invalid.push_back(header);
    header = goodHeader; Replace(header, "\"requestId\":77", "\"requestId\":77.0"); invalid.push_back(header);
    header = goodHeader; Replace(header, "\"requestId\":77", "\"requestId\":18446744073709551616"); invalid.push_back(header);
    header = goodHeader; Replace(header, "\"requestId\":77", "\"requestId\":0"); invalid.push_back(header);
    header = goodHeader; Replace(header, "\"kind\":\"request\"", "\"kind\":false"); invalid.push_back(header);
    header = goodHeader; Replace(header, "\"protocol\":2,", ""); invalid.push_back(header);
    for (const auto& bad : invalid) {
        Frame parsed;
        parsed.header.request_id = 999;
        Expect(!wire::decode_frame(RawFrame(bad), parsed, error), "Malformed envelope accepted");
        Expect(parsed.header.request_id == 999, "Failed envelope parse changed output");
    }
    auto truncated = bytes; truncated.pop_back();
    Frame parsed;
    Expect(!wire::decode_frame(truncated, parsed, error), "Truncated body accepted");
    bytes.push_back(std::byte{0});
    Expect(!wire::decode_frame(bytes, parsed, error), "Trailing byte accepted");
}

void TestLittleEndianTokens() {
    const std::vector<int32_t> tokens{0, 1, 0x01020304, (std::numeric_limits<int32_t>::max)()};
    const std::vector<std::byte> expected{
        std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0},
        std::byte{1}, std::byte{0}, std::byte{0}, std::byte{0},
        std::byte{4}, std::byte{3}, std::byte{2}, std::byte{1},
        std::byte{0xff}, std::byte{0xff}, std::byte{0xff}, std::byte{0x7f},
    };
    wire::ValidationError error;
    std::vector<std::byte> bytes;
    Success(wire::encode_token_ids(tokens, bytes, error), error);
    Expect(bytes == expected, "Token IDs are not encoded explicitly as i32 little endian");
    std::vector<int32_t> decoded;
    Success(wire::decode_token_ids(expected, 4, decoded, error), error);
    Expect(decoded == tokens, "LE token decoding changed values");
    Expect(!wire::decode_token_ids(bytes, (std::numeric_limits<uint64_t>::max)(), decoded, error), "Count overflow escaped bounds");
    Expect(!wire::decode_token_ids(bytes, 3, decoded, error), "Mismatched count accepted");
    Expect(!wire::decode_token_ids({std::byte{0xff}, std::byte{0xff}, std::byte{0xff}, std::byte{0xff}}, 1, decoded, error),
           "Negative encoded token accepted");
    Expect(!wire::encode_token_ids({-1}, bytes, error), "Negative input token accepted");
    std::vector<int32_t> excessive(4097, 1);
    Expect(!wire::encode_token_ids(excessive, bytes, error), "Prompt token hard limit ignored");
}

void TestBulkTokenCodecWireParityAndNegativeRejection() {
    wire::ValidationError error;

    // Empty token sequence roundtrip
    {
        std::vector<std::byte> encoded{std::byte{0x42}};
        Success(wire::encode_token_ids({}, encoded, error), error);
        Expect(encoded.empty(), "Empty token sequence should encode to empty bytes");
        std::vector<int32_t> decoded{99};
        Success(wire::decode_token_ids({}, 0, decoded, error), error);
        Expect(decoded.empty(), "Empty attachment should decode to empty token vector");
    }

    // Wire-byte parity against byte-wise write_u32_le reference on a larger buffer
    {
        constexpr size_t kCount = 2048;
        std::vector<int32_t> tokens(kCount);
        tokens[0] = 0;
        tokens[1] = 1;
        tokens[2] = 0x01020304;
        tokens[3] = (std::numeric_limits<int32_t>::max)();
        for (size_t i = 4; i < kCount; ++i) {
            tokens[i] = static_cast<int32_t>((i * 2654435761u) & 0x7fffffffu);
        }

        std::vector<std::byte> reference(kCount * 4);
        for (size_t i = 0; i < kCount; ++i) {
            aila::ipc::write_u32_le(reference.data() + i * 4, static_cast<uint32_t>(tokens[i]));
        }

        std::vector<std::byte> encoded;
        Success(wire::encode_token_ids(tokens, encoded, error), error);
        Expect(encoded == reference, "Bulk encode_token_ids wire bytes differed from byte-wise reference");

        std::vector<int32_t> decoded;
        Success(wire::decode_token_ids(encoded, kCount, decoded, error), error);
        Expect(decoded == tokens, "Bulk decode_token_ids failed to roundtrip reference bytes");
    }

    // Negative token rejection at start, middle, and end positions for both encode and decode
    const std::array<size_t, 3> positions{0, 16, 31};
    const std::array<int32_t, 2> negativeValues{-1, (std::numeric_limits<int32_t>::min)()};
    for (const size_t pos : positions) {
        for (const int32_t neg : negativeValues) {
            std::vector<int32_t> badTokens(32, 7);
            badTokens[pos] = neg;

            std::vector<std::byte> sentinelBytes{std::byte{0xaa}, std::byte{0x55}};
            Expect(!wire::encode_token_ids(badTokens, sentinelBytes, error),
                   "encode_token_ids accepted negative token");
            Expect(error.code == wire::ErrorCode::InvalidArgument &&
                       error.message == "Token IDs cannot be negative",
                   "encode_token_ids negative token error code/message changed");
            Expect(sentinelBytes.size() == 2 && sentinelBytes[0] == std::byte{0xaa},
                   "Failed encode_token_ids mutated output bytes");

            std::vector<std::byte> rawBytes(32 * 4);
            for (size_t i = 0; i < 32; ++i) {
                const uint32_t word = (i == pos) ? static_cast<uint32_t>(neg) : 7u;
                aila::ipc::write_u32_le(rawBytes.data() + i * 4, word);
            }
            std::vector<int32_t> sentinelTokens{123, 456};
            Expect(!wire::decode_token_ids(rawBytes, 32, sentinelTokens, error),
                   "decode_token_ids accepted negative token");
            Expect(error.code == wire::ErrorCode::InvalidArgument &&
                       error.message == "Token attachment contains a negative token ID",
                   "decode_token_ids negative token error code/message changed");
            Expect(sentinelTokens == std::vector<int32_t>({123, 456}),
                   "Failed decode_token_ids mutated output tokens");
        }
    }

    // Exact ResourceLimit error preservation
    {
        wire::Limits limits;
        std::vector<int32_t> excessive(limits.maxPromptTokens + 1, 1);
        std::vector<std::byte> sentinelBytes{std::byte{0x11}};
        Expect(!wire::encode_token_ids(excessive, sentinelBytes, error, limits),
               "encode_token_ids accepted token count above limit");
        Expect(error.code == wire::ErrorCode::ResourceLimit &&
                   error.message == "Token attachment exceeds its limit",
               "encode_token_ids limit error code/message changed");
        Expect(sentinelBytes.size() == 1 && sentinelBytes[0] == std::byte{0x11},
               "Failed encode_token_ids mutated output bytes on limit error");

        std::vector<int32_t> sentinelTokens{99};
        Expect(!wire::decode_token_ids({}, limits.maxPromptTokens + 1, sentinelTokens, error, limits),
               "decode_token_ids accepted token count above limit");
        Expect(error.code == wire::ErrorCode::ResourceLimit &&
                   error.message == "Token attachment count exceeds its limit",
               "decode_token_ids limit error code/message changed");
        Expect(sentinelTokens == std::vector<int32_t>({99}),
               "Failed decode_token_ids mutated output tokens on limit error");
    }
}

void TestAllCommands() {
    const wire::Method methods[]{wire::Method::WorkerConfigure, wire::Method::WorkerQuery, wire::Method::ModelLoad,
        wire::Method::SessionCreate, wire::Method::SessionQuery, wire::Method::RequestSubmit, wire::Method::RequestCancel,
        wire::Method::RequestQuery, wire::Method::RequestAck, wire::Method::HandleRelease, wire::Method::WorkerShutdown,
        wire::Method::SessionReset, wire::Method::SessionTruncate, wire::Method::WorkerSetLogLevel, wire::Method::WorkerMemoryQuery};
    for (const auto method : methods) {
        const auto input = Command(method);
        const Frame frame = Make(input);
        wire::ValidationError error;
        std::vector<std::byte> bytes;
        Success(wire::encode_frame(frame, bytes, error), error);
        Frame wireFrame;
        Success(wire::decode_frame(bytes, wireFrame, error), error);
        wire::Command parsed;
        Success(wire::parse_command(wireFrame, parsed, error), error);
        Expect(parsed.method == method && parsed.rpcId == input.rpcId && parsed.epoch == input.epoch, "Command identity changed");
        if (method == wire::Method::RequestSubmit) {
            Expect(parsed.inferenceId == input.rpcId && parsed.promptIds == input.promptIds && parsed.stopTokenIds == input.stopTokenIds,
                   "Submit identity or token data changed");
            Expect(parsed.generation.samplingSeed == (std::numeric_limits<uint64_t>::max)(), "uint64 seed lost precision");
        }
    }
}

void TestRequestPolicyExtensions() {
    auto command = Command(wire::Method::RequestSubmit);
    command.thinkingBudget = wire::ThinkingBudgetOptions{2, 10, 11, true, {11, 3}, true};
    command.forceHostSampling = true;
    command.legacyPrefillLogits = true;
    const auto frame = Make(command);
    wire::Command parsed;
    wire::ValidationError error;
    Success(wire::parse_command(frame, parsed, error), error);
    Expect(parsed.forceHostSampling && parsed.legacyPrefillLogits && parsed.thinkingBudget && parsed.thinkingBudget->closeOnce,
           "Request policies changed in transit");
    for (const std::string field : {"closeOnce", "hostSampling", "legacyPrefillLogits"}) {
        for (const char* replacement : {"false", "null", "1", "\"true\""}) {
            auto bad = frame;
            Replace(bad.header.payload_json, "\"" + field + "\":true", "\"" + field + "\":" + replacement);
            Expect(!wire::parse_command(bad, parsed, error), "Invalid request policy value was accepted");
        }
    }
}

void TestPrefillOnlyExtension() {
    auto command = Command(wire::Method::RequestSubmit);
    Expect(Make(command).header.payload_json.find("prefillOnly") == std::string::npos,
           "Ordinary generation changed its wire schema");
    command.prefillOnly = true;
    command.generation.maxNewTokens = 0;
    command.stopTokenIds.clear();
    const auto frame = Make(command);
    wire::Command parsed;
    wire::ValidationError error;
    Success(wire::parse_command(frame, parsed, error), error);
    Expect(parsed.prefillOnly && parsed.generation.maxNewTokens == 0 && parsed.promptIds == command.promptIds,
           "Replay mode or prefix changed in transit");
    for (const char* replacement : {"false", "null", "1", "\"true\""}) {
        auto bad = frame;
        Replace(bad.header.payload_json, "\"prefillOnly\":true", std::string("\"prefillOnly\":") + replacement);
        Expect(!wire::parse_command(bad, parsed, error), "Invalid replay mode was accepted");
    }
    for (int invalid = 0; invalid < 5; ++invalid) {
        auto bad = command;
        if (invalid == 0) bad.generation.maxNewTokens = 1;
        if (invalid == 1) bad.prefillOnly = false;
        if (invalid == 2) bad.promptIds.clear();
        if (invalid == 3) bad.stopTokenIds = {9};
        if (invalid == 4) bad.thinkingBudget = wire::ThinkingBudgetOptions{1, 10, 11, true, {11}};
        Frame ignored;
        Expect(!wire::make_command(bad, ignored, error), "Contradictory replay options were encoded");
    }
}

void TestModelCapabilities() {
    const std::vector<std::string> legacy{
        "token_requests_v1", "qwen3_nf4_bf16_kv", "session_lifecycle_v1", "multi_inflight_v1",
        "cumulative_ack_v1", "domain_epoch_v1"};
    Expect(wire::default_capabilities() == legacy, "Legacy Qwen3 required capabilities changed");
    auto current = legacy;
    current.emplace_back("qwen35_nf4_bf16_kv");
    current.emplace_back("allocation_limits_v1");
    const auto nf4Only = current;
    current.emplace_back("qwen35_bf16_bf16_kv");
    // A Worker that offers both Hybrid storages but not Qwen4Exp must still
    // reject a Qwen4Exp requirement rather than silently accepting it.
    const auto withoutQwen4Exp = current;
    current.emplace_back("thinking_budget_v1");
    current.emplace_back("session_context_v1");
    current.emplace_back("prefill_only_v1");
    current.emplace_back("thinking_budget_close_once_v1");
    current.emplace_back("host_sampling_v1");
    current.emplace_back("legacy_prefill_logits_v1");
    current.emplace_back("extended_generation_v1");
    current.emplace_back("extended_generation_v2");
    current.emplace_back("extended_context_v1");
    current.emplace_back("extended_sessions_v1");
    current.emplace_back("worker_log_control_v1");
    current.emplace_back("runtime_memory_v1");
    current.emplace_back("continuous_batching_v1");
    current.emplace_back("qwen4exp_nf4_bf16_kv");
    current.emplace_back("qwen4exp_nf4_int8_kv");
    current.emplace_back("vision_chat_v1");
    current.emplace_back("vision_images_16_v1");
    current.emplace_back(wire::kVisionInlineBytesCapability);
    current.emplace_back("qwen3_bf16_bf16_kv");
    current.emplace_back("session_state_transfer_v1");
    current.emplace_back("muse_glimmer_mlx4_bf16_kv");
    current.emplace_back("muse_glimmer_nf4_bf16_kv");
    current.emplace_back("mistral_large5_mxfp4_bf16_kv");
    current.emplace_back("dory2_bf16_bf16_kv");
    current.emplace_back("dory2_mlx_bf16_kv");
    current.emplace_back(wire::kEngineTelemetryCapability);
    current.emplace_back("state_snapshot_v2");
    current.emplace_back("worker_trim_memory_v1");
    Expect(wire::supported_capabilities() == current, "Worker capabilities omitted a backend or changed Qwen3");
    Expect(wire::model_capability("qwen3_nf4") == "qwen3_nf4_bf16_kv" &&
           wire::model_capability("qwen3_bf16", "bf16") == "qwen3_bf16_bf16_kv" &&
           wire::model_capability("qwen35_nf4", "bf16") == "qwen35_nf4_bf16_kv" &&
           wire::model_capability("qwen35_bf16", "bf16") == "qwen35_bf16_bf16_kv" &&
           wire::model_capability("qwen4exp_nf4", "bf16") == "qwen4exp_nf4_bf16_kv" &&
           wire::model_capability("qwen4exp_nf4", "int8") == "qwen4exp_nf4_int8_kv" &&
           wire::model_capability("muse_glimmer_mlx4", "bf16") == "muse_glimmer_mlx4_bf16_kv" &&
           wire::model_capability("muse_glimmer_nf4", "bf16") == "muse_glimmer_nf4_bf16_kv" &&
           wire::model_capability("mistral_large5_mxfp4", "bf16") == "mistral_large5_mxfp4_bf16_kv" &&
           wire::model_capability("dory2_bf16", "bf16") == "dory2_bf16_bf16_kv" &&
           wire::model_capability("dory2_mlx", "bf16") == "dory2_mlx_bf16_kv",
           "Backend capability mapping was incorrect");
    Expect(wire::model_capability("qwen3_bf16", "fp8").empty() &&
           wire::model_capability("qwen35_nf4", "fp8").empty() &&
           wire::model_capability("qwen35_bf16", "fp8").empty() &&
           wire::model_capability("qwen4exp_nf4", "fp8").empty() &&
           wire::model_capability("qwen3_nf4", "int8").empty() &&
           wire::model_capability("qwen3_bf16", "int8").empty() &&
           wire::model_capability("qwen35_nf4", "int8").empty() &&
           wire::model_capability("qwen35_bf16", "int8").empty() &&
           wire::model_capability("qwen3_nf4", "BF16").empty() &&
           wire::model_capability("future_nf4").empty(), "Unknown backend or KV type was advertised");

    wire::Limits selected;
    wire::ValidationError error;
    Expect(!wire::negotiate({}, {"qwen35_nf4_bf16_kv"}, {}, legacy, selected, error) &&
           error.code == wire::ErrorCode::UnsupportedCapability, "Legacy Worker accepted Hybrid requirements");
    Success(wire::negotiate({}, legacy, {}, current, selected, error), error);
    Success(wire::negotiate({}, {"qwen35_nf4_bf16_kv"}, {}, current, selected, error), error);
    Expect(!wire::negotiate({}, {"qwen35_bf16_bf16_kv"}, {}, nf4Only, selected, error) &&
           error.code == wire::ErrorCode::UnsupportedCapability, "NF4 Worker accepted BF16 weights");
    Success(wire::negotiate({}, nf4Only, {}, current, selected, error), error);
    Success(wire::negotiate({}, {"qwen35_bf16_bf16_kv"}, {}, current, selected, error), error);
    Expect(!wire::negotiate({}, {"qwen4exp_nf4_bf16_kv"}, {}, withoutQwen4Exp, selected, error) &&
           error.code == wire::ErrorCode::UnsupportedCapability, "Worker without Qwen4Exp accepted a Qwen4Exp requirement");
    Success(wire::negotiate({}, {"qwen4exp_nf4_bf16_kv"}, {}, current, selected, error), error);
    Success(wire::negotiate({}, {"qwen3_bf16_bf16_kv"}, {}, current, selected, error), error);
    Expect(!wire::negotiate({}, {"qwen3_bf16_bf16_kv"}, {}, nf4Only, selected, error) &&
           error.code == wire::ErrorCode::UnsupportedCapability, "NF4 Worker accepted Qwen3 BF16 weights");
    for (const char* backend : {"qwen3_nf4", "qwen3_bf16", "qwen35_nf4", "qwen35_bf16", "qwen4exp_nf4"}) {
        auto command = Command(wire::Method::ModelLoad);
        command.backend = backend;
        Frame sent = Make(command);
        std::vector<std::byte> bytes;
        Success(wire::encode_frame(sent, bytes, error), error);
        Frame received;
        Success(wire::decode_frame(bytes, received, error), error);
        wire::Command parsed;
        Success(wire::parse_command(received, parsed, error), error);
        Expect(parsed.backend == backend && parsed.kvType == "bf16" &&
               received.header.protocol == 2 && received.header.abi == 1,
               "Model command round trip changed backend or wire version");

        auto invalid = sent;
        Replace(invalid.header.payload_json, "\"bf16\"", "\"fp8\"");
        parsed.rpcId = 999;
        Expect(!wire::parse_command(invalid, parsed, error) && error.code == wire::ErrorCode::InvalidArgument &&
               parsed.rpcId == 999, "Invalid KV type lost local error semantics or changed output");
    }
    auto invalid = Make(Command(wire::Method::ModelLoad));
    Replace(invalid.header.payload_json, "\"qwen3_nf4\"", "\"future_nf4\"");
    wire::Command parsed;
    Expect(!wire::parse_command(invalid, parsed, error) && error.code == wire::ErrorCode::UnsupportedModel,
           "Unknown model backend lost local UnsupportedModel semantics");
}

void TestExtendedGenerationLimits() {
    auto configure = Command(wire::Method::WorkerConfigure);
    configure.limits.maxGeneratedTokens = 2048;
    wire::ValidationError error;
    Frame frame;
    Expect(!wire::make_command(configure, frame, error), "Larger generation limit did not require its capability");
    configure.requiredCapabilities.emplace_back("extended_generation_v1");
    frame = Make(configure);
    wire::Command parsed;
    Success(wire::parse_command(frame, parsed, error), error);
    Expect(parsed.limits.maxGeneratedTokens == 2048 && parsed.limits.maxSessions == 4 &&
               parsed.limits.maxOutstandingTokens == 32768 && parsed.limits.tokenWindow == 32,
           "Generation extension changed unrelated reservations");
    Expect(!wire::validate_limits(configure.limits, error), "Default validation silently expanded its limits");
    auto reduced = wire::hard_limits();
    reduced.maxGeneratedTokens = 512;
    Expect(wire::configure_limits_ceiling(reduced, configure.requiredCapabilities).maxGeneratedTokens == 512,
           "Extension bypassed a lower offered ceiling");
    configure.limits.maxGeneratedTokens = wire::kExtendedMaxGeneratedTokens;
    Success(wire::make_command(configure, frame, error), error);
    ++configure.limits.maxGeneratedTokens;
    Expect(!wire::make_command(configure, frame, error), "Extended limit overflow was accepted");

    auto limits = wire::hard_limits();
    limits.maxGeneratedTokens = 2048;
    auto submit = Command(wire::Method::RequestSubmit);
    submit.generation.maxNewTokens = 1100;
    Success(wire::make_command(submit, frame, error, limits), error);
    Success(wire::parse_command(frame, parsed, error, limits), error);
    Expect(!wire::parse_command(frame, parsed, error), "Default connection accepted an extended request");
    auto summary = CompleteSummary();
    summary.generatedTokens = 1100;
    summary.eventCount = 1101;
    wire::Event event;
    Success(wire::make_event(Terminal(summary), frame, error, limits), error);
    Success(wire::parse_event(frame, event, error, limits), error);
    Expect(event.sequence == 1101 && !wire::parse_event(frame, event, error),
           "Terminal count was truncated or accepted outside negotiated limits");
    auto ack = Command(wire::Method::RequestAck);
    ack.consumedSequence = 1101;
    Success(wire::make_command(ack, frame, error, limits), error);
    Success(wire::parse_command(frame, parsed, error, limits), error);
    Expect(parsed.consumedSequence == 1101 && !wire::parse_command(frame, parsed, error),
           "Extended terminal ACK lost its bound");
}

void TestExtendedContextLimits() {
    wire::ValidationError error;
    // The absolute combination ceiling keeps every field at its own design
    // bound: generation from extended_generation_v2, context from extended_context_v1.
    const auto absolute = wire::absolute_limits();
    Expect(absolute.maxPromptTokens == wire::kExtendedMaxPromptTokens &&
               absolute.maxAttachmentBytes == wire::kExtendedMaxAttachmentBytes &&
               absolute.maxPrefillChunkSize == wire::kExtendedMaxPrefillChunkSize &&
               absolute.maxOutstandingTokens == wire::kExtendedSessionsMaxOutstandingTokens &&
               absolute.maxActiveRequests == wire::kExtendedMaxActiveRequests &&
               absolute.maxSessions == wire::kExtendedMaxSessions &&
               absolute.maxIngressBytes == wire::kExtendedMaxIngressBytes &&
               absolute.maxGeneratedTokens == wire::kExtendedMaxGeneratedTokensV2,
           "Absolute combination ceiling lost an extended field");
    // The aggregate budget must admit four maximal prompt+output requests, and
    // the attachment ceiling must be able to carry the maximum prompt.
    Expect(wire::kExtendedMaxOutstandingTokens ==
               4ULL * (wire::kExtendedMaxPromptTokens + wire::kExtendedMaxGeneratedTokensV2),
           "Outstanding token ceiling cannot hold four long requests");
    Expect(wire::kExtendedMaxAttachmentBytes / sizeof(int32_t) >= wire::kExtendedMaxPromptTokens,
           "Attachment bytes cannot carry the maximum prompt");

    // Default validation still refuses each widened field; the capability is
    // what unlocks them, exactly as with the generation extension.
    for (int field = 0; field != 5; ++field) {
        auto widened = wire::hard_limits();
        if (field == 0) widened.maxPromptTokens = wire::kExtendedMaxPromptTokens;
        if (field == 1) widened.maxAttachmentBytes = wire::kExtendedMaxAttachmentBytes;
        if (field == 2) widened.maxPrefillChunkSize = wire::kExtendedMaxPrefillChunkSize;
        if (field == 3) widened.maxOutstandingTokens = wire::kExtendedMaxOutstandingTokens;
        if (field == 4) widened.maxIngressBytes = wire::kExtendedMaxIngressBytes;
        Expect(!wire::validate_limits(widened, error), "Unqualified context ceiling was accepted");
    }

    // Configure carrying both capabilities negotiates the full combination
    // without disturbing any unrelated limit.
    auto configure = Command(wire::Method::WorkerConfigure);
    configure.requiredCapabilities.emplace_back("extended_generation_v1");
    configure.requiredCapabilities.emplace_back("extended_context_v1");
    configure.limits.maxGeneratedTokens = wire::kExtendedMaxGeneratedTokens;
    configure.limits.maxPromptTokens = wire::kExtendedMaxPromptTokens;
    configure.limits.maxAttachmentBytes = wire::kExtendedMaxAttachmentBytes;
    configure.limits.maxPrefillChunkSize = wire::kExtendedMaxPrefillChunkSize;
    configure.limits.maxOutstandingTokens = wire::kExtendedMaxOutstandingTokens;
    configure.limits.maxIngressBytes = wire::kExtendedMaxIngressBytes;
    Frame frame = Make(configure);
    wire::Command parsed;
    Success(wire::parse_command(frame, parsed, error), error);
    Expect(parsed.limits.maxGeneratedTokens == wire::kExtendedMaxGeneratedTokens &&
               parsed.limits.maxPromptTokens == wire::kExtendedMaxPromptTokens &&
               parsed.limits.maxAttachmentBytes == wire::kExtendedMaxAttachmentBytes &&
               parsed.limits.maxPrefillChunkSize == wire::kExtendedMaxPrefillChunkSize &&
               parsed.limits.maxOutstandingTokens == wire::kExtendedMaxOutstandingTokens &&
               parsed.limits.maxIngressBytes == wire::kExtendedMaxIngressBytes &&
               parsed.limits.maxSessions == 4 && parsed.limits.tokenWindow == 32,
           "Combined extension perturbed unrelated limits");
    Expect(!wire::validate_limits(configure.limits, error), "Combined ceiling leaked past default validation");

    // One field past its own design bound is rejected even for a qualified peer.
    auto overflow = configure;
    overflow.limits.maxAttachmentBytes = wire::kExtendedMaxAttachmentBytes + 4;
    Expect(!wire::make_command(overflow, frame, error), "Attachment ceiling overflow was accepted");
    overflow = configure;
    overflow.limits.maxPromptTokens = wire::kExtendedMaxPromptTokens + 1;
    Expect(!wire::make_command(overflow, frame, error), "Prompt ceiling overflow was accepted");
    overflow = configure;
    overflow.limits.maxPrefillChunkSize = wire::kExtendedMaxPrefillChunkSize + 1;
    Expect(!wire::make_command(overflow, frame, error), "Prefill ceiling overflow was accepted");
    overflow = configure;
    overflow.limits.maxOutstandingTokens = wire::kExtendedMaxOutstandingTokens + 1;
    Expect(!wire::make_command(overflow, frame, error), "Outstanding ceiling overflow was accepted");
    overflow = configure;
    overflow.limits.maxIngressBytes = wire::kExtendedMaxIngressBytes + 1;
    Expect(!wire::make_command(overflow, frame, error), "Ingress ceiling overflow was accepted");

    // A Worker deliberately offering a smaller ceiling keeps it, and the two
    // extensions compose independently.
    auto reduced = wire::hard_limits();
    reduced.maxPromptTokens = 8192;
    reduced.maxGeneratedTokens = 512;
    auto both = configure.requiredCapabilities;
    const auto ceiling = wire::configure_limits_ceiling(reduced, both);
    Expect(ceiling.maxPromptTokens == 8192 && ceiling.maxGeneratedTokens == 512 &&
               ceiling.maxAttachmentBytes == wire::kExtendedMaxAttachmentBytes &&
               ceiling.maxPrefillChunkSize == wire::kExtendedMaxPrefillChunkSize &&
               ceiling.maxOutstandingTokens == wire::kExtendedMaxOutstandingTokens &&
               ceiling.maxIngressBytes == wire::kExtendedMaxIngressBytes,
           "Extension widened a deliberately reduced ceiling");
    const auto generationOnly = wire::configure_limits_ceiling(
        wire::hard_limits(), {std::string(wire::kExtendedGenerationCapability)});
    Expect(generationOnly.maxGeneratedTokens == wire::kExtendedMaxGeneratedTokens &&
               generationOnly.maxPromptTokens == wire::hard_limits().maxPromptTokens &&
               generationOnly.maxOutstandingTokens == wire::hard_limits().maxOutstandingTokens &&
               generationOnly.maxIngressBytes == wire::hard_limits().maxIngressBytes,
           "Generation extension silently widened a context field");
    const auto contextOnly = wire::configure_limits_ceiling(
        wire::hard_limits(), {std::string(wire::kExtendedContextCapability)});
    Expect(contextOnly.maxGeneratedTokens == wire::hard_limits().maxGeneratedTokens &&
               contextOnly.maxPromptTokens == wire::kExtendedMaxPromptTokens &&
               contextOnly.maxIngressBytes == wire::kExtendedMaxIngressBytes,
           "Context extension silently widened the generation field");

    const auto generationV2Only = wire::configure_limits_ceiling(
        wire::hard_limits(), {std::string(wire::kExtendedGenerationV2Capability)});
    Expect(generationV2Only.maxGeneratedTokens == wire::kExtendedMaxGeneratedTokensV2 &&
               generationV2Only.maxPromptTokens == wire::hard_limits().maxPromptTokens &&
               generationV2Only.maxOutstandingTokens == wire::hard_limits().maxOutstandingTokens,
           "Generation v2 extension silently widened a context field");
    {
        auto cfgV2 = Command(wire::Method::WorkerConfigure);
        cfgV2.requiredCapabilities.emplace_back("extended_generation_v2");
        cfgV2.requiredCapabilities.emplace_back("extended_context_v1");
        cfgV2.limits.maxGeneratedTokens = wire::kExtendedMaxGeneratedTokensV2;
        cfgV2.limits.maxPromptTokens = wire::kExtendedMaxPromptTokens;
        cfgV2.limits.maxAttachmentBytes = wire::kExtendedMaxAttachmentBytes;
        cfgV2.limits.maxPrefillChunkSize = wire::kExtendedMaxPrefillChunkSize;
        cfgV2.limits.maxOutstandingTokens = wire::kExtendedMaxOutstandingTokens;
        cfgV2.limits.maxIngressBytes = wire::kExtendedMaxIngressBytes;
        Frame frameV2 = Make(cfgV2);

        // Reject 4 MiB maxAttachmentBytes paired with default 8 MiB maxIngressBytes
        // because Worker::Enqueue reserves 2x attachment + 3x header + 2048 bytes.
        auto undersizedIngress = wire::extended_context_limits();
        undersizedIngress.maxIngressBytes = wire::hard_limits().maxIngressBytes;
        Expect(!wire::validate_limits(undersizedIngress, error, wire::extended_context_limits()),
               "4 MiB maxAttachmentBytes with 8 MiB maxIngressBytes must be rejected");
        wire::Command parsedV2;
        Success(wire::parse_command(frameV2, parsedV2, error), error);
        Expect(parsedV2.limits.maxGeneratedTokens == wire::kExtendedMaxGeneratedTokensV2,
               "extended_generation_v2 did not round-trip the extended generated token limit");
        auto submitV2 = Command(wire::Method::RequestSubmit);
        submitV2.promptIds = {5, 3};
        submitV2.generation.maxNewTokens = 65536;
        Frame subFrame;
        Success(wire::make_command(submitV2, subFrame, error, cfgV2.limits), error);
        wire::Command recoveredV2;
        Success(wire::parse_command(subFrame, recoveredV2, error, cfgV2.limits), error);
        Expect(recoveredV2.generation.maxNewTokens == 65536, "65536 maxNewTokens did not survive round-trip");
    }

    // Submit round trips an actually long attachment the default limit could
    // never carry, and the negotiated limits bound both reservation terms.
    const auto negotiated = configure.limits;
    auto submit = Command(wire::Method::RequestSubmit);
    submit.promptIds.assign(65536, 5);
    submit.promptIds.back() = 3;
    submit.generation.maxNewTokens = wire::kExtendedMaxGeneratedTokens;
    submit.prefillChunkSize = wire::kExtendedMaxPrefillChunkSize;
    Success(wire::make_command(submit, frame, error, negotiated), error);
    Expect(frame.attachment.size() == submit.promptIds.size() * sizeof(int32_t),
           "Long attachment was truncated");
    wire::Command recovered;
    Success(wire::parse_command(frame, recovered, error, negotiated), error);
    Expect(recovered.promptIds == submit.promptIds && recovered.prefillChunkSize == wire::kExtendedMaxPrefillChunkSize,
           "Long attachment changed in transit");
    Expect(!wire::parse_command(frame, recovered, error), "Default connection accepted a long attachment");
    // One token beyond the attachment ceiling still fails on the qualified pipe.
    auto beyond = submit;
    beyond.promptIds.assign(wire::kExtendedMaxPromptTokens + 1, 1);
    Expect(!wire::make_command(beyond, frame, error, negotiated), "Attachment exceeded its negotiated ceiling");
}

void TestStrictCommandPayloads() {
    const Frame submit = Make(Command(wire::Method::RequestSubmit));
    std::vector<Frame> invalid;
    auto bad = submit; bad.header.payload_json.insert(bad.header.payload_json.size() - 1, ",\"unknown\":1"); invalid.push_back(bad);
    bad = submit; Replace(bad.header.payload_json, "\"generation\":{", "\"generation\":{\"topK\":0,"); invalid.push_back(bad);
    bad = submit; Replace(bad.header.payload_json, "\"generation\":{", "\"generation\":{\"\\u0074opK\":0,"); invalid.push_back(bad);
    bad = submit; Replace(bad.header.payload_json, "\"generation\":{", "\"generation\":{\"thinkingBudgetTokens\":5,"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "temperature", "true"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "temperature", "0"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "temperature", "1e309"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "temperature", "1e-300"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "topP", "0"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "topK", "-1"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "topK", "2147483648"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "samplingSeed", "42.0"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "repetitionPenalty", "0"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "maxNewTokens", "0"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "maxNewTokens", "1025"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "prefillChunkSize", "513"); invalid.push_back(bad);
    bad = submit; NumberField(bad.header.payload_json, "promptTokenCount", "18446744073709551615"); invalid.push_back(bad);
    bad = submit; Replace(bad.header.payload_json, "\"i32le\"", "\"native_int\""); invalid.push_back(bad);
    bad = submit; bad.attachment.push_back(std::byte{0}); invalid.push_back(bad);
    bad = submit; bad.header.payload_json.insert(bad.header.payload_json.size() - 1, std::string(",\"e\\u0070och\":\"") + Epoch + "\""); invalid.push_back(bad);
    for (const auto& frame : invalid) RejectCommand(frame);

    bad = Make(Command(wire::Method::WorkerConfigure));
    Replace(bad.header.payload_json, "\"limits\":{", "\"limits\":{\"maxSessions\":1,");
    RejectCommand(bad);
    bad = Make(Command(wire::Method::WorkerQuery));
    bad.attachment = {std::byte{0}};
    RejectCommand(bad);
    bad = Make(Command(wire::Method::ModelLoad));
    Replace(bad.header.payload_json, "\"qwen3_nf4\"", "\"future_nf4\"");
    RejectCommand(bad);
    bad = Make(Command(wire::Method::ModelLoad));
    Replace(bad.header.payload_json, "\"bf16\"", "\"fp8\"");
    RejectCommand(bad);

    wire::ValidationError error;
    Frame unchanged;
    unchanged.header.request_id = 999;
    auto invalidInput = Command(wire::Method::RequestSubmit);
    invalidInput.generation.temperature = (std::numeric_limits<double>::quiet_NaN)();
    Expect(!wire::make_command(invalidInput, unchanged, error) && unchanged.header.request_id == 999, "NaN input was encoded or changed output");
    invalidInput = Command(wire::Method::RequestSubmit);
    invalidInput.promptIds.clear();
    Expect(!wire::make_command(invalidInput, unchanged, error), "Empty prompt was accepted");
    invalidInput = Command(wire::Method::RequestSubmit);
    invalidInput.stopTokenIds.resize(65);
    Expect(!wire::make_command(invalidInput, unchanged, error), "Stop token count limit was ignored");
}

wire::Response Result(wire::Method method) {
    wire::Response response;
    response.method = method;
    response.rpcId = 77;
    response.epoch = Epoch;
    response.worker.domainStatus = wire::DomainStatus::Ready;
    response.worker.accepting = true;
    response.capabilities = wire::default_capabilities();
    response.model = {3, 1000, 512, 1024, {"qwen3_nf4_bf16_kv"}, std::nullopt, std::nullopt};
    response.session = {7, 3, 512, 1024, false, uint32_t{0}};
    response.cancelRequested = true;
    response.summary.status = wire::RequestStatus::Decode;
    response.request.summary.status = wire::RequestStatus::Decode;
    response.request.summary.promptTokensProcessed = 3;
    response.request.summary.generatedTokens = 2;
    response.request.bufferedTokens = 1;
    response.request.lastSentSequence = 1;
    response.acknowledgedSequence = 3;
    if (method == wire::Method::WorkerShutdown) {
        response.worker.domainStatus = wire::DomainStatus::Closed;
        response.lastEventOrdinal = 16;
    }
    return response;
}

void TestDecodeBatchingConfiguration() {
    wire::ValidationError error;
    auto command = Command(wire::Method::WorkerConfigure);
    const auto ordinary = Make(command);
    wire::Command parsed;
    Success(wire::parse_command(ordinary, parsed, error), error);
    Expect(parsed.maxDecodeBatchSize == 1 &&
           ordinary.header.payload_json.find("max_decode_batch_size") == std::string::npos,
           "Default configure changed the legacy payload");
    command.requiredCapabilities.emplace_back("continuous_batching_v1");
    for (uint32_t size = 1; size <= 4; ++size) {
        command.maxDecodeBatchSize = size;
        const auto frame = Make(command);
        Success(wire::parse_command(frame, parsed, error), error);
        Expect(parsed.maxDecodeBatchSize == size, "Decode batch bound changed in transit");
    }
    Frame frame;
    for (uint32_t size : {uint32_t{0}, uint32_t{5}, (std::numeric_limits<uint32_t>::max)()}) {
        command.maxDecodeBatchSize = size;
        Expect(!wire::make_command(command, frame, error) && error.code == wire::ErrorCode::InvalidArgument,
               "Out-of-range decode batch bound was encoded");
    }
    command.maxDecodeBatchSize = 3;
    command.limits.maxActiveRequests = 2;
    Expect(!wire::make_command(command, frame, error), "Decode batch bound exceeded active admission");
    command.maxDecodeBatchSize = 2;
    Success(wire::make_command(command, frame, error), error);
    command.requiredCapabilities = wire::default_capabilities();
    Expect(!wire::make_command(command, frame, error) && error.code == wire::ErrorCode::UnsupportedCapability,
           "Decode batching was enabled without a required capability");
    command.requiredCapabilities.emplace_back("continuous_batching_v1");
    const auto valid = Make(command);
    for (const char* value : {"0", "3", "5", "-1", "1.5", "true", "null", "\"2\"", "4294967296"}) {
        auto bad = valid;
        NumberField(bad.header.payload_json, "max_decode_batch_size", value);
        parsed.maxDecodeBatchSize = 99;
        Expect(!wire::parse_command(bad, parsed, error) && parsed.maxDecodeBatchSize == 99,
               "Invalid configure batch field was accepted or partly changed output");
    }
    auto duplicate = valid;
    Replace(duplicate.header.payload_json, "\"max_decode_batch_size\":2",
            "\"max_decode_batch_size\":2,\"max_decode_batch_size\":2");
    RejectCommand(duplicate);
    auto unrelated = Make(Command(wire::Method::WorkerQuery));
    unrelated.header.payload_json.insert(1, "\"max_decode_batch_size\":2,");
    RejectCommand(unrelated);

    auto result = Result(wire::Method::WorkerConfigure);
    Success(wire::make_response(result, frame, error), error);
    wire::Response response;
    Success(wire::parse_response(frame, response, error), error);
    Expect(response.maxDecodeBatchSize == 1 &&
           frame.header.payload_json.find("max_decode_batch_size") == std::string::npos,
           "Default configure response changed its legacy payload");
    result.maxDecodeBatchSize = 2;
    Expect(!wire::make_response(result, frame, error), "Batch response omitted its capability");
    result.capabilities.emplace_back("continuous_batching_v1");
    Success(wire::make_response(result, frame, error), error);
    Success(wire::parse_response(frame, response, error), error);
    Expect(response.maxDecodeBatchSize == 2, "Configure acknowledgement lost its batch bound");
    for (const char* value : {"0", "5", "-1", "true", "null", "\"2\"", "4294967296"}) {
        auto bad = frame;
        NumberField(bad.header.payload_json, "max_decode_batch_size", value);
        response.maxDecodeBatchSize = 99;
        Expect(!wire::parse_response(bad, response, error) && response.maxDecodeBatchSize == 99 &&
               error.code == wire::ErrorCode::ProtocolError,
               "Invalid batch acknowledgement was accepted or partly changed output");
    }
    result.limits.maxActiveRequests = 1;
    Expect(!wire::make_response(result, frame, error), "Batch acknowledgement exceeded selected active limit");
}

void TestResponsesAndHandshake() {
    wire::ValidationError error;
    const wire::Method methods[]{wire::Method::WorkerConfigure, wire::Method::WorkerQuery, wire::Method::ModelLoad,
        wire::Method::SessionCreate, wire::Method::SessionQuery, wire::Method::RequestCancel,
        wire::Method::RequestQuery, wire::Method::RequestAck, wire::Method::HandleRelease, wire::Method::WorkerShutdown,
        wire::Method::SessionReset, wire::Method::SessionTruncate, wire::Method::WorkerSetLogLevel, wire::Method::WorkerMemoryQuery};
    for (const auto method : methods) {
        auto response = Result(method);
        Frame frame;
        Success(wire::make_response(response, frame, error), error);
        wire::Response parsed;
        Success(wire::parse_response(frame, parsed, error), error);
        Expect(parsed.method == method && parsed.rpcId == response.rpcId && parsed.epoch == Epoch, "Result identity changed");
        response.kind = wire::ResponseKind::Error;
        response.errorCode = wire::ErrorCode::InvalidArgument;
        response.message = "invalid input";
        Success(wire::make_response(response, frame, error), error);
        Success(wire::parse_response(frame, parsed, error), error);
        Expect(parsed.errorCode == response.errorCode && parsed.message == response.message, "Error response changed");
    }
    auto busy = Result(wire::Method::SessionQuery);
    busy.session.busy = true;
    busy.session.contextLength.reset();
    Frame frame;
    Success(wire::make_response(busy, frame, error), error);
    busy.session.contextLength = 10;
    Expect(!wire::make_response(busy, frame, error), "Busy session reported an exact length");

    for (const char* backend : {"qwen3_nf4", "qwen3_bf16", "qwen35_nf4", "qwen35_bf16", "qwen4exp_nf4"}) {
        auto result = Result(wire::Method::ModelLoad);
        result.model.capabilities = {std::string(wire::model_capability(backend))};
        Success(wire::make_response(result, frame, error), error);
        wire::Response parsed;
        Success(wire::parse_response(frame, parsed, error), error);
        Expect(parsed.model.capabilities == result.model.capabilities,
               "Model result changed the selected backend capability");
    }

    wire::Hello hello;
    hello.epoch = Epoch;
    hello.buildId = "test-build";
    hello.executable = "C:\\runtime\\AilaWorker.exe";
    hello.runtimeDirectory = "C:\\runtime";
    hello.currentDirectory = "C:\\runtime";
    hello.path = "C:\\runtime;C:\\Windows\\System32";
    hello.capabilities = wire::supported_capabilities();
    Success(wire::make_hello(hello, frame, error), error);
    std::vector<std::byte> bytes;
    Success(wire::encode_frame(frame, bytes, error, wire::bootstrap_bounds()), error);
    Frame received;
    Success(wire::decode_frame(bytes, received, error, wire::bootstrap_bounds()), error);
    wire::Hello parsed;
    Success(wire::parse_hello(received, parsed, error), error);
    Expect(parsed.path == hello.path && parsed.capabilities == hello.capabilities, "Handshake metadata changed");
    auto malformed = received;
    Replace(malformed.header.payload_json, "\"hardLimits\":{", "\"hardLimits\":{\"unknown\":1,");
    Expect(!wire::parse_hello(malformed, parsed, error), "Unknown hard limit accepted");
    hello.supportedProtocols = {1, 2};
    Expect(!wire::make_hello(hello, frame, error), "v2 launch mode advertised a live protocol switch");
}

void TestWorkerLogControl() {
    wire::ValidationError error;
    for (uint32_t level = 0; level <= 3; ++level) {
        auto command = Command(wire::Method::WorkerSetLogLevel);
        command.logLevel = level;
        wire::Command parsed;
        Success(wire::parse_command(Make(command), parsed, error), error);
        Expect(parsed.logLevel == level, "Log control level changed");
        auto response = Result(wire::Method::WorkerSetLogLevel);
        response.logLevel = level;
        Frame frame;
        Success(wire::make_response(response, frame, error), error);
        wire::Response decoded;
        Success(wire::parse_response(frame, decoded, error), error);
        Expect(decoded.logLevel == level, "Log control response changed");
    }
    for (const char* value : {"-1", "4", "1.5", "null", "true", "4294967296"}) {
        auto frame = Make(Command(wire::Method::WorkerSetLogLevel));
        NumberField(frame.header.payload_json, "level", value);
        RejectCommand(frame);
    }
    auto missing = Make(Command(wire::Method::WorkerSetLogLevel));
    Replace(missing.header.payload_json, ",\"level\":1", "");
    RejectCommand(missing);
    auto response = Result(wire::Method::WorkerSetLogLevel);
    response.logLevel = 4;
    Frame output;
    Expect(!wire::make_response(response, output, error), "Invalid applied log level accepted");
}

void TestAcceptedAndRejected() {
    wire::ValidationError error;
    auto accepted = Final();
    accepted.kind = wire::ResponseKind::Accepted;
    accepted.phase = wire::SubmissionPhase::Accepted;
    Frame frame;
    Success(wire::make_response(accepted, frame, error), error);
    wire::Response parsed;
    Success(wire::parse_response(frame, parsed, error), error);
    Expect(parsed.phase == wire::SubmissionPhase::Accepted && parsed.identity.inferenceId == 21, "Accepted response changed");
    auto bad = frame;
    NumberField(bad.header.payload_json, "inferenceId", "22");
    Expect(!wire::parse_response(bad, parsed, error), "Accepted identity/header mismatch accepted");
    bad = frame;
    bad.header.kind = "result";
    Expect(!wire::parse_response(bad, parsed, error), "Accepted phase with result kind accepted");

    auto rejected = Final();
    rejected.kind = wire::ResponseKind::Error;
    rejected.phase = wire::SubmissionPhase::Rejected;
    rejected.errorCode = wire::ErrorCode::Busy;
    rejected.message = "Session is busy";
    Success(wire::make_response(rejected, frame, error), error);
    Success(wire::parse_response(frame, parsed, error), error);
    Expect(parsed.phase == wire::SubmissionPhase::Rejected && parsed.identity.inferenceId == rejected.rpcId, "Rejected submit mapping lost");
    NumberField(frame.header.payload_json, "eventCount", "1");
    Expect(!wire::parse_response(frame, parsed, error), "Rejected request promised a stream event");
}

void TestTerminalAndFinalAgreement() {
    wire::ValidationError error;
    Frame finalFrame;
    Frame terminalFrame;
    Success(wire::make_response(Final(), finalFrame, error), error);
    Success(wire::make_event(Terminal(), terminalFrame, error), error);
    wire::Response final;
    wire::Event terminal;
    // Final first is allowed: the connection retains it until the other pipe arrives.
    Success(wire::parse_response(finalFrame, final, error), error);
    Success(wire::parse_event(terminalFrame, terminal, error), error);
    Success(wire::match_terminal_final(terminal, final, error), error);
    auto mismatch = final;
    mismatch.identity.modelId = 4;
    Expect(!wire::match_terminal_final(terminal, mismatch, error), "Cross-model stream corruption accepted");
    mismatch = final; mismatch.summary.promptTokensProcessed = 2;
    Expect(!wire::match_terminal_final(terminal, mismatch, error), "Terminal/final progress mismatch accepted");
    mismatch = final; mismatch.epoch[0] = 'f';
    Expect(!wire::match_terminal_final(terminal, mismatch, error), "Old epoch final accepted");
    mismatch = final; mismatch.kind = wire::ResponseKind::Error;
    Expect(!wire::match_terminal_final(terminal, mismatch, error), "Completed status with error kind accepted");
    auto wrongTerminal = terminal; wrongTerminal.sequence = 4;
    Expect(!wire::match_terminal_final(wrongTerminal, final, error), "Missing terminal sequence accepted");
    wrongTerminal = terminal; wrongTerminal.kind = wire::EventKind::Token;
    Expect(!wire::match_terminal_final(wrongTerminal, final, error), "Token was accepted as terminal");
    NumberField(terminalFrame.header.payload_json, "eventCount", "6");
    Expect(!wire::parse_event(terminalFrame, terminal, error), "Inconsistent terminal count accepted");
}

void TestEveryTerminalReasonAndEscaping() {
    wire::ValidationError error;
    std::vector<wire::Summary> summaries;
    summaries.push_back(CompleteSummary());
    auto summary = CompleteSummary(); summary.endReason = wire::EndReason::StopToken; summaries.push_back(summary);
    summary = CompleteSummary(); summary.status = wire::RequestStatus::Cancelled; summary.endReason = wire::EndReason::Cancelled; summaries.push_back(summary);
    summary.endReason = wire::EndReason::OutputBackpressure; summary.errorCode = wire::ErrorCode::ResourceLimit; summary.message = "buffer full"; summaries.push_back(summary);
    summary.endReason = wire::EndReason::SchedulerStopped; summary.errorCode = wire::ErrorCode::SchedulerStopped; summary.message = "shutdown"; summaries.push_back(summary);
    summary.status = wire::RequestStatus::Failed; summary.endReason = wire::EndReason::RuntimeFault; summary.errorCode = wire::ErrorCode::RuntimeFault; summary.message = "device failed"; summaries.push_back(summary);
    summary.endReason = wire::EndReason::Failed; summary.errorCode = wire::ErrorCode::RequestFailed; summary.message = "request failed"; summaries.push_back(summary);
    for (const auto& value : summaries) {
        Frame frame;
        Success(wire::make_event(Terminal(value), frame, error), error);
        wire::Event event;
        Success(wire::parse_event(frame, event, error), error);
        Frame response;
        Success(wire::make_response(Final(value), response, error), error);
        wire::Response parsed;
        Success(wire::parse_response(response, parsed, error), error);
        Success(wire::match_terminal_final(event, parsed, error), error);
    }
    summary = summaries.back();
    summary.message.assign(1024, '\0');
    Frame escaped;
    Success(wire::make_event(Terminal(summary), escaped, error), error);
    std::vector<std::byte> bytes;
    Success(wire::encode_frame(escaped, bytes, error, wire::frame_bounds(wire::Channel::Event)), error);
    Expect(bytes.size() <= 8192, "Worst-case JSON error escaping exceeded the reserved terminal size");
    wire::Event parsed;
    Success(wire::parse_event(escaped, parsed, error), error);
    Expect(parsed.summary.message == summary.message, "Control-character error message changed");
    summary.message.push_back('\0');
    Expect(!wire::make_event(Terminal(summary), escaped, error), "Error text exceeded 1024 raw bytes");
    summary.message = std::string("\xc0\xaf", 2);
    Expect(!wire::make_event(Terminal(summary), escaped, error), "Malformed UTF-8 error message was serialized");
    summary = CompleteSummary(); summary.errorCode = wire::ErrorCode::RuntimeFault;
    Expect(!wire::validate_summary(summary, error), "Successful completion contained a runtime error");
}

void TestTokenLogDomainAndQuery() {
    wire::ValidationError error;
    wire::Event token;
    token.epoch = Epoch;
    token.identity = {21, 3, 7};
    token.eventOrdinal = 5;
    token.sequence = 1;
    token.tokenId = 42;
    token.summary.status = wire::RequestStatus::Decode;
    token.summary.promptTokensProcessed = 3;
    token.summary.generatedTokens = 1;
    Frame frame;
    Success(wire::make_event(token, frame, error), error);
    wire::Event parsed;
    Success(wire::parse_event(frame, parsed, error), error);
    Expect(parsed.tokenId == 42 && parsed.sequence == 1, "Token event changed");
    auto malformed = frame;
    NumberField(malformed.header.payload_json, "generatedTokens", "2");
    Expect(!wire::parse_event(malformed, parsed, error), "Token used a later snapshot's total instead of its own sequence");
    malformed = frame;
    malformed.header.payload_json.insert(malformed.header.payload_json.size() - 1, ",\"eventCount\":2");
    Expect(!wire::parse_event(malformed, parsed, error), "Token event contained terminal metadata");

    wire::Event log;
    log.kind = wire::EventKind::Log;
    log.epoch = Epoch;
    log.eventOrdinal = 6;
    log.logLevel = 1;
    log.message = "ready\n\"quoted\"\\text";
    Success(wire::make_event(log, frame, error), error);
    Expect(frame.header.request_id == 0, "Log consumed a request event identity");
    Success(wire::parse_event(frame, parsed, error), error);
    Expect(parsed.message == log.message, "Log escaping changed text");
    log.kind = wire::EventKind::DomainFault;
    log.errorCode = wire::ErrorCode::RuntimeFault;
    Success(wire::make_event(log, frame, error), error);
    log.errorCode = wire::ErrorCode::InvalidArgument;
    Expect(!wire::make_event(log, frame, error), "Local argument failure became a domain fault event");

    auto query = Result(wire::Method::RequestQuery);
    query.request.summary = CompleteSummary();
    query.request.completionReady = true;
    query.request.bufferedTokens = 0;
    query.request.lastSentSequence = 5;
    query.request.lastAcknowledgedSequence = 4;
    Success(wire::make_response(query, frame, error), error);
    wire::Response response;
    Success(wire::parse_response(frame, response, error), error);
    Expect(response.request.summary.eventCount == 5 && response.request.completionReady, "Completed unread query lost its terminal metadata");
    query.request.lastAcknowledgedSequence = 6;
    Expect(!wire::make_response(query, frame, error), "Query acknowledged events not sent");
}

void TestThinkingBudgetExtension() {
    auto command = Command(wire::Method::RequestSubmit);
    auto plain = Make(command);
    Expect(plain.header.payload_json.find("thinkingBudget") == std::string::npos,
           "Default submit changed its old-peer schema");
    command.thinkingBudget = wire::ThinkingBudgetOptions{2, 10, 11, true, {11, 3}};
    const auto frame = Make(command);
    wire::Command parsed;
    wire::ValidationError error;
    Success(wire::parse_command(frame, parsed, error), error);
    Expect(parsed.thinkingBudget && parsed.thinkingBudget->maxTokens == 2 &&
               parsed.thinkingBudget->openTokenId == 10 && parsed.thinkingBudget->closeTokenId == 11 &&
               parsed.thinkingBudget->promptOpensThink && parsed.thinkingBudget->closeTokenIds == std::vector<int32_t>({11, 3}),
           "Thinking token metadata changed in transit");
    for (const char* number : {"-1", "1.5", "4294967296", "true", "null"}) {
        auto bad = frame;
        NumberField(bad.header.payload_json, "maxTokens", number);
        RejectCommand(bad);
    }
    for (const auto& edit : std::vector<std::pair<std::string, std::string>>{
             {"\"openTokenId\":10", "\"openTokenId\":2147483648"},
             {"\"closeTokenId\":11", "\"closeTokenId\":10"},
             {"\"promptOpensThink\":true", "\"promptOpensThink\":1"},
             {"\"closeTokenIds\":[11,3]", "\"closeTokenIds\":[]"},
             {"\"closeTokenIds\":[11,3]", "\"closeTokenIds\":[3,11]"},
             {"\"closeTokenIds\":[11,3]", "\"closeTokenIds\":[11,10]"},
             {"\"closeTokenIds\":[11,3]", "\"closeTokenIds\":[11,9]"},
             {"\"closeTokenIds\":[11,3]", "\"closeTokenIds\":[11,-1]"},
             {"\"maxTokens\":2", "\"maxTokens\":2,\"maxTokens\":1"},
             {"\"maxTokens\":2", "\"maxTokens\":2,\"extra\":true"}}) {
        auto bad = frame;
        Replace(bad.header.payload_json, edit.first, edit.second);
        RejectCommand(bad);
    }
    command.thinkingBudget->closeTokenIds.resize(17, 3);
    Expect(!wire::make_command(command, plain, error), "Unbounded thinking close sequence was encoded");
    const auto defaults = wire::default_capabilities(), supported = wire::supported_capabilities();
    Expect(std::find(defaults.begin(), defaults.end(), "thinking_budget_v1") == defaults.end() &&
               std::find(supported.begin(), supported.end(), "thinking_budget_v1") != supported.end(),
           "Thinking capability changed required defaults or was not offered");
}

void TestSessionContextExtension() {
    const auto defaults = wire::default_capabilities(), supported = wire::supported_capabilities();
    Expect(std::find(defaults.begin(), defaults.end(), "session_context_v1") == defaults.end() &&
           std::find(supported.begin(), supported.end(), "session_context_v1") != supported.end(),
           "Context capability changed required defaults or was not offered");
    auto command = Command(wire::Method::SessionTruncate);
    command.contextLength = 129;
    auto frame = Make(command);
    wire::Command parsed;
    wire::ValidationError error;
    Success(wire::parse_command(frame, parsed, error), error);
    Expect(parsed.sessionId == command.sessionId && parsed.contextLength == 129,
           "Truncate identity/target changed in transit");
    for (const char* value : {"-1", "1.5", "2147483648", "4294967296", "true", "null"}) {
        auto bad = frame;
        NumberField(bad.header.payload_json, "contextLength", value);
        RejectCommand(bad);
    }
    for (const char* field : {"\"contextLength\":129,\"contextLength\":129", "\"contextLength\":129,\"extra\":0"}) {
        auto bad = frame;
        Replace(bad.header.payload_json, "\"contextLength\":129", field);
        RejectCommand(bad);
    }
    command.contextLength = UINT32_MAX;
    Expect(!wire::make_command(command, frame, error), "Unrepresentable truncate length was encoded");
    auto reset = Make(Command(wire::Method::SessionReset));
    Replace(reset.header.payload_json, "\"sessionId\":7", "\"sessionId\":7,\"contextLength\":0");
    RejectCommand(reset);
    auto query = Make(Command(wire::Method::SessionQuery));
    Expect(query.header.payload_json == Make(Command(wire::Method::SessionReset)).header.payload_json,
           "Reset changed the identity-only payload shape");
    for (const auto method : {wire::Method::SessionReset, wire::Method::SessionTruncate}) {
        auto response = Result(method);
        Success(wire::make_response(response, frame, error), error);
        wire::Response received;
        Success(wire::parse_response(frame, received, error), error);
        Expect(received.session.contextLength == 0 && !received.session.busy, "Completed mutation lost actual length");
        auto bad = frame;
        NumberField(bad.header.payload_json, "contextLength", "null");
        Expect(!wire::parse_response(bad, received, error), "Completed mutation allowed unknown length");
        response.session.busy = true;
        response.session.contextLength.reset();
        Expect(!wire::make_response(response, frame, error), "Completed mutation claimed Busy");
        response.session.busy = false;
        response.session.contextLength = 5;
        if (method == wire::Method::SessionReset)
            Expect(!wire::make_response(response, frame, error), "Reset returned a nonzero length");
        else Success(wire::make_response(response, frame, error), error);
    }
}

void TestAllocationLimitsExtension() {
    auto command = Command(wire::Method::ModelLoad);
    Expect(Make(command).header.payload_json.find("allocationLimits") == std::string::npos,
           "Legacy load schema acquired an unrequested extension");
    command.allocationLimits = wire::AllocationLimits{1234567890123ULL, 4096, 20201472};
    auto frame = Make(command);
    wire::Command parsed;
    wire::ValidationError error;
    Success(wire::parse_command(frame, parsed, error), error);
    Expect(parsed.allocationLimits && *parsed.allocationLimits == *command.allocationLimits,
           "Allocation byte limits did not survive a round trip");
    for (const char* invalid : {"-1", "1.5", "null", "18446744073709551616"}) {
        auto bad = frame;
        NumberField(bad.header.payload_json, "maxDeviceBytes", invalid);
        RejectCommand(bad);
    }
    auto bad = frame;
    Replace(bad.header.payload_json, "\"maxPinnedHostBytes\":4096", "\"maxPinnedHostBytes\":4096,\"maxPinnedHostBytes\":4096");
    RejectCommand(bad);
    bad = frame;
    Replace(bad.header.payload_json, "\"maxPinnedHostBytes\":4096", "\"unknownBudget\":4096");
    RejectCommand(bad);

    auto result = Result(wire::Method::ModelLoad);
    result.model.capabilities.emplace_back("allocation_limits_v1");
    result.model.memory = wire::ModelMemoryInfo{*command.allocationLimits, 8192, 1024};
    Success(wire::make_response(result, frame, error), error);
    wire::Response received;
    Success(wire::parse_response(frame, received, error), error);
    Expect(received.model.memory && received.model.memory->limits == *command.allocationLimits &&
           received.model.memory->residentDeviceBytes == 8192 && received.model.memory->sessionHostReservationBytes == 1024,
           "Model allocation acknowledgement lost its accounting");
    result.model.memory->limits.maxDeviceBytes = 8191;
    Expect(!wire::make_response(result, frame, error), "Over-budget model residency was accepted");
}

void TestRuntimeMemory() {
    auto command = Make(Command(wire::Method::WorkerMemoryQuery));
    Expect(command.header.payload_json == std::string("{\"epoch\":\"") + Epoch + "\"}",
           "Memory observation acquired mutation fields");
    auto badCommand = command;
    Replace(badCommand.header.payload_json, "}", ",\"synchronize\":true}");
    RejectCommand(badCommand);
    wire::ValidationError error;
    wire::Response parsed;
    Frame frame;
    auto result = Result(wire::Method::WorkerMemoryQuery);
    for (const auto state : {wire::RuntimeMemoryState::Uninitialized, wire::RuntimeMemoryState::Busy}) {
        result.runtimeMemory = {state, std::nullopt};
        Success(wire::make_response(result, frame, error), error);
        Success(wire::parse_response(frame, parsed, error), error);
        Expect(parsed.runtimeMemory.state == state && !parsed.runtimeMemory.usage, "Unknown usage became zero usage");
        Replace(frame.header.payload_json, "\"memory\":null", "\"memory\":{}");
        Expect(!wire::parse_response(frame, parsed, error), "Unavailable state accepted memory payload");
    }
    const wire::RuntimeMemoryUsage usage{4096, (uint64_t{1} << 53) + 1, 16, 128, 4, 1, 8192, 64};
    result.runtimeMemory = {wire::RuntimeMemoryState::Ready, usage};
    Success(wire::make_response(result, frame, error), error);
    Success(wire::parse_response(frame, parsed, error), error);
    Expect(parsed.runtimeMemory.usage && parsed.runtimeMemory.usage->peakDeviceBytes == usage.peakDeviceBytes &&
           parsed.runtimeMemory.usage->deviceBytes == 4096 && parsed.runtimeMemory.usage->pinnedHostBytes == 16,
           "Memory bytes lost precision or identity");
    const auto good = frame;
    for (const char* key : {"deviceBytes", "peakDeviceBytes", "pinnedHostBytes", "peakPinnedHostBytes",
                            "deviceAllocations", "pinnedHostAllocations", "deviceLimitBytes", "pinnedHostLimitBytes"}) {
        for (const char* invalid : {"-1", "1.5", "true", "null", "18446744073709551616"}) {
            auto bad = good;
            NumberField(bad.header.payload_json, key, invalid);
            parsed.rpcId = 999;
            Expect(!wire::parse_response(bad, parsed, error) && parsed.rpcId == 999,
                   "Invalid memory count was accepted or changed parse output");
        }
    }
    for (int invalid = 0; invalid != 8; ++invalid) {
        auto bad = good;
        if (invalid == 0) NumberField(bad.header.payload_json, "deviceBytes", "8193");
        if (invalid == 1) NumberField(bad.header.payload_json, "peakDeviceBytes", "4095");
        if (invalid == 2) NumberField(bad.header.payload_json, "deviceAllocations", "0");
        if (invalid == 3) NumberField(bad.header.payload_json, "pinnedHostAllocations", "17");
        if (invalid == 4) NumberField(bad.header.payload_json, "pinnedHostLimitBytes", "15");
        if (invalid == 5) Replace(bad.header.payload_json, "\"state\":\"ready\"", "\"state\":\"cached\"");
        if (invalid == 6) Replace(bad.header.payload_json, "\"deviceBytes\":4096", "\"deviceBytes\":4096,\"extra\":0");
        if (invalid == 7) Replace(bad.header.payload_json, "\"deviceBytes\":4096", "\"deviceBytes\":4096,\"deviceBytes\":4096");
        Expect(!wire::parse_response(bad, parsed, error), "Inconsistent memory observation was accepted");
    }
    result.runtimeMemory.usage = wire::RuntimeMemoryUsage{0, 4096, 0, 128, 0, 0, 1, 1};
    Success(wire::make_response(result, frame, error), error); // Peak may exceed a later lower limit.
    result.runtimeMemory.state = wire::RuntimeMemoryState::Busy;
    Expect(!wire::make_response(result, frame, error), "Busy response published an old snapshot");
}

void TestVisionChatExtension() {
    wire::ValidationError error;
    const auto caps = wire::supported_capabilities();
    Expect(std::find(caps.begin(), caps.end(), "vision_chat_v1") != caps.end(),
           "supported_capabilities must advertise vision_chat_v1");
    Expect(std::find(caps.begin(), caps.end(), "vision_images_16_v1") != caps.end(),
           "supported_capabilities must advertise vision_images_16_v1");
    Expect(std::find(caps.begin(), caps.end(), wire::kVisionInlineBytesCapability) != caps.end(),
           "supported_capabilities must advertise vision_inline_bytes_v1");

    // session.vision_encode command round-trip
    auto encCmd = Command(wire::Method::SessionVisionEncode);
    encCmd.sessionId = 7;
    encCmd.imagePaths = {"C:/tmp/a.jpg", "C:/tmp/b.png"};
    Frame encFrame;
    Success(wire::make_command(encCmd, encFrame, error), error);
    wire::Command encParsed;
    Success(wire::parse_command(encFrame, encParsed, error), error);
    Expect(encParsed.sessionId == 7 && encParsed.imagePaths == encCmd.imagePaths,
           "session.vision_encode command fields changed");

    // Accept up to kMaxVisionImages (16), reject empty or kMaxVisionImages + 1 (17)
    encCmd.imagePaths.assign(wire::kMaxVisionImages, "C:/tmp/a.jpg");
    Success(wire::make_command(encCmd, encFrame, error), error);
    Success(wire::parse_command(encFrame, encParsed, error), error);
    Expect(encParsed.imagePaths.size() == wire::kMaxVisionImages, "16 imagePaths round-trip mismatch");

    encCmd.imagePaths.clear();
    Expect(!wire::make_command(encCmd, encFrame, error), "Empty imagePaths accepted");
    encCmd.imagePaths.assign(wire::kMaxVisionImages + 1, "C:/tmp/a.jpg");
    Expect(!wire::make_command(encCmd, encFrame, error), "kMaxVisionImages + 1 imagePaths accepted");

    // session.vision_encode inline binary attachment round-trip
    {
        auto inlineCmd = Command(wire::Method::SessionVisionEncode);
        inlineCmd.sessionId = 7;
        const std::string imgA = "\x89PNG\r\n\x1a\nfakeA";
        const std::string imgB = "\xff\xd8\xff\xe0fakeB123";
        inlineCmd.imageByteLengths = {
            static_cast<uint32_t>(imgA.size()),
            static_cast<uint32_t>(imgB.size()),
        };
        inlineCmd.imageBytes.resize(imgA.size() + imgB.size());
        std::memcpy(inlineCmd.imageBytes.data(), imgA.data(), imgA.size());
        std::memcpy(inlineCmd.imageBytes.data() + imgA.size(), imgB.data(), imgB.size());
        Frame inlineFrame;
        Success(wire::make_command(inlineCmd, inlineFrame, error), error);
        Expect(inlineFrame.attachment == inlineCmd.imageBytes,
               "session.vision_encode inline attachment bytes mismatch");
        wire::Command inlineParsed;
        Success(wire::parse_command(inlineFrame, inlineParsed, error), error);
        Expect(inlineParsed.sessionId == 7 &&
               inlineParsed.imagePaths.empty() &&
               inlineParsed.imageByteLengths == inlineCmd.imageByteLengths &&
               inlineParsed.imageBytes == inlineCmd.imageBytes,
               "session.vision_encode inline command fields changed");

        // Reject both imagePaths and imageByteLengths set simultaneously
        auto bothCmd = inlineCmd;
        bothCmd.imagePaths = {"C:/tmp/a.jpg"};
        Expect(!wire::make_command(bothCmd, inlineFrame, error),
               "Both imagePaths and imageByteLengths accepted");

        // Reject zero-length entry
        auto zeroLenCmd = inlineCmd;
        zeroLenCmd.imageByteLengths = {static_cast<uint32_t>(imgA.size()), 0, static_cast<uint32_t>(imgB.size())};
        Expect(!wire::make_command(zeroLenCmd, inlineFrame, error),
               "Zero-length inline image accepted");

        // Reject mismatched imageBytes size vs sum(imageByteLengths)
        auto mismatchCmd = inlineCmd;
        mismatchCmd.imageBytes.pop_back();
        Expect(!wire::make_command(mismatchCmd, inlineFrame, error),
               "Mismatched inline imageBytes size accepted");

        // Reject exceeding maxAttachmentBytes
        auto oversizeCmd = inlineCmd;
        auto tinyLimits = wire::hard_limits();
        tinyLimits.maxAttachmentBytes = 8;
        Expect(!wire::make_command(oversizeCmd, inlineFrame, error, tinyLimits),
               "Oversized inline image payload accepted");

        // Zero-copy validate_command must match make_command on valid & invalid inline payloads.
        Success(wire::validate_command(inlineCmd, error), error);
        Expect(!wire::validate_command(mismatchCmd, error),
               "validate_command accepted mismatched inline imageBytes size");
        Expect(!wire::validate_command(oversizeCmd, error, tinyLimits),
               "validate_command accepted oversized inline image payload");

        // Reject malformed attachment length on parse_command (truncated attachment)
        Success(wire::make_command(inlineCmd, inlineFrame, error), error);
        inlineFrame.attachment.pop_back();
        Expect(!wire::parse_command(inlineFrame, inlineParsed, error),
               "Truncated inline vision attachment accepted on parse");

        // Reject unexpected attachment on legacy imagePaths frame
        auto pathCmd = Command(wire::Method::SessionVisionEncode);
        pathCmd.sessionId = 7;
        pathCmd.imagePaths = {"C:/tmp/a.jpg"};
        Frame pathFrame;
        Success(wire::make_command(pathCmd, pathFrame, error), error);
        pathFrame.attachment.push_back(std::byte{0x42});
        Expect(!wire::parse_command(pathFrame, inlineParsed, error),
               "Unexpected attachment on legacy imagePaths frame accepted");
    }

    // session.vision_encode response round-trip
    auto encRes = Result(wire::Method::SessionVisionEncode);
    encRes.vision.sessionId = 7;
    encRes.vision.imageTokenId = 248056;
    encRes.vision.segments = {{64, 1, 8, 8}, {32, 1, 4, 8}};
    Frame encResFrame;
    Success(wire::make_response(encRes, encResFrame, error), error);
    wire::Response encResParsed;
    Success(wire::parse_response(encResFrame, encResParsed, error), error);
    Expect(encResParsed.vision.sessionId == 7 && encResParsed.vision.imageTokenId == 248056 &&
           encResParsed.vision.segments.size() == 2 &&
           encResParsed.vision.segments[0].tokenCount == 64 &&
           encResParsed.vision.segments[1].gridH == 4,
           "session.vision_encode response changed");

    // Accept kMaxVisionImages (16) segments and reject kMaxVisionImages + 1 (17)
    encRes.vision.segments.assign(wire::kMaxVisionImages, {16, 1, 4, 4});
    Success(wire::make_response(encRes, encResFrame, error), error);
    Success(wire::parse_response(encResFrame, encResParsed, error), error);
    Expect(encResParsed.vision.segments.size() == wire::kMaxVisionImages, "16 vision segments round-trip mismatch");

    encRes.vision.segments.assign(wire::kMaxVisionImages + 1, {16, 1, 4, 4});
    Expect(!wire::make_response(encRes, encResFrame, error), "kMaxVisionImages + 1 vision segments accepted");

    // Reject mismatched tokenCount != gridT * gridH * gridW
    encRes.vision.segments = {{63, 1, 8, 8}};
    Expect(!wire::make_response(encRes, encResFrame, error), "Mismatched vision grid accepted");

    // session.vision_apply command & response round-trip
    auto applyCmd = Command(wire::Method::SessionVisionApply);
    applyCmd.sessionId = 7;
    applyCmd.promptIds = {1, 248056, 248056, 2};
    Frame applyFrame;
    Success(wire::make_command(applyCmd, applyFrame, error), error);
    Expect(applyFrame.attachment.size() == 4 * sizeof(int32_t), "session.vision_apply missing token attachment");
    wire::Command applyParsed;
    Success(wire::parse_command(applyFrame, applyParsed, error), error);
    Expect(applyParsed.sessionId == 7 && applyParsed.promptIds == applyCmd.promptIds,
           "session.vision_apply command changed");

    auto applyRes = Result(wire::Method::SessionVisionApply);
    applyRes.session = {7, 3, 4096, 1024, false, 0};
    Frame applyResFrame;
    Success(wire::make_response(applyRes, applyResFrame, error), error);
    wire::Response applyResParsed;
    Success(wire::parse_response(applyResFrame, applyResParsed, error), error);
    Expect(applyResParsed.session.sessionId == 7 && applyResParsed.session.contextLength == 0 &&
           !applyResParsed.session.busy, "session.vision_apply response changed");
    applyRes.session.contextLength = 1;
    Expect(!wire::make_response(applyRes, applyResFrame, error), "Nonzero contextLength after vision_apply accepted");
}

void TestToolCallGuardAndStopTokenIdExtension() {
    wire::ValidationError error;
    auto cmd = Command(wire::Method::RequestSubmit);
    cmd.stopTokenIds = {248046, 248044};
    wire::ToolCallGuardOptions guard;
    guard.openTokenId = 248058;
    guard.closeTokenId = 248059;
    guard.thinkOpenTokenId = 248068;
    guard.thinkCloseTokenId = 248069;
    guard.promptOpensThink = true;
    guard.maxToolTokens = 32768;
    cmd.toolCallGuard = guard;

    Frame frame;
    Success(wire::make_command(cmd, frame, error), error);
    wire::Command parsed;
    Success(wire::parse_command(frame, parsed, error), error);
    Expect(parsed.toolCallGuard.has_value() &&
           parsed.toolCallGuard->openTokenId == 248058 &&
           parsed.toolCallGuard->closeTokenId == 248059 &&
           parsed.toolCallGuard->thinkOpenTokenId == 248068 &&
           parsed.toolCallGuard->thinkCloseTokenId == 248069 &&
           parsed.toolCallGuard->promptOpensThink &&
           parsed.toolCallGuard->maxToolTokens == 32768,
           "toolCallGuard did not round-trip intact");

    // Reject guard marker colliding with stopTokenIds.
    cmd.toolCallGuard->closeTokenId = 248046;
    Expect(!wire::make_command(cmd, frame, error), "toolCallGuard marker colliding with stopTokenIds was accepted");

    // Summary stopTokenId round-trip on Terminal + Final Response + match_terminal_final.
    wire::Event terminal;
    terminal.kind = wire::EventKind::Terminal;
    terminal.epoch = Epoch;
    terminal.eventOrdinal = 5;
    terminal.identity = {42, 3, 7};
    terminal.sequence = 3;
    terminal.summary.status = wire::RequestStatus::Completed;
    terminal.summary.endReason = wire::EndReason::StopToken;
    terminal.summary.stopTokenId = 248046;
    terminal.summary.promptTokensProcessed = 4;
    terminal.summary.generatedTokens = 2;
    terminal.summary.eventCount = 3;

    Frame evFrame;
    Success(wire::make_event(terminal, evFrame, error), error);
    wire::Event parsedEv;
    Success(wire::parse_event(evFrame, parsedEv, error), error);
    Expect(parsedEv.summary.stopTokenId == std::optional<int32_t>{248046},
           "Terminal summary stopTokenId lost in transit");

    wire::Response finalRes;
    finalRes.method = wire::Method::RequestSubmit;
    finalRes.rpcId = 42;
    finalRes.epoch = Epoch;
    finalRes.kind = wire::ResponseKind::Result;
    finalRes.phase = wire::SubmissionPhase::Completed;
    finalRes.identity = terminal.identity;
    finalRes.summary = terminal.summary;
    Frame resFrame;
    Success(wire::make_response(finalRes, resFrame, error), error);
    wire::Response parsedRes;
    Success(wire::parse_response(resFrame, parsedRes, error), error);
    Expect(parsedRes.summary.stopTokenId == std::optional<int32_t>{248046},
           "Final response summary stopTokenId lost in transit");
    Success(wire::match_terminal_final(parsedEv, parsedRes, error), error);

    parsedRes.summary.stopTokenId = 248044;
    Expect(!wire::match_terminal_final(parsedEv, parsedRes, error),
           "Disagreeing stopTokenId between terminal and final was accepted");

    // stopTokenId must be rejected on Length completions.
    finalRes.summary.endReason = wire::EndReason::Length;
    Expect(!wire::make_response(finalRes, resFrame, error),
           "stopTokenId was accepted on Length completion");
}

} // namespace


void TestStateTransferExtension() {
    wire::ValidationError error;
    const auto caps = wire::supported_capabilities();
    Expect(std::find(caps.begin(), caps.end(), "session_state_transfer_v1") != caps.end(),
           "supported_capabilities must advertise session_state_transfer_v1");

    auto expCmd = Command(wire::Method::SessionExportState);
    expCmd.sessionId = 11;
    expCmd.transferKey = "aila_pd_test_1";
    Frame frame;
    Success(wire::make_command(expCmd, frame, error), error);
    wire::Command parsedCmd;
    Success(wire::parse_command(frame, parsedCmd, error), error);
    Expect(parsedCmd.sessionId == 11 && parsedCmd.transferKey == "aila_pd_test_1",
           "session.export_state command round-trip mismatch");

    expCmd.transferKey = "../bad/key";
    Expect(!wire::make_command(expCmd, frame, error), "Invalid transferKey accepted");

    auto impCmd = Command(wire::Method::SessionImportState);
    impCmd.sessionId = 12;
    impCmd.transferKey = "aila_pd_test_1";
    impCmd.transferBytes = 4096;
    Success(wire::make_command(impCmd, frame, error), error);
    Success(wire::parse_command(frame, parsedCmd, error), error);
    Expect(parsedCmd.sessionId == 12 && parsedCmd.transferKey == "aila_pd_test_1" &&
           parsedCmd.transferBytes == 4096, "session.import_state command round-trip mismatch");

    impCmd.transferBytes = 0;
    Expect(!wire::make_command(impCmd, frame, error), "Zero transferBytes accepted");

    auto relCmd = Command(wire::Method::SessionReleaseTransfer);
    relCmd.transferKey = "aila_pd_test_1";
    Success(wire::make_command(relCmd, frame, error), error);
    Success(wire::parse_command(frame, parsedCmd, error), error);
    Expect(parsedCmd.transferKey == "aila_pd_test_1", "session.release_transfer round-trip mismatch");

    wire::Response expResp;
    expResp.method = wire::Method::SessionExportState;
    expResp.rpcId = 1;
    expResp.epoch = Epoch;
    expResp.stateTransfer.session = {11, 2, 4096, 65536, false, 128};
    expResp.stateTransfer.transferKey = "aila_pd_test_1";
    expResp.stateTransfer.transferBytes = 4096;
    Success(wire::make_response(expResp, frame, error), error);
    wire::Response parsedResp;
    Success(wire::parse_response(frame, parsedResp, error), error);
    Expect(parsedResp.stateTransfer.session.sessionId == 11 &&
           parsedResp.stateTransfer.session.contextLength == std::optional<uint32_t>{128} &&
           parsedResp.stateTransfer.transferKey == "aila_pd_test_1" &&
           parsedResp.stateTransfer.transferBytes == 4096,
           "session.export_state response round-trip mismatch");

    // SharedMemorySegment create / unmap-preserve / open-readonly / close lifecycle
    const std::string shmKey = "aila_pd_proto_unit_seg";
    auto writerSeg = aila::ipc::SharedMemorySegment::Create(shmKey, 256);
    const char payload[] = "AILA_PD_SHM_OK";
    std::memcpy(writerSeg.Data(), payload, sizeof(payload));
    writerSeg.Unmap();
    Expect(writerSeg.Valid() && !writerSeg.IsMapped(), "Unmap must preserve OS backing handle");
    auto readerSeg = aila::ipc::SharedMemorySegment::OpenReadOnly(shmKey, 256);
    Expect(std::memcmp(readerSeg.Data(), payload, sizeof(payload)) == 0, "SharedMemorySegment content mismatch");
    readerSeg.Close();
    writerSeg.Close();

    // PrefaultPages + OpenReadOnlyFull (reusable SHM pool semantics)
    const std::string poolKey = "aila_pd_pool_unit_seg";
    auto poolWriter = aila::ipc::SharedMemorySegment::Create(poolKey, 65536);
    poolWriter.PrefaultPages();
    std::memcpy(poolWriter.Data(), payload, sizeof(payload));
    auto poolReader = aila::ipc::SharedMemorySegment::OpenReadOnlyFull(poolKey, 256);
    Expect(poolReader.Size() >= 65536, "OpenReadOnlyFull must expose full backing size");
    Expect(std::memcmp(poolReader.Data(), payload, sizeof(payload)) == 0,
           "OpenReadOnlyFull content mismatch");
    poolReader.Close();
    poolWriter.Close();
}

void TestSharedMemoryPrefaultPool() {
#ifdef _WIN32
    const long pid = static_cast<long>(::_getpid());
#else
    const long pid = static_cast<long>(::getpid());
#endif
    constexpr size_t kSegBytes = 16ull << 20; // 16 MiB parallel prefault threshold

    auto readLinuxThreadCount = []() -> int {
#ifdef __linux__
        std::ifstream in("/proc/self/status");
        std::string line;
        while (std::getline(in, line)) {
            if (line.rfind("Threads:", 0) == 0) {
                return std::stoi(line.substr(8));
            }
        }
#endif
        return -1;
    };

    int threadsAfterWarm = -1;
    for (int iter = 0; iter < 4; ++iter) {
        const std::string key = "aila_pd_prefault_pool_" + std::to_string(pid) + "_" + std::to_string(iter);
        auto writer = aila::ipc::SharedMemorySegment::Create(key, kSegBytes);
        writer.PrefaultPages();
        if (iter == 0) {
            // Exercise repeated PrefaultPages on the same segment as well.
            writer.PrefaultPages();
            threadsAfterWarm = readLinuxThreadCount();
        } else if (threadsAfterWarm > 0) {
            const int currentThreads = readLinuxThreadCount();
            Expect(currentThreads <= threadsAfterWarm,
                   "Reusable prefault pool spawned extra threads across repeated >=16 MiB calls (" +
                   std::to_string(currentThreads) + " > " + std::to_string(threadsAfterWarm) + ")");
        }

        const auto* bytes = static_cast<const uint8_t*>(writer.Data());
        Expect(bytes[0] == 0 && bytes[kSegBytes / 2] == 0 && bytes[kSegBytes - 1] == 0,
               "PrefaultPages did not zero-touch start/middle/end pages");

        const uint64_t magic = 0xA11A000000000000ull | static_cast<uint64_t>(iter);
        std::memcpy(writer.Data(), &magic, sizeof(magic));
        std::memcpy(static_cast<uint8_t*>(writer.Data()) + kSegBytes - sizeof(magic), &magic, sizeof(magic));

        auto reader = aila::ipc::SharedMemorySegment::OpenReadOnlyFull(key, kSegBytes);
        Expect(reader.Size() >= kSegBytes, "OpenReadOnlyFull size smaller than 16 MiB");
        uint64_t head = 0, tail = 0;
        std::memcpy(&head, reader.Data(), sizeof(head));
        std::memcpy(&tail, static_cast<const uint8_t*>(reader.Data()) + kSegBytes - sizeof(tail), sizeof(tail));
        Expect(head == magic && tail == magic, "16 MiB prefaulted SHM content mismatch");
        reader.Close();
        writer.Close();

        bool leaked = false;
        try {
            auto probe = aila::ipc::SharedMemorySegment::OpenReadOnlyFull(key, 4096);
            leaked = probe.Valid();
            probe.Close();
        } catch (...) {
            leaked = false;
        }
        Expect(!leaked, "16 MiB SHM segment leaked after Close(): " + key);
    }
}

void TestDirectValidationErrorParityAndTokenBenchmark() {
    wire::ValidationError error;
    const wire::Limits limits = wire::hard_limits();

    // 1. make_event direct validation error parity
    wire::Event token;
    token.kind = wire::EventKind::Token;
    token.epoch = Epoch;
    token.identity = {21, 3, 7};
    token.eventOrdinal = 5;
    token.sequence = 1;
    token.tokenId = 42;
    token.summary.status = wire::RequestStatus::Decode;
    token.summary.promptTokensProcessed = 3;
    token.summary.generatedTokens = 1;

    Frame frame;
    {
        auto bad = token;
        bad.tokenId = -1;
        Expect(!wire::make_event(bad, frame, error, limits) && error.code == wire::ErrorCode::InvalidArgument,
               "Negative tokenId must fail with InvalidArgument");
    }
    {
        auto bad = token;
        bad.epoch = "INVALID";
        Expect(!wire::make_event(bad, frame, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "Invalid event epoch must fail with ProtocolError");
    }
    {
        auto bad = token;
        bad.eventOrdinal = 0;
        Expect(!wire::make_event(bad, frame, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "Zero eventOrdinal must fail with ProtocolError");
    }
    {
        auto bad = token;
        bad.identity.inferenceId = 0;
        Expect(!wire::make_event(bad, frame, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "Zero inferenceId must fail with ProtocolError");
    }
    {
        auto bad = token;
        bad.summary.status = wire::RequestStatus::Completed;
        Expect(!wire::make_event(bad, frame, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "Non-decode token status must fail with ProtocolError");
    }
    {
        auto tight = limits;
        tight.maxTokenFrameBytes = 128;
        Expect(!wire::make_event(token, frame, error, tight) && error.code == wire::ErrorCode::ProtocolError,
               "Token frame exceeding maxTokenFrameBytes must fail with ProtocolError");
    }
    {
        wire::Event logEvent;
        logEvent.kind = wire::EventKind::Log;
        logEvent.epoch = Epoch;
        logEvent.eventOrdinal = 1;
        logEvent.logLevel = -1;
        Expect(!wire::make_event(logEvent, frame, error, limits) && error.code == wire::ErrorCode::InvalidArgument,
               "Negative logLevel must fail with InvalidArgument");
        logEvent.logLevel = 4;
        Expect(!wire::make_event(logEvent, frame, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "Out-of-range logLevel must fail with ProtocolError");
        logEvent.logLevel = 1;
        logEvent.message = std::string("\xc0\xaf", 2);
        Expect(!wire::make_event(logEvent, frame, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "Invalid UTF-8 log message must fail with ProtocolError");
    }
    {
        wire::Event fault;
        fault.kind = wire::EventKind::DomainFault;
        fault.epoch = Epoch;
        fault.eventOrdinal = 1;
        fault.errorCode = wire::ErrorCode::InvalidArgument;
        Expect(!wire::make_event(fault, frame, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "DomainFault with non-RuntimeFault code must fail with ProtocolError");
    }

    // 2. make_command direct validation error parity
    {
        wire::Command cmd;
        cmd.method = wire::Method::RequestSubmit;
        cmd.rpcId = 0;
        cmd.epoch = Epoch;
        cmd.sessionId = 1;
        cmd.promptIds = {1, 2};
        Expect(!wire::make_command(cmd, frame, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "Zero command rpcId must fail with ProtocolError");

        cmd.rpcId = 1;
        cmd.epoch = "not-hex";
        Expect(!wire::make_command(cmd, frame, error, limits) && error.code == wire::ErrorCode::InvalidArgument,
               "Invalid command epoch must fail with InvalidArgument");

        cmd.epoch = Epoch;
        cmd.stopTokenIds = {-5};
        Expect(!wire::make_command(cmd, frame, error, limits) && error.code == wire::ErrorCode::InvalidArgument,
               "Negative stopTokenId must fail with InvalidArgument");

        cmd.stopTokenIds.clear();
        cmd.generation.maxNewTokens = limits.maxGeneratedTokens + 1;
        Expect(!wire::make_command(cmd, frame, error, limits) && error.code == wire::ErrorCode::ResourceLimit,
               "Exceeding maxGeneratedTokens must fail with ResourceLimit");

        wire::Command load;
        load.method = wire::Method::ModelLoad;
        load.rpcId = 2;
        load.epoch = Epoch;
        load.backend = "unknown_backend";
        load.modelDirectory = "models/test";
        Expect(!wire::make_command(load, frame, error, limits) && error.code == wire::ErrorCode::UnsupportedModel,
               "Unsupported backend must fail with UnsupportedModel");
    }

    // 3. make_response and make_hello direct validation error parity
    {
        wire::Response resp;
        resp.method = wire::Method::HandleRelease;
        resp.rpcId = 1;
        resp.epoch = Epoch;
        resp.kind = wire::ResponseKind::Result;
        resp.releaseAccepted = false;
        Expect(!wire::make_response(resp, frame, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "HandleRelease with releaseAccepted=false must fail with ProtocolError");

        wire::Hello hello;
        hello.epoch = Epoch;
        hello.buildId = "";
        hello.executable = "AilaWorker.exe";
        hello.runtimeDirectory = "runtime";
        hello.currentDirectory = "cwd";
        hello.path = "path";
        hello.capabilities = wire::default_capabilities();
        Expect(!wire::make_hello(hello, frame, error) && error.code == wire::ErrorCode::ProtocolError,
               "Empty hello buildId must fail with ProtocolError");
        hello.buildId = "build-1";
        hello.supportedProtocols = {1};
        Expect(!wire::make_hello(hello, frame, error) && error.code == wire::ErrorCode::UnsupportedProtocol,
               "Unsupported protocol in hello must fail with UnsupportedProtocol");
    }

    // 4. Duplicate keys, unknown fields, and invalid UTF-8 on parse_event / decode_frame
    {
        Success(wire::make_event(token, frame, error, limits), error);
        Frame dup = frame;
        Replace(dup.header.payload_json, "\"tokenId\":42", "\"tokenId\":42,\"tokenId\":42");
        wire::Event parsed;
        Expect(!wire::parse_event(dup, parsed, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "Duplicate key in event payload must fail with ProtocolError");

        Frame unknown = frame;
        Replace(unknown.header.payload_json, "}", ",\"extra\":1}");
        Expect(!wire::parse_event(unknown, parsed, error, limits) && error.code == wire::ErrorCode::ProtocolError,
               "Unknown field in event payload must fail with ProtocolError");
    }

    // 5. 10,000 streamed token event round-trip microbenchmark & wire parity check
    const wire::FrameBounds eventBounds = wire::frame_bounds(wire::Channel::Event, limits);
    constexpr int kTokenCount = 10000;
    std::vector<std::byte> encoded;
    Frame decodedFrame;
    wire::Event parsedEvent;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kTokenCount; ++i) {
        token.eventOrdinal = static_cast<uint64_t>(i + 1);
        token.sequence = static_cast<uint64_t>((i % limits.maxGeneratedTokens) + 1);
        token.summary.generatedTokens = token.sequence;
        token.tokenId = i % 32000;
        Success(wire::make_event(token, frame, error, limits), error);
        Success(wire::encode_frame(frame, encoded, error, eventBounds), error);
        Success(wire::decode_frame(encoded, decodedFrame, error, eventBounds), error);
        Success(wire::parse_event(decodedFrame, parsedEvent, error, limits), error);
        Expect(parsedEvent.tokenId == token.tokenId &&
               parsedEvent.sequence == token.sequence &&
               parsedEvent.eventOrdinal == token.eventOrdinal,
               "Streamed token round-trip value mismatch");
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsedUs = std::chrono::duration<double, std::micro>(t1 - t0).count();
    std::cout << "  [bench] 10000 token round-trips: " << (elapsedUs / 1000.0)
              << " ms (" << (elapsedUs / kTokenCount) << " us/tok)\n";
}

void TestEngineTelemetryExtension() {
    wire::ValidationError error;
    const auto defaults = wire::default_capabilities();
    const auto supported = wire::supported_capabilities();
    Expect(std::find(defaults.begin(), defaults.end(), std::string(wire::kEngineTelemetryCapability)) == defaults.end(),
           "default_capabilities must not require optional engine_telemetry_v1");
    Expect(std::find(supported.begin(), supported.end(), std::string(wire::kEngineTelemetryCapability)) != supported.end(),
           "supported_capabilities must advertise engine_telemetry_v1");

    // 1. ModelLoad response without telemetry omits the optional wire object.
    {
        wire::Response legacyResp = Result(wire::Method::ModelLoad);
        Expect(!legacyResp.model.telemetry.has_value(), "Default test response should not set model telemetry");
        Frame frame;
        Success(wire::make_response(legacyResp, frame, error), error);
        Expect(frame.header.payload_json.find("\"telemetry\"") == std::string::npos,
               "ModelLoad response without telemetry changed legacy wire schema");
        wire::Response parsed;
        Success(wire::parse_response(frame, parsed, error), error);
        Expect(!parsed.model.telemetry.has_value(), "Absent model telemetry unexpectedly appeared");
    }

    // 2. ModelLoad response with ModelInfo::telemetry round-trips through frame codec.
    {
        wire::EngineTelemetryMetadata meta;
        meta.workerDeviceLuid = "0x00000000:0x00012345";
        meta.gpuMappings.push_back(wire::EngineTelemetryGpuMapping{0, 0, "0x00000000:0x00012345", true});
        meta.gpuMappings.push_back(wire::EngineTelemetryGpuMapping{1, 1, "0x00000000:0x0006789a", false});
        meta.moeStages.push_back(wire::EngineTelemetryStageExperts{0, 12, 4, 1.5});
        meta.pleHostRam = true;
        meta.pleRamGib = 2.25;
        meta.mtpEnabled = true;
        meta.mtpWidth = 3;
        meta.mtpDraftSlots = 4;
        meta.layers = 32;
        meta.linearLayers = 16;
        meta.dflash2Enabled = true;
        meta.dflash2Quant = "q4_0";
        meta.dflash2BlockSize = 16;
        meta.dflash2CodebooksOnHost = false;
        meta.dflash2DraftVramMb = 128.5;
        meta.dflash2SessionKvMb = 24.0;

        wire::Response resp = Result(wire::Method::ModelLoad);
        resp.model.telemetry = meta;
        Frame frame;
        Success(wire::make_response(resp, frame, error), error);
        std::vector<std::byte> encoded;
        Success(wire::encode_frame(frame, encoded, error), error);
        Frame decoded;
        Success(wire::decode_frame(encoded, decoded, error), error);
        wire::Response parsed;
        Success(wire::parse_response(decoded, parsed, error), error);
        Expect(parsed.model.telemetry.has_value(), "ModelInfo::telemetry was dropped during round-trip");
        const auto& out = *parsed.model.telemetry;
        Expect(out.workerDeviceLuid == meta.workerDeviceLuid &&
                   out.gpuMappings.size() == 2 &&
                   out.gpuMappings[0].l0Index == 0 && out.gpuMappings[0].ppStage == 0 && out.gpuMappings[0].scoped &&
                   out.gpuMappings[1].l0Index == 1 && out.gpuMappings[1].ppStage == 1 && !out.gpuMappings[1].scoped &&
                   out.moeStages.size() == 1 &&
                   out.moeStages[0].stageId == 0 && out.moeStages[0].expertsVram == 12 && out.moeStages[0].expertsRam == 4 &&
                   out.pleHostRam == meta.pleHostRam && out.mtpEnabled == meta.mtpEnabled &&
                   out.mtpWidth == meta.mtpWidth && out.mtpDraftSlots == meta.mtpDraftSlots &&
                   out.layers == meta.layers && out.linearLayers == meta.linearLayers &&
                   out.dflash2Enabled == meta.dflash2Enabled && out.dflash2Quant == meta.dflash2Quant &&
                   out.dflash2BlockSize == meta.dflash2BlockSize &&
                   out.dflash2CodebooksOnHost == meta.dflash2CodebooksOnHost,
               "ModelInfo::telemetry fields changed during wire round-trip");
    }

    // 3. EventKind::Telemetry round-trips cleanly and rejects invalid payloads.
    {
        wire::Event missingPayload;
        missingPayload.kind = wire::EventKind::Telemetry;
        missingPayload.epoch = Epoch;
        missingPayload.eventOrdinal = 1;
        Frame frame;
        Expect(!wire::make_event(missingPayload, frame, error) && error.code == wire::ErrorCode::InvalidArgument,
               "Telemetry event without payload must fail with InvalidArgument");

        wire::Event telemetryEvent;
        telemetryEvent.kind = wire::EventKind::Telemetry;
        telemetryEvent.epoch = Epoch;
        telemetryEvent.eventOrdinal = 42;
        wire::EngineTelemetryEvent payload;
        payload.vramHitRate = 94.5;
        payload.mtpAcceptRate = 71.25;
        payload.mtpAvgWindow = 2.75;
        wire::EngineTelemetryMetadata delta;
        delta.mtpEnabled = true;
        delta.mtpWidth = 4;
        payload.metadata = delta;
        telemetryEvent.telemetry = payload;

        Success(wire::make_event(telemetryEvent, frame, error), error);
        Expect(frame.header.method == "telemetry" && frame.header.request_id == 0,
               "Telemetry event header method or request_id was incorrect");
        std::vector<std::byte> encoded;
        Success(wire::encode_frame(frame, encoded, error), error);
        Frame decoded;
        Success(wire::decode_frame(encoded, decoded, error), error);
        wire::Event parsed;
        Success(wire::parse_event(decoded, parsed, error), error);
        Expect(parsed.kind == wire::EventKind::Telemetry &&
                   parsed.epoch == Epoch &&
                   parsed.eventOrdinal == 42 &&
                   parsed.telemetry.has_value() &&
                   parsed.telemetry->vramHitRate.has_value() &&
                   parsed.telemetry->mtpAcceptRate.has_value() &&
                   parsed.telemetry->mtpAvgWindow.has_value() &&
                   parsed.telemetry->metadata.has_value() &&
                   parsed.telemetry->metadata->mtpEnabled == std::optional<bool>{true} &&
                   parsed.telemetry->metadata->mtpWidth == std::optional<uint32_t>{4},
               "EventKind::Telemetry values changed during wire round-trip");

        Frame badReqId = decoded;
        badReqId.header.request_id = 7;
        wire::Event ignored;
        Expect(!wire::parse_event(badReqId, ignored, error) && error.code == wire::ErrorCode::ProtocolError,
               "Telemetry event with non-zero request_id must fail with ProtocolError");

        Frame badField = decoded;
        Replace(badField.header.payload_json, "}}", ",\"unknownField\":1}}");
        Expect(!wire::parse_event(badField, ignored, error) && error.code == wire::ErrorCode::ProtocolError,
               "Telemetry event with unknown field must fail with ProtocolError");
    }
}

void TestDirectEventFrameWirePath() {
    wire::Limits limits;
    wire::ValidationError error;

    auto assertByteIdenticalAndRoundtrip = [&](const wire::Event& ev, const char* label) {
        Frame legacyFrame;
        Success(wire::make_event(ev, legacyFrame, error, limits), error);
        std::vector<std::byte> legacyBytes;
        Success(wire::encode_frame(legacyFrame, legacyBytes, error, wire::frame_bounds(wire::Channel::Event, limits)), error);

        Success(wire::validate_event(ev, error, limits), error);
        std::vector<std::byte> directBytes;
        Success(wire::encode_event_frame(ev, directBytes, error, limits), error);
        Expect(directBytes == legacyBytes, std::string("encode_event_frame byte mismatch for ") + label);

        wire::Event decoded;
        // Pre-populate stale fields to ensure decode_event_frame overwrites/clears them.
        decoded.kind = wire::EventKind::DomainFault;
        decoded.message = "stale";
        decoded.summary.message = "stale-summary";
        decoded.summary.stopTokenId = 999;
        decoded.errorCode = wire::ErrorCode::RuntimeFault;
        decoded.logLevel = 3;
        Success(wire::decode_event_frame(directBytes, decoded, error, limits), error);

        Expect(decoded.kind == ev.kind, std::string("kind mismatch for ") + label);
        Expect(decoded.epoch == ev.epoch, std::string("epoch mismatch for ") + label);
        Expect(decoded.eventOrdinal == ev.eventOrdinal, std::string("eventOrdinal mismatch for ") + label);
        if (ev.kind == wire::EventKind::Token) {
            Expect(decoded.identity.inferenceId == ev.identity.inferenceId &&
                       decoded.identity.modelId == ev.identity.modelId &&
                       decoded.identity.sessionId == ev.identity.sessionId &&
                       decoded.sequence == ev.sequence &&
                       decoded.tokenId == ev.tokenId &&
                       decoded.summary.status == ev.summary.status &&
                       decoded.summary.promptTokensProcessed == ev.summary.promptTokensProcessed &&
                       decoded.summary.generatedTokens == ev.summary.generatedTokens &&
                       decoded.summary.endReason == wire::EndReason::None &&
                       !decoded.summary.stopTokenId.has_value() &&
                       !decoded.summary.errorCode.has_value() &&
                       decoded.summary.message.empty() &&
                       decoded.logLevel == 0 &&
                       !decoded.errorCode.has_value() &&
                       decoded.message.empty() &&
                       !decoded.telemetry.has_value(),
                   std::string("token fields mismatch or stale state remained for ") + label);
        } else if (ev.kind == wire::EventKind::Terminal) {
            Expect(decoded.identity.inferenceId == ev.identity.inferenceId &&
                       decoded.sequence == ev.sequence &&
                       decoded.summary.status == ev.summary.status &&
                       decoded.summary.endReason == ev.summary.endReason &&
                       decoded.summary.stopTokenId == ev.summary.stopTokenId &&
                       decoded.summary.eventCount == ev.summary.eventCount,
                   std::string("terminal fields mismatch for ") + label);
        } else if (ev.kind == wire::EventKind::Log) {
            Expect(decoded.logLevel == ev.logLevel && decoded.message == ev.message,
                   std::string("log fields mismatch for ") + label);
        } else if (ev.kind == wire::EventKind::DomainFault) {
            Expect(decoded.errorCode == ev.errorCode && decoded.message == ev.message,
                   std::string("domain fault fields mismatch for ") + label);
        } else if (ev.kind == wire::EventKind::Telemetry) {
            Expect(decoded.telemetry.has_value() &&
                       decoded.telemetry->vramHitRate == ev.telemetry->vramHitRate &&
                       decoded.telemetry->mtpAcceptRate == ev.telemetry->mtpAcceptRate,
                   std::string("telemetry fields mismatch for ") + label);
        }
    };

    // 1. Token (Decode and Finalizing)
    wire::Event tok;
    tok.kind = wire::EventKind::Token;
    tok.epoch = Epoch;
    tok.identity = {21, 3, 7};
    tok.sequence = 12;
    tok.eventOrdinal = 99;
    tok.tokenId = 151643;
    tok.summary.status = wire::RequestStatus::Decode;
    tok.summary.promptTokensProcessed = 128;
    tok.summary.generatedTokens = 12;
    assertByteIdenticalAndRoundtrip(tok, "token(decode)");

    tok.summary.status = wire::RequestStatus::Finalizing;
    tok.eventOrdinal = 100;
    tok.sequence = 13;
    tok.summary.generatedTokens = 13;
    assertByteIdenticalAndRoundtrip(tok, "token(finalizing)");

    // 2. Terminal
    wire::Summary termSummary = CompleteSummary();
    termSummary.endReason = wire::EndReason::StopToken;
    termSummary.stopTokenId = 151645;
    assertByteIdenticalAndRoundtrip(Terminal(termSummary), "terminal");

    // 3. Log
    wire::Event logEv;
    logEv.kind = wire::EventKind::Log;
    logEv.epoch = Epoch;
    logEv.eventOrdinal = 101;
    logEv.logLevel = 2;
    logEv.message = "line1\n\"quoted\"\\path";
    assertByteIdenticalAndRoundtrip(logEv, "log");

    // 4. DomainFault
    wire::Event faultEv;
    faultEv.kind = wire::EventKind::DomainFault;
    faultEv.epoch = Epoch;
    faultEv.eventOrdinal = 102;
    faultEv.errorCode = wire::ErrorCode::RuntimeFault;
    faultEv.message = "GPU device lost";
    assertByteIdenticalAndRoundtrip(faultEv, "domain_fault");

    // 5. Telemetry
    wire::Event telEv;
    telEv.kind = wire::EventKind::Telemetry;
    telEv.epoch = Epoch;
    telEv.eventOrdinal = 103;
    wire::EngineTelemetryEvent telPayload;
    telPayload.vramHitRate = 92.5;
    telPayload.mtpAcceptRate = 68.0;
    telEv.telemetry = telPayload;
    assertByteIdenticalAndRoundtrip(telEv, "telemetry");

    // 6. Reuse buffer and Event across multiple token encodes/decodes.
    std::vector<std::byte> reusedBytes;
    wire::Event reusedDecoded;
    for (uint64_t seq = 1; seq <= 8; ++seq) {
        tok.sequence = seq;
        tok.eventOrdinal = 200 + seq;
        tok.summary.generatedTokens = seq;
        tok.summary.status = wire::RequestStatus::Decode;
        tok.tokenId = static_cast<int32_t>(1000 + seq);
        Success(wire::encode_event_frame(tok, reusedBytes, error, limits), error);
        Success(wire::decode_event_frame(reusedBytes, reusedDecoded, error, limits), error);
        Expect(reusedDecoded.sequence == seq && reusedDecoded.tokenId == tok.tokenId,
               "reused buffer/event roundtrip mismatch");
    }

    // 7. Validation parity on malformed frames (same error codes + output untouched).
    std::vector<std::byte> validTokBytes;
    Success(wire::encode_event_frame(tok, validTokBytes, error, limits), error);
    const std::string validHeader = Header(validTokBytes);

    auto assertRejectParity = [&](const std::vector<std::byte>& raw, const char* label,
                                  const wire::Limits& testLimits = {}) {
        Frame legacyDecoded;
        wire::Event legacyEvent;
        wire::ValidationError legacyErr;
        const bool legacyOk = wire::decode_frame(raw, legacyDecoded, legacyErr,
                                                 wire::frame_bounds(wire::Channel::Event, testLimits)) &&
                              wire::parse_event(legacyDecoded, legacyEvent, legacyErr, testLimits);
        Expect(!legacyOk, std::string("legacy path unexpectedly accepted: ") + label);

        wire::Event directEvent;
        directEvent.tokenId = 77777;
        directEvent.eventOrdinal = 88888;
        wire::ValidationError directErr;
        const bool directOk = wire::decode_event_frame(raw, directEvent, directErr, testLimits);
        Expect(!directOk, std::string("decode_event_frame unexpectedly accepted: ") + label);
        Expect(directErr.code == legacyErr.code,
               std::string("error code mismatch for ") + label +
               " (direct=" + std::string(wire::to_string(directErr.code)) +
               ", legacy=" + std::string(wire::to_string(legacyErr.code)) + ")");
        Expect(directEvent.tokenId == 77777 && directEvent.eventOrdinal == 88888,
               std::string("failed decode_event_frame mutated output for ") + label);
    };

    // Trailing byte
    {
        auto raw = validTokBytes;
        raw.push_back(std::byte{0});
        assertRejectParity(raw, "trailing byte");
    }
    // Non-zero attachment
    assertRejectParity(RawFrame(validHeader, {std::byte{1}}), "non-zero attachment");
    // Invalid UTF-8
    {
        std::string badUtf8 = validHeader;
        badUtf8[badUtf8.size() - 2] = static_cast<char>(0xff);
        assertRejectParity(RawFrame(badUtf8), "invalid UTF-8");
    }
    // Unsupported protocol version -> UnsupportedProtocol
    {
        std::string h = validHeader;
        Replace(h, "\"protocol\":2", "\"protocol\":99");
        assertRejectParity(RawFrame(h), "unsupported protocol");
    }
    // Wrong ABI
    {
        std::string h = validHeader;
        Replace(h, "\"abi\":1", "\"abi\":2");
        assertRejectParity(RawFrame(h), "wrong abi");
    }
    // Non-event kind
    {
        std::string h = validHeader;
        Replace(h, "\"kind\":\"event\"", "\"kind\":\"result\"");
        assertRejectParity(RawFrame(h), "non-event kind");
    }
    // Unknown kind
    {
        std::string h = validHeader;
        Replace(h, "\"kind\":\"event\"", "\"kind\":\"bogus\"");
        assertRejectParity(RawFrame(h), "unknown kind");
    }
    // Unknown envelope key
    {
        std::string h = validHeader;
        Replace(h, "\"protocol\":2", "\"extra\":1,\"protocol\":2");
        assertRejectParity(RawFrame(h), "unknown envelope key");
    }
    // Duplicate envelope key
    {
        std::string h = validHeader;
        Replace(h, "\"protocol\":2", "\"protocol\":2,\"protocol\":2");
        assertRejectParity(RawFrame(h), "duplicate envelope key");
    }
    // Mismatched requestId vs inferenceId
    {
        std::string h = validHeader;
        Replace(h, "\"requestId\":21", "\"requestId\":22");
        assertRejectParity(RawFrame(h), "mismatched requestId");
    }
    // Duplicate payload key
    {
        std::string h = validHeader;
        Replace(h, "\"tokenId\":1008", "\"tokenId\":1008,\"tokenId\":1008");
        assertRejectParity(RawFrame(h), "duplicate payload key");
    }
    // Unknown payload key
    {
        std::string h = validHeader;
        Replace(h, "\"tokenId\":1008", "\"tokenId\":1008,\"bogus\":1");
        assertRejectParity(RawFrame(h), "unknown payload key");
    }
    // Missing payload key
    {
        std::string h = validHeader;
        Replace(h, ",\"tokenId\":1008", "");
        assertRejectParity(RawFrame(h), "missing payload key");
    }
    // Oversized token frame
    {
        wire::Limits tight = limits;
        tight.maxTokenFrameBytes = static_cast<uint32_t>(validTokBytes.size() - 1);
        assertRejectParity(validTokBytes, "oversized token frame", tight);

        std::vector<std::byte> ignored;
        Expect(!wire::encode_event_frame(tok, ignored, error, tight) && error.code == wire::ErrorCode::ProtocolError,
               "encode_event_frame must reject token exceeding maxTokenFrameBytes");
        Expect(!wire::validate_event(tok, error, tight) && error.code == wire::ErrorCode::ProtocolError,
               "validate_event must reject token exceeding maxTokenFrameBytes");
    }
    // Whitespace-padded token frame whose minified size fits within maxTokenFrameBytes
    {
        std::string paddedHeader = validHeader;
        paddedHeader.insert(1, 900, ' ');
        const auto raw = RawFrame(paddedHeader);
        Expect(raw.size() > limits.maxTokenFrameBytes, "whitespace-padded frame should exceed maxTokenFrameBytes raw");
        wire::Event parsed;
        Success(wire::decode_event_frame(raw, parsed, error, limits), error);
        Expect(parsed.kind == wire::EventKind::Token && parsed.tokenId == tok.tokenId,
               "whitespace-padded token frame should decode when minified size fits");
    }
}

void TestStateSnapshotV2AndEnvelope() {
    using namespace aila::state;
    // 1. SHA-256 standard test vector ("abc").
    Expect(Sha256::HashHex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
           "SHA-256 test vector mismatch");
    // 2. Unified envelope memory & file roundtrip + corruption guard.
    std::vector<uint8_t> memBuf(4096, 0);
    MemoryStateSink memSink(memBuf.data(), memBuf.size());
    StateEnvelopeBuilder::InitParams init;
    init.modelFamilyId = 7;
    init.familyCodecVersion = 2;
    init.truncationMode = StateTruncationMode::Checkpoints;
    init.kvDtype = StateKvDtype::Int8Sym;
    init.contextLength = 1024;
    init.numLayers = 40;
    init.baseFingerprint = Sha256::HashBytes("test-model-fp");
    init.checkpointLengths = {512, 256, 512, 768};
    StateEnvelopeBuilder builder(memSink, init);
    const std::vector<uint8_t> secData(333, 0x5A);
    builder.WriteSection(StateSectionKind::MainLayerState, secData.data(), secData.size());
    const size_t total = builder.Finalize();
    Expect(total > sizeof(StateEnvelopeHeader) + secData.size(), "Envelope size too small");
    MemoryStateSource memSrc(memBuf.data(), total);
    StateEnvelopeReader reader(memSrc, true);
    Expect(reader.Header().contextLength == 1024 && reader.Header().numLayers == 40,
           "Envelope header fields mismatch");
    Expect(reader.Summary().checkpointLengths == std::vector<uint32_t>({256, 512, 768}),
           "Envelope checkpoints must be sorted & deduplicated");
    const auto* sec = reader.FindSection(StateSectionKind::MainLayerState);
    Expect(sec != nullptr && reader.ReadSectionCopy(*sec) == secData, "Section roundtrip mismatch");
    // Corrupt 1 payload byte -> must throw.
    memBuf[total - 1] ^= 0xFF;
    bool threw = false;
    try {
        MemoryStateSource badSrc(memBuf.data(), total);
        StateEnvelopeReader bad(badSrc, true);
    } catch (...) {
        threw = true;
    }
    Expect(threw, "Corrupted envelope payload must fail checksum");

    // 3. IPC v2 file-based export/import + checkpoints + worker.trim_memory roundtrip.
    const std::string epoch = "0123456789abcdef0123456789abcdef";
#ifdef _WIN32
    const std::string testTransferFilePath = "C:/tmp/aila_test.state";
#else
    const std::string testTransferFilePath = "/tmp/aila_test.state";
#endif
    wire::Command expCmd;
    expCmd.method = wire::Method::SessionExportState;
    expCmd.rpcId = 10;
    expCmd.epoch = epoch;
    expCmd.sessionId = 3;
    expCmd.transferFilePath = testTransferFilePath;
    aila::ipc::Frame f;
    wire::ValidationError verr;
    Expect(wire::make_command(expCmd, f, verr), "encode file SessionExportState failed");
    wire::Command parsedCmd;
    Expect(wire::parse_command(f, parsedCmd, verr) && parsedCmd.transferFilePath == expCmd.transferFilePath,
           "parse file SessionExportState failed");

    wire::Response expResp;
    expResp.method = wire::Method::SessionExportState;
    expResp.rpcId = 10;
    expResp.epoch = epoch;
    expResp.stateTransfer.session = {3, 1, 4096, 1024, false, 1024};
    expResp.stateTransfer.transferFilePath = testTransferFilePath;
    expResp.stateTransfer.transferBytes = total;
    expResp.stateTransfer.stateFingerprint = Sha256::HashHex("test-model-fp");
    expResp.stateTransfer.truncationMode = StateTruncationMode::Checkpoints;
    expResp.stateTransfer.checkpointLengths = {256, 512, 768};
    expResp.stateTransfer.hasDraftState = true;
    Expect(wire::make_response(expResp, f, verr), "encode state_snapshot_v2 response failed");
    wire::Response parsedResp;
    Expect(wire::parse_response(f, parsedResp, verr) &&
           parsedResp.stateTransfer.transferFilePath == expResp.stateTransfer.transferFilePath &&
           parsedResp.stateTransfer.checkpointLengths == expResp.stateTransfer.checkpointLengths &&
           parsedResp.stateTransfer.truncationMode == StateTruncationMode::Checkpoints &&
           parsedResp.stateTransfer.hasDraftState,
           "parse state_snapshot_v2 response failed");

    wire::Command trimCmd;
    trimCmd.method = wire::Method::WorkerTrimMemory;
    trimCmd.rpcId = 11;
    trimCmd.epoch = epoch;
    Expect(wire::make_command(trimCmd, f, verr) && wire::parse_command(f, parsedCmd, verr) &&
           parsedCmd.method == wire::Method::WorkerTrimMemory,
           "WorkerTrimMemory command roundtrip failed");

    // 4. Hardening regressions: path validation, invalid_argument on corrupt envelopes, newest checkpoints retained.
    Expect(!IsValidTransferFilePath("relative/path.state"), "Relative transfer path must be rejected");
    Expect(!IsValidTransferFilePath("C:/tmp/../evil.state"), "Traversal transfer path must be rejected");
#ifdef _WIN32
    Expect(IsValidTransferFilePath("C:/tmp/ok.state") && IsAllowedStateFileExtension("C:/tmp/ok.state"),
           "Valid absolute .state path must be accepted on Windows");
    Expect(IsPathWithinDirectory("C:/cache/sub/ok.state", "C:/cache"),
           "Child file under cache dir must pass confinement");
    Expect(!IsPathWithinDirectory("C:/other/ok.state", "C:/cache"),
           "File outside cache dir must fail confinement");
#else
    Expect(!IsValidTransferFilePath("C:/tmp/ok.state"),
           "Windows drive-letter path must not pass as absolute on POSIX");
    Expect(IsValidTransferFilePath("/tmp/ok.state") && IsAllowedStateFileExtension("/tmp/ok.state"),
           "Valid absolute .state path must be accepted on POSIX");
    Expect(IsPathWithinDirectory("/tmp/cache/sub/ok.state", "/tmp/cache"),
           "Child file under cache dir must pass confinement");
    Expect(!IsPathWithinDirectory("/tmp/other/ok.state", "/tmp/cache"),
           "File outside cache dir must fail confinement");
#endif
    Expect(!IsAllowedStateFileExtension("C:/tmp/config.json"), "Non-state file extension must be rejected");

    {
        bool caughtInvalidArg = false;
        try {
            MemoryStateSource badSrc(memBuf.data(), total);
            StateEnvelopeReader badReader(badSrc, true);
        } catch (const std::invalid_argument&) {
            caughtInvalidArg = true;
        }
        Expect(caughtInvalidArg, "Corrupted envelope must throw std::invalid_argument (never RuntimeFault)");
    }
    {
        std::vector<uint32_t> manyCk;
        for (uint32_t i = 1; i <= kMaxEnvelopeCheckpoints + 10; ++i) manyCk.push_back(i * 4);
        std::vector<uint8_t> ckBuf(65536);
        MemoryStateSink ckSink(ckBuf.data(), ckBuf.size());
        StateEnvelopeBuilder::InitParams ckParams;
        ckParams.modelFamilyId = 2;
        ckParams.truncationMode = StateTruncationMode::Checkpoints;
        ckParams.contextLength = (kMaxEnvelopeCheckpoints + 20) * 4;
        ckParams.numLayers = 1;
        ckParams.checkpointLengths = manyCk;
        ckParams.baseFingerprint.fill(0x11);
        StateEnvelopeBuilder ckBuilder(ckSink, ckParams);
        ckBuilder.BeginSection(StateSectionKind::MainLayerState, 0);
        ckBuilder.WriteSectionBytes("x", 1);
        ckBuilder.EndSection();
        const size_t ckTot = ckBuilder.Finalize();
        MemoryStateSource ckSrc(ckBuf.data(), ckTot);
        StateEnvelopeReader ckReader(ckSrc, true);
        Expect(ckReader.Summary().checkpointLengths.size() == kMaxEnvelopeCheckpoints &&
               ckReader.Summary().checkpointLengths.back() == manyCk.back(),
               "Checkpoint capping must keep the newest tail checkpoints");
    }
}

int main() {
    const std::pair<const char*, void (*)()> tests[]{
        {"versions and stable names", TestVersionsAndNames},
        {"limits and capability negotiation", TestLimitsAndNegotiation},
        {"explicit extended generation, reservation and terminal bounds", TestExtendedGenerationLimits},
        {"optional extended context ceiling, combination and long attachment", TestExtendedContextLimits},
        {"decode batching opt-in, strict schema and exact bounds", TestDecodeBatchingConfiguration},
        {"prefix and strict envelope", TestPrefixAndEnvelope},
        {"little endian token attachment", TestLittleEndianTokens},
        {"bulk token codec wire parity and negative rejection", TestBulkTokenCodecWireParityAndNegativeRejection},
        {"all supported commands", TestAllCommands},
        {"model backends and capability compatibility", TestModelCapabilities},
        {"optional prefill-only mode and strict schema", TestPrefillOnlyExtension},
        {"single-close and host sampler request policy schema", TestRequestPolicyExtensions},
        {"optional allocation limits and acknowledgement", TestAllocationLimitsExtension},
        {"optional thinking budget and strict token metadata", TestThinkingBudgetExtension},
        {"optional Session reset/truncate and strict actual length", TestSessionContextExtension},
        {"strict command payloads", TestStrictCommandPayloads},
        {"result schemas and handshake", TestResponsesAndHandshake},
        {"accepted and rejected submit", TestAcceptedAndRejected},
        {"terminal and final agreement", TestTerminalAndFinalAgreement},
        {"terminal reasons and escaped bounds", TestEveryTerminalReasonAndEscaping},
        {"token log domain and query events", TestTokenLogDomainAndQuery},
        {"optional Worker log level and strict schema", TestWorkerLogControl},
        {"optional runtime memory states, exact integers and invariants", TestRuntimeMemory},
        {"optional vision chat encode/apply protocol round-trip", TestVisionChatExtension},
        {"optional state transfer protocol and shm round-trip", TestStateTransferExtension},
        {"shared memory reusable prefault worker pool (>=16 MiB)", TestSharedMemoryPrefaultPool},
        {"optional toolCallGuard and summary stopTokenId protocol round-trip", TestToolCallGuardAndStopTokenIdExtension},
        {"optional engine telemetry capability, model metadata and event round-trip", TestEngineTelemetryExtension},
        {"direct validation error parity and 10k token benchmark", TestDirectValidationErrorParityAndTokenBenchmark},
        {"fused direct event frame wire path parity", TestDirectEventFrameWirePath},
        {"state snapshot v2 envelope and protocol", TestStateSnapshotV2AndEnvelope},
    };
    for (const auto& test : tests) {
        try {
            test.second();
            std::cout << "PASS " << test.first << '\n';
        } catch (const std::exception& error) {
            std::cerr << "FAIL " << test.first << ": " << error.what() << '\n';
            return 1;
        }
    }
    return 0;
}
