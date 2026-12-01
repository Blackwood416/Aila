#include "server/ServerConfig.hpp"

#include "server/ChatCodec.hpp"
#include "server/EnvCatalog.hpp"
#include "server/HttpServer.hpp"
#include "server/ServerLog.hpp"
#include "utils/ModelSpec.hpp"

#include <Windows.h>
#include <json/json.h>
#include <simdjson.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace aila::server {
namespace {

constexpr size_t kMaxConfigBytes = 256 * 1024;
constexpr size_t kMinBodyBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 4 * 1024 * 1024;
constexpr size_t kMinOutputBytes = 4096;
constexpr size_t kMaxOutputBytes = 4 * 1024 * 1024;
constexpr uint64_t kMinRequestTimeoutMs = 1000;
constexpr uint64_t kMaxRequestTimeoutMs = 600000;
constexpr uint64_t kMinStreamStallMs = 100;
constexpr uint64_t kMaxStreamStallMs = 60000;
constexpr uint64_t kMinStreamBufferBytes = 32768;
constexpr uint64_t kMaxStreamBufferBytes = 1024 * 1024;

[[noreturn]] void InvalidParam(const std::string& param, const std::string& message) {
    throw ApiError(400, "invalid_parameter", message, param);
}

int ScalarLength(std::string_view value, size_t offset) noexcept {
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

bool ValidUtf8(std::string_view value) noexcept {
    for (size_t offset = 0; offset < value.size();) {
        const int length = ScalarLength(value, offset);
        if (length <= 0) return false;
        offset += static_cast<size_t>(length);
    }
    return true;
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

void CheckAllowedFields(const Json::Value& object, std::initializer_list<std::string_view> allowed,
                        const std::string& prefix) {
    if (!object.isObject()) InvalidParam(prefix, "Expected a JSON object");
    for (const auto& name : object.getMemberNames()) {
        if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
            const auto param = prefix.empty() ? name : prefix + "." + name;
            InvalidParam(param, "Unsupported config field: " + param);
        }
    }
}

std::string RequireString(const Json::Value& value, const std::string& param, bool allowEmpty, size_t maxBytes) {
    if (!value.isString()) InvalidParam(param, "Expected a string");
    auto text = value.asString();
    if ((!allowEmpty && text.empty()) || text.size() > maxBytes) {
        InvalidParam(param, "String is empty or exceeds maximum length");
    }
    return text;
}

bool RequireBool(const Json::Value& value, const std::string& param) {
    if (!value.isBool()) InvalidParam(param, "Expected a boolean");
    return value.asBool();
}

uint64_t RequireUnsignedRange(const Json::Value& value, const std::string& param, uint64_t minVal, uint64_t maxVal) {
    if ((value.type() != Json::intValue && value.type() != Json::uintValue) || !value.isUInt64()) {
        InvalidParam(param, "Expected an unsigned integer");
    }
    const uint64_t number = value.asUInt64();
    if (number < minVal || number > maxVal) {
        InvalidParam(param, "Integer is outside the allowed range");
    }
    return number;
}

double RequireTemperature(const Json::Value& value, const std::string& param) {
    if (!value.isNumeric() || value.isBool()) InvalidParam(param, "Expected a finite number");
    const double number = value.asDouble();
    if (!IsValidTemperature(number)) {
        InvalidParam(param, "Temperature must be in [0, 2] and representable as float when > 0");
    }
    return number;
}

bool HasNonWhitespace(std::string_view text) noexcept {
    for (const unsigned char ch : text) {
        if (ch > 0x20 && ch != 0x7f) return true;
    }
    return false;
}

} // namespace

bool ImmediateConfig::operator==(const ImmediateConfig& other) const noexcept {
    return modelId == other.modelId &&
           logLevel == other.logLevel &&
           defaultTemperature == other.defaultTemperature &&
           maxNewTokens == other.maxNewTokens &&
           maxBodyBytes == other.maxBodyBytes &&
           maxOutputBytes == other.maxOutputBytes &&
           requestTimeoutMs == other.requestTimeoutMs &&
           streamStallMs == other.streamStallMs &&
           streamBufferBytes == other.streamBufferBytes;
}

bool RestartRequiredConfig::operator==(const RestartRequiredConfig& other) const noexcept {
    return model == other.model &&
           backend == other.backend &&
           kvType == other.kvType &&
           host == other.host &&
           port == other.port &&
           corsOrigin == other.corsOrigin &&
           apiKey == other.apiKey &&
           enableWebUi == other.enableWebUi &&
           logFile == other.logFile &&
           asrModel == other.asrModel &&
           alignModel == other.alignModel &&
           ttsModel == other.ttsModel &&
           yoloModel == other.yoloModel &&
           asrMaxSeq == other.asrMaxSeq &&
           alignMaxSeq == other.alignMaxSeq &&
           ttsMaxSeq == other.ttsMaxSeq &&
           context == other.context &&
           prefillChunkSize == other.prefillChunkSize &&
           sessions == other.sessions &&
           decodeBatchSize == other.decodeBatchSize &&
           reuseSessions == other.reuseSessions &&
           mtp == other.mtp &&
           mtpMaxContext == other.mtpMaxContext &&
           warmup == other.warmup &&
           memorySampleMs == other.memorySampleMs &&
           maxDeviceBytes == other.maxDeviceBytes &&
           maxPinnedHostBytes == other.maxPinnedHostBytes &&
           maxSessionHostBytes == other.maxSessionHostBytes &&
           env == other.env;
}

std::filesystem::path DefaultConfigPath() {
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;) {
        const DWORD copied = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (copied == 0) return std::filesystem::path(L"aila-server.json");
        if (copied < buffer.size()) {
            const auto exeDir = std::filesystem::path(std::wstring(buffer.data(), copied)).parent_path();
            return (exeDir / L"aila-server.json").lexically_normal();
        }
        if (buffer.size() > (std::numeric_limits<DWORD>::max)() / 2) {
            return std::filesystem::path(L"aila-server.json");
        }
        buffer.resize(buffer.size() * 2);
    }
}

std::optional<std::string> InferServerBackendFromModelDir(const std::filesystem::path& modelDir,
                                                          std::string* detail) {
    if (modelDir.empty()) return std::nullopt;
    std::error_code ec;
    if (!std::filesystem::is_directory(modelDir, ec)) return std::nullopt;
    ModelSpec spec;
    std::string err;
    if (!aila::modelspec::load_from_dir(modelDir.u8string(), spec, &err)) {
        if (detail) *detail = err;
        return std::nullopt;
    }
    switch (spec.family) {
        case ModelFamily::Qwen3Dense:
            if (spec.is_bitsandbytes_4bit()) {
                if (detail) *detail = "model_type=" + spec.model_type + ", bnb_nf4";
                return std::string("qwen3_nf4");
            }
            if (!spec.is_quantized()) {
                if (detail) *detail = "model_type=" + spec.model_type + ", bf16";
                return std::string("qwen3_bf16");
            }
            if (detail) *detail = "unsupported quantized Qwen3 dense checkpoint";
            return std::nullopt;
        case ModelFamily::Qwen35Hybrid: {
            const bool nf4 = spec.is_bitsandbytes_4bit();
            if (detail) {
                *detail = "model_type=" + spec.model_type +
                          (nf4 ? ", bnb_nf4" : ", bf16") +
                          (spec.has_vision() ? ", vision" : "");
            }
            return std::string(nf4 ? "qwen35_nf4" : "qwen35_bf16");
        }
        case ModelFamily::Qwen4Exp:
            if (detail) *detail = "model_type=" + spec.model_type + ", bnb_nf4";
            return std::string("qwen4exp_nf4");
        case ModelFamily::DiffusionGemma:
            if (spec.is_bitsandbytes_4bit()) {
                if (detail) {
                    *detail = "model_type=" + spec.model_type + ", bnb_nf4" +
                              (spec.has_vision() ? ", vision" : "");
                }
                return std::string("diffusion_gemma_nf4");
            }
            if (detail) *detail = "DiffusionGemma server backend requires bitsandbytes 4-bit NF4 weights";
            return std::nullopt;
        case ModelFamily::Qwen3ASR:
            if (detail) *detail = "model_type=" + spec.model_type;
            return std::string("qwen3_asr");
        case ModelFamily::Qwen3ForceAligner:
            if (detail) *detail = "model_type=" + spec.model_type;
            return std::string("qwen3_forced_aligner");
        case ModelFamily::Qwen3TTS:
            if (detail) *detail = "model_type=" + spec.model_type;
            return std::string("qwen3_tts");
        case ModelFamily::Yolo26:
            if (detail) *detail = "yolo26";
            return std::string("yolo26");
        default:
            if (detail) *detail = "unsupported model family: " + spec.model_type;
            return std::nullopt;
    }
}

bool IsValidModelId(std::string_view value) noexcept {
    if (value.empty() || value.size() > 128) return false;
    return value.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._/-") == std::string_view::npos;
}

bool IsValidHost(std::string_view value) noexcept {
    if (value.empty() || value.size() > 256) return false;
    for (const unsigned char ch : value) {
        if (ch <= 0x20 || ch == 0x7f) return false;
    }
    return true;
}

bool IsValidBackend(std::string_view value) noexcept {
    return value == "qwen3_nf4" || value == "qwen3_bf16" || value == "qwen35_nf4" ||
           value == "qwen35_bf16" || value == "qwen4exp_nf4" || value == "diffusion_gemma_nf4" ||
           value == "qwen3_asr" || value == "qwen3_forced_aligner" || value == "qwen3_tts" ||
           value == "yolo26";
}

bool IsValidKvType(std::string_view value) noexcept {
    return value == "auto" || value == "bf16" || value == "int8";
}

bool IsValidMtpMode(std::string_view value) noexcept {
    return value == "auto" || value == "on" || value == "off";
}

bool IsValidTemperature(double value) noexcept {
    return std::isfinite(value) && value >= 0.0 && value <= 2.0 &&
           !(value > 0.0 && static_cast<float>(value) <= 0.0f);
}

bool IsValidMemorySampleMs(uint64_t value) noexcept {
    return value == 0 || (value >= 100 && value <= 60000);
}

bool IsValidEnvKey(std::string_view value) noexcept {
    if (value.empty() || value.size() > 256 || !ValidUtf8(value)) return false;
    for (const unsigned char ch : value) {
        if (ch <= 0x20 || ch == 0x7f || ch == '=') return false;
    }
    return true;
}

bool IsValidEnvValue(std::string_view value) noexcept {
    if (value.size() > 4096 || !ValidUtf8(value)) return false;
    return value.find('\0') == std::string_view::npos;
}

bool IsValidCorsOrigin(std::string_view value) noexcept {
    if (value.empty() || value.size() > 512 || !ValidUtf8(value)) return false;
    for (const unsigned char ch : value) {
        if (ch <= 0x20 || ch == 0x7f) return false;
    }
    return true;
}

bool IsCorsEnabled(std::string_view corsOrigin) noexcept {
    if (corsOrigin.empty()) return false;
    auto eqInsensitive = [](std::string_view a, std::string_view b) noexcept {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            const unsigned char ca = static_cast<unsigned char>(a[i]);
            const unsigned char cb = static_cast<unsigned char>(b[i]);
            const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
            const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + ('a' - 'A')) : cb;
            if (la != lb) return false;
        }
        return true;
    };
    return !eqInsensitive(corsOrigin, "none") && !eqInsensitive(corsOrigin, "off");
}

bool IsValidApiKey(std::string_view value) noexcept {
    if (value.size() > 512 || !ValidUtf8(value)) return false;
    for (const unsigned char ch : value) {
        if (ch < 0x20 || ch == 0x7f) return false;
    }
    return true;
}

bool ConstantTimeEqual(std::string_view a, std::string_view b) noexcept {
    volatile unsigned char diff = (a.size() == b.size()) ? 0 : 1;
    const size_t maxLen = (std::max)(a.size(), b.size());
    for (size_t i = 0; i < maxLen; ++i) {
        const unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
        const unsigned char cb = i < b.size() ? static_cast<unsigned char>(b[i]) : 0;
        diff = static_cast<unsigned char>(diff | (ca ^ cb));
    }
    return diff == 0;
}

std::optional<std::string_view> ExtractBearerToken(std::string_view authHeader) noexcept {
    while (!authHeader.empty() && (authHeader.front() == ' ' || authHeader.front() == '\t')) {
        authHeader.remove_prefix(1);
    }
    while (!authHeader.empty() && (authHeader.back() == ' ' || authHeader.back() == '\t')) {
        authHeader.remove_suffix(1);
    }
    constexpr std::string_view kPrefix = "bearer";
    if (authHeader.size() <= kPrefix.size()) return std::nullopt;
    for (size_t i = 0; i < kPrefix.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(authHeader[i]);
        const unsigned char lower = (ch >= 'A' && ch <= 'Z') ? static_cast<unsigned char>(ch + ('a' - 'A')) : ch;
        if (lower != static_cast<unsigned char>(kPrefix[i])) return std::nullopt;
    }
    if (authHeader[kPrefix.size()] != ' ' && authHeader[kPrefix.size()] != '\t') return std::nullopt;
    authHeader.remove_prefix(kPrefix.size());
    while (!authHeader.empty() && (authHeader.front() == ' ' || authHeader.front() == '\t')) {
        authHeader.remove_prefix(1);
    }
    if (authHeader.empty()) return std::nullopt;
    return authHeader;
}

bool IsAuthorizedBearerHeader(std::string_view authHeader, std::string_view expectedApiKey) noexcept {
    if (expectedApiKey.empty()) return true;
    const auto token = ExtractBearerToken(authHeader);
    if (!token) return false;
    return ConstantTimeEqual(*token, expectedApiKey);
}

Json::Value ParseStrictConfigJson(std::string_view body) {
    if (body.size() > kMaxConfigBytes) {
        throw ApiError(413, "request_too_large", "Config payload exceeds maximum allowed size");
    }
    if (body.empty() || !ValidUtf8(body)) {
        throw ApiError(400, "invalid_json", "Config payload must be a UTF-8 JSON object");
    }
    simdjson::dom::parser syntaxParser;
    simdjson::dom::element syntaxRoot;
    if (syntaxParser.parse(body.data(), body.size()).get(syntaxRoot) != simdjson::SUCCESS) {
        throw ApiError(400, "invalid_json", "Config payload must contain valid JSON syntax");
    }
    Json::CharReaderBuilder builder;
    builder["collectComments"] = false;
    builder["allowComments"] = false;
    builder["allowTrailingCommas"] = false;
    builder["strictRoot"] = true;
    builder["allowDroppedNullPlaceholders"] = false;
    builder["allowNumericKeys"] = false;
    builder["allowSingleQuotes"] = false;
    builder["stackLimit"] = 32;
    builder["failIfExtra"] = true;
    builder["rejectDupKeys"] = true;
    builder["allowSpecialFloats"] = false;
    builder["skipBom"] = false;
    const std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Json::Value root;
    std::string errors;
    bool parsed = false;
    try {
        parsed = reader->parse(body.data(), body.data() + body.size(), &root, &errors);
    } catch (const Json::Exception&) {
        throw ApiError(400, "invalid_json", "Config payload exceeds JSON structure limits");
    }
    if (!parsed || !root.isObject()) {
        throw ApiError(400, "invalid_json", "Config payload must be a strict JSON object without duplicate keys");
    }
    ValidateJsonScalars(root);
    return root;
}

void ValidateRestartRequiredConfig(const RestartRequiredConfig& config, bool allowEmptyModel) {
    const bool hasAnyModel = HasNonWhitespace(config.model) || HasNonWhitespace(config.asrModel) ||
                             HasNonWhitespace(config.alignModel) || HasNonWhitespace(config.ttsModel) ||
                             HasNonWhitespace(config.yoloModel);
    if ((!allowEmptyModel && !hasAnyModel) || config.model.size() > 4096 ||
        config.asrModel.size() > 4096 || config.alignModel.size() > 4096 ||
        config.ttsModel.size() > 4096 || config.yoloModel.size() > 4096 ||
        config.logFile.size() > 4096) {
        InvalidParam("restart_required.model", "At least one model path must be configured and paths must not exceed 4096 bytes");
    }
    if (!IsValidBackend(config.backend)) {
        InvalidParam("restart_required.backend",
                     "backend must be qwen3_nf4, qwen3_bf16, qwen35_nf4, qwen35_bf16, qwen4exp_nf4, diffusion_gemma_nf4, qwen3_asr, qwen3_forced_aligner, qwen3_tts or yolo26");
    }
    if (!IsValidKvType(config.kvType)) {
        InvalidParam("restart_required.kv_type", "kv_type must be auto, bf16 or int8");
    }
    if (config.kvType == "int8" && config.backend != "qwen4exp_nf4") {
        InvalidParam("restart_required.kv_type", "kv_type int8 is only supported by qwen4exp_nf4");
    }
    if (!IsValidHost(config.host)) {
        InvalidParam("restart_required.host", "host must be non-empty without whitespace or control characters");
    }
    if (config.port < 1) {
        InvalidParam("restart_required.port", "port must be in 1..65535");
    }
    if (!IsValidCorsOrigin(config.corsOrigin)) {
        InvalidParam("restart_required.cors_origin", "cors_origin must be non-empty without whitespace or control characters");
    }
    if (!IsValidApiKey(config.apiKey)) {
        InvalidParam("restart_required.api_key", "api_key must not contain control characters or exceed 512 bytes");
    }
    if (config.asrMaxSeq < 32 || config.asrMaxSeq > 262144) {
        InvalidParam("restart_required.asr_max_seq", "asr_max_seq must be in 32..262144");
    }
    if (config.alignMaxSeq < 32 || config.alignMaxSeq > 262144) {
        InvalidParam("restart_required.align_max_seq", "align_max_seq must be in 32..262144");
    }
    if (config.ttsMaxSeq < 32 || config.ttsMaxSeq > 262144) {
        InvalidParam("restart_required.tts_max_seq", "tts_max_seq must be in 32..262144");
    }
    if (config.context < 32 || config.context > 262144) {
        InvalidParam("restart_required.context", "context must be in 32..262144");
    }
    if (config.prefillChunkSize < 1 || config.prefillChunkSize > 8192) {
        InvalidParam("restart_required.prefill_chunk_size", "prefill_chunk_size must be in 1..8192");
    }
    if (config.sessions < 1 || config.sessions > 4) {
        InvalidParam("restart_required.sessions", "sessions must be in 1..4");
    }
    if (config.decodeBatchSize < 1 || config.decodeBatchSize > 4 || config.decodeBatchSize > config.sessions) {
        InvalidParam("restart_required.decode_batch_size", "decode_batch_size must be in 1..4 and <= sessions");
    }
    if (!IsValidMtpMode(config.mtp)) {
        InvalidParam("restart_required.mtp", "mtp must be auto, on or off");
    }
    if (config.mtpMaxContext < 2 || config.mtpMaxContext > 262144) {
        InvalidParam("restart_required.mtp_max_context", "mtp_max_context must be in 2..262144");
    }
    if (!IsValidMemorySampleMs(config.memorySampleMs)) {
        InvalidParam("restart_required.memory_sample_ms", "memory_sample_ms must be 0 or 100..60000");
    }
    if (config.env.size() > 256) {
        InvalidParam("restart_required.env", "env cannot contain more than 256 entries");
    }
    for (const auto& [k, v] : config.env) {
        if (!IsValidEnvKey(k)) {
            InvalidParam("restart_required.env", "Invalid environment variable name: " + k);
        }
        if (!IsValidEnvValue(v)) {
            InvalidParam("restart_required.env", "Invalid environment variable value for: " + k);
        }
    }
}

void ApplyConfigPatch(const Json::Value& root, PersistentServerConfig& target,
                      uint32_t maxNewTokensCeiling, bool allowEmptyModel,
                      ConfigPresence* presence) {
    CheckAllowedFields(root, {"immediate", "restart_required"}, "");

    if (root.isMember("immediate")) {
        const auto& imm = root["immediate"];
        CheckAllowedFields(imm, {
            "model_id", "log_level", "default_temperature", "max_new_tokens", "max_body_bytes",
            "max_output_bytes", "request_timeout_ms", "stream_stall_ms", "stream_buffer_bytes"
        }, "immediate");

        if (imm.isMember("model_id")) {
            auto value = RequireString(imm["model_id"], "immediate.model_id", false, 128);
            if (!IsValidModelId(value)) {
                InvalidParam("immediate.model_id", "model_id must contain 1..128 ASCII model-name characters");
            }
            target.immediate.modelId = std::move(value);
            if (presence) presence->modelId = true;
        }
        if (imm.isMember("log_level")) {
            auto value = RequireString(imm["log_level"], "immediate.log_level", false, 16);
            if (!IsValidLogLevelName(value)) {
                InvalidParam("immediate.log_level", "log_level must be verbose, debug, info, warning or error");
            }
            target.immediate.logLevel = std::move(value);
            if (presence) presence->logLevel = true;
        }
        if (imm.isMember("default_temperature")) {
            target.immediate.defaultTemperature = RequireTemperature(imm["default_temperature"], "immediate.default_temperature");
            if (presence) presence->defaultTemperature = true;
        }
        if (imm.isMember("max_new_tokens")) {
            const uint32_t ceiling = std::max<uint32_t>(1, maxNewTokensCeiling);
            target.immediate.maxNewTokens = static_cast<uint32_t>(
                RequireUnsignedRange(imm["max_new_tokens"], "immediate.max_new_tokens", 1, ceiling));
            if (presence) presence->maxNewTokens = true;
        }
        if (imm.isMember("max_body_bytes")) {
            target.immediate.maxBodyBytes = RequireUnsignedRange(imm["max_body_bytes"], "immediate.max_body_bytes",
                                                                 kMinBodyBytes, kMaxBodyBytes);
            if (presence) presence->maxBodyBytes = true;
        }
        if (imm.isMember("max_output_bytes")) {
            target.immediate.maxOutputBytes = RequireUnsignedRange(imm["max_output_bytes"], "immediate.max_output_bytes",
                                                                   kMinOutputBytes, kMaxOutputBytes);
            if (presence) presence->maxOutputBytes = true;
        }
        if (imm.isMember("request_timeout_ms")) {
            target.immediate.requestTimeoutMs = RequireUnsignedRange(imm["request_timeout_ms"], "immediate.request_timeout_ms",
                                                                     kMinRequestTimeoutMs, kMaxRequestTimeoutMs);
            if (presence) presence->requestTimeoutMs = true;
        }
        if (imm.isMember("stream_stall_ms")) {
            target.immediate.streamStallMs = RequireUnsignedRange(imm["stream_stall_ms"], "immediate.stream_stall_ms",
                                                                  kMinStreamStallMs, kMaxStreamStallMs);
            if (presence) presence->streamStallMs = true;
        }
        if (imm.isMember("stream_buffer_bytes")) {
            target.immediate.streamBufferBytes = RequireUnsignedRange(imm["stream_buffer_bytes"], "immediate.stream_buffer_bytes",
                                                                      kMinStreamBufferBytes, kMaxStreamBufferBytes);
            if (presence) presence->streamBufferBytes = true;
        }
    }

    if (root.isMember("restart_required")) {
        const auto& rr = root["restart_required"];
        CheckAllowedFields(rr, {
            "model", "backend", "kv_type", "host", "port", "cors_origin", "api_key",
            "enable_webui", "log_file",
            "asr_model", "align_model", "tts_model", "yolo_model",
            "asr_max_seq", "align_max_seq", "tts_max_seq",
            "context", "prefill_chunk_size", "sessions", "decode_batch_size", "reuse_sessions",
            "mtp", "mtp_max_context", "warmup", "memory_sample_ms",
            "max_device_bytes", "max_pinned_host_bytes", "max_session_host_bytes", "env"
        }, "restart_required");

        if (rr.isMember("model")) {
            target.restartRequired.model = RequireString(rr["model"], "restart_required.model", true, 4096);
            if (presence) presence->model = true;
        }
        if (rr.isMember("backend")) {
            target.restartRequired.backend = RequireString(rr["backend"], "restart_required.backend", false, 64);
            if (presence) presence->backend = true;
        }
        if (rr.isMember("kv_type")) {
            target.restartRequired.kvType = RequireString(rr["kv_type"], "restart_required.kv_type", false, 32);
            if (presence) presence->kvType = true;
        }
        if (rr.isMember("host")) {
            target.restartRequired.host = RequireString(rr["host"], "restart_required.host", false, 256);
            if (presence) presence->host = true;
        }
        if (rr.isMember("port")) {
            target.restartRequired.port = static_cast<uint16_t>(
                RequireUnsignedRange(rr["port"], "restart_required.port", 1, 65535));
            if (presence) presence->port = true;
        }
        if (rr.isMember("cors_origin")) {
            target.restartRequired.corsOrigin = RequireString(rr["cors_origin"], "restart_required.cors_origin", false, 512);
            if (presence) presence->corsOrigin = true;
        }
        if (rr.isMember("api_key")) {
            auto key = RequireString(rr["api_key"], "restart_required.api_key", true, 512);
            if (!IsValidApiKey(key)) {
                InvalidParam("restart_required.api_key", "api_key must not contain control characters or exceed 512 bytes");
            }
            target.restartRequired.apiKey = std::move(key);
            if (presence) presence->apiKey = true;
        }
        if (rr.isMember("enable_webui")) {
            target.restartRequired.enableWebUi = RequireBool(rr["enable_webui"], "restart_required.enable_webui");
            if (presence) presence->enableWebUi = true;
        }
        if (rr.isMember("log_file")) {
            target.restartRequired.logFile = RequireString(rr["log_file"], "restart_required.log_file", true, 4096);
            if (presence) presence->logFile = true;
        }
        if (rr.isMember("asr_model")) {
            target.restartRequired.asrModel = RequireString(rr["asr_model"], "restart_required.asr_model", true, 4096);
            if (presence) presence->asrModel = true;
        }
        if (rr.isMember("align_model")) {
            target.restartRequired.alignModel = RequireString(rr["align_model"], "restart_required.align_model", true, 4096);
            if (presence) presence->alignModel = true;
        }
        if (rr.isMember("tts_model")) {
            target.restartRequired.ttsModel = RequireString(rr["tts_model"], "restart_required.tts_model", true, 4096);
            if (presence) presence->ttsModel = true;
        }
        if (rr.isMember("yolo_model")) {
            target.restartRequired.yoloModel = RequireString(rr["yolo_model"], "restart_required.yolo_model", true, 4096);
            if (presence) presence->yoloModel = true;
        }
        if (rr.isMember("asr_max_seq")) {
            target.restartRequired.asrMaxSeq = static_cast<uint32_t>(
                RequireUnsignedRange(rr["asr_max_seq"], "restart_required.asr_max_seq", 32, 262144));
            if (presence) presence->asrMaxSeq = true;
        }
        if (rr.isMember("align_max_seq")) {
            target.restartRequired.alignMaxSeq = static_cast<uint32_t>(
                RequireUnsignedRange(rr["align_max_seq"], "restart_required.align_max_seq", 32, 262144));
            if (presence) presence->alignMaxSeq = true;
        }
        if (rr.isMember("tts_max_seq")) {
            target.restartRequired.ttsMaxSeq = static_cast<uint32_t>(
                RequireUnsignedRange(rr["tts_max_seq"], "restart_required.tts_max_seq", 32, 262144));
            if (presence) presence->ttsMaxSeq = true;
        }
        if (rr.isMember("context")) {
            target.restartRequired.context = static_cast<uint32_t>(
                RequireUnsignedRange(rr["context"], "restart_required.context", 32, 262144));
            if (presence) presence->context = true;
        }
        if (rr.isMember("prefill_chunk_size")) {
            target.restartRequired.prefillChunkSize = static_cast<uint32_t>(
                RequireUnsignedRange(rr["prefill_chunk_size"], "restart_required.prefill_chunk_size", 1, 8192));
            if (presence) presence->prefillChunkSize = true;
        }
        if (rr.isMember("sessions")) {
            target.restartRequired.sessions = static_cast<uint32_t>(
                RequireUnsignedRange(rr["sessions"], "restart_required.sessions", 1, 4));
            if (presence) presence->sessions = true;
        }
        if (rr.isMember("decode_batch_size")) {
            target.restartRequired.decodeBatchSize = static_cast<uint32_t>(
                RequireUnsignedRange(rr["decode_batch_size"], "restart_required.decode_batch_size", 1, 4));
            if (presence) presence->decodeBatchSize = true;
        }
        if (rr.isMember("reuse_sessions")) {
            target.restartRequired.reuseSessions = RequireBool(rr["reuse_sessions"], "restart_required.reuse_sessions");
            if (presence) presence->reuseSessions = true;
        }
        if (rr.isMember("mtp")) {
            target.restartRequired.mtp = RequireString(rr["mtp"], "restart_required.mtp", false, 16);
            if (presence) presence->mtp = true;
        }
        if (rr.isMember("mtp_max_context")) {
            target.restartRequired.mtpMaxContext = static_cast<uint32_t>(
                RequireUnsignedRange(rr["mtp_max_context"], "restart_required.mtp_max_context", 2, 262144));
            if (presence) presence->mtpMaxContext = true;
        }
        if (rr.isMember("warmup")) {
            target.restartRequired.warmup = RequireBool(rr["warmup"], "restart_required.warmup");
            if (presence) presence->warmup = true;
        }
        if (rr.isMember("memory_sample_ms")) {
            const uint64_t val = RequireUnsignedRange(rr["memory_sample_ms"], "restart_required.memory_sample_ms", 0, 60000);
            if (!IsValidMemorySampleMs(val)) {
                InvalidParam("restart_required.memory_sample_ms", "memory_sample_ms must be 0 or 100..60000");
            }
            target.restartRequired.memorySampleMs = val;
            if (presence) presence->memorySampleMs = true;
        }
        if (rr.isMember("max_device_bytes")) {
            target.restartRequired.maxDeviceBytes = RequireUnsignedRange(
                rr["max_device_bytes"], "restart_required.max_device_bytes", 0, (std::numeric_limits<uint64_t>::max)());
            if (presence) presence->maxDeviceBytes = true;
        }
        if (rr.isMember("max_pinned_host_bytes")) {
            target.restartRequired.maxPinnedHostBytes = RequireUnsignedRange(
                rr["max_pinned_host_bytes"], "restart_required.max_pinned_host_bytes", 0, (std::numeric_limits<uint64_t>::max)());
            if (presence) presence->maxPinnedHostBytes = true;
        }
        if (rr.isMember("max_session_host_bytes")) {
            target.restartRequired.maxSessionHostBytes = RequireUnsignedRange(
                rr["max_session_host_bytes"], "restart_required.max_session_host_bytes", 0, (std::numeric_limits<uint64_t>::max)());
            if (presence) presence->maxSessionHostBytes = true;
        }
        if (rr.isMember("env")) {
            const auto& envObj = rr["env"];
            if (!envObj.isObject()) {
                InvalidParam("restart_required.env", "Expected a JSON object mapping string keys to string values");
            }
            const auto names = envObj.getMemberNames();
            if (names.size() > 256) {
                InvalidParam("restart_required.env", "env cannot contain more than 256 entries");
            }
            std::map<std::string, std::string> parsedEnv;
            for (const auto& k : names) {
                if (!IsValidEnvKey(k)) {
                    InvalidParam("restart_required.env", "Invalid environment variable name: " + k);
                }
                const auto val = RequireString(envObj[k], "restart_required.env." + k, true, 4096);
                if (!IsValidEnvValue(val)) {
                    InvalidParam("restart_required.env." + k, "Invalid environment variable value");
                }
                parsedEnv.emplace(k, val);
            }
            target.restartRequired.env = std::move(parsedEnv);
            if (presence) presence->env = true;
        }
    }

    ValidateRestartRequiredConfig(target.restartRequired, allowEmptyModel);
}

void LoadConfigFile(const std::filesystem::path& path, PersistentServerConfig& target,
                    ConfigPresence& presence) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open config file: " + path.u8string());
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    if (!file && !file.eof()) {
        throw std::runtime_error("Failed reading config file: " + path.u8string());
    }
    const std::string content = buffer.str();
    const Json::Value root = ParseStrictConfigJson(content);
    ApplyConfigPatch(root, target, 32768, true, &presence);
}

void SaveConfigFileAtomic(const std::filesystem::path& path, const PersistentServerConfig& config) {
    if (path.empty()) {
        throw std::runtime_error("Config file path is empty");
    }
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    const auto tempPath = std::filesystem::path(path.native() + L".tmp");
    {
        std::ofstream file(tempPath, std::ios::binary | std::ios::trunc);
        if (!file) {
            throw std::runtime_error("Cannot open temporary config file for writing: " + tempPath.u8string());
        }
        Json::StreamWriterBuilder writer;
        writer["indentation"] = "  ";
        writer["emitUTF8"] = true;
        writer["useSpecialFloats"] = false;
        const std::string text = Json::writeString(writer, ToJson(config)) + "\n";
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        file.flush();
        if (!file) {
            throw std::runtime_error("Failed writing temporary config file: " + tempPath.u8string());
        }
    }
    if (!MoveFileExW(tempPath.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD err = GetLastError();
        std::error_code ec;
        std::filesystem::remove(tempPath, ec);
        throw std::runtime_error("Failed replacing config file (Win32 error " + std::to_string(err) + ")");
    }
}

Json::Value ToJson(const ImmediateConfig& config) {
    Json::Value value(Json::objectValue);
    value["model_id"] = config.modelId;
    value["log_level"] = config.logLevel;
    value["default_temperature"] = config.defaultTemperature;
    value["max_new_tokens"] = Json::UInt(config.maxNewTokens);
    value["max_body_bytes"] = Json::UInt64(config.maxBodyBytes);
    value["max_output_bytes"] = Json::UInt64(config.maxOutputBytes);
    value["request_timeout_ms"] = Json::UInt64(config.requestTimeoutMs);
    value["stream_stall_ms"] = Json::UInt64(config.streamStallMs);
    value["stream_buffer_bytes"] = Json::UInt64(config.streamBufferBytes);
    return value;
}

Json::Value ToJson(const RestartRequiredConfig& config) {
    Json::Value value(Json::objectValue);
    value["model"] = config.model;
    value["backend"] = config.backend;
    value["kv_type"] = config.kvType;
    value["host"] = config.host;
    value["port"] = Json::UInt(config.port);
    value["cors_origin"] = config.corsOrigin;
    value["api_key"] = config.apiKey;
    value["enable_webui"] = config.enableWebUi;
    value["log_file"] = config.logFile;
    value["asr_model"] = config.asrModel;
    value["align_model"] = config.alignModel;
    value["tts_model"] = config.ttsModel;
    value["yolo_model"] = config.yoloModel;
    value["asr_max_seq"] = Json::UInt(config.asrMaxSeq);
    value["align_max_seq"] = Json::UInt(config.alignMaxSeq);
    value["tts_max_seq"] = Json::UInt(config.ttsMaxSeq);
    value["context"] = Json::UInt(config.context);
    value["prefill_chunk_size"] = Json::UInt(config.prefillChunkSize);
    value["sessions"] = Json::UInt(config.sessions);
    value["decode_batch_size"] = Json::UInt(config.decodeBatchSize);
    value["reuse_sessions"] = config.reuseSessions;
    value["mtp"] = config.mtp;
    value["mtp_max_context"] = Json::UInt(config.mtpMaxContext);
    value["warmup"] = config.warmup;
    value["memory_sample_ms"] = Json::UInt64(config.memorySampleMs);
    value["max_device_bytes"] = Json::UInt64(config.maxDeviceBytes);
    value["max_pinned_host_bytes"] = Json::UInt64(config.maxPinnedHostBytes);
    value["max_session_host_bytes"] = Json::UInt64(config.maxSessionHostBytes);
    Json::Value envObj(Json::objectValue);
    for (const auto& [k, v] : config.env) {
        envObj[k] = v;
    }
    value["env"] = std::move(envObj);
    return value;
}

Json::Value ToJson(const PersistentServerConfig& config) {
    Json::Value value(Json::objectValue);
    value["immediate"] = ToJson(config.immediate);
    value["restart_required"] = ToJson(config.restartRequired);
    return value;
}

namespace {

Json::Value ToRedactedApiConfigJson(const PersistentServerConfig& config) {
    Json::Value value = ToJson(config);
    auto& rr = value["restart_required"];
    rr["api_key_configured"] = !config.restartRequired.apiKey.empty();
    rr.removeMember("api_key");
    return value;
}

} // namespace

Json::Value BuildApiConfigPayload(const std::filesystem::path& configPath,
                                  bool persistentLoaded,
                                  bool restartPending,
                                  const PersistentServerConfig& active,
                                  const PersistentServerConfig& saved,
                                  uint32_t maxNewTokensCeiling,
                                  uint32_t contextTokens) {
    Json::Value value(Json::objectValue);
    value["config_path"] = configPath.u8string();
    value["persistent_loaded"] = persistentLoaded;
    value["restart_pending"] = restartPending;
    value["active"] = ToRedactedApiConfigJson(active);
    value["saved"] = ToRedactedApiConfigJson(saved);
    Json::Value limits(Json::objectValue);
    limits["max_new_tokens_ceiling"] = Json::UInt(maxNewTokensCeiling);
    limits["context_tokens"] = Json::UInt(contextTokens);
    value["limits"] = std::move(limits);
    value["env_catalog"] = EnvCatalogToJson();
    value["active_env_effective"] = BuildActiveEnvEffectiveJson(active.restartRequired.env, saved.restartRequired.env);
    return value;
}

ImmediateConfig ExtractImmediateConfig(const ServerOptions& options) {
    ImmediateConfig config;
    config.modelId = options.modelId;
    config.logLevel = options.logLevel;
    config.defaultTemperature = options.defaultTemperature;
    config.maxNewTokens = options.maxNewTokens;
    config.maxBodyBytes = options.maxBodyBytes;
    config.maxOutputBytes = options.maxOutputBytes;
    config.requestTimeoutMs = static_cast<uint64_t>(options.requestTimeout.count());
    config.streamStallMs = static_cast<uint64_t>(options.streamStallTimeout.count());
    config.streamBufferBytes = options.streamBufferBytes;
    return config;
}

RestartRequiredConfig ExtractRestartRequiredConfig(const ServerOptions& options) {
    RestartRequiredConfig config;
    config.model = options.modelDirectory.u8string();
    config.backend = options.backend;
    config.kvType = options.configuredKvType;
    config.host = options.host;
    config.port = options.port;
    config.corsOrigin = options.corsOrigin;
    config.apiKey = options.apiKey;
    config.enableWebUi = options.enableWebUi;
    config.logFile = options.logFile.u8string();
    config.asrModel = options.asrModelDirectory.u8string();
    config.alignModel = options.alignModelDirectory.u8string();
    config.ttsModel = options.ttsModelDirectory.u8string();
    config.yoloModel = options.yoloModelDirectory.u8string();
    config.asrMaxSeq = options.asrMaxSeq;
    config.alignMaxSeq = options.alignMaxSeq;
    config.ttsMaxSeq = options.ttsMaxSeq;
    config.context = options.contextTokens;
    config.prefillChunkSize = options.prefillChunkSize;
    config.sessions = options.maxSessions;
    config.decodeBatchSize = options.maxDecodeBatchSize;
    config.reuseSessions = options.reuseSessions;
    config.mtp = options.mtp;
    config.mtpMaxContext = options.mtpMaxContext;
    config.warmup = options.warmup;
    config.memorySampleMs = static_cast<uint64_t>(options.memorySampleInterval.count());
    config.maxDeviceBytes = options.maxDeviceBytes;
    config.maxPinnedHostBytes = options.maxPinnedHostBytes;
    config.maxSessionHostBytes = options.maxSessionHostBytes;
    config.env = options.env;
    return config;
}

void ApplyImmediateConfig(const ImmediateConfig& immediate, ServerOptions& options, ChatSettings& chat) {
    options.modelId = immediate.modelId;
    options.logLevel = immediate.logLevel;
    options.defaultTemperature = immediate.defaultTemperature;
    options.maxNewTokens = immediate.maxNewTokens;
    options.maxBodyBytes = static_cast<size_t>(immediate.maxBodyBytes);
    options.maxOutputBytes = static_cast<size_t>(immediate.maxOutputBytes);
    options.requestTimeout = std::chrono::milliseconds(immediate.requestTimeoutMs);
    options.streamStallTimeout = std::chrono::milliseconds(immediate.streamStallMs);
    options.streamBufferBytes = static_cast<size_t>(immediate.streamBufferBytes);

    chat.modelId = immediate.modelId;
    chat.defaultTemperature = immediate.defaultTemperature;
    chat.maxNewTokens = immediate.maxNewTokens;
    chat.maxBodyBytes = static_cast<size_t>(immediate.maxBodyBytes);
    chat.maxOutputBytes = static_cast<size_t>(immediate.maxOutputBytes);
}

namespace {

std::wstring QuoteWin32CommandLineArg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring out;
    out.push_back(L'"');
    for (auto it = arg.begin();; ++it) {
        size_t backslashes = 0;
        while (it != arg.end() && *it == L'\\') {
            ++it;
            ++backslashes;
        }
        if (it == arg.end()) {
            out.append(backslashes * 2, L'\\');
            break;
        }
        if (*it == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(backslashes, L'\\');
            out.push_back(*it);
        }
    }
    out.push_back(L'"');
    return out;
}

} // namespace

bool TryApplyNoValueCliFlag(std::string_view name, ServerOptions& options, ConfigPresence& cliProvided) noexcept {
    if (name == "--mtp") { options.mtp = "on"; cliProvided.mtp = true; return true; }
    if (name == "--no-mtp") { options.mtp = "off"; cliProvided.mtp = true; return true; }
    if (name == "--no-webui") { options.enableWebUi = false; cliProvided.enableWebUi = true; return true; }
    if (name == "--no-warmup") { options.warmup = false; cliProvided.warmup = true; return true; }
    if (name == "--open") { options.openBrowser = true; return true; }
    return false;
}

bool TryApplyValueCliFlag(std::string_view name, std::string_view value,
                          ServerOptions& options, ConfigPresence& cliProvided) {
    if (name == "--cors-origin") {
        if (!IsValidCorsOrigin(value)) {
            throw std::invalid_argument("Invalid --cors-origin");
        }
        options.corsOrigin = std::string(value);
        cliProvided.corsOrigin = true;
        return true;
    }
    if (name == "--api-key") {
        if (!IsValidApiKey(value)) {
            throw std::invalid_argument("Invalid --api-key");
        }
        options.apiKey = std::string(value);
        cliProvided.apiKey = true;
        return true;
    }
    return false;
}

std::string BuildBrowserLaunchUrl(std::string_view host, uint16_t port) {
    std::string connectHost;
    if (host.empty() || host == "0.0.0.0" || host == "::" || host == "[::]") {
        connectHost = "127.0.0.1";
    } else if (host.find(':') != std::string_view::npos && host.front() != '[') {
        connectHost = "[" + std::string(host) + "]";
    } else {
        connectHost = std::string(host);
    }
    return "http://" + connectHost + ":" + std::to_string(port) + "/";
}

std::wstring BuildRestartCommandLine(const std::filesystem::path& exePath,
                                     const std::filesystem::path& workerExecutable,
                                     const std::filesystem::path& configFile,
                                     const std::filesystem::path& shutdownFile,
                                     const std::filesystem::path& reportFile) {
    std::wstring cmd = QuoteWin32CommandLineArg(exePath.wstring());
    cmd += L" --worker ";
    cmd += QuoteWin32CommandLineArg(workerExecutable.wstring());
    cmd += L" --config ";
    cmd += QuoteWin32CommandLineArg(configFile.wstring());
    if (!shutdownFile.empty()) {
        cmd += L" --shutdown-file ";
        cmd += QuoteWin32CommandLineArg(shutdownFile.wstring());
    }
    if (!reportFile.empty()) {
        cmd += L" --report ";
        cmd += QuoteWin32CommandLineArg(reportFile.wstring());
    }
    return cmd;
}

std::vector<wchar_t> CaptureEnvironmentBlock() {
    LPWCH raw = GetEnvironmentStringsW();
    if (!raw) return {};
    const wchar_t* begin = raw;
    const wchar_t* cursor = begin;
    while (*cursor != L'\0') {
        while (*cursor != L'\0') ++cursor;
        ++cursor;
    }
    ++cursor; // Include the final double-NUL terminator.
    std::vector<wchar_t> block(begin, cursor);
    FreeEnvironmentStringsW(raw);
    return block;
}

} // namespace aila::server
