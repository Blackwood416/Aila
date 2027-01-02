#include "server/ServerConfig.hpp"
#include "server/ServerConfigInternal.hpp"

#include "runtime/BackendCatalog.hpp"
#include "server/ChatCodec.hpp"
#include "server/EnvCatalog.hpp"
#include "server/ServerJson.hpp"
#include "server/ServerLog.hpp"

#ifdef _WIN32
#include <Windows.h>
#endif
#include <json/json.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace aila::server {
namespace {
using namespace config_detail;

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

Json::Value BackendCatalogToJson() {
    Json::Value arr(Json::arrayValue);
    for (const auto& entry : runtime::GetBackendCatalog()) {
        Json::Value item(Json::objectValue);
        item["id"] = std::string(entry.id);
        item["label"] = std::string(entry.label);
        item["modality"] = std::string(entry.modalityName);
        item["fallback_model_id"] = std::string(entry.fallbackModelId);
        item["default_prefill_chunk_size"] = Json::UInt(entry.defaultPrefillChunkSize);
        item["supports_int8_kv"] = entry.supportsInt8Kv;
        item["supports_two_chat_cache"] = entry.supportsTwoChatCache;
        item["is_moe"] = entry.isMoe;
        item["supports_continuous_batching"] = entry.supportsContinuousBatching;
        item["supports_dp"] = entry.supportsDp;
        item["supports_pd"] = entry.supportsPd;
        arr.append(std::move(item));
    }
    return arr;
}

} // namespace

Json::Value ParseStrictConfigJson(std::string_view body) {
    StrictJsonParseOptions options;
    options.maxBytes = kMaxConfigBytes;
    options.stackLimit = 32;
    options.tooLargeMessage = "Config payload exceeds maximum allowed size";
    options.invalidUtf8Message = "Config payload must be a UTF-8 JSON object";
    options.syntaxErrorMessage = "Config payload must contain valid JSON syntax";
    options.structureLimitMessage = "Config payload exceeds JSON structure limits";
    options.invalidObjectMessage = "Config payload must be a strict JSON object without duplicate keys";
    return ParseStrictJsonObject(body, options);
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
                     "backend must be " + runtime::FormatBackendIdList(true, true));
    }
    if (!IsValidKvType(config.kvType)) {
        InvalidParam("restart_required.kv_type", "kv_type must be auto, bf16 or int8");
    }
    if (!IsValidDeviceSelector(config.llmDeviceSelector)) {
        InvalidParam("restart_required.llm_device_selector",
                     "llm_device_selector must be empty or a ONEAPI_DEVICE_SELECTOR value without whitespace");
    }
    if (!IsValidDpDevicesSpec(config.dpDevices)) {
        InvalidParam("restart_required.dp_devices",
                     "dp_devices must be empty or >=2 comma-separated GPU indices / ONEAPI_DEVICE_SELECTOR entries (e.g. 0,1)");
    }
    if (!IsValidPdDevicesSpec(config.pdPrefillDevices, "restart_required.pd_prefill_devices")) {
        InvalidParam("restart_required.pd_prefill_devices",
                     "pd_prefill_devices must be empty or 1..8 comma-separated GPU indices / ONEAPI_DEVICE_SELECTOR entries");
    }
    if (!IsValidPdDevicesSpec(config.pdDecodeDevices, "restart_required.pd_decode_devices")) {
        InvalidParam("restart_required.pd_decode_devices",
                     "pd_decode_devices must be empty or 1..8 comma-separated GPU indices / ONEAPI_DEVICE_SELECTOR entries");
    }
    if (config.pdPrefillDevices.empty() != config.pdDecodeDevices.empty()) {
        InvalidParam("restart_required.pd_prefill_devices",
                     "pd_prefill_devices and pd_decode_devices must both be set when enabling PD disaggregation");
    }
    if (config.pdMinPrefillTokens < 1 || config.pdMinPrefillTokens > 262144) {
        InvalidParam("restart_required.pd_min_prefill_tokens",
                     "pd_min_prefill_tokens must be in 1..262144");
    }
    if (!IsValidDeviceSelector(config.mediaDeviceSelector)) {
        InvalidParam("restart_required.media_device_selector",
                     "media_device_selector must be empty or a ONEAPI_DEVICE_SELECTOR value without whitespace");
    }
    if (!IsValidProcessPriority(config.processPriority)) {
        InvalidParam("restart_required.process_priority",
                     "process_priority must be normal, above_normal or high");
    }
    const auto* backendDesc = runtime::FindBackend(config.backend);
    if (config.kvType == "int8" && config.backend != "auto" &&
        (backendDesc == nullptr || !backendDesc->supportsInt8Kv)) {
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
    if (config.enableWebUi && config.corsOrigin == "*") {
        InvalidParam("restart_required.cors_origin",
                     "Wildcard cors_origin '*' cannot be used when enable_webui is true; use 'none' or an explicit origin");
    }
    if (!IsValidApiKey(config.apiKey)) {
        InvalidParam("restart_required.api_key", "api_key must not contain control characters or exceed 512 bytes");
    }
    if (!config.logFile.empty()) {
        std::string logErr;
        if (!ResolveAllowedLogFilePath(std::filesystem::u8path(config.logFile),
                                       DefaultServerLogDirectory(), nullptr, &logErr)) {
            InvalidParam("restart_required.log_file",
                         logErr.empty() ? "log_file must be a regular filename inside the server log directory" : logErr);
        }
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
    if (config.context < 32 || config.context > 1048576) {
        InvalidParam("restart_required.context", "context must be in 32..1048576");
    }
    if (config.prefillChunkSize < 1 || config.prefillChunkSize > 16384) {
        InvalidParam("restart_required.prefill_chunk_size", "prefill_chunk_size must be in 1..16384");
    }
    if (config.sessions < 1 || config.sessions > 8) {
        InvalidParam("restart_required.sessions", "sessions must be in 1..8");
    }
    if (config.decodeBatchSize < 1 || config.decodeBatchSize > 4 || config.decodeBatchSize > config.sessions) {
        InvalidParam("restart_required.decode_batch_size", "decode_batch_size must be in 1..4 and <= sessions");
    }
    if (!IsValidMtpMode(config.mtp)) {
        InvalidParam("restart_required.mtp", "mtp must be auto, on or off");
    }
    if (config.mtpMaxContext < 2 || config.mtpMaxContext > 1048576) {
        InvalidParam("restart_required.mtp_max_context", "mtp_max_context must be in 2..1048576");
    }
    if (!IsValidMemorySampleMs(config.memorySampleMs)) {
        InvalidParam("restart_required.memory_sample_ms", "memory_sample_ms must be 0 or 100..60000");
    }
    if (config.cacheRamMb > 1048576) {
        InvalidParam("restart_required.cache_ram_mb", "cache_ram_mb must be in 0..1048576");
    }
    if (config.cacheDiskMb > 1048576) {
        InvalidParam("restart_required.cache_disk_mb", "cache_disk_mb must be in 0..1048576");
    }
    if (config.cacheDiskMinTokens > 1048576) {
        InvalidParam("restart_required.cache_disk_min_tokens", "cache_disk_min_tokens must be in 0..1048576");
    }
    if (config.cacheDir.size() > 4096 || config.cacheDir.find('\0') != std::string::npos) {
        InvalidParam("restart_required.cache_dir", "cache_dir must not exceed 4096 bytes");
    }
    if (config.env.size() > 256) {
        InvalidParam("restart_required.env", "env cannot contain more than 256 entries");
    }
    for (const auto& [k, v] : config.env) {
        if (!IsValidEnvKey(k)) {
            InvalidParam("restart_required.env", "Invalid environment variable name: " + k);
        }
        if (IsReservedRestartEnvKey(k)) {
            InvalidParam("restart_required.env",
                         "Reserved environment variable cannot be set in restart_required.env (use restart_required.api_key instead): " + k);
        }
        if (!IsAllowedConfigEnvKey(k)) {
            InvalidParam("restart_required.env",
                         "Environment variable is not permitted in persisted config: " + k);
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
            const auto& v = imm["max_new_tokens"];
            if (v.isString() && v.asString() == "auto") {
                target.immediate.maxNewTokens = 0;
            } else {
                target.immediate.maxNewTokens = static_cast<uint32_t>(
                    RequireUnsignedRange(v, "immediate.max_new_tokens", 0, ceiling));
            }
            if (presence) presence->maxNewTokens = true;
        }
        if (imm.isMember("max_body_bytes")) {
            const auto& v = imm["max_body_bytes"];
            if (v.isString() && v.asString() == "auto") {
                target.immediate.maxBodyBytes = 0;
            } else {
                const uint64_t parsed = RequireUnsignedRange(v, "immediate.max_body_bytes", 0, kMaxBodyBytes);
                if (parsed != 0 && parsed < kMinBodyBytes) {
                    InvalidParam("immediate.max_body_bytes",
                                 "Expected 0 (auto) or an integer in " + std::to_string(kMinBodyBytes) + ".." +
                                     std::to_string(kMaxBodyBytes));
                }
                target.immediate.maxBodyBytes = parsed;
            }
            if (presence) presence->maxBodyBytes = true;
        }
        if (imm.isMember("max_output_bytes")) {
            const auto& v = imm["max_output_bytes"];
            if (v.isString() && v.asString() == "auto") {
                target.immediate.maxOutputBytes = 0;
            } else {
                const uint64_t parsed = RequireUnsignedRange(v, "immediate.max_output_bytes", 0, kMaxOutputBytes);
                if (parsed != 0 && parsed < kMinOutputBytes) {
                    InvalidParam("immediate.max_output_bytes",
                                 "Expected 0 (auto) or an integer in " + std::to_string(kMinOutputBytes) + ".." +
                                     std::to_string(kMaxOutputBytes));
                }
                target.immediate.maxOutputBytes = parsed;
            }
            if (presence) presence->maxOutputBytes = true;
        }
        if (imm.isMember("request_timeout_ms")) {
            const uint64_t parsed = RequireUnsignedRange(imm["request_timeout_ms"], "immediate.request_timeout_ms",
                                                         0, kMaxRequestTimeoutMs);
            if (!IsValidRequestTimeoutMs(parsed)) {
                InvalidParam("immediate.request_timeout_ms",
                             "Expected 0 (unlimited) or an integer in " + std::to_string(kMinRequestTimeoutMs) + ".." +
                                 std::to_string(kMaxRequestTimeoutMs));
            }
            target.immediate.requestTimeoutMs = parsed;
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
            "model", "backend", "kv_type", "llm_device_selector", "dp_devices",
            "pd_prefill_devices", "pd_decode_devices", "pd_min_prefill_tokens", "media_device_selector",
            "process_priority", "host", "port", "cors_origin", "api_key",
            "enable_webui", "log_file",
            "asr_model", "align_model", "tts_model", "yolo_model",
            "asr_max_seq", "align_max_seq", "tts_max_seq",
            "context", "prefill_chunk_size", "sessions", "decode_batch_size", "reuse_sessions",
            "mtp", "mtp_max_context", "warmup", "memory_sample_ms",
            "max_device_bytes", "max_pinned_host_bytes", "max_session_host_bytes",
            "cache_ram_mb", "cache_disk_mb", "cache_disk_min_tokens", "cache_dir",
            "vram_yield_auto_resume", "env"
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
        if (rr.isMember("llm_device_selector")) {
            auto value = RequireString(rr["llm_device_selector"], "restart_required.llm_device_selector", true, 256);
            if (!IsValidDeviceSelector(value)) {
                InvalidParam("restart_required.llm_device_selector",
                             "llm_device_selector must be empty or a ONEAPI_DEVICE_SELECTOR value without whitespace");
            }
            target.restartRequired.llmDeviceSelector = std::move(value);
            if (presence) presence->llmDeviceSelector = true;
        }
        if (rr.isMember("dp_devices")) {
            auto value = RequireString(rr["dp_devices"], "restart_required.dp_devices", true, 512);
            if (!IsValidDpDevicesSpec(value)) {
                InvalidParam("restart_required.dp_devices",
                             "dp_devices must be empty or >=2 comma-separated GPU indices / ONEAPI_DEVICE_SELECTOR entries (e.g. 0,1)");
            }
            target.restartRequired.dpDevices = std::move(value);
            if (presence) presence->dpDevices = true;
        }
        if (rr.isMember("pd_prefill_devices")) {
            auto value = RequireString(rr["pd_prefill_devices"], "restart_required.pd_prefill_devices", true, 512);
            if (!IsValidPdDevicesSpec(value, "restart_required.pd_prefill_devices")) {
                InvalidParam("restart_required.pd_prefill_devices",
                             "pd_prefill_devices must be empty or 1..8 GPU indices / ONEAPI_DEVICE_SELECTOR entries");
            }
            target.restartRequired.pdPrefillDevices = std::move(value);
            if (presence) presence->pdPrefillDevices = true;
        }
        if (rr.isMember("pd_decode_devices")) {
            auto value = RequireString(rr["pd_decode_devices"], "restart_required.pd_decode_devices", true, 512);
            if (!IsValidPdDevicesSpec(value, "restart_required.pd_decode_devices")) {
                InvalidParam("restart_required.pd_decode_devices",
                             "pd_decode_devices must be empty or 1..8 GPU indices / ONEAPI_DEVICE_SELECTOR entries");
            }
            target.restartRequired.pdDecodeDevices = std::move(value);
            if (presence) presence->pdDecodeDevices = true;
        }
        if (rr.isMember("pd_min_prefill_tokens")) {
            target.restartRequired.pdMinPrefillTokens = static_cast<uint32_t>(RequireUnsignedRange(
                rr["pd_min_prefill_tokens"], "restart_required.pd_min_prefill_tokens", 1, 262144));
            if (presence) presence->pdMinPrefillTokens = true;
        }
        if (rr.isMember("media_device_selector")) {
            auto value = RequireString(rr["media_device_selector"], "restart_required.media_device_selector", true, 256);
            if (!IsValidDeviceSelector(value)) {
                InvalidParam("restart_required.media_device_selector",
                             "media_device_selector must be empty or a ONEAPI_DEVICE_SELECTOR value without whitespace");
            }
            target.restartRequired.mediaDeviceSelector = std::move(value);
            if (presence) presence->mediaDeviceSelector = true;
        }
        if (rr.isMember("process_priority")) {
            auto value = RequireString(rr["process_priority"], "restart_required.process_priority", false, 32);
            if (!IsValidProcessPriority(value)) {
                InvalidParam("restart_required.process_priority",
                             "process_priority must be normal, above_normal or high");
            }
            target.restartRequired.processPriority = std::move(value);
            if (presence) presence->processPriority = true;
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
            auto value = RequireString(rr["log_file"], "restart_required.log_file", true, 4096);
            if (!value.empty()) {
                std::string logErr;
                if (!ResolveAllowedLogFilePath(std::filesystem::u8path(value),
                                               DefaultServerLogDirectory(), nullptr, &logErr)) {
                    InvalidParam("restart_required.log_file",
                                 logErr.empty() ? "log_file must be a regular filename inside the server log directory" : logErr);
                }
            }
            target.restartRequired.logFile = std::move(value);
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
                RequireUnsignedRange(rr["context"], "restart_required.context", 32, 1048576));
            if (presence) presence->context = true;
        }
        if (rr.isMember("prefill_chunk_size")) {
            target.restartRequired.prefillChunkSize = static_cast<uint32_t>(
                RequireUnsignedRange(rr["prefill_chunk_size"], "restart_required.prefill_chunk_size", 1, 16384));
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
        } else if (target.restartRequired.decodeBatchSize > target.restartRequired.sessions) {
            target.restartRequired.decodeBatchSize = target.restartRequired.sessions;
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
                RequireUnsignedRange(rr["mtp_max_context"], "restart_required.mtp_max_context", 2, 1048576));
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
        if (rr.isMember("cache_ram_mb")) {
            target.restartRequired.cacheRamMb = RequireUnsignedRange(
                rr["cache_ram_mb"], "restart_required.cache_ram_mb", 0, 1048576);
            if (presence) presence->cacheRamMb = true;
        }
        if (rr.isMember("cache_disk_mb")) {
            target.restartRequired.cacheDiskMb = RequireUnsignedRange(
                rr["cache_disk_mb"], "restart_required.cache_disk_mb", 0, 1048576);
            if (presence) presence->cacheDiskMb = true;
        }
        if (rr.isMember("cache_disk_min_tokens")) {
            target.restartRequired.cacheDiskMinTokens = RequireUnsignedRange(
                rr["cache_disk_min_tokens"], "restart_required.cache_disk_min_tokens", 0, 1048576);
            if (presence) presence->cacheDiskMinTokens = true;
        }
        if (rr.isMember("cache_dir")) {
            const std::string dirStr = RequireString(
                rr["cache_dir"], "restart_required.cache_dir", true, 4096);
            if (!dirStr.empty()) {
                if (dirStr.find('\0') != std::string::npos) {
                    InvalidParam("restart_required.cache_dir", "cache_dir must not contain NUL bytes");
                }
                const auto p = std::filesystem::u8path(dirStr);
                for (const auto& part : p) {
                    if (part == "..") {
                        InvalidParam("restart_required.cache_dir", "cache_dir must not contain '..' traversal segments");
                    }
                }
                if (p.has_root_path() && p.lexically_normal() == p.root_path()) {
                    InvalidParam("restart_required.cache_dir", "cache_dir must not point to filesystem root");
                }
            }
            target.restartRequired.cacheDir = dirStr;
            if (presence) presence->cacheDir = true;
        }
        if (rr.isMember("vram_yield_auto_resume")) {
            target.restartRequired.vramYieldAutoResume = RequireBool(
                rr["vram_yield_auto_resume"], "restart_required.vram_yield_auto_resume");
            if (presence) presence->vramYieldAutoResume = true;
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
                if (IsReservedRestartEnvKey(k)) {
                    InvalidParam("restart_required.env",
                                 "Reserved environment variable cannot be set in restart_required.env (use restart_required.api_key instead): " + k);
                }
                if (!IsAllowedConfigEnvKey(k)) {
                    InvalidParam("restart_required.env",
                                 "Environment variable is not permitted in persisted config: " + k);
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
    ApplyConfigPatch(root, target, kMaxConfiguredMaxNewTokens, true, &presence);
}

void SaveConfigFileAtomic(const std::filesystem::path& path, const PersistentServerConfig& config) {
    if (path.empty()) {
        throw std::runtime_error("Config file path is empty");
    }
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    const auto tempPath = std::filesystem::path(path.native() + std::filesystem::path(".tmp").native());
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
#ifndef _WIN32
    if (std::rename(tempPath.c_str(), path.c_str()) != 0) {
        const int err = errno;
        std::error_code ec;
        std::filesystem::remove(tempPath, ec);
        throw std::runtime_error("Failed replacing config file (errno " + std::to_string(err) + ")");
    }
#else
    if (!MoveFileExW(tempPath.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD err = GetLastError();
        std::error_code ec;
        std::filesystem::remove(tempPath, ec);
        throw std::runtime_error("Failed replacing config file (Win32 error " + std::to_string(err) + ")");
    }
#endif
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
    value["llm_device_selector"] = config.llmDeviceSelector;
    value["dp_devices"] = config.dpDevices;
    value["pd_prefill_devices"] = config.pdPrefillDevices;
    value["pd_decode_devices"] = config.pdDecodeDevices;
    value["pd_min_prefill_tokens"] = Json::UInt64(config.pdMinPrefillTokens);
    value["media_device_selector"] = config.mediaDeviceSelector;
    value["process_priority"] = config.processPriority;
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
    value["cache_ram_mb"] = Json::UInt64(config.cacheRamMb);
    value["cache_disk_mb"] = Json::UInt64(config.cacheDiskMb);
    value["cache_disk_min_tokens"] = Json::UInt64(config.cacheDiskMinTokens);
    value["cache_dir"] = config.cacheDir;
    value["vram_yield_auto_resume"] = config.vramYieldAutoResume;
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
                                  uint32_t contextTokens,
                                  uint32_t maxVisionImages) {
    Json::Value value(Json::objectValue);
    value["config_path"] = configPath.u8string();
    value["persistent_loaded"] = persistentLoaded;
    value["restart_pending"] = restartPending;
    value["active"] = ToRedactedApiConfigJson(active);
    value["saved"] = ToRedactedApiConfigJson(saved);
    Json::Value limits(Json::objectValue);
    const uint32_t effMaxNew = EffectiveMaxNewTokens(active.immediate.maxNewTokens, maxNewTokensCeiling);
    const size_t effMaxBody = EffectiveMaxBodyBytes(active.immediate.maxBodyBytes, contextTokens);
    const size_t effMaxOut = EffectiveMaxOutputBytes(active.immediate.maxOutputBytes, effMaxNew);
    limits["max_new_tokens_ceiling"] = Json::UInt(maxNewTokensCeiling);
    limits["effective_max_new_tokens"] = Json::UInt(effMaxNew);
    limits["max_body_bytes_ceiling"] = Json::UInt64(kMaxBodyBytes);
    limits["effective_max_body_bytes"] = Json::UInt64(effMaxBody);
    limits["max_output_bytes_ceiling"] = Json::UInt64(kMaxOutputBytes);
    limits["effective_max_output_bytes"] = Json::UInt64(effMaxOut);
    const uint32_t clampedVisionImages =
        std::clamp<uint32_t>(maxVisionImages == 0 ? aila::ipc::v2::kLegacyMaxVisionImages : maxVisionImages,
                             1u, aila::ipc::v2::kMaxVisionImages);
    limits["context_tokens"] = Json::UInt(contextTokens);
    limits["max_vision_images"] = Json::UInt(clampedVisionImages);
    limits["min_stream_stall_ms"] = Json::UInt64(kMinStreamStallMs);
    limits["max_stream_stall_ms"] = Json::UInt64(kMaxStreamStallMs);
    limits["min_stream_buffer_bytes"] = Json::UInt64(kMinStreamBufferBytes);
    limits["max_stream_buffer_bytes"] = Json::UInt64(kMaxStreamBufferBytes);
    value["limits"] = std::move(limits);
    value["env_catalog"] = EnvCatalogToJson();
    value["backend_catalog"] = BackendCatalogToJson();
    value["active_env_effective"] = BuildActiveEnvEffectiveJson(active.restartRequired.env, saved.restartRequired.env);
    return value;
}

} // namespace aila::server
