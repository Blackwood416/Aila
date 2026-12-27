#include "server/ServerConfig.hpp"
#include "core/GpuTopologyGuard.hpp"
#include "ipc/InferenceProtocol.hpp"

#include "server/ChatCodec.hpp"
#include "server/EnvCatalog.hpp"
#include "server/HttpServer.hpp"
#include "server/ServerLog.hpp"
#include "utils/ModelSpec.hpp"

#ifdef _WIN32
#include <Windows.h>
#define AILA_WORKER_FILE_NAME L"AilaWorker.exe"
#define AILA_WORKER_TEXT "AilaWorker.exe"
#define AILA_SERVER_TEXT "AilaServer.exe"
#define AILA_SPLIT_WORKER_TEXT "aila_runtime\\AilaWorker.exe"
#else
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sys/resource.h>
#include <unistd.h>
extern char** environ;
#define AILA_WORKER_FILE_NAME "AilaWorker"
#define AILA_WORKER_TEXT "AilaWorker"
#define AILA_SERVER_TEXT "AilaServer"
#define AILA_SPLIT_WORKER_TEXT "aila_runtime/AilaWorker"
namespace {
// Windows CRT semantics: an empty value removes the variable.
inline int _putenv_s(const char* name, const char* value) {
    return (value == nullptr || *value == '\0') ? ::unsetenv(name) : ::setenv(name, value, 1);
}
} // namespace
#endif
#include <json/json.h>
#include <simdjson.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace aila::server {
namespace {

constexpr size_t kMaxConfigBytes = 256 * 1024;
constexpr size_t kMinBodyBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 32 * 1024 * 1024;
constexpr size_t kDefaultAutoMinBodyBytes = 2 * 1024 * 1024;
constexpr size_t kMinOutputBytes = 4096;
constexpr size_t kMaxOutputBytes = 256 * 1024 * 1024;
constexpr size_t kDefaultAutoMinOutputBytes = 256 * 1024;
constexpr uint32_t kMaxConfiguredMaxNewTokens = aila::ipc::v2::kExtendedMaxGeneratedTokensV2;
constexpr uint64_t kMinRequestTimeoutMs = 1000;
constexpr uint64_t kMaxRequestTimeoutMs = 86400000;

bool IsValidRequestTimeoutMs(uint64_t value) noexcept {
    return value == 0 || (value >= kMinRequestTimeoutMs && value <= kMaxRequestTimeoutMs);
}
constexpr uint64_t kMinStreamStallMs = 100;
constexpr uint64_t kMaxStreamStallMs = 300000;
constexpr uint64_t kMinStreamBufferBytes = 32768;
constexpr uint64_t kMaxStreamBufferBytes = 16 * 1024 * 1024;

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
           llmDeviceSelector == other.llmDeviceSelector &&
           dpDevices == other.dpDevices &&
           pdPrefillDevices == other.pdPrefillDevices &&
           pdDecodeDevices == other.pdDecodeDevices &&
           pdMinPrefillTokens == other.pdMinPrefillTokens &&
           mediaDeviceSelector == other.mediaDeviceSelector &&
           processPriority == other.processPriority &&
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

std::filesystem::path CurrentServerExecutablePath() {
#ifndef _WIN32
    std::error_code error;
    const auto path = std::filesystem::read_symlink("/proc/self/exe", error);
    return error ? std::filesystem::path{} : path.lexically_normal();
#else
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;) {
        const DWORD copied = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (copied == 0) {
            return {};
        }
        if (copied < buffer.size()) {
            return std::filesystem::path(std::wstring(buffer.data(), copied)).lexically_normal();
        }
        if (buffer.size() > (std::numeric_limits<DWORD>::max)() / 2) {
            return {};
        }
        buffer.resize(buffer.size() * 2);
    }
#endif
}

std::filesystem::path DefaultConfigPath() {
    const auto exePath = CurrentServerExecutablePath();
    if (exePath.empty()) return std::filesystem::path(L"aila-server.json");
    return (exePath.parent_path() / L"aila-server.json").lexically_normal();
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
            if (spec.is_mlx_affine()) {
                if (detail) {
                    *detail = "model_type=" + spec.model_type + ", mlx_affine_" +
                              std::to_string(spec.quantization.bits) + "bit";
                }
                return std::string("qwen3_nf4");
            }
            if (!spec.is_quantized()) {
                if (detail) *detail = "model_type=" + spec.model_type + ", bf16";
                return std::string("qwen3_bf16");
            }
            if (detail) *detail = "unsupported quantized Qwen3 dense checkpoint";
            return std::nullopt;
        case ModelFamily::Qwen35Hybrid: {
            if (spec.is_bitsandbytes_4bit()) {
                if (detail) {
                    *detail = "model_type=" + spec.model_type + ", bnb_nf4" +
                              (spec.has_vision() ? ", vision" : "");
                }
                return std::string("qwen35_nf4");
            }
            if (spec.is_mlx_affine()) {
                if (detail) {
                    *detail = "model_type=" + spec.model_type + ", mlx_affine_" +
                              std::to_string(spec.quantization.bits) + "bit" +
                              (spec.has_vision() ? ", vision" : "");
                }
                return std::string("qwen35_nf4");
            }
            if (!spec.is_quantized()) {
                if (detail) {
                    *detail = "model_type=" + spec.model_type + ", bf16" +
                              (spec.has_vision() ? ", vision" : "");
                }
                return std::string("qwen35_bf16");
            }
            if (detail) *detail = "unsupported quantized Qwen3.5 checkpoint";
            return std::nullopt;
        }
        case ModelFamily::Qwen4Exp:
            if (spec.is_bitsandbytes_4bit()) {
                if (detail) {
                    *detail = "model_type=" + spec.model_type + ", bnb_nf4" +
                              (spec.has_vision() ? ", vision" : "");
                }
                return std::string("qwen4exp_nf4");
            }
            if (spec.is_mlx_affine() && spec.quantization.bits == 4 && spec.quantization.group_size == 64) {
                if (detail) {
                    *detail = "model_type=" + spec.model_type + ", mlx_affine_4bit";
                }
                return std::string("qwen4exp_nf4");
            }
            if (detail) *detail = "Qwen4Exp server backend requires bitsandbytes 4-bit NF4 or MLX 4-bit weights";
            return std::nullopt;
        case ModelFamily::MuseGlimmer:
            if (spec.is_mlx_affine() && spec.quantization.bits == 4 && spec.quantization.group_size == 64) {
                if (detail) *detail = "model_type=" + spec.model_type + ", mlx4_g64";
                return std::string("muse_glimmer_mlx4");
            }
            if (detail) *detail = "MuseGlimmer server backend requires MLX affine 4-bit (group_size=64) weights";
            return std::nullopt;
        case ModelFamily::MistralLarge5:
            if (spec.is_mlx_mxfp4()) {
                if (detail) *detail = "model_type=" + spec.model_type + ", mxfp4";
                return std::string("mistral_large5_mxfp4");
            }
            if (detail) *detail = "MistralLarge5 server backend requires MXFP4 weights";
            return std::nullopt;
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
        case ModelFamily::VoxCPM2:
            if (detail) *detail = "model_type=" + spec.model_type;
            return std::string("voxcpm2");
        case ModelFamily::Yolo26:
            if (detail) *detail = "yolo26";
            return std::string("yolo26");
        default:
            if (detail) *detail = "unsupported model family: " + spec.model_type;
            return std::nullopt;
    }
}

namespace {

std::string LowerAsciiCopy(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const unsigned char ch : value) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

bool ContainsAsciiInsensitive(std::string_view haystack, std::string_view needle) {
    return LowerAsciiCopy(haystack).find(LowerAsciiCopy(needle)) != std::string::npos;
}

bool IsReservedRestartEnvKey(std::string_view key) noexcept {
    constexpr std::string_view kReservedApiKey = "aila_server_api_key";
    if (key.size() != kReservedApiKey.size()) return false;
    for (size_t i = 0; i < key.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(key[i]);
        const unsigned char lower = (ch >= 'A' && ch <= 'Z')
            ? static_cast<unsigned char>(ch + ('a' - 'A'))
            : ch;
        if (lower != static_cast<unsigned char>(kReservedApiKey[i])) return false;
    }
    return true;
}

bool IsGenericDirectoryName(std::string_view lowerName) noexcept {
    return lowerName.empty() || lowerName == "." || lowerName == ".." ||
           lowerName == "model" || lowerName == "models" ||
           lowerName == "checkpoint" || lowerName == "checkpoints" ||
           lowerName == "weights" || lowerName == "hf" ||
           lowerName == "export" || lowerName == "aila" ||
           lowerName == "latest" || lowerName == "final" || lowerName == "current";
}

std::filesystem::path CleanDirectoryPathForName(const std::filesystem::path& dir) {
    if (dir.empty()) return {};
    std::error_code ec;
    const auto abs = std::filesystem::absolute(dir, ec);
    const auto norm = (ec ? dir : abs).lexically_normal();
    auto native = norm.native();
    while (native.size() > 1 && (native.back() == L'\\' || native.back() == L'/')) {
        if (native.size() == 3 && native[1] == L':') break;
        native.pop_back();
    }
    return std::filesystem::path(native);
}

void TrimModelIdEdges(std::string& value) {
    while (!value.empty() && (value.front() == '-' || value.front() == '.' || value.front() == '_')) {
        value.erase(value.begin());
    }
    while (!value.empty() && (value.back() == '-' || value.back() == '.' || value.back() == '_')) {
        value.pop_back();
    }
}

} // namespace

std::string DefaultFallbackModelId(std::string_view backend) {
    if (backend == "qwen3_nf4" || backend == "qwen3_bf16") return "qwen3";
    if (backend == "qwen35_nf4" || backend == "qwen35_bf16") return "qwen3.5";
    if (backend == "qwen4exp_nf4") return "qwen4exp";
    if (backend == "muse_glimmer_mlx4") return "muse-glimmer";
    if (backend == "mistral_large5_mxfp4") return "mistral-large5";
    if (backend == "diffusion_gemma_nf4") return "diffusion-gemma";
    if (backend == "qwen3_asr") return "qwen3-asr";
    if (backend == "qwen3_forced_aligner") return "qwen3-forced-aligner";
    if (backend == "qwen3_tts") return "qwen3-tts";
    if (backend == "voxcpm2") return "voxcpm2";
    if (backend == "yolo26") return "yolo26";
    if (backend == "multimodal") return "aila-multimodal";
    return "qwen3.5";
}

std::string SanitizeModelId(std::string_view raw) {
    std::string out;
    out.reserve(std::min<size_t>(raw.size(), 128));
    bool lastDash = false;
    for (const unsigned char ch : raw) {
        const bool allowed =
            (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-';
        if (allowed) {
            out.push_back(static_cast<char>(ch));
            lastDash = (ch == '-');
        } else if (!lastDash && !out.empty()) {
            out.push_back('-');
            lastDash = true;
        }
    }
    TrimModelIdEdges(out);
    if (out.size() > 128) {
        out.resize(128);
        TrimModelIdEdges(out);
    }
    return out;
}

std::string DeriveDefaultModelId(const std::filesystem::path& modelDir,
                                 std::string_view backend) {
    if (modelDir.empty()) {
        return DefaultFallbackModelId(backend);
    }
    const auto clean = CleanDirectoryPathForName(modelDir);
    const std::string leafRaw = clean.filename().u8string();
    const std::string parentRaw = clean.parent_path().filename().u8string();

    std::string cand = SanitizeModelId(leafRaw);
    if (cand.empty() || IsGenericDirectoryName(LowerAsciiCopy(cand))) {
        std::string parentCand = SanitizeModelId(parentRaw);
        if (!parentCand.empty() && !IsGenericDirectoryName(LowerAsciiCopy(parentCand))) {
            cand = std::move(parentCand);
        } else {
            cand.clear();
        }
    }

    if (backend == "yolo26" && !cand.empty() && !ContainsAsciiInsensitive(cand, "yolo")) {
        cand = "yolo26-" + cand;
        if (cand.size() > 128) {
            cand.resize(128);
            TrimModelIdEdges(cand);
        }
    }

    if (IsValidModelId(cand)) {
        return cand;
    }
    return DefaultFallbackModelId(backend);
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

bool IsConcreteBackend(std::string_view value) noexcept {
    return value == "qwen3_nf4" || value == "qwen3_bf16" || value == "qwen35_nf4" ||
           value == "qwen35_bf16" || value == "qwen4exp_nf4" || value == "muse_glimmer_mlx4" || value == "mistral_large5_mxfp4" || value == "diffusion_gemma_nf4" ||
           value == "qwen3_asr" || value == "qwen3_forced_aligner" || value == "qwen3_tts" || value == "voxcpm2" ||
           value == "yolo26";
}

bool IsValidBackend(std::string_view value) noexcept {
    return value == "auto" || IsConcreteBackend(value);
}

bool IsValidKvType(std::string_view value) noexcept {
    return value == "auto" || value == "bf16" || value == "int8";
}

// ONEAPI_DEVICE_SELECTOR values such as "level_zero:0" or "level_zero:gpu:1".
// Empty means "inherit the server process environment".
bool IsValidDeviceSelector(std::string_view value) noexcept {
    if (value.empty()) return true;
    if (value.size() > 256 || !ValidUtf8(value)) return false;
    for (const unsigned char ch : value) {
        const bool ok = (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                        (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.' ||
                        ch == ':' || ch == ',' || ch == '*' || ch == '+' || ch == ';' || ch == '!';
        if (!ok) return false;
    }
    return true;
}

std::vector<std::string> ParseDeviceSelectorList(
    std::string_view value, std::string_view flagName, size_t minCount, size_t maxCount) {
    if (value.empty()) return {};
    if (value.size() > 512 || !ValidUtf8(value)) {
        throw std::invalid_argument("Invalid " + std::string(flagName) + " specification");
    }
    std::vector<std::string> selectors;
    size_t pos = 0;
    while (pos <= value.size()) {
        const size_t sep = value.find(',', pos);
        std::string_view tok = (sep == std::string_view::npos)
            ? value.substr(pos)
            : value.substr(pos, sep - pos);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
        if (tok.empty()) {
            throw std::invalid_argument("Invalid " + std::string(flagName) + " list (empty entry): " + std::string(value));
        }
        bool allDigits = true;
        for (unsigned char ch : tok) {
            if (ch < '0' || ch > '9') {
                allDigits = false;
                break;
            }
        }
        if (allDigits) {
            uint64_t idx = 0;
            const auto rc = std::from_chars(tok.data(), tok.data() + tok.size(), idx);
            if (rc.ec != std::errc{} || rc.ptr != tok.data() + tok.size() || idx > 64) {
                throw std::invalid_argument("Invalid GPU index in " + std::string(flagName) + " (expected 0..64): " + std::string(tok));
            }
            selectors.push_back("level_zero:" + std::to_string(idx));
        } else {
            if (tok.find(':') == std::string_view::npos || tok.find(',') != std::string_view::npos ||
                !IsValidDeviceSelector(tok)) {
                throw std::invalid_argument(
                    "Invalid device selector in " + std::string(flagName) +
                    " (expected GPU index 0..64 or ONEAPI_DEVICE_SELECTOR): " + std::string(tok));
            }
            selectors.emplace_back(tok);
        }
        if (selectors.size() > maxCount) {
            throw std::invalid_argument(std::string(flagName) + " supports at most " + std::to_string(maxCount) + " workers");
        }
        if (sep == std::string_view::npos) break;
        pos = sep + 1;
    }
    if (selectors.size() < minCount) {
        throw std::invalid_argument(std::string(flagName) + " requires at least " + std::to_string(minCount) + " device(s)");
    }
    return selectors;
}

std::vector<std::string> ParseDpDeviceSelectors(std::string_view value) {
    return ParseDeviceSelectorList(value, "--dp-devices", 2, 16);
}

std::vector<std::string> ParsePdDeviceSelectors(std::string_view value, std::string_view flagName) {
    return ParseDeviceSelectorList(value, flagName, 1, 8);
}

bool IsValidDpDevicesSpec(std::string_view value) noexcept {
    try {
        (void)ParseDpDeviceSelectors(value);
        return true;
    } catch (...) {
        return false;
    }
}

bool IsValidPdDevicesSpec(std::string_view value, std::string_view flagName) noexcept {
    try {
        (void)ParsePdDeviceSelectors(value, flagName);
        return true;
    } catch (...) {
        return false;
    }
}

bool IsValidMtpMode(std::string_view value) noexcept {
    return value == "auto" || value == "on" || value == "off";
}

bool IsValidProcessPriority(std::string_view value) noexcept {
    return value == "normal" || value == "above_normal" || value == "high";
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

bool IsAuthorizedRequest(std::string_view authHeader, std::string_view xApiKeyHeader, std::string_view expectedApiKey) noexcept {
    if (expectedApiKey.empty()) return true;
    // If Authorization header is present, validate it strictly so a wrong Bearer token
    // is never silently overridden by another header.
    if (!authHeader.empty()) {
        return IsAuthorizedBearerHeader(authHeader, expectedApiKey);
    }
    if (!xApiKeyHeader.empty()) {
        size_t begin = 0;
        size_t end = xApiKeyHeader.size();
        while (begin < end && (xApiKeyHeader[begin] == ' ' || xApiKeyHeader[begin] == '	')) ++begin;
        while (end > begin && (xApiKeyHeader[end - 1] == ' ' || xApiKeyHeader[end - 1] == '	')) --end;
        const std::string_view key = xApiKeyHeader.substr(begin, end - begin);
        if (!key.empty()) return ConstantTimeEqual(key, expectedApiKey);
    }
    return false;
}

bool IsStateChangingApiPath(std::string_view path) noexcept {
    return path == "/api/config" || path == "/api/restart" || path == "/api/cache/lock";
}

bool RequiresHostHeaderValidation(std::string_view path) noexcept {
    // /healthz is a minimal unauthenticated liveness probe exposing only
    // status/initializing/auth_required; every other matched endpoint requires
    // Host header validation to prevent DNS rebinding.
    return path != "/healthz";
}

namespace {

std::string_view TrimOws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

bool AsciiEqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + ('a' - 'A')) : cb;
        if (la != lb) return false;
    }
    return true;
}

std::string_view UnwrapIpv6Brackets(std::string_view host) noexcept {
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        return host.substr(1, host.size() - 2);
    }
    return host;
}

bool IsLoopbackHost(std::string_view host) noexcept {
    const std::string_view bare = UnwrapIpv6Brackets(host);
    return bare == "127.0.0.1" || bare == "::1" || AsciiEqualsIgnoreCase(bare, "localhost");
}

bool IsWildcardBindHost(std::string_view host) noexcept {
    const std::string_view bare = UnwrapIpv6Brackets(host);
    return bare == "0.0.0.0" || bare == "::";
}

struct ParsedAuthority {
    std::string_view host; // unwrapped IPv6 or hostname/IPv4
    uint16_t port = 0;
};

bool ParseHostAndPort(std::string_view authority, uint16_t defaultPort, ParsedAuthority& out) noexcept {
    authority = TrimOws(authority);
    if (authority.empty() || authority.size() > 512) return false;
    for (const unsigned char ch : authority) {
        if (ch <= 0x20 || ch == 0x7f || ch == '/' || ch == '?' || ch == '#' || ch == '@' || ch == '\\') {
            return false;
        }
    }

    std::string_view hostPart;
    std::string_view portPart;
    if (authority.front() == '[') {
        const size_t close = authority.find(']');
        if (close == std::string_view::npos || close == 1) return false;
        hostPart = authority.substr(1, close - 1);
        const std::string_view rest = authority.substr(close + 1);
        if (!rest.empty()) {
            if (rest.front() != ':' || rest.size() == 1) return false;
            portPart = rest.substr(1);
        }
    } else {
        const size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos && authority.find(':') == colon) {
            hostPart = authority.substr(0, colon);
            portPart = authority.substr(colon + 1);
            if (portPart.empty()) return false;
        } else if (colon != std::string_view::npos) {
            // Unbracketed IPv6 in Host/Origin header is invalid per RFC 3986.
            return false;
        } else {
            hostPart = authority;
        }
    }

    if (hostPart.empty()) return false;
    uint16_t parsedPort = defaultPort;
    if (!portPart.empty()) {
        uint32_t acc = 0;
        for (const char ch : portPart) {
            if (ch < '0' || ch > '9') return false;
            acc = acc * 10u + static_cast<uint32_t>(ch - '0');
            if (acc > 65535u) return false;
        }
        if (acc == 0u) return false;
        parsedPort = static_cast<uint16_t>(acc);
    }

    out.host = hostPart;
    out.port = parsedPort;
    return true;
}

bool ParseOriginUrl(std::string_view origin, std::string_view& schemeOut, ParsedAuthority& authOut) noexcept {
    origin = TrimOws(origin);
    if (origin.empty() || AsciiEqualsIgnoreCase(origin, "null")) return false;
    const size_t sep = origin.find("://");
    if (sep == std::string_view::npos || sep == 0) return false;
    const std::string_view scheme = origin.substr(0, sep);
    uint16_t defaultPort = 0;
    if (AsciiEqualsIgnoreCase(scheme, "http")) {
        defaultPort = 80;
    } else if (AsciiEqualsIgnoreCase(scheme, "https")) {
        defaultPort = 443;
    } else {
        return false;
    }
    const std::string_view authority = origin.substr(sep + 3);
    if (!ParseHostAndPort(authority, defaultPort, authOut)) {
        return false;
    }
    schemeOut = scheme;
    return true;
}

bool HostMatchesBoundHost(std::string_view requestHost, std::string_view boundHost) noexcept {
    const std::string_view bareBound = UnwrapIpv6Brackets(boundHost);
    if (bareBound.empty()) return false;
    if (IsWildcardBindHost(bareBound)) {
        return true;
    }
    if (AsciiEqualsIgnoreCase(requestHost, bareBound)) {
        return true;
    }
    if (IsLoopbackHost(bareBound) && IsLoopbackHost(requestHost)) {
        return true;
    }
    return false;
}

} // namespace

bool IsAllowedHostHeader(std::string_view hostHeader,
                         std::string_view boundHost,
                         uint16_t boundPort) noexcept {
    ParsedAuthority parsed;
    if (!ParseHostAndPort(hostHeader, 80, parsed)) {
        return false;
    }
    if (parsed.port != boundPort) {
        return false;
    }
    return HostMatchesBoundHost(parsed.host, boundHost);
}

bool IsHostHeaderAllowedForPath(std::string_view path,
                                std::string_view hostHeader,
                                std::string_view boundHost,
                                uint16_t boundPort) noexcept {
    if (!RequiresHostHeaderValidation(path)) {
        return true;
    }
    return IsAllowedHostHeader(hostHeader, boundHost, boundPort);
}

bool IsAllowedOriginHeader(std::string_view originHeader,
                           std::string_view boundHost,
                           uint16_t boundPort,
                           std::string_view corsOrigin,
                           bool isAdminEndpoint,
                           std::string_view hostHeader) noexcept {
    std::string_view reqScheme;
    ParsedAuthority reqAuth;
    if (!ParseOriginUrl(originHeader, reqScheme, reqAuth)) {
        return false;
    }
    // Same-origin match against the plaintext HTTP/1.1 bound listener.
    if (AsciiEqualsIgnoreCase(reqScheme, "http") && reqAuth.port == boundPort) {
        if (IsWildcardBindHost(boundHost)) {
            ParsedAuthority hostAuth;
            if (ParseHostAndPort(hostHeader, 80, hostAuth) &&
                hostAuth.port == boundPort &&
                (AsciiEqualsIgnoreCase(reqAuth.host, hostAuth.host) ||
                 (IsLoopbackHost(hostAuth.host) && IsLoopbackHost(reqAuth.host)))) {
                return true;
            }
        } else if (HostMatchesBoundHost(reqAuth.host, boundHost)) {
            return true;
        }
    }
    // Configured explicit CORS allowlist match.
    if (IsCorsEnabled(corsOrigin)) {
        if (corsOrigin == "*") {
            return !isAdminEndpoint;
        }
        std::string_view cfgScheme;
        ParsedAuthority cfgAuth;
        if (ParseOriginUrl(corsOrigin, cfgScheme, cfgAuth)) {
            if (AsciiEqualsIgnoreCase(reqScheme, cfgScheme) &&
                reqAuth.port == cfgAuth.port &&
                AsciiEqualsIgnoreCase(reqAuth.host, cfgAuth.host)) {
                return true;
            }
        }
    }
    return false;
}

bool ShouldAttachCorsHeaders(std::string_view path,
                             std::string_view corsOrigin,
                             std::string_view requestOrigin,
                             std::string_view boundHost,
                             uint16_t boundPort,
                             std::string_view hostHeader) noexcept {
    if (!IsCorsEnabled(corsOrigin)) {
        return false;
    }
    const bool isAdminPath = IsStateChangingApiPath(path) ||
        (path.size() >= 5 && path.substr(0, 5) == "/api/");
    if (corsOrigin == "*" && isAdminPath) {
        return false;
    }
    const std::string_view trimmedOrigin = TrimOws(requestOrigin);
    if (!trimmedOrigin.empty()) {
        return IsAllowedOriginHeader(trimmedOrigin, boundHost, boundPort, corsOrigin, isAdminPath, hostHeader);
    }
    return true;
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
                     "backend must be auto, qwen3_nf4, qwen3_bf16, qwen35_nf4, qwen35_bf16, qwen4exp_nf4, muse_glimmer_mlx4, mistral_large5_mxfp4, diffusion_gemma_nf4, qwen3_asr, qwen3_forced_aligner, qwen3_tts, voxcpm2 or yolo26");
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
    if (config.kvType == "int8" && config.backend != "qwen4exp_nf4" && config.backend != "auto") {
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
    if (config.prefillChunkSize < 1 || config.prefillChunkSize > 8192) {
        InvalidParam("restart_required.prefill_chunk_size", "prefill_chunk_size must be in 1..8192");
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
    config.backend = options.configuredBackend;
    config.kvType = options.configuredKvType;
    config.llmDeviceSelector = options.llmDeviceSelector;
    config.dpDevices = options.dpDevices;
    config.pdPrefillDevices = options.pdPrefillDevices;
    config.pdDecodeDevices = options.pdDecodeDevices;
    config.pdMinPrefillTokens = options.pdMinPrefillTokens;
    config.mediaDeviceSelector = options.mediaDeviceSelector;
    config.processPriority = options.processPriority;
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

uint32_t EffectiveMaxNewTokens(uint32_t configured, uint32_t ceiling) noexcept {
    const uint32_t safeCeiling = std::max<uint32_t>(1, ceiling);
    if (configured == 0 || configured > safeCeiling) {
        return safeCeiling;
    }
    return configured;
}

size_t EffectiveMaxBodyBytes(uint64_t configured, uint32_t maxContextTokens) noexcept {
    if (configured != 0) {
        const uint64_t clamped = std::clamp<uint64_t>(configured, kMinBodyBytes, kMaxBodyBytes);
        return static_cast<size_t>(clamped);
    }
    // Auto scale: ~64 bytes/token accommodates multi-turn agent tool schemas,
    // JSON escaping, and UTF-8 prompt overhead across 4K..1M contexts
    // (4K..32K -> 2 MiB, 64K -> 4 MiB, 128K -> 8 MiB, 256K -> 16 MiB,
    // 512K and above saturate at the 32 MiB cap).
    const uint64_t estimated = static_cast<uint64_t>(std::max<uint32_t>(1, maxContextTokens)) * 64ULL;
    const uint64_t clamped = std::clamp<uint64_t>(estimated, kDefaultAutoMinBodyBytes, kMaxBodyBytes);
    return static_cast<size_t>(clamped);
}

size_t EffectiveMaxOutputBytes(uint64_t configured, uint32_t effectiveMaxNewTokens) noexcept {
    if (configured != 0) {
        const uint64_t clamped = std::clamp<uint64_t>(configured, kMinOutputBytes, kMaxOutputBytes);
        return static_cast<size_t>(clamped);
    }
    // Auto scale: ~256 bytes/token accommodates full OpenAI SSE JSON envelopes
    // (~220 B/token) plus UTF-8 and JSON escaping overhead across 4K..1M outputs.
    const uint64_t estimated = static_cast<uint64_t>(std::max<uint32_t>(1, effectiveMaxNewTokens)) * 256ULL;
    const uint64_t clamped = std::clamp<uint64_t>(estimated, kDefaultAutoMinOutputBytes, kMaxOutputBytes);
    return static_cast<size_t>(clamped);
}

void ApplyImmediateConfig(const ImmediateConfig& immediate, ServerOptions& options, ChatSettings& chat,
                          uint32_t maxNewTokensCeiling) {
    options.modelId = immediate.modelId;
    options.logLevel = immediate.logLevel;
    options.defaultTemperature = immediate.defaultTemperature;
    options.maxNewTokens = immediate.maxNewTokens;
    options.maxBodyBytes = static_cast<size_t>(immediate.maxBodyBytes);
    options.maxOutputBytes = static_cast<size_t>(immediate.maxOutputBytes);
    options.requestTimeout = std::chrono::milliseconds(immediate.requestTimeoutMs);
    options.streamStallTimeout = std::chrono::milliseconds(immediate.streamStallMs);
    options.streamBufferBytes = static_cast<size_t>(immediate.streamBufferBytes);

    const uint32_t ceiling = maxNewTokensCeiling > 0
        ? maxNewTokensCeiling
        : (chat.maxContextTokens > 1 ? (chat.maxContextTokens - 1) : 1);
    const uint32_t effectiveMaxNew = EffectiveMaxNewTokens(immediate.maxNewTokens, ceiling);
    chat.modelId = immediate.modelId;
    chat.defaultTemperature = immediate.defaultTemperature;
    chat.maxNewTokens = effectiveMaxNew;
    chat.maxBodyBytes = EffectiveMaxBodyBytes(immediate.maxBodyBytes, chat.maxContextTokens);
    chat.maxOutputBytes = EffectiveMaxOutputBytes(immediate.maxOutputBytes, effectiveMaxNew);
}

namespace {

std::filesystem::path DefaultWorkerExecutable() {
    const auto exePath = CurrentServerExecutablePath();
    if (exePath.empty()) {
        return {};
    }
    const auto exeDir = exePath.parent_path();
    const auto splitWorker = (exeDir / L"aila_runtime" / AILA_WORKER_FILE_NAME).lexically_normal();
    std::error_code ec;
    if (std::filesystem::is_regular_file(splitWorker, ec)) {
        return splitWorker;
    }
    const auto siblingWorker = (exeDir / AILA_WORKER_FILE_NAME).lexically_normal();
    if (std::filesystem::is_regular_file(siblingWorker, ec)) {
        return siblingWorker;
    }
    return {};
}

uint64_t ParseCliUnsigned(std::string_view text, uint64_t minimum, uint64_t maximum, std::string_view name) {
    uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        value < minimum || value > maximum) {
        throw std::invalid_argument("Invalid " + std::string(name) + " (expected integer in " +
                                    std::to_string(minimum) + ".." + std::to_string(maximum) + ")");
    }
    return value;
}

double ParseCliTemperature(std::string_view value) {
    if (value.empty() ||
        std::isspace(static_cast<unsigned char>(value.front())) ||
        std::isspace(static_cast<unsigned char>(value.back()))) {
        throw std::invalid_argument("Invalid --default-temperature");
    }
    const std::string copy(value);
    char* end = nullptr;
    const double parsed = std::strtod(copy.c_str(), &end);
    if (!end || *end != '\0' || !IsValidTemperature(parsed)) {
        throw std::invalid_argument("Invalid --default-temperature (expected finite number in 0..2)");
    }
    return parsed;
}

enum class CliArgKind { None, Required };

struct CliOptionDef {
    std::string_view flag;
    std::string_view alias;
    CliArgKind argKind;
    std::string_view label;
    std::string_view description;
};

constexpr CliOptionDef kCliOptions[] = {
    {"--help", "-h", CliArgKind::None, "--help, -h",
     "Show this help message and exit"},
    {"--model", {}, CliArgKind::Required, "--model PATH",
     "LLM (or single-modality) model directory"},
    {"--worker", {}, CliArgKind::Required, "--worker PATH",
     "Path to " AILA_WORKER_TEXT " (default: " AILA_SPLIT_WORKER_TEXT " or sibling " AILA_WORKER_TEXT ")"},
    {"--config", {}, CliArgKind::Required, "--config PATH",
     "Persistent JSON config file (default: aila-server.json beside " AILA_SERVER_TEXT ")"},
    {"--backend", {}, CliArgKind::Required, "--backend NAME",
     "auto (default: infer from --model), qwen3_nf4, qwen3_bf16, qwen35_nf4, qwen35_bf16, qwen4exp_nf4, muse_glimmer_mlx4, mistral_large5_mxfp4, diffusion_gemma_nf4, qwen3_asr, qwen3_forced_aligner, qwen3_tts, voxcpm2, yolo26"},
    {"--model-id", {}, CliArgKind::Required, "--model-id NAME",
     "HTTP model name (default: sanitized model directory name; fallback per backend)"},
    {"--asr-model", {}, CliArgKind::Required, "--asr-model PATH",
     "Co-host Qwen3-ASR model directory"},
    {"--align-model", {}, CliArgKind::Required, "--align-model PATH",
     "Co-host Qwen3-ForcedAligner model directory"},
    {"--tts-model", {}, CliArgKind::Required, "--tts-model PATH",
     "Co-host Qwen3-TTS model directory"},
    {"--yolo-model", {}, CliArgKind::Required, "--yolo-model PATH",
     "Co-host YOLO26 model directory"},
    {"--asr-max-seq", {}, CliArgKind::Required, "--asr-max-seq N",
     "Max sequence length for ASR worker, 32..262144 (4096)"},
    {"--align-max-seq", {}, CliArgKind::Required, "--align-max-seq N",
     "Max sequence length for ForcedAligner worker, 32..262144 (4096)"},
    {"--tts-max-seq", {}, CliArgKind::Required, "--tts-max-seq N",
     "Max sequence length for TTS worker, 32..262144 (4096)"},
    {"--kv-type", {}, CliArgKind::Required, "--kv-type TYPE",
     "auto (default), bf16, or int8 (qwen4exp_nf4 only)"},
    {"--llm-device-selector", {}, CliArgKind::Required, "--llm-device-selector VALUE",
     "ONEAPI_DEVICE_SELECTOR for the LLM worker process only (e.g. level_zero:0; empty = inherit)"},
    {"--media-device-selector", {}, CliArgKind::Required, "--media-device-selector VALUE",
     "ONEAPI_DEVICE_SELECTOR for ASR/align/TTS/YOLO worker processes only (e.g. level_zero:1; empty = inherit)"},
    {"--process-priority", {}, CliArgKind::Required, "--process-priority LEVEL",
     "Scheduling priority for server and child workers: normal (default), above_normal, high (or AILA_SERVER_PRIORITY env)"},
    {"--host", {}, CliArgKind::Required, "--host ADDR",
     "Listen address (127.0.0.1)"},
    {"--port", {}, CliArgKind::Required, "--port N",
     "Listen port, 1..65535 (8080)"},
    {"--cors-origin", {}, CliArgKind::Required, "--cors-origin VALUE",
     "CORS Allow-Origin header (none/off, origin URL, or * with --no-webui) (none)"},
    {"--api-key", {}, CliArgKind::Required, "--api-key VALUE",
     "Optional Bearer API key (or AILA_SERVER_API_KEY env; pass \"\" to disable)"},
    {"--log-level", {}, CliArgKind::Required, "--log-level LEVEL",
     "verbose, debug, info (default), warning, error"},
    {"--log-file", {}, CliArgKind::Required, "--log-file PATH",
     "Optional UTF-8 server log file sink"},
    {"--env", {}, CliArgKind::Required, "--env KEY=VALUE",
     "Set worker/runtime environment variable (repeatable)"},
    {"--no-webui", {}, CliArgKind::None, "--no-webui",
     "Disable built-in WebUI routes and /api/{config,logs,restart}"},
    {"--open", {}, CliArgKind::None, "--open",
     "Open WebUI in default browser once HTTP listener is bound"},
    {"--tui", {}, CliArgKind::None, "--tui",
     "Launch interactive Obsidian monochrome TUI monitor alongside HTTP server"},
    {"--tui-compact", {}, CliArgKind::None, "--tui-compact",
     "Start TUI monitor with compact 2-row bipolar header"},
    {"--tui-plain", {}, CliArgKind::None, "--tui-plain",
     "Start TUI monitor in plain ASCII mode without ANSI escapes"},
    {"--tui-seam", {}, CliArgKind::Required, "--tui-seam MODE",
     "TUI diagonal seam style: block (zero-gap), smooth (Nerd Powerline), tri"},
    {"--tui-refresh-ms", {}, CliArgKind::Required, "--tui-refresh-ms N",
     "TUI telemetry poll interval ms, 50..5000 (250)"},
    {"--attach", {}, CliArgKind::Required, "--attach URL",
     "Attach standalone TUI monitor to a running AilaServer HTTP URL"},
    {"--no-warmup", {}, CliArgKind::None, "--no-warmup",
     "Skip worker init warmup during startup"},
    {"--context", {}, CliArgKind::Required, "--context N",
     "Session context capacity, 32..1048576 (4096)"},
    {"--prefill-chunk-size", {}, CliArgKind::Required, "--prefill-chunk-size N",
     "Prefill tokens per scheduler step, 1..8192 (8192 for qwen4exp_nf4, 512 otherwise)"},
    {"--mtp", "--no-mtp", CliArgKind::None, "--mtp / --no-mtp",
     "Enable or disable speculative MTP decoding (or --mtp=auto|on|off) (auto)"},
    {"--mtp-max-context", {}, CliArgKind::Required, "--mtp-max-context N",
     "Maximum context tracked by MTP, 2..1048576 (262144)"},
    {"--cpu-threads", {}, CliArgKind::Required, "--cpu-threads N",
     "Qwen4Exp CPU cold-expert thread limit, 1..18 (clamp(cores/2, 1, 8))"},
    {"--ple-host-ram", "--no-ple-host-ram", CliArgKind::None, "--ple-host-ram / --no-ple-host-ram",
     "Offload Qwen4Exp PLE N-gram lookup table into host RAM (off)"},
    {"--dflash2-model", {}, CliArgKind::Required, "--dflash2-model PATH",
     "Opt-in DFlash 2 speculative drafter directory (greedy & lossless sampling)"},
    {"--dflash2-quant", {}, CliArgKind::Required, "--dflash2-quant MODE",
     "DFlash 2 drafter weight precision: nf4/q2 (default), bf16, q1, q3"},
    {"--dflash2-gpu-codebooks", "--no-dflash2-gpu-codebooks", CliArgKind::None, "--dflash2-gpu-codebooks / --no-dflash2-gpu-codebooks",
     "Keep DFlash 2 selector codebooks in VRAM instead of host RAM (off)"},
    {"--dp-devices", {}, CliArgKind::Required, "--dp-devices SPEC",
     "Data-parallel multi-worker GPU list (e.g. 0,1 or level_zero:0,level_zero:1; spawns one LLM worker per entry with --sessions slots each)"},
    {"--pd-prefill-devices", {}, CliArgKind::Required, "--pd-prefill-devices SPEC",
     "PD disaggregation Prefill-worker GPU list (e.g. 0 or level_zero:0; pair with --pd-decode-devices)"},
    {"--pd-decode-devices", {}, CliArgKind::Required, "--pd-decode-devices SPEC",
     "PD disaggregation Decode-worker GPU list (e.g. 1 or level_zero:1; pair with --pd-prefill-devices)"},
    {"--pd-min-prefill-tokens", {}, CliArgKind::Required, "--pd-min-prefill-tokens N",
     "Smart hybrid routing threshold for PD disaggregation: uncached prompt tokens >= N offload to P-worker (256)"},
    {"--pp-devices", {}, CliArgKind::Required, "--pp-devices IDS",
     "Multi-GPU pipeline parallelism device list for Qwen4Exp (e.g. 0,1)"},
    {"--pp-split", {}, CliArgKind::Required, "--pp-split LAYERS",
     "Optional per-stage layer split for --pp-devices (e.g. 20,20)"},
    {"--pp-prefill-micro-chunk", {}, CliArgKind::Required, "--pp-prefill-micro-chunk N",
     "Prefill micro-chunk size for PP double-buffered pipelining, 0=off (auto)"},
    {"--reuse-sessions", {}, CliArgKind::Required, "--reuse-sessions 0|1",
     "Reuse exact completed token prefixes, 0/1 (1)"},
    {"--sessions", {}, CliArgKind::Required, "--sessions N",
     "Concurrent request slots, 1..8 (4; up to 8 for multi-GPU PP)"},
    {"--decode-batch-size", {}, CliArgKind::Required, "--decode-batch-size N",
     "Compatible decode rows, 1..4 and <= sessions (4)"},
    {"--max-new-tokens", {}, CliArgKind::Required, "--max-new-tokens N",
     "Per-request generation limit, 0/auto (= context - 1) or 1..1048576 (auto)"},
    {"--default-temperature", {}, CliArgKind::Required, "--default-temperature N",
     "Default temperature when omitted, 0..2 (0.6)"},
    {"--max-body-bytes", {}, CliArgKind::Required, "--max-body-bytes N",
     "Request body & rendered prompt limit, 0/auto or 65536..33554432 (auto)"},
    {"--max-output-bytes", {}, CliArgKind::Required, "--max-output-bytes N",
     "Per-request serialized output limit, 0/auto or 4096..268435456 (auto)"},
    {"--max-device-bytes", {}, CliArgKind::Required, "--max-device-bytes N",
     "Worker explicit USM device ceiling (0=unlimited)"},
    {"--max-pinned-host-bytes", {}, CliArgKind::Required, "--max-pinned-host-bytes N",
     "Worker pinned host ceiling (0=unlimited)"},
    {"--max-session-host-bytes", {}, CliArgKind::Required, "--max-session-host-bytes N",
     "Total Session host mirror payload (0=unlimited)"},
    {"--memory-sample-ms", {}, CliArgKind::Required, "--memory-sample-ms N",
     "Runtime USM samples, 0=off or 100..60000 (0)"},
    {"--stream-buffer-bytes", {}, CliArgKind::Required, "--stream-buffer-bytes N",
     "Trantor pending output gate, 32768..16777216 (524288)"},
    {"--stream-stall-ms", {}, CliArgKind::Required, "--stream-stall-ms N",
     "Slow-client SSE stall timeout ms, 100..300000 (30000)"},
    {"--request-timeout-ms", {}, CliArgKind::Required, "--request-timeout-ms N",
     "Per-request inactivity timeout ms, 0=unlimited or 1000..86400000 (0)"},
    {"--shutdown-file", {}, CliArgKind::Required, "--shutdown-file PATH",
     "Shut down when this file appears"},
    {"--report", {}, CliArgKind::Required, "--report PATH",
     "Write bounded final metrics as JSON"},
};

const CliOptionDef* FindCliOption(std::string_view name) noexcept {
    for (const auto& def : kCliOptions) {
        if (def.flag == name || (!def.alias.empty() && def.alias == name)) {
            return &def;
        }
    }
    return nullptr;
}

std::string NormalizeSavedPathField(bool presentInFile, const std::string& fileValue,
                                    const std::filesystem::path& activeNormalized) {
    if (!presentInFile) {
        return activeNormalized.u8string();
    }
    if (fileValue.empty()) {
        return {};
    }
    std::error_code ec;
    const auto fileAbs = std::filesystem::absolute(std::filesystem::u8path(fileValue), ec);
    const auto fileNorm = (ec ? std::filesystem::u8path(fileValue) : fileAbs).lexically_normal();
    if (!activeNormalized.empty() && fileNorm == activeNormalized) {
        return activeNormalized.u8string();
    }
    return fileValue;
}

#ifdef _WIN32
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
#endif

} // namespace

bool TryApplyNoValueCliFlag(std::string_view name, ServerOptions& options, ConfigPresence& cliProvided) noexcept {
    if (name == "--mtp") { options.mtp = "on"; cliProvided.mtp = true; return true; }
    if (name == "--no-mtp") { options.mtp = "off"; cliProvided.mtp = true; return true; }
    if (name == "--no-webui") { options.enableWebUi = false; cliProvided.enableWebUi = true; return true; }
    if (name == "--no-warmup") { options.warmup = false; cliProvided.warmup = true; return true; }
    if (name == "--open") { options.openBrowser = true; return true; }
    if (name == "--tui") { options.tui = true; return true; }
    if (name == "--tui-compact") { options.tuiCompact = true; return true; }
    if (name == "--tui-plain") { options.tuiPlain = true; return true; }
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

ModelSamplingDefaults ResolveModelSamplingDefaults(const std::filesystem::path& modelDirectory,
                                                   std::string_view backend) {
    ModelSamplingDefaults defaults;
    if (backend == "qwen4exp_nf4" || backend == "qwen35_nf4" || backend == "qwen35_bf16") {
        defaults.temperature = 1.0;
        defaults.topP = 0.95;
        defaults.topK = 20;
        defaults.source = "family_preset";
    } else {
        defaults.temperature = 0.6;
        defaults.topP = 0.95;
        defaults.topK = 20;
        defaults.source = "family_preset";
    }

    if (modelDirectory.empty()) {
        return defaults;
    }

    std::error_code ec;
    const auto genCfgPath = modelDirectory / "generation_config.json";
    if (!std::filesystem::is_regular_file(genCfgPath, ec)) {
        return defaults;
    }

    std::ifstream input(genCfgPath, std::ios::binary);
    if (!input.is_open()) {
        return defaults;
    }
    std::string raw((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (raw.empty() || raw.size() > kMaxConfigBytes) {
        return defaults;
    }

    Json::CharReaderBuilder builder;
    builder["collectComments"] = false;
    Json::Value root;
    std::string parseErr;
    const std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    if (!reader->parse(raw.data(), raw.data() + raw.size(), &root, &parseErr) || !root.isObject()) {
        return defaults;
    }

    // Ignore non-sampling generation configs (e.g. ASR/Aligner with do_sample=false).
    if (root.isMember("do_sample") && root["do_sample"].isBool() && !root["do_sample"].asBool()) {
        return defaults;
    }

    bool usedGenCfg = false;
    if (root.isMember("temperature") && root["temperature"].isNumeric() && !root["temperature"].isBool()) {
        const double t = root["temperature"].asDouble();
        if (IsValidTemperature(t) && t > 0.0) {
            defaults.temperature = t;
            usedGenCfg = true;
        }
    }
    if (root.isMember("top_p") && root["top_p"].isNumeric() && !root["top_p"].isBool()) {
        const double p = root["top_p"].asDouble();
        if (std::isfinite(p) && p > 0.0 && p <= 1.0 && static_cast<float>(p) > 0.0f) {
            defaults.topP = p;
            usedGenCfg = true;
        }
    }
    if (root.isMember("top_k") && root["top_k"].isIntegral() && !root["top_k"].isBool()) {
        const int64_t k = root["top_k"].asInt64();
        if (k >= 1 && k <= static_cast<int64_t>((std::numeric_limits<int32_t>::max)())) {
            defaults.topK = static_cast<uint32_t>(k);
            usedGenCfg = true;
        }
    }
    if (usedGenCfg) {
        defaults.source = "generation_config";
    }
    return defaults;
}

std::string ServerCliUsage() {
    std::string out =
        "AilaServer --model <model_dir> [--worker <" AILA_WORKER_TEXT ">] [options]\n"
        "AilaServer top [http://host:port] [--api-key KEY] [--tui-compact] [--tui-plain]\n"
        "  Value flags accept \"--<option> value\" and \"--<option>=value\"; multimodal-only mode uses --asr-model/--align-model/--tts-model/--yolo-model.\n";
    constexpr size_t kLabelWidth = 28;
    for (const auto& def : kCliOptions) {
        out += "  ";
        out += def.label;
        if (def.label.size() < kLabelWidth) {
            out.append(kLabelWidth - def.label.size(), ' ');
        } else {
            out.push_back(' ');
        }
        out += def.description;
        out.push_back('\n');
    }
    out += "Ctrl+C stops admission, cancels requests, and shuts down Worker.\n";
    return out;
}

CliParseResult ParseServerCliArgs(const std::vector<std::string>& args, ServerOptions& options) {
    CliParseResult result;
    for (size_t index = 0; index < args.size(); ++index) {
        const std::string_view arg(args[index]);
        std::string_view name = arg;
        std::string_view inlineValue;
        bool hasInlineValue = false;
        if (arg.size() > 2 && arg[0] == '-' && arg[1] == '-') {
            const size_t eq = arg.find('=');
            if (eq != std::string_view::npos) {
                name = arg.substr(0, eq);
                inlineValue = arg.substr(eq + 1);
                hasInlineValue = true;
            }
        }

        const CliOptionDef* def = FindCliOption(name);
        if (!def) {
            throw std::invalid_argument("Unknown option " + std::string(name));
        }

        if (def->flag == "--help") {
            if (hasInlineValue) {
                throw std::invalid_argument("Option " + std::string(name) + " does not accept a value");
            }
            result.helpRequested = true;
            return result;
        }

        if (def->argKind == CliArgKind::None) {
            if (hasInlineValue) {
                if (name == "--mtp") {
                    if (!IsValidMtpMode(inlineValue)) {
                        throw std::invalid_argument("Invalid --mtp (expected auto, on or off)");
                    }
                    options.mtp = std::string(inlineValue);
                    result.cliProvided.mtp = true;
                    continue;
                }
                if (name == "--dflash2-gpu-codebooks") {
                    if (inlineValue == "1" || inlineValue == "on" || inlineValue == "true") {
                        result.cliEnvOverrides["AILA_DFLASH2_GPU_CODEBOOKS"] = "1";
                        result.cliProvided.env = true;
                        continue;
                    }
                    if (inlineValue == "0" || inlineValue == "off" || inlineValue == "false") {
                        result.cliEnvOverrides["AILA_DFLASH2_GPU_CODEBOOKS"] = "0";
                        result.cliProvided.env = true;
                        continue;
                    }
                    throw std::invalid_argument("Invalid --dflash2-gpu-codebooks (expected on/off or 1/0)");
                }
                if (name == "--ple-host-ram") {
                    if (inlineValue == "1" || inlineValue == "on" || inlineValue == "true") {
                        result.cliEnvOverrides["AILA_Q4E_PLE_HOST_RAM"] = "1";
                        result.cliProvided.env = true;
                        continue;
                    }
                    if (inlineValue == "0" || inlineValue == "off" || inlineValue == "false") {
                        result.cliEnvOverrides["AILA_Q4E_PLE_HOST_RAM"] = "0";
                        result.cliProvided.env = true;
                        continue;
                    }
                    throw std::invalid_argument("Invalid --ple-host-ram (expected on/off or 1/0)");
                }
                throw std::invalid_argument("Option " + std::string(name) + " does not accept a value");
            }
            if (name == "--ple-host-ram") {
                result.cliEnvOverrides["AILA_Q4E_PLE_HOST_RAM"] = "1";
                result.cliProvided.env = true;
                continue;
            }
            if (name == "--no-ple-host-ram") {
                result.cliEnvOverrides["AILA_Q4E_PLE_HOST_RAM"] = "0";
                result.cliProvided.env = true;
                continue;
            }
            if (name == "--dflash2-gpu-codebooks") {
                result.cliEnvOverrides["AILA_DFLASH2_GPU_CODEBOOKS"] = "1";
                result.cliProvided.env = true;
                continue;
            }
            if (name == "--no-dflash2-gpu-codebooks") {
                result.cliEnvOverrides["AILA_DFLASH2_GPU_CODEBOOKS"] = "0";
                result.cliProvided.env = true;
                continue;
            }
            (void)TryApplyNoValueCliFlag(name, options, result.cliProvided);
            continue;
        }

        std::string_view value;
        if (hasInlineValue) {
            value = inlineValue;
        } else {
            if (index + 1 >= args.size()) {
                throw std::invalid_argument("Missing value for " + std::string(name));
            }
            value = args[++index];
        }

        if (TryApplyValueCliFlag(name, value, options, result.cliProvided)) continue;

        if (name == "--worker") {
            if (value.empty()) throw std::invalid_argument("Invalid --worker (path cannot be empty)");
            options.workerExecutable = std::filesystem::u8path(std::string(value));
        } else if (name == "--config") {
            if (value.empty()) throw std::invalid_argument("Invalid --config");
            result.cliConfigPath = std::filesystem::u8path(std::string(value));
            result.configProvided = true;
        } else if (name == "--model") {
            options.modelDirectory = std::filesystem::u8path(std::string(value));
            result.cliProvided.model = true;
        } else if (name == "--asr-model") {
            options.asrModelDirectory = std::filesystem::u8path(std::string(value));
            result.cliProvided.asrModel = true;
        } else if (name == "--align-model") {
            options.alignModelDirectory = std::filesystem::u8path(std::string(value));
            result.cliProvided.alignModel = true;
        } else if (name == "--tts-model") {
            options.ttsModelDirectory = std::filesystem::u8path(std::string(value));
            result.cliProvided.ttsModel = true;
        } else if (name == "--yolo-model") {
            options.yoloModelDirectory = std::filesystem::u8path(std::string(value));
            result.cliProvided.yoloModel = true;
        } else if (name == "--asr-max-seq") {
            options.asrMaxSeq = static_cast<uint32_t>(ParseCliUnsigned(value, 32, 262144, name));
            result.cliProvided.asrMaxSeq = true;
        } else if (name == "--align-max-seq") {
            options.alignMaxSeq = static_cast<uint32_t>(ParseCliUnsigned(value, 32, 262144, name));
            result.cliProvided.alignMaxSeq = true;
        } else if (name == "--tts-max-seq") {
            options.ttsMaxSeq = static_cast<uint32_t>(ParseCliUnsigned(value, 32, 262144, name));
            result.cliProvided.ttsMaxSeq = true;
        } else if (name == "--log-level") {
            const auto parsedLevel = TryParseLogLevel(value);
            if (!parsedLevel) throw std::invalid_argument("Invalid --log-level: " + std::string(value));
            options.logLevel = CanonicalLogLevelName(*parsedLevel);
            result.cliProvided.logLevel = true;
        } else if (name == "--log-file") {
            options.logFile = std::filesystem::u8path(std::string(value));
            result.cliProvided.logFile = true;
        } else if (name == "--env") {
            const auto eq = value.find('=');
            if (eq == std::string_view::npos || eq == 0) {
                throw std::invalid_argument("Invalid --env (expected KEY=VALUE): " + std::string(value));
            }
            const std::string envKey(value.substr(0, eq));
            const std::string envVal(value.substr(eq + 1));
            if (!IsValidEnvKey(envKey)) {
                throw std::invalid_argument("Invalid --env key: " + envKey);
            }
            if (!IsValidEnvValue(envVal)) {
                throw std::invalid_argument("Invalid --env value for: " + envKey);
            }
            result.cliEnvOverrides[envKey] = envVal;
            result.cliProvided.env = true;
        } else if (name == "--backend") {
            options.configuredBackend = std::string(value);
            result.cliProvided.backend = true;
        } else if (name == "--kv-type") {
            options.configuredKvType = std::string(value);
            result.cliProvided.kvType = true;
        } else if (name == "--llm-device-selector") {
            if (!IsValidDeviceSelector(value)) {
                throw std::invalid_argument("Invalid --llm-device-selector (expected a ONEAPI_DEVICE_SELECTOR value without whitespace)");
            }
            options.llmDeviceSelector = std::string(value);
            result.cliProvided.llmDeviceSelector = true;
        } else if (name == "--media-device-selector") {
            if (!IsValidDeviceSelector(value)) {
                throw std::invalid_argument("Invalid --media-device-selector (expected a ONEAPI_DEVICE_SELECTOR value without whitespace)");
            }
            options.mediaDeviceSelector = std::string(value);
            result.cliProvided.mediaDeviceSelector = true;
        } else if (name == "--process-priority") {
            if (!IsValidProcessPriority(value)) {
                throw std::invalid_argument("--process-priority must be normal, above_normal or high");
            }
            options.processPriority = std::string(value);
            result.cliProvided.processPriority = true;
        } else if (name == "--model-id") {
            if (!IsValidModelId(value)) {
                throw std::invalid_argument("--model-id must contain 1..128 ASCII model-name characters");
            }
            options.modelId = std::string(value);
            result.cliProvided.modelId = true;
        } else if (name == "--host") {
            if (!IsValidHost(value)) throw std::invalid_argument("Invalid --host");
            options.host = std::string(value);
            result.cliProvided.host = true;
        } else if (name == "--port") {
            options.port = static_cast<uint16_t>(ParseCliUnsigned(value, 1, 65535, name));
            result.cliProvided.port = true;
        } else if (name == "--context") {
            options.contextTokens = static_cast<uint32_t>(ParseCliUnsigned(value, 32, 1048576, name));
            result.cliProvided.context = true;
        } else if (name == "--prefill-chunk-size") {
            options.prefillChunkSize = static_cast<uint32_t>(ParseCliUnsigned(value, 1, 8192, name));
            result.cliProvided.prefillChunkSize = true;
        } else if (name == "--mtp-max-context") {
            options.mtpMaxContext = static_cast<uint32_t>(ParseCliUnsigned(value, 2, 1048576, name));
            result.cliProvided.mtpMaxContext = true;
        } else if (name == "--cpu-threads") {
            const uint64_t threads = ParseCliUnsigned(value, 1, 18, name);
            result.cliEnvOverrides["AILA_Q4E_CPU_THREADS"] = std::to_string(threads);
            result.cliProvided.env = true;
        } else if (name == "--dflash2-model") {
            if (value.empty()) {
                throw std::invalid_argument("--dflash2-model must not be empty");
            }
            result.cliEnvOverrides["AILA_DFLASH2_MODEL"] = std::string(value);
            result.cliProvided.env = true;
        } else if (name == "--dflash2-quant") {
            std::string ql(value);
            std::transform(ql.begin(), ql.end(), ql.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (ql != "nf4" && ql != "bf16" && ql != "q0" && ql != "q1" && ql != "q2" && ql != "q3" &&
                ql != "mlx2" && ql != "mlx3" && ql != "mlx4" && ql != "mlx4-all" && ql != "mlx4-all-linear" &&
                ql != "mlx5" && ql != "mlx6" && ql != "mlx8") {
                throw std::invalid_argument(
                    "Invalid --dflash2-quant (expected nf4, bf16, q1, q2, q3, mlx2, mlx3, mlx4, mlx4-all, mlx5, mlx6 or mlx8)");
            }
            result.cliEnvOverrides["AILA_DFLASH2_QUANT"] = std::string(value);
            result.cliProvided.env = true;
        } else if (name == "--dp-devices") {
            (void)ParseDpDeviceSelectors(value);
            options.dpDevices = std::string(value);
            result.cliProvided.dpDevices = true;
        } else if (name == "--pd-prefill-devices") {
            (void)ParsePdDeviceSelectors(value, "--pd-prefill-devices");
            options.pdPrefillDevices = std::string(value);
            result.cliProvided.pdPrefillDevices = true;
        } else if (name == "--pd-decode-devices") {
            (void)ParsePdDeviceSelectors(value, "--pd-decode-devices");
            options.pdDecodeDevices = std::string(value);
            result.cliProvided.pdDecodeDevices = true;
        } else if (name == "--pd-min-prefill-tokens") {
            options.pdMinPrefillTokens = static_cast<uint32_t>(ParseCliUnsigned(value, 1, 262144, name));
            result.cliProvided.pdMinPrefillTokens = true;
        } else if (name == "--pp-devices") {
            if (value.empty()) {
                throw std::invalid_argument("--pp-devices must not be empty (e.g. 0,1)");
            }
            size_t count = 0;
            size_t pos = 0;
            while (pos < value.size()) {
                size_t sep = value.find(',', pos);
                std::string_view tok = (sep == std::string_view::npos) ? value.substr(pos) : value.substr(pos, sep - pos);
                while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
                while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
                if (tok.empty()) {
                    throw std::invalid_argument("Invalid --pp-devices list: " + std::string(value));
                }
                (void)ParseCliUnsigned(tok, 0, 64, name);
                ++count;
                if (sep == std::string_view::npos) break;
                pos = sep + 1;
            }
            if (count < 2) {
                throw std::invalid_argument("--pp-devices requires at least 2 comma-separated GPU indices (e.g. 0,1)");
            }
            result.cliEnvOverrides["AILA_PP_DEVICES"] = std::string(value);
            result.cliProvided.env = true;
        } else if (name == "--pp-split") {
            if (value.empty()) {
                throw std::invalid_argument("--pp-split must not be empty (e.g. 20,20)");
            }
            size_t count = 0;
            size_t pos = 0;
            while (pos < value.size()) {
                size_t sep = value.find(',', pos);
                std::string_view tok = (sep == std::string_view::npos) ? value.substr(pos) : value.substr(pos, sep - pos);
                while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
                while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
                if (tok.empty()) {
                    throw std::invalid_argument("Invalid --pp-split list: " + std::string(value));
                }
                (void)ParseCliUnsigned(tok, 1, 1024, name);
                ++count;
                if (sep == std::string_view::npos) break;
                pos = sep + 1;
            }
            if (count < 2) {
                throw std::invalid_argument("--pp-split requires at least 2 comma-separated positive layer counts (e.g. 20,20)");
            }
            result.cliEnvOverrides["AILA_PP_SPLIT"] = std::string(value);
            result.cliProvided.env = true;
        } else if (name == "--pp-prefill-micro-chunk") {
            const uint64_t mc = ParseCliUnsigned(value, 0, 65536, name);
            result.cliEnvOverrides["AILA_PP_PREFILL_MICRO_CHUNK"] = std::to_string(mc);
            result.cliProvided.env = true;
        } else if (name == "--reuse-sessions") {
            options.reuseSessions = ParseCliUnsigned(value, 0, 1, name) != 0;
            result.cliProvided.reuseSessions = true;
        } else if (name == "--sessions") {
            options.maxSessions = static_cast<uint32_t>(ParseCliUnsigned(value, 1, 8, name));
            result.cliProvided.sessions = true;
        } else if (name == "--decode-batch-size") {
            options.maxDecodeBatchSize = static_cast<uint32_t>(ParseCliUnsigned(value, 1, 4, name));
            result.cliProvided.decodeBatchSize = true;
        } else if (name == "--max-new-tokens") {
            if (value == "auto") {
                options.maxNewTokens = 0;
            } else {
                options.maxNewTokens = static_cast<uint32_t>(
                    ParseCliUnsigned(value, 0, kMaxConfiguredMaxNewTokens, name));
            }
            result.cliProvided.maxNewTokens = true;
        } else if (name == "--default-temperature") {
            options.defaultTemperature = ParseCliTemperature(value);
            result.cliProvided.defaultTemperature = true;
        } else if (name == "--max-body-bytes") {
            if (value == "auto") {
                options.maxBodyBytes = 0;
            } else {
                const uint64_t parsed = ParseCliUnsigned(value, 0, kMaxBodyBytes, name);
                if (parsed != 0 && parsed < kMinBodyBytes) {
                    throw std::invalid_argument(
                        "Invalid --max-body-bytes (expected 0/auto or " +
                        std::to_string(kMinBodyBytes) + ".." + std::to_string(kMaxBodyBytes) + ")");
                }
                options.maxBodyBytes = static_cast<size_t>(parsed);
            }
            result.cliProvided.maxBodyBytes = true;
        } else if (name == "--max-output-bytes") {
            if (value == "auto") {
                options.maxOutputBytes = 0;
            } else {
                const uint64_t parsed = ParseCliUnsigned(value, 0, kMaxOutputBytes, name);
                if (parsed != 0 && parsed < kMinOutputBytes) {
                    throw std::invalid_argument(
                        "Invalid --max-output-bytes (expected 0/auto or " +
                        std::to_string(kMinOutputBytes) + ".." + std::to_string(kMaxOutputBytes) + ")");
                }
                options.maxOutputBytes = static_cast<size_t>(parsed);
            }
            result.cliProvided.maxOutputBytes = true;
        } else if (name == "--max-device-bytes") {
            options.maxDeviceBytes = ParseCliUnsigned(value, 0, (std::numeric_limits<uint64_t>::max)(), name);
            result.cliProvided.maxDeviceBytes = true;
        } else if (name == "--max-pinned-host-bytes") {
            options.maxPinnedHostBytes = ParseCliUnsigned(value, 0, (std::numeric_limits<uint64_t>::max)(), name);
            result.cliProvided.maxPinnedHostBytes = true;
        } else if (name == "--max-session-host-bytes") {
            options.maxSessionHostBytes = ParseCliUnsigned(value, 0, (std::numeric_limits<uint64_t>::max)(), name);
            result.cliProvided.maxSessionHostBytes = true;
        } else if (name == "--memory-sample-ms") {
            const uint64_t ms = ParseCliUnsigned(value, 0, 60000, name);
            if (!IsValidMemorySampleMs(ms)) {
                throw std::invalid_argument("Invalid --memory-sample-ms (expected 0 or 100..60000)");
            }
            options.memorySampleInterval = std::chrono::milliseconds(ms);
            result.cliProvided.memorySampleMs = true;
        } else if (name == "--stream-buffer-bytes") {
            options.streamBufferBytes = static_cast<size_t>(
                ParseCliUnsigned(value, kMinStreamBufferBytes, kMaxStreamBufferBytes, name));
            result.cliProvided.streamBufferBytes = true;
        } else if (name == "--stream-stall-ms") {
            options.streamStallTimeout = std::chrono::milliseconds(
                ParseCliUnsigned(value, kMinStreamStallMs, kMaxStreamStallMs, name));
            result.cliProvided.streamStallMs = true;
        } else if (name == "--request-timeout-ms") {
            const uint64_t parsed = ParseCliUnsigned(value, 0, kMaxRequestTimeoutMs, name);
            if (!IsValidRequestTimeoutMs(parsed)) {
                throw std::invalid_argument(
                    "Invalid --request-timeout-ms (expected 0 or " +
                    std::to_string(kMinRequestTimeoutMs) + ".." + std::to_string(kMaxRequestTimeoutMs) + ")");
            }
            options.requestTimeout = std::chrono::milliseconds(parsed);
            result.cliProvided.requestTimeoutMs = true;
        } else if (name == "--shutdown-file") {
            if (value.empty()) throw std::invalid_argument("Invalid --shutdown-file");
            options.shutdownFile = std::filesystem::u8path(std::string(value));
        } else if (name == "--report") {
            if (value.empty()) throw std::invalid_argument("Invalid --report");
            options.reportFile = std::filesystem::u8path(std::string(value));
        } else if (name == "--tui-seam") {
            if (value != "block" && value != "smooth" && value != "powerline" && value != "tri" && value != "triangle") {
                throw std::invalid_argument("Invalid --tui-seam (expected block, smooth, or tri)");
            }
            options.tuiSeam = std::string(value);
        } else if (name == "--tui-refresh-ms") {
            options.tuiRefreshMs = static_cast<int>(ParseCliUnsigned(value, 50, 5000, name));
        } else if (name == "--attach") {
            if (value.empty()) throw std::invalid_argument("Invalid --attach URL");
            options.attachUrl = std::string(value);
        } else {
            throw std::invalid_argument("Unknown option " + std::string(name));
        }
    }
    return result;
}

CliParseResult ParseServerCliArgs(int argc, const char* const* argv, ServerOptions& options) {
    std::vector<std::string> args;
    if (argc > 1 && argv != nullptr) {
        args.reserve(static_cast<size_t>(argc - 1));
        for (int index = 1; index < argc; ++index) {
            args.emplace_back(argv[index] ? argv[index] : "");
        }
    }
    return ParseServerCliArgs(args, options);
}

void ResolveServerStartupOptions(const CliParseResult& parsed, ServerOptions& options) {
    const ConfigPresence& cliProvided = parsed.cliProvided;
    if (!options.attachUrl.empty()) {
        if (!cliProvided.apiKey) {
            if (const auto envKey = ReadProcessEnvUtf8("AILA_SERVER_API_KEY"); envKey && !envKey->empty()) {
                if (!IsValidApiKey(*envKey)) {
                    throw std::invalid_argument("Invalid AILA_SERVER_API_KEY");
                }
                options.apiKey = *envKey;
            }
        }
        return;
    }

    options.configFile = parsed.configProvided ? parsed.cliConfigPath : DefaultConfigPath();
    options.configFile = std::filesystem::absolute(options.configFile).lexically_normal();

    PersistentServerConfig fileConfig;
    ConfigPresence filePresence;
    {
        std::error_code ec;
        if (std::filesystem::exists(options.configFile, ec)) {
            if (ec || !std::filesystem::is_regular_file(options.configFile, ec)) {
                throw std::invalid_argument("Config path exists but is not a regular file: " + options.configFile.u8string());
            }
            LoadConfigFile(options.configFile, fileConfig, filePresence);
            options.persistentConfigLoaded = true;

            if (!cliProvided.model && filePresence.model && !fileConfig.restartRequired.model.empty()) {
                options.modelDirectory = std::filesystem::u8path(fileConfig.restartRequired.model);
            }
            if (!cliProvided.asrModel && filePresence.asrModel && !fileConfig.restartRequired.asrModel.empty()) {
                options.asrModelDirectory = std::filesystem::u8path(fileConfig.restartRequired.asrModel);
            }
            if (!cliProvided.alignModel && filePresence.alignModel && !fileConfig.restartRequired.alignModel.empty()) {
                options.alignModelDirectory = std::filesystem::u8path(fileConfig.restartRequired.alignModel);
            }
            if (!cliProvided.ttsModel && filePresence.ttsModel && !fileConfig.restartRequired.ttsModel.empty()) {
                options.ttsModelDirectory = std::filesystem::u8path(fileConfig.restartRequired.ttsModel);
            }
            if (!cliProvided.yoloModel && filePresence.yoloModel && !fileConfig.restartRequired.yoloModel.empty()) {
                options.yoloModelDirectory = std::filesystem::u8path(fileConfig.restartRequired.yoloModel);
            }
            if (!cliProvided.asrMaxSeq && filePresence.asrMaxSeq) options.asrMaxSeq = fileConfig.restartRequired.asrMaxSeq;
            if (!cliProvided.alignMaxSeq && filePresence.alignMaxSeq) options.alignMaxSeq = fileConfig.restartRequired.alignMaxSeq;
            if (!cliProvided.ttsMaxSeq && filePresence.ttsMaxSeq) options.ttsMaxSeq = fileConfig.restartRequired.ttsMaxSeq;
            if (!cliProvided.logFile && filePresence.logFile && !fileConfig.restartRequired.logFile.empty()) {
                options.logFile = std::filesystem::u8path(fileConfig.restartRequired.logFile);
            }
            if (!cliProvided.backend && filePresence.backend) options.configuredBackend = fileConfig.restartRequired.backend;
            if (!cliProvided.kvType && filePresence.kvType) options.configuredKvType = fileConfig.restartRequired.kvType;
            if (!cliProvided.llmDeviceSelector && filePresence.llmDeviceSelector && !fileConfig.restartRequired.llmDeviceSelector.empty()) options.llmDeviceSelector = fileConfig.restartRequired.llmDeviceSelector;
            if (!cliProvided.dpDevices && filePresence.dpDevices && !fileConfig.restartRequired.dpDevices.empty()) options.dpDevices = fileConfig.restartRequired.dpDevices;
            if (!cliProvided.pdPrefillDevices && filePresence.pdPrefillDevices && !fileConfig.restartRequired.pdPrefillDevices.empty()) options.pdPrefillDevices = fileConfig.restartRequired.pdPrefillDevices;
            if (!cliProvided.pdDecodeDevices && filePresence.pdDecodeDevices && !fileConfig.restartRequired.pdDecodeDevices.empty()) options.pdDecodeDevices = fileConfig.restartRequired.pdDecodeDevices;
            if (!cliProvided.pdMinPrefillTokens && filePresence.pdMinPrefillTokens) options.pdMinPrefillTokens = fileConfig.restartRequired.pdMinPrefillTokens;
            if (!cliProvided.mediaDeviceSelector && filePresence.mediaDeviceSelector && !fileConfig.restartRequired.mediaDeviceSelector.empty()) options.mediaDeviceSelector = fileConfig.restartRequired.mediaDeviceSelector;
            if (!cliProvided.processPriority && filePresence.processPriority) options.processPriority = fileConfig.restartRequired.processPriority;
            if (!cliProvided.host && filePresence.host) options.host = fileConfig.restartRequired.host;
            if (!cliProvided.port && filePresence.port) options.port = fileConfig.restartRequired.port;
            if (!cliProvided.corsOrigin && filePresence.corsOrigin) options.corsOrigin = fileConfig.restartRequired.corsOrigin;
            if (!cliProvided.apiKey && filePresence.apiKey) options.apiKey = fileConfig.restartRequired.apiKey;
            if (!cliProvided.enableWebUi && filePresence.enableWebUi) options.enableWebUi = fileConfig.restartRequired.enableWebUi;
            if (!cliProvided.context && filePresence.context) options.contextTokens = fileConfig.restartRequired.context;
            if (!cliProvided.prefillChunkSize && filePresence.prefillChunkSize) options.prefillChunkSize = fileConfig.restartRequired.prefillChunkSize;
            if (!cliProvided.sessions && filePresence.sessions) options.maxSessions = fileConfig.restartRequired.sessions;
            if (!cliProvided.decodeBatchSize && filePresence.decodeBatchSize) options.maxDecodeBatchSize = fileConfig.restartRequired.decodeBatchSize;
            if (!cliProvided.reuseSessions && filePresence.reuseSessions) options.reuseSessions = fileConfig.restartRequired.reuseSessions;
            if (!cliProvided.mtp && filePresence.mtp) options.mtp = fileConfig.restartRequired.mtp;
            if (!cliProvided.mtpMaxContext && filePresence.mtpMaxContext) options.mtpMaxContext = fileConfig.restartRequired.mtpMaxContext;
            if (!cliProvided.warmup && filePresence.warmup) options.warmup = fileConfig.restartRequired.warmup;
            if (!cliProvided.memorySampleMs && filePresence.memorySampleMs) options.memorySampleInterval = std::chrono::milliseconds(fileConfig.restartRequired.memorySampleMs);
            if (!cliProvided.maxDeviceBytes && filePresence.maxDeviceBytes) options.maxDeviceBytes = fileConfig.restartRequired.maxDeviceBytes;
            if (!cliProvided.maxPinnedHostBytes && filePresence.maxPinnedHostBytes) options.maxPinnedHostBytes = fileConfig.restartRequired.maxPinnedHostBytes;
            if (!cliProvided.maxSessionHostBytes && filePresence.maxSessionHostBytes) options.maxSessionHostBytes = fileConfig.restartRequired.maxSessionHostBytes;

            if (!cliProvided.modelId && filePresence.modelId) options.modelId = fileConfig.immediate.modelId;
            if (!cliProvided.logLevel && filePresence.logLevel) options.logLevel = fileConfig.immediate.logLevel;
            if (!cliProvided.defaultTemperature && filePresence.defaultTemperature) options.defaultTemperature = fileConfig.immediate.defaultTemperature;
            if (!cliProvided.maxNewTokens && filePresence.maxNewTokens) options.maxNewTokens = fileConfig.immediate.maxNewTokens;
            if (!cliProvided.maxBodyBytes && filePresence.maxBodyBytes) options.maxBodyBytes = static_cast<size_t>(fileConfig.immediate.maxBodyBytes);
            if (!cliProvided.maxOutputBytes && filePresence.maxOutputBytes) options.maxOutputBytes = static_cast<size_t>(fileConfig.immediate.maxOutputBytes);
            if (!cliProvided.requestTimeoutMs && filePresence.requestTimeoutMs) options.requestTimeout = std::chrono::milliseconds(fileConfig.immediate.requestTimeoutMs);
            if (!cliProvided.streamStallMs && filePresence.streamStallMs) options.streamStallTimeout = std::chrono::milliseconds(fileConfig.immediate.streamStallMs);
            if (!cliProvided.streamBufferBytes && filePresence.streamBufferBytes) options.streamBufferBytes = static_cast<size_t>(fileConfig.immediate.streamBufferBytes);
        }
    }

    options.env = fileConfig.restartRequired.env;
    for (const auto& [k, v] : parsed.cliEnvOverrides) {
        options.env[k] = v;
    }
    if (options.env.size() > 256) {
        throw std::invalid_argument("Too many --env / config env entries (max 256)");
    }
    options.appliedEnvCount = ApplyStartupEnvOverrides(fileConfig.restartRequired.env, parsed.cliEnvOverrides);

    if (!cliProvided.logLevel && !filePresence.logLevel) {
        if (const auto envLog = ReadProcessEnvUtf8("AILA_LOG_LEVEL"); envLog && !envLog->empty()) {
            options.logLevel = CanonicalLogLevelName(aila::log_level_from_string(*envLog));
        }
    }
    if (const auto parsedLevel = TryParseLogLevel(options.logLevel)) {
        DefaultServerLog().SetLevel(*parsedLevel);
    }
    if (!cliProvided.apiKey && options.apiKey.empty()) {
        if (const auto envKey = ReadProcessEnvUtf8("AILA_SERVER_API_KEY"); envKey && !envKey->empty()) {
            if (!IsValidApiKey(*envKey)) {
                throw std::invalid_argument("Invalid AILA_SERVER_API_KEY");
            }
            options.apiKey = *envKey;
        }
    }

    if (!cliProvided.processPriority && !filePresence.processPriority) {
        if (const auto envPriority = ReadProcessEnvUtf8("AILA_SERVER_PRIORITY"); envPriority && !envPriority->empty()) {
            if (!IsValidProcessPriority(*envPriority)) {
                throw std::invalid_argument("Invalid AILA_SERVER_PRIORITY (expected normal, above_normal or high)");
            }
            options.processPriority = *envPriority;
        }
    }
    if (!IsValidProcessPriority(options.processPriority)) {
        throw std::invalid_argument("--process-priority must be normal, above_normal or high");
    }
    if (!IsValidHost(options.host)) {
        throw std::invalid_argument("Invalid --host");
    }
    if (options.port < 1) {
        throw std::invalid_argument("--port must be in 1..65535");
    }
    if (!IsValidCorsOrigin(options.corsOrigin)) {
        throw std::invalid_argument("Invalid --cors-origin");
    }
    if (options.enableWebUi && options.corsOrigin == "*") {
        throw std::invalid_argument(
            "Wildcard --cors-origin '*' cannot be used when WebUI is enabled; pass --no-webui or an explicit origin");
    }
    if (!IsValidApiKey(options.apiKey)) {
        throw std::invalid_argument("Invalid --api-key");
    }
    if (!IsValidTemperature(options.defaultTemperature)) {
        throw std::invalid_argument("Invalid --default-temperature");
    }
    if (options.contextTokens < 32 || options.contextTokens > 1048576) {
        throw std::invalid_argument("--context must be in 32..1048576");
    }
    if (options.prefillChunkSize < 1 || options.prefillChunkSize > 8192) {
        throw std::invalid_argument("--prefill-chunk-size must be in 1..8192");
    }
    if (options.maxSessions < 1 || options.maxSessions > 8) {
        throw std::invalid_argument("--sessions must be in 1..8");
    }
    if (!cliProvided.decodeBatchSize && !filePresence.decodeBatchSize &&
        options.maxDecodeBatchSize > options.maxSessions) {
        options.maxDecodeBatchSize = options.maxSessions;
    }
    if (options.maxDecodeBatchSize < 1 || options.maxDecodeBatchSize > 4 ||
        options.maxDecodeBatchSize > options.maxSessions) {
        throw std::invalid_argument("--decode-batch-size must be in 1..4 and <= --sessions");
    }
    if (!IsValidMtpMode(options.mtp)) {
        throw std::invalid_argument("--mtp must be auto, on or off");
    }
    if (options.mtpMaxContext < 2 || options.mtpMaxContext > 1048576) {
        throw std::invalid_argument("--mtp-max-context must be in 2..1048576");
    }
    if (!IsValidMemorySampleMs(static_cast<uint64_t>(options.memorySampleInterval.count()))) {
        throw std::invalid_argument("--memory-sample-ms must be 0 or 100..60000");
    }
    if (!IsValidBackend(options.configuredBackend)) {
        throw std::invalid_argument(
            "--backend must be auto, qwen3_nf4, qwen3_bf16, qwen35_nf4, qwen35_bf16, qwen4exp_nf4, muse_glimmer_mlx4, mistral_large5_mxfp4, diffusion_gemma_nf4, qwen3_asr, qwen3_forced_aligner, qwen3_tts, voxcpm2 or yolo26");
    }

    if (options.tui && !options.enableWebUi) {
        throw std::invalid_argument("--tui cannot be combined with --no-webui (requires /api/{telemetry,logs,config})");
    }
    if (options.workerExecutable.empty()) {
        options.workerExecutable = DefaultWorkerExecutable();
    }
    if (options.modelDirectory.empty() && options.asrModelDirectory.empty() &&
        options.alignModelDirectory.empty() && options.ttsModelDirectory.empty() &&
        options.yoloModelDirectory.empty()) {
        throw std::invalid_argument("--model is required (pass --model PATH or --asr-model / --align-model / --tts-model / --yolo-model; run --help for details)");
    }
    if (options.workerExecutable.empty()) {
        throw std::invalid_argument(
            "--worker is required (auto-lookup checked " AILA_SPLIT_WORKER_TEXT " and " AILA_WORKER_TEXT " beside " AILA_SERVER_TEXT ")");
    }

    options.backend = options.configuredBackend;
    if (options.backend == "auto") {
        if (!options.modelDirectory.empty()) {
            std::error_code ec;
            if (!std::filesystem::is_directory(options.modelDirectory, ec)) {
                throw std::invalid_argument("Model directory does not exist: " + options.modelDirectory.u8string());
            }
            std::string inferDetail;
            const auto inferred = InferServerBackendFromModelDir(options.modelDirectory, &inferDetail);
            if (!inferred) {
                throw std::invalid_argument(
                    "Cannot auto-detect --backend from " + options.modelDirectory.u8string() +
                    (inferDetail.empty() ? "" : " (" + inferDetail + ")") +
                    "; pass --backend explicitly");
            }
            options.backend = *inferred;
            DefaultServerLog().Info("server",
                "Auto-detected backend=" + options.backend + " from " + options.modelDirectory.u8string() +
                (inferDetail.empty() ? "" : " (" + inferDetail + ")"));
        } else {
            const int mediaCount =
                (!options.asrModelDirectory.empty() ? 1 : 0) +
                (!options.alignModelDirectory.empty() ? 1 : 0) +
                (!options.ttsModelDirectory.empty() ? 1 : 0) +
                (!options.yoloModelDirectory.empty() ? 1 : 0);
            if (mediaCount == 1) {
                if (!options.asrModelDirectory.empty()) options.backend = "qwen3_asr";
                else if (!options.alignModelDirectory.empty()) options.backend = "qwen3_forced_aligner";
                else if (!options.ttsModelDirectory.empty()) {
                    const auto inferredTts = InferServerBackendFromModelDir(options.ttsModelDirectory);
                    options.backend = (inferredTts && *inferredTts == "voxcpm2") ? "voxcpm2" : "qwen3_tts";
                }
                else if (!options.yoloModelDirectory.empty()) options.backend = "yolo26";
            } else {
                options.backend = "multimodal";
            }
        }
    }

    // Single-modality convenience: --backend qwen3_asr|qwen3_forced_aligner|qwen3_tts|yolo26 with --model PATH
    if ((options.backend == "qwen3_asr" || options.backend == "qwen3_forced_aligner" ||
         options.backend == "qwen3_tts" || options.backend == "voxcpm2" || options.backend == "yolo26") &&
        !options.modelDirectory.empty()) {
        auto assignSingleMedia = [&](std::filesystem::path& targetDir, const char* conflictFlag) {
            if (!targetDir.empty()) {
                throw std::invalid_argument(
                    std::string("Cannot specify both --model (backend ") + options.backend + ") and " + conflictFlag);
            }
            targetDir = std::move(options.modelDirectory);
            options.modelDirectory.clear();
        };
        if (options.backend == "qwen3_asr") assignSingleMedia(options.asrModelDirectory, "--asr-model");
        else if (options.backend == "qwen3_forced_aligner") assignSingleMedia(options.alignModelDirectory, "--align-model");
        else if (options.backend == "qwen3_tts" || options.backend == "voxcpm2") assignSingleMedia(options.ttsModelDirectory, "--tts-model");
        else if (options.backend == "yolo26") assignSingleMedia(options.yoloModelDirectory, "--yolo-model");
    }

    if (!cliProvided.prefillChunkSize && !filePresence.prefillChunkSize && options.backend == "qwen4exp_nf4") {
        options.prefillChunkSize = 8192;
    }
    {
        // Propagate --prefill-chunk-size / aila-server.json prefill_chunk_size to
        // AILA_Q35_PREFILL_CHUNK so Qwen4ExpLoader sizes its prefill workspace to match,
        // while keeping explicit --env / config env overrides higher precedence and
        // avoiding synthetic pollution of options.env.
        const bool explicitCliChunkEnv = parsed.cliEnvOverrides.count("AILA_Q35_PREFILL_CHUNK") > 0;
        const bool explicitFileChunkEnv = fileConfig.restartRequired.env.count("AILA_Q35_PREFILL_CHUNK") > 0;
        const char* chunkEnvName =
            options.backend == "mistral_large5_mxfp4" ? "AILA_ML5_PREFILL_CHUNK" :
            options.backend == "muse_glimmer_mlx4" ? "AILA_MG_PREFILL_CHUNK" :
            "AILA_Q35_PREFILL_CHUNK";
        const bool explicitBackendCli = parsed.cliEnvOverrides.count(chunkEnvName) > 0;
        const bool explicitBackendFile = fileConfig.restartRequired.env.count(chunkEnvName) > 0;
        if (cliProvided.prefillChunkSize && !explicitBackendCli) {
            _putenv_s(chunkEnvName, std::to_string(options.prefillChunkSize).c_str());
        } else if (filePresence.prefillChunkSize && !explicitBackendCli && !explicitBackendFile) {
            _putenv_s(chunkEnvName, std::to_string(options.prefillChunkSize).c_str());
        }
    }
    if (!cliProvided.kvType && !filePresence.kvType) {
        if (const auto envKv = ReadProcessEnvUtf8("AILA_SERVER_KV_TYPE"); envKv && !envKv->empty()) {
            options.configuredKvType = *envKv;
        }
    }
    if (!IsValidKvType(options.configuredKvType)) {
        throw std::invalid_argument("--kv-type must be auto, bf16 or int8");
    }
    options.kvType = options.configuredKvType;
    if (options.kvType == "auto") {
        const auto envQuant = ReadProcessEnvUtf8("AILA_KV_QUANT");
        const auto envFmt = ReadProcessEnvUtf8("AILA_KV_QUANT_FORMAT");
        const bool envInt8 = envQuant && std::atoi(envQuant->c_str()) != 0 &&
            envFmt && (*envFmt == "int8" || *envFmt == "INT8");
        if (options.backend == "qwen4exp_nf4" && (options.contextTokens > 65536 || envInt8)) {
            options.kvType = "int8";
        } else {
            options.kvType = "bf16";
        }
    }
    if (options.kvType != "bf16" && options.kvType != "int8") {
        throw std::invalid_argument("--kv-type must be auto, bf16 or int8");
    }
    if (options.kvType == "int8" && options.backend != "qwen4exp_nf4") {
        throw std::invalid_argument("--kv-type int8 is only supported by qwen4exp_nf4");
    }
    if (const auto flag = ReadProcessEnvUtf8("AILA_Q4E_TWO_CHAT_CACHE")) {
        options.twoChatCache = *flag == "1" || *flag == "true" || *flag == "on";
    }
    // With multiple retained sessions on 16GB A770, keeping full >=16K QSA KV caches
    // GPU-resident across 2..4 sessions (~488 MB/session) exhausts DXGI headroom and
    // triggers WDDM paging. Auto-enable QSA KV streaming (~165 MB/session) unless
    // explicitly configured by the user.
    const auto ppDevicesOpt = [&]() -> std::optional<std::string> {
        if (auto it = options.env.find("AILA_PP_DEVICES"); it != options.env.end() && !it->second.empty()) {
            return it->second;
        }
        return ReadProcessEnvUtf8("AILA_PP_DEVICES");
    }();
    if (!cliProvided.dpDevices && !filePresence.dpDevices && options.dpDevices.empty()) {
        if (const auto envDp = ReadProcessEnvUtf8("AILA_DP_DEVICES"); envDp && !envDp->empty()) {
            options.dpDevices = *envDp;
        }
    }
    if (!cliProvided.pdPrefillDevices && !filePresence.pdPrefillDevices && options.pdPrefillDevices.empty()) {
        if (const auto envP = ReadProcessEnvUtf8("AILA_PD_PREFILL_DEVICES"); envP && !envP->empty()) {
            options.pdPrefillDevices = *envP;
        }
    }
    if (!cliProvided.pdDecodeDevices && !filePresence.pdDecodeDevices && options.pdDecodeDevices.empty()) {
        if (const auto envD = ReadProcessEnvUtf8("AILA_PD_DECODE_DEVICES"); envD && !envD->empty()) {
            options.pdDecodeDevices = *envD;
        }
    }
    if (!cliProvided.pdMinPrefillTokens && !filePresence.pdMinPrefillTokens) {
        if (const auto envThr = ReadProcessEnvUtf8("AILA_PD_MIN_PREFILL_TOKENS"); envThr && !envThr->empty()) {
            options.pdMinPrefillTokens = static_cast<uint32_t>(ParseCliUnsigned(*envThr, 1, 262144, "AILA_PD_MIN_PREFILL_TOKENS"));
        }
    }
    options.dpDeviceSelectors = ParseDpDeviceSelectors(options.dpDevices);
    if (options.pdPrefillDevices.empty() != options.pdDecodeDevices.empty()) {
        throw std::invalid_argument("--pd-prefill-devices and --pd-decode-devices must both be specified");
    }
    options.pdPrefillDeviceSelectors = ParsePdDeviceSelectors(options.pdPrefillDevices, "--pd-prefill-devices");
    options.pdDecodeDeviceSelectors = ParsePdDeviceSelectors(options.pdDecodeDevices, "--pd-decode-devices");
    {
        bool allowDuplicateDevices = false;
        if (const auto envDup = ReadProcessEnvUtf8("AILA_ALLOW_DUPLICATE_DEVICES"); envDup && !envDup->empty()) {
            allowDuplicateDevices = (*envDup == "1" || *envDup == "true" || *envDup == "TRUE" || *envDup == "on");
        }
        const auto selCheck = aila::multigpu::ValidateServerMultiGpuSelectors(
            options.dpDeviceSelectors,
            options.pdPrefillDeviceSelectors,
            options.pdDecodeDeviceSelectors,
            allowDuplicateDevices);
        if (!selCheck.ok) {
            throw std::invalid_argument(selCheck.error);
        }
        for (const auto& w : selCheck.warnings) {
            DefaultServerLog().Warn("server", w);
        }
    }
    if (options.IsPdMode()) {
        uint32_t pSessions = 1;
        if (const auto envPs = ReadProcessEnvUtf8("AILA_PD_PREFILL_SESSIONS"); envPs && !envPs->empty()) {
            pSessions = static_cast<uint32_t>(ParseCliUnsigned(*envPs, 1, 4, "AILA_PD_PREFILL_SESSIONS"));
        }
        options.pdPrefillSessions = std::min(pSessions, options.maxSessions);
    }
    const bool hasPpMultiGpu = ppDevicesOpt.has_value() && ppDevicesOpt->find(',') != std::string::npos;
    if (!options.dpDeviceSelectors.empty()) {
        if (options.modelDirectory.empty()) {
            throw std::invalid_argument("--dp-devices requires --model");
        }
        if (options.backend == "diffusion_gemma_nf4") {
            throw std::invalid_argument("--dp-devices is not supported for diffusion_gemma_nf4");
        }
        if (hasPpMultiGpu) {
            throw std::invalid_argument("--dp-devices cannot be combined with --pp-devices / AILA_PP_DEVICES");
        }
        if (!options.llmDeviceSelector.empty()) {
            throw std::invalid_argument("--dp-devices cannot be combined with --llm-device-selector");
        }
        if (options.IsPdMode()) {
            throw std::invalid_argument("--dp-devices cannot be combined with --pd-prefill-devices / --pd-decode-devices");
        }
    }
    if (options.IsPdMode()) {
        if (options.modelDirectory.empty()) {
            throw std::invalid_argument("--pd-prefill-devices / --pd-decode-devices require --model");
        }
        if (options.backend == "diffusion_gemma_nf4" ||
            options.backend == "muse_glimmer_mlx4" ||
            options.backend == "mistral_large5_mxfp4") {
            throw std::invalid_argument("PD disaggregation is not supported for " + options.backend);
        }
        if (hasPpMultiGpu) {
            throw std::invalid_argument("PD disaggregation cannot be combined with --pp-devices / AILA_PP_DEVICES");
        }
        if (!options.llmDeviceSelector.empty()) {
            throw std::invalid_argument("PD disaggregation cannot be combined with --llm-device-selector");
        }
    }
    if (options.backend == "qwen4exp_nf4" && !hasPpMultiGpu && options.SessionCapacity() > 1 && options.contextTokens >= 16384) {
        const bool hasKvStream = (options.env.find("AILA_Q4E_KV_STREAM") != options.env.end()) ||
                                 ReadProcessEnvUtf8("AILA_Q4E_KV_STREAM").has_value();
        if (!hasKvStream) {
            _putenv_s("AILA_Q4E_KV_STREAM", "1");
            const bool hasResident = (options.env.find("AILA_Q4E_KV_RESIDENT_TOKENS") != options.env.end()) ||
                                     ReadProcessEnvUtf8("AILA_Q4E_KV_RESIDENT_TOKENS").has_value();
            if (!hasResident) {
                _putenv_s("AILA_Q4E_KV_RESIDENT_TOKENS", "8208");
            }
            DefaultServerLog().Info(
                "server",
                "[Q4E Concurrency] Auto-enabled QSA KV streaming for session capacity=" +
                    std::to_string(options.SessionCapacity()) + " context=" +
                    std::to_string(options.contextTokens) +
                    " (override with AILA_Q4E_KV_STREAM=0)");
        }
    }

    if (options.mtp == "on") {
        _putenv_s("AILA_Q4E_SERVER_MTP", "1");
    } else if (options.mtp == "off") {
        _putenv_s("AILA_Q4E_SERVER_MTP", "0");
        _putenv_s("AILA_Q4E_MTP_DRAFT", "0");
    }
    if (cliProvided.mtpMaxContext || filePresence.mtpMaxContext) {
        _putenv_s("AILA_Q4E_MTP_MAX_CONTEXT", std::to_string(options.mtpMaxContext).c_str());
    } else if (const auto envMtpCtx = ReadProcessEnvUtf8("AILA_Q4E_MTP_MAX_CONTEXT")) {
        uint64_t parsedCtx = 0;
        const std::string_view sv(*envMtpCtx);
        const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), parsedCtx);
        if (res.ec == std::errc{} && res.ptr == sv.data() + sv.size() && parsedCtx >= 2 && parsedCtx <= 1048576) {
            options.mtpMaxContext = static_cast<uint32_t>(parsedCtx);
        }
    }
    {
        std::string dfModel;
        if (const auto it = options.env.find("AILA_DFLASH2_MODEL"); it != options.env.end()) {
            dfModel = it->second;
        } else if (const auto envDf = ReadProcessEnvUtf8("AILA_DFLASH2_MODEL"); envDf && !envDf->empty()) {
            dfModel = *envDf;
        }
        if (!dfModel.empty()) {
            std::error_code dfEc;
            const auto dfRaw = std::filesystem::u8path(dfModel);
            const auto dfAbs = std::filesystem::absolute(dfRaw, dfEc);
            const auto dfNorm = (dfEc ? dfRaw : dfAbs).lexically_normal();
            if (!std::filesystem::is_directory(dfNorm, dfEc)) {
                throw std::invalid_argument("DFlash 2 model directory does not exist: " + dfNorm.u8string());
            }
            dfModel = dfNorm.u8string();
            // Worker launches with cwd=runtimeDirectory, and ApplyStartupEnvOverrides already
            // published the raw value into the process environment above. Update both options.env
            // and the process environment so AilaWorker always receives the absolute UTF-8 path.
            options.env["AILA_DFLASH2_MODEL"] = dfModel;
            (void)SetProcessEnvUtf8("AILA_DFLASH2_MODEL", dfModel);
            std::string dfQuant = "nf4";
            if (const auto it = options.env.find("AILA_DFLASH2_QUANT"); it != options.env.end() && !it->second.empty()) {
                dfQuant = it->second;
            } else if (const auto envQ = ReadProcessEnvUtf8("AILA_DFLASH2_QUANT"); envQ && !envQ->empty()) {
                dfQuant = *envQ;
            } else {
                _putenv_s("AILA_DFLASH2_QUANT", "nf4");
            }
            // Reuse outer hasPpMultiGpu resolved from options.env / process env above.
            bool gpuCodebooks = false;
            if (const auto it = options.env.find("AILA_DFLASH2_GPU_CODEBOOKS"); it != options.env.end()) {
                gpuCodebooks = (it->second == "1" || it->second == "true" || it->second == "on");
            } else if (const auto envCb = ReadProcessEnvUtf8("AILA_DFLASH2_GPU_CODEBOOKS"); envCb) {
                gpuCodebooks = (*envCb == "1" || *envCb == "true" || *envCb == "on");
            } else if (hasPpMultiGpu) {
                gpuCodebooks = true;
                options.env["AILA_DFLASH2_GPU_CODEBOOKS"] = "1";
                _putenv_s("AILA_DFLASH2_GPU_CODEBOOKS", "1");
                DefaultServerLog().Info("server", "[DFlash2 PP] Auto-enabling --dflash2-gpu-codebooks (multi-GPU tail stage VRAM headroom)");
            }
            if (options.mtp == "on") {
                DefaultServerLog().Warn("server", "[DFlash2] Both --dflash2-model and --mtp=on were configured; disabling built-in MTP so DFlash 2 owns speculative decoding and VRAM budget");
            }
            _putenv_s("AILA_Q4E_SERVER_MTP", "0");
            _putenv_s("AILA_Q4E_MTP_DRAFT", "0");
            const bool hasReserveEnv = (options.env.find("AILA_Q4E_VRAM_RESERVE_MB") != options.env.end()) ||
                                       (ReadProcessEnvUtf8("AILA_Q4E_VRAM_RESERVE_MB").has_value());
            if (!hasReserveEnv) {
                std::string ql = dfQuant;
                std::transform(ql.begin(), ql.end(), ql.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                const char* reserve = "1320";
                if (ql == "bf16" || ql == "q0") {
                    reserve = gpuCodebooks ? "2100" : "1800";
                } else if (ql == "mlx8") {
                    reserve = gpuCodebooks ? "1850" : "1550";
                } else if (ql == "mlx6" || ql == "mlx5") {
                    reserve = gpuCodebooks ? "1750" : "1450";
                } else {
                    reserve = gpuCodebooks ? "1620" : "1320";
                }
                _putenv_s("AILA_Q4E_VRAM_RESERVE_MB", reserve);
                _putenv_s("AILA_Q4E_VRAM_RESERVE_TAIL_ONLY", "1");
            }
        }
    }
    if (!options.warmup) {
        _putenv_s("AILA_INIT_WARMUP", "0");
    } else {
        const auto existingWarmup = ReadProcessEnvUtf8("AILA_INIT_WARMUP");
        if (!existingWarmup || existingWarmup->empty()) {
            _putenv_s("AILA_INIT_WARMUP", "1");
        }
        if (options.maxDecodeBatchSize > 1) {
            const auto existingBatch = ReadProcessEnvUtf8("AILA_INIT_WARMUP_BATCH");
            if (!existingBatch || existingBatch->empty()) {
                _putenv_s("AILA_INIT_WARMUP_BATCH", std::to_string(options.maxDecodeBatchSize).c_str());
            }
        }
    }

    options.workerExecutable = std::filesystem::absolute(options.workerExecutable).lexically_normal();
    if (!options.modelDirectory.empty()) {
        options.modelDirectory = std::filesystem::absolute(options.modelDirectory).lexically_normal();
    }
    if (!options.asrModelDirectory.empty()) {
        options.asrModelDirectory = std::filesystem::absolute(options.asrModelDirectory).lexically_normal();
    }
    if (!options.alignModelDirectory.empty()) {
        options.alignModelDirectory = std::filesystem::absolute(options.alignModelDirectory).lexically_normal();
    }
    if (!options.ttsModelDirectory.empty()) {
        options.ttsModelDirectory = std::filesystem::absolute(options.ttsModelDirectory).lexically_normal();
    }
    if (!options.yoloModelDirectory.empty()) {
        options.yoloModelDirectory = std::filesystem::absolute(options.yoloModelDirectory).lexically_normal();
    }
    if (!options.logFile.empty()) {
        options.logFile = std::filesystem::absolute(options.logFile).lexically_normal();
    }
    if (!options.shutdownFile.empty()) {
        options.shutdownFile = std::filesystem::absolute(options.shutdownFile).lexically_normal();
    }
    if (!options.reportFile.empty()) {
        options.reportFile = std::filesystem::absolute(options.reportFile).lexically_normal();
    }

    if (!cliProvided.modelId && !filePresence.modelId) {
        std::filesystem::path primaryDir = options.modelDirectory;
        if (primaryDir.empty()) {
            const int mediaCount =
                (!options.asrModelDirectory.empty() ? 1 : 0) +
                (!options.alignModelDirectory.empty() ? 1 : 0) +
                (!options.ttsModelDirectory.empty() ? 1 : 0) +
                (!options.yoloModelDirectory.empty() ? 1 : 0);
            if (mediaCount == 1) {
                if (!options.asrModelDirectory.empty()) primaryDir = options.asrModelDirectory;
                else if (!options.alignModelDirectory.empty()) primaryDir = options.alignModelDirectory;
                else if (!options.ttsModelDirectory.empty()) primaryDir = options.ttsModelDirectory;
                else if (!options.yoloModelDirectory.empty()) primaryDir = options.yoloModelDirectory;
            }
        }
        options.modelId = DeriveDefaultModelId(primaryDir, options.backend);
    }
    if (!IsValidModelId(options.modelId)) {
        throw std::invalid_argument("--model-id must contain 1..128 ASCII model-name characters");
    }
    if (!options.modelDirectory.empty()) {
        const auto samplingDefaults = ResolveModelSamplingDefaults(options.modelDirectory, options.backend);
        if (!cliProvided.defaultTemperature && !filePresence.defaultTemperature) {
            options.defaultTemperature = samplingDefaults.temperature;
        }
        options.defaultTopP = samplingDefaults.topP;
        options.defaultTopK = samplingDefaults.topK;
        std::ostringstream sampLog;
        sampLog.imbue(std::locale::classic());
        sampLog << "Default sampling: temperature=" << std::fixed << std::setprecision(2) << options.defaultTemperature
                << " top_p=" << options.defaultTopP
                << " top_k=" << options.defaultTopK
                << " source=" << (cliProvided.defaultTemperature ? "cli"
                    : filePresence.defaultTemperature ? "config" : samplingDefaults.source);
        DefaultServerLog().Info("server", sampLog.str());
    }
    if (options.maxNewTokens > 0 && options.maxNewTokens >= options.contextTokens) {
        options.maxNewTokens = options.contextTokens - 1;
    }

    if (options.persistentConfigLoaded) {
        PersistentServerConfig saved;
        saved.immediate = ExtractImmediateConfig(options);
        saved.restartRequired = ExtractRestartRequiredConfig(options);
        if (filePresence.modelId) saved.immediate.modelId = fileConfig.immediate.modelId;
        if (filePresence.logLevel) saved.immediate.logLevel = fileConfig.immediate.logLevel;
        if (filePresence.defaultTemperature) saved.immediate.defaultTemperature = fileConfig.immediate.defaultTemperature;
        if (filePresence.maxNewTokens) saved.immediate.maxNewTokens = fileConfig.immediate.maxNewTokens;
        if (filePresence.maxBodyBytes) saved.immediate.maxBodyBytes = fileConfig.immediate.maxBodyBytes;
        if (filePresence.maxOutputBytes) saved.immediate.maxOutputBytes = fileConfig.immediate.maxOutputBytes;
        if (filePresence.requestTimeoutMs) saved.immediate.requestTimeoutMs = fileConfig.immediate.requestTimeoutMs;
        if (filePresence.streamStallMs) saved.immediate.streamStallMs = fileConfig.immediate.streamStallMs;
        if (filePresence.streamBufferBytes) saved.immediate.streamBufferBytes = fileConfig.immediate.streamBufferBytes;

        saved.restartRequired.model = NormalizeSavedPathField(
            filePresence.model, fileConfig.restartRequired.model, options.modelDirectory);
        saved.restartRequired.asrModel = NormalizeSavedPathField(
            filePresence.asrModel, fileConfig.restartRequired.asrModel, options.asrModelDirectory);
        saved.restartRequired.alignModel = NormalizeSavedPathField(
            filePresence.alignModel, fileConfig.restartRequired.alignModel, options.alignModelDirectory);
        saved.restartRequired.ttsModel = NormalizeSavedPathField(
            filePresence.ttsModel, fileConfig.restartRequired.ttsModel, options.ttsModelDirectory);
        saved.restartRequired.yoloModel = NormalizeSavedPathField(
            filePresence.yoloModel, fileConfig.restartRequired.yoloModel, options.yoloModelDirectory);
        saved.restartRequired.logFile = NormalizeSavedPathField(
            filePresence.logFile, fileConfig.restartRequired.logFile, options.logFile);

        if (filePresence.asrMaxSeq) saved.restartRequired.asrMaxSeq = fileConfig.restartRequired.asrMaxSeq;
        if (filePresence.alignMaxSeq) saved.restartRequired.alignMaxSeq = fileConfig.restartRequired.alignMaxSeq;
        if (filePresence.ttsMaxSeq) saved.restartRequired.ttsMaxSeq = fileConfig.restartRequired.ttsMaxSeq;
        if (filePresence.backend) saved.restartRequired.backend = fileConfig.restartRequired.backend;
        if (filePresence.kvType) saved.restartRequired.kvType = fileConfig.restartRequired.kvType;
        if (filePresence.llmDeviceSelector) saved.restartRequired.llmDeviceSelector = fileConfig.restartRequired.llmDeviceSelector;
        if (filePresence.dpDevices) saved.restartRequired.dpDevices = fileConfig.restartRequired.dpDevices;
        if (filePresence.pdPrefillDevices) saved.restartRequired.pdPrefillDevices = fileConfig.restartRequired.pdPrefillDevices;
        if (filePresence.pdDecodeDevices) saved.restartRequired.pdDecodeDevices = fileConfig.restartRequired.pdDecodeDevices;
        if (filePresence.pdMinPrefillTokens) saved.restartRequired.pdMinPrefillTokens = fileConfig.restartRequired.pdMinPrefillTokens;
        if (filePresence.mediaDeviceSelector) saved.restartRequired.mediaDeviceSelector = fileConfig.restartRequired.mediaDeviceSelector;
        if (filePresence.processPriority) saved.restartRequired.processPriority = fileConfig.restartRequired.processPriority;
        if (filePresence.host) saved.restartRequired.host = fileConfig.restartRequired.host;
        if (filePresence.port) saved.restartRequired.port = fileConfig.restartRequired.port;
        if (filePresence.corsOrigin) saved.restartRequired.corsOrigin = fileConfig.restartRequired.corsOrigin;
        if (filePresence.apiKey) saved.restartRequired.apiKey = fileConfig.restartRequired.apiKey;
        if (filePresence.enableWebUi) saved.restartRequired.enableWebUi = fileConfig.restartRequired.enableWebUi;
        if (filePresence.context) saved.restartRequired.context = fileConfig.restartRequired.context;
        if (filePresence.prefillChunkSize) saved.restartRequired.prefillChunkSize = fileConfig.restartRequired.prefillChunkSize;
        if (filePresence.sessions) saved.restartRequired.sessions = fileConfig.restartRequired.sessions;
        if (filePresence.decodeBatchSize) saved.restartRequired.decodeBatchSize = fileConfig.restartRequired.decodeBatchSize;
        if (filePresence.reuseSessions) saved.restartRequired.reuseSessions = fileConfig.restartRequired.reuseSessions;
        if (filePresence.mtp) saved.restartRequired.mtp = fileConfig.restartRequired.mtp;
        if (filePresence.mtpMaxContext) saved.restartRequired.mtpMaxContext = fileConfig.restartRequired.mtpMaxContext;
        if (filePresence.warmup) saved.restartRequired.warmup = fileConfig.restartRequired.warmup;
        if (filePresence.memorySampleMs) saved.restartRequired.memorySampleMs = fileConfig.restartRequired.memorySampleMs;
        if (filePresence.maxDeviceBytes) saved.restartRequired.maxDeviceBytes = fileConfig.restartRequired.maxDeviceBytes;
        if (filePresence.maxPinnedHostBytes) saved.restartRequired.maxPinnedHostBytes = fileConfig.restartRequired.maxPinnedHostBytes;
        if (filePresence.maxSessionHostBytes) saved.restartRequired.maxSessionHostBytes = fileConfig.restartRequired.maxSessionHostBytes;
        if (filePresence.env) saved.restartRequired.env = fileConfig.restartRequired.env;

        options.initialSavedConfig = std::move(saved);
        options.hasInitialSavedConfig = true;
    }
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

#ifdef _WIN32
std::wstring BuildRestartCommandLine(const std::filesystem::path& exePath,
                                     const std::filesystem::path& workerExecutable,
                                     const std::filesystem::path& configFile,
                                     const std::filesystem::path& shutdownFile,
                                     const std::filesystem::path& reportFile,
                                     bool tui,
                                     bool tuiCompact,
                                     bool tuiPlain,
                                     int tuiRefreshMs,
                                     std::string_view tuiSeam) {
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
    if (tui) {
        cmd += L" --tui";
        if (tuiCompact) cmd += L" --tui-compact";
        if (tuiPlain) cmd += L" --tui-plain";
        if (!tuiSeam.empty() && tuiSeam != "block") cmd += L" --tui-seam " + QuoteWin32CommandLineArg(std::wstring(tuiSeam.begin(), tuiSeam.end()));
        if (tuiRefreshMs != 250) cmd += L" --tui-refresh-ms " + std::to_wstring(tuiRefreshMs);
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

#else
std::vector<std::string> BuildRestartArguments(const std::filesystem::path& exePath,
                                               const std::filesystem::path& workerExecutable,
                                               const std::filesystem::path& configFile,
                                               const std::filesystem::path& shutdownFile,
                                               const std::filesystem::path& reportFile,
                                               bool tui,
                                               bool tuiCompact,
                                               bool tuiPlain,
                                               int tuiRefreshMs,
                                               std::string_view tuiSeam) {
    std::vector<std::string> args{exePath.string(), "--worker", workerExecutable.string(),
                                  "--config", configFile.string()};
    if (!shutdownFile.empty()) {
        args.push_back("--shutdown-file");
        args.push_back(shutdownFile.string());
    }
    if (!reportFile.empty()) {
        args.push_back("--report");
        args.push_back(reportFile.string());
    }
    if (tui) {
        args.push_back("--tui");
        if (tuiCompact) args.push_back("--tui-compact");
        if (tuiPlain) args.push_back("--tui-plain");
        if (!tuiSeam.empty() && tuiSeam != "block") {
            args.push_back("--tui-seam");
            args.emplace_back(tuiSeam);
        }
        if (tuiRefreshMs != 250) {
            args.push_back("--tui-refresh-ms");
            args.push_back(std::to_string(tuiRefreshMs));
        }
    }
    return args;
}

std::vector<std::string> CaptureEnvironmentBlock() {
    std::vector<std::string> block;
    for (char** entry = environ; entry != nullptr && *entry != nullptr; ++entry) block.emplace_back(*entry);
    return block;
}

#endif

bool ApplyServerProcessPriority(std::string_view priority, std::string* warning) {
    if (!IsValidProcessPriority(priority)) {
        if (warning) *warning = "Invalid process priority level: " + std::string(priority);
        return false;
    }
#ifdef _WIN32
    DWORD cls = NORMAL_PRIORITY_CLASS;
    if (priority == "above_normal") cls = ABOVE_NORMAL_PRIORITY_CLASS;
    else if (priority == "high") cls = HIGH_PRIORITY_CLASS;
    if (priority == "normal" && GetPriorityClass(GetCurrentProcess()) == NORMAL_PRIORITY_CLASS) {
        return true;
    }
    if (!SetPriorityClass(GetCurrentProcess(), cls)) {
        if (warning) {
            *warning = "SetPriorityClass(" + std::string(priority) + ") failed (error=" +
                std::to_string(GetLastError()) + ")";
        }
        return false;
    }
    return true;
#else
    if (priority == "normal") return true;
    const int niceness = (priority == "high") ? -10 : -5;
    errno = 0;
    if (::setpriority(PRIO_PROCESS, 0, niceness) != 0) {
        if (warning) {
            *warning = "setpriority(" + std::to_string(niceness) + ") failed: " + std::strerror(errno);
        }
        return false;
    }
    return true;
#endif
}

} // namespace aila::server
