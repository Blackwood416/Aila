#include "server/ServerConfig.hpp"
#include "server/ServerConfigInternal.hpp"

#include "runtime/BackendCatalog.hpp"
#include "server/ChatCodec.hpp"
#include "server/EnvCatalog.hpp"
#include "server/HttpServer.hpp"
#include "server/ServerJson.hpp"
#include "server/ServerLog.hpp"
#include "utils/ModelSpec.hpp"

#ifdef _WIN32
#include <Windows.h>
#else
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sys/resource.h>
#include <unistd.h>
extern char** environ;
#endif
#include <json/json.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace aila::server {
namespace config_detail {

[[noreturn]] void InvalidParam(const std::string& param, const std::string& message) {
    throw ApiError(400, "invalid_parameter", message, param);
}

bool HasNonWhitespace(std::string_view text) noexcept {
    for (const unsigned char ch : text) {
        if (ch > 0x20 && ch != 0x7f) return true;
    }
    return false;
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

} // namespace config_detail

using namespace config_detail;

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
            if (spec.is_bitsandbytes_4bit() || spec.quantization.quant_method == "aila_int4sym") {
                const bool int4sym = (spec.quantization.quant_method == "aila_int4sym");
                if (detail) {
                    *detail = "model_type=" + spec.model_type +
                              (int4sym ? ", aila_int4sym" : ", bnb_nf4") +
                              (spec.has_vision() ? ", vision (opt-in via -Vision / AILA_MUSE_VISION=1)" : "");
                }
                return std::string("muse_glimmer_nf4");
            }
            if (detail) *detail = "MuseGlimmer server backend requires MLX4, BNB NF4, or aila_int4sym weights";
            return std::nullopt;
        case ModelFamily::MistralLarge5:
            if (spec.is_mlx_mxfp4()) {
                if (detail) *detail = "model_type=" + spec.model_type + ", mxfp4";
                return std::string("mistral_large5_mxfp4");
            }
            if (detail) *detail = "MistralLarge5 server backend requires MXFP4 weights";
            return std::nullopt;
        case ModelFamily::Dory2:
            if (!spec.is_quantized()) {
                if (detail) *detail = "model_type=" + spec.model_type + ", bf16";
                return std::string("dory2_bf16");
            }
            if (spec.is_mlx_affine() && spec.quantization.group_size == 64) {
                if (detail) *detail = "model_type=" + spec.model_type + ", mlx_affine_" +
                                                   std::to_string(spec.quantization.bits) + "bit";
                return std::string("dory2_mlx");
            }
            if (detail) *detail = "Dory2 server backend requires BF16 or MLX affine (group_size=64) weights";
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

std::string DefaultFallbackModelId(std::string_view backend) {
    if (const auto* desc = runtime::FindBackend(backend)) {
        return std::string(desc->fallbackModelId);
    }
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
    return runtime::IsConcreteBackendId(value);
}

bool IsValidBackend(std::string_view value) noexcept {
    return value == "auto" || IsConcreteBackend(value);
}

bool IsValidKvType(std::string_view value) noexcept {
    return value == "auto" || value == "bf16" || value == "int8";
}

std::vector<std::string> ParseDpDeviceSelectors(std::string_view value) {
    return ParseDeviceSelectorList(value, "--dp-devices", 2, 16);
}

namespace config_detail {

std::vector<std::string> ParsePdDeviceSelectors(std::string_view value, std::string_view flagName) {
    return ParseDeviceSelectorList(value, flagName, 1, 8);
}

bool IsValidPdDevicesSpec(std::string_view value, std::string_view flagName) noexcept {
    try {
        (void)ParsePdDeviceSelectors(value, flagName);
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace config_detail

bool IsValidDpDevicesSpec(std::string_view value) noexcept {
    try {
        (void)ParseDpDeviceSelectors(value);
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

ModelSamplingDefaults ResolveModelSamplingDefaults(const std::filesystem::path& modelDirectory,
                                                   std::string_view backend) {
    ModelSamplingDefaults defaults;
    const auto* desc = runtime::FindBackend(backend);
    defaults.temperature = desc ? desc->defaultTemperature : 0.6;
    defaults.topP = 0.95;
    defaults.topK = 20;
    defaults.source = "family_preset";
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
