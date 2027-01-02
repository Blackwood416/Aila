#pragma once

#include "ipc/InferenceProtocol.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Json {
class Value;
}

namespace aila::server {

struct ChatSettings;
struct ServerOptions;

struct ImmediateConfig {
    std::string modelId = "qwen3";
    std::string logLevel = "info";
    double defaultTemperature = 0.6;
    // 0 means auto (dynamically track effective context - 1).
    uint32_t maxNewTokens = 0;
    // 0 means auto (scale with effective context within [2 MiB, 32 MiB]).
    uint64_t maxBodyBytes = 0;
    // 0 means auto (scale with effective max_new_tokens within [256 KiB, 256 MiB]).
    uint64_t maxOutputBytes = 0;
    // 0 means unlimited (disabled); non-zero is the per-request inactivity timeout in ms.
    uint64_t requestTimeoutMs = 0;
    uint64_t streamStallMs = 30000;
    uint64_t streamBufferBytes = 524288;

    bool operator==(const ImmediateConfig& other) const noexcept;
    bool operator!=(const ImmediateConfig& other) const noexcept { return !(*this == other); }
};

struct RestartRequiredConfig {
    std::string model;
    std::string backend = "auto";
    std::string kvType = "auto";
    std::string llmDeviceSelector;
    std::string dpDevices;
    std::string pdPrefillDevices;
    std::string pdDecodeDevices;
    uint32_t pdMinPrefillTokens = 256;
    std::string mediaDeviceSelector;
    std::string processPriority = "normal";
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string corsOrigin = "none";
    std::string apiKey;
    bool enableWebUi = true;
    std::string logFile;
    std::string asrModel;
    std::string alignModel;
    std::string ttsModel;
    std::string yoloModel;
    uint32_t asrMaxSeq = 4096;
    uint32_t alignMaxSeq = 4096;
    uint32_t ttsMaxSeq = 4096;
    uint32_t context = 4096;
    uint32_t prefillChunkSize = 512;
    uint32_t sessions = 4;
    uint32_t decodeBatchSize = 4;
    bool reuseSessions = true;
    std::string mtp = "auto";
    uint32_t mtpMaxContext = 262144;
    bool warmup = true;
    uint64_t memorySampleMs = 0;
    uint64_t maxDeviceBytes = 0;
    uint64_t maxPinnedHostBytes = 0;
    uint64_t maxSessionHostBytes = 0;
    uint64_t cacheRamMb = 8192;
    uint64_t cacheDiskMb = 16384;
    uint64_t cacheDiskMinTokens = 32768;
    std::string cacheDir;
    bool vramYieldAutoResume = true;
    std::map<std::string, std::string> env;

    bool operator==(const RestartRequiredConfig& other) const noexcept;
    bool operator!=(const RestartRequiredConfig& other) const noexcept { return !(*this == other); }
};

struct PersistentServerConfig {
    ImmediateConfig immediate;
    RestartRequiredConfig restartRequired;
};

struct ConfigPresence {
    bool modelId = false;
    bool logLevel = false;
    bool defaultTemperature = false;
    bool maxNewTokens = false;
    bool maxBodyBytes = false;
    bool maxOutputBytes = false;
    bool requestTimeoutMs = false;
    bool streamStallMs = false;
    bool streamBufferBytes = false;

    bool model = false;
    bool backend = false;
    bool kvType = false;
    bool llmDeviceSelector = false;
    bool dpDevices = false;
    bool pdPrefillDevices = false;
    bool pdDecodeDevices = false;
    bool pdMinPrefillTokens = false;
    bool mediaDeviceSelector = false;
    bool processPriority = false;
    bool host = false;
    bool port = false;
    bool corsOrigin = false;
    bool apiKey = false;
    bool enableWebUi = false;
    bool logFile = false;
    bool asrModel = false;
    bool alignModel = false;
    bool ttsModel = false;
    bool yoloModel = false;
    bool asrMaxSeq = false;
    bool alignMaxSeq = false;
    bool ttsMaxSeq = false;
    bool context = false;
    bool prefillChunkSize = false;
    bool sessions = false;
    bool decodeBatchSize = false;
    bool reuseSessions = false;
    bool mtp = false;
    bool mtpMaxContext = false;
    bool warmup = false;
    bool memorySampleMs = false;
    bool maxDeviceBytes = false;
    bool maxPinnedHostBytes = false;
    bool maxSessionHostBytes = false;
    bool cacheRamMb = false;
    bool cacheDiskMb = false;
    bool cacheDiskMinTokens = false;
    bool cacheDir = false;
    bool vramYieldAutoResume = false;
    bool env = false;
};

std::filesystem::path CurrentServerExecutablePath();
std::filesystem::path DefaultConfigPath();
std::optional<std::string> InferServerBackendFromModelDir(const std::filesystem::path& modelDir,
                                                          std::string* detail = nullptr);
std::string DefaultFallbackModelId(std::string_view backend);
std::string SanitizeModelId(std::string_view raw);
std::string DeriveDefaultModelId(const std::filesystem::path& modelDir,
                                 std::string_view backend);
bool IsValidModelId(std::string_view value) noexcept;
bool IsValidHost(std::string_view value) noexcept;
bool IsConcreteBackend(std::string_view value) noexcept;
bool IsValidBackend(std::string_view value) noexcept;
bool IsValidKvType(std::string_view value) noexcept;
bool IsValidDpDevicesSpec(std::string_view value) noexcept;
std::vector<std::string> ParseDpDeviceSelectors(std::string_view value);
bool IsValidProcessPriority(std::string_view value) noexcept;
bool IsValidMtpMode(std::string_view value) noexcept;
bool IsValidTemperature(double value) noexcept;
bool IsValidMemorySampleMs(uint64_t value) noexcept;
bool IsValidEnvKey(std::string_view value) noexcept;
bool IsValidEnvValue(std::string_view value) noexcept;
bool IsValidCorsOrigin(std::string_view value) noexcept;
bool IsCorsEnabled(std::string_view corsOrigin) noexcept;
bool IsValidApiKey(std::string_view value) noexcept;
bool ConstantTimeEqual(std::string_view a, std::string_view b) noexcept;
std::optional<std::string_view> ExtractBearerToken(std::string_view authHeader) noexcept;
bool IsAuthorizedBearerHeader(std::string_view authHeader, std::string_view expectedApiKey) noexcept;
bool IsAuthorizedRequest(std::string_view authHeader, std::string_view xApiKeyHeader, std::string_view expectedApiKey) noexcept;
bool IsStateChangingApiPath(std::string_view path) noexcept;
bool RequiresHostHeaderValidation(std::string_view path) noexcept;
bool IsAllowedHostHeader(std::string_view hostHeader,
                         std::string_view boundHost,
                         uint16_t boundPort) noexcept;
bool IsHostHeaderAllowedForPath(std::string_view path,
                                std::string_view hostHeader,
                                std::string_view boundHost,
                                uint16_t boundPort) noexcept;
bool IsAllowedOriginHeader(std::string_view originHeader,
                           std::string_view boundHost,
                           uint16_t boundPort,
                           std::string_view corsOrigin,
                           bool isAdminEndpoint,
                           std::string_view hostHeader = {}) noexcept;
bool ShouldAttachCorsHeaders(std::string_view path,
                             std::string_view corsOrigin,
                             std::string_view requestOrigin,
                             std::string_view boundHost,
                             uint16_t boundPort,
                             std::string_view hostHeader = {}) noexcept;

Json::Value ParseStrictConfigJson(std::string_view body);
void ValidateRestartRequiredConfig(const RestartRequiredConfig& config, bool allowEmptyModel);
void ApplyConfigPatch(const Json::Value& root, PersistentServerConfig& target,
                      uint32_t maxNewTokensCeiling, bool allowEmptyModel,
                      ConfigPresence* presence = nullptr);
void LoadConfigFile(const std::filesystem::path& path, PersistentServerConfig& target,
                    ConfigPresence& presence);
void SaveConfigFileAtomic(const std::filesystem::path& path, const PersistentServerConfig& config);

Json::Value ToJson(const ImmediateConfig& config);
Json::Value ToJson(const RestartRequiredConfig& config);
Json::Value ToJson(const PersistentServerConfig& config);
Json::Value BuildApiConfigPayload(const std::filesystem::path& configPath,
                                  bool persistentLoaded,
                                  bool restartPending,
                                  const PersistentServerConfig& active,
                                  const PersistentServerConfig& saved,
                                  uint32_t maxNewTokensCeiling,
                                  uint32_t contextTokens,
                                  uint32_t maxVisionImages = aila::ipc::v2::kLegacyMaxVisionImages);

ImmediateConfig ExtractImmediateConfig(const ServerOptions& options);
RestartRequiredConfig ExtractRestartRequiredConfig(const ServerOptions& options);
uint32_t EffectiveMaxNewTokens(uint32_t configured, uint32_t ceiling) noexcept;
size_t EffectiveMaxBodyBytes(uint64_t configured, uint32_t maxContextTokens) noexcept;
size_t EffectiveMaxOutputBytes(uint64_t configured, uint32_t effectiveMaxNewTokens) noexcept;
void ApplyImmediateConfig(const ImmediateConfig& immediate, ServerOptions& options, ChatSettings& chat,
                          uint32_t maxNewTokensCeiling = 0);

struct CliParseResult {
    ConfigPresence cliProvided;
    std::map<std::string, std::string> cliEnvOverrides;
    std::filesystem::path cliConfigPath;
    bool configProvided = false;
    bool helpRequested = false;
};

struct ModelSamplingDefaults {
    double temperature = 0.6;
    double topP = 0.95;
    uint32_t topK = 20;
    std::string source = "default";
};

ModelSamplingDefaults ResolveModelSamplingDefaults(const std::filesystem::path& modelDirectory,
                                                   std::string_view backend);

std::string ServerCliUsage();
CliParseResult ParseServerCliArgs(const std::vector<std::string>& args, ServerOptions& options);
CliParseResult ParseServerCliArgs(int argc, const char* const* argv, ServerOptions& options);
void ResolveServerStartupOptions(const CliParseResult& parsed, ServerOptions& options);
bool ApplyServerProcessPriority(std::string_view priority, std::string* warning = nullptr);

bool TryApplyNoValueCliFlag(std::string_view name, ServerOptions& options, ConfigPresence& cliProvided) noexcept;
bool TryApplyValueCliFlag(std::string_view name, std::string_view value,
                          ServerOptions& options, ConfigPresence& cliProvided);
std::string BuildBrowserLaunchUrl(std::string_view host, uint16_t port);
#ifdef _WIN32
std::wstring BuildRestartCommandLine(const std::filesystem::path& exePath,
                                     const std::filesystem::path& workerExecutable,
                                     const std::filesystem::path& configFile,
                                     const std::filesystem::path& shutdownFile = {},
                                     const std::filesystem::path& reportFile = {},
                                     bool tui = false,
                                     bool tuiCompact = false,
                                     bool tuiPlain = false,
                                     int tuiRefreshMs = 250,
                                     std::string_view tuiSeam = "block");
std::vector<wchar_t> CaptureEnvironmentBlock();
#else
// argv for re-executing the server after a restart request.
std::vector<std::string> BuildRestartArguments(const std::filesystem::path& exePath,
                                               const std::filesystem::path& workerExecutable,
                                               const std::filesystem::path& configFile,
                                               const std::filesystem::path& shutdownFile = {},
                                               const std::filesystem::path& reportFile = {},
                                               bool tui = false,
                                               bool tuiCompact = false,
                                               bool tuiPlain = false,
                                               int tuiRefreshMs = 250,
                                               std::string_view tuiSeam = "block");
// "NAME=value" entries of the process environment at startup.
std::vector<std::string> CaptureEnvironmentBlock();
#endif

} // namespace aila::server
