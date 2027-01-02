#pragma once

#include "runtime/BackendCatalog.hpp"
#include "server/ServerConfig.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>

namespace aila::server {

struct ServerOptions {
    std::filesystem::path workerExecutable;
    std::filesystem::path modelDirectory;
    std::filesystem::path asrModelDirectory;
    std::filesystem::path alignModelDirectory;
    std::filesystem::path ttsModelDirectory;
    std::filesystem::path yoloModelDirectory;
    std::filesystem::path logFile;
    std::filesystem::path configFile;
    std::filesystem::path shutdownFile;
    std::filesystem::path reportFile;
    std::string expectedBuildId;
    std::string modelId = "qwen3";
    std::string logLevel = "info";
    // Active resolved backend (concrete backend name or "multimodal" for mixed media-only).
    std::string backend = "qwen3_nf4";
    // Configured backend selection before "auto" resolution ("auto" or a concrete backend).
    std::string configuredBackend = "auto";
    // Active resolved KV type ("bf16" or "int8"); the int8 layout must also be
    // selected inside the worker (AILA_KV_QUANT=1 + AILA_KV_QUANT_FORMAT=int8).
    std::string kvType = "bf16";
    // Configured KV selection before "auto" resolution ("auto", "bf16", or "int8").
    std::string configuredKvType = "auto";
    // Optional ONEAPI_DEVICE_SELECTOR values applied only while launching the
    // corresponding worker process (empty = inherit process environment).
    std::string llmDeviceSelector;
    // Optional comma-separated DP worker device list (e.g. "0,1" or
    // "level_zero:0,level_zero:1"). Empty = single LLM worker.
    std::string dpDevices;
    std::vector<std::string> dpDeviceSelectors;
    std::string pdPrefillDevices;
    std::string pdDecodeDevices;
    std::vector<std::string> pdPrefillDeviceSelectors;
    std::vector<std::string> pdDecodeDeviceSelectors;
    uint32_t pdMinPrefillTokens = 256;
    uint32_t pdPrefillSessions = 1;
    std::string mediaDeviceSelector;
    std::string processPriority = "normal";
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string corsOrigin = "none";
    std::string apiKey;
    bool enableWebUi = true;
    bool openBrowser = false;
    bool tui = false;
    bool tuiCompact = false;
    bool tuiPlain = false;
    std::string tuiSeam = "block";
    int tuiRefreshMs = 250;
    std::string attachUrl;
    uint32_t maxSessions = 4;
    // Limit live requests with maxSessions even when the worker can retain an idle peer.
    bool twoChatCache = false;
    uint32_t SessionCapacity() const noexcept {
        const auto* desc = runtime::FindBackend(backend);
        return twoChatCache && reuseSessions && maxSessions == 1 &&
               desc != nullptr && desc->supportsTwoChatCache
            ? 2u : maxSessions;
    }
    bool IsPdMode() const noexcept {
        return !pdPrefillDeviceSelectors.empty() && !pdDecodeDeviceSelectors.empty();
    }
    bool IsPipelineMode() const noexcept {
        if (const auto it = env.find("AILA_PP_DEVICES");
            it != env.end() && it->second.find(',') != std::string::npos) {
            return true;
        }
        const char* value = std::getenv("AILA_PP_DEVICES");
        return value != nullptr && std::strchr(value, ',') != nullptr;
    }
    size_t WorkerCount() const noexcept {
        if (IsPdMode()) return pdPrefillDeviceSelectors.size() + pdDecodeDeviceSelectors.size();
        return dpDeviceSelectors.empty() ? 1u : dpDeviceSelectors.size();
    }
    uint32_t TotalMaxSessions() const noexcept {
        if (IsPdMode()) return static_cast<uint32_t>(pdDecodeDeviceSelectors.size()) * maxSessions;
        return static_cast<uint32_t>(WorkerCount()) * maxSessions;
    }
    uint32_t TotalSessionCapacity() const noexcept {
        if (IsPdMode()) return static_cast<uint32_t>(pdDecodeDeviceSelectors.size()) * SessionCapacity();
        return static_cast<uint32_t>(WorkerCount()) * SessionCapacity();
    }
    uint32_t maxDecodeBatchSize = 4;
    uint32_t contextTokens = 4096;
    uint32_t asrMaxSeq = 4096;
    uint32_t alignMaxSeq = 4096;
    uint32_t ttsMaxSeq = 4096;
    uint32_t prefillChunkSize = 512;
    bool reuseSessions = true;
    std::string mtp = "auto";
    uint32_t mtpMaxContext = 262144;
    bool warmup = true;
    // 0 means auto (track effective context - 1 up to protocol ceiling).
    uint32_t maxNewTokens = 0;
    double defaultTemperature = 0.6;
    double defaultTopP = 0.95;
    uint32_t defaultTopK = 20;
    // 0 means auto (scale with effective context within [2 MiB, 32 MiB]).
    size_t maxBodyBytes = 0;
    // 0 means auto (scale with effective maxNewTokens within [256 KiB, 256 MiB]).
    size_t maxOutputBytes = 0;
    size_t streamBufferBytes = 524288;
    uint64_t maxDeviceBytes = 0;
    uint64_t maxPinnedHostBytes = 0;
    uint64_t maxSessionHostBytes = 0;
    // Unified L2 Host-RAM and L3 Disk session state cache budgets (MiB; 0 disables a tier).
    uint64_t cacheRamMb = 8192;
    uint64_t cacheDiskMb = 16384;
    uint64_t cacheDiskMinTokens = 32768;
    std::filesystem::path cacheDir;
    // Allow transparent auto-resume on incoming inference when suspended without an active lease.
    bool vramYieldAutoResume = true;
    std::chrono::milliseconds streamStallTimeout{30000};
    // 0 means unlimited (disabled); non-zero is the per-request inactivity timeout.
    std::chrono::milliseconds requestTimeout{0};
    std::chrono::milliseconds drainTimeout{2000};
    // Opt-in CPU ledger observation. Zero leaves the original report/traffic unchanged.
    std::chrono::milliseconds memorySampleInterval{0};
    std::map<std::string, std::string> env;
    size_t appliedEnvCount = 0;
    bool persistentConfigLoaded = false;
    bool hasInitialSavedConfig = false;
    PersistentServerConfig initialSavedConfig;
};

// A local HTTP/1.1 text service. Device code is confined to the independently
// launched Worker; HTTP loops only touch ordinary C++ host state and sockets.
int RunHttpServer(const ServerOptions& options,
                  std::atomic<bool>& stopRequested,
                  bool* restartRequested = nullptr);

} // namespace aila::server
