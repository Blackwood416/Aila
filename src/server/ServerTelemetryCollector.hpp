#pragma once

#include "ipc/InferenceProtocol.hpp"
#include "runtime/InferenceClient.hpp"
#include "server/SystemTelemetry.hpp"
#include "server/HttpServer.hpp"
#include "server/HttpServerHelpers.hpp"
#include "server/ServerLog.hpp"

#include <json/json.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace aila::server {

enum class WorkerRole { Unified, Prefill, Decode };

inline const char* WorkerRoleName(WorkerRole role) noexcept {
    switch (role) {
        case WorkerRole::Prefill: return "prefill";
        case WorkerRole::Decode: return "decode";
        default: return "unified";
    }
}

struct RequestRecord {
    using Clock = std::chrono::steady_clock;

    std::string id;
    std::string status = "running";
    std::string finishReason;
    std::string phase = "prefilling"; // "prefilling" | "thinking" | "generating"
    int64_t timestampMs = 0;
    Clock::time_point startedAt = Clock::now();
    Clock::time_point submittedAt{};
    Clock::time_point firstTokenAt{};
    bool hasFirstToken = false;
    uint64_t promptTokens = 0;
    uint64_t cachedPromptTokens = 0;
    std::optional<size_t> workerIndex;
    uint64_t sessionId = 0;
    bool sessionLocked = false;
    uint64_t maxNewTokens = 0;
    uint64_t liveTokens = 0;
    double decodeTokPerS = 0.0;
    double prefillTokPerS = 0.0;
    double ttftMs = 0.0;
    int64_t durationMs = 0;
    std::optional<double> vramHitRate;
    std::optional<uint64_t> generated;
    uint64_t peakPending = 0;
    uint64_t pauses = 0;

    Json::Value ToJson() const;
};

struct EngineTelemetryState {
    bool isMoe = false;
    int64_t expertsVram = 0;
    int64_t expertsRam = 0;
    int64_t expertsTotal = 0;
    double expertsRamGib = 0.0;
    std::optional<double> vramHitRate;
    bool pleHostRam = false;
    double pleRamGib = 0.0;
    bool mtpEnabled = false;
    int mtpWidth = 2;
    int mtpDraftSlots = 0;
    std::optional<double> mtpAcceptRate;
    std::optional<double> mtpAvgWindow;
    bool dflash2Enabled = false;
    std::string dflash2Quant;
    int dflash2BlockSize = 0;
    bool dflash2CodebooksOnHost = true;
    double dflash2DraftVramMb = 0.0;
    double dflash2SessionKvMb = 0.0;
    int layers = 0;
    int linearLayers = 0;
    std::map<std::string, std::map<int, detail::StageExpertCounts>> workerStageExperts;
    std::map<std::string, int> workerUnlabeledStageSeq;
    std::map<int, std::string> l0IndexToLuid;
    std::map<int, std::string> ppStageLuids;
    std::map<std::string, std::string> workerSourceToLuid;
    std::vector<std::string> knownL0Luids;
};

struct TelemetryHistoryPoint {
    double decodeTps = 0.0;
    double prefillTps = 0.0;
    std::optional<double> gpuLoadPct;
    double vramUsedGb = 0.0;
    double cpuPct = 0.0;
    double ramUsedGb = 0.0;
    std::optional<double> diskReadMbs;
    std::optional<double> diskWriteMbs;
};

struct TelemetryActiveSnap {
    std::optional<size_t> workerIndex;
    bool hasFirstToken = false;
    std::string requestId;
    uint64_t sessionId = 0;
    bool sessionLocked = false;
    uint64_t liveTokens = 0;
    uint64_t maxNewTokens = 0;
    uint64_t promptTokens = 0;
    uint64_t cachedPromptTokens = 0;
    double liveDecodeTps = 0.0;
    double prefillTokPerS = 0.0;
    double ttftMs = 0.0;
    int64_t elapsedMs = 0;
};

struct TelemetryCachedSlotSnap {
    size_t workerIndex = 0;
    uint64_t sessionId = 0;
    bool locked = false;
    uint64_t ctxUsed = 0;
};

struct TelemetryWorkerSnap {
    size_t index = 0;
    WorkerRole role = WorkerRole::Unified;
    std::string deviceSelector;
    std::string deviceLuid;
    std::string status;
    uint64_t activeRequests = 0;
    uint32_t maxSessions = 0;
    uint64_t cachedSessions = 0;
    uint64_t prefixHits = 0;
    uint64_t reusedTokens = 0;
    uint64_t totalServed = 0;
    uint64_t totalFailed = 0;
    double liveDecodeTokPerS = 0.0;
    uint64_t usmDeviceBytes = 0;
};

struct TelemetrySnapshot {
    bool isReady = false;
    bool initFailed = false;
    std::string initStage;
    std::string initDetail;
    int64_t timestampMs = 0;
    int64_t uptimeS = 0;

    std::string modelId;
    std::string backend;
    std::string kvType;
    uint32_t maxContextTokens = 0;
    uint32_t maxNewTokens = 0;
    uint32_t totalMaxSessions = 0;
    uint32_t perWorkerSessions = 0;
    uint32_t totalSlotCap = 0;
    uint64_t dpSize = 0;
    bool ppEnabled = false;
    std::vector<std::string> ppDevices;
    std::vector<std::string> ppDeviceLuids;
    std::string ppStageLayers;
    bool pdMode = false;
    uint64_t prefillWorkers = 0;
    uint64_t decodeWorkers = 0;
    uint64_t healthyPrefillWorkers = 0;
    uint64_t healthyDecodeWorkers = 0;
    uint64_t pdMinPrefillTokens = 0;
    uint64_t pdRouted = 0;
    uint64_t pdBypassed = 0;
    uint64_t pdFallback = 0;
    uint64_t pdLastTransferBytes = 0;
    double pdLastTransferMs = 0.0;
    uint32_t maxDecodeBatchSize = 1;
    uint32_t prefillChunkSize = 0;
    std::string host;
    uint16_t port = 0;
    bool reuseSessions = false;

    double lastDecodeSnap = 0.0;
    double lastPrefillTokPerS = 0.0;
    double lastTtftMs = 0.0;
    uint64_t lastPromptTokens = 0;
    uint64_t lastCachedTokens = 0;
    uint64_t totalRequestsServed = 0;
    uint64_t totalTokensGenerated = 0;
    uint64_t prefixHits = 0;
    uint64_t cachedPromptTokens = 0;
    size_t totalIdleCached = 0;
    size_t workerCount = 0;

    HardwareSnapshot latestHardware;
    std::vector<std::string> effectiveL0LuidOrder;
    bool hasUserTelemetryGpuOverride = false;
    uint64_t usmDevice = 0;
    int configuredCpuThreads = 0;
    EngineTelemetryState engineTelemetry;

    std::vector<TelemetryActiveSnap> activeSlots;
    std::vector<TelemetryCachedSlotSnap> cachedSlots;
    std::vector<TelemetryWorkerSnap> workers;
    std::vector<TelemetryHistoryPoint> history;
    std::vector<RequestRecord> recentReversed;
    std::optional<ServerLogEntry> latestLog;
};

struct WorkerMemorySampleResult {
    std::optional<ipc::v2::RuntimeMemoryInfo> info;
    const char* error = nullptr;
    std::string errorDetail;
    bool dead = false;
};

struct RuntimeMemoryReportState {
    std::optional<ipc::v2::RuntimeMemoryInfo> info;
    const char* error = nullptr;
    std::chrono::steady_clock::time_point observedAt{};
    uint64_t samples = 0;
    uint64_t busySamples = 0;
    uint64_t failures = 0;
    bool samplingStopped = true;
};

struct TransportMetricsSnapshot {
    uint64_t peakPending = 0;
    uint64_t peakHandoff = 0;
    uint64_t pauseTicks = 0;
};

struct TelemetrySamplerHooks {
    std::function<HardwareSnapshot()> sample;
    std::function<void()> resetBaselines;
};

// Dedicated telemetry subsystem with its own telemetryMutex_.
// Lock ordering: configMutex_ -> poolMutex_ -> telemetryMutex_.
// SerializeTelemetrySnapshot() is static and always runs outside all mutexes.
class ServerTelemetryCollector final {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr std::chrono::milliseconds kDefaultTelemetrySampleInterval{1000};
    static constexpr std::chrono::milliseconds kDefaultTelemetryConsumerLease{15000};

    ServerTelemetryCollector() = default;
    ~ServerTelemetryCollector();
    ServerTelemetryCollector(const ServerTelemetryCollector&) = delete;
    ServerTelemetryCollector& operator=(const ServerTelemetryCollector&) = delete;

    void InitFromOptions(const ServerOptions& options);

    // Structured IPC v2 engine_telemetry_v1 ingestion (preferred over log parsing).
    void ObserveModelTelemetry(const std::string& workerSource,
                               const ipc::v2::EngineTelemetryMetadata& meta);
    void ObserveTelemetryEvent(const std::string& workerSource,
                               const ipc::v2::EngineTelemetryEvent& event);

    // Fallback log parser for workers that do not advertise engine_telemetry_v1.
    void ObserveLogLine(const ServerLogEntry& entry);

    // Request lifecycle speed & transport observations.
    void RecordRequestStart(uint64_t promptTokens, uint64_t cachedTokens);
    void RecordFirstToken(double prefillTokPerS, double ttftMs);
    void RecordToken(double liveDecodeTps);
    void UpdateLastDecodeTokPerS(double tokPerS) noexcept;
    void ObserveTransport(size_t pending, size_t handoff, bool paused) noexcept;

    // Background hardware and worker memory sampling threads.
    void ConfigureTelemetrySamplingForTest(
        std::chrono::milliseconds sampleInterval,
        std::chrono::milliseconds consumerLease,
        TelemetrySamplerHooks hooks = {});
    bool IsTelemetrySamplingPaused() const;

    void StartTelemetrySampling(
        std::function<double()> liveDecodeProvider,
        std::function<std::vector<std::string>()> workerLogSourcesProvider,
        bool installGlobalLogObserver = false);
    void StopTelemetrySampling();

    void StartMemorySampling(
        std::chrono::milliseconds interval,
        uint64_t expectedDevLimit,
        uint64_t expectedPinnedLimit,
        std::function<std::vector<std::shared_ptr<runtime::InferenceClient>>()> clientsProvider,
        std::function<void(const std::vector<WorkerMemorySampleResult>&)> onPerWorkerSample);
    void StopMemorySampling();

    // L0 / PP LUID helpers (lock telemetryMutex_ internally).
    std::vector<std::string> BuildEffectiveL0LuidOrder(
        const std::vector<std::string>& workerLogSources) const;
    std::string ResolveWorkerLuid(
        const std::string& workerLogSource,
        std::string_view deviceSelector) const;
    std::vector<std::string> BuildPpDeviceLuidStrings(
        const std::vector<std::string>& ppDevices) const;
    Json::Value BuildPpDeviceLuids(
        const std::vector<std::string>& ppDevices) const;

    // Thread-safe state copies for /health and /api/telemetry.
    EngineTelemetryState SnapshotEngineState() const;
    RuntimeMemoryReportState SnapshotRuntimeMemory() const;
    TransportMetricsSnapshot SnapshotTransportMetrics() const noexcept;
    std::optional<double> CurrentVramHitRate() const;

    // Populates telemetry-owned fields of TelemetrySnapshot under telemetryMutex_ only.
    void PopulateSnapshot(
        TelemetrySnapshot& snap,
        const std::vector<std::string>& workerLogSources,
        const std::vector<std::string>& ppDevices,
        uint64_t fallbackUsmDeviceBytes) const;

    // Pure lock-free JSON serialization (always called outside all mutexes).
    static Json::Value SerializeTelemetrySnapshot(const TelemetrySnapshot& snap);

    static bool HasUserTelemetryGpuOverride();
    static int64_t NowUnixMs() noexcept;

private:
    void ApplyMetadataLocked(const std::string& workerSource,
                             const ipc::v2::EngineTelemetryMetadata& meta);
    std::vector<std::string> BuildEffectiveL0LuidOrderLocked(
        const std::vector<std::string>& workerLogSources) const;
    std::string ResolveLuidForSelectorLocked(std::string_view selector) const;
    std::vector<std::string> BuildPpDeviceLuidStringsLocked(
        const std::vector<std::string>& ppDevices) const;
    bool HasActiveConsumerLeaseLocked(Clock::time_point now) const noexcept;
    static void AtomicMax(std::atomic<uint64_t>& target, uint64_t value) noexcept;

    mutable std::mutex telemetryMutex_;
    std::map<std::string, std::string> envCopy_;
    Clock::time_point startedAt_ = Clock::now();
    EngineTelemetryState engineTelemetry_;
    HardwareSnapshot latestHardware_;
    std::deque<TelemetryHistoryPoint> telemetryHistory_;
    int configuredCpuThreads_ = 0;

    uint64_t lastPromptTokens_ = 0;
    uint64_t lastCachedTokens_ = 0;
    double lastPrefillTokPerS_ = 0.0;
    double lastTtftMs_ = 0.0;
    double pendingPrefillPeakTps_ = 0.0;

    // Cache-line isolated hot atomics to prevent false sharing across concurrent SSE streams.
    alignas(64) std::atomic<uint64_t> totalTokensGenerated_{0};
    alignas(64) std::atomic<double> lastDecodeTokPerS_{0.0};
    alignas(64) std::atomic<uint64_t> peakPending_{0};
    alignas(64) std::atomic<uint64_t> peakHandoff_{0};
    alignas(64) std::atomic<uint64_t> pauseTicks_{0};

    std::thread telemetryThread_;
    mutable std::condition_variable telemetryChanged_;
    bool telemetryStopRequested_ = false;
    bool telemetrySamplingStopped_ = true;
    bool telemetrySamplingPaused_ = false;
    bool logObserverInstalled_ = false;
    std::chrono::milliseconds telemetrySampleInterval_{kDefaultTelemetrySampleInterval};
    std::chrono::milliseconds telemetryConsumerLease_{kDefaultTelemetryConsumerLease};
    mutable Clock::time_point telemetryLeaseUntil_{};
    mutable bool hasTelemetryConsumerLease_ = false;
    TelemetrySamplerHooks testSamplerHooks_;

    std::thread memoryThread_;
    std::condition_variable memoryChanged_;
    bool memoryStopRequested_ = false;
    bool memorySamplingStopped_ = true;
    std::optional<ipc::v2::RuntimeMemoryInfo> memoryInfo_;
    const char* memoryError_ = nullptr;
    Clock::time_point memoryObservedAt_{};
    uint64_t memorySamples_ = 0;
    uint64_t memoryBusySamples_ = 0;
    uint64_t memoryFailures_ = 0;
};

} // namespace aila::server
