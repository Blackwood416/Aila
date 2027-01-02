#pragma once

#include "ipc/InferenceProtocol.hpp"
#include "runtime/InferenceClient.hpp"
#include "server/ChatCodec.hpp"
#include "server/HttpServer.hpp"
#include "server/HttpServerHelpers.hpp"
#include "server/ServerLog.hpp"
#include "server/RuntimeLifecycleController.hpp"
#include "server/ServerTelemetryCollector.hpp"
#include "server/SessionStateStore.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace aila::server {

// Drains structured IPC v2 telemetry events from a worker that advertises
// engine_telemetry_v1 and forwards them to a callback without blocking tokens.
class WorkerTelemetryCapture final {
public:
    WorkerTelemetryCapture(std::shared_ptr<runtime::InferenceClient> client,
                           std::string source,
                           std::function<void(const std::string&, const ipc::v2::EngineTelemetryEvent&)> sink)
        : client_(std::move(client)), source_(std::move(source)), sink_(std::move(sink)) {
        if (client_ && client_->SupportsEngineTelemetry() && sink_) {
            thread_ = std::thread([this] { Run(); });
        }
    }
    ~WorkerTelemetryCapture() { Stop(); }
    WorkerTelemetryCapture(const WorkerTelemetryCapture&) = delete;
    WorkerTelemetryCapture& operator=(const WorkerTelemetryCapture&) = delete;

    void Stop() noexcept {
        stop_.store(true);
        if (client_) client_->CloseTelemetryStream();
        if (thread_.joinable()) {
            try { thread_.join(); } catch (...) {}
        }
    }

private:
    void Run() noexcept {
        try {
            while (!stop_.load()) {
                auto result = client_->ReadTelemetry(std::chrono::milliseconds(100));
                if (result.status == runtime::InferenceReadStatus::Event && result.event) {
                    sink_(source_, result.event->payload);
                } else if (result.status == runtime::InferenceReadStatus::Closed) {
                    break;
                }
            }
        } catch (...) {}
    }

    std::shared_ptr<runtime::InferenceClient> client_;
    std::string source_;
    std::function<void(const std::string&, const ipc::v2::EngineTelemetryEvent&)> sink_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

struct PrefixBlockHash {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    bool operator==(const PrefixBlockHash& other) const noexcept { return h1 == other.h1 && h2 == other.h2; }
};

struct CachedSession {
    std::shared_ptr<runtime::InferenceSession> session;
    std::vector<int32_t> tokens;
    std::vector<VisionTokenSpan> imageSpans;
    bool locked = false;
    uint64_t lastUsedSeq = 0;
    std::vector<PrefixBlockHash> blockPrefixHashes;
};

struct LlmWorkerInstance {
    size_t index = 0;
    WorkerRole role = WorkerRole::Unified;
    uint32_t maxSessions = 4;
    uint32_t sessionCapacity = 4;
    uint32_t prefillChunkSize = 512;
    std::string deviceSelector;
    std::string logSource = "worker:llm";
    std::shared_ptr<runtime::InferenceClient> client;
    std::shared_ptr<runtime::InferenceModel> model;
    std::unique_ptr<detail::WorkerLogCapture> workerLog;
    std::unique_ptr<WorkerTelemetryCapture> workerTelemetry;
    std::vector<CachedSession> cachedSessions;
    size_t activeSlots = 0;
    uint64_t totalServed = 0;
    uint64_t totalFailed = 0;
    uint64_t prefixHits = 0;
    uint64_t cachedPromptTokens = 0;
    bool supportsStateTransfer = false;
    bool supportsStateSnapshotV2 = false;
    bool supportsTrimMemory = false;
    aila::state::StateTruncationMode truncationMode = aila::state::StateTruncationMode::ExactOnly;
    std::string modelFingerprint;
    std::optional<ipc::v2::RuntimeMemoryInfo> memoryInfo;
    const char* memoryError = nullptr;
    uint64_t memorySamples = 0;
    uint64_t memoryBusySamples = 0;
    uint64_t memoryFailures = 0;
};

struct TakeSessionResult {
    size_t workerIndex = 0;
    std::shared_ptr<runtime::InferenceModel> model;
    std::shared_ptr<runtime::InferenceSession> session;
    std::vector<int32_t> cachedTokenIds;
    std::vector<VisionTokenSpan> cachedImageSpans;
    size_t cachedTokens = 0;
    size_t commonPrefix = 0;
    bool locked = false;
    bool slotAcquired = false;
    bool allWorkersBusy = false;
    bool noHealthyWorkers = false;
};

struct WorkerPoolHealthSnap {
    size_t index = 0;
    WorkerRole role = WorkerRole::Unified;
    uint32_t maxSessions = 4;
    std::string deviceSelector;
    std::string logSource;
    std::shared_ptr<runtime::InferenceClient> client;
    std::shared_ptr<runtime::InferenceModel> model;
    size_t activeSlots = 0;
    size_t cachedSessions = 0;
    size_t lockedCachedSessions = 0;
    uint64_t prefixHits = 0;
    uint64_t cachedPromptTokens = 0;
    uint64_t totalServed = 0;
    uint64_t totalFailed = 0;
    std::optional<ipc::v2::RuntimeMemoryInfo> memoryInfo;
};

struct PdMetricsSnapshot {
    uint64_t routed = 0;
    uint64_t bypassed = 0;
    uint64_t fallback = 0;
    uint64_t lastTransferBytes = 0;
    uint64_t lastTransferUs = 0;
};

struct PoolTelemetryData {
    size_t workerCount = 0;
    size_t totalIdleCached = 0;
    uint64_t totalPrefixHits = 0;
    uint64_t totalCachedPromptTokens = 0;
    uint64_t fallbackUsmDeviceBytes = 0;
    std::vector<std::string> workerLogSources;
    std::vector<TelemetryCachedSlotSnap> cachedSlots;
    std::vector<TelemetryWorkerSnap> workers;
};

// Dedicated LLM worker pool & prefix cache subsystem with its own poolMutex_.
// Lock ordering: configMutex_ -> poolMutex_ -> telemetryMutex_.
// InferenceClient::Snapshot() is ALWAYS called outside poolMutex_.
class WorkerPool final {
public:
    struct PdReleaseJob {
        size_t workerIndex = 0;
        std::shared_ptr<runtime::InferenceClient> client;
        std::string key;
    };

    explicit WorkerPool(bool reuseSessions = true, bool pdMode = false);
    ~WorkerPool();
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    static constexpr size_t kPrefixBlockSize = 256;
    static std::vector<PrefixBlockHash> ComputeBlockPrefixHashes(const std::vector<int32_t>& tokens);

    void Configure(bool reuseSessions, bool pdMode) noexcept;
    void SetStopping(bool stopping) noexcept;

    // Replaces the active worker set (used by startup bootstrap and CPU unit tests).
    // Returns (minContext, hasContext, hasVision, maxVisionImages).
    struct PublishSummary {
        uint32_t minContext = 0;
        bool hasContext = false;
        bool hasVision = false;
        uint32_t maxVisionImages = ipc::v2::kLegacyMaxVisionImages;
    };
    PublishSummary SetWorkers(std::vector<LlmWorkerInstance> loadedWorkers, uint32_t defaultContext);

    size_t WorkerCount() const;
    std::vector<std::shared_ptr<runtime::InferenceClient>> SnapshotClients() const;
    std::vector<std::string> SnapshotLogSources() const;
    std::vector<WorkerPoolHealthSnap> SnapshotForHealth() const;
    std::shared_ptr<runtime::InferenceClient> WorkerClientAt(size_t workerIndex) const;
    uint32_t WorkerPrefillChunkSizeAt(size_t workerIndex, uint32_t fallbackChunkSize) const;

    uint64_t EncodePublicSessionId(size_t workerIndex, uint64_t localSessionId) const;
    bool LlmDomainDead() const;
    bool HasHealthyWorkersWithRole(WorkerRole role) const;
    size_t EstimateBestPrefixLcp(WorkerRole role,
                                 const std::vector<int32_t>& prompt,
                                 const std::vector<VisionTokenSpan>& spans) const;
    // Computes {bestDecodeLcp, bestPrefillLcp} in a single lock acquisition with shared prompt block hashes.
    std::pair<size_t, size_t> EstimateBestPdPrefixLcps(const std::vector<int32_t>& prompt,
                                                       const std::vector<VisionTokenSpan>& spans) const;

    // Slot-change sequence (busy-slot waits) & capacity-release sequence (ResourceLimit retries).
    uint64_t SlotChangeSeq() const noexcept;
    bool WaitForSlotChange(uint64_t observedSeq, std::chrono::steady_clock::time_point deadline) const;
    uint64_t CapacityReleaseSeq() const noexcept;
    bool WaitForCapacityRelease(uint64_t observedSeq, std::chrono::steady_clock::time_point deadline) const;

    // Prefix-aware + least-loaded worker & cached session acquisition.
    TakeSessionResult AcquireWorkerSession(
        const std::vector<int32_t>& prompt,
        const std::vector<VisionTokenSpan>& promptSpans = {},
        bool allowFullMatch = false,
        bool forceEvict = false,
        const std::vector<bool>& skipWorkers = {},
        std::optional<WorkerRole> requiredRole = std::nullopt,
        bool allowReuse = true);

    void ReleaseWorkerSlot(size_t workerIndex) noexcept;
    void RollbackWorkerSlot(size_t workerIndex) noexcept;
    void KeepSession(size_t workerIndex, CachedSession value,
                     std::chrono::milliseconds spillTimeout = std::chrono::milliseconds(30000));

    // Unified L2 Host-RAM + L3 Disk session state cache (SessionStateStore).
    void ConfigureStateCache(StateCacheConfig config, std::string modelKey = {});
    SessionStateStore& StateStore() noexcept { return stateStore_; }
    const SessionStateStore& StateStore() const noexcept { return stateStore_; }
    StateCacheConfig StateCacheConfigSnapshot() const { return stateStore_.Config(); }
    StateCacheStats StateCacheStatsSnapshot() const { return stateStore_.Stats(); }
    void FlushStateCache() { stateStore_.WaitDiskIdle(); }
    bool HasPendingSmartSpillWork() const;
    bool SpillSessionState(size_t workerIndex,
                           const std::shared_ptr<runtime::InferenceSession>& session,
                           const std::vector<int32_t>& tokens,
                           const std::vector<VisionTokenSpan>& imageSpans,
                           std::chrono::milliseconds timeout,
                           StateEntryPriority priority = StateEntryPriority::Normal,
                           YieldSnapshotTier snapshotTier = YieldSnapshotTier::Auto,
                           uint64_t* outExportedBytes = nullptr);
    std::optional<StateCacheMatch> FindCachedState(
        size_t workerIndex,
        const std::vector<int32_t>& prompt,
        const std::vector<VisionTokenSpan>& promptSpans,
        size_t minUsableTokens = 0);
    bool RestoreSessionState(size_t workerIndex,
                             const std::shared_ptr<runtime::InferenceSession>& session,
                             const StateCacheMatch& match,
                             std::chrono::milliseconds timeout,
                             uint32_t* outContextLength = nullptr);
    void NoteStateRestoreFailure() { stateStore_.NoteRestoreFailure(); }
    bool ShouldAttemptSpill(size_t workerIndex, size_t tokenLen, bool hasImages, bool bypassMin = false) const;

    // VRAM Yield orchestration helpers (re-entrant across Yield/Resume cycles).
    SessionPreserveSummary PreserveAllCachedSessionsForYield(const YieldRequest& req);
    bool ReleaseAllCachedSessionsAndTrim(std::chrono::milliseconds timeout, std::string& errOut);
    bool SuspendAllWorkers(std::chrono::milliseconds shutdownTimeout);
    size_t RestoreYieldPreservedSessions(RestoreSessionPolicy policy,
                                         std::chrono::milliseconds timeout);
    bool SetCachedSessionLock(uint64_t publicSessionId, bool locked);
    bool HasUnlockedCachedSession(std::optional<size_t> workerIndex = std::nullopt) const;
    bool HasAvailableOrUnlockedSlot(std::optional<size_t> workerIndex, uint32_t defaultSessionCapacity) const;

    void RecordCacheHit(size_t workerIndex, uint64_t reusedTokens);
    void RecordWorkerOutcome(size_t workerIndex, bool failed);
    void ApplyMemorySamples(const std::vector<WorkerMemorySampleResult>& perWorker,
                            std::vector<std::string>& warningsOut);

    // Vision token count cache (bounded LRU/FIFO of 256 hashes).
    std::vector<std::optional<uint32_t>> LookupVisionTokenCounts(const std::vector<std::string>& hashes) const;
    void RememberVisionTokenCounts(const std::vector<std::string>& hashes, const std::vector<uint32_t>& counts);
    void ClearVisionTokenCountCache();

    // PD disaggregation metrics & async SHM transfer release queue.
    void RecordPdRouted(uint64_t bytes, uint64_t us) noexcept;
    void RecordPdBypassed() noexcept { pdBypassedRequests_.fetch_add(1); }
    void RecordPdFallback() noexcept { pdFallbackRequests_.fetch_add(1); }
    PdMetricsSnapshot SnapshotPdMetrics() const noexcept;
    std::string NextPdTransferKey();
    bool EnqueuePdRelease(size_t workerIndex,
                          std::shared_ptr<runtime::InferenceClient> client,
                          std::string key) noexcept;
    void WaitForPendingPdRelease(size_t workerIndex, std::chrono::milliseconds timeout);
    void StopPdReleaseThread(bool permanent = true) noexcept;

    // Captures pool-owned telemetry data under poolMutex_ (IPC snapshots passed in from outside).
    PoolTelemetryData CaptureTelemetryData(
        const std::vector<runtime::InferenceClientSnapshot>& workerIpcSnaps,
        const std::vector<TelemetryActiveSnap>& activeSlots) const;

    // Shuts down and clears all workers cleanly (releasing cached sessions outside poolMutex_).
    // Returns true if every worker client completed graceful shutdown without error.
    bool ShutdownAllWorkers(std::chrono::milliseconds shutdownTimeout);

private:
    struct SmartSpillJob {
        size_t workerIndex = 0;
        std::shared_ptr<runtime::InferenceSession> session;
        std::vector<int32_t> tokens;
        std::vector<VisionTokenSpan> imageSpans;
        std::chrono::milliseconds timeout{30000};
        StateEntryPriority priority = StateEntryPriority::Normal;
    };
    uint64_t EncodePublicSessionIdLocked(size_t workerIndex, uint64_t localSessionId) const noexcept;
    void PdReleaseLoop() noexcept;
    bool EnqueueSmartSpill(size_t workerIndex,
                           std::shared_ptr<runtime::InferenceSession> session,
                           std::vector<int32_t> tokens,
                           std::vector<VisionTokenSpan> imageSpans,
                           std::chrono::milliseconds timeout,
                           StateEntryPriority priority = StateEntryPriority::Normal) noexcept;
    void SmartSpillLoop() noexcept;
    void StopSmartSpillThread(bool drain) noexcept;
    void DrainSmartSpillQueue() noexcept;
    bool TeardownWorkersInternal(std::chrono::milliseconds shutdownTimeout, bool permanent);

    mutable std::mutex poolMutex_;
    mutable std::condition_variable slotAvailableCv_;
    uint64_t slotChangeSeq_ = 0;
    uint64_t capacityReleaseSeq_ = 0;
    std::vector<LlmWorkerInstance> workers_;
    bool reuseSessions_ = true;
    bool pdMode_ = false;
    std::atomic<bool> stopping_{false};
    bool shutdownCompleted_ = false;
    bool permanentStopped_ = false;
    size_t rrCursor_ = 0;
    uint64_t cacheLruSeq_ = 0;
    uint64_t prefixHits_ = 0;
    uint64_t cachedPromptTokens_ = 0;

    SessionStateStore stateStore_;
    std::string stateCacheModelKey_;
    std::atomic<uint64_t> stateTransferSeq_{0};

    std::unordered_map<std::string, uint32_t> visionTokenCountCache_;
    std::deque<std::string> visionTokenCountOrder_;

    std::atomic<uint64_t> pdTransferSeq_{0};
    std::atomic<uint64_t> pdRoutedRequests_{0};
    std::atomic<uint64_t> pdBypassedRequests_{0};
    std::atomic<uint64_t> pdFallbackRequests_{0};
    std::atomic<uint64_t> pdLastTransferBytes_{0};
    std::atomic<uint64_t> pdLastTransferUs_{0};

    std::mutex pdReleaseMutex_;
    std::condition_variable pdReleaseCv_;
    std::deque<PdReleaseJob> pdReleaseQueue_;
    std::unordered_map<size_t, size_t> pdPendingReleaseByWorker_;
    std::thread pdReleaseThread_;
    bool pdReleaseStop_ = false;

    mutable std::mutex smartSpillMutex_;
    std::condition_variable smartSpillCv_;
    std::deque<SmartSpillJob> smartSpillQueue_;
    std::thread smartSpillThread_;
    bool smartSpillStop_ = false;
    bool smartSpillDrainOnStop_ = false;
    size_t smartSpillInFlight_ = 0;
};

} // namespace aila::server
