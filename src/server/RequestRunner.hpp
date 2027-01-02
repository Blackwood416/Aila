#pragma once

#include "runtime/InferenceClient.hpp"
#include "server/ChatCodec.hpp"
#include "server/HttpServer.hpp"
#include "server/HttpServerHelpers.hpp"
#include "server/MediaJobTracker.hpp"
#include "server/MediaWorkerClient.hpp"
#include "server/ModelWeightPrefetcher.hpp"
#include "server/RuntimeLifecycleController.hpp"
#include "server/ServerConfig.hpp"
#include "server/ServerJson.hpp"
#include "server/ServerLog.hpp"
#include "server/ServerTelemetryCollector.hpp"
#include "server/WorkerPool.hpp"

#include <drogon/HttpRequest.h>
#include <drogon/HttpResponse.h>
#include <json/json.h>
#include <trantor/net/EventLoop.h>
#include <trantor/net/TcpConnection.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

class Tokenizer;

namespace aila::server {

using HttpReply = std::function<void(const drogon::HttpResponsePtr&)>;

drogon::HttpResponsePtr JsonResponse(std::string body, int status = 200);
ApiError ClientError(const runtime::InferenceClientError& error);

// Pure C++ SSE backpressure state machine (unit-testable without Drogon/sockets).
class SseStreamPump final {
public:
    using Clock = std::chrono::steady_clock;

    static constexpr size_t kMaxFrameBytes = 256 * 1024;
    static constexpr size_t kClosingChunkBytes = 5;

    static size_t ChunkedFrameBytes(size_t dataBytes) noexcept;
    static bool IsDoneFrame(std::string_view frame) noexcept {
        return frame == "data: [DONE]\n\n";
    }

    enum class Action {
        Idle,
        SendFrame,
        Stalled,
        SlowClientTimeout,
        TransportLimitExceeded,
        BeginDrain
    };

    struct PumpStep {
        Action action = Action::Idle;
        std::string frame;
        size_t frameBytes = 0;
    };

    bool CanEnqueue(size_t frameBytes, size_t streamBufferLimit) const noexcept;
    // Returns true if the caller should schedule Pump() on the I/O loop.
    bool Enqueue(std::string frame);
    // Returns true if the caller should schedule Pump() on the I/O loop.
    bool RequestEnd() noexcept;
    void MarkDrainStarted() noexcept { drainStarted_ = true; }
    bool DrainStarted() const noexcept { return drainStarted_; }
    bool Empty() const noexcept { return pendingFrames_.empty(); }
    size_t PendingBytes() const noexcept { return pendingFrameBytes_; }
    size_t PendingFrameCount() const noexcept { return pendingFrames_.size(); }
    bool IsStalled() const noexcept { return stalledAt_ != Clock::time_point{}; }
    void ClearPumpScheduled() noexcept { pumpScheduled_ = false; }
    void Clear();

    PumpStep NextStep(size_t socketPendingBytes,
                      size_t streamBufferLimit,
                      std::chrono::milliseconds stallTimeout,
                      Clock::time_point now);

    // Drains up to `maxBatch` ready frames under a single lock while respecting
    // `streamBufferLimit` against simulated chunked growth. Returns the terminal
    // Action after the drained frames (SendFrame indicates the batch limit or
    // simulated buffer budget was reached with at least one frame dequeued).
    Action DrainBatch(size_t socketPendingBytes,
                      size_t streamBufferLimit,
                      std::chrono::milliseconds stallTimeout,
                      Clock::time_point now,
                      std::vector<std::string>& outFrames,
                      size_t& outMaxHandoffBytes,
                      size_t maxBatch = 32);

private:
    std::deque<std::string> pendingFrames_;
    size_t pendingFrameBytes_ = 0;
    bool pumpScheduled_ = false;
    bool streamEndRequested_ = false;
    bool drainStarted_ = false;
    Clock::time_point stalledAt_{};
};

class RequestRunner;

class RequestRun final : public std::enable_shared_from_this<RequestRun> {
public:
    using Clock = std::chrono::steady_clock;

    RequestRun(std::shared_ptr<RequestRunner> owner,
               const trantor::TcpConnectionPtr& connection,
               HttpReply reply,
               std::string body,
               ChatIdentity identity,
               bool isTextCompletion = false);

    void Execute() noexcept;
    void ArmDeadline();
    void Cancel(const std::string& reason);
    void Disconnected();
    void JobFinished();

    const std::string& Id() const { return identity_.id; }
    const trantor::TcpConnection* Key() const { return key_; }
    bool Reclaimable() const { return jobDone_.load() && ioDone_.load(); }
    bool UsesInferenceSlot() const { return !inferenceDone_.load(); }
    void SetSessionLocked(bool locked) noexcept { sessionLocked_.store(locked, std::memory_order_release); }
    bool SessionLocked() const noexcept { return sessionLocked_.load(std::memory_order_acquire); }
    void ObserveTransport(size_t pending, bool paused) noexcept;
    bool HasRecordedFirstToken() const noexcept { return firstTokenRecorded_; }
    void MarkFirstTokenRecorded(Clock::time_point now) noexcept {
        firstTokenRecorded_ = true;
        firstTokenAt_ = now;
    }
    void RecordToken(Clock::time_point now, double& outLiveTps);
    uint64_t PeakPendingBytes() const noexcept { return peakPendingBytes_.load(std::memory_order_relaxed); }
    uint64_t PauseCount() const noexcept { return pauseCount_.load(std::memory_order_relaxed); }
    uint64_t LiveTokens() const noexcept { return liveTokenCount_.load(std::memory_order_relaxed); }
    int64_t LastTokenAtNs() const noexcept { return lastTokenAtNs_.load(std::memory_order_acquire); }
    double LiveDecodeTokPerS() const noexcept { return liveDecodeTps_.load(std::memory_order_relaxed); }

private:
    bool HasTimeout() const noexcept { return idleTimeout_ > std::chrono::milliseconds(0); }
    Clock::time_point Deadline() const noexcept {
        return Clock::time_point(Clock::duration(deadlineNs_.load(std::memory_order_acquire)));
    }
    void TouchActivity() noexcept;
    std::chrono::milliseconds RemainingBudget() const noexcept;
    void MarkTimedOut();
    void ScheduleDeadlineCheck();
    void ArmTimeoutGraceOnLoop();
    bool Alive();
    bool Offer(std::string frame, bool allowAfterTimeout = false);
    bool OfferAll(std::vector<std::string> frames, bool allowAfterTimeout = false);
    void StartStream(drogon::ResponseStreamPtr value);
    void SendHeaders();
    void SendJson(std::string body, int status);
    void SendError(const ApiError& error, ChatOutput* output);
    void Pump();
    void SchedulePump();
    void EndStream();
    void BeginDrainOnLoop();
    void DrainOnLoop();
    void CloseOnLoop(bool force);
    void MarkIoDone();
    std::string CancellationReason() const;

    std::weak_ptr<RequestRunner> owner_;
    std::weak_ptr<trantor::TcpConnection> connection_;
    const trantor::TcpConnection* key_;
    trantor::EventLoop* loop_;
    HttpReply reply_;
    std::string body_;
    ChatIdentity identity_;
    bool isTextCompletion_ = false;
    std::chrono::milliseconds idleTimeout_{0};
    std::atomic<int64_t> deadlineNs_{0};
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    SseStreamPump streamPump_;
    std::string cancellationReason_;
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> timedOut_{false};
    std::atomic<bool> jobDone_{false};
    std::atomic<bool> ioDone_{false};
    std::atomic<bool> ioFailed_{false};
    std::atomic<bool> deliveryComplete_{false};
    std::atomic<bool> inferenceDone_{false};
    std::atomic<bool> sessionLocked_{false};
    std::atomic<uint64_t> peakPendingBytes_{0};
    std::atomic<uint64_t> pauseCount_{0};
    size_t localPeakHandoff_{0};
    std::atomic<uint64_t> liveTokenCount_{0};
    std::atomic<int64_t> lastTokenAtNs_{0};
    std::atomic<double> liveDecodeTps_{0.0};
    bool firstTokenRecorded_ = false;
    Clock::time_point firstTokenAt_{};
    std::deque<Clock::time_point> recentTokenTimes_;
    bool responseStarted_ = false;
    bool streaming_ = false;
    // I/O loop-only state.
    drogon::ResponseStreamPtr stream_;
    trantor::TimerId timer_ = trantor::InvalidTimerId;
    trantor::TimerId deadlineTimer_ = trantor::InvalidTimerId;
    Clock::time_point drainDeadline_{};
    Clock::time_point drainMaxDeadline_{};
    std::chrono::milliseconds drainStallWindow_{2000};
    size_t lastDrainPendingBytes_ = 0;
    bool draining_ = false;
};

// Coordinates request admission/execution, configuration, media workers,
// WorkerPool, and ServerTelemetryCollector.
//
// Strict lock ordering:
//   configMutex_ -> requestMutex_ -> poolMutex_ -> telemetryMutex_
// InferenceClient::Snapshot() and SerializeTelemetrySnapshot() are always
// called outside all mutexes.
class RequestRunner final : public std::enable_shared_from_this<RequestRunner> {
public:
    using Clock = std::chrono::steady_clock;

    struct ConfigSnapshot {
        ServerOptions options;
        ChatSettings chat;
    };

    struct PlannedModalities {
        bool llm = false;
        bool asr = false;
        bool align = false;
        bool tts = false;
        bool yolo = false;
    };

    RequestRunner(ServerOptions options, uint32_t maxNewTokensCeiling);
    ~RequestRunner();
    RequestRunner(const RequestRunner&) = delete;
    RequestRunner& operator=(const RequestRunner&) = delete;

    WorkerPool& Pool() noexcept { return workerPool_; }
    const WorkerPool& Pool() const noexcept { return workerPool_; }
    ServerTelemetryCollector& Telemetry() noexcept { return telemetry_; }
    const ServerTelemetryCollector& Telemetry() const noexcept { return telemetry_; }
    MediaJobTracker& MediaJobs() noexcept { return mediaJobs_; }
    RuntimeLifecycleController& RuntimeLifecycle() noexcept { return runtimeLifecycle_; }
    const RuntimeLifecycleController& RuntimeLifecycle() const noexcept { return runtimeLifecycle_; }

    // Startup & lifecycle.
    void SetInitProgress(std::string stage, std::string detail = {});
    void SetInitFailed(std::string detail);
    void StartTelemetrySampling();
    void StartMemorySampling();
    void StopMemorySampling();
    void RunWorkerBootstrap(std::atomic<bool>& stopRequested,
                            std::atomic<bool>& appEnded,
                            std::mutex& initSyncMutex,
                            std::condition_variable& initSyncCv,
                            bool& loopStarted,
                            std::exception_ptr& initException,
                            int mediaLogLevel,
                            std::string llmCapability);

    void PublishLlmWorkers(std::vector<LlmWorkerInstance> loadedWorkers,
                           std::shared_ptr<const Tokenizer> loadedTokenizer,
                           uint32_t newCeiling);
    void PublishDiffusionWorker(std::shared_ptr<MediaWorkerClient> worker, bool visionEnabled, uint32_t maxSeq);
    void PublishMediaWorker(const std::string& modality, std::shared_ptr<MediaWorkerClient> worker);

    // Connection & request admission.
    void Connected(const trantor::TcpConnectionPtr& connection);
    bool ClaimConnection(const trantor::TcpConnectionPtr& connection);
    void SocketOptions(int descriptor);
    void Handle(const drogon::HttpRequestPtr& request, HttpReply callback, bool isTextCompletion = false);
    bool PostMediaJob(std::function<void()> job);
    bool PostControlJob(std::function<void()> job);

    // Runtime lifecycle (VRAM Yield / Resume) & Session State Cache control plane.
    RuntimePowerState RuntimePower() const noexcept { return runtimeLifecycle_.StateFast(); }
    EnsureActiveResult EnsureRuntimeActiveForRequest(std::chrono::milliseconds waitBudget);
    void CheckMediaAdmissionOrThrow() const;
    bool HasPlannedMediaModality(MediaKind kind) const;
    Json::Value GetRuntimeStatusJson() const;
    LifecycleOpResult HandleRuntimeYield(std::string_view body);
    LifecycleOpResult HandleRuntimeResume(std::string_view body);
    Json::Value HandleRuntimePrefetch(std::string_view body, int& httpStatusOut);
    Json::Value GetCacheStatusJson() const;
    Json::Value GetCacheEntriesJson() const;
    Json::Value HandleCacheFlush();
    Json::Value HandleCachePin(std::string_view body);
    Json::Value HandleCacheEvict(std::string_view body);
    Json::Value HandleCacheDelete(std::string_view key, bool includePinned);

    // Request lifecycle observations.
    size_t ActiveInferenceCount() const;
    bool CanPotentiallyAcquireSession(const RequestRun* requester,
                                      std::optional<size_t> workerIndex = std::nullopt) const;
    void ObserveWorkerBound(const RequestRun* run, size_t workerIndex);
    void ObserveSession(const RequestRun* run, size_t workerIndex, uint64_t localSessionId, bool locked);
    bool SetSessionLock(uint64_t sessionId, bool locked, std::string& stateOut);
    void ObserveCache(const RequestRun* run, uint64_t count);
    void ObserveRequestStart(const RequestRun* run, uint64_t promptTokens, uint64_t cachedTokens,
                             uint64_t maxNewTokens,
                             std::optional<Clock::time_point> submittedAtOverride = std::nullopt);
    void ObserveFirstToken(RequestRun* run, Clock::time_point now);
    void ObserveToken(RequestRun* run);
    void ObserveTransport(RequestRun* run, size_t pending, size_t handoff, bool paused) noexcept;
    void Outcome(const RequestRun* run, std::string status, std::optional<uint64_t> generated,
                 std::string finishReason = {}, int64_t durationMs = 0);
    void Retire(const RequestRun* run);

    // Config, models, health, telemetry.
    std::shared_ptr<const ConfigSnapshot> SnapshotConfig() const;
    std::chrono::milliseconds SnapshotRequestTimeout() const;
    std::chrono::milliseconds DrainTimeout() const;
    std::pair<size_t, std::chrono::milliseconds> SnapshotTransportLimits() const noexcept;
    Json::Value GetConfigReport() const;
    Json::Value UpdateConfig(std::string_view body);
    Json::Value RequestRestart(std::string_view body);
    Json::Value BuildModelsJson() const;
    std::string MediaModelId(std::string_view modality) const;
    Json::Value BuildReadyEventJson() const;
    Json::Value Report() const;
    Json::Value TelemetryReport() const;

    // Media & tokenizer accessors (thread-safe snapshots).
    std::shared_ptr<const Tokenizer> GetTokenizer() const;
    std::shared_ptr<MediaWorkerClient> DiffusionWorker() const;
    std::shared_ptr<MediaWorkerClient> AsrWorker() const;
    std::shared_ptr<MediaWorkerClient> AlignWorker() const;
    std::shared_ptr<MediaWorkerClient> TtsWorker() const;
    std::shared_ptr<MediaWorkerClient> YoloWorker() const;

    // Shutdown.
    void BeginShutdown();
    bool FinishShutdown();
    bool LlmDomainDead() const { return workerPool_.LlmDomainDead(); }

    // Atomic lifecycle flags.
    bool IsReady() const noexcept { return ready_.load(); }
    bool IsStopping() const noexcept { return stopping_.load(); }
    bool IsInitDone() const noexcept { return initDone_.load(); }
    bool IsRestartRequested() const noexcept { return restartRequested_.load(); }
    void SetReady(bool v) noexcept {
        ready_.store(v);
        if (v && runtimeLifecycle_.StateFast() == RuntimePowerState::Initializing) {
            runtimeLifecycle_.MarkActive();
        }
    }
    void SetInitDone(bool v) noexcept { initDone_.store(v); }

private:
    struct Connection {
        std::weak_ptr<trantor::TcpConnection> connection;
        std::weak_ptr<RequestRun> run;
        uint64_t requests = 0;
    };
    struct Active {
        std::shared_ptr<RequestRun> run;
        RequestRecord record;
    };
    struct ModelListState {
        std::string llmId;
        std::string asrId;
        std::string alignId;
        std::string ttsId;
        std::string yoloId;
        Json::Value listJson;
    };

    void PublishConfigSnapshotLocked();
    ModelListState BuildModelListState() const;
    double ComputeLiveDecodeTps() const;
    void InitStateCacheAndLifecycle();
    bool LaunchWorkersForScope(YieldScope scope,
                               std::atomic<bool>& cancelFlag,
                               std::atomic<bool>* secondaryCancel,
                               bool updateInitProgress,
                               std::string& errOut);
    bool ShutdownWorkersForScope(YieldScope scope,
                                 std::chrono::milliseconds timeout,
                                 std::string& errOut);
    VramObservation ProbeVramObservation();
    static Json::Value SerializeRuntimeLifecycleStatus(const RuntimeLifecycleStatus& st);

    mutable std::mutex configMutex_;
    ServerOptions options_;
    ChatSettings chat_;
    std::shared_ptr<const ConfigSnapshot> configSnapshot_;
    PlannedModalities plannedModalities_;
    uint32_t maxNewTokensCeiling_ = 1024;
    PersistentServerConfig savedConfig_;
    bool persistentLoaded_ = false;
    bool restartPending_ = false;
    std::string initStage_ = "starting";
    std::string initDetail_;
    bool initFailed_ = false;
    std::shared_ptr<const Tokenizer> tokenizer_;
    std::shared_ptr<MediaWorkerClient> diffusionWorker_;
    std::shared_ptr<MediaWorkerClient> asrWorker_;
    std::shared_ptr<MediaWorkerClient> alignWorker_;
    std::shared_ptr<MediaWorkerClient> ttsWorker_;
    std::shared_ptr<MediaWorkerClient> yoloWorker_;
    int bootstrapMediaLogLevel_ = 1;
    std::string bootstrapLlmCapability_ = "session_v1";
    std::vector<std::string> lastKnownL0Luids_;

    mutable std::mutex vramProbeMutex_;
    std::unique_ptr<SystemTelemetrySampler> vramProbeSampler_;

    mutable std::mutex requestMutex_;
    std::condition_variable idle_;
    std::map<const trantor::TcpConnection*, Connection> connections_;
    std::map<const RequestRun*, Active> active_;
    std::deque<RequestRecord> recent_;
    std::atomic<uint64_t> nextId_{0};
    uint64_t admitted_ = 0;
    uint64_t rejected_ = 0;
    uint64_t completed_ = 0;
    uint64_t failed_ = 0;
    uint64_t cancelled_ = 0;
    uint64_t disconnectCancellations_ = 0;
    uint64_t slowCancellations_ = 0;
    uint64_t connectionsAccepted_ = 0;
    uint64_t connectionsClosed_ = 0;
    uint64_t reusedRejected_ = 0;
    uint64_t socketOptionCallbacks_ = 0;
    uint64_t socketOptionFailures_ = 0;
    int minSendBuffer_ = 0;
    int maxSendBuffer_ = 0;
    bool shutdownGraceful_ = false;
    bool shutdownIdle_ = false;

    std::atomic<size_t> cachedStreamBufferBytes_{524288};
    std::atomic<int64_t> cachedStreamStallTimeoutMs_{30000};
    std::atomic<bool> stopping_{false};
    std::atomic<bool> ready_{false};
    std::atomic<bool> initDone_{false};
    std::atomic<bool> restartRequested_{false};
    std::atomic<bool> restartInitiated_{false};

    // Member destruction order matters: mediaPool_ / pool_ stop first, then
    // workerPool_ joins WorkerTelemetryCapture threads while telemetry_ is still alive.
    std::atomic<bool> logObserverInstalled_{false};
    ServerTelemetryCollector telemetry_;
    WorkerPool workerPool_;
    MediaJobTracker mediaJobs_;
    RuntimeLifecycleController runtimeLifecycle_;
    ModelWeightPrefetcher weightPrefetcher_;
    detail::JobPool controlPool_;
    detail::JobPool pool_;
    detail::JobPool mediaPool_;
};

} // namespace aila::server
