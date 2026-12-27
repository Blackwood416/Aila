#ifdef _WIN32
#include <winsock2.h>
#include <Windows.h>
#include <shellapi.h>
#else
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
namespace {
using DWORD = unsigned long;
inline DWORD GetCurrentProcessId() { return static_cast<DWORD>(::getpid()); }
} // namespace
#endif

#include "server/HttpServer.hpp"
#include "server/HttpMediaParsers.hpp"
#include "server/HttpServerHelpers.hpp"
#include "core/GpuTopologyGuard.hpp"
#include "utils/Win32Utf8.hpp"
#include "chat/BuiltinTemplates.hpp"
#include "server/ChatCodec.hpp"
#include "server/EnvCatalog.hpp"
#include "server/MediaWorkerClient.hpp"
#include "server/MediaJobTracker.hpp"
#include "server/ServerConfig.hpp"
#include "server/ServerLog.hpp"
#include "server/SystemTelemetry.hpp"
#include "WebUiAssets.hpp"
#include "base/Profiling.hpp"
#include "runtime/InferenceClient.hpp"
#include "utils/Tokenizer.hpp"
#include "base/EnvUtils.hpp"

#include <drogon/drogon.h>
#include <drogon/MultiPart.h>
#include <simdjson.h>
#include <trantor/net/TcpConnection.h>
#include <trantor/utils/Logger.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace aila::server {
namespace {

namespace host = runtime;
using namespace aila::server::detail;

// P1 prefix-reuse diagnostics (AILA_SERVER_PREFIX_DIAG=1). The server runs at
// Warning level, so the lines are emitted as warnings; they never change the
// reuse decision itself.
namespace wire = ipc::v2;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
using Reply = std::function<void(const drogon::HttpResponsePtr&)>;
constexpr size_t MaxFrameBytes = 256 * 1024;
constexpr size_t ClosingChunkBytes = 5;
constexpr size_t MaxConnections = 128;
constexpr size_t RecentRecords = 64;
constexpr int SocketSendBuffer = 16 * 1024;
constexpr auto kSseKeepaliveInterval = 10s;
constexpr std::string_view kSseKeepaliveFrame = ": keepalive\n\n";
constexpr uint64_t kSessionReuseMinPercent = 90;

bool IsWebUiPath(std::string_view path) noexcept {
    return path == "/favicon.ico" || FindWebUiAsset(path) != nullptr;
}

int64_t NowUnixMs() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}


std::string JsonText(const Json::Value& value) {
    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    writer["emitUTF8"] = true;
    return Json::writeString(writer, value);
}

size_t ChunkBytes(size_t dataBytes) {
    size_t digits = 1;
    for (size_t count = dataBytes; count >= 16; count /= 16) ++digits;
    return dataBytes + digits + 4;
}

drogon::HttpResponsePtr JsonResponse(std::string body, int status = 200) {
    auto response = drogon::HttpResponse::newHttpResponse();
    response->setStatusCode(static_cast<drogon::HttpStatusCode>(status));
    response->setContentTypeString("application/json; charset=utf-8");
    response->addHeader("Cache-Control", "no-store");
    response->setBody(std::move(body));
    return response;
}

ApiError ClientError(const host::InferenceClientError& error) {
    if (error.Code() == host::ClientErrorCode::Timeout)
        return {504, "inference_timeout", "Inference command timed out"};
    const auto code = error.RemoteCode();
    if (error.Code() == host::ClientErrorCode::ResourceLimit || code == wire::ErrorCode::ResourceLimit || code == wire::ErrorCode::Busy)
        return {429, "server_busy", "Inference capacity is currently occupied"};
    if (code == wire::ErrorCode::ContextOverflow)
        return {400, "context_length_exceeded", "The request exceeds the Session capacity"};
    if (code == wire::ErrorCode::InvalidArgument || code == wire::ErrorCode::UnsupportedModel)
        return {400, "invalid_request", std::string(error.what()).substr(0, 1024)};
    return {503, "worker_unavailable", std::string(error.what()).substr(0, 1024)};
}


class Service;

class RequestRun final : public std::enable_shared_from_this<RequestRun> {
public:
    RequestRun(std::shared_ptr<Service> owner, const trantor::TcpConnectionPtr& connection,
               Reply reply, std::string body, ChatIdentity identity, bool isTextCompletion = false);
    void Execute() noexcept;
    void ArmDeadline();
    void Cancel(const std::string& reason);
    void Disconnected();
    void JobFinished();
    const std::string& Id() const { return identity.id; }
    const trantor::TcpConnection* Key() const { return key; }
    bool Reclaimable() const { return jobDone.load() && ioDone.load(); }
    bool UsesInferenceSlot() const { return !inferenceDone.load(); }
    void SetSessionLocked(bool locked) noexcept { sessionLocked.store(locked, std::memory_order_release); }
    bool SessionLocked() const noexcept { return sessionLocked.load(std::memory_order_acquire); }
    void ObserveTransport(size_t pending, bool paused) noexcept;
    bool HasRecordedFirstToken() const noexcept { return firstTokenRecorded; }
    void MarkFirstTokenRecorded(Clock::time_point now) noexcept {
        firstTokenRecorded = true;
        firstTokenAt = now;
    }
    void RecordToken(Clock::time_point now, double& outLiveTps);
    uint64_t PeakPendingBytes() const noexcept { return peakPendingBytes.load(std::memory_order_relaxed); }
    uint64_t PauseCount() const noexcept { return pauseCount.load(std::memory_order_relaxed); }
    uint64_t LiveTokens() const noexcept { return liveTokenCount.load(std::memory_order_relaxed); }
    int64_t LastTokenAtNs() const noexcept { return lastTokenAtNs.load(std::memory_order_acquire); }
    double LiveDecodeTokPerS() const noexcept { return liveDecodeTps.load(std::memory_order_relaxed); }

private:
    bool HasTimeout() const noexcept { return idleTimeout > 0ms; }
    Clock::time_point Deadline() const noexcept {
        return Clock::time_point(Clock::duration(deadlineNs.load(std::memory_order_acquire)));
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

    std::weak_ptr<Service> owner;
    std::weak_ptr<trantor::TcpConnection> connection;
    const trantor::TcpConnection* key;
    trantor::EventLoop* loop;
    Reply reply;
    std::string body;
    ChatIdentity identity;
    bool isTextCompletion = false;
    std::chrono::milliseconds idleTimeout{0};
    std::atomic<int64_t> deadlineNs{0};
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::string> pendingFrames;
    size_t pendingFrameBytes = 0;
    std::string cancellationReason;
    bool pumpScheduled = false;
    bool streamEndRequested = false;
    bool drainStarted = false;
    std::atomic<bool> cancelled{false}, timedOut{false}, jobDone{false}, ioDone{false}, ioFailed{false}, deliveryComplete{false}, inferenceDone{false}, sessionLocked{false};
    std::atomic<uint64_t> peakPendingBytes{0};
    std::atomic<uint64_t> pauseCount{0};
    std::atomic<uint64_t> liveTokenCount{0};
    std::atomic<int64_t> lastTokenAtNs{0};
    std::atomic<double> liveDecodeTps{0.0};
    bool firstTokenRecorded = false; // Request job only.
    Clock::time_point firstTokenAt{}; // Request job only.
    std::deque<Clock::time_point> recentTokenTimes; // Request job only.
    bool responseStarted = false; // Request job only.
    bool streaming = false;       // Request job only.
    // These fields are accessed only on the connection's I/O loop.
    drogon::ResponseStreamPtr stream;
    trantor::TimerId timer = trantor::InvalidTimerId;
    trantor::TimerId deadlineTimer = trantor::InvalidTimerId;
    Clock::time_point stalledAt{}, drainDeadline{}, drainMaxDeadline{};
    std::chrono::milliseconds drainStallWindow{2000};
    size_t lastDrainPendingBytes = 0;
    bool draining = false;
};

struct Record {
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
    uint64_t peakPending = 0, pauses = 0;
    Json::Value ToJson() const {
        Json::Value value;
        value["id"] = id;
        value["status"] = status;
        value["finish_reason"] = finishReason;
        value["timestamp_ms"] = Json::Int64(timestampMs);
        value["prompt_tokens"] = Json::UInt64(promptTokens);
        value["generated_tokens"] = generated ? Json::Value(Json::UInt64(*generated)) : Json::Value();
        value["peak_pending_bytes"] = Json::UInt64(peakPending);
        value["pause_ticks"] = Json::UInt64(pauses);
        value["cached_prompt_tokens"] = Json::UInt64(cachedPromptTokens);
        value["decode_tok_per_s"] = decodeTokPerS;
        value["prefill_tok_per_s"] = prefillTokPerS;
        value["ttft_ms"] = ttftMs;
        value["duration_ms"] = Json::Int64(durationMs);
        value["vram_hit_rate"] = vramHitRate ? Json::Value(*vramHitRate) : Json::Value();
        if (workerIndex) value["worker_index"] = Json::UInt64(*workerIndex);
        return value;
    }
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

class Service final : public std::enable_shared_from_this<Service> {
public:
    struct CachedSession {
        std::shared_ptr<host::InferenceSession> session;
        std::vector<int32_t> tokens;
        std::vector<VisionTokenSpan> imageSpans;
        bool locked = false;
        uint64_t lastUsedSeq = 0;
    };
    enum class WorkerRole { Unified, Prefill, Decode };
    static const char* WorkerRoleName(WorkerRole role) noexcept {
        switch (role) {
            case WorkerRole::Prefill: return "prefill";
            case WorkerRole::Decode: return "decode";
            default: return "unified";
        }
    }
    struct LlmWorkerInstance {
        size_t index = 0;
        WorkerRole role = WorkerRole::Unified;
        uint32_t maxSessions = 4;
        uint32_t sessionCapacity = 4;
        uint32_t prefillChunkSize = 512;
        std::string deviceSelector;
        std::string logSource = "worker:llm";
        std::shared_ptr<host::InferenceClient> client;
        std::shared_ptr<host::InferenceModel> model;
        std::unique_ptr<WorkerLogCapture> workerLog;
        std::vector<CachedSession> cachedSessions;
        size_t activeSlots = 0;
        uint64_t totalServed = 0;
        uint64_t totalFailed = 0;
        uint64_t prefixHits = 0;
        uint64_t cachedPromptTokens = 0;
        std::optional<wire::RuntimeMemoryInfo> memoryInfo;
        const char* memoryError = nullptr;
        uint64_t memorySamples = 0;
        uint64_t memoryBusySamples = 0;
        uint64_t memoryFailures = 0;
    };
    struct TakeSessionResult {
        size_t workerIndex = 0;
        std::shared_ptr<host::InferenceModel> model;
        std::shared_ptr<host::InferenceSession> session;
        std::vector<int32_t> cachedTokenIds;
        std::vector<VisionTokenSpan> cachedImageSpans;
        size_t cachedTokens = 0;
        size_t commonPrefix = 0;
        bool locked = false;
        bool slotAcquired = false;
        bool allWorkersBusy = false;
        bool noHealthyWorkers = false;
    };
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

    Service(ServerOptions options, uint32_t maxNewTokensCeiling)
        : options(std::move(options)),
          mediaJobs(), pool(this->options.TotalMaxSessions()), mediaPool(4),
          maxNewTokensCeiling(maxNewTokensCeiling) {
        if (this->options.configFile.empty()) {
            this->options.configFile = DefaultConfigPath();
        }
        plannedModalities.llm = !this->options.modelDirectory.empty();
        plannedModalities.asr = !this->options.asrModelDirectory.empty();
        plannedModalities.align = !this->options.alignModelDirectory.empty();
        plannedModalities.tts = !this->options.ttsModelDirectory.empty();
        plannedModalities.yolo = !this->options.yoloModelDirectory.empty();
        chat.modelId = this->options.modelId;
        chat.maxContextTokens = this->options.contextTokens;
        chat.maxPromptTokens = chat.maxContextTokens;
        chat.prefillChunkSize = std::min(this->options.prefillChunkSize, chat.maxPromptTokens);
        chat.maxBodyBytes = EffectiveMaxBodyBytes(this->options.maxBodyBytes, chat.maxContextTokens);
        chat.maxNewTokens = EffectiveMaxNewTokens(this->options.maxNewTokens, this->maxNewTokensCeiling);
        chat.maxOutputBytes = EffectiveMaxOutputBytes(this->options.maxOutputBytes, chat.maxNewTokens);
        chat.defaultTemperature = this->options.defaultTemperature;
        chat.defaultTopP = this->options.defaultTopP;
        chat.defaultTopK = this->options.defaultTopK;
        chat.maxVisionImages = wire::kLegacyMaxVisionImages;
        chat.family = (this->options.backend == "qwen3_nf4" || this->options.backend == "qwen3_bf16")
            ? ModelFamily::Qwen3Dense
            : this->options.backend == "qwen4exp_nf4" ? ModelFamily::Qwen4Exp
            : this->options.backend == "muse_glimmer_mlx4" ? ModelFamily::MuseGlimmer
            : this->options.backend == "mistral_large5_mxfp4" ? ModelFamily::MistralLarge5
            : this->options.backend == "diffusion_gemma_nf4" ? ModelFamily::DiffusionGemma
            : ModelFamily::Qwen35Hybrid;
        persistentLoaded = this->options.persistentConfigLoaded;
        if (this->options.hasInitialSavedConfig) {
            savedConfig = this->options.initialSavedConfig;
        } else {
            savedConfig.immediate = ExtractImmediateConfig(this->options);
            savedConfig.restartRequired = ExtractRestartRequiredConfig(this->options);
        }
        restartPending = false;
        cachedStreamBufferBytes.store(this->options.streamBufferBytes, std::memory_order_relaxed);
        cachedStreamStallTimeoutMs.store(this->options.streamStallTimeout.count(), std::memory_order_relaxed);
        serviceStartedAt = Clock::now();
        engineTelemetry.isMoe = (this->options.backend == "qwen4exp_nf4" || this->options.backend == "mistral_large5_mxfp4" || this->options.backend == "diffusion_gemma_nf4");
        std::string dfModel;
        if (const auto it = this->options.env.find("AILA_DFLASH2_MODEL"); it != this->options.env.end()) {
            dfModel = it->second;
        } else if (const char* envDf = std::getenv("AILA_DFLASH2_MODEL")) {
            dfModel = envDf;
        }
        engineTelemetry.dflash2Enabled = !dfModel.empty();
        if (engineTelemetry.dflash2Enabled) {
            if (const auto it = this->options.env.find("AILA_DFLASH2_QUANT"); it != this->options.env.end() && !it->second.empty()) {
                engineTelemetry.dflash2Quant = it->second;
            } else if (const char* envQ = std::getenv("AILA_DFLASH2_QUANT"); envQ && *envQ) {
                engineTelemetry.dflash2Quant = envQ;
            } else {
                engineTelemetry.dflash2Quant = "nf4";
            }
            std::string cbVal;
            if (const auto it = this->options.env.find("AILA_DFLASH2_GPU_CODEBOOKS"); it != this->options.env.end()) {
                cbVal = it->second;
            } else if (const char* envCb = std::getenv("AILA_DFLASH2_GPU_CODEBOOKS")) {
                cbVal = envCb;
            }
            engineTelemetry.dflash2CodebooksOnHost = !(cbVal == "1" || cbVal == "true" || cbVal == "on");
        }
        engineTelemetry.mtpEnabled = (this->options.mtp == "on") && !engineTelemetry.dflash2Enabled;
        if (const auto it = this->options.env.find("AILA_Q4E_PLE_HOST_RAM"); it != this->options.env.end()) {
            engineTelemetry.pleHostRam = (it->second == "1" || it->second == "true" || it->second == "on");
        }
        if (const auto it = this->options.env.find("AILA_Q4E_CPU_THREADS"); it != this->options.env.end()) {
            const int parsed = std::atoi(it->second.c_str());
            if (parsed >= 1 && parsed <= 18) configuredCpuThreads = parsed;
        } else if (const char* envThreads = std::getenv("AILA_Q4E_CPU_THREADS")) {
            const int parsed = std::atoi(envThreads);
            if (parsed >= 1 && parsed <= 18) configuredCpuThreads = parsed;
        }
    }
    ~Service() {
        StopPdReleaseThread();
        DefaultServerLog().SetObserver(nullptr);
        StopTelemetrySampling();
        StopMemorySampling();
    }

    void SetInitProgress(std::string stage, std::string detail = {}) {
        std::lock_guard<std::mutex> lock(mutex);
        initStage = std::move(stage);
        initDetail = std::move(detail);
    }

    void SetInitFailed(std::string detail) {
        std::lock_guard<std::mutex> lock(mutex);
        initStage = "failed";
        initDetail = std::move(detail);
        initFailed = true;
    }

    uint64_t EncodePublicSessionIdLocked(size_t workerIndex, uint64_t localSessionId) const noexcept {
        if (localSessionId == 0) return 0;
        if (workers.size() <= 1) return localSessionId;
        return static_cast<uint64_t>(workerIndex + 1) * 1000000ULL + localSessionId;
    }

    std::vector<std::shared_ptr<host::InferenceClient>> SnapshotLlmClients() const {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<std::shared_ptr<host::InferenceClient>> out;
        out.reserve(workers.size());
        for (const auto& w : workers) out.push_back(w.client);
        return out;
    }

    void PublishLlmWorkers(std::vector<LlmWorkerInstance> loadedWorkers,
                           std::shared_ptr<const Tokenizer> loadedTokenizer,
                           uint32_t newCeiling) {
        std::lock_guard<std::mutex> lock(mutex);
        workers = std::move(loadedWorkers);
        tokenizer = std::move(loadedTokenizer);
        uint32_t minContext = options.contextTokens;
        bool hasContext = false;
        bool hasVision = false;
        uint32_t maxVision = wire::kLegacyMaxVisionImages;
        bool hasVisionCap = false;
        for (size_t i = 0; i < workers.size(); ++i) {
            workers[i].index = i;
            if (workers[i].model) {
                const uint32_t seq = workers[i].model->Info().maxSequenceLength;
                minContext = hasContext ? std::min(minContext, seq) : seq;
                hasContext = true;
                const auto& caps = workers[i].model->Info().capabilities;
                const bool wVision = std::find(caps.begin(), caps.end(), "vision_input_v1") != caps.end();
                hasVision = (i == 0) ? wVision : (hasVision && wVision);
            }
            if (workers[i].client) {
                const uint32_t wMaxVis = workers[i].client->MaxVisionImages();
                maxVision = hasVisionCap ? std::min(maxVision, wMaxVis) : wMaxVis;
                hasVisionCap = true;
            }
        }
        chat.maxContextTokens = hasContext ? minContext : options.contextTokens;
        chat.maxPromptTokens = chat.maxContextTokens;
        chat.prefillChunkSize = std::min(options.prefillChunkSize, chat.maxPromptTokens);
        chat.allowVision = hasVision;
        chat.maxVisionImages = maxVision;
        if (tokenizer) {
            const std::string& tpl = !tokenizer->chat_template().empty()
                ? tokenizer->chat_template()
                : (chat.family == ModelFamily::MistralLarge5
                       ? chat::mistral_tekken_v15_chat_template()
                       : std::string());
            chat.reasoningEffort = chat::inspect_reasoning_effort_capabilities(tpl);
        } else {
            chat.reasoningEffort = chat::ReasoningEffortCapabilities{};
        }
        maxNewTokensCeiling = std::max<uint32_t>(1, newCeiling);
        if (options.maxNewTokens > 0 && options.maxNewTokens > maxNewTokensCeiling) {
            options.maxNewTokens = maxNewTokensCeiling;
        }
        chat.maxNewTokens = EffectiveMaxNewTokens(options.maxNewTokens, maxNewTokensCeiling);
        chat.maxBodyBytes = EffectiveMaxBodyBytes(options.maxBodyBytes, chat.maxContextTokens);
        chat.maxOutputBytes = EffectiveMaxOutputBytes(options.maxOutputBytes, chat.maxNewTokens);
        visionTokenCountCache.clear();
        visionTokenCountOrder.clear();
    }

    // A faulted or closed LLM domain cannot recover in-process. Under DP, the
    // service remains alive (degraded) as long as at least one LLM worker stays
    // healthy; only when all LLM workers are faulted/closed is the domain dead.
    bool LlmDomainDead() const {
        struct RoleClient { WorkerRole role; std::shared_ptr<host::InferenceClient> client; };
        std::vector<RoleClient> snap;
        {
            std::lock_guard<std::mutex> lock(mutex);
            snap.reserve(workers.size());
            for (const auto& w : workers) snap.push_back({w.role, w.client});
        }
        if (snap.empty()) return false;
        const bool pdMode = options.IsPdMode();
        size_t relevantCount = 0;
        size_t deadCount = 0;
        for (const auto& rc : snap) {
            if (pdMode && rc.role != WorkerRole::Decode) continue;
            ++relevantCount;
            if (!rc.client) { ++deadCount; continue; }
            const auto status = rc.client->Snapshot().status;
            if (status == wire::DomainStatus::Faulted || status == wire::DomainStatus::Closed) {
                ++deadCount;
            }
        }
        return relevantCount > 0 && deadCount == relevantCount;
    }

    bool HasHealthyWorkersWithRole(WorkerRole role) const {
        std::vector<std::shared_ptr<host::InferenceClient>> clients;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (const auto& w : workers) {
                if (w.role == role && w.model && w.client) clients.push_back(w.client);
            }
        }
        for (const auto& c : clients) {
            if (c && c->Snapshot().status == wire::DomainStatus::Ready) return true;
        }
        return false;
    }

    size_t EstimateBestPrefixLcp(WorkerRole role,
                                 const std::vector<int32_t>& prompt,
                                 const std::vector<VisionTokenSpan>& spans) const {
        if (!options.reuseSessions || prompt.size() <= 1) return 0;
        std::lock_guard<std::mutex> lock(mutex);
        const size_t maxPrefix = prompt.size() - 1;
        size_t bestLcp = 0;
        for (const auto& w : workers) {
            if (w.role != role || !w.model) continue;
            for (const auto& cs : w.cachedSessions) {
                const size_t lcp = ComputeMultimodalPrefixLcp(cs.tokens, cs.imageSpans, prompt, spans, maxPrefix);
                if (lcp > bestLcp) bestLcp = lcp;
            }
        }
        return bestLcp;
    }

    void RecordPdRouted(uint64_t bytes, uint64_t us) noexcept {
        pdRoutedRequests.fetch_add(1);
        pdLastTransferBytes.store(bytes);
        pdLastTransferUs.store(us);
    }
    void RecordPdBypassed() noexcept { pdBypassedRequests.fetch_add(1); }
    void RecordPdFallback() noexcept { pdFallbackRequests.fetch_add(1); }

    std::string NextPdTransferKey() {
        const uint64_t seq = ++pdTransferSeq;
        return "aila_pd_" + std::to_string(static_cast<unsigned long>(GetCurrentProcessId())) +
               "_" + std::to_string(seq);
    }

    struct PdReleaseJob {
        size_t workerIndex = 0;
        std::shared_ptr<host::InferenceClient> client;
        std::string key;
    };

    bool EnqueuePdRelease(size_t workerIndex,
                          std::shared_ptr<host::InferenceClient> client,
                          std::string key) noexcept {
        if (!client || key.empty()) return false;
        try {
            std::lock_guard<std::mutex> lock(pdReleaseMutex);
            if (pdReleaseStop) return false;
            if (!pdReleaseThread.joinable()) {
                pdReleaseThread = std::thread([this] { PdReleaseLoop(); });
            }
            pdReleaseQueue.push_back(PdReleaseJob{workerIndex, std::move(client), std::move(key)});
            try {
                ++pdPendingReleaseByWorker[workerIndex];
            } catch (...) {
                pdReleaseQueue.pop_back();
                throw;
            }
        } catch (...) {
            return false;
        }
        pdReleaseCv.notify_one();
        return true;
    }

    void WaitForPendingPdRelease(size_t workerIndex, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(pdReleaseMutex);
        pdReleaseCv.wait_for(lock, timeout, [&] {
            auto it = pdPendingReleaseByWorker.find(workerIndex);
            return it == pdPendingReleaseByWorker.end() || it->second == 0;
        });
    }

    void StopPdReleaseThread() noexcept {
        {
            std::lock_guard<std::mutex> lock(pdReleaseMutex);
            pdReleaseStop = true;
        }
        pdReleaseCv.notify_all();
        if (pdReleaseThread.joinable()) {
            try { pdReleaseThread.join(); } catch (...) {}
        }
    }

    void PdReleaseLoop() noexcept {
        for (;;) {
            PdReleaseJob job;
            {
                std::unique_lock<std::mutex> lock(pdReleaseMutex);
                pdReleaseCv.wait(lock, [&] { return !pdReleaseQueue.empty() || pdReleaseStop; });
                if (pdReleaseQueue.empty()) {
                    if (pdReleaseStop) return;
                    continue;
                }
                job = std::move(pdReleaseQueue.front());
                pdReleaseQueue.pop_front();
            }
            try {
                if (job.client) job.client->ReleaseTransfer(std::move(job.key), 5s);
            } catch (...) {}
            {
                std::lock_guard<std::mutex> lock(pdReleaseMutex);
                auto it = pdPendingReleaseByWorker.find(job.workerIndex);
                if (it != pdPendingReleaseByWorker.end() && it->second > 0) {
                    if (--it->second == 0) pdPendingReleaseByWorker.erase(it);
                }
            }
            pdReleaseCv.notify_all();
        }
    }

    std::shared_ptr<host::InferenceClient> WorkerClientAt(size_t workerIndex) const {
        std::lock_guard<std::mutex> lock(mutex);
        if (workerIndex < workers.size()) return workers[workerIndex].client;
        return nullptr;
    }

    uint32_t WorkerPrefillChunkSizeAt(size_t workerIndex) const {
        std::lock_guard<std::mutex> lock(mutex);
        if (workerIndex < workers.size() && workers[workerIndex].prefillChunkSize > 0) {
            return workers[workerIndex].prefillChunkSize;
        }
        return chat.prefillChunkSize;
    }

    void PublishDiffusionWorker(std::shared_ptr<MediaWorkerClient> worker, bool visionEnabled, uint32_t maxSeq) {
        std::lock_guard<std::mutex> lock(mutex);
        diffusionWorker = std::move(worker);
        chat.maxContextTokens = maxSeq;
        chat.maxPromptTokens = maxSeq;
        chat.allowVision = visionEnabled;
        chat.maxVisionImages = wire::kLegacyMaxVisionImages;
        maxNewTokensCeiling = maxSeq > 1 ? std::min<uint32_t>(maxNewTokensCeiling, maxSeq - 1) : 1;
        if (options.maxNewTokens > 0 && options.maxNewTokens > maxNewTokensCeiling) {
            options.maxNewTokens = maxNewTokensCeiling;
        }
        chat.maxNewTokens = EffectiveMaxNewTokens(options.maxNewTokens, maxNewTokensCeiling);
        chat.maxBodyBytes = EffectiveMaxBodyBytes(options.maxBodyBytes, chat.maxContextTokens);
        chat.maxOutputBytes = EffectiveMaxOutputBytes(options.maxOutputBytes, chat.maxNewTokens);
        visionTokenCountCache.clear();
        visionTokenCountOrder.clear();
    }

    void PublishMediaWorker(const std::string& modality, std::shared_ptr<MediaWorkerClient> worker) {
        std::lock_guard<std::mutex> lock(mutex);
        if (modality == "asr") asrWorker = std::move(worker);
        else if (modality == "align") alignWorker = std::move(worker);
        else if (modality == "tts") ttsWorker = std::move(worker);
        else if (modality == "yolo") yoloWorker = std::move(worker);
    }

    ConfigSnapshot SnapshotConfig() const {
        std::lock_guard<std::mutex> lock(mutex);
        return {options, chat};
    }

    std::chrono::milliseconds SnapshotRequestTimeout() const {
        std::lock_guard<std::mutex> lock(mutex);
        return options.requestTimeout;
    }

    std::pair<size_t, std::chrono::milliseconds> SnapshotTransportLimits() const noexcept {
        return {
            cachedStreamBufferBytes.load(std::memory_order_acquire),
            std::chrono::milliseconds(cachedStreamStallTimeoutMs.load(std::memory_order_acquire))
        };
    }

    Json::Value GetConfigReport() const {
        std::lock_guard<std::mutex> lock(mutex);
        const PersistentServerConfig activeConfig{
            ExtractImmediateConfig(options),
            ExtractRestartRequiredConfig(options)
        };
        return BuildApiConfigPayload(options.configFile, persistentLoaded, restartPending,
                                     activeConfig, savedConfig, maxNewTokensCeiling, chat.maxContextTokens,
                                     chat.maxVisionImages);
    }

    Json::Value UpdateConfig(std::string_view body) {
        if (!ready.load()) {
            throw ApiError(503, "server_initializing", "Models are still loading; please wait");
        }
        const Json::Value root = ParseStrictConfigJson(body);
        std::string appliedLogLevel;
        std::vector<std::shared_ptr<host::InferenceClient>> llmClients;
        std::shared_ptr<MediaWorkerClient> diffusion;
        std::shared_ptr<MediaWorkerClient> asr;
        std::shared_ptr<MediaWorkerClient> align;
        std::shared_ptr<MediaWorkerClient> tts;
        std::shared_ptr<MediaWorkerClient> yolo;
        Json::Value payload;
        {
            std::lock_guard<std::mutex> lock(mutex);
            PersistentServerConfig nextSaved = savedConfig;
            ApplyConfigPatch(root, nextSaved, maxNewTokensCeiling, false, nullptr);
            SaveConfigFileAtomic(options.configFile, nextSaved);
            const std::string prevLogLevel = options.logLevel;
            ApplyImmediateConfig(nextSaved.immediate, options, chat, maxNewTokensCeiling);
            cachedStreamBufferBytes.store(options.streamBufferBytes, std::memory_order_release);
            cachedStreamStallTimeoutMs.store(options.streamStallTimeout.count(), std::memory_order_release);
            if (options.maxNewTokens > 0 && options.maxNewTokens > maxNewTokensCeiling) {
                options.maxNewTokens = std::max<uint32_t>(1, maxNewTokensCeiling);
                chat.maxNewTokens = EffectiveMaxNewTokens(options.maxNewTokens, maxNewTokensCeiling);
                chat.maxOutputBytes = EffectiveMaxOutputBytes(options.maxOutputBytes, chat.maxNewTokens);
            }
            savedConfig = std::move(nextSaved);
            persistentLoaded = true;
            const PersistentServerConfig activeConfig{
                ExtractImmediateConfig(options),
                ExtractRestartRequiredConfig(options)
            };
            restartPending = (savedConfig.restartRequired != activeConfig.restartRequired);
            payload = BuildApiConfigPayload(options.configFile, persistentLoaded, restartPending,
                                            activeConfig, savedConfig, maxNewTokensCeiling, chat.maxContextTokens,
                                            chat.maxVisionImages);
            if (options.logLevel != prevLogLevel || root.isMember("immediate") && root["immediate"].isMember("log_level")) {
                appliedLogLevel = options.logLevel;
                llmClients.reserve(workers.size());
                for (const auto& w : workers) {
                    if (w.client) llmClients.push_back(w.client);
                }
                diffusion = diffusionWorker;
                asr = asrWorker;
                align = alignWorker;
                tts = ttsWorker;
                yolo = yoloWorker;
            }
        }
        if (!appliedLogLevel.empty()) {
            const auto parsedLevel = TryParseLogLevel(appliedLogLevel).value_or(aila::LogLevel::Info);
            SyncLogLevelsToRuntime(parsedLevel);
            const int workerLevel = std::max(0, static_cast<int>(parsedLevel));
            for (size_t i = 0; i < llmClients.size(); ++i) {
                auto& llmClient = llmClients[i];
                if (llmClient && llmClient->Snapshot().status == wire::DomainStatus::Ready) {
                    try { llmClient->SetLogLevel(static_cast<uint32_t>(workerLevel), 2s); }
                    catch (const std::exception& e) {
                        DefaultServerLog().Warn("config", "Failed pushing log_level to LLM worker[" + std::to_string(i) + "]: " + e.what());
                    }
                }
            }
            if (diffusion) diffusion->SetLogLevel(workerLevel);
            if (asr) asr->SetLogLevel(workerLevel);
            if (align) align->SetLogLevel(workerLevel);
            if (tts) tts->SetLogLevel(workerLevel);
            if (yolo) yolo->SetLogLevel(workerLevel);
        }
        DefaultServerLog().Info("config",
            std::string("Updated configuration (restart_pending=") + (restartPending ? "true" : "false") +
            ", log_level=" + options.logLevel + ")");
        return payload;
    }

    Json::Value RequestRestart(std::string_view body) {
        if (!ready.load()) {
            throw ApiError(503, "server_initializing", "Models are still loading; please wait");
        }
        if (stopping.load() || restartInitiated.exchange(true)) {
            throw ApiError(503, "server_stopping", "Server is already stopping or restarting");
        }
        try {
            const std::string trimmed = TrimAsciiWhitespace(body);
            if (!trimmed.empty()) {
                UpdateConfig(trimmed);
            }
            std::lock_guard<std::mutex> lock(mutex);
            if (trimmed.empty()) {
                SaveConfigFileAtomic(options.configFile, savedConfig);
                persistentLoaded = true;
            }
            restartRequested.store(true);
            Json::Value out(Json::objectValue);
            out["restarting"] = true;
            out["host"] = savedConfig.restartRequired.host;
            out["port"] = Json::UInt(savedConfig.restartRequired.port);
            out["config_path"] = options.configFile.u8string();
            return out;
        } catch (...) {
            restartInitiated.store(false);
            throw;
        }
    }

    std::vector<std::optional<uint32_t>> LookupVisionTokenCounts(const std::vector<std::string>& hashes) const {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<std::optional<uint32_t>> out;
        out.reserve(hashes.size());
        for (const auto& h : hashes) {
            const auto it = visionTokenCountCache.find(h);
            if (it != visionTokenCountCache.end()) out.push_back(it->second);
            else out.push_back(std::nullopt);
        }
        return out;
    }

    void RememberVisionTokenCounts(const std::vector<std::string>& hashes, const std::vector<uint32_t>& counts) {
        if (hashes.size() != counts.size()) return;
        std::lock_guard<std::mutex> lock(mutex);
        constexpr size_t kMaxCachedVisionImages = 256;
        for (size_t i = 0; i < hashes.size(); ++i) {
            if (hashes[i].empty() || counts[i] == 0) continue;
            const auto [it, inserted] = visionTokenCountCache.emplace(hashes[i], counts[i]);
            if (inserted) {
                visionTokenCountOrder.push_back(hashes[i]);
                while (visionTokenCountOrder.size() > kMaxCachedVisionImages) {
                    visionTokenCountCache.erase(visionTokenCountOrder.front());
                    visionTokenCountOrder.pop_front();
                }
            } else {
                it->second = counts[i];
            }
        }
    }

    // Prefix-Aware + Least-Loaded routing across all healthy LLM workers.
    // Atomically reserves a slot on the selected worker (`++w.activeSlots`) and
    // optionally takes a cached session lease under `mutex`; all blocking RPC
    // work stays on the request thread.
    TakeSessionResult AcquireWorkerSession(const std::vector<int32_t>& prompt,
                                           const std::vector<VisionTokenSpan>& promptSpans = {},
                                           bool allowFullMatch = false,
                                           bool forceEvict = false,
                                           const RequestRun* requester = nullptr,
                                           const std::vector<bool>& skipWorkers = {},
                                           std::optional<WorkerRole> requiredRole = std::nullopt,
                                           bool allowReuse = true) {
        // Snapshot worker health outside `mutex` to preserve strict lock ordering.
        const auto snapClients = SnapshotLlmClients();
        std::vector<bool> workerHealthy(snapClients.size(), false);
        for (size_t i = 0; i < snapClients.size(); ++i) {
            if (i < skipWorkers.size() && skipWorkers[i]) continue;
            if (snapClients[i] && snapClients[i]->Snapshot().status == wire::DomainStatus::Ready) {
                workerHealthy[i] = true;
            }
        }

        TakeSessionResult result;
        std::vector<std::string> diagLines;
        {
            std::lock_guard<std::mutex> lock(mutex);
            const size_t W = workers.size();
            if (W == 0) {
                result.noHealthyWorkers = true;
                return result;
            }
            size_t healthyCount = 0;
            size_t availableCount = 0;
            for (size_t wi = 0; wi < W; ++wi) {
                if (requiredRole && workers[wi].role != *requiredRole) continue;
                const bool ok = wi < workerHealthy.size() && workerHealthy[wi] && workers[wi].model != nullptr;
                if (!ok) continue;
                ++healthyCount;
                if (workers[wi].activeSlots < workers[wi].maxSessions) {
                    ++availableCount;
                }
            }
            if (healthyCount == 0) {
                result.noHealthyWorkers = true;
                return result;
            }
            if (availableCount == 0) {
                result.allWorkersBusy = true;
                return result;
            }

            const size_t maxPrefix = allowFullMatch
                ? prompt.size()
                : (prompt.size() > 1 ? prompt.size() - 1 : 0);

            std::vector<std::vector<size_t>> allLcps(W);
            bool hasStrong = false;
            size_t strongWorker = 0;
            size_t strongSlot = 0;
            size_t strongBestLcp = 0;
            bool strongBestExact = false;
            size_t strongWorkerLoad = std::numeric_limits<size_t>::max();

            if (options.reuseSessions && allowReuse) {
                for (size_t wi = 0; wi < W; ++wi) {
                    if (requiredRole && workers[wi].role != *requiredRole) continue;
                    if (!(wi < workerHealthy.size() && workerHealthy[wi] && workers[wi].model)) continue;
                    if (workers[wi].activeSlots >= workers[wi].maxSessions) continue;
                    auto& csList = workers[wi].cachedSessions;
                    allLcps[wi].resize(csList.size(), 0);
                    for (size_t si = 0; si < csList.size(); ++si) {
                        const auto& tokens = csList[si].tokens;
                        const auto& spans = csList[si].imageSpans;
                        const size_t lcp = ComputeMultimodalPrefixLcp(tokens, spans, prompt, promptSpans, maxPrefix);
                        allLcps[wi][si] = lcp;
                        const bool exact = (lcp == tokens.size());
                        const bool strong = !tokens.empty() &&
                            aila::server::detail::IsStrongPrefixCacheMatch(lcp, tokens.size(), kSessionReuseMinPercent);
                        if (strong) {
                            const bool better = !hasStrong ||
                                lcp > strongBestLcp ||
                                (lcp == strongBestLcp && exact && !strongBestExact) ||
                                (lcp == strongBestLcp && exact == strongBestExact && workers[wi].activeSlots < strongWorkerLoad);
                            if (better) {
                                hasStrong = true;
                                strongWorker = wi;
                                strongSlot = si;
                                strongBestLcp = lcp;
                                strongBestExact = exact;
                                strongWorkerLoad = workers[wi].activeSlots;
                            }
                        }
                    }
                }
            }

            size_t chosenWorker = 0;
            size_t selectedSlot = 0;
            size_t bestLcp = 0;
            bool bestExact = false;
            bool haveCachedCandidate = false;

            if (hasStrong) {
                chosenWorker = strongWorker;
                selectedSlot = strongSlot;
                bestLcp = strongBestLcp;
                bestExact = strongBestExact;
                haveCachedCandidate = true;
            } else {
                // Least-loaded selection among healthy workers with free slots.
                // Tie-break: prefer workers with free session capacity (avoids
                // evicting hot prefixes on peers), then round-robin cursor.
                bool foundWorker = false;
                size_t bestLoad = std::numeric_limits<size_t>::max();
                bool bestNeedsEvict = true;
                bool bestCanSatisfy = false;
                size_t bestRrDist = std::numeric_limits<size_t>::max();
                for (size_t wi = 0; wi < W; ++wi) {
                    if (requiredRole && workers[wi].role != *requiredRole) continue;
                    if (!(wi < workerHealthy.size() && workerHealthy[wi] && workers[wi].model)) continue;
                    if (workers[wi].activeSlots >= workers[wi].maxSessions) continue;
                    const auto& w = workers[wi];
                    const uint32_t cap = w.sessionCapacity;
                    bool hasEmptyIdle = false;
                    for (const auto& cs : w.cachedSessions) {
                        if (!cs.locked && cs.tokens.empty() && cs.imageSpans.empty()) {
                            hasEmptyIdle = true;
                            break;
                        }
                    }
                    const bool needsEvict = !hasEmptyIdle && (w.cachedSessions.size() + w.activeSlots >= cap);
                    bool hasUnlocked = false;
                    for (const auto& cs : w.cachedSessions) {
                        if (!cs.locked) { hasUnlocked = true; break; }
                    }
                    const bool canSatisfy = (!needsEvict) || hasUnlocked;
                    const size_t rrDist = (wi + W - (rrCursor % W)) % W;
                    const bool better = !foundWorker ||
                        (canSatisfy && !bestCanSatisfy) ||
                        (canSatisfy == bestCanSatisfy && w.activeSlots < bestLoad) ||
                        (canSatisfy == bestCanSatisfy && w.activeSlots == bestLoad && !needsEvict && bestNeedsEvict) ||
                        (canSatisfy == bestCanSatisfy && w.activeSlots == bestLoad && needsEvict == bestNeedsEvict && rrDist < bestRrDist);
                    if (better) {
                        foundWorker = true;
                        chosenWorker = wi;
                        bestLoad = w.activeSlots;
                        bestNeedsEvict = needsEvict;
                        bestCanSatisfy = canSatisfy;
                        bestRrDist = rrDist;
                    }
                }
                rrCursor = (chosenWorker + 1) % W;

                auto& w = workers[chosenWorker];
                if (options.reuseSessions && !w.cachedSessions.empty()) {
                    // Prefer an empty prewarmed idle session before allocating a new one.
                    // Such sessions hold zero prefix cache tokens, so reusing them avoids
                    // both ~250 ms CreateSession allocation overhead and cache eviction.
                    for (size_t i = 0; i < w.cachedSessions.size(); ++i) {
                        if (!w.cachedSessions[i].locked &&
                            w.cachedSessions[i].tokens.empty() &&
                            w.cachedSessions[i].imageSpans.empty()) {
                            haveCachedCandidate = true;
                            selectedSlot = i;
                            bestLcp = 0;
                            bestExact = true;
                            break;
                        }
                    }
                    if (!haveCachedCandidate && (forceEvict || w.cachedSessions.size() + w.activeSlots >= w.sessionCapacity)) {
                        for (size_t i = 0; i < w.cachedSessions.size(); ++i) {
                            if (w.cachedSessions[i].locked) continue;
                            const size_t candLen = w.cachedSessions[i].tokens.size();
                            const size_t candLcp = i < allLcps[chosenWorker].size() ? allLcps[chosenWorker][i] : 0;
                            const bool promptMatch = maxPrefix > 0 &&
                                (static_cast<uint64_t>(candLcp) * 100ULL >= static_cast<uint64_t>(maxPrefix) * kSessionReuseMinPercent);
                            if (promptMatch && (!haveCachedCandidate || candLcp > bestLcp ||
                                (candLcp == bestLcp && candLen < w.cachedSessions[selectedSlot].tokens.size()))) {
                                haveCachedCandidate = true;
                                selectedSlot = i;
                                bestLcp = candLcp;
                                bestExact = (candLcp == candLen);
                            }
                        }
                        if (!haveCachedCandidate) {
                            for (size_t i = 0; i < w.cachedSessions.size(); ++i) {
                                if (w.cachedSessions[i].locked) continue;
                                const size_t candLen = w.cachedSessions[i].tokens.size();
                                const size_t candLcp = i < allLcps[chosenWorker].size() ? allLcps[chosenWorker][i] : 0;
                                const aila::server::detail::PrefixCacheVictimCandidate cand{
                                    w.cachedSessions[i].tokens.empty() && w.cachedSessions[i].imageSpans.empty(),
                                    !w.cachedSessions[i].imageSpans.empty(),
                                    candLen,
                                    w.cachedSessions[i].lastUsedSeq,
                                    candLcp,
                                };
                                bool betterVictim = !haveCachedCandidate;
                                if (!betterVictim) {
                                    const aila::server::detail::PrefixCacheVictimCandidate cur{
                                        w.cachedSessions[selectedSlot].tokens.empty() && w.cachedSessions[selectedSlot].imageSpans.empty(),
                                        !w.cachedSessions[selectedSlot].imageSpans.empty(),
                                        w.cachedSessions[selectedSlot].tokens.size(),
                                        w.cachedSessions[selectedSlot].lastUsedSeq,
                                        bestLcp,
                                    };
                                    betterVictim = aila::server::detail::IsBetterPrefixCacheVictim(cand, cur);
                                }
                                if (betterVictim) {
                                    haveCachedCandidate = true;
                                    selectedSlot = i;
                                    bestLcp = candLcp;
                                    bestExact = (candLcp == candLen);
                                }
                            }
                        }
                    }
                }
            }

            auto& target = workers[chosenWorker];
            if (prefix_diag_enabled()) {
                diagLines.reserve(target.cachedSessions.size() + 1);
                char buf[512];
                for (size_t i = 0; i < target.cachedSessions.size(); ++i) {
                    const auto& tokens = target.cachedSessions[i].tokens;
                    const auto& spans = target.cachedSessions[i].imageSpans;
                    const size_t diagCommon = std::min(tokens.size(), prompt.size());
                    size_t diverge = 0;
                    while (diverge < diagCommon && tokens[diverge] == prompt[diverge]) ++diverge;
                    const size_t slotLcp = i < allLcps[chosenWorker].size() ? allLcps[chosenWorker][i] : 0;
                    const bool slotExact = (slotLcp == tokens.size());
                    std::snprintf(buf, sizeof(buf),
                        "[PfxDiag] take worker=%zu slot=%zu cached_len=%zu cached_imgs=%zu locked=%d prompt_len=%zu prompt_imgs=%zu "
                        "diverge_at=%zu lcp=%zu exact=%d cached_tok=%lld prompt_tok=%lld",
                        chosenWorker, i, tokens.size(), spans.size(), target.cachedSessions[i].locked ? 1 : 0,
                        prompt.size(), promptSpans.size(), diverge, slotLcp, slotExact ? 1 : 0,
                        diverge < tokens.size() ? (long long)tokens[diverge] : -1,
                        diverge < prompt.size() ? (long long)prompt[diverge] : -1);
                    diagLines.emplace_back(buf);
                }
                std::snprintf(buf, sizeof(buf),
                    "[PfxDiag] take worker=%zu prompt_len=%zu prompt_imgs=%zu idle=%zu selected=%d selected_slot=%zu selected_len=%zu lcp=%zu exact=%d strong=%d force=%d",
                    chosenWorker, prompt.size(), promptSpans.size(), target.cachedSessions.size(),
                    haveCachedCandidate ? 1 : 0,
                    haveCachedCandidate ? selectedSlot : 0,
                    haveCachedCandidate ? target.cachedSessions[selectedSlot].tokens.size() : 0,
                    haveCachedCandidate ? bestLcp : 0, haveCachedCandidate && bestExact ? 1 : 0,
                    hasStrong ? 1 : 0, forceEvict ? 1 : 0);
                diagLines.emplace_back(buf);
            }

            result.workerIndex = chosenWorker;
            result.model = target.model;
            result.slotAcquired = true;
            ++target.activeSlots;
            if (requester) {
                const auto found = active.find(requester);
                if (found != active.end()) {
                    found->second.record.workerIndex = chosenWorker;
                }
            }
            if (haveCachedCandidate) {
                result.session = std::move(target.cachedSessions[selectedSlot].session);
                result.cachedTokens = target.cachedSessions[selectedSlot].tokens.size();
                result.cachedTokenIds = std::move(target.cachedSessions[selectedSlot].tokens);
                result.cachedImageSpans = std::move(target.cachedSessions[selectedSlot].imageSpans);
                result.commonPrefix = bestLcp;
                result.locked = target.cachedSessions[selectedSlot].locked;
                target.cachedSessions.erase(target.cachedSessions.begin() + static_cast<std::ptrdiff_t>(selectedSlot));
            }
        }
        for (const auto& line : diagLines) {
            AILA_LOG_WARN("%s", line.c_str());
        }
        return result;
    }

    void ReleaseWorkerSlot(size_t workerIndex) noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        if (workerIndex < workers.size() && workers[workerIndex].activeSlots > 0) {
            --workers[workerIndex].activeSlots;
        }
    }

    size_t ActiveInferenceCount() const {
        std::lock_guard<std::mutex> lock(mutex);
        size_t count = 0;
        for (const auto& entry : active) {
            if (entry.second.run && entry.second.run->UsesInferenceSlot()) ++count;
        }
        return count;
    }

    bool HasUnlockedCachedSession(std::optional<size_t> workerIndex = std::nullopt) const {
        std::lock_guard<std::mutex> lock(mutex);
        if (workerIndex) {
            if (*workerIndex >= workers.size()) return false;
            return std::any_of(workers[*workerIndex].cachedSessions.begin(),
                workers[*workerIndex].cachedSessions.end(),
                [](const CachedSession& cs) { return !cs.locked; });
        }
        for (const auto& w : workers) {
            if (std::any_of(w.cachedSessions.begin(), w.cachedSessions.end(),
                            [](const CachedSession& cs) { return !cs.locked; })) {
                return true;
            }
        }
        return false;
    }

    bool CanPotentiallyAcquireSession(const RequestRun* requester,
                                      std::optional<size_t> workerIndex = std::nullopt) const {
        std::lock_guard<std::mutex> lock(mutex);
        auto checkWorker = [&](const LlmWorkerInstance& w) {
            for (const auto& cs : w.cachedSessions) {
                if (!cs.locked) return true;
            }
            if (w.cachedSessions.size() < options.SessionCapacity()) return true;
            return false;
        };
        if (workerIndex) {
            if (*workerIndex < workers.size() && checkWorker(workers[*workerIndex])) return true;
        } else {
            for (const auto& w : workers) {
                if (checkWorker(w)) return true;
            }
        }
        size_t otherActive = 0;
        for (const auto& entry : active) {
            if (entry.first != requester && entry.second.run && entry.second.run->UsesInferenceSlot()) {
                ++otherActive;
            }
        }
        return otherActive > 0;
    }

    void ObserveSession(const RequestRun* run, size_t workerIndex, uint64_t localSessionId, bool locked) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = active.find(run);
        if (found == active.end()) return;
        found->second.record.workerIndex = workerIndex;
        found->second.record.sessionId = EncodePublicSessionIdLocked(workerIndex, localSessionId);
        found->second.record.sessionLocked = locked;
    }

    bool SetSessionLock(uint64_t sessionId, bool locked, std::string& stateOut) {
        if (sessionId == 0) return false;
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& entry : active) {
            auto& rec = entry.second.record;
            if (rec.status == "running" && rec.sessionId == sessionId) {
                entry.second.run->SetSessionLocked(locked);
                rec.sessionLocked = locked;
                stateOut = rec.hasFirstToken ? "generating" : "reading";
                return true;
            }
        }
        for (size_t wi = 0; wi < workers.size(); ++wi) {
            for (auto& cs : workers[wi].cachedSessions) {
                if (cs.session && EncodePublicSessionIdLocked(wi, cs.session->Info().sessionId) == sessionId) {
                    cs.locked = locked;
                    stateOut = "cached";
                    return true;
                }
            }
        }
        return false;
    }

    void KeepSession(size_t workerIndex, CachedSession value, const RequestRun* sourceRun = nullptr) {
        std::vector<std::shared_ptr<host::InferenceSession>> evicted;
        const bool diag = prefix_diag_enabled();
        size_t diagTokens = 0, diagImgs = 0, diagIdleBefore = 0, diagEvicted = 0;
        bool diagLocked = false, diagStored = false;
        uint32_t diagMaxSessions = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (sourceRun) {
                value.locked = sourceRun->SessionLocked();
            }
            bool keep = workerIndex < workers.size() && options.reuseSessions &&
                        !stopping.load() && workers[workerIndex].maxSessions > 0;
            size_t evictedCount = 0;
            if (keep) {
                auto& csList = workers[workerIndex].cachedSessions;
                const uint32_t workerCap = workers[workerIndex].sessionCapacity;
                if (!value.tokens.empty() || !value.imageSpans.empty()) {
                    value.lastUsedSeq = ++cacheLruSeq;
                } else {
                    value.lastUsedSeq = 0;
                }
                while (csList.size() >= workerCap) {
                    std::optional<size_t> victim;
                    for (size_t i = 0; i < csList.size(); ++i) {
                        if (csList[i].locked) continue;
                        if (!victim) {
                            victim = i;
                            continue;
                        }
                        const aila::server::detail::PrefixCacheVictimCandidate cand{
                            csList[i].tokens.empty() && csList[i].imageSpans.empty(),
                            !csList[i].imageSpans.empty(),
                            csList[i].tokens.size(),
                            csList[i].lastUsedSeq,
                            0,
                        };
                        const aila::server::detail::PrefixCacheVictimCandidate cur{
                            csList[*victim].tokens.empty() && csList[*victim].imageSpans.empty(),
                            !csList[*victim].imageSpans.empty(),
                            csList[*victim].tokens.size(),
                            csList[*victim].lastUsedSeq,
                            0,
                        };
                        if (aila::server::detail::IsBetterPrefixCacheVictim(cand, cur)) {
                            victim = i;
                        }
                    }
                    if (!victim) {
                        keep = false;
                        break;
                    }
                    if (csList[*victim].session) {
                        evicted.push_back(std::move(csList[*victim].session));
                    }
                    csList.erase(csList.begin() + static_cast<std::ptrdiff_t>(*victim));
                    ++evictedCount;
                }
                if (diag) {
                    diagTokens = value.tokens.size();
                    diagImgs = value.imageSpans.size();
                    diagLocked = value.locked;
                    diagIdleBefore = csList.size() + evictedCount;
                    diagMaxSessions = options.SessionCapacity();
                    diagEvicted = evictedCount;
                    diagStored = keep;
                }
                if (keep) {
                    csList.push_back(std::move(value));
                } else if (value.session) {
                    evicted.push_back(std::move(value.session));
                }
            } else if (value.session) {
                evicted.push_back(std::move(value.session));
            }
        }
        if (diag) {
            // Emit outside `mutex` to avoid ObserveLogLine("aila") self-deadlock.
            AILA_LOG_WARN("[PfxDiag] keep worker=%zu tokens=%zu imgs=%zu locked=%d idle_before=%zu max_sessions=%u evicted=%zu stored=%d",
                workerIndex, diagTokens, diagImgs, diagLocked ? 1 : 0,
                diagIdleBefore, diagMaxSessions,
                diagEvicted, diagStored ? 1 : 0);
        }
        for (auto& session : evicted) {
            if (session) session->Release();
        }
    }

    void ObserveCache(const RequestRun* run, uint64_t count) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = active.find(run);
        if (found != active.end()) {
            found->second.record.cachedPromptTokens = count;
            if (found->second.record.workerIndex && *found->second.record.workerIndex < workers.size()) {
                auto& w = workers[*found->second.record.workerIndex];
                w.cachedPromptTokens += count;
                if (count) ++w.prefixHits;
            }
        }
        cachedPromptTokens += count;
        if (count) ++prefixHits;
    }

    void ObserveRequestStart(const RequestRun* run, uint64_t promptTokens, uint64_t cachedTokens, uint64_t maxNewTokens,
                             std::optional<Clock::time_point> submittedAtOverride = std::nullopt) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = active.find(run);
        if (found == active.end()) return;
        auto& rec = found->second.record;
        rec.timestampMs = NowUnixMs();
        rec.submittedAt = submittedAtOverride.value_or(Clock::now());
        rec.promptTokens = promptTokens;
        rec.cachedPromptTokens = cachedTokens;
        rec.maxNewTokens = maxNewTokens;
        rec.phase = "prefilling";
        lastPromptTokens = promptTokens;
        lastCachedTokens = cachedTokens;
    }

    void ObserveFirstToken(RequestRun* run, Clock::time_point now) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = active.find(run);
        if (found == active.end()) return;
        auto& rec = found->second.record;
        if (!rec.hasFirstToken) {
            rec.hasFirstToken = true;
            rec.firstTokenAt = now;
            rec.phase = "generating";
            const auto baseTime = (rec.submittedAt.time_since_epoch().count() > 0) ? rec.submittedAt : rec.startedAt;
            const double ttftMs = std::chrono::duration<double, std::milli>(now - baseTime).count();
            rec.ttftMs = std::max(0.0, ttftMs);
            lastTtftMs = rec.ttftMs;
            const uint64_t uncached = rec.promptTokens >= rec.cachedPromptTokens
                ? (rec.promptTokens - rec.cachedPromptTokens) : 0;
            if (uncached > 0 && rec.ttftMs > 0.5) {
                rec.prefillTokPerS = static_cast<double>(uncached) / (rec.ttftMs / 1000.0);
                lastPrefillTokPerS = rec.prefillTokPerS;
                pendingPrefillPeakTps = std::max(pendingPrefillPeakTps, rec.prefillTokPerS);
            }
        }
        run->MarkFirstTokenRecorded(now);
    }

    void ObserveToken(RequestRun* run) {
        if (!run) return;
        const auto now = Clock::now();
        if (!run->HasRecordedFirstToken()) {
            ObserveFirstToken(run, now);
        }
        double liveTps = 0.0;
        run->RecordToken(now, liveTps);
        totalTokensGenerated.fetch_add(1, std::memory_order_relaxed);
        if (liveTps > 0.0) {
            lastDecodeTokPerS.store(liveTps, std::memory_order_relaxed);
        }
    }

    void ObserveLogLine(const ServerLogEntry& entry) {
        const bool isLlmWorkerLog = entry.source == "worker:llm" ||
            entry.source.rfind("worker:llm:", 0) == 0 ||
            entry.source.rfind("worker:prefill:", 0) == 0 ||
            entry.source.rfind("worker:decode:", 0) == 0;
        if (!isLlmWorkerLog && entry.source != "aila") return;
        const std::string_view msg = entry.message;
        std::lock_guard<std::mutex> lock(mutex);
        if (msg.find("[GpuTelemetry]") != std::string_view::npos) {
            auto recordKnownLuid = [&](const std::string& luid) {
                if (luid.empty()) return;
                const std::string key = LowerAsciiCopy(luid);
                const bool exists = std::any_of(
                    engineTelemetry.knownL0Luids.begin(),
                    engineTelemetry.knownL0Luids.end(),
                    [&](const std::string& cur) { return LowerAsciiCopy(cur) == key; });
                if (!exists) engineTelemetry.knownL0Luids.push_back(luid);
            };
            std::string luid;
            if (ParseStringAfterToken(msg, "luid=", luid) && !luid.empty()) {
                recordKnownLuid(luid);
                if (msg.find("pp_stage ") != std::string_view::npos) {
                    int64_t stageId = -1, l0Idx = -1;
                    if (ParseIntAfterToken(msg, "stage=", stageId) && stageId >= 0) {
                        engineTelemetry.ppStageLuids[static_cast<int>(stageId)] = luid;
                    }
                    if (ParseIntAfterToken(msg, "l0_index=", l0Idx) && l0Idx >= 0 &&
                        engineTelemetry.l0IndexToLuid.find(static_cast<int>(l0Idx)) == engineTelemetry.l0IndexToLuid.end()) {
                        engineTelemetry.l0IndexToLuid[static_cast<int>(l0Idx)] = luid;
                    }
                } else if (msg.find("l0_device ") != std::string_view::npos) {
                    int64_t l0Idx = -1, scoped = 1;
                    ParseIntAfterToken(msg, "scoped=", scoped);
                    if (scoped == 0 && ParseIntAfterToken(msg, "index=", l0Idx) && l0Idx >= 0) {
                        engineTelemetry.l0IndexToLuid[static_cast<int>(l0Idx)] = luid;
                    }
                } else if (msg.find("worker_device ") != std::string_view::npos) {
                    engineTelemetry.workerSourceToLuid[entry.source] = luid;
                }
            }
        }
        if (msg.find("Loading native RAM complement:") != std::string_view::npos) {
            int64_t ramExp = 0, gpuExp = 0;
            double ramGib = 0.0;
            const bool hasRam = ParseIntAfterToken(msg, "Loading native RAM complement: ", ramExp);
            const bool hasRamGib = ParseAfterToken(msg, "experts, ", ramGib);
            const bool hasGpu = ParseIntAfterToken(msg, "GPU-only experts=", gpuExp);
            if (hasRam || hasGpu) {
                int stageId = 0;
                int64_t parsedStage = -1;
                if (ParseIntAfterToken(msg, "stage=", parsedStage) && parsedStage >= 0) {
                    stageId = static_cast<int>(parsedStage);
                } else {
                    const auto ppInfo = detail::ReadPpTopologyEnv(options.env);
                    if (ppInfo.Enabled() && ppInfo.devices.size() > 1) {
                        int& seq = engineTelemetry.workerUnlabeledStageSeq[entry.source];
                        stageId = seq % static_cast<int>(ppInfo.devices.size());
                        ++seq;
                    }
                }
                auto& stageMap = engineTelemetry.workerStageExperts[entry.source];
                if (stageId == 0) {
                    stageMap.clear();
                }
                auto& sc = stageMap[stageId];
                if (hasRam) sc.ram = ramExp;
                if (hasRamGib) sc.ramGib = ramGib;
                if (hasGpu) sc.vram = gpuExp;
                const auto agg = detail::AggregateWorkerStageExperts(engineTelemetry.workerStageExperts);
                if (agg.valid) {
                    engineTelemetry.isMoe = true;
                    engineTelemetry.expertsVram = agg.vram;
                    engineTelemetry.expertsRam = agg.ram;
                    engineTelemetry.expertsTotal = agg.total;
                    engineTelemetry.expertsRamGib = agg.ramGib;
                }
            }
        }
        if (msg.find("[Qwen4ExpPle] Offloaded ") != std::string_view::npos) {
            engineTelemetry.pleHostRam = true;
            double gib = 0.0;
            if (ParseAfterToken(msg, "host RAM (", gib)) {
                engineTelemetry.pleRamGib = gib;
            }
        }
        if (msg.find("[Q4E MTP]") != std::string_view::npos) {
            int64_t en = 0, w = 0, l = 0, lin = 0, ds = 0;
            if (ParseIntAfterToken(msg, "enabled=", en)) engineTelemetry.mtpEnabled = (en != 0) && !engineTelemetry.dflash2Enabled;
            if (ParseIntAfterToken(msg, "width=", w)) engineTelemetry.mtpWidth = static_cast<int>(w);
            if (ParseIntAfterToken(msg, "layers=", l)) engineTelemetry.layers = static_cast<int>(l);
            if (ParseIntAfterToken(msg, "linear=", lin)) engineTelemetry.linearLayers = static_cast<int>(lin);
            if (ParseIntAfterToken(msg, "draft_slots=", ds)) engineTelemetry.mtpDraftSlots = static_cast<int>(ds);
        }
        if (msg.find("[DFlash2]") != std::string_view::npos) {
            if (msg.find("Loaded ") != std::string_view::npos) {
                engineTelemetry.dflash2Enabled = true;
                engineTelemetry.mtpEnabled = false;
                std::string q;
                if (ParseStringAfterToken(msg, "quant=", q)) engineTelemetry.dflash2Quant = std::move(q);
                int64_t b = 0;
                if (ParseIntAfterToken(msg, "block=", b) && b > 0) engineTelemetry.dflash2BlockSize = static_cast<int>(b);
                double vramMb = 0.0;
                if (ParseAfterToken(msg, "vram=", vramMb) && vramMb > 0.0) engineTelemetry.dflash2DraftVramMb = vramMb;
            } else if (msg.find("Server drafter ready ") != std::string_view::npos) {
                engineTelemetry.dflash2Enabled = true;
                engineTelemetry.mtpEnabled = false;
                std::string q;
                if (ParseStringAfterToken(msg, "quant=", q)) engineTelemetry.dflash2Quant = std::move(q);
                int64_t cb = 0, bs = 0;
                if (ParseIntAfterToken(msg, "codebooks_on_host=", cb)) engineTelemetry.dflash2CodebooksOnHost = (cb != 0);
                if (ParseIntAfterToken(msg, "block_size=", bs) && bs > 0) engineTelemetry.dflash2BlockSize = static_cast<int>(bs);
                double kvMb = 0.0;
                if (ParseAfterToken(msg, "session_kv=", kvMb) && kvMb >= 0.0) engineTelemetry.dflash2SessionKvMb = kvMb;
            }
        }
        if (msg.find("hit_rate=") != std::string_view::npos) {
            double hr = 0.0;
            if (ParseAfterToken(msg, "hit_rate=", hr)) {
                engineTelemetry.vramHitRate = (hr <= 1.0 && hr > 0.0) ? (hr * 100.0) : hr;
            }
        }
        if (msg.find("accept_rate=") != std::string_view::npos) {
            double ar = 0.0;
            if (ParseAfterToken(msg, "accept_rate=", ar)) {
                engineTelemetry.mtpAcceptRate = (ar <= 1.0 && ar > 0.0) ? (ar * 100.0) : ar;
            }
        }
        if (msg.find("em_per_win=") != std::string_view::npos) {
            double em = 0.0;
            if (ParseAfterToken(msg, "em_per_win=", em)) {
                engineTelemetry.mtpAvgWindow = em;
            }
        }
    }

    std::vector<std::string> BuildEffectiveL0LuidOrderLocked() const {
        std::vector<std::string> ordered;
        auto appendUnique = [&](const std::string& luid) {
            if (luid.empty()) return;
            const std::string key = LowerAsciiCopy(luid);
            const bool exists = std::any_of(ordered.begin(), ordered.end(),
                [&](const std::string& cur) { return LowerAsciiCopy(cur) == key; });
            if (!exists) ordered.push_back(luid);
        };
        if (!engineTelemetry.l0IndexToLuid.empty()) {
            for (const auto& [idx, luid] : engineTelemetry.l0IndexToLuid) {
                (void)idx;
                appendUnique(luid);
            }
        } else if (!workers.empty()) {
            for (const auto& w : workers) {
                const auto it = engineTelemetry.workerSourceToLuid.find(w.logSource);
                if (it != engineTelemetry.workerSourceToLuid.end()) appendUnique(it->second);
            }
        }
        for (const auto& luid : engineTelemetry.knownL0Luids) {
            appendUnique(luid);
        }
        return ordered;
    }

    static bool HasUserTelemetryGpuOverride() {
        return !aila::env::read_string("AILA_TELEMETRY_GPU_LUID", "").empty() ||
               !aila::env::read_string("AILA_TELEMETRY_GPU_NAME", "").empty();
    }

    std::string ResolveLuidForSelectorLocked(std::string_view selector) const {
        if (selector.empty()) return {};
        size_t pos = selector.size();
        while (pos > 0 && selector[pos - 1] >= '0' && selector[pos - 1] <= '9') --pos;
        if (pos == selector.size()) return {};
        try {
            const int idx = std::stoi(std::string(selector.substr(pos)));
            const auto it = engineTelemetry.l0IndexToLuid.find(idx);
            if (it != engineTelemetry.l0IndexToLuid.end()) return it->second;
        } catch (...) {}
        return {};
    }

    std::vector<std::string> BuildPpDeviceLuidStringsLocked(const std::vector<std::string>& ppDevices) const {
        std::vector<std::string> out;
        out.reserve(ppDevices.size());
        for (size_t s = 0; s < ppDevices.size(); ++s) {
            const auto it = engineTelemetry.ppStageLuids.find(static_cast<int>(s));
            if (it != engineTelemetry.ppStageLuids.end()) {
                out.push_back(it->second);
            } else {
                out.push_back(ResolveLuidForSelectorLocked(ppDevices[s]));
            }
        }
        return out;
    }

    Json::Value BuildPpDeviceLuidsLocked(const std::vector<std::string>& ppDevices) const {
        Json::Value arr(Json::arrayValue);
        for (const auto& luid : BuildPpDeviceLuidStringsLocked(ppDevices)) {
            arr.append(luid);
        }
        return arr;
    }

    void StartTelemetrySampling() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!telemetrySamplingStopped) return;
            telemetryStopRequested = false;
            telemetrySamplingStopped = false;
        }
        std::weak_ptr<Service> weakSelf = shared_from_this();
        DefaultServerLog().SetObserver([weakSelf](const ServerLogEntry& entry) {
            if (auto self = weakSelf.lock()) {
                self->ObserveLogLine(entry);
            }
        });
        telemetryThread = std::thread([this] {
            SystemTelemetrySampler sampler;
            constexpr size_t kMaxHistory = 60;
            while (true) {
                const HardwareSnapshot hw = sampler.Sample();
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    if (telemetryStopRequested) break;
                    const HardwareSnapshot effectiveHw = FilterAndOrderHardwareGpus(
                        hw, BuildEffectiveL0LuidOrderLocked(), HasUserTelemetryGpuOverride());
                    latestHardware = effectiveHw;
                    if (configuredCpuThreads <= 0 && hw.cpuPhysicalCores > 0) {
                        configuredCpuThreads = std::clamp(hw.cpuPhysicalCores / 2, 1, 8);
                    }
                    double liveDecode = 0.0;
                    const auto now = Clock::now();
                    for (const auto& entry : active) {
                        const auto& rec = entry.second.record;
                        const auto& run = entry.second.run;
                        if (rec.status == "running" && rec.hasFirstToken && run) {
                            const int64_t lastNs = run->LastTokenAtNs();
                            if (lastNs > 0 && (now - Clock::time_point(Clock::duration(lastNs))) < 2500ms) {
                                liveDecode += run->LiveDecodeTokPerS();
                            }
                        }
                    }
                    TelemetryHistoryPoint pt;
                    pt.decodeTps = liveDecode;
                    pt.prefillTps = pendingPrefillPeakTps;
                    pendingPrefillPeakTps = 0.0;
                    pt.gpuLoadPct = effectiveHw.gpuLoadPct;
                    uint64_t vramBytes = effectiveHw.vramUsedBytes;
                    if (vramBytes == 0 && memoryInfo && memoryInfo->usage) {
                        vramBytes = memoryInfo->usage->deviceBytes;
                    }
                    pt.vramUsedGb = static_cast<double>(vramBytes) / double(1ULL << 30);
                    pt.cpuPct = effectiveHw.cpuPct;
                    pt.ramUsedGb = static_cast<double>(effectiveHw.ramUsedBytes) / double(1ULL << 30);
                    pt.diskReadMbs = effectiveHw.diskReadMbS;
                    pt.diskWriteMbs = effectiveHw.diskWriteMbS;
                    if (telemetryHistory.size() >= kMaxHistory) telemetryHistory.pop_front();
                    telemetryHistory.push_back(pt);
                    if (telemetryChanged.wait_for(lock, 1000ms, [&] { return telemetryStopRequested; })) break;
                }
            }
            std::lock_guard<std::mutex> lock(mutex);
            telemetrySamplingStopped = true;
        });
    }

    void StopTelemetrySampling() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            telemetryStopRequested = true;
        }
        telemetryChanged.notify_all();
        if (telemetryThread.joinable()) telemetryThread.join();
    }

    void StartMemorySampling() {
        if (options.memorySampleInterval == 0ms) return;
        const auto initClients = SnapshotLlmClients();
        if (initClients.empty()) return;
        memorySamplingStopped = false; // Started before the shutdown thread/HTTP loop.
        memoryThread = std::thread([this] {
            std::unique_lock<std::mutex> lock(mutex);
            while (!memoryStopRequested) {
                std::vector<std::shared_ptr<host::InferenceClient>> snapClients;
                snapClients.reserve(workers.size());
                for (const auto& w : workers) snapClients.push_back(w.client);
                const uint64_t expectedDevLim = options.maxDeviceBytes;
                const uint64_t expectedPinLim = options.maxPinnedHostBytes;
                lock.unlock();

                struct WorkerMemSample {
                    std::optional<wire::RuntimeMemoryInfo> info;
                    const char* error = nullptr;
                    std::string errorDetail;
                    bool dead = false;
                };
                std::vector<WorkerMemSample> perWorker(snapClients.size());
                size_t deadWorkers = 0;
                for (size_t i = 0; i < snapClients.size(); ++i) {
                    auto& c = snapClients[i];
                    auto& out = perWorker[i];
                    if (!c) { out.dead = true; ++deadWorkers; continue; }
                    try {
                        out.info = c->QueryMemory(1s);
                        if (out.info->usage && (out.info->usage->deviceLimitBytes != expectedDevLim ||
                            out.info->usage->pinnedHostLimitBytes != expectedPinLim)) {
                            out.info.reset();
                            out.error = "limit_mismatch";
                        }
                    } catch (const host::InferenceClientError& failure) {
                        out.error = failure.Code() == host::ClientErrorCode::Timeout ? "timeout" : "query_failed";
                        out.errorDetail = failure.what();
                        out.dead = (failure.Code() == host::ClientErrorCode::Closed);
                    } catch (const std::exception& failure) {
                        out.error = "query_failed";
                        out.errorDetail = failure.what();
                    } catch (...) {
                        out.error = "query_failed";
                    }
                    const auto status = c->Snapshot().status;
                    if (status == wire::DomainStatus::Closed || status == wire::DomainStatus::Faulted) {
                        out.dead = true;
                    }
                    if (out.dead) ++deadWorkers;
                }

                // Aggregate across all workers for top-level compatibility.
                std::optional<wire::RuntimeMemoryInfo> aggSample;
                const char* aggError = nullptr;
                bool anyBusy = false;
                bool anyUninitialized = false;
                bool anyUsage = false;
                wire::RuntimeMemoryInfo combined{};
                wire::RuntimeMemoryUsage sumUsage{};
                for (const auto& s : perWorker) {
                    if (s.info) {
                        if (s.info->state == wire::RuntimeMemoryState::Busy) anyBusy = true;
                        else if (s.info->state == wire::RuntimeMemoryState::Uninitialized) anyUninitialized = true;
                        if (s.info->usage) {
                            anyUsage = true;
                            sumUsage.deviceBytes += s.info->usage->deviceBytes;
                            sumUsage.peakDeviceBytes += s.info->usage->peakDeviceBytes;
                            sumUsage.pinnedHostBytes += s.info->usage->pinnedHostBytes;
                            sumUsage.peakPinnedHostBytes += s.info->usage->peakPinnedHostBytes;
                            sumUsage.deviceAllocations += s.info->usage->deviceAllocations;
                            sumUsage.pinnedHostAllocations += s.info->usage->pinnedHostAllocations;
                            sumUsage.deviceLimitBytes += s.info->usage->deviceLimitBytes;
                            sumUsage.pinnedHostLimitBytes += s.info->usage->pinnedHostLimitBytes;
                        }
                    } else if (s.error && !aggError) {
                        aggError = s.error;
                    }
                }
                if (anyBusy && !aggError) {
                    combined.state = wire::RuntimeMemoryState::Busy;
                    aggSample = combined;
                } else if (anyUsage) {
                    combined.state = wire::RuntimeMemoryState::Ready;
                    combined.usage = sumUsage;
                    aggSample = combined;
                } else if (anyUninitialized && !aggError) {
                    combined.state = wire::RuntimeMemoryState::Uninitialized;
                    aggSample = combined;
                }

                std::vector<std::string> warnings;
                lock.lock();
                memoryObservedAt = Clock::now();
                for (size_t i = 0; i < perWorker.size() && i < workers.size(); ++i) {
                    auto& w = workers[i];
                    w.memoryInfo = perWorker[i].info;
                    w.memoryError = perWorker[i].error;
                    ++w.memorySamples;
                    if (perWorker[i].error) {
                        ++w.memoryFailures;
                        warnings.push_back("Runtime memory query failed on " + w.logSource + " (" +
                            perWorker[i].error + (perWorker[i].errorDetail.empty() ? "" : (": " + perWorker[i].errorDetail)) + ")");
                    } else if (w.memoryInfo && w.memoryInfo->state == wire::RuntimeMemoryState::Busy) {
                        ++w.memoryBusySamples;
                    }
                }
                memoryInfo = std::move(aggSample);
                memoryError = aggSample ? nullptr : aggError;
                ++memorySamples;
                if (memoryError) {
                    ++memoryFailures;
                } else if (memoryInfo && memoryInfo->state == wire::RuntimeMemoryState::Busy) {
                    ++memoryBusySamples;
                }
                if (!warnings.empty()) {
                    lock.unlock();
                    for (const auto& msg : warnings) DefaultServerLog().Warn("worker:llm", msg);
                    lock.lock();
                }
                if (deadWorkers == perWorker.size() && !perWorker.empty()) {
                    break;
                }
                if (memoryChanged.wait_for(lock, options.memorySampleInterval, [&] { return memoryStopRequested; })) break;
            }
            memorySamplingStopped = true;
        });
    }

    void StopMemorySampling() {
        { std::lock_guard<std::mutex> lock(mutex); memoryStopRequested = true; }
        memoryChanged.notify_all();
        if (memoryThread.joinable()) memoryThread.join();
    }

    void Connected(const trantor::TcpConnectionPtr& connection) {
        std::shared_ptr<RequestRun> activeRun;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (connection->connected()) {
                if (connections.emplace(connection.get(), Connection{connection, {}, 0}).second) ++connectionsAccepted;
            } else {
                const auto found = connections.find(connection.get());
                if (found != connections.end()) {
                    ++connectionsClosed;
                    activeRun = found->second.run.lock();
                    connections.erase(found);
                }
            }
        }
        idle.notify_all();
        if (activeRun) activeRun->Disconnected();
        if (stopping.load() && connection->connected()) connection->forceClose();
    }

    bool ClaimConnection(const trantor::TcpConnectionPtr& connection) {
        std::shared_ptr<RequestRun> activeRun;
        bool first = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            const auto found = connections.find(connection.get());
            if (found != connections.end()) {
                first = ++found->second.requests == 1;
                if (!first) { ++reusedRejected; activeRun = found->second.run.lock(); }
            }
        }
        if (!first) {
            if (activeRun) activeRun->Cancel("connection_reused");
            connection->forceClose();
        }
        return first;
    }

    void SocketOptions(int descriptor) {
        const int requested = SocketSendBuffer;
        int actual = 0;
#ifdef _WIN32
        int size = sizeof(actual);
        const auto socket = static_cast<SOCKET>(descriptor);
#else
        socklen_t size = sizeof(actual);
        const int socket = descriptor;
#endif
        const bool success = setsockopt(socket, SOL_SOCKET, SO_SNDBUF,
            reinterpret_cast<const char*>(&requested), sizeof(requested)) == 0 &&
            getsockopt(socket, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<char*>(&actual), &size) == 0;
        std::lock_guard<std::mutex> lock(mutex);
        ++socketOptionCallbacks;
        if (!success) ++socketOptionFailures;
        else { minSendBuffer = minSendBuffer == 0 ? actual : std::min(minSendBuffer, actual); maxSendBuffer = std::max(maxSendBuffer, actual); }
    }

    void Handle(const drogon::HttpRequestPtr& request, Reply callback, bool isTextCompletion = false) {
        if (stopping.load())
            throw ApiError(503, "worker_unavailable", "The inference service is stopping");
        if (!ready.load())
            throw ApiError(503, "server_initializing", "Models are still loading; please wait");
        const auto snapClients = SnapshotLlmClients();
        const bool hasSharedLlm = !snapClients.empty() && static_cast<bool>(tokenizer);
        const bool hasDiffusionLlm = static_cast<bool>(diffusionWorker);
        if (!hasSharedLlm && !hasDiffusionLlm)
            throw ApiError(503, "model_not_loaded", "No LLM chat model is loaded");
        size_t healthyLlmWorkers = 0;
        std::string primaryEpoch;
        if (hasSharedLlm) {
            for (const auto& c : snapClients) {
                if (!c) continue;
                const auto s = c->Snapshot();
                if (s.status == wire::DomainStatus::Ready) {
                    ++healthyLlmWorkers;
                    if (primaryEpoch.empty()) primaryEpoch = s.epoch;
                }
            }
            if (healthyLlmWorkers == 0)
                throw ApiError(503, "worker_unavailable", "The inference service is not ready");
        }
        if (hasDiffusionLlm && !diffusionWorker->IsHealthy())
            throw ApiError(503, "worker_unavailable", "DiffusionGemma worker is not healthy");
        auto connection = request->getConnectionPtr().lock();
        if (!connection || !connection->connected()) return;
        if (ContentTypeBase(request->getHeader("content-type")) != "application/json")
            throw ApiError(415, "unsupported_media_type", "Use application/json");
        if (!request->getHeader("content-encoding").empty() && request->getHeader("content-encoding") != "identity")
            throw ApiError(415, "unsupported_content_encoding", "Compressed request bodies are not supported");
        const auto snap = SnapshotConfig();
        const size_t bodyLimit = snap.chat.allowVision
            ? std::max<size_t>(64ULL * 1024ULL * 1024ULL, snap.chat.maxBodyBytes)
            : snap.chat.maxBodyBytes;
        if (request->body().size() > bodyLimit)
            throw ApiError(413, "request_too_large", "The JSON body exceeds the configured limit");
        ChatIdentity identity;
        const std::string epochTag = hasSharedLlm ? primaryEpoch.substr(0, 12) : "diffusionv1";
        identity.id = (isTextCompletion ? std::string("cmpl-") : std::string("chatcmpl-")) +
                      epochTag + "-" + std::to_string(++nextId);
        identity.model = snap.options.modelId;
        identity.createdUnixSeconds = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        auto run = std::make_shared<RequestRun>(shared_from_this(), connection, std::move(callback),
                                               std::string(request->body()), std::move(identity), isTextCompletion);
        {
            std::lock_guard<std::mutex> lock(mutex);
            // A completed response can still be draining its TCP connection.
            // Keep its bounded transport lifetime, but release inference
            // admission so an agent can immediately submit its tool result.
            const auto occupied = std::count_if(active.begin(), active.end(),
                [](const auto& entry) { return entry.second.run->UsesInferenceSlot(); });
            const size_t effectiveMaxSlots = hasSharedLlm
                ? healthyLlmWorkers * static_cast<size_t>(options.maxSessions)
                : static_cast<size_t>(options.maxSessions);
            if (stopping.load() || static_cast<size_t>(occupied) >= effectiveMaxSlots) {
                ++rejected;
                throw ApiError(429, "server_busy", "All request slots are occupied; retry after a request finishes");
            }
            const auto found = connections.find(connection.get());
            if (found == connections.end()) return;
            active.emplace(run.get(), Active{run, Record{run->Id()}});
            found->second.run = run;
            ++admitted;
        }
        try {
            run->ArmDeadline();
            if (!pool.Post([run] { run->Execute(); })) {
                Outcome(run.get(), "shutdown", {});
                run->Cancel("shutdown");
                run->JobFinished();
            }
        } catch (...) {
            Outcome(run.get(), "failed", {});
            run->Cancel("dispatch_failed");
            run->JobFinished();
            // The connection is explicitly closed. Do not attempt a second
            // HTTP callback after synchronous forceClose has already won.
        }
    }

    static void AtomicMax(std::atomic<uint64_t>& target, uint64_t value) noexcept {
        uint64_t cur = target.load(std::memory_order_relaxed);
        while (cur < value && !target.compare_exchange_weak(cur, value, std::memory_order_relaxed, std::memory_order_relaxed)) {
        }
    }

    void Observe(RequestRun* run, size_t pending, size_t handoff, bool paused) noexcept {
        if (pending != std::numeric_limits<size_t>::max()) AtomicMax(peakPending, pending);
        AtomicMax(peakHandoff, handoff);
        if (paused) pauseTicks.fetch_add(1, std::memory_order_relaxed);
        if (run) run->ObserveTransport(pending, paused);
    }

    void Outcome(const RequestRun* run, std::string status, std::optional<uint64_t> generated,
                 std::string finishReason = {}, int64_t durationMs = 0) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = active.find(run);
        if (found == active.end() || found->second.record.status != "running") return;
        auto& rec = found->second.record;
        if (found->second.run) {
            rec.liveTokens = std::max(rec.liveTokens, found->second.run->LiveTokens());
            rec.peakPending = std::max(rec.peakPending, found->second.run->PeakPendingBytes());
            rec.pauses = std::max(rec.pauses, found->second.run->PauseCount());
        }
        rec.status = std::move(status);
        rec.generated = generated;
        if (!finishReason.empty()) rec.finishReason = std::move(finishReason);
        if (rec.timestampMs == 0) rec.timestampMs = NowUnixMs();
        if (durationMs > 0) {
            rec.durationMs = durationMs;
        } else {
            rec.durationMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                Clock::now() - rec.startedAt).count();
        }
        const uint64_t genCount = generated ? *generated : rec.liveTokens;
        if (genCount > 0) {
            const double decodeMs = rec.hasFirstToken
                ? std::max(1.0, static_cast<double>(rec.durationMs) - rec.ttftMs)
                : std::max(1.0, static_cast<double>(rec.durationMs));
            rec.decodeTokPerS = static_cast<double>(genCount) / (decodeMs / 1000.0);
            lastDecodeTokPerS.store(rec.decodeTokPerS, std::memory_order_relaxed);
        }
        rec.vramHitRate = engineTelemetry.vramHitRate;
        const auto& result = rec.status;
        if (rec.workerIndex && *rec.workerIndex < workers.size()) {
            auto& w = workers[*rec.workerIndex];
            if (result == "completed") ++w.totalServed;
            else if (result == "failed") ++w.totalFailed;
        }
        if (result == "completed") ++completed;
        else if (result == "failed") ++failed;
        else {
            ++cancelled;
            if (result == "disconnect") ++disconnectCancellations;
            if (result == "slow_client") ++slowCancellations;
        }
    }

    void Retire(const RequestRun* run) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            const auto found = active.find(run);
            if (found == active.end() || !found->second.run->Reclaimable()) return;
            auto& rec = found->second.record;
            rec.liveTokens = std::max(rec.liveTokens, found->second.run->LiveTokens());
            rec.peakPending = std::max(rec.peakPending, found->second.run->PeakPendingBytes());
            rec.pauses = std::max(rec.pauses, found->second.run->PauseCount());
            if (recent.size() == RecentRecords) recent.pop_front();
            recent.push_back(rec);
            active.erase(found);
        }
        idle.notify_all();
    }

    void BeginShutdown() {
        stopping.store(true);
        std::vector<std::shared_ptr<RequestRun>> runs;
        std::vector<trantor::TcpConnectionPtr> sockets;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (const auto& item : active) runs.push_back(item.second.run);
            for (const auto& item : connections) if (auto socket = item.second.connection.lock()) sockets.push_back(std::move(socket));
        }
        for (const auto& run : runs) run->Cancel("shutdown");
        for (const auto& socket : sockets) socket->forceClose();
    }

    bool FinishShutdown() {
        StopPdReleaseThread();
        DefaultServerLog().SetObserver(nullptr);
        StopTelemetrySampling();
        StopMemorySampling();
        bool graceful = true;
        for (auto& w : workers) {
            if (w.client) {
                try { w.client->Shutdown(30s); }
                catch (const std::exception& error) {
                    graceful = false;
                    DefaultServerLog().Error(w.logSource, std::string("Worker shutdown error: ") + error.what());
                }
            }
            w.workerLog.reset();
        }
        if (diffusionWorker) diffusionWorker->Shutdown();
        if (asrWorker) asrWorker->Shutdown();
        if (alignWorker) alignWorker->Shutdown();
        if (ttsWorker) ttsWorker->Shutdown();
        if (yoloWorker) yoloWorker->Shutdown();
        pool.Stop();
        mediaPool.Stop();
        std::unique_lock<std::mutex> lock(mutex);
        const bool idleNow = idle.wait_for(lock, options.drainTimeout, [&] { return active.empty() && connections.empty(); });
        shutdownGraceful = graceful && idleNow;
        shutdownIdle = idleNow;
        return shutdownGraceful;
    }

    Json::Value Report() const {
        const bool isReady = ready.load();
        struct WorkerSnap {
            size_t index = 0;
            WorkerRole role = WorkerRole::Unified;
            uint32_t maxSessions = 4;
            std::string deviceSelector;
            std::shared_ptr<host::InferenceClient> client;
            std::shared_ptr<host::InferenceModel> model;
            host::InferenceClientSnapshot ipc;
        };
        std::vector<WorkerSnap> snapWorkers;
        std::shared_ptr<MediaWorkerClient> snapDiffusion;
        std::shared_ptr<MediaWorkerClient> snapAsr;
        std::shared_ptr<MediaWorkerClient> snapAlign;
        std::shared_ptr<MediaWorkerClient> snapTts;
        std::shared_ptr<MediaWorkerClient> snapYolo;
        {
            std::lock_guard<std::mutex> lock(mutex);
            snapWorkers.reserve(workers.size());
            for (const auto& w : workers) {
                snapWorkers.push_back(WorkerSnap{w.index, w.role, w.maxSessions, w.deviceSelector, w.client, w.model, {}});
            }
            snapDiffusion = diffusionWorker;
            snapAsr = asrWorker;
            snapAlign = alignWorker;
            snapTts = ttsWorker;
            snapYolo = yoloWorker;
        }
        wire::DomainStatus llmStatus = wire::DomainStatus::Ready;
        std::string llmEpoch;
        std::string llmError;
        uint64_t llmOutstanding = 0;
        uint64_t llmPending = 0;
        size_t healthyLlmWorkers = 0;
        size_t healthyPrefillWorkers = 0;
        size_t healthyDecodeWorkers = 0;
        const bool hasLlmClients = !snapWorkers.empty();
        const bool isStopping = stopping.load();
        const bool pdMode = options.IsPdMode();
        if (hasLlmClients) {
            bool anyFaulted = false;
            bool anyClosed = false;
            for (auto& sw : snapWorkers) {
                if (sw.client) {
                    sw.ipc = sw.client->Snapshot(); // No RPC or device lock on an HTTP loop.
                } else {
                    sw.ipc.status = wire::DomainStatus::Closed;
                }
                if (sw.ipc.status == wire::DomainStatus::Ready) {
                    ++healthyLlmWorkers;
                    if (sw.role == WorkerRole::Prefill) ++healthyPrefillWorkers;
                    if (sw.role == WorkerRole::Decode) ++healthyDecodeWorkers;
                    if (llmEpoch.empty()) llmEpoch = sw.ipc.epoch;
                } else if (sw.ipc.status == wire::DomainStatus::Faulted) {
                    anyFaulted = true;
                } else if (sw.ipc.status == wire::DomainStatus::Closed) {
                    anyClosed = true;
                }
                if (llmError.empty() && !sw.ipc.error.empty()) llmError = sw.ipc.error;
                llmOutstanding += sw.ipc.outstandingRequests;
                llmPending += sw.ipc.pendingCommands;
            }
            if (llmEpoch.empty() && !snapWorkers.empty()) llmEpoch = snapWorkers.front().ipc.epoch;
            const bool usableLlm = pdMode ? (healthyDecodeWorkers > 0) : (healthyLlmWorkers > 0);
            if (usableLlm) {
                llmStatus = wire::DomainStatus::Ready;
            } else if (anyFaulted) {
                llmStatus = wire::DomainStatus::Faulted;
            } else if (anyClosed) {
                llmStatus = wire::DomainStatus::Closed;
            } else {
                llmStatus = snapWorkers.front().ipc.status;
            }
        } else if (snapDiffusion) {
            llmEpoch = "diffusion-v1";
            llmError = snapDiffusion->LastError();
            if (snapDiffusion->IsHealthy()) {
                llmStatus = wire::DomainStatus::Ready;
            } else if (isStopping && llmError.empty()) {
                llmStatus = wire::DomainStatus::Closed;
            } else {
                llmStatus = wire::DomainStatus::Faulted;
            }
        }
        const bool allLlmHealthy = !hasLlmClients || (healthyLlmWorkers == snapWorkers.size());
        const bool usableLlmHealthy = pdMode ? (healthyDecodeWorkers > 0) : (healthyLlmWorkers > 0);
        const bool someLlmHealthy = hasLlmClients && usableLlmHealthy && healthyLlmWorkers < snapWorkers.size();
        const bool diffusionHealthy = !snapDiffusion || snapDiffusion->IsHealthy();
        const bool asrHealthy = !snapAsr || snapAsr->IsHealthy();
        const bool alignHealthy = !snapAlign || snapAlign->IsHealthy();
        const bool ttsHealthy = !snapTts || snapTts->IsHealthy();
        const bool yoloHealthy = !snapYolo || snapYolo->IsHealthy();
        const bool mediaHealthy = diffusionHealthy && asrHealthy && alignHealthy && ttsHealthy && yoloHealthy;
        const bool allHealthy = allLlmHealthy && mediaHealthy;

        std::lock_guard<std::mutex> lock(mutex);
        Json::Value value;
        if (!isReady) {
            if (isStopping) {
                value["status"] = "stopping";
                value["initializing"] = false;
            } else if (initFailed) {
                value["status"] = "faulted";
                value["initializing"] = false;
            } else {
                value["status"] = "initializing";
                value["initializing"] = true;
            }
        } else {
            value["status"] = allHealthy && !isStopping ? "ok" :
                isStopping && (allHealthy || someLlmHealthy) ? "stopping" :
                (someLlmHealthy && mediaHealthy) ? "degraded" :
                (hasLlmClients || snapDiffusion) ? std::string(wire::to_string(llmStatus)) : "faulted";
            value["initializing"] = false;
        }
        value["init_stage"] = initStage;
        value["init_detail"] = initDetail;
        value["planned_modalities"]["llm"] = plannedModalities.llm;
        value["planned_modalities"]["asr"] = plannedModalities.asr;
        value["planned_modalities"]["align"] = plannedModalities.align;
        value["planned_modalities"]["tts"] = plannedModalities.tts;
        value["planned_modalities"]["yolo"] = plannedModalities.yolo;
        value["model"] = options.modelId;
        value["backend"] = options.backend;
        value["kv_type"] = options.kvType;
        value["host"] = options.host;
        value["port"] = Json::UInt(options.port);
        value["log_level"] = options.logLevel;
        const bool llmLoaded = (hasLlmClients && snapWorkers.front().model != nullptr) || static_cast<bool>(snapDiffusion);
        value["modalities"]["llm"] = llmLoaded;
        value["modalities"]["vision"] = chat.allowVision;
        value["reasoning_effort_supported"] = chat.reasoningEffort.supported;
        value["reasoning_effort_levels"] = Json::Value(Json::arrayValue);
        for (const auto& lvl : chat.reasoningEffort.levels) {
            value["reasoning_effort_levels"].append(lvl);
        }
        value["default_reasoning_effort"] = chat.reasoningEffort.default_level;
        value["modalities"]["asr"] = static_cast<bool>(snapAsr);
        value["modalities"]["align"] = static_cast<bool>(snapAlign);
        value["modalities"]["tts"] = static_cast<bool>(snapTts);
        if (snapTts) {
            value["tts_backend"] = snapTts->TtsBackendName();
        } else if (!options.ttsModelDirectory.empty()) {
            const auto inferredTts = InferServerBackendFromModelDir(options.ttsModelDirectory);
            value["tts_backend"] = (inferredTts && *inferredTts == "voxcpm2") ? "voxcpm2" : "qwen3_tts";
        }
        value["modalities"]["yolo"] = static_cast<bool>(snapYolo);
        value["modality_models"]["llm"] = llmLoaded ? options.modelDirectory.u8string() : "";
        value["modality_models"]["asr"] = snapAsr ? snapAsr->ModelDirectory().u8string() : "";
        value["modality_models"]["align"] = snapAlign ? snapAlign->ModelDirectory().u8string() : "";
        value["modality_models"]["tts"] = snapTts ? snapTts->ModelDirectory().u8string() : "";
        value["modality_models"]["yolo"] = snapYolo ? snapYolo->ModelDirectory().u8string() : "";
        value["max_sessions"] = options.TotalMaxSessions();
        value["per_worker_sessions"] = options.maxSessions;
        const auto ppInfo = detail::ReadPpTopologyEnv(options.env);
        value["dp_size"] = Json::UInt64(hasLlmClients ? snapWorkers.size() : options.WorkerCount());
        value["healthy_workers"] = Json::UInt64(hasLlmClients ? healthyLlmWorkers : (snapDiffusion && snapDiffusion->IsHealthy() ? 1 : 0));
        if (ppInfo.Enabled()) {
            value["pp_mode"] = true;
            value["pp_stages"] = Json::UInt64(ppInfo.devices.size());
            Json::Value ppArr(Json::arrayValue);
            for (const auto& dev : ppInfo.devices) ppArr.append(dev);
            value["pp_devices"] = std::move(ppArr);
            value["pp_device_luids"] = BuildPpDeviceLuidsLocked(ppInfo.devices);
            if (!ppInfo.stageLayers.empty()) value["pp_stage_layers"] = ppInfo.stageLayers;
        }
        if (pdMode) {
            value["pd_mode"] = true;
            value["prefill_workers"] = Json::UInt64(options.pdPrefillDeviceSelectors.size());
            value["decode_workers"] = Json::UInt64(options.pdDecodeDeviceSelectors.size());
            value["healthy_prefill_workers"] = Json::UInt64(healthyPrefillWorkers);
            value["healthy_decode_workers"] = Json::UInt64(healthyDecodeWorkers);
            value["pd_min_prefill_tokens"] = Json::UInt64(options.pdMinPrefillTokens);
            value["pd_routed_requests"] = Json::UInt64(pdRoutedRequests.load());
            value["pd_bypassed_requests"] = Json::UInt64(pdBypassedRequests.load());
            value["pd_fallback_requests"] = Json::UInt64(pdFallbackRequests.load());
            value["pd_last_transfer_bytes"] = Json::UInt64(pdLastTransferBytes.load());
            value["pd_last_transfer_ms"] = static_cast<double>(pdLastTransferUs.load()) / 1000.0;
        }
        value["max_decode_batch_size"] = options.maxDecodeBatchSize;
        value["context_tokens"] = chat.maxContextTokens;
        value["max_new_tokens"] = chat.maxNewTokens;
        value["configured_max_new_tokens"] = options.maxNewTokens;
        value["prefill_chunk_size"] = chat.prefillChunkSize;
        value["default_temperature"] = chat.defaultTemperature;
        value["max_body_bytes"] = Json::UInt64(chat.maxBodyBytes);
        value["configured_max_body_bytes"] = Json::UInt64(options.maxBodyBytes);
        value["max_output_bytes"] = Json::UInt64(chat.maxOutputBytes);
        value["configured_max_output_bytes"] = Json::UInt64(options.maxOutputBytes);
        value["request_timeout_ms"] = Json::Int64(options.requestTimeout.count());
        value["stream_stall_ms"] = Json::Int64(options.streamStallTimeout.count());
        value["stream_buffer_bytes"] = Json::UInt64(options.streamBufferBytes);
        value["memory_sample_ms"] = Json::Int64(options.memorySampleInterval.count());
        value["restart_pending"] = restartPending;
        value["auth_required"] = !options.apiKey.empty();
        value["config_path"] = options.configFile.u8string();
        value["dflash2"]["enabled"] = engineTelemetry.dflash2Enabled;
        value["dflash2"]["quant"] = engineTelemetry.dflash2Quant;
        value["dflash2"]["block_size"] = engineTelemetry.dflash2BlockSize;
        value["dflash2"]["greedy_only"] = false;
        value["dflash2"]["sampling_max_top_k"] = 64;
        const auto healthNow = Clock::now();
        uint64_t healthLockedSessions = 0;
        bool healthAnyReading = false;
        bool healthAnyGenerating = false;
        double healthDecodeTokPerS = 0.0;
        for (const auto& entry : active) {
            const auto& rec = entry.second.record;
            const auto& run = entry.second.run;
            if (rec.status != "running") continue;
            if (rec.sessionLocked) ++healthLockedSessions;
            if (rec.hasFirstToken) {
                healthAnyGenerating = true;
                if (run) {
                    const int64_t lastNs = run->LastTokenAtNs();
                    if (lastNs > 0 && (healthNow - Clock::time_point(Clock::duration(lastNs))) < 2500ms) {
                        healthDecodeTokPerS += run->LiveDecodeTokPerS();
                    }
                }
            } else {
                healthAnyReading = true;
            }
        }
        std::string healthModelState = "idle";
        if (initFailed) {
            healthModelState = "error";
        } else if (!isReady) {
            healthModelState = "initializing";
        } else if (healthAnyGenerating) {
            healthModelState = "generating";
        } else if (healthAnyReading) {
            healthModelState = "reading";
        }
        value["model_state"] = healthModelState;
        value["queued_requests"] = Json::UInt64(0);
        value["decode_tok_per_s"] = healthDecodeTokPerS;
        size_t totalIdleSessions = 0;
        for (const auto& w : workers) {
            totalIdleSessions += w.cachedSessions.size();
            for (const auto& cs : w.cachedSessions) {
                if (cs.locked) ++healthLockedSessions;
            }
        }
        value["prefix_cache"]["enabled"] = options.reuseSessions;
        value["prefix_cache"]["capacity"] = options.reuseSessions ? options.TotalSessionCapacity() : 0u;
        value["prefix_cache"]["idle_sessions"] = Json::UInt64(totalIdleSessions);
        value["prefix_cache"]["locked_sessions"] = Json::UInt64(healthLockedSessions);
        value["prefix_cache"]["hits"] = Json::UInt64(prefixHits);
        value["prefix_cache"]["reused_tokens"] = Json::UInt64(cachedPromptTokens);
        if (hasLlmClients) {
            Json::Value dpArr(Json::arrayValue);
            for (size_t i = 0; i < snapWorkers.size(); ++i) {
                const auto& sw = snapWorkers[i];
                Json::Value wj(Json::objectValue);
                wj["index"] = Json::UInt64(sw.index);
                wj["role"] = WorkerRoleName(sw.role);
                wj["device_selector"] = sw.deviceSelector;
                wj["status"] = std::string(wire::to_string(sw.ipc.status));
                wj["epoch"] = sw.ipc.epoch;
                if (!sw.ipc.error.empty()) wj["error"] = sw.ipc.error;
                wj["outstanding_requests"] = Json::UInt64(sw.ipc.outstandingRequests);
                wj["max_sessions"] = sw.maxSessions;
                if (i < workers.size()) {
                    wj["active_requests"] = Json::UInt64(workers[i].activeSlots);
                    wj["cached_sessions"] = Json::UInt64(workers[i].cachedSessions.size());
                    wj["prefix_hits"] = Json::UInt64(workers[i].prefixHits);
                    wj["reused_tokens"] = Json::UInt64(workers[i].cachedPromptTokens);
                    wj["total_served"] = Json::UInt64(workers[i].totalServed);
                    wj["total_failed"] = Json::UInt64(workers[i].totalFailed);
                }
                dpArr.append(std::move(wj));
            }
            value["dp_workers"] = std::move(dpArr);
        }
        if (hasLlmClients && snapWorkers.front().model && snapWorkers.front().model->Info().memory) {
            const auto& memory = *snapWorkers.front().model->Info().memory;
            uint64_t totalResidentAtLoad = 0;
            for (const auto& sw : snapWorkers) {
                if (sw.model && sw.model->Info().memory) {
                    totalResidentAtLoad += sw.model->Info().memory->residentDeviceBytes;
                }
            }
            auto& budget = value["memory"];
            budget["max_device_bytes"] = Json::UInt64(memory.limits.maxDeviceBytes);
            budget["max_pinned_host_bytes"] = Json::UInt64(memory.limits.maxPinnedHostBytes);
            budget["max_session_host_bytes"] = Json::UInt64(memory.limits.maxSessionHostBytes);
            budget["model_resident_device_bytes_at_load"] = Json::UInt64(totalResidentAtLoad);
            budget["session_host_reservation_bytes"] = Json::UInt64(memory.sessionHostReservationBytes);
            budget["session_device_reservation_bytes"] = Json::UInt64(snapWorkers.front().model->Info().sessionReservationBytes);
        }
        if (options.memorySampleInterval != 0ms && hasLlmClients) {
            auto& sample = value["runtime_memory"];
            sample["interval_ms"] = Json::Int64(options.memorySampleInterval.count());
            sample["epoch"] = llmEpoch;
            sample["samples"] = Json::UInt64(memorySamples);
            sample["busy_samples"] = Json::UInt64(memoryBusySamples);
            sample["failures"] = Json::UInt64(memoryFailures);
            sample["sampling_stopped"] = memorySamplingStopped;
            sample["state"] = memoryError ? "error" : memoryInfo ? std::string(wire::to_string(memoryInfo->state)) : "pending";
            sample["error"] = memoryError ? Json::Value(memoryError) : Json::Value();
            sample["age_ms"] = memorySamples ? Json::Value(Json::Int64(
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - memoryObservedAt).count())) : Json::Value();
            sample["memory"] = Json::Value();
            if (memoryInfo && memoryInfo->usage) {
                const auto& usage = *memoryInfo->usage;
                auto& data = sample["memory"];
                data["device_bytes"] = Json::UInt64(usage.deviceBytes);
                data["peak_device_bytes"] = Json::UInt64(usage.peakDeviceBytes);
                data["pinned_host_bytes"] = Json::UInt64(usage.pinnedHostBytes);
                data["peak_pinned_host_bytes"] = Json::UInt64(usage.peakPinnedHostBytes);
                data["device_allocations"] = Json::UInt64(usage.deviceAllocations);
                data["pinned_host_allocations"] = Json::UInt64(usage.pinnedHostAllocations);
                data["device_limit_bytes"] = Json::UInt64(usage.deviceLimitBytes);
                data["pinned_host_limit_bytes"] = Json::UInt64(usage.pinnedHostLimitBytes);
            }
        }
        Json::Value mediaReport = mediaJobs.ToJson();
        const uint64_t mediaActive = mediaReport["active_requests"].asUInt64();
        value["active_requests"] = Json::UInt64(active.size());
        value["active_requests_total"] = Json::UInt64(active.size() + mediaActive);
        value["media"] = std::move(mediaReport);
        value["active_requests_detail"] = Json::Value(Json::arrayValue);
        for (const auto& entry : active) {
            Json::Value detail(Json::objectValue);
            detail["id"] = entry.second.record.id;
            detail["status"] = entry.second.record.status;
            if (entry.second.record.workerIndex) {
                detail["worker_index"] = Json::UInt64(*entry.second.record.workerIndex);
            }
            detail["cached_prompt_tokens"] = Json::UInt64(entry.second.record.cachedPromptTokens);
            const uint64_t reqPeakPending = entry.second.run
                ? std::max(entry.second.record.peakPending, entry.second.run->PeakPendingBytes())
                : entry.second.record.peakPending;
            const uint64_t reqPauses = entry.second.run
                ? std::max(entry.second.record.pauses, entry.second.run->PauseCount())
                : entry.second.record.pauses;
            detail["peak_pending_bytes"] = Json::UInt64(reqPeakPending);
            detail["pause_ticks"] = Json::UInt64(reqPauses);
            value["active_requests_detail"].append(std::move(detail));
        }
        auto& counters = value["counters"];
        counters["admitted"] = Json::UInt64(admitted); counters["rejected"] = Json::UInt64(rejected);
        counters["completed"] = Json::UInt64(completed); counters["failed"] = Json::UInt64(failed);
        counters["cancelled"] = Json::UInt64(cancelled);
        counters["disconnect_cancellations"] = Json::UInt64(disconnectCancellations);
        counters["slow_client_cancellations"] = Json::UInt64(slowCancellations);
        auto& transport = value["transport"];
        transport["stream_limit_bytes"] = Json::UInt64(options.streamBufferBytes);
        transport["frame_limit_bytes"] = Json::UInt64(MaxFrameBytes);
        transport["peak_pending_bytes"] = Json::UInt64(peakPending.load(std::memory_order_relaxed));
        transport["peak_handoff_bytes"] = Json::UInt64(peakHandoff.load(std::memory_order_relaxed));
        transport["pause_ticks"] = Json::UInt64(pauseTicks.load(std::memory_order_relaxed));
        auto& ipc = value["ipc"];
        ipc["status"] = (hasLlmClients || snapDiffusion) ? std::string(wire::to_string(llmStatus)) : std::string("disabled");
        ipc["epoch"] = llmEpoch;
        if (!llmError.empty()) ipc["error"] = llmError;
        ipc["outstanding_requests"] = Json::UInt64(llmOutstanding);
        ipc["pending_commands"] = Json::UInt64(llmPending);
        auto& sockets = value["connections"];
        sockets["active"] = Json::UInt64(connections.size()); sockets["accepted"] = Json::UInt64(connectionsAccepted);
        sockets["closed"] = Json::UInt64(connectionsClosed); sockets["reused_rejected"] = Json::UInt64(reusedRejected);
        sockets["socket_option_callbacks"] = Json::UInt64(socketOptionCallbacks);
        sockets["socket_option_failures"] = Json::UInt64(socketOptionFailures);
        sockets["min_send_buffer"] = minSendBuffer; sockets["max_send_buffer"] = maxSendBuffer;
        value["recent_requests"] = Json::Value(Json::arrayValue);
        for (const auto& record : recent) value["recent_requests"].append(record.ToJson());
        value["shutdown"]["graceful"] = shutdownGraceful;
        value["shutdown"]["idle"] = shutdownIdle;
        return value;
    }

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
        std::vector<Record> recentReversed;
        std::optional<ServerLogEntry> latestLog;
    };

    TelemetrySnapshot CaptureTelemetrySnapshot(
        bool isReady,
        std::optional<ServerLogEntry> latestLog,
        const std::vector<host::InferenceClientSnapshot>& workerIpcSnaps) const {
        TelemetrySnapshot snap;
        snap.isReady = isReady;
        snap.latestLog = std::move(latestLog);
        snap.lastDecodeSnap = lastDecodeTokPerS.load(std::memory_order_relaxed);
        snap.totalTokensGenerated = totalTokensGenerated.load(std::memory_order_relaxed);
        snap.pdRouted = pdRoutedRequests.load();
        snap.pdBypassed = pdBypassedRequests.load();
        snap.pdFallback = pdFallbackRequests.load();
        snap.pdLastTransferBytes = pdLastTransferBytes.load();
        snap.pdLastTransferMs = static_cast<double>(pdLastTransferUs.load()) / 1000.0;

        // Hold service->mutex strictly while copying plain C++ state; all JSON
        // construction happens after the lock is released.
        std::lock_guard<std::mutex> lock(mutex);
        const auto now = Clock::now();
        snap.timestampMs = NowUnixMs();
        snap.uptimeS = std::chrono::duration_cast<std::chrono::seconds>(now - serviceStartedAt).count();
        snap.initFailed = initFailed;
        snap.initStage = initStage;
        snap.initDetail = initDetail;

        snap.modelId = options.modelId;
        snap.backend = options.backend;
        snap.kvType = options.kvType;
        snap.maxContextTokens = chat.maxContextTokens;
        snap.maxNewTokens = chat.maxNewTokens;
        snap.totalMaxSessions = options.TotalMaxSessions();
        snap.perWorkerSessions = options.maxSessions;
        snap.totalSlotCap = options.TotalSessionCapacity();
        snap.workerCount = workers.size();
        snap.dpSize = workers.empty() ? options.WorkerCount() : workers.size();
        const auto ppInfo = detail::ReadPpTopologyEnv(options.env);
        snap.ppEnabled = ppInfo.Enabled();
        if (snap.ppEnabled) {
            snap.ppDevices = ppInfo.devices;
            snap.ppDeviceLuids = BuildPpDeviceLuidStringsLocked(ppInfo.devices);
            snap.ppStageLayers = ppInfo.stageLayers;
        }
        snap.pdMode = options.IsPdMode();
        if (snap.pdMode) {
            snap.prefillWorkers = options.pdPrefillDeviceSelectors.size();
            snap.decodeWorkers = options.pdDecodeDeviceSelectors.size();
            snap.pdMinPrefillTokens = options.pdMinPrefillTokens;
            for (size_t wi = 0; wi < workers.size(); ++wi) {
                if (wi < workerIpcSnaps.size() && workerIpcSnaps[wi].status == wire::DomainStatus::Ready) {
                    if (workers[wi].role == WorkerRole::Prefill) ++snap.healthyPrefillWorkers;
                    if (workers[wi].role == WorkerRole::Decode) ++snap.healthyDecodeWorkers;
                }
            }
        }
        snap.maxDecodeBatchSize = options.maxDecodeBatchSize;
        snap.prefillChunkSize = chat.prefillChunkSize;
        snap.host = options.host;
        snap.port = options.port;
        snap.reuseSessions = options.reuseSessions;

        snap.lastPrefillTokPerS = lastPrefillTokPerS;
        snap.lastTtftMs = lastTtftMs;
        snap.lastPromptTokens = lastPromptTokens;
        snap.lastCachedTokens = lastCachedTokens;
        snap.totalRequestsServed = completed + failed;
        snap.prefixHits = prefixHits;
        snap.cachedPromptTokens = cachedPromptTokens;

        snap.activeSlots.reserve(active.size());
        for (const auto& entry : active) {
            const auto& rec = entry.second.record;
            const auto& run = entry.second.run;
            if (rec.status != "running") continue;
            TelemetryActiveSnap a;
            a.workerIndex = rec.workerIndex;
            a.hasFirstToken = rec.hasFirstToken;
            a.requestId = rec.id;
            a.sessionId = rec.sessionId;
            a.sessionLocked = rec.sessionLocked;
            a.liveTokens = run ? std::max(rec.liveTokens, run->LiveTokens()) : rec.liveTokens;
            a.maxNewTokens = rec.maxNewTokens;
            a.promptTokens = rec.promptTokens;
            a.cachedPromptTokens = rec.cachedPromptTokens;
            if (rec.hasFirstToken && run) {
                const int64_t lastNs = run->LastTokenAtNs();
                if (lastNs > 0 && (now - Clock::time_point(Clock::duration(lastNs))) < 2500ms) {
                    a.liveDecodeTps = run->LiveDecodeTokPerS();
                }
            }
            a.prefillTokPerS = rec.prefillTokPerS;
            a.ttftMs = rec.ttftMs;
            a.elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - rec.startedAt).count();
            snap.activeSlots.push_back(std::move(a));
        }

        snap.workers.reserve(workers.size());
        for (size_t wi = 0; wi < workers.size(); ++wi) {
            const auto& w = workers[wi];
            snap.totalIdleCached += w.cachedSessions.size();
            for (const auto& cs : w.cachedSessions) {
                TelemetryCachedSlotSnap c;
                c.workerIndex = wi;
                c.sessionId = cs.session ? EncodePublicSessionIdLocked(wi, cs.session->Info().sessionId) : 0;
                c.locked = cs.locked;
                c.ctxUsed = static_cast<uint64_t>(cs.tokens.size());
                snap.cachedSlots.push_back(c);
            }
            double wLiveTps = 0.0;
            for (const auto& a : snap.activeSlots) {
                if (a.workerIndex && *a.workerIndex == wi && a.hasFirstToken) {
                    wLiveTps += a.liveDecodeTps;
                }
            }
            uint64_t wUsmBytes = 0;
            if (w.memoryInfo && w.memoryInfo->usage) {
                wUsmBytes = w.memoryInfo->usage->deviceBytes;
            } else if (w.model && w.model->Info().memory) {
                wUsmBytes = w.model->Info().memory->residentDeviceBytes;
            }
            TelemetryWorkerSnap ws;
            ws.index = wi;
            ws.role = w.role;
            ws.deviceSelector = w.deviceSelector;
            const auto wLuidIt = engineTelemetry.workerSourceToLuid.find(w.logSource);
            if (wLuidIt != engineTelemetry.workerSourceToLuid.end()) {
                ws.deviceLuid = wLuidIt->second;
            } else {
                ws.deviceLuid = ResolveLuidForSelectorLocked(w.deviceSelector);
            }
            ws.status = wi < workerIpcSnaps.size()
                ? std::string(wire::to_string(workerIpcSnaps[wi].status))
                : std::string("unknown");
            ws.activeRequests = w.activeSlots;
            ws.maxSessions = w.maxSessions;
            ws.cachedSessions = w.cachedSessions.size();
            ws.prefixHits = w.prefixHits;
            ws.reusedTokens = w.cachedPromptTokens;
            ws.totalServed = w.totalServed;
            ws.totalFailed = w.totalFailed;
            ws.liveDecodeTokPerS = wLiveTps;
            ws.usmDeviceBytes = wUsmBytes;
            snap.workers.push_back(std::move(ws));
        }

        snap.latestHardware = latestHardware;
        snap.effectiveL0LuidOrder = BuildEffectiveL0LuidOrderLocked();
        snap.hasUserTelemetryGpuOverride = HasUserTelemetryGpuOverride();
        if (memoryInfo && memoryInfo->usage) {
            snap.usmDevice = memoryInfo->usage->deviceBytes;
        } else {
            for (const auto& w : workers) {
                if (w.model && w.model->Info().memory) {
                    snap.usmDevice += w.model->Info().memory->residentDeviceBytes;
                }
            }
        }
        snap.configuredCpuThreads = configuredCpuThreads;
        snap.engineTelemetry = engineTelemetry;

        snap.history.assign(telemetryHistory.begin(), telemetryHistory.end());
        snap.recentReversed.reserve(recent.size());
        for (auto it = recent.rbegin(); it != recent.rend(); ++it) {
            snap.recentReversed.push_back(*it);
        }
        return snap;
    }

    static Json::Value SerializeTelemetrySnapshot(const TelemetrySnapshot& snap) {
        Json::Value root(Json::objectValue);
        root["timestamp_ms"] = Json::Int64(snap.timestampMs);
        root["uptime_s"] = Json::Int64(snap.uptimeS);

        auto& mdl = root["model"];
        mdl["id"] = snap.modelId;
        mdl["backend"] = snap.backend;
        mdl["kv_type"] = snap.kvType;
        mdl["context_tokens"] = snap.maxContextTokens;
        mdl["max_sessions"] = snap.totalMaxSessions;
        mdl["per_worker_sessions"] = snap.perWorkerSessions;
        mdl["dp_size"] = Json::UInt64(snap.dpSize);
        mdl["pp_mode"] = snap.ppEnabled;
        if (snap.ppEnabled) {
            mdl["pp_stages"] = Json::UInt64(snap.ppDevices.size());
            Json::Value ppArr(Json::arrayValue);
            for (const auto& dev : snap.ppDevices) ppArr.append(dev);
            mdl["pp_devices"] = std::move(ppArr);
            Json::Value ppLuidArr(Json::arrayValue);
            for (const auto& luid : snap.ppDeviceLuids) ppLuidArr.append(luid);
            mdl["pp_device_luids"] = std::move(ppLuidArr);
            if (!snap.ppStageLayers.empty()) mdl["pp_stage_layers"] = snap.ppStageLayers;
        }
        mdl["pd_mode"] = snap.pdMode;
        if (snap.pdMode) {
            mdl["prefill_workers"] = Json::UInt64(snap.prefillWorkers);
            mdl["decode_workers"] = Json::UInt64(snap.decodeWorkers);
            mdl["healthy_prefill_workers"] = Json::UInt64(snap.healthyPrefillWorkers);
            mdl["healthy_decode_workers"] = Json::UInt64(snap.healthyDecodeWorkers);
            mdl["pd_min_prefill_tokens"] = Json::UInt64(snap.pdMinPrefillTokens);
            mdl["pd_routed_requests"] = Json::UInt64(snap.pdRouted);
            mdl["pd_bypassed_requests"] = Json::UInt64(snap.pdBypassed);
            mdl["pd_fallback_requests"] = Json::UInt64(snap.pdFallback);
            mdl["pd_last_transfer_bytes"] = Json::UInt64(snap.pdLastTransferBytes);
            mdl["pd_last_transfer_ms"] = snap.pdLastTransferMs;
        }
        mdl["max_decode_batch_size"] = snap.maxDecodeBatchSize;
        mdl["prefill_chunk_size"] = snap.prefillChunkSize;
        mdl["host"] = snap.host;
        mdl["port"] = Json::UInt(snap.port);

        uint64_t activeRunning = 0;
        uint64_t activeTokens = 0;
        uint64_t activePrompt = 0;
        uint64_t activeCached = 0;
        uint64_t activeMaxNew = 0;
        double liveDecodeTps = 0.0;
        double activePrefillTps = 0.0;
        bool anyReading = false;
        bool anyGenerating = false;
        uint64_t maxContextUsed = 0;
        uint64_t lockedSessions = 0;

        Json::Value slotsArr(Json::arrayValue);
        uint32_t slotNum = 1;
        for (const auto& a : snap.activeSlots) {
            ++activeRunning;
            if (a.hasFirstToken) anyGenerating = true;
            else anyReading = true;
            activeTokens += a.liveTokens;
            activePrompt += a.promptTokens;
            activeCached += a.cachedPromptTokens;
            activeMaxNew += a.maxNewTokens;
            liveDecodeTps += a.liveDecodeTps;
            if (a.prefillTokPerS > 0.0) activePrefillTps = a.prefillTokPerS;
            const uint64_t ctxUsed = a.promptTokens + a.liveTokens;
            maxContextUsed = std::max(maxContextUsed, ctxUsed);

            Json::Value s(Json::objectValue);
            if (a.sessionLocked) ++lockedSessions;
            s["slot"] = Json::UInt(slotNum++);
            if (a.workerIndex) s["worker_index"] = Json::UInt64(*a.workerIndex);
            s["state"] = a.hasFirstToken ? "generating" : "reading";
            s["request_id"] = a.requestId;
            s["session_id"] = Json::UInt64(a.sessionId);
            s["locked"] = a.sessionLocked;
            s["mode"] = "chat";
            s["live_tok_per_s"] = a.liveDecodeTps;
            s["last_tok_per_s"] = a.hasFirstToken ? a.liveDecodeTps : snap.lastDecodeSnap;
            s["output_tokens"] = Json::UInt64(a.liveTokens);
            s["max_new_tokens"] = Json::UInt64(a.maxNewTokens);
            s["prompt_tokens"] = Json::UInt64(a.promptTokens);
            s["cached_tokens"] = Json::UInt64(a.cachedPromptTokens);
            s["context_used"] = Json::UInt64(ctxUsed);
            s["context_capacity"] = snap.maxContextTokens;
            s["cache_hit_pct"] = a.promptTokens > 0
                ? (100.0 * static_cast<double>(a.cachedPromptTokens) / static_cast<double>(a.promptTokens))
                : 0.0;
            s["prefill_tok_per_s"] = a.prefillTokPerS;
            s["ttft_ms"] = a.ttftMs;
            s["elapsed_ms"] = Json::Int64(a.elapsedMs);
            slotsArr.append(std::move(s));
        }

        for (const auto& cs : snap.cachedSlots) {
            if (slotNum > snap.totalSlotCap) break;
            maxContextUsed = std::max(maxContextUsed, cs.ctxUsed);
            Json::Value s(Json::objectValue);
            if (cs.locked) ++lockedSessions;
            s["slot"] = Json::UInt(slotNum++);
            if (snap.workerCount > 1) s["worker_index"] = Json::UInt64(cs.workerIndex);
            s["state"] = "idle";
            s["request_id"] = "";
            s["session_id"] = Json::UInt64(cs.sessionId);
            s["locked"] = cs.locked;
            s["mode"] = "cached";
            s["live_tok_per_s"] = 0.0;
            s["last_tok_per_s"] = snap.lastDecodeSnap;
            s["output_tokens"] = Json::UInt64(0);
            s["max_new_tokens"] = Json::UInt64(snap.maxNewTokens);
            s["prompt_tokens"] = Json::UInt64(cs.ctxUsed);
            s["cached_tokens"] = Json::UInt64(cs.ctxUsed);
            s["context_used"] = Json::UInt64(cs.ctxUsed);
            s["context_capacity"] = snap.maxContextTokens;
            s["cache_hit_pct"] = cs.ctxUsed > 0 ? 100.0 : 0.0;
            s["prefill_tok_per_s"] = snap.lastPrefillTokPerS;
            s["ttft_ms"] = snap.lastTtftMs;
            s["elapsed_ms"] = Json::Int64(0);
            slotsArr.append(std::move(s));
        }
        while (slotNum <= snap.totalSlotCap) {
            Json::Value s(Json::objectValue);
            s["slot"] = Json::UInt(slotNum++);
            s["state"] = "idle";
            s["request_id"] = "";
            s["session_id"] = Json::UInt64(0);
            s["locked"] = false;
            s["mode"] = "idle";
            s["live_tok_per_s"] = 0.0;
            s["last_tok_per_s"] = 0.0;
            s["output_tokens"] = Json::UInt64(0);
            s["max_new_tokens"] = Json::UInt64(snap.maxNewTokens);
            s["prompt_tokens"] = Json::UInt64(0);
            s["cached_tokens"] = Json::UInt64(0);
            s["context_used"] = Json::UInt64(0);
            s["context_capacity"] = snap.maxContextTokens;
            s["cache_hit_pct"] = 0.0;
            s["prefill_tok_per_s"] = 0.0;
            s["ttft_ms"] = 0.0;
            s["elapsed_ms"] = Json::Int64(0);
            slotsArr.append(std::move(s));
        }

        std::string modelState = "idle";
        std::string phase = "idle";
        if (snap.initFailed) {
            modelState = "error";
        } else if (!snap.isReady) {
            modelState = "initializing";
            phase = snap.initStage;
        } else if (anyGenerating) {
            modelState = "generating";
            phase = "generating";
        } else if (anyReading) {
            modelState = "reading";
            phase = "prefilling";
        }

        auto& st = root["state"];
        st["model_state"] = modelState;
        st["phase"] = phase;
        st["active_requests"] = Json::UInt64(activeRunning);
        st["queued_requests"] = Json::UInt64(0);
        st["active_tokens_generated"] = Json::UInt64(activeTokens);
        st["active_prompt_tokens"] = Json::UInt64(activePrompt);
        st["active_cached_tokens"] = Json::UInt64(activeCached);
        st["active_max_new_tokens"] = Json::UInt64(activeMaxNew);
        st["active_progress_pct"] = (activeMaxNew > 0 && activeTokens > 0)
            ? std::min(100.0, 100.0 * static_cast<double>(activeTokens) / static_cast<double>(activeMaxNew))
            : 0.0;
        st["error_message"] = snap.initFailed ? snap.initDetail : "";

        auto& spd = root["speed"];
        spd["decode_tok_per_s"] = liveDecodeTps;
        spd["last_decode_tok_per_s"] = snap.lastDecodeSnap;
        spd["prefill_tok_per_s"] = (activePrefillTps > 0.0) ? activePrefillTps : snap.lastPrefillTokPerS;
        spd["last_ttft_ms"] = snap.lastTtftMs;
        spd["last_prompt_tokens"] = Json::UInt64(snap.lastPromptTokens);
        spd["last_cached_tokens"] = Json::UInt64(snap.lastCachedTokens);
        spd["total_requests_served"] = Json::UInt64(snap.totalRequestsServed);
        spd["total_tokens_generated"] = Json::UInt64(snap.totalTokensGenerated);

        const HardwareSnapshot effectiveHardware = FilterAndOrderHardwareGpus(
            snap.latestHardware, snap.effectiveL0LuidOrder, snap.hasUserTelemetryGpuOverride);
        auto& hw = root["hardware"];
        hw["gpu_name"] = effectiveHardware.gpuName;
        hw["gpu_load_pct"] = effectiveHardware.gpuLoadPct ? Json::Value(*effectiveHardware.gpuLoadPct) : Json::Value();
        hw["vram_used_bytes"] = Json::UInt64(effectiveHardware.vramUsedBytes > 0 ? effectiveHardware.vramUsedBytes : snap.usmDevice);
        hw["vram_budget_bytes"] = Json::UInt64(effectiveHardware.vramBudgetBytes);
        hw["vram_total_bytes"] = Json::UInt64(effectiveHardware.vramTotalBytes);
        hw["usm_device_bytes"] = Json::UInt64(snap.usmDevice);
        hw["cpu_pct"] = effectiveHardware.cpuPct;
        hw["cpu_physical_cores"] = effectiveHardware.cpuPhysicalCores;
        hw["cpu_logical_cores"] = effectiveHardware.cpuLogicalCores;
        hw["cpu_configured_threads"] = snap.configuredCpuThreads;
        hw["ram_used_bytes"] = Json::UInt64(effectiveHardware.ramUsedBytes);
        hw["ram_total_bytes"] = Json::UInt64(effectiveHardware.ramTotalBytes);
        hw["ram_avail_bytes"] = Json::UInt64(effectiveHardware.ramAvailBytes);
        hw["disk_read_mb_s"] = effectiveHardware.diskReadMbS ? Json::Value(*effectiveHardware.diskReadMbS) : Json::Value();
        hw["disk_write_mb_s"] = effectiveHardware.diskWriteMbS ? Json::Value(*effectiveHardware.diskWriteMbS) : Json::Value();
        hw["gpu_count"] = Json::UInt64(effectiveHardware.gpus.size());
        Json::Value gpusArr(Json::arrayValue);
        for (const auto& gpu : effectiveHardware.gpus) {
            Json::Value gj(Json::objectValue);
            gj["index"] = Json::UInt(gpu.index);
            gj["name"] = gpu.name;
            gj["luid"] = gpu.luidText;
            gj["load_pct"] = gpu.loadPct ? Json::Value(*gpu.loadPct) : Json::Value();
            gj["vram_used_bytes"] = Json::UInt64(gpu.vramUsedBytes);
            gj["vram_budget_bytes"] = Json::UInt64(gpu.vramBudgetBytes);
            gj["vram_total_bytes"] = Json::UInt64(gpu.vramTotalBytes);
            gpusArr.append(std::move(gj));
        }
        hw["gpus"] = std::move(gpusArr);

        auto& eng = root["engine"];
        eng["is_moe"] = snap.engineTelemetry.isMoe;
        eng["experts_vram"] = Json::Int64(snap.engineTelemetry.expertsVram);
        eng["experts_ram"] = Json::Int64(snap.engineTelemetry.expertsRam);
        eng["experts_total"] = Json::Int64(snap.engineTelemetry.expertsTotal);
        eng["experts_ram_gib"] = snap.engineTelemetry.expertsRamGib;
        eng["vram_hit_rate"] = snap.engineTelemetry.vramHitRate ? Json::Value(*snap.engineTelemetry.vramHitRate) : Json::Value();
        eng["ple_host_ram"] = snap.engineTelemetry.pleHostRam;
        eng["ple_ram_gib"] = snap.engineTelemetry.pleRamGib;
        eng["mtp_enabled"] = snap.engineTelemetry.mtpEnabled;
        eng["mtp_width"] = snap.engineTelemetry.mtpWidth;
        eng["mtp_draft_slots"] = snap.engineTelemetry.mtpDraftSlots;
        eng["mtp_accept_rate"] = snap.engineTelemetry.mtpAcceptRate ? Json::Value(*snap.engineTelemetry.mtpAcceptRate) : Json::Value();
        eng["mtp_avg_window"] = snap.engineTelemetry.mtpAvgWindow ? Json::Value(*snap.engineTelemetry.mtpAvgWindow) : Json::Value();
        eng["dflash2_enabled"] = snap.engineTelemetry.dflash2Enabled;
        eng["dflash2_quant"] = snap.engineTelemetry.dflash2Quant;
        eng["dflash2_block_size"] = snap.engineTelemetry.dflash2BlockSize;
        eng["dflash2_codebooks_on_host"] = snap.engineTelemetry.dflash2CodebooksOnHost;
        eng["dflash2_draft_vram_mb"] = snap.engineTelemetry.dflash2DraftVramMb;
        eng["dflash2_session_kv_mb"] = snap.engineTelemetry.dflash2SessionKvMb;
        eng["layers"] = snap.engineTelemetry.layers;
        eng["linear_layers"] = snap.engineTelemetry.linearLayers;
        eng["prefix_cache_enabled"] = snap.reuseSessions;
        eng["prefix_cache_capacity"] = snap.reuseSessions ? snap.totalSlotCap : 0u;
        eng["prefix_cache_hits"] = Json::UInt64(snap.prefixHits);
        eng["prefix_cache_reused_tokens"] = Json::UInt64(snap.cachedPromptTokens);
        eng["prefix_cache_idle_sessions"] = Json::UInt64(snap.totalIdleCached);
        eng["prefix_cache_locked_sessions"] = Json::UInt64(lockedSessions);
        eng["context_used_tokens"] = Json::UInt64(maxContextUsed);
        eng["context_capacity_tokens"] = snap.maxContextTokens;

        root["slots"] = std::move(slotsArr);

        Json::Value workersArr(Json::arrayValue);
        for (const auto& ws : snap.workers) {
            Json::Value wj(Json::objectValue);
            wj["index"] = Json::UInt64(ws.index);
            wj["role"] = WorkerRoleName(ws.role);
            wj["device_selector"] = ws.deviceSelector;
            if (!ws.deviceLuid.empty()) wj["device_luid"] = ws.deviceLuid;
            wj["status"] = ws.status;
            wj["active_requests"] = Json::UInt64(ws.activeRequests);
            wj["max_sessions"] = ws.maxSessions;
            wj["cached_sessions"] = Json::UInt64(ws.cachedSessions);
            wj["prefix_hits"] = Json::UInt64(ws.prefixHits);
            wj["reused_tokens"] = Json::UInt64(ws.reusedTokens);
            wj["total_served"] = Json::UInt64(ws.totalServed);
            wj["total_failed"] = Json::UInt64(ws.totalFailed);
            wj["live_decode_tok_per_s"] = ws.liveDecodeTokPerS;
            wj["usm_device_bytes"] = Json::UInt64(ws.usmDeviceBytes);
            workersArr.append(std::move(wj));
        }
        root["workers"] = std::move(workersArr);

        auto& hist = root["history"];
        hist["interval_ms"] = 1000;
        Json::Value hDecode(Json::arrayValue), hPrefill(Json::arrayValue), hGpu(Json::arrayValue);
        Json::Value hVram(Json::arrayValue), hCpu(Json::arrayValue), hRam(Json::arrayValue);
        Json::Value hDiskR(Json::arrayValue), hDiskW(Json::arrayValue);
        for (const auto& pt : snap.history) {
            hDecode.append(pt.decodeTps);
            hPrefill.append(pt.prefillTps);
            hGpu.append(pt.gpuLoadPct ? Json::Value(*pt.gpuLoadPct) : Json::Value());
            hVram.append(pt.vramUsedGb);
            hCpu.append(pt.cpuPct);
            hRam.append(pt.ramUsedGb);
            hDiskR.append(pt.diskReadMbs ? Json::Value(*pt.diskReadMbs) : Json::Value());
            hDiskW.append(pt.diskWriteMbs ? Json::Value(*pt.diskWriteMbs) : Json::Value());
        }
        hist["decode_tps"] = std::move(hDecode);
        hist["prefill_tps"] = std::move(hPrefill);
        hist["gpu_load_pct"] = std::move(hGpu);
        hist["vram_used_gb"] = std::move(hVram);
        hist["cpu_pct"] = std::move(hCpu);
        hist["ram_used_gb"] = std::move(hRam);
        hist["disk_read_mbs"] = std::move(hDiskR);
        hist["disk_write_mbs"] = std::move(hDiskW);

        Json::Value recArr(Json::arrayValue);
        for (const auto& rec : snap.recentReversed) {
            recArr.append(rec.ToJson());
        }
        root["recent_requests"] = std::move(recArr);

        if (snap.latestLog) {
            auto& lg = root["latest_log"];
            lg["seq"] = Json::UInt64(snap.latestLog->seq);
            lg["timestamp"] = snap.latestLog->timestamp;
            lg["level"] = snap.latestLog->level;
            lg["source"] = snap.latestLog->source;
            lg["message"] = snap.latestLog->message;
        } else {
            root["latest_log"] = Json::Value();
        }
        return root;
    }

    Json::Value TelemetryReport() const {
        const bool isReady = ready.load();
        auto latestLog = DefaultServerLog().LatestEntry();
        const auto snapClients = SnapshotLlmClients();
        std::vector<host::InferenceClientSnapshot> workerIpcSnaps(snapClients.size());
        for (size_t i = 0; i < snapClients.size(); ++i) {
            if (snapClients[i]) workerIpcSnaps[i] = snapClients[i]->Snapshot();
            else workerIpcSnaps[i].status = wire::DomainStatus::Closed;
        }
        const TelemetrySnapshot snap = CaptureTelemetrySnapshot(isReady, std::move(latestLog), workerIpcSnaps);
        return SerializeTelemetrySnapshot(snap);
    }

    struct ModelListState {
        std::string llmId;
        std::string asrId;
        std::string alignId;
        std::string ttsId;
        std::string yoloId;
        Json::Value listJson;
    };

    ModelListState BuildModelListState() const {
        std::lock_guard<std::mutex> lock(mutex);
        ModelListState out;
        out.listJson["object"] = "list";
        out.listJson["data"] = Json::Value(Json::arrayValue);

        std::vector<std::string> usedIds;
        auto claimId = [&](std::string candidate, std::string_view suffix) -> std::string {
            if (!IsValidModelId(candidate)) {
                candidate = "model";
            }
            if (std::find(usedIds.begin(), usedIds.end(), candidate) != usedIds.end()) {
                std::string suffixed = candidate + "-" + std::string(suffix);
                if (suffixed.size() > 128) {
                    suffixed.resize(128);
                }
                candidate = std::move(suffixed);
            }
            usedIds.push_back(candidate);
            return candidate;
        };

        auto initModelEntry = [](const std::string& id, const std::string& backend,
                                 const char* modality, bool vision,
                                 const chat::ReasoningEffortCapabilities& re) {
            Json::Value item(Json::objectValue);
            item["id"] = id;
            item["object"] = "model";
            item["created"] = Json::Int64(0);
            item["owned_by"] = "aila";
            item["backend"] = backend;
            item["modality"] = modality;
            item["vision"] = vision;
            item["reasoning_effort_supported"] = re.supported;
            item["reasoning_effort_levels"] = Json::Value(Json::arrayValue);
            for (const auto& lvl : re.levels) {
                item["reasoning_effort_levels"].append(lvl);
            }
            item["default_reasoning_effort"] = re.default_level;
            return item;
        };

        const bool hasLlmLoaded = (!workers.empty() && workers.front().model != nullptr) || static_cast<bool>(diffusionWorker);
        const int mediaCount =
            (asrWorker ? 1 : 0) + (alignWorker ? 1 : 0) + (ttsWorker ? 1 : 0) + (yoloWorker ? 1 : 0);
        const bool singleMediaOnly = !hasLlmLoaded && mediaCount == 1;

        if (hasLlmLoaded) {
            out.llmId = claimId(options.modelId, "llm");
            auto item = initModelEntry(out.llmId, options.backend, "llm",
                                       chat.allowVision, chat.reasoningEffort);
            item["context_length"] = chat.maxContextTokens;
            item["max_completion_tokens"] = chat.maxNewTokens;
            out.listJson["data"].append(std::move(item));
        }

        const chat::ReasoningEffortCapabilities noReasoning;
        auto addMediaEntry = [&](const std::shared_ptr<MediaWorkerClient>& worker,
                                 const char* backendName,
                                 const char* modalityName,
                                 std::optional<uint32_t> maxSeq,
                                 std::string& idOut) {
            if (!worker) return;
            std::string rawId = singleMediaOnly
                ? options.modelId
                : DeriveDefaultModelId(worker->ModelDirectory(), backendName);
            idOut = claimId(std::move(rawId), modalityName);
            auto item = initModelEntry(idOut, backendName, modalityName, false, noReasoning);
            if (maxSeq) {
                item["context_length"] = *maxSeq;
            }
            out.listJson["data"].append(std::move(item));
        };

        addMediaEntry(asrWorker, "qwen3_asr", "asr", options.asrMaxSeq, out.asrId);
        addMediaEntry(alignWorker, "qwen3_forced_aligner", "align", options.alignMaxSeq, out.alignId);
        addMediaEntry(ttsWorker, ttsWorker ? ttsWorker->TtsBackendName() : "qwen3_tts", "tts", options.ttsMaxSeq, out.ttsId);
        addMediaEntry(yoloWorker, "yolo26", "vision", std::nullopt, out.yoloId);
        return out;
    }

    Json::Value BuildModelsJson() const {
        return BuildModelListState().listJson;
    }

    std::string MediaModelId(std::string_view modality) const {
        const auto state = BuildModelListState();
        if (modality == "asr") return state.asrId.empty() ? std::string("qwen3-asr") : state.asrId;
        if (modality == "align") return state.alignId.empty() ? std::string("qwen3-forced-aligner") : state.alignId;
        if (modality == "tts") return state.ttsId.empty() ? std::string("qwen3-tts") : state.ttsId;
        if (modality == "yolo") return state.yoloId.empty() ? std::string("yolo26") : state.yoloId;
        return state.llmId;
    }

    Json::Value BuildReadyEventJson() const {
        std::shared_ptr<host::InferenceClient> snapClient;
        std::shared_ptr<host::InferenceModel> snapModel;
        std::shared_ptr<MediaWorkerClient> snapDiffusion;
        std::shared_ptr<MediaWorkerClient> snapAsr;
        std::shared_ptr<MediaWorkerClient> snapAlign;
        std::shared_ptr<MediaWorkerClient> snapTts;
        std::shared_ptr<MediaWorkerClient> snapYolo;
        ServerOptions snapOptions;
        ChatSettings snapChat;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!workers.empty()) {
                snapClient = workers.front().client;
                snapModel = workers.front().model;
            }
            snapDiffusion = diffusionWorker;
            snapAsr = asrWorker;
            snapAlign = alignWorker;
            snapTts = ttsWorker;
            snapYolo = yoloWorker;
            snapOptions = options;
            snapChat = chat;
        }
        Json::Value event(Json::objectValue);
        event["event"] = "ready";
        event["address"] = snapOptions.host;
        event["port"] = snapOptions.port;
        event["model"] = snapOptions.modelId;
        event["backend"] = snapOptions.backend;
        event["kv_type"] = snapOptions.kvType;
        event["context_tokens"] = snapChat.maxContextTokens;
        event["max_new_tokens"] = snapChat.maxNewTokens;
        event["max_sessions"] = snapOptions.TotalMaxSessions();
        event["per_worker_sessions"] = snapOptions.maxSessions;
        event["dp_size"] = Json::UInt64(snapOptions.WorkerCount());
        event["max_decode_batch_size"] = snapOptions.maxDecodeBatchSize;
        event["worker_build_id"] = snapOptions.expectedBuildId;
        event["epoch"] = snapClient ? snapClient->Snapshot().epoch
            : snapDiffusion ? "diffusion-v1" : "media-only";
        event["modalities"]["llm"] = static_cast<bool>(snapModel) || static_cast<bool>(snapDiffusion);
        event["modalities"]["vision"] = snapChat.allowVision;
        event["modalities"]["asr"] = static_cast<bool>(snapAsr);
        event["modalities"]["align"] = static_cast<bool>(snapAlign);
        event["modalities"]["tts"] = static_cast<bool>(snapTts);
        event["modalities"]["yolo"] = static_cast<bool>(snapYolo);
        event["reasoning_effort_supported"] = snapChat.reasoningEffort.supported;
        event["reasoning_effort_levels"] = Json::Value(Json::arrayValue);
        for (const auto& lvl : snapChat.reasoningEffort.levels) {
            event["reasoning_effort_levels"].append(lvl);
        }
        event["default_reasoning_effort"] = snapChat.reasoningEffort.default_level;
        return event;
    }

    ServerOptions options;
    ChatSettings chat;
    std::vector<LlmWorkerInstance> workers;
    std::shared_ptr<const Tokenizer> tokenizer;
    std::shared_ptr<MediaWorkerClient> diffusionWorker;
    std::shared_ptr<MediaWorkerClient> asrWorker;
    std::shared_ptr<MediaWorkerClient> alignWorker;
    std::shared_ptr<MediaWorkerClient> ttsWorker;
    std::shared_ptr<MediaWorkerClient> yoloWorker;
    PlannedModalities plannedModalities;
    std::atomic<bool> stopping{false};
    std::atomic<bool> ready{false};
    std::atomic<bool> initDone{false};
    std::atomic<bool> restartRequested{false};
    std::atomic<bool> restartInitiated{false};
    std::string initStage = "starting";
    std::string initDetail;
    bool initFailed = false;

    bool PostMediaJob(std::function<void()> job) {
        return mediaPool.Post(std::move(job));
    }

    aila::server::MediaJobTracker mediaJobs;

private:
    struct Connection { std::weak_ptr<trantor::TcpConnection> connection; std::weak_ptr<RequestRun> run; uint64_t requests; };
    struct Active { std::shared_ptr<RequestRun> run; Record record; };
    JobPool pool;
    JobPool mediaPool;
    mutable std::mutex mutex;
    std::condition_variable idle;
    std::map<const trantor::TcpConnection*, Connection> connections;
    std::map<const RequestRun*, Active> active;
    std::deque<Record> recent;
    size_t rrCursor = 0;
    uint64_t cacheLruSeq = 0;
    std::atomic<uint64_t> pdTransferSeq{0};
    std::atomic<uint64_t> pdRoutedRequests{0};
    std::atomic<uint64_t> pdBypassedRequests{0};
    std::atomic<uint64_t> pdFallbackRequests{0};
    std::atomic<uint64_t> pdLastTransferBytes{0};
    std::atomic<uint64_t> pdLastTransferUs{0};
    std::mutex pdReleaseMutex;
    std::condition_variable pdReleaseCv;
    std::deque<PdReleaseJob> pdReleaseQueue;
    std::unordered_map<size_t, size_t> pdPendingReleaseByWorker;
    std::thread pdReleaseThread;
    bool pdReleaseStop = false;
    std::unordered_map<std::string, uint32_t> visionTokenCountCache;
    std::deque<std::string> visionTokenCountOrder;
    uint64_t prefixHits = 0, cachedPromptTokens = 0;
    std::atomic<uint64_t> nextId{0};
    uint64_t admitted = 0, rejected = 0, completed = 0, failed = 0, cancelled = 0;
    uint64_t disconnectCancellations = 0, slowCancellations = 0;
    std::atomic<uint64_t> peakPending{0}, peakHandoff{0}, pauseTicks{0};
    std::atomic<size_t> cachedStreamBufferBytes{524288};
    std::atomic<int64_t> cachedStreamStallTimeoutMs{30000};
    uint64_t connectionsAccepted = 0, connectionsClosed = 0, reusedRejected = 0;
    uint64_t socketOptionCallbacks = 0, socketOptionFailures = 0;
    int minSendBuffer = 0, maxSendBuffer = 0;
    bool shutdownGraceful = false, shutdownIdle = false;
    // The HTTP loop holds mutex only while copying CPU state, never during RPC.
    std::thread memoryThread;
    std::condition_variable memoryChanged;
    bool memoryStopRequested = false, memorySamplingStopped = true;
    std::optional<wire::RuntimeMemoryInfo> memoryInfo;
    Clock::time_point memoryObservedAt{};
    const char* memoryError = nullptr;
    uint64_t memorySamples = 0, memoryBusySamples = 0, memoryFailures = 0;
    uint32_t maxNewTokensCeiling = 1024;
    PersistentServerConfig savedConfig;
    bool persistentLoaded = false;
    bool restartPending = false;
    Clock::time_point serviceStartedAt{};
    std::thread telemetryThread;
    std::condition_variable telemetryChanged;
    bool telemetryStopRequested = false, telemetrySamplingStopped = true;
    HardwareSnapshot latestHardware;
    EngineTelemetryState engineTelemetry;
    std::deque<TelemetryHistoryPoint> telemetryHistory;
    int configuredCpuThreads = 0;
    std::atomic<uint64_t> totalTokensGenerated{0};
    uint64_t lastPromptTokens = 0, lastCachedTokens = 0;
    std::atomic<double> lastDecodeTokPerS{0.0};
    double lastPrefillTokPerS = 0.0, lastTtftMs = 0.0;
    double pendingPrefillPeakTps = 0.0;
};

RequestRun::RequestRun(std::shared_ptr<Service> service, const trantor::TcpConnectionPtr& connection,
                       Reply reply, std::string body, ChatIdentity identity, bool textCompletion)
    : owner(service), connection(connection), key(connection.get()), loop(connection->getLoop()),
      reply(std::move(reply)), body(std::move(body)), identity(std::move(identity)),
      isTextCompletion(textCompletion),
      idleTimeout(service->SnapshotRequestTimeout()) {
    TouchActivity();
}

void RequestRun::TouchActivity() noexcept {
    if (!HasTimeout()) return;
    deadlineNs.store((Clock::now() + idleTimeout).time_since_epoch().count(), std::memory_order_release);
}

std::chrono::milliseconds RequestRun::RemainingBudget() const noexcept {
    constexpr std::chrono::milliseconds kUnlimitedRpcBudget = std::chrono::hours(24);
    if (!HasTimeout()) return kUnlimitedRpcBudget;
    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(Deadline() - Clock::now());
    return std::max(1ms, remaining);
}

void RequestRun::MarkTimedOut() {
    if (!timedOut.exchange(true)) {
        changed.notify_all();
        loop->runInLoop([self = shared_from_this()] { self->ArmTimeoutGraceOnLoop(); });
    }
}

bool RequestRun::Alive() {
    if (HasTimeout() && !cancelled.load() && !timedOut.load() && Clock::now() >= Deadline()) {
        MarkTimedOut();
    }
    return !cancelled.load() && !ioFailed.load() && !timedOut.load();
}

void RequestRun::ArmDeadline() {
    if (!HasTimeout()) return;
    loop->runInLoop([self = shared_from_this()] { self->ScheduleDeadlineCheck(); });
}

void RequestRun::ScheduleDeadlineCheck() {
    loop->assertInLoopThread();
    if (!HasTimeout() || cancelled.load() || ioDone.load() || timedOut.load() || deliveryComplete.load()) return;
    const auto now = Clock::now();
    const auto target = Deadline();
    if (now >= target) {
        MarkTimedOut();
        return;
    }
    const double remaining = std::max(0.001, std::chrono::duration<double>(target - now).count());
    deadlineTimer = loop->runAfter(remaining, [weak = weak_from_this()] {
        if (auto run = weak.lock()) {
            run->deadlineTimer = trantor::InvalidTimerId;
            run->ScheduleDeadlineCheck();
        }
    });
}

void RequestRun::ArmTimeoutGraceOnLoop() {
    loop->assertInLoopThread();
    if (cancelled.load() || ioDone.load() || deliveryComplete.load()) return;
    if (deadlineTimer != trantor::InvalidTimerId) {
        loop->invalidateTimer(deadlineTimer);
        deadlineTimer = trantor::InvalidTimerId;
    }
    // Give Execute() a brief grace window to deliver an explicit HTTP 504 JSON
    // or SSE error + [DONE] frame before falling back to hard socket closure.
    auto service = owner.lock();
    const auto grace = service ? std::max(250ms, service->options.drainTimeout) : 2000ms;
    deadlineTimer = loop->runAfter(std::chrono::duration<double>(grace).count(), [weak = weak_from_this()] {
        if (auto run = weak.lock()) {
            run->deadlineTimer = trantor::InvalidTimerId;
            if (!run->deliveryComplete.load() && !run->ioDone.load()) {
                run->Cancel("request_timeout");
            }
        }
    });
}

std::string RequestRun::CancellationReason() const {
    std::lock_guard<std::mutex> lock(mutex);
    return cancellationReason.empty() ? "cancelled" : cancellationReason;
}

void RequestRun::Cancel(const std::string& reason) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!cancelled.load() && !deliveryComplete.load()) {
            cancellationReason = reason;
            cancelled.store(true);
        }
    }
    changed.notify_all();
    loop->runInLoop([self = shared_from_this()] { self->CloseOnLoop(true); });
}

void RequestRun::Disconnected() { Cancel("disconnect"); }

void RequestRun::JobFinished() {
    jobDone.store(true);
    if (auto service = owner.lock()) service->Retire(this);
}

void RequestRun::ObserveTransport(size_t pending, bool paused) noexcept {
    if (pending != std::numeric_limits<size_t>::max()) {
        Service::AtomicMax(peakPendingBytes, pending);
    }
    if (paused) {
        pauseCount.fetch_add(1, std::memory_order_relaxed);
    }
}

void RequestRun::RecordToken(Clock::time_point now, double& outLiveTps) {
    const uint64_t count = liveTokenCount.fetch_add(1, std::memory_order_relaxed) + 1;
    recentTokenTimes.push_back(now);
    const auto cutoff = now - 1200ms;
    while (recentTokenTimes.size() > 2 && recentTokenTimes.front() < cutoff) {
        recentTokenTimes.pop_front();
    }
    double tps = liveDecodeTps.load(std::memory_order_relaxed);
    if (recentTokenTimes.size() >= 2) {
        const double spanSec = std::chrono::duration<double>(
            recentTokenTimes.back() - recentTokenTimes.front()).count();
        if (spanSec > 0.01) {
            tps = static_cast<double>(recentTokenTimes.size() - 1) / spanSec;
        }
    } else if (firstTokenRecorded) {
        const double spanSec = std::chrono::duration<double>(now - firstTokenAt).count();
        if (spanSec > 0.01) {
            tps = static_cast<double>(count) / spanSec;
        }
    }
    outLiveTps = tps;
    liveDecodeTps.store(tps, std::memory_order_relaxed);
    lastTokenAtNs.store(now.time_since_epoch().count(), std::memory_order_release);
}

bool RequestRun::Offer(std::string frame, bool allowAfterTimeout) {
    if (allowAfterTimeout) {
        if (cancelled.load() || ioFailed.load()) return false;
    } else if (!Alive()) {
        return false;
    }
    if (frame.size() > MaxFrameBytes) throw ApiError(500, "stream_frame_too_large", "A formatted stream event exceeds the frame limit");
    const auto bytes = frame.size();
    auto service = owner.lock();
    const size_t limit = service ? service->SnapshotTransportLimits().first : MaxFrameBytes;
    const size_t highWater = std::min(limit, MaxFrameBytes);
    size_t queuedBytes = 0;
    bool shouldSchedulePump = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        while (!pendingFrames.empty() && pendingFrameBytes + bytes > highWater &&
               !cancelled.load() && !ioFailed.load() && (allowAfterTimeout || !timedOut.load())) {
            changed.wait_for(lock, 10ms);
            if (!allowAfterTimeout && HasTimeout() && !timedOut.load() && Clock::now() >= Deadline()) {
                lock.unlock();
                MarkTimedOut();
                lock.lock();
            }
        }
        if (cancelled.load() || ioFailed.load() || (!allowAfterTimeout && timedOut.load())) return false;
        pendingFrames.push_back(std::move(frame));
        pendingFrameBytes += bytes;
        queuedBytes = pendingFrameBytes;
        if (!pumpScheduled) {
            pumpScheduled = true;
            shouldSchedulePump = true;
        }
    }
    if (service) service->Observe(this, 0, queuedBytes, false);
    if (shouldSchedulePump) {
        loop->queueInLoop([self = shared_from_this()] { self->Pump(); });
    }
    return true;
}

bool RequestRun::OfferAll(std::vector<std::string> frames, bool allowAfterTimeout) {
    for (auto& frame : frames) if (!Offer(std::move(frame), allowAfterTimeout)) return false;
    return true;
}

void RequestRun::StartStream(drogon::ResponseStreamPtr value) {
    loop->assertInLoopThread();
    stream = std::move(value);
    if (cancelled.load()) { CloseOnLoop(true); return; }
    Pump();
}

void RequestRun::SendHeaders() {
    auto response = drogon::HttpResponse::newAsyncStreamResponse(
        [weak = weak_from_this()](drogon::ResponseStreamPtr stream) {
            if (auto self = weak.lock()) self->StartStream(std::move(stream));
        }, true);
    response->setContentTypeString("text/event-stream; charset=utf-8");
    response->addHeader("Cache-Control", "no-cache, no-transform");
    response->addHeader("X-Accel-Buffering", "no");
    response->addHeader("X-Request-Id", Id());
    responseStarted = true;
    reply(response);
}

void RequestRun::SendJson(std::string text, int status) {
    auto response = JsonResponse(std::move(text), status);
    response->addHeader("X-Request-Id", Id());
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (cancelled.load() || ioFailed.load()) return;
        responseStarted = true;
    }
    // Terminal admission and cancellation share the lock; the callback itself
    // stays outside it because socket close callbacks may reenter this object.
    try { reply(response); }
    catch (...) { ioFailed.store(true); throw; }
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!cancelled.load() && !ioFailed.load()) deliveryComplete.store(true);
    }
    // A finite non-streaming body is separately bounded by maxOutputBytes.
    // Keep the connection open while bytes are actively draining, and force-close
    // only when idle/stalled past drainTimeout or past the max drain window.
    auto service = owner.lock();
    const auto timeout = service ? service->options.drainTimeout : 2000ms;
    const auto maxWindow = service
        ? std::max(timeout, service->SnapshotTransportLimits().second)
        : timeout;
    loop->queueInLoop([self = shared_from_this(), timeout, maxWindow] {
        self->MarkIoDone();
        auto connPtr = self->connection.lock();
        if (!connPtr || connPtr->disconnected()) return;
        struct JsonDrain : std::enable_shared_from_this<JsonDrain> {
            std::weak_ptr<trantor::TcpConnection> conn;
            trantor::EventLoop* loop = nullptr;
            std::chrono::milliseconds stallWindow{2000};
            Clock::time_point stallDeadline{};
            Clock::time_point maxDeadline{};
            size_t lastPending = 0;
            void Tick() {
                auto c = conn.lock();
                if (!c || c->disconnected()) return;
                const auto now = Clock::now();
                const size_t pending = c->pendingWriteBytes();
                if (pending > 0 && pending != std::numeric_limits<size_t>::max()) {
                    if (pending < lastPending) {
                        lastPending = pending;
                        stallDeadline = std::min(maxDeadline, now + stallWindow);
                    } else if (pending > lastPending) {
                        lastPending = pending;
                    }
                    if (now >= stallDeadline || now >= maxDeadline) {
                        c->forceClose();
                        return;
                    }
                    const auto nextAt = std::min(stallDeadline, maxDeadline);
                    const double delay = std::min(0.05, std::max(0.005,
                        std::chrono::duration<double>(nextAt - now).count()));
                    loop->runAfter(delay, [sp = shared_from_this()] { sp->Tick(); });
                } else {
                    lastPending = 0;
                    if (now >= stallDeadline) {
                        c->forceClose();
                        return;
                    }
                    const double remaining = std::max(0.005,
                        std::chrono::duration<double>(stallDeadline - now).count());
                    loop->runAfter(remaining, [sp = shared_from_this()] { sp->Tick(); });
                }
            }
        };
        auto drain = std::make_shared<JsonDrain>();
        drain->conn = self->connection;
        drain->loop = self->loop;
        drain->stallWindow = timeout;
        const auto now = Clock::now();
        drain->stallDeadline = now + timeout;
        drain->maxDeadline = now + maxWindow;
        drain->lastPending = connPtr->pendingWriteBytes();
        drain->Tick();
    });
}

void RequestRun::SendError(const ApiError& error, ChatOutput* output) {
    if (cancelled.load() || ioFailed.load()) return;
    if (!responseStarted) { SendJson(error.ToJson(), error.httpStatus); return; }
    if (streaming && output) {
        bool busyPending = false;
        {
            std::unique_lock<std::mutex> lock(mutex);
            if (!pendingFrames.empty()) {
                changed.wait_for(lock, 500ms, [&] {
                    return pendingFrames.empty() || cancelled.load() || ioFailed.load();
                });
            }
            if (cancelled.load() || ioFailed.load()) return;
            busyPending = !pendingFrames.empty();
        }
        if (busyPending) {
            Cancel(timedOut.load() ? "request_timeout" : "response_failed");
            return;
        }
        auto result = output->Fail(error);
        if (OfferAll(std::move(result.sseFrames), true)) EndStream();
        else Cancel(timedOut.load() ? "request_timeout" : "response_failed");
    } else Cancel(timedOut.load() ? "request_timeout" : "response_failed");
}

void RequestRun::SchedulePump() {
    if (timer != trantor::InvalidTimerId) return;
    timer = loop->runAfter(0.005, [weak = weak_from_this()] {
        if (auto self = weak.lock()) { self->timer = trantor::InvalidTimerId; self->Pump(); }
    });
}

void RequestRun::Pump() {
    loop->assertInLoopThread();
    if (cancelled.load() || ioFailed.load()) { CloseOnLoop(true); return; }
    if (draining) { DrainOnLoop(); return; }
    if (!stream) {
        std::lock_guard<std::mutex> lock(mutex);
        pumpScheduled = false;
        return;
    }
    auto conn = connection.lock();
    auto service = owner.lock();
    if (!conn || !conn->connected() || !service) { Cancel("disconnect"); return; }

    const auto [limit, stallTimeout] = service->SnapshotTransportLimits();
    bool wokeProducer = false;
    bool shouldFinishStream = false;

    for (;;) {
        const size_t pending = conn->pendingWriteBytes();
        // Unsupported TLS/file/synchronous-stream nodes fail closed. The getter
        // counts actual ordinary/async buffer bytes, including earlier HTTP writes.
        if (pending == std::numeric_limits<size_t>::max() || pending > limit) {
            service->Observe(this, pending, 0, false);
            Cancel("transport_limit");
            return;
        }

        std::string frame;
        size_t frameBytes = 0;
        bool stalled = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (cancelled.load() || ioFailed.load()) {
                pumpScheduled = false;
                break;
            }
            if (pendingFrames.empty()) {
                pumpScheduled = false;
                shouldFinishStream = streamEndRequested;
                break;
            }
            frameBytes = pendingFrames.front().size();
            const size_t required = ChunkBytes(frameBytes) + ClosingChunkBytes;
            if (required > limit - pending) {
                pumpScheduled = true;
                stalled = true;
            } else {
                frame = std::move(pendingFrames.front());
                pendingFrames.pop_front();
                pendingFrameBytes -= frameBytes;
            }
        }

        if (stalled) {
            if (wokeProducer) changed.notify_all();
            service->Observe(this, pending, frameBytes, true);
            if (stalledAt == Clock::time_point{}) stalledAt = Clock::now();
            if (Clock::now() - stalledAt >= stallTimeout) { Cancel("slow_client"); return; }
            SchedulePump();
            return;
        }

        stalledAt = Clock::time_point{};
        service->Observe(this, pending, frameBytes, false);
        const bool isDoneFrame = (frame == "data: [DONE]\n\n");
        if (cancelled.load() || ioFailed.load()) {
            CloseOnLoop(true);
            return;
        }
        if (!stream->send(frame)) {
            ioFailed.store(true);
            CloseOnLoop(true);
            return;
        }
        service->Observe(this, conn->pendingWriteBytes(), 0, false);
        if (isDoneFrame) {
            std::lock_guard<std::mutex> lock(mutex);
            // Mark terminal delivery complete only after stream->send(frame) succeeds.
            if (!cancelled.load() && !ioFailed.load()) {
                deliveryComplete.store(true);
            }
        }
        wokeProducer = true;
    }

    if (cancelled.load() || ioFailed.load()) {
        CloseOnLoop(true);
        return;
    }
    if (shouldFinishStream) {
        BeginDrainOnLoop();
        return;
    }
    if (wokeProducer) {
        changed.notify_all();
    }
}

void RequestRun::BeginDrainOnLoop() {
    loop->assertInLoopThread();
    if (cancelled.load() || ioFailed.load()) { CloseOnLoop(true); return; }
    if (draining) { DrainOnLoop(); return; }
    draining = true;
    if (stream) { stream->close(); stream.reset(); }
    auto service = owner.lock();
    if (!service) { CloseOnLoop(true); return; }
    const auto now = Clock::now();
    const auto [limit, stallTimeout] = service->SnapshotTransportLimits();
    (void)limit;
    drainStallWindow = service->options.drainTimeout;
    drainDeadline = now + drainStallWindow;
    drainMaxDeadline = now + std::max(drainStallWindow, stallTimeout);
    if (auto conn = connection.lock()) {
        lastDrainPendingBytes = conn->pendingWriteBytes();
        conn->shutdown();
    } else {
        lastDrainPendingBytes = 0;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        drainStarted = true;
    }
    changed.notify_all();
    DrainOnLoop();
}

void RequestRun::EndStream() {
    bool shouldSchedulePump = false;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (cancelled.load() || ioFailed.load() || ioDone.load()) return;
        streamEndRequested = true;
        if (!pumpScheduled && !drainStarted) {
            pumpScheduled = true;
            shouldSchedulePump = true;
        }
    }
    if (shouldSchedulePump) {
        loop->queueInLoop([self = shared_from_this()] { self->Pump(); });
    }
    std::unique_lock<std::mutex> lock(mutex);
    while (!drainStarted && !cancelled.load() && !ioFailed.load() && !ioDone.load()) {
        changed.wait_for(lock, 10ms);
    }
}

void RequestRun::DrainOnLoop() {
    auto conn = connection.lock();
    if (!conn || conn->disconnected()) { CloseOnLoop(false); return; }
    const auto now = Clock::now();
    const size_t pending = conn->pendingWriteBytes();
    if (pending > 0 && pending != std::numeric_limits<size_t>::max()) {
        if (pending < lastDrainPendingBytes) {
            lastDrainPendingBytes = pending;
            drainDeadline = std::min(drainMaxDeadline, now + drainStallWindow);
        }
    } else if (pending == 0) {
        lastDrainPendingBytes = 0;
    }
    if (now >= drainDeadline || now >= drainMaxDeadline) { CloseOnLoop(true); return; }
    // closeWrite is a half-close, not peer EOF. Keep the connection and slot
    // until its close callback or the bounded drain deadline.
    SchedulePump();
}

void RequestRun::MarkIoDone() {
    loop->assertInLoopThread();
    if (deadlineTimer != trantor::InvalidTimerId) loop->invalidateTimer(deadlineTimer);
    deadlineTimer = trantor::InvalidTimerId;
    ioDone.store(true);
    changed.notify_all();
    if (auto service = owner.lock()) service->Retire(this);
}

void RequestRun::CloseOnLoop(bool force) {
    loop->assertInLoopThread();
    if (timer != trantor::InvalidTimerId) loop->invalidateTimer(timer);
    timer = trantor::InvalidTimerId;
    if (stream) { stream->close(); stream.reset(); }
    {
        std::lock_guard<std::mutex> lock(mutex);
        pendingFrames.clear();
        pendingFrameBytes = 0;
        pumpScheduled = false;
        streamEndRequested = false;
    }
    if (force) if (auto conn = connection.lock()) if (!conn->disconnected()) conn->forceClose();
    MarkIoDone();
}

void RequestRun::Execute() noexcept {
    const auto requestStart = Clock::now();
    auto service = owner.lock();
    std::optional<size_t> boundWorkerIndex;
    std::shared_ptr<host::InferenceSession> session;
    std::shared_ptr<host::InferenceRequest> request;
    std::unique_ptr<ChatOutput> output;
    std::optional<uint64_t> generated;
    std::vector<int32_t> completedTokens;
    std::vector<VisionTokenSpan> completedImageSpans;
    uint64_t cachedPromptTokens = 0;
    size_t lcpTokens = 0;
    size_t truncRestored = 0;
    std::string outcome = "failed";
    std::string finishReason;
    std::optional<int32_t> stopTokenId;
    std::string errorReason;
    bool unclosedThinking = false;
    bool hasVisionRequest = false;
    bool keepableSession = false;
    auto releaseInference = [&] {
        // Release stays on the request job, never the HTTP loop. Publish the
        // reusable session before the terminal tells the agent to continue.
        const bool wasCancelledOrAborted = cancelled.load() || ioFailed.load();
        const bool canAttemptReuse = session && service && keepableSession &&
            !service->stopping.load() && (outcome == "completed" || wasCancelledOrAborted);
        if (request) {
            if (canAttemptReuse && wasCancelledOrAborted) {
                try { (void)request->Cancel(1500ms); } catch (...) {}
            }
            request->Release();
            request.reset();
        }
        if (canAttemptReuse) {
            try {
                auto state = session->Query(5s);
                if (state.busy && wasCancelledOrAborted) {
                    // Request::Release() triggers async cancellation; wait briefly for
                    // the in-flight worker step to drain before reading contextLength.
                    const auto drainDeadline = Clock::now() + 15s;
                    while (state.busy && !service->stopping.load() && Clock::now() < drainDeadline) {
                        std::this_thread::sleep_for(25ms);
                        state = session->Query(5s);
                    }
                }
                size_t keepLen = 0;
                bool keep = !state.busy && state.contextLength && *state.contextLength > 0 &&
                            !completedTokens.empty();
                if (keep) {
                    keepLen = static_cast<size_t>(*state.contextLength);
                    if (keepLen > completedTokens.size()) {
                        // Speculative windows can verify tokens ahead of streamed output;
                        // roll back to a verified snapshot within known completedTokens.
                        const auto trunc = session->Truncate(static_cast<uint32_t>(completedTokens.size()), 5s);
                        keepLen = trunc.contextLength ? static_cast<size_t>(*trunc.contextLength) : 0;
                        if (keepLen == 0 || keepLen > completedTokens.size()) {
                            keep = false;
                        }
                    }
                    if (keep && !completedImageSpans.empty()) {
                        while (keep && keepLen > 0) {
                            bool adjusted = false;
                            for (const auto& span : completedImageSpans) {
                                if (keepLen > span.startToken && keepLen < span.endToken) {
                                    const auto trunc = session->Truncate(static_cast<uint32_t>(span.startToken), 5s);
                                    const size_t nextLen = trunc.contextLength ? static_cast<size_t>(*trunc.contextLength) : 0;
                                    if (nextLen >= keepLen) {
                                        keep = false;
                                        keepLen = 0;
                                    } else {
                                        keepLen = nextLen;
                                    }
                                    adjusted = true;
                                    break;
                                }
                            }
                            if (!adjusted) break;
                        }
                        if (keepLen == 0 || keepLen > completedTokens.size()) {
                            keep = false;
                        } else {
                            completedImageSpans.erase(
                                std::remove_if(completedImageSpans.begin(), completedImageSpans.end(),
                                    [keepLen](const VisionTokenSpan& span) {
                                        return span.endToken > keepLen;
                                    }),
                                completedImageSpans.end());
                        }
                    }
                }
                if (prefix_diag_enabled()) {
                    AILA_LOG_WARN("[PfxDiag] release busy=%d ctx_len=%lld completed=%zu keep_len=%zu imgs=%zu cancelled=%d keep=%d",
                        state.busy ? 1 : 0,
                        state.contextLength ? (long long)*state.contextLength : -1LL,
                        completedTokens.size(), keep ? keepLen : 0, completedImageSpans.size(),
                        wasCancelledOrAborted ? 1 : 0, keep ? 1 : 0);
                } else if (!keep && !wasCancelledOrAborted && !completedTokens.empty()) {
                    DefaultServerLog().Warn("http",
                        "Prefix cache skipped on release for id=" + identity.id +
                        " busy=" + std::string(state.busy ? "1" : "0") +
                        " ctx_len=" + (state.contextLength ? std::to_string(*state.contextLength) : std::string("-1")) +
                        " completed=" + std::to_string(completedTokens.size()));
                }
                if (keep && boundWorkerIndex) {
                    completedTokens.resize(keepLen);
                    service->KeepSession(*boundWorkerIndex,
                                         {std::move(session), std::move(completedTokens),
                                          std::move(completedImageSpans)}, this);
                }
            } catch (...) { /* A cache miss does not invalidate generated output. */ }
        }
        if (session) { session->Release(); session.reset(); }
        if (boundWorkerIndex && service) {
            service->ReleaseWorkerSlot(*boundWorkerIndex);
            boundWorkerIndex.reset();
        }
        inferenceDone.store(true);
    };
    struct ScopedVisionTempFiles {
        std::vector<std::filesystem::path> paths;
        std::vector<std::string> utf8Paths;
        void Cleanup() noexcept {
            for (const auto& p : paths) {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
            paths.clear();
            utf8Paths.clear();
        }
        ~ScopedVisionTempFiles() { Cleanup(); }
    };
    try {
        auto makeTimeoutError = [&] {
            return ApiError(504, "request_timeout",
                            "Request timed out after " + std::to_string(idleTimeout.count()) +
                                " ms without inference progress");
        };
        if (!service || !Alive()) {
            if (timedOut.load() && !cancelled.load()) throw makeTimeoutError();
            throw ApiError(503, "server_stopping", "Request cancelled before preparation");
        }
        const auto configSnap = service->SnapshotConfig();
        if (service->diffusionWorker) {
            if (isTextCompletion) {
                throw ApiError(400, "unsupported_endpoint", "DiffusionGemma only supports /v1/chat/completions");
            }
            auto prepared = PrepareDiffusionChat(body, configSnap.chat);
            body.clear(); body.shrink_to_fit();
            streaming = prepared.stream;
            hasVisionRequest = !prepared.images.empty();
            ScopedVisionTempFiles tempFiles;
            if (hasVisionRequest) {
                static std::atomic<uint64_t> sDgVisionTmpSeq{0};
                const auto tmpDir = std::filesystem::temp_directory_path();
                const DWORD pid = GetCurrentProcessId();
                tempFiles.paths.reserve(prepared.images.size());
                tempFiles.utf8Paths.reserve(prepared.images.size());
                for (size_t i = 0; i < prepared.images.size(); ++i) {
                    auto& img = prepared.images[i];
                    const uint64_t seq = ++sDgVisionTmpSeq;
                    const auto filePath = tmpDir / ("aila_dgchat_" + std::to_string(pid) + "_" +
                                                    std::to_string(seq) + img.ext);
                    std::ofstream ofs(filePath, std::ios::binary | std::ios::trunc);
                    if (!ofs.is_open()) {
                        throw ApiError(500, "vision_temp_file_failed", "Could not stage image for DiffusionGemma");
                    }
                    ofs.write(img.bytes.data(), static_cast<std::streamsize>(img.bytes.size()));
                    ofs.close();
                    if (!ofs) {
                        throw ApiError(500, "vision_temp_file_failed", "Could not write staged image for DiffusionGemma");
                    }
                    img.bytes.clear();
                    img.bytes.shrink_to_fit();
                    tempFiles.paths.push_back(filePath);
                    tempFiles.utf8Paths.push_back(filePath.u8string());
                }
            }
            const std::string messagesJson = BuildDiffusionMessagesJson(prepared, tempFiles.utf8Paths);
            DefaultServerLog().Info("http",
                "admitted id=" + identity.id + " method=POST path=/v1/chat/completions model=" + identity.model +
                " backend=diffusion_gemma_nf4 stream=" + (streaming ? "true" : "false") +
                " images=" + std::to_string(prepared.images.size()));
            output = std::make_unique<ChatOutput>(identity, prepared, configSnap.chat.maxOutputBytes);
            if (Alive() && streaming) { SendHeaders(); OfferAll(output->Begin()); }
            DiffusionChatParams dgParams;
            dgParams.maxNewTokens = prepared.options.generation.maxNewTokens;
            dgParams.temperature = prepared.options.generation.temperature;
            dgParams.topP = prepared.options.generation.topP;
            dgParams.topK = prepared.options.generation.topK;
            dgParams.repetitionPenalty = prepared.options.generation.repetitionPenalty;
            dgParams.presencePenalty = prepared.options.generation.presencePenalty;
            dgParams.frequencyPenalty = prepared.options.generation.frequencyPenalty;
            dgParams.doSample = prepared.options.generation.doSample;
            dgParams.samplingSeed = prepared.options.generation.samplingSeed;
            dgParams.useFixedSeed = prepared.options.generation.useFixedSeed;
            const auto runBudget = RemainingBudget();
            const auto dgRes = service->diffusionWorker->GenerateMessagesStream(
                messagesJson,
                dgParams,
                [&](std::string_view chunk) -> bool {
                    if (!Alive()) return false;
                    TouchActivity();
                    auto frames = output->PushText(chunk);
                    if (streaming && !frames.empty() && !OfferAll(std::move(frames))) return false;
                    if (output->StopSequenceMatched()) return false;
                    return Alive();
                },
                [&]() -> bool { return !Alive() || output->StopSequenceMatched(); },
                runBudget);
            tempFiles.Cleanup();
            if (timedOut.load() && !cancelled.load() && !ioFailed.load()) {
                throw makeTimeoutError();
            }
            wire::Summary summary;
            if ((dgRes.cancelled && !output->StopSequenceMatched()) || !Alive()) {
                summary.status = wire::RequestStatus::Cancelled;
                summary.endReason = wire::EndReason::Cancelled;
            } else {
                summary.status = wire::RequestStatus::Completed;
                summary.endReason = (dgRes.finishReason == "length" && !output->StopSequenceMatched())
                    ? wire::EndReason::Length
                    : wire::EndReason::StopToken;
            }
            summary.promptTokensProcessed = dgRes.hasStats ? dgRes.promptTokens : 0;
            const uint64_t reportedGenerated = dgRes.hasStats
                ? static_cast<uint64_t>(dgRes.generatedTokens)
                : dgRes.emittedChunks;
            summary.generatedTokens = static_cast<uint32_t>(std::min<uint64_t>(
                reportedGenerated, prepared.options.generation.maxNewTokens));
            summary.eventCount = static_cast<uint64_t>(summary.generatedTokens) + 1;
            generated = summary.generatedTokens;
            finishReason = std::string(wire::to_string(summary.endReason));
            auto completion = output->Finish(summary, false);
            for (const auto& w : completion.warnings) {
                if (w.rfind("unclosed_thinking=true", 0) == 0) unclosedThinking = true;
            }
            if (completion.failed && !completion.errorSummary.empty()) {
                errorReason = completion.errorSummary;
            }
            outcome = completion.failed ? "failed" : "completed";
            releaseInference();
            if (streaming) { if (OfferAll(std::move(completion.sseFrames))) EndStream(); }
            else SendJson(std::move(completion.json), completion.httpStatus);
        } else {
        auto prepared = isTextCompletion
            ? PrepareCompletion(body, *service->tokenizer, configSnap.chat)
            : PrepareChat(body, *service->tokenizer, configSnap.chat);
        body.clear(); body.shrink_to_fit();
        streaming = prepared.stream;
        hasVisionRequest = !prepared.images.empty();
        std::vector<std::string> imageHashes;
        std::vector<VisionTokenSpan> requestImageSpans;
        bool visionMetaAllCached = false;
        std::vector<uint32_t> cachedVisionCounts;
        std::vector<int32_t> visionProbeIds;
        std::vector<VisionTokenSpan> visionProbeSpans;
        auto buildRequestImageSpans = [&] {
            requestImageSpans.clear();
            if (prepared.visionTokenSpans.size() == imageHashes.size()) {
                requestImageSpans.reserve(imageHashes.size());
                for (size_t i = 0; i < imageHashes.size(); ++i) {
                    requestImageSpans.push_back(VisionTokenSpan{
                        prepared.visionTokenSpans[i].first,
                        prepared.visionTokenSpans[i].second,
                        imageHashes[i]
                    });
                }
            }
        };
        if (hasVisionRequest) {
            imageHashes.reserve(prepared.images.size());
            for (const auto& img : prepared.images) {
                imageHashes.push_back(ComputeSha256Hex(img.bytes));
            }
            const auto cachedOpt = service->LookupVisionTokenCounts(imageHashes);
            visionMetaAllCached = !cachedOpt.empty();
            cachedVisionCounts.reserve(cachedOpt.size());
            for (const auto& c : cachedOpt) {
                if (c.has_value() && *c > 0) {
                    cachedVisionCounts.push_back(*c);
                } else {
                    visionMetaAllCached = false;
                }
            }
            if (visionMetaAllCached) {
                FinalizeVisionChat(prepared, cachedVisionCounts, *service->tokenizer, configSnap.chat);
                buildRequestImageSpans();
            } else {
                (void)ExtractVisionProbePrefix(prepared, imageHashes, cachedOpt, *service->tokenizer,
                                               visionProbeIds, visionProbeSpans);
            }
        }
        auto alignSessionPrefix = [&](size_t cachedLen, size_t lcp, bool preservePendingVision,
                                      std::chrono::milliseconds budget) {
            lcpTokens = lcp;
            if (lcp == 0) {
                if (preservePendingVision) (void)session->Truncate(0, budget);
                else session->Reset(budget);
                cachedPromptTokens = 0;
                truncRestored = 0;
            } else if (lcp == cachedLen) {
                cachedPromptTokens = lcp;
                truncRestored = lcp;
            } else {
                const auto truncated = session->Truncate(static_cast<uint32_t>(lcp), budget);
                size_t restored = 0;
                if (truncated.contextLength && *truncated.contextLength <= lcp) {
                    restored = *truncated.contextLength;
                } else {
                    if (preservePendingVision) (void)session->Truncate(0, budget);
                    else session->Reset(budget);
                }
                if (prefix_diag_enabled()) {
                    AILA_LOG_WARN("[PfxDiag] truncate cached_len=%zu lcp=%zu restored=%zu",
                        cachedLen, lcp, restored);
                }
                cachedPromptTokens = restored;
                truncRestored = restored;
            }
        };
        Service::TakeSessionResult deferredVisionCached;
        bool forceWeakEvict = false;
        std::vector<bool> skipWorkers(service->options.WorkerCount(), false);
        const auto createDeadline = HasTimeout() ? std::min(Deadline(), Clock::now() + 15s) : (Clock::now() + 15s);
        const bool isPdMode = service->options.IsPdMode();
        bool pdImportedOnDecode = false;
        std::optional<Clock::time_point> pdSubmittedAt;
        const std::optional<Service::WorkerRole> decodeRoleFilter = isPdMode
            ? std::optional<Service::WorkerRole>(Service::WorkerRole::Decode)
            : std::nullopt;

        // Smart Hybrid Routing for PD Disaggregation:
        // Offload cold/long prompts (uncached_for_decode >= pdMinPrefillTokens) to a P-worker
        // for [0 .. L-2] prefill -> named shared memory state export -> D-worker import ->
        // 1-token final prompt decode on D-worker. Short continuations hitting D-worker prefix
        // cache bypass P-worker completely with zero state migration.
        if (isPdMode && !hasVisionRequest && prepared.promptIds.size() >= 2) {
            const size_t bestDecodeLcp = prepared.cachePrompt
                ? service->EstimateBestPrefixLcp(Service::WorkerRole::Decode, prepared.promptIds, {})
                : 0u;
            const size_t bestPrefillLcp = prepared.cachePrompt
                ? service->EstimateBestPrefixLcp(Service::WorkerRole::Prefill, prepared.promptIds, {})
                : 0u;
            // A short prompt normally prefills locally on the Decode worker. Under
            // concurrent load that local prefill (cold expert staging ~0.5 s) would
            // interrupt active decode streams, so offload it to the Prefill worker
            // when the Decode side already has another in-flight request and no
            // Decode prefix cache to preserve.
            const bool concurrentShortOffload =
                prepared.promptIds.size() >= 2 &&
                prepared.promptIds.size() < service->options.pdMinPrefillTokens &&
                bestDecodeLcp == 0 &&
                service->ActiveInferenceCount() > 1;
            const bool shouldOffloadToPrefill =
                service->HasHealthyWorkersWithRole(Service::WorkerRole::Prefill) &&
                (aila::server::detail::ShouldOffloadToPdPrefill(
                    prepared.promptIds.size(), bestDecodeLcp, bestPrefillLcp,
                    service->options.pdMinPrefillTokens) || concurrentShortOffload);
            if (!shouldOffloadToPrefill) {
                service->RecordPdBypassed();
            } else {
                std::vector<int32_t> pdPrefix(prepared.promptIds.begin(), prepared.promptIds.end() - 1);
                std::vector<bool> skipPrefillWorkers(service->options.WorkerCount(), false);
                bool pForceEvict = false;
                bool pdCompleted = false;
                std::string lastPdError;

                std::string exportedKey;
                uint64_t exportedBytes = 0;
                std::shared_ptr<host::InferenceClient> exportOwnerClient;
                size_t usedPrefillWorker = 0;
                size_t pCachedTokens = 0;
                auto releaseExportedTransfer = [&]() noexcept {
                    if (!exportedKey.empty() && exportOwnerClient) {
                        try { exportOwnerClient->ReleaseTransfer(exportedKey, 5s); } catch (...) {}
                    }
                    exportedKey.clear();
                    exportedBytes = 0;
                    exportOwnerClient.reset();
                };
                struct TransferCleanup {
                    std::function<void()> fn;
                    ~TransferCleanup() { if (fn) fn(); }
                } transferCleanup{releaseExportedTransfer};

                const int pdQueueTimeoutMs = std::max(
                    1000, aila::env::read_int("AILA_PD_QUEUE_TIMEOUT_MS", 120000));
                const auto pdWaitDeadline = HasTimeout()
                    ? Deadline()
                    : (Clock::now() + std::chrono::milliseconds(pdQueueTimeoutMs));
                const auto pdStartAt = Clock::now();
                while (!pdCompleted && Alive()) {
                    std::shared_ptr<host::InferenceSession> pSession;
                    std::optional<size_t> pWorkerIdx;
                    bool pSessionLocked = false;
                    try {
                        const auto budget = RemainingBudget();
                        auto pAcq = service->AcquireWorkerSession(
                            pdPrefix, {}, true, pForceEvict, this, skipPrefillWorkers,
                            Service::WorkerRole::Prefill, prepared.cachePrompt);
                        if (pAcq.noHealthyWorkers) {
                            lastPdError = "No healthy Prefill workers available";
                            break;
                        }
                        if (pAcq.allWorkersBusy || !pAcq.slotAcquired || !pAcq.model) {
                            if (Clock::now() >= pdWaitDeadline) {
                                lastPdError = "Prefill workers busy past PD queue wait budget";
                                break;
                            }
                            std::this_thread::sleep_for(5ms);
                            continue;
                        }
                        pWorkerIdx = pAcq.workerIndex;
                        usedPrefillWorker = pAcq.workerIndex;
                        pSession = std::move(pAcq.session);
                        pSessionLocked = pAcq.locked;
                        pCachedTokens = 0;
                        if (pSession) {
                            const size_t pLen = pAcq.cachedTokens;
                            const size_t pLcp = pAcq.commonPrefix;
                            if (pLcp == 0) {
                                pSession->Reset(budget);
                            } else if (pLcp == pLen) {
                                pCachedTokens = pLcp;
                            } else {
                                const auto trunc = pSession->Truncate(static_cast<uint32_t>(pLcp), budget);
                                if (trunc.contextLength && *trunc.contextLength <= pLcp) {
                                    pCachedTokens = *trunc.contextLength;
                                } else {
                                    pSession->Reset(budget);
                                }
                            }
                        } else {
                            pSession = pAcq.model->CreateSession(budget);
                        }

                        if (pCachedTokens < pdPrefix.size()) {
                            std::vector<int32_t> pSuffix(pdPrefix.begin() + static_cast<ptrdiff_t>(pCachedTokens), pdPrefix.end());
                            const uint32_t pChunk = std::min<uint32_t>(
                                service->WorkerPrefillChunkSizeAt(*pWorkerIdx),
                                static_cast<uint32_t>(configSnap.chat.maxPromptTokens));
                            auto pReq = pSession->Prefill(std::move(pSuffix), pChunk, RemainingBudget());
                            TouchActivity();
                            bool pDone = false;
                            while (Alive()) {
                                const auto ev = pReq->Read(10ms);
                                if (ev.status == host::InferenceReadStatus::Timeout) continue;
                                if (ev.status == host::InferenceReadStatus::Closed || !ev.event) {
                                    pReq->Release();
                                    throw host::InferenceClientError(
                                        host::ClientErrorCode::Closed, "Prefill worker closed during PD prefill");
                                }
                                TouchActivity();
                                if (ev.event->terminal) {
                                    const bool ok = ev.event->summary.status == wire::RequestStatus::Completed &&
                                                    !ev.event->localFailure && !ev.event->deliveryAbandoned;
                                    const std::string errMsg = ev.event->summary.message;
                                    const auto errCode = ev.event->summary.errorCode;
                                    pReq->Release();
                                    if (!ok) {
                                        throw host::InferenceClientError(
                                            host::ClientErrorCode::RemoteError,
                                            errMsg.empty() ? "PD prefill failed on P-worker" : errMsg, errCode);
                                    }
                                    pDone = true;
                                    break;
                                }
                            }
                            if (!pDone) {
                                try { pReq->Cancel(1s); } catch (...) {}
                                pReq->Release();
                                pSession->Release();
                                pSession.reset();
                                service->ReleaseWorkerSlot(*pWorkerIdx);
                                pWorkerIdx.reset();
                                break;
                            }
                        }

                        service->WaitForPendingPdRelease(usedPrefillWorker, 5s);
                        const auto xferStartAt = Clock::now();
                        const std::string xferKey = service->NextPdTransferKey();
                        const auto expInfo = pSession->ExportState(xferKey, RemainingBudget());
                        exportedKey = expInfo.transferKey;
                        exportedBytes = expInfo.transferBytes;
                        exportOwnerClient = service->WorkerClientAt(*pWorkerIdx);
                        TouchActivity();

                        if (service->options.reuseSessions && prepared.cachePrompt) {
                            Service::CachedSession pKeep;
                            pKeep.session = std::move(pSession);
                            pKeep.tokens = pdPrefix;
                            pKeep.locked = pSessionLocked;
                            service->KeepSession(*pWorkerIdx, std::move(pKeep));
                        } else {
                            pSession->Release();
                            pSession.reset();
                        }
                        service->ReleaseWorkerSlot(*pWorkerIdx);
                        pWorkerIdx.reset();

                        bool dForceEvict = false;
                        while (!session && Alive()) {
                            try {
                                const auto dBudget = RemainingBudget();
                                auto dAcq = service->AcquireWorkerSession(
                                    {}, {}, false, dForceEvict, this, skipWorkers,
                                    Service::WorkerRole::Decode);
                                if (dAcq.noHealthyWorkers) {
                                    throw ApiError(503, "worker_unavailable", "No healthy Decode workers are available");
                                }
                                if (dAcq.allWorkersBusy || !dAcq.slotAcquired || !dAcq.model) {
                                    if (Clock::now() >= createDeadline) {
                                        throw ApiError(429, "server_busy", "All healthy Decode worker slots are occupied");
                                    }
                                    std::this_thread::sleep_for(2ms);
                                    continue;
                                }
                                boundWorkerIndex = dAcq.workerIndex;
                                session = std::move(dAcq.session);
                                SetSessionLocked(dAcq.locked);
                                if (!session) {
                                    SetSessionLocked(false);
                                    session = dAcq.model->CreateSession(dBudget);
                                }
                                const auto impInfo = session->ImportState(exportedKey, exportedBytes, RemainingBudget());
                                if (!impInfo.contextLength || *impInfo.contextLength != pdPrefix.size()) {
                                    throw host::InferenceClientError(
                                        host::ClientErrorCode::RemoteError,
                                        "PD state import length mismatch on Decode worker");
                                }
                                const uint64_t xferBytes = exportedBytes;
                                const auto xferDoneAt = Clock::now();
                                const auto xferUs = std::chrono::duration_cast<std::chrono::microseconds>(
                                    xferDoneAt - xferStartAt).count();
                                if (service->EnqueuePdRelease(usedPrefillWorker, exportOwnerClient, exportedKey)) {
                                    exportedKey.clear();
                                    exportedBytes = 0;
                                    exportOwnerClient.reset();
                                } else {
                                    releaseExportedTransfer();
                                }
                                const auto totalPdMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    Clock::now() - pdStartAt).count();
                                cachedPromptTokens = pdPrefix.size();
                                lcpTokens = pdPrefix.size();
                                truncRestored = pdPrefix.size();
                                // TTFT/prefill telemetry must span P-worker prefill + SHM
                                // transfer, not just the D-worker first token after import.
                                pdImportedOnDecode = true;
                                pdSubmittedAt = pdStartAt;
                                service->RecordPdRouted(xferBytes, static_cast<uint64_t>(std::max<int64_t>(0, xferUs)));
                                DefaultServerLog().Info("http",
                                    "[PD] id=" + identity.id +
                                    " p_worker=" + std::to_string(usedPrefillWorker) +
                                    " d_worker=" + std::to_string(*boundWorkerIndex) +
                                    " prefill_tokens=" + std::to_string(pdPrefix.size()) +
                                    " p_cached=" + std::to_string(pCachedTokens) +
                                    " transfer_mb=" + std::to_string(static_cast<double>(xferBytes) / (1024.0 * 1024.0)) +
                                    " transfer_ms=" + std::to_string(static_cast<double>(xferUs) / 1000.0) +
                                    " pd_total_ms=" + std::to_string(totalPdMs));
                                pdCompleted = true;
                                break;
                            } catch (const host::InferenceClientError& dErr) {
                                const std::optional<size_t> failedD = boundWorkerIndex;
                                if (session) { session->Release(); session.reset(); }
                                if (boundWorkerIndex) {
                                    service->ReleaseWorkerSlot(*boundWorkerIndex);
                                    boundWorkerIndex.reset();
                                }
                                const bool isDFault =
                                    dErr.Code() == host::ClientErrorCode::Closed ||
                                    dErr.RemoteCode() == wire::ErrorCode::RuntimeFault ||
                                    dErr.RemoteCode() == wire::ErrorCode::SchedulerStopped ||
                                    dErr.RemoteCode() == wire::ErrorCode::TransportError;
                                if (isDFault && failedD && *failedD < skipWorkers.size() && !skipWorkers[*failedD]) {
                                    skipWorkers[*failedD] = true;
                                    continue;
                                }
                                if (dErr.RemoteCode() == wire::ErrorCode::ResourceLimit && Clock::now() < createDeadline) {
                                    if (!dForceEvict && service->HasUnlockedCachedSession(failedD)) {
                                        dForceEvict = true;
                                        continue;
                                    }
                                    std::this_thread::sleep_for(2ms);
                                    continue;
                                }
                                throw;
                            }
                        }
                        if (!pdCompleted) break;
                    } catch (const host::InferenceClientError& pErr) {
                        const std::optional<size_t> failedP = pWorkerIdx;
                        if (pSession) { pSession->Release(); pSession.reset(); }
                        if (pWorkerIdx) {
                            service->ReleaseWorkerSlot(*pWorkerIdx);
                            pWorkerIdx.reset();
                        }
                        releaseExportedTransfer();
                        if (pErr.RemoteCode() == wire::ErrorCode::ResourceLimit && Clock::now() < createDeadline) {
                            if (!pForceEvict && service->HasUnlockedCachedSession(failedP)) {
                                pForceEvict = true;
                                continue;
                            }
                            std::this_thread::sleep_for(2ms);
                            continue;
                        }
                        if (failedP && *failedP < skipPrefillWorkers.size() && !skipPrefillWorkers[*failedP]) {
                            skipPrefillWorkers[*failedP] = true;
                            lastPdError = pErr.what();
                            DefaultServerLog().Warn("http",
                                "[PD] Prefill worker[" + std::to_string(*failedP) +
                                "] failed for id=" + identity.id + ": " + lastPdError);
                            continue;
                        }
                        lastPdError = pErr.what();
                        break;
                    }
                }
                if (!pdCompleted && Alive()) {
                    releaseExportedTransfer();
                    service->RecordPdFallback();
                    DefaultServerLog().Warn("http",
                        "[PD] Falling back to Decode worker for id=" + identity.id +
                        (lastPdError.empty() ? std::string{} : (": " + lastPdError)));
                    cachedPromptTokens = 0;
                    lcpTokens = 0;
                    truncRestored = 0;
                }
            }
        }

        // Session release is asynchronous. A just-finished predecessor can
        // still own its final lifecycle task; permit a short bounded retry.
        while (!session && Alive()) {
            try {
                const auto budget = RemainingBudget();
                Service::TakeSessionResult acquired;
                if (!hasVisionRequest) {
                    acquired = service->AcquireWorkerSession(prepared.promptIds, {}, false, forceWeakEvict, this, skipWorkers, decodeRoleFilter, prepared.cachePrompt);
                } else if (visionMetaAllCached) {
                    acquired = service->AcquireWorkerSession(prepared.promptIds, requestImageSpans, false, forceWeakEvict, this, skipWorkers, decodeRoleFilter, prepared.cachePrompt);
                } else {
                    acquired = visionProbeIds.empty()
                        ? service->AcquireWorkerSession({}, {}, false, forceWeakEvict, this, skipWorkers, decodeRoleFilter, prepared.cachePrompt)
                        : service->AcquireWorkerSession(visionProbeIds, visionProbeSpans, true, forceWeakEvict, this, skipWorkers, decodeRoleFilter, prepared.cachePrompt);
                }
                if (acquired.noHealthyWorkers) {
                    throw ApiError(503, "worker_unavailable", "No healthy LLM workers are available");
                }
                if (acquired.allWorkersBusy || !acquired.slotAcquired || !acquired.model) {
                    if (Clock::now() >= createDeadline) {
                        throw ApiError(429, "server_busy", "All healthy worker slots are occupied");
                    }
                    std::this_thread::sleep_for(2ms);
                    continue;
                }
                boundWorkerIndex = acquired.workerIndex;
                session = std::move(acquired.session);
                if (session) {
                    SetSessionLocked(acquired.locked);
                    if (!hasVisionRequest || visionMetaAllCached) {
                        alignSessionPrefix(acquired.cachedTokens, acquired.commonPrefix, false, budget);
                    } else if (acquired.commonPrefix == 0) {
                        session->Reset(budget);
                        cachedPromptTokens = 0;
                    } else {
                        deferredVisionCached = std::move(acquired);
                    }
                } else {
                    SetSessionLocked(false);
                    session = acquired.model->CreateSession(budget);
                }
                break;
            }
            catch (const host::InferenceClientError& error) {
                const std::optional<size_t> failedIdx = boundWorkerIndex;
                if (session) { session->Release(); session.reset(); }
                if (boundWorkerIndex) {
                    service->ReleaseWorkerSlot(*boundWorkerIndex);
                    boundWorkerIndex.reset();
                }
                const bool isWorkerFault =
                    error.Code() == host::ClientErrorCode::Closed ||
                    error.RemoteCode() == wire::ErrorCode::RuntimeFault ||
                    error.RemoteCode() == wire::ErrorCode::SchedulerStopped ||
                    error.RemoteCode() == wire::ErrorCode::TransportError;
                if (isWorkerFault && failedIdx && *failedIdx < skipWorkers.size() &&
                    service->options.WorkerCount() > 1 && !skipWorkers[*failedIdx]) {
                    skipWorkers[*failedIdx] = true;
                    DefaultServerLog().Warn("http",
                        "Failing over id=" + identity.id + " away from faulted LLM worker[" +
                        std::to_string(*failedIdx) + "]: " + error.what());
                    continue;
                }
                if (error.RemoteCode() != wire::ErrorCode::ResourceLimit || Clock::now() >= createDeadline) throw;
                if (!forceWeakEvict && service->HasUnlockedCachedSession(failedIdx)) {
                    forceWeakEvict = true;
                    continue;
                }
                if (!service->CanPotentiallyAcquireSession(this, failedIdx)) throw;
                std::this_thread::sleep_for(2ms);
            }
        }
        if (timedOut.load() && !cancelled.load()) throw makeTimeoutError();
        if (!session || !boundWorkerIndex || !Alive()) throw ApiError(503, "request_cancelled", "Request cancelled before submit");
        service->ObserveSession(this, *boundWorkerIndex, session->Info().sessionId, SessionLocked());
        TouchActivity();
        if (hasVisionRequest) {
            bool allImagesAlreadyCached = false;
            if (visionMetaAllCached && !requestImageSpans.empty() &&
                requestImageSpans.size() == prepared.images.size() && cachedPromptTokens > 0) {
                allImagesAlreadyCached = true;
                for (const auto& span : requestImageSpans) {
                    if (span.endToken > cachedPromptTokens) {
                        allImagesAlreadyCached = false;
                        break;
                    }
                }
            }
            if (allImagesAlreadyCached) {
                for (auto& img : prepared.images) {
                    img.bytes.clear();
                    img.bytes.shrink_to_fit();
                }
                if (prefix_diag_enabled()) {
                    AILA_LOG_WARN("[PfxDiag] vision_fast_path=1 skipped_encode=1 imgs=%zu cached_tokens=%llu prompt_len=%zu",
                        requestImageSpans.size(), static_cast<unsigned long long>(cachedPromptTokens),
                        prepared.promptIds.size());
                }
            } else {
                ScopedVisionTempFiles tempFiles;
                static std::atomic<uint64_t> sVisionTmpSeq{0};
                const auto tmpDir = std::filesystem::temp_directory_path();
                const DWORD pid = GetCurrentProcessId();
                tempFiles.paths.reserve(prepared.images.size());
                tempFiles.utf8Paths.reserve(prepared.images.size());
                for (size_t i = 0; i < prepared.images.size(); ++i) {
                    auto& img = prepared.images[i];
                    const uint64_t seq = ++sVisionTmpSeq;
                    const auto filePath = tmpDir / ("aila_vchat_" + std::to_string(pid) + "_" +
                                                    std::to_string(seq) + img.ext);
                    std::ofstream ofs(filePath, std::ios::binary | std::ios::trunc);
                    if (!ofs.is_open()) {
                        throw ApiError(500, "vision_temp_file_failed", "Could not stage image for vision encoder");
                    }
                    ofs.write(img.bytes.data(), static_cast<std::streamsize>(img.bytes.size()));
                    ofs.close();
                    if (!ofs) {
                        throw ApiError(500, "vision_temp_file_failed", "Could not write staged image for vision encoder");
                    }
                    img.bytes.clear();
                    img.bytes.shrink_to_fit();
                    tempFiles.paths.push_back(filePath);
                    tempFiles.utf8Paths.push_back(filePath.u8string());
                }
                const auto encodeBudget = RemainingBudget();
                const auto encoded = session->EncodeVision(tempFiles.utf8Paths, encodeBudget);
                tempFiles.Cleanup();
                TouchActivity();
                std::vector<uint32_t> tokenCounts;
                tokenCounts.reserve(encoded.segments.size());
                for (const auto& seg : encoded.segments) {
                    tokenCounts.push_back(seg.tokenCount);
                }
                service->RememberVisionTokenCounts(imageHashes, tokenCounts);
                if (!visionMetaAllCached) {
                    FinalizeVisionChat(prepared, tokenCounts, *service->tokenizer, configSnap.chat);
                    buildRequestImageSpans();
                    if (deferredVisionCached.cachedTokens > 0) {
                        const size_t maxPrefix = prepared.promptIds.size() > 1 ? prepared.promptIds.size() - 1 : 0;
                        const size_t exactLcp = ComputeMultimodalPrefixLcp(
                            deferredVisionCached.cachedTokenIds, deferredVisionCached.cachedImageSpans,
                            prepared.promptIds, requestImageSpans, maxPrefix);
                        alignSessionPrefix(deferredVisionCached.cachedTokens, exactLcp, true, RemainingBudget());
                    }
                } else if (tokenCounts != cachedVisionCounts) {
                    throw ApiError(500, "vision_segment_mismatch",
                                   "Re-encoded vision token count diverged from cached vision metadata");
                }
                if (timedOut.load() && !cancelled.load()) throw makeTimeoutError();
                if (!Alive()) throw ApiError(503, "request_cancelled", "Request cancelled before vision apply");
                const auto applyBudget = RemainingBudget();
                session->ApplyVision(prepared.promptIds, applyBudget);
                TouchActivity();
            }
        }
        const size_t totalPromptTokens = prepared.promptIds.size();
        keepableSession = service->options.reuseSessions && prepared.cachePrompt &&
            (!hasVisionRequest || requestImageSpans.size() == prepared.images.size());
        if (keepableSession) {
            completedTokens = prepared.promptIds;
            completedTokens.reserve(prepared.promptIds.size() + prepared.options.generation.maxNewTokens);
            completedImageSpans = std::move(requestImageSpans);
        }
        std::string ignoredSummary;
        if (!prepared.ignoredFields.empty()) {
            ignoredSummary = " ignored=[";
            for (size_t i = 0; i < prepared.ignoredFields.size(); ++i) {
                if (i > 0) ignoredSummary += ",";
                ignoredSummary += prepared.ignoredFields[i];
            }
            ignoredSummary += "]";
        }
        DefaultServerLog().Info("http",
            "admitted id=" + identity.id + " method=POST path=" +
            std::string(isTextCompletion ? "/v1/completions" : "/v1/chat/completions") +
            " model=" + identity.model +
            (service->options.WorkerCount() > 1 && boundWorkerIndex
                ? (" worker=" + std::to_string(*boundWorkerIndex))
                : std::string{}) +
            " stream=" + (streaming ? "true" : "false") +
            " images=" + std::to_string(prepared.images.size()) +
            " prompt_tokens=" + std::to_string(totalPromptTokens) +
            " cached_tokens=" + std::to_string(cachedPromptTokens) +
            " lcp=" + std::to_string(lcpTokens) +
            " trunc_restored=" + std::to_string(truncRestored) + ignoredSummary);
        // P-worker prefix hits (p_cached) remain internal to the P-worker; OpenAI usage
        // cached_tokens continues to report only D-worker prefix cache reuse.
        const uint64_t reportedCachedTokens = pdImportedOnDecode ? 0u : cachedPromptTokens;
        prepared.cachedPromptTokens = reportedCachedTokens;
        output = std::make_unique<ChatOutput>(identity, prepared, configSnap.chat.maxOutputBytes);
        if (cachedPromptTokens) prepared.promptIds.erase(prepared.promptIds.begin(),
            prepared.promptIds.begin() + static_cast<size_t>(cachedPromptTokens));
        service->ObserveCache(this, reportedCachedTokens);
        service->ObserveRequestStart(this, totalPromptTokens, reportedCachedTokens,
            prepared.options.generation.maxNewTokens, pdSubmittedAt);
        const auto submitBudget = RemainingBudget();
        request = session->Submit(std::move(prepared.promptIds), prepared.options, submitBudget);
        TouchActivity();
        auto lastWireSentAt = Clock::now();
        if (Alive() && streaming) {
            SendHeaders();
            if (OfferAll(output->Begin())) {
                lastWireSentAt = Clock::now();
            }
        }
        while (Alive()) {
            const auto next = request->Read(10ms);
            if (next.status == host::InferenceReadStatus::Timeout) {
                if (streaming && Alive() && Clock::now() - lastWireSentAt >= kSseKeepaliveInterval) {
                    if (!Offer(std::string(kSseKeepaliveFrame))) break;
                    lastWireSentAt = Clock::now();
                }
                continue;
            }
            if (next.status == host::InferenceReadStatus::Closed || !next.event)
                throw ApiError(502, "incomplete_inference", "Worker closed the request without a terminal event");
            TouchActivity();
            if (next.event->terminal) {
                generated = next.event->summary.generatedTokens;
                finishReason = std::string(wire::to_string(next.event->summary.endReason));
                stopTokenId = next.event->summary.stopTokenId;
                if (!next.event->summary.message.empty()) {
                    errorReason = next.event->summary.message;
                }
                auto summary = next.event->summary;
                // HTTP usage covers the complete rendered prompt; IPC accounts
                // only for the uncached suffix submitted to this Request.
                summary.promptTokensProcessed += cachedPromptTokens;
                auto completion = output->Finish(summary, next.event->localFailure || next.event->deliveryAbandoned);
                for (const auto& w : completion.warnings) {
                    if (w.rfind("unclosed_thinking=true", 0) == 0) unclosedThinking = true;
                }
                if (completion.failed && !completion.errorSummary.empty()) {
                    errorReason = completion.errorSummary;
                }
                outcome = completion.failed ? "failed" : "completed";
                releaseInference();
                if (streaming) { if (OfferAll(std::move(completion.sseFrames))) EndStream(); }
                else SendJson(std::move(completion.json), completion.httpStatus);
                break;
            }
            if (keepableSession) completedTokens.push_back(next.event->tokenId);
            service->ObserveToken(this);
            auto frames = output->PushToken(DecodeChatToken(*service->tokenizer, prepared, next.event->tokenId));
            if (streaming) {
                if (!frames.empty()) {
                    if (!OfferAll(std::move(frames))) break;
                    lastWireSentAt = Clock::now();
                } else if (Alive() && Clock::now() - lastWireSentAt >= kSseKeepaliveInterval) {
                    if (!Offer(std::string(kSseKeepaliveFrame))) break;
                    lastWireSentAt = Clock::now();
                }
            }
            if (output->StopSequenceMatched()) {
                try {
                    const auto cancelBudget = std::min(RemainingBudget(), std::chrono::milliseconds(5000));
                    (void)request->Cancel(cancelBudget);
                } catch (...) {}
                while (Alive()) {
                    const auto tail = request->Read(10ms);
                    if (tail.status == host::InferenceReadStatus::Timeout) {
                        if (streaming && Alive() && Clock::now() - lastWireSentAt >= kSseKeepaliveInterval) {
                            if (!Offer(std::string(kSseKeepaliveFrame))) break;
                            lastWireSentAt = Clock::now();
                        }
                        continue;
                    }
                    if (tail.status == host::InferenceReadStatus::Closed || !tail.event) {
                        throw ApiError(502, "incomplete_inference", "Worker closed the request without a terminal event");
                    }
                    TouchActivity();
                    if (tail.event->terminal) {
                        generated = tail.event->summary.generatedTokens;
                        finishReason = "stop";
                        auto summary = tail.event->summary;
                        summary.promptTokensProcessed += cachedPromptTokens;
                        auto completion = output->Finish(summary, tail.event->localFailure || tail.event->deliveryAbandoned);
                        for (const auto& w : completion.warnings) {
                            if (w.rfind("unclosed_thinking=true", 0) == 0) unclosedThinking = true;
                        }
                        if (completion.failed && !completion.errorSummary.empty()) {
                            errorReason = completion.errorSummary;
                        }
                        outcome = completion.failed ? "failed" : "completed";
                        releaseInference();
                        if (streaming) { if (OfferAll(std::move(completion.sseFrames))) EndStream(); }
                        else SendJson(std::move(completion.json), completion.httpStatus);
                        break;
                    }
                    if (keepableSession) {
                        completedTokens.push_back(tail.event->tokenId);
                    }
                }
                break;
            }
        }
        if (timedOut.load() && !cancelled.load() && !ioFailed.load()) {
            throw makeTimeoutError();
        }
        }
    } catch (const ApiError& error) {
        errorReason = error.what();
        try { SendError(error, output.get()); } catch (...) { Cancel("response_failed"); }
    } catch (const MediaWorkerError& error) {
        errorReason = error.what();
        try { SendError(ApiError(error.HttpStatus(), error.Code(), error.what()), output.get()); }
        catch (...) { Cancel("response_failed"); }
    } catch (const host::InferenceClientError& error) {
        errorReason = error.what();
        const bool isReqTimeout = timedOut.load() ||
            (HasTimeout() && error.Code() == host::ClientErrorCode::Timeout && Clock::now() >= Deadline());
        if (isReqTimeout) {
            MarkTimedOut();
            try {
                SendError(ApiError(504, "request_timeout",
                                   "Request timed out after " + std::to_string(idleTimeout.count()) +
                                       " ms without inference progress"),
                          output.get());
            } catch (...) { Cancel("request_timeout"); }
        } else {
            try { SendError(ClientError(error), output.get()); } catch (...) { Cancel("response_failed"); }
        }
    } catch (const std::exception& error) {
        errorReason = error.what();
        try { SendError(ApiError(500, "inference_error", std::string(error.what()).substr(0, 1024)), output.get()); }
        catch (...) { Cancel("response_failed"); }
    } catch (...) {
        errorReason = "Unknown request failure";
        try { SendError(ApiError(500, "inference_error", "Unknown request failure"), output.get()); }
        catch (...) { Cancel("response_failed"); }
    }
    releaseInference();
    if (cancelled.load()) outcome = CancellationReason();
    else if (timedOut.load()) outcome = "request_timeout";
    else if (ioFailed.load()) outcome = "failed";
    const auto durationMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - requestStart).count();
    std::ostringstream logLine;
    logLine.imbue(std::locale::classic());
    logLine << "finished id=" << identity.id
            << " status=" << outcome
            << " finish_reason=" << (finishReason.empty() ? "-" : finishReason);
    if (stopTokenId) {
        logLine << " stop_token_id=" << *stopTokenId;
    }
    logLine << " generated_tokens=" << (generated ? std::to_string(*generated) : "0")
            << " duration_ms=" << durationMs;
    if (generated && durationMs > 0) {
        const double tps = static_cast<double>(*generated) / (static_cast<double>(durationMs) / 1000.0);
        logLine << " tok_per_s=" << std::fixed << std::setprecision(2) << tps;
    }
    if (unclosedThinking) {
        logLine << " unclosed_thinking=true";
    }
    if (!errorReason.empty()) {
        logLine << " error=" << errorReason;
    }
    if (outcome == "completed" && !unclosedThinking) {
        DefaultServerLog().Info("http", logLine.str());
    } else {
        DefaultServerLog().Warn("http", logLine.str());
    }
    if (service) service->Outcome(this, std::move(outcome), generated, finishReason, durationMs);
    JobFinished();
}


} // namespace

int RunHttpServer(const ServerOptions& options,
                  std::atomic<bool>& stopRequested,
                  bool* restartRequested) {
    if (restartRequested) {
        *restartRequested = false;
    }
    if (options.host.empty() || std::any_of(options.host.begin(), options.host.end(), [](unsigned char ch) {
        return ch <= 0x20 || ch == 0x7f;
    })) {
        throw std::invalid_argument("Invalid --host");
    }
    if (options.memorySampleInterval < 0ms || options.memorySampleInterval > 60000ms ||
        (options.memorySampleInterval != 0ms && options.memorySampleInterval < 100ms))
        throw std::invalid_argument("--memory-sample-ms must be 0 or 100..60000");
    if (options.enableWebUi && options.corsOrigin == "*") {
        throw std::invalid_argument(
            "Wildcard --cors-origin '*' cannot be used when WebUI is enabled; pass --no-webui or an explicit origin");
    }

    const auto initialLogLevel = TryParseLogLevel(options.logLevel).value_or(aila::LogLevel::Info);
    if (!options.logFile.empty()) {
        std::string fileErr;
        if (!DefaultServerLog().OpenFile(options.logFile, &fileErr)) {
            throw std::runtime_error(fileErr.empty() ? "Cannot open --log-file" : fileErr);
        }
    }
    InstallAilaLogBridge();
    InstallTrantorLogBridge();
    if (options.tui) {
        DefaultServerLog().SetStderrEnabled(false);
    }
    SyncLogLevelsToRuntime(initialLogLevel);

    const bool hasLlm = !options.modelDirectory.empty();
    const bool hasAsr = !options.asrModelDirectory.empty();
    const bool hasAlign = !options.alignModelDirectory.empty();
    const bool hasTts = !options.ttsModelDirectory.empty();
    const bool hasYolo = !options.yoloModelDirectory.empty();

    if (options.maxDecodeBatchSize < 1 || options.maxDecodeBatchSize > wire::kMaxDecodeBatchSize ||
        options.maxDecodeBatchSize > options.maxSessions) {
        throw std::invalid_argument("--decode-batch-size must be 1..4 and not exceed --sessions");
    }

    const bool isDiffusionLlm = hasLlm && options.backend == "diffusion_gemma_nf4";
    std::string llmCapability;
    if (hasLlm && !isDiffusionLlm) {
        llmCapability = wire::model_capability(options.backend, options.kvType);
        if (llmCapability.empty()) throw std::invalid_argument("Unsupported server backend: " + options.backend);
    }

    {
        std::string mods;
        auto addMod = [&](const char* name, bool on) {
            if (!on) return;
            if (!mods.empty()) mods += ',';
            mods += name;
        };
        addMod("llm", hasLlm);
        addMod("asr", hasAsr);
        addMod("align", hasAlign);
        addMod("tts", hasTts);
        addMod("yolo", hasYolo);
        DefaultServerLog().Info("server",
            "Starting AilaServer build=" + options.expectedBuildId +
            " listen=" + options.host + ":" + std::to_string(options.port) +
            " config=" + (options.persistentConfigLoaded ? "loaded" : "defaults") +
            "(" + options.configFile.u8string() + ")" +
            " model_id=" + options.modelId +
            " backend=" + options.backend +
            " kv_type=" + options.kvType +
            " modalities=[" + mods + "]" +
            " context=" + std::to_string(options.contextTokens) +
            " max_new_tokens=" + (options.maxNewTokens == 0 ? std::string("auto") : std::to_string(options.maxNewTokens)) +
            " sessions=" + std::to_string(options.maxSessions) +
            (options.WorkerCount() > 1
                ? (" dp_workers=" + std::to_string(options.WorkerCount()) +
                   " total_sessions=" + std::to_string(options.TotalMaxSessions()) +
                   " dp_devices=" + options.dpDevices)
                : std::string{}) +
            " decode_batch=" + std::to_string(options.maxDecodeBatchSize) +
            " reuse_sessions=" + (options.reuseSessions ? "1" : "0") +
            " log_level=" + CanonicalLogLevelName(initialLogLevel) +
            " env_overrides=" + std::to_string(options.appliedEnvCount));
        const auto ppEnvIt = options.env.find("AILA_PP_DEVICES");
        const bool hasPpMultiGpu = (ppEnvIt != options.env.end() && ppEnvIt->second.find(',') != std::string::npos) ||
            (std::getenv("AILA_PP_DEVICES") && std::strchr(std::getenv("AILA_PP_DEVICES"), ',') != nullptr);
        if (hasLlm && options.backend == "qwen4exp_nf4" && options.maxSessions > 1 && !hasPpMultiGpu) {
            DefaultServerLog().Warn("server",
                "qwen4exp_nf4 does not support continuous decode batching: --sessions " +
                std::to_string(options.maxSessions) +
                " interleaves concurrent requests serially and reserves additional session VRAM "
                "(reducing GPU expert cache slots). For maximum single-GPU throughput or multi-chat "
                "prefix retention without concurrency overhead, prefer --sessions 1 (optionally with "
                "AILA_Q4E_TWO_CHAT_CACHE=1) or cap GPU residency via AILA_Q4E_RESIDENT_SESSIONS=1.");
        }
    }

    const uint32_t effectiveInitialContext = isDiffusionLlm
        ? std::min<uint32_t>(options.contextTokens, 2048)
        : options.contextTokens;
    const uint32_t initialMaxNewTokensCeiling = effectiveInitialContext > 1
        ? std::min<uint32_t>(wire::kExtendedMaxGeneratedTokensV2, effectiveInitialContext - 1)
        : 1;
    const int mediaLogLevel = std::max(0, static_cast<int>(initialLogLevel));

    auto service = std::make_shared<Service>(options, initialMaxNewTokensCeiling);
    auto& app = drogon::app();
    app.setThreadNum(2);
    SyncLogLevelsToRuntime(initialLogLevel);
    app.disableSigtermHandling();
    app.enableGzip(false).enableBrotli(false).enableRequestStream(false);
    constexpr size_t kTransportMaxBodyBytes = 64 * 1024 * 1024;
    app.setClientMaxBodySize(kTransportMaxBodyBytes).setClientMaxMemoryBodySize(kTransportMaxBodyBytes);
    app.setMaxConnectionNum(MaxConnections).setMaxConnectionNumPerIP(MaxConnections);
    // Request lifetimes and idle deadlines are managed by RequestRun / drainTimeout;
    // keep Drogon's socket-level idle reaper disabled so long prefills or
    // non-streaming long reasoning requests are never severed silently.
    app.setIdleConnectionTimeout(0);
    app.setAfterAcceptSockOptCallback([service](int descriptor) { service->SocketOptions(descriptor); });
    app.setConnectionCallback([service](const trantor::TcpConnectionPtr& connection) { service->Connected(connection); });
    app.registerPreRoutingAdvice([service](const drogon::HttpRequestPtr& request,
        drogon::AdviceCallback&& reply, drogon::AdviceChainCallback&& next) {
        auto conn = request->getConnectionPtr().lock();
        if (!conn || !service->ClaimConnection(conn)) return;
        if (service->stopping.load()) { reply(JsonResponse(ApiError(503, "server_stopping", "Server is stopping").ToJson(), 503)); return; }
        if (request->version() != drogon::Version::kHttp11 || !request->getHeader("upgrade").empty()) {
            reply(JsonResponse(ApiError(400, "unsupported_protocol", "Use plaintext HTTP/1.1 without Upgrade").ToJson(), 400)); return;
        }
        const auto& path = request->path();
        if (request->method() == drogon::Options) {
            const std::string origin = request->getHeader("origin");
            const std::string hostHeader = request->getHeader("host");
            const bool isAdminPath = IsStateChangingApiPath(path) ||
                (path.size() >= 5 && path.substr(0, 5) == "/api/");
            if (!origin.empty() &&
                !IsAllowedOriginHeader(origin, service->options.host, service->options.port,
                                       service->options.corsOrigin, isAdminPath, hostHeader)) {
                reply(JsonResponse(ApiError(403, "forbidden_origin", "Cross-origin preflight denied").ToJson(), 403));
                return;
            }
            auto response = drogon::HttpResponse::newHttpResponse();
            response->setStatusCode(drogon::k204NoContent);
            response->addHeader("Cache-Control", "no-store");
            reply(response);
            return;
        }
        const bool allowWebUiAsset = service->options.enableWebUi && IsWebUiPath(path);
        const bool allowWebUiApi = service->options.enableWebUi &&
            (path == "/api/config" || path == "/api/logs" || path == "/api/restart" || path == "/api/telemetry" ||
             path == "/api/cache/lock");
        const bool allowMediaPath =
            path == "/v1/audio/transcriptions" || path == "/v1/audio/alignments" ||
            path == "/v1/audio/speech" || path == "/v1/vision/detections";
        if (path != "/health" && path != "/healthz" && path != "/v1/models" &&
            path != "/v1/chat/completions" && path != "/v1/completions" &&
            !allowMediaPath && !allowWebUiAsset && !allowWebUiApi) {
            reply(JsonResponse(ApiError(404, "not_found", "Unknown endpoint").ToJson(), 404)); return;
        }
        const std::string hostHeader = request->getHeader("host");
        if (!IsHostHeaderAllowedForPath(path, hostHeader, service->options.host, service->options.port)) {
            reply(JsonResponse(ApiError(403, "invalid_host", "Host header does not match server listener").ToJson(), 403));
            return;
        }
        if (request->method() == drogon::Post && IsStateChangingApiPath(path)) {
            const std::string originHeader = request->getHeader("origin");
            bool originExplicitlyAllowed = false;
            if (!originHeader.empty()) {
                if (!IsAllowedOriginHeader(originHeader, service->options.host, service->options.port,
                                           service->options.corsOrigin, /*isAdminEndpoint=*/true, hostHeader)) {
                    reply(JsonResponse(ApiError(403, "forbidden_origin", "Origin header is not allowed for administrative API").ToJson(), 403));
                    return;
                }
                originExplicitlyAllowed = true;
            }
            const std::string fetchSite = request->getHeader("sec-fetch-site");
            if (!originExplicitlyAllowed && fetchSite == "cross-site") {
                reply(JsonResponse(ApiError(403, "forbidden_origin", "Cross-site administrative request denied").ToJson(), 403));
                return;
            }
        }
        if (!service->options.apiKey.empty()) {
            // /health requires the same API key as /v1/* so client connectivity tests
            // never report a false positive; /healthz remains a minimal unauthenticated
            // liveness probe exposing no sensitive telemetry.
            const bool isPublicPath = (path == "/healthz") || allowWebUiAsset;
            if (!isPublicPath) {
                const std::string authHeader = request->getHeader("authorization");
                const std::string xApiKeyHeader = request->getHeader("x-api-key");
                if (!IsAuthorizedRequest(authHeader, xApiKeyHeader, service->options.apiKey)) {
                    auto response = JsonResponse(
                        ApiError(401, "invalid_api_key", "Invalid or missing API key").ToJson(), 401);
                    response->addHeader("WWW-Authenticate", "Bearer realm=\"AilaServer\"");
                    reply(response);
                    return;
                }
            }
        }
        next();
    });
    app.registerPreSendingAdvice([service](const drogon::HttpRequestPtr& request, const drogon::HttpResponsePtr& response) {
        // Drogon 1.9.11 skips asyncStreamCallback when its internal close flag
        // is true. Own the final close in RequestRun, including callers that
        // explicitly send Connection: close; advertise that ownership on wire.
        response->setCloseConnection(!response->asyncStreamCallback());
        response->addHeader("Connection", "close");
        const std::string path = request ? request->path() : std::string{};
        const std::string reqOrigin = request ? request->getHeader("origin") : std::string{};
        const std::string reqHost = request ? request->getHeader("host") : std::string{};
        if (ShouldAttachCorsHeaders(path, service->options.corsOrigin, reqOrigin,
                                    service->options.host, service->options.port, reqHost)) {
            response->addHeader("Access-Control-Allow-Origin", service->options.corsOrigin);
            if (service->options.corsOrigin != "*") {
                response->addHeader("Vary", "Origin");
            }
            response->addHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            response->addHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key, X-Requested-With");
            response->addHeader("Access-Control-Max-Age", "86400");
        }
    });
    app.registerHandler("/health", [service](const drogon::HttpRequestPtr&, Reply&& reply) {
        auto report = service->Report();
        const std::string healthState = report["status"].asString();
        const int status = (healthState == "ok" || healthState == "degraded") ? 200 : 503;
        if (status >= 400) {
            if (report["initializing"].asBool()) {
                DefaultServerLog().Debug("http", "GET /health status=503 (initializing: " + report["init_stage"].asString() + ")");
            } else {
                DefaultServerLog().Warn("http", "GET /health status=" + std::to_string(status));
            }
        } else {
            DefaultServerLog().Verbose("http", "GET /health status=200");
        }
        reply(JsonResponse(JsonText(report), status));
    }, {drogon::Get});
    app.registerHandler("/healthz", [service](const drogon::HttpRequestPtr&, Reply&& reply) {
        auto report = service->Report();
        const std::string healthState = report["status"].asString();
        const int status = (healthState == "ok" || healthState == "degraded") ? 200 : 503;
        Json::Value out(Json::objectValue);
        out["status"] = healthState;
        out["initializing"] = report["initializing"].asBool();
        out["auth_required"] = !service->options.apiKey.empty();
        reply(JsonResponse(JsonText(out), status));
    }, {drogon::Get});
    app.registerHandler("/v1/models", [service](const drogon::HttpRequestPtr&, Reply&& reply) {
        if (!service->ready.load()) {
            reply(JsonResponse(ApiError(503, "server_initializing", "Models are still loading; please wait").ToJson(), 503));
            return;
        }
        reply(JsonResponse(JsonText(service->BuildModelsJson())));
    }, {drogon::Get});
    app.registerHandler("/v1/chat/completions", [service](const drogon::HttpRequestPtr& request, Reply&& reply) {
        try { service->Handle(request, reply, false); }
        catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/chat/completions status=" + std::to_string(error.httpStatus) +
                " code=" + error.code + (error.param.empty() ? std::string{} : (" param=" + error.param)) +
                " msg=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        }
        catch (const std::exception& e) {
            DefaultServerLog().Error("http", std::string("dispatch_failed POST /v1/chat/completions: ") + e.what());
            reply(JsonResponse(ApiError(500, "request_dispatch_failed", "Could not dispatch the request").ToJson(), 500));
        }
    }, {drogon::Post});
    app.registerHandler("/v1/completions", [service](const drogon::HttpRequestPtr& request, Reply&& reply) {
        try { service->Handle(request, reply, true); }
        catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/completions status=" + std::to_string(error.httpStatus) +
                " code=" + error.code + (error.param.empty() ? std::string{} : (" param=" + error.param)) +
                " msg=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        }
        catch (const std::exception& e) {
            DefaultServerLog().Error("http", std::string("dispatch_failed POST /v1/completions: ") + e.what());
            reply(JsonResponse(ApiError(500, "request_dispatch_failed", "Could not dispatch the request").ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/v1/audio/transcriptions", [service](const drogon::HttpRequestPtr& request, Reply&& reply) {
        try {
            if (!service->ready.load()) {
                throw ApiError(503, "server_initializing", "Models are still loading; please wait");
            }
            if (!service->asrWorker) {
                throw ApiError(503, "model_not_loaded", "No ASR model is loaded (--asr-model)");
            }
            auto parsed = std::make_shared<ParsedAsrHttp>(ParseAsrHttpRequest(request));
            const size_t audioBytesCount = parsed->audioBytes.size();
            auto sharedReply = std::make_shared<Reply>(std::move(reply));
            const auto jobId = service->mediaJobs.Reserve(aila::server::MediaKind::Asr, "/v1/audio/transcriptions");
            if (!service->PostMediaJob([service, parsed, sharedReply, audioBytesCount, jobId] {
                service->mediaJobs.MarkRunning(jobId);
                const auto t0 = Clock::now();
                DefaultServerLog().Info("http",
                    "admitted POST /v1/audio/transcriptions bytes=" + std::to_string(audioBytesCount) +
                    " ext=" + parsed->filenameExt + " format=" + parsed->responseFormat);
                try {
                    const auto res = service->asrWorker->Transcribe(
                        parsed->audioBytes, parsed->filenameExt, parsed->language,
                        parsed->prompt, parsed->segmentSec, parsed->pastTextConditioning, parsed->temperature);
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Info("http",
                        "finished POST /v1/audio/transcriptions status=200 language=" + res.language +
                        " text_bytes=" + std::to_string(res.text.size()) +
                        " duration_ms=" + std::to_string(ms));
                    service->mediaJobs.MarkCompleted(jobId);
                    if (parsed->responseFormat == "text") {
                        auto resp = drogon::HttpResponse::newHttpResponse();
                        resp->setStatusCode(drogon::k200OK);
                        resp->setContentTypeString("text/plain; charset=utf-8");
                        resp->addHeader("Cache-Control", "no-store");
                        resp->setBody(res.text);
                        (*sharedReply)(resp);
                    } else {
                        Json::Value out(Json::objectValue);
                        out["text"] = res.text;
                        out["language"] = res.language;
                        out["duration_ms"] = Json::Int64(ms);
                        (*sharedReply)(JsonResponse(JsonText(out), 200));
                    }
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    service->mediaJobs.MarkFailed(jobId, err.Code());
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/audio/transcriptions status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    service->mediaJobs.MarkFailed(jobId, "asr_failed");
                    DefaultServerLog().Error("http", std::string("failed POST /v1/audio/transcriptions: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "asr_failed", err.what()).ToJson(), 500));
                }
            })) {
                service->mediaJobs.MarkRejected(jobId, "server_busy");
                throw ApiError(429, "server_busy", "Media worker queue is full; retry shortly");
            }
        } catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/audio/transcriptions status=" + std::to_string(error.httpStatus) +
                " error=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "asr_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/v1/audio/alignments", [service](const drogon::HttpRequestPtr& request, Reply&& reply) {
        try {
            if (!service->ready.load()) {
                throw ApiError(503, "server_initializing", "Models are still loading; please wait");
            }
            if (!service->alignWorker) {
                throw ApiError(503, "model_not_loaded", "No ForcedAligner model is loaded (--align-model)");
            }
            auto parsed = std::make_shared<ParsedAlignHttp>(ParseAlignHttpRequest(request));
            const size_t audioBytesCount = parsed->audioBytes.size();
            const size_t textLen = parsed->text.size();
            auto sharedReply = std::make_shared<Reply>(std::move(reply));
            const auto jobId = service->mediaJobs.Reserve(aila::server::MediaKind::Align, "/v1/audio/alignments");
            if (!service->PostMediaJob([service, parsed, sharedReply, audioBytesCount, textLen, jobId] {
                service->mediaJobs.MarkRunning(jobId);
                const auto t0 = Clock::now();
                DefaultServerLog().Info("http",
                    "admitted POST /v1/audio/alignments bytes=" + std::to_string(audioBytesCount) +
                    " ext=" + parsed->filenameExt + " chars=" + std::to_string(textLen) +
                    " language=" + parsed->language);
                try {
                    const auto res = service->alignWorker->Align(
                        parsed->audioBytes, parsed->filenameExt, parsed->text, parsed->language);
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Info("http",
                        "finished POST /v1/audio/alignments status=200 count=" + std::to_string(res.items.size()) +
                        " duration_ms=" + std::to_string(ms));
                    Json::Value out(Json::objectValue);
                    out["object"] = "audio.alignment";
                    out["model"] = service->MediaModelId("align");
                    out["text"] = res.text;
                    out["language"] = res.language;
                    out["count"] = Json::UInt64(res.items.size());
                    out["duration_ms"] = Json::Int64(ms);
                    Json::Value arr(Json::arrayValue);
                    for (const auto& it : res.items) {
                        Json::Value item(Json::objectValue);
                        item["text"] = it.text;
                        item["start_ms"] = it.startMs;
                        item["end_ms"] = it.endMs;
                        arr.append(std::move(item));
                    }
                    out["items"] = std::move(arr);
                    service->mediaJobs.MarkCompleted(jobId);
                    (*sharedReply)(JsonResponse(JsonText(out), 200));
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    service->mediaJobs.MarkFailed(jobId, err.Code());
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/audio/alignments status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    service->mediaJobs.MarkFailed(jobId, "align_failed");
                    DefaultServerLog().Error("http", std::string("failed POST /v1/audio/alignments: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "align_failed", err.what()).ToJson(), 500));
                }
            })) {
                service->mediaJobs.MarkRejected(jobId, "server_busy");
                throw ApiError(429, "server_busy", "Media worker queue is full; retry shortly");
            }
        } catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/audio/alignments status=" + std::to_string(error.httpStatus) +
                " error=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "align_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/v1/audio/speech", [service](const drogon::HttpRequestPtr& request, Reply&& reply) {
        try {
            if (!service->ready.load()) {
                throw ApiError(503, "server_initializing", "Models are still loading; please wait");
            }
            if (!service->ttsWorker) {
                throw ApiError(503, "model_not_loaded", "No TTS model is loaded (--tts-model)");
            }
            auto params = std::make_shared<TtsRequestParams>(ParseTtsHttpRequest(request));
            const size_t textLen = params->text.size();
            auto sharedReply = std::make_shared<Reply>(std::move(reply));
            const auto jobId = service->mediaJobs.Reserve(aila::server::MediaKind::Tts, "/v1/audio/speech");
            if (!service->PostMediaJob([service, params, sharedReply, textLen, jobId] {
                service->mediaJobs.MarkRunning(jobId);
                const auto t0 = Clock::now();
                DefaultServerLog().Info("http",
                    "admitted POST /v1/audio/speech chars=" + std::to_string(textLen) +
                    " format=" + params->format +
                    (params->voice.empty() ? "" : " speaker=" + params->voice));
                try {
                    auto res = service->ttsWorker->Synthesize(*params);
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Info("http",
                        "finished POST /v1/audio/speech status=200 bytes=" + std::to_string(res.audioBytes.size()) +
                        " duration_ms=" + std::to_string(ms));
                    auto resp = drogon::HttpResponse::newHttpResponse();
                    resp->setStatusCode(drogon::k200OK);
                    resp->setContentTypeString(params->format == "pcm" ? "application/octet-stream" : "audio/wav");
                    resp->addHeader("Cache-Control", "no-store");
                    resp->setBody(std::move(res.audioBytes));
                    service->mediaJobs.MarkCompleted(jobId);
                    (*sharedReply)(resp);
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    service->mediaJobs.MarkFailed(jobId, err.Code());
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/audio/speech status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    service->mediaJobs.MarkFailed(jobId, "tts_failed");
                    DefaultServerLog().Error("http", std::string("failed POST /v1/audio/speech: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "tts_failed", err.what()).ToJson(), 500));
                }
            })) {
                service->mediaJobs.MarkRejected(jobId, "server_busy");
                throw ApiError(429, "server_busy", "Media worker queue is full; retry shortly");
            }
        } catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/audio/speech status=" + std::to_string(error.httpStatus) +
                " error=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "tts_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/v1/vision/detections", [service](const drogon::HttpRequestPtr& request, Reply&& reply) {
        try {
            if (!service->ready.load()) {
                throw ApiError(503, "server_initializing", "Models are still loading; please wait");
            }
            if (!service->yoloWorker) {
                throw ApiError(503, "model_not_loaded", "No YOLO vision model is loaded (--yolo-model)");
            }
            auto parsed = std::make_shared<ParsedVisionHttp>(ParseVisionHttpRequest(request));
            const size_t imgBytes = parsed->imageBytes.size();
            auto sharedReply = std::make_shared<Reply>(std::move(reply));
            const auto jobId = service->mediaJobs.Reserve(aila::server::MediaKind::Vision, "/v1/vision/detections");
            if (!service->PostMediaJob([service, parsed, sharedReply, imgBytes, jobId] {
                service->mediaJobs.MarkRunning(jobId);
                const auto t0 = Clock::now();
                DefaultServerLog().Info("http",
                    "admitted POST /v1/vision/detections bytes=" + std::to_string(imgBytes) +
                    " confidence=" + std::to_string(parsed->confidence) +
                    " max_detections=" + std::to_string(parsed->maxDetections));
                try {
                    const auto detections = service->yoloWorker->DetectEncoded(
                        parsed->imageBytes, parsed->confidence, parsed->maxDetections);
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Info("http",
                        "finished POST /v1/vision/detections status=200 count=" + std::to_string(detections.size()) +
                        " duration_ms=" + std::to_string(ms));
                    Json::Value out(Json::objectValue);
                    out["object"] = "vision.detection.list";
                    out["model"] = service->MediaModelId("yolo");
                    out["count"] = Json::UInt64(detections.size());
                    out["duration_ms"] = Json::Int64(ms);
                    Json::Value arr(Json::arrayValue);
                    for (const auto& d : detections) {
                        Json::Value item(Json::objectValue);
                        item["x1"] = d.x1;
                        item["y1"] = d.y1;
                        item["x2"] = d.x2;
                        item["y2"] = d.y2;
                        item["confidence"] = d.confidence;
                        item["class_id"] = d.classId;
                        item["class_name"] = d.className;
                        arr.append(std::move(item));
                    }
                    out["detections"] = std::move(arr);
                    service->mediaJobs.MarkCompleted(jobId);
                    (*sharedReply)(JsonResponse(JsonText(out), 200));
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    service->mediaJobs.MarkFailed(jobId, err.Code());
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/vision/detections status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    service->mediaJobs.MarkFailed(jobId, "vision_failed");
                    DefaultServerLog().Error("http", std::string("failed POST /v1/vision/detections: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "vision_failed", err.what()).ToJson(), 500));
                }
            })) {
                service->mediaJobs.MarkRejected(jobId, "server_busy");
                throw ApiError(429, "server_busy", "Media worker queue is full; retry shortly");
            }
        } catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/vision/detections status=" + std::to_string(error.httpStatus) +
                " error=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "vision_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    if (options.enableWebUi) {
        const auto serveWebUi = [](const drogon::HttpRequestPtr& request, Reply&& reply) {
            if (request->path() == "/favicon.ico") {
                auto response = drogon::HttpResponse::newHttpResponse();
                response->setStatusCode(drogon::k204NoContent);
                response->addHeader("Cache-Control", "no-cache");
                reply(response);
                return;
            }
            const auto* asset = FindWebUiAsset(request->path());
            if (!asset) {
                reply(JsonResponse(ApiError(404, "not_found", "Unknown endpoint").ToJson(), 404));
                return;
            }
            auto response = drogon::HttpResponse::newHttpResponse();
            response->setStatusCode(drogon::k200OK);
            response->setContentTypeString(std::string(asset->contentType));
            if (asset->contentType == "font/woff2") {
                response->addHeader("Cache-Control", "public, max-age=86400, immutable");
            } else {
                response->addHeader("Cache-Control", "no-cache");
            }
            response->setBody(std::string(asset->body));
            reply(response);
        };
        for (const std::string_view route : AllWebUiAssetPaths()) {
            app.registerHandler(std::string(route), serveWebUi, {drogon::Get});
        }
        app.registerHandler("/favicon.ico", serveWebUi, {drogon::Get});
        app.registerHandler("/api/telemetry", [service](const drogon::HttpRequestPtr&, Reply&& reply) {
            DefaultServerLog().Verbose("http", "GET /api/telemetry");
            reply(JsonResponse(JsonText(service->TelemetryReport())));
        }, {drogon::Get});
        app.registerHandler("/api/cache/lock", [service](const drogon::HttpRequestPtr& request, Reply&& reply) {
            try {
                if (!service->ready.load()) {
                    throw ApiError(503, "server_initializing", "Models are still loading; please wait");
                }
                const auto& contentType = request->getHeader("content-type");
                if (ContentTypeBase(contentType) != "application/json") {
                    throw ApiError(415, "unsupported_media_type", "Use application/json");
                }
                simdjson::dom::parser parser;
                simdjson::dom::element root;
                simdjson::dom::object obj;
                const auto& body = request->body();
                if (parser.parse(body.data(), body.size()).get(root) != simdjson::SUCCESS ||
                    root.get_object().get(obj) != simdjson::SUCCESS) {
                    throw ApiError(400, "invalid_json", "Expected a valid JSON object");
                }
                bool hasLocked = false;
                bool locked = false;
                std::optional<uint64_t> sessionIdOpt;
                std::optional<uint64_t> idOpt;
                for (auto field : obj) {
                    const std::string_view key = field.key;
                    if (key == "locked") {
                        if (hasLocked) {
                            throw ApiError(400, "invalid_parameter", "Duplicate field 'locked'", "locked");
                        }
                        bool b = false;
                        if (field.value.get_bool().get(b) != simdjson::SUCCESS) {
                            throw ApiError(400, "invalid_parameter", "locked must be a boolean", "locked");
                        }
                        hasLocked = true;
                        locked = b;
                    } else if (key == "session_id" || key == "id") {
                        if ((key == "session_id" && sessionIdOpt) || (key == "id" && idOpt)) {
                            throw ApiError(400, "invalid_parameter", "Duplicate field '" + std::string(key) + "'", std::string(key));
                        }
                        uint64_t sid = 0;
                        if (field.value.is_uint64()) {
                            if (field.value.get_uint64().get(sid) != simdjson::SUCCESS || sid == 0) {
                                throw ApiError(400, "invalid_parameter", "session_id must be a positive integer", std::string(key));
                            }
                        } else if (field.value.is_int64()) {
                            int64_t signedSid = 0;
                            if (field.value.get_int64().get(signedSid) != simdjson::SUCCESS || signedSid <= 0) {
                                throw ApiError(400, "invalid_parameter", "session_id must be a positive integer", std::string(key));
                            }
                            sid = static_cast<uint64_t>(signedSid);
                        } else {
                            throw ApiError(400, "invalid_parameter", "session_id must be a positive integer", std::string(key));
                        }
                        if (key == "session_id") sessionIdOpt = sid;
                        else idOpt = sid;
                    } else {
                        throw ApiError(400, "invalid_parameter", "Unknown field: " + std::string(key), std::string(key));
                    }
                }
                if (!hasLocked) {
                    throw ApiError(400, "invalid_parameter", "Missing required boolean field 'locked'", "locked");
                }
                if (!sessionIdOpt && !idOpt) {
                    throw ApiError(400, "invalid_parameter", "Missing required 'session_id' (or 'id')", "session_id");
                }
                if (sessionIdOpt && idOpt && *sessionIdOpt != *idOpt) {
                    throw ApiError(400, "invalid_parameter", "Conflicting 'session_id' and 'id' values", "session_id");
                }
                const uint64_t targetId = sessionIdOpt ? *sessionIdOpt : *idOpt;
                std::string state;
                if (!service->SetSessionLock(targetId, locked, state)) {
                    throw ApiError(404, "not_found", "Session not found or already released");
                }
                Json::Value out(Json::objectValue);
                out["ok"] = true;
                out["session_id"] = Json::UInt64(targetId);
                out["locked"] = locked;
                out["state"] = state;
                reply(JsonResponse(JsonText(out)));
            } catch (const ApiError& error) {
                DefaultServerLog().Warn("http", std::string("POST /api/cache/lock rejected: ") + error.what());
                reply(JsonResponse(error.ToJson(), error.httpStatus));
            } catch (const std::exception& error) {
                reply(JsonResponse(ApiError(400, "invalid_request", std::string(error.what()).substr(0, 512)).ToJson(), 400));
            }
        }, {drogon::Post});
        app.registerHandler("/api/config", [service](const drogon::HttpRequestPtr&, Reply&& reply) {
            DefaultServerLog().Debug("http", "GET /api/config");
            Json::Value report = service->GetConfigReport();
            report["initializing"] = !service->ready.load();
            reply(JsonResponse(JsonText(report)));
        }, {drogon::Get});
        app.registerHandler("/api/config", [service](const drogon::HttpRequestPtr& request, Reply&& reply) {
            try {
                if (!service->ready.load()) {
                    throw ApiError(503, "server_initializing", "Models are still loading; please wait");
                }
                const auto& contentType = request->getHeader("content-type");
                if (ContentTypeBase(contentType) != "application/json") {
                    throw ApiError(415, "unsupported_media_type", "Use application/json");
                }
                reply(JsonResponse(JsonText(service->UpdateConfig(request->body()))));
            } catch (const ApiError& error) {
                DefaultServerLog().Warn("config", std::string("POST /api/config rejected: ") + error.what());
                reply(JsonResponse(error.ToJson(), error.httpStatus));
            } catch (const std::exception& error) {
                DefaultServerLog().Error("config", std::string("POST /api/config failed: ") + error.what());
                reply(JsonResponse(ApiError(500, "config_save_failed", std::string(error.what()).substr(0, 512)).ToJson(), 500));
            }
        }, {drogon::Post});
        app.registerHandler("/api/restart", [service, &app, &stopRequested](const drogon::HttpRequestPtr& request, Reply&& reply) {
            try {
                if (!service->ready.load()) {
                    throw ApiError(503, "server_initializing", "Models are still loading; please wait");
                }
                if (service->stopping.load()) {
                    throw ApiError(503, "server_stopping", "Server is stopping");
                }
                const auto& contentType = request->getHeader("content-type");
                if (ContentTypeBase(contentType) != "application/json") {
                    throw ApiError(415, "unsupported_media_type", "Use application/json");
                }
                const Json::Value out = service->RequestRestart(request->body());
                DefaultServerLog().Info("server",
                    "Restart requested via /api/restart (target=" + out["host"].asString() + ":" +
                    std::to_string(out["port"].asUInt()) + ")");
                reply(JsonResponse(JsonText(out), 202));
                app.getLoop()->runAfter(0.15, [&stopRequested] { stopRequested.store(true); });
            } catch (const ApiError& error) {
                DefaultServerLog().Warn("server", std::string("POST /api/restart rejected: ") + error.what());
                reply(JsonResponse(error.ToJson(), error.httpStatus));
            } catch (const std::exception& error) {
                DefaultServerLog().Error("server", std::string("POST /api/restart failed: ") + error.what());
                reply(JsonResponse(ApiError(500, "restart_failed", std::string(error.what()).substr(0, 512)).ToJson(), 500));
            }
        }, {drogon::Post});
        app.registerHandler("/api/logs", [](const drogon::HttpRequestPtr& request, Reply&& reply) {
            try {
                uint64_t since = 0;
                const auto& sinceStr = request->getParameter("since");
                if (!sinceStr.empty()) {
                    const auto res = std::from_chars(sinceStr.data(), sinceStr.data() + sinceStr.size(), since);
                    if (res.ec != std::errc{} || res.ptr != sinceStr.data() + sinceStr.size()) {
                        throw ApiError(400, "invalid_parameter", "since must be an unsigned integer", "since");
                    }
                }
                size_t limit = 200;
                const auto& limitStr = request->getParameter("limit");
                if (!limitStr.empty()) {
                    size_t parsedLimit = 0;
                    const auto res = std::from_chars(limitStr.data(), limitStr.data() + limitStr.size(), parsedLimit);
                    if (res.ec != std::errc{} || res.ptr != limitStr.data() + limitStr.size() ||
                        parsedLimit < 1 || parsedLimit > ServerLog::kDefaultMaxEntries) {
                        throw ApiError(400, "invalid_parameter", "limit must be in 1..500", "limit");
                    }
                    limit = parsedLimit;
                }
                std::optional<aila::LogLevel> minLevel;
                const auto& levelStr = request->getParameter("level");
                if (!levelStr.empty()) {
                    minLevel = TryParseLogLevel(levelStr);
                    if (!minLevel) {
                        throw ApiError(400, "invalid_parameter", "Invalid log level filter", "level");
                    }
                }
                DefaultServerLog().Verbose("http", "GET /api/logs");
                reply(JsonResponse(JsonText(DefaultServerLog().QueryJson(since, limit, minLevel))));
            } catch (const ApiError& error) {
                DefaultServerLog().Warn("http", std::string("GET /api/logs rejected: ") + error.what());
                reply(JsonResponse(error.ToJson(), error.httpStatus));
            }
        }, {drogon::Get});
    }
    std::mutex initSyncMutex;
    std::condition_variable initSyncCv;
    bool loopStarted = false;
    std::exception_ptr initException;
    std::atomic<bool> workerFaultExit{false};
    const auto exitOnFaultEnv = ReadProcessEnvUtf8("AILA_SERVER_EXIT_ON_WORKER_FAULT");
    const bool exitOnWorkerFault = exitOnFaultEnv &&
        (*exitOnFaultEnv == "1" || *exitOnFaultEnv == "true" || *exitOnFaultEnv == "TRUE");
    std::atomic<bool> appEnded{false}, shutdownSucceeded{false};

    app.registerBeginningAdvice([service, &initSyncMutex, &initSyncCv, &loopStarted] {
        {
            std::lock_guard<std::mutex> lock(initSyncMutex);
            loopStarted = true;
        }
        initSyncCv.notify_all();
        DefaultServerLog().Info("server",
            "HTTP server bound on http://" + service->options.host + ":" +
            std::to_string(service->options.port) + " (initializing models)");
        if (service->options.openBrowser && service->options.enableWebUi) {
            const std::string urlUtf8 = BuildBrowserLaunchUrl(service->options.host, service->options.port);
#ifndef _WIN32
            // Best effort: hand the URL to the desktop's opener and reap it
            // off the event loop so a missing xdg-open never blocks startup.
            std::thread([urlUtf8] {
                std::string program = "xdg-open";
                std::string url = urlUtf8;
                char* argv[] = {program.data(), url.data(), nullptr};
                pid_t pid = -1;
                if (posix_spawnp(&pid, "xdg-open", nullptr, nullptr, argv, environ) == 0) {
                    int status = 0;
                    (void)waitpid(pid, &status, 0);
                }
            }).detach();
#else
            const std::wstring urlW = aila::win32::utf8_to_wide(urlUtf8, false);
            if (!urlW.empty()) {
                ShellExecuteW(nullptr, L"open", urlW.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            }
#endif
        }
    });
    app.addListener(options.host, options.port);

    std::thread initThread;
    std::thread shutdownThread;
    try {
        service->StartTelemetrySampling();
        initThread = std::thread([&] {
            auto finishInitSignal = [&] {
                {
                    std::lock_guard<std::mutex> lock(initSyncMutex);
                    service->initDone.store(true);
                }
                initSyncCv.notify_all();
            };
            std::vector<Service::LlmWorkerInstance> loadedWorkers;
            std::shared_ptr<MediaWorkerClient> loadedDiffusion;
            std::shared_ptr<MediaWorkerClient> loadedAsr;
            std::shared_ptr<MediaWorkerClient> loadedAlign;
            std::shared_ptr<MediaWorkerClient> loadedTts;
            std::shared_ptr<MediaWorkerClient> loadedYolo;
            try {
                {
                    std::unique_lock<std::mutex> lock(initSyncMutex);
                    initSyncCv.wait(lock, [&] { return loopStarted || stopRequested.load() || appEnded.load(); });
                }
                if (stopRequested.load() || appEnded.load()) {
                    service->SetInitProgress("stopping");
                    finishInitSignal();
                    return;
                }

                if (hasLlm && isDiffusionLlm) {
                    service->SetInitProgress("loading_llm", options.modelDirectory.u8string());
                    const uint32_t dgMaxSeq = std::min<uint32_t>(options.contextTokens, 2048);
                    DefaultServerLog().Info("worker:llm",
                        "Starting DiffusionGemma worker model=" + options.modelDirectory.u8string() +
                        " max_seq=" + std::to_string(dgMaxSeq) +
                        " warmup=" + (options.warmup ? "on" : "off"));
                    const auto loadStart = Clock::now();
                    loadedDiffusion = std::make_shared<MediaWorkerClient>(
                        "diffusion_gemma", options.workerExecutable, options.modelDirectory,
                        options.expectedBuildId, static_cast<int>(dgMaxSeq), DefaultServerLog());
                    {
                        std::vector<aila::runtime::EnvironmentDelta> launchDeltas;
                        AppendDeviceSelectorDelta(launchDeltas, options.llmDeviceSelector);
                        AppendDFlash2ScrubDeltas(launchDeltas);
                        loadedDiffusion->Start(mediaLogLevel, launchDeltas);
                    }
                    const auto loadMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - loadStart).count();
                    const auto releaseEnv = ReadProcessEnvUtf8("AILA_DG_RELEASE_VISION");
                    const bool releaseVision = releaseEnv && (*releaseEnv == "1" || *releaseEnv == "true" || *releaseEnv == "TRUE");
                    const bool visionEnabled = !releaseVision;
                    DefaultServerLog().Info("worker:llm",
                        "DiffusionGemma worker ready in " + std::to_string(loadMs) + " ms (max_seq=" +
                        std::to_string(dgMaxSeq) + ", vision=" + (visionEnabled ? "on" : "off") + ")");
                    service->PublishDiffusionWorker(std::move(loadedDiffusion), visionEnabled, dgMaxSeq);
                } else if (hasLlm) {
                    service->SetInitProgress("loading_llm", options.modelDirectory.u8string());
                    auto loadedTokenizer = std::make_shared<Tokenizer>();
                    if (!loadedTokenizer->load(options.modelDirectory.u8string())) {
                        throw std::runtime_error("Could not load the model tokenizer");
                    }
                    if (stopRequested.load()) {
                        service->SetInitProgress("stopping");
                        finishInitSignal();
                        return;
                    }

                    host::InferenceClientOptions clientOptions;
                    clientOptions.limits.maxActiveRequests = options.maxSessions;
                    clientOptions.limits.maxSessions = options.SessionCapacity();
                    clientOptions.limits.maxPromptTokens = options.contextTokens;
                    clientOptions.limits.maxAttachmentBytes = std::max(clientOptions.limits.maxAttachmentBytes,
                        options.contextTokens * uint32_t{sizeof(int32_t)});
                    const uint32_t negotiatedMaxGenerated = options.contextTokens > 1
                        ? std::min<uint32_t>(wire::kExtendedMaxGeneratedTokensV2, options.contextTokens - 1)
                        : 1;
                    clientOptions.limits.maxGeneratedTokens = negotiatedMaxGenerated;
                    clientOptions.limits.maxPrefillChunkSize = std::min(options.prefillChunkSize, options.contextTokens);
                    clientOptions.limits.maxOutstandingTokens = std::max(clientOptions.limits.maxOutstandingTokens,
                        uint64_t(options.maxSessions) * (options.contextTokens + negotiatedMaxGenerated));
                    if (options.contextTokens > wire::hard_limits().maxPromptTokens) {
                        clientOptions.limits.maxIngressBytes = wire::kExtendedMaxIngressBytes;
                    }
                    clientOptions.maxDecodeBatchSize = options.maxDecodeBatchSize;
                    clientOptions.handshakeTimeout = 10s;
                    clientOptions.commandTimeout = 120s;
                    clientOptions.shutdownTimeout = 30s;
                    if (std::find(clientOptions.requiredCapabilities.begin(), clientOptions.requiredCapabilities.end(), llmCapability) ==
                        clientOptions.requiredCapabilities.end()) clientOptions.requiredCapabilities.emplace_back(llmCapability);
                    clientOptions.requiredCapabilities.emplace_back("allocation_limits_v1");
                    if (options.reuseSessions) clientOptions.requiredCapabilities.emplace_back("session_context_v1");
                    if (options.backend == "qwen35_nf4" || options.backend == "qwen35_bf16") {
                        clientOptions.requiredCapabilities.emplace_back("vision_chat_v1");
                    }
                    if (options.memorySampleInterval != 0ms) clientOptions.requiredCapabilities.emplace_back("runtime_memory_v1");

                    struct PlannedWorker {
                        Service::WorkerRole role = Service::WorkerRole::Unified;
                        std::string selector;
                        std::string logSource;
                        std::string diagSuffix;
                        uint32_t maxSessions = 4;
                        uint32_t sessionCapacity = 4;
                        uint32_t maxDecodeBatchSize = 1;
                        uint32_t prefillChunkSize = 512;
                    };
                    std::vector<PlannedWorker> plannedWorkers;
                    if (options.IsPdMode()) {
                        auto addCap = [&](const char* cap) {
                            if (std::find(clientOptions.requiredCapabilities.begin(),
                                          clientOptions.requiredCapabilities.end(), cap) ==
                                clientOptions.requiredCapabilities.end()) {
                                clientOptions.requiredCapabilities.emplace_back(cap);
                            }
                        };
                        addCap("session_state_transfer_v1");
                        addCap("prefill_only_v1");
                        addCap("session_context_v1");

                        const uint32_t pChunk = std::min<uint32_t>(
                            std::max<uint32_t>(options.prefillChunkSize, 2048u), options.contextTokens);
                        const uint32_t dChunk = std::min<uint32_t>(options.prefillChunkSize, options.contextTokens);
                        for (size_t pi = 0; pi < options.pdPrefillDeviceSelectors.size(); ++pi) {
                            plannedWorkers.push_back({
                                Service::WorkerRole::Prefill,
                                options.pdPrefillDeviceSelectors[pi],
                                "worker:prefill:" + std::to_string(pi),
                                ".pd_p" + std::to_string(pi),
                                options.pdPrefillSessions,
                                options.pdPrefillSessions,
                                1u,
                                pChunk
                            });
                        }
                        for (size_t di = 0; di < options.pdDecodeDeviceSelectors.size(); ++di) {
                            plannedWorkers.push_back({
                                Service::WorkerRole::Decode,
                                options.pdDecodeDeviceSelectors[di],
                                "worker:decode:" + std::to_string(di),
                                ".pd_d" + std::to_string(di),
                                options.maxSessions,
                                options.SessionCapacity(),
                                options.maxDecodeBatchSize,
                                dChunk
                            });
                        }
                    } else if (!options.dpDeviceSelectors.empty()) {
                        const uint32_t chunk = std::min<uint32_t>(options.prefillChunkSize, options.contextTokens);
                        for (size_t wi = 0; wi < options.dpDeviceSelectors.size(); ++wi) {
                            plannedWorkers.push_back({
                                Service::WorkerRole::Unified,
                                options.dpDeviceSelectors[wi],
                                "worker:llm:" + std::to_string(wi),
                                ".dp" + std::to_string(wi),
                                options.maxSessions,
                                options.SessionCapacity(),
                                options.maxDecodeBatchSize,
                                chunk
                            });
                        }
                    } else {
                        const uint32_t chunk = std::min<uint32_t>(options.prefillChunkSize, options.contextTokens);
                        plannedWorkers.push_back({
                            Service::WorkerRole::Unified,
                            options.llmDeviceSelector,
                            "worker:llm",
                            {},
                            options.maxSessions,
                            options.SessionCapacity(),
                            options.maxDecodeBatchSize,
                            chunk
                        });
                    }
                    const size_t numWorkers = plannedWorkers.size();
                    loadedWorkers.resize(numWorkers);
                    std::vector<std::optional<std::pair<int, int>>> workerCpuSlices(numWorkers);
                    const bool multiGpuCpuPartitionCandidate =
                        numWorkers > 1 && (options.IsPdMode() || !options.dpDeviceSelectors.empty());
                    if (multiGpuCpuPartitionCandidate) {
                        const bool cpuPartitionExplicit =
                            options.env.find("AILA_Q4E_CPU_CORE_BASE") != options.env.end() ||
                            options.env.find("AILA_Q4E_CPU_CORE_COUNT") != options.env.end() ||
                            ReadProcessEnvUtf8("AILA_Q4E_CPU_CORE_BASE").has_value() ||
                            ReadProcessEnvUtf8("AILA_Q4E_CPU_CORE_COUNT").has_value();
                        if (!cpuPartitionExplicit) {
                            const int physCores = QueryHostPhysicalCoreCount();
                            if (physCores >= static_cast<int>(numWorkers) * 4) {
                                for (size_t wi = 0; wi < numWorkers; ++wi) {
                                    const int base = static_cast<int>((wi * static_cast<size_t>(physCores)) / numWorkers);
                                    const int end = static_cast<int>(((wi + 1) * static_cast<size_t>(physCores)) / numWorkers);
                                    if (end - base >= 4) {
                                        workerCpuSlices[wi] = std::make_pair(base, end - base);
                                    }
                                }
                            }
                        }
                    }
                    if (numWorkers >= 2) {
                        uint64_t totalRamBytes = 0;
#ifdef _WIN32
                        MEMORYSTATUSEX mem{};
                        mem.dwLength = sizeof(mem);
                        if (GlobalMemoryStatusEx(&mem)) {
                            totalRamBytes = static_cast<uint64_t>(mem.ullTotalPhys);
                        }
#else
                        std::ifstream meminfo("/proc/meminfo");
                        std::string line;
                        while (std::getline(meminfo, line)) {
                            if (line.rfind("MemTotal:", 0) == 0) {
                                std::istringstream iss(line.substr(9));
                                uint64_t kb = 0;
                                if (iss >> kb) totalRamBytes = kb * 1024ull;
                                break;
                            }
                        }
#endif
                        const bool pleHostRam = aila::env::read_flag("AILA_Q4E_PLE_HOST_RAM", false);
                        const char* mgModeName = options.IsPdMode() ? "pd" : "dp";
                        for (const auto& w : aila::multigpu::EvaluateHostRamForMultiGpu(
                                 totalRamBytes, numWorkers, pleHostRam, mgModeName)) {
                            DefaultServerLog().Warn("server", w);
                        }
                    }

                    const auto loadStart = Clock::now();
                    std::vector<std::exception_ptr> workerErrors(numWorkers);
                    auto startOneWorker = [&](size_t wi) {
                        try {
                            const auto& pw = plannedWorkers[wi];
                            host::InferenceClientOptions wClientOpts = clientOptions;
                            wClientOpts.limits.maxActiveRequests = pw.maxSessions;
                            wClientOpts.limits.maxSessions = pw.sessionCapacity;
                            wClientOpts.limits.maxPrefillChunkSize = pw.prefillChunkSize;
                            wClientOpts.limits.maxOutstandingTokens = std::max(
                                wClientOpts.limits.maxOutstandingTokens,
                                uint64_t(pw.maxSessions) * (options.contextTokens + negotiatedMaxGenerated));
                            wClientOpts.maxDecodeBatchSize = pw.maxDecodeBatchSize;
                            if (workerCpuSlices[wi]) {
                                wClientOpts.environmentOverrides.emplace_back(
                                    "AILA_Q4E_CPU_CORE_BASE", std::to_string(workerCpuSlices[wi]->first));
                                wClientOpts.environmentOverrides.emplace_back(
                                    "AILA_Q4E_CPU_CORE_COUNT", std::to_string(workerCpuSlices[wi]->second));
                            }
                            if (options.IsPdMode() && pw.role == Service::WorkerRole::Prefill) {
                                const int defaultPrewarmDecode = options.reuseSessions
                                    ? std::min<int>(4, std::max<int>(1, static_cast<int>(pw.sessionCapacity)))
                                    : 0;
                                const int prewarmDecode = std::max(0, aila::env::read_int(
                                    "AILA_PD_PREWARM_DECODE_SESSIONS", defaultPrewarmDecode));
                                wClientOpts.environmentOverrides.emplace_back(
                                    "AILA_PD_PREWARM_SHM_POOL", prewarmDecode > 0 ? "1" : "0");
                                wClientOpts.environmentOverrides.emplace_back(
                                    "AILA_PD_PREWARM_DECODE_SESSIONS", std::to_string(prewarmDecode));
                            }

                            host::InferenceModelOptions wModelOpts;
                            wModelOpts.maxSequenceLength = options.contextTokens;
                            wModelOpts.maxSessions = pw.sessionCapacity;
                            wModelOpts.kvType = options.kvType;
                            wModelOpts.allocationLimits = wire::AllocationLimits{
                                options.maxDeviceBytes, options.maxPinnedHostBytes, options.maxSessionHostBytes};

                            DefaultServerLog().Info(pw.logSource,
                                "Starting LLM worker (" + std::string(Service::WorkerRoleName(pw.role)) + "): " +
                                options.workerExecutable.u8string() +
                                (pw.selector.empty() ? std::string{} : " device_selector=" + pw.selector) +
                                " sessions=" + std::to_string(pw.maxSessions) +
                                " prefill_chunk=" + std::to_string(pw.prefillChunkSize));
                            std::shared_ptr<host::InferenceClient> wClient;
                            {
                                AppendDeviceSelectorDelta(wClientOpts.environmentDeltas, pw.selector);
                                if (options.IsPdMode()) {
                                    AppendProcessEnvDelta(wClientOpts.environmentDeltas, "AILA_MULTIGPU_MODE", "pd");
                                } else if (!options.dpDeviceSelectors.empty()) {
                                    AppendProcessEnvDelta(wClientOpts.environmentDeltas, "AILA_MULTIGPU_MODE", "dp");
                                }
                                if (pw.role == Service::WorkerRole::Prefill) {
                                    AppendPdPrefillDeltas(wClientOpts.environmentDeltas);
                                }
                                wClient = host::InferenceClient::Start(
                                    options.workerExecutable.parent_path(), options.workerExecutable,
                                    options.expectedBuildId, wClientOpts);
                            }
                            auto wLog = std::make_unique<WorkerLogCapture>(wClient, pw.logSource, pw.diagSuffix);
                            loadedWorkers[wi].index = wi;
                            loadedWorkers[wi].role = pw.role;
                            loadedWorkers[wi].maxSessions = pw.maxSessions;
                            loadedWorkers[wi].sessionCapacity = pw.sessionCapacity;
                            loadedWorkers[wi].prefillChunkSize = pw.prefillChunkSize;
                            loadedWorkers[wi].deviceSelector = pw.selector;
                            loadedWorkers[wi].logSource = pw.logSource;
                            loadedWorkers[wi].client = wClient;
                            loadedWorkers[wi].workerLog = std::move(wLog);

                            DefaultServerLog().Info(pw.logSource,
                                "Loading LLM model backend=" + options.backend + " kv_type=" + options.kvType +
                                " path=" + options.modelDirectory.u8string() + " warmup=" + (options.warmup ? "on" : "off"));

                            std::shared_ptr<host::InferenceModel> wModel;
                            if (options.backend == "qwen3_nf4") wModel = wClient->LoadQwen3(options.modelDirectory.u8string(), wModelOpts, 10min);
                            else if (options.backend == "qwen3_bf16") wModel = wClient->LoadQwen3Bf16(options.modelDirectory.u8string(), wModelOpts, 10min);
                            else if (options.backend == "qwen35_nf4") wModel = wClient->LoadQwen35(options.modelDirectory.u8string(), wModelOpts, 10min);
                            else if (options.backend == "qwen35_bf16") wModel = wClient->LoadQwen35Bf16(options.modelDirectory.u8string(), wModelOpts, 10min);
                            else if (options.backend == "qwen4exp_nf4") wModel = wClient->LoadQwen4Exp(options.modelDirectory.u8string(), wModelOpts, 10min);
                            else if (options.backend == "muse_glimmer_mlx4") wModel = wClient->LoadMuseGlimmer(options.modelDirectory.u8string(), wModelOpts, 10min);
                            else if (options.backend == "mistral_large5_mxfp4") wModel = wClient->LoadMistralLarge5(options.modelDirectory.u8string(), wModelOpts, 10min);
                            else throw std::invalid_argument("Unsupported server model backend: " + options.backend);

                            if (loadedTokenizer->vocab_size() <= 0 || static_cast<uint32_t>(loadedTokenizer->vocab_size()) > wModel->Info().vocabSize)
                                throw std::runtime_error("Tokenizer vocabulary does not fit the loaded model");
                            if (options.IsPdMode() && options.reuseSessions) {
                                const int defaultPrewarmDecode = std::min<int>(4, std::max<int>(1, static_cast<int>(pw.sessionCapacity)));
                                const int prewarmDecode = std::max(0, aila::env::read_int("AILA_PD_PREWARM_DECODE_SESSIONS", defaultPrewarmDecode));
                                size_t prewarmCount = 0;
                                if (pw.role == Service::WorkerRole::Decode) {
                                    prewarmCount = std::min<size_t>(static_cast<size_t>(prewarmDecode), pw.sessionCapacity);
                                } else if (pw.role == Service::WorkerRole::Prefill && prewarmDecode > 0 && pw.sessionCapacity > 0) {
                                    prewarmCount = 1u;
                                }
                                if (prewarmCount > 0) {
                                    const auto preT0 = Clock::now();
                                    size_t created = 0;
                                    try {
                                        for (size_t si = 0; si < prewarmCount; ++si) {
                                            auto preSess = wModel->CreateSession(30s);
                                            Service::CachedSession idle{};
                                            idle.session = std::move(preSess);
                                            loadedWorkers[wi].cachedSessions.push_back(std::move(idle));
                                            ++created;
                                        }
                                        const auto preMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - preT0).count();
                                        DefaultServerLog().Info(pw.logSource,
                                            "[PD] Pre-created " + std::to_string(created) + " idle session(s) in " +
                                            std::to_string(preMs) + " ms");
                                    } catch (const std::exception& preErr) {
                                        DefaultServerLog().Warn(pw.logSource,
                                            "[PD] Pre-create idle session stopped after " + std::to_string(created) +
                                            "/" + std::to_string(prewarmCount) + ": " + preErr.what());
                                    }
                                }
                            } else if (options.IsPipelineMode() && options.reuseSessions) {
                                const int defaultPrewarm = std::min<int>(4, static_cast<int>(pw.sessionCapacity));
                                const int prewarmSessions = std::max(0, aila::env::read_int_raw(
                                    "AILA_PP_PREWARM_SESSIONS", defaultPrewarm));
                                size_t prewarmCount = 0;
                                if (pw.sessionCapacity > 0) {
                                    prewarmCount = std::min<size_t>(
                                        static_cast<size_t>(prewarmSessions), pw.sessionCapacity);
                                }
                                if (prewarmCount > 0) {
                                    const auto preT0 = Clock::now();
                                    size_t created = 0;
                                    try {
                                        for (size_t si = 0; si < prewarmCount; ++si) {
                                            auto preSess = wModel->CreateSession(30s);
                                            Service::CachedSession idle{};
                                            idle.session = std::move(preSess);
                                            loadedWorkers[wi].cachedSessions.push_back(std::move(idle));
                                            ++created;
                                        }
                                        const auto preMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                            Clock::now() - preT0).count();
                                        DefaultServerLog().Info(pw.logSource,
                                            "[PP] Pre-created " + std::to_string(created) +
                                            " idle session(s) in " + std::to_string(preMs) + " ms");
                                    } catch (const std::exception& preErr) {
                                        DefaultServerLog().Warn(pw.logSource,
                                            "[PP] Pre-create idle session stopped after " + std::to_string(created) +
                                            "/" + std::to_string(prewarmCount) + ": " + preErr.what());
                                    }
                                }
                            }
                            loadedWorkers[wi].model = std::move(wModel);
                        } catch (...) {
                            workerErrors[wi] = std::current_exception();
                        }
                    };

                    // Default to staggered sequential loading across DP workers so
                    // worker 0 warms the OS page cache with sequential disk I/O and
                    // subsequent workers load from RAM cache without disk contention.
                    // Opt in to parallel startup with AILA_DP_PARALLEL_LOAD=1.
                    const bool parallelLoad = numWorkers > 1 && aila::env::read_flag("AILA_DP_PARALLEL_LOAD", false);
                    if (!parallelLoad) {
                        for (size_t wi = 0; wi < numWorkers; ++wi) {
                            if (stopRequested.load() || appEnded.load()) break;
                            if (numWorkers > 1) {
                                service->SetInitProgress("loading_llm",
                                    "worker " + std::to_string(wi + 1) + "/" + std::to_string(numWorkers) +
                                    " (" + std::string(Service::WorkerRoleName(plannedWorkers[wi].role)) + " " + plannedWorkers[wi].selector + ")");
                            }
                            startOneWorker(wi);
                            if (workerErrors[wi]) break;
                        }
                    } else {
                        std::vector<std::thread> loaders;
                        loaders.reserve(numWorkers);
                        for (size_t wi = 0; wi < numWorkers; ++wi) {
                            loaders.emplace_back(startOneWorker, wi);
                        }
                        for (auto& t : loaders) {
                            if (t.joinable()) t.join();
                        }
                    }
                    for (size_t wi = 0; wi < numWorkers; ++wi) {
                        if (workerErrors[wi]) std::rethrow_exception(workerErrors[wi]);
                    }

                    uint32_t minMaxSeq = options.contextTokens;
                    for (size_t wi = 0; wi < numWorkers; ++wi) {
                        const uint32_t wSeq = loadedWorkers[wi].model->Info().maxSequenceLength;
                        minMaxSeq = (wi == 0) ? wSeq : std::min(minMaxSeq, wSeq);
                    }
                    const uint32_t newCeiling = minMaxSeq > 1
                        ? std::min<uint32_t>(negotiatedMaxGenerated, minMaxSeq - 1)
                        : 1;
                    const auto loadMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - loadStart).count();
                    DefaultServerLog().Info("worker:llm",
                        "LLM model ready in " + std::to_string(loadMs) + " ms (workers=" + std::to_string(numWorkers) +
                        ", epoch=" + loadedWorkers.front().client->Snapshot().epoch +
                        ", max_seq=" + std::to_string(minMaxSeq) + ")");
                    service->PublishLlmWorkers(std::move(loadedWorkers), std::move(loadedTokenizer), newCeiling);
                }

                auto startMediaWorker = [&](std::shared_ptr<MediaWorkerClient>& holder,
                                            const std::string& modality,
                                            const std::filesystem::path& modelDir,
                                            int maxSeq) {
                    if (modelDir.empty() || stopRequested.load()) return;
                    service->SetInitProgress("loading_" + modality, modelDir.u8string());
                    DefaultServerLog().Info("worker:" + modality,
                        "Starting " + modality + " worker model=" + modelDir.u8string() +
                        " max_seq=" + std::to_string(maxSeq) +
                        (options.mediaDeviceSelector.empty() ? std::string{} : " device_selector=" + options.mediaDeviceSelector));
                    const auto t0 = Clock::now();
                    holder = std::make_shared<MediaWorkerClient>(
                        modality, options.workerExecutable, modelDir, options.expectedBuildId,
                        maxSeq, DefaultServerLog());
                    {
                        std::vector<aila::runtime::EnvironmentDelta> launchDeltas;
                        AppendDeviceSelectorDelta(launchDeltas, options.mediaDeviceSelector);
                        AppendDFlash2ScrubDeltas(launchDeltas);
                        holder->Start(mediaLogLevel, launchDeltas);
                    }
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Info("worker:" + modality,
                        modality + " worker ready in " + std::to_string(ms) + " ms");
                    service->PublishMediaWorker(modality, std::move(holder));
                };

                startMediaWorker(loadedAsr, "asr", options.asrModelDirectory, static_cast<int>(options.asrMaxSeq));
                startMediaWorker(loadedAlign, "align", options.alignModelDirectory, static_cast<int>(options.alignMaxSeq));
                startMediaWorker(loadedTts, "tts", options.ttsModelDirectory, static_cast<int>(options.ttsMaxSeq));
                startMediaWorker(loadedYolo, "yolo", options.yoloModelDirectory, 1);

                if (stopRequested.load() || appEnded.load()) {
                    service->SetInitProgress("stopping");
                    finishInitSignal();
                    return;
                }

                service->StartMemorySampling();
                service->SetInitProgress("ready");
                service->ready.store(true);

                const Json::Value ready = service->BuildReadyEventJson();
                DefaultServerLog().Info("server",
                    "HTTP server listening on http://" + ready["address"].asString() + ":" +
                    std::to_string(ready["port"].asUInt()) + " (ready)");
                if (!options.tui) {
                    std::cout << JsonText(ready) << std::endl;
                }
                finishInitSignal();
            } catch (const std::exception& error) {
                for (auto& w : loadedWorkers) {
                    if (w.client) {
                        try { w.client->Shutdown(5s); } catch (...) {}
                    }
                    w.workerLog.reset();
                }
                if (loadedDiffusion) loadedDiffusion->Shutdown();
                if (loadedAsr) loadedAsr->Shutdown();
                if (loadedAlign) loadedAlign->Shutdown();
                if (loadedTts) loadedTts->Shutdown();
                if (loadedYolo) loadedYolo->Shutdown();
                initException = std::current_exception();
                service->SetInitFailed(error.what());
                finishInitSignal();
                stopRequested.store(true);
            } catch (...) {
                for (auto& w : loadedWorkers) {
                    if (w.client) {
                        try { w.client->Shutdown(5s); } catch (...) {}
                    }
                    w.workerLog.reset();
                }
                if (loadedDiffusion) loadedDiffusion->Shutdown();
                if (loadedAsr) loadedAsr->Shutdown();
                if (loadedAlign) loadedAlign->Shutdown();
                if (loadedTts) loadedTts->Shutdown();
                if (loadedYolo) loadedYolo->Shutdown();
                initException = std::current_exception();
                service->SetInitFailed("Unknown initialization error");
                finishInitSignal();
                stopRequested.store(true);
            }
        });

        shutdownThread = std::thread([&] {
            auto lastFaultCheck = Clock::now();
            int consecutiveDeadPolls = 0;
            while (!stopRequested.load() && !appEnded.load()) {
                if (!options.shutdownFile.empty()) {
                    std::error_code error;
                    if (std::filesystem::exists(options.shutdownFile, error)) stopRequested.store(true);
                }
                if (exitOnWorkerFault) {
                    const auto now = Clock::now();
                    if (now - lastFaultCheck >= 500ms) {
                        lastFaultCheck = now;
                        if (service->ready.load() && !service->stopping.load() && service->LlmDomainDead()) {
                            // Wait two polls (~0.5-1.0 s) so any in-flight error response flushes cleanly.
                            if (++consecutiveDeadPolls >= 2) {
                                DefaultServerLog().Error("worker:llm",
                                    "LLM worker domain is faulted or closed; exiting for supervisor restart");
                                workerFaultExit.store(true);
                                stopRequested.store(true);
                            }
                        } else {
                            consecutiveDeadPolls = 0;
                        }
                    }
                }
                std::this_thread::sleep_for(25ms);
            }
            {
                std::unique_lock<std::mutex> lock(initSyncMutex);
                initSyncCv.wait(lock, [&] { return service->initDone.load(); });
            }
            DefaultServerLog().Info("server", "Shutdown requested; draining active requests and workers");
            service->BeginShutdown();
            shutdownSucceeded.store(service->FinishShutdown());
            if (!appEnded.load()) app.getLoop()->queueInLoop([&app] { app.quit(); });
        });
    } catch (...) {
        appEnded.store(true);
        stopRequested.store(true);
        initSyncCv.notify_all();
        if (initThread.joinable()) initThread.join();
        if (shutdownThread.joinable()) shutdownThread.join();
        service->StopMemorySampling();
        throw;
    }

    try { app.run(); }
    catch (...) {
        appEnded.store(true);
        stopRequested.store(true);
        initSyncCv.notify_all();
        if (initThread.joinable()) initThread.join();
        if (shutdownThread.joinable()) shutdownThread.join();
        throw;
    }
    appEnded.store(true);
    stopRequested.store(true);
    initSyncCv.notify_all();
    if (initThread.joinable()) initThread.join();
    if (shutdownThread.joinable()) shutdownThread.join();
    if (initException) {
        DefaultServerLog().CloseFile();
        std::rethrow_exception(initException);
    }

    const auto report = service->Report();
    if (!options.reportFile.empty()) {
        if (!options.reportFile.parent_path().empty()) std::filesystem::create_directories(options.reportFile.parent_path());
        std::ofstream file(options.reportFile, std::ios::binary);
        file << JsonText(report) << '\n';
        file.close();
        if (!file) throw std::runtime_error("Could not write the server shutdown report");
    }
    DefaultServerLog().Info("server",
        std::string("AilaServer shutdown ") + (shutdownSucceeded.load() ? "complete" : "failed"));
    DefaultServerLog().CloseFile();
    if (!options.tui) {
        std::cout << "AilaServer shutdown " << (shutdownSucceeded.load() ? "complete" : "failed") << std::endl;
    }
    if (restartRequested) {
        *restartRequested = service->restartRequested.load();
    }
    if (workerFaultExit.load() && !service->restartRequested.load()) {
        return 3;
    }
    return shutdownSucceeded.load() ? 0 : 2;
}

} // namespace aila::server
