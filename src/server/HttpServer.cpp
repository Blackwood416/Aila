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
#include "server/ChatCodec.hpp"
#include "server/EnvCatalog.hpp"
#include "server/MediaWorkerClient.hpp"
#include "server/ServerConfig.hpp"
#include "server/ServerLog.hpp"
#include "server/SystemTelemetry.hpp"
#include "WebUiAssets.hpp"
#include "profile/Profiling.hpp"
#include "runtime/InferenceClient.hpp"
#include "utils/Tokenizer.hpp"
#include "utils/EnvUtils.hpp"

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

// P1 prefix-reuse diagnostics (AILA_SERVER_PREFIX_DIAG=1). The server runs at
// Warning level, so the lines are emitted as warnings; they never change the
// reuse decision itself.
// Serializes the temporary process-environment mutations made while launching
// worker processes (the Scoped* guards below). Recursive because the media
// launch nests the selector guard and the DFlash2 scrub guard.
inline std::recursive_mutex& WorkerLaunchEnvMutex() {
    static std::recursive_mutex mutex;
    return mutex;
}

// Temporarily applies a per-role ONEAPI_DEVICE_SELECTOR while a worker
// process is being launched. WorkerProcess / InferencePipeTransport snapshot
// the current process environment when building the child environment, so the
// selector only affects the child started inside this scope.
class ScopedDeviceSelector {
public:
    explicit ScopedDeviceSelector(std::string_view selector)
        : lock_(WorkerLaunchEnvMutex()) {
        saved_ = ReadProcessEnvUtf8("ONEAPI_DEVICE_SELECTOR");
        if (!selector.empty()) {
            SetProcessEnvUtf8("ONEAPI_DEVICE_SELECTOR", std::string(selector));
        }
    }
    ScopedDeviceSelector(const ScopedDeviceSelector&) = delete;
    ScopedDeviceSelector& operator=(const ScopedDeviceSelector&) = delete;
    ~ScopedDeviceSelector() {
        if (saved_.has_value()) {
            SetProcessEnvUtf8("ONEAPI_DEVICE_SELECTOR", *saved_);
        } else {
            UnsetProcessEnvUtf8("ONEAPI_DEVICE_SELECTOR");
        }
    }

private:
    std::unique_lock<std::recursive_mutex> lock_;
    std::optional<std::string> saved_;
};

// The server publishes AILA_DFLASH2_MODEL (and its QUANT/GPU_CODEBOOKS
// companions) into its own process environment for the LLM worker. Media
// workers (ASR/align/TTS/YOLO) inherit that environment, and the legacy
// engine init path treats a non-empty AILA_DFLASH2_MODEL as a request to
// initialize the DFlash2 drafter, which only Qwen4Exp/Qwen35Hybrid targets
// support - ASR init then fails outright. Scrub the three variables while a
// media worker process is being launched; the LLM worker is unaffected.
class ScopedDFlash2EnvScrub {
public:
    ScopedDFlash2EnvScrub()
        : lock_(WorkerLaunchEnvMutex()) {
        static constexpr std::string_view kKeys[] = {
            "AILA_DFLASH2_MODEL",
            "AILA_DFLASH2_QUANT",
            "AILA_DFLASH2_GPU_CODEBOOKS",
        };
        for (const std::string_view key : kKeys) {
            saved_.emplace_back(std::string(key), ReadProcessEnvUtf8(key));
            UnsetProcessEnvUtf8(key);
        }
    }
    ScopedDFlash2EnvScrub(const ScopedDFlash2EnvScrub&) = delete;
    ScopedDFlash2EnvScrub& operator=(const ScopedDFlash2EnvScrub&) = delete;
    ~ScopedDFlash2EnvScrub() {
        for (const auto& [key, value] : saved_) {
            if (value.has_value()) {
                SetProcessEnvUtf8(key, *value);
            } else {
                UnsetProcessEnvUtf8(key);
            }
        }
    }

private:
    std::unique_lock<std::recursive_mutex> lock_;
    std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};

bool prefix_diag_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("AILA_SERVER_PREFIX_DIAG");
        return value && std::atoi(value) != 0;
    }();
    return enabled;
}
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
    return path == "/" || path == "/index.html" || path == "/app.css" ||
           path == "/i18n.js" || path == "/markdown.js" || path == "/extras.js" ||
           path == "/monitor.js" || path == "/app.js" ||
           path == "/logo.svg" || path == "/banner.svg" || path == "/favicon.svg" || path == "/favicon.ico";
}

int64_t NowUnixMs() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

bool ParseAfterToken(std::string_view text, std::string_view token, double& out) noexcept {
    const size_t pos = text.find(token);
    if (pos == std::string_view::npos) return false;
    const size_t start = pos + token.size();
    if (start >= text.size()) return false;
    const char* begin = text.data() + start;
    char* end = nullptr;
    const double val = std::strtod(begin, &end);
    if (end == begin || !std::isfinite(val)) return false;
    out = val;
    return true;
}

bool ParseIntAfterToken(std::string_view text, std::string_view token, int64_t& out) noexcept {
    const size_t pos = text.find(token);
    if (pos == std::string_view::npos) return false;
    const size_t start = pos + token.size();
    if (start >= text.size()) return false;
    const char* begin = text.data() + start;
    char* end = nullptr;
    const long long val = std::strtoll(begin, &end, 10);
    if (end == begin) return false;
    out = static_cast<int64_t>(val);
    return true;
}

bool ParseStringAfterToken(std::string_view text, std::string_view token, std::string& out) {
    const size_t pos = text.find(token);
    if (pos == std::string_view::npos) return false;
    const size_t start = pos + token.size();
    if (start >= text.size()) return false;
    size_t end = start;
    while (end < text.size() && text[end] != ',' && text[end] != ')' &&
           text[end] != ' ' && text[end] != ';') {
        ++end;
    }
    if (end == start) return false;
    out.assign(text.data() + start, end - start);
    return true;
}

std::string TrimAsciiWhitespace(std::string_view text) {
    size_t start = 0;
    while (start < text.size() && (text[start] == ' ' || text[start] == '\t' || text[start] == '\r' || text[start] == '\n')) {
        ++start;
    }
    size_t end = text.size();
    while (end > start && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\r' || text[end - 1] == '\n')) {
        --end;
    }
    return std::string(text.substr(start, end - start));
}

std::string ContentTypeBase(std::string_view raw) {
    const auto delimiter = raw.find(';');
    std::string base = TrimAsciiWhitespace(raw.substr(0, delimiter));
    for (char& ch : base) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return base;
}

// Continuous drain of IPC v2 worker logs into ServerLog (and optional diagnostic file).
class WorkerLogCapture {
public:
    explicit WorkerLogCapture(std::shared_ptr<host::InferenceClient> client) {
        if (!client) return;
        const auto path = aila::env::read_string("AILA_SERVER_WORKER_LOG", "");
        if (!path.empty()) {
            file.open(std::filesystem::u8path(path), std::ios::binary);
            if (!file) throw std::runtime_error("Cannot open worker diagnostic log");
        }
        const int initLevel = std::max(0, static_cast<int>(DefaultServerLog().Level()));
        try { client->SetLogLevel(static_cast<uint32_t>(initLevel), 5s); } catch (...) {}
        reader = std::thread([this, client] {
            try {
                uint64_t dropped = 0;
                for (;;) {
                    const auto entry = client->ReadLog(stopping.load() ? 0ms : 50ms);
                    dropped = entry.droppedLogs;
                    if (entry.event) {
                        DefaultServerLog().Log(
                            ClampWorkerLogLevel(entry.event->level), "worker:llm", entry.event->message);
                        if (file.is_open()) file << entry.event->message << '\n';
                    }
                    if (entry.status == host::InferenceReadStatus::Closed ||
                        (stopping.load() && entry.status == host::InferenceReadStatus::Timeout)) break;
                }
                if (file.is_open()) file << "[WorkerLogCapture] host_dropped=" << dropped << '\n';
                if (dropped > 0) {
                    DefaultServerLog().Warn("worker:llm",
                        "Host log queue dropped " + std::to_string(dropped) + " worker log entry(ies)");
                }
            } catch (const std::exception& e) {
                if (file.is_open()) file << "[WorkerLogCapture] error=" << e.what() << '\n';
                DefaultServerLog().Warn("worker:llm", std::string("Log reader stopped: ") + e.what());
            }
        });
    }
    ~WorkerLogCapture() { stopping.store(true); if (reader.joinable()) reader.join(); }
private:
    std::ofstream file;
    std::atomic<bool> stopping{false};
    std::thread reader;
};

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

class JobPool final {
public:
    explicit JobPool(size_t count) : limit(count) {
        try {
            for (size_t index = 0; index < count; ++index) threads.emplace_back([this] { Run(); });
        } catch (...) { Stop(); throw; }
    }
    ~JobPool() { Stop(); }
    bool Post(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (stopping || jobs.size() >= limit) return false;
            jobs.push_back(std::move(job));
        }
        changed.notify_one();
        return true;
    }
    void Stop() noexcept {
        { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
        changed.notify_all();
        for (auto& thread : threads) if (thread.joinable()) thread.join();
        threads.clear();
    }
private:
    void Run() noexcept {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock, [&] { return stopping || !jobs.empty(); });
                if (jobs.empty()) return;
                job = std::move(jobs.front());
                jobs.pop_front();
            }
            try { job(); } catch (...) { /* Each admitted job owns its cleanup. */ }
        }
    }
    const size_t limit;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::function<void()>> jobs;
    std::vector<std::thread> threads;
    bool stopping = false;
};

class Service;

class RequestRun final : public std::enable_shared_from_this<RequestRun> {
public:
    RequestRun(std::shared_ptr<Service> owner, const trantor::TcpConnectionPtr& connection,
               Reply reply, std::string body, ChatIdentity identity);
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
    std::chrono::milliseconds idleTimeout{0};
    std::atomic<int64_t> deadlineNs{0};
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::string stagedFrame;
    std::string cancellationReason;
    bool framePending = false;
    std::atomic<bool> cancelled{false}, timedOut{false}, jobDone{false}, ioDone{false}, ioFailed{false}, deliveryComplete{false}, inferenceDone{false}, sessionLocked{false};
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
    uint64_t sessionId = 0;
    bool sessionLocked = false;
    uint64_t maxNewTokens = 0;
    uint64_t liveTokens = 0;
    std::deque<Clock::time_point> recentTokenTimes;
    double liveDecodeTokPerS = 0.0;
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
    };
    struct TakeSessionResult {
        std::shared_ptr<host::InferenceSession> session;
        std::vector<int32_t> cachedTokenIds;
        std::vector<VisionTokenSpan> cachedImageSpans;
        size_t cachedTokens = 0;
        size_t commonPrefix = 0;
        bool locked = false;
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
          pool(this->options.maxSessions), mediaPool(4),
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
        serviceStartedAt = Clock::now();
        engineTelemetry.isMoe = (this->options.backend == "qwen4exp_nf4" || this->options.backend == "diffusion_gemma_nf4");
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

    void PublishLlm(std::shared_ptr<host::InferenceClient> loadedClient,
                    std::unique_ptr<WorkerLogCapture> loadedLog,
                    std::shared_ptr<host::InferenceModel> loadedModel,
                    std::shared_ptr<const Tokenizer> loadedTokenizer,
                    uint32_t newCeiling) {
        std::lock_guard<std::mutex> lock(mutex);
        client = std::move(loadedClient);
        workerLog = std::move(loadedLog);
        model = std::move(loadedModel);
        tokenizer = std::move(loadedTokenizer);
        chat.maxContextTokens = model ? model->Info().maxSequenceLength : options.contextTokens;
        chat.maxPromptTokens = chat.maxContextTokens;
        chat.prefillChunkSize = std::min(options.prefillChunkSize, chat.maxPromptTokens);
        bool hasVision = false;
        if (model) {
            const auto& caps = model->Info().capabilities;
            hasVision = std::find(caps.begin(), caps.end(), "vision_input_v1") != caps.end();
        }
        chat.allowVision = hasVision;
        chat.maxVisionImages = client ? client->MaxVisionImages() : wire::kLegacyMaxVisionImages;
        chat.reasoningEffort = tokenizer
            ? chat::inspect_reasoning_effort_capabilities(tokenizer->chat_template())
            : chat::ReasoningEffortCapabilities{};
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

    // A faulted or closed LLM domain cannot recover in-process: every later
    // request is rejected with 503. Report it so a supervisor-managed server
    // can exit non-zero and restart cleanly when opted in.
    bool LlmDomainDead() const {
        std::shared_ptr<host::InferenceClient> snapClient;
        {
            std::lock_guard<std::mutex> lock(mutex);
            snapClient = client;
        }
        if (!snapClient) return false;
        const auto status = snapClient->Snapshot().status;
        return status == wire::DomainStatus::Faulted || status == wire::DomainStatus::Closed;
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

    std::pair<size_t, std::chrono::milliseconds> SnapshotTransportLimits() const {
        std::lock_guard<std::mutex> lock(mutex);
        return {options.streamBufferBytes, options.streamStallTimeout};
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
        std::shared_ptr<host::InferenceClient> llmClient;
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
                llmClient = client;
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
            if (llmClient && llmClient->Snapshot().status == wire::DomainStatus::Ready) {
                try { llmClient->SetLogLevel(static_cast<uint32_t>(workerLevel), 2s); }
                catch (const std::exception& e) {
                    DefaultServerLog().Warn("config", std::string("Failed pushing log_level to LLM worker: ") + e.what());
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

    // Remove a reusable session lease under the CPU lock; all RPC, reset,
    // truncate, and teardown work stays on the request job.
    TakeSessionResult TakeSession(const std::vector<int32_t>& prompt,
                                  const std::vector<VisionTokenSpan>& promptSpans = {},
                                  bool allowFullMatch = false,
                                  bool forceEvict = false,
                                  const RequestRun* requester = nullptr) {
        TakeSessionResult result;
        std::vector<std::string> diagLines;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!options.reuseSessions || cachedSessions.empty()) return {};
            const size_t maxPrefix = allowFullMatch
                ? prompt.size()
                : (prompt.size() > 1 ? prompt.size() - 1 : 0);
            std::vector<size_t> slotLcps(cachedSessions.size(), 0);
            bool hasStrong = false;
            size_t strongSelected = 0, strongBestLcp = 0;
            bool strongBestExact = false;
            for (size_t i = 0; i < cachedSessions.size(); ++i) {
                const auto& tokens = cachedSessions[i].tokens;
                const auto& spans = cachedSessions[i].imageSpans;
                const size_t lcp = ComputeMultimodalPrefixLcp(tokens, spans, prompt, promptSpans, maxPrefix);
                slotLcps[i] = lcp;
                const bool exact = (lcp == tokens.size());
                const bool strong = !tokens.empty() &&
                    (static_cast<uint64_t>(lcp) * 100ULL >= static_cast<uint64_t>(tokens.size()) * kSessionReuseMinPercent);
                if (strong && (!hasStrong || lcp > strongBestLcp || (lcp == strongBestLcp && exact && !strongBestExact))) {
                    hasStrong = true;
                    strongSelected = i;
                    strongBestLcp = lcp;
                    strongBestExact = exact;
                }
            }
            size_t selected = 0;
            size_t bestLcp = 0;
            bool bestExact = false;
            bool haveCandidate = false;
            if (hasStrong) {
                selected = strongSelected;
                bestLcp = strongBestLcp;
                bestExact = strongBestExact;
                haveCandidate = true;
            } else {
                size_t otherActive = 0;
                for (const auto& entry : active) {
                    if (entry.first != requester && entry.second.run && entry.second.run->UsesInferenceSlot()) {
                        ++otherActive;
                    }
                }
                if (forceEvict || cachedSessions.size() + otherActive >= options.SessionCapacity()) {
                    for (size_t i = 0; i < cachedSessions.size(); ++i) {
                        if (cachedSessions[i].locked) continue;
                        const size_t candLen = cachedSessions[i].tokens.size();
                        const size_t candLcp = slotLcps[i];
                        const bool promptMatch = maxPrefix > 0 &&
                            (static_cast<uint64_t>(candLcp) * 100ULL >= static_cast<uint64_t>(maxPrefix) * kSessionReuseMinPercent);
                        if (promptMatch && (!haveCandidate || candLcp > bestLcp ||
                            (candLcp == bestLcp && candLen < cachedSessions[selected].tokens.size()))) {
                            haveCandidate = true;
                            selected = i;
                            bestLcp = candLcp;
                            bestExact = (candLcp == candLen);
                        }
                    }
                    if (!haveCandidate) {
                        for (size_t i = 0; i < cachedSessions.size(); ++i) {
                            if (cachedSessions[i].locked) continue;
                            const size_t candLen = cachedSessions[i].tokens.size();
                            const size_t candLcp = slotLcps[i];
                            if (!haveCandidate ||
                                candLen < cachedSessions[selected].tokens.size() ||
                                (candLen == cachedSessions[selected].tokens.size() && candLcp < bestLcp)) {
                                haveCandidate = true;
                                selected = i;
                                bestLcp = candLcp;
                                bestExact = (candLcp == candLen);
                            }
                        }
                    }
                }
            }
            if (prefix_diag_enabled()) {
                // Collect [PfxDiag] lines under `mutex`, then emit after unlock:
                // AILA_LOG_WARN routes to ObserveLogLine("aila") which locks `mutex`.
                diagLines.reserve(cachedSessions.size() + 1);
                char buf[512];
                for (size_t i = 0; i < cachedSessions.size(); ++i) {
                    const auto& tokens = cachedSessions[i].tokens;
                    const auto& spans = cachedSessions[i].imageSpans;
                    const size_t diagCommon = std::min(tokens.size(), prompt.size());
                    size_t diverge = 0;
                    while (diverge < diagCommon && tokens[diverge] == prompt[diverge]) ++diverge;
                    const size_t slotLcp = slotLcps[i];
                    const bool slotExact = (slotLcp == tokens.size());
                    std::snprintf(buf, sizeof(buf),
                        "[PfxDiag] take slot=%zu cached_len=%zu cached_imgs=%zu locked=%d prompt_len=%zu prompt_imgs=%zu "
                        "diverge_at=%zu lcp=%zu exact=%d cached_tok=%lld prompt_tok=%lld",
                        i, tokens.size(), spans.size(), cachedSessions[i].locked ? 1 : 0,
                        prompt.size(), promptSpans.size(), diverge, slotLcp, slotExact ? 1 : 0,
                        diverge < tokens.size() ? (long long)tokens[diverge] : -1,
                        diverge < prompt.size() ? (long long)prompt[diverge] : -1);
                    diagLines.emplace_back(buf);
                }
                std::snprintf(buf, sizeof(buf),
                    "[PfxDiag] take prompt_len=%zu prompt_imgs=%zu idle=%zu selected=%d selected_slot=%zu selected_len=%zu lcp=%zu exact=%d strong=%d force=%d",
                    prompt.size(), promptSpans.size(), cachedSessions.size(), haveCandidate ? 1 : 0,
                    haveCandidate ? selected : 0,
                    haveCandidate ? cachedSessions[selected].tokens.size() : 0,
                    haveCandidate ? bestLcp : 0, haveCandidate && bestExact ? 1 : 0,
                    hasStrong ? 1 : 0, forceEvict ? 1 : 0);
                diagLines.emplace_back(buf);
            }
            if (haveCandidate) {
                result.session = std::move(cachedSessions[selected].session);
                result.cachedTokens = cachedSessions[selected].tokens.size();
                result.cachedTokenIds = std::move(cachedSessions[selected].tokens);
                result.cachedImageSpans = std::move(cachedSessions[selected].imageSpans);
                result.commonPrefix = bestLcp;
                result.locked = cachedSessions[selected].locked;
                cachedSessions.erase(cachedSessions.begin() + static_cast<std::ptrdiff_t>(selected));
            }
        }
        for (const auto& line : diagLines) {
            AILA_LOG_WARN("%s", line.c_str());
        }
        return result;
    }

    bool HasUnlockedCachedSession() const {
        std::lock_guard<std::mutex> lock(mutex);
        return std::any_of(cachedSessions.begin(), cachedSessions.end(),
            [](const CachedSession& cs) { return !cs.locked; });
    }

    bool CanPotentiallyAcquireSession(const RequestRun* requester) const {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& cs : cachedSessions) {
            if (!cs.locked) return true;
        }
        size_t otherActive = 0;
        for (const auto& entry : active) {
            if (entry.first != requester && entry.second.run && entry.second.run->UsesInferenceSlot()) {
                ++otherActive;
            }
        }
        if (otherActive > 0) return true;
        return cachedSessions.size() < options.SessionCapacity();
    }

    void ObserveSession(const RequestRun* run, uint64_t sessionId, bool locked) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = active.find(run);
        if (found == active.end()) return;
        found->second.record.sessionId = sessionId;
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
        for (auto& cs : cachedSessions) {
            if (cs.session && cs.session->Info().sessionId == sessionId) {
                cs.locked = locked;
                stateOut = "cached";
                return true;
            }
        }
        return false;
    }

    void KeepSession(CachedSession value, const RequestRun* sourceRun = nullptr) {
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
            bool keep = options.reuseSessions && !stopping.load() && options.maxSessions > 0;
            size_t evictedCount = 0;
            if (keep) {
                while (cachedSessions.size() >= options.SessionCapacity()) {
                    std::optional<size_t> victim;
                    for (size_t i = 0; i < cachedSessions.size(); ++i) {
                        if (cachedSessions[i].locked) continue;
                        if (!victim || cachedSessions[i].tokens.size() < cachedSessions[*victim].tokens.size()) {
                            victim = i;
                        }
                    }
                    if (!victim) {
                        keep = false;
                        break;
                    }
                    if (cachedSessions[*victim].session) {
                        evicted.push_back(std::move(cachedSessions[*victim].session));
                    }
                    cachedSessions.erase(cachedSessions.begin() + static_cast<std::ptrdiff_t>(*victim));
                    ++evictedCount;
                }
            }
            if (diag) {
                diagTokens = value.tokens.size();
                diagImgs = value.imageSpans.size();
                diagLocked = value.locked;
                diagIdleBefore = cachedSessions.size() + evictedCount;
                diagMaxSessions = options.SessionCapacity();
                diagEvicted = evictedCount;
                diagStored = keep;
            }
            if (keep) {
                cachedSessions.push_back(std::move(value));
            } else if (value.session) {
                evicted.push_back(std::move(value.session));
            }
        }
        if (diag) {
            // Emit outside `mutex` to avoid ObserveLogLine("aila") self-deadlock.
            AILA_LOG_WARN("[PfxDiag] keep tokens=%zu imgs=%zu locked=%d idle_before=%zu max_sessions=%u evicted=%zu stored=%d",
                diagTokens, diagImgs, diagLocked ? 1 : 0,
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
        if (found != active.end()) found->second.record.cachedPromptTokens = count;
        cachedPromptTokens += count;
        if (count) ++prefixHits;
    }

    void ObserveRequestStart(const RequestRun* run, uint64_t promptTokens, uint64_t cachedTokens, uint64_t maxNewTokens) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = active.find(run);
        if (found == active.end()) return;
        auto& rec = found->second.record;
        rec.timestampMs = NowUnixMs();
        rec.submittedAt = Clock::now();
        rec.promptTokens = promptTokens;
        rec.cachedPromptTokens = cachedTokens;
        rec.maxNewTokens = maxNewTokens;
        rec.phase = "prefilling";
        lastPromptTokens = promptTokens;
        lastCachedTokens = cachedTokens;
    }

    void ObserveToken(const RequestRun* run) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = active.find(run);
        if (found == active.end()) return;
        auto& rec = found->second.record;
        const auto now = Clock::now();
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
        ++rec.liveTokens;
        ++totalTokensGenerated;
        rec.recentTokenTimes.push_back(now);
        const auto cutoff = now - 1200ms;
        while (rec.recentTokenTimes.size() > 2 && rec.recentTokenTimes.front() < cutoff) {
            rec.recentTokenTimes.pop_front();
        }
        if (rec.recentTokenTimes.size() >= 2) {
            const double spanSec = std::chrono::duration<double>(
                rec.recentTokenTimes.back() - rec.recentTokenTimes.front()).count();
            if (spanSec > 0.01) {
                rec.liveDecodeTokPerS = static_cast<double>(rec.recentTokenTimes.size() - 1) / spanSec;
            }
        } else if (rec.hasFirstToken) {
            const double spanSec = std::chrono::duration<double>(now - rec.firstTokenAt).count();
            if (spanSec > 0.01) rec.liveDecodeTokPerS = static_cast<double>(rec.liveTokens) / spanSec;
        }
        if (rec.liveDecodeTokPerS > 0.0) {
            lastDecodeTokPerS = rec.liveDecodeTokPerS;
        }
    }

    void ObserveLogLine(const ServerLogEntry& entry) {
        if (entry.source != "worker:llm" && entry.source != "aila") return;
        const std::string_view msg = entry.message;
        std::lock_guard<std::mutex> lock(mutex);
        if (msg.find("Loading native RAM complement:") != std::string_view::npos) {
            int64_t ramExp = 0, gpuExp = 0;
            double ramGib = 0.0;
            if (ParseIntAfterToken(msg, "Loading native RAM complement: ", ramExp)) {
                engineTelemetry.expertsRam = ramExp;
                engineTelemetry.isMoe = true;
            }
            if (ParseAfterToken(msg, "experts, ", ramGib)) {
                engineTelemetry.expertsRamGib = ramGib;
            }
            if (ParseIntAfterToken(msg, "GPU-only experts=", gpuExp)) {
                engineTelemetry.expertsVram = gpuExp;
                engineTelemetry.isMoe = true;
            }
            engineTelemetry.expertsTotal = engineTelemetry.expertsRam + engineTelemetry.expertsVram;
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
                    latestHardware = hw;
                    if (configuredCpuThreads <= 0 && hw.cpuPhysicalCores > 0) {
                        configuredCpuThreads = std::clamp(hw.cpuPhysicalCores / 2, 1, 8);
                    }
                    double liveDecode = 0.0;
                    const auto now = Clock::now();
                    for (const auto& entry : active) {
                        const auto& rec = entry.second.record;
                        if (rec.status == "running" && rec.hasFirstToken && !rec.recentTokenTimes.empty() &&
                            (now - rec.recentTokenTimes.back()) < 2500ms) {
                            liveDecode += rec.liveDecodeTokPerS;
                        }
                    }
                    TelemetryHistoryPoint pt;
                    pt.decodeTps = liveDecode;
                    pt.prefillTps = pendingPrefillPeakTps;
                    pendingPrefillPeakTps = 0.0;
                    pt.gpuLoadPct = hw.gpuLoadPct;
                    uint64_t vramBytes = hw.vramUsedBytes;
                    if (vramBytes == 0 && memoryInfo && memoryInfo->usage) {
                        vramBytes = memoryInfo->usage->deviceBytes;
                    }
                    pt.vramUsedGb = static_cast<double>(vramBytes) / double(1ULL << 30);
                    pt.cpuPct = hw.cpuPct;
                    pt.ramUsedGb = static_cast<double>(hw.ramUsedBytes) / double(1ULL << 30);
                    pt.diskReadMbs = hw.diskReadMbS;
                    pt.diskWriteMbs = hw.diskWriteMbS;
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
        if (!client || options.memorySampleInterval == 0ms) return;
        memorySamplingStopped = false; // Started before the shutdown thread/HTTP loop.
        memoryThread = std::thread([this] {
            std::unique_lock<std::mutex> lock(mutex);
            while (!memoryStopRequested) {
                lock.unlock();
                std::optional<wire::RuntimeMemoryInfo> sample;
                const char* error = nullptr;
                bool fatalClientError = false;
                std::string errorDetail;
                try {
                    sample = client->QueryMemory(1s);
                    if (sample->usage && (sample->usage->deviceLimitBytes != options.maxDeviceBytes ||
                        sample->usage->pinnedHostLimitBytes != options.maxPinnedHostBytes)) {
                        sample.reset();
                        error = "limit_mismatch";
                    }
                }
                catch (const host::InferenceClientError& failure) {
                    error = failure.Code() == host::ClientErrorCode::Timeout ? "timeout" : "query_failed";
                    errorDetail = failure.what();
                    fatalClientError = (failure.Code() == host::ClientErrorCode::Closed);
                } catch (const std::exception& failure) {
                    error = "query_failed";
                    errorDetail = failure.what();
                } catch (...) {
                    error = "query_failed";
                }
                const auto clientStatus = client->Snapshot().status;
                if (clientStatus == wire::DomainStatus::Closed || clientStatus == wire::DomainStatus::Faulted) {
                    fatalClientError = true;
                }
                lock.lock();
                memoryObservedAt = Clock::now();
                memoryInfo = std::move(sample);
                memoryError = error;
                ++memorySamples;
                if (error) {
                    ++memoryFailures;
                    // The log observer (ObserveLogLine) takes `mutex` for
                    // worker:llm lines; logging while holding it self-deadlocks.
                    const std::string warning = std::string("Runtime memory query failed (") + error +
                        (errorDetail.empty() ? "" : (": " + errorDetail)) + ")";
                    lock.unlock();
                    DefaultServerLog().Warn("worker:llm", warning);
                    lock.lock();
                    if (fatalClientError) {
                        break;
                    }
                } else if (memoryInfo && memoryInfo->state == wire::RuntimeMemoryState::Busy) {
                    ++memoryBusySamples;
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

    void Handle(const drogon::HttpRequestPtr& request, Reply callback) {
        if (stopping.load())
            throw ApiError(503, "worker_unavailable", "The inference service is stopping");
        if (!ready.load())
            throw ApiError(503, "server_initializing", "Models are still loading; please wait");
        const bool hasSharedLlm = static_cast<bool>(client && model && tokenizer);
        const bool hasDiffusionLlm = static_cast<bool>(diffusionWorker);
        if (!hasSharedLlm && !hasDiffusionLlm)
            throw ApiError(503, "model_not_loaded", "No LLM chat model is loaded");
        if (hasSharedLlm && client->Snapshot().status != wire::DomainStatus::Ready)
            throw ApiError(503, "worker_unavailable", "The inference service is not ready");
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
        const std::string epochTag = hasSharedLlm ? client->Snapshot().epoch.substr(0, 12) : "diffusionv1";
        identity.id = "chatcmpl-" + epochTag + "-" + std::to_string(++nextId);
        identity.model = snap.options.modelId;
        identity.createdUnixSeconds = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        auto run = std::make_shared<RequestRun>(shared_from_this(), connection, std::move(callback),
                                               std::string(request->body()), std::move(identity));
        {
            std::lock_guard<std::mutex> lock(mutex);
            // A completed response can still be draining its TCP connection.
            // Keep its bounded transport lifetime, but release inference
            // admission so an agent can immediately submit its tool result.
            const auto occupied = std::count_if(active.begin(), active.end(),
                [](const auto& entry) { return entry.second.run->UsesInferenceSlot(); });
            if (stopping.load() || occupied >= options.maxSessions) {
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

    void Observe(const RequestRun* run, size_t pending, size_t handoff, bool paused) {
        std::lock_guard<std::mutex> lock(mutex);
        if (pending != std::numeric_limits<size_t>::max()) peakPending = std::max<uint64_t>(peakPending, pending);
        peakHandoff = std::max<uint64_t>(peakHandoff, handoff);
        if (paused) ++pauseTicks;
        const auto found = active.find(run);
        if (found != active.end()) {
            if (pending != std::numeric_limits<size_t>::max()) found->second.record.peakPending = std::max<uint64_t>(found->second.record.peakPending, pending);
            if (paused) ++found->second.record.pauses;
        }
    }

    void Outcome(const RequestRun* run, std::string status, std::optional<uint64_t> generated,
                 std::string finishReason = {}, int64_t durationMs = 0) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = active.find(run);
        if (found == active.end() || found->second.record.status != "running") return;
        auto& rec = found->second.record;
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
            lastDecodeTokPerS = rec.decodeTokPerS;
        }
        rec.vramHitRate = engineTelemetry.vramHitRate;
        const auto& result = rec.status;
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
            if (recent.size() == RecentRecords) recent.pop_front();
            recent.push_back(found->second.record);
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
        DefaultServerLog().SetObserver(nullptr);
        StopTelemetrySampling();
        StopMemorySampling();
        bool graceful = true;
        if (client) {
            try { client->Shutdown(30s); }
            catch (const std::exception& error) {
                graceful = false;
                DefaultServerLog().Error("worker:llm", std::string("Worker shutdown error: ") + error.what());
            }
        }
        workerLog.reset();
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
        std::shared_ptr<host::InferenceClient> snapClient;
        std::shared_ptr<host::InferenceModel> snapModel;
        std::shared_ptr<MediaWorkerClient> snapDiffusion;
        std::shared_ptr<MediaWorkerClient> snapAsr;
        std::shared_ptr<MediaWorkerClient> snapAlign;
        std::shared_ptr<MediaWorkerClient> snapTts;
        std::shared_ptr<MediaWorkerClient> snapYolo;
        {
            std::lock_guard<std::mutex> lock(mutex);
            snapClient = client;
            snapModel = model;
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
        const bool isStopping = stopping.load();
        if (snapClient) {
            const auto snapshot = snapClient->Snapshot(); // No RPC or device lock on an HTTP loop.
            llmStatus = snapshot.status;
            llmEpoch = snapshot.epoch;
            llmError = snapshot.error;
            llmOutstanding = snapshot.outstandingRequests;
            llmPending = snapshot.pendingCommands;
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
        const bool diffusionHealthy = !snapDiffusion || snapDiffusion->IsHealthy();
        const bool asrHealthy = !snapAsr || snapAsr->IsHealthy();
        const bool alignHealthy = !snapAlign || snapAlign->IsHealthy();
        const bool ttsHealthy = !snapTts || snapTts->IsHealthy();
        const bool yoloHealthy = !snapYolo || snapYolo->IsHealthy();
        const bool allHealthy = (!snapClient || llmStatus == wire::DomainStatus::Ready) &&
                                diffusionHealthy && asrHealthy && alignHealthy && ttsHealthy && yoloHealthy;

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
                isStopping && allHealthy ? "stopping" :
                (snapClient || snapDiffusion) ? std::string(wire::to_string(llmStatus)) : "faulted";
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
        const bool llmLoaded = static_cast<bool>(snapModel) || static_cast<bool>(snapDiffusion);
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
        value["modalities"]["yolo"] = static_cast<bool>(snapYolo);
        value["modality_models"]["llm"] = llmLoaded ? options.modelDirectory.u8string() : "";
        value["modality_models"]["asr"] = snapAsr ? snapAsr->ModelDirectory().u8string() : "";
        value["modality_models"]["align"] = snapAlign ? snapAlign->ModelDirectory().u8string() : "";
        value["modality_models"]["tts"] = snapTts ? snapTts->ModelDirectory().u8string() : "";
        value["modality_models"]["yolo"] = snapYolo ? snapYolo->ModelDirectory().u8string() : "";
        value["max_sessions"] = options.maxSessions;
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
        uint64_t healthLockedSessions = 0;
        for (const auto& entry : active) {
            if (entry.second.record.status == "running" && entry.second.record.sessionLocked) {
                ++healthLockedSessions;
            }
        }
        for (const auto& cs : cachedSessions) {
            if (cs.locked) ++healthLockedSessions;
        }
        value["prefix_cache"]["enabled"] = options.reuseSessions;
        value["prefix_cache"]["capacity"] = options.reuseSessions ? options.SessionCapacity() : 0u;
        value["prefix_cache"]["idle_sessions"] = Json::UInt64(cachedSessions.size());
        value["prefix_cache"]["locked_sessions"] = Json::UInt64(healthLockedSessions);
        value["prefix_cache"]["hits"] = Json::UInt64(prefixHits);
        value["prefix_cache"]["reused_tokens"] = Json::UInt64(cachedPromptTokens);
        if (snapModel && snapModel->Info().memory) {
            const auto& memory = *snapModel->Info().memory;
            auto& budget = value["memory"];
            budget["max_device_bytes"] = Json::UInt64(memory.limits.maxDeviceBytes);
            budget["max_pinned_host_bytes"] = Json::UInt64(memory.limits.maxPinnedHostBytes);
            budget["max_session_host_bytes"] = Json::UInt64(memory.limits.maxSessionHostBytes);
            budget["model_resident_device_bytes_at_load"] = Json::UInt64(memory.residentDeviceBytes);
            budget["session_host_reservation_bytes"] = Json::UInt64(memory.sessionHostReservationBytes);
            budget["session_device_reservation_bytes"] = Json::UInt64(snapModel->Info().sessionReservationBytes);
        }
        if (options.memorySampleInterval != 0ms && snapClient) {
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
        value["active_requests"] = Json::UInt64(active.size());
        value["active_requests_detail"] = Json::Value(Json::arrayValue);
        for (const auto& entry : active) {
            Json::Value detail(Json::objectValue);
            detail["id"] = entry.second.record.id;
            detail["status"] = entry.second.record.status;
            detail["cached_prompt_tokens"] = Json::UInt64(entry.second.record.cachedPromptTokens);
            detail["peak_pending_bytes"] = Json::UInt64(entry.second.record.peakPending);
            detail["pause_ticks"] = Json::UInt64(entry.second.record.pauses);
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
        transport["peak_pending_bytes"] = Json::UInt64(peakPending);
        transport["peak_handoff_bytes"] = Json::UInt64(peakHandoff);
        transport["pause_ticks"] = Json::UInt64(pauseTicks);
        auto& ipc = value["ipc"];
        ipc["status"] = (snapClient || snapDiffusion) ? std::string(wire::to_string(llmStatus)) : std::string("disabled");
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

    Json::Value TelemetryReport() const {
        const bool isReady = ready.load();
        const auto latestLog = DefaultServerLog().LatestEntry();
        std::lock_guard<std::mutex> lock(mutex);
        const auto now = Clock::now();
        Json::Value root(Json::objectValue);
        root["timestamp_ms"] = Json::Int64(NowUnixMs());
        root["uptime_s"] = Json::Int64(
            std::chrono::duration_cast<std::chrono::seconds>(now - serviceStartedAt).count());

        auto& mdl = root["model"];
        mdl["id"] = options.modelId;
        mdl["backend"] = options.backend;
        mdl["kv_type"] = options.kvType;
        mdl["context_tokens"] = chat.maxContextTokens;
        mdl["max_sessions"] = options.maxSessions;
        mdl["max_decode_batch_size"] = options.maxDecodeBatchSize;
        mdl["prefill_chunk_size"] = chat.prefillChunkSize;
        mdl["host"] = options.host;
        mdl["port"] = Json::UInt(options.port);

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
        for (const auto& entry : active) {
            const auto& rec = entry.second.record;
            if (rec.status != "running") continue;
            ++activeRunning;
            const bool isGen = rec.hasFirstToken;
            if (isGen) anyGenerating = true;
            else anyReading = true;
            activeTokens += rec.liveTokens;
            activePrompt += rec.promptTokens;
            activeCached += rec.cachedPromptTokens;
            activeMaxNew += rec.maxNewTokens;
            double slotLiveTps = 0.0;
            if (isGen && !rec.recentTokenTimes.empty() && (now - rec.recentTokenTimes.back()) < 2500ms) {
                slotLiveTps = rec.liveDecodeTokPerS;
                liveDecodeTps += slotLiveTps;
            }
            if (rec.prefillTokPerS > 0.0) activePrefillTps = rec.prefillTokPerS;
            const uint64_t ctxUsed = rec.promptTokens + rec.liveTokens;
            maxContextUsed = std::max(maxContextUsed, ctxUsed);

            Json::Value s(Json::objectValue);
            if (rec.sessionLocked) ++lockedSessions;
            s["slot"] = Json::UInt(slotNum++);
            s["state"] = isGen ? "generating" : "reading";
            s["request_id"] = rec.id;
            s["session_id"] = Json::UInt64(rec.sessionId);
            s["locked"] = rec.sessionLocked;
            s["mode"] = "chat";
            s["live_tok_per_s"] = slotLiveTps;
            s["last_tok_per_s"] = isGen ? slotLiveTps : lastDecodeTokPerS;
            s["output_tokens"] = Json::UInt64(rec.liveTokens);
            s["max_new_tokens"] = Json::UInt64(rec.maxNewTokens);
            s["prompt_tokens"] = Json::UInt64(rec.promptTokens);
            s["cached_tokens"] = Json::UInt64(rec.cachedPromptTokens);
            s["context_used"] = Json::UInt64(ctxUsed);
            s["context_capacity"] = chat.maxContextTokens;
            s["cache_hit_pct"] = rec.promptTokens > 0
                ? (100.0 * static_cast<double>(rec.cachedPromptTokens) / static_cast<double>(rec.promptTokens))
                : 0.0;
            s["prefill_tok_per_s"] = rec.prefillTokPerS;
            s["ttft_ms"] = rec.ttftMs;
            s["elapsed_ms"] = Json::Int64(
                std::chrono::duration_cast<std::chrono::milliseconds>(now - rec.startedAt).count());
            slotsArr.append(std::move(s));
        }

        for (const auto& cs : cachedSessions) {
            if (slotNum > options.SessionCapacity()) break;
            const uint64_t ctxUsed = static_cast<uint64_t>(cs.tokens.size());
            maxContextUsed = std::max(maxContextUsed, ctxUsed);
            Json::Value s(Json::objectValue);
            if (cs.locked) ++lockedSessions;
            s["slot"] = Json::UInt(slotNum++);
            s["state"] = "idle";
            s["request_id"] = "";
            s["session_id"] = Json::UInt64(cs.session ? cs.session->Info().sessionId : 0);
            s["locked"] = cs.locked;
            s["mode"] = "cached";
            s["live_tok_per_s"] = 0.0;
            s["last_tok_per_s"] = lastDecodeTokPerS;
            s["output_tokens"] = Json::UInt64(0);
            s["max_new_tokens"] = Json::UInt64(chat.maxNewTokens);
            s["prompt_tokens"] = Json::UInt64(ctxUsed);
            s["cached_tokens"] = Json::UInt64(ctxUsed);
            s["context_used"] = Json::UInt64(ctxUsed);
            s["context_capacity"] = chat.maxContextTokens;
            s["cache_hit_pct"] = ctxUsed > 0 ? 100.0 : 0.0;
            s["prefill_tok_per_s"] = lastPrefillTokPerS;
            s["ttft_ms"] = lastTtftMs;
            s["elapsed_ms"] = Json::Int64(0);
            slotsArr.append(std::move(s));
        }
        while (slotNum <= options.SessionCapacity()) {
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
            s["max_new_tokens"] = Json::UInt64(chat.maxNewTokens);
            s["prompt_tokens"] = Json::UInt64(0);
            s["cached_tokens"] = Json::UInt64(0);
            s["context_used"] = Json::UInt64(0);
            s["context_capacity"] = chat.maxContextTokens;
            s["cache_hit_pct"] = 0.0;
            s["prefill_tok_per_s"] = 0.0;
            s["ttft_ms"] = 0.0;
            s["elapsed_ms"] = Json::Int64(0);
            slotsArr.append(std::move(s));
        }

        std::string modelState = "idle";
        std::string phase = "idle";
        if (initFailed) {
            modelState = "error";
        } else if (!isReady) {
            modelState = "initializing";
            phase = initStage;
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
        st["error_message"] = initFailed ? initDetail : "";

        auto& spd = root["speed"];
        spd["decode_tok_per_s"] = liveDecodeTps;
        spd["last_decode_tok_per_s"] = lastDecodeTokPerS;
        spd["prefill_tok_per_s"] = (activePrefillTps > 0.0) ? activePrefillTps : lastPrefillTokPerS;
        spd["last_ttft_ms"] = lastTtftMs;
        spd["last_prompt_tokens"] = Json::UInt64(lastPromptTokens);
        spd["last_cached_tokens"] = Json::UInt64(lastCachedTokens);
        spd["total_requests_served"] = Json::UInt64(completed + failed);
        spd["total_tokens_generated"] = Json::UInt64(totalTokensGenerated);

        auto& hw = root["hardware"];
        hw["gpu_name"] = latestHardware.gpuName;
        hw["gpu_load_pct"] = latestHardware.gpuLoadPct ? Json::Value(*latestHardware.gpuLoadPct) : Json::Value();
        uint64_t usmDevice = 0;
        if (memoryInfo && memoryInfo->usage) {
            usmDevice = memoryInfo->usage->deviceBytes;
        } else if (model && model->Info().memory) {
            usmDevice = model->Info().memory->residentDeviceBytes;
        }
        hw["vram_used_bytes"] = Json::UInt64(latestHardware.vramUsedBytes > 0 ? latestHardware.vramUsedBytes : usmDevice);
        hw["vram_budget_bytes"] = Json::UInt64(latestHardware.vramBudgetBytes);
        hw["vram_total_bytes"] = Json::UInt64(latestHardware.vramTotalBytes);
        hw["usm_device_bytes"] = Json::UInt64(usmDevice);
        hw["cpu_pct"] = latestHardware.cpuPct;
        hw["cpu_physical_cores"] = latestHardware.cpuPhysicalCores;
        hw["cpu_logical_cores"] = latestHardware.cpuLogicalCores;
        hw["cpu_configured_threads"] = configuredCpuThreads;
        hw["ram_used_bytes"] = Json::UInt64(latestHardware.ramUsedBytes);
        hw["ram_total_bytes"] = Json::UInt64(latestHardware.ramTotalBytes);
        hw["ram_avail_bytes"] = Json::UInt64(latestHardware.ramAvailBytes);
        hw["disk_read_mb_s"] = latestHardware.diskReadMbS ? Json::Value(*latestHardware.diskReadMbS) : Json::Value();
        hw["disk_write_mb_s"] = latestHardware.diskWriteMbS ? Json::Value(*latestHardware.diskWriteMbS) : Json::Value();

        auto& eng = root["engine"];
        eng["is_moe"] = engineTelemetry.isMoe;
        eng["experts_vram"] = Json::Int64(engineTelemetry.expertsVram);
        eng["experts_ram"] = Json::Int64(engineTelemetry.expertsRam);
        eng["experts_total"] = Json::Int64(engineTelemetry.expertsTotal);
        eng["experts_ram_gib"] = engineTelemetry.expertsRamGib;
        eng["vram_hit_rate"] = engineTelemetry.vramHitRate ? Json::Value(*engineTelemetry.vramHitRate) : Json::Value();
        eng["ple_host_ram"] = engineTelemetry.pleHostRam;
        eng["ple_ram_gib"] = engineTelemetry.pleRamGib;
        eng["mtp_enabled"] = engineTelemetry.mtpEnabled;
        eng["mtp_width"] = engineTelemetry.mtpWidth;
        eng["mtp_draft_slots"] = engineTelemetry.mtpDraftSlots;
        eng["mtp_accept_rate"] = engineTelemetry.mtpAcceptRate ? Json::Value(*engineTelemetry.mtpAcceptRate) : Json::Value();
        eng["mtp_avg_window"] = engineTelemetry.mtpAvgWindow ? Json::Value(*engineTelemetry.mtpAvgWindow) : Json::Value();
        eng["dflash2_enabled"] = engineTelemetry.dflash2Enabled;
        eng["dflash2_quant"] = engineTelemetry.dflash2Quant;
        eng["dflash2_block_size"] = engineTelemetry.dflash2BlockSize;
        eng["dflash2_codebooks_on_host"] = engineTelemetry.dflash2CodebooksOnHost;
        eng["dflash2_draft_vram_mb"] = engineTelemetry.dflash2DraftVramMb;
        eng["dflash2_session_kv_mb"] = engineTelemetry.dflash2SessionKvMb;
        eng["layers"] = engineTelemetry.layers;
        eng["linear_layers"] = engineTelemetry.linearLayers;
        eng["prefix_cache_enabled"] = options.reuseSessions;
        eng["prefix_cache_capacity"] = options.reuseSessions ? options.SessionCapacity() : 0u;
        eng["prefix_cache_hits"] = Json::UInt64(prefixHits);
        eng["prefix_cache_reused_tokens"] = Json::UInt64(cachedPromptTokens);
        eng["prefix_cache_idle_sessions"] = Json::UInt64(cachedSessions.size());
        eng["prefix_cache_locked_sessions"] = Json::UInt64(lockedSessions);
        eng["context_used_tokens"] = Json::UInt64(maxContextUsed);
        eng["context_capacity_tokens"] = chat.maxContextTokens;

        root["slots"] = std::move(slotsArr);

        auto& hist = root["history"];
        hist["interval_ms"] = 1000;
        Json::Value hDecode(Json::arrayValue), hPrefill(Json::arrayValue), hGpu(Json::arrayValue);
        Json::Value hVram(Json::arrayValue), hCpu(Json::arrayValue), hRam(Json::arrayValue);
        Json::Value hDiskR(Json::arrayValue), hDiskW(Json::arrayValue);
        for (const auto& pt : telemetryHistory) {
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
        for (auto it = recent.rbegin(); it != recent.rend(); ++it) {
            recArr.append(it->ToJson());
        }
        root["recent_requests"] = std::move(recArr);

        if (latestLog) {
            auto& lg = root["latest_log"];
            lg["seq"] = Json::UInt64(latestLog->seq);
            lg["timestamp"] = latestLog->timestamp;
            lg["level"] = latestLog->level;
            lg["source"] = latestLog->source;
            lg["message"] = latestLog->message;
        } else {
            root["latest_log"] = Json::Value();
        }
        return root;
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

        const bool hasLlmLoaded = static_cast<bool>(model) || static_cast<bool>(diffusionWorker);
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
        addMediaEntry(ttsWorker, "qwen3_tts", "tts", options.ttsMaxSeq, out.ttsId);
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
            snapClient = client;
            snapModel = model;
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
        event["max_sessions"] = snapOptions.maxSessions;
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
    std::shared_ptr<host::InferenceClient> client;
    std::shared_ptr<host::InferenceModel> model;
    std::shared_ptr<const Tokenizer> tokenizer;
    std::shared_ptr<MediaWorkerClient> diffusionWorker;
    std::shared_ptr<MediaWorkerClient> asrWorker;
    std::shared_ptr<MediaWorkerClient> alignWorker;
    std::shared_ptr<MediaWorkerClient> ttsWorker;
    std::shared_ptr<MediaWorkerClient> yoloWorker;
    std::unique_ptr<WorkerLogCapture> workerLog;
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
    std::vector<CachedSession> cachedSessions;
    std::unordered_map<std::string, uint32_t> visionTokenCountCache;
    std::deque<std::string> visionTokenCountOrder;
    uint64_t prefixHits = 0, cachedPromptTokens = 0;
    std::atomic<uint64_t> nextId{0};
    uint64_t admitted = 0, rejected = 0, completed = 0, failed = 0, cancelled = 0;
    uint64_t disconnectCancellations = 0, slowCancellations = 0;
    uint64_t peakPending = 0, peakHandoff = 0, pauseTicks = 0;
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
    uint64_t totalTokensGenerated = 0;
    uint64_t lastPromptTokens = 0, lastCachedTokens = 0;
    double lastDecodeTokPerS = 0.0, lastPrefillTokPerS = 0.0, lastTtftMs = 0.0;
    double pendingPrefillPeakTps = 0.0;
};

RequestRun::RequestRun(std::shared_ptr<Service> service, const trantor::TcpConnectionPtr& connection,
                       Reply reply, std::string body, ChatIdentity identity)
    : owner(service), connection(connection), key(connection.get()), loop(connection->getLoop()),
      reply(std::move(reply)), body(std::move(body)), identity(std::move(identity)),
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

bool RequestRun::Offer(std::string frame, bool allowAfterTimeout) {
    if (allowAfterTimeout) {
        if (cancelled.load() || ioFailed.load()) return false;
    } else if (!Alive()) {
        return false;
    }
    if (frame.size() > MaxFrameBytes) throw ApiError(500, "stream_frame_too_large", "A formatted stream event exceeds the frame limit");
    const auto bytes = frame.size();
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (cancelled.load() || ioFailed.load() || (!allowAfterTimeout && timedOut.load())) return false;
        if (framePending) throw std::logic_error("Only one HTTP handoff frame is permitted");
        stagedFrame = std::move(frame);
        framePending = true;
    }
    if (auto service = owner.lock()) service->Observe(this, 0, bytes, false);
    // One job waits for acceptance before queuing another callback or reading
    // another IPC token. This also bounds the cross-thread loop handoff.
    loop->queueInLoop([self = shared_from_this()] { self->Pump(); });
    std::unique_lock<std::mutex> lock(mutex);
    while (framePending && !cancelled.load() && !ioFailed.load() && (allowAfterTimeout || !timedOut.load())) {
        changed.wait_for(lock, 10ms);
        if (!allowAfterTimeout && HasTimeout() && !timedOut.load() && Clock::now() >= Deadline()) {
            lock.unlock(); MarkTimedOut(); lock.lock();
        }
    }
    return !cancelled.load() && !ioFailed.load() && (allowAfterTimeout || !timedOut.load());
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
            if (framePending) {
                changed.wait_for(lock, 500ms, [&] {
                    return !framePending || cancelled.load() || ioFailed.load();
                });
            }
            if (cancelled.load() || ioFailed.load()) return;
            busyPending = framePending;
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
    if (!stream) return;
    auto conn = connection.lock();
    auto service = owner.lock();
    if (!conn || !conn->connected() || !service) { Cancel("disconnect"); return; }
    std::string frame;
    { std::lock_guard<std::mutex> lock(mutex); if (!framePending) return; frame = stagedFrame; }
    const size_t pending = conn->pendingWriteBytes();
    const auto [limit, stallTimeout] = service->SnapshotTransportLimits();
    service->Observe(this, pending, frame.size(), false);
    // Unsupported TLS/file/synchronous-stream nodes fail closed. The getter
    // counts actual ordinary/async buffer bytes, including earlier HTTP writes.
    if (pending == std::numeric_limits<size_t>::max() || pending > limit) { Cancel("transport_limit"); return; }
    const size_t required = ChunkBytes(frame.size()) + ClosingChunkBytes;
    if (required > limit - pending) {
        service->Observe(this, pending, frame.size(), true);
        if (stalledAt == Clock::time_point{}) stalledAt = Clock::now();
        if (Clock::now() - stalledAt >= stallTimeout) { Cancel("slow_client"); return; }
        SchedulePump();
        return;
    }
    stalledAt = Clock::time_point{};
    const bool isDoneFrame = (frame == "data: [DONE]\n\n");
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (cancelled.load() || ioFailed.load()) return;
    }
    if (!stream->send(frame)) {
        ioFailed.store(true);
        CloseOnLoop(true);
        return;
    }
    service->Observe(this, conn->pendingWriteBytes(), 0, false);
    {
        std::lock_guard<std::mutex> lock(mutex);
        // Mark terminal delivery complete only after stream->send(frame) succeeds.
        if (isDoneFrame && !cancelled.load() && !ioFailed.load()) {
            deliveryComplete.store(true);
        }
        stagedFrame.clear();
        framePending = false;
    }
    changed.notify_all();
}

void RequestRun::EndStream() {
    loop->queueInLoop([self = shared_from_this()] {
        self->loop->assertInLoopThread();
        if (self->cancelled.load()) { self->CloseOnLoop(true); return; }
        self->draining = true;
        if (self->stream) { self->stream->close(); self->stream.reset(); }
        auto service = self->owner.lock();
        if (!service) { self->CloseOnLoop(true); return; }
        const auto now = Clock::now();
        const auto [limit, stallTimeout] = service->SnapshotTransportLimits();
        (void)limit;
        self->drainStallWindow = service->options.drainTimeout;
        self->drainDeadline = now + self->drainStallWindow;
        self->drainMaxDeadline = now + std::max(self->drainStallWindow, stallTimeout);
        if (auto conn = self->connection.lock()) {
            self->lastDrainPendingBytes = conn->pendingWriteBytes();
            conn->shutdown();
        } else {
            self->lastDrainPendingBytes = 0;
        }
        self->DrainOnLoop();
    });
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
    { std::lock_guard<std::mutex> lock(mutex); stagedFrame.clear(); framePending = false; }
    if (force) if (auto conn = connection.lock()) if (!conn->disconnected()) conn->forceClose();
    MarkIoDone();
}

void RequestRun::Execute() noexcept {
    const auto requestStart = Clock::now();
    auto service = owner.lock();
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
                if (keep) {
                    completedTokens.resize(keepLen);
                    service->KeepSession({std::move(session), std::move(completedTokens),
                                          std::move(completedImageSpans)}, this);
                }
            } catch (...) { /* A cache miss does not invalidate generated output. */ }
        }
        if (session) { session->Release(); session.reset(); }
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
        auto prepared = PrepareChat(body, *service->tokenizer, configSnap.chat);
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
        // Session release is asynchronous. A just-finished predecessor can
        // still own its final lifecycle task; permit a short bounded retry.
        const auto createDeadline = HasTimeout() ? std::min(Deadline(), Clock::now() + 15s) : (Clock::now() + 15s);
        while (!session && Alive()) {
            try {
                const auto budget = RemainingBudget();
                if (!hasVisionRequest) {
                    auto cached = service->TakeSession(prepared.promptIds, {}, false, forceWeakEvict, this);
                    session = std::move(cached.session);
                    if (session) {
                        SetSessionLocked(cached.locked);
                        alignSessionPrefix(cached.cachedTokens, cached.commonPrefix, false, budget);
                    }
                } else if (visionMetaAllCached) {
                    auto cached = service->TakeSession(prepared.promptIds, requestImageSpans, false, forceWeakEvict, this);
                    session = std::move(cached.session);
                    if (session) {
                        SetSessionLocked(cached.locked);
                        alignSessionPrefix(cached.cachedTokens, cached.commonPrefix, false, budget);
                    }
                } else {
                    // Defer Truncate until EncodeVision + FinalizeVisionChat produce
                    // exact promptIds so we match the full pre-image prefix cleanly.
                    auto cached = visionProbeIds.empty()
                        ? service->TakeSession({}, {}, false, forceWeakEvict, this)
                        : service->TakeSession(visionProbeIds, visionProbeSpans, true, forceWeakEvict, this);
                    session = std::move(cached.session);
                    if (session) {
                        SetSessionLocked(cached.locked);
                        if (cached.commonPrefix == 0) {
                            session->Reset(budget);
                            cachedPromptTokens = 0;
                        } else {
                            deferredVisionCached = std::move(cached);
                        }
                    }
                }
                if (!session) {
                    SetSessionLocked(false);
                    session = service->model->CreateSession(budget);
                }
                break;
            }
            catch (const host::InferenceClientError& error) {
                if (error.RemoteCode() != wire::ErrorCode::ResourceLimit || Clock::now() >= createDeadline) throw;
                if (!forceWeakEvict && service->HasUnlockedCachedSession()) {
                    forceWeakEvict = true;
                    continue;
                }
                if (!service->CanPotentiallyAcquireSession(this)) throw;
                std::this_thread::sleep_for(2ms);
            }
        }
        if (timedOut.load() && !cancelled.load()) throw makeTimeoutError();
        if (!session || !Alive()) throw ApiError(503, "request_cancelled", "Request cancelled before submit");
        service->ObserveSession(this, session->Info().sessionId, SessionLocked());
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
        keepableSession = service->options.reuseSessions &&
            (!hasVisionRequest || requestImageSpans.size() == prepared.images.size());
        if (keepableSession) {
            completedTokens = prepared.promptIds;
            completedTokens.reserve(prepared.promptIds.size() + prepared.options.generation.maxNewTokens);
            completedImageSpans = std::move(requestImageSpans);
        }
        DefaultServerLog().Info("http",
            "admitted id=" + identity.id + " method=POST path=/v1/chat/completions model=" + identity.model +
            " stream=" + (streaming ? "true" : "false") +
            " images=" + std::to_string(prepared.images.size()) +
            " prompt_tokens=" + std::to_string(totalPromptTokens) +
            " cached_tokens=" + std::to_string(cachedPromptTokens) +
            " lcp=" + std::to_string(lcpTokens) +
            " trunc_restored=" + std::to_string(truncRestored));
        prepared.cachedPromptTokens = cachedPromptTokens;
        output = std::make_unique<ChatOutput>(identity, prepared, configSnap.chat.maxOutputBytes);
        if (cachedPromptTokens) prepared.promptIds.erase(prepared.promptIds.begin(),
            prepared.promptIds.begin() + static_cast<size_t>(cachedPromptTokens));
        service->ObserveCache(this, cachedPromptTokens);
        service->ObserveRequestStart(this, totalPromptTokens, cachedPromptTokens, prepared.options.generation.maxNewTokens);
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

std::string MediaContentTypeBase(const drogon::HttpRequestPtr& request) {
    return ContentTypeBase(request->getHeader("content-type"));
}

std::string DecodeBase64Field(std::string_view raw, std::string_view fieldName) {
    if (raw.rfind("data:", 0) == 0) {
        const auto comma = raw.find(',');
        if (comma == std::string_view::npos) {
            throw ApiError(400, "invalid_parameter", "Malformed data URI", std::string(fieldName));
        }
        const auto header = raw.substr(0, comma);
        if (header.find(";base64") == std::string_view::npos) {
            throw ApiError(400, "invalid_parameter", "Data URI must be base64-encoded", std::string(fieldName));
        }
        raw.remove_prefix(comma + 1);
    }
    std::string out;
    if (!DecodeBase64Strict(raw, out) || out.empty()) {
        throw ApiError(400, "invalid_parameter", "Invalid or empty base64 payload", std::string(fieldName));
    }
    return out;
}

bool ParseDoubleStr(std::string_view text, double& out) noexcept {
    if (text.empty()) return false;
    std::string tmp(text);
    char* end = nullptr;
    out = std::strtod(tmp.c_str(), &end);
    return end && *end == '\0' && std::isfinite(out);
}

bool ParseIntStr(std::string_view text, int& out) noexcept {
    if (text.empty()) return false;
    const auto res = std::from_chars(text.data(), text.data() + text.size(), out);
    return res.ec == std::errc{} && res.ptr == text.data() + text.size();
}

struct ParsedAsrHttp {
    std::string audioBytes;
    std::string filenameExt = ".wav";
    std::string language;
    std::string prompt;
    std::string responseFormat = "json";
    float segmentSec = 0.0f;
    int pastTextConditioning = 1;
    std::optional<double> temperature;
};

bool ParseBoolOrIntFlagStr(std::string_view text, int& out) noexcept {
    if (text == "1" || text == "true" || text == "TRUE" || text == "True") { out = 1; return true; }
    if (text == "0" || text == "false" || text == "FALSE" || text == "False") { out = 0; return true; }
    return false;
}

ParsedAsrHttp ParseAsrHttpRequest(const drogon::HttpRequestPtr& request) {
    ParsedAsrHttp parsed;
    const auto ct = MediaContentTypeBase(request);
    if (ct == "multipart/form-data") {
        drogon::MultiPartParser mp;
        if (mp.parse(request) != 0) {
            throw ApiError(400, "invalid_request", "Malformed multipart/form-data body");
        }
        const auto& files = mp.getFiles();
        const drogon::HttpFile* audioFile = nullptr;
        for (const auto& f : files) {
            if (f.getItemName() == "file" || f.getItemName() == "audio") {
                audioFile = &f;
                break;
            }
        }
        if (!audioFile && !files.empty()) audioFile = &files.front();
        if (!audioFile || audioFile->fileLength() == 0) {
            throw ApiError(400, "invalid_parameter", "Missing audio file upload ('file')", "file");
        }
        parsed.audioBytes.assign(audioFile->fileContent());
        const auto ext = audioFile->getFileExtension();
        if (!ext.empty()) parsed.filenameExt = "." + std::string(ext);

        const auto& params = mp.getParameters();
        if (auto it = params.find("language"); it != params.end()) parsed.language = it->second;
        if (auto it = params.find("prompt"); it != params.end()) parsed.prompt = it->second;
        if (auto it = params.find("response_format"); it != params.end() && !it->second.empty()) {
            parsed.responseFormat = it->second;
        }
        if (auto it = params.find("temperature"); it != params.end() && !it->second.empty()) {
            double v = 0.0;
            if (!ParseDoubleStr(it->second, v) || v < 0.0 || v > 2.0) {
                throw ApiError(400, "invalid_parameter", "temperature must be in [0, 2]", "temperature");
            }
            parsed.temperature = v;
        }
        if (auto it = params.find("segment_sec"); it != params.end() && !it->second.empty()) {
            double v = 0.0;
            if (!ParseDoubleStr(it->second, v) || v < 0.0) {
                throw ApiError(400, "invalid_parameter", "segment_sec must be >= 0", "segment_sec");
            }
            parsed.segmentSec = static_cast<float>(v);
        }
        if (auto it = params.find("past_text_conditioning"); it != params.end() && !it->second.empty()) {
            int flag = 1;
            if (!ParseBoolOrIntFlagStr(it->second, flag)) {
                throw ApiError(400, "invalid_parameter", "past_text_conditioning must be boolean or 0/1", "past_text_conditioning");
            }
            parsed.pastTextConditioning = flag;
        }
    } else if (ct == "application/json") {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        simdjson::dom::object obj;
        if (parser.parse(request->body().data(), request->body().size()).get(root) != simdjson::SUCCESS ||
            root.get_object().get(obj) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", "Expected a valid JSON object");
        }
        std::string_view b64;
        if (obj["audio_base64"].get_string().get(b64) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_parameter", "audio_base64 is required", "audio_base64");
        }
        parsed.audioBytes = DecodeBase64Field(b64, "audio_base64");
        std::string_view sv;
        if (obj["ext"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            parsed.filenameExt = std::string(sv);
        } else if (obj["filename"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            const auto dot = sv.rfind('.');
            if (dot != std::string_view::npos) parsed.filenameExt = std::string(sv.substr(dot));
        }
        if (obj["language"].get_string().get(sv) == simdjson::SUCCESS) parsed.language.assign(sv);
        if (obj["prompt"].get_string().get(sv) == simdjson::SUCCESS) parsed.prompt.assign(sv);
        if (obj["response_format"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            parsed.responseFormat.assign(sv);
        }
        double d = 0.0;
        if (obj["temperature"].get_double().get(d) == simdjson::SUCCESS) {
            if (!std::isfinite(d) || d < 0.0 || d > 2.0) {
                throw ApiError(400, "invalid_parameter", "temperature must be in [0, 2]", "temperature");
            }
            parsed.temperature = d;
        }
        if (obj["segment_sec"].get_double().get(d) == simdjson::SUCCESS) {
            if (!std::isfinite(d) || d < 0.0) {
                throw ApiError(400, "invalid_parameter", "segment_sec must be >= 0", "segment_sec");
            }
            parsed.segmentSec = static_cast<float>(d);
        }
        simdjson::dom::element pastEl;
        if (obj["past_text_conditioning"].get(pastEl) == simdjson::SUCCESS) {
            bool b = false;
            int64_t iv = 0;
            if (pastEl.get_bool().get(b) == simdjson::SUCCESS) {
                parsed.pastTextConditioning = b ? 1 : 0;
            } else if (pastEl.get_int64().get(iv) == simdjson::SUCCESS && (iv == 0 || iv == 1)) {
                parsed.pastTextConditioning = static_cast<int>(iv);
            } else {
                throw ApiError(400, "invalid_parameter", "past_text_conditioning must be boolean or 0/1", "past_text_conditioning");
            }
        }
    } else {
        throw ApiError(415, "unsupported_media_type", "Use multipart/form-data or application/json");
    }

    if (parsed.responseFormat != "json" && parsed.responseFormat != "verbose_json" &&
        parsed.responseFormat != "text") {
        throw ApiError(400, "invalid_parameter", "response_format must be json, verbose_json or text", "response_format");
    }
    return parsed;
}

struct ParsedAlignHttp {
    std::string audioBytes;
    std::string filenameExt = ".wav";
    std::string text;
    std::string language = "Chinese";
};

ParsedAlignHttp ParseAlignHttpRequest(const drogon::HttpRequestPtr& request) {
    ParsedAlignHttp parsed;
    const auto ct = MediaContentTypeBase(request);
    if (ct == "multipart/form-data") {
        drogon::MultiPartParser mp;
        if (mp.parse(request) != 0) {
            throw ApiError(400, "invalid_request", "Malformed multipart/form-data body");
        }
        const auto& files = mp.getFiles();
        const drogon::HttpFile* audioFile = nullptr;
        for (const auto& f : files) {
            if (f.getItemName() == "file" || f.getItemName() == "audio") {
                audioFile = &f;
                break;
            }
        }
        if (!audioFile && !files.empty()) audioFile = &files.front();
        if (!audioFile || audioFile->fileLength() == 0) {
            throw ApiError(400, "invalid_parameter", "Missing audio file upload ('file')", "file");
        }
        parsed.audioBytes.assign(audioFile->fileContent());
        const auto ext = audioFile->getFileExtension();
        if (!ext.empty()) parsed.filenameExt = "." + std::string(ext);

        const auto& params = mp.getParameters();
        if (auto it = params.find("text"); it != params.end()) parsed.text = it->second;
        if (auto it = params.find("language"); it != params.end() && !it->second.empty()) parsed.language = it->second;
    } else if (ct == "application/json") {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        simdjson::dom::object obj;
        if (parser.parse(request->body().data(), request->body().size()).get(root) != simdjson::SUCCESS ||
            root.get_object().get(obj) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", "Expected a valid JSON object");
        }
        std::string_view b64;
        if (obj["audio_base64"].get_string().get(b64) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_parameter", "audio_base64 is required", "audio_base64");
        }
        parsed.audioBytes = DecodeBase64Field(b64, "audio_base64");
        std::string_view sv;
        if (obj["ext"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            parsed.filenameExt = std::string(sv);
        } else if (obj["filename"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
            const auto dot = sv.rfind('.');
            if (dot != std::string_view::npos) parsed.filenameExt = std::string(sv.substr(dot));
        }
        if (obj["text"].get_string().get(sv) == simdjson::SUCCESS) parsed.text.assign(sv);
        if (obj["language"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) parsed.language.assign(sv);
    } else {
        throw ApiError(415, "unsupported_media_type", "Use multipart/form-data or application/json");
    }

    if (parsed.text.empty()) {
        throw ApiError(400, "invalid_parameter", "text must be a non-empty string", "text");
    }
    return parsed;
}

TtsRequestParams ParseTtsHttpRequest(const drogon::HttpRequestPtr& request) {
    if (MediaContentTypeBase(request) != "application/json") {
        throw ApiError(415, "unsupported_media_type", "Use application/json");
    }
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    simdjson::dom::object obj;
    if (parser.parse(request->body().data(), request->body().size()).get(root) != simdjson::SUCCESS ||
        root.get_object().get(obj) != simdjson::SUCCESS) {
        throw ApiError(400, "invalid_json", "Expected a valid JSON object");
    }

    TtsRequestParams params;
    std::string_view sv;
    if (obj["input"].get_string().get(sv) != simdjson::SUCCESS || sv.empty()) {
        throw ApiError(400, "invalid_parameter", "input must be a non-empty string", "input");
    }
    params.text.assign(sv);

    if (obj["speaker"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
        params.voice.assign(sv);
    } else if (obj["voice"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
        params.voice.assign(sv);
    }
    if (obj["instruct"].get_string().get(sv) == simdjson::SUCCESS) params.instruct.assign(sv);
    if (obj["language"].get_string().get(sv) == simdjson::SUCCESS) params.language.assign(sv);
    if (obj["response_format"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
        params.format.assign(sv);
    }
    if (params.format != "wav" && params.format != "pcm") {
        throw ApiError(400, "invalid_parameter", "response_format must be wav or pcm", "response_format");
    }
    if (obj["reference_audio_base64"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
        params.referenceAudioBytes = DecodeBase64Field(sv, "reference_audio_base64");
    }
    if (obj["reference_audio_ext"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty()) {
        params.referenceAudioExt.assign(sv);
    }
    if (obj["reference_text"].get_string().get(sv) == simdjson::SUCCESS) params.referenceText.assign(sv);

    int64_t iv = 0;
    if (obj["voice_clone_mode"].get_int64().get(iv) == simdjson::SUCCESS) {
        if (iv < 0 || iv > 2) throw ApiError(400, "invalid_parameter", "voice_clone_mode must be 0..2", "voice_clone_mode");
        params.voiceCloneMode = static_cast<int>(iv);
    }
    if (obj["top_k"].get_int64().get(iv) == simdjson::SUCCESS) {
        if (iv < 0 || iv > 10000) throw ApiError(400, "invalid_parameter", "top_k out of range", "top_k");
        params.topK = static_cast<int>(iv);
    }
    if (obj["max_tokens"].get_int64().get(iv) == simdjson::SUCCESS) {
        if (iv < 1 || iv > 32768) throw ApiError(400, "invalid_parameter", "max_tokens must be in 1..32768", "max_tokens");
        params.maxTokens = static_cast<int>(iv);
    }
    double dv = 0.0;
    if (obj["temperature"].get_double().get(dv) == simdjson::SUCCESS) {
        if (!std::isfinite(dv) || dv < 0.0 || dv > 2.0) throw ApiError(400, "invalid_parameter", "temperature must be in [0, 2]", "temperature");
        params.temperature = dv;
    }
    if (obj["top_p"].get_double().get(dv) == simdjson::SUCCESS) {
        if (!std::isfinite(dv) || dv <= 0.0 || dv > 1.0) throw ApiError(400, "invalid_parameter", "top_p must be in (0, 1]", "top_p");
        params.topP = dv;
    }
    if (obj["repetition_penalty"].get_double().get(dv) == simdjson::SUCCESS) {
        if (!std::isfinite(dv) || dv <= 0.0 || dv > 10.0) throw ApiError(400, "invalid_parameter", "repetition_penalty must be > 0", "repetition_penalty");
        params.repetitionPenalty = dv;
    }
    return params;
}

struct ParsedVisionHttp {
    std::string imageBytes;
    float confidence = 0.25f;
    int maxDetections = 100;
};

ParsedVisionHttp ParseVisionHttpRequest(const drogon::HttpRequestPtr& request) {
    ParsedVisionHttp parsed;
    const auto ct = MediaContentTypeBase(request);
    if (ct == "multipart/form-data") {
        drogon::MultiPartParser mp;
        if (mp.parse(request) != 0) {
            throw ApiError(400, "invalid_request", "Malformed multipart/form-data body");
        }
        const auto& files = mp.getFiles();
        const drogon::HttpFile* imageFile = nullptr;
        for (const auto& f : files) {
            if (f.getItemName() == "image" || f.getItemName() == "file") {
                imageFile = &f;
                break;
            }
        }
        if (!imageFile && !files.empty()) imageFile = &files.front();
        if (!imageFile || imageFile->fileLength() == 0) {
            throw ApiError(400, "invalid_parameter", "Missing image file upload ('image' or 'file')", "image");
        }
        parsed.imageBytes.assign(imageFile->fileContent());
        const auto& params = mp.getParameters();
        if (auto it = params.find("confidence"); it != params.end() && !it->second.empty()) {
            double v = 0.0;
            if (!ParseDoubleStr(it->second, v) || v < 0.0 || v > 1.0) {
                throw ApiError(400, "invalid_parameter", "confidence must be in [0, 1]", "confidence");
            }
            parsed.confidence = static_cast<float>(v);
        }
        if (auto it = params.find("max_detections"); it != params.end() && !it->second.empty()) {
            int v = 0;
            if (!ParseIntStr(it->second, v) || v < 1 || v > 300) {
                throw ApiError(400, "invalid_parameter", "max_detections must be in [1, 300]", "max_detections");
            }
            parsed.maxDetections = v;
        }
    } else if (ct == "application/json") {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        simdjson::dom::object obj;
        if (parser.parse(request->body().data(), request->body().size()).get(root) != simdjson::SUCCESS ||
            root.get_object().get(obj) != simdjson::SUCCESS) {
            throw ApiError(400, "invalid_json", "Expected a valid JSON object");
        }
        std::string_view sv;
        if (obj["image_base64"].get_string().get(sv) == simdjson::SUCCESS) {
            parsed.imageBytes = DecodeBase64Field(sv, "image_base64");
        } else if (obj["image_url"].get_string().get(sv) == simdjson::SUCCESS) {
            if (sv.rfind("data:", 0) != 0) {
                throw ApiError(400, "invalid_parameter", "Only data:...;base64,... image_url URIs are supported", "image_url");
            }
            parsed.imageBytes = DecodeBase64Field(sv, "image_url");
        } else {
            throw ApiError(400, "invalid_parameter", "image_base64 or image_url is required", "image_base64");
        }
        double dv = 0.0;
        if (obj["confidence"].get_double().get(dv) == simdjson::SUCCESS) {
            if (!std::isfinite(dv) || dv < 0.0 || dv > 1.0) {
                throw ApiError(400, "invalid_parameter", "confidence must be in [0, 1]", "confidence");
            }
            parsed.confidence = static_cast<float>(dv);
        }
        int64_t iv = 0;
        if (obj["max_detections"].get_int64().get(iv) == simdjson::SUCCESS) {
            if (iv < 1 || iv > 300) {
                throw ApiError(400, "invalid_parameter", "max_detections must be in [1, 300]", "max_detections");
            }
            parsed.maxDetections = static_cast<int>(iv);
        }
    } else {
        throw ApiError(415, "unsupported_media_type", "Use multipart/form-data or application/json");
    }
    return parsed;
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
            " decode_batch=" + std::to_string(options.maxDecodeBatchSize) +
            " reuse_sessions=" + (options.reuseSessions ? "1" : "0") +
            " log_level=" + CanonicalLogLevelName(initialLogLevel) +
            " env_overrides=" + std::to_string(options.appliedEnvCount));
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
        if (request->method() == drogon::Options) {
            auto response = drogon::HttpResponse::newHttpResponse();
            response->setStatusCode(drogon::k204NoContent);
            response->addHeader("Cache-Control", "no-store");
            reply(response);
            return;
        }
        const auto& path = request->path();
        const bool allowWebUiAsset = service->options.enableWebUi && IsWebUiPath(path);
        const bool allowWebUiApi = service->options.enableWebUi &&
            (path == "/api/config" || path == "/api/logs" || path == "/api/restart" || path == "/api/telemetry" ||
             path == "/api/cache/lock");
        const bool allowMediaPath =
            path == "/v1/audio/transcriptions" || path == "/v1/audio/alignments" ||
            path == "/v1/audio/speech" || path == "/v1/vision/detections";
        if (path != "/health" && path != "/v1/models" && path != "/v1/chat/completions" &&
            !allowMediaPath && !allowWebUiAsset && !allowWebUiApi) {
            reply(JsonResponse(ApiError(404, "not_found", "Unknown endpoint").ToJson(), 404)); return;
        }
        if (!service->options.apiKey.empty()) {
            const bool isPublicPath = (path == "/health") || allowWebUiAsset;
            if (!isPublicPath) {
                const std::string authHeader = request->getHeader("authorization");
                if (!IsAuthorizedBearerHeader(authHeader, service->options.apiKey)) {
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
    app.registerPreSendingAdvice([service](const drogon::HttpRequestPtr&, const drogon::HttpResponsePtr& response) {
        // Drogon 1.9.11 skips asyncStreamCallback when its internal close flag
        // is true. Own the final close in RequestRun, including callers that
        // explicitly send Connection: close; advertise that ownership on wire.
        response->setCloseConnection(!response->asyncStreamCallback());
        response->addHeader("Connection", "close");
        if (IsCorsEnabled(service->options.corsOrigin)) {
            response->addHeader("Access-Control-Allow-Origin", service->options.corsOrigin);
            response->addHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            response->addHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With");
            response->addHeader("Access-Control-Max-Age", "86400");
        }
    });
    app.registerHandler("/health", [service](const drogon::HttpRequestPtr&, Reply&& reply) {
        auto report = service->Report();
        const int status = report["status"].asString() == "ok" ? 200 : 503;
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
    app.registerHandler("/v1/models", [service](const drogon::HttpRequestPtr&, Reply&& reply) {
        if (!service->ready.load()) {
            reply(JsonResponse(ApiError(503, "server_initializing", "Models are still loading; please wait").ToJson(), 503));
            return;
        }
        reply(JsonResponse(JsonText(service->BuildModelsJson())));
    }, {drogon::Get});
    app.registerHandler("/v1/chat/completions", [service](const drogon::HttpRequestPtr& request, Reply&& reply) {
        try { service->Handle(request, reply); }
        catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/chat/completions status=" + std::to_string(error.httpStatus) +
                " code=" + error.code + " msg=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        }
        catch (const std::exception& e) {
            DefaultServerLog().Error("http", std::string("dispatch_failed POST /v1/chat/completions: ") + e.what());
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
            if (!service->PostMediaJob([service, parsed, sharedReply, audioBytesCount] {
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
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/audio/transcriptions status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    DefaultServerLog().Error("http", std::string("failed POST /v1/audio/transcriptions: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "asr_failed", err.what()).ToJson(), 500));
                }
            })) {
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
            if (!service->PostMediaJob([service, parsed, sharedReply, audioBytesCount, textLen] {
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
                    (*sharedReply)(JsonResponse(JsonText(out), 200));
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/audio/alignments status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    DefaultServerLog().Error("http", std::string("failed POST /v1/audio/alignments: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "align_failed", err.what()).ToJson(), 500));
                }
            })) {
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
            if (!service->PostMediaJob([service, params, sharedReply, textLen] {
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
                    (*sharedReply)(resp);
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/audio/speech status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    DefaultServerLog().Error("http", std::string("failed POST /v1/audio/speech: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "tts_failed", err.what()).ToJson(), 500));
                }
            })) {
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
            if (!service->PostMediaJob([service, parsed, sharedReply, imgBytes] {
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
                    (*sharedReply)(JsonResponse(JsonText(out), 200));
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/vision/detections status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    DefaultServerLog().Error("http", std::string("failed POST /v1/vision/detections: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "vision_failed", err.what()).ToJson(), 500));
                }
            })) {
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
            response->addHeader("Cache-Control", "no-cache");
            response->setBody(std::string(asset->body));
            reply(response);
        };
        for (const char* route : {"/", "/index.html", "/app.css", "/i18n.js", "/markdown.js", "/extras.js", "/monitor.js", "/app.js", "/logo.svg", "/banner.svg", "/favicon.svg", "/favicon.ico"}) {
            app.registerHandler(route, serveWebUi, {drogon::Get});
        }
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
                if (!contentType.empty() && ContentTypeBase(contentType) != "application/json") {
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
                if (!contentType.empty() && ContentTypeBase(contentType) != "application/json") {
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
                if (!contentType.empty() && ContentTypeBase(contentType) != "application/json") {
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
            const int needed = MultiByteToWideChar(
                CP_UTF8, 0, urlUtf8.data(), static_cast<int>(urlUtf8.size()), nullptr, 0);
            if (needed > 0) {
                std::wstring urlW(static_cast<size_t>(needed), L'\0');
                MultiByteToWideChar(
                    CP_UTF8, 0, urlUtf8.data(), static_cast<int>(urlUtf8.size()), urlW.data(), needed);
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
            std::shared_ptr<host::InferenceClient> loadedClient;
            std::unique_ptr<WorkerLogCapture> loadedLog;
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
                        ScopedDeviceSelector selectorGuard(options.llmDeviceSelector);
                        ScopedDFlash2EnvScrub dflash2ScrubGuard;
                        loadedDiffusion->Start(mediaLogLevel);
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

                    DefaultServerLog().Info("worker:llm", "Starting LLM worker: " + options.workerExecutable.u8string() +
                        (options.llmDeviceSelector.empty() ? std::string{} : " device_selector=" + options.llmDeviceSelector));
                    const auto loadStart = Clock::now();
                    {
                        ScopedDeviceSelector selectorGuard(options.llmDeviceSelector);
                        loadedClient = host::InferenceClient::Start(
                            options.workerExecutable.parent_path(), options.workerExecutable,
                            options.expectedBuildId, clientOptions);
                    }
                    loadedLog = std::make_unique<WorkerLogCapture>(loadedClient);

                    host::InferenceModelOptions modelOptions;
                    modelOptions.maxSequenceLength = options.contextTokens;
                    modelOptions.maxSessions = options.SessionCapacity();
                    modelOptions.kvType = options.kvType;
                    modelOptions.allocationLimits = wire::AllocationLimits{
                        options.maxDeviceBytes, options.maxPinnedHostBytes, options.maxSessionHostBytes};
                    DefaultServerLog().Info("worker:llm",
                        "Loading LLM model backend=" + options.backend + " kv_type=" + options.kvType +
                        " path=" + options.modelDirectory.u8string() + " warmup=" + (options.warmup ? "on" : "off"));

                    std::shared_ptr<host::InferenceModel> loadedModel;
                    if (options.backend == "qwen3_nf4") loadedModel = loadedClient->LoadQwen3(options.modelDirectory.u8string(), modelOptions, 10min);
                    else if (options.backend == "qwen3_bf16") loadedModel = loadedClient->LoadQwen3Bf16(options.modelDirectory.u8string(), modelOptions, 10min);
                    else if (options.backend == "qwen35_nf4") loadedModel = loadedClient->LoadQwen35(options.modelDirectory.u8string(), modelOptions, 10min);
                    else if (options.backend == "qwen35_bf16") loadedModel = loadedClient->LoadQwen35Bf16(options.modelDirectory.u8string(), modelOptions, 10min);
                    else if (options.backend == "qwen4exp_nf4") loadedModel = loadedClient->LoadQwen4Exp(options.modelDirectory.u8string(), modelOptions, 10min);
                    else throw std::invalid_argument("Unsupported server model backend: " + options.backend);

                    if (loadedTokenizer->vocab_size() <= 0 || static_cast<uint32_t>(loadedTokenizer->vocab_size()) > loadedModel->Info().vocabSize)
                        throw std::runtime_error("Tokenizer vocabulary does not fit the loaded model");
                    const uint32_t newCeiling = loadedModel->Info().maxSequenceLength > 1
                        ? std::min<uint32_t>(negotiatedMaxGenerated, loadedModel->Info().maxSequenceLength - 1)
                        : 1;
                    const auto loadMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - loadStart).count();
                    DefaultServerLog().Info("worker:llm",
                        "LLM model ready in " + std::to_string(loadMs) + " ms (epoch=" + loadedClient->Snapshot().epoch +
                        ", max_seq=" + std::to_string(loadedModel->Info().maxSequenceLength) + ")");
                    service->PublishLlm(std::move(loadedClient), std::move(loadedLog),
                                        std::move(loadedModel), std::move(loadedTokenizer), newCeiling);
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
                        ScopedDeviceSelector selectorGuard(options.mediaDeviceSelector);
                        ScopedDFlash2EnvScrub dflash2ScrubGuard;
                        holder->Start(mediaLogLevel);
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
                if (loadedClient) {
                    try { loadedClient->Shutdown(5s); } catch (...) {}
                }
                loadedLog.reset();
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
                if (loadedClient) {
                    try { loadedClient->Shutdown(5s); } catch (...) {}
                }
                loadedLog.reset();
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
