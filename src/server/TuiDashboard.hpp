#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace Json {
class Value;
}

namespace aila::server::tui {

enum class TuiTab {
    Overview = 0,
    Requests = 1,
    Logs = 2,
    Config = 3,
    Cache = 4,
};

enum class TuiDemoScenario {
    Generating = 0,
    Prefilling = 1,
    Idle = 2,
    Alert = 3,
};

enum class TuiSeamMode {
    Block = 0,     // U+259F / U+259B universal zero-gap block elements
    Powerline = 1, // U+E0BA / U+E0BC Nerd Font / Powerline smooth diagonal
    Triangle = 2,  // U+25E2 / U+25E4 geometric triangle (kitty)
};

struct TuiGpuInfo {
    uint32_t index = 0;
    std::string name;
    bool hasLoad = false;
    double loadPct = 0.0;
    uint64_t vramUsedBytes = 0;
    uint64_t vramBudgetBytes = 0;
    uint64_t vramTotalBytes = 0;
};

struct TuiWorkerInfo {
    uint32_t index = 0;
    std::string role = "unified"; // "unified" | "prefill" | "decode"
    std::string deviceSelector;
    std::string status = "unknown";
    uint64_t activeRequests = 0;
    uint32_t maxSessions = 0;
    uint64_t cachedSessions = 0;
    uint64_t prefixHits = 0;
    uint64_t totalServed = 0;
    uint64_t totalFailed = 0;
    double liveDecodeTokPerS = 0.0;
    uint64_t usmDeviceBytes = 0;
};

struct TuiSlotInfo {
    uint32_t slot = 0;
    int32_t workerIndex = -1;
    std::string state = "idle";
    std::string requestId;
    std::string mode = "idle";
    double liveTokPerS = 0.0;
    double lastTokPerS = 0.0;
    uint64_t outputTokens = 0;
    uint64_t maxNewTokens = 0;
    uint64_t promptTokens = 0;
    uint64_t cachedTokens = 0;
    uint64_t contextUsed = 0;
    uint64_t contextCapacity = 0;
    double cacheHitPct = 0.0;
    double prefillTokPerS = 0.0;
    double ttftMs = 0.0;
    int64_t elapsedMs = 0;
};

struct TuiRequestRecord {
    std::string id;
    std::string status;
    std::string finishReason;
    std::string error;
    uint64_t promptTokens = 0;
    uint64_t cachedPromptTokens = 0;
    uint64_t generatedTokens = 0;
    double ttftMs = 0.0;
    double durationMs = 0.0;
    double prefillTokPerS = 0.0;
    double tokPerS = 0.0;
    bool streamed = false;
    bool unclosedThinking = false;
    bool stopByToken = false;
    int32_t stopTokenId = -1;
};

struct TuiLogEntry {
    uint64_t seq = 0;
    std::string timestamp;
    std::string level;
    std::string source;
    std::string message;
    int numericLevel = 1;
};

struct TuiConfigItem {
    std::string section; // "immediate" | "restart_required"
    std::string key;
    std::string activeValue;
    std::string savedValue;
    bool differs = false;
};

struct TuiConfigSnapshot {
    bool valid = false;
    bool restartPending = false;
    bool initializing = false;
    std::string configPath;
    std::vector<TuiConfigItem> items;
};

struct TuiRuntimeLifecycleInfo {
    bool available = false;
    std::string state = "active";
    std::string level = "none";
    bool autoResume = true;
    std::string leaseId;
    std::string reason;
    uint64_t leaseExpiresAtMs = 0;
    uint64_t leaseRemainingMs = 0;
    uint64_t suspendedAtMs = 0;
    uint64_t preservedSessions = 0;
    uint64_t lastRestoredSessions = 0;
    uint64_t exportedBytes = 0;
    uint64_t vramBeforeBytes = 0;
    uint64_t vramAfterBytes = 0;
    uint64_t vramReclaimedBytes = 0;
    uint64_t yieldCount = 0;
    uint64_t resumeCount = 0;
    std::string lastError;
};

struct TuiStateCacheEntry {
    uint64_t id = 0;
    std::string tier; // "ram" | "disk" | "ram+disk"
    std::string truncationMode;
    uint64_t tokenCount = 0;
    uint64_t byteSize = 0;
    uint64_t hitCount = 0;
    bool pinned = false;
    bool yieldPreserved = false;
    bool hasDraftState = false;
    uint64_t checkpointCount = 0;
};

struct TuiStateCacheInfo {
    bool available = false;
    bool enabled = false;
    bool ramEnabled = false;
    bool diskEnabled = false;
    uint64_t ramMaxBytes = 0;
    uint64_t ramUsedBytes = 0;
    uint64_t ramEntries = 0;
    uint64_t diskMaxBytes = 0;
    uint64_t diskUsedBytes = 0;
    uint64_t diskEntries = 0;
    uint64_t diskMinTokens = 0;
    std::string diskDir;
    uint64_t pinnedEntries = 0;
    uint64_t yieldPreservedEntries = 0;
    uint64_t restoreHits = 0;
    uint64_t partialRestoreHits = 0;
    uint64_t restoreMisses = 0;
    uint64_t spillsStored = 0;
    uint64_t directFileSpills = 0;
    uint64_t ramEvictions = 0;
    uint64_t diskEvictions = 0;
    uint64_t checksumFailures = 0;
    uint64_t restoreFailures = 0;
    uint64_t diskWrites = 0;
    uint64_t diskReads = 0;
    uint64_t diskPendingBytes = 0;
    std::vector<TuiStateCacheEntry> entries;
};

struct TuiSnapshot {
    bool connected = false;
    bool isDemo = false;
    std::string endpointLabel = "127.0.0.1:8080";
    std::string errorBanner;

    int64_t timestampMs = 0;
    int64_t uptimeS = 0;

    // model
    std::string modelId = "unknown";
    std::string backend = "auto";
    std::string kvType = "auto";
    uint32_t contextTokens = 0;
    uint32_t maxSessions = 0;
    uint32_t dpSize = 1;
    bool ppMode = false;
    uint32_t ppStages = 0;
    std::vector<std::string> ppDevices;
    std::string ppStageLayers;
    bool pdMode = false;
    uint32_t prefillWorkers = 0;
    uint32_t decodeWorkers = 0;
    uint32_t healthyPrefillWorkers = 0;
    uint32_t healthyDecodeWorkers = 0;
    uint64_t pdRoutedRequests = 0;
    uint64_t pdBypassedRequests = 0;
    uint64_t pdFallbackRequests = 0;
    uint64_t pdLastTransferBytes = 0;
    double pdLastTransferMs = 0.0;
    uint32_t maxDecodeBatchSize = 1;
    uint32_t prefillChunkSize = 512;
    std::string host = "127.0.0.1";
    uint16_t port = 8080;

    // state
    std::string modelState = "idle";
    std::string phase = "idle";
    uint64_t activeRequests = 0;
    uint64_t queuedRequests = 0;
    uint64_t activeTokensGenerated = 0;
    uint64_t activePromptTokens = 0;
    uint64_t activeCachedTokens = 0;
    uint64_t activeMaxNewTokens = 0;
    double activeProgressPct = 0.0;
    std::string errorMessage;

    // speed
    double decodeTokPerS = 0.0;
    double lastDecodeTokPerS = 0.0;
    double prefillTokPerS = 0.0;
    double lastTtftMs = 0.0;
    uint64_t lastPromptTokens = 0;
    uint64_t lastCachedTokens = 0;
    uint64_t totalRequestsServed = 0;
    uint64_t totalTokensGenerated = 0;

    // hardware
    std::string gpuName = "Intel Arc GPU";
    bool hasGpuLoad = false;
    double gpuLoadPct = 0.0;
    uint64_t vramUsedBytes = 0;
    uint64_t vramBudgetBytes = 0;
    uint64_t vramTotalBytes = 0;
    uint64_t usmDeviceBytes = 0;
    double cpuPct = 0.0;
    uint32_t cpuPhysicalCores = 0;
    uint32_t cpuLogicalCores = 0;
    uint32_t cpuConfiguredThreads = 0;
    uint64_t ramUsedBytes = 0;
    uint64_t ramTotalBytes = 0;
    uint64_t ramAvailBytes = 0;
    bool hasDiskRead = false;
    double diskReadMbS = 0.0;
    bool hasDiskWrite = false;
    double diskWriteMbS = 0.0;

    // engine
    bool isMoe = false;
    int64_t expertsVram = 0;
    int64_t expertsRam = 0;
    int64_t expertsTotal = 0;
    double expertsRamGib = 0.0;
    bool hasVramHitRate = false;
    double vramHitRate = 0.0;
    bool pleHostRam = false;
    double pleRamGib = 0.0;
    bool mtpEnabled = false;
    uint32_t mtpWidth = 0;
    uint32_t mtpDraftSlots = 0;
    bool hasMtpAcceptRate = false;
    double mtpAcceptRate = 0.0;
    bool hasMtpAvgWindow = false;
    double mtpAvgWindow = 0.0;
    // Optional speculative badge hint (e.g. DFlash 2 Q2/nf4 or MTP T=2)
    std::string speculativeLabel;
    int32_t layers = 0;
    int32_t linearLayers = 0;
    bool prefixCacheEnabled = true;
    uint64_t prefixCacheHits = 0;
    uint64_t prefixCacheReusedTokens = 0;
    uint64_t prefixCacheIdleSessions = 0;
    uint64_t contextUsedTokens = 0;
    uint64_t contextCapacityTokens = 0;

    // history
    std::vector<double> histDecodeTps;
    std::vector<double> histPrefillTps;
    std::vector<double> histGpuLoadPct;
    std::vector<double> histVramUsedGb;
    std::vector<double> histCpuPct;
    std::vector<double> histRamUsedGb;

    std::vector<TuiGpuInfo> gpus;
    std::vector<TuiWorkerInfo> workers;
    std::vector<TuiSlotInfo> slots;
    std::vector<TuiRequestRecord> recentRequests;
    std::vector<TuiLogEntry> logs;
    TuiConfigSnapshot config;
    TuiRuntimeLifecycleInfo runtime;
    TuiStateCacheInfo stateCache;
};

struct TuiViewState {
    TuiTab activeTab = TuiTab::Overview;
    bool paused = false;
    bool compactBanner = false;
    bool plainMode = false;
    TuiSeamMode seamMode = TuiSeamMode::Block;
    TuiDemoScenario demoScenario = TuiDemoScenario::Generating;
    int logFilterMinLevel = 0; // 0=all(Verbose/Debug/Info/Warn/Err), 1=Info+, 2=Warn+, 3=Err+
    int logScrollOffset = 0;   // lines scrolled up from bottom
    bool logFollowTail = true;
    int requestSelectedIndex = 0;
    int requestScrollOffset = 0;
    int configSelectedIndex = 0;
    int configScrollOffset = 0;
    int cacheSelectedIndex = 0;
    int cacheScrollOffset = 0;
    bool confirmRestartPending = false;
    int confirmYieldLevelPending = 0; // 0=none, 1=L1 kv_only, 2=L2 full_vram_yield
    std::string statusNotice;
    uint64_t tick = 0;
};

struct TuiAppOptions {
    bool demo = true;
    std::string serverUrl;
    std::string apiKey;
    TuiDemoScenario demoScenario = TuiDemoScenario::Generating;
    TuiTab initialTab = TuiTab::Overview;
    bool compactBanner = false;
    bool plainMode = false;
    TuiSeamMode seamMode = TuiSeamMode::Block;
    bool dumpSnapshot = false;
    int dumpCols = 120;
    int dumpRows = 36;
    int refreshMs = 250;
    const std::atomic<bool>* externalStopRequested = nullptr;
};

int Utf8DisplayWidth(std::string_view s) noexcept;
std::string FitDisplayWidth(std::string_view s, int targetWidth, bool ellipsis = true);
std::string StripAnsi(std::string_view s);

bool ParseTelemetryJson(const Json::Value& root, TuiSnapshot& out);
bool ParseLogsJson(const Json::Value& root, std::vector<TuiLogEntry>& out, uint64_t* latestSeqOut = nullptr);
bool ParseConfigJson(const Json::Value& root, TuiConfigSnapshot& out);

TuiSnapshot GenerateDemoSnapshot(uint64_t tick, TuiDemoScenario scenario);
std::string RenderTuiFrame(const TuiSnapshot& snap, const TuiViewState& state, int cols, int rows);

// Handles a single key press. Returns false if the user requested quit ('q' / Ctrl-C / Esc).
bool HandleTuiKey(int keyCode, TuiViewState& state, TuiSnapshot* demoTickTarget = nullptr);

int RunTuiApp(const TuiAppOptions& options);
int RunTuiPreviewApp(const TuiAppOptions& options);

} // namespace aila::server::tui
