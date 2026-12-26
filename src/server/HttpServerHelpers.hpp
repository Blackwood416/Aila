#pragma once

#include "server/EnvCatalog.hpp"
#include "server/ServerLog.hpp"
#include "runtime/InferenceClient.hpp"
#include "utils/EnvUtils.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace aila::server::detail {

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

// Temporarily sets a single environment variable while launching a worker process.
class ScopedProcessEnv {
public:
    ScopedProcessEnv(std::string name, std::string_view value)
        : lock_(WorkerLaunchEnvMutex()), name_(std::move(name)) {
        saved_ = ReadProcessEnvUtf8(name_.c_str());
        if (!value.empty()) {
            SetProcessEnvUtf8(name_.c_str(), std::string(value));
        } else {
            UnsetProcessEnvUtf8(name_.c_str());
        }
    }
    ScopedProcessEnv(const ScopedProcessEnv&) = delete;
    ScopedProcessEnv& operator=(const ScopedProcessEnv&) = delete;
    ~ScopedProcessEnv() {
        if (saved_.has_value()) {
            SetProcessEnvUtf8(name_.c_str(), *saved_);
        } else {
            UnsetProcessEnvUtf8(name_.c_str());
        }
    }

private:
    std::unique_lock<std::recursive_mutex> lock_;
    std::string name_;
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


// PD Prefill workers only run prefill-only forward passes and state export;
// disable MTP / DFlash2 draft model loading on P-workers so maximum VRAM goes
// to the expert cache and prefill scratch without affecting D-workers.
class ScopedPdPrefillEnv {
public:
    ScopedPdPrefillEnv()
        : lock_(WorkerLaunchEnvMutex()) {
        const bool syncDraft = aila::env::read_flag("AILA_PD_DRAFT_SYNC", true);
        if (syncDraft) {
            // Keep MTP / DFlash2 enabled on P-workers so draft KV state can be
            // exported across cards alongside target KV. Force DFlash2 selector
            // codebooks onto host RAM because P-workers never run candidate selection.
            static constexpr std::string_view key = "AILA_DFLASH2_GPU_CODEBOOKS";
            saved_.emplace_back(std::string(key), ReadProcessEnvUtf8(key));
            SetProcessEnvUtf8(key, "0");
            return;
        }
        static constexpr std::string_view kUnsetKeys[] = {
            "AILA_DFLASH2_MODEL",
            "AILA_DFLASH2_QUANT",
            "AILA_DFLASH2_GPU_CODEBOOKS",
        };
        for (const std::string_view key : kUnsetKeys) {
            saved_.emplace_back(std::string(key), ReadProcessEnvUtf8(key));
            UnsetProcessEnvUtf8(key);
        }
        static constexpr std::pair<std::string_view, std::string_view> kSetKeys[] = {
            {"AILA_Q4E_SERVER_MTP", "0"},
            {"AILA_Q4E_MTP_DRAFT", "0"},
        };
        for (const auto& [key, val] : kSetKeys) {
            saved_.emplace_back(std::string(key), ReadProcessEnvUtf8(key));
            SetProcessEnvUtf8(key, val);
        }
    }
    ScopedPdPrefillEnv(const ScopedPdPrefillEnv&) = delete;
    ScopedPdPrefillEnv& operator=(const ScopedPdPrefillEnv&) = delete;
    ~ScopedPdPrefillEnv() {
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


inline bool ShouldOffloadToPdPrefill(size_t promptTokens,
                                     size_t bestDecodeLcp,
                                     size_t bestPrefillLcp,
                                     size_t pdMinPrefillTokens) noexcept {
    if (promptTokens < 2 || bestDecodeLcp >= promptTokens) return false;
    const size_t uncachedForDecode = promptTokens - bestDecodeLcp;
    if (uncachedForDecode < pdMinPrefillTokens) return false;
    // If D-worker already holds a longer prefix cache than P-worker, avoid
    // discarding D-worker's warm cache to recompute from scratch on P-worker
    // unless the uncached suffix is at least as large as D-worker's cached prefix.
    if (bestDecodeLcp > 0 && bestPrefillLcp < bestDecodeLcp &&
        uncachedForDecode < bestDecodeLcp) {
        return false;
    }
    return true;
}

inline bool IsStrongPrefixCacheMatch(size_t lcp, size_t cachedLen,
                                     uint64_t minPercent = 90,
                                     size_t longPrefixMinTokens = 512,
                                     uint64_t longPrefixMinPercent = 50) noexcept {
    if (cachedLen == 0 || lcp == 0) return false;
    if (static_cast<uint64_t>(lcp) * 100ULL >= static_cast<uint64_t>(cachedLen) * minPercent) {
        return true;
    }
    return lcp >= longPrefixMinTokens &&
           static_cast<uint64_t>(lcp) * 100ULL >= static_cast<uint64_t>(cachedLen) * longPrefixMinPercent;
}

struct PrefixCacheVictimCandidate {
    bool empty = false;
    bool hasImages = false;
    size_t tokenLen = 0;
    uint64_t lastUsedSeq = 0;
    size_t lcp = 0;
};

// Tiered-LRU eviction comparator (strict weak ordering via tuple key):
//   Tier 0: empty slot (evict first)
//   Tier 1: short text side request (< longPrefixProtectTokens)
//   Tier 2: long or multimodal prefix (>= longPrefixProtectTokens or hasImages)
// Within the same tier, evict the least-recently-used slot (smallest lastUsedSeq),
// breaking ties by shorter cached length and smaller LCP with the incoming prompt.
inline int PrefixCacheRetentionTier(const PrefixCacheVictimCandidate& cand,
                                    size_t longPrefixProtectTokens = 128) noexcept {
    if (cand.empty) return 0;
    if (cand.hasImages || cand.tokenLen >= longPrefixProtectTokens) return 2;
    return 1;
}

inline bool IsBetterPrefixCacheVictim(const PrefixCacheVictimCandidate& cand,
                                      const PrefixCacheVictimCandidate& cur,
                                      size_t longPrefixProtectTokens = 128) noexcept {
    const int candTier = PrefixCacheRetentionTier(cand, longPrefixProtectTokens);
    const int curTier = PrefixCacheRetentionTier(cur, longPrefixProtectTokens);
    if (candTier != curTier) return candTier < curTier;
    if (cand.lastUsedSeq != cur.lastUsedSeq) return cand.lastUsedSeq < cur.lastUsedSeq;
    if (cand.tokenLen != cur.tokenLen) return cand.tokenLen < cur.tokenLen;
    return cand.lcp < cur.lcp;
}

struct StageExpertCounts {
    int64_t vram = 0;
    int64_t ram = 0;
    double ramGib = 0.0;
};

struct AggregatedExpertCounts {
    bool valid = false;
    int64_t vram = 0;
    int64_t ram = 0;
    int64_t total = 0;
    double ramGib = 0.0;
};

// Aggregate MoE expert residency across pipeline stages within a single logical
// model replica (so PP stages sum together, while independent DP/PD worker
// replicas do not double-count the same model).
inline AggregatedExpertCounts AggregateWorkerStageExperts(
    const std::map<std::string, std::map<int, StageExpertCounts>>& byWorker,
    std::string_view preferredSource = "worker:llm") {
    AggregatedExpertCounts out;
    if (byWorker.empty()) return out;
    auto it = byWorker.find(std::string(preferredSource));
    if (it == byWorker.end() || it->second.empty()) {
        for (auto cand = byWorker.begin(); cand != byWorker.end(); ++cand) {
            if (!cand->second.empty()) {
                it = cand;
                break;
            }
        }
    }
    if (it == byWorker.end() || it->second.empty()) return out;
    out.valid = true;
    for (const auto& [stageId, sc] : it->second) {
        (void)stageId;
        out.vram += sc.vram;
        out.ram += sc.ram;
        out.ramGib += sc.ramGib;
    }
    out.total = out.vram + out.ram;
    return out;
}

inline bool prefix_diag_enabled() {
    static const bool enabled = [] {
        return aila::env::read_flag("AILA_SERVER_PREFIX_DIAG", false);
    }();
    return enabled;
}

inline bool ParseAfterToken(std::string_view text, std::string_view token, double& out) noexcept {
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

inline bool ParseIntAfterToken(std::string_view text, std::string_view token, int64_t& out) noexcept {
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

inline bool ParseStringAfterToken(std::string_view text, std::string_view token, std::string& out) {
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

inline std::string TrimAsciiWhitespace(std::string_view text) {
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

inline std::string ContentTypeBase(std::string_view raw) {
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
    explicit WorkerLogCapture(std::shared_ptr<runtime::InferenceClient> client,
                              std::string logSource = "worker:llm",
                              std::string diagnosticFileSuffix = {})
        : source(std::move(logSource)) {
        if (!client) return;
        const auto path = aila::env::read_string("AILA_SERVER_WORKER_LOG", "");
        if (!path.empty()) {
            std::filesystem::path diagPath = std::filesystem::u8path(path);
            if (!diagnosticFileSuffix.empty()) {
                diagPath += diagnosticFileSuffix;
            }
            file.open(diagPath, std::ios::binary);
            if (!file) throw std::runtime_error("Cannot open worker diagnostic log");
        }
        const int initLevel = std::max(0, static_cast<int>(DefaultServerLog().Level()));
        try { client->SetLogLevel(static_cast<uint32_t>(initLevel), std::chrono::seconds(5)); } catch (...) {}
        reader = std::thread([this, client] {
            try {
                uint64_t dropped = 0;
                for (;;) {
                    const auto entry = client->ReadLog(stopping.load() ? std::chrono::milliseconds(0) : std::chrono::milliseconds(50));
                    dropped = entry.droppedLogs;
                    if (entry.event) {
                        DefaultServerLog().Log(
                            ClampWorkerLogLevel(entry.event->level), source, entry.event->message);
                        if (file.is_open()) file << entry.event->message << '\n';
                    }
                    if (entry.status == runtime::InferenceReadStatus::Closed ||
                        (stopping.load() && entry.status == runtime::InferenceReadStatus::Timeout)) break;
                }
                if (file.is_open()) file << "[WorkerLogCapture] host_dropped=" << dropped << '\n';
                if (dropped > 0) {
                    DefaultServerLog().Warn(source,
                        "Host log queue dropped " + std::to_string(dropped) + " worker log entry(ies)");
                }
            } catch (const std::exception& e) {
                if (file.is_open()) file << "[WorkerLogCapture] error=" << e.what() << '\n';
                DefaultServerLog().Warn(source, std::string("Log reader stopped: ") + e.what());
            }
        });
    }
    ~WorkerLogCapture() { stopping.store(true); if (reader.joinable()) reader.join(); }
private:
    std::string source;
    std::ofstream file;
    std::atomic<bool> stopping{false};
    std::thread reader;
};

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
            // Capacity covers both waiting and executing jobs. Counting only
            // the queue let a pool of N workers accept up to 2N jobs.
            if (stopping || jobs.size() + runningJobs >= limit) return false;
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
                ++runningJobs;
            }
            try { job(); } catch (...) { /* Each admitted job owns its cleanup. */ }
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (runningJobs > 0) --runningJobs;
            }
        }
    }
    const size_t limit;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::function<void()>> jobs;
    std::vector<std::thread> threads;
    bool stopping = false;
    size_t runningJobs = 0;
};


struct PpTopologyInfo {
    std::vector<std::string> devices;
    std::string stageLayers;
    bool Enabled() const noexcept { return devices.size() >= 2; }
};

template <typename MapT>
inline PpTopologyInfo ReadPpTopologyEnv(const MapT& envMap) {
    PpTopologyInfo info;
    std::optional<std::string> devs;
    auto it = envMap.find("AILA_PP_DEVICES");
    if (it != envMap.end() && !it->second.empty()) {
        devs = it->second;
    } else {
        devs = ReadProcessEnvUtf8("AILA_PP_DEVICES");
    }
    if (devs && !devs->empty()) {
        size_t start = 0;
        while (start <= devs->size()) {
            const size_t comma = devs->find(',', start);
            const size_t end = (comma == std::string::npos) ? devs->size() : comma;
            std::string_view part(devs->data() + start, end - start);
            while (!part.empty() && std::isspace(static_cast<unsigned char>(part.front()))) part.remove_prefix(1);
            while (!part.empty() && std::isspace(static_cast<unsigned char>(part.back()))) part.remove_suffix(1);
            if (!part.empty()) info.devices.emplace_back(part);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    auto itLayers = envMap.find("AILA_PP_SPLIT");
    if (itLayers != envMap.end() && !itLayers->second.empty()) {
        info.stageLayers = itLayers->second;
    } else if (auto procLayers = ReadProcessEnvUtf8("AILA_PP_SPLIT"); procLayers && !procLayers->empty()) {
        info.stageLayers = *procLayers;
    }
    return info;
}

} // namespace aila::server::detail
