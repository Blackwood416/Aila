#pragma once

#include "server/EnvCatalog.hpp"
#include "server/ServerLog.hpp"
#include "runtime/InferenceClient.hpp"
#include "base/EnvUtils.hpp"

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

// Builds per-child environment deltas for worker launches without mutating the
// server's own process environment.

inline void AppendDeviceSelectorDelta(
    std::vector<runtime::EnvironmentDelta>& deltas,
    std::string_view selector) {
    if (!selector.empty()) {
        deltas.push_back(runtime::EnvironmentDelta::Set("ONEAPI_DEVICE_SELECTOR", std::string(selector)));
    }
}

inline void AppendProcessEnvDelta(
    std::vector<runtime::EnvironmentDelta>& deltas,
    std::string name,
    std::string_view value) {
    if (!value.empty()) {
        deltas.push_back(runtime::EnvironmentDelta::Set(std::move(name), std::string(value)));
    } else {
        deltas.push_back(runtime::EnvironmentDelta::Unset(std::move(name)));
    }
}

// The server publishes AILA_DFLASH2_MODEL (and its QUANT/GPU_CODEBOOKS
// companions) into its own process environment for the LLM worker. Media
// workers (ASR/align/TTS/YOLO) inherit that environment, and the legacy
// engine init path treats a non-empty AILA_DFLASH2_MODEL as a request to
// initialize the DFlash2 drafter, which only Qwen4Exp/Qwen35Hybrid targets
// support - ASR init then fails outright. Scrub the three variables in the
// media child environment delta; the server and LLM worker are unaffected.
inline void AppendDFlash2ScrubDeltas(std::vector<runtime::EnvironmentDelta>& deltas) {
    static constexpr std::string_view kKeys[] = {
        "AILA_DFLASH2_MODEL",
        "AILA_DFLASH2_QUANT",
        "AILA_DFLASH2_GPU_CODEBOOKS",
    };
    for (const std::string_view key : kKeys) {
        deltas.push_back(runtime::EnvironmentDelta::Unset(std::string(key)));
    }
}

// PD Prefill workers only run prefill-only forward passes and state export;
// when draft sync is enabled, keep MTP / DFlash2 enabled on P-workers so draft
// KV state can be exported across cards alongside target KV while forcing
// DFlash2 selector codebooks onto host RAM. When draft sync is disabled, scrub
// DFlash2 / MTP settings on P-workers so maximum VRAM goes to the expert cache
// and prefill scratch without affecting D-workers or the parent process.
inline void AppendPdPrefillDeltas(
    std::vector<runtime::EnvironmentDelta>& deltas,
    bool syncDraft) {
    if (syncDraft) {
        deltas.push_back(runtime::EnvironmentDelta::Set("AILA_DFLASH2_GPU_CODEBOOKS", "0"));
        return;
    }
    AppendDFlash2ScrubDeltas(deltas);
    deltas.push_back(runtime::EnvironmentDelta::Set("AILA_Q4E_SERVER_MTP", "0"));
    deltas.push_back(runtime::EnvironmentDelta::Set("AILA_Q4E_MTP_DRAFT", "0"));
}

inline void AppendPdPrefillDeltas(std::vector<runtime::EnvironmentDelta>& deltas) {
    AppendPdPrefillDeltas(deltas, aila::env::read_flag("AILA_PD_DRAFT_SYNC", true));
}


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
//   Tier 2: medium prompt prefix (>= longPrefixProtectTokens)
//   Tier 3: long conversation or multimodal prefix (>= longConversationProtectTokens or hasImages)
// Within the same tier, evict the least-recently-used slot (smallest lastUsedSeq),
// breaking ties by shorter cached length and smaller LCP with the incoming prompt.
// The dedicated long-conversation tier prevents bursts of 1K-2K side requests
// from evicting a cached 48K-100K conversation from the GPU slots.
inline constexpr size_t kLongConversationProtectTokens = 4096;

inline int PrefixCacheRetentionTier(const PrefixCacheVictimCandidate& cand,
                                    size_t longPrefixProtectTokens = 128,
                                    size_t longConversationProtectTokens = kLongConversationProtectTokens) noexcept {
    if (cand.empty) return 0;
    if (cand.hasImages || cand.tokenLen >= longConversationProtectTokens) return 3;
    if (cand.tokenLen >= longPrefixProtectTokens) return 2;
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

inline std::string_view TrimAsciiWhitespaceView(std::string_view text) noexcept {
    while (!text.empty() &&
           (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1);
    }
    while (!text.empty() &&
           (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1);
    }
    return text;
}

inline bool AsciiEqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

inline bool AcceptsGzipEncoding(std::string_view acceptEncoding) noexcept {
    size_t pos = 0;
    while (pos <= acceptEncoding.size()) {
        const size_t comma = acceptEncoding.find(',', pos);
        const std::string_view item = TrimAsciiWhitespaceView(
            acceptEncoding.substr(pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos));
        if (!item.empty()) {
            const size_t semi = item.find(';');
            const std::string_view coding = TrimAsciiWhitespaceView(item.substr(0, semi));
            if (AsciiEqualsIgnoreCase(coding, "gzip")) {
                bool rejectedByQ = false;
                if (semi != std::string_view::npos) {
                    std::string_view params = item.substr(semi + 1);
                    while (!params.empty()) {
                        const size_t nextSemi = params.find(';');
                        const std::string_view param = TrimAsciiWhitespaceView(
                            params.substr(0, nextSemi));
                        const size_t eq = param.find('=');
                        if (eq != std::string_view::npos) {
                            const std::string_view key = TrimAsciiWhitespaceView(param.substr(0, eq));
                            const std::string_view val = TrimAsciiWhitespaceView(param.substr(eq + 1));
                            if (AsciiEqualsIgnoreCase(key, "q") && !val.empty()) {
                                bool allZeroOrDot = true;
                                bool hasDigit = false;
                                for (char ch : val) {
                                    if (ch == '0') {
                                        hasDigit = true;
                                    } else if (ch != '.') {
                                        allZeroOrDot = false;
                                        break;
                                    }
                                }
                                if (hasDigit && allZeroOrDot) {
                                    rejectedByQ = true;
                                }
                            }
                        }
                        if (nextSemi == std::string_view::npos) break;
                        params.remove_prefix(nextSemi + 1);
                    }
                }
                if (!rejectedByQ) return true;
            }
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return false;
}

inline std::string_view StripWeakEtagPrefix(std::string_view tag) noexcept {
    tag = TrimAsciiWhitespaceView(tag);
    if (tag.size() >= 2 && (tag[0] == 'W' || tag[0] == 'w') && tag[1] == '/') {
        tag.remove_prefix(2);
    }
    return tag;
}

inline bool IfNoneMatchMatches(std::string_view ifNoneMatch, std::string_view etag) noexcept {
    etag = StripWeakEtagPrefix(etag);
    if (etag.empty() || ifNoneMatch.empty()) return false;
    const std::string_view trimmed = TrimAsciiWhitespaceView(ifNoneMatch);
    if (trimmed == "*") return true;

    size_t pos = 0;
    while (pos < trimmed.size()) {
        // Parse comma-separated entity-tags while respecting quoted strings.
        size_t start = pos;
        bool inQuotes = false;
        while (pos < trimmed.size()) {
            const char ch = trimmed[pos];
            if (ch == '"' && (pos == start || trimmed[pos - 1] != '\\')) {
                inQuotes = !inQuotes;
            } else if (ch == ',' && !inQuotes) {
                break;
            }
            ++pos;
        }
        const std::string_view candidate = StripWeakEtagPrefix(trimmed.substr(start, pos - start));
        if (!candidate.empty() && (candidate == "*" || candidate == etag)) {
            return true;
        }
        if (pos < trimmed.size() && trimmed[pos] == ',') {
            ++pos;
        }
    }
    return false;
}

inline bool ShouldGzipWebUiAsset(std::string_view contentType) noexcept {
    return contentType != "font/woff2";
}

inline std::string_view WebUiAssetCacheControl(std::string_view path,
                                               std::string_view contentType) noexcept {
    constexpr std::string_view kKatexPrefix = "/vendor/katex/";
    if (contentType == "font/woff2" ||
        (path.size() >= kKatexPrefix.size() && path.substr(0, kKatexPrefix.size()) == kKatexPrefix)) {
        return "public, max-age=86400, immutable";
    }
    return "no-cache";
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

inline int ResolveHttpServerExitCode(
    bool shutdownSucceeded, bool workerFaultExit, bool restartRequested) noexcept {
    if (restartRequested) {
        return 0;
    }
    if (workerFaultExit) {
        return 3;
    }
    return shutdownSucceeded ? 0 : 2;
}

} // namespace aila::server::detail
