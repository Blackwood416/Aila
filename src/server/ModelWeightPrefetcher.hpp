#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace aila::server {

enum class WeightPrefetchState : uint8_t {
    Idle = 0,
    Running = 1,
    Completed = 2,
    StoppedLowRam = 3,
    Cancelled = 4,
    Failed = 5,
};

inline constexpr std::string_view ToString(WeightPrefetchState s) noexcept {
    switch (s) {
        case WeightPrefetchState::Idle:          return "idle";
        case WeightPrefetchState::Running:       return "running";
        case WeightPrefetchState::Completed:     return "completed";
        case WeightPrefetchState::StoppedLowRam: return "stopped_low_ram";
        case WeightPrefetchState::Cancelled:     return "cancelled";
        case WeightPrefetchState::Failed:        return "failed";
    }
    return "unknown";
}

struct WeightPrefetchOptions {
    uint64_t maxBytes = 0;                     // 0 = all .safetensors shards in modelDir
    uint64_t minFreeRamBytes = 4ULL << 30;     // stop politely if host available RAM drops below 4 GiB
    bool skipSymlinks = true;
};

struct WeightPrefetchStatus {
    WeightPrefetchState state = WeightPrefetchState::Idle;
    uint64_t filesTotal = 0;
    uint64_t filesDone = 0;
    uint64_t bytesTotal = 0;
    uint64_t bytesPrefetched = 0;
    uint64_t elapsedMs = 0;
    uint64_t availRamBytes = 0;
    std::string lastError;
};

// Lightweight, zero-VRAM background OS page-cache warmer for model weight shards.
// Uses sequential buffered file reads into a small reusable scratch buffer so pages enter
// the OS Standby/Page Cache without inflating process private RAM or touching GPU drivers.
class ModelWeightPrefetcher final {
public:
    ModelWeightPrefetcher() = default;
    ~ModelWeightPrefetcher();

    ModelWeightPrefetcher(const ModelWeightPrefetcher&) = delete;
    ModelWeightPrefetcher& operator=(const ModelWeightPrefetcher&) = delete;

    // Starts async prewarming of .safetensors shards under modelDir.
    // Idempotent: if already running, returns current status with alreadyRunning=true.
    WeightPrefetchStatus Start(const std::filesystem::path& modelDir,
                               const WeightPrefetchOptions& opts,
                               bool* alreadyRunningOut = nullptr);

    WeightPrefetchStatus Start(std::vector<std::filesystem::path> modelDirs,
                               const WeightPrefetchOptions& opts,
                               bool* alreadyRunningOut = nullptr);

    // Signals cancellation without blocking.
    void Cancel() noexcept;

    // Signals cancellation and waits for the background thread to exit (bounded by one 4 MiB read).
    void CancelAndJoin() noexcept;

    WeightPrefetchStatus Snapshot() const;

    // Platform available physical RAM query (returns 0 if unavailable).
    static uint64_t QueryAvailableHostRamBytes() noexcept;

private:
    void RunWorker(std::vector<std::filesystem::path> modelDirs, WeightPrefetchOptions opts);

    mutable std::mutex mutex_;
    std::thread worker_;
    std::atomic<bool> cancelRequested_{false};
    WeightPrefetchStatus status_{};
};

} // namespace aila::server
