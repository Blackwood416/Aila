#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace aila::server {

enum class RuntimePowerState : uint8_t {
    Initializing = 0,
    Active = 1,
    Draining = 2,
    Suspending = 3,
    Suspended = 4,
    Resuming = 5,
    Failed = 6,
    Stopping = 7,
};

inline constexpr std::string_view ToString(RuntimePowerState s) noexcept {
    switch (s) {
        case RuntimePowerState::Initializing: return "initializing";
        case RuntimePowerState::Active:       return "active";
        case RuntimePowerState::Draining:     return "draining";
        case RuntimePowerState::Suspending:   return "suspending";
        case RuntimePowerState::Suspended:    return "suspended";
        case RuntimePowerState::Resuming:     return "resuming";
        case RuntimePowerState::Failed:       return "failed";
        case RuntimePowerState::Stopping:     return "stopping";
    }
    return "unknown";
}

enum class YieldLevel : uint8_t {
    None = 0,
    KvOnly = 1,
    FullVramYield = 2,
};

inline constexpr std::string_view ToString(YieldLevel l) noexcept {
    switch (l) {
        case YieldLevel::None:          return "none";
        case YieldLevel::KvOnly:        return "kv_only";
        case YieldLevel::FullVramYield: return "full_vram_yield";
    }
    return "none";
}

inline std::optional<YieldLevel> ParseYieldLevel(std::string_view s) noexcept {
    if (s == "1" || s == "kv_only" || s == "kv") return YieldLevel::KvOnly;
    if (s == "2" || s == "full" || s == "full_vram_yield" || s == "full_workers") return YieldLevel::FullVramYield;
    return std::nullopt;
}

enum class YieldScope : uint8_t {
    All = 0,
    Llm = 1,
    Media = 2,
};

inline constexpr std::string_view ToString(YieldScope s) noexcept {
    switch (s) {
        case YieldScope::All:   return "all";
        case YieldScope::Llm:   return "llm";
        case YieldScope::Media: return "media";
    }
    return "all";
}

inline std::optional<YieldScope> ParseYieldScope(std::string_view s) noexcept {
    if (s == "all") return YieldScope::All;
    if (s == "llm") return YieldScope::Llm;
    if (s == "media") return YieldScope::Media;
    return std::nullopt;
}

enum class YieldSnapshotTier : uint8_t {
    Auto = 0,
    Ram = 1,
    Disk = 2,
};

inline constexpr std::string_view ToString(YieldSnapshotTier t) noexcept {
    switch (t) {
        case YieldSnapshotTier::Auto: return "auto";
        case YieldSnapshotTier::Ram:  return "ram";
        case YieldSnapshotTier::Disk: return "disk";
    }
    return "auto";
}

inline std::optional<YieldSnapshotTier> ParseYieldSnapshotTier(std::string_view s) noexcept {
    if (s == "auto") return YieldSnapshotTier::Auto;
    if (s == "ram") return YieldSnapshotTier::Ram;
    if (s == "disk") return YieldSnapshotTier::Disk;
    return std::nullopt;
}

enum class DrainPolicy : uint8_t {
    Wait = 0,
    Cancel = 1,
};

inline std::optional<DrainPolicy> ParseDrainPolicy(std::string_view s) noexcept {
    if (s == "wait") return DrainPolicy::Wait;
    if (s == "cancel") return DrainPolicy::Cancel;
    return std::nullopt;
}

enum class RestoreSessionPolicy : uint8_t {
    None = 0,
    Locked = 1,
    Latest = 2,
};

inline std::optional<RestoreSessionPolicy> ParseRestoreSessionPolicy(std::string_view s) noexcept {
    if (s == "none" || s == "on_demand") return RestoreSessionPolicy::None;
    if (s == "locked" || s == "eager_locked") return RestoreSessionPolicy::Locked;
    if (s == "latest" || s == "eager_top1" || s == "eager_all") return RestoreSessionPolicy::Latest;
    return std::nullopt;
}

struct YieldRequest {
    YieldLevel level = YieldLevel::FullVramYield;
    YieldScope scope = YieldScope::All;
    DrainPolicy drainPolicy = DrainPolicy::Wait;
    bool cancelOnDrainTimeout = false;
    uint64_t drainTimeoutMs = 30000;
    YieldSnapshotTier snapshotTier = YieldSnapshotTier::Auto;
    std::optional<bool> autoResume; // nullopt -> inherits server default
    uint64_t leaseTtlMs = 1800000;  // 30 minutes default; 0 = unlimited
    bool leaseTtlExplicit = false;
    std::string reason;
    bool allowStateLoss = false;
};

struct ResumeRequest {
    std::string leaseId;
    bool force = false;
    RestoreSessionPolicy restoreSessions = RestoreSessionPolicy::None;
    uint64_t timeoutMs = 120000;
};

struct SessionPreserveSummary {
    size_t preservedSessions = 0;
    size_t skippedUnsupported = 0;
    size_t skippedOther = 0;
    uint64_t exportedBytes = 0;
    std::string errorMessage;
};

struct VramObservation {
    bool valid = false;
    uint64_t usedBytes = 0;
    uint64_t availableBytes = 0;
    uint64_t budgetBytes = 0;
};

struct RuntimeLifecycleStatus {
    RuntimePowerState state = RuntimePowerState::Initializing;
    YieldLevel yieldLevel = YieldLevel::None;
    YieldScope yieldScope = YieldScope::All;
    YieldSnapshotTier snapshotTier = YieldSnapshotTier::Auto;
    bool autoResume = true;
    std::string leaseId;
    std::string reason;
    uint64_t leaseExpiresAtMs = 0;
    uint64_t leaseRemainingMs = 0;
    uint64_t suspendedAtMs = 0;
    uint64_t lastResumeMs = 0;
    size_t preservedSessions = 0;
    size_t lastRestoredSessions = 0;
    uint64_t exportedBytes = 0;
    uint64_t vramBeforeBytes = 0;
    uint64_t vramAfterBytes = 0;
    uint64_t vramReclaimedBytes = 0;
    uint64_t requiredResumeVramBytes = 0;
    uint64_t yieldCount = 0;
    uint64_t resumeCount = 0;
    std::string lastError;
};

struct LifecycleOpResult {
    bool ok = false;
    int httpStatus = 200;
    std::string errorCode;
    std::string errorMessage;
    RuntimeLifecycleStatus status;
    uint64_t elapsedMs = 0;
    uint64_t vramAvailableBytes = 0;
    uint64_t vramRequiredBytes = 0;
};

enum class EnsureActiveOutcome : uint8_t {
    Ready = 0,
    Suspending = 1,
    LeaseHeld = 2,
    InsufficientVram = 3,
    ResumeFailed = 4,
    Timeout = 5,
    Stopping = 6,
    Initializing = 7,
};

struct EnsureActiveResult {
    EnsureActiveOutcome outcome = EnsureActiveOutcome::Ready;
    std::string reason;
    std::string leaseId;
    std::string detail;
};

// Dependency adapter injected by RequestRunner (or CPU fakes in unit tests).
struct RuntimeLifecycleHooks {
    std::function<size_t()> activeRequestCount;
    std::function<void(const std::string& reason)> cancelActiveRequests;
    std::function<SessionPreserveSummary(const YieldRequest&)> preserveSessions;
    // Level 2: gracefully shutdown workers and wait for process exit.
    std::function<bool(YieldScope, std::string& errOut)> shutdownWorkers;
    // Level 1: release GPU sessions and call WorkerTrimMemory (weights stay loaded).
    std::function<bool(YieldScope, std::string& errOut)> releaseKvAndTrimWorkers;
    // Respawn workers (Level 2) or mark Level 1 active again; returns restored session count if eager.
    std::function<bool(YieldLevel, YieldScope, RestoreSessionPolicy, size_t& restoredOut, std::string& errOut)> respawnWorkers;
    // Optional DXGI/Sysman VRAM probe for telemetry & preflight guard.
    std::function<VramObservation()> probeVram;
};

class RuntimeLifecycleController final {
public:
    explicit RuntimeLifecycleController(bool defaultAutoResume = true,
                                        uint64_t preflightMarginBytes = 512ull << 20);

    void SetHooks(RuntimeLifecycleHooks hooks);
    void SetDefaultAutoResume(bool enabled) noexcept;
    void SetPreflightMarginBytes(uint64_t marginBytes) noexcept;

    void MarkInitializing() noexcept;
    void MarkActive() noexcept;
    void MarkFailed(std::string detail) noexcept;
    void MarkStopping() noexcept;

    RuntimePowerState StateFast() const noexcept {
        return stateFast_.load(std::memory_order_acquire);
    }
    RuntimeLifecycleStatus Status() const;
    // Authoritative monotonic-clock check used by request admission (immune to system_clock skew).
    bool IsAutoResumeBlocked() const noexcept;

    // Executes Active -> Draining -> Suspending -> Suspended.
    LifecycleOpResult YieldRuntime(const YieldRequest& req);

    // Executes Suspended/Failed -> Resuming -> Active (single-flight coalesced).
    LifecycleOpResult Resume(const ResumeRequest& req);

    // Called at request admission: fast-path returns Ready when Active;
    // respects lease/auto-resume & VRAM preflight when Suspended.
    EnsureActiveResult EnsureActiveForRequest(std::chrono::milliseconds waitBudget);

private:
    static uint64_t NowSteadyMs() noexcept;
    static uint64_t NowEpochMs() noexcept;
    bool IsLeaseBlockingAutoResumeLocked(uint64_t nowSteadyMs) const noexcept;
    void SetStateLocked(RuntimePowerState next) noexcept;
    LifecycleOpResult RunResumeInternal(const ResumeRequest& req, bool isAutoWake);

    mutable std::mutex mutex_;
    std::condition_variable stateCv_;
    RuntimeLifecycleHooks hooks_;

    std::atomic<RuntimePowerState> stateFast_{RuntimePowerState::Initializing};
    RuntimeLifecycleStatus status_{};
    bool defaultAutoResume_ = true;
    uint64_t preflightMarginBytes_ = 512ull << 20;
    uint64_t leaseSeq_ = 0;
    uint64_t leaseExpiresAtSteadyMs_ = 0;

    // Single-flight resume coordination.
    bool resumeInProgress_ = false;
    std::optional<LifecycleOpResult> lastResumeResult_;
};

} // namespace aila::server
