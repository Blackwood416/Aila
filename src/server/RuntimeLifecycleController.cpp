#include "server/RuntimeLifecycleController.hpp"

#include <algorithm>
#include <thread>

namespace aila::server {

RuntimeLifecycleController::RuntimeLifecycleController(bool defaultAutoResume,
                                                       uint64_t preflightMarginBytes)
    : defaultAutoResume_(defaultAutoResume),
      preflightMarginBytes_(preflightMarginBytes) {
    status_.state = RuntimePowerState::Initializing;
    status_.autoResume = defaultAutoResume;
}

uint64_t RuntimeLifecycleController::NowSteadyMs() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

uint64_t RuntimeLifecycleController::NowEpochMs() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

void RuntimeLifecycleController::SetHooks(RuntimeLifecycleHooks hooks) {
    std::lock_guard<std::mutex> lock(mutex_);
    hooks_ = std::move(hooks);
}

void RuntimeLifecycleController::SetDefaultAutoResume(bool enabled) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    defaultAutoResume_ = enabled;
    if (status_.state == RuntimePowerState::Active || status_.state == RuntimePowerState::Initializing) {
        status_.autoResume = enabled;
    }
}

void RuntimeLifecycleController::SetPreflightMarginBytes(uint64_t marginBytes) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    preflightMarginBytes_ = marginBytes;
}

void RuntimeLifecycleController::SetStateLocked(RuntimePowerState next) noexcept {
    status_.state = next;
    stateFast_.store(next, std::memory_order_release);
}

void RuntimeLifecycleController::MarkInitializing() noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        SetStateLocked(RuntimePowerState::Initializing);
    }
    stateCv_.notify_all();
}

void RuntimeLifecycleController::MarkActive() noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        SetStateLocked(RuntimePowerState::Active);
        status_.yieldLevel = YieldLevel::None;
        status_.leaseId.clear();
        status_.reason.clear();
        status_.leaseExpiresAtMs = 0;
        status_.leaseRemainingMs = 0;
        leaseExpiresAtSteadyMs_ = 0;
        status_.lastError.clear();
    }
    stateCv_.notify_all();
}

void RuntimeLifecycleController::MarkFailed(std::string detail) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        SetStateLocked(RuntimePowerState::Failed);
        status_.lastError = std::move(detail);
    }
    stateCv_.notify_all();
}

void RuntimeLifecycleController::MarkStopping() noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        SetStateLocked(RuntimePowerState::Stopping);
    }
    stateCv_.notify_all();
}

RuntimeLifecycleStatus RuntimeLifecycleController::Status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    RuntimeLifecycleStatus out = status_;
    if (out.state == RuntimePowerState::Suspended && leaseExpiresAtSteadyMs_ > 0) {
        const uint64_t nowSteady = NowSteadyMs();
        out.leaseRemainingMs = (leaseExpiresAtSteadyMs_ > nowSteady)
            ? (leaseExpiresAtSteadyMs_ - nowSteady) : 0;
    } else {
        out.leaseRemainingMs = 0;
    }
    return out;
}

bool RuntimeLifecycleController::IsAutoResumeBlocked() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (status_.state != RuntimePowerState::Suspended) return false;
    return IsLeaseBlockingAutoResumeLocked(NowSteadyMs());
}

bool RuntimeLifecycleController::IsLeaseBlockingAutoResumeLocked(uint64_t nowSteadyMs) const noexcept {
    if (status_.autoResume) return false;
    if (leaseExpiresAtSteadyMs_ > 0 && nowSteadyMs >= leaseExpiresAtSteadyMs_) {
        return false; // Lease TTL expired -> safety unblock.
    }
    return true;
}

LifecycleOpResult RuntimeLifecycleController::YieldRuntime(const YieldRequest& req) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsedMs = [&] {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());
    };

    RuntimeLifecycleHooks hooksCopy;
    bool effectiveAutoResume = true;
    bool upgradingFromL1 = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // When an explicit external reason (e.g. "comfyui") or explicit positive lease_ttl_ms
        // is provided without an explicit auto_resume override, default to blocking auto-resume.
        if (req.autoResume.has_value()) {
            effectiveAutoResume = *req.autoResume;
        } else if (!req.reason.empty() || (req.leaseTtlExplicit && req.leaseTtlMs > 0)) {
            effectiveAutoResume = false;
        } else {
            effectiveAutoResume = defaultAutoResume_;
        }
        if (status_.state == RuntimePowerState::Stopping) {
            return {false, 503, "server_stopping", "Server is stopping", status_, elapsedMs(), 0, 0};
        }
        if (status_.state == RuntimePowerState::Initializing) {
            return {false, 503, "server_initializing", "Models are still loading; wait until ready before yielding",
                    status_, elapsedMs(), 0, 0};
        }
        if (status_.state == RuntimePowerState::Draining ||
            status_.state == RuntimePowerState::Suspending ||
            status_.state == RuntimePowerState::Resuming) {
            return {false, 409, "runtime_transition_in_progress",
                    "Another runtime lifecycle transition is already in progress",
                    status_, elapsedMs(), 0, 0};
        }
        if (status_.state == RuntimePowerState::Suspended) {
            const uint64_t nowSteady = NowSteadyMs();
            const bool activeBlockingLease = IsLeaseBlockingAutoResumeLocked(nowSteady);
            // Never allow any repeat or upgrade call to weaken an active blocking lease.
            if (activeBlockingLease && effectiveAutoResume) {
                return {false, 409, "lease_held",
                        "Cannot relax auto_resume while an active VRAM yield lease is held",
                        status_, elapsedMs(), 0, 0};
            }
            // Idempotent when already suspended at equal or deeper yield level.
            if (static_cast<uint8_t>(status_.yieldLevel) >= static_cast<uint8_t>(req.level)) {
                if (activeBlockingLease) {
                    if (!req.reason.empty() && !status_.reason.empty() && req.reason != status_.reason) {
                        return {false, 409, "lease_held",
                                "Another active VRAM yield lease is already held",
                                status_, elapsedMs(), 0, 0};
                    }
                    // Idempotent read-only return: do not allow unauthenticated TTL extension.
                    auto out = status_;
                    out.leaseRemainingMs = (leaseExpiresAtSteadyMs_ > nowSteady)
                        ? (leaseExpiresAtSteadyMs_ - nowSteady) : 0;
                    return {true, 200, {}, {}, std::move(out), elapsedMs(), 0, 0};
                }
                status_.autoResume = effectiveAutoResume;
                if (!req.reason.empty()) status_.reason = req.reason;
                const uint64_t nowEpoch = NowEpochMs();
                if (req.leaseTtlMs > 0) {
                    leaseExpiresAtSteadyMs_ = nowSteady + req.leaseTtlMs;
                    status_.leaseExpiresAtMs = nowEpoch + req.leaseTtlMs;
                } else {
                    leaseExpiresAtSteadyMs_ = 0;
                    status_.leaseExpiresAtMs = 0;
                }
                auto out = status_;
                out.leaseRemainingMs = (leaseExpiresAtSteadyMs_ > nowSteady)
                    ? (leaseExpiresAtSteadyMs_ - nowSteady) : 0;
                return {true, 200, {}, {}, std::move(out), elapsedMs(), 0, 0};
            }
            // Upgrading Level 1 -> Level 2 proceeds through Suspending directly.
            upgradingFromL1 = true;
            SetStateLocked(RuntimePowerState::Suspending);
            hooksCopy = hooks_;
        } else if (status_.state == RuntimePowerState::Active) {
            SetStateLocked(RuntimePowerState::Draining);
            hooksCopy = hooks_;
        } else {
            return {false, 409, "runtime_failed",
                    "Runtime is in failed state; call resume with force=true to recover",
                    status_, elapsedMs(), 0, 0};
        }
    }
    stateCv_.notify_all();

    // RAII guard ensures any unexpected exception inside hooks never wedges the state machine.
    struct YieldGuard {
        RuntimeLifecycleController* self;
        bool active = true;
        ~YieldGuard() {
            if (!active) return;
            {
                std::lock_guard<std::mutex> lock(self->mutex_);
                if (self->status_.state != RuntimePowerState::Stopping) {
                    self->status_.lastError = "Unexpected exception during VRAM yield";
                    self->SetStateLocked(RuntimePowerState::Failed);
                }
            }
            self->stateCv_.notify_all();
        }
    } yieldGuard{this};

    // Phase 1: Drain in-flight requests (when transitioning from Active).
    if (StateFast() == RuntimePowerState::Draining) {
        if (req.drainPolicy == DrainPolicy::Cancel && hooksCopy.cancelActiveRequests) {
            hooksCopy.cancelActiveRequests(req.reason.empty() ? "vram_yield" : req.reason);
        }
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(req.drainTimeoutMs);
        bool drained = false;
        for (;;) {
            const size_t active = hooksCopy.activeRequestCount ? hooksCopy.activeRequestCount() : 0;
            if (active == 0) {
                drained = true;
                break;
            }
            if (StateFast() == RuntimePowerState::Stopping) {
                yieldGuard.active = false;
                return {false, 503, "server_stopping", "Server stopped while draining", Status(), elapsedMs(), 0, 0};
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!drained && req.cancelOnDrainTimeout && hooksCopy.cancelActiveRequests) {
            hooksCopy.cancelActiveRequests("vram_yield_drain_timeout");
            const auto cancelDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (std::chrono::steady_clock::now() < cancelDeadline) {
                if (!hooksCopy.activeRequestCount || hooksCopy.activeRequestCount() == 0) {
                    drained = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        if (!drained) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (status_.state == RuntimePowerState::Draining) {
                    SetStateLocked(RuntimePowerState::Active);
                }
            }
            yieldGuard.active = false;
            stateCv_.notify_all();
            return {false, 409, "drain_timeout",
                    "In-flight requests did not finish within drain_timeout_ms",
                    Status(), elapsedMs(), 0, 0};
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (status_.state == RuntimePowerState::Stopping) {
                yieldGuard.active = false;
                return {false, 503, "server_stopping", "Server is stopping", status_, elapsedMs(), 0, 0};
            }
            SetStateLocked(RuntimePowerState::Suspending);
        }
        stateCv_.notify_all();
    }

    const RuntimePowerState rollbackState = upgradingFromL1
        ? RuntimePowerState::Suspended : RuntimePowerState::Active;

    // Phase 2: Probe VRAM before teardown & preserve active/cached sessions.
    const VramObservation vramBefore = hooksCopy.probeVram ? hooksCopy.probeVram() : VramObservation{};
    SessionPreserveSummary preserved;
    if (hooksCopy.preserveSessions) {
        preserved = hooksCopy.preserveSessions(req);
        if (!preserved.errorMessage.empty() && !req.allowStateLoss) {
            bool stoppingNow = false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stoppingNow = (status_.state == RuntimePowerState::Stopping);
                if (!stoppingNow) {
                    SetStateLocked(rollbackState);
                    status_.lastError = preserved.errorMessage;
                }
            }
            yieldGuard.active = false;
            stateCv_.notify_all();
            if (stoppingNow) {
                return {false, 503, "server_stopping", "Server is stopping", Status(), elapsedMs(), 0, 0};
            }
            return {false, 409, "state_preserve_failed", preserved.errorMessage, Status(), elapsedMs(), 0, 0};
        }
        if (preserved.skippedUnsupported > 0 && !req.allowStateLoss) {
            const std::string msg = "Active model backend does not support state snapshot; "
                                    "pass allow_state_loss=true to yield without preserving sessions";
            bool stoppingNow = false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stoppingNow = (status_.state == RuntimePowerState::Stopping);
                if (!stoppingNow) {
                    SetStateLocked(rollbackState);
                    status_.lastError = msg;
                }
            }
            yieldGuard.active = false;
            stateCv_.notify_all();
            if (stoppingNow) {
                return {false, 503, "server_stopping", "Server is stopping", Status(), elapsedMs(), 0, 0};
            }
            return {false, 409, "state_snapshot_unsupported", msg, Status(), elapsedMs(), 0, 0};
        }
    }

    // Phase 3: Release GPU resources according to yield level.
    std::string releaseErr;
    bool releasedOk = true;
    if (req.level == YieldLevel::FullVramYield) {
        if (hooksCopy.shutdownWorkers) {
            releasedOk = hooksCopy.shutdownWorkers(req.scope, releaseErr);
        }
    } else if (req.level == YieldLevel::KvOnly) {
        if (hooksCopy.releaseKvAndTrimWorkers) {
            releasedOk = hooksCopy.releaseKvAndTrimWorkers(req.scope, releaseErr);
        }
    }
    if (!releasedOk) {
        bool stoppingNow = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stoppingNow = (status_.state == RuntimePowerState::Stopping);
            if (!stoppingNow) {
                SetStateLocked(RuntimePowerState::Failed);
                status_.lastError = releaseErr.empty() ? "Worker teardown failed during VRAM yield" : releaseErr;
            }
        }
        yieldGuard.active = false;
        stateCv_.notify_all();
        if (stoppingNow) {
            return {false, 503, "server_stopping", "Server is stopping", Status(), elapsedMs(), 0, 0};
        }
        return {false, 500, "vram_yield_failed",
                releaseErr.empty() ? "Worker teardown failed during VRAM yield" : releaseErr,
                Status(), elapsedMs(), 0, 0};
    }

    const VramObservation vramAfter = hooksCopy.probeVram ? hooksCopy.probeVram() : VramObservation{};
    const uint64_t nowSteady = NowSteadyMs();
    const uint64_t nowEpoch = NowEpochMs();

    RuntimeLifecycleStatus snap;
    bool stoppingNow = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stoppingNow = (status_.state == RuntimePowerState::Stopping);
        if (!stoppingNow) {
            const uint64_t seq = ++leaseSeq_;
            status_.yieldLevel = req.level;
            status_.yieldScope = req.scope;
            status_.snapshotTier = req.snapshotTier;
            status_.autoResume = effectiveAutoResume;
            status_.leaseId = "yl_" + std::to_string(seq) + "_" + std::to_string(nowEpoch);
            status_.reason = req.reason;
            status_.suspendedAtMs = nowEpoch;
            leaseExpiresAtSteadyMs_ = req.leaseTtlMs > 0 ? (nowSteady + req.leaseTtlMs) : 0;
            status_.leaseExpiresAtMs = req.leaseTtlMs > 0 ? (nowEpoch + req.leaseTtlMs) : 0;
            status_.leaseRemainingMs = req.leaseTtlMs;
            status_.preservedSessions = preserved.preservedSessions;
            status_.exportedBytes = preserved.exportedBytes;
            status_.vramBeforeBytes = vramBefore.valid ? vramBefore.usedBytes : 0;
            status_.vramAfterBytes = vramAfter.valid ? vramAfter.usedBytes : 0;
            status_.vramReclaimedBytes = (vramBefore.valid && vramAfter.valid && vramBefore.usedBytes > vramAfter.usedBytes)
                ? (vramBefore.usedBytes - vramAfter.usedBytes) : 0;
            if (status_.vramReclaimedBytes > 0) {
                status_.requiredResumeVramBytes = status_.vramReclaimedBytes;
            }
            status_.lastError.clear();
            ++status_.yieldCount;
            SetStateLocked(RuntimePowerState::Suspended);
        }
        snap = status_;
    }
    yieldGuard.active = false;
    stateCv_.notify_all();
    if (stoppingNow) {
        return {false, 503, "server_stopping", "Server is stopping", std::move(snap), elapsedMs(), 0, 0};
    }
    return {true, 200, {}, {}, std::move(snap), elapsedMs(),
            vramAfter.valid ? vramAfter.availableBytes : 0, 0};
}

LifecycleOpResult RuntimeLifecycleController::Resume(const ResumeRequest& req) {
    return RunResumeInternal(req, /*isAutoWake=*/false);
}

LifecycleOpResult RuntimeLifecycleController::RunResumeInternal(const ResumeRequest& req, bool isAutoWake) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsedMs = [&] {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());
    };

    RuntimeLifecycleHooks hooksCopy;
    YieldLevel levelToRestore = YieldLevel::FullVramYield;
    YieldScope scopeToRestore = YieldScope::All;
    uint64_t requiredVram = 0;
    uint64_t vramAfterBaseline = 0;
    uint64_t marginBytes = 0;

    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (status_.state == RuntimePowerState::Stopping) {
            return {false, 503, "server_stopping", "Server is stopping", status_, elapsedMs(), 0, 0};
        }
        if (status_.state == RuntimePowerState::Active) {
            return {true, 200, {}, {}, status_, elapsedMs(), 0, 0};
        }
        if (status_.state == RuntimePowerState::Draining ||
            status_.state == RuntimePowerState::Suspending) {
            return {false, 409, "runtime_suspending",
                    "Runtime is currently suspending; wait until suspended before resuming",
                    status_, elapsedMs(), 0, 0};
        }
        if (status_.state == RuntimePowerState::Resuming && resumeInProgress_) {
            // Single-flight coalescing: wait for the leader resume to finish.
            const auto waitLimit = std::chrono::milliseconds(req.timeoutMs > 0 ? req.timeoutMs : 120000);
            const bool done = stateCv_.wait_for(lock, waitLimit, [&] {
                return !resumeInProgress_ || status_.state == RuntimePowerState::Stopping;
            });
            if (!done) {
                return {false, 504, "resume_timeout", "Timed out waiting for runtime resume",
                        status_, elapsedMs(), 0, 0};
            }
            if (lastResumeResult_) {
                auto copy = *lastResumeResult_;
                copy.elapsedMs = elapsedMs();
                return copy;
            }
            return {status_.state == RuntimePowerState::Active,
                    status_.state == RuntimePowerState::Active ? 200 : 503,
                    status_.state == RuntimePowerState::Active ? std::string{} : std::string("resume_failed"),
                    status_.lastError, status_, elapsedMs(), 0, 0};
        }
        if (status_.state == RuntimePowerState::Initializing) {
            return {false, 503, "server_initializing", "Server is still initializing", status_, elapsedMs(), 0, 0};
        }
        if (status_.state == RuntimePowerState::Failed && !req.force) {
            return {false, 409, "runtime_failed",
                    "Runtime is in failed state; pass force=true to attempt recovery",
                    status_, elapsedMs(), 0, 0};
        }
        if (status_.state == RuntimePowerState::Suspended) {
            const uint64_t nowSteady = NowSteadyMs();
            const bool activeBlockingLease = IsLeaseBlockingAutoResumeLocked(nowSteady);
            if (!isAutoWake && !req.force && !status_.leaseId.empty()) {
                if ((!req.leaseId.empty() && req.leaseId != status_.leaseId) ||
                    (activeBlockingLease && req.leaseId.empty())) {
                    return {false, 409, "lease_mismatch",
                            "Active VRAM yield lease requires matching lease_id or force=true",
                            status_, elapsedMs(), 0, 0};
                }
            }
            if (isAutoWake && activeBlockingLease) {
                return {false, 503, "runtime_suspended",
                        "Runtime is suspended under an active VRAM yield lease",
                        status_, elapsedMs(), 0, 0};
            }
        }

        levelToRestore = status_.yieldLevel == YieldLevel::None
            ? YieldLevel::FullVramYield : status_.yieldLevel;
        scopeToRestore = status_.yieldScope;
        requiredVram = status_.requiredResumeVramBytes;
        vramAfterBaseline = status_.vramAfterBytes;
        marginBytes = preflightMarginBytes_;
        hooksCopy = hooks_;
        resumeInProgress_ = true;
        lastResumeResult_.reset();
        SetStateLocked(RuntimePowerState::Resuming);
    }
    stateCv_.notify_all();

    // RAII guard ensures resumeInProgress_ is always cleared even if hooks throw.
    struct ResumeGuard {
        RuntimeLifecycleController* self;
        bool active = true;
        ~ResumeGuard() {
            if (!active) return;
            {
                std::lock_guard<std::mutex> lock(self->mutex_);
                self->resumeInProgress_ = false;
                if (self->status_.state != RuntimePowerState::Stopping) {
                    self->status_.lastError = "Unexpected exception during runtime resume";
                    self->SetStateLocked(RuntimePowerState::Failed);
                }
                self->lastResumeResult_ = LifecycleOpResult{
                    false, 500, "resume_failed", self->status_.lastError, self->status_, 0, 0, 0};
            }
            self->stateCv_.notify_all();
        }
    } resumeGuard{this};

    // VRAM preflight guard before spawning GPU workers (skip if force=true or Level 1).
    // Compare against both available budget and the idle baseline recorded right after yield
    // so full-VRAM models (which slightly exceed WDDM DXGI budget) can resume cleanly once
    // external GPU workloads (e.g. ComfyUI) have released VRAM back to baseline, while still
    // guarding against an elevated baseline if an external workload raced ahead of vramAfter.
    if (!req.force && levelToRestore == YieldLevel::FullVramYield &&
        requiredVram > 0 && hooksCopy.probeVram) {
        const VramObservation obs = hooksCopy.probeVram();
        const uint64_t rawNeeded = requiredVram + marginBytes;
        // Cap preflight requirement to 85% of DXGI/Sysman budget so adaptive full-VRAM MoE models
        // can resume after an external workload unloads its models (leaving small framework context),
        // while still rejecting resume while heavy external GPU tensors remain resident.
        const uint64_t budgetCap = (obs.budgetBytes > 0)
            ? static_cast<uint64_t>((obs.budgetBytes / 100u) * 85u)
            : rawNeeded;
        const uint64_t needed = (budgetCap > 0) ? std::min(rawNeeded, budgetCap) : rawNeeded;
        const uint64_t externalDelta = (obs.usedBytes > vramAfterBaseline)
            ? (obs.usedBytes - vramAfterBaseline) : 0;
        // Only treat baseline itself as externally occupied when over half the GPU budget
        // was already occupied right after yield (avoids false positives from WDDM desktop/IDE).
        const bool baselineElevated = (obs.budgetBytes > 0 && vramAfterBaseline > obs.budgetBytes / 2);
        const bool gpuOccupiedByExternal = (externalDelta > marginBytes) || baselineElevated;
        if (obs.valid && obs.budgetBytes > 0 && gpuOccupiedByExternal && obs.availableBytes < needed) {
            LifecycleOpResult res;
            res.ok = false;
            res.httpStatus = 409;
            res.errorCode = "insufficient_vram";
            res.errorMessage = "Available GPU VRAM is below the preflight requirement for resuming workers";
            res.vramAvailableBytes = obs.availableBytes;
            res.vramRequiredBytes = needed;
            res.elapsedMs = elapsedMs();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (status_.state != RuntimePowerState::Stopping) {
                    SetStateLocked(RuntimePowerState::Suspended);
                    status_.lastError = res.errorMessage;
                }
                res.status = status_;
                resumeInProgress_ = false;
                lastResumeResult_ = res;
            }
            resumeGuard.active = false;
            stateCv_.notify_all();
            return res;
        }
    }

    size_t restoredSessions = 0;
    std::string respawnErr;
    bool respawnOk = true;
    if (hooksCopy.respawnWorkers) {
        respawnOk = hooksCopy.respawnWorkers(levelToRestore, scopeToRestore,
                                             req.restoreSessions, restoredSessions, respawnErr);
    }

    const uint64_t totalMs = elapsedMs();
    LifecycleOpResult finalRes;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        resumeInProgress_ = false;
        if (status_.state == RuntimePowerState::Stopping) {
            finalRes = {false, 503, "server_stopping", "Server is stopping", status_, totalMs, 0, 0};
        } else if (respawnOk) {
            status_.yieldLevel = YieldLevel::None;
            status_.leaseId.clear();
            status_.reason.clear();
            status_.leaseExpiresAtMs = 0;
            status_.leaseRemainingMs = 0;
            leaseExpiresAtSteadyMs_ = 0;
            status_.lastResumeMs = totalMs;
            status_.lastRestoredSessions = restoredSessions;
            status_.lastError.clear();
            ++status_.resumeCount;
            SetStateLocked(RuntimePowerState::Active);
            finalRes = {true, 200, {}, {}, status_, totalMs, 0, 0};
        } else {
            status_.lastError = respawnErr.empty() ? "Failed to respawn inference workers" : respawnErr;
            SetStateLocked(RuntimePowerState::Failed);
            finalRes = {false, 500, "resume_failed", status_.lastError, status_, totalMs, 0, 0};
        }
        lastResumeResult_ = finalRes;
    }
    resumeGuard.active = false;
    stateCv_.notify_all();
    return finalRes;
}

EnsureActiveResult RuntimeLifecycleController::EnsureActiveForRequest(
    std::chrono::milliseconds waitBudget) {
    // Zero-overhead atomic fast path when Active.
    if (StateFast() == RuntimePowerState::Active) {
        return {EnsureActiveOutcome::Ready, {}, {}, {}};
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        switch (status_.state) {
            case RuntimePowerState::Active:
                return {EnsureActiveOutcome::Ready, {}, {}, {}};
            case RuntimePowerState::Initializing:
                return {EnsureActiveOutcome::Initializing, {}, {}, "Models are still loading"};
            case RuntimePowerState::Stopping:
                return {EnsureActiveOutcome::Stopping, {}, {}, "Server is stopping"};
            case RuntimePowerState::Draining:
            case RuntimePowerState::Suspending:
                return {EnsureActiveOutcome::Suspending, status_.reason, status_.leaseId,
                        "Runtime is yielding GPU VRAM"};
            case RuntimePowerState::Failed:
                return {EnsureActiveOutcome::ResumeFailed, status_.reason, status_.leaseId, status_.lastError};
            case RuntimePowerState::Suspended: {
                if (IsLeaseBlockingAutoResumeLocked(NowSteadyMs())) {
                    return {EnsureActiveOutcome::LeaseHeld, status_.reason, status_.leaseId,
                            "Runtime is suspended under an active VRAM yield lease"};
                }
                break;
            }
            case RuntimePowerState::Resuming:
                break;
        }
    }

    ResumeRequest autoReq;
    autoReq.force = false;
    autoReq.restoreSessions = RestoreSessionPolicy::None; // Request itself restores matching prefix lazily.
    autoReq.timeoutMs = waitBudget.count() > 0 ? static_cast<uint64_t>(waitBudget.count()) : 120000;
    const auto res = RunResumeInternal(autoReq, /*isAutoWake=*/true);
    if (res.ok) return {EnsureActiveOutcome::Ready, {}, {}, {}};
    if (res.errorCode == "insufficient_vram") {
        return {EnsureActiveOutcome::InsufficientVram, res.status.reason, res.status.leaseId, res.errorMessage};
    }
    if (res.errorCode == "runtime_suspended") {
        return {EnsureActiveOutcome::LeaseHeld, res.status.reason, res.status.leaseId, res.errorMessage};
    }
    if (res.errorCode == "resume_timeout") {
        return {EnsureActiveOutcome::Timeout, res.status.reason, res.status.leaseId, res.errorMessage};
    }
    if (res.errorCode == "runtime_suspending") {
        return {EnsureActiveOutcome::Suspending, res.status.reason, res.status.leaseId, res.errorMessage};
    }
    return {EnsureActiveOutcome::ResumeFailed, res.status.reason, res.status.leaseId, res.errorMessage};
}

} // namespace aila::server
