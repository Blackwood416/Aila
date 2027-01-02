#pragma once

#include "base/EnvUtils.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace aila::pipeline {

// Opt-in concurrent PP stage loader flag (`AILA_PP_PARALLEL_LOAD`).
// Defaults to false (matching `AILA_DP_PARALLEL_LOAD=0`) until each backend's
// multi-GPU concurrent load path is validated on target hardware.
inline bool ParallelStageLoadEnabled() {
    return aila::env::read_flag("AILA_PP_PARALLEL_LOAD", false);
}

using StageLoadFn = std::function<bool(std::size_t stage_index, std::string* error_out)>;
using StageLoadCleanupFn = std::function<void()>;
using StageLoadLogFn = std::function<void(std::size_t stage_index, std::size_t stage_count,
                                          double wall_ms, bool parallel)>;
using AllStagesLogFn = std::function<void(std::size_t stage_count, double wall_ms,
                                          bool parallel)>;

struct ParallelStageLoadResult {
    bool ok = false;
    bool ran_parallel = false;
    double total_wall_ms = 0.0;
    std::vector<double> stage_wall_ms;
    std::vector<std::string> stage_errors;
    std::string combined_error;
};

namespace detail {

inline void AppendStageError(std::string& combined, std::size_t stage_index,
                             const std::string& err) {
    if (!combined.empty()) combined += "; ";
    combined += "Stage " + std::to_string(stage_index) + ": " +
                (err.empty() ? "stage load failed" : err);
}

inline double ElapsedMs(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

inline void InvokeCleanupNoexcept(const StageLoadCleanupFn& cleanup) noexcept {
    if (!cleanup) return;
    try {
        cleanup();
    } catch (...) {
    }
}

} // namespace detail

// RAII scope that runs follower PP stage loads [1..stage_count) concurrently on
// std::thread workers while the caller executes Stage 0 directly (preserving
// natural early `return false;` paths in large backend `load()` methods).
//
// Lifetime contract:
//   - Primary read-only `ModelWeights` mmaps (used via `borrow_host_index_from`),
//     `ModelSpec`, and peer stage containers MUST remain alive and MUST NOT call
//     `release_shard()` / `release_unused_shards()` until `Finish()` returns or
//     this scope is destroyed.
//   - Each stage MUST use its own isolated `Context` and `ModelWeights` tensor
//     map (`Context::aurex_shared()` is thread-safe per `Context`).
//   - On any failure, early return, or thrown exception, `~ParallelStageLoadScope()`
//     joins every follower thread FIRST and THEN invokes `on_error_cleanup()`.
class ParallelStageLoadScope {
public:
    ParallelStageLoadScope() = default;
    ParallelStageLoadScope(const ParallelStageLoadScope&) = delete;
    ParallelStageLoadScope& operator=(const ParallelStageLoadScope&) = delete;
    ParallelStageLoadScope(ParallelStageLoadScope&&) = delete;
    ParallelStageLoadScope& operator=(ParallelStageLoadScope&&) = delete;

    ~ParallelStageLoadScope() {
        if (finalized_) return;
        JoinFollowers();
        if (started_) {
            detail::InvokeCleanupNoexcept(on_error_cleanup_);
        }
    }

    // Spawns follower stages [1..stage_count) when `parallel_enabled && stage_count >= 2`.
    // Returns false only if spawning a follower thread throws (after joining any
    // already-started followers and calling `on_error_cleanup`).
    bool Start(std::size_t stage_count,
               bool parallel_enabled,
               StageLoadFn load_follower,
               StageLoadCleanupFn on_error_cleanup = {},
               std::string* spawn_error_out = nullptr) {
        if (started_) {
            if (spawn_error_out) {
                *spawn_error_out = "ParallelStageLoadScope::Start called more than once";
            }
            return false;
        }
        stage_count_ = stage_count;
        on_error_cleanup_ = std::move(on_error_cleanup);
        stage_wall_ms_.assign(stage_count, 0.0);
        stage_errors_.assign(stage_count, {});
        stage_ok_.assign(stage_count, 0);
        t0_ = std::chrono::steady_clock::now();

        if (!parallel_enabled || stage_count < 2) {
            finalized_ = true;
            return true;
        }

        started_ = true;
        finalized_ = false;
        followers_.resize(stage_count - 1);
        for (std::size_t s = 1; s < stage_count; ++s) {
            try {
                followers_[s - 1] = std::thread([this, s, load_follower]() {
                    const auto st0 = std::chrono::steady_clock::now();
                    try {
                        const bool ok = load_follower(s, &stage_errors_[s]);
                        stage_ok_[s] = ok ? 1 : 0;
                        if (!ok && stage_errors_[s].empty()) {
                            stage_errors_[s] = "parallel follower stage load failed";
                        }
                    } catch (const std::exception& e) {
                        stage_ok_[s] = 0;
                        stage_errors_[s] = e.what();
                    } catch (...) {
                        stage_ok_[s] = 0;
                        stage_errors_[s] = "unknown exception during parallel follower stage load";
                    }
                    stage_wall_ms_[s] = detail::ElapsedMs(st0);
                });
            } catch (const std::exception& e) {
                JoinFollowers();
                detail::InvokeCleanupNoexcept(on_error_cleanup_);
                finalized_ = true;
                if (spawn_error_out) {
                    *spawn_error_out = "Stage " + std::to_string(s) +
                                       ": failed to spawn parallel load thread: " + e.what();
                }
                return false;
            } catch (...) {
                JoinFollowers();
                detail::InvokeCleanupNoexcept(on_error_cleanup_);
                finalized_ = true;
                if (spawn_error_out) {
                    *spawn_error_out = "Stage " + std::to_string(s) +
                                       ": unknown error spawning parallel load thread";
                }
                return false;
            }
        }
        return true;
    }

    bool Active() const noexcept { return started_ && !finalized_; }

    void RecordStage0Complete(double wall_ms, bool ok, const std::string& err = {}) {
        if (stage_count_ == 0) return;
        stage_wall_ms_[0] = wall_ms;
        stage_ok_[0] = ok ? 1 : 0;
        stage_errors_[0] = err;
    }

    // Joins all followers, aggregates errors across Stage 0 and [1..N), calls
    // `on_error_cleanup()` strictly after join on any failure, and invokes optional
    // logging callbacks on the calling thread (avoiding unsynchronized log races).
    ParallelStageLoadResult Finish(bool stage0_ok,
                                   const std::string& stage0_error = {},
                                   double stage0_wall_ms = -1.0,
                                   std::string* error_out = nullptr,
                                   const StageLoadLogFn& on_stage_done = {},
                                   const AllStagesLogFn& on_all_done = {}) {
        ParallelStageLoadResult res;
        res.ran_parallel = started_;

        if (stage_count_ > 0) {
            stage_ok_[0] = stage0_ok ? 1 : 0;
            stage_errors_[0] = stage0_error;
            if (stage0_wall_ms >= 0.0) {
                stage_wall_ms_[0] = stage0_wall_ms;
            } else if (stage_wall_ms_[0] <= 0.0) {
                stage_wall_ms_[0] = detail::ElapsedMs(t0_);
            }
        }

        JoinFollowers();
        finalized_ = true;

        res.total_wall_ms = detail::ElapsedMs(t0_);
        res.stage_wall_ms = stage_wall_ms_;
        res.stage_errors = stage_errors_;

        bool all_ok = true;
        for (std::size_t s = 0; s < stage_count_; ++s) {
            if (stage_ok_[s] == 0) {
                all_ok = false;
                detail::AppendStageError(res.combined_error, s, stage_errors_[s]);
            }
        }

        if (!all_ok) {
            detail::InvokeCleanupNoexcept(on_error_cleanup_);
            if (error_out) *error_out = res.combined_error;
        }
        if (on_stage_done) {
            for (std::size_t s = 0; s < stage_count_; ++s) {
                on_stage_done(s, stage_count_, stage_wall_ms_[s], started_);
            }
        }
        if (on_all_done) {
            on_all_done(stage_count_, res.total_wall_ms, started_);
        }
        res.ok = all_ok;
        return res;
    }

private:
    void JoinFollowers() noexcept {
        for (auto& th : followers_) {
            if (th.joinable()) th.join();
        }
    }

    std::size_t stage_count_ = 0;
    bool started_ = false;
    bool finalized_ = false;
    std::chrono::steady_clock::time_point t0_{};
    std::vector<std::thread> followers_;
    std::vector<double> stage_wall_ms_;
    std::vector<std::string> stage_errors_;
    std::vector<std::uint8_t> stage_ok_;
    StageLoadCleanupFn on_error_cleanup_;
};

// Model-agnostic entry point to load PP stages [0..stage_count) either
// concurrently (Stage 0 on the calling thread || follower stages [1..N) on
// worker threads) or sequentially when `!parallel_enabled || stage_count < 2`.
//
// Same lifetime contract as `ParallelStageLoadScope`:
//   - Do NOT release shared `ModelWeights` mmaps (`release_shard` /
//     `release_unused_shards`) until this function returns.
//   - `on_error_cleanup()` is guaranteed to run strictly AFTER all follower
//     threads have joined whenever any stage fails or throws.
inline ParallelStageLoadResult LoadStagesParallel(
    std::size_t stage_count,
    bool parallel_enabled,
    const StageLoadFn& load_stage,
    const StageLoadCleanupFn& on_error_cleanup = {},
    std::string* error_out = nullptr,
    const StageLoadLogFn& on_stage_done = {},
    const AllStagesLogFn& on_all_done = {}) {
    ParallelStageLoadResult res;
    if (stage_count == 0) {
        res.ok = true;
        return res;
    }

    if (!parallel_enabled || stage_count < 2) {
        const auto t0 = std::chrono::steady_clock::now();
        res.stage_wall_ms.assign(stage_count, 0.0);
        res.stage_errors.assign(stage_count, {});
        for (std::size_t s = 0; s < stage_count; ++s) {
            const auto st0 = std::chrono::steady_clock::now();
            bool ok = false;
            try {
                ok = load_stage(s, &res.stage_errors[s]);
                if (!ok && res.stage_errors[s].empty()) {
                    res.stage_errors[s] = "stage load failed";
                }
            } catch (const std::exception& e) {
                ok = false;
                res.stage_errors[s] = e.what();
            } catch (...) {
                ok = false;
                res.stage_errors[s] = "unknown exception during stage load";
            }
            res.stage_wall_ms[s] = detail::ElapsedMs(st0);
            if (on_stage_done) on_stage_done(s, stage_count, res.stage_wall_ms[s], false);
            if (!ok) {
                detail::AppendStageError(res.combined_error, s, res.stage_errors[s]);
                res.total_wall_ms = detail::ElapsedMs(t0);
                if (on_all_done) on_all_done(stage_count, res.total_wall_ms, false);
                detail::InvokeCleanupNoexcept(on_error_cleanup);
                if (error_out) *error_out = res.combined_error;
                res.ok = false;
                return res;
            }
        }
        res.total_wall_ms = detail::ElapsedMs(t0);
        if (on_all_done) on_all_done(stage_count, res.total_wall_ms, false);
        res.ok = true;
        return res;
    }

    ParallelStageLoadScope scope;
    std::string spawn_err;
    if (!scope.Start(stage_count, /*parallel_enabled=*/true, load_stage,
                     on_error_cleanup, &spawn_err)) {
        res.ok = false;
        res.ran_parallel = true;
        res.combined_error = spawn_err;
        if (error_out) *error_out = spawn_err;
        return res;
    }

    const auto s0_t0 = std::chrono::steady_clock::now();
    bool s0_ok = false;
    std::string s0_err;
    try {
        s0_ok = load_stage(0, &s0_err);
        if (!s0_ok && s0_err.empty()) {
            s0_err = "stage load failed";
        }
    } catch (const std::exception& e) {
        s0_ok = false;
        s0_err = e.what();
    } catch (...) {
        s0_ok = false;
        s0_err = "unknown exception during stage load";
    }
    const double s0_ms = detail::ElapsedMs(s0_t0);
    return scope.Finish(s0_ok, s0_err, s0_ms, error_out, on_stage_done, on_all_done);
}

} // namespace aila::pipeline
