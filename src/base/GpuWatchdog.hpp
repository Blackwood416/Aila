#pragma once
// Idle-safe OS-thread GPU progress watchdog.
// Adapted from SearchSavior/Arcaine (src/common/gpu/gpu_watchdog.hpp, MIT License).
//
// When a GPU kernel or WDDM driver call hangs, the worker thread stays blocked
// inside the driver and cannot check deadlines. This lightweight thread monitors
// an atomic heartbeat only while armed during active GPU work (idle servers
// never trigger false exits). A timeout <= 0 disables the watchdog completely
// with zero background thread spawned.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

namespace aila::base {

class GpuWatchdog {
public:
    GpuWatchdog(std::string name, double timeout_s)
        : name_(std::move(name)), timeout_s_(timeout_s) {
        if (!(timeout_s_ > 0.0)) return;
        last_ms_.store(now_ms(), std::memory_order_relaxed);
        stage_.store("idle", std::memory_order_relaxed);
        armed_.store(false, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
        worker_ = std::thread([this] { run(); });
    }

    ~GpuWatchdog() { stop(); }

    GpuWatchdog(const GpuWatchdog&) = delete;
    GpuWatchdog& operator=(const GpuWatchdog&) = delete;

    bool enabled() const noexcept { return timeout_s_ > 0.0; }

    void arm(const char* stage) noexcept {
        if (!(timeout_s_ > 0.0)) return;
        stage_.store(stage ? stage : "?", std::memory_order_relaxed);
        last_ms_.store(now_ms(), std::memory_order_relaxed);
        armed_.store(true, std::memory_order_release);
    }

    void beat(const char* stage) noexcept {
        if (!(timeout_s_ > 0.0)) return;
        stage_.store(stage ? stage : "?", std::memory_order_relaxed);
        last_ms_.store(now_ms(), std::memory_order_relaxed);
    }

    void disarm() noexcept {
        if (!(timeout_s_ > 0.0)) return;
        armed_.store(false, std::memory_order_release);
        stage_.store("idle", std::memory_order_relaxed);
    }

    class ScopedActive {
    public:
        ScopedActive(GpuWatchdog& wd, const char* stage) noexcept : wd_(wd) {
            wd_.arm(stage);
        }
        ~ScopedActive() noexcept { wd_.disarm(); }
        ScopedActive(const ScopedActive&) = delete;
        ScopedActive& operator=(const ScopedActive&) = delete;

    private:
        GpuWatchdog& wd_;
    };

private:
    static int64_t now_ms() noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    void stop() noexcept {
        if (!worker_.joinable()) return;
        stop_.store(true, std::memory_order_relaxed);
        worker_.join();
    }

    void run() noexcept {
        constexpr auto kPoll = std::chrono::milliseconds(200);
        while (!stop_.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(kPoll);
            if (!armed_.load(std::memory_order_acquire)) continue;
            const int64_t last = last_ms_.load(std::memory_order_relaxed);
            const double age = static_cast<double>(now_ms() - last) / 1e3;
            if (age >= timeout_s_) {
                if (!armed_.load(std::memory_order_acquire)) continue;
                const char* stage = stage_.load(std::memory_order_relaxed);
                std::fprintf(stderr,
                             "[watchdog] '%s' had no GPU progress for %.1fs at stage '%s'; "
                             "exiting with code 70 to release locks and port.\n",
                             name_.c_str(), age, stage ? stage : "?");
                std::fflush(stderr);
                std::_Exit(70);
            }
        }
    }

    std::string name_;
    double timeout_s_ = 0.0;
    std::atomic<int64_t> last_ms_{0};
    std::atomic<const char*> stage_{nullptr};
    std::atomic<bool> armed_{false};
    std::atomic<bool> stop_{true};
    std::thread worker_;
};

} // namespace aila::base
