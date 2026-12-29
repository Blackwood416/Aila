#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace aila::pipeline {

// Persistent single-stage worker thread with ordered Submit/Wait semantics and
// zero-overhead exception propagation across stage boundaries. Pure STL.
class StageWorker {
public:
    StageWorker() : th_([this] { RunLoop(); }) {}
    StageWorker(const StageWorker&) = delete;
    StageWorker& operator=(const StageWorker&) = delete;
    StageWorker(StageWorker&&) = delete;
    StageWorker& operator=(StageWorker&&) = delete;

    ~StageWorker() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_work_.notify_one();
        if (th_.joinable()) th_.join();
    }

    void Submit(std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            task_ = std::move(fn);
            error_ = nullptr;
            busy_ = true;
        }
        cv_work_.notify_one();
    }

    std::exception_ptr Wait() {
        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [this] { return !busy_; });
        std::exception_ptr out = error_;
        error_ = nullptr;
        return out;
    }

    void WaitOrThrow() {
        if (std::exception_ptr err = Wait()) {
            std::rethrow_exception(err);
        }
    }

private:
    void RunLoop() {
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_work_.wait(lock, [this] { return stop_ || busy_; });
                if (stop_ && !busy_) return;
                fn = std::move(task_);
            }
            std::exception_ptr err;
            try {
                if (fn) fn();
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(mu_);
                error_ = err;
                busy_ = false;
            }
            cv_done_.notify_one();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void()> task_;
    std::exception_ptr error_;
    bool busy_ = false;
    bool stop_ = false;
    std::thread th_;
};

} // namespace aila::pipeline
