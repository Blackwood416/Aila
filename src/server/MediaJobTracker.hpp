#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>

#include <json/json.h>

namespace aila::server {

enum class MediaKind { Tts, Asr, Align, Vision };
const char* MediaKindName(MediaKind kind);

// Process-local accounting for requests executed by Service::mediaPool.
// LLM inference has its own active/recent counters; this tracker deliberately
// stays independent so the legacy LLM /health fields keep their meaning.
class MediaJobTracker final {
public:
    explicit MediaJobTracker(size_t recentLimit = 50);

    // Reserve an id before posting. Counters are updated only by Accept or
    // MarkRunning, so a failed queue post is never reported as admitted.
    uint64_t Reserve(MediaKind kind, std::string endpoint);
    void Accept(uint64_t id);
    void MarkRunning(uint64_t id);
    void MarkCompleted(uint64_t id);
    void MarkFailed(uint64_t id, std::string errorCode = {});
    void MarkCancelled(uint64_t id, std::string errorCode = {});
    void MarkRejected(uint64_t id, std::string errorCode = {});

    size_t ActiveCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return active_.size();
    }
    // Signals cancellation to all currently active/queued media jobs (e.g. VRAM yield drain_policy=cancel).
    void RequestCancelAll() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& [id, rec] : active_) {
            (void)id;
            rec.cancelRequested = true;
        }
    }
    bool IsCancelRequested(uint64_t id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = active_.find(id);
        return it != active_.end() && it->second.cancelRequested;
    }
    Json::Value ToJson() const;

private:
    using Clock = std::chrono::steady_clock;
    enum class State { Pending, Queued, Running, Completed, Failed, Cancelled, Rejected };

    struct Record {
        uint64_t id = 0;
        MediaKind kind = MediaKind::Tts;
        std::string endpoint;
        State state = State::Pending;
        Clock::time_point acceptedAt{};
        Clock::time_point startedAt{};
        Clock::time_point finishedAt{};
        std::string errorCode;
        bool cancelRequested = false;
    };

    struct Counters {
        uint64_t admitted = 0;
        uint64_t completed = 0;
        uint64_t failed = 0;
        uint64_t rejected = 0;
        uint64_t cancelled = 0;
        int64_t lastDurationMs = -1;
        std::string lastError;
    };

    static std::string IdString(uint64_t id);
    void FinishLocked(Record& record, State state, std::string errorCode);
    void RetireLocked(Record& record);
    Json::Value ToJsonLocked() const;

    mutable std::mutex mutex_;
    uint64_t nextId_ = 0;
    size_t recentLimit_;
    std::unordered_map<uint64_t, Record> active_;
    std::deque<Record> recent_;
    Counters total_;
    Counters byKind_[4];
};

} // namespace aila::server
