#include "server/MediaJobTracker.hpp"

#include <algorithm>

namespace aila::server {

namespace {

using Clock = std::chrono::steady_clock;

int KindIndex(MediaKind kind) {
    return static_cast<int>(kind);
}

const char* StateName(int state) {
    switch (state) {
        case 0: return "pending";
        case 1: return "queued";
        case 2: return "running";
        case 3: return "completed";
        case 4: return "failed";
        case 5: return "cancelled";
        case 6: return "rejected";
        default: return "unknown";
    }
}

int64_t Ms(Clock::time_point from, Clock::time_point to) {
    if (from == Clock::time_point{} || to < from) return 0;
    return std::chrono::duration_cast<std::chrono::milliseconds>(to - from).count();
}

Json::Value CountersJson(uint64_t admitted, uint64_t completed, uint64_t failed,
                         uint64_t rejected, uint64_t cancelled) {
    Json::Value out(Json::objectValue);
    out["admitted"] = Json::UInt64(admitted);
    out["completed"] = Json::UInt64(completed);
    out["failed"] = Json::UInt64(failed);
    out["rejected"] = Json::UInt64(rejected);
    out["cancelled"] = Json::UInt64(cancelled);
    return out;
}

} // namespace

const char* MediaKindName(MediaKind kind) {
    switch (kind) {
        case MediaKind::Tts: return "tts";
        case MediaKind::Asr: return "asr";
        case MediaKind::Align: return "align";
        case MediaKind::Vision: return "vision";
    }
    return "unknown";
}

MediaJobTracker::MediaJobTracker(size_t recentLimit) : recentLimit_(recentLimit) {}

std::string MediaJobTracker::IdString(uint64_t id) {
    return "media-" + std::to_string(id);
}

uint64_t MediaJobTracker::Reserve(MediaKind kind, std::string endpoint) {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t id = ++nextId_;
    Record record;
    record.id = id;
    record.kind = kind;
    record.endpoint = std::move(endpoint);
    record.acceptedAt = Clock::now();
    active_.emplace(id, std::move(record));
    return id;
}

void MediaJobTracker::Accept(uint64_t id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = active_.find(id);
    if (found == active_.end() || found->second.state != State::Pending) return;
    found->second.state = State::Queued;
    found->second.acceptedAt = Clock::now();
    ++total_.admitted;
    ++byKind_[KindIndex(found->second.kind)].admitted;
}

void MediaJobTracker::MarkRunning(uint64_t id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = active_.find(id);
    if (found == active_.end()) return;
    auto& record = found->second;
    if (record.state == State::Pending) {
        ++total_.admitted;
        ++byKind_[KindIndex(record.kind)].admitted;
    } else if (record.state != State::Queued) {
        return;
    }
    record.state = State::Running;
    record.startedAt = Clock::now();
}

void MediaJobTracker::FinishLocked(Record& record, State state, std::string errorCode) {
    if (record.state != State::Running && record.state != State::Queued) return;
    record.state = state;
    record.finishedAt = Clock::now();
    record.errorCode = std::move(errorCode);
    const int64_t duration = Ms(record.startedAt == Clock::time_point{} ? record.acceptedAt : record.startedAt,
                                record.finishedAt);
    auto update = [&](Counters& counters) {
        counters.lastDurationMs = duration;
        if (state == State::Completed) {
            ++counters.completed;
            counters.lastError.clear();
        } else if (state == State::Failed) {
            ++counters.failed;
            counters.lastError = record.errorCode.empty() ? "unknown_error" : record.errorCode;
        } else if (state == State::Cancelled) {
            ++counters.cancelled;
            counters.lastError = record.errorCode;
        }
    };
    update(total_);
    update(byKind_[KindIndex(record.kind)]);
    const uint64_t id = record.id;
    Record finished = record;
    active_.erase(id);
    if (recentLimit_ == 0) return;
    if (recent_.size() >= recentLimit_) recent_.pop_front();
    recent_.push_back(std::move(finished));
}

void MediaJobTracker::MarkCompleted(uint64_t id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = active_.find(id);
    if (found != active_.end()) FinishLocked(found->second, State::Completed, {});
}

void MediaJobTracker::MarkFailed(uint64_t id, std::string errorCode) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = active_.find(id);
    if (found != active_.end()) FinishLocked(found->second, State::Failed, std::move(errorCode));
}

void MediaJobTracker::MarkCancelled(uint64_t id, std::string errorCode) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = active_.find(id);
    if (found != active_.end()) FinishLocked(found->second, State::Cancelled, std::move(errorCode));
}

void MediaJobTracker::MarkRejected(uint64_t id, std::string errorCode) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = active_.find(id);
    if (found == active_.end()) return;
    auto& record = found->second;
    // Only a request not yet accepted into the queue is counted as rejected.
    // If it was already admitted, cancellation is the truthful state.
    if (record.state != State::Pending) {
        FinishLocked(record, State::Cancelled, std::move(errorCode));
        return;
    }
    record.state = State::Rejected;
    record.finishedAt = Clock::now();
    record.errorCode = errorCode.empty() ? "rejected" : std::move(errorCode);
    ++total_.rejected;
    ++byKind_[KindIndex(record.kind)].rejected;
    byKind_[KindIndex(record.kind)].lastError = record.errorCode;
    total_.lastError = record.errorCode;
    Record finished = record;
    const uint64_t recordId = record.id;
    active_.erase(recordId);
    if (recentLimit_ != 0) {
        if (recent_.size() >= recentLimit_) recent_.pop_front();
        recent_.push_back(std::move(finished));
    }
}

Json::Value MediaJobTracker::ToJsonLocked() const {
    Json::Value media(Json::objectValue);
    uint64_t queued = 0;
    uint64_t running = 0;
    for (const auto& item : active_) {
        if (item.second.state == State::Queued || item.second.state == State::Pending) ++queued;
        if (item.second.state == State::Running) ++running;
    }
    media["active_requests"] = Json::UInt64(active_.size());
    media["queued_requests"] = Json::UInt64(queued);
    media["executing_requests"] = Json::UInt64(running);
    media["capacity"] = Json::UInt64(4); // Service::mediaPool worker count
    media["counters"] = CountersJson(total_.admitted, total_.completed, total_.failed,
                                     total_.rejected, total_.cancelled);

    Json::Value modalities(Json::objectValue);
    for (MediaKind kind : {MediaKind::Tts, MediaKind::Asr, MediaKind::Align, MediaKind::Vision}) {
        uint64_t active = 0;
        const auto& counters = byKind_[KindIndex(kind)];
        for (const auto& item : active_) {
            if (item.second.kind == kind) ++active;
        }
        Json::Value out(Json::objectValue);
        out["active_requests"] = Json::UInt64(active);
        out["counters"] = CountersJson(counters.admitted, counters.completed, counters.failed,
                                       counters.rejected, counters.cancelled);
        if (counters.lastDurationMs >= 0) out["last_duration_ms"] = Json::Int64(counters.lastDurationMs);
        else out["last_duration_ms"] = Json::Value();
        if (!counters.lastError.empty()) out["last_error"] = counters.lastError;
        else out["last_error"] = Json::Value();
        modalities[MediaKindName(kind)] = std::move(out);
    }
    media["modalities"] = std::move(modalities);

    Json::Value details(Json::arrayValue);
    for (const auto& item : active_) {
        const auto& record = item.second;
        Json::Value detail(Json::objectValue);
        detail["id"] = IdString(record.id);
        detail["kind"] = MediaKindName(record.kind);
        detail["endpoint"] = record.endpoint;
        detail["status"] = StateName(static_cast<int>(record.state));
        if (record.state == State::Running) {
            detail["duration_ms"] = Json::Int64(Ms(record.startedAt, Clock::now()));
        } else {
            detail["queue_ms"] = Json::Int64(Ms(record.acceptedAt, Clock::now()));
        }
        details.append(std::move(detail));
    }
    media["active_requests_detail"] = std::move(details);

    Json::Value recent(Json::arrayValue);
    for (const auto& record : recent_) {
        Json::Value item(Json::objectValue);
        item["id"] = IdString(record.id);
        item["kind"] = MediaKindName(record.kind);
        item["endpoint"] = record.endpoint;
        item["status"] = StateName(static_cast<int>(record.state));
        item["queue_ms"] = Json::Int64(record.startedAt == Clock::time_point{}
            ? 0 : Ms(record.acceptedAt, record.startedAt));
        item["duration_ms"] = Json::Int64(Ms(record.startedAt == Clock::time_point{}
            ? record.acceptedAt : record.startedAt, record.finishedAt));
        if (!record.errorCode.empty()) item["error"] = record.errorCode;
        recent.append(std::move(item));
    }
    media["recent_requests"] = std::move(recent);
    return media;
}

Json::Value MediaJobTracker::ToJson() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ToJsonLocked();
}

} // namespace aila::server
