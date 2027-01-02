#ifdef _WIN32
#include <winsock2.h>
#include <Windows.h>
#else
#include <sys/socket.h>
#include <unistd.h>
namespace {
using DWORD = unsigned long;
inline DWORD GetCurrentProcessId() { return static_cast<DWORD>(::getpid()); }
} // namespace
#endif

#include "server/RequestRunner.hpp"
#include "base/ResourceConfig.hpp"

#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include "chat/BuiltinTemplates.hpp"
#include "base/GpuTopologyGuard.hpp"
#include "runtime/BackendCatalog.hpp"
#include "server/EnvCatalog.hpp"
#include "server/ServerLog.hpp"
#include "server/SystemTelemetry.hpp"
#include "utils/Tokenizer.hpp"
#include "utils/Win32Utf8.hpp"

#include <drogon/drogon.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <thread>
#include <utility>

namespace aila::server {
namespace {

namespace host = runtime;
namespace wire = ipc::v2;
using namespace aila::server::detail;
using namespace std::chrono_literals;

constexpr size_t kRecentRecords = 64;
constexpr int kSocketSendBuffer = 16 * 1024;
constexpr auto kSseKeepaliveInterval = 10s;
constexpr std::string_view kSseKeepaliveFrame = ": keepalive\n\n";

void AtomicMax(std::atomic<uint64_t>& target, uint64_t value) noexcept {
    uint64_t cur = target.load(std::memory_order_relaxed);
    while (cur < value &&
           !target.compare_exchange_weak(cur, value, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
}

} // namespace

drogon::HttpResponsePtr JsonResponse(std::string body, int status) {
    auto response = drogon::HttpResponse::newHttpResponse();
    response->setStatusCode(static_cast<drogon::HttpStatusCode>(status));
    response->setContentTypeString("application/json; charset=utf-8");
    response->addHeader("Cache-Control", "no-store");
    response->setBody(std::move(body));
    return response;
}

ApiError ClientError(const runtime::InferenceClientError& error) {
    if (error.Code() == host::ClientErrorCode::Timeout)
        return {504, "inference_timeout", "Inference command timed out"};
    const auto code = error.RemoteCode();
    if (error.Code() == host::ClientErrorCode::ResourceLimit ||
        code == wire::ErrorCode::ResourceLimit ||
        code == wire::ErrorCode::Busy)
        return {429, "server_busy", "Inference capacity is currently occupied"};
    if (code == wire::ErrorCode::ContextOverflow)
        return {400, "context_length_exceeded", "The request exceeds the Session capacity"};
    if (code == wire::ErrorCode::InvalidArgument || code == wire::ErrorCode::UnsupportedModel)
        return {400, "invalid_request", std::string(error.what()).substr(0, 1024)};
    return {503, "worker_unavailable", std::string(error.what()).substr(0, 1024)};
}

// ---------------------------------------------------------------------------
// SseStreamPump
// ---------------------------------------------------------------------------

size_t SseStreamPump::ChunkedFrameBytes(size_t dataBytes) noexcept {
    size_t digits = 1;
    for (size_t count = dataBytes; count >= 16; count /= 16) ++digits;
    const size_t overhead = digits + 4;
    if (dataBytes > (std::numeric_limits<size_t>::max)() - overhead) {
        return (std::numeric_limits<size_t>::max)();
    }
    return dataBytes + overhead;
}

bool SseStreamPump::CanEnqueue(size_t frameBytes, size_t streamBufferLimit) const noexcept {
    const size_t highWater = std::min(streamBufferLimit, kMaxFrameBytes);
    if (pendingFrames_.empty()) return true;
    return frameBytes <= highWater && pendingFrameBytes_ <= highWater - frameBytes;
}

bool SseStreamPump::Enqueue(std::string frame) {
    const size_t bytes = frame.size();
    pendingFrames_.push_back(std::move(frame));
    pendingFrameBytes_ += bytes;
    if (!pumpScheduled_) {
        pumpScheduled_ = true;
        return true;
    }
    return false;
}

bool SseStreamPump::RequestEnd() noexcept {
    streamEndRequested_ = true;
    if (!pumpScheduled_ && !drainStarted_) {
        pumpScheduled_ = true;
        return true;
    }
    return false;
}

void SseStreamPump::Clear() {
    pendingFrames_.clear();
    pendingFrameBytes_ = 0;
    pumpScheduled_ = false;
    streamEndRequested_ = false;
    stalledAt_ = Clock::time_point{};
}

SseStreamPump::PumpStep SseStreamPump::NextStep(size_t socketPendingBytes,
                                                size_t streamBufferLimit,
                                                std::chrono::milliseconds stallTimeout,
                                                Clock::time_point now) {
    // Unsupported TLS/file/synchronous-stream nodes fail closed. The getter
    // counts actual ordinary/async buffer bytes, including earlier HTTP writes.
    if (socketPendingBytes == std::numeric_limits<size_t>::max() ||
        socketPendingBytes > streamBufferLimit) {
        return {Action::TransportLimitExceeded, {}, 0};
    }

    if (pendingFrames_.empty()) {
        pumpScheduled_ = false;
        if (streamEndRequested_ && !drainStarted_) {
            return {Action::BeginDrain, {}, 0};
        }
        return {Action::Idle, {}, 0};
    }

    const size_t frameBytes = pendingFrames_.front().size();
    const size_t chunked = ChunkedFrameBytes(frameBytes);
    if (chunked > (std::numeric_limits<size_t>::max)() - kClosingChunkBytes) {
        return {Action::TransportLimitExceeded, {}, frameBytes};
    }
    const size_t required = chunked + kClosingChunkBytes;
    if (socketPendingBytes == 0 && required > streamBufferLimit) {
        return {Action::TransportLimitExceeded, {}, frameBytes};
    }
    if (required > streamBufferLimit - socketPendingBytes) {
        pumpScheduled_ = true;
        if (stalledAt_ == Clock::time_point{}) {
            stalledAt_ = now;
        }
        if (now - stalledAt_ >= stallTimeout) {
            return {Action::SlowClientTimeout, {}, frameBytes};
        }
        return {Action::Stalled, {}, frameBytes};
    }

    stalledAt_ = Clock::time_point{};
    std::string frame = std::move(pendingFrames_.front());
    pendingFrames_.pop_front();
    pendingFrameBytes_ -= frameBytes;
    return {Action::SendFrame, std::move(frame), frameBytes};
}

SseStreamPump::Action SseStreamPump::DrainBatch(size_t socketPendingBytes,
                                                size_t streamBufferLimit,
                                                std::chrono::milliseconds stallTimeout,
                                                Clock::time_point now,
                                                std::vector<std::string>& outFrames,
                                                size_t& outMaxHandoffBytes,
                                                size_t maxBatch) {
    outFrames.clear();
    outMaxHandoffBytes = 0;
    if (socketPendingBytes == std::numeric_limits<size_t>::max() ||
        socketPendingBytes > streamBufferLimit) {
        return Action::TransportLimitExceeded;
    }

    size_t simulatedPending = socketPendingBytes;
    for (size_t count = 0; count < maxBatch; ++count) {
        if (pendingFrames_.empty()) {
            pumpScheduled_ = false;
            if (streamEndRequested_ && !drainStarted_) {
                return Action::BeginDrain;
            }
            return Action::Idle;
        }
        const size_t frameBytes = pendingFrames_.front().size();
        const size_t chunked = ChunkedFrameBytes(frameBytes);
        if (chunked > (std::numeric_limits<size_t>::max)() - kClosingChunkBytes) {
            outMaxHandoffBytes = std::max(outMaxHandoffBytes, frameBytes);
            return outFrames.empty() ? Action::TransportLimitExceeded : Action::SendFrame;
        }
        const size_t required = chunked + kClosingChunkBytes;
        if (simulatedPending == 0 && required > streamBufferLimit) {
            outMaxHandoffBytes = std::max(outMaxHandoffBytes, frameBytes);
            return outFrames.empty() ? Action::TransportLimitExceeded : Action::SendFrame;
        }
        if (required > streamBufferLimit - simulatedPending) {
            if (!outFrames.empty()) {
                return Action::SendFrame;
            }
            pumpScheduled_ = true;
            outMaxHandoffBytes = std::max(outMaxHandoffBytes, frameBytes);
            if (stalledAt_ == Clock::time_point{}) {
                stalledAt_ = now;
            }
            if (now - stalledAt_ >= stallTimeout) {
                return Action::SlowClientTimeout;
            }
            return Action::Stalled;
        }

        stalledAt_ = Clock::time_point{};
        outMaxHandoffBytes = std::max(outMaxHandoffBytes, frameBytes);
        outFrames.push_back(std::move(pendingFrames_.front()));
        pendingFrames_.pop_front();
        pendingFrameBytes_ -= frameBytes;
        simulatedPending += chunked;
    }
    return Action::SendFrame;
}

// ---------------------------------------------------------------------------
// RequestRun
// ---------------------------------------------------------------------------

RequestRun::RequestRun(std::shared_ptr<RequestRunner> service,
                       const trantor::TcpConnectionPtr& connection,
                       HttpReply reply,
                       std::string body,
                       ChatIdentity identity,
                       bool textCompletion)
    : owner_(service),
      connection_(connection),
      key_(connection.get()),
      loop_(connection->getLoop()),
      reply_(std::move(reply)),
      body_(std::move(body)),
      identity_(std::move(identity)),
      isTextCompletion_(textCompletion),
      idleTimeout_(service->SnapshotRequestTimeout()) {
    TouchActivity();
}

void RequestRun::TouchActivity() noexcept {
    if (!HasTimeout()) return;
    deadlineNs_.store((Clock::now() + idleTimeout_).time_since_epoch().count(), std::memory_order_release);
}

std::chrono::milliseconds RequestRun::RemainingBudget() const noexcept {
    constexpr std::chrono::milliseconds kUnlimitedRpcBudget = std::chrono::hours(24);
    if (!HasTimeout()) return kUnlimitedRpcBudget;
    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(Deadline() - Clock::now());
    return std::max(1ms, remaining);
}

void RequestRun::MarkTimedOut() {
    if (!timedOut_.exchange(true)) {
        changed_.notify_all();
        loop_->runInLoop([self = shared_from_this()] { self->ArmTimeoutGraceOnLoop(); });
    }
}

bool RequestRun::Alive() {
    if (HasTimeout() && !cancelled_.load() && !timedOut_.load() && Clock::now() >= Deadline()) {
        MarkTimedOut();
    }
    return !cancelled_.load() && !ioFailed_.load() && !timedOut_.load();
}

void RequestRun::ArmDeadline() {
    if (!HasTimeout()) return;
    loop_->runInLoop([self = shared_from_this()] { self->ScheduleDeadlineCheck(); });
}

void RequestRun::ScheduleDeadlineCheck() {
    loop_->assertInLoopThread();
    if (!HasTimeout() || cancelled_.load() || ioDone_.load() || timedOut_.load() || deliveryComplete_.load()) return;
    const auto now = Clock::now();
    const auto target = Deadline();
    if (now >= target) {
        MarkTimedOut();
        return;
    }
    const double remaining = std::max(0.001, std::chrono::duration<double>(target - now).count());
    deadlineTimer_ = loop_->runAfter(remaining, [weak = weak_from_this()] {
        if (auto run = weak.lock()) {
            run->deadlineTimer_ = trantor::InvalidTimerId;
            run->ScheduleDeadlineCheck();
        }
    });
}

void RequestRun::ArmTimeoutGraceOnLoop() {
    loop_->assertInLoopThread();
    if (cancelled_.load() || ioDone_.load() || deliveryComplete_.load()) return;
    if (deadlineTimer_ != trantor::InvalidTimerId) {
        loop_->invalidateTimer(deadlineTimer_);
        deadlineTimer_ = trantor::InvalidTimerId;
    }
    // Give Execute() a brief grace window to deliver an explicit HTTP 504 JSON
    // or SSE error + [DONE] frame before falling back to hard socket closure.
    auto service = owner_.lock();
    const auto grace = service ? std::max(250ms, service->DrainTimeout()) : 2000ms;
    deadlineTimer_ = loop_->runAfter(std::chrono::duration<double>(grace).count(), [weak = weak_from_this()] {
        if (auto run = weak.lock()) {
            run->deadlineTimer_ = trantor::InvalidTimerId;
            if (!run->deliveryComplete_.load() && !run->ioDone_.load()) {
                run->Cancel("request_timeout");
            }
        }
    });
}

std::string RequestRun::CancellationReason() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cancellationReason_.empty() ? "cancelled" : cancellationReason_;
}

void RequestRun::Cancel(const std::string& reason) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!cancelled_.load() && !deliveryComplete_.load()) {
            cancellationReason_ = reason;
            cancelled_.store(true);
        }
    }
    changed_.notify_all();
    loop_->runInLoop([self = shared_from_this()] { self->CloseOnLoop(true); });
}

void RequestRun::Disconnected() { Cancel("disconnect"); }

void RequestRun::JobFinished() {
    jobDone_.store(true);
    if (auto service = owner_.lock()) service->Retire(this);
}

void RequestRun::ObserveTransport(size_t pending, bool paused) noexcept {
    if (pending != std::numeric_limits<size_t>::max()) {
        AtomicMax(peakPendingBytes_, pending);
    }
    if (paused) {
        pauseCount_.fetch_add(1, std::memory_order_relaxed);
    }
}

void RequestRun::RecordToken(Clock::time_point now, double& outLiveTps) {
    const uint64_t count = liveTokenCount_.fetch_add(1, std::memory_order_relaxed) + 1;
    recentTokenTimes_.push_back(now);
    const auto cutoff = now - 1200ms;
    while (recentTokenTimes_.size() > 2 && recentTokenTimes_.front() < cutoff) {
        recentTokenTimes_.pop_front();
    }
    double tps = liveDecodeTps_.load(std::memory_order_relaxed);
    if (recentTokenTimes_.size() >= 2) {
        const double spanSec = std::chrono::duration<double>(
            recentTokenTimes_.back() - recentTokenTimes_.front()).count();
        if (spanSec > 0.01) {
            tps = static_cast<double>(recentTokenTimes_.size() - 1) / spanSec;
        }
    } else if (firstTokenRecorded_) {
        const double spanSec = std::chrono::duration<double>(now - firstTokenAt_).count();
        if (spanSec > 0.01) {
            tps = static_cast<double>(count) / spanSec;
        }
    }
    outLiveTps = tps;
    liveDecodeTps_.store(tps, std::memory_order_relaxed);
    lastTokenAtNs_.store(now.time_since_epoch().count(), std::memory_order_release);
}

bool RequestRun::Offer(std::string frame, bool allowAfterTimeout) {
    if (allowAfterTimeout) {
        if (cancelled_.load() || ioFailed_.load()) return false;
    } else if (!Alive()) {
        return false;
    }
    if (frame.size() > SseStreamPump::kMaxFrameBytes) {
        throw ApiError(500, "stream_frame_too_large", "A formatted stream event exceeds the frame limit");
    }
    const auto bytes = frame.size();
    auto service = owner_.lock();
    const size_t limit = service ? service->SnapshotTransportLimits().first : SseStreamPump::kMaxFrameBytes;
    size_t queuedBytes = 0;
    bool shouldSchedulePump = false;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!streamPump_.CanEnqueue(bytes, limit) &&
               !cancelled_.load() && !ioFailed_.load() && (allowAfterTimeout || !timedOut_.load())) {
            changed_.wait_for(lock, 10ms);
            if (!allowAfterTimeout && HasTimeout() && !timedOut_.load() && Clock::now() >= Deadline()) {
                lock.unlock();
                MarkTimedOut();
                lock.lock();
            }
        }
        if (cancelled_.load() || ioFailed_.load() || (!allowAfterTimeout && timedOut_.load())) return false;
        shouldSchedulePump = streamPump_.Enqueue(std::move(frame));
        queuedBytes = streamPump_.PendingBytes();
    }
    if (service && queuedBytes > localPeakHandoff_) {
        localPeakHandoff_ = queuedBytes;
        service->ObserveTransport(this, 0, queuedBytes, false);
    }
    if (shouldSchedulePump) {
        loop_->queueInLoop([self = shared_from_this()] { self->Pump(); });
    }
    return true;
}

bool RequestRun::OfferAll(std::vector<std::string> frames, bool allowAfterTimeout) {
    for (auto& frame : frames) if (!Offer(std::move(frame), allowAfterTimeout)) return false;
    return true;
}

void RequestRun::StartStream(drogon::ResponseStreamPtr value) {
    loop_->assertInLoopThread();
    stream_ = std::move(value);
    if (cancelled_.load()) { CloseOnLoop(true); return; }
    Pump();
}

void RequestRun::SendHeaders() {
    auto response = drogon::HttpResponse::newAsyncStreamResponse(
        [weak = weak_from_this()](drogon::ResponseStreamPtr stream) {
            if (auto self = weak.lock()) self->StartStream(std::move(stream));
        }, true);
    response->setContentTypeString("text/event-stream; charset=utf-8");
    response->addHeader("Cache-Control", "no-cache, no-transform");
    response->addHeader("X-Accel-Buffering", "no");
    response->addHeader("X-Request-Id", Id());
    responseStarted_ = true;
    reply_(response);
}

void RequestRun::SendJson(std::string text, int status) {
    auto response = JsonResponse(std::move(text), status);
    response->addHeader("X-Request-Id", Id());
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cancelled_.load() || ioFailed_.load()) return;
        responseStarted_ = true;
    }
    try { reply_(response); }
    catch (...) { ioFailed_.store(true); throw; }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!cancelled_.load() && !ioFailed_.load()) deliveryComplete_.store(true);
    }
    auto service = owner_.lock();
    const auto timeout = service ? service->DrainTimeout() : 2000ms;
    const auto maxWindow = service
        ? std::max(timeout, service->SnapshotTransportLimits().second)
        : timeout;
    loop_->queueInLoop([self = shared_from_this(), timeout, maxWindow] {
        self->MarkIoDone();
        auto connPtr = self->connection_.lock();
        if (!connPtr || connPtr->disconnected()) return;
        struct JsonDrain : std::enable_shared_from_this<JsonDrain> {
            std::weak_ptr<trantor::TcpConnection> conn;
            trantor::EventLoop* loop = nullptr;
            std::chrono::milliseconds stallWindow{2000};
            Clock::time_point stallDeadline{};
            Clock::time_point maxDeadline{};
            size_t lastPending = 0;
            void Tick() {
                auto c = conn.lock();
                if (!c || c->disconnected()) return;
                const auto now = Clock::now();
                const size_t pending = c->pendingWriteBytes();
                if (pending > 0 && pending != std::numeric_limits<size_t>::max()) {
                    if (pending < lastPending) {
                        lastPending = pending;
                        stallDeadline = std::min(maxDeadline, now + stallWindow);
                    } else if (pending > lastPending) {
                        lastPending = pending;
                    }
                    if (now >= stallDeadline || now >= maxDeadline) {
                        c->forceClose();
                        return;
                    }
                    const auto nextAt = std::min(stallDeadline, maxDeadline);
                    const double delay = std::min(0.05, std::max(0.005,
                        std::chrono::duration<double>(nextAt - now).count()));
                    loop->runAfter(delay, [sp = shared_from_this()] { sp->Tick(); });
                } else {
                    lastPending = 0;
                    if (now >= stallDeadline) {
                        c->forceClose();
                        return;
                    }
                    const double remaining = std::max(0.005,
                        std::chrono::duration<double>(stallDeadline - now).count());
                    loop->runAfter(remaining, [sp = shared_from_this()] { sp->Tick(); });
                }
            }
        };
        auto drain = std::make_shared<JsonDrain>();
        drain->conn = self->connection_;
        drain->loop = self->loop_;
        drain->stallWindow = timeout;
        const auto now = Clock::now();
        drain->stallDeadline = now + timeout;
        drain->maxDeadline = now + maxWindow;
        drain->lastPending = connPtr->pendingWriteBytes();
        drain->Tick();
    });
}

void RequestRun::SendError(const ApiError& error, ChatOutput* output) {
    if (cancelled_.load() || ioFailed_.load()) return;
    if (!responseStarted_) { SendJson(error.ToJson(), error.httpStatus); return; }
    if (streaming_ && output) {
        bool busyPending = false;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (!streamPump_.Empty()) {
                changed_.wait_for(lock, 500ms, [&] {
                    return streamPump_.Empty() || cancelled_.load() || ioFailed_.load();
                });
            }
            if (cancelled_.load() || ioFailed_.load()) return;
            busyPending = !streamPump_.Empty();
        }
        if (busyPending) {
            Cancel(timedOut_.load() ? "request_timeout" : "response_failed");
            return;
        }
        auto result = output->Fail(error);
        if (OfferAll(std::move(result.sseFrames), true)) EndStream();
        else Cancel(timedOut_.load() ? "request_timeout" : "response_failed");
    } else {
        Cancel(timedOut_.load() ? "request_timeout" : "response_failed");
    }
}

void RequestRun::SchedulePump() {
    if (timer_ != trantor::InvalidTimerId) return;
    timer_ = loop_->runAfter(0.005, [weak = weak_from_this()] {
        if (auto self = weak.lock()) {
            self->timer_ = trantor::InvalidTimerId;
            self->Pump();
        }
    });
}

void RequestRun::Pump() {
    loop_->assertInLoopThread();
    if (cancelled_.load() || ioFailed_.load()) { CloseOnLoop(true); return; }
    if (draining_) { DrainOnLoop(); return; }
    if (!stream_) {
        std::lock_guard<std::mutex> lock(mutex_);
        streamPump_.ClearPumpScheduled();
        return;
    }
    auto conn = connection_.lock();
    auto service = owner_.lock();
    if (!conn || !conn->connected() || !service) { Cancel("disconnect"); return; }

    const auto [limit, stallTimeout] = service->SnapshotTransportLimits();
    bool wokeProducer = false;
    bool shouldFinishStream = false;
    size_t maxPending = 0;
    size_t maxHandoff = 0;
    bool anyObserved = false;
    std::vector<std::string> batch;
    batch.reserve(32);

    auto flushTransportTelemetry = [&](bool paused) noexcept {
        if (anyObserved || paused) {
            service->ObserveTransport(this, maxPending, maxHandoff, paused);
        }
    };

    for (;;) {
        const size_t pending = conn->pendingWriteBytes();
        size_t batchMaxHandoff = 0;
        SseStreamPump::Action action = SseStreamPump::Action::Idle;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (cancelled_.load() || ioFailed_.load()) {
                streamPump_.ClearPumpScheduled();
                break;
            }
            action = streamPump_.DrainBatch(pending, limit, stallTimeout, Clock::now(), batch, batchMaxHandoff);
        }

        if (pending != std::numeric_limits<size_t>::max()) {
            maxPending = std::max(maxPending, pending);
        }
        maxHandoff = std::max(maxHandoff, batchMaxHandoff);

        if (!batch.empty()) {
            anyObserved = true;
            bool sentDoneFrame = false;
            for (const auto& frame : batch) {
                if (cancelled_.load() || ioFailed_.load()) {
                    flushTransportTelemetry(false);
                    CloseOnLoop(true);
                    return;
                }
                if (SseStreamPump::IsDoneFrame(frame)) {
                    sentDoneFrame = true;
                }
                if (!stream_->send(frame)) {
                    ioFailed_.store(true);
                    flushTransportTelemetry(false);
                    CloseOnLoop(true);
                    return;
                }
            }
            const size_t afterPending = conn->pendingWriteBytes();
            if (afterPending != std::numeric_limits<size_t>::max()) {
                maxPending = std::max(maxPending, afterPending);
            }
            if (sentDoneFrame) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!cancelled_.load() && !ioFailed_.load()) {
                    deliveryComplete_.store(true);
                }
            }
            wokeProducer = true;
        }

        if (action == SseStreamPump::Action::TransportLimitExceeded) {
            service->ObserveTransport(this, pending, maxHandoff, false);
            Cancel("transport_limit");
            return;
        }
        if (action == SseStreamPump::Action::Idle) {
            break;
        }
        if (action == SseStreamPump::Action::BeginDrain) {
            shouldFinishStream = true;
            break;
        }
        if (action == SseStreamPump::Action::SlowClientTimeout) {
            if (wokeProducer) changed_.notify_all();
            anyObserved = true;
            flushTransportTelemetry(true);
            Cancel("slow_client");
            return;
        }
        if (action == SseStreamPump::Action::Stalled) {
            if (wokeProducer) changed_.notify_all();
            anyObserved = true;
            flushTransportTelemetry(true);
            SchedulePump();
            return;
        }
    }

    flushTransportTelemetry(false);
    if (cancelled_.load() || ioFailed_.load()) {
        CloseOnLoop(true);
        return;
    }
    if (shouldFinishStream) {
        BeginDrainOnLoop();
        return;
    }
    if (wokeProducer) {
        changed_.notify_all();
    }
}

void RequestRun::BeginDrainOnLoop() {
    loop_->assertInLoopThread();
    if (cancelled_.load() || ioFailed_.load()) { CloseOnLoop(true); return; }
    if (draining_) { DrainOnLoop(); return; }
    draining_ = true;
    if (stream_) { stream_->close(); stream_.reset(); }
    auto service = owner_.lock();
    if (!service) { CloseOnLoop(true); return; }
    const auto now = Clock::now();
    const auto [limit, stallTimeout] = service->SnapshotTransportLimits();
    (void)limit;
    drainStallWindow_ = service->DrainTimeout();
    drainDeadline_ = now + drainStallWindow_;
    drainMaxDeadline_ = now + std::max(drainStallWindow_, stallTimeout);
    if (auto conn = connection_.lock()) {
        lastDrainPendingBytes_ = conn->pendingWriteBytes();
        conn->shutdown();
    } else {
        lastDrainPendingBytes_ = 0;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        streamPump_.MarkDrainStarted();
    }
    changed_.notify_all();
    DrainOnLoop();
}

void RequestRun::EndStream() {
    bool shouldSchedulePump = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cancelled_.load() || ioFailed_.load() || ioDone_.load()) return;
        shouldSchedulePump = streamPump_.RequestEnd();
    }
    if (shouldSchedulePump) {
        loop_->queueInLoop([self = shared_from_this()] { self->Pump(); });
    }
    std::unique_lock<std::mutex> lock(mutex_);
    while (!streamPump_.DrainStarted() && !cancelled_.load() && !ioFailed_.load() && !ioDone_.load()) {
        changed_.wait_for(lock, 10ms);
    }
}

void RequestRun::DrainOnLoop() {
    auto conn = connection_.lock();
    if (!conn || conn->disconnected()) { CloseOnLoop(false); return; }
    const auto now = Clock::now();
    const size_t pending = conn->pendingWriteBytes();
    if (pending > 0 && pending != std::numeric_limits<size_t>::max()) {
        if (pending < lastDrainPendingBytes_) {
            lastDrainPendingBytes_ = pending;
            drainDeadline_ = std::min(drainMaxDeadline_, now + drainStallWindow_);
        }
    } else if (pending == 0) {
        lastDrainPendingBytes_ = 0;
    }
    if (now >= drainDeadline_ || now >= drainMaxDeadline_) { CloseOnLoop(true); return; }
    SchedulePump();
}

void RequestRun::MarkIoDone() {
    loop_->assertInLoopThread();
    if (deadlineTimer_ != trantor::InvalidTimerId) loop_->invalidateTimer(deadlineTimer_);
    deadlineTimer_ = trantor::InvalidTimerId;
    ioDone_.store(true);
    changed_.notify_all();
    if (auto service = owner_.lock()) service->Retire(this);
}

void RequestRun::CloseOnLoop(bool force) {
    loop_->assertInLoopThread();
    if (timer_ != trantor::InvalidTimerId) loop_->invalidateTimer(timer_);
    timer_ = trantor::InvalidTimerId;
    if (stream_) { stream_->close(); stream_.reset(); }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        streamPump_.Clear();
    }
    if (force) if (auto conn = connection_.lock()) if (!conn->disconnected()) conn->forceClose();
    MarkIoDone();
}

void RequestRun::Execute() noexcept {
    const auto requestStart = Clock::now();
    auto service = owner_.lock();
    std::optional<size_t> boundWorkerIndex;
    std::shared_ptr<host::InferenceSession> session;
    std::shared_ptr<host::InferenceRequest> request;
    std::unique_ptr<ChatOutput> output;
    std::optional<uint64_t> generated;
    std::vector<int32_t> completedTokens;
    std::vector<VisionTokenSpan> completedImageSpans;
    uint64_t cachedPromptTokens = 0;
    size_t lcpTokens = 0;
    size_t truncRestored = 0;
    std::string outcome = "failed";
    std::string finishReason;
    std::optional<int32_t> stopTokenId;
    std::string errorReason;
    bool unclosedThinking = false;
    bool hasVisionRequest = false;
    bool keepableSession = false;
    auto releaseInference = [&] {
        const bool wasCancelledOrAborted = cancelled_.load() || ioFailed_.load();
        const bool canAttemptReuse = session && service && keepableSession &&
            !service->IsStopping() && (outcome == "completed" || wasCancelledOrAborted);
        if (request) {
            if (canAttemptReuse && wasCancelledOrAborted) {
                try { (void)request->Cancel(1500ms); } catch (...) {}
            }
            request->Release();
            request.reset();
        }
        if (canAttemptReuse) {
            try {
                auto state = session->Query(5s);
                if (state.busy && wasCancelledOrAborted) {
                    const auto drainDeadline = Clock::now() + 15s;
                    while (state.busy && !service->IsStopping() && Clock::now() < drainDeadline) {
                        std::this_thread::sleep_for(25ms);
                        state = session->Query(5s);
                    }
                }
                size_t keepLen = 0;
                bool keep = !state.busy && state.contextLength && *state.contextLength > 0 &&
                            !completedTokens.empty();
                if (keep) {
                    keepLen = static_cast<size_t>(*state.contextLength);
                    if (keepLen > completedTokens.size()) {
                        const auto trunc = session->Truncate(static_cast<uint32_t>(completedTokens.size()), 5s);
                        keepLen = trunc.contextLength ? static_cast<size_t>(*trunc.contextLength) : 0;
                        if (keepLen == 0 || keepLen > completedTokens.size()) {
                            keep = false;
                        }
                    }
                    if (keep && !completedImageSpans.empty()) {
                        while (keep && keepLen > 0) {
                            bool adjusted = false;
                            for (const auto& span : completedImageSpans) {
                                if (keepLen > span.startToken && keepLen < span.endToken) {
                                    const auto trunc = session->Truncate(static_cast<uint32_t>(span.startToken), 5s);
                                    const size_t nextLen = trunc.contextLength ? static_cast<size_t>(*trunc.contextLength) : 0;
                                    if (nextLen >= keepLen) {
                                        keep = false;
                                        keepLen = 0;
                                    } else {
                                        keepLen = nextLen;
                                    }
                                    adjusted = true;
                                    break;
                                }
                            }
                            if (!adjusted) break;
                        }
                        if (keepLen == 0 || keepLen > completedTokens.size()) {
                            keep = false;
                        } else {
                            completedImageSpans.erase(
                                std::remove_if(completedImageSpans.begin(), completedImageSpans.end(),
                                    [keepLen](const VisionTokenSpan& span) {
                                        return span.endToken > keepLen;
                                    }),
                                completedImageSpans.end());
                        }
                    }
                }
                if (prefix_diag_enabled()) {
                    AILA_LOG_WARN("[PfxDiag] release busy=%d ctx_len=%lld completed=%zu keep_len=%zu imgs=%zu cancelled=%d keep=%d",
                        state.busy ? 1 : 0,
                        state.contextLength ? (long long)*state.contextLength : -1LL,
                        completedTokens.size(), keep ? keepLen : 0, completedImageSpans.size(),
                        wasCancelledOrAborted ? 1 : 0, keep ? 1 : 0);
                } else if (!keep && !wasCancelledOrAborted && !completedTokens.empty()) {
                    DefaultServerLog().Warn("http",
                        "Prefix cache skipped on release for id=" + identity_.id +
                        " busy=" + std::string(state.busy ? "1" : "0") +
                        " ctx_len=" + (state.contextLength ? std::to_string(*state.contextLength) : std::string("-1")) +
                        " completed=" + std::to_string(completedTokens.size()));
                }
                if (keep && boundWorkerIndex) {
                    completedTokens.resize(keepLen);
                    CachedSession cs;
                    cs.session = std::move(session);
                    cs.tokens = std::move(completedTokens);
                    cs.imageSpans = std::move(completedImageSpans);
                    cs.locked = SessionLocked();
                    service->Pool().KeepSession(*boundWorkerIndex, std::move(cs));
                }
            } catch (...) {}
        }
        if (session) { session->Release(); session.reset(); }
        if (boundWorkerIndex && service) {
            service->Pool().ReleaseWorkerSlot(*boundWorkerIndex);
            boundWorkerIndex.reset();
        }
        inferenceDone_.store(true);
    };
    struct ScopedVisionTempFiles {
        std::vector<std::filesystem::path> paths;
        std::vector<std::string> utf8Paths;
        void Cleanup() noexcept {
            for (const auto& p : paths) {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
            paths.clear();
            utf8Paths.clear();
        }
        ~ScopedVisionTempFiles() { Cleanup(); }
    };
    try {
        auto makeTimeoutError = [&] {
            return ApiError(504, "request_timeout",
                            "Request timed out after " + std::to_string(idleTimeout_.count()) +
                                " ms without inference progress");
        };
        if (!service || !Alive()) {
            if (timedOut_.load() && !cancelled_.load()) throw makeTimeoutError();
            throw ApiError(503, "server_stopping", "Request cancelled before preparation");
        }
        if (service->RuntimePower() != RuntimePowerState::Active) {
            const auto ensure = service->EnsureRuntimeActiveForRequest(RemainingBudget());
            if (ensure.outcome != EnsureActiveOutcome::Ready) {
                switch (ensure.outcome) {
                    case EnsureActiveOutcome::Suspending:
                        throw ApiError(503, "runtime_suspending",
                            ensure.detail.empty() ? "Runtime is yielding GPU VRAM; retry shortly" : ensure.detail);
                    case EnsureActiveOutcome::LeaseHeld:
                        throw ApiError(503, "runtime_suspended",
                            ensure.detail.empty()
                                ? ("Runtime GPU VRAM is yielded" +
                                   (ensure.reason.empty() ? std::string{} : (" (" + ensure.reason + ")")))
                                : ensure.detail);
                    case EnsureActiveOutcome::InsufficientVram:
                        throw ApiError(503, "insufficient_vram",
                            ensure.detail.empty() ? "Insufficient GPU VRAM to auto-resume runtime" : ensure.detail);
                    case EnsureActiveOutcome::Timeout:
                        throw ApiError(504, "resume_timeout",
                            ensure.detail.empty() ? "Timed out waiting for runtime resume" : ensure.detail);
                    case EnsureActiveOutcome::Stopping:
                        throw ApiError(503, "server_stopping", "The inference service is stopping");
                    case EnsureActiveOutcome::Initializing:
                        throw ApiError(503, "server_initializing", "Models are still loading; please wait");
                    case EnsureActiveOutcome::ResumeFailed:
                    default:
                        throw ApiError(503, "resume_failed",
                            ensure.detail.empty() ? "Failed to resume runtime" : ensure.detail);
                }
            }
            TouchActivity();
        }
        const auto configSnap = service->SnapshotConfig();
        const auto diffusion = service->DiffusionWorker();
        if (diffusion) {
            if (isTextCompletion_) {
                throw ApiError(400, "unsupported_endpoint", "DiffusionGemma only supports /v1/chat/completions");
            }
            auto prepared = PrepareDiffusionChat(body_, configSnap->chat);
            body_.clear(); body_.shrink_to_fit();
            streaming_ = prepared.stream;
            hasVisionRequest = !prepared.images.empty();
            ScopedVisionTempFiles tempFiles;
            if (hasVisionRequest) {
                static std::atomic<uint64_t> sDgVisionTmpSeq{0};
                const auto tmpDir = std::filesystem::temp_directory_path();
                const DWORD pid = GetCurrentProcessId();
                tempFiles.paths.reserve(prepared.images.size());
                tempFiles.utf8Paths.reserve(prepared.images.size());
                for (size_t i = 0; i < prepared.images.size(); ++i) {
                    auto& img = prepared.images[i];
                    const uint64_t seq = ++sDgVisionTmpSeq;
                    const auto filePath = tmpDir / ("aila_dgchat_" + std::to_string(pid) + "_" +
                                                    std::to_string(seq) + img.ext);
                    std::ofstream ofs(filePath, std::ios::binary | std::ios::trunc);
                    if (!ofs.is_open()) {
                        throw ApiError(500, "vision_temp_file_failed", "Could not stage image for DiffusionGemma");
                    }
                    ofs.write(img.bytes.data(), static_cast<std::streamsize>(img.bytes.size()));
                    ofs.close();
                    if (!ofs) {
                        throw ApiError(500, "vision_temp_file_failed", "Could not write staged image for DiffusionGemma");
                    }
                    img.bytes.clear();
                    img.bytes.shrink_to_fit();
                    tempFiles.paths.push_back(filePath);
                    tempFiles.utf8Paths.push_back(filePath.u8string());
                }
            }
            const std::string messagesJson = BuildDiffusionMessagesJson(prepared, tempFiles.utf8Paths);
            DefaultServerLog().Info("http",
                "admitted id=" + identity_.id + " method=POST path=/v1/chat/completions model=" + identity_.model +
                " backend=diffusion_gemma_nf4 stream=" + (streaming_ ? "true" : "false") +
                " images=" + std::to_string(prepared.images.size()));
            output = std::make_unique<ChatOutput>(identity_, prepared, configSnap->chat.maxOutputBytes);
            if (Alive() && streaming_) { SendHeaders(); OfferAll(output->Begin()); }
            DiffusionChatParams dgParams;
            dgParams.maxNewTokens = prepared.options.generation.maxNewTokens;
            dgParams.temperature = prepared.options.generation.temperature;
            dgParams.topP = prepared.options.generation.topP;
            dgParams.topK = prepared.options.generation.topK;
            dgParams.repetitionPenalty = prepared.options.generation.repetitionPenalty;
            dgParams.presencePenalty = prepared.options.generation.presencePenalty;
            dgParams.frequencyPenalty = prepared.options.generation.frequencyPenalty;
            dgParams.doSample = prepared.options.generation.doSample;
            dgParams.samplingSeed = prepared.options.generation.samplingSeed;
            dgParams.useFixedSeed = prepared.options.generation.useFixedSeed;
            const auto runBudget = RemainingBudget();
            const auto dgRes = diffusion->GenerateMessagesStream(
                messagesJson,
                dgParams,
                [&](std::string_view chunk) -> bool {
                    if (!Alive()) return false;
                    TouchActivity();
                    auto frames = output->PushText(chunk);
                    if (streaming_ && !frames.empty() && !OfferAll(std::move(frames))) return false;
                    if (output->StopSequenceMatched()) return false;
                    return Alive();
                },
                [&]() -> bool { return !Alive() || output->StopSequenceMatched(); },
                runBudget);
            tempFiles.Cleanup();
            if (timedOut_.load() && !cancelled_.load() && !ioFailed_.load()) {
                throw makeTimeoutError();
            }
            wire::Summary summary;
            if ((dgRes.cancelled && !output->StopSequenceMatched()) || !Alive()) {
                summary.status = wire::RequestStatus::Cancelled;
                summary.endReason = wire::EndReason::Cancelled;
            } else {
                summary.status = wire::RequestStatus::Completed;
                summary.endReason = (dgRes.finishReason == "length" && !output->StopSequenceMatched())
                    ? wire::EndReason::Length
                    : wire::EndReason::StopToken;
            }
            summary.promptTokensProcessed = dgRes.hasStats ? dgRes.promptTokens : 0;
            const uint64_t reportedGenerated = dgRes.hasStats
                ? static_cast<uint64_t>(dgRes.generatedTokens)
                : dgRes.emittedChunks;
            summary.generatedTokens = static_cast<uint32_t>(std::min<uint64_t>(
                reportedGenerated, prepared.options.generation.maxNewTokens));
            summary.eventCount = static_cast<uint64_t>(summary.generatedTokens) + 1;
            generated = summary.generatedTokens;
            finishReason = std::string(wire::to_string(summary.endReason));
            auto completion = output->Finish(summary, false);
            for (const auto& w : completion.warnings) {
                if (w.rfind("unclosed_thinking=true", 0) == 0) unclosedThinking = true;
            }
            if (completion.failed && !completion.errorSummary.empty()) {
                errorReason = completion.errorSummary;
            }
            outcome = completion.failed ? "failed" : "completed";
            releaseInference();
            if (streaming_) { if (OfferAll(std::move(completion.sseFrames))) EndStream(); }
            else SendJson(std::move(completion.json), completion.httpStatus);
        } else {
            const auto tokenizer = service->GetTokenizer();
            if (!tokenizer) {
                throw ApiError(503, "model_not_loaded", "No LLM tokenizer is loaded");
            }
            auto prepared = isTextCompletion_
                ? PrepareCompletion(body_, *tokenizer, configSnap->chat)
                : PrepareChat(body_, *tokenizer, configSnap->chat);
            body_.clear(); body_.shrink_to_fit();
            streaming_ = prepared.stream;
            hasVisionRequest = !prepared.images.empty();
            std::vector<std::string> imageHashes;
            std::vector<VisionTokenSpan> requestImageSpans;
            bool visionMetaAllCached = false;
            std::vector<uint32_t> cachedVisionCounts;
            std::vector<int32_t> visionProbeIds;
            std::vector<VisionTokenSpan> visionProbeSpans;
            auto buildRequestImageSpans = [&] {
                requestImageSpans.clear();
                if (prepared.visionTokenSpans.size() == imageHashes.size()) {
                    requestImageSpans.reserve(imageHashes.size());
                    for (size_t i = 0; i < imageHashes.size(); ++i) {
                        requestImageSpans.push_back(VisionTokenSpan{
                            prepared.visionTokenSpans[i].first,
                            prepared.visionTokenSpans[i].second,
                            imageHashes[i]
                        });
                    }
                }
            };
            if (hasVisionRequest) {
                imageHashes.reserve(prepared.images.size());
                for (const auto& img : prepared.images) {
                    imageHashes.push_back(ComputeSha256Hex(img.bytes));
                }
                const auto cachedOpt = service->Pool().LookupVisionTokenCounts(imageHashes);
                visionMetaAllCached = !cachedOpt.empty();
                cachedVisionCounts.reserve(cachedOpt.size());
                for (const auto& c : cachedOpt) {
                    if (c.has_value() && *c > 0) {
                        cachedVisionCounts.push_back(*c);
                    } else {
                        visionMetaAllCached = false;
                    }
                }
                if (visionMetaAllCached) {
                    FinalizeVisionChat(prepared, cachedVisionCounts, *tokenizer, configSnap->chat);
                    buildRequestImageSpans();
                } else {
                    (void)ExtractVisionProbePrefix(prepared, imageHashes, cachedOpt, *tokenizer,
                                                   visionProbeIds, visionProbeSpans);
                }
            }
            auto alignSessionPrefix = [&](size_t cachedLen, size_t lcp, bool preservePendingVision,
                                          std::chrono::milliseconds budget) {
                lcpTokens = lcp;
                if (lcp == 0) {
                    if (preservePendingVision) (void)session->Truncate(0, budget);
                    else session->Reset(budget);
                    cachedPromptTokens = 0;
                    truncRestored = 0;
                } else if (lcp == cachedLen) {
                    cachedPromptTokens = lcp;
                    truncRestored = lcp;
                } else {
                    size_t restored = 0;
                    try {
                        const auto truncated = session->Truncate(static_cast<uint32_t>(lcp), budget);
                        if (truncated.contextLength && *truncated.contextLength <= lcp) {
                            restored = *truncated.contextLength;
                        } else {
                            if (preservePendingVision) (void)session->Truncate(0, budget);
                            else session->Reset(budget);
                        }
                    } catch (const host::InferenceClientError& truncErr) {
                        if (truncErr.RemoteCode() != wire::ErrorCode::InvalidArgument) throw;
                        // Backends with bounded sliding-window rings reject deep non-zero
                        // rewinds with InvalidArgument and require Reset() to re-prefill.
                        AILA_LOG_WARN("[PfxDiag] truncate(%zu) rejected (%s); resetting session",
                                      lcp, truncErr.what());
                        if (preservePendingVision) (void)session->Truncate(0, budget);
                        else session->Reset(budget);
                        restored = 0;
                    }
                    if (prefix_diag_enabled()) {
                        AILA_LOG_WARN("[PfxDiag] truncate cached_len=%zu lcp=%zu restored=%zu",
                            cachedLen, lcp, restored);
                    }
                    cachedPromptTokens = restored;
                    truncRestored = restored;
                }
            };
            TakeSessionResult deferredVisionCached;
            bool forceWeakEvict = false;
            std::vector<bool> skipWorkers(configSnap->options.WorkerCount(), false);
            const auto createDeadline = HasTimeout() ? std::min(Deadline(), Clock::now() + 15s) : (Clock::now() + 15s);
            const bool isPdMode = configSnap->options.IsPdMode();
            bool pdImportedOnDecode = false;
            std::optional<Clock::time_point> pdSubmittedAt;
            const std::optional<WorkerRole> decodeRoleFilter = isPdMode
                ? std::optional<WorkerRole>(WorkerRole::Decode)
                : std::nullopt;

            if (isPdMode && !hasVisionRequest && prepared.promptIds.size() >= 2) {
                const auto [bestDecodeLcp, bestPrefillLcp] = prepared.cachePrompt
                    ? service->Pool().EstimateBestPdPrefixLcps(prepared.promptIds, {})
                    : std::pair<size_t, size_t>{0u, 0u};
                const bool concurrentShortOffload =
                    prepared.promptIds.size() >= 2 &&
                    prepared.promptIds.size() < configSnap->options.pdMinPrefillTokens &&
                    bestDecodeLcp == 0 &&
                    service->ActiveInferenceCount() > 1;
                const bool shouldOffloadToPrefill =
                    service->Pool().HasHealthyWorkersWithRole(WorkerRole::Prefill) &&
                    (aila::server::detail::ShouldOffloadToPdPrefill(
                        prepared.promptIds.size(), bestDecodeLcp, bestPrefillLcp,
                        configSnap->options.pdMinPrefillTokens) || concurrentShortOffload);
                if (!shouldOffloadToPrefill) {
                    service->Pool().RecordPdBypassed();
                } else {
                    std::vector<int32_t> pdPrefix(prepared.promptIds.begin(), prepared.promptIds.end() - 1);
                    std::vector<bool> skipPrefillWorkers(configSnap->options.WorkerCount(), false);
                    bool pForceEvict = false;
                    bool pdCompleted = false;
                    std::string lastPdError;

                    std::string exportedKey;
                    uint64_t exportedBytes = 0;
                    std::shared_ptr<host::InferenceClient> exportOwnerClient;
                    size_t usedPrefillWorker = 0;
                    size_t pCachedTokens = 0;
                    auto releaseExportedTransfer = [&]() noexcept {
                        if (!exportedKey.empty() && exportOwnerClient) {
                            try { exportOwnerClient->ReleaseTransfer(exportedKey, 5s); } catch (...) {}
                        }
                        exportedKey.clear();
                        exportedBytes = 0;
                        exportOwnerClient.reset();
                    };
                    struct TransferCleanup {
                        std::function<void()> fn;
                        ~TransferCleanup() { if (fn) fn(); }
                    } transferCleanup{releaseExportedTransfer};

                    const int pdQueueTimeoutMs = std::max(
                        1000, aila::env::read_int("AILA_PD_QUEUE_TIMEOUT_MS", 120000));
                    const auto pdWaitDeadline = HasTimeout()
                        ? Deadline()
                        : (Clock::now() + std::chrono::milliseconds(pdQueueTimeoutMs));
                    const auto pdStartAt = Clock::now();
                    while (!pdCompleted && Alive()) {
                        std::shared_ptr<host::InferenceSession> pSession;
                        std::optional<size_t> pWorkerIdx;
                        bool pSessionLocked = false;
                        const uint64_t pSlotSeq = service->Pool().SlotChangeSeq();
                        const uint64_t pCapSeq = service->Pool().CapacityReleaseSeq();
                        try {
                            const auto budget = RemainingBudget();
                            auto pAcq = service->Pool().AcquireWorkerSession(
                                pdPrefix, {}, true, pForceEvict, skipPrefillWorkers,
                                WorkerRole::Prefill, prepared.cachePrompt);
                            if (pAcq.noHealthyWorkers) {
                                lastPdError = "No healthy Prefill workers available";
                                break;
                            }
                            if (pAcq.allWorkersBusy || !pAcq.slotAcquired || !pAcq.model) {
                                const auto now = Clock::now();
                                if (now >= pdWaitDeadline) {
                                    lastPdError = "Prefill workers busy past PD queue wait budget";
                                    break;
                                }
                                service->Pool().WaitForSlotChange(pSlotSeq, std::min(pdWaitDeadline, now + 25ms));
                                continue;
                            }
                            pWorkerIdx = pAcq.workerIndex;
                            usedPrefillWorker = pAcq.workerIndex;
                            pSession = std::move(pAcq.session);
                            pSessionLocked = pAcq.locked;
                            pCachedTokens = 0;
                            if (pSession) {
                                const size_t pLen = pAcq.cachedTokens;
                                const size_t pLcp = pAcq.commonPrefix;
                                if (pLcp == 0) {
                                    pSession->Reset(budget);
                                } else if (pLcp == pLen) {
                                    pCachedTokens = pLcp;
                                } else {
                                    try {
                                        const auto trunc = pSession->Truncate(static_cast<uint32_t>(pLcp), budget);
                                        if (trunc.contextLength && *trunc.contextLength <= pLcp) {
                                            pCachedTokens = *trunc.contextLength;
                                        } else {
                                            pSession->Reset(budget);
                                        }
                                    } catch (const host::InferenceClientError& truncErr) {
                                        if (truncErr.RemoteCode() != wire::ErrorCode::InvalidArgument) throw;
                                        AILA_LOG_WARN("[PfxDiag] pd truncate(%zu) rejected (%s); resetting session",
                                                      pLcp, truncErr.what());
                                        pSession->Reset(budget);
                                        pCachedTokens = 0;
                                    }
                                }
                            } else {
                                pSession = pAcq.model->CreateSession(budget);
                            }

                            if (pCachedTokens < pdPrefix.size()) {
                                std::vector<int32_t> pSuffix(pdPrefix.begin() + static_cast<ptrdiff_t>(pCachedTokens), pdPrefix.end());
                                const uint32_t pChunk = std::min<uint32_t>(
                                    service->Pool().WorkerPrefillChunkSizeAt(*pWorkerIdx, configSnap->chat.prefillChunkSize),
                                    static_cast<uint32_t>(configSnap->chat.maxPromptTokens));
                                auto pReq = pSession->Prefill(std::move(pSuffix), pChunk, RemainingBudget());
                                TouchActivity();
                                bool pDone = false;
                                while (Alive()) {
                                    const auto ev = pReq->Read(10ms);
                                    if (ev.status == host::InferenceReadStatus::Timeout) continue;
                                    if (ev.status == host::InferenceReadStatus::Closed || !ev.event) {
                                        pReq->Release();
                                        throw host::InferenceClientError(
                                            host::ClientErrorCode::Closed, "Prefill worker closed during PD prefill");
                                    }
                                    TouchActivity();
                                    if (ev.event->terminal) {
                                        const bool ok = ev.event->summary.status == wire::RequestStatus::Completed &&
                                                        !ev.event->localFailure && !ev.event->deliveryAbandoned;
                                        const std::string errMsg = ev.event->summary.message;
                                        const auto errCode = ev.event->summary.errorCode;
                                        pReq->Release();
                                        if (!ok) {
                                            throw host::InferenceClientError(
                                                host::ClientErrorCode::RemoteError,
                                                errMsg.empty() ? "PD prefill failed on P-worker" : errMsg, errCode);
                                        }
                                        pDone = true;
                                        break;
                                    }
                                }
                                if (!pDone) {
                                    try { pReq->Cancel(1s); } catch (...) {}
                                    pReq->Release();
                                    pSession->Release();
                                    pSession.reset();
                                    service->Pool().ReleaseWorkerSlot(*pWorkerIdx);
                                    pWorkerIdx.reset();
                                    break;
                                }
                            }

                            service->Pool().WaitForPendingPdRelease(usedPrefillWorker, 5s);
                            const auto xferStartAt = Clock::now();
                            const std::string xferKey = service->Pool().NextPdTransferKey();
                            const auto expInfo = pSession->ExportState(xferKey, RemainingBudget());
                            exportedKey = expInfo.transferKey;
                            exportedBytes = expInfo.transferBytes;
                            exportOwnerClient = service->Pool().WorkerClientAt(*pWorkerIdx);
                            TouchActivity();

                            if (configSnap->options.reuseSessions && prepared.cachePrompt) {
                                CachedSession pKeep;
                                pKeep.session = std::move(pSession);
                                pKeep.tokens = pdPrefix;
                                pKeep.locked = pSessionLocked;
                                service->Pool().KeepSession(*pWorkerIdx, std::move(pKeep));
                            } else {
                                pSession->Release();
                                pSession.reset();
                            }
                            service->Pool().ReleaseWorkerSlot(*pWorkerIdx);
                            pWorkerIdx.reset();

                            bool dForceEvict = false;
                            while (!session && Alive()) {
                                const uint64_t dSlotSeq = service->Pool().SlotChangeSeq();
                                const uint64_t dCapSeq = service->Pool().CapacityReleaseSeq();
                                try {
                                    const auto dBudget = RemainingBudget();
                                    auto dAcq = service->Pool().AcquireWorkerSession(
                                        {}, {}, false, dForceEvict, skipWorkers, WorkerRole::Decode);
                                    if (dAcq.noHealthyWorkers) {
                                        throw ApiError(503, "worker_unavailable", "No healthy Decode workers are available");
                                    }
                                    if (dAcq.allWorkersBusy || !dAcq.slotAcquired || !dAcq.model) {
                                        const auto now = Clock::now();
                                        if (now >= createDeadline) {
                                            throw ApiError(429, "server_busy", "All healthy Decode worker slots are occupied");
                                        }
                                        service->Pool().WaitForSlotChange(dSlotSeq, std::min(createDeadline, now + 25ms));
                                        continue;
                                    }
                                    boundWorkerIndex = dAcq.workerIndex;
                                    service->ObserveWorkerBound(this, *boundWorkerIndex);
                                    session = std::move(dAcq.session);
                                    SetSessionLocked(dAcq.locked);
                                    if (!session) {
                                        SetSessionLocked(false);
                                        session = dAcq.model->CreateSession(dBudget);
                                    }
                                    const auto impInfo = session->ImportState(exportedKey, exportedBytes, RemainingBudget());
                                    if (!impInfo.contextLength || *impInfo.contextLength != pdPrefix.size()) {
                                        throw host::InferenceClientError(
                                            host::ClientErrorCode::RemoteError,
                                            "PD state import length mismatch on Decode worker");
                                    }
                                    const uint64_t xferBytes = exportedBytes;
                                    const auto xferDoneAt = Clock::now();
                                    const auto xferUs = std::chrono::duration_cast<std::chrono::microseconds>(
                                        xferDoneAt - xferStartAt).count();
                                    if (service->Pool().EnqueuePdRelease(usedPrefillWorker, exportOwnerClient, exportedKey)) {
                                        exportedKey.clear();
                                        exportedBytes = 0;
                                        exportOwnerClient.reset();
                                    } else {
                                        releaseExportedTransfer();
                                    }
                                    const auto totalPdMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        Clock::now() - pdStartAt).count();
                                    cachedPromptTokens = pdPrefix.size();
                                    lcpTokens = pdPrefix.size();
                                    truncRestored = pdPrefix.size();
                                    pdImportedOnDecode = true;
                                    pdSubmittedAt = pdStartAt;
                                    service->Pool().RecordPdRouted(xferBytes, static_cast<uint64_t>(std::max<int64_t>(0, xferUs)));
                                    DefaultServerLog().Info("http",
                                        "[PD] id=" + identity_.id +
                                        " p_worker=" + std::to_string(usedPrefillWorker) +
                                        " d_worker=" + std::to_string(*boundWorkerIndex) +
                                        " prefill_tokens=" + std::to_string(pdPrefix.size()) +
                                        " p_cached=" + std::to_string(pCachedTokens) +
                                        " transfer_mb=" + std::to_string(static_cast<double>(xferBytes) / (1024.0 * 1024.0)) +
                                        " transfer_ms=" + std::to_string(static_cast<double>(xferUs) / 1000.0) +
                                        " pd_total_ms=" + std::to_string(totalPdMs));
                                    pdCompleted = true;
                                    break;
                                } catch (const host::InferenceClientError& dErr) {
                                    const std::optional<size_t> failedD = boundWorkerIndex;
                                    const bool hadDSession = static_cast<bool>(session);
                                    if (session) { session->Release(); session.reset(); }
                                    if (boundWorkerIndex) {
                                        if (dErr.RemoteCode() == wire::ErrorCode::ResourceLimit && !hadDSession) {
                                            service->Pool().RollbackWorkerSlot(*boundWorkerIndex);
                                        } else {
                                            service->Pool().ReleaseWorkerSlot(*boundWorkerIndex);
                                        }
                                        boundWorkerIndex.reset();
                                    }
                                    const bool isDFault =
                                        dErr.Code() == host::ClientErrorCode::Closed ||
                                        dErr.RemoteCode() == wire::ErrorCode::RuntimeFault ||
                                        dErr.RemoteCode() == wire::ErrorCode::SchedulerStopped ||
                                        dErr.RemoteCode() == wire::ErrorCode::TransportError;
                                    if (isDFault && failedD && *failedD < skipWorkers.size() && !skipWorkers[*failedD]) {
                                        skipWorkers[*failedD] = true;
                                        continue;
                                    }
                                    if (dErr.RemoteCode() == wire::ErrorCode::ResourceLimit && Clock::now() < createDeadline) {
                                        if (!dForceEvict && service->Pool().HasUnlockedCachedSession(failedD)) {
                                            dForceEvict = true;
                                            continue;
                                        }
                                        service->Pool().WaitForCapacityRelease(dCapSeq, std::min(createDeadline, Clock::now() + 25ms));
                                        continue;
                                    }
                                    throw;
                                }
                            }
                            if (!pdCompleted) break;
                        } catch (const host::InferenceClientError& pErr) {
                            const std::optional<size_t> failedP = pWorkerIdx;
                            const bool hadPSession = static_cast<bool>(pSession);
                            if (pSession) { pSession->Release(); pSession.reset(); }
                            if (pWorkerIdx) {
                                if (pErr.RemoteCode() == wire::ErrorCode::ResourceLimit && !hadPSession) {
                                    service->Pool().RollbackWorkerSlot(*pWorkerIdx);
                                } else {
                                    service->Pool().ReleaseWorkerSlot(*pWorkerIdx);
                                }
                                pWorkerIdx.reset();
                            }
                            releaseExportedTransfer();
                            if (pErr.RemoteCode() == wire::ErrorCode::ResourceLimit && Clock::now() < createDeadline) {
                                if (!pForceEvict && service->Pool().HasUnlockedCachedSession(failedP)) {
                                    pForceEvict = true;
                                    continue;
                                }
                                service->Pool().WaitForCapacityRelease(pCapSeq, std::min(createDeadline, Clock::now() + 25ms));
                                continue;
                            }
                            if (failedP && *failedP < skipPrefillWorkers.size() && !skipPrefillWorkers[*failedP]) {
                                skipPrefillWorkers[*failedP] = true;
                                lastPdError = pErr.what();
                                DefaultServerLog().Warn("http",
                                    "[PD] Prefill worker[" + std::to_string(*failedP) +
                                    "] failed for id=" + identity_.id + ": " + lastPdError);
                                continue;
                            }
                            lastPdError = pErr.what();
                            break;
                        }
                    }
                    if (!pdCompleted && Alive()) {
                        releaseExportedTransfer();
                        service->Pool().RecordPdFallback();
                        DefaultServerLog().Warn("http",
                            "[PD] Falling back to Decode worker for id=" + identity_.id +
                            (lastPdError.empty() ? std::string{} : (": " + lastPdError)));
                        cachedPromptTokens = 0;
                        lcpTokens = 0;
                        truncRestored = 0;
                    }
                }
            }

            while (!session && Alive()) {
                const uint64_t slotSeq = service->Pool().SlotChangeSeq();
                const uint64_t capSeq = service->Pool().CapacityReleaseSeq();
                try {
                    const auto budget = RemainingBudget();
                    TakeSessionResult acquired;
                    if (!hasVisionRequest) {
                        acquired = service->Pool().AcquireWorkerSession(
                            prepared.promptIds, {}, false, forceWeakEvict, skipWorkers, decodeRoleFilter, prepared.cachePrompt);
                    } else if (visionMetaAllCached) {
                        acquired = service->Pool().AcquireWorkerSession(
                            prepared.promptIds, requestImageSpans, false, forceWeakEvict, skipWorkers, decodeRoleFilter, prepared.cachePrompt);
                    } else {
                        acquired = visionProbeIds.empty()
                            ? service->Pool().AcquireWorkerSession(
                                {}, {}, false, forceWeakEvict, skipWorkers, decodeRoleFilter, prepared.cachePrompt)
                            : service->Pool().AcquireWorkerSession(
                                visionProbeIds, visionProbeSpans, true, forceWeakEvict, skipWorkers, decodeRoleFilter, prepared.cachePrompt);
                    }
                    if (acquired.noHealthyWorkers) {
                        throw ApiError(503, "worker_unavailable", "No healthy LLM workers are available");
                    }
                    if (acquired.allWorkersBusy || !acquired.slotAcquired || !acquired.model) {
                        const auto now = Clock::now();
                        if (now >= createDeadline) {
                            throw ApiError(429, "server_busy", "All healthy worker slots are occupied");
                        }
                        service->Pool().WaitForSlotChange(slotSeq, std::min(createDeadline, now + 25ms));
                        continue;
                    }
                    boundWorkerIndex = acquired.workerIndex;
                    service->ObserveWorkerBound(this, *boundWorkerIndex);
                    session = std::move(acquired.session);
                    if (session) {
                        // Spill displaced L1 victim to L2/L3 before Reset/Truncate destroys significant KV state.
                        const bool significantLoss = (acquired.commonPrefix == 0) ||
                            (acquired.cachedTokenIds.size() > acquired.commonPrefix + 128);
                        if (significantLoss && !acquired.cachedTokenIds.empty() &&
                            service->Pool().ShouldAttemptSpill(
                                *boundWorkerIndex, acquired.cachedTokenIds.size(), !acquired.cachedImageSpans.empty())) {
                            const auto spillPrio = acquired.locked
                                ? StateEntryPriority::Pinned
                                : (acquired.cachedTokenIds.size() >= detail::kLongConversationProtectTokens
                                       ? StateEntryPriority::LongConversation
                                       : StateEntryPriority::Normal);
                            if (service->Pool().StateStore().WouldAdmit(acquired.cachedTokenIds.size(), 1, spillPrio, false)) {
                                try {
                                    (void)service->Pool().SpillSessionState(
                                        *boundWorkerIndex, session, acquired.cachedTokenIds,
                                        acquired.cachedImageSpans, std::chrono::milliseconds(10000),
                                        spillPrio, YieldSnapshotTier::Auto);
                                } catch (...) {}
                            }
                        }
                        SetSessionLocked(acquired.commonPrefix > 0 ? acquired.locked : false);
                        if (!hasVisionRequest || visionMetaAllCached) {
                            alignSessionPrefix(acquired.cachedTokens, acquired.commonPrefix, false, budget);
                        } else if (acquired.commonPrefix == 0) {
                            session->Reset(budget);
                            cachedPromptTokens = 0;
                        } else {
                            deferredVisionCached = std::move(acquired);
                        }
                    } else {
                        SetSessionLocked(false);
                        session = acquired.model->CreateSession(budget);
                    }
                    if (session && prepared.cachePrompt && (!hasVisionRequest || visionMetaAllCached) &&
                        !prepared.promptIds.empty() && (!sessionLocked_.load(std::memory_order_acquire) || cachedPromptTokens == 0)) {
                        const auto& spansRef = hasVisionRequest ? requestImageSpans : std::vector<VisionTokenSpan>{};
                        const size_t minWanted = static_cast<size_t>(cachedPromptTokens) + 1;
                        if (auto stateMatch = service->Pool().FindCachedState(
                                *boundWorkerIndex, prepared.promptIds, spansRef, minWanted)) {
                            uint32_t importedLen = 0;
                            if (service->Pool().RestoreSessionState(
                                    *boundWorkerIndex, session, *stateMatch, budget, &importedLen)) {
                                size_t usableLen = static_cast<size_t>(importedLen);
                                if (usableLen > stateMatch->usablePrefix) {
                                    const auto trunc = session->Truncate(
                                        static_cast<uint32_t>(stateMatch->usablePrefix), budget);
                                    usableLen = trunc.contextLength
                                        ? static_cast<size_t>(*trunc.contextLength) : 0;
                                }
                                if (usableLen > prepared.promptIds.size()) {
                                    usableLen = 0;
                                }
                                if (usableLen > 0 && !spansRef.empty()) {
                                    for (const auto& span : spansRef) {
                                        if (usableLen > span.startToken && usableLen < span.endToken) {
                                            const auto trunc = session->Truncate(
                                                static_cast<uint32_t>(span.startToken), budget);
                                            usableLen = trunc.contextLength
                                                ? static_cast<size_t>(*trunc.contextLength) : 0;
                                            break;
                                        }
                                    }
                                }
                                if (usableLen > static_cast<size_t>(cachedPromptTokens)) {
                                    cachedPromptTokens = static_cast<uint64_t>(usableLen);
                                    lcpTokens = stateMatch->usablePrefix;
                                    truncRestored = usableLen;
                                    SetSessionLocked(stateMatch->pinned);
                                    service->Pool().RecordCacheHit(*boundWorkerIndex, cachedPromptTokens);
                                    if (aila::env::read_flag("AILA_STATE_CACHE_DIAG", false) || usableLen >= 256) {
                                        DefaultServerLog().Info("state_cache",
                                            "id=" + identity_.id +
                                            " restored from " +
                                            (stateMatch->fromDisk ? "disk" : "ram") +
                                            " usable_tokens=" + std::to_string(usableLen) +
                                            " entry_id=" + std::to_string(stateMatch->id));
                                    }
                                } else {
                                    (void)session->Reset(budget);
                                    cachedPromptTokens = 0;
                                    lcpTokens = 0;
                                    truncRestored = 0;
                                    service->Pool().NoteStateRestoreFailure();
                                }
                            } else {
                                // Backend import may have reset or partially overwritten the session before
                                // failing; unconditionally reset and drop any prior L1 prefix accounting.
                                try { (void)session->Reset(budget); } catch (...) {}
                                cachedPromptTokens = 0;
                                lcpTokens = 0;
                                truncRestored = 0;
                                SetSessionLocked(false);
                            }
                        }
                    }
                    break;
                } catch (const host::InferenceClientError& error) {
                    const std::optional<size_t> failedIdx = boundWorkerIndex;
                    const bool hadSession = static_cast<bool>(session);
                    if (session) { session->Release(); session.reset(); }
                    if (boundWorkerIndex) {
                        if (error.RemoteCode() == wire::ErrorCode::ResourceLimit && !hadSession) {
                            service->Pool().RollbackWorkerSlot(*boundWorkerIndex);
                        } else {
                            service->Pool().ReleaseWorkerSlot(*boundWorkerIndex);
                        }
                        boundWorkerIndex.reset();
                    }
                    const bool isWorkerFault =
                        error.Code() == host::ClientErrorCode::Closed ||
                        error.RemoteCode() == wire::ErrorCode::RuntimeFault ||
                        error.RemoteCode() == wire::ErrorCode::SchedulerStopped ||
                        error.RemoteCode() == wire::ErrorCode::TransportError;
                    if (isWorkerFault && failedIdx && *failedIdx < skipWorkers.size() &&
                        configSnap->options.WorkerCount() > 1 && !skipWorkers[*failedIdx]) {
                        skipWorkers[*failedIdx] = true;
                        DefaultServerLog().Warn("http",
                            "Failing over id=" + identity_.id + " away from faulted LLM worker[" +
                            std::to_string(*failedIdx) + "]: " + error.what());
                        continue;
                    }
                    if (error.RemoteCode() != wire::ErrorCode::ResourceLimit || Clock::now() >= createDeadline) throw;
                    if (!forceWeakEvict && service->Pool().HasUnlockedCachedSession(failedIdx)) {
                        forceWeakEvict = true;
                        continue;
                    }
                    if (!service->CanPotentiallyAcquireSession(this, failedIdx)) throw;
                    service->Pool().WaitForCapacityRelease(capSeq, std::min(createDeadline, Clock::now() + 25ms));
                }
            }
            if (timedOut_.load() && !cancelled_.load()) throw makeTimeoutError();
            if (!session || !boundWorkerIndex || !Alive()) {
                throw ApiError(503, "request_cancelled", "Request cancelled before submit");
            }
            service->ObserveSession(this, *boundWorkerIndex, session->Info().sessionId, SessionLocked());
            TouchActivity();
            if (hasVisionRequest) {
                bool allImagesAlreadyCached = false;
                if (visionMetaAllCached && !requestImageSpans.empty() &&
                    requestImageSpans.size() == prepared.images.size() && cachedPromptTokens > 0) {
                    allImagesAlreadyCached = true;
                    for (const auto& span : requestImageSpans) {
                        if (span.endToken > cachedPromptTokens) {
                            allImagesAlreadyCached = false;
                            break;
                        }
                    }
                }
                if (allImagesAlreadyCached) {
                    for (auto& img : prepared.images) {
                        img.bytes.clear();
                        img.bytes.shrink_to_fit();
                    }
                    if (prefix_diag_enabled()) {
                        AILA_LOG_WARN("[PfxDiag] vision_fast_path=1 skipped_encode=1 imgs=%zu cached_tokens=%llu prompt_len=%zu",
                            requestImageSpans.size(), static_cast<unsigned long long>(cachedPromptTokens),
                            prepared.promptIds.size());
                    }
                } else {
                    const uint32_t maxInlineBytes = session->MaxInlineVisionBytes();
                    bool useInlineBytes = session->SupportsVisionInlineBytes() && maxInlineBytes > 0;
                    uint64_t totalImageBytes = 0;
                    if (useInlineBytes) {
                        for (const auto& img : prepared.images) {
                            if (img.bytes.empty() || img.bytes.size() > maxInlineBytes ||
                                totalImageBytes > maxInlineBytes - img.bytes.size()) {
                                useInlineBytes = false;
                                break;
                            }
                            totalImageBytes += img.bytes.size();
                        }
                    }
                    wire::VisionEncodeInfo encoded;
                    bool encodedInline = false;
                    if (useInlineBytes) {
                        std::vector<std::byte> packedBytes;
                        packedBytes.reserve(static_cast<size_t>(totalImageBytes));
                        std::vector<uint32_t> byteLengths;
                        byteLengths.reserve(prepared.images.size());
                        for (const auto& img : prepared.images) {
                            const size_t sz = img.bytes.size();
                            const size_t prevSize = packedBytes.size();
                            packedBytes.resize(prevSize + sz);
                            std::memcpy(packedBytes.data() + prevSize, img.bytes.data(), sz);
                            byteLengths.push_back(static_cast<uint32_t>(sz));
                        }
                        const auto encodeBudget = RemainingBudget();
                        try {
                            encoded = session->EncodeVisionBytes(std::move(packedBytes), std::move(byteLengths), encodeBudget);
                            encodedInline = true;
                            for (auto& img : prepared.images) {
                                img.bytes.clear();
                                img.bytes.shrink_to_fit();
                            }
                        } catch (const host::InferenceClientError& e) {
                            // If concurrent traffic temporarily exhausts the ingress byte budget,
                            // fall back transparently to ScopedVisionTempFiles while img.bytes is intact.
                            if (e.Code() != host::ClientErrorCode::ResourceLimit &&
                                e.RemoteCode() != wire::ErrorCode::UnsupportedCapability) {
                                throw;
                            }
                        }
                    }
                    if (!encodedInline) {
                        ScopedVisionTempFiles tempFiles;
                        static std::atomic<uint64_t> sVisionTmpSeq{0};
                        const auto tmpDir = std::filesystem::temp_directory_path();
                        const DWORD pid = GetCurrentProcessId();
                        tempFiles.paths.reserve(prepared.images.size());
                        tempFiles.utf8Paths.reserve(prepared.images.size());
                        for (size_t i = 0; i < prepared.images.size(); ++i) {
                            auto& img = prepared.images[i];
                            const uint64_t seq = ++sVisionTmpSeq;
                            const auto filePath = tmpDir / ("aila_vchat_" + std::to_string(pid) + "_" +
                                                            std::to_string(seq) + img.ext);
                            std::ofstream ofs(filePath, std::ios::binary | std::ios::trunc);
                            if (!ofs.is_open()) {
                                throw ApiError(500, "vision_temp_file_failed", "Could not stage image for vision encoder");
                            }
                            ofs.write(img.bytes.data(), static_cast<std::streamsize>(img.bytes.size()));
                            ofs.close();
                            if (!ofs) {
                                throw ApiError(500, "vision_temp_file_failed", "Could not write staged image for vision encoder");
                            }
                            img.bytes.clear();
                            img.bytes.shrink_to_fit();
                            tempFiles.paths.push_back(filePath);
                            tempFiles.utf8Paths.push_back(filePath.u8string());
                        }
                        const auto encodeBudget = RemainingBudget();
                        encoded = session->EncodeVision(tempFiles.utf8Paths, encodeBudget);
                        tempFiles.Cleanup();
                    }
                    TouchActivity();
                    std::vector<uint32_t> tokenCounts;
                    tokenCounts.reserve(encoded.segments.size());
                    for (const auto& seg : encoded.segments) {
                        tokenCounts.push_back(seg.tokenCount);
                    }
                    service->Pool().RememberVisionTokenCounts(imageHashes, tokenCounts);
                    if (!visionMetaAllCached) {
                        FinalizeVisionChat(prepared, tokenCounts, *tokenizer, configSnap->chat);
                        buildRequestImageSpans();
                        if (deferredVisionCached.cachedTokens > 0) {
                            const size_t maxPrefix = prepared.promptIds.size() > 1 ? prepared.promptIds.size() - 1 : 0;
                            const size_t exactLcp = ComputeMultimodalPrefixLcp(
                                deferredVisionCached.cachedTokenIds, deferredVisionCached.cachedImageSpans,
                                prepared.promptIds, requestImageSpans, maxPrefix);
                            alignSessionPrefix(deferredVisionCached.cachedTokens, exactLcp, true, RemainingBudget());
                        }
                    } else if (tokenCounts != cachedVisionCounts) {
                        throw ApiError(500, "vision_segment_mismatch",
                                       "Re-encoded vision token count diverged from cached vision metadata");
                    }
                    if (timedOut_.load() && !cancelled_.load()) throw makeTimeoutError();
                    if (!Alive()) throw ApiError(503, "request_cancelled", "Request cancelled before vision apply");
                    const auto applyBudget = RemainingBudget();
                    session->ApplyVision(prepared.promptIds, applyBudget);
                    TouchActivity();
                }
            }
            const size_t totalPromptTokens = prepared.promptIds.size();
            keepableSession = configSnap->options.reuseSessions && prepared.cachePrompt &&
                (!hasVisionRequest || requestImageSpans.size() == prepared.images.size());
            if (keepableSession) {
                completedTokens = prepared.promptIds;
                completedTokens.reserve(prepared.promptIds.size() + prepared.options.generation.maxNewTokens);
                completedImageSpans = std::move(requestImageSpans);
            }
            std::string ignoredSummary;
            if (!prepared.ignoredFields.empty()) {
                ignoredSummary = " ignored=[";
                for (size_t i = 0; i < prepared.ignoredFields.size(); ++i) {
                    if (i > 0) ignoredSummary += ",";
                    ignoredSummary += prepared.ignoredFields[i];
                }
                ignoredSummary += "]";
            }
            DefaultServerLog().Info("http",
                "admitted id=" + identity_.id + " method=POST path=" +
                std::string(isTextCompletion_ ? "/v1/completions" : "/v1/chat/completions") +
                " model=" + identity_.model +
                (configSnap->options.WorkerCount() > 1 && boundWorkerIndex
                    ? (" worker=" + std::to_string(*boundWorkerIndex))
                    : std::string{}) +
                " stream=" + (streaming_ ? "true" : "false") +
                " images=" + std::to_string(prepared.images.size()) +
                " prompt_tokens=" + std::to_string(totalPromptTokens) +
                " cached_tokens=" + std::to_string(cachedPromptTokens) +
                " lcp=" + std::to_string(lcpTokens) +
                " trunc_restored=" + std::to_string(truncRestored) + ignoredSummary);
            const uint64_t reportedCachedTokens = pdImportedOnDecode ? 0u : cachedPromptTokens;
            prepared.cachedPromptTokens = reportedCachedTokens;
            output = std::make_unique<ChatOutput>(identity_, prepared, configSnap->chat.maxOutputBytes);
            if (cachedPromptTokens) {
                prepared.promptIds.erase(prepared.promptIds.begin(),
                    prepared.promptIds.begin() + static_cast<size_t>(cachedPromptTokens));
            }
            service->ObserveCache(this, reportedCachedTokens);
            service->ObserveRequestStart(this, totalPromptTokens, reportedCachedTokens,
                prepared.options.generation.maxNewTokens, pdSubmittedAt);
            const auto submitBudget = RemainingBudget();
            request = session->Submit(std::move(prepared.promptIds), prepared.options, submitBudget);
            TouchActivity();
            auto lastWireSentAt = Clock::now();
            if (Alive() && streaming_) {
                SendHeaders();
                if (OfferAll(output->Begin())) {
                    lastWireSentAt = Clock::now();
                }
            }
            while (Alive()) {
                const auto next = request->Read(10ms);
                if (next.status == host::InferenceReadStatus::Timeout) {
                    if (streaming_ && Alive() && Clock::now() - lastWireSentAt >= kSseKeepaliveInterval) {
                        if (!Offer(std::string(kSseKeepaliveFrame))) break;
                        lastWireSentAt = Clock::now();
                    }
                    continue;
                }
                if (next.status == host::InferenceReadStatus::Closed || !next.event) {
                    throw ApiError(502, "incomplete_inference", "Worker closed the request without a terminal event");
                }
                TouchActivity();
                if (next.event->terminal) {
                    generated = next.event->summary.generatedTokens;
                    finishReason = std::string(wire::to_string(next.event->summary.endReason));
                    stopTokenId = next.event->summary.stopTokenId;
                    if (!next.event->summary.message.empty()) {
                        errorReason = next.event->summary.message;
                    }
                    auto summary = next.event->summary;
                    summary.promptTokensProcessed += cachedPromptTokens;
                    auto completion = output->Finish(summary, next.event->localFailure || next.event->deliveryAbandoned);
                    for (const auto& w : completion.warnings) {
                        if (w.rfind("unclosed_thinking=true", 0) == 0) unclosedThinking = true;
                    }
                    if (completion.failed && !completion.errorSummary.empty()) {
                        errorReason = completion.errorSummary;
                    }
                    outcome = completion.failed ? "failed" : "completed";
                    releaseInference();
                    if (streaming_) { if (OfferAll(std::move(completion.sseFrames))) EndStream(); }
                    else SendJson(std::move(completion.json), completion.httpStatus);
                    break;
                }
                if (keepableSession) completedTokens.push_back(next.event->tokenId);
                service->ObserveToken(this);
                auto frames = output->PushToken(DecodeChatToken(*tokenizer, prepared, next.event->tokenId));
                if (streaming_) {
                    if (!frames.empty()) {
                        if (!OfferAll(std::move(frames))) break;
                        lastWireSentAt = Clock::now();
                    } else if (Alive() && Clock::now() - lastWireSentAt >= kSseKeepaliveInterval) {
                        if (!Offer(std::string(kSseKeepaliveFrame))) break;
                        lastWireSentAt = Clock::now();
                    }
                }
                if (output->StopSequenceMatched()) {
                    try {
                        const auto cancelBudget = std::min(RemainingBudget(), std::chrono::milliseconds(5000));
                        (void)request->Cancel(cancelBudget);
                    } catch (...) {}
                    while (Alive()) {
                        const auto tail = request->Read(10ms);
                        if (tail.status == host::InferenceReadStatus::Timeout) {
                            if (streaming_ && Alive() && Clock::now() - lastWireSentAt >= kSseKeepaliveInterval) {
                                if (!Offer(std::string(kSseKeepaliveFrame))) break;
                                lastWireSentAt = Clock::now();
                            }
                            continue;
                        }
                        if (tail.status == host::InferenceReadStatus::Closed || !tail.event) {
                            throw ApiError(502, "incomplete_inference", "Worker closed the request without a terminal event");
                        }
                        TouchActivity();
                        if (tail.event->terminal) {
                            generated = tail.event->summary.generatedTokens;
                            finishReason = "stop";
                            auto summary = tail.event->summary;
                            summary.promptTokensProcessed += cachedPromptTokens;
                            auto completion = output->Finish(summary, tail.event->localFailure || tail.event->deliveryAbandoned);
                            for (const auto& w : completion.warnings) {
                                if (w.rfind("unclosed_thinking=true", 0) == 0) unclosedThinking = true;
                            }
                            if (completion.failed && !completion.errorSummary.empty()) {
                                errorReason = completion.errorSummary;
                            }
                            outcome = completion.failed ? "failed" : "completed";
                            releaseInference();
                            if (streaming_) { if (OfferAll(std::move(completion.sseFrames))) EndStream(); }
                            else SendJson(std::move(completion.json), completion.httpStatus);
                            break;
                        }
                        if (keepableSession) {
                            completedTokens.push_back(tail.event->tokenId);
                        }
                    }
                    break;
                }
            }
            if (timedOut_.load() && !cancelled_.load() && !ioFailed_.load()) {
                throw makeTimeoutError();
            }
        }
    } catch (const ApiError& error) {
        errorReason = error.what();
        try { SendError(error, output.get()); } catch (...) { Cancel("response_failed"); }
    } catch (const MediaWorkerError& error) {
        errorReason = error.what();
        try { SendError(ApiError(error.HttpStatus(), error.Code(), error.what()), output.get()); }
        catch (...) { Cancel("response_failed"); }
    } catch (const host::InferenceClientError& error) {
        errorReason = error.what();
        const bool isReqTimeout = timedOut_.load() ||
            (HasTimeout() && error.Code() == host::ClientErrorCode::Timeout && Clock::now() >= Deadline());
        if (isReqTimeout) {
            MarkTimedOut();
            try {
                SendError(ApiError(504, "request_timeout",
                                   "Request timed out after " + std::to_string(idleTimeout_.count()) +
                                       " ms without inference progress"),
                          output.get());
            } catch (...) { Cancel("request_timeout"); }
        } else {
            try { SendError(ClientError(error), output.get()); } catch (...) { Cancel("response_failed"); }
        }
    } catch (const std::exception& error) {
        errorReason = error.what();
        try { SendError(ApiError(500, "inference_error", std::string(error.what()).substr(0, 1024)), output.get()); }
        catch (...) { Cancel("response_failed"); }
    } catch (...) {
        errorReason = "Unknown request failure";
        try { SendError(ApiError(500, "inference_error", "Unknown request failure"), output.get()); }
        catch (...) { Cancel("response_failed"); }
    }
    releaseInference();
    if (cancelled_.load()) outcome = CancellationReason();
    else if (timedOut_.load()) outcome = "request_timeout";
    else if (ioFailed_.load()) outcome = "failed";
    const auto durationMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - requestStart).count();
    std::ostringstream logLine;
    logLine.imbue(std::locale::classic());
    logLine << "finished id=" << identity_.id
            << " status=" << outcome
            << " finish_reason=" << (finishReason.empty() ? "-" : finishReason);
    if (stopTokenId) {
        logLine << " stop_token_id=" << *stopTokenId;
    }
    logLine << " generated_tokens=" << (generated ? std::to_string(*generated) : "0")
            << " duration_ms=" << durationMs;
    if (generated && durationMs > 0) {
        const double tps = static_cast<double>(*generated) / (static_cast<double>(durationMs) / 1000.0);
        logLine << " tok_per_s=" << std::fixed << std::setprecision(2) << tps;
    }
    if (unclosedThinking) {
        logLine << " unclosed_thinking=true";
    }
    if (!errorReason.empty()) {
        logLine << " error=" << errorReason;
    }
    if (outcome == "completed" && !unclosedThinking) {
        DefaultServerLog().Info("http", logLine.str());
    } else {
        DefaultServerLog().Warn("http", logLine.str());
    }
    if (service) service->Outcome(this, std::move(outcome), generated, finishReason, durationMs);
    JobFinished();
}

// ---------------------------------------------------------------------------
// RequestRunner
// ---------------------------------------------------------------------------

RequestRunner::RequestRunner(ServerOptions options, uint32_t maxNewTokensCeiling)
    : options_(std::move(options)),
      maxNewTokensCeiling_(maxNewTokensCeiling),
      workerPool_(options_.reuseSessions, options_.IsPdMode()),
      runtimeLifecycle_(options_.vramYieldAutoResume),
      controlPool_(2),
      pool_(options_.TotalMaxSessions()),
      mediaPool_(4) {
    if (options_.configFile.empty()) {
        options_.configFile = DefaultConfigPath();
    }
    plannedModalities_.llm = !options_.modelDirectory.empty();
    plannedModalities_.asr = !options_.asrModelDirectory.empty();
    plannedModalities_.align = !options_.alignModelDirectory.empty();
    plannedModalities_.tts = !options_.ttsModelDirectory.empty();
    plannedModalities_.yolo = !options_.yoloModelDirectory.empty();
    chat_.modelId = options_.modelId;
    chat_.maxContextTokens = options_.contextTokens;
    chat_.maxPromptTokens = chat_.maxContextTokens;
    chat_.prefillChunkSize = std::min(options_.prefillChunkSize, chat_.maxPromptTokens);
    chat_.maxBodyBytes = EffectiveMaxBodyBytes(options_.maxBodyBytes, chat_.maxContextTokens);
    chat_.maxNewTokens = EffectiveMaxNewTokens(options_.maxNewTokens, maxNewTokensCeiling_);
    chat_.maxOutputBytes = EffectiveMaxOutputBytes(options_.maxOutputBytes, chat_.maxNewTokens);
    chat_.defaultTemperature = options_.defaultTemperature;
    chat_.defaultTopP = options_.defaultTopP;
    chat_.defaultTopK = options_.defaultTopK;
    chat_.maxVisionImages = wire::kLegacyMaxVisionImages;
    const auto* backendDesc = runtime::FindBackend(options_.backend);
    chat_.family = backendDesc ? backendDesc->family : ModelFamily::Qwen35Hybrid;
    persistentLoaded_ = options_.persistentConfigLoaded;
    if (options_.hasInitialSavedConfig) {
        savedConfig_ = options_.initialSavedConfig;
    } else {
        savedConfig_.immediate = ExtractImmediateConfig(options_);
        savedConfig_.restartRequired = ExtractRestartRequiredConfig(options_);
    }
    restartPending_ = false;
    cachedStreamBufferBytes_.store(options_.streamBufferBytes, std::memory_order_relaxed);
    cachedStreamStallTimeoutMs_.store(options_.streamStallTimeout.count(), std::memory_order_relaxed);
    telemetry_.InitFromOptions(options_);
    InitStateCacheAndLifecycle();
    PublishConfigSnapshotLocked();
}

RequestRunner::~RequestRunner() {
    if (logObserverInstalled_.exchange(false, std::memory_order_acq_rel)) {
        DefaultServerLog().SetObserver({});
    }
    weightPrefetcher_.CancelAndJoin();
    runtimeLifecycle_.MarkStopping();
    controlPool_.Stop();
    workerPool_.StopPdReleaseThread();
    telemetry_.StopTelemetrySampling();
    telemetry_.StopMemorySampling();
    workerPool_.ShutdownAllWorkers(2s);
}

void RequestRunner::SetInitProgress(std::string stage, std::string detail) {
    std::lock_guard<std::mutex> lock(configMutex_);
    initStage_ = std::move(stage);
    initDetail_ = std::move(detail);
}

void RequestRunner::SetInitFailed(std::string detail) {
    std::lock_guard<std::mutex> lock(configMutex_);
    initStage_ = "failed";
    initDetail_ = std::move(detail);
    initFailed_ = true;
}

double RequestRunner::ComputeLiveDecodeTps() const {
    const auto now = Clock::now();
    double liveTps = 0.0;
    std::lock_guard<std::mutex> lock(requestMutex_);
    for (const auto& entry : active_) {
        if (entry.second.record.status == "running" && entry.second.record.hasFirstToken && entry.second.run) {
            const int64_t lastNs = entry.second.run->LastTokenAtNs();
            if (lastNs > 0 && (now - Clock::time_point(Clock::duration(lastNs))) < 2500ms) {
                liveTps += entry.second.run->LiveDecodeTokPerS();
            }
        }
    }
    return liveTps;
}

void RequestRunner::StartTelemetrySampling() {
    if (!logObserverInstalled_.exchange(true, std::memory_order_acq_rel)) {
        std::weak_ptr<RequestRunner> weak = weak_from_this();
        DefaultServerLog().SetObserver([weak](const ServerLogEntry& entry) {
            if (auto self = weak.lock()) {
                self->telemetry_.ObserveLogLine(entry);
            }
        });
    }
    telemetry_.StartTelemetrySampling(
        [this] { return ComputeLiveDecodeTps(); },
        [this] { return workerPool_.SnapshotLogSources(); },
        false);
}

void RequestRunner::StartMemorySampling() {
    std::chrono::milliseconds interval{0};
    uint64_t expectedDevLimit = 0;
    uint64_t expectedPinnedLimit = 0;
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        interval = options_.memorySampleInterval;
        expectedDevLimit = options_.maxDeviceBytes;
        expectedPinnedLimit = options_.maxPinnedHostBytes;
    }
    if (interval == 0ms || workerPool_.WorkerCount() == 0) return;
    telemetry_.StartMemorySampling(
        interval, expectedDevLimit, expectedPinnedLimit,
        [this] { return workerPool_.SnapshotClients(); },
        [this](const std::vector<WorkerMemorySampleResult>& perWorker) {
            std::vector<std::string> warnings;
            workerPool_.ApplyMemorySamples(perWorker, warnings);
            for (const auto& msg : warnings) {
                DefaultServerLog().Warn("worker:llm", msg);
            }
        });
}

void RequestRunner::StopMemorySampling() {
    telemetry_.StopMemorySampling();
}

void RequestRunner::PublishLlmWorkers(std::vector<LlmWorkerInstance> loadedWorkers,
                                      std::shared_ptr<const Tokenizer> loadedTokenizer,
                                      uint32_t newCeiling) {
    uint32_t defaultCtx = 0;
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        defaultCtx = options_.contextTokens;
    }
    const auto summary = workerPool_.SetWorkers(std::move(loadedWorkers), defaultCtx);
    std::lock_guard<std::mutex> lock(configMutex_);
    tokenizer_ = std::move(loadedTokenizer);
    chat_.maxContextTokens = summary.hasContext ? summary.minContext : options_.contextTokens;
    chat_.maxPromptTokens = chat_.maxContextTokens;
    chat_.prefillChunkSize = std::min(options_.prefillChunkSize, chat_.maxPromptTokens);
    chat_.allowVision = summary.hasVision;
    chat_.maxVisionImages = summary.maxVisionImages;
    if (tokenizer_) {
        const std::string& tpl = !tokenizer_->chat_template().empty()
            ? tokenizer_->chat_template()
            : (chat_.family == ModelFamily::MistralLarge5
                   ? chat::mistral_tekken_v15_chat_template()
                   : std::string());
        chat_.reasoningEffort = chat::inspect_reasoning_effort_capabilities(tpl);
    } else {
        chat_.reasoningEffort = chat::ReasoningEffortCapabilities{};
    }
    maxNewTokensCeiling_ = std::max<uint32_t>(1, newCeiling);
    if (options_.maxNewTokens > 0 && options_.maxNewTokens > maxNewTokensCeiling_) {
        options_.maxNewTokens = maxNewTokensCeiling_;
    }
    chat_.maxNewTokens = EffectiveMaxNewTokens(options_.maxNewTokens, maxNewTokensCeiling_);
    chat_.maxBodyBytes = EffectiveMaxBodyBytes(options_.maxBodyBytes, chat_.maxContextTokens);
    chat_.maxOutputBytes = EffectiveMaxOutputBytes(options_.maxOutputBytes, chat_.maxNewTokens);
    PublishConfigSnapshotLocked();
}

void RequestRunner::PublishDiffusionWorker(std::shared_ptr<MediaWorkerClient> worker,
                                           bool visionEnabled,
                                           uint32_t maxSeq) {
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        diffusionWorker_ = std::move(worker);
        chat_.maxContextTokens = maxSeq;
        chat_.maxPromptTokens = maxSeq;
        chat_.allowVision = visionEnabled;
        chat_.maxVisionImages = wire::kLegacyMaxVisionImages;
        maxNewTokensCeiling_ = maxSeq > 1 ? std::min<uint32_t>(maxNewTokensCeiling_, maxSeq - 1) : 1;
        if (options_.maxNewTokens > 0 && options_.maxNewTokens > maxNewTokensCeiling_) {
            options_.maxNewTokens = maxNewTokensCeiling_;
        }
        chat_.maxNewTokens = EffectiveMaxNewTokens(options_.maxNewTokens, maxNewTokensCeiling_);
        chat_.maxBodyBytes = EffectiveMaxBodyBytes(options_.maxBodyBytes, chat_.maxContextTokens);
        chat_.maxOutputBytes = EffectiveMaxOutputBytes(options_.maxOutputBytes, chat_.maxNewTokens);
        PublishConfigSnapshotLocked();
    }
    workerPool_.ClearVisionTokenCountCache();
}

void RequestRunner::PublishMediaWorker(const std::string& modality, std::shared_ptr<MediaWorkerClient> worker) {
    std::lock_guard<std::mutex> lock(configMutex_);
    if (modality == "asr") asrWorker_ = std::move(worker);
    else if (modality == "align") alignWorker_ = std::move(worker);
    else if (modality == "tts") ttsWorker_ = std::move(worker);
    else if (modality == "yolo") yoloWorker_ = std::move(worker);
}

bool RequestRunner::LaunchWorkersForScope(YieldScope scope,
                                          std::atomic<bool>& cancelFlag,
                                          std::atomic<bool>* secondaryCancel,
                                          bool updateInitProgress,
                                          std::string& errOut) {
    auto isCancelled = [&]() -> bool {
        return cancelFlag.load() || (secondaryCancel && secondaryCancel->load());
    };
    const auto configSnap = SnapshotConfig();
    const ServerOptions& options = configSnap->options;
    int mediaLogLevel = 1;
    std::string llmCapability;
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        mediaLogLevel = bootstrapMediaLogLevel_;
        llmCapability = bootstrapLlmCapability_;
    }
    const bool wantLlm = (scope == YieldScope::All || scope == YieldScope::Llm);
    const bool wantMedia = (scope == YieldScope::All || scope == YieldScope::Media);
    const bool hasLlm = wantLlm && !options.modelDirectory.empty();
    const auto* backendDesc = runtime::FindBackend(options.backend);
    const bool isDiffusionLlm = hasLlm && backendDesc != nullptr &&
        backendDesc->family == ModelFamily::DiffusionGemma;

    std::vector<LlmWorkerInstance> loadedWorkers;
    std::shared_ptr<MediaWorkerClient> loadedDiffusion;
    std::shared_ptr<MediaWorkerClient> loadedAsr;
    std::shared_ptr<MediaWorkerClient> loadedAlign;
    std::shared_ptr<MediaWorkerClient> loadedTts;
    std::shared_ptr<MediaWorkerClient> loadedYolo;
    auto cleanupPartial = [&] {
        for (auto& w : loadedWorkers) {
            w.workerTelemetry.reset();
            if (w.client) {
                try { w.client->Shutdown(5s); } catch (...) {}
            }
            w.workerLog.reset();
        }
        if (loadedDiffusion) loadedDiffusion->Shutdown();
        if (loadedAsr) loadedAsr->Shutdown();
        if (loadedAlign) loadedAlign->Shutdown();
        if (loadedTts) loadedTts->Shutdown();
        if (loadedYolo) loadedYolo->Shutdown();
    };
    auto setStage = [&](const std::string& st, const std::string& detail = {}) {
        if (updateInitProgress) SetInitProgress(st, detail);
    };
    try {
        if (isCancelled()) {
            errOut = "Cancelled before launch";
            return false;
        }

        if (hasLlm && isDiffusionLlm) {
            setStage("loading_llm", options.modelDirectory.u8string());
            const uint32_t dgMaxSeq = std::min<uint32_t>(options.contextTokens, 2048);
            DefaultServerLog().Info("worker:llm",
                "Starting DiffusionGemma worker model=" + options.modelDirectory.u8string() +
                " max_seq=" + std::to_string(dgMaxSeq) +
                " warmup=" + (options.warmup ? "on" : "off"));
            const auto loadStart = Clock::now();
            loadedDiffusion = std::make_shared<MediaWorkerClient>(
                "diffusion_gemma", options.workerExecutable, options.modelDirectory,
                options.expectedBuildId, static_cast<int>(dgMaxSeq), DefaultServerLog());
            {
                std::vector<runtime::EnvironmentDelta> launchDeltas;
                AppendDeviceSelectorDelta(launchDeltas, options.llmDeviceSelector);
                AppendDFlash2ScrubDeltas(launchDeltas);
                loadedDiffusion->Start(mediaLogLevel, launchDeltas);
            }
            const auto loadMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - loadStart).count();
            const auto releaseEnv = ReadProcessEnvUtf8("AILA_DG_RELEASE_VISION");
            const bool releaseVision = releaseEnv && (*releaseEnv == "1" || *releaseEnv == "true" || *releaseEnv == "TRUE");
            const bool visionEnabled = !releaseVision;
            DefaultServerLog().Info("worker:llm",
                "DiffusionGemma worker ready in " + std::to_string(loadMs) + " ms (max_seq=" +
                std::to_string(dgMaxSeq) + ", vision=" + (visionEnabled ? "on" : "off") + ")");
            PublishDiffusionWorker(std::move(loadedDiffusion), visionEnabled, dgMaxSeq);
        } else if (hasLlm) {
            setStage("loading_llm", options.modelDirectory.u8string());
            auto loadedTokenizer = std::make_shared<Tokenizer>();
            if (!loadedTokenizer->load(options.modelDirectory.u8string())) {
                throw std::runtime_error("Could not load the model tokenizer");
            }
            if (isCancelled()) {
                errOut = "Cancelled during tokenizer load";
                return false;
            }

            host::InferenceClientOptions clientOptions;
            clientOptions.limits.maxActiveRequests = options.maxSessions;
            clientOptions.limits.maxSessions = options.SessionCapacity();
            clientOptions.limits.maxPromptTokens = options.contextTokens;
            clientOptions.limits.maxAttachmentBytes = std::max(clientOptions.limits.maxAttachmentBytes,
                options.contextTokens * uint32_t{sizeof(int32_t)});
            const uint32_t negotiatedMaxGenerated = options.contextTokens > 1
                ? std::min<uint32_t>(wire::kExtendedMaxGeneratedTokensV2, options.contextTokens - 1)
                : 1;
            clientOptions.limits.maxGeneratedTokens = negotiatedMaxGenerated;
            clientOptions.limits.maxPrefillChunkSize = std::min(options.prefillChunkSize, options.contextTokens);
            clientOptions.stateCacheDir = workerPool_.StateCacheConfigSnapshot().diskDir;
            clientOptions.limits.maxOutstandingTokens = std::max(clientOptions.limits.maxOutstandingTokens,
                uint64_t(options.maxSessions) * (options.contextTokens + negotiatedMaxGenerated));
            if (options.contextTokens > wire::hard_limits().maxPromptTokens) {
                clientOptions.limits.maxIngressBytes = wire::kExtendedMaxIngressBytes;
            }
            clientOptions.maxDecodeBatchSize = options.maxDecodeBatchSize;
            clientOptions.handshakeTimeout = 10s;
            clientOptions.commandTimeout = 120s;
            clientOptions.shutdownTimeout = 30s;
            if (std::find(clientOptions.requiredCapabilities.begin(), clientOptions.requiredCapabilities.end(), llmCapability) ==
                clientOptions.requiredCapabilities.end()) {
                clientOptions.requiredCapabilities.emplace_back(llmCapability);
            }
            clientOptions.requiredCapabilities.emplace_back("allocation_limits_v1");
            if (options.reuseSessions) clientOptions.requiredCapabilities.emplace_back("session_context_v1");
            if (options.backend == "qwen35_nf4" || options.backend == "qwen35_bf16") {
                clientOptions.requiredCapabilities.emplace_back("vision_chat_v1");
            }
            if (options.backend == "qwen35_nf4" || options.backend == "qwen35_bf16" ||
                options.backend == "muse_glimmer_mlx4" || options.backend == "muse_glimmer_nf4") {
                clientOptions.limits.maxAttachmentBytes = std::max(
                    clientOptions.limits.maxAttachmentBytes, wire::kExtendedMaxAttachmentBytes);
                clientOptions.limits.maxIngressBytes = std::max(
                    clientOptions.limits.maxIngressBytes, wire::kExtendedMaxIngressBytes);
            }
            if (options.memorySampleInterval != 0ms) clientOptions.requiredCapabilities.emplace_back("runtime_memory_v1");

            struct PlannedWorker {
                WorkerRole role = WorkerRole::Unified;
                std::string selector;
                std::string logSource;
                std::string diagSuffix;
                uint32_t maxSessions = 4;
                uint32_t sessionCapacity = 4;
                uint32_t maxDecodeBatchSize = 1;
                uint32_t prefillChunkSize = 512;
            };
            std::vector<PlannedWorker> plannedWorkers;
            if (options.IsPdMode()) {
                auto addCap = [&](const char* cap) {
                    if (std::find(clientOptions.requiredCapabilities.begin(),
                                  clientOptions.requiredCapabilities.end(), cap) ==
                        clientOptions.requiredCapabilities.end()) {
                        clientOptions.requiredCapabilities.emplace_back(cap);
                    }
                };
                addCap("session_state_transfer_v1");
                addCap("prefill_only_v1");
                addCap("session_context_v1");

                const uint32_t pChunk = std::min<uint32_t>(
                    std::max<uint32_t>(options.prefillChunkSize, 2048u), options.contextTokens);
                const uint32_t dChunk = std::min<uint32_t>(options.prefillChunkSize, options.contextTokens);
                for (size_t pi = 0; pi < options.pdPrefillDeviceSelectors.size(); ++pi) {
                    plannedWorkers.push_back({
                        WorkerRole::Prefill,
                        options.pdPrefillDeviceSelectors[pi],
                        "worker:prefill:" + std::to_string(pi),
                        ".pd_p" + std::to_string(pi),
                        options.pdPrefillSessions,
                        options.pdPrefillSessions,
                        1u,
                        pChunk
                    });
                }
                for (size_t di = 0; di < options.pdDecodeDeviceSelectors.size(); ++di) {
                    plannedWorkers.push_back({
                        WorkerRole::Decode,
                        options.pdDecodeDeviceSelectors[di],
                        "worker:decode:" + std::to_string(di),
                        ".pd_d" + std::to_string(di),
                        options.maxSessions,
                        options.SessionCapacity(),
                        options.maxDecodeBatchSize,
                        dChunk
                    });
                }
            } else if (!options.dpDeviceSelectors.empty()) {
                const uint32_t chunk = std::min<uint32_t>(options.prefillChunkSize, options.contextTokens);
                for (size_t wi = 0; wi < options.dpDeviceSelectors.size(); ++wi) {
                    plannedWorkers.push_back({
                        WorkerRole::Unified,
                        options.dpDeviceSelectors[wi],
                        "worker:llm:" + std::to_string(wi),
                        ".dp" + std::to_string(wi),
                        options.maxSessions,
                        options.SessionCapacity(),
                        options.maxDecodeBatchSize,
                        chunk
                    });
                }
            } else {
                const uint32_t chunk = std::min<uint32_t>(options.prefillChunkSize, options.contextTokens);
                plannedWorkers.push_back({
                    WorkerRole::Unified,
                    options.llmDeviceSelector,
                    "worker:llm",
                    {},
                    options.maxSessions,
                    options.SessionCapacity(),
                    options.maxDecodeBatchSize,
                    chunk
                });
            }
            const size_t numWorkers = plannedWorkers.size();
            loadedWorkers.resize(numWorkers);
            std::vector<std::optional<std::pair<int, int>>> workerCpuSlices(numWorkers);
            const bool multiGpuCpuPartitionCandidate =
                numWorkers > 1 && (options.IsPdMode() || !options.dpDeviceSelectors.empty());
            if (multiGpuCpuPartitionCandidate) {
                const bool cpuPartitionExplicit =
                    options.env.find("AILA_CPU_CORE_BASE") != options.env.end() ||
                    options.env.find("AILA_CPU_CORE_COUNT") != options.env.end() ||
                    ReadProcessEnvUtf8("AILA_CPU_CORE_BASE").has_value() ||
                    ReadProcessEnvUtf8("AILA_CPU_CORE_COUNT").has_value() ||
                    options.env.find("AILA_Q4E_CPU_CORE_BASE") != options.env.end() ||
                    options.env.find("AILA_Q4E_CPU_CORE_COUNT") != options.env.end() ||
                    ReadProcessEnvUtf8("AILA_Q4E_CPU_CORE_BASE").has_value() ||
                    ReadProcessEnvUtf8("AILA_Q4E_CPU_CORE_COUNT").has_value();
                if (!cpuPartitionExplicit) {
                    const int physCores = QueryHostPhysicalCoreCount();
                    if (physCores >= static_cast<int>(numWorkers) * 4) {
                        for (size_t wi = 0; wi < numWorkers; ++wi) {
                            const int base = static_cast<int>((wi * static_cast<size_t>(physCores)) / numWorkers);
                            const int end = static_cast<int>(((wi + 1) * static_cast<size_t>(physCores)) / numWorkers);
                            if (end - base >= 4) {
                                workerCpuSlices[wi] = std::make_pair(base, end - base);
                            }
                        }
                    }
                }
            }
            if (numWorkers >= 2) {
                uint64_t totalRamBytes = 0;
#ifdef _WIN32
                MEMORYSTATUSEX mem{};
                mem.dwLength = sizeof(mem);
                if (GlobalMemoryStatusEx(&mem)) {
                    totalRamBytes = static_cast<uint64_t>(mem.ullTotalPhys);
                }
#else
                std::ifstream meminfo("/proc/meminfo");
                std::string line;
                while (std::getline(meminfo, line)) {
                    if (line.rfind("MemTotal:", 0) == 0) {
                        std::istringstream iss(line.substr(9));
                        uint64_t kb = 0;
                        if (iss >> kb) totalRamBytes = kb * 1024ull;
                        break;
                    }
                }
#endif
                const bool pleHostRam = aila::env::read_flag("AILA_Q4E_PLE_HOST_RAM", false);
                const char* mgModeName = options.IsPdMode() ? "pd" : "dp";
                for (const auto& w : aila::multigpu::EvaluateHostRamForMultiGpu(
                         aila::config::ApplyHostRamBudgetBytes(totalRamBytes), numWorkers, pleHostRam, mgModeName)) {
                    DefaultServerLog().Warn("server", w);
                }
            }

            const auto loadStart = Clock::now();
            std::vector<std::exception_ptr> workerErrors(numWorkers);
            auto startOneWorker = [&](size_t wi) {
                try {
                    const auto& pw = plannedWorkers[wi];
                    host::InferenceClientOptions wClientOpts = clientOptions;
                    wClientOpts.limits.maxActiveRequests = pw.maxSessions;
                    wClientOpts.limits.maxSessions = pw.sessionCapacity;
                    wClientOpts.limits.maxPrefillChunkSize = pw.prefillChunkSize;
                    wClientOpts.limits.maxOutstandingTokens = std::max(
                        wClientOpts.limits.maxOutstandingTokens,
                        uint64_t(pw.maxSessions) * (options.contextTokens + negotiatedMaxGenerated));
                    wClientOpts.maxDecodeBatchSize = pw.maxDecodeBatchSize;
                    if (workerCpuSlices[wi]) {
                        wClientOpts.environmentDeltas.push_back(host::EnvironmentDelta::Set(
                            "AILA_CPU_CORE_BASE", std::to_string(workerCpuSlices[wi]->first)));
                        wClientOpts.environmentDeltas.push_back(host::EnvironmentDelta::Set(
                            "AILA_CPU_CORE_COUNT", std::to_string(workerCpuSlices[wi]->second)));
                    }
                    if (options.IsPdMode() && pw.role == WorkerRole::Prefill) {
                        const int defaultPrewarmDecode = options.reuseSessions
                            ? std::min<int>(4, std::max<int>(1, static_cast<int>(pw.sessionCapacity)))
                            : 0;
                        const int prewarmDecode = std::max(0, aila::env::read_int(
                            "AILA_PD_PREWARM_DECODE_SESSIONS", defaultPrewarmDecode));
                        wClientOpts.environmentDeltas.push_back(host::EnvironmentDelta::Set(
                            "AILA_PD_PREWARM_SHM_POOL", prewarmDecode > 0 ? "1" : "0"));
                        wClientOpts.environmentDeltas.push_back(host::EnvironmentDelta::Set(
                            "AILA_PD_PREWARM_DECODE_SESSIONS", std::to_string(prewarmDecode)));
                    }

                    host::InferenceModelOptions wModelOpts;
                    wModelOpts.maxSequenceLength = options.contextTokens;
                    wModelOpts.maxSessions = pw.sessionCapacity;
                    wModelOpts.kvType = options.kvType;
                    wModelOpts.allocationLimits = wire::AllocationLimits{
                        options.maxDeviceBytes, options.maxPinnedHostBytes, options.maxSessionHostBytes};

                    DefaultServerLog().Info(pw.logSource,
                        "Starting LLM worker (" + std::string(WorkerRoleName(pw.role)) + "): " +
                        options.workerExecutable.u8string() +
                        (pw.selector.empty() ? std::string{} : " device_selector=" + pw.selector) +
                        " sessions=" + std::to_string(pw.maxSessions) +
                        " prefill_chunk=" + std::to_string(pw.prefillChunkSize));
                    std::shared_ptr<host::InferenceClient> wClient;
                    {
                        AppendDeviceSelectorDelta(wClientOpts.environmentDeltas, pw.selector);
                        if (options.IsPdMode()) {
                            AppendProcessEnvDelta(wClientOpts.environmentDeltas, "AILA_MULTIGPU_MODE", "pd");
                        } else if (!options.dpDeviceSelectors.empty()) {
                            AppendProcessEnvDelta(wClientOpts.environmentDeltas, "AILA_MULTIGPU_MODE", "dp");
                        }
                        if (pw.role == WorkerRole::Prefill) {
                            AppendPdPrefillDeltas(wClientOpts.environmentDeltas);
                        }
                        wClient = host::InferenceClient::Start(
                            options.workerExecutable.parent_path(), options.workerExecutable,
                            options.expectedBuildId, wClientOpts);
                    }
                    auto wLog = std::make_unique<WorkerLogCapture>(wClient, pw.logSource, pw.diagSuffix);
                    std::weak_ptr<RequestRunner> weakRunner = weak_from_this();
                    auto wTelemetry = std::make_unique<WorkerTelemetryCapture>(
                        wClient, pw.logSource,
                        [weakRunner](const std::string& src, const wire::EngineTelemetryEvent& ev) {
                            if (auto self = weakRunner.lock()) {
                                self->telemetry_.ObserveTelemetryEvent(src, ev);
                            }
                        });
                    loadedWorkers[wi].index = wi;
                    loadedWorkers[wi].role = pw.role;
                    loadedWorkers[wi].maxSessions = pw.maxSessions;
                    loadedWorkers[wi].sessionCapacity = pw.sessionCapacity;
                    loadedWorkers[wi].prefillChunkSize = pw.prefillChunkSize;
                    loadedWorkers[wi].deviceSelector = pw.selector;
                    loadedWorkers[wi].logSource = pw.logSource;
                    loadedWorkers[wi].client = wClient;
                    loadedWorkers[wi].workerLog = std::move(wLog);
                    loadedWorkers[wi].workerTelemetry = std::move(wTelemetry);

                    DefaultServerLog().Info(pw.logSource,
                        "Loading LLM model backend=" + options.backend + " kv_type=" + options.kvType +
                        " path=" + options.modelDirectory.u8string() + " warmup=" + (options.warmup ? "on" : "off"));

                    std::shared_ptr<host::InferenceModel> wModel;
                    if (options.backend == "qwen3_nf4") wModel = wClient->LoadQwen3(options.modelDirectory.u8string(), wModelOpts, 10min);
                    else if (options.backend == "qwen3_bf16") wModel = wClient->LoadQwen3Bf16(options.modelDirectory.u8string(), wModelOpts, 10min);
                    else if (options.backend == "qwen35_nf4") wModel = wClient->LoadQwen35(options.modelDirectory.u8string(), wModelOpts, 10min);
                    else if (options.backend == "qwen35_bf16") wModel = wClient->LoadQwen35Bf16(options.modelDirectory.u8string(), wModelOpts, 10min);
                    else if (options.backend == "qwen4exp_nf4") wModel = wClient->LoadQwen4Exp(options.modelDirectory.u8string(), wModelOpts, 10min);
                    else if (options.backend == "muse_glimmer_mlx4") wModel = wClient->LoadMuseGlimmer(options.modelDirectory.u8string(), wModelOpts, 10min);
                    else if (options.backend == "muse_glimmer_nf4") wModel = wClient->LoadMuseGlimmerNf4(options.modelDirectory.u8string(), wModelOpts, 10min);
                    else if (options.backend == "mistral_large5_mxfp4") wModel = wClient->LoadMistralLarge5(options.modelDirectory.u8string(), wModelOpts, 10min);
                    else if (options.backend == "dory2_bf16") wModel = wClient->LoadDory2Bf16(options.modelDirectory.u8string(), wModelOpts, 10min);
                    else if (options.backend == "dory2_mlx") wModel = wClient->LoadDory2Mlx(options.modelDirectory.u8string(), wModelOpts, 10min);
                    else throw std::invalid_argument("Unsupported server model backend: " + options.backend);

                    if (wModel->Info().telemetry) {
                        telemetry_.ObserveModelTelemetry(pw.logSource, *wModel->Info().telemetry);
                    }
                    if (loadedTokenizer->vocab_size() <= 0 ||
                        static_cast<uint32_t>(loadedTokenizer->vocab_size()) > wModel->Info().vocabSize) {
                        throw std::runtime_error("Tokenizer vocabulary does not fit the loaded model");
                    }
                    if (options.IsPdMode() && options.reuseSessions) {
                        const int defaultPrewarmDecode = std::min<int>(4, std::max<int>(1, static_cast<int>(pw.sessionCapacity)));
                        const int prewarmDecode = std::max(0, aila::env::read_int("AILA_PD_PREWARM_DECODE_SESSIONS", defaultPrewarmDecode));
                        size_t prewarmCount = 0;
                        if (pw.role == WorkerRole::Decode) {
                            prewarmCount = std::min<size_t>(static_cast<size_t>(prewarmDecode), pw.sessionCapacity);
                        } else if (pw.role == WorkerRole::Prefill && prewarmDecode > 0 && pw.sessionCapacity > 0) {
                            prewarmCount = 1u;
                        }
                        if (prewarmCount > 0) {
                            const auto preT0 = Clock::now();
                            size_t created = 0;
                            try {
                                for (size_t si = 0; si < prewarmCount; ++si) {
                                    auto preSess = wModel->CreateSession(30s);
                                    CachedSession idle{};
                                    idle.session = std::move(preSess);
                                    loadedWorkers[wi].cachedSessions.push_back(std::move(idle));
                                    ++created;
                                }
                                const auto preMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - preT0).count();
                                DefaultServerLog().Info(pw.logSource,
                                    "[PD] Pre-created " + std::to_string(created) + " idle session(s) in " +
                                    std::to_string(preMs) + " ms");
                            } catch (const std::exception& preErr) {
                                DefaultServerLog().Warn(pw.logSource,
                                    "[PD] Pre-create idle session stopped after " + std::to_string(created) +
                                    "/" + std::to_string(prewarmCount) + ": " + preErr.what());
                            }
                        }
                    } else if (options.IsPipelineMode() && options.reuseSessions) {
                        const int defaultPrewarm = std::min<int>(4, static_cast<int>(pw.sessionCapacity));
                        const int prewarmSessions = std::max(0, aila::env::read_int_raw("AILA_PP_PREWARM_SESSIONS", defaultPrewarm));
                        size_t prewarmCount = 0;
                        if (pw.sessionCapacity > 0) {
                            prewarmCount = std::min<size_t>(static_cast<size_t>(prewarmSessions), pw.sessionCapacity);
                        }
                        if (prewarmCount > 0) {
                            const auto preT0 = Clock::now();
                            size_t created = 0;
                            try {
                                for (size_t si = 0; si < prewarmCount; ++si) {
                                    auto preSess = wModel->CreateSession(30s);
                                    CachedSession idle{};
                                    idle.session = std::move(preSess);
                                    loadedWorkers[wi].cachedSessions.push_back(std::move(idle));
                                    ++created;
                                }
                                const auto preMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - preT0).count();
                                DefaultServerLog().Info(pw.logSource,
                                    "[PP] Pre-created " + std::to_string(created) +
                                    " idle session(s) in " + std::to_string(preMs) + " ms");
                            } catch (const std::exception& preErr) {
                                DefaultServerLog().Warn(pw.logSource,
                                    "[PP] Pre-create idle session stopped after " + std::to_string(created) +
                                    "/" + std::to_string(prewarmCount) + ": " + preErr.what());
                            }
                        }
                    }
                    loadedWorkers[wi].model = std::move(wModel);
                } catch (...) {
                    workerErrors[wi] = std::current_exception();
                }
            };

            const bool parallelLoad = numWorkers > 1 && aila::env::read_flag("AILA_DP_PARALLEL_LOAD", false);
            if (!parallelLoad) {
                for (size_t wi = 0; wi < numWorkers; ++wi) {
                    if (isCancelled()) break;
                    if (numWorkers > 1) {
                        setStage("loading_llm",
                            "worker " + std::to_string(wi + 1) + "/" + std::to_string(numWorkers) +
                            " (" + std::string(WorkerRoleName(plannedWorkers[wi].role)) + " " + plannedWorkers[wi].selector + ")");
                    }
                    startOneWorker(wi);
                    if (workerErrors[wi]) break;
                }
            } else {
                std::vector<std::thread> loaders;
                loaders.reserve(numWorkers);
                for (size_t wi = 0; wi < numWorkers; ++wi) {
                    loaders.emplace_back(startOneWorker, wi);
                }
                for (auto& t : loaders) {
                    if (t.joinable()) t.join();
                }
            }
            for (size_t wi = 0; wi < numWorkers; ++wi) {
                if (workerErrors[wi]) std::rethrow_exception(workerErrors[wi]);
            }
            if (isCancelled()) {
                for (auto& w : loadedWorkers) {
                    if (w.workerTelemetry) w.workerTelemetry->Stop();
                    if (w.model) w.model->Release();
                    if (w.client) {
                        try { w.client->Shutdown(2s); } catch (...) {}
                    }
                    w.workerLog.reset();
                }
                errOut = "Cancelled during worker load";
                return false;
            }

            uint32_t minMaxSeq = options.contextTokens;
            for (size_t wi = 0; wi < numWorkers; ++wi) {
                const uint32_t wSeq = loadedWorkers[wi].model->Info().maxSequenceLength;
                minMaxSeq = (wi == 0) ? wSeq : std::min(minMaxSeq, wSeq);
            }
            const uint32_t newCeiling = minMaxSeq > 1
                ? std::min<uint32_t>(negotiatedMaxGenerated, minMaxSeq - 1)
                : 1;
            const auto loadMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - loadStart).count();
            DefaultServerLog().Info("worker:llm",
                "LLM model ready in " + std::to_string(loadMs) + " ms (workers=" + std::to_string(numWorkers) +
                ", epoch=" + loadedWorkers.front().client->Snapshot().epoch +
                ", max_seq=" + std::to_string(minMaxSeq) + ")");
            PublishLlmWorkers(std::move(loadedWorkers), std::move(loadedTokenizer), newCeiling);
        }

        auto startMediaWorker = [&](std::shared_ptr<MediaWorkerClient>& holder,
                                    const std::string& modality,
                                    const std::filesystem::path& modelDir,
                                    int maxSeq) {
            if (!wantMedia || modelDir.empty() || isCancelled()) return;
            setStage("loading_" + modality, modelDir.u8string());
            DefaultServerLog().Info("worker:" + modality,
                "Starting " + modality + " worker model=" + modelDir.u8string() +
                " max_seq=" + std::to_string(maxSeq) +
                (options.mediaDeviceSelector.empty() ? std::string{} : " device_selector=" + options.mediaDeviceSelector));
            const auto t0 = Clock::now();
            holder = std::make_shared<MediaWorkerClient>(
                modality, options.workerExecutable, modelDir, options.expectedBuildId,
                maxSeq, DefaultServerLog());
            {
                std::vector<runtime::EnvironmentDelta> launchDeltas;
                AppendDeviceSelectorDelta(launchDeltas, options.mediaDeviceSelector);
                AppendDFlash2ScrubDeltas(launchDeltas);
                holder->Start(mediaLogLevel, launchDeltas);
            }
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
            DefaultServerLog().Info("worker:" + modality,
                modality + " worker ready in " + std::to_string(ms) + " ms");
            PublishMediaWorker(modality, std::move(holder));
        };

        startMediaWorker(loadedAsr, "asr", options.asrModelDirectory, static_cast<int>(options.asrMaxSeq));
        startMediaWorker(loadedAlign, "align", options.alignModelDirectory, static_cast<int>(options.alignMaxSeq));
        startMediaWorker(loadedTts, "tts", options.ttsModelDirectory, static_cast<int>(options.ttsMaxSeq));
        startMediaWorker(loadedYolo, "yolo", options.yoloModelDirectory, 1);

        if (isCancelled()) {
            cleanupPartial();
            errOut = "Cancelled after media launch";
            return false;
        }

        // Capture L0 LUIDs while workers are freshly alive for accurate VRAM preflight while suspended.
        {
            const auto luids = telemetry_.BuildEffectiveL0LuidOrder(workerPool_.SnapshotLogSources());
            if (!luids.empty()) {
                std::lock_guard<std::mutex> lock(configMutex_);
                lastKnownL0Luids_ = luids;
            }
        }
        StartMemorySampling();
        return true;
    } catch (const std::exception& error) {
        cleanupPartial();
        errOut = error.what();
        return false;
    } catch (...) {
        cleanupPartial();
        errOut = "Unknown worker launch error";
        return false;
    }
}

bool RequestRunner::ShutdownWorkersForScope(YieldScope scope,
                                            std::chrono::milliseconds timeout,
                                            std::string& errOut) {
    // Remember L0 LUIDs before tearing down workers so VRAM preflight monitors the exact GPUs.
    {
        const auto luids = telemetry_.BuildEffectiveL0LuidOrder(workerPool_.SnapshotLogSources());
        if (!luids.empty()) {
            std::lock_guard<std::mutex> lock(configMutex_);
            lastKnownL0Luids_ = luids;
        }
    }
    const bool stopLlm = (scope == YieldScope::All || scope == YieldScope::Llm);
    const bool stopMedia = (scope == YieldScope::All || scope == YieldScope::Media);

    bool ok = true;
    if (stopLlm) {
        telemetry_.StopMemorySampling();
        if (!workerPool_.SuspendAllWorkers(timeout)) {
            ok = false;
            errOut = "One or more LLM workers did not exit cleanly";
        }
        std::shared_ptr<MediaWorkerClient> diff;
        {
            std::lock_guard<std::mutex> lock(configMutex_);
            diff = std::move(diffusionWorker_);
        }
        if (diff) {
            try { diff->Shutdown(); } catch (...) {}
        }
    }
    if (stopMedia) {
        std::shared_ptr<MediaWorkerClient> asr, align, tts, yolo;
        {
            std::lock_guard<std::mutex> lock(configMutex_);
            asr = std::move(asrWorker_);
            align = std::move(alignWorker_);
            tts = std::move(ttsWorker_);
            yolo = std::move(yoloWorker_);
        }
        if (asr) { try { asr->Shutdown(); } catch (...) {} }
        if (align) { try { align->Shutdown(); } catch (...) {} }
        if (tts) { try { tts->Shutdown(); } catch (...) {} }
        if (yolo) { try { yolo->Shutdown(); } catch (...) {} }
    }
    return ok;
}

void RequestRunner::RunWorkerBootstrap(std::atomic<bool>& stopRequested,
                                       std::atomic<bool>& appEnded,
                                       std::mutex& initSyncMutex,
                                       std::condition_variable& initSyncCv,
                                       bool& loopStarted,
                                       std::exception_ptr& initException,
                                       int mediaLogLevel,
                                       std::string llmCapability) {
    auto finishInitSignal = [&] {
        {
            std::lock_guard<std::mutex> lock(initSyncMutex);
            initDone_.store(true);
        }
        initSyncCv.notify_all();
    };
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        bootstrapMediaLogLevel_ = mediaLogLevel;
        bootstrapLlmCapability_ = std::move(llmCapability);
    }
    runtimeLifecycle_.MarkInitializing();
    const auto configSnap = SnapshotConfig();
    const ServerOptions& options = configSnap->options;
    try {
        {
            std::unique_lock<std::mutex> lock(initSyncMutex);
            initSyncCv.wait(lock, [&] { return loopStarted || stopRequested.load() || appEnded.load(); });
        }
        if (stopRequested.load() || appEnded.load()) {
            SetInitProgress("stopping");
            finishInitSignal();
            return;
        }
        std::string launchErr;
        if (!LaunchWorkersForScope(YieldScope::All, stopRequested, &appEnded, true, launchErr)) {
            if (stopRequested.load() || appEnded.load()) {
                SetInitProgress("stopping");
                finishInitSignal();
                return;
            }
            throw std::runtime_error(launchErr.empty() ? "Worker bootstrap failed" : launchErr);
        }
        SetInitProgress("ready");
        runtimeLifecycle_.MarkActive();
        ready_.store(true);

        const Json::Value ready = BuildReadyEventJson();
        DefaultServerLog().Info("server",
            "HTTP server listening on http://" + ready["address"].asString() + ":" +
            std::to_string(ready["port"].asUInt()) + " (ready)");
        if (!options.tui) {
            std::cout << JsonText(ready) << std::endl;
        }
        finishInitSignal();
    } catch (const std::exception& error) {
        initException = std::current_exception();
        runtimeLifecycle_.MarkFailed(error.what());
        SetInitFailed(error.what());
        finishInitSignal();
        stopRequested.store(true);
    } catch (...) {
        initException = std::current_exception();
        runtimeLifecycle_.MarkFailed("Unknown initialization error");
        SetInitFailed("Unknown initialization error");
        finishInitSignal();
        stopRequested.store(true);
    }
}

void RequestRunner::Connected(const trantor::TcpConnectionPtr& connection) {
    std::shared_ptr<RequestRun> activeRun;
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        if (connection->connected()) {
            if (connections_.emplace(connection.get(), Connection{connection, {}, 0}).second) ++connectionsAccepted_;
        } else {
            const auto found = connections_.find(connection.get());
            if (found != connections_.end()) {
                ++connectionsClosed_;
                activeRun = found->second.run.lock();
                connections_.erase(found);
            }
        }
    }
    idle_.notify_all();
    if (activeRun) activeRun->Disconnected();
    if (stopping_.load() && connection->connected()) connection->forceClose();
}

bool RequestRunner::ClaimConnection(const trantor::TcpConnectionPtr& connection) {
    std::shared_ptr<RequestRun> activeRun;
    bool first = false;
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        const auto found = connections_.find(connection.get());
        if (found != connections_.end()) {
            first = ++found->second.requests == 1;
            if (!first) { ++reusedRejected_; activeRun = found->second.run.lock(); }
        }
    }
    if (!first) {
        if (activeRun) activeRun->Cancel("connection_reused");
        connection->forceClose();
    }
    return first;
}

void RequestRunner::SocketOptions(int descriptor) {
    const int requested = kSocketSendBuffer;
    int actual = 0;
#ifdef _WIN32
    int size = sizeof(actual);
    const auto socket = static_cast<SOCKET>(descriptor);
#else
    socklen_t size = sizeof(actual);
    const int socket = descriptor;
#endif
    const bool success = setsockopt(socket, SOL_SOCKET, SO_SNDBUF,
        reinterpret_cast<const char*>(&requested), sizeof(requested)) == 0 &&
        getsockopt(socket, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<char*>(&actual), &size) == 0;
    std::lock_guard<std::mutex> lock(requestMutex_);
    ++socketOptionCallbacks_;
    if (!success) ++socketOptionFailures_;
    else {
        minSendBuffer_ = minSendBuffer_ == 0 ? actual : std::min(minSendBuffer_, actual);
        maxSendBuffer_ = std::max(maxSendBuffer_, actual);
    }
}

void RequestRunner::Handle(const drogon::HttpRequestPtr& request, HttpReply callback, bool isTextCompletion) {
    if (stopping_.load())
        throw ApiError(503, "worker_unavailable", "The inference service is stopping");
    if (!ready_.load())
        throw ApiError(503, "server_initializing", "Models are still loading; please wait");
    const auto powerState = runtimeLifecycle_.StateFast();
    bool allowDeferredAutoResume = false;
    if (powerState == RuntimePowerState::Draining || powerState == RuntimePowerState::Suspending) {
        throw ApiError(503, "runtime_suspending", "Runtime is yielding GPU VRAM; retry shortly");
    }
    if (powerState == RuntimePowerState::Suspended || powerState == RuntimePowerState::Resuming) {
        if (runtimeLifecycle_.IsAutoResumeBlocked()) {
            const auto rtSnap = runtimeLifecycle_.Status();
            throw ApiError(503, "runtime_suspended",
                "Runtime GPU VRAM is yielded" +
                (rtSnap.reason.empty() ? std::string{} : (" (reason=" + rtSnap.reason + ")")) +
                "; call POST /api/runtime/resume to wake");
        }
        bool plannedLlm = false;
        {
            std::lock_guard<std::mutex> lock(configMutex_);
            plannedLlm = plannedModalities_.llm;
        }
        if (!plannedLlm) {
            throw ApiError(503, "model_not_loaded", "No LLM chat model is loaded");
        }
        allowDeferredAutoResume = true;
    } else if (powerState == RuntimePowerState::Failed) {
        allowDeferredAutoResume = true;
    }

    const auto snapClients = workerPool_.SnapshotClients();
    const auto tok = GetTokenizer();
    const auto diffusion = DiffusionWorker();
    const bool hasSharedLlm = !snapClients.empty() && static_cast<bool>(tok);
    const bool hasDiffusionLlm = static_cast<bool>(diffusion);
    size_t healthyLlmWorkers = 0;
    std::string primaryEpoch;
    if (!allowDeferredAutoResume) {
        if (!hasSharedLlm && !hasDiffusionLlm)
            throw ApiError(503, "model_not_loaded", "No LLM chat model is loaded");
        if (hasSharedLlm) {
            for (const auto& c : snapClients) {
                if (!c) continue;
                const auto s = c->Snapshot();
                if (s.status == wire::DomainStatus::Ready) {
                    ++healthyLlmWorkers;
                    if (primaryEpoch.empty()) primaryEpoch = s.epoch;
                }
            }
            if (healthyLlmWorkers == 0)
                throw ApiError(503, "worker_unavailable", "The inference service is not ready");
        }
        if (hasDiffusionLlm && !diffusion->IsHealthy())
            throw ApiError(503, "worker_unavailable", "DiffusionGemma worker is not healthy");
    }
    auto connection = request->getConnectionPtr().lock();
    if (!connection || !connection->connected()) return;
    if (ContentTypeBase(request->getHeader("content-type")) != "application/json")
        throw ApiError(415, "unsupported_media_type", "Use application/json");
    if (!request->getHeader("content-encoding").empty() && request->getHeader("content-encoding") != "identity")
        throw ApiError(415, "unsupported_content_encoding", "Compressed request bodies are not supported");
    const auto snap = SnapshotConfig();
    const size_t bodyLimit = snap->chat.allowVision
        ? std::max<size_t>(64ULL * 1024ULL * 1024ULL, snap->chat.maxBodyBytes)
        : snap->chat.maxBodyBytes;
    if (request->body().size() > bodyLimit)
        throw ApiError(413, "request_too_large", "The JSON body exceeds the configured limit");
    ChatIdentity identity;
    const std::string epochTag = (hasSharedLlm && !primaryEpoch.empty())
        ? primaryEpoch.substr(0, 12)
        : (allowDeferredAutoResume ? "resumingv1" : "diffusionv1");
    identity.id = (isTextCompletion ? std::string("cmpl-") : std::string("chatcmpl-")) +
                  epochTag + "-" + std::to_string(++nextId_);
    identity.model = snap->options.modelId;
    identity.createdUnixSeconds = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    auto run = std::make_shared<RequestRun>(shared_from_this(), connection, std::move(callback),
                                            std::string(request->body()), std::move(identity), isTextCompletion);
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        const auto occupied = std::count_if(active_.begin(), active_.end(),
            [](const auto& entry) { return entry.second.run->UsesInferenceSlot(); });
        const size_t effectiveMaxSlots = allowDeferredAutoResume
            ? static_cast<size_t>(snap->options.TotalMaxSessions())
            : (hasSharedLlm
                ? healthyLlmWorkers * static_cast<size_t>(snap->options.maxSessions)
                : static_cast<size_t>(snap->options.maxSessions));
        if (stopping_.load() || static_cast<size_t>(occupied) >= effectiveMaxSlots) {
            ++rejected_;
            throw ApiError(429, "server_busy", "All request slots are occupied; retry after a request finishes");
        }
        const auto found = connections_.find(connection.get());
        if (found == connections_.end()) return;
        RequestRecord rec;
        rec.id = run->Id();
        active_.emplace(run.get(), Active{run, std::move(rec)});
        found->second.run = run;
        ++admitted_;
    }
    try {
        run->ArmDeadline();
        if (!pool_.Post([run] { run->Execute(); })) {
            Outcome(run.get(), "shutdown", {});
            run->Cancel("shutdown");
            run->JobFinished();
        }
    } catch (...) {
        Outcome(run.get(), "failed", {});
        run->Cancel("dispatch_failed");
        run->JobFinished();
    }
}

bool RequestRunner::PostMediaJob(std::function<void()> job) {
    return mediaPool_.Post(std::move(job));
}

size_t RequestRunner::ActiveInferenceCount() const {
    std::lock_guard<std::mutex> lock(requestMutex_);
    size_t count = 0;
    for (const auto& entry : active_) {
        if (entry.second.run && entry.second.run->UsesInferenceSlot()) ++count;
    }
    return count;
}

bool RequestRunner::CanPotentiallyAcquireSession(const RequestRun* requester,
                                                 std::optional<size_t> workerIndex) const {
    const uint32_t defaultCap = SnapshotConfig()->options.SessionCapacity();
    if (workerPool_.HasAvailableOrUnlockedSlot(workerIndex, defaultCap)) {
        return true;
    }
    std::lock_guard<std::mutex> lock(requestMutex_);
    for (const auto& entry : active_) {
        if (entry.first != requester && entry.second.run && entry.second.run->UsesInferenceSlot()) {
            return true;
        }
    }
    return false;
}

void RequestRunner::ObserveWorkerBound(const RequestRun* run, size_t workerIndex) {
    std::lock_guard<std::mutex> lock(requestMutex_);
    const auto found = active_.find(run);
    if (found == active_.end()) return;
    found->second.record.workerIndex = workerIndex;
}

void RequestRunner::ObserveSession(const RequestRun* run, size_t workerIndex,
                                   uint64_t localSessionId, bool locked) {
    const uint64_t publicId = workerPool_.EncodePublicSessionId(workerIndex, localSessionId);
    std::lock_guard<std::mutex> lock(requestMutex_);
    const auto found = active_.find(run);
    if (found == active_.end()) return;
    found->second.record.workerIndex = workerIndex;
    found->second.record.sessionId = publicId;
    found->second.record.sessionLocked = locked;
}

bool RequestRunner::SetSessionLock(uint64_t sessionId, bool locked, std::string& stateOut) {
    if (sessionId == 0) return false;
    bool updatedActive = false;
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        for (auto& entry : active_) {
            auto& rec = entry.second.record;
            if (rec.status == "running" && rec.sessionId == sessionId) {
                entry.second.run->SetSessionLocked(locked);
                rec.sessionLocked = locked;
                stateOut = rec.hasFirstToken ? "generating" : "reading";
                updatedActive = true;
                break;
            }
        }
    }
    if (updatedActive) {
        // Also mirror into WorkerPool in case KeepSession() ran between active_ check and Outcome().
        (void)workerPool_.SetCachedSessionLock(sessionId, locked);
        return true;
    }
    if (workerPool_.SetCachedSessionLock(sessionId, locked)) {
        stateOut = "cached";
        return true;
    }
    return false;
}

void RequestRunner::ObserveCache(const RequestRun* run, uint64_t count) {
    std::optional<size_t> workerIdx;
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        const auto found = active_.find(run);
        if (found != active_.end()) {
            found->second.record.cachedPromptTokens = count;
            workerIdx = found->second.record.workerIndex;
        }
    }
    if (workerIdx) {
        workerPool_.RecordCacheHit(*workerIdx, count);
    }
}

void RequestRunner::ObserveRequestStart(const RequestRun* run, uint64_t promptTokens, uint64_t cachedTokens,
                                        uint64_t maxNewTokens,
                                        std::optional<Clock::time_point> submittedAtOverride) {
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        const auto found = active_.find(run);
        if (found == active_.end()) return;
        auto& rec = found->second.record;
        rec.timestampMs = ServerTelemetryCollector::NowUnixMs();
        rec.submittedAt = submittedAtOverride.value_or(Clock::now());
        rec.promptTokens = promptTokens;
        rec.cachedPromptTokens = cachedTokens;
        rec.maxNewTokens = maxNewTokens;
        rec.phase = "prefilling";
    }
    telemetry_.RecordRequestStart(promptTokens, cachedTokens);
}

void RequestRunner::ObserveFirstToken(RequestRun* run, Clock::time_point now) {
    double prefillTps = 0.0;
    double ttftMs = 0.0;
    bool recorded = false;
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        const auto found = active_.find(run);
        if (found == active_.end()) return;
        auto& rec = found->second.record;
        if (!rec.hasFirstToken) {
            rec.hasFirstToken = true;
            rec.firstTokenAt = now;
            rec.phase = "generating";
            const auto baseTime = (rec.submittedAt.time_since_epoch().count() > 0) ? rec.submittedAt : rec.startedAt;
            ttftMs = std::max(0.0, std::chrono::duration<double, std::milli>(now - baseTime).count());
            rec.ttftMs = ttftMs;
            const uint64_t uncached = rec.promptTokens >= rec.cachedPromptTokens
                ? (rec.promptTokens - rec.cachedPromptTokens) : 0;
            if (uncached > 0 && rec.ttftMs > 0.5) {
                rec.prefillTokPerS = static_cast<double>(uncached) / (rec.ttftMs / 1000.0);
                prefillTps = rec.prefillTokPerS;
            }
            recorded = true;
        }
        run->MarkFirstTokenRecorded(now);
    }
    if (recorded) {
        telemetry_.RecordFirstToken(prefillTps, ttftMs);
    }
}

void RequestRunner::ObserveToken(RequestRun* run) {
    if (!run) return;
    const auto now = Clock::now();
    if (!run->HasRecordedFirstToken()) {
        ObserveFirstToken(run, now);
    }
    double liveTps = 0.0;
    run->RecordToken(now, liveTps);
    telemetry_.RecordToken(liveTps);
}

void RequestRunner::ObserveTransport(RequestRun* run, size_t pending, size_t handoff, bool paused) noexcept {
    telemetry_.ObserveTransport(pending, handoff, paused);
    if (run) run->ObserveTransport(pending, paused);
}

void RequestRunner::Outcome(const RequestRun* run, std::string status, std::optional<uint64_t> generated,
                            std::string finishReason, int64_t durationMs) {
    const auto vramHit = telemetry_.CurrentVramHitRate();
    std::optional<size_t> workerIdx;
    bool recordFailed = false;
    bool recordOutcome = false;
    double decodeTpsToRecord = 0.0;
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        const auto found = active_.find(run);
        if (found == active_.end() || found->second.record.status != "running") return;
        auto& rec = found->second.record;
        if (found->second.run) {
            rec.liveTokens = std::max(rec.liveTokens, found->second.run->LiveTokens());
            rec.peakPending = std::max(rec.peakPending, found->second.run->PeakPendingBytes());
            rec.pauses = std::max(rec.pauses, found->second.run->PauseCount());
        }
        rec.status = std::move(status);
        rec.generated = generated;
        if (!finishReason.empty()) rec.finishReason = std::move(finishReason);
        if (rec.timestampMs == 0) rec.timestampMs = ServerTelemetryCollector::NowUnixMs();
        if (durationMs > 0) {
            rec.durationMs = durationMs;
        } else {
            rec.durationMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                Clock::now() - rec.startedAt).count();
        }
        const uint64_t genCount = generated ? *generated : rec.liveTokens;
        if (genCount > 0) {
            const double decodeMs = rec.hasFirstToken
                ? std::max(1.0, static_cast<double>(rec.durationMs) - rec.ttftMs)
                : std::max(1.0, static_cast<double>(rec.durationMs));
            rec.decodeTokPerS = static_cast<double>(genCount) / (decodeMs / 1000.0);
            decodeTpsToRecord = rec.decodeTokPerS;
        }
        rec.vramHitRate = vramHit;
        const auto& result = rec.status;
        if (rec.workerIndex && (result == "completed" || result == "failed")) {
            workerIdx = rec.workerIndex;
            recordFailed = (result == "failed");
            recordOutcome = true;
        }
        if (result == "completed") ++completed_;
        else if (result == "failed") ++failed_;
        else {
            ++cancelled_;
            if (result == "disconnect") ++disconnectCancellations_;
            if (result == "slow_client") ++slowCancellations_;
        }
    }
    if (recordOutcome && workerIdx) {
        workerPool_.RecordWorkerOutcome(*workerIdx, recordFailed);
    }
    if (decodeTpsToRecord > 0.0) {
        telemetry_.UpdateLastDecodeTokPerS(decodeTpsToRecord);
    }
}

void RequestRunner::Retire(const RequestRun* run) {
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        const auto found = active_.find(run);
        if (found == active_.end() || !found->second.run->Reclaimable()) return;
        auto& rec = found->second.record;
        rec.liveTokens = std::max(rec.liveTokens, found->second.run->LiveTokens());
        rec.peakPending = std::max(rec.peakPending, found->second.run->PeakPendingBytes());
        rec.pauses = std::max(rec.pauses, found->second.run->PauseCount());
        if (recent_.size() == kRecentRecords) recent_.pop_front();
        recent_.push_back(rec);
        active_.erase(found);
    }
    idle_.notify_all();
}

void RequestRunner::PublishConfigSnapshotLocked() {
    configSnapshot_ = std::make_shared<const ConfigSnapshot>(ConfigSnapshot{options_, chat_});
}

std::shared_ptr<const RequestRunner::ConfigSnapshot> RequestRunner::SnapshotConfig() const {
    std::lock_guard<std::mutex> lock(configMutex_);
    return configSnapshot_;
}

std::chrono::milliseconds RequestRunner::SnapshotRequestTimeout() const {
    std::lock_guard<std::mutex> lock(configMutex_);
    return options_.requestTimeout;
}

std::chrono::milliseconds RequestRunner::DrainTimeout() const {
    std::lock_guard<std::mutex> lock(configMutex_);
    return options_.drainTimeout;
}

std::pair<size_t, std::chrono::milliseconds> RequestRunner::SnapshotTransportLimits() const noexcept {
    return {
        cachedStreamBufferBytes_.load(std::memory_order_acquire),
        std::chrono::milliseconds(cachedStreamStallTimeoutMs_.load(std::memory_order_acquire))
    };
}

std::shared_ptr<const Tokenizer> RequestRunner::GetTokenizer() const {
    std::lock_guard<std::mutex> lock(configMutex_);
    return tokenizer_;
}

std::shared_ptr<MediaWorkerClient> RequestRunner::DiffusionWorker() const {
    std::lock_guard<std::mutex> lock(configMutex_);
    return diffusionWorker_;
}

std::shared_ptr<MediaWorkerClient> RequestRunner::AsrWorker() const {
    std::lock_guard<std::mutex> lock(configMutex_);
    return asrWorker_;
}

std::shared_ptr<MediaWorkerClient> RequestRunner::AlignWorker() const {
    std::lock_guard<std::mutex> lock(configMutex_);
    return alignWorker_;
}

std::shared_ptr<MediaWorkerClient> RequestRunner::TtsWorker() const {
    std::lock_guard<std::mutex> lock(configMutex_);
    return ttsWorker_;
}

std::shared_ptr<MediaWorkerClient> RequestRunner::YoloWorker() const {
    std::lock_guard<std::mutex> lock(configMutex_);
    return yoloWorker_;
}

Json::Value RequestRunner::GetConfigReport() const {
    std::lock_guard<std::mutex> lock(configMutex_);
    const PersistentServerConfig activeConfig{
        ExtractImmediateConfig(options_),
        ExtractRestartRequiredConfig(options_)
    };
    return BuildApiConfigPayload(options_.configFile, persistentLoaded_, restartPending_,
                                 activeConfig, savedConfig_, maxNewTokensCeiling_,
                                 chat_.maxContextTokens, chat_.maxVisionImages);
}

Json::Value RequestRunner::UpdateConfig(std::string_view body) {
    if (!ready_.load()) {
        throw ApiError(503, "server_initializing", "Models are still loading; please wait");
    }
    const Json::Value root = ParseStrictConfigJson(body);
    std::string appliedLogLevel;
    std::string logLevelForMsg;
    bool restartPendingForMsg = false;
    std::shared_ptr<MediaWorkerClient> diffusion;
    std::shared_ptr<MediaWorkerClient> asr;
    std::shared_ptr<MediaWorkerClient> align;
    std::shared_ptr<MediaWorkerClient> tts;
    std::shared_ptr<MediaWorkerClient> yolo;
    Json::Value payload;
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        PersistentServerConfig nextSaved = savedConfig_;
        ApplyConfigPatch(root, nextSaved, maxNewTokensCeiling_, false, nullptr);
        SaveConfigFileAtomic(options_.configFile, nextSaved);
        const std::string prevLogLevel = options_.logLevel;
        ApplyImmediateConfig(nextSaved.immediate, options_, chat_, maxNewTokensCeiling_);
        cachedStreamBufferBytes_.store(options_.streamBufferBytes, std::memory_order_release);
        cachedStreamStallTimeoutMs_.store(options_.streamStallTimeout.count(), std::memory_order_release);
        if (options_.maxNewTokens > 0 && options_.maxNewTokens > maxNewTokensCeiling_) {
            options_.maxNewTokens = std::max<uint32_t>(1, maxNewTokensCeiling_);
            chat_.maxNewTokens = EffectiveMaxNewTokens(options_.maxNewTokens, maxNewTokensCeiling_);
            chat_.maxOutputBytes = EffectiveMaxOutputBytes(options_.maxOutputBytes, chat_.maxNewTokens);
        }
        PublishConfigSnapshotLocked();
        savedConfig_ = std::move(nextSaved);
        persistentLoaded_ = true;
        const PersistentServerConfig activeConfig{
            ExtractImmediateConfig(options_),
            ExtractRestartRequiredConfig(options_)
        };
        restartPending_ = (savedConfig_.restartRequired != activeConfig.restartRequired);
        restartPendingForMsg = restartPending_;
        logLevelForMsg = options_.logLevel;
        payload = BuildApiConfigPayload(options_.configFile, persistentLoaded_, restartPending_,
                                        activeConfig, savedConfig_, maxNewTokensCeiling_,
                                        chat_.maxContextTokens, chat_.maxVisionImages);
        if (options_.logLevel != prevLogLevel || (root.isMember("immediate") && root["immediate"].isMember("log_level"))) {
            appliedLogLevel = options_.logLevel;
            diffusion = diffusionWorker_;
            asr = asrWorker_;
            align = alignWorker_;
            tts = ttsWorker_;
            yolo = yoloWorker_;
        }
    }
    if (!appliedLogLevel.empty()) {
        const auto llmClients = workerPool_.SnapshotClients();
        const auto parsedLevel = TryParseLogLevel(appliedLogLevel).value_or(aila::LogLevel::Info);
        SyncLogLevelsToRuntime(parsedLevel);
        const int workerLevel = std::max(0, static_cast<int>(parsedLevel));
        for (size_t i = 0; i < llmClients.size(); ++i) {
            auto& llmClient = llmClients[i];
            if (llmClient && llmClient->Snapshot().status == wire::DomainStatus::Ready) {
                try { llmClient->SetLogLevel(static_cast<uint32_t>(workerLevel), 2s); }
                catch (const std::exception& e) {
                    DefaultServerLog().Warn("config", "Failed pushing log_level to LLM worker[" + std::to_string(i) + "]: " + e.what());
                }
            }
        }
        if (diffusion) diffusion->SetLogLevel(workerLevel);
        if (asr) asr->SetLogLevel(workerLevel);
        if (align) align->SetLogLevel(workerLevel);
        if (tts) tts->SetLogLevel(workerLevel);
        if (yolo) yolo->SetLogLevel(workerLevel);
    }
    DefaultServerLog().Info("config",
        std::string("Updated configuration (restart_pending=") + (restartPendingForMsg ? "true" : "false") +
        ", log_level=" + logLevelForMsg + ")");
    return payload;
}

Json::Value RequestRunner::RequestRestart(std::string_view body) {
    if (!ready_.load()) {
        throw ApiError(503, "server_initializing", "Models are still loading; please wait");
    }
    if (stopping_.load() || restartInitiated_.exchange(true)) {
        throw ApiError(503, "server_stopping", "Server is already stopping or restarting");
    }
    try {
        const std::string trimmed = TrimAsciiWhitespace(body);
        if (!trimmed.empty()) {
            UpdateConfig(trimmed);
        }
        std::lock_guard<std::mutex> lock(configMutex_);
        if (trimmed.empty()) {
            SaveConfigFileAtomic(options_.configFile, savedConfig_);
            persistentLoaded_ = true;
        }
        restartRequested_.store(true);
        Json::Value out(Json::objectValue);
        out["restarting"] = true;
        out["host"] = savedConfig_.restartRequired.host;
        out["port"] = Json::UInt(savedConfig_.restartRequired.port);
        out["config_path"] = options_.configFile.u8string();
        return out;
    } catch (...) {
        restartInitiated_.store(false);
        throw;
    }
}

RequestRunner::ModelListState RequestRunner::BuildModelListState() const {
    const auto snapWorkers = workerPool_.SnapshotForHealth();
    std::lock_guard<std::mutex> lock(configMutex_);
    ModelListState out;
    out.listJson["object"] = "list";
    out.listJson["data"] = Json::Value(Json::arrayValue);

    std::vector<std::string> usedIds;
    auto claimId = [&](std::string candidate, std::string_view suffix) -> std::string {
        if (!IsValidModelId(candidate)) {
            candidate = "model";
        }
        if (std::find(usedIds.begin(), usedIds.end(), candidate) != usedIds.end()) {
            std::string suffixed = candidate + "-" + std::string(suffix);
            if (suffixed.size() > 128) suffixed.resize(128);
            candidate = std::move(suffixed);
        }
        usedIds.push_back(candidate);
        return candidate;
    };

    auto initModelEntry = [](const std::string& id, const std::string& backend,
                             const char* modality, bool vision,
                             const chat::ReasoningEffortCapabilities& re) {
        Json::Value item(Json::objectValue);
        item["id"] = id;
        item["object"] = "model";
        item["created"] = Json::Int64(0);
        item["owned_by"] = "aila";
        item["backend"] = backend;
        item["modality"] = modality;
        item["vision"] = vision;
        item["reasoning_effort_supported"] = re.supported;
        item["reasoning_effort_levels"] = Json::Value(Json::arrayValue);
        for (const auto& lvl : re.levels) {
            item["reasoning_effort_levels"].append(lvl);
        }
        item["default_reasoning_effort"] = re.default_level;
        return item;
    };

    const bool hasLlmLoaded = (!snapWorkers.empty() && snapWorkers.front().model != nullptr) ||
                              static_cast<bool>(diffusionWorker_);
    const int mediaCount =
        (asrWorker_ ? 1 : 0) + (alignWorker_ ? 1 : 0) + (ttsWorker_ ? 1 : 0) + (yoloWorker_ ? 1 : 0);
    const bool singleMediaOnly = !hasLlmLoaded && mediaCount == 1;

    if (hasLlmLoaded) {
        out.llmId = claimId(options_.modelId, "llm");
        auto item = initModelEntry(out.llmId, options_.backend, "llm",
                                   chat_.allowVision, chat_.reasoningEffort);
        item["context_length"] = chat_.maxContextTokens;
        item["max_completion_tokens"] = chat_.maxNewTokens;
        out.listJson["data"].append(std::move(item));
    }

    const chat::ReasoningEffortCapabilities noReasoning;
    auto addMediaEntry = [&](const std::shared_ptr<MediaWorkerClient>& worker,
                             const char* backendName,
                             const char* modalityName,
                             std::optional<uint32_t> maxSeq,
                             std::string& idOut) {
        if (!worker) return;
        std::string rawId = singleMediaOnly
            ? options_.modelId
            : DeriveDefaultModelId(worker->ModelDirectory(), backendName);
        idOut = claimId(std::move(rawId), modalityName);
        auto item = initModelEntry(idOut, backendName, modalityName, false, noReasoning);
        if (maxSeq) item["context_length"] = *maxSeq;
        out.listJson["data"].append(std::move(item));
    };

    addMediaEntry(asrWorker_, "qwen3_asr", "asr", options_.asrMaxSeq, out.asrId);
    addMediaEntry(alignWorker_, "qwen3_forced_aligner", "align", options_.alignMaxSeq, out.alignId);
    addMediaEntry(ttsWorker_, ttsWorker_ ? ttsWorker_->TtsBackendName() : "qwen3_tts", "tts", options_.ttsMaxSeq, out.ttsId);
    addMediaEntry(yoloWorker_, "yolo26", "vision", std::nullopt, out.yoloId);
    return out;
}

Json::Value RequestRunner::BuildModelsJson() const {
    return BuildModelListState().listJson;
}

std::string RequestRunner::MediaModelId(std::string_view modality) const {
    const auto state = BuildModelListState();
    if (modality == "asr") return state.asrId.empty() ? std::string("qwen3-asr") : state.asrId;
    if (modality == "align") return state.alignId.empty() ? std::string("qwen3-forced-aligner") : state.alignId;
    if (modality == "tts") return state.ttsId.empty() ? std::string("qwen3-tts") : state.ttsId;
    if (modality == "yolo") return state.yoloId.empty() ? std::string("yolo26") : state.yoloId;
    return state.llmId;
}

Json::Value RequestRunner::BuildReadyEventJson() const {
    const auto snapWorkers = workerPool_.SnapshotForHealth();
    std::shared_ptr<host::InferenceClient> snapClient = snapWorkers.empty() ? nullptr : snapWorkers.front().client;
    std::shared_ptr<host::InferenceModel> snapModel = snapWorkers.empty() ? nullptr : snapWorkers.front().model;
    std::shared_ptr<MediaWorkerClient> snapDiffusion;
    std::shared_ptr<MediaWorkerClient> snapAsr;
    std::shared_ptr<MediaWorkerClient> snapAlign;
    std::shared_ptr<MediaWorkerClient> snapTts;
    std::shared_ptr<MediaWorkerClient> snapYolo;
    std::shared_ptr<const ConfigSnapshot> configSnap;
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        snapDiffusion = diffusionWorker_;
        snapAsr = asrWorker_;
        snapAlign = alignWorker_;
        snapTts = ttsWorker_;
        snapYolo = yoloWorker_;
        configSnap = configSnapshot_;
    }
    const auto& snapOptions = configSnap->options;
    const auto& snapChat = configSnap->chat;
    Json::Value event(Json::objectValue);
    event["event"] = "ready";
    event["address"] = snapOptions.host;
    event["port"] = snapOptions.port;
    event["model"] = snapOptions.modelId;
    event["backend"] = snapOptions.backend;
    event["kv_type"] = snapOptions.kvType;
    event["context_tokens"] = snapChat.maxContextTokens;
    event["max_new_tokens"] = snapChat.maxNewTokens;
    event["max_sessions"] = snapOptions.TotalMaxSessions();
    event["per_worker_sessions"] = snapOptions.maxSessions;
    event["dp_size"] = Json::UInt64(snapOptions.WorkerCount());
    event["max_decode_batch_size"] = snapOptions.maxDecodeBatchSize;
    event["worker_build_id"] = snapOptions.expectedBuildId;
    event["epoch"] = snapClient ? snapClient->Snapshot().epoch
        : snapDiffusion ? "diffusion-v1" : "media-only";
    event["modalities"]["llm"] = static_cast<bool>(snapModel) || static_cast<bool>(snapDiffusion);
    event["modalities"]["vision"] = snapChat.allowVision;
    event["modalities"]["asr"] = static_cast<bool>(snapAsr);
    event["modalities"]["align"] = static_cast<bool>(snapAlign);
    event["modalities"]["tts"] = static_cast<bool>(snapTts);
    event["modalities"]["yolo"] = static_cast<bool>(snapYolo);
    event["reasoning_effort_supported"] = snapChat.reasoningEffort.supported;
    event["reasoning_effort_levels"] = Json::Value(Json::arrayValue);
    for (const auto& lvl : snapChat.reasoningEffort.levels) {
        event["reasoning_effort_levels"].append(lvl);
    }
    event["default_reasoning_effort"] = snapChat.reasoningEffort.default_level;
    return event;
}

void RequestRunner::BeginShutdown() {
    stopping_.store(true);
    runtimeLifecycle_.MarkStopping();
    workerPool_.SetStopping(true);
    std::vector<std::shared_ptr<RequestRun>> runs;
    std::vector<trantor::TcpConnectionPtr> sockets;
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        for (const auto& item : active_) runs.push_back(item.second.run);
        for (const auto& item : connections_) {
            if (auto socket = item.second.connection.lock()) sockets.push_back(std::move(socket));
        }
    }
    for (const auto& run : runs) run->Cancel("shutdown");
    for (const auto& socket : sockets) socket->forceClose();
}

bool RequestRunner::FinishShutdown() {
    if (logObserverInstalled_.exchange(false, std::memory_order_acq_rel)) {
        DefaultServerLog().SetObserver({});
    }
    telemetry_.StopTelemetrySampling();
    telemetry_.StopMemorySampling();
    // Stop all dispatch pools FIRST so no concurrent Resume/Yield/inference thread can race worker teardown.
    controlPool_.Stop();
    pool_.Stop();
    mediaPool_.Stop();
    // Persist protected/long RAM cache entries to disk before shutting down.
    (void)workerPool_.StateStore().FlushAllToDisk(/*includeShort=*/false);
    workerPool_.FlushStateCache();
    const bool graceful = workerPool_.ShutdownAllWorkers(30s);
    const auto diffusion = DiffusionWorker();
    const auto asr = AsrWorker();
    const auto align = AlignWorker();
    const auto tts = TtsWorker();
    const auto yolo = YoloWorker();
    if (diffusion) diffusion->Shutdown();
    if (asr) asr->Shutdown();
    if (align) align->Shutdown();
    if (tts) tts->Shutdown();
    if (yolo) yolo->Shutdown();
    const auto drainTimeout = DrainTimeout();
    std::unique_lock<std::mutex> lock(requestMutex_);
    const bool idleNow = idle_.wait_for(lock, drainTimeout, [&] {
        return active_.empty() && connections_.empty();
    });
    shutdownGraceful_ = graceful && idleNow;
    shutdownIdle_ = idleNow;
    return shutdownGraceful_;
}

Json::Value RequestRunner::Report() const {
    const bool isReady = ready_.load();
    const bool isStopping = stopping_.load();

    // Step 1: Snapshot config & media workers under configMutex_.
    std::shared_ptr<const ConfigSnapshot> configSnap;
    PlannedModalities snapPlanned;
    std::string snapInitStage;
    std::string snapInitDetail;
    bool snapInitFailed = false;
    bool snapRestartPending = false;
    std::shared_ptr<MediaWorkerClient> snapDiffusion;
    std::shared_ptr<MediaWorkerClient> snapAsr;
    std::shared_ptr<MediaWorkerClient> snapAlign;
    std::shared_ptr<MediaWorkerClient> snapTts;
    std::shared_ptr<MediaWorkerClient> snapYolo;
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        configSnap = configSnapshot_;
        snapPlanned = plannedModalities_;
        snapInitStage = initStage_;
        snapInitDetail = initDetail_;
        snapInitFailed = initFailed_;
        snapRestartPending = restartPending_;
        snapDiffusion = diffusionWorker_;
        snapAsr = asrWorker_;
        snapAlign = alignWorker_;
        snapTts = ttsWorker_;
        snapYolo = yoloWorker_;
    }
    const auto& snapOptions = configSnap->options;
    const auto& snapChat = configSnap->chat;

    // Step 2: Snapshot worker pool under poolMutex_.
    auto snapWorkers = workerPool_.SnapshotForHealth();
    const auto pdMetrics = workerPool_.SnapshotPdMetrics();

    // Step 3: Call InferenceClient::Snapshot() outside all mutexes.
    std::vector<host::InferenceClientSnapshot> workerIpc(snapWorkers.size());
    wire::DomainStatus llmStatus = wire::DomainStatus::Ready;
    std::string llmEpoch;
    std::string llmError;
    uint64_t llmOutstanding = 0;
    uint64_t llmPending = 0;
    size_t healthyLlmWorkers = 0;
    size_t healthyPrefillWorkers = 0;
    size_t healthyDecodeWorkers = 0;
    const bool hasLlmClients = !snapWorkers.empty();
    const bool pdMode = snapOptions.IsPdMode();
    if (hasLlmClients) {
        bool anyFaulted = false;
        bool anyClosed = false;
        for (size_t i = 0; i < snapWorkers.size(); ++i) {
            const auto& sw = snapWorkers[i];
            if (sw.client) {
                workerIpc[i] = sw.client->Snapshot();
            } else {
                workerIpc[i].status = wire::DomainStatus::Closed;
            }
            if (workerIpc[i].status == wire::DomainStatus::Ready) {
                ++healthyLlmWorkers;
                if (sw.role == WorkerRole::Prefill) ++healthyPrefillWorkers;
                if (sw.role == WorkerRole::Decode) ++healthyDecodeWorkers;
                if (llmEpoch.empty()) llmEpoch = workerIpc[i].epoch;
            } else if (workerIpc[i].status == wire::DomainStatus::Faulted) {
                anyFaulted = true;
            } else if (workerIpc[i].status == wire::DomainStatus::Closed) {
                anyClosed = true;
            }
            if (llmError.empty() && !workerIpc[i].error.empty()) llmError = workerIpc[i].error;
            llmOutstanding += workerIpc[i].outstandingRequests;
            llmPending += workerIpc[i].pendingCommands;
        }
        if (llmEpoch.empty() && !snapWorkers.empty()) llmEpoch = workerIpc.front().epoch;
        const bool usableLlm = pdMode ? (healthyDecodeWorkers > 0) : (healthyLlmWorkers > 0);
        if (usableLlm) {
            llmStatus = wire::DomainStatus::Ready;
        } else if (anyFaulted) {
            llmStatus = wire::DomainStatus::Faulted;
        } else if (anyClosed) {
            llmStatus = wire::DomainStatus::Closed;
        } else {
            llmStatus = workerIpc.front().status;
        }
    } else if (snapDiffusion) {
        llmEpoch = "diffusion-v1";
        llmError = snapDiffusion->LastError();
        if (snapDiffusion->IsHealthy()) {
            llmStatus = wire::DomainStatus::Ready;
        } else if (isStopping && llmError.empty()) {
            llmStatus = wire::DomainStatus::Closed;
        } else {
            llmStatus = wire::DomainStatus::Faulted;
        }
    }

    const bool allLlmHealthy = !hasLlmClients || (healthyLlmWorkers == snapWorkers.size());
    const bool usableLlmHealthy = pdMode ? (healthyDecodeWorkers > 0) : (healthyLlmWorkers > 0);
    const bool someLlmHealthy = hasLlmClients && usableLlmHealthy && healthyLlmWorkers < snapWorkers.size();
    const bool diffusionHealthy = !snapDiffusion || snapDiffusion->IsHealthy();
    const bool asrHealthy = !snapAsr || snapAsr->IsHealthy();
    const bool alignHealthy = !snapAlign || snapAlign->IsHealthy();
    const bool ttsHealthy = !snapTts || snapTts->IsHealthy();
    const bool yoloHealthy = !snapYolo || snapYolo->IsHealthy();
    const bool mediaHealthy = diffusionHealthy && asrHealthy && alignHealthy && ttsHealthy && yoloHealthy;
    const bool allHealthy = allLlmHealthy && mediaHealthy;

    // Step 4: Snapshot telemetry state under telemetryMutex_.
    const auto engineSnap = telemetry_.SnapshotEngineState();
    const auto memSnap = telemetry_.SnapshotRuntimeMemory();
    const auto transportSnap = telemetry_.SnapshotTransportMetrics();
    const auto ppInfo = detail::ReadPpTopologyEnv(snapOptions.env);
    Json::Value ppDeviceLuids;
    if (ppInfo.Enabled()) {
        ppDeviceLuids = telemetry_.BuildPpDeviceLuids(ppInfo.devices);
    }

    // Step 5: Snapshot request & connection state under requestMutex_.
    uint64_t healthLockedSessions = 0;
    bool healthAnyReading = false;
    bool healthAnyGenerating = false;
    double healthDecodeTokPerS = 0.0;
    size_t activeCount = 0;
    Json::Value activeDetail(Json::arrayValue);
    uint64_t snapAdmitted = 0, snapRejected = 0, snapCompleted = 0, snapFailed = 0, snapCancelled = 0;
    uint64_t snapDisconnectCancellations = 0, snapSlowCancellations = 0;
    size_t snapConnectionsActive = 0;
    uint64_t snapConnectionsAccepted = 0, snapConnectionsClosed = 0, snapReusedRejected = 0;
    uint64_t snapSocketOptionCallbacks = 0, snapSocketOptionFailures = 0;
    int snapMinSendBuffer = 0, snapMaxSendBuffer = 0;
    bool snapShutdownGraceful = false, snapShutdownIdle = false;
    std::vector<RequestRecord> snapRecent;
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        const auto healthNow = Clock::now();
        activeCount = active_.size();
        for (const auto& entry : active_) {
            const auto& rec = entry.second.record;
            const auto& run = entry.second.run;
            if (rec.status == "running") {
                if (rec.sessionLocked) ++healthLockedSessions;
                if (rec.hasFirstToken) {
                    healthAnyGenerating = true;
                    if (run) {
                        const int64_t lastNs = run->LastTokenAtNs();
                        if (lastNs > 0 && (healthNow - Clock::time_point(Clock::duration(lastNs))) < 2500ms) {
                            healthDecodeTokPerS += run->LiveDecodeTokPerS();
                        }
                    }
                } else {
                    healthAnyReading = true;
                }
            }
            Json::Value detail(Json::objectValue);
            detail["id"] = rec.id;
            detail["status"] = rec.status;
            if (rec.workerIndex) detail["worker_index"] = Json::UInt64(*rec.workerIndex);
            detail["cached_prompt_tokens"] = Json::UInt64(rec.cachedPromptTokens);
            const uint64_t reqPeakPending = run ? std::max(rec.peakPending, run->PeakPendingBytes()) : rec.peakPending;
            const uint64_t reqPauses = run ? std::max(rec.pauses, run->PauseCount()) : rec.pauses;
            detail["peak_pending_bytes"] = Json::UInt64(reqPeakPending);
            detail["pause_ticks"] = Json::UInt64(reqPauses);
            activeDetail.append(std::move(detail));
        }
        snapAdmitted = admitted_;
        snapRejected = rejected_;
        snapCompleted = completed_;
        snapFailed = failed_;
        snapCancelled = cancelled_;
        snapDisconnectCancellations = disconnectCancellations_;
        snapSlowCancellations = slowCancellations_;
        snapConnectionsActive = connections_.size();
        snapConnectionsAccepted = connectionsAccepted_;
        snapConnectionsClosed = connectionsClosed_;
        snapReusedRejected = reusedRejected_;
        snapSocketOptionCallbacks = socketOptionCallbacks_;
        snapSocketOptionFailures = socketOptionFailures_;
        snapMinSendBuffer = minSendBuffer_;
        snapMaxSendBuffer = maxSendBuffer_;
        snapShutdownGraceful = shutdownGraceful_;
        snapShutdownIdle = shutdownIdle_;
        snapRecent.assign(recent_.begin(), recent_.end());
    }

    // Step 6: Serialize JSON completely lock-free.
    Json::Value value;
    if (!isReady) {
        if (isStopping) {
            value["status"] = "stopping";
            value["initializing"] = false;
        } else if (snapInitFailed) {
            value["status"] = "faulted";
            value["initializing"] = false;
        } else {
            value["status"] = "initializing";
            value["initializing"] = true;
        }
    } else {
        const auto rtStatus = runtimeLifecycle_.Status();
        if (!isStopping && rtStatus.state == RuntimePowerState::Suspended) {
            value["status"] = "suspended";
        } else if (!isStopping && rtStatus.state == RuntimePowerState::Draining) {
            value["status"] = "draining";
        } else if (!isStopping && rtStatus.state == RuntimePowerState::Suspending) {
            value["status"] = "suspending";
        } else if (!isStopping && rtStatus.state == RuntimePowerState::Resuming) {
            value["status"] = "resuming";
        } else {
            value["status"] = allHealthy && !isStopping ? "ok" :
                isStopping && (allHealthy || someLlmHealthy) ? "stopping" :
                (someLlmHealthy && mediaHealthy) ? "degraded" :
                (hasLlmClients || snapDiffusion) ? std::string(wire::to_string(llmStatus)) : "faulted";
        }
        value["initializing"] = false;
    }
    value["runtime"] = GetRuntimeStatusJson();
    value["state_cache"] = GetCacheStatusJson();
    value["init_stage"] = snapInitStage;
    value["init_detail"] = snapInitDetail;
    value["planned_modalities"]["llm"] = snapPlanned.llm;
    value["planned_modalities"]["asr"] = snapPlanned.asr;
    value["planned_modalities"]["align"] = snapPlanned.align;
    value["planned_modalities"]["tts"] = snapPlanned.tts;
    value["planned_modalities"]["yolo"] = snapPlanned.yolo;
    value["model"] = snapOptions.modelId;
    value["backend"] = snapOptions.backend;
    value["kv_type"] = snapOptions.kvType;
    value["host"] = snapOptions.host;
    value["port"] = Json::UInt(snapOptions.port);
    value["log_level"] = snapOptions.logLevel;
    const bool llmLoaded = (hasLlmClients && snapWorkers.front().model != nullptr) || static_cast<bool>(snapDiffusion);
    value["modalities"]["llm"] = llmLoaded;
    value["modalities"]["vision"] = snapChat.allowVision;
    value["reasoning_effort_supported"] = snapChat.reasoningEffort.supported;
    value["reasoning_effort_levels"] = Json::Value(Json::arrayValue);
    for (const auto& lvl : snapChat.reasoningEffort.levels) {
        value["reasoning_effort_levels"].append(lvl);
    }
    value["default_reasoning_effort"] = snapChat.reasoningEffort.default_level;
    value["modalities"]["asr"] = static_cast<bool>(snapAsr);
    value["modalities"]["align"] = static_cast<bool>(snapAlign);
    value["modalities"]["tts"] = static_cast<bool>(snapTts);
    if (snapTts) {
        value["tts_backend"] = snapTts->TtsBackendName();
    } else if (!snapOptions.ttsModelDirectory.empty()) {
        const auto inferredTts = InferServerBackendFromModelDir(snapOptions.ttsModelDirectory);
        value["tts_backend"] = (inferredTts && *inferredTts == "voxcpm2") ? "voxcpm2" : "qwen3_tts";
    }
    value["modalities"]["yolo"] = static_cast<bool>(snapYolo);
    value["modality_models"]["llm"] = llmLoaded ? snapOptions.modelDirectory.u8string() : "";
    value["modality_models"]["asr"] = snapAsr ? snapAsr->ModelDirectory().u8string() : "";
    value["modality_models"]["align"] = snapAlign ? snapAlign->ModelDirectory().u8string() : "";
    value["modality_models"]["tts"] = snapTts ? snapTts->ModelDirectory().u8string() : "";
    value["modality_models"]["yolo"] = snapYolo ? snapYolo->ModelDirectory().u8string() : "";
    value["max_sessions"] = snapOptions.TotalMaxSessions();
    value["per_worker_sessions"] = snapOptions.maxSessions;
    value["dp_size"] = Json::UInt64(hasLlmClients ? snapWorkers.size() : snapOptions.WorkerCount());
    value["healthy_workers"] = Json::UInt64(hasLlmClients ? healthyLlmWorkers : (snapDiffusion && snapDiffusion->IsHealthy() ? 1 : 0));
    if (ppInfo.Enabled()) {
        value["pp_mode"] = true;
        value["pp_stages"] = Json::UInt64(ppInfo.devices.size());
        Json::Value ppArr(Json::arrayValue);
        for (const auto& dev : ppInfo.devices) ppArr.append(dev);
        value["pp_devices"] = std::move(ppArr);
        value["pp_device_luids"] = std::move(ppDeviceLuids);
        if (!ppInfo.stageLayers.empty()) value["pp_stage_layers"] = ppInfo.stageLayers;
    }
    if (pdMode) {
        value["pd_mode"] = true;
        value["prefill_workers"] = Json::UInt64(snapOptions.pdPrefillDeviceSelectors.size());
        value["decode_workers"] = Json::UInt64(snapOptions.pdDecodeDeviceSelectors.size());
        value["healthy_prefill_workers"] = Json::UInt64(healthyPrefillWorkers);
        value["healthy_decode_workers"] = Json::UInt64(healthyDecodeWorkers);
        value["pd_min_prefill_tokens"] = Json::UInt64(snapOptions.pdMinPrefillTokens);
        value["pd_routed_requests"] = Json::UInt64(pdMetrics.routed);
        value["pd_bypassed_requests"] = Json::UInt64(pdMetrics.bypassed);
        value["pd_fallback_requests"] = Json::UInt64(pdMetrics.fallback);
        value["pd_last_transfer_bytes"] = Json::UInt64(pdMetrics.lastTransferBytes);
        value["pd_last_transfer_ms"] = static_cast<double>(pdMetrics.lastTransferUs) / 1000.0;
    }
    value["max_decode_batch_size"] = snapOptions.maxDecodeBatchSize;
    value["context_tokens"] = snapChat.maxContextTokens;
    value["max_new_tokens"] = snapChat.maxNewTokens;
    value["configured_max_new_tokens"] = snapOptions.maxNewTokens;
    value["prefill_chunk_size"] = snapChat.prefillChunkSize;
    value["default_temperature"] = snapChat.defaultTemperature;
    value["max_body_bytes"] = Json::UInt64(snapChat.maxBodyBytes);
    value["configured_max_body_bytes"] = Json::UInt64(snapOptions.maxBodyBytes);
    value["max_output_bytes"] = Json::UInt64(snapChat.maxOutputBytes);
    value["configured_max_output_bytes"] = Json::UInt64(snapOptions.maxOutputBytes);
    value["request_timeout_ms"] = Json::Int64(snapOptions.requestTimeout.count());
    value["stream_stall_ms"] = Json::Int64(snapOptions.streamStallTimeout.count());
    value["stream_buffer_bytes"] = Json::UInt64(snapOptions.streamBufferBytes);
    value["memory_sample_ms"] = Json::Int64(snapOptions.memorySampleInterval.count());
    value["restart_pending"] = snapRestartPending;
    value["auth_required"] = !snapOptions.apiKey.empty();
    value["config_path"] = snapOptions.configFile.u8string();
    value["dflash2"]["enabled"] = engineSnap.dflash2Enabled;
    value["dflash2"]["quant"] = engineSnap.dflash2Quant;
    value["dflash2"]["block_size"] = engineSnap.dflash2BlockSize;
    value["dflash2"]["greedy_only"] = false;
    value["dflash2"]["sampling_max_top_k"] = 64;

    std::string healthModelState = "idle";
    if (snapInitFailed) {
        healthModelState = "error";
    } else if (!isReady) {
        healthModelState = "initializing";
    } else if (healthAnyGenerating) {
        healthModelState = "generating";
    } else if (healthAnyReading) {
        healthModelState = "reading";
    }
    value["model_state"] = healthModelState;
    value["queued_requests"] = Json::UInt64(0);
    value["decode_tok_per_s"] = healthDecodeTokPerS;

    size_t totalIdleSessions = 0;
    uint64_t totalPrefixHits = 0;
    uint64_t totalCachedPromptTokens = 0;
    for (const auto& sw : snapWorkers) {
        totalIdleSessions += sw.cachedSessions;
        healthLockedSessions += sw.lockedCachedSessions;
        totalPrefixHits += sw.prefixHits;
        totalCachedPromptTokens += sw.cachedPromptTokens;
    }
    value["prefix_cache"]["enabled"] = snapOptions.reuseSessions;
    value["prefix_cache"]["capacity"] = snapOptions.reuseSessions ? snapOptions.TotalSessionCapacity() : 0u;
    value["prefix_cache"]["idle_sessions"] = Json::UInt64(totalIdleSessions);
    value["prefix_cache"]["locked_sessions"] = Json::UInt64(healthLockedSessions);
    value["prefix_cache"]["hits"] = Json::UInt64(totalPrefixHits);
    value["prefix_cache"]["reused_tokens"] = Json::UInt64(totalCachedPromptTokens);

    if (hasLlmClients) {
        Json::Value dpArr(Json::arrayValue);
        for (size_t i = 0; i < snapWorkers.size(); ++i) {
            const auto& sw = snapWorkers[i];
            Json::Value wj(Json::objectValue);
            wj["index"] = Json::UInt64(sw.index);
            wj["role"] = WorkerRoleName(sw.role);
            wj["device_selector"] = sw.deviceSelector;
            wj["status"] = std::string(wire::to_string(workerIpc[i].status));
            wj["epoch"] = workerIpc[i].epoch;
            if (!workerIpc[i].error.empty()) wj["error"] = workerIpc[i].error;
            wj["outstanding_requests"] = Json::UInt64(workerIpc[i].outstandingRequests);
            wj["max_sessions"] = sw.maxSessions;
            wj["active_requests"] = Json::UInt64(sw.activeSlots);
            wj["cached_sessions"] = Json::UInt64(sw.cachedSessions);
            wj["prefix_hits"] = Json::UInt64(sw.prefixHits);
            wj["reused_tokens"] = Json::UInt64(sw.cachedPromptTokens);
            wj["total_served"] = Json::UInt64(sw.totalServed);
            wj["total_failed"] = Json::UInt64(sw.totalFailed);
            dpArr.append(std::move(wj));
        }
        value["dp_workers"] = std::move(dpArr);
    }

    if (hasLlmClients && snapWorkers.front().model && snapWorkers.front().model->Info().memory) {
        const auto& memory = *snapWorkers.front().model->Info().memory;
        uint64_t totalResidentAtLoad = 0;
        for (const auto& sw : snapWorkers) {
            if (sw.model && sw.model->Info().memory) {
                totalResidentAtLoad += sw.model->Info().memory->residentDeviceBytes;
            }
        }
        auto& budget = value["memory"];
        budget["max_device_bytes"] = Json::UInt64(memory.limits.maxDeviceBytes);
        budget["max_pinned_host_bytes"] = Json::UInt64(memory.limits.maxPinnedHostBytes);
        budget["max_session_host_bytes"] = Json::UInt64(memory.limits.maxSessionHostBytes);
        budget["model_resident_device_bytes_at_load"] = Json::UInt64(totalResidentAtLoad);
        budget["session_host_reservation_bytes"] = Json::UInt64(memory.sessionHostReservationBytes);
        budget["session_device_reservation_bytes"] = Json::UInt64(snapWorkers.front().model->Info().sessionReservationBytes);
    }

    if (snapOptions.memorySampleInterval != 0ms && hasLlmClients) {
        auto& sample = value["runtime_memory"];
        sample["interval_ms"] = Json::Int64(snapOptions.memorySampleInterval.count());
        sample["epoch"] = llmEpoch;
        sample["samples"] = Json::UInt64(memSnap.samples);
        sample["busy_samples"] = Json::UInt64(memSnap.busySamples);
        sample["failures"] = Json::UInt64(memSnap.failures);
        sample["sampling_stopped"] = memSnap.samplingStopped;
        sample["state"] = memSnap.error ? "error" : memSnap.info ? std::string(wire::to_string(memSnap.info->state)) : "pending";
        sample["error"] = memSnap.error ? Json::Value(memSnap.error) : Json::Value();
        sample["age_ms"] = memSnap.samples ? Json::Value(Json::Int64(
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - memSnap.observedAt).count())) : Json::Value();
        sample["memory"] = Json::Value();
        if (memSnap.info && memSnap.info->usage) {
            const auto& usage = *memSnap.info->usage;
            auto& data = sample["memory"];
            data["device_bytes"] = Json::UInt64(usage.deviceBytes);
            data["peak_device_bytes"] = Json::UInt64(usage.peakDeviceBytes);
            data["pinned_host_bytes"] = Json::UInt64(usage.pinnedHostBytes);
            data["peak_pinned_host_bytes"] = Json::UInt64(usage.peakPinnedHostBytes);
            data["device_allocations"] = Json::UInt64(usage.deviceAllocations);
            data["pinned_host_allocations"] = Json::UInt64(usage.pinnedHostAllocations);
            data["device_limit_bytes"] = Json::UInt64(usage.deviceLimitBytes);
            data["pinned_host_limit_bytes"] = Json::UInt64(usage.pinnedHostLimitBytes);
        }
    }

    Json::Value mediaReport = mediaJobs_.ToJson();
    const uint64_t mediaActive = mediaReport["active_requests"].asUInt64();
    value["active_requests"] = Json::UInt64(activeCount);
    value["active_requests_total"] = Json::UInt64(activeCount + mediaActive);
    value["media"] = std::move(mediaReport);
    value["active_requests_detail"] = std::move(activeDetail);

    auto& counters = value["counters"];
    counters["admitted"] = Json::UInt64(snapAdmitted);
    counters["rejected"] = Json::UInt64(snapRejected);
    counters["completed"] = Json::UInt64(snapCompleted);
    counters["failed"] = Json::UInt64(snapFailed);
    counters["cancelled"] = Json::UInt64(snapCancelled);
    counters["disconnect_cancellations"] = Json::UInt64(snapDisconnectCancellations);
    counters["slow_client_cancellations"] = Json::UInt64(snapSlowCancellations);

    auto& transport = value["transport"];
    transport["stream_limit_bytes"] = Json::UInt64(snapOptions.streamBufferBytes);
    transport["frame_limit_bytes"] = Json::UInt64(SseStreamPump::kMaxFrameBytes);
    transport["peak_pending_bytes"] = Json::UInt64(transportSnap.peakPending);
    transport["peak_handoff_bytes"] = Json::UInt64(transportSnap.peakHandoff);
    transport["pause_ticks"] = Json::UInt64(transportSnap.pauseTicks);

    auto& ipc = value["ipc"];
    ipc["status"] = (hasLlmClients || snapDiffusion) ? std::string(wire::to_string(llmStatus)) : std::string("disabled");
    ipc["epoch"] = llmEpoch;
    if (!llmError.empty()) ipc["error"] = llmError;
    ipc["outstanding_requests"] = Json::UInt64(llmOutstanding);
    ipc["pending_commands"] = Json::UInt64(llmPending);

    auto& sockets = value["connections"];
    sockets["active"] = Json::UInt64(snapConnectionsActive);
    sockets["accepted"] = Json::UInt64(snapConnectionsAccepted);
    sockets["closed"] = Json::UInt64(snapConnectionsClosed);
    sockets["reused_rejected"] = Json::UInt64(snapReusedRejected);
    sockets["socket_option_callbacks"] = Json::UInt64(snapSocketOptionCallbacks);
    sockets["socket_option_failures"] = Json::UInt64(snapSocketOptionFailures);
    sockets["min_send_buffer"] = snapMinSendBuffer;
    sockets["max_send_buffer"] = snapMaxSendBuffer;

    value["recent_requests"] = Json::Value(Json::arrayValue);
    for (const auto& record : snapRecent) value["recent_requests"].append(record.ToJson());
    value["shutdown"]["graceful"] = snapShutdownGraceful;
    value["shutdown"]["idle"] = snapShutdownIdle;
    return value;
}

Json::Value RequestRunner::TelemetryReport() const {
    const bool isReady = ready_.load();
    auto latestLog = DefaultServerLog().LatestEntry();

    // 1. Snapshot IPC status outside all mutexes.
    const auto snapClients = workerPool_.SnapshotClients();
    std::vector<host::InferenceClientSnapshot> workerIpcSnaps(snapClients.size());
    for (size_t i = 0; i < snapClients.size(); ++i) {
        if (snapClients[i]) workerIpcSnaps[i] = snapClients[i]->Snapshot();
        else workerIpcSnaps[i].status = wire::DomainStatus::Closed;
    }

    TelemetrySnapshot snap;
    snap.isReady = isReady;
    snap.latestLog = std::move(latestLog);
    const auto pdMetrics = workerPool_.SnapshotPdMetrics();
    snap.pdRouted = pdMetrics.routed;
    snap.pdBypassed = pdMetrics.bypassed;
    snap.pdFallback = pdMetrics.fallback;
    snap.pdLastTransferBytes = pdMetrics.lastTransferBytes;
    snap.pdLastTransferMs = static_cast<double>(pdMetrics.lastTransferUs) / 1000.0;

    // 2. Copy config fields under configMutex_.
    std::vector<std::string> ppDevices;
    {
        std::lock_guard<std::mutex> lock(configMutex_);
        snap.initFailed = initFailed_;
        snap.initStage = initStage_;
        snap.initDetail = initDetail_;
        snap.modelId = options_.modelId;
        snap.backend = options_.backend;
        snap.kvType = options_.kvType;
        snap.maxContextTokens = chat_.maxContextTokens;
        snap.maxNewTokens = chat_.maxNewTokens;
        snap.totalMaxSessions = options_.TotalMaxSessions();
        snap.perWorkerSessions = options_.maxSessions;
        snap.totalSlotCap = options_.TotalSessionCapacity();
        snap.dpSize = options_.WorkerCount();
        const auto ppInfo = detail::ReadPpTopologyEnv(options_.env);
        snap.ppEnabled = ppInfo.Enabled();
        if (snap.ppEnabled) {
            snap.ppDevices = ppInfo.devices;
            ppDevices = ppInfo.devices;
            snap.ppStageLayers = ppInfo.stageLayers;
        }
        snap.pdMode = options_.IsPdMode();
        if (snap.pdMode) {
            snap.prefillWorkers = options_.pdPrefillDeviceSelectors.size();
            snap.decodeWorkers = options_.pdDecodeDeviceSelectors.size();
            snap.pdMinPrefillTokens = options_.pdMinPrefillTokens;
        }
        snap.maxDecodeBatchSize = options_.maxDecodeBatchSize;
        snap.prefillChunkSize = chat_.prefillChunkSize;
        snap.host = options_.host;
        snap.port = options_.port;
        snap.reuseSessions = options_.reuseSessions;
    }

    // 3. Copy active requests & recent records under requestMutex_.
    {
        std::lock_guard<std::mutex> lock(requestMutex_);
        const auto now = Clock::now();
        snap.totalRequestsServed = completed_ + failed_;
        snap.activeSlots.reserve(active_.size());
        for (const auto& entry : active_) {
            const auto& rec = entry.second.record;
            const auto& run = entry.second.run;
            if (rec.status != "running") continue;
            TelemetryActiveSnap a;
            a.workerIndex = rec.workerIndex;
            a.hasFirstToken = rec.hasFirstToken;
            a.requestId = rec.id;
            a.sessionId = rec.sessionId;
            a.sessionLocked = rec.sessionLocked;
            a.liveTokens = run ? std::max(rec.liveTokens, run->LiveTokens()) : rec.liveTokens;
            a.maxNewTokens = rec.maxNewTokens;
            a.promptTokens = rec.promptTokens;
            a.cachedPromptTokens = rec.cachedPromptTokens;
            if (rec.hasFirstToken && run) {
                const int64_t lastNs = run->LastTokenAtNs();
                if (lastNs > 0 && (now - Clock::time_point(Clock::duration(lastNs))) < 2500ms) {
                    a.liveDecodeTps = run->LiveDecodeTokPerS();
                }
            }
            a.prefillTokPerS = rec.prefillTokPerS;
            a.ttftMs = rec.ttftMs;
            a.elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - rec.startedAt).count();
            snap.activeSlots.push_back(std::move(a));
        }
        snap.recentReversed.reserve(recent_.size());
        for (auto it = recent_.rbegin(); it != recent_.rend(); ++it) {
            snap.recentReversed.push_back(*it);
        }
    }

    // 4. Copy pool data under poolMutex_.
    auto poolData = workerPool_.CaptureTelemetryData(workerIpcSnaps, snap.activeSlots);
    snap.workerCount = poolData.workerCount;
    if (poolData.workerCount > 0) snap.dpSize = poolData.workerCount;
    snap.totalIdleCached = poolData.totalIdleCached;
    snap.prefixHits = poolData.totalPrefixHits;
    snap.cachedPromptTokens = poolData.totalCachedPromptTokens;
    snap.cachedSlots = std::move(poolData.cachedSlots);
    snap.workers = std::move(poolData.workers);
    if (snap.pdMode) {
        for (size_t wi = 0; wi < snap.workers.size(); ++wi) {
            if (wi < workerIpcSnaps.size() && workerIpcSnaps[wi].status == wire::DomainStatus::Ready) {
                if (snap.workers[wi].role == WorkerRole::Prefill) ++snap.healthyPrefillWorkers;
                if (snap.workers[wi].role == WorkerRole::Decode) ++snap.healthyDecodeWorkers;
            }
        }
    }

    // 5. Populate telemetry-owned fields (including per-worker LUIDs) under telemetryMutex_.
    telemetry_.PopulateSnapshot(snap, poolData.workerLogSources, ppDevices, poolData.fallbackUsmDeviceBytes);

    // 6. Serialize JSON completely outside all mutexes.
    Json::Value report = ServerTelemetryCollector::SerializeTelemetrySnapshot(snap);
    report["runtime"] = GetRuntimeStatusJson();
    Json::Value stateCache = GetCacheStatusJson();
    const Json::Value entriesRoot = GetCacheEntriesJson();
    Json::Value entriesArr(Json::arrayValue);
    if (entriesRoot.isMember("entries") && entriesRoot["entries"].isArray()) {
        const Json::ArrayIndex cap = std::min<Json::ArrayIndex>(entriesRoot["entries"].size(), 64u);
        for (Json::ArrayIndex i = 0; i < cap; ++i) {
            entriesArr.append(entriesRoot["entries"][i]);
        }
    }
    stateCache["entries"] = std::move(entriesArr);
    report["state_cache"] = std::move(stateCache);
    return report;
}
// ---------------------------------------------------------------------------
// Runtime Lifecycle (VRAM Yield / Resume) & Session State Cache Control Plane
// ---------------------------------------------------------------------------

void RequestRunner::InitStateCacheAndLifecycle() {
    StateCacheConfig cacheCfg;
    cacheCfg.ramBytes = static_cast<size_t>(options_.cacheRamMb) << 20;
    cacheCfg.diskBytes = static_cast<size_t>(options_.cacheDiskMb) << 20;
    cacheCfg.enabled = (cacheCfg.ramBytes > 0 || cacheCfg.diskBytes > 0);
    cacheCfg.diskMinTokens = static_cast<size_t>(options_.cacheDiskMinTokens);
    if (!options_.cacheDir.empty()) {
        cacheCfg.diskDir = options_.cacheDir;
    } else {
        const auto cfgPath = options_.configFile.empty() ? DefaultConfigPath() : options_.configFile;
        const auto parent = cfgPath.has_parent_path() ? cfgPath.parent_path() : std::filesystem::current_path();
        cacheCfg.diskDir = parent / "state-cache";
    }
    if (!aila::env::read_flag("AILA_STATE_FILE_TRANSFER", true)) {
        cacheCfg.directFileThresholdBytes = static_cast<size_t>(-1);
    }
    workerPool_.ConfigureStateCache(
        std::move(cacheCfg),
        options_.modelId + "|" + options_.backend + "|" + options_.kvType);

    uint64_t marginMb = 512;
    if (const auto raw = ReadProcessEnvUtf8("AILA_VRAM_YIELD_PREFLIGHT_MARGIN_MB")) {
        try {
            const auto parsed = std::stoull(*raw);
            if (parsed <= 65536) marginMb = parsed;
        } catch (...) {}
    }
    runtimeLifecycle_.SetDefaultAutoResume(options_.vramYieldAutoResume);
    runtimeLifecycle_.SetPreflightMarginBytes(marginMb << 20);

    RuntimeLifecycleHooks hooks;
    hooks.activeRequestCount = [this]() -> size_t {
        return ActiveInferenceCount() + mediaJobs_.ActiveCount();
    };
    hooks.cancelActiveRequests = [this](const std::string& reason) {
        std::vector<std::shared_ptr<RequestRun>> runs;
        {
            std::lock_guard<std::mutex> lock(requestMutex_);
            for (const auto& entry : active_) {
                if (entry.second.run) runs.push_back(entry.second.run);
            }
        }
        for (auto& r : runs) {
            r->Cancel(reason);
        }
        mediaJobs_.RequestCancelAll();
    };
    hooks.preserveSessions = [this](const YieldRequest& req) -> SessionPreserveSummary {
        return workerPool_.PreserveAllCachedSessionsForYield(req);
    };
    hooks.shutdownWorkers = [this](YieldScope scope, std::string& errOut) -> bool {
        return ShutdownWorkersForScope(scope, 30s, errOut);
    };
    hooks.releaseKvAndTrimWorkers = [this](YieldScope scope, std::string& errOut) -> bool {
        if (scope == YieldScope::Media) return true;
        return workerPool_.ReleaseAllCachedSessionsAndTrim(15s, errOut);
    };
    hooks.respawnWorkers = [this](YieldLevel level,
                                  YieldScope scope,
                                  RestoreSessionPolicy policy,
                                  size_t& restoredOut,
                                  std::string& errOut) -> bool {
        restoredOut = 0;
        if (level == YieldLevel::FullVramYield) {
            // Stop background OS page-cache prewarming immediately so the spawning worker gets 100% disk I/O
            // while immediately hitting all shards already warmed into OS Standby Page Cache.
            weightPrefetcher_.CancelAndJoin();
            if (!LaunchWorkersForScope(scope, stopping_, nullptr, false, errOut)) {
                return false;
            }
        }
        if (policy != RestoreSessionPolicy::None && scope != YieldScope::Media) {
            restoredOut = workerPool_.RestoreYieldPreservedSessions(policy, 60s);
        }
        return true;
    };
    hooks.probeVram = [this]() -> VramObservation {
        return ProbeVramObservation();
    };
    runtimeLifecycle_.SetHooks(std::move(hooks));
}

bool RequestRunner::PostControlJob(std::function<void()> job) {
    return controlPool_.Post(std::move(job));
}

EnsureActiveResult RequestRunner::EnsureRuntimeActiveForRequest(std::chrono::milliseconds waitBudget) {
    return runtimeLifecycle_.EnsureActiveForRequest(waitBudget);
}

bool RequestRunner::HasPlannedMediaModality(MediaKind kind) const {
    std::lock_guard<std::mutex> lock(configMutex_);
    switch (kind) {
        case MediaKind::Asr: return plannedModalities_.asr;
        case MediaKind::Align: return plannedModalities_.align;
        case MediaKind::Tts: return plannedModalities_.tts;
        case MediaKind::Vision: return plannedModalities_.yolo;
    }
    return false;
}

void RequestRunner::CheckMediaAdmissionOrThrow() const {
    const auto powerState = runtimeLifecycle_.StateFast();
    if (powerState == RuntimePowerState::Draining || powerState == RuntimePowerState::Suspending) {
        throw ApiError(503, "runtime_suspending", "Runtime is yielding GPU VRAM; retry shortly");
    }
    if (powerState == RuntimePowerState::Suspended) {
        const auto rtSnap = runtimeLifecycle_.Status();
        if (rtSnap.yieldScope == YieldScope::Llm) {
            return; // Media workers were not yielded.
        }
        if (runtimeLifecycle_.IsAutoResumeBlocked()) {
            throw ApiError(503, "runtime_suspended",
                "Runtime GPU VRAM is yielded" +
                (rtSnap.reason.empty() ? std::string{} : (" (reason=" + rtSnap.reason + ")")) +
                "; call POST /api/runtime/resume to wake");
        }
    }
}

VramObservation RequestRunner::ProbeVramObservation() {
    VramObservation obs;
    try {
        std::vector<std::string> luids = telemetry_.BuildEffectiveL0LuidOrder(workerPool_.SnapshotLogSources());
        if (luids.empty()) {
            std::lock_guard<std::mutex> lock(configMutex_);
            luids = lastKnownL0Luids_;
        }
        HardwareSnapshot raw;
        {
            std::lock_guard<std::mutex> lock(vramProbeMutex_);
            if (!vramProbeSampler_) {
                vramProbeSampler_ = std::make_unique<SystemTelemetrySampler>();
            }
            raw = vramProbeSampler_->Sample();
        }
        const HardwareSnapshot filtered = FilterAndOrderHardwareGpus(
            raw, luids, ServerTelemetryCollector::HasUserTelemetryGpuOverride());
        const uint64_t budget = filtered.vramBudgetBytes > 0
            ? filtered.vramBudgetBytes
            : filtered.vramTotalBytes;
        if (budget > 0) {
            obs.valid = true;
            obs.usedBytes = filtered.vramUsedBytes;
            obs.budgetBytes = budget;
            obs.availableBytes = budget > filtered.vramUsedBytes
                ? (budget - filtered.vramUsedBytes) : 0;
        }
    } catch (...) {
        obs.valid = false;
    }
    return obs;
}

Json::Value RequestRunner::SerializeRuntimeLifecycleStatus(const RuntimeLifecycleStatus& st) {
    Json::Value out(Json::objectValue);
    out["state"] = std::string(ToString(st.state));
    out["yield_level"] = static_cast<int>(st.yieldLevel);
    out["yield_level_name"] = std::string(ToString(st.yieldLevel));
    out["yield_scope"] = std::string(ToString(st.yieldScope));
    out["snapshot_tier"] = std::string(ToString(st.snapshotTier));
    out["auto_resume"] = st.autoResume;
    out["lease_id"] = st.leaseId;
    out["reason"] = st.reason;
    out["lease_expires_at_ms"] = Json::UInt64(st.leaseExpiresAtMs);
    out["lease_remaining_ms"] = Json::UInt64(st.leaseRemainingMs);
    out["suspended_at_ms"] = Json::UInt64(st.suspendedAtMs);
    out["last_resume_ms"] = Json::UInt64(st.lastResumeMs);
    out["preserved_sessions"] = Json::UInt64(st.preservedSessions);
    out["last_restored_sessions"] = Json::UInt64(st.lastRestoredSessions);
    out["exported_bytes"] = Json::UInt64(st.exportedBytes);
    out["vram_before_bytes"] = Json::UInt64(st.vramBeforeBytes);
    out["vram_after_bytes"] = Json::UInt64(st.vramAfterBytes);
    out["vram_reclaimed_bytes"] = Json::UInt64(st.vramReclaimedBytes);
    out["required_resume_vram_bytes"] = Json::UInt64(st.requiredResumeVramBytes);
    out["yield_count"] = Json::UInt64(st.yieldCount);
    out["resume_count"] = Json::UInt64(st.resumeCount);
    if (!st.lastError.empty()) {
        out["last_error"] = st.lastError;
    }
    return out;
}

static Json::Value SerializeWeightPrefetchStatus(const WeightPrefetchStatus& p) {
    Json::Value out(Json::objectValue);
    out["state"] = std::string(ToString(p.state));
    out["files_total"] = Json::UInt64(p.filesTotal);
    out["files_done"] = Json::UInt64(p.filesDone);
    out["bytes_total"] = Json::UInt64(p.bytesTotal);
    out["bytes_prefetched"] = Json::UInt64(p.bytesPrefetched);
    out["elapsed_ms"] = Json::UInt64(p.elapsedMs);
    out["avail_ram_bytes"] = Json::UInt64(p.availRamBytes);
    if (!p.lastError.empty()) {
        out["last_error"] = p.lastError;
    }
    return out;
}

Json::Value RequestRunner::GetRuntimeStatusJson() const {
    Json::Value out = SerializeRuntimeLifecycleStatus(runtimeLifecycle_.Status());
    out["prefetch"] = SerializeWeightPrefetchStatus(weightPrefetcher_.Snapshot());
    return out;
}

Json::Value RequestRunner::HandleRuntimePrefetch(std::string_view body, int& httpStatusOut) {
    bool cancel = false;
    WeightPrefetchOptions opts;
    if (!body.empty()) {
        StrictJsonParseOptions parseOpts;
        parseOpts.maxBytes = 64 * 1024;
        const Json::Value json = ParseStrictJsonObject(body, parseOpts);
        if (json.isMember("cancel")) {
            if (!json["cancel"].isBool()) {
                throw ApiError(400, "invalid_parameter", "cancel must be boolean", "cancel");
            }
            cancel = json["cancel"].asBool();
        }
        if (json.isMember("min_free_ram_mb")) {
            if (!json["min_free_ram_mb"].isUInt64()) {
                throw ApiError(400, "invalid_parameter", "min_free_ram_mb must be a non-negative integer", "min_free_ram_mb");
            }
            const uint64_t mb = json["min_free_ram_mb"].asUInt64();
            if (mb > 1048576ULL) {
                throw ApiError(400, "invalid_parameter", "min_free_ram_mb exceeds maximum", "min_free_ram_mb");
            }
            opts.minFreeRamBytes = mb << 20;
        }
        if (json.isMember("max_bytes")) {
            if (!json["max_bytes"].isUInt64()) {
                throw ApiError(400, "invalid_parameter", "max_bytes must be a non-negative integer", "max_bytes");
            }
            opts.maxBytes = json["max_bytes"].asUInt64();
        }
    }

    Json::Value out(Json::objectValue);
    out["ok"] = true;
    if (cancel) {
        weightPrefetcher_.CancelAndJoin();
        httpStatusOut = 200;
        out["prefetch"] = SerializeWeightPrefetchStatus(weightPrefetcher_.Snapshot());
        return out;
    }

    std::vector<std::filesystem::path> dirs;
    if (!options_.modelDirectory.empty()) dirs.push_back(options_.modelDirectory);
    if (const auto dfDir = ReadProcessEnvUtf8("AILA_DFLASH2_MODEL"); dfDir && !dfDir->empty()) {
        const auto p = std::filesystem::u8path(*dfDir);
        if (p != options_.modelDirectory) {
            dirs.push_back(p);
        }
    }
    bool alreadyRunning = false;
    const auto st = weightPrefetcher_.Start(std::move(dirs), opts, &alreadyRunning);
    httpStatusOut = (st.state == WeightPrefetchState::Running) ? 202 : 200;
    out["already_running"] = alreadyRunning;
    out["prefetch"] = SerializeWeightPrefetchStatus(st);
    return out;
}

LifecycleOpResult RequestRunner::HandleRuntimeYield(std::string_view body) {
    YieldRequest req;
    // Leave req.autoResume unset unless explicitly specified so RuntimeLifecycleController
    // can apply the default policy (reason present -> false, otherwise server default).

    if (!body.empty()) {
        StrictJsonParseOptions parseOpts;
        parseOpts.maxBytes = 64 * 1024;
        const Json::Value json = ParseStrictJsonObject(body, parseOpts);
        if (json.isMember("level")) {
            if (json["level"].isInt() || json["level"].isUInt()) {
                const int lv = json["level"].asInt();
                if (lv == 1) req.level = YieldLevel::KvOnly;
                else if (lv == 2) req.level = YieldLevel::FullVramYield;
                else throw ApiError(400, "invalid_parameter", "level must be 1 or 2", "level");
            } else if (json["level"].isString()) {
                const auto parsed = ParseYieldLevel(json["level"].asString());
                if (!parsed) throw ApiError(400, "invalid_parameter", "level must be 1/kv_only or 2/full_vram_yield", "level");
                req.level = *parsed;
            } else {
                throw ApiError(400, "invalid_parameter", "level must be integer or string", "level");
            }
        }
        if (json.isMember("scope")) {
            if (!json["scope"].isString()) throw ApiError(400, "invalid_parameter", "scope must be string", "scope");
            const auto parsed = ParseYieldScope(json["scope"].asString());
            if (!parsed) throw ApiError(400, "invalid_parameter", "scope must be all, llm, or media", "scope");
            req.scope = *parsed;
        }
        if (json.isMember("drain_policy")) {
            if (!json["drain_policy"].isString()) throw ApiError(400, "invalid_parameter", "drain_policy must be string", "drain_policy");
            const auto parsed = ParseDrainPolicy(json["drain_policy"].asString());
            if (!parsed) throw ApiError(400, "invalid_parameter", "drain_policy must be wait or cancel", "drain_policy");
            req.drainPolicy = *parsed;
        }
        if (json.isMember("cancel_on_drain_timeout")) {
            if (!json["cancel_on_drain_timeout"].isBool()) throw ApiError(400, "invalid_parameter", "cancel_on_drain_timeout must be boolean", "cancel_on_drain_timeout");
            req.cancelOnDrainTimeout = json["cancel_on_drain_timeout"].asBool();
        }
        if (json.isMember("drain_timeout_ms")) {
            const auto& v = json["drain_timeout_ms"];
            if (!v.isUInt64()) {
                throw ApiError(400, "invalid_parameter", "drain_timeout_ms must be a non-negative integer", "drain_timeout_ms");
            }
            const uint64_t rawMs = v.asUInt64();
            if (rawMs > 600000u) {
                throw ApiError(400, "invalid_parameter", "drain_timeout_ms must be between 0 and 600000", "drain_timeout_ms");
            }
            req.drainTimeoutMs = rawMs;
        }
        if (json.isMember("allow_state_loss")) {
            if (!json["allow_state_loss"].isBool()) throw ApiError(400, "invalid_parameter", "allow_state_loss must be boolean", "allow_state_loss");
            req.allowStateLoss = json["allow_state_loss"].asBool();
        }
        if (json.isMember("snapshot_tier")) {
            if (!json["snapshot_tier"].isString()) throw ApiError(400, "invalid_parameter", "snapshot_tier must be string", "snapshot_tier");
            const auto parsed = ParseYieldSnapshotTier(json["snapshot_tier"].asString());
            if (!parsed) throw ApiError(400, "invalid_parameter", "snapshot_tier must be auto, ram, or disk", "snapshot_tier");
            req.snapshotTier = *parsed;
        }
        if (json.isMember("auto_resume")) {
            if (!json["auto_resume"].isBool()) throw ApiError(400, "invalid_parameter", "auto_resume must be boolean", "auto_resume");
            req.autoResume = json["auto_resume"].asBool();
        }
        if (json.isMember("lease_ttl_ms")) {
            const auto& v = json["lease_ttl_ms"];
            if (!v.isUInt64()) {
                throw ApiError(400, "invalid_parameter", "lease_ttl_ms must be a non-negative integer", "lease_ttl_ms");
            }
            const uint64_t rawTtl = v.asUInt64();
            if (rawTtl > 86400000u) {
                throw ApiError(400, "invalid_parameter", "lease_ttl_ms must be between 0 and 86400000", "lease_ttl_ms");
            }
            req.leaseTtlMs = rawTtl;
            req.leaseTtlExplicit = true;
        }
        if (json.isMember("reason")) {
            if (!json["reason"].isString()) throw ApiError(400, "invalid_parameter", "reason must be string", "reason");
            req.reason = json["reason"].asString().substr(0, 256);
        }
    }
    return runtimeLifecycle_.YieldRuntime(req);
}

LifecycleOpResult RequestRunner::HandleRuntimeResume(std::string_view body) {
    ResumeRequest req;
    if (!body.empty()) {
        StrictJsonParseOptions parseOpts;
        parseOpts.maxBytes = 64 * 1024;
        const Json::Value json = ParseStrictJsonObject(body, parseOpts);
        if (json.isMember("lease_id")) {
            if (!json["lease_id"].isString()) throw ApiError(400, "invalid_parameter", "lease_id must be string", "lease_id");
            req.leaseId = json["lease_id"].asString();
        }
        if (json.isMember("force")) {
            if (!json["force"].isBool()) throw ApiError(400, "invalid_parameter", "force must be boolean", "force");
            req.force = json["force"].asBool();
        }
        if (json.isMember("restore_sessions")) {
            if (!json["restore_sessions"].isString()) throw ApiError(400, "invalid_parameter", "restore_sessions must be string", "restore_sessions");
            const auto parsed = ParseRestoreSessionPolicy(json["restore_sessions"].asString());
            if (!parsed) throw ApiError(400, "invalid_parameter", "restore_sessions must be on_demand, eager_top1, or eager_all", "restore_sessions");
            req.restoreSessions = *parsed;
        }
        if (json.isMember("timeout_ms")) {
            const auto& v = json["timeout_ms"];
            if (!v.isUInt64()) {
                throw ApiError(400, "invalid_parameter", "timeout_ms must be a non-negative integer", "timeout_ms");
            }
            const uint64_t rawTo = v.asUInt64();
            if (rawTo < 1000u || rawTo > 600000u) {
                throw ApiError(400, "invalid_parameter", "timeout_ms must be between 1000 and 600000", "timeout_ms");
            }
            req.timeoutMs = rawTo;
        }
    }
    return runtimeLifecycle_.Resume(req);
}

static uint64_t ParseCacheEntryId(const Json::Value& json) {
    if (json.isMember("id")) {
        if (json["id"].isUInt64()) return json["id"].asUInt64();
        if (json["id"].isInt64() && json["id"].asInt64() >= 0) return static_cast<uint64_t>(json["id"].asInt64());
        if (json["id"].isString()) {
            const std::string s = json["id"].asString();
            uint64_t v = 0;
            const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
            if (res.ec == std::errc{} && res.ptr == s.data() + s.size()) return v;
        }
        throw ApiError(400, "invalid_parameter", "id must be an unsigned integer", "id");
    }
    if (json.isMember("key") && json["key"].isString()) {
        const std::string s = json["key"].asString();
        uint64_t v = 0;
        const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
        if (res.ec == std::errc{} && res.ptr == s.data() + s.size()) return v;
        throw ApiError(400, "invalid_parameter", "key must be an unsigned integer entry id", "key");
    }
    throw ApiError(400, "invalid_parameter", "Missing required entry id", "id");
}

Json::Value RequestRunner::GetCacheStatusJson() const {
    const auto cfg = workerPool_.StateCacheConfigSnapshot();
    const auto stats = workerPool_.StateCacheStatsSnapshot();
    Json::Value out(Json::objectValue);
    out["enabled"] = cfg.enabled;
    out["ram_enabled"] = cfg.enabled && cfg.ramBytes > 0;
    out["disk_enabled"] = cfg.enabled && cfg.diskBytes > 0;
    out["ram_max_bytes"] = Json::UInt64(cfg.ramBytes);
    out["disk_max_bytes"] = Json::UInt64(cfg.diskBytes);
    out["disk_min_tokens"] = Json::UInt64(cfg.diskMinTokens);
    out["disk_dir"] = cfg.diskDir.u8string();
    out["ram_used_bytes"] = Json::UInt64(stats.ramBytes);
    out["ram_entries"] = Json::UInt64(stats.ramEntries);
    out["disk_used_bytes"] = Json::UInt64(stats.diskBytes);
    out["disk_entries"] = Json::UInt64(stats.diskEntries);
    out["pinned_entries"] = Json::UInt64(stats.pinnedEntries);
    out["yield_preserved_entries"] = Json::UInt64(stats.yieldPreservedEntries);
    out["restore_hits"] = Json::UInt64(stats.restoreHits);
    out["partial_restore_hits"] = Json::UInt64(stats.partialRestoreHits);
    out["restore_misses"] = Json::UInt64(stats.restoreMisses);
    out["spills_stored"] = Json::UInt64(stats.spillsStored);
    out["direct_file_spills"] = Json::UInt64(stats.directFileSpills);
    out["ram_evictions"] = Json::UInt64(stats.ramEvictions);
    out["disk_evictions"] = Json::UInt64(stats.diskEvictions);
    out["checksum_failures"] = Json::UInt64(stats.checksumFailures);
    out["restore_failures"] = Json::UInt64(stats.restoreFailures);
    out["disk_writes"] = Json::UInt64(stats.diskWrites);
    out["disk_write_failures"] = Json::UInt64(stats.diskWriteFailures);
    out["disk_reads"] = Json::UInt64(stats.diskReads);
    out["disk_pending_bytes"] = Json::UInt64(stats.diskPendingBytes);
    return out;
}

Json::Value RequestRunner::GetCacheEntriesJson() const {
    const auto entries = workerPool_.StateStore().ListEntries();
    Json::Value out(Json::objectValue);
    out["count"] = Json::UInt64(entries.size());
    Json::Value arr(Json::arrayValue);
    for (const auto& e : entries) {
        Json::Value item(Json::objectValue);
        item["id"] = Json::UInt64(e.id);
        item["key"] = std::to_string(e.id);
        item["in_ram"] = e.inRam;
        item["on_disk"] = e.onDisk;
        item["tier"] = e.inRam ? (e.onDisk ? "ram+disk" : "ram") : "disk";
        item["truncation_mode"] = std::string(aila::state::ToString(e.truncationMode));
        item["token_count"] = Json::UInt64(e.tokenCount);
        item["byte_size"] = Json::UInt64(e.payloadBytes);
        item["hit_count"] = Json::UInt64(e.hitCount);
        item["pinned"] = e.pinned;
        item["yield_preserved"] = e.yieldPreserved;
        item["has_draft_state"] = e.hasDraftState;
        item["checkpoint_count"] = Json::UInt64(e.checkpointCount);
        item["created_at_ms"] = Json::UInt64(e.createdAtMs);
        item["last_used_seq"] = Json::UInt64(e.lastUsedSeq);
        arr.append(std::move(item));
    }
    out["entries"] = std::move(arr);
    return out;
}

Json::Value RequestRunner::HandleCacheFlush() {
    const auto res = workerPool_.StateStore().FlushAllToDisk(true);
    workerPool_.FlushStateCache();
    Json::Value out(Json::objectValue);
    out["ok"] = true;
    out["scheduled_count"] = Json::UInt64(res.scheduledCount);
    out["flushed_bytes"] = Json::UInt64(res.flushedBytes);
    out["status"] = GetCacheStatusJson();
    return out;
}

Json::Value RequestRunner::HandleCachePin(std::string_view body) {
    StrictJsonParseOptions parseOpts;
    parseOpts.maxBytes = 64 * 1024;
    const Json::Value json = ParseStrictJsonObject(body, parseOpts);
    const uint64_t id = ParseCacheEntryId(json);
    bool pinned = true;
    if (json.isMember("pinned")) {
        if (!json["pinned"].isBool()) {
            throw ApiError(400, "invalid_parameter", "pinned must be boolean", "pinned");
        }
        pinned = json["pinned"].asBool();
    }
    if (!workerPool_.StateStore().SetPinned(id, pinned)) {
        throw ApiError(404, "not_found", "Cache entry not found");
    }
    Json::Value out(Json::objectValue);
    out["ok"] = true;
    out["id"] = Json::UInt64(id);
    out["pinned"] = pinned;
    return out;
}

Json::Value RequestRunner::HandleCacheEvict(std::string_view body) {
    StrictJsonParseOptions parseOpts;
    parseOpts.maxBytes = 64 * 1024;
    const Json::Value json = ParseStrictJsonObject(body, parseOpts);
    bool includePinned = false;
    if (json.isMember("include_pinned")) {
        if (!json["include_pinned"].isBool()) {
            throw ApiError(400, "invalid_parameter", "include_pinned must be boolean", "include_pinned");
        }
        includePinned = json["include_pinned"].asBool();
    }
    bool evictAll = false;
    if (json.isMember("all")) {
        if (!json["all"].isBool()) {
            throw ApiError(400, "invalid_parameter", "all must be boolean", "all");
        }
        evictAll = json["all"].asBool();
    }
    if (evictAll) {
        StateClearScope scope = StateClearScope::All;
        if (json.isMember("scope") && json["scope"].isString()) {
            const std::string sc = json["scope"].asString();
            if (sc == "ram") scope = StateClearScope::Ram;
            else if (sc == "disk") scope = StateClearScope::Disk;
        }
        const auto res = workerPool_.StateStore().Clear(scope, includePinned);
        Json::Value out(Json::objectValue);
        out["ok"] = true;
        out["evicted"] = Json::UInt64(res.evictedCount);
        out["freed_ram_bytes"] = Json::UInt64(res.freedRamBytes);
        out["freed_disk_bytes"] = Json::UInt64(res.freedDiskBytes);
        return out;
    }
    const uint64_t id = ParseCacheEntryId(json);
    if (!workerPool_.StateStore().Evict(id, includePinned)) {
        throw ApiError(404, "not_found", "Cache entry not found");
    }
    Json::Value out(Json::objectValue);
    out["ok"] = true;
    out["evicted"] = Json::UInt64(1);
    return out;
}

Json::Value RequestRunner::HandleCacheDelete(std::string_view key, bool includePinned) {
    Json::Value out(Json::objectValue);
    out["ok"] = true;
    if (!key.empty()) {
        uint64_t id = 0;
        const auto res = std::from_chars(key.data(), key.data() + key.size(), id);
        if (res.ec != std::errc{} || res.ptr != key.data() + key.size()) {
            throw ApiError(400, "invalid_parameter", "key must be an unsigned integer entry id", "key");
        }
        out["evicted"] = Json::UInt64(workerPool_.StateStore().Evict(id, includePinned) ? 1 : 0);
    } else {
        const auto res = workerPool_.StateStore().Clear(StateClearScope::All, includePinned);
        out["evicted"] = Json::UInt64(res.evictedCount);
        out["freed_ram_bytes"] = Json::UInt64(res.freedRamBytes);
        out["freed_disk_bytes"] = Json::UInt64(res.freedDiskBytes);
    }
    return out;
}

} // namespace aila::server

