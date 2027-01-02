#include "inference/Scheduler.hpp"
#include "inference/RuntimeFault.hpp"
#include "base/EnvUtils.hpp"
#include "base/GpuWatchdog.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdlib>
#include <limits>
#include <deque>
#include <list>
#include <string_view>
#include <thread>
#include <utility>

namespace aila::inference {
namespace {

constexpr size_t MaxErrorBytes = detail::RuntimeFaultRecord::MaxMessageBytes;

std::string_view BoundedError(std::string_view error) noexcept {
    size_t count = std::min(error.size(), MaxErrorBytes);
    // Do not truncate in the middle of a UTF-8 sequence.
    if (count < error.size()) {
        while (count && (static_cast<unsigned char>(error[count]) & 0xc0) == 0x80) --count;
    }
    return error.substr(0, count);
}

void ValidateOptions(const SchedulerOptions& options) {
    if (options.maxActiveRequests == 0 || options.maxOutstandingRequests == 0 ||
        options.maxActiveRequests > options.maxOutstandingRequests ||
        options.maxDecodeBatchSize == 0 || options.maxDecodeBatchSize > MaxDecodeBatchSize ||
        options.maxDecodeBatchSize > options.maxActiveRequests ||
        options.maxPromptTokens == 0 || options.maxGeneratedTokens == 0 ||
        options.maxStopTokenIds == 0 ||
        options.maxOutstandingTokens == 0 || options.maxPrefillChunkSize <= 0 ||
        options.maxBufferedTokensPerRequest == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "Scheduler limits must be positive, active <= outstanding, and decode batch <= active and 4");
    }
}

} // namespace

namespace detail {

struct AdmissionCredit {
    std::weak_ptr<SchedulerState> scheduler;
    size_t tokens = 0;
    size_t cacheBytes = 0;
    bool held = false;
    ~AdmissionCredit();
};

struct BufferedToken {
    int tokenId = -1;
    RequestStatus status = RequestStatus::Decode;
    size_t promptTokensProcessed = 0;
};

struct ScheduledRequestState {
    explicit ScheduledRequestState(size_t bufferCapacity) : buffer(bufferCapacity) {
        snapshot.error.reserve(MaxErrorBytes);
    }

    void Cancel(RequestEndReason reason) noexcept;
    void Detach() noexcept;

    mutable std::mutex mutex;
    std::condition_variable changed;
    std::weak_ptr<SchedulerState> scheduler;
    std::unique_ptr<AdmissionCredit> credit;
    std::shared_ptr<RequestState> request;
    const void* decodeBatchKey = nullptr; // Immutable, captured outside scheduler/stream locks.
    bool activeSlot = false; // Protected by the scheduler queue mutex.
    std::vector<BufferedToken> buffer;
    size_t bufferHead = 0;
    size_t buffered = 0;
    uint64_t deliveredTokens = 0;
    size_t maxNewTokens = 0;
    size_t promptTokens = 0;
    ScheduledRequestSnapshot snapshot;
    std::function<void()> onReady;
    std::atomic<RequestEndReason> cancellation{RequestEndReason::None};
    bool terminalReady = false;
    bool detached = false;
};

struct SchedulerState : std::enable_shared_from_this<SchedulerState> {
    explicit SchedulerState(SchedulerOptions value) : options(std::move(value)) {}

    ~SchedulerState() {
        // A logging callback may destroy the Scheduler on its own worker.
        // The worker's strong reference then keeps all state alive until Run
        // has finished. There is nothing left to execute when this detaches.
        if (worker.joinable()) worker.detach();
    }

    void Start() {
        auto self = shared_from_this();
        worker = std::thread([self] { self->Run(); });
        workerId = worker.get_id();
    }

    void CheckAccepting() const {
        fault.CheckUsable();
        if (stopping) throw Error(ErrorCode::SchedulerStopped, "Scheduler has been shut down");
    }

    void Shutdown() noexcept {
        std::array<std::shared_ptr<ScheduledRequestState>, MaxDecodeBatchSize * 2> runningRequests;
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            runningRequests = running;
        }
        for (const auto& entry : runningRequests) {
            if (entry) entry->Cancel(RequestEndReason::SchedulerStopped);
        }
        changed.notify_all();
        // Check before acquiring joinMutex: an external join may already be
        // waiting for this callback to return.
        if (std::this_thread::get_id() == workerId) return;
        std::lock_guard<std::mutex> lock(joinMutex);
        if (worker.joinable()) worker.join();
    }

    void Fault(std::string_view message) noexcept {
        std::array<std::shared_ptr<ScheduledRequestState>, MaxDecodeBatchSize * 2> runningRequests;
        {
            std::lock_guard<std::mutex> lock(mutex);
            fault.Record(message);
            runningRequests = running;
        }
        for (const auto& entry : runningRequests) {
            if (entry) entry->Cancel(RequestEndReason::RuntimeFault);
        }
        changed.notify_all();
    }

    // No external code runs while either the queue or stream mutex is held.
    // Terminal storage is independent of the token ring and pre-reserved.
    void Complete(const std::shared_ptr<ScheduledRequestState>& entry,
                  RequestStatus status, RequestEndReason reason,
                  std::optional<ErrorCode> errorCode, std::string_view error,
                  size_t promptTokensProcessed,
                  std::optional<int> stopTokenId = std::nullopt) noexcept {
        std::shared_ptr<RequestState> finishedRequest;
        {
            std::lock_guard<std::mutex> lock(entry->mutex);
            finishedRequest = std::move(entry->request);
        }
        // Request::Step has already drained any submitted device work. Drop
        // model/session ownership before exposing the terminal to readers.
        finishedRequest.reset();

        std::unique_ptr<AdmissionCredit> releasedCredit;
        std::vector<BufferedToken> releasedBuffer;
        {
            // Linearize completion with lifecycle faults. A terminal published
            // before Fault remains final; a still-unpublished terminal fails
            // with the domain's first diagnosis, including a concurrent fault.
            std::lock_guard<std::mutex> queueLock(mutex);
            std::lock_guard<std::mutex> lock(entry->mutex);
            if (entry->terminalReady) return;
            // A reader can return the admission credit as soon as this terminal
            // is visible. Retire the active slot in the same queue transaction
            // so Snapshot never counts an active request without its credit,
            // even while another completed batch row is still being destroyed.
            if (entry->activeSlot) {
                entry->activeSlot = false;
                --activeRequests;
            }
            if (fault.Faulted()) {
                status = RequestStatus::Failed;
                reason = RequestEndReason::RuntimeFault;
                errorCode = ErrorCode::RuntimeFault;
                error = fault.Message();
            }
            auto& snapshot = entry->snapshot;
            snapshot.status = status;
            snapshot.endReason = reason;
            snapshot.stopTokenId = (status == RequestStatus::Completed && reason == RequestEndReason::StopToken)
                ? stopTokenId : std::nullopt;
            snapshot.promptTokensProcessed = promptTokensProcessed;
            snapshot.errorCode = errorCode;
            const auto bounded = BoundedError(error);
            snapshot.error.clear();
            if (!bounded.empty()) snapshot.error.assign(bounded.data(), bounded.size());
            entry->terminalReady = true;
            if (entry->detached) {
                releasedCredit = std::move(entry->credit);
                releasedBuffer.swap(entry->buffer);
                entry->buffered = 0;
                snapshot.bufferedTokens = 0;
            }
        }
        std::vector<BufferedToken>().swap(releasedBuffer);
        releasedCredit.reset();
        entry->changed.notify_all();
        if (entry->onReady) {
            try { entry->onReady(); } catch (...) {}
        }
    }

    std::shared_ptr<RequestState> PrepareOneWithState(
        const std::shared_ptr<ScheduledRequestState>& entry, size_t& processed,
        bool domainFaulted, bool shutdown) {
        if (domainFaulted) entry->Cancel(RequestEndReason::RuntimeFault);
        else if (shutdown) entry->Cancel(RequestEndReason::SchedulerStopped);

        std::shared_ptr<RequestState> request;
        bool full = false;
        {
            std::lock_guard<std::mutex> lock(entry->mutex);
            request = entry->request;
            processed = entry->snapshot.promptTokensProcessed;
            // Finalizing cannot emit another token; a full ring must not
            // turn successful finalization into slow-consumer cancellation.
            full = !entry->detached && entry->buffered == entry->buffer.size() &&
                   entry->snapshot.status != RequestStatus::Finalizing;
        }
        if (full) entry->Cancel(RequestEndReason::OutputBackpressure);
        // Pending-cancel maintenance must never execute a token-producing step.
        if (entry->cancellation.load(std::memory_order_acquire) != RequestEndReason::None) {
            request->Cancel();
        }
        return request;
    }

    std::shared_ptr<RequestState> PrepareOne(
        const std::shared_ptr<ScheduledRequestState>& entry, size_t& processed) {
        bool domainFaulted = false;
        bool shutdown = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            domainFaulted = fault.Faulted();
            shutdown = stopping;
        }
        return PrepareOneWithState(entry, processed, domainFaulted, shutdown);
    }

    bool PublishOne(const std::shared_ptr<ScheduledRequestState>& entry,
                    std::shared_ptr<RequestState>& request,
                    const StepResult& step, const RequestProgress& progress) {
        const size_t processed = progress.promptTokensProcessed;
        if (IsTerminal(step.status)) {
            RequestStatus status = step.status;
            RequestEndReason reason = RequestEndReason::Failed;
            auto errorCode = progress.errorCode;
            std::string_view error = progress.ErrorMessage();
            if (errorCode == ErrorCode::RuntimeFault) {
                Fault(error);
                status = RequestStatus::Failed;
                reason = RequestEndReason::RuntimeFault;
                errorCode = ErrorCode::RuntimeFault;
            } else if (status == RequestStatus::Completed) {
                reason = progress.endReason;
            } else if (status == RequestStatus::Cancelled) {
                reason = entry->cancellation.load(std::memory_order_acquire);
                if (reason == RequestEndReason::None) reason = RequestEndReason::Cancelled;
                if (reason == RequestEndReason::OutputBackpressure) {
                    errorCode = ErrorCode::ResourceLimit;
                    error = "Request output buffer is full";
                } else if (reason == RequestEndReason::SchedulerStopped) {
                    errorCode = ErrorCode::SchedulerStopped;
                    error = "Scheduler has been shut down";
                }
            }
            request.reset();
            Complete(entry, status, reason, errorCode, error, processed, progress.stopTokenId);
            return true;
        }

        bool domainFaulted = false;
        {
            // No sample may be published after ReportRuntimeFault returns.
            // Both locks protect host-only, preallocated state; device
            // work, destruction and callbacks stay outside these locks.
            std::lock_guard<std::mutex> queueLock(mutex);
            domainFaulted = fault.Faulted();
            if (!domainFaulted) {
                std::lock_guard<std::mutex> lock(entry->mutex);
                auto& snapshot = entry->snapshot;
                snapshot.status = step.status;
                snapshot.promptTokensProcessed = processed;
                if (step.tokenId && !entry->detached) {
                    const size_t tail = (entry->bufferHead + entry->buffered) % entry->buffer.size();
                    entry->buffer[tail] = {*step.tokenId, step.status, processed};
                    ++entry->buffered;
                    ++snapshot.generatedTokens;
                    snapshot.bufferedTokens = entry->buffered;
                }
            }
        }
        if (domainFaulted) {
            // A report can arrive after Step prepared a sample, including
            // from a deferred logging callback. Retire it without publication.
            request->Cancel();
            request->Step();
            request.reset();
            Complete(entry, RequestStatus::Failed, RequestEndReason::RuntimeFault,
                     ErrorCode::RuntimeFault, {}, processed);
            return true;
        }
        entry->changed.notify_one();
        if (step.tokenId && entry->onReady) {
            try { entry->onReady(); } catch (...) {}
        }
        return false;
    }

    void FailOne(const std::shared_ptr<ScheduledRequestState>& entry,
                 std::optional<ErrorCode> code, std::string_view error) noexcept {
        std::shared_ptr<RequestState> request;
        size_t processed = 0;
        {
            std::lock_guard<std::mutex> lock(entry->mutex);
            request = entry->request;
            processed = entry->snapshot.promptTokensProcessed;
        }
        // Failures outside Step must also retire the session at a safe boundary.
        // Request::Cancel is observed before any further Forward is allowed.
        if (request) {
            request->Cancel();
            try {
                request->Step();
                processed = request->Progress().promptTokensProcessed;
            } catch (...) {}
            request.reset();
        }
        Complete(entry, RequestStatus::Failed, RequestEndReason::Failed, code, error, processed);
    }

    bool RunOne(const std::shared_ptr<ScheduledRequestState>& entry) noexcept {
        try {
            size_t processed = 0;
            auto request = PrepareOne(entry, processed);
            size_t outputSlots = 0;
            {
                std::lock_guard<std::mutex> lock(entry->mutex);
                outputSlots = entry->buffer.size() - entry->buffered;
            }
            static const int s_preempt_slice = []() -> int {
                const char* v = std::getenv("AILA_PREFILL_PREEMPT_SLICE");
                if (!v || !*v) return 2304;
                const int n = std::atoi(v);
                return (n > 0) ? std::max(256, n) : 0;
            }();
            if (s_preempt_slice > 0) {
                bool otherWork = false;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    otherWork = !waiting.empty() || !runnable.empty();
                }
                request->SetPrefillChunkCap(otherWork ? s_preempt_slice : 0);
            }
            const auto step = request->Step(outputSlots);
            return PublishOne(entry, request, step, request->Progress());
        } catch (const Error& error) {
            if (error.Code() == ErrorCode::RuntimeFault) Fault(error.what());
            FailOne(entry, error.Code(), error.what());
        } catch (const std::exception& error) {
            FailOne(entry, std::nullopt, error.what());
        } catch (...) {
            FailOne(entry, std::nullopt, "Unknown scheduler request failure");
        }
        return true;
    }

    // One bit per input node marks terminal completion. A batch-wide execution
    // error fails this group; a RuntimeFault is recorded before publishing any
    // row, including a successful row returned alongside another row's failure.
    unsigned RunBatch(const std::list<std::shared_ptr<ScheduledRequestState>>& entries) noexcept {
        const unsigned allCompleted = (1u << entries.size()) - 1u;
        std::optional<ErrorCode> failureCode;
        std::array<char, MaxErrorBytes> failure{};
        size_t failureSize = 0;
        auto retainFailure = [&](std::optional<ErrorCode> code, std::string_view message) {
            failureCode = code;
            const auto bounded = BoundedError(message);
            failureSize = bounded.size();
            std::copy_n(bounded.data(), failureSize, failure.data());
        };
        try {
            bool domainFaulted = false;
            bool shutdown = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                domainFaulted = fault.Faulted();
                shutdown = stopping;
            }
            std::array<std::shared_ptr<RequestState>, MaxDecodeBatchSize> requests;
            size_t count = 0;
            for (const auto& entry : entries) {
                size_t processed = 0;
                requests[count++] = PrepareOneWithState(entry, processed, domainFaulted, shutdown);
            }
            std::array<StepResult, MaxDecodeBatchSize> steps;
            RequestState::StepDecodeBatchInto(requests.data(), count, steps);
            std::array<RequestProgress, MaxDecodeBatchSize> progress;
            for (size_t i = 0; i < count; ++i) {
                progress[i] = requests[i]->Progress();
                if (progress[i].errorCode == ErrorCode::RuntimeFault) Fault(progress[i].ErrorMessage());
            }
            unsigned completed = 0;
            size_t index = 0;
            for (const auto& entry : entries) {
                if (PublishOne(entry, requests[index], steps[index], progress[index])) completed |= 1u << index;
                ++index;
            }
            return completed;
        } catch (const Error& error) {
            if (error.Code() == ErrorCode::RuntimeFault) Fault(error.what());
            retainFailure(error.Code(), error.what());
        } catch (const std::exception& error) {
            retainFailure(std::nullopt, error.what());
        } catch (...) {
            retainFailure(std::nullopt, "Unknown scheduler decode batch failure");
        }
        for (const auto& entry : entries) {
            FailOne(entry, failureCode, {failure.data(), failureSize});
        }
        return allCompleted;
    }


    // True inter-step continuous 2-microbatch Ping-Pong for 2-stage PP:
    // overlaps Stage 0 (GPU 0) of micro-batch B with Stage 1 + sampling (GPU 1) of micro-batch A,
    // publishing tokens after every beat and exiting immediately (1 beat = ~8 ms) if external work arrives.
    // True overlapped 2-stage PP Speculative Ping-Pong for DFlash2 & MTP (c=2..8):
    // overlaps GPU 0 (deferred Stage 0 rollback + Capture0 + VerifyStage0 of next session)
    // with GPU 1 (Capture1 + VerifyStageTail + Verify/Sample + UpdateDraftKV + Rollback1 + DraftNext
    // of inflight session), publishing all accepted tokens every beat and preserving 100%
    // speculative state validity across all sessions on exit.
    uint64_t RunPipelineSpecPingPong(const std::list<std::shared_ptr<ScheduledRequestState>>& entries,
                                     aila::base::GpuWatchdog* watchdog = nullptr) noexcept {
        const size_t total = entries.size();
        const uint64_t allCompleted = (total >= 64) ? ~uint64_t{0} : ((uint64_t{1} << total) - 1u);
        std::vector<std::shared_ptr<ScheduledRequestState>> allEntries(entries.begin(), entries.end());
        uint64_t completedMask = 0;

        auto freeOutputSlots = [](const std::shared_ptr<ScheduledRequestState>& e) -> size_t {
            std::lock_guard<std::mutex> lk(e->mutex);
            return (e->buffer.size() > e->buffered) ? (e->buffer.size() - e->buffered) : 0;
        };

        auto entrySpecCanContinue = [&](const std::shared_ptr<ScheduledRequestState>& e) -> bool {
            std::shared_ptr<RequestState> req;
            size_t availSlots = 0;
            {
                std::lock_guard<std::mutex> lk(e->mutex);
                if (e->detached || e->cancellation.load(std::memory_order_acquire) != RequestEndReason::None) {
                    return false;
                }
                if (e->snapshot.status != RequestStatus::Decode) return false;
                availSlots = (e->buffer.size() > e->buffered) ? (e->buffer.size() - e->buffered) : 0;
                if (availSlots < 2) return false;
                req = e->request;
            }
            return req && req->SpecWindowEligible(availSlots);
        };

        auto hasExternalWork = [&]() -> bool {
            std::lock_guard<std::mutex> lock(mutex);
            return stopping || fault.Faulted() || !waiting.empty() || !runnable.empty();
        };

        std::vector<std::shared_ptr<RequestState>> allReqs(total);
        auto failRemaining = [&](std::optional<ErrorCode> code, std::string_view msg) {
            for (size_t i = 0; i < total; ++i) {
                if (!(completedMask & (uint64_t{1} << i))) {
                    FailOne(allEntries[i], code, msg);
                    completedMask |= (uint64_t{1} << i);
                }
            }
        };

        try {
            std::deque<size_t> readyQueue;
            std::vector<std::shared_ptr<RequestState>> eligibleReqs;
            eligibleReqs.reserve(total);
            for (size_t i = 0; i < total; ++i) {
                size_t processed = 0;
                allReqs[i] = PrepareOne(allEntries[i], processed);
                if (entrySpecCanContinue(allEntries[i])) {
                    readyQueue.push_back(i);
                    eligibleReqs.push_back(allReqs[i]);
                }
            }
            if (readyQueue.size() < 2) {
                // Fewer than 2 entries remain spec-eligible: safely run anchor via RunOne and yield peers.
                if (RunOne(allEntries[0])) completedMask |= uint64_t{1};
                return completedMask;
            }

            auto anchorReq = eligibleReqs.front();
            auto pool = RequestState::BeginPipelineSpecPingPong(eligibleReqs);

            auto publishBeatSteps = [&](size_t origIdx, const std::vector<StepResult>& steps) -> bool {
                if (watchdog) watchdog->beat("RunPipelineSpecPingPong");
                const auto prog = allReqs[origIdx]->Progress();
                if (prog.errorCode == ErrorCode::RuntimeFault) Fault(prog.ErrorMessage());
                for (const auto& st : steps) {
                    if (PublishOne(allEntries[origIdx], allReqs[origIdx], st, prog)) {
                        completedMask |= (uint64_t{1} << origIdx);
                        return true;
                    }
                }
                return false;
            };

            // Overlapped Pair Ping-Pong (3+3 at c=6..7, 4+4 at c>=8).
            // c=4 stays on single VerifyBatch (2+2 loses -6.6% due to 2x weight reads).
            static const bool s_vb_pair_pp = []() -> bool {
                const char* v = std::getenv("AILA_MUSE_VB_PAIR_PINGPONG");
                if (!v || !*v) return true;
                return (*v == '1' || *v == 't' || *v == 'T' || *v == 'y' || *v == 'Y');
            }();
            static const size_t s_vb_pair_min_grp = []() -> size_t {
                const char* v = std::getenv("AILA_MUSE_VB_PAIR_MIN_GROUP");
                if (!v || !*v) return 3;
                return static_cast<size_t>(std::clamp(std::atoi(v), 2, 4));
            }();
            const size_t targetGrp = (readyQueue.size() >= 8) ? 4
                                   : ((readyQueue.size() >= 6) ? 3
                                   : ((readyQueue.size() >= 4) ? 2 : 0));
            if (anchorReq->SupportsPipelineSpecBatchVerify() && s_vb_pair_pp && targetGrp >= s_vb_pair_min_grp) {
                std::array<std::vector<RequestState::SpecPingPongInflightState>, 2> pairStates{};
                std::array<std::vector<size_t>, 2> pairIdx{};
                auto popGroup = [&](size_t want, std::vector<size_t>& outIdx, std::vector<std::shared_ptr<RequestState>>& outReqs) {
                    outIdx.clear();
                    outReqs.clear();
                    while (!readyQueue.empty() && outIdx.size() < want) {
                        const size_t idx = readyQueue.front();
                        readyQueue.pop_front();
                        if (!entrySpecCanContinue(allEntries[idx])) continue;
                        outIdx.push_back(idx);
                        outReqs.push_back(allReqs[idx]);
                    }
                    if (outIdx.size() < 2) {
                        for (int k = static_cast<int>(outIdx.size()) - 1; k >= 0; --k) {
                            readyQueue.push_front(outIdx[static_cast<size_t>(k)]);
                        }
                        outIdx.clear();
                        outReqs.clear();
                    }
                };
                std::vector<size_t> initA, initB;
                std::vector<std::shared_ptr<RequestState>> reqsA, reqsB;
                popGroup(targetGrp, initA, reqsA);
                popGroup(targetGrp, initB, reqsB);
                if (initA.size() >= s_vb_pair_min_grp && initB.size() >= s_vb_pair_min_grp) {
                    uint32_t inflightSlot = 0;
                    pairIdx[inflightSlot] = initA;
                    for (int k = static_cast<int>(initB.size()) - 1; k >= 0; --k) readyQueue.push_front(initB[static_cast<size_t>(k)]);
                    (void)RequestState::StepPipelineSpecBatchPairBeat(
                        anchorReq, pool.get(),
                        reqsA, inflightSlot, pairStates[inflightSlot],
                        nullptr, {}, 0u, {}, reqsB);
                    for (;;) {
                        const uint32_t nextSlot = 1u - inflightSlot;
                        std::vector<size_t> nextIdx;
                        std::vector<std::shared_ptr<RequestState>> nextReqs;
                        const bool ext = hasExternalWork();
                        if (!ext) popGroup(targetGrp, nextIdx, nextReqs);
                        const bool canSubmitNext = (!ext && nextIdx.size() >= s_vb_pair_min_grp);
                        if (!canSubmitNext && !nextIdx.empty()) {
                            for (int k = static_cast<int>(nextIdx.size()) - 1; k >= 0; --k) {
                                readyQueue.push_front(nextIdx[static_cast<size_t>(k)]);
                            }
                        }

                        const auto& curIdx = pairIdx[inflightSlot];
                        std::vector<size_t> tailSlots(curIdx.size(), 0);
                        std::vector<bool> tailDraftNext(curIdx.size(), false);
                        for (size_t b = 0; b < curIdx.size(); ++b) {
                            tailSlots[b] = freeOutputSlots(allEntries[curIdx[b]]);
                            tailDraftNext[b] = canSubmitNext && (tailSlots[b] >= 4);
                        }
                        if (!canSubmitNext) {
                            std::vector<RequestState::SpecPingPongInflightState> dummy;
                            const auto allSteps = RequestState::StepPipelineSpecBatchPairBeat(
                                anchorReq, pool.get(),
                                {}, 0u, dummy,
                                &pairStates[inflightSlot], tailSlots, inflightSlot, tailDraftNext, {});
                            for (size_t b = 0; b < curIdx.size(); ++b) {
                                const bool finished = publishBeatSteps(curIdx[b], allSteps[b]);
                                if (!finished && entrySpecCanContinue(allEntries[curIdx[b]])) {
                                    readyQueue.push_back(curIdx[b]);
                                }
                            }
                            break;
                        }
                        pairIdx[nextSlot] = nextIdx;
                        const auto allSteps = RequestState::StepPipelineSpecBatchPairBeat(
                            anchorReq, pool.get(),
                            nextReqs, nextSlot, pairStates[nextSlot],
                            &pairStates[inflightSlot], tailSlots, inflightSlot, tailDraftNext, {});
                        for (size_t b = 0; b < curIdx.size(); ++b) {
                            const bool finished = publishBeatSteps(curIdx[b], allSteps[b]);
                            if (!finished && entrySpecCanContinue(allEntries[curIdx[b]])) {
                                readyQueue.push_back(curIdx[b]);
                            }
                        }
                        inflightSlot = nextSlot;
                    }
                    if (hasExternalWork() || readyQueue.empty()) return completedMask;
                } else {
                    for (int k = static_cast<int>(initB.size()) - 1; k >= 0; --k) readyQueue.push_front(initB[static_cast<size_t>(k)]);
                    for (int k = static_cast<int>(initA.size()) - 1; k >= 0; --k) readyQueue.push_front(initA[static_cast<size_t>(k)]);
                }
            }

            // Batch c>=min_c (default 4: SpecPingPong wins c=2..3 on 2xA770, VerifyBatch wins c=4).
            static const size_t s_vb_min_c = []() -> size_t {
                const char* v = std::getenv("AILA_MUSE_VERIFY_BATCH_MIN_C");
                if (!v || !*v) return 4;
                const int n = std::atoi(v);
                return static_cast<size_t>(std::clamp(n, 2, 4));
            }();
            if (anchorReq->SupportsPipelineSpecBatchVerify() && readyQueue.size() >= s_vb_min_c) {
                for (;;) {
                    std::vector<size_t> batchIdx;
                    std::vector<std::shared_ptr<RequestState>> batchReqs;
                    std::vector<size_t> batchSlots;
                    std::vector<bool> batchDraftNext;
                    std::deque<size_t> kept;
                    while (!readyQueue.empty()) {
                        const size_t idx = readyQueue.front();
                        readyQueue.pop_front();
                        if (!entrySpecCanContinue(allEntries[idx])) continue;
                        if (batchIdx.size() < 4) {
                            const size_t avail = freeOutputSlots(allEntries[idx]);
                            batchIdx.push_back(idx);
                            batchReqs.push_back(allReqs[idx]);
                            batchSlots.push_back(avail);
                            batchDraftNext.push_back((avail >= 4) && !hasExternalWork());
                        } else {
                            kept.push_back(idx);
                        }
                    }
                    readyQueue = std::move(kept);
                    if (batchIdx.size() < 2) {
                        for (size_t idx : batchIdx) readyQueue.push_front(idx);
                        break;
                    }
                    const auto allSteps = RequestState::StepPipelineSpecBatchVerify(
                        anchorReq, pool.get(), batchReqs, batchSlots, batchDraftNext, 0u);
                    for (size_t b = 0; b < batchIdx.size(); ++b) {
                        const bool finished = publishBeatSteps(batchIdx[b], allSteps[b]);
                        if (!finished && entrySpecCanContinue(allEntries[batchIdx[b]])) {
                            readyQueue.push_back(batchIdx[b]);
                        }
                    }
                    if (hasExternalWork()) break;
                }
                return completedMask;
            }

            // Prelude (Beat 0): GPU 0 runs Stage 0 of session 0 while GPU 1 drafts sessions 1..c-1 in parallel!
            std::array<RequestState::SpecPingPongInflightState, 2> states{};
            const size_t idx0 = readyQueue.front();
            readyQueue.pop_front();
            std::vector<std::shared_ptr<RequestState>> preludeDrafts;
            preludeDrafts.reserve(readyQueue.size());
            for (size_t idx : readyQueue) preludeDrafts.push_back(allReqs[idx]);

            uint32_t inflightSlot = 0;
            size_t inflightIdx = idx0;
            (void)RequestState::StepPipelineSpecPingPongBeat(
                anchorReq, pool.get(),
                allReqs[idx0], freeOutputSlots(allEntries[idx0]), inflightSlot,
                states[inflightSlot], nullptr, 0, 0u, false, preludeDrafts);

            // Steady-state Ping-Pong loop
            for (;;) {
                const uint32_t nextSlot = 1u - inflightSlot;
                while (!readyQueue.empty() && !entrySpecCanContinue(allEntries[readyQueue.front()])) {
                    readyQueue.pop_front();
                }
                const bool canSubmitNext = !readyQueue.empty() && !hasExternalWork();
                if (!canSubmitNext) {
                    // Epilogue: drain last inflight on Tail GPU AND flush all pending Stage 0 rollbacks!
                    RequestState::SpecPingPongInflightState dummyState{};
                    const auto steps = RequestState::StepPipelineSpecPingPongBeat(
                        anchorReq, pool.get(),
                        nullptr, 0, 0u, dummyState,
                        &states[inflightSlot], freeOutputSlots(allEntries[inflightIdx]), inflightSlot,
                        false, {});
                    (void)publishBeatSteps(inflightIdx, steps);
                    break;
                }

                const size_t nextIdx = readyQueue.front();
                readyQueue.pop_front();
                const size_t inflightFree = freeOutputSlots(allEntries[inflightIdx]);
                const bool draftNext = (inflightFree >= 4) && !hasExternalWork();

                const auto steps = RequestState::StepPipelineSpecPingPongBeat(
                    anchorReq, pool.get(),
                    allReqs[nextIdx], freeOutputSlots(allEntries[nextIdx]), nextSlot,
                    states[nextSlot],
                    &states[inflightSlot], inflightFree, inflightSlot,
                    draftNext, {});

                const bool finished = publishBeatSteps(inflightIdx, steps);
                if (!finished && entrySpecCanContinue(allEntries[inflightIdx])) {
                    readyQueue.push_back(inflightIdx);
                }
                inflightIdx = nextIdx;
                inflightSlot = nextSlot;
            }
            return completedMask;
        } catch (const Error& error) {
            if (error.Code() == ErrorCode::RuntimeFault) Fault(error.what());
            failRemaining(error.Code(), error.what());
        } catch (const std::exception& error) {
            failRemaining(std::nullopt, error.what());
        } catch (...) {
            failRemaining(std::nullopt, "Unknown scheduler PP spec ping-pong failure");
        }
        return allCompleted;
    }

    uint64_t RunPipelinePingPong(const std::list<std::shared_ptr<ScheduledRequestState>>& entries,
                                 aila::base::GpuWatchdog* watchdog = nullptr) noexcept {
        const size_t total = entries.size();
        const uint64_t allCompleted = (total >= 64) ? ~uint64_t{0} : ((uint64_t{1} << total) - 1u);
        std::vector<std::shared_ptr<ScheduledRequestState>> allEntries(entries.begin(), entries.end());
        uint64_t completedMask = 0;

        auto entryCanContinue = [&](const std::shared_ptr<ScheduledRequestState>& e) -> bool {
            std::lock_guard<std::mutex> lk(e->mutex);
            if (e->detached || e->cancellation.load(std::memory_order_acquire) != RequestEndReason::None) {
                return false;
            }
            if (e->buffered >= e->buffer.size()) return false;
            if (e->snapshot.status != RequestStatus::Decode && e->snapshot.status != RequestStatus::Finalizing) {
                return false;
            }
            return e->request && e->request->DecodeBatchReady();
        };

        auto hasExternalWork = [&]() -> bool {
            std::lock_guard<std::mutex> lock(mutex);
            return stopping || fault.Faulted() || !waiting.empty() || !runnable.empty();
        };

        std::array<std::vector<size_t>, 2> groupIdx;
        const size_t half = total / 2;
        for (size_t i = 0; i < total; ++i) {
            groupIdx[i < half ? 0 : 1].push_back(i);
        }

        std::vector<std::shared_ptr<RequestState>> allReqs(total);
        auto failRemaining = [&](std::optional<ErrorCode> code, std::string_view msg) {
            for (size_t i = 0; i < total; ++i) {
                if (!(completedMask & (uint64_t{1} << i))) {
                    FailOne(allEntries[i], code, msg);
                    completedMask |= (uint64_t{1} << i);
                }
            }
        };

        try {
            for (size_t i = 0; i < total; ++i) {
                size_t processed = 0;
                allReqs[i] = PrepareOne(allEntries[i], processed);
            }

            std::vector<std::shared_ptr<RequestState>> reqsScratch;
            reqsScratch.reserve(MaxDecodeBatchSize);
            std::vector<size_t> survivorsScratch;
            survivorsScratch.reserve(MaxDecodeBatchSize);
            auto gatherReqsInto = [&](const std::vector<size_t>& idxs) -> const std::vector<std::shared_ptr<RequestState>>& {
                reqsScratch.clear();
                for (size_t idx : idxs) reqsScratch.push_back(allReqs[idx]);
                return reqsScratch;
            };

            auto publishGroup = [&](std::vector<size_t>& idxs, const std::vector<StepResult>& steps) {
                if (watchdog) watchdog->beat("RunPipelinePingPong");
                survivorsScratch.clear();
                for (size_t k = 0; k < idxs.size(); ++k) {
                    const size_t orig = idxs[k];
                    const auto prog = allReqs[orig]->Progress();
                    if (prog.errorCode == ErrorCode::RuntimeFault) Fault(prog.ErrorMessage());
                    if (PublishOne(allEntries[orig], allReqs[orig], steps[k], prog)) {
                        completedMask |= (uint64_t{1} << orig);
                    } else if (entryCanContinue(allEntries[orig])) {
                        survivorsScratch.push_back(orig);
                    }
                }
                idxs.swap(survivorsScratch);
            };

            // Prelude: submit Group 0 into Stage 0 (slot 0).
            std::array<RequestState::PingPongBatchState, 2> states;
            int inflight = 0;
            uint32_t inflightSlot = 0;
            {
                (void)RequestState::StepPipelinePingPongBeat(gatherReqsInto(groupIdx[0]), inflightSlot, states[0], nullptr, 0);
                if (watchdog) watchdog->beat("RunPipelinePingPong");
            }

            // Steady-state Ping-Pong: overlap StageTail(inflight) with Stage0(next).
            for (;;) {
                const int next = 1 - inflight;
                const uint32_t nextSlot = 1u - inflightSlot;
                const bool canSubmitNext = !groupIdx[next].empty() && !hasExternalWork();
                if (!canSubmitNext) {
                    // Epilogue: drain inflight on Tail Stage and exit cleanly.
                    RequestState::PingPongBatchState dummyState;
                    const auto steps = RequestState::StepPipelinePingPongBeat(
                        {}, 0u, dummyState, &states[inflight], inflightSlot);
                    publishGroup(groupIdx[inflight], steps);
                    break;
                }
                const auto steps = RequestState::StepPipelinePingPongBeat(
                    gatherReqsInto(groupIdx[next]), nextSlot, states[next], &states[inflight], inflightSlot);
                publishGroup(groupIdx[inflight], steps);

                inflight = next;
                inflightSlot = nextSlot;
            }
            return completedMask;
        } catch (const Error& error) {
            if (error.Code() == ErrorCode::RuntimeFault) Fault(error.what());
            failRemaining(error.Code(), error.what());
        } catch (const std::exception& error) {
            failRemaining(std::nullopt, error.what());
        } catch (...) {
            failRemaining(std::nullopt, "Unknown PP ping-pong scheduler failure");
        }
        return allCompleted;
    }

    const void* EligibleBatchKey(const std::shared_ptr<ScheduledRequestState>& entry) const noexcept {
        // Called with the scheduler mutex held. Read only the preallocated
        // stream snapshot and immutable model identity, never Progress/Step.
        std::lock_guard<std::mutex> lock(entry->mutex);
        if (entry->detached || entry->cancellation.load(std::memory_order_acquire) != RequestEndReason::None ||
            (entry->snapshot.status != RequestStatus::Decode && entry->snapshot.status != RequestStatus::Finalizing)) {
            return nullptr;
        }
        // A request holding unpublished decode-window bonus tokens (DFlash2/MTP)
        // must finish its window through Step(); batching it would feed an
        // invalid pending token.
        if (!entry->request || !entry->request->DecodeBatchReady()) {
            return nullptr;
        }
        return entry->decodeBatchKey;
    }

    void Run() noexcept {
        // Splicing list nodes rotates requests without allocating in the hot
        // queue path. Running nodes remain retained until locks are released.
        std::list<std::shared_ptr<ScheduledRequestState>> current;
        bool lastWasQueuedCancellation = false;
        int shortPrefillJumps = 0;
        static const bool s_short_prio = []() -> bool {
            const char* v = std::getenv("AILA_PREFILL_SHORT_PRIORITY");
            if (!v || !*v) return true;
            return (*v == '1' || *v == 't' || *v == 'T' || *v == 'y' || *v == 'Y');
        }();
        static const double s_watchdog_s = static_cast<double>(
            aila::env::read_int_raw("AILA_GPU_WATCHDOG_S", 0));
        aila::base::GpuWatchdog watchdog("scheduler", s_watchdog_s);
        for (;;) {
            bool wasActive = false;
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock, [&] { return stopping || fault.Faulted() || !waiting.empty() || !runnable.empty(); });
                if (waiting.empty() && runnable.empty() && (stopping || fault.Faulted())) break;

                while (activeRequests < options.maxActiveRequests && !waiting.empty()) {
                    waiting.front()->activeSlot = true;
                    runnable.splice(runnable.end(), waiting, waiting.begin());
                    ++activeRequests;
                }

                // Pending cancellation does not need an active slot or GPU
                // work. Alternate this maintenance with runnable work so a
                // stream of new cancelled submissions cannot starve decode.
                auto cancelled = waiting.end();
                if (!lastWasQueuedCancellation || runnable.empty()) {
                    cancelled = std::find_if(waiting.begin(), waiting.end(), [&](const auto& entry) {
                        return stopping || fault.Faulted() ||
                               entry->cancellation.load(std::memory_order_acquire) != RequestEndReason::None;
                    });
                }
                if (cancelled != waiting.end()) {
                    current.splice(current.end(), waiting, cancelled);
                    lastWasQueuedCancellation = true;
                } else if (!runnable.empty()) {
                    bool shortPending = false;
                    if (s_short_prio && runnable.front()->promptTokens >= 8192 && runnable.size() > 1 &&
                        shortPrefillJumps < 12) {
                        auto shortIt = std::find_if(std::next(runnable.begin()), runnable.end(),
                            [](const auto& e) { return e->promptTokens <= 4096; });
                        if (shortIt != runnable.end()) {
                            runnable.splice(runnable.begin(), runnable, shortIt);
                            ++shortPrefillJumps;
                        } else {
                            shortPrefillJumps = 0;
                        }
                    } else if (runnable.front()->promptTokens >= 8192) {
                        shortPrefillJumps = 0;
                    }
                    if (s_short_prio && runnable.front()->promptTokens >= 8192) {
                        shortPending = std::any_of(std::next(runnable.begin()), runnable.end(),
                            [](const auto& e) { return e->promptTokens <= 4096; });
                    }
                    GlobalPrefillYieldSignal().store(shortPending, std::memory_order_release);
                    current.splice(current.end(), runnable, runnable.begin());
                    wasActive = true;
                    lastWasQueuedCancellation = false;
                    // The oldest runnable request anchors this quantum. Take
                    // only ready peers of its model, then rotate every selected
                    // row to the tail. An unselected prefill/other model becomes
                    // the next anchor; decode batches cannot keep overtaking it.
                    const void* batchKey = options.maxDecodeBatchSize > 1
                        ? EligibleBatchKey(current.front()) : nullptr;
                    if (batchKey && !stopping && !fault.Faulted()) {
                        bool ppPingPongCapable = false;
                        bool ppSpecPingPongCapable = false;
                        bool anchorSpecEligible = false;
                        {
                            std::shared_ptr<RequestState> anchorReq;
                            size_t anchorAvail = 0;
                            {
                                std::lock_guard<std::mutex> entryLock(current.front()->mutex);
                                anchorReq = current.front()->request;
                                anchorAvail = (current.front()->buffer.size() > current.front()->buffered)
                                    ? (current.front()->buffer.size() - current.front()->buffered) : 0;
                            }
                            if (anchorReq) {
                                ppSpecPingPongCapable = anchorReq->SupportsPipelineSpecPingPong();
                                ppPingPongCapable = anchorReq->SupportsPipelinePingPong();
                                if (ppSpecPingPongCapable) {
                                    anchorSpecEligible = anchorReq->SpecWindowEligible(anchorAvail);
                                }
                            }
                        }
                        if (!ppSpecPingPongCapable || anchorSpecEligible) {
                            const size_t targetBatchLimit = (ppPingPongCapable || ppSpecPingPongCapable)
                                ? std::min<size_t>(options.maxDecodeBatchSize * 2, MaxDecodeBatchSize * 2)
                                : options.maxDecodeBatchSize;
                            for (auto it = runnable.begin(); it != runnable.end() &&
                                 current.size() < targetBatchLimit;) {
                                auto candidate = it++;
                                if (EligibleBatchKey(*candidate) == batchKey) {
                                    if (ppSpecPingPongCapable) {
                                        std::shared_ptr<RequestState> candReq;
                                        size_t candAvail = 0;
                                        {
                                            std::lock_guard<std::mutex> candLock((*candidate)->mutex);
                                            candReq = (*candidate)->request;
                                            candAvail = ((*candidate)->buffer.size() > (*candidate)->buffered)
                                                ? ((*candidate)->buffer.size() - (*candidate)->buffered) : 0;
                                        }
                                        if (!candReq || !candReq->SpecWindowEligible(candAvail)) continue;
                                    }
                                    current.splice(current.end(), runnable, candidate);
                                }
                            }
                        }
                    }
                } else {
                    continue;
                }
                size_t index = 0;
                for (const auto& entry : current) running[index++] = entry;
            }

            bool usePpPingPong = false;
            bool usePpSpecPingPong = false;
            if (current.size() >= 2 && wasActive) {
                std::lock_guard<std::mutex> entryLock(current.front()->mutex);
                if (current.front()->request) {
                    usePpSpecPingPong = current.front()->request->SupportsPipelineSpecPingPong();
                    usePpPingPong = !usePpSpecPingPong && current.front()->request->SupportsPipelinePingPong();
                }
            }
            const char* wdStage = current.size() == 1
                ? "RunOne"
                : (usePpSpecPingPong ? "RunPipelineSpecPingPong"
                                     : (usePpPingPong ? "RunPipelinePingPong" : "RunBatch"));
            uint64_t completed = 0;
            {
                aila::base::GpuWatchdog::ScopedActive wdGuard(watchdog, wdStage);
                completed = current.size() == 1
                    ? (RunOne(current.front()) ? uint64_t{1} : uint64_t{0})
                    : (usePpSpecPingPong ? RunPipelineSpecPingPong(current, &watchdog)
                                         : (usePpPingPong ? RunPipelinePingPong(current, &watchdog)
                                                          : static_cast<uint64_t>(RunBatch(current))));
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (wasActive) {
                    // Admit newly eligible requests before appending every
                    // surviving batch row. Completed unread streams retain
                    // admission credits, but no longer occupy an active slot.
                    while (activeRequests < options.maxActiveRequests && !waiting.empty()) {
                        waiting.front()->activeSlot = true;
                        runnable.splice(runnable.end(), waiting, waiting.begin());
                        ++activeRequests;
                    }
                    size_t index = 0;
                    for (auto it = current.begin(); it != current.end(); ++index) {
                        auto selected = it++;
                        if (!(completed & (uint64_t{1} << index))) {
                            runnable.splice(runnable.end(), current, selected);
                        }
                    }
                } else if (!completed) {
                    // A maintenance node never owns an active slot. Preserve
                    // accounting even if a future maintenance action yields.
                    waiting.splice(waiting.end(), current, current.begin());
                }
                // current/runnable still own all nodes until after unlock.
                for (auto& entry : running) entry.reset();
            }
            // Destructors can drain device work and invoke deferred log
            // callbacks. Neither scheduler nor stream locks may be held.
            current.clear();
        }
    }

    const SchedulerOptions options;
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::list<std::shared_ptr<ScheduledRequestState>> waiting;
    std::list<std::shared_ptr<ScheduledRequestState>> runnable;
    std::array<std::shared_ptr<ScheduledRequestState>, MaxDecodeBatchSize * 2> running;
    size_t activeRequests = 0; // Includes all currently executing batch rows.
    size_t outstandingRequests = 0;
    size_t reservedTokens = 0;
    size_t reservedCacheBytes = 0;
    uint64_t nextRequestId = 1;
    bool stopping = false;
    RuntimeFaultRecord fault;
    std::mutex joinMutex;
    std::thread worker;
    std::thread::id workerId;
};

AdmissionCredit::~AdmissionCredit() {
    if (!held) return;
    if (auto owner = scheduler.lock()) {
        std::lock_guard<std::mutex> lock(owner->mutex);
        --owner->outstandingRequests;
        owner->reservedTokens -= tokens;
        owner->reservedCacheBytes -= cacheBytes;
    }
}

void ScheduledRequestState::Cancel(RequestEndReason reason) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!terminalReady) {
            // Request::Cancel is only an atomic store (no callbacks/locks).
            // Apply it before publishing the marker used by the work queue.
            if (request) request->Cancel();
            auto expected = RequestEndReason::None;
            cancellation.compare_exchange_strong(expected, reason, std::memory_order_release);
        }
    }
    if (auto owner = scheduler.lock()) owner->changed.notify_all();
}

void ScheduledRequestState::Detach() noexcept {
    std::unique_ptr<AdmissionCredit> releasedCredit;
    std::vector<BufferedToken> releasedBuffer;
    {
        std::lock_guard<std::mutex> lock(mutex);
        detached = true;
        buffered = 0;
        snapshot.bufferedTokens = 0;
        releasedBuffer.swap(buffer);
        if (terminalReady) releasedCredit = std::move(credit);
        // Complete may observe detached as soon as we unlock and return the
        // credit. Free the old ring before making that observation possible.
        std::vector<BufferedToken>().swap(releasedBuffer);
    }
    Cancel(RequestEndReason::Cancelled);
    releasedCredit.reset();
    changed.notify_all();
}

} // namespace detail

ScheduledRequest::ScheduledRequest(std::shared_ptr<detail::ScheduledRequestState> value)
    : state(std::move(value)) {}

ScheduledRequest::~ScheduledRequest() { state->Detach(); }

uint64_t ScheduledRequest::Id() const noexcept { return state->snapshot.requestId; }

void ScheduledRequest::Cancel() noexcept { state->Cancel(RequestEndReason::Cancelled); }

ScheduledRequestSnapshot ScheduledRequest::Snapshot() const {
    const auto retained = state;
    std::lock_guard<std::mutex> lock(retained->mutex);
    return retained->snapshot;
}

RequestReadResult ScheduledRequest::Read(std::chrono::milliseconds timeout) {
    if (timeout.count() < 0) throw Error(ErrorCode::InvalidArgument, "Read timeout must not be negative");
    const auto retained = state;
    std::unique_ptr<detail::AdmissionCredit> releasedCredit;
    std::vector<detail::BufferedToken> releasedBuffer;
    RequestEvent event;
    {
        std::unique_lock<std::mutex> lock(retained->mutex);
        if (!retained->changed.wait_for(lock, timeout, [&] {
                return retained->buffered != 0 || retained->terminalReady || retained->detached;
            })) return {ReadStatus::Timeout, std::nullopt};
        if (retained->detached || retained->snapshot.terminalConsumed) {
            return {ReadStatus::Closed, std::nullopt};
        }
        event.requestId = retained->snapshot.requestId;
        event.sequence = retained->deliveredTokens + 1;
        if (retained->buffered) {
            const auto& token = retained->buffer[retained->bufferHead];
            event.kind = RequestEventKind::Token;
            event.tokenId = token.tokenId;
            event.status = token.status;
            event.promptTokensProcessed = token.promptTokensProcessed;
            event.generatedTokens = static_cast<size_t>(++retained->deliveredTokens);
            retained->bufferHead = (retained->bufferHead + 1) % retained->buffer.size();
            --retained->buffered;
            retained->snapshot.bufferedTokens = retained->buffered;
        } else {
            event.kind = RequestEventKind::Terminal;
            event.status = retained->snapshot.status;
            event.endReason = retained->snapshot.endReason;
            event.stopTokenId = retained->snapshot.stopTokenId;
            event.promptTokensProcessed = retained->snapshot.promptTokensProcessed;
            event.generatedTokens = retained->snapshot.generatedTokens;
            event.errorCode = retained->snapshot.errorCode;
            event.error = retained->snapshot.error;
            retained->snapshot.terminalConsumed = true;
            releasedCredit = std::move(retained->credit);
            releasedBuffer.swap(retained->buffer);
        }
    }
    std::vector<detail::BufferedToken>().swap(releasedBuffer);
    releasedCredit.reset();
    return {ReadStatus::Event, std::move(event)};
}

Scheduler::Scheduler(SchedulerOptions options) {
    ValidateOptions(options);
    state = std::make_shared<detail::SchedulerState>(std::move(options));
    state->Start();
}

Scheduler::~Scheduler() { Shutdown(); }

void Scheduler::Shutdown() noexcept {
    const auto retained = state;
    if (retained) retained->Shutdown();
}

void Scheduler::ReportRuntimeFault(std::string_view message) noexcept {
    const auto retained = state;
    if (retained) retained->Fault(message);
}

SchedulerSnapshot Scheduler::Snapshot() const {
    const auto retained = state;
    std::lock_guard<std::mutex> lock(retained->mutex);
    return {!retained->stopping && !retained->fault.Faulted(), retained->stopping, retained->fault.Faulted(),
            retained->outstandingRequests, retained->waiting.size(), retained->activeRequests,
            retained->reservedTokens, retained->reservedCacheBytes,
            retained->fault.Faulted() ? retained->fault.Message() : ""};
}

std::shared_ptr<ScheduledRequest> Scheduler::Submit(
    std::shared_ptr<SessionState> session, std::vector<int> promptIds, RequestOptions options,
    std::function<void()> onReady) {
    const auto retained = state;
    const auto& limits = retained->options;
    if (!session || promptIds.empty() ||
        (options.prefillOnly ? options.generation.max_new_tokens != 0 : options.generation.max_new_tokens <= 0) ||
        options.prefillChunkSize <= 0) {
        throw Error(ErrorCode::InvalidArgument, "A session, prompt, and positive request limits are required");
    }
    const size_t maxNewTokens = static_cast<size_t>(options.generation.max_new_tokens);
    if (promptIds.size() > limits.maxPromptTokens || maxNewTokens > limits.maxGeneratedTokens ||
        options.stopTokenIds.size() > limits.maxStopTokenIds ||
        maxNewTokens > std::numeric_limits<size_t>::max() - promptIds.size()) {
        throw Error(ErrorCode::ResourceLimit, "Request exceeds scheduler token limits");
    }
    const size_t tokens = promptIds.size() + maxNewTokens;
    const size_t cacheBytes = session->CacheBytes();
    options.prefillChunkSize = std::min(options.prefillChunkSize, limits.maxPrefillChunkSize);
    static const int s_slice_max = []() -> int {
        const char* v = std::getenv("AILA_PREFILL_SLICE_MAX");
        if (!v || !*v) return 0;
        const int n = std::atoi(v);
        return (n > 0) ? std::max(256, n) : 0;
    }();
    if (s_slice_max > 0) {
        options.prefillChunkSize = std::min(options.prefillChunkSize, s_slice_max);
    }

    auto credit = std::make_unique<detail::AdmissionCredit>();
    credit->scheduler = retained;
    credit->tokens = tokens;
    credit->cacheBytes = cacheBytes;
    uint64_t requestId = 0;
    {
        std::lock_guard<std::mutex> lock(retained->mutex);
        retained->CheckAccepting();
        if (retained->outstandingRequests >= limits.maxOutstandingRequests ||
            tokens > limits.maxOutstandingTokens - retained->reservedTokens ||
            (limits.maxSessionCacheBytes != 0 &&
             cacheBytes > limits.maxSessionCacheBytes - retained->reservedCacheBytes) ||
            cacheBytes > std::numeric_limits<size_t>::max() - retained->reservedCacheBytes ||
            retained->nextRequestId == std::numeric_limits<uint64_t>::max()) {
            throw Error(ErrorCode::ResourceLimit, "Scheduler admission limit reached");
        }
        ++retained->outstandingRequests;
        retained->reservedTokens += tokens;
        retained->reservedCacheBytes += cacheBytes;
        credit->held = true;
        requestId = retained->nextRequestId++;
    }
    // Reserve before allocating the ring or acquiring the session. Concurrent
    // rejected Submit calls cannot allocate full per-request buffers first.
    auto entry = std::make_shared<detail::ScheduledRequestState>(limits.maxBufferedTokensPerRequest);
    entry->scheduler = retained;
    entry->maxNewTokens = maxNewTokens;
    entry->promptTokens = promptIds.size();
    entry->snapshot.requestId = requestId;
    entry->credit = std::move(credit);
    entry->onReady = std::move(onReady);
    // Retain only the validated input size, not a caller's arbitrarily large
    // vector capacity. The caller owns any input memory before Submit.
    std::vector<int>(promptIds.begin(), promptIds.end()).swap(promptIds);
    std::vector<int>(options.stopTokenIds.begin(), options.stopTokenIds.end()).swap(options.stopTokenIds);
    // Session acquisition and validation can wait on the executing step. Do
    // them outside the scheduler mutex, then recheck shutdown before enqueue.
    try {
        entry->request = RequestState::Create(std::move(session), std::move(promptIds), std::move(options));
        entry->decodeBatchKey = entry->request->DecodeBatchKey();
    } catch (const Error& error) {
        if (error.Code() == ErrorCode::RuntimeFault) retained->Fault(error.what());
        throw;
    }
    auto handle = std::shared_ptr<ScheduledRequest>(new ScheduledRequest(entry));
    {
        std::lock_guard<std::mutex> lock(retained->mutex);
        retained->CheckAccepting();
        retained->waiting.push_back(entry);
        if (entry->promptTokens <= 4096 && retained->activeRequests > 0) {
            GlobalPrefillYieldSignal().store(true, std::memory_order_release);
        }
    }
    retained->changed.notify_one();
    return handle;
}

} // namespace aila::inference
