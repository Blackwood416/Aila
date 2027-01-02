#include "worker/InferenceWorker.hpp"
#include "ipc/SharedMemorySegment.hpp"
#include <list>
#include <unordered_map>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "inference/Scheduler.hpp"
#include "ipc/InferenceProtocol.hpp"
#include "base/Profiling.hpp"
#include "simdjson.h"
#include "base/EnvUtils.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

namespace aila::worker {

namespace {
std::mutex gAllowedStateCacheDirMutex;
std::filesystem::path gAllowedStateCacheDir;

std::filesystem::path GetAllowedStateCacheDir() {
    std::lock_guard<std::mutex> lock(gAllowedStateCacheDirMutex);
    return gAllowedStateCacheDir;
}
} // namespace

void SetAllowedStateCacheDir(const std::string& dirUtf8) {
    std::lock_guard<std::mutex> lock(gAllowedStateCacheDirMutex);
    gAllowedStateCacheDir = dirUtf8.empty() ? std::filesystem::path{} : std::filesystem::u8path(dirUtf8);
}
namespace {

namespace wire = ipc::v2;
namespace core = inference;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

wire::ErrorCode WireError(core::ErrorCode value) noexcept {
    switch (value) {
        case core::ErrorCode::InvalidArgument: return wire::ErrorCode::InvalidArgument;
        case core::ErrorCode::Busy: return wire::ErrorCode::Busy;
        case core::ErrorCode::ContextOverflow: return wire::ErrorCode::ContextOverflow;
        case core::ErrorCode::UnsupportedModel: return wire::ErrorCode::UnsupportedModel;
        case core::ErrorCode::ResourceLimit: return wire::ErrorCode::ResourceLimit;
        case core::ErrorCode::RuntimeFault: return wire::ErrorCode::RuntimeFault;
        case core::ErrorCode::SchedulerStopped: return wire::ErrorCode::SchedulerStopped;
    }
    return wire::ErrorCode::RequestFailed;
}

wire::RequestStatus WireStatus(core::RequestStatus value) noexcept {
    switch (value) {
        case core::RequestStatus::Queued: return wire::RequestStatus::Queued;
        case core::RequestStatus::Prefill: return wire::RequestStatus::Prefill;
        case core::RequestStatus::Decode: return wire::RequestStatus::Decode;
        case core::RequestStatus::Finalizing: return wire::RequestStatus::Finalizing;
        case core::RequestStatus::Completed: return wire::RequestStatus::Completed;
        case core::RequestStatus::Cancelled: return wire::RequestStatus::Cancelled;
        case core::RequestStatus::Failed: return wire::RequestStatus::Failed;
    }
    return wire::RequestStatus::Failed;
}

wire::EndReason WireReason(core::RequestEndReason value) noexcept {
    switch (value) {
        case core::RequestEndReason::None: return wire::EndReason::None;
        case core::RequestEndReason::Length: return wire::EndReason::Length;
        case core::RequestEndReason::StopToken: return wire::EndReason::StopToken;
        case core::RequestEndReason::Cancelled: return wire::EndReason::Cancelled;
        case core::RequestEndReason::OutputBackpressure: return wire::EndReason::OutputBackpressure;
        case core::RequestEndReason::SchedulerStopped: return wire::EndReason::SchedulerStopped;
        case core::RequestEndReason::RuntimeFault: return wire::EndReason::RuntimeFault;
        case core::RequestEndReason::Failed: return wire::EndReason::Failed;
    }
    return wire::EndReason::Failed;
}

std::string BoundedMessage(std::string_view message) {
    size_t size = std::min(message.size(), wire::kMaxErrorBytes);
    if (size < message.size()) {
        while (size && (static_cast<unsigned char>(message[size]) & 0xc0) == 0x80) --size;
    }
    const auto text = message.substr(0, size);
    return simdjson::validate_utf8(text) ? std::string(text) : "Diagnostic was not valid UTF-8";
}

wire::Summary MakeSummary(const core::ScheduledRequestSnapshot& snapshot) {
    wire::Summary summary;
    summary.status = WireStatus(snapshot.status);
    summary.endReason = WireReason(snapshot.endReason);
    if (snapshot.stopTokenId && *snapshot.stopTokenId >= 0) {
        summary.stopTokenId = static_cast<int32_t>(*snapshot.stopTokenId);
    }
    summary.promptTokensProcessed = snapshot.promptTokensProcessed;
    summary.generatedTokens = snapshot.generatedTokens;
    summary.eventCount = core::IsTerminal(snapshot.status) ? snapshot.generatedTokens + 1 : 0;
    if (snapshot.errorCode) summary.errorCode = WireError(*snapshot.errorCode);
    else if (snapshot.status == core::RequestStatus::Failed) summary.errorCode = wire::ErrorCode::RequestFailed;
    summary.message = BoundedMessage(snapshot.error);
    return summary;
}

core::RequestOptions CoreOptions(const wire::Command& command) {
    core::RequestOptions options;
    options.prefillChunkSize = static_cast<int>(command.prefillChunkSize);
    options.stopTokenIds.assign(command.stopTokenIds.begin(), command.stopTokenIds.end());
    options.thinkingBudget = command.thinkingBudget;
    options.toolCallGuard = command.toolCallGuard;
    options.prefillOnly = command.prefillOnly;
    options.forceHostSampling = command.forceHostSampling;
    options.legacyPrefillLogits = command.legacyPrefillLogits;
    auto& target = options.generation;
    const auto& source = command.generation;
    target.max_new_tokens = static_cast<int>(source.maxNewTokens);
    target.do_sample = source.doSample;
    target.temperature = static_cast<float>(source.temperature);
    target.top_k = static_cast<int>(source.topK);
    target.top_p = static_cast<float>(source.topP);
    target.use_fixed_seed = source.useFixedSeed;
    target.sampling_seed = source.samplingSeed;
    target.repetition_penalty = static_cast<float>(source.repetitionPenalty);
    target.presence_penalty = static_cast<float>(source.presencePenalty);
    target.frequency_penalty = static_cast<float>(source.frequencyPenalty);
    target.thinking_budget_tokens = -1;
    return options;
}

core::SchedulerOptions CoreLimits(const wire::Limits& limits, uint32_t maxDecodeBatchSize) {
    core::SchedulerOptions options;
    options.maxActiveRequests = limits.maxActiveRequests;
    options.maxDecodeBatchSize = maxDecodeBatchSize;
    options.maxOutstandingRequests = limits.maxOutstandingRequests;
    options.maxPromptTokens = limits.maxPromptTokens;
    options.maxGeneratedTokens = limits.maxGeneratedTokens;
    options.maxStopTokenIds = limits.maxStopTokenIds;
    options.maxOutstandingTokens = static_cast<size_t>(limits.maxOutstandingTokens);
    options.maxPrefillChunkSize = static_cast<int>(limits.maxPrefillChunkSize);
    options.maxBufferedTokensPerRequest = limits.maxBufferedTokensPerRequest;
    options.maxSessionCacheBytes = static_cast<size_t>(limits.maxSessionCacheBytes);
    return options;
}

bool IsControl(std::string_view method) noexcept {
    return method != "model.load" && method != "session.create" && method != "request.submit" &&
        method != "session.reset" && method != "session.truncate" && method != "worker.memory_query" &&
        method != "session.vision_encode" && method != "session.vision_apply" &&
        method != "session.export_state" && method != "session.import_state";
}

struct CommandFailure : std::runtime_error {
    CommandFailure(wire::ErrorCode code, const std::string& message)
        : std::runtime_error(message), code(code) {}
    wire::ErrorCode code;
};

template <typename T>
struct OutputQueue {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<T> items;
    bool stopped = false;

    void Push(T output) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (stopped) throw std::runtime_error("Worker output queue is closed");
            items.push_back(std::move(output));
        }
        changed.notify_one();
    }
    bool Read(T& output, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait_for(lock, timeout, [&] { return stopped || !items.empty(); });
        if (items.empty()) return false;
        output = std::move(items.front());
        items.pop_front();
        return true;
    }
    void Stop() noexcept {
        { std::lock_guard<std::mutex> lock(mutex); stopped = true; }
        changed.notify_all();
    }
};

} // namespace

struct InferenceWorker::State : std::enable_shared_from_this<State> {
    struct Input {
        std::weak_ptr<State> owner;
        ipc::Frame frame;
        uint64_t rpcId = 0;
        std::string method;
        uint64_t bytes = 0;
        bool normal = false;
        ~Input() {
            if (auto state = owner.lock()) {
                {
                    std::lock_guard<std::mutex> lock(state->inputMutex);
                    --state->pendingCommands;
                    if (normal) --state->pendingNormalCommands;
                    state->ingressBytes -= bytes;
                }
                state->changed.notify_one();
            }
        }
    };
    struct ModelRecord {
        uint64_t id = 0;
        std::string_view capability;
        bool closed = false;
        size_t sessionLimit = 0;
        size_t cacheLimit = 0;
        size_t sessions = 0; // Includes allocation/reaper jobs, not just handles.
        std::shared_ptr<InferenceModel> model;
        std::optional<wire::ModelMemoryInfo> memory;
        std::optional<wire::EngineTelemetryMetadata> telemetry;
    };
    struct SessionRecord {
        uint64_t id = 0;
        bool closed = false;
        bool contextPending = false; // Control-thread reservation spans queueing through publication.
        std::shared_ptr<ModelRecord> model;
        std::shared_ptr<core::SessionState> session;
    };
    struct RequestRecord {
        wire::Identity identity;
        std::shared_ptr<SessionRecord> executingSession;
        // Must survive release: ScheduledRequest destruction detaches its ring.
        std::shared_ptr<core::ScheduledRequest> scheduled;
        wire::Summary summary;
        uint64_t lastSent = 0;
        uint64_t sentTokens = 0;
        uint64_t acknowledged = 0;
        uint64_t tokenReservation = 0;
        uint64_t byteReservation = 0;
        std::atomic<uint32_t> inFlightEvents{0};
        std::atomic<bool> finalPending{false};
        bool finalQueued = false;
        bool terminalQueued = false;
        bool drained = false;
        bool closing = false;
    };
    struct LogMessage { int level; std::string message; uint64_t bytes; };

    State(std::string value, std::unique_ptr<InferenceModelFactory> modelFactory)
        : epoch(std::move(value)),
          factory(std::move(modelFactory)),
          pdShmPoolEnabled(aila::env::read_flag("AILA_PD_SHM_POOL", true)),
          pdShmPoolMaxBytes(static_cast<size_t>(
              std::clamp(aila::env::read_int_raw("AILA_PD_SHM_POOL_MAX_MB", 1024), 64, 4096)) << 20) {
        if (!wire::valid_epoch(epoch) || !factory) throw std::invalid_argument("Invalid inference Worker construction");
    }

    void Start() {
        auto self = shared_from_this();
        lifecycleThread = std::thread([self] { self->LifecycleLoop(); });
        try {
            transferThread = std::thread([self] { self->TransferLoop(); });
        } catch (...) {
            { std::lock_guard<std::mutex> lock(lifecycleMutex); lifecycleStopping = true; }
            lifecycleChanged.notify_one();
            lifecycleThread.join();
            throw;
        }
        try {
            controlThread = std::thread([self] { self->ControlLoop(); });
        } catch (...) {
            { std::lock_guard<std::mutex> lock(transferMutex); transferStopping = true; }
            transferChanged.notify_one();
            transferThread.join();
            { std::lock_guard<std::mutex> lock(lifecycleMutex); lifecycleStopping = true; }
            lifecycleChanged.notify_one();
            lifecycleThread.join();
            throw;
        }
    }

    bool Enqueue(ipc::Frame frame, std::string& error) {
        error.clear();
        if (frame.header.protocol != wire::kProtocolVersion ||
            frame.header.abi != wire::kPublicAbiVersion || frame.header.kind != "request" ||
            frame.header.request_id == 0) {
            error = "Invalid v2 command envelope";
            Fail(error);
            return false;
        }
        try {
            // Reserve raw, decoded and response/staging payloads together.
            // These are conservative payload reservations, not process RSS.
            const uint64_t bytes = 2048 + 3 * uint64_t(frame.header.payload_json.size()) +
                2 * uint64_t(frame.attachment.size());
            const bool normal = !IsControl(frame.header.method);
            std::lock_guard<std::mutex> lock(inputMutex);
            if (abort.load() || closed.load() || ingressClosed) {
                error = "Worker connection is closing";
                return false;
            }
            if (frame.header.request_id <= lastRpcId) {
                error = "RPC IDs must be strictly increasing and nonzero";
            } else if (pendingCommands >= limits.maxPendingCommands ||
                       (normal && pendingNormalCommands >= limits.maxPendingCommands - limits.reservedControlCommands) ||
                       bytes > limits.maxIngressBytes - ingressBytes) {
                error = "Peer exceeded negotiated command ingress limits";
            }
            if (!error.empty()) {
                Fail(error);
                return false;
            }
            auto input = std::make_shared<Input>();
            input->frame = std::move(frame);
            input->rpcId = input->frame.header.request_id;
            input->method = input->frame.header.method;
            input->bytes = bytes;
            input->normal = normal;
            inputs.push_back(input);
            lastRpcId = input->rpcId;
            ++pendingCommands;
            if (normal) ++pendingNormalCommands;
            ingressBytes += bytes;
            input->owner = shared_from_this();
            changed.notify_one();
            return true;
        } catch (const std::exception& exception) {
            error = exception.what();
            Fail(error);
            return false;
        }
    }

    void Fail(std::string_view message) noexcept {
        try {
            std::lock_guard<std::mutex> lock(failureMutex);
            if (failure.empty()) failure = BoundedMessage(message);
        } catch (...) {}
        abort.store(true);
        changed.notify_all();
        responses.Stop();
        events.Stop();
    }

    void WakeControl() noexcept {
        {
            std::lock_guard<std::mutex> lock(inputMutex);
            controlWakeup = true;
        }
        changed.notify_one();
    }

    void Post(std::function<void()> completion) {
        {
            std::lock_guard<std::mutex> lock(inputMutex);
            completions.push_back(std::move(completion));
        }
        changed.notify_one();
    }

    void Lifecycle(std::function<void()> operation) {
        auto self = shared_from_this();
        {
            std::lock_guard<std::mutex> lock(lifecycleMutex);
            lifecycleJobs.push_back([self, operation = std::move(operation)]() mutable {
                operation();
                self->Post([self] { --self->lifecyclePending; });
            });
            // Admission rollback must not leave a phantom job if allocating
            // the closure or queue node failed before the job was published.
            ++lifecyclePending;
        }
        lifecycleChanged.notify_one();
    }

    void LifecycleLoop() noexcept {
        for (;;) {
            std::function<void()> operation;
            {
                std::unique_lock<std::mutex> lock(lifecycleMutex);
                lifecycleChanged.wait(lock, [&] { return lifecycleStopping || !lifecycleJobs.empty(); });
                if (lifecycleJobs.empty()) return;
                operation = std::move(lifecycleJobs.front());
                lifecycleJobs.pop_front();
            }
            try { operation(); }
            catch (const std::exception& exception) { Fail(exception.what()); }
            catch (...) { Fail("Unknown Worker lifecycle failure"); }
        }
    }

    void Transfer(std::function<void()> operation) {
        auto self = shared_from_this();
        {
            std::lock_guard<std::mutex> lock(transferMutex);
            transferJobs.push_back([self, operation = std::move(operation)]() mutable {
                operation();
                self->Post([self] { --self->transferPending; });
            });
            ++transferPending;
        }
        transferChanged.notify_one();
    }

    void DeferCloseSegment(ipc::SharedMemorySegment segment) {
        if (!segment.Valid() && !segment.IsMapped()) return;
        auto sharedSeg = std::make_shared<ipc::SharedMemorySegment>(std::move(segment));
        Transfer([sharedSeg = std::move(sharedSeg)]() mutable {
            sharedSeg->Close();
            sharedSeg.reset();
        });
    }

    void TransferLoop() noexcept {
        for (;;) {
            std::function<void()> operation;
            {
                std::unique_lock<std::mutex> lock(transferMutex);
                transferChanged.wait(lock, [&] { return transferStopping || !transferJobs.empty(); });
                if (transferJobs.empty()) return;
                operation = std::move(transferJobs.front());
                transferJobs.pop_front();
            }
            try { operation(); }
            catch (const std::exception& exception) { Fail(exception.what()); }
            catch (...) { Fail("Unknown Worker transfer failure"); }
        }
    }

    void PublishFault(std::string_view message) noexcept {
        try {
            std::lock_guard<std::mutex> lock(faultMutex);
            if (!domainFaulted.load()) domainFault = BoundedMessage(message);
            domainFaulted.store(true);
        } catch (...) { domainFaulted.store(true); }
        if (scheduler) scheduler->ReportRuntimeFault(message);
        WakeControl();
    }

    void CheckLifecycleFault() {
        const auto message = factory ? factory->RuntimeFaultMessage() : std::string{};
        if (!message.empty()) PublishFault(message);
    }

    void RequireReady() const {
        if (domainFaulted.load()) throw CommandFailure(wire::ErrorCode::RuntimeFault, "Worker device domain has failed");
        if (stopping.load() || abort.load()) throw CommandFailure(wire::ErrorCode::SchedulerStopped, "Worker is stopping");
        if (!configured) throw CommandFailure(wire::ErrorCode::InvalidArgument, "Configure Worker before creating inference objects");
    }

    wire::Response ResponseFor(const Input& input) const {
        wire::Response response;
        response.rpcId = input.rpcId;
        response.epoch = epoch;
        if (!wire::parse_method(input.method, response.method)) {
            throw CommandFailure(wire::ErrorCode::InvalidArgument, "Unknown Worker command");
        }
        return response;
    }

    void SendResponse(wire::Response response, std::shared_ptr<Input> input = {},
                      std::function<void()> afterWrite = {}) {
        ipc::Frame frame;
        wire::ValidationError error;
        if (!wire::make_response(response, frame, error, limits)) throw std::runtime_error(error.message);
        responses.Push({std::move(frame), [input = std::move(input), afterWrite = std::move(afterWrite)]() mutable {
            input.reset();
            if (afterWrite) afterWrite();
        }});
    }

    void Reject(const std::shared_ptr<Input>& input, wire::ErrorCode code, std::string_view message) {
        wire::Method method;
        if (!wire::parse_method(input->method, method)) {
            // An unknown method in an otherwise valid envelope is a command
            // error. Preserve its exact name so its caller can correlate it.
            ipc::Frame frame;
            frame.header.protocol = wire::kProtocolVersion;
            frame.header.abi = wire::kPublicAbiVersion;
            frame.header.request_id = input->rpcId;
            frame.header.method = input->method;
            frame.header.kind = "error";
            frame.header.payload_json = "{\"epoch\":\"" + epoch +
                "\",\"errorCode\":\"InvalidArgument\",\"message\":\"Unknown Worker command\"}";
            responses.Push({std::move(frame), [reservation = input]() mutable { reservation.reset(); }});
            return;
        }
        auto response = ResponseFor(*input);
        response.kind = wire::ResponseKind::Error;
        response.errorCode = code;
        response.message = BoundedMessage(message);
        if (response.method == wire::Method::RequestSubmit) response.phase = wire::SubmissionPhase::Rejected;
        SendResponse(std::move(response), input);
    }

    void RejectException(const std::shared_ptr<Input>& input, std::exception_ptr exception) {
        try { std::rethrow_exception(exception); }
        catch (const CommandFailure& error) { Reject(input, error.code, error.what()); }
        catch (const core::Error& error) {
            if (error.Code() == core::ErrorCode::RuntimeFault) PublishFault(error.what());
            Reject(input, WireError(error.Code()), error.what());
        }
        catch (const std::bad_alloc&) { Reject(input, wire::ErrorCode::ResourceLimit, "Host allocation failed"); }
        catch (const std::invalid_argument& error) { Reject(input, wire::ErrorCode::InvalidArgument, error.what()); }
        catch (const std::exception& error) { Reject(input, wire::ErrorCode::RequestFailed, error.what()); }
        catch (...) { Reject(input, wire::ErrorCode::RequestFailed, "Unknown inference operation failure"); }
    }

    std::shared_ptr<ModelRecord> Model(uint64_t id) {
        const auto found = models.find(id);
        if (found == models.end() || found->second->closed)
            throw CommandFailure(wire::ErrorCode::InvalidHandle, "Model handle is closed or unknown");
        return found->second;
    }
    std::shared_ptr<SessionRecord> Session(uint64_t id) {
        const auto found = sessions.find(id);
        if (found == sessions.end() || found->second->closed)
            throw CommandFailure(wire::ErrorCode::InvalidHandle, "Session handle is closed or unknown");
        return found->second;
    }
    std::shared_ptr<RequestRecord> Request(uint64_t id, bool cleanup = false) {
        const auto found = requests.find(id);
        if (found == requests.end() || (!cleanup && found->second->closing))
            throw CommandFailure(wire::ErrorCode::InvalidHandle, "Request handle is closed or unknown");
        return found->second;
    }

    wire::WorkerInfo QueryWorker() {
        wire::WorkerInfo info;
        info.domainStatus = domainFaulted.load() ? wire::DomainStatus::Faulted :
            stopping.load() ? wire::DomainStatus::Stopping :
            configured ? wire::DomainStatus::Ready : wire::DomainStatus::Starting;
        if (scheduler) {
            const auto snapshot = scheduler->Snapshot();
            if (snapshot.faulted && !domainFaulted.load()) PublishFault(snapshot.faultMessage);
            if (snapshot.faulted) info.domainStatus = wire::DomainStatus::Faulted;
            info.accepting = snapshot.accepting && !stopping.load() && !domainFaulted.load();
            info.stopping = snapshot.stopping || stopping.load();
            info.faulted = snapshot.faulted || domainFaulted.load();
            info.outstandingRequests = snapshot.outstandingRequests;
            info.queuedRequests = snapshot.queuedRequests;
            info.activeRequests = snapshot.activeRequests;
            info.reservedTokens = snapshot.reservedTokens;
            info.reservedSessionCacheBytes = snapshot.reservedSessionCacheBytes;
        }
        info.ipcOutstandingRequests = ipcOutstanding;
        info.retainedRequestHandles = requests.size();
        info.transportBytes = transportBytes + uint64_t(requests.size()) * RetainedHandleBytes;
        info.droppedLogs = droppedLogs.load();
        {
            std::lock_guard<std::mutex> lock(inputMutex);
            info.pendingCommands = pendingCommands;
            info.ingressBytes = ingressBytes;
            info.transportBytes += pendingCommands * limits.maxFinalFrameBytes;
        }
        { std::lock_guard<std::mutex> lock(logMutex); info.transportBytes += logBytes; }
        return info;
    }

    void Configure(const std::shared_ptr<Input>& input, const wire::Command& command) {
        if (configured || stopping.load()) throw CommandFailure(wire::ErrorCode::InvalidArgument, "Worker limits are already fixed");
        wire::Limits selected;
        wire::ValidationError error;
        if (!wire::negotiate(command.limits, command.requiredCapabilities,
                             wire::configure_limits_ceiling(wire::hard_limits(), command.requiredCapabilities),
                             wire::supported_capabilities(), selected, error)) {
            throw CommandFailure(error.code, error.message);
        }
        const uint64_t reservedBase = uint64_t(selected.maxPendingCommands) * selected.maxFinalFrameBytes +
            selected.maxLogQueueBytes + uint64_t(selected.maxRetainedRequestHandles) * RetainedHandleBytes;
        const uint64_t oneRequest = uint64_t(selected.tokenWindow) * selected.maxTokenFrameBytes +
            selected.maxTerminalFrameBytes + selected.maxFinalFrameBytes + selected.maxTokenFrameBytes;
        if (reservedBase > selected.maxTransportBytes || oneRequest > selected.maxTransportBytes - reservedBase)
            throw CommandFailure(wire::ErrorCode::InvalidArgument, "Transport budget cannot reserve control, handle, log and request slots");
        auto newScheduler = std::make_unique<core::Scheduler>(CoreLimits(selected, command.maxDecodeBatchSize));
        {
            std::scoped_lock lock(inputMutex, logMutex);
            if (pendingCommands > selected.maxPendingCommands || ingressBytes > selected.maxIngressBytes)
                throw CommandFailure(wire::ErrorCode::ResourceLimit, "Configure exceeds selected ingress budget");
            if (logBytes > selected.maxLogQueueBytes)
                throw CommandFailure(wire::ErrorCode::ResourceLimit, "Configure cannot shrink below queued log bytes");
            limits = selected;
            limitsSlots[1] = selected;
            publishedLimitsSlot.store(1, std::memory_order_release);
            logLimit.store(limits.maxLogQueueBytes);
        }
        scheduler = std::move(newScheduler);
        transportBase = reservedBase;
        configured = true;
        auto response = ResponseFor(*input);
        response.limits = limits;
        response.maxDecodeBatchSize = command.maxDecodeBatchSize;
        response.capabilities = wire::supported_capabilities();
        response.worker.domainStatus = wire::DomainStatus::Ready;
        SendResponse(std::move(response), input);
    }

    void TrimRuntimeMemory(const std::shared_ptr<Input>& input) {
        RequireReady();
        if (liveSessions > 0 || !requests.empty() || lifecyclePending > 0 || transferPending.load() > 0) {
            throw CommandFailure(
                wire::ErrorCode::Busy,
                "Cannot trim runtime memory while sessions, transfers, or requests are active");
        }
        auto self = shared_from_this();
        Lifecycle([self, input] {
            wire::RuntimeMemoryInfo memory;
            std::exception_ptr failure;
            try {
                self->RequireReady();
                memory = self->factory->TrimRuntimeMemory();
                self->CheckLifecycleFault();
                self->RequireReady();
            } catch (...) {
                failure = std::current_exception();
                bool runtimeCause = false;
                try { std::rethrow_exception(failure); }
                catch (const core::Error& error) {
                    runtimeCause = error.Code() == core::ErrorCode::RuntimeFault;
                    if (runtimeCause) self->PublishFault(error.what());
                } catch (...) {}
                try {
                    self->CheckLifecycleFault();
                    if (!runtimeCause && self->domainFaulted.load()) self->RequireReady();
                } catch (...) { failure = std::current_exception(); }
            }
            self->Post([self, input, memory = std::move(memory), failure] {
                if (failure) { self->RejectException(input, failure); return; }
                if (self->stopping.load() || self->domainFaulted.load()) {
                    self->Reject(input, self->domainFaulted.load() ? wire::ErrorCode::RuntimeFault : wire::ErrorCode::SchedulerStopped,
                                 "Worker stopped before memory trim completion");
                    return;
                }
                auto response = self->ResponseFor(*input);
                response.runtimeMemory = std::move(memory);
                self->SendResponse(std::move(response), input);
            });
        });
    }

    void QueryRuntimeMemory(const std::shared_ptr<Input>& input) {
        RequireReady();
        if (lifecyclePending) {
            // Load/create/release may be waiting for GPU work. Do not queue
            // observation behind that wait or accumulate diagnostic jobs.
            auto response = ResponseFor(*input);
            response.runtimeMemory = {wire::RuntimeMemoryState::Busy, std::nullopt};
            SendResponse(std::move(response), input);
            return;
        }
        auto self = shared_from_this();
        Lifecycle([self, input] {
            wire::RuntimeMemoryInfo memory;
            std::exception_ptr failure;
            try {
                self->RequireReady();
                memory = self->factory->QueryRuntimeMemory();
            } catch (...) { failure = std::current_exception(); }
            self->Post([self, input, memory, failure] {
                if (failure) { self->RejectException(input, failure); return; }
                auto response = self->ResponseFor(*input);
                response.runtimeMemory = memory;
                self->SendResponse(std::move(response), input);
            });
        });
    }

    void LoadModel(const std::shared_ptr<Input>& input, const wire::Command& command) {
        RequireReady();
        if (liveModels >= limits.maxLoadedModels) throw CommandFailure(wire::ErrorCode::ResourceLimit, "Loaded model limit reached");
        if (wire::model_capability(command.backend).empty())
            throw CommandFailure(wire::ErrorCode::UnsupportedModel,
                                 "Worker supports Qwen3 NF4/BF16, Qwen3.5 Hybrid NF4/BF16, Qwen4Exp NF4, MuseGlimmer MLX4/NF4/INT4Sym, MistralLarge5 MXFP4 and Dory2 BF16/MLX");
        const auto capability = wire::model_capability(command.backend, command.kvType);
        if (capability.empty())
            throw CommandFailure(wire::ErrorCode::InvalidArgument, "Shared inference requires BF16 KV");
        if (command.maxSessions > limits.maxSessions)
            throw CommandFailure(wire::ErrorCode::ResourceLimit, "Model session limit exceeds negotiated limit");
        if (nextModelId == (std::numeric_limits<uint64_t>::max)())
            throw CommandFailure(wire::ErrorCode::ResourceLimit, "Model IDs exhausted; restart Worker");
        auto record = std::make_shared<ModelRecord>();
        record->id = nextModelId++;
        record->capability = capability;
        record->sessionLimit = command.maxSessions;
        record->cacheLimit = static_cast<size_t>(command.maxSessionCacheBytes);
        if (limits.maxSessionCacheBytes && (!record->cacheLimit || record->cacheLimit > limits.maxSessionCacheBytes))
            record->cacheLimit = static_cast<size_t>(limits.maxSessionCacheBytes);
        const InferenceModelOptions options{static_cast<int>(command.maxSequenceLength), record->sessionLimit,
                                             record->cacheLimit, command.allocationLimits, command.kvType};
        auto self = shared_from_this();
        ++liveModels;
        try {
            Lifecycle([self, input, record, directory = command.modelDirectory,
                       backend = command.backend, options] {
                std::exception_ptr failure;
                try {
                    self->RequireReady();
                    if (backend == "qwen3_nf4") record->model = self->factory->LoadQwen3(directory, options);
                    else if (backend == "qwen3_bf16") record->model = self->factory->LoadQwen3Bf16(directory, options);
                    else if (backend == "qwen35_nf4") record->model = self->factory->LoadQwen35(directory, options);
                    else if (backend == "qwen35_bf16") record->model = self->factory->LoadQwen35Bf16(directory, options);
                    else if (backend == "qwen4exp_nf4") record->model = self->factory->LoadQwen4Exp(directory, options);
                    else if (backend == "muse_glimmer_mlx4") record->model = self->factory->LoadMuseGlimmer(directory, options);
                    else if (backend == "muse_glimmer_nf4") record->model = self->factory->LoadMuseGlimmerNf4(directory, options);
                    else if (backend == "mistral_large5_mxfp4") record->model = self->factory->LoadMistralLarge5(directory, options);
                    else if (backend == "dory2_bf16") record->model = self->factory->LoadDory2Bf16(directory, options);
                    else if (backend == "dory2_mlx") record->model = self->factory->LoadDory2Mlx(directory, options);
                    else throw CommandFailure(wire::ErrorCode::UnsupportedModel, "Unsupported model backend");
                    self->CheckLifecycleFault();
                    self->RequireReady();
                    if (!record->model || record->model->VocabSize() <= 0 || record->model->MaxSequenceLength() <= 0)
                        throw core::Error(core::ErrorCode::RuntimeFault, "Model factory returned invalid metadata");
                    record->memory = record->model->MemoryInfo();
                    record->telemetry = record->model->TelemetryInfo();
                    if (record->memory.has_value() != options.allocationLimits.has_value() ||
                        (record->memory && !(record->memory->limits == *options.allocationLimits))) {
                        throw core::Error(core::ErrorCode::RuntimeFault, "Model factory did not enforce allocation limits");
                    }
                } catch (...) {
                    failure = std::current_exception();
                    record->model.reset();
                    self->CheckLifecycleFault();
                }
                self->Post([self, input, record, failure] {
                    if (failure) { --self->liveModels; self->RejectException(input, failure); return; }
                    self->models.emplace(record->id, record);
                    if (self->stopping.load() || self->domainFaulted.load()) {
                        record->closed = true;
                        self->Reject(input, self->domainFaulted.load() ? wire::ErrorCode::RuntimeFault : wire::ErrorCode::SchedulerStopped,
                                     "Worker stopped before model publication");
                        return;
                    }
                    if (self->PdShmPoolEnabled() && aila::env::read_flag("AILA_PD_PREWARM_SHM_POOL", false)) {
                        try {
                            self->Transfer([self] { self->PrewarmPdShmPoolIfRequested(); });
                        } catch (...) {
                            self->Log(2, "[PDTransfer] SHM pool prewarm enqueue skipped");
                        }
                    }
                    auto response = self->ResponseFor(*input);
                    response.model = {record->id, static_cast<uint32_t>(record->model->VocabSize()),
                        static_cast<uint32_t>(record->model->MaxSequenceLength()),
                        record->model->SessionReservationBytes(),
                        {std::string(record->capability), "token_requests_v1", "session_lifecycle_v1"}};
                    if (record->memory) {
                        response.model.memory = record->memory;
                        response.model.capabilities.emplace_back("allocation_limits_v1");
                    }
                    if (record->telemetry) {
                        response.model.telemetry = record->telemetry;
                    }
                    if (record->model->VisionEnabled()) {
                        response.model.capabilities.emplace_back("vision_input_v1");
                    }
                    if (record->model->SupportsStateTransfer()) {
                        response.model.capabilities.emplace_back("state_transfer_v1");
                        response.model.capabilities.emplace_back("state_snapshot_v2");
                        response.model.stateFingerprint = record->model->StateFingerprint();
                        response.model.stateTruncationMode = record->model->StateTruncationMode();
                    }
                    self->SendResponse(std::move(response), input);
                });
            });
        } catch (...) { --liveModels; throw; }
    }

    void CreateSession(const std::shared_ptr<Input>& input, const wire::Command& command) {
        RequireReady();
        auto model = Model(command.modelId);
        const uint64_t reservation = model->model->SessionReservationBytes();
        if (liveSessions >= limits.maxSessions || model->sessions >= model->sessionLimit ||
            (model->cacheLimit && reservation > model->cacheLimit / (model->sessions + 1)) ||
            (limits.maxSessionCacheBytes && reservation > limits.maxSessionCacheBytes - sessionCacheBytes))
            throw CommandFailure(wire::ErrorCode::ResourceLimit, "Session count or cache reservation limit reached");
        if (nextSessionId == (std::numeric_limits<uint64_t>::max)())
            throw CommandFailure(wire::ErrorCode::ResourceLimit, "Session IDs exhausted; restart Worker");
        auto record = std::make_shared<SessionRecord>();
        record->id = nextSessionId++;
        record->model = model;
        auto self = shared_from_this();
        ++model->sessions;
        ++liveSessions;
        sessionCacheBytes += reservation;
        try {
            Lifecycle([self, input, record, reservation] {
                std::exception_ptr failure;
                try {
                    self->RequireReady();
                    record->session = record->model->model->CreateSession();
                    self->CheckLifecycleFault();
                    self->RequireReady();
                    if (!record->session || record->session->CacheBytes() != reservation)
                        throw core::Error(core::ErrorCode::RuntimeFault, "Session cache reservation did not match allocation");
                } catch (...) {
                    failure = std::current_exception();
                    record->session.reset();
                    self->CheckLifecycleFault();
                }
                self->Post([self, input, record, reservation, failure] {
                    if (failure) {
                        --self->liveSessions;
                        --record->model->sessions;
                        self->sessionCacheBytes -= reservation;
                        self->RejectException(input, failure);
                        return;
                    }
                    self->sessions.emplace(record->id, record);
                    if (self->stopping.load() || self->domainFaulted.load()) {
                        record->closed = true;
                        self->Reject(input, self->domainFaulted.load() ? wire::ErrorCode::RuntimeFault : wire::ErrorCode::SchedulerStopped,
                                     "Worker stopped before Session publication");
                        return;
                    }
                    auto response = self->ResponseFor(*input);
                    response.session = {record->id, record->model->id,
                        static_cast<uint32_t>(record->session->Capacity()), record->session->CacheBytes(), false, 0};
                    self->SendResponse(std::move(response), input);
                });
            });
        } catch (...) {
            --model->sessions; --liveSessions; sessionCacheBytes -= reservation; throw;
        }
    }

    void ChangeContext(const std::shared_ptr<Input>& input, const wire::Command& command) {
        RequireReady();
        auto record = Session(command.sessionId);
        if (record->contextPending || record->session->Busy())
            throw CommandFailure(wire::ErrorCode::Busy, "Session already has an active context operation or request");
        auto self = shared_from_this();
        record->contextPending = true;
        try {
            Lifecycle([self, input, record, method = command.method, length = command.contextLength] {
                std::exception_ptr failure;
                uint32_t restored = 0;
                try {
                    self->RequireReady();
                    if (method == wire::Method::SessionReset) record->session->Reset();
                    else restored = static_cast<uint32_t>(record->session->Truncate(static_cast<int>(length)));
                    self->CheckLifecycleFault();
                    self->RequireReady();
                } catch (...) {
                    failure = std::current_exception();
                    bool runtimeCause = false;
                    try { std::rethrow_exception(failure); }
                    catch (const core::Error& error) {
                        runtimeCause = error.Code() == core::ErrorCode::RuntimeFault;
                        // Stop subsequent lifecycle jobs before waiting for
                        // this operation's control-thread response publication.
                        if (runtimeCause) self->PublishFault(error.what());
                    } catch (...) {}
                    // Keep completion bookkeeping even if the final drain
                    // discovers a device fault after a local exception.
                    try {
                        self->CheckLifecycleFault();
                        if (!runtimeCause && self->domainFaulted.load()) self->RequireReady();
                    }
                    catch (...) { failure = std::current_exception(); }
                }
                self->Post([self, input, record, restored, failure] {
                    record->contextPending = false;
                    if (failure) { self->RejectException(input, failure); return; }
                    if (self->stopping.load() || self->domainFaulted.load()) {
                        self->Reject(input, self->domainFaulted.load() ? wire::ErrorCode::RuntimeFault : wire::ErrorCode::SchedulerStopped,
                                     "Worker stopped before context operation publication");
                        return;
                    }
                    auto response = self->ResponseFor(*input);
                    response.session = {record->id, record->model->id,
                        static_cast<uint32_t>(record->session->Capacity()), record->session->CacheBytes(), false, restored};
                    self->SendResponse(std::move(response), input);
                });
            });
        } catch (...) { record->contextPending = false; throw; }
    }


    bool PdShmPoolEnabled() const noexcept {
        return pdShmPoolEnabled;
    }

    size_t PdShmPoolMaxBytes() const noexcept {
        return pdShmPoolMaxBytes;
    }

    static long CurrentPid() noexcept {
#ifdef _WIN32
        return static_cast<long>(::_getpid());
#else
        return static_cast<long>(::getpid());
#endif
    }

    void PrewarmPdShmPoolIfRequested() noexcept {
        try {
            if (!PdShmPoolEnabled() || stopping.load() || abort.load()) return;
            if (!aila::env::read_flag("AILA_PD_PREWARM_SHM_POOL", false)) return;
            if (aila::env::read_int_raw("AILA_PD_PREWARM_DECODE_SESSIONS", 1) <= 0) return;
            constexpr size_t kDefaultPoolSlotBytes = 256ull << 20;
            const size_t slotBytes = std::min(kDefaultPoolSlotBytes, PdShmPoolMaxBytes());
            if (slotBytes < (16ull << 20)) return;
            {
                std::lock_guard<std::mutex> lock(exportedTransfersMutex);
                for (const auto& slot : shmPool) {
                    if (slot.segment.Valid() && slot.segment.IsMapped()) return;
                }
            }
            const std::string key = "aila_pd_pool_" + std::to_string(CurrentPid()) + "_0_g1";
            const auto t0 = Clock::now();
            auto segment = ipc::SharedMemorySegment::Create(key, slotBytes);
            const auto t1 = Clock::now();
            segment.PrefaultPages();
            const auto t2 = Clock::now();
            bool installed = false;
            ipc::SharedMemorySegment discardedSegment;
            {
                std::lock_guard<std::mutex> lock(exportedTransfersMutex);
                if (!shmPool.empty() && shmPool[0].segment.Valid() && shmPool[0].segment.IsMapped()) {
                    discardedSegment = std::move(segment);
                } else {
                    if (shmPool.empty()) shmPool.emplace_back();
                    discardedSegment = std::move(shmPool[0].segment);
                    shmPool[0].segment = std::move(segment);
                    shmPool[0].generation = 1;
                    shmPool[0].inUse = false;
                    installed = true;
                }
            }
            discardedSegment.Close();
            if (!installed) return;
            const double createMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double prefaultMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
            Log(1, "[PDTransfer] prewarmed SHM pool slot " + std::to_string(slotBytes >> 20) +
                   " MiB in " + std::to_string(static_cast<int>(createMs + prefaultMs + 0.5)) +
                   " ms (create=" + std::to_string(static_cast<int>(createMs + 0.5)) +
                   " prefault=" + std::to_string(static_cast<int>(prefaultMs + 0.5)) + ")");
        } catch (const std::exception& error) {
            Log(2, std::string("[PDTransfer] SHM pool prewarm skipped: ") + error.what());
        } catch (...) {
            Log(2, "[PDTransfer] SHM pool prewarm skipped");
        }
    }

    void ExportState(const std::shared_ptr<Input>& input, wire::Command command) {
        RequireReady();
        auto record = Session(command.sessionId);
        if (record->contextPending || record->session->Busy())
            throw CommandFailure(wire::ErrorCode::Busy, "Session already has an active context operation or request");
        {
            std::lock_guard<std::mutex> lock(exportedTransfersMutex);
            if (command.transferFilePath.empty()) {
                if (exportedTransfers.size() + activePooledTransfers.size() >= 32) {
                    throw CommandFailure(wire::ErrorCode::ResourceLimit, "Too many unreleased exported state transfers");
                }
                if (exportedTransfers.count(command.transferKey) != 0 ||
                    activePooledTransfers.count(command.transferKey) != 0) {
                    throw CommandFailure(wire::ErrorCode::InvalidArgument, "Duplicate state transfer key");
                }
            } else {
                if (!aila::state::IsValidTransferFilePath(command.transferFilePath) ||
                    !aila::state::IsAllowedStateFileExtension(command.transferFilePath)) {
                    throw CommandFailure(wire::ErrorCode::InvalidArgument, "Invalid transfer_file_path for export");
                }
                std::error_code symEc;
                const auto p = std::filesystem::u8path(command.transferFilePath);
                if (std::filesystem::is_symlink(p, symEc)) {
                    throw CommandFailure(wire::ErrorCode::InvalidArgument, "Refusing to export state to symlink");
                }
                const auto allowedDir = GetAllowedStateCacheDir();
                if (!allowedDir.empty() && !aila::state::IsPathWithinDirectory(p, allowedDir)) {
                    throw CommandFailure(wire::ErrorCode::InvalidArgument, "Export transfer_file_path outside allowed state cache directory");
                }
            }
        }
        auto self = shared_from_this();
        record->contextPending = true;
        try {
            Transfer([self, input, record, transferKey = std::move(command.transferKey),
                      transferFilePath = std::move(command.transferFilePath)]() mutable {
                std::exception_ptr failure;
                uint64_t transferBytes = 0;
                uint32_t contextLength = 0;
                std::string effectiveKey = transferKey;
                core::SessionState::StateSnapshotMeta exportedMeta;
                ipc::SharedMemorySegment oneShotSegment;
                bool usedPool = false;
                size_t poolIdx = 0;
                try {
                    self->RequireReady();
                    if (!transferFilePath.empty()) {
                        const size_t written = record->session->ExportStateToFile(transferFilePath, &exportedMeta);
                        transferBytes = static_cast<uint64_t>(written);
                        contextLength = static_cast<uint32_t>(record->session->ContextLength());
                        self->CheckLifecycleFault();
                        self->RequireReady();
                    } else {
                    const size_t required = record->session->EstimateStateTransferBytes();
                    constexpr size_t kDefaultPoolSlotBytes = 256ull << 20;
                    constexpr size_t kPoolGranularityBytes = 64ull << 20;
                    constexpr size_t kOversizedSlotThresholdBytes = 512ull << 20;
                    constexpr size_t kMaxPoolSlots = 4;
                    const size_t maxPooledSlotBytes = self->PdShmPoolMaxBytes();
                    auto alignUp = [](size_t v, size_t g) { return ((v + g - 1) / g) * g; };

                    if (self->PdShmPoolEnabled() && required > 0 && required <= maxPooledSlotBytes) {
                        bool needCreate = false;
                        size_t allocCap = 0;
                        uint64_t newGen = 0;
                        const bool requestOversized = required > kOversizedSlotThresholdBytes;
                        {
                            std::lock_guard<std::mutex> lock(self->exportedTransfersMutex);
                            size_t bestFit = kMaxPoolSlots;
                            size_t firstFree = kMaxPoolSlots;
                            size_t oversizedSlot = kMaxPoolSlots;
                            for (size_t i = 0; i < self->shmPool.size(); ++i) {
                                auto& slot = self->shmPool[i];
                                const bool mapped = slot.segment.Valid() && slot.segment.IsMapped();
                                if (mapped && slot.segment.Size() > kOversizedSlotThresholdBytes) {
                                    if (oversizedSlot == kMaxPoolSlots) oversizedSlot = i;
                                }
                                if (slot.inUse) continue;
                                if (firstFree == kMaxPoolSlots) firstFree = i;
                                if (mapped && slot.segment.Size() >= required) {
                                    if (bestFit == kMaxPoolSlots ||
                                        slot.segment.Size() < self->shmPool[bestFit].segment.Size()) {
                                        bestFit = i;
                                    }
                                }
                            }
                            auto setCreate = [&](size_t idx) {
                                poolIdx = idx;
                                self->shmPool[poolIdx].inUse = true;
                                needCreate = true;
                                newGen = ++self->shmPool[poolIdx].generation;
                                allocCap = std::min(maxPooledSlotBytes,
                                                    alignUp(std::max(required, kDefaultPoolSlotBytes),
                                                            kPoolGranularityBytes));
                                usedPool = true;
                            };
                            if (bestFit < kMaxPoolSlots) {
                                poolIdx = bestFit;
                                self->shmPool[poolIdx].inUse = true;
                                usedPool = true;
                            } else if (requestOversized && oversizedSlot < kMaxPoolSlots &&
                                       self->shmPool[oversizedSlot].inUse) {
                                // Keep at most one oversized (>512 MiB) pooled slot; a concurrent
                                // oversized transfer falls back to a one-shot segment.
                            } else if (requestOversized && oversizedSlot < kMaxPoolSlots) {
                                setCreate(oversizedSlot);
                            } else if (firstFree < kMaxPoolSlots) {
                                setCreate(firstFree);
                            } else if (self->shmPool.size() < kMaxPoolSlots) {
                                poolIdx = self->shmPool.size();
                                self->shmPool.emplace_back();
                                setCreate(poolIdx);
                            }
                        }
                        if (usedPool) {
                            if (needCreate) {
                                std::string newKey = "aila_pd_pool_" + std::to_string(CurrentPid()) + "_" +
                                                     std::to_string(poolIdx) + "_g" + std::to_string(newGen);
                                const auto tPool0 = Clock::now();
                                auto freshSeg = ipc::SharedMemorySegment::Create(std::move(newKey), allocCap);
                                const auto tPool1 = Clock::now();
                                // Prefault normal pool slots so the first export avoids page-fault
                                // storms; oversized (>512 MiB) slots are touched on first export
                                // instead, avoiding a multi-hundred-ms eager zeroing stall.
                                if (allocCap <= kOversizedSlotThresholdBytes) {
                                    freshSeg.PrefaultPages();
                                }
                                const auto tPool2 = Clock::now();
                                ipc::SharedMemorySegment replacedSeg;
                                {
                                    std::lock_guard<std::mutex> lock(self->exportedTransfersMutex);
                                    replacedSeg = std::move(self->shmPool[poolIdx].segment);
                                    self->shmPool[poolIdx].segment = std::move(freshSeg);
                                }
                                replacedSeg.Close();
                                const double createMs = std::chrono::duration<double, std::milli>(tPool1 - tPool0).count();
                                const double prefaultMs = std::chrono::duration<double, std::milli>(tPool2 - tPool1).count();
                                self->Log(1, "[PDTransfer] SHM pool create slot=" + std::to_string(poolIdx) +
                                             " mb=" + std::to_string(allocCap >> 20) +
                                             " create_ms=" + std::to_string(static_cast<int>(createMs + 0.5)) +
                                             " prefault_ms=" + std::to_string(static_cast<int>(prefaultMs + 0.5)));
                            }
                            void* dstPtr = nullptr;
                            size_t dstSize = 0;
                            {
                                std::lock_guard<std::mutex> lock(self->exportedTransfersMutex);
                                auto& seg = self->shmPool[poolIdx].segment;
                                dstPtr = seg.Data();
                                dstSize = seg.Size();
                                effectiveKey = seg.Key();
                            }
                            const size_t written = record->session->ExportState(dstPtr, dstSize, &exportedMeta);
                            transferBytes = static_cast<uint64_t>(written);
                            contextLength = static_cast<uint32_t>(record->session->ContextLength());
                            self->CheckLifecycleFault();
                            self->RequireReady();
                            {
                                std::lock_guard<std::mutex> lock(self->exportedTransfersMutex);
                                if (self->stopping.load() || self->domainFaulted.load()) {
                                    self->shmPool[poolIdx].inUse = false;
                                    usedPool = false;
                                    self->RequireReady();
                                }
                                self->activePooledTransfers[effectiveKey] = poolIdx;
                            }
                        }
                    }

                    if (!usedPool) {
                        oneShotSegment = ipc::SharedMemorySegment::Create(transferKey, required);
                        const size_t written = record->session->ExportState(oneShotSegment.Data(), oneShotSegment.Size(), &exportedMeta);
                        oneShotSegment.Unmap();
                        transferBytes = static_cast<uint64_t>(written);
                        contextLength = static_cast<uint32_t>(record->session->ContextLength());
                        self->CheckLifecycleFault();
                        self->RequireReady();
                        bool stoppedBeforePublish = false;
                        {
                            std::lock_guard<std::mutex> lock(self->exportedTransfersMutex);
                            if (self->stopping.load() || self->domainFaulted.load()) {
                                stoppedBeforePublish = true;
                            } else {
                                self->exportedTransfers.emplace(transferKey, std::move(oneShotSegment));
                            }
                        }
                        if (stoppedBeforePublish) {
                            oneShotSegment.Close();
                            self->RequireReady();
                        }
                    }
                    } // end SHM vs File branch
                } catch (...) {
                    if (usedPool) {
                        std::lock_guard<std::mutex> lock(self->exportedTransfersMutex);
                        self->activePooledTransfers.erase(effectiveKey);
                        if (poolIdx < self->shmPool.size()) {
                            self->shmPool[poolIdx].inUse = false;
                        }
                    }
                    oneShotSegment.Close();
                    failure = std::current_exception();
                    bool runtimeCause = false;
                    try { std::rethrow_exception(failure); }
                    catch (const core::Error& error) {
                        runtimeCause = error.Code() == core::ErrorCode::RuntimeFault;
                        if (runtimeCause) self->PublishFault(error.what());
                    } catch (...) {}
                    try {
                        self->CheckLifecycleFault();
                        if (!runtimeCause && self->domainFaulted.load()) self->RequireReady();
                    } catch (...) { failure = std::current_exception(); }
                }
                self->Post([self, input, record, effectiveKey = std::move(effectiveKey), transferFilePath = std::move(transferFilePath), exportedMeta = std::move(exportedMeta), usedPool, transferBytes, contextLength, failure] {
                    record->contextPending = false;
                    if (failure) { self->RejectException(input, failure); return; }
                    if (self->stopping.load() || self->domainFaulted.load()) {
                        ipc::SharedMemorySegment retiredSegment;
                        {
                            std::lock_guard<std::mutex> lock(self->exportedTransfersMutex);
                            if (usedPool) {
                                auto it = self->activePooledTransfers.find(effectiveKey);
                                if (it != self->activePooledTransfers.end()) {
                                    if (it->second < self->shmPool.size()) self->shmPool[it->second].inUse = false;
                                    self->activePooledTransfers.erase(it);
                                }
                            } else {
                                auto it = self->exportedTransfers.find(effectiveKey);
                                if (it != self->exportedTransfers.end()) {
                                    retiredSegment = std::move(it->second);
                                    self->exportedTransfers.erase(it);
                                }
                            }
                        }
                        self->DeferCloseSegment(std::move(retiredSegment));
                        self->Reject(input, self->domainFaulted.load() ? wire::ErrorCode::RuntimeFault : wire::ErrorCode::SchedulerStopped,
                                     "Worker stopped before state export publication");
                        return;
                    }
                    auto response = self->ResponseFor(*input);
                    response.stateTransfer.session = {record->id, record->model->id,
                        static_cast<uint32_t>(record->session->Capacity()), record->session->CacheBytes(), false, contextLength};
                    if (!transferFilePath.empty()) {
                        response.stateTransfer.transferFilePath = transferFilePath;
                    } else {
                        response.stateTransfer.transferKey = effectiveKey;
                    }
                    response.stateTransfer.transferBytes = transferBytes;
                    if (exportedMeta.supported) {
                        response.stateTransfer.stateFingerprint = exportedMeta.stateFingerprint;
                        response.stateTransfer.truncationMode = exportedMeta.truncationMode;
                        response.stateTransfer.checkpointLengths = exportedMeta.checkpointLengths;
                        response.stateTransfer.hasDraftState = exportedMeta.hasDraftState;
                    }
                    self->SendResponse(std::move(response), input);
                });
            });
        } catch (...) { record->contextPending = false; throw; }
    }

    void ImportState(const std::shared_ptr<Input>& input, wire::Command command) {
        RequireReady();
        if (!command.transferFilePath.empty()) {
            if (!aila::state::IsValidTransferFilePath(command.transferFilePath) ||
                !aila::state::IsAllowedStateFileExtension(command.transferFilePath)) {
                throw CommandFailure(wire::ErrorCode::InvalidArgument, "Invalid transfer_file_path for import");
            }
            std::error_code symEc;
            const auto p = std::filesystem::u8path(command.transferFilePath);
            if (std::filesystem::is_symlink(p, symEc)) {
                throw CommandFailure(wire::ErrorCode::InvalidArgument, "Refusing to import state from symlink");
            }
            const auto allowedDir = GetAllowedStateCacheDir();
            if (!allowedDir.empty() && !aila::state::IsPathWithinDirectory(p, allowedDir)) {
                throw CommandFailure(wire::ErrorCode::InvalidArgument, "Import transfer_file_path outside allowed state cache directory");
            }
        }
        auto record = Session(command.sessionId);
        if (record->contextPending || record->session->Busy())
            throw CommandFailure(wire::ErrorCode::Busy, "Session already has an active context operation or request");
        auto self = shared_from_this();
        record->contextPending = true;
        try {
            Transfer([self, input, record, transferKey = std::move(command.transferKey),
                      transferFilePath = std::move(command.transferFilePath),
                      transferBytes = command.transferBytes]() mutable {
                std::exception_ptr failure;
                uint32_t contextLength = 0;
                try {
                    self->RequireReady();
                    if (!transferFilePath.empty()) {
                        record->session->ImportStateFromFile(transferFilePath);
                    } else if (self->PdShmPoolEnabled() && transferKey.rfind("aila_pd_pool_", 0) == 0) {
                        std::shared_ptr<ipc::SharedMemorySegment> cachedSeg;
                        std::vector<std::shared_ptr<ipc::SharedMemorySegment>> evicted;
                        {
                            std::lock_guard<std::mutex> lock(self->importedShmCacheMutex);
                            for (auto it = self->importedShmCache.begin(); it != self->importedShmCache.end(); ++it) {
                                if (*it && (*it)->Key() == transferKey && (*it)->Valid() &&
                                    (*it)->Size() >= static_cast<size_t>(transferBytes)) {
                                    self->importedShmCache.splice(self->importedShmCache.begin(), self->importedShmCache, it);
                                    cachedSeg = self->importedShmCache.front();
                                    break;
                                }
                            }
                        }
                        if (!cachedSeg) {
                            const auto tMap0 = Clock::now();
                            auto fresh = std::make_shared<ipc::SharedMemorySegment>(
                                ipc::SharedMemorySegment::OpenReadOnlyFull(
                                    transferKey, static_cast<size_t>(transferBytes)));
                            const auto tMap1 = Clock::now();
                            const double mapMs = std::chrono::duration<double, std::milli>(tMap1 - tMap0).count();
                            {
                                std::lock_guard<std::mutex> lock(self->importedShmCacheMutex);
                                const size_t genPos = transferKey.rfind("_g");
                                if (genPos != std::string::npos) {
                                    const std::string slotPrefix = transferKey.substr(0, genPos + 2);
                                    for (auto it = self->importedShmCache.begin(); it != self->importedShmCache.end(); ) {
                                        if (*it && (*it)->Key().rfind(slotPrefix, 0) == 0 && (*it)->Key() != transferKey) {
                                            evicted.push_back(std::move(*it));
                                            it = self->importedShmCache.erase(it);
                                        } else {
                                            ++it;
                                        }
                                    }
                                }
                                self->importedShmCache.push_front(fresh);
                                while (self->importedShmCache.size() > 4) {
                                    evicted.push_back(std::move(self->importedShmCache.back()));
                                    self->importedShmCache.pop_back();
                                }
                            }
                            evicted.clear();
                            cachedSeg = std::move(fresh);
                            self->Log(1, "[PDTransfer] D mapped SHM key=" + transferKey +
                                         " mb=" + std::to_string(static_cast<double>(transferBytes) / (1024.0 * 1024.0)) +
                                         " map_ms=" + std::to_string(static_cast<int>(mapMs + 0.5)));
                        }
                        record->session->ImportState(cachedSeg->Data(), static_cast<size_t>(transferBytes));
                    } else {
                        auto segment = ipc::SharedMemorySegment::OpenReadOnly(
                            transferKey, static_cast<size_t>(transferBytes));
                        record->session->ImportState(segment.Data(), segment.Size());
                        segment.Close();
                    }
                    contextLength = static_cast<uint32_t>(record->session->ContextLength());
                    self->CheckLifecycleFault();
                    self->RequireReady();
                } catch (...) {
                    failure = std::current_exception();
                    bool runtimeCause = false;
                    try { std::rethrow_exception(failure); }
                    catch (const core::Error& error) {
                        runtimeCause = error.Code() == core::ErrorCode::RuntimeFault;
                        if (runtimeCause) self->PublishFault(error.what());
                    } catch (...) {}
                    try {
                        self->CheckLifecycleFault();
                        if (!runtimeCause && self->domainFaulted.load()) self->RequireReady();
                    } catch (...) { failure = std::current_exception(); }
                }
                self->Post([self, input, record, contextLength, failure] {
                    record->contextPending = false;
                    if (failure) { self->RejectException(input, failure); return; }
                    if (self->stopping.load() || self->domainFaulted.load()) {
                        self->Reject(input, self->domainFaulted.load() ? wire::ErrorCode::RuntimeFault : wire::ErrorCode::SchedulerStopped,
                                     "Worker stopped before state import publication");
                        return;
                    }
                    auto response = self->ResponseFor(*input);
                    response.session = {record->id, record->model->id,
                        static_cast<uint32_t>(record->session->Capacity()), record->session->CacheBytes(), false, contextLength};
                    self->SendResponse(std::move(response), input);
                });
            });
        } catch (...) { record->contextPending = false; throw; }
    }

    void ReleaseTransfer(const std::shared_ptr<Input>& input, const wire::Command& command) {
        ipc::SharedMemorySegment retiredSegment;
        {
            std::lock_guard<std::mutex> lock(exportedTransfersMutex);
            auto pit = activePooledTransfers.find(command.transferKey);
            if (pit != activePooledTransfers.end()) {
                if (pit->second < shmPool.size()) {
                    shmPool[pit->second].inUse = false;
                }
                activePooledTransfers.erase(pit);
            } else {
                auto it = exportedTransfers.find(command.transferKey);
                if (it != exportedTransfers.end()) {
                    retiredSegment = std::move(it->second);
                    exportedTransfers.erase(it);
                }
            }
        }
        DeferCloseSegment(std::move(retiredSegment));
        auto response = ResponseFor(*input);
        SendResponse(std::move(response), input);
    }

    void VisionEncode(const std::shared_ptr<Input>& input, wire::Command command) {
        RequireReady();
        auto record = Session(command.sessionId);
        if (record->contextPending || record->session->Busy())
            throw CommandFailure(wire::ErrorCode::Busy, "Session already has an active context operation or request");
        auto self = shared_from_this();
        record->contextPending = true;
        try {
            const bool inlineBytes = !command.imageByteLengths.empty();
            std::vector<std::vector<uint8_t>> unpackedImages;
            if (inlineBytes) {
                unpackedImages.reserve(command.imageByteLengths.size());
                size_t offset = 0;
                for (const uint32_t length : command.imageByteLengths) {
                    if (length == 0 || offset > command.imageBytes.size() ||
                        length > command.imageBytes.size() - offset) {
                        record->contextPending = false;
                        throw CommandFailure(wire::ErrorCode::InvalidArgument,
                                             "Inline vision image attachment length mismatch");
                    }
                    std::vector<uint8_t> image(length);
                    std::memcpy(image.data(), command.imageBytes.data() + offset, length);
                    offset += length;
                    unpackedImages.push_back(std::move(image));
                }
                if (offset != command.imageBytes.size()) {
                    record->contextPending = false;
                    throw CommandFailure(wire::ErrorCode::InvalidArgument,
                                         "Inline vision image attachment has trailing bytes");
                }
                command.imageBytes.clear();
                command.imageBytes.shrink_to_fit();
            }
            Lifecycle([self, input, record, inlineBytes,
                       paths = std::move(command.imagePaths),
                       images = std::move(unpackedImages)] {
                std::exception_ptr failure;
                core::VisionEncodeResult encoded;
                try {
                    self->RequireReady();
                    encoded = inlineBytes
                        ? record->session->EncodeVisionImageBytes(images)
                        : record->session->EncodeVisionImages(paths);
                    self->CheckLifecycleFault();
                    self->RequireReady();
                } catch (...) {
                    failure = std::current_exception();
                    bool runtimeCause = false;
                    try { std::rethrow_exception(failure); }
                    catch (const core::Error& error) {
                        runtimeCause = error.Code() == core::ErrorCode::RuntimeFault;
                        if (runtimeCause) self->PublishFault(error.what());
                    } catch (...) {}
                    try {
                        self->CheckLifecycleFault();
                        if (!runtimeCause && self->domainFaulted.load()) self->RequireReady();
                    } catch (...) { failure = std::current_exception(); }
                }
                self->Post([self, input, record, encoded = std::move(encoded), failure] {
                    record->contextPending = false;
                    if (failure) { self->RejectException(input, failure); return; }
                    if (self->stopping.load() || self->domainFaulted.load()) {
                        self->Reject(input, self->domainFaulted.load() ? wire::ErrorCode::RuntimeFault : wire::ErrorCode::SchedulerStopped,
                                     "Worker stopped before vision encode publication");
                        return;
                    }
                    auto response = self->ResponseFor(*input);
                    response.vision.sessionId = record->id;
                    response.vision.imageTokenId = encoded.imageTokenId;
                    response.vision.segments.reserve(encoded.segments.size());
                    for (const auto& seg : encoded.segments) {
                        response.vision.segments.push_back({
                            static_cast<uint32_t>(seg.tokenCount),
                            static_cast<uint32_t>(seg.gridT),
                            static_cast<uint32_t>(seg.gridH),
                            static_cast<uint32_t>(seg.gridW),
                        });
                    }
                    self->SendResponse(std::move(response), input);
                });
            });
        } catch (...) { record->contextPending = false; throw; }
    }

    void VisionApply(const std::shared_ptr<Input>& input, wire::Command command) {
        RequireReady();
        auto record = Session(command.sessionId);
        if (record->contextPending || record->session->Busy())
            throw CommandFailure(wire::ErrorCode::Busy, "Session already has an active context operation or request");
        auto self = shared_from_this();
        record->contextPending = true;
        try {
            std::vector<int> prompt(command.promptIds.begin(), command.promptIds.end());
            Lifecycle([self, input, record, prompt = std::move(prompt)] {
                std::exception_ptr failure;
                try {
                    self->RequireReady();
                    record->session->ApplyVisionPrompt(prompt);
                    self->CheckLifecycleFault();
                    self->RequireReady();
                } catch (...) {
                    failure = std::current_exception();
                    bool runtimeCause = false;
                    try { std::rethrow_exception(failure); }
                    catch (const core::Error& error) {
                        runtimeCause = error.Code() == core::ErrorCode::RuntimeFault;
                        if (runtimeCause) self->PublishFault(error.what());
                    } catch (...) {}
                    try {
                        self->CheckLifecycleFault();
                        if (!runtimeCause && self->domainFaulted.load()) self->RequireReady();
                    } catch (...) { failure = std::current_exception(); }
                }
                self->Post([self, input, record, failure] {
                    record->contextPending = false;
                    if (failure) { self->RejectException(input, failure); return; }
                    if (self->stopping.load() || self->domainFaulted.load()) {
                        self->Reject(input, self->domainFaulted.load() ? wire::ErrorCode::RuntimeFault : wire::ErrorCode::SchedulerStopped,
                                     "Worker stopped before vision prompt publication");
                        return;
                    }
                    auto response = self->ResponseFor(*input);
                    response.session = {record->id, record->model->id,
                        static_cast<uint32_t>(record->session->Capacity()), record->session->CacheBytes(), false, 0};
                    self->SendResponse(std::move(response), input);
                });
            });
        } catch (...) { record->contextPending = false; throw; }
    }

    void Submit(const std::shared_ptr<Input>& input, wire::Command command) {
        RequireReady();
        auto session = Session(command.sessionId);
        if (session->contextPending || session->session->Busy())
            throw CommandFailure(wire::ErrorCode::Busy, "Session already has an active context operation or request");
        const uint64_t tokens = command.promptIds.size() + uint64_t(command.generation.maxNewTokens);
        const uint64_t bytes = uint64_t(limits.tokenWindow) * limits.maxTokenFrameBytes +
            limits.maxTerminalFrameBytes + limits.maxFinalFrameBytes + limits.maxTokenFrameBytes;
        if (ipcOutstanding >= limits.maxOutstandingRequests || requests.size() >= limits.maxRetainedRequestHandles ||
            tokens > limits.maxOutstandingTokens - reservedTokens || bytes > limits.maxTransportBytes - transportBase - transportBytes)
            throw CommandFailure(wire::ErrorCode::ResourceLimit, "Inference transport reservation limit reached");
        auto record = std::make_shared<RequestRecord>();
        record->summary.message.reserve(wire::kMaxErrorBytes);
        record->identity = {input->rpcId, session->model->id, session->id};
        record->executingSession = session;
        record->tokenReservation = tokens;
        record->byteReservation = bytes;
        auto accepted = ResponseFor(*input);
        accepted.kind = wire::ResponseKind::Accepted;
        accepted.phase = wire::SubmissionPhase::Accepted;
        accepted.identity = record->identity;
        accepted.tokenWindow = limits.tokenWindow;
        // Allocate the registry node and output payload before Scheduler accepts.
        ipc::Frame acceptedFrame;
        wire::ValidationError error;
        if (!wire::make_response(accepted, acceptedFrame, error, limits)) throw std::runtime_error(error.message);
        auto options = CoreOptions(command);
        std::vector<int> prompt(command.promptIds.begin(), command.promptIds.end());
        requests.emplace(input->rpcId, record);
        ++ipcOutstanding;
        reservedTokens += tokens;
        transportBytes += bytes;
        auto weakControl = weak_from_this();
        try {
            record->scheduled = scheduler->Submit(
                session->session, std::move(prompt), std::move(options),
                [weakControl]() noexcept {
                    if (auto self = weakControl.lock()) self->WakeControl();
                });
        }
        catch (...) {
            --ipcOutstanding; reservedTokens -= tokens; transportBytes -= bytes;
            requests.erase(input->rpcId);
            throw;
        }
        try {
            responses.Push({std::move(acceptedFrame), [reservation = input]() mutable { reservation.reset(); }});
        } catch (...) {
            // Scheduler acceptance cannot be undone into a rejected response.
            // If the reserved sender itself fails, fail the connection instead.
            Fail("Could not publish an accepted inference request");
        }
    }

    void Drain(const std::shared_ptr<RequestRecord>& record) {
        if (record->drained || !record->terminalQueued || record->acknowledged != record->summary.eventCount ||
            record->inFlightEvents.load(std::memory_order_acquire) != 0 || record->finalPending.load()) return;
        record->drained = true;
        --ipcOutstanding;
        reservedTokens -= record->tokenReservation;
        transportBytes -= record->byteReservation;
        auto scheduled = std::move(record->scheduled);
        Lifecycle([scheduled = std::move(scheduled)]() mutable { scheduled.reset(); });
    }

    void Acknowledge(const std::shared_ptr<Input>& input, const wire::Command& command) {
        auto record = Request(command.inferenceId, true);
        if (command.consumedSequence > record->lastSent)
            throw CommandFailure(wire::ErrorCode::InvalidArgument, "ACK exceeds the submitted event prefix");
        if (command.consumedSequence > record->acknowledged) record->acknowledged = command.consumedSequence;
        Drain(record);
        auto response = ResponseFor(*input);
        response.acknowledgedSequence = record->acknowledged;
        SendResponse(std::move(response), input);
    }

    void Release(const std::shared_ptr<Input>& input, const wire::Command& command) {
        switch (command.objectType) {
            case wire::ObjectType::Model: {
                const auto found = models.find(command.objectId);
                if (found == models.end()) throw CommandFailure(wire::ErrorCode::InvalidHandle, "Unknown model handle");
                found->second->closed = true;
                break;
            }
            case wire::ObjectType::Session: {
                const auto found = sessions.find(command.objectId);
                if (found == sessions.end()) throw CommandFailure(wire::ErrorCode::InvalidHandle, "Unknown session handle");
                found->second->closed = true;
                break;
            }
            case wire::ObjectType::Request: {
                auto request = Request(command.objectId, true);
                request->closing = true;
                if (request->scheduled) request->scheduled->Cancel();
                break;
            }
        }
        SendResponse(ResponseFor(*input), input);
    }

    void BeginShutdown(const std::shared_ptr<Input>& input, const wire::Command& command) {
        if (stopping.exchange(true)) throw CommandFailure(wire::ErrorCode::SchedulerStopped, "Shutdown is already in progress");
        shutdownCommand = input;
        shutdownDeadline = Clock::now() + std::chrono::milliseconds(command.graceMs);
        for (auto& [id, model] : models) model->closed = true;
        for (auto& [id, session] : sessions) session->closed = true;
        auto self = shared_from_this();
        Lifecycle([self] {
            if (self->scheduler) self->scheduler->Shutdown();
            self->Post([self] { self->schedulerStopped = true; });
        });
    }

    void Dispatch(const std::shared_ptr<Input>& input) {
        try {
            wire::Command command;
            wire::ValidationError error;
            if (!wire::parse_command(input->frame, command, error, limits)) throw CommandFailure(error.code, error.message);
            input->frame = {};
            if (command.epoch != epoch) throw CommandFailure(wire::ErrorCode::StaleEpoch, "Command belongs to another Worker epoch");
            if (!configured && command.method != wire::Method::WorkerConfigure &&
                command.method != wire::Method::WorkerQuery && command.method != wire::Method::WorkerShutdown)
                throw CommandFailure(wire::ErrorCode::InvalidArgument, "Worker has not been configured");
            switch (command.method) {
                case wire::Method::WorkerConfigure: Configure(input, command); break;
                case wire::Method::WorkerQuery: {
                    auto response = ResponseFor(*input); response.worker = QueryWorker();
                    SendResponse(std::move(response), input); break;
                }
                case wire::Method::WorkerMemoryQuery: QueryRuntimeMemory(input); break;
                case wire::Method::WorkerTrimMemory: TrimRuntimeMemory(input); break;
                case wire::Method::WorkerSetLogLevel: {
                    // Profiling's threshold is synchronized independently of
                    // GPU execution. No lifecycle/GPU work or caller callback.
                    aila::set_log_level(static_cast<aila::LogLevel>(command.logLevel));
                    minimumLogLevel.store(command.logLevel);
                    auto response = ResponseFor(*input);
                    response.logLevel = command.logLevel;
                    SendResponse(std::move(response), input); break;
                }
                case wire::Method::ModelLoad: LoadModel(input, command); break;
                case wire::Method::SessionCreate: CreateSession(input, command); break;
                case wire::Method::SessionQuery: {
                    auto session = Session(command.sessionId);
                    auto response = ResponseFor(*input);
                    response.session = {session->id, session->model->id,
                        static_cast<uint32_t>(session->session->Capacity()), session->session->CacheBytes(),
                        session->contextPending || session->session->Busy(), std::nullopt};
                    if (!response.session.busy) response.session.contextLength = session->session->ContextLength();
                    SendResponse(std::move(response), input); break;
                }
                case wire::Method::SessionReset:
                case wire::Method::SessionTruncate: ChangeContext(input, command); break;
                case wire::Method::SessionVisionEncode: VisionEncode(input, std::move(command)); break;
                case wire::Method::SessionVisionApply: VisionApply(input, std::move(command)); break;
                case wire::Method::SessionExportState: ExportState(input, std::move(command)); break;
                case wire::Method::SessionImportState: ImportState(input, std::move(command)); break;
                case wire::Method::SessionReleaseTransfer: ReleaseTransfer(input, command); break;
                case wire::Method::RequestSubmit: Submit(input, std::move(command)); break;
                case wire::Method::RequestCancel: {
                    auto record = Request(command.inferenceId);
                    auto response = ResponseFor(*input);
                    response.summary = record->finalQueued ? record->summary : MakeSummary(record->scheduled->Snapshot());
                    response.cancelRequested = !wire::is_terminal(response.summary.status);
                    if (response.cancelRequested) record->scheduled->Cancel();
                    SendResponse(std::move(response), input); break;
                }
                case wire::Method::RequestQuery: {
                    auto record = Request(command.inferenceId);
                    auto response = ResponseFor(*input);
                    if (record->scheduled) {
                        const auto snapshot = record->scheduled->Snapshot();
                        response.request.summary = MakeSummary(snapshot);
                        response.request.bufferedTokens = snapshot.bufferedTokens;
                    } else response.request.summary = record->summary;
                    response.request.lastSentSequence = record->lastSent;
                    response.request.lastAcknowledgedSequence = record->acknowledged;
                    response.request.completionReady = wire::is_terminal(response.request.summary.status);
                    SendResponse(std::move(response), input); break;
                }
                case wire::Method::RequestAck: Acknowledge(input, command); break;
                case wire::Method::HandleRelease: Release(input, command); break;
                case wire::Method::WorkerShutdown: BeginShutdown(input, command); break;
            }
        } catch (...) { RejectException(input, std::current_exception()); }
    }

    void SendEvent(wire::Event event, std::function<bool()> afterWriteNeedsWake = {}, bool alwaysWake = true) {
        if (lastEventOrdinal == (std::numeric_limits<uint64_t>::max)()) throw std::runtime_error("Event ordinals exhausted");
        event.epoch = epoch;
        event.eventOrdinal = ++lastEventOrdinal;
        wire::ValidationError error;
        if (!wire::validate_event(event, error, limits)) throw std::runtime_error(error.message);
        ++pendingEvents;
        auto weak = weak_from_this();
        events.Push({std::move(event), [weak, afterWriteNeedsWake = std::move(afterWriteNeedsWake), alwaysWake] {
            const bool cbWake = afterWriteNeedsWake ? afterWriteNeedsWake() : false;
            if (auto self = weak.lock()) {
                const uint64_t remaining = --self->pendingEvents;
                if (alwaysWake || cbWake || (remaining == 0 && self->stopping.load(std::memory_order_acquire))) {
                    self->WakeControl();
                }
            }
        }});
    }

    void FreezeFinal(const std::shared_ptr<RequestRecord>& record, const core::ScheduledRequestSnapshot& snapshot) {
        if (record->finalQueued || !core::IsTerminal(snapshot.status)) return;
        record->summary = MakeSummary(snapshot);
        wire::Response final;
        final.method = wire::Method::RequestSubmit;
        final.rpcId = record->identity.inferenceId;
        final.epoch = epoch;
        final.identity = record->identity;
        final.phase = wire::SubmissionPhase::Completed;
        final.kind = snapshot.status == core::RequestStatus::Failed ? wire::ResponseKind::Error : wire::ResponseKind::Result;
        final.summary = record->summary;
        record->finalPending.store(true);
        const std::weak_ptr<RequestRecord> weak = record;
        const auto weakSelf = weak_from_this();
        SendResponse(std::move(final), {}, [weak, weakSelf] {
            if (auto value = weak.lock()) value->finalPending.store(false);
            if (auto self = weakSelf.lock()) self->WakeControl();
        });
        record->finalQueued = true;
        // Registry still owns the parent. Its last GPU reference is moved to
        // the lifecycle reaper, never to a response/event writer.
        record->executingSession.reset();
    }

    void PumpRequests() {
        if (scheduler) {
            const auto snapshot = scheduler->Snapshot();
            if (snapshot.faulted && !domainFaulted.load()) PublishFault(snapshot.faultMessage);
        }
        if (domainFaulted.load() && !faultEventQueued) {
            wire::Event event;
            event.kind = wire::EventKind::DomainFault;
            event.errorCode = wire::ErrorCode::RuntimeFault;
            { std::lock_guard<std::mutex> lock(faultMutex); event.message = domainFault; }
            if (event.message.empty()) event.message = "Worker device domain has failed";
            SendEvent(std::move(event));
            faultEventQueued = true;
        }
        if (requests.empty()) return;
        auto first = requests.upper_bound(roundRobinAfter);
        if (first == requests.end()) first = requests.begin();
        auto iterator = first;
        const auto nextFirst = first->first;
        do {
            auto& record = iterator->second;
            Drain(record);
            if (record->scheduled && !record->drained) {
                auto snapshot = record->scheduled->Snapshot();
                FreezeFinal(record, snapshot);
                static constexpr uint32_t kMaxInFlightPerRequest = 32;
                const uint32_t maxInFlight = std::max<uint32_t>(
                    1u, std::min<uint32_t>(kMaxInFlightPerRequest, limits.tokenWindow));
                while (!record->terminalQueued &&
                       record->inFlightEvents.load(std::memory_order_acquire) < maxInFlight) {
                    const uint64_t unacknowledged = record->sentTokens - std::min(record->acknowledged, record->sentTokens);
                    const bool terminalNext = record->finalQueued &&
                        record->sentTokens == record->summary.generatedTokens;
                    if (unacknowledged >= limits.tokenWindow && !terminalNext) break;
                    // Reserve an in-flight credit before Read so Drain/Reap cannot retire this request early.
                    record->inFlightEvents.fetch_add(1, std::memory_order_acq_rel);
                    const auto read = record->scheduled->Read(0ms);
                    if (read.status != core::ReadStatus::Event) {
                        record->inFlightEvents.fetch_sub(1, std::memory_order_acq_rel);
                        if (read.status == core::ReadStatus::Closed) throw std::runtime_error("Core stream closed without terminal");
                        break;
                    }
                    const auto& source = *read.event;
                    if (source.sequence != record->lastSent + 1) {
                        record->inFlightEvents.fetch_sub(1, std::memory_order_acq_rel);
                        throw std::runtime_error("Scheduler event sequence mismatch");
                    }
                    wire::Event event;
                    event.identity = record->identity;
                    event.sequence = source.sequence;
                    bool isTerminal = false;
                    if (source.kind == core::RequestEventKind::Token) {
                        event.kind = wire::EventKind::Token;
                        event.tokenId = source.tokenId;
                        event.summary.status = WireStatus(source.status);
                        event.summary.promptTokensProcessed = source.promptTokensProcessed;
                        event.summary.generatedTokens = source.generatedTokens;
                        ++record->sentTokens;
                    } else {
                        isTerminal = true;
                        // A step can finish between Snapshot and Read.
                        // Refresh and freeze its summary before forwarding
                        // that terminal, preserving response-pipe ordering.
                        if (!record->finalQueued) FreezeFinal(record, record->scheduled->Snapshot());
                        if (!record->finalQueued) {
                            record->inFlightEvents.fetch_sub(1, std::memory_order_acq_rel);
                            throw std::runtime_error("Core terminal arrived before its snapshot");
                        }
                        event.kind = wire::EventKind::Terminal;
                        event.summary = record->summary;
                        if (source.sequence != event.summary.eventCount || source.generatedTokens != event.summary.generatedTokens ||
                            source.promptTokensProcessed != event.summary.promptTokensProcessed ||
                            WireStatus(source.status) != event.summary.status || WireReason(source.endReason) != event.summary.endReason ||
                            (source.errorCode ? std::optional<wire::ErrorCode>(WireError(*source.errorCode)) :
                                source.status == core::RequestStatus::Failed ? std::optional<wire::ErrorCode>(wire::ErrorCode::RequestFailed) : std::nullopt)
                                != event.summary.errorCode || BoundedMessage(source.error) != event.summary.message) {
                            record->inFlightEvents.fetch_sub(1, std::memory_order_acq_rel);
                            throw std::runtime_error("Core terminal summary mismatch");
                        }
                        record->terminalQueued = true;
                    }
                    record->lastSent = source.sequence;
                    const std::weak_ptr<RequestRecord> weakRecord = record;
                    SendEvent(
                        std::move(event),
                        [weakRecord, maxInFlight, isTerminal]() -> bool {
                            if (auto value = weakRecord.lock()) {
                                const uint32_t prev = value->inFlightEvents.fetch_sub(1, std::memory_order_acq_rel);
                                return isTerminal || prev == 1 || prev >= maxInFlight;
                            }
                            return false;
                        },
                        /*alwaysWake=*/isTerminal);
                }
            }
            if (++iterator == requests.end()) iterator = requests.begin();
        } while (iterator != first);
        roundRobinAfter = nextFirst;
    }

    void Reap() {
        for (auto iterator = requests.begin(); iterator != requests.end();) {
            const auto& record = iterator->second;
            if (record->drained && (record->closing || stopping.load()) &&
                record->inFlightEvents.load(std::memory_order_acquire) == 0)
                iterator = requests.erase(iterator);
            else ++iterator;
        }
        auto self = shared_from_this();
        for (auto iterator = sessions.begin(); iterator != sessions.end();) {
            auto& record = iterator->second;
            if (stopping.load()) record->closed = true;
            if (record->closed && record.use_count() == 1) {
                auto retired = std::move(record);
                iterator = sessions.erase(iterator);
                Lifecycle([self, retired = std::move(retired)]() mutable {
                    const auto reservation = retired->session->CacheBytes();
                    auto model = retired->model;
                    retired.reset();
                    self->CheckLifecycleFault();
                    self->Post([self, model = std::move(model), reservation] {
                        --self->liveSessions; --model->sessions; self->sessionCacheBytes -= reservation;
                    });
                });
            } else ++iterator;
        }
        for (auto iterator = models.begin(); iterator != models.end();) {
            auto& record = iterator->second;
            if (stopping.load()) record->closed = true;
            if (record->closed && record.use_count() == 1 && record->sessions == 0) {
                auto retired = std::move(record);
                iterator = models.erase(iterator);
                Lifecycle([self, retired = std::move(retired)]() mutable {
                    retired.reset();
                    self->CheckLifecycleFault();
                    self->Post([self] { --self->liveModels; });
                });
            } else ++iterator;
        }
    }

    void Log(int level, std::string_view message) noexcept {
        if (level < 0 || level > 3 || static_cast<uint32_t>(level) < minimumLogLevel.load() || !logsAccepting.load()) return;
        try {
            auto bounded = BoundedMessage(message);
            const uint64_t bytes = bounded.size() * 6 + 512;
            {
                std::unique_lock<std::mutex> lock(logMutex, std::try_to_lock);
                const auto limit = logLimit.load();
                if (!lock.owns_lock() || !logsAccepting.load() || logBytes > limit || bytes > limit - logBytes) {
                    ++droppedLogs; return;
                }
                logs.push_back({level, std::move(bounded), bytes});
                logBytes += bytes;
            }
            WakeControl();
        } catch (...) { ++droppedLogs; }
    }

    void PumpLog() {
        std::optional<LogMessage> message;
        {
            std::lock_guard<std::mutex> lock(logMutex);
            if (!logs.empty()) { message = std::move(logs.front()); logs.pop_front(); }
        }
        if (!message) return;
        wire::Event event;
        event.kind = wire::EventKind::Log;
        event.logLevel = message->level;
        event.message = std::move(message->message);
        const auto weak = weak_from_this();
        SendEvent(std::move(event), [weak, bytes = message->bytes]() -> bool {
            if (auto self = weak.lock()) { std::lock_guard<std::mutex> lock(self->logMutex); self->logBytes -= bytes; }
            return true;
        });
    }

    void Telemetry(wire::EngineTelemetryEvent payload) noexcept {
        if (!logsAccepting.load()) return;
        try {
            {
                std::unique_lock<std::mutex> lock(telemetryMutex, std::try_to_lock);
                if (!lock.owns_lock() || !logsAccepting.load() || telemetryEvents.size() >= MaxQueuedTelemetry) {
                    return;
                }
                telemetryEvents.push_back(std::move(payload));
            }
            WakeControl();
        } catch (...) {}
    }

    void PumpTelemetry() {
        if (shutdownQueued) return;
        if (inFlightTelemetry.load(std::memory_order_relaxed) >= MaxQueuedTelemetry) return;
        std::optional<wire::EngineTelemetryEvent> payload;
        {
            std::lock_guard<std::mutex> lock(telemetryMutex);
            if (!telemetryEvents.empty()) {
                payload = std::move(telemetryEvents.front());
                telemetryEvents.pop_front();
            }
        }
        if (!payload) return;
        if (lastEventOrdinal == (std::numeric_limits<uint64_t>::max)()) {
            droppedTelemetry.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        wire::Event event;
        event.epoch = epoch;
        event.eventOrdinal = lastEventOrdinal + 1;
        event.kind = wire::EventKind::Telemetry;
        event.telemetry = std::move(*payload);
        wire::ValidationError error;
        if (!wire::validate_event(event, error, limits)) {
            // Never kill the worker over malformed/non-finite telemetry input.
            droppedTelemetry.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        ++lastEventOrdinal;
        ++pendingEvents;
        inFlightTelemetry.fetch_add(1, std::memory_order_relaxed);
        auto weak = weak_from_this();
        events.Push({std::move(event), [weak] {
            if (auto self = weak.lock()) {
                self->inFlightTelemetry.fetch_sub(1, std::memory_order_relaxed);
                --self->pendingEvents;
                self->WakeControl();
            }
        }});
    }

    void FinishShutdown() {
        if (!shutdownCommand || shutdownQueued) return;
        if (Clock::now() >= shutdownDeadline) { Fail("Worker shutdown grace period expired"); return; }
        if (!schedulerStopped || ipcOutstanding || !requests.empty() || liveModels || liveSessions ||
            lifecyclePending || transferPending.load()) return;
        logsAccepting.store(false);
        {
            std::lock_guard<std::mutex> lock(logMutex);
            if (logBytes != 0 || !logs.empty()) return;
        }
        {
            std::lock_guard<std::mutex> lock(telemetryMutex);
            if (!telemetryEvents.empty()) return;
        }
        if (inFlightTelemetry.load(std::memory_order_relaxed) != 0) return;
        if (pendingEvents.load() != 0) return;
        {
            std::lock_guard<std::mutex> lock(inputMutex);
            if (pendingCommands != 1 || !inputs.empty() || !completions.empty()) return;
            ingressClosed = true;
        }
        auto response = ResponseFor(*shutdownCommand);
        response.worker.domainStatus = wire::DomainStatus::Closed;
        response.lastEventOrdinal = lastEventOrdinal;
        auto weak = weak_from_this();
        SendResponse(std::move(response), std::move(shutdownCommand), [weak] {
            if (auto self = weak.lock()) { self->closed.store(true); self->changed.notify_all(); }
        });
        shutdownQueued = true;
    }

    void ControlLoop() noexcept {
        try {
            while (!abort.load() && !closed.load()) {
                std::deque<std::function<void()>> ready;
                {
                    std::lock_guard<std::mutex> lock(inputMutex);
                    controlWakeup = false;
                    ready.swap(completions);
                }
                for (auto& operation : ready) operation();
                ready.clear();
                for (unsigned count = 0; count < 8; ++count) {
                    std::shared_ptr<Input> input;
                    {
                        std::lock_guard<std::mutex> lock(inputMutex);
                        if (inputs.empty()) break;
                        input = std::move(inputs.front()); inputs.pop_front();
                    }
                    Dispatch(input);
                }
                PumpRequests();
                PumpLog();
                PumpTelemetry();
                Reap();
                FinishShutdown();
                const auto waitBudget = (!requests.empty() || shutdownCommand) ? 25ms : 200ms;
                std::unique_lock<std::mutex> lock(inputMutex);
                changed.wait_for(lock, waitBudget, [&] {
                    return abort.load() || closed.load() || !inputs.empty() || !completions.empty() || controlWakeup;
                });
            }
        } catch (const std::exception& exception) { Fail(exception.what()); }
        catch (...) { Fail("Unknown Worker control failure"); }
        responses.Stop();
        events.Stop();
    }

    void Stop() noexcept {
        std::lock_guard<std::mutex> stopLock(stopMutex);
        if (joined) return;
        abort.store(true);
        stopping.store(true);
        logsAccepting.store(false);
        changed.notify_all();
        if (controlThread.joinable()) controlThread.join();
        if (scheduler) scheduler->Shutdown();
        {
            std::lock_guard<std::mutex> lock(transferMutex);
            transferStopping = true;
        }
        transferChanged.notify_one();
        if (transferThread.joinable()) transferThread.join();
        // All remaining owners, including completion closures, are retired on
        // the lifecycle executor after the Scheduler and transfer lane have drained.
        {
            std::lock_guard<std::mutex> lock(lifecycleMutex);
            lifecycleJobs.push_back([this] {
                std::deque<std::function<void()>> retiredCompletions;
                std::deque<std::shared_ptr<Input>> retiredInputs;
                {
                    std::lock_guard<std::mutex> lock(inputMutex);
                    retiredCompletions.swap(completions);
                    retiredInputs.swap(inputs);
                }
                retiredCompletions.clear();
                {
                    std::vector<PooledShmSlot> retiredPool;
                    std::unordered_map<std::string, ipc::SharedMemorySegment> retiredExports;
                    std::list<std::shared_ptr<ipc::SharedMemorySegment>> retiredImports;
                    {
                        std::lock_guard<std::mutex> lock(exportedTransfersMutex);
                        activePooledTransfers.clear();
                        retiredPool.swap(shmPool);
                        retiredExports.swap(exportedTransfers);
                    }
                    {
                        std::lock_guard<std::mutex> lock(importedShmCacheMutex);
                        retiredImports.swap(importedShmCache);
                    }
                }
                requests.clear(); sessions.clear(); models.clear();
                factory.reset();
            });
            lifecycleStopping = true;
        }
        lifecycleChanged.notify_one();
        if (lifecycleThread.joinable()) lifecycleThread.join();
        shutdownCommand.reset();
        responses.Stop(); events.Stop();
        joined = true;
    }

    const std::string epoch;
    std::unique_ptr<InferenceModelFactory> factory;
    std::unique_ptr<core::Scheduler> scheduler;
    wire::Limits limits;
    // Double-buffered immutable Limits slots for lock-free InferenceWorker::Limits() reads
    // (slot 0 = bootstrap defaults; slot 1 written once in Configure before release-store).
    wire::Limits limitsSlots[2]{};
    std::atomic<uint32_t> publishedLimitsSlot{0};
    bool configured = false;
    std::atomic<bool> stopping{false}, domainFaulted{false}, abort{false}, closed{false};
    mutable std::mutex failureMutex, faultMutex;
    std::string failure, domainFault;
    bool faultEventQueued = false;
    std::thread controlThread, lifecycleThread, transferThread;
    std::mutex stopMutex;
    bool joined = false;

    std::mutex inputMutex;
    std::condition_variable changed;
    std::deque<std::shared_ptr<Input>> inputs;
    std::deque<std::function<void()>> completions;
    uint64_t lastRpcId = 0, pendingCommands = 0, pendingNormalCommands = 0, ingressBytes = 0;
    bool ingressClosed = false;
    bool controlWakeup = false;
    OutputQueue<InferenceWorkerOutput> responses;
    OutputQueue<InferenceWorkerEventOutput> events;
    std::atomic<uint64_t> pendingEvents{0};

    std::mutex lifecycleMutex;
    std::condition_variable lifecycleChanged;
    std::deque<std::function<void()>> lifecycleJobs;
    size_t lifecyclePending = 0;
    bool lifecycleStopping = false;

    std::mutex transferMutex;
    std::condition_variable transferChanged;
    std::deque<std::function<void()>> transferJobs;
    std::atomic<size_t> transferPending{0};
    bool transferStopping = false;
    const bool pdShmPoolEnabled;
    const size_t pdShmPoolMaxBytes;

    std::map<uint64_t, std::shared_ptr<ModelRecord>> models;
    std::map<uint64_t, std::shared_ptr<SessionRecord>> sessions;
    std::map<uint64_t, std::shared_ptr<RequestRecord>> requests;
    struct PooledShmSlot {
        ipc::SharedMemorySegment segment;
        uint64_t generation = 0;
        bool inUse = false;
    };
    std::mutex exportedTransfersMutex;
    std::unordered_map<std::string, ipc::SharedMemorySegment> exportedTransfers;
    std::vector<PooledShmSlot> shmPool;
    std::unordered_map<std::string, size_t> activePooledTransfers;
    std::mutex importedShmCacheMutex;
    std::list<std::shared_ptr<ipc::SharedMemorySegment>> importedShmCache;
    uint64_t nextModelId = 1, nextSessionId = 1, roundRobinAfter = 0;
    size_t liveModels = 0, liveSessions = 0;
    static constexpr uint64_t RetainedHandleBytes = 2048;
    uint64_t sessionCacheBytes = 0, ipcOutstanding = 0, reservedTokens = 0, transportBytes = 0, transportBase = 0;
    uint64_t lastEventOrdinal = 0;

    std::mutex logMutex;
    std::deque<LogMessage> logs;
    std::atomic<bool> logsAccepting{true};
    std::atomic<uint32_t> minimumLogLevel{0};
    std::atomic<uint64_t> logLimit{64 * 1024}, droppedLogs{0};
    uint64_t logBytes = 0;
    static constexpr size_t MaxQueuedTelemetry = 128;
    std::mutex telemetryMutex;
    std::deque<wire::EngineTelemetryEvent> telemetryEvents;
    std::atomic<size_t> inFlightTelemetry{0};
    std::atomic<uint64_t> droppedTelemetry{0};
    std::shared_ptr<Input> shutdownCommand;
    Clock::time_point shutdownDeadline;
    bool schedulerStopped = false, shutdownQueued = false;
};

InferenceWorker::InferenceWorker(std::string epoch, std::unique_ptr<InferenceModelFactory> factory)
    : state(std::make_shared<State>(std::move(epoch), std::move(factory))) { state->Start(); }
InferenceWorker::~InferenceWorker() { Stop(); }
bool InferenceWorker::Enqueue(ipc::Frame command, std::string& error) { return state->Enqueue(std::move(command), error); }
bool InferenceWorker::ReadResponse(InferenceWorkerOutput& output, std::chrono::milliseconds timeout) { return state->responses.Read(output, timeout); }
bool InferenceWorker::ReadEvent(InferenceWorkerOutput& output, std::chrono::milliseconds timeout) {
    InferenceWorkerEventOutput direct;
    if (!state->events.Read(direct, timeout)) return false;
    ipc::Frame frame;
    wire::ValidationError error;
    if (!wire::make_event(direct.event, frame, error, Limits())) {
        throw std::runtime_error(error.message);
    }
    output.frame = std::move(frame);
    output.written = std::move(direct.written);
    return true;
}
bool InferenceWorker::ReadEventDirect(InferenceWorkerEventOutput& output, std::chrono::milliseconds timeout) {
    return state->events.Read(output, timeout);
}
void InferenceWorker::Log(int level, std::string_view message) noexcept { state->Log(level, message); }
void InferenceWorker::Telemetry(ipc::v2::EngineTelemetryEvent event) noexcept { state->Telemetry(std::move(event)); }
void InferenceWorker::TransportFailed(std::string_view message) noexcept { state->Fail(message); }
bool InferenceWorker::Closed() const noexcept { return state->closed.load(); }
bool InferenceWorker::Failed() const noexcept { return state->abort.load() && !state->closed.load(); }
std::string InferenceWorker::FailureMessage() const { std::lock_guard<std::mutex> lock(state->failureMutex); return state->failure; }
ipc::v2::Limits InferenceWorker::Limits() const {
    return state->limitsSlots[state->publishedLimitsSlot.load(std::memory_order_acquire)];
}
void InferenceWorker::Stop() noexcept { if (state) state->Stop(); }

} // namespace aila::worker
