#include "runtime/InferenceClient.hpp"

#include "runtime/BackendCatalog.hpp"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>

namespace aila::runtime {
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

[[noreturn]] void protocol_error(const std::string& message) {
    throw InferenceClientError(ClientErrorCode::ProtocolError, message, wire::ErrorCode::ProtocolError);
}

void require(bool condition, const std::string& message) {
    if (!condition) protocol_error(message);
}

bool control_method(wire::Method method) {
    return method != wire::Method::ModelLoad && method != wire::Method::SessionCreate &&
        method != wire::Method::RequestSubmit && method != wire::Method::SessionReset &&
        method != wire::Method::SessionTruncate && method != wire::Method::WorkerMemoryQuery &&
        method != wire::Method::WorkerTrimMemory &&
        method != wire::Method::SessionVisionEncode && method != wire::Method::SessionVisionApply &&
        method != wire::Method::SessionExportState && method != wire::Method::SessionImportState;
}

bool identity_equal(const wire::Identity& a, const wire::Identity& b) {
    return a.inferenceId == b.inferenceId && a.modelId == b.modelId && a.sessionId == b.sessionId;
}

void throw_remote(const wire::Response& response) {
    if (response.kind == wire::ResponseKind::Error) {
        throw InferenceClientError(ClientErrorCode::RemoteError, response.message, response.errorCode);
    }
}
}

namespace detail {

struct BufferedToken {
    uint64_t sequence = 0;
    int32_t id = -1;
    wire::RequestStatus status = wire::RequestStatus::Queued;
    uint64_t promptTokens = 0;
    uint64_t generatedTokens = 0;
};

struct InferenceRoute {
    std::string epoch;
    wire::Identity identity;
    uint32_t vocabSize = 0;
    uint64_t promptCount = 0;
    uint64_t maxGenerated = 0;
    uint64_t reservedTokens = 0;
    uint64_t reservedBytes = 0;
    std::vector<BufferedToken> ring;
    size_t head = 0;
    size_t count = 0;
    uint64_t received = 0;
    uint64_t consumed = 0;
    uint64_t acknowledged = 0;
    uint64_t ackSent = 0;
    uint64_t deliveredTokens = 0;
    uint64_t discardedTokens = 0;
    uint64_t releaseAfterTicket = 0;
    bool accepted = false;
    bool rejected = false;
    bool finalSeen = false;
    bool terminalSeen = false;
    bool complete = false;
    bool userTerminalConsumed = false;
    bool wireTerminalConsumed = false;
    bool releaseWanted = false;
    bool releaseSent = false;
    bool releaseAcknowledged = false;
    bool ackInFlight = false;
    bool abandoned = false;
    bool localFailure = false;
    bool reservationHeld = true;
    Clock::time_point ackDue = Clock::now();
    wire::Event terminal;
    wire::Response final;
    wire::Summary localSummary;
};

struct PendingCommand {
    wire::Command command;
    std::shared_ptr<InferenceRoute> route;
    wire::Response response;
    bool done = false;
    bool detached = false;
    bool internal = false;
    bool reserved = true;
    uint64_t bytes = 0;
    uint64_t enqueueTicket = 0;
};

struct ReleaseMarker {
    wire::ObjectType type;
    uint64_t id;
    uint64_t afterTicket;
};

struct InferenceConnection : std::enable_shared_from_this<InferenceConnection> {
    std::shared_ptr<InferenceTransport> transport;
    ExpectedInferenceIdentity expected;
    InferenceClientOptions options;
    wire::Limits limits;
    mutable std::mutex mutex;
    std::condition_variable changed;
    wire::Hello hello;
    std::vector<std::string> capabilities;
    bool helloSeen = false;
    bool configured = false;
    bool dead = false;
    bool graceful = false;
    bool shutdownWanted = false;
    bool shutdownSent = false;
    bool shutdownResponseSeen = false;
    bool writing = false;
    bool markerTurn = true;
    size_t owners = 0;
    size_t threadsRunning = 0;
    std::mutex threadJoinMutex;
    std::vector<std::thread> ioThreads;
    wire::DomainStatus status = wire::DomainStatus::Starting;
    std::string failure;
    ClientErrorCode failureCode = ClientErrorCode::Closed;
    std::optional<wire::ErrorCode> failureRemoteCode;
    uint64_t nextRpc = 1;
    uint64_t lastEnqueuedTicket = 0;
    uint64_t lastSentTicket = 0;
    uint64_t lastModelId = 0;
    uint64_t lastSessionId = 0;
    uint64_t lastOrdinal = 0;
    uint64_t shutdownOrdinal = 0;
    uint64_t pendingCount = 0;
    uint64_t normalPendingCount = 0;
    uint64_t outstanding = 0;
    uint64_t reservedTokens = 0;
    uint64_t ingressBytes = 0;
    uint64_t transportBytes = 0;
    uint64_t peakIngress = 0;
    uint64_t peakTransport = 0;
    uint64_t droppedLogs = 0;
    struct BufferedLog { InferenceLogEvent event; uint64_t bytes; };
    std::deque<BufferedLog> logs;
    uint64_t logQueueBytes = 0;
    uint64_t peakLogQueueBytes = 0;
    bool logsClosed = false;
    static constexpr size_t MaxQueuedTelemetry = 128;
    std::deque<InferenceTelemetryEvent> telemetryQueue;
    uint64_t droppedTelemetry = 0;
    bool telemetryClosed = false;
    Clock::time_point writeStarted;
    Clock::time_point shutdownDeadline;
    uint32_t shutdownGraceMs = 0;
    std::deque<std::shared_ptr<PendingCommand>> queued;
    std::map<uint64_t, std::shared_ptr<PendingCommand>> pending;
    std::vector<std::shared_ptr<InferenceRoute>> routes;
    std::vector<ReleaseMarker> releaseMarks;
    size_t routeCursor = 0;

    InferenceConnection(std::shared_ptr<InferenceTransport> value, ExpectedInferenceIdentity identity,
                        InferenceClientOptions settings)
        : transport(std::move(value)), expected(std::move(identity)), options(std::move(settings)),
          limits(options.limits) {
        failure.reserve(wire::kMaxErrorBytes);
        ioThreads.reserve(4);
        routes.reserve(limits.maxRetainedRequestHandles);
        releaseMarks.reserve(static_cast<size_t>(limits.maxPendingCommands) + limits.maxSessions + limits.maxLoadedModels);
    }

    ~InferenceConnection() {
        // Without an explicit Shutdown the final owner is normally the last
        // I/O thread. Release remains asynchronous; only that thread detaches.
        for (auto& thread : ioThreads) {
            if (!thread.joinable()) continue;
            if (thread.get_id() == std::this_thread::get_id()) thread.detach();
            else thread.join();
        }
    }

    void JoinThreads() {
        std::lock_guard<std::mutex> lock(threadJoinMutex);
        for (auto& thread : ioThreads) if (thread.joinable()) thread.join();
    }

    std::chrono::milliseconds Timeout(std::chrono::milliseconds timeout) const {
        if (timeout == 0ms) timeout = options.commandTimeout;
        if (timeout <= 0ms) throw InferenceClientError(ClientErrorCode::Timeout, "RPC timeout must be positive");
        return timeout;
    }

    void CheckUser(bool execution) const {
        if (dead) throw InferenceClientError(failureCode, failure.empty() ? "Inference connection is closed" : failure, failureRemoteCode);
        if (shutdownWanted) throw InferenceClientError(ClientErrorCode::Closed, "Inference connection is stopping");
        if (!configured) throw InferenceClientError(ClientErrorCode::Closed, "Inference connection is not ready");
        if (execution && status == wire::DomainStatus::Faulted) {
            throw InferenceClientError(ClientErrorCode::RemoteError, "Inference device domain is faulted", wire::ErrorCode::RuntimeFault);
        }
    }

    void AddOwner() {
        std::lock_guard<std::mutex> lock(mutex);
        ++owners;
    }

    void AbandonLocked(InferenceRoute& route) {
        route.abandoned = true;
        route.discardedTokens += route.count;
        route.count = 0;
        route.head = 0;
        route.consumed = route.terminalSeen ? route.received - 1 : route.received;
        if (route.complete && !route.localFailure) {
            route.consumed = route.received;
            route.wireTerminalConsumed = true;
        }
        route.ackDue = Clock::now();
    }

    void RequestShutdownLocked(std::chrono::milliseconds timeout) {
        if (shutdownWanted || dead) return;
        shutdownWanted = true;
        status = wire::DomainStatus::Stopping;
        const auto count = std::min<uint64_t>(static_cast<uint64_t>(timeout.count()), limits.maxShutdownGraceMs);
        shutdownGraceMs = static_cast<uint32_t>(count);
        shutdownDeadline = Clock::now() + timeout;
        // Worker shutdown releases its registry; do not send late release RPCs
        // after it has already acknowledged the final close barrier.
        releaseMarks.clear();
        for (auto& route : routes) AbandonLocked(*route);
        changed.notify_all();
    }

    void ReleaseOwner() noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            if (owners) --owners;
            if (owners == 0 && configured) RequestShutdownLocked(options.shutdownTimeout);
        } catch (...) { Fail(ClientErrorCode::Closed, "Could not close last inference owner"); }
    }

    void ReleaseReservationLocked(InferenceRoute& route) {
        if (!route.reservationHeld) return;
        // Free the reserved ring before returning credit to another Submit.
        std::vector<BufferedToken>().swap(route.ring);
        route.count = 0;
        route.head = 0;
        route.reservationHeld = false;
        --outstanding;
        reservedTokens -= route.reservedTokens;
        transportBytes -= route.reservedBytes;
    }

    void CollectRoutesLocked() {
        routes.erase(std::remove_if(routes.begin(), routes.end(), [&](const auto& route) {
            const bool released = route->rejected ||
                (route->releaseWanted && route->releaseAcknowledged && route->complete &&
                 route->wireTerminalConsumed && route->acknowledged == route->received);
            if (released) ReleaseReservationLocked(*route);
            return released;
        }), routes.end());
        if (routeCursor >= routes.size()) routeCursor = 0;
    }

    void Fail(ClientErrorCode code, std::string_view message,
              std::optional<wire::ErrorCode> remoteCode = {}) noexcept {
        try {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (dead) return;
                dead = true;
                graceful = false;
                status = wire::DomainStatus::Faulted;
                failureCode = code;
                failureRemoteCode = remoteCode;
                failure.assign(message.data(), std::min(message.size(), wire::kMaxErrorBytes));
                for (auto& route : routes) {
                    if (!route->userTerminalConsumed) {
                        route->localFailure = true;
                        route->complete = true;
                        route->localSummary.status = wire::RequestStatus::Failed;
                        route->localSummary.endReason = wire::EndReason::Failed;
                        route->localSummary.errorCode = code == ClientErrorCode::ProtocolError
                            ? wire::ErrorCode::ProtocolError : wire::ErrorCode::TransportError;
                        route->localSummary.message = failure;
                        route->localSummary.generatedTokens = route->deliveredTokens;
                        route->abandoned = true;
                        // No wire eventCount or sequence is invented.
                    }
                    route->discardedTokens += route->count;
                    route->count = 0;
                    ReleaseReservationLocked(*route);
                }
                routes.clear();
                for (auto& item : pending) item.second->done = true;
                for (auto& item : queued) item->done = true;
                pending.clear();
                queued.clear();
                releaseMarks.clear();
                pendingCount = normalPendingCount = ingressBytes = 0;
            }
            transport->Stop(true);
            changed.notify_all();
        } catch (...) {
            transport->Stop(true);
            changed.notify_all();
        }
    }

    uint64_t CommandBytes(const wire::Command& command) const {
        // Keep room for the typed command, its encoded/in-flight copies and a
        // separate reply. Frame bounds count escaped UTF-8, not character count.
        uint64_t bytes = sizeof(PendingCommand) + 8ULL + 2ULL * limits.maxHeaderBytes + limits.maxFinalFrameBytes +
            static_cast<uint64_t>(command.promptIds.size()) * 8 +
            static_cast<uint64_t>(command.stopTokenIds.size()) * sizeof(int32_t) + command.modelDirectory.size();
        for (const auto& capability : command.requiredCapabilities) bytes += sizeof(std::string) + capability.size();
        for (const auto& path : command.imagePaths) bytes += sizeof(std::string) + path.size();
        bytes += static_cast<uint64_t>(command.imageByteLengths.size()) * sizeof(uint32_t) +
                 static_cast<uint64_t>(command.imageBytes.size()) * 2;
        return bytes;
    }

    bool SpaceForCommandLocked(const wire::Command& command) const {
        if (pendingCount >= limits.maxPendingCommands) return false;
        if (!control_method(command.method) &&
            normalPendingCount >= limits.maxPendingCommands - limits.reservedControlCommands) return false;
        uint64_t bytes = CommandBytes(command);
        // Count reservation alone is insufficient when a lowered byte ceiling
        // fills first. Preserve at least one serialized cleanup RPC as well.
        if (!control_method(command.method)) bytes += CommandBytes(wire::Command{});
        return bytes <= limits.maxIngressBytes && ingressBytes <= limits.maxIngressBytes - bytes;
    }

    std::shared_ptr<PendingCommand> ReserveCommandLocked(wire::Command command,
                                                        bool internal = false,
                                                        std::shared_ptr<InferenceRoute> route = {}) {
        if (!SpaceForCommandLocked(command)) {
            throw InferenceClientError(ClientErrorCode::ResourceLimit, "Inference command queue is full");
        }
        auto item = std::make_shared<PendingCommand>();
        item->command = std::move(command);
        item->route = std::move(route);
        item->internal = internal;
        item->bytes = CommandBytes(item->command);
        ++pendingCount;
        if (!control_method(item->command.method)) ++normalPendingCount;
        ingressBytes += item->bytes;
        peakIngress = std::max(peakIngress, ingressBytes);
        return item;
    }

    void ReturnCommandLocked(PendingCommand& item) {
        if (!item.reserved) return;
        item.reserved = false;
        --pendingCount;
        if (!control_method(item.command.method)) --normalPendingCount;
        ingressBytes -= item.bytes;
    }

    void ValidateCommandLocked(wire::Command& command) const {
        // Validate before reserving anything; the real sender later replaces
        // this nonzero placeholder with its monotonically allocated RPC ID.
        // Use wire::validate_command to avoid copying large attachments (e.g.
        // inline vision imageBytes) prior to actual frame serialization.
        command.epoch = hello.epoch;
        command.rpcId = 1;
        wire::ValidationError error;
        if (!wire::validate_command(command, error, limits)) {
            throw InferenceClientError(ClientErrorCode::RemoteError, error.message, error.code);
        }
        if (command.method == wire::Method::ModelLoad) {
            if (command.allocationLimits &&
                std::find(capabilities.begin(), capabilities.end(), "allocation_limits_v1") == capabilities.end()) {
                throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate allocation_limits_v1", wire::ErrorCode::UnsupportedCapability);
            }
            const auto capability = wire::model_capability(command.backend, command.kvType);
            if (std::find(capabilities.begin(), capabilities.end(), capability) == capabilities.end()) {
                throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate the requested model capability: " + std::string(capability),
                    wire::ErrorCode::UnsupportedCapability);
            }
        }
        if (command.method == wire::Method::RequestSubmit && command.thinkingBudget &&
            std::find(capabilities.begin(), capabilities.end(), "thinking_budget_v1") == capabilities.end()) {
            throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate thinking_budget_v1", wire::ErrorCode::UnsupportedCapability);
        }
        if (command.method == wire::Method::RequestSubmit && command.prefillOnly &&
            std::find(capabilities.begin(), capabilities.end(), "prefill_only_v1") == capabilities.end()) {
            throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate prefill_only_v1", wire::ErrorCode::UnsupportedCapability);
        }
        if (command.method == wire::Method::RequestSubmit && command.thinkingBudget && command.thinkingBudget->closeOnce &&
            std::find(capabilities.begin(), capabilities.end(), "thinking_budget_close_once_v1") == capabilities.end()) {
            throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate thinking_budget_close_once_v1", wire::ErrorCode::UnsupportedCapability);
        }
        if (command.method == wire::Method::RequestSubmit && command.forceHostSampling &&
            std::find(capabilities.begin(), capabilities.end(), "host_sampling_v1") == capabilities.end()) {
            throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate host_sampling_v1", wire::ErrorCode::UnsupportedCapability);
        }
        if (command.method == wire::Method::RequestSubmit && command.legacyPrefillLogits &&
            std::find(capabilities.begin(), capabilities.end(), "legacy_prefill_logits_v1") == capabilities.end()) {
            throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate legacy_prefill_logits_v1", wire::ErrorCode::UnsupportedCapability);
        }
        if ((command.method == wire::Method::SessionReset || command.method == wire::Method::SessionTruncate) &&
            std::find(capabilities.begin(), capabilities.end(), "session_context_v1") == capabilities.end()) {
            throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate session_context_v1", wire::ErrorCode::UnsupportedCapability);
        }
        if (command.method == wire::Method::WorkerSetLogLevel &&
            std::find(capabilities.begin(), capabilities.end(), "worker_log_control_v1") == capabilities.end()) {
            throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate worker_log_control_v1", wire::ErrorCode::UnsupportedCapability);
        }
        if (command.method == wire::Method::WorkerMemoryQuery &&
            std::find(capabilities.begin(), capabilities.end(), "runtime_memory_v1") == capabilities.end()) {
            throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate runtime_memory_v1", wire::ErrorCode::UnsupportedCapability);
        }
        if ((command.method == wire::Method::SessionVisionEncode ||
             command.method == wire::Method::SessionVisionApply) &&
            std::find(capabilities.begin(), capabilities.end(), "vision_chat_v1") == capabilities.end()) {
            throw InferenceClientError(ClientErrorCode::RemoteError,
                    "Worker did not negotiate vision_chat_v1", wire::ErrorCode::UnsupportedCapability);
        }
        if (command.method == wire::Method::SessionVisionEncode) {
            const bool inlineBytes = !command.imageByteLengths.empty();
            if (inlineBytes &&
                std::find(capabilities.begin(), capabilities.end(), wire::kVisionInlineBytesCapability) == capabilities.end()) {
                throw InferenceClientError(ClientErrorCode::RemoteError,
                        "Worker did not negotiate vision_inline_bytes_v1", wire::ErrorCode::UnsupportedCapability);
            }
            const uint32_t negotiatedMaxImages =
                std::find(capabilities.begin(), capabilities.end(), "vision_images_16_v1") != capabilities.end()
                    ? wire::kMaxVisionImages
                    : wire::kLegacyMaxVisionImages;
            const size_t imageCount = inlineBytes ? command.imageByteLengths.size() : command.imagePaths.size();
            if (imageCount > negotiatedMaxImages) {
                throw InferenceClientError(
                    ClientErrorCode::RemoteError,
                    "Worker supports at most " + std::to_string(negotiatedMaxImages) + " images per vision encode request",
                    wire::ErrorCode::UnsupportedCapability);
            }
        }
        command.rpcId = 0;
    }

    wire::Response Call(wire::Command command, std::chrono::milliseconds timeout,
                        bool configure = false, std::shared_ptr<InferenceRoute> route = {},
                        const std::atomic<bool>* released = nullptr) {
        timeout = Timeout(timeout);
        std::unique_lock<std::mutex> lock(mutex);
        if (released && released->load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference handle is released");
        if (!configure) CheckUser(!control_method(command.method));
        ValidateCommandLocked(command);
        require(lastEnqueuedTicket != std::numeric_limits<uint64_t>::max(), "Inference command tickets exhausted");
        auto item = ReserveCommandLocked(std::move(command), false, std::move(route));
        item->enqueueTicket = lastEnqueuedTicket + 1;
        try { queued.push_back(item); }
        catch (...) { ReturnCommandLocked(*item); throw; }
        ++lastEnqueuedTicket;
        changed.notify_all();
        if (!changed.wait_for(lock, timeout, [&] { return item->done || dead; })) {
            item->detached = true;
            if (item->route && item->command.method == wire::Method::RequestSubmit) {
                item->route->releaseWanted = true;
                item->route->releaseAfterTicket = lastEnqueuedTicket;
                AbandonLocked(*item->route);
            }
            changed.notify_all();
            throw InferenceClientError(ClientErrorCode::Timeout,
                "Inference RPC wait timed out; connection remains active");
        }
        if (dead && !item->done) throw InferenceClientError(failureCode, failure, failureRemoteCode);
        if (dead && item->response.rpcId == 0) throw InferenceClientError(failureCode, failure, failureRemoteCode);
        auto response = std::move(item->response);
        lock.unlock();
        throw_remote(response);
        return response;
    }

    void MarkReleaseLocked(wire::ObjectType type, uint64_t id) {
        if (dead || shutdownWanted) return;
        if (std::find_if(releaseMarks.begin(), releaseMarks.end(), [&](const auto& marker) {
                return marker.type == type && marker.id == id;
            }) != releaseMarks.end()) return;
        if (releaseMarks.size() == releaseMarks.capacity()) protocol_error("Inference release marker capacity exceeded");
        releaseMarks.push_back({type, id, lastEnqueuedTicket});
        changed.notify_all();
    }

    void ReleaseObject(wire::ObjectType type, uint64_t id) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            MarkReleaseLocked(type, id);
        } catch (...) { Fail(ClientErrorCode::ProtocolError, "Could not retain a bounded remote release marker"); }
    }

    void ReleaseRequest(const std::shared_ptr<InferenceRoute>& route) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            if (route->releaseWanted) return;
            route->releaseWanted = true;
            route->releaseAfterTicket = lastEnqueuedTicket;
            AbandonLocked(*route);
            changed.notify_all();
        } catch (...) { Fail(ClientErrorCode::Closed, "Could not abandon inference request"); }
    }

    std::shared_ptr<PendingCommand> NextMarkerLocked() {
        wire::Command command;
        command.epoch = hello.epoch;
        if (!routes.empty()) {
            for (size_t n = 0; n < routes.size(); ++n) {
                routeCursor %= routes.size();
                auto route = routes[routeCursor++];
                if (!route->accepted) continue;
                // Closing must reach Worker before an indefinitely refilled
                // ACK stream can consume every marker turn for this request.
                if (route->releaseWanted && !route->releaseSent && !shutdownWanted &&
                    route->releaseAfterTicket <= lastSentTicket) {
                    command.method = wire::Method::HandleRelease;
                    command.objectType = wire::ObjectType::Request;
                    command.objectId = route->identity.inferenceId;
                    if (!SpaceForCommandLocked(command)) return {};
                    auto item = ReserveCommandLocked(std::move(command), true, route);
                    route->releaseSent = true;
                    return item;
                }
                if (route->consumed > route->acknowledged && !route->ackInFlight &&
                    (route->wireTerminalConsumed || route->abandoned ||
                     route->consumed - route->acknowledged >= 16 || Clock::now() >= route->ackDue)) {
                    command.method = wire::Method::RequestAck;
                    command.inferenceId = route->identity.inferenceId;
                    command.consumedSequence = route->consumed;
                    if (!SpaceForCommandLocked(command)) return {};
                    auto item = ReserveCommandLocked(std::move(command), true, route);
                    route->ackInFlight = true;
                    return item;
                }
            }
        }
        if (!releaseMarks.empty() && !shutdownWanted && releaseMarks.front().afterTicket <= lastSentTicket) {
            command.method = wire::Method::HandleRelease;
            command.objectType = releaseMarks.front().type;
            command.objectId = releaseMarks.front().id;
            if (!SpaceForCommandLocked(command)) return {};
            auto item = ReserveCommandLocked(std::move(command), true);
            releaseMarks.erase(releaseMarks.begin());
            return item;
        }
        if (shutdownWanted && !shutdownSent && queued.empty()) {
            command.method = wire::Method::WorkerShutdown;
            command.graceMs = shutdownGraceMs;
            if (!SpaceForCommandLocked(command)) return {};
            auto item = ReserveCommandLocked(std::move(command), true);
            shutdownSent = true;
            return item;
        }
        return {};
    }

    std::shared_ptr<InferenceRoute> FindRouteLocked(uint64_t id) const {
        const auto found = std::find_if(routes.begin(), routes.end(), [&](const auto& item) {
            return item->identity.inferenceId == id;
        });
        if (found == routes.end()) protocol_error("Unassociated inference response/event ID");
        return *found;
    }

    void ValidateCompletionLocked(InferenceRoute& route) {
        if (!route.accepted || !route.finalSeen || !route.terminalSeen || route.complete) return;
        wire::ValidationError error;
        require(wire::match_terminal_final(route.terminal, route.final, error, limits), error.message);
        require(route.received == route.final.summary.eventCount, "Incomplete inference terminal event count");
        route.complete = true;
        if (route.abandoned) AbandonLocked(route);
    }

    bool CloseBarrierLocked() {
        if (!shutdownResponseSeen || dead) return false;
        require(lastOrdinal <= shutdownOrdinal, "Events continued past shutdown ordinal");
        if (lastOrdinal != shutdownOrdinal) return false;
        require(pending.empty() && queued.empty(), "Shutdown completed before earlier RPC responses");
        for (auto& route : routes) {
            require(route->rejected || (route->accepted && route->complete && route->wireTerminalConsumed &&
                    route->acknowledged == route->received), "Shutdown completed before request drain/ACK");
            ReleaseReservationLocked(*route);
        }
        routes.clear();
        dead = true;
        graceful = true;
        status = wire::DomainStatus::Closed;
        changed.notify_all();
        return true;
    }

    void UncleanExit(std::string_view message) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            // CloseBarrierLocked already set dead: ordinary Fail would return
            // early. Change the shared shutdown result before formatting text.
            graceful = false;
            status = wire::DomainStatus::Faulted;
            failureCode = ClientErrorCode::Closed;
            failureRemoteCode = wire::ErrorCode::TransportError;
            failure.assign("Worker did not exit cleanly after shutdown barrier: ");
            failure.append(message.data(), std::min(message.size(), wire::kMaxErrorBytes - failure.size()));
        }
        transport->Stop(true);
    }

    void FinishTransport() {
        transport->Stop(false);
        try {
            std::string error;
            const auto remaining = std::max(0ms, std::chrono::duration_cast<std::chrono::milliseconds>(shutdownDeadline - Clock::now()));
            if (!transport->WaitForExit(remaining, error)) UncleanExit(error);
        } catch (const std::exception& error) { UncleanExit(error.what()); }
        catch (...) { UncleanExit("Unknown process exit failure"); }
        changed.notify_all();
    }

    void ProcessResponse(const ipc::Frame& frame) {
        bool close = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (dead) return;
            if (!helloSeen) {
                wire::Hello received;
                wire::ValidationError error;
                if (frame.header.protocol != wire::kProtocolVersion) {
                    throw InferenceClientError(ClientErrorCode::RemoteError, "Worker does not support IPC v2",
                                               wire::ErrorCode::UnsupportedProtocol);
                }
                if (!wire::parse_hello(frame, received, error)) {
                    throw InferenceClientError(error.code == wire::ErrorCode::UnsupportedProtocol
                            ? ClientErrorCode::RemoteError : ClientErrorCode::ProtocolError,
                        error.message, error.code);
                }
                require(received.buildId == expected.buildId && received.executable == expected.executable &&
                        received.runtimeDirectory == expected.runtimeDirectory &&
                        received.currentDirectory == expected.currentDirectory && received.path == expected.path,
                        "Worker handshake identity/path isolation mismatch");
                hello = std::move(received);
                helloSeen = true;
                changed.notify_all();
                return;
            }
            wire::Response response;
            wire::ValidationError error;
            require(wire::parse_response(frame, response, error, limits), error.message);
            require(response.epoch == hello.epoch, "Worker response epoch mismatch");
            auto found = pending.find(response.rpcId);
            if (found == pending.end()) {
                require(response.method == wire::Method::RequestSubmit && response.phase == wire::SubmissionPhase::Completed,
                        "Unassociated or duplicate RPC response");
                auto route = FindRouteLocked(response.rpcId);
                require(route->accepted && !route->finalSeen && !route->rejected &&
                        identity_equal(route->identity, response.identity), "Invalid final inference response identity/order");
                require(response.summary.generatedTokens <= route->maxGenerated &&
                        response.summary.promptTokensProcessed <= route->promptCount,
                        "Final inference counts exceed the submitted request");
                route->final = std::move(response);
                route->finalSeen = true;
                ValidateCompletionLocked(*route);
            } else {
                auto item = found->second;
                require(response.method == item->command.method, "RPC response method mismatch");
                if (response.kind == wire::ResponseKind::Result && response.method == wire::Method::WorkerSetLogLevel) {
                    require(response.logLevel == item->command.logLevel, "Worker changed the requested log level");
                }
                if (response.kind == wire::ResponseKind::Result && response.method == wire::Method::ModelLoad) {
                    // The v2 lifecycle executor publishes successful creations
                    // in allocation order; failed IDs may leave gaps.
                    require(response.model.modelId > lastModelId, "Worker reused or reordered a model ID");
                    require(response.model.maxSequenceLength <= item->command.maxSequenceLength,
                            "Loaded model capacity exceeds the requested capacity");
                    require(std::find(response.model.capabilities.begin(), response.model.capabilities.end(),
                                      wire::model_capability(item->command.backend, item->command.kvType)) != response.model.capabilities.end(),
                            "Loaded model does not support the requested backend/KV type");
                    require(response.model.memory.has_value() == item->command.allocationLimits.has_value(),
                            "Model allocation limit acknowledgement is missing or unsolicited");
                    if (item->command.allocationLimits) {
                        require(response.model.memory->limits == *item->command.allocationLimits,
                                "Worker changed the requested allocation limits");
                    }
                    lastModelId = response.model.modelId;
                }
                if (response.kind == wire::ResponseKind::Result && response.method == wire::Method::SessionCreate) {
                    require(response.session.modelId == item->command.modelId && response.session.contextLength == 0 &&
                            !response.session.busy, "Created session identity/initial state mismatch");
                    require(response.session.sessionId > lastSessionId, "Worker reused or reordered a session ID");
                    require(response.session.capacity == item->command.maxSequenceLength &&
                            response.session.cacheBytes == item->command.maxSessionCacheBytes,
                            "Created session capacity/cache reservation mismatch");
                    lastSessionId = response.session.sessionId;
                }
                if (response.kind == wire::ResponseKind::Result &&
                    (response.method == wire::Method::SessionQuery || response.method == wire::Method::SessionReset ||
                     response.method == wire::Method::SessionTruncate ||
                     response.method == wire::Method::SessionVisionApply ||
                     response.method == wire::Method::SessionImportState)) {
                    require(response.session.sessionId == item->command.sessionId &&
                            response.session.modelId == item->command.modelId &&
                            response.session.capacity == item->command.maxSequenceLength &&
                            response.session.cacheBytes == item->command.maxSessionCacheBytes,
                            "Session operation identity/metadata mismatch");
                    if (response.method == wire::Method::SessionTruncate)
                        require(response.session.contextLength && *response.session.contextLength <= item->command.contextLength,
                                "Session truncate restored beyond its requested length");
                }
                if (response.kind == wire::ResponseKind::Result &&
                    response.method == wire::Method::SessionVisionEncode) {
                    const size_t expectedImages = !item->command.imageByteLengths.empty()
                        ? item->command.imageByteLengths.size()
                        : item->command.imagePaths.size();
                    require(response.vision.sessionId == item->command.sessionId &&
                            response.vision.segments.size() == expectedImages,
                            "Vision encode response identity or segment count mismatch");
                }
                if (response.kind == wire::ResponseKind::Result &&
                    response.method == wire::Method::SessionExportState) {
                    require(response.stateTransfer.session.sessionId == item->command.sessionId &&
                            response.stateTransfer.session.modelId == item->command.modelId &&
                            response.stateTransfer.session.capacity == item->command.maxSequenceLength &&
                            response.stateTransfer.session.cacheBytes == item->command.maxSessionCacheBytes &&
                            ((!item->command.transferFilePath.empty() && response.stateTransfer.transferFilePath == item->command.transferFilePath) ||
                             (!item->command.transferKey.empty() && (response.stateTransfer.transferKey == item->command.transferKey || response.stateTransfer.transferKey.rfind("aila_pd_pool_", 0) == 0))) &&
                            response.stateTransfer.transferBytes > 0,
                            "State export response identity or transfer metadata mismatch");
                }
                if (response.kind == wire::ResponseKind::Result && response.method == wire::Method::RequestQuery && item->route) {
                    require(response.request.summary.generatedTokens <= item->route->maxGenerated &&
                            response.request.summary.promptTokensProcessed <= item->route->promptCount &&
                            response.request.lastAcknowledgedSequence <= item->route->ackSent,
                            "Request query exceeds submitted or acknowledged progress");
                }
                if (response.kind == wire::ResponseKind::Result && response.method == wire::Method::WorkerQuery &&
                    response.worker.domainStatus == wire::DomainStatus::Faulted) {
                    status = wire::DomainStatus::Faulted;
                }
                if (item->command.method == wire::Method::RequestSubmit) {
                    auto route = item->route;
                    require(route && !route->accepted && !route->rejected, "Duplicate submit acceptance");
                    if (response.phase == wire::SubmissionPhase::Rejected) {
                        require(response.kind == wire::ResponseKind::Error && route->received == 0,
                                "Rejected submit already emitted events");
                        route->rejected = true;
                        ReleaseReservationLocked(*route);
                    } else {
                        require(response.kind == wire::ResponseKind::Accepted && response.phase == wire::SubmissionPhase::Accepted &&
                                identity_equal(route->identity, response.identity) && response.tokenWindow == limits.tokenWindow,
                                "Invalid accepted inference identity/window");
                        route->accepted = true;
                    }
                } else if (item->internal) {
                    require(response.kind == wire::ResponseKind::Result, "Internal ACK/release/shutdown was rejected: " + response.message);
                    if (item->command.method == wire::Method::RequestAck) {
                        auto& route = *item->route;
                        require(response.acknowledgedSequence == item->command.consumedSequence &&
                                response.acknowledgedSequence <= route.consumed, "Invalid cumulative ACK response");
                        route.acknowledged = response.acknowledgedSequence;
                        route.ackInFlight = false;
                        route.ackDue = Clock::now() + 10ms;
                        if (route.wireTerminalConsumed && route.acknowledged == route.received) ReleaseReservationLocked(route);
                    } else if (item->command.method == wire::Method::HandleRelease) {
                        require(response.releaseAccepted, "Remote release was not accepted");
                        if (item->route) item->route->releaseAcknowledged = true;
                    } else if (item->command.method == wire::Method::WorkerShutdown) {
                        require(response.worker.domainStatus == wire::DomainStatus::Closed, "Shutdown response did not close the domain");
                        shutdownResponseSeen = true;
                        shutdownOrdinal = response.lastEventOrdinal;
                    }
                }
                if (response.kind == wire::ResponseKind::Error && response.errorCode == wire::ErrorCode::RuntimeFault) {
                    status = wire::DomainStatus::Faulted;
                }
                if (item->detached && response.kind == wire::ResponseKind::Result) {
                    if (response.method == wire::Method::ModelLoad) MarkReleaseLocked(wire::ObjectType::Model, response.model.modelId);
                    if (response.method == wire::Method::SessionCreate) MarkReleaseLocked(wire::ObjectType::Session, response.session.sessionId);
                }
                item->response = std::move(response);
                item->done = true;
                ReturnCommandLocked(*item);
                pending.erase(found);
                CollectRoutesLocked();
            }
            close = CloseBarrierLocked();
            changed.notify_all();
        }
        if (close) FinishTransport();
    }

    void ProcessEvent(wire::Event& event) {
        bool close = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (dead) return;
            require(helloSeen && event.epoch == hello.epoch, "Worker event epoch mismatch");
            require(lastOrdinal != std::numeric_limits<uint64_t>::max() && event.eventOrdinal == lastOrdinal + 1,
                    "Worker eventOrdinal is duplicated or discontinuous");
            lastOrdinal = event.eventOrdinal;
            if (event.kind == wire::EventKind::Log) {
                // Charge the same conservative payload allowance as Worker;
                // even empty strings consume a slot's overhead. Log pressure
                // cannot consume request credit or fail the connection.
                const uint64_t bytes = event.message.size() * 6 + 512;
                if (logsClosed || logQueueBytes > limits.maxLogQueueBytes ||
                    bytes > limits.maxLogQueueBytes - logQueueBytes) {
                    ++droppedLogs;
                } else {
                    try {
                        logs.push_back({{event.eventOrdinal, event.logLevel,
                            std::move(event.epoch), std::move(event.message)}, bytes});
                        logQueueBytes += bytes;
                        peakLogQueueBytes = std::max(peakLogQueueBytes, logQueueBytes);
                    } catch (...) { ++droppedLogs; }
                }
            } else if (event.kind == wire::EventKind::Telemetry) {
                if (telemetryClosed || !event.telemetry || telemetryQueue.size() >= MaxQueuedTelemetry) {
                    ++droppedTelemetry;
                } else {
                    try {
                        telemetryQueue.push_back({event.eventOrdinal, std::move(event.epoch), std::move(*event.telemetry)});
                    } catch (...) { ++droppedTelemetry; }
                }
            } else if (event.kind == wire::EventKind::DomainFault) {
                status = wire::DomainStatus::Faulted;
            } else {
                auto route = FindRouteLocked(event.identity.inferenceId);
                require(!route->rejected && !route->terminalSeen && identity_equal(route->identity, event.identity),
                        "Invalid request event identity or event after terminal");
                require(event.sequence == route->received + 1 && event.summary.promptTokensProcessed <= route->promptCount,
                        "Request event sequence/progress mismatch");
                require(event.summary.generatedTokens <= route->maxGenerated, "Request generated more tokens than reserved");
                route->received = event.sequence;
                if (event.kind == wire::EventKind::Token) {
                    require(static_cast<uint32_t>(event.tokenId) < route->vocabSize &&
                            event.summary.generatedTokens == event.sequence,
                            "Request token ID/count is invalid");
                    // ACK replies and refilled token events use different
                    // pipes. Credit may be used before its reply arrives.
                    require(event.sequence <= route->ackSent + limits.tokenWindow,
                            "Worker exceeded the negotiated unacknowledged token window");
                    if (route->abandoned) {
                        ++route->discardedTokens;
                        route->consumed = event.sequence;
                        route->ackDue = Clock::now();
                    } else {
                        require(route->count < route->ring.size(), "Worker overflowed a request's reserved token ring");
                        auto& token = route->ring[(route->head + route->count) % route->ring.size()];
                        token = {event.sequence, event.tokenId, event.summary.status,
                                 event.summary.promptTokensProcessed, event.summary.generatedTokens};
                        ++route->count;
                    }
                } else {
                    require(event.sequence == event.summary.generatedTokens + 1,
                            "Terminal sequence does not match published token count");
                    route->terminalSeen = true;
                    route->terminal = std::move(event);
                    ValidateCompletionLocked(*route);
                }
            }
            close = CloseBarrierLocked();
            changed.notify_all();
        }
        if (close) FinishTransport();
    }

    void SenderLoop() {
        for (;;) {
            std::shared_ptr<PendingCommand> item;
            ipc::Frame frame;
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (dead) return;
                if (helloSeen && markerTurn) item = NextMarkerLocked();
                if (!item && !queued.empty()) {
                    item = queued.front();
                    queued.pop_front();
                    markerTurn = true;
                } else if (item) markerTurn = false;
                if (!item && helloSeen) item = NextMarkerLocked();
                if (!item) {
                    changed.wait_for(lock, 10ms);
                    continue;
                }
                require(nextRpc != 0 && nextRpc != std::numeric_limits<uint64_t>::max(), "Inference RPC IDs exhausted");
                item->command.rpcId = nextRpc++;
                item->command.epoch = hello.epoch;
                if (item->enqueueTicket) lastSentTicket = item->enqueueTicket;
                if (item->route && item->command.method == wire::Method::RequestSubmit) {
                    item->route->identity.inferenceId = item->command.rpcId;
                }
                if (item->route && item->command.method == wire::Method::RequestAck) {
                    item->route->ackSent = item->command.consumedSequence;
                }
                pending.emplace(item->command.rpcId, item);
                wire::ValidationError error;
                require(wire::make_command(item->command, frame, error, limits), error.message);
                writing = true;
                writeStarted = Clock::now();
                changed.notify_all();
            }
            std::string error;
            const bool ok = transport->WriteCommand(frame, error);
            {
                std::lock_guard<std::mutex> lock(mutex);
                writing = false;
                changed.notify_all();
                if (dead) return;
            }
            if (!ok) throw InferenceClientError(ClientErrorCode::Closed, "Inference command pipe failed: " + error);
        }
    }

    void ReaderLoop(bool event) {
        wire::Event decodedEvent;
        for (;;) {
            wire::Limits limitsSnapshot;
            {
                std::unique_lock<std::mutex> lock(mutex);
                // A successful shutdown result is the last response. Its event
                // fence may still be in the other reader; EOF here is normal.
                if (!event && shutdownResponseSeen) changed.wait(lock, [&] { return dead; });
                if (dead) return;
                limitsSnapshot = limits;
            }
            ipc::Frame frame;
            std::string error;
            const bool ok = event
                ? transport->ReadEventDirect(decodedEvent, limitsSnapshot, error)
                : transport->ReadResponse(frame, error);
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (dead) return;
                // The Worker can close its event handle after writing the last
                // event while the response reader has yet to see shutdown.
                if (!ok && event && shutdownWanted) {
                    changed.wait(lock, [&] { return dead || shutdownResponseSeen; });
                    if (dead) return;
                    require(lastOrdinal == shutdownOrdinal, "Event pipe closed before the shutdown fence");
                }
            }
            if (!ok) throw InferenceClientError(ClientErrorCode::Closed, "Inference reader failed: " + error);
            if (event) ProcessEvent(decodedEvent);
            else ProcessResponse(frame);
        }
    }

    void WatchdogLoop() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            if (dead) return;
            const bool writeExpired = writing && Clock::now() - writeStarted >=
                std::chrono::milliseconds(limits.connectionWriteTimeoutMs);
            const bool shutdownExpired = shutdownWanted && Clock::now() >= shutdownDeadline;
            if (writeExpired || shutdownExpired) {
                lock.unlock();
                Fail(ClientErrorCode::Closed, writeExpired ? "Inference command writer stopped making progress"
                                                         : "Inference shutdown grace period expired");
                return;
            }
            changed.wait_for(lock, 10ms);
        }
    }

    template <typename Function>
    void StartThread(Function function) {
        auto self = shared_from_this();
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++threadsRunning;
        }
        try {
            ioThreads.emplace_back([self, function] {
                try { (self.get()->*function)(); }
                catch (const InferenceClientError& error) { self->Fail(error.Code(), error.what(), error.RemoteCode()); }
                catch (const std::exception& error) { self->Fail(ClientErrorCode::ProtocolError, error.what()); }
                catch (...) { self->Fail(ClientErrorCode::Closed, "Unknown inference I/O failure"); }
                std::lock_guard<std::mutex> lock(self->mutex);
                --self->threadsRunning;
                self->changed.notify_all();
            });
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            --threadsRunning;
            throw;
        }
    }

    void ResponseLoop() { ReaderLoop(false); }
    void EventLoop() {
        {
            std::unique_lock<std::mutex> lock(mutex);
            // Hello and logs have independent pipes. A valid early log must
            // not race the response reader's initial identity validation.
            changed.wait(lock, [&] { return helloSeen || dead; });
            if (dead) return;
        }
        ReaderLoop(true);
    }

    void Initialize() {
        try {
            // Configure must echo these exact limits. Install them before a
            // reader can allocate the frame following the bootstrap hello.
            transport->SetLimits(limits);
            StartThread(&InferenceConnection::SenderLoop);
            StartThread(&InferenceConnection::ResponseLoop);
            StartThread(&InferenceConnection::EventLoop);
            StartThread(&InferenceConnection::WatchdogLoop);
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (!changed.wait_for(lock, options.handshakeTimeout, [&] { return helloSeen || dead; })) {
                    throw InferenceClientError(ClientErrorCode::Timeout, "Inference Worker handshake timed out");
                }
                if (dead) throw InferenceClientError(failureCode, failure, failureRemoteCode);
                wire::ValidationError error;
                wire::Limits selected;
                if (!wire::negotiate(limits, options.requiredCapabilities,
                                     wire::configure_limits_ceiling(hello.hardLimits, options.requiredCapabilities),
                                     hello.capabilities, selected, error)) {
                    throw InferenceClientError(ClientErrorCode::RemoteError, error.message, error.code);
                }
            }
            wire::Command command;
            command.method = wire::Method::WorkerConfigure;
            command.requiredCapabilities = options.requiredCapabilities;
            command.limits = limits;
            command.maxDecodeBatchSize = options.maxDecodeBatchSize;
            auto response = Call(std::move(command), options.handshakeTimeout, true);
            wire::ValidationError error;
            wire::Limits selected;
            if (!wire::negotiate(limits, options.requiredCapabilities, response.limits,
                                 response.capabilities, selected, error)) protocol_error(error.message);
            // Requesting the selected response limits against the original
            // request also rejects a peer that silently increased a bound.
            require(wire::validate_limits(response.limits, error, limits), "Worker changed negotiated limits: " + error.message);
            require(response.maxDecodeBatchSize == options.maxDecodeBatchSize,
                    "Worker changed the requested decode batch size");
            transport->SetLimits(response.limits);
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (dead) throw InferenceClientError(failureCode, failure, failureRemoteCode);
                for (const auto& capability : response.capabilities) {
                    require(std::find(hello.capabilities.begin(), hello.capabilities.end(), capability) != hello.capabilities.end(),
                            "Worker configured a capability absent from its hello");
                }
                limits = response.limits;
                capabilities = std::move(response.capabilities);
                configured = true;
                if (status == wire::DomainStatus::Starting) status = wire::DomainStatus::Ready;
            }
        } catch (...) {
            Fail(ClientErrorCode::Closed, "Inference connection initialization failed");
            JoinThreads();
            throw;
        }
    }

    std::shared_ptr<InferenceRoute> Submit(uint64_t modelId, uint64_t sessionId, uint32_t vocabSize,
                                          std::vector<int32_t> tokens, InferenceRequestOptions request,
                                          std::chrono::milliseconds timeout, const std::atomic<bool>* released) {
        wire::Command command;
        command.method = wire::Method::RequestSubmit;
        command.sessionId = sessionId;
        command.promptIds = std::move(tokens);
        command.prefillChunkSize = request.prefillChunkSize;
        command.stopTokenIds = std::move(request.stopTokenIds);
        command.generation = request.generation;
        command.thinkingBudget = std::move(request.thinkingBudget);
        command.toolCallGuard = std::move(request.toolCallGuard);
        command.prefillOnly = request.prefillOnly;
        command.forceHostSampling = request.forceHostSampling;
        command.legacyPrefillLogits = request.legacyPrefillLogits;
        auto route = std::make_shared<InferenceRoute>();
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (released->load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference session is released");
            CheckUser(true);
            ValidateCommandLocked(command);
            for (const auto token : command.promptIds) {
                if (token < 0 || static_cast<uint32_t>(token) >= vocabSize) {
                    throw InferenceClientError(ClientErrorCode::RemoteError, "Prompt token is outside the model vocabulary",
                                               wire::ErrorCode::InvalidArgument);
                }
            }
            const uint64_t tokenReservation = command.promptIds.size() + static_cast<uint64_t>(command.generation.maxNewTokens);
            if (command.thinkingBudget) {
                if (const char* message = aila::generation::ValidateThinkingBudget(*command.thinkingBudget, vocabSize, command.stopTokenIds))
                    throw InferenceClientError(ClientErrorCode::RemoteError, message, wire::ErrorCode::InvalidArgument);
            }
            if (command.toolCallGuard) {
                if (const char* message = aila::generation::ValidateToolCallGuard(*command.toolCallGuard, vocabSize, command.stopTokenIds))
                    throw InferenceClientError(ClientErrorCode::RemoteError, message, wire::ErrorCode::InvalidArgument);
            }
            const uint64_t byteReservation = (static_cast<uint64_t>(limits.tokenWindow) + 1) * limits.maxTokenFrameBytes +
                limits.maxTerminalFrameBytes + limits.maxFinalFrameBytes;
            if (outstanding >= limits.maxOutstandingRequests || routes.size() >= limits.maxRetainedRequestHandles ||
                tokenReservation > limits.maxOutstandingTokens || reservedTokens > limits.maxOutstandingTokens - tokenReservation ||
                byteReservation > limits.maxTransportBytes || transportBytes > limits.maxTransportBytes - byteReservation ||
                !SpaceForCommandLocked(command)) {
                throw InferenceClientError(ClientErrorCode::ResourceLimit, "Inference request/transport admission limit reached");
            }
            route->ring.resize(limits.tokenWindow);
            route->localSummary.message.reserve(wire::kMaxErrorBytes);
            route->epoch = hello.epoch;
            route->identity.modelId = modelId;
            route->identity.sessionId = sessionId;
            route->vocabSize = vocabSize;
            route->promptCount = command.promptIds.size();
            route->maxGenerated = command.generation.maxNewTokens;
            route->reservedTokens = tokenReservation;
            route->reservedBytes = byteReservation;
            routes.push_back(route);
            ++outstanding;
            reservedTokens += tokenReservation;
            transportBytes += byteReservation;
            peakTransport = std::max(peakTransport, transportBytes);
        }
        try {
            Call(std::move(command), timeout, false, route, released);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            if (route->identity.inferenceId == 0 && !dead) {
                const auto queuedItem = std::find_if(queued.begin(), queued.end(), [&](const auto& item) { return item->route == route; });
                if (queuedItem == queued.end()) {
                    route->rejected = true;
                    CollectRoutesLocked();
                }
            }
            throw;
        }
        return route;
    }

    InferenceReadResult Read(const std::shared_ptr<InferenceRoute>& route, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        if (route->releaseWanted) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference request is released");
        changed.wait_for(lock, std::max(timeout, 0ms), [&] {
            return route->count || route->complete || route->releaseWanted || dead;
        });
        if (route->releaseWanted) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference request is released");
        if (route->userTerminalConsumed) return {InferenceReadStatus::Closed, {}};
        InferenceReadEvent event;
        if (route->count) {
            const auto token = route->ring[route->head];
            route->head = (route->head + 1) % route->ring.size();
            --route->count;
            route->consumed = token.sequence;
            ++route->deliveredTokens;
            if (route->consumed == route->acknowledged + 1) route->ackDue = Clock::now() + 10ms;
            event.sequence = token.sequence;
            event.tokenId = token.id;
            event.summary.status = token.status;
            event.summary.promptTokensProcessed = token.promptTokens;
            event.summary.generatedTokens = token.generatedTokens;
        } else if (route->complete) {
            event.terminal = true;
            event.localFailure = route->localFailure;
            // Copy diagnostic text before committing consumption. Allocation
            // failure must leave this terminal available to a later reader.
            event.summary = route->localFailure ? route->localSummary : route->terminal.summary;
            event.sequence = route->localFailure ? 0 : route->terminal.sequence;
            route->userTerminalConsumed = true;
            if (!route->localFailure) {
                route->wireTerminalConsumed = true;
                route->consumed = route->terminal.sequence;
                route->ackDue = Clock::now();
            }
        } else return {InferenceReadStatus::Timeout, {}};
        event.deliveryAbandoned = route->abandoned;
        event.deliveredTokens = route->deliveredTokens;
        event.discardedPublishedTokens = route->discardedTokens;
        changed.notify_all();
        return {InferenceReadStatus::Event, std::move(event)};
    }

    void Shutdown(std::chrono::milliseconds timeout) {
        if (timeout == 0ms) timeout = options.shutdownTimeout;
        if (timeout <= 0ms) throw InferenceClientError(ClientErrorCode::Timeout, "Shutdown timeout must be positive");
        std::unique_lock<std::mutex> lock(mutex);
        RequestShutdownLocked(timeout);
        changed.wait(lock, [&] { return dead; });
        lock.unlock();
        // A counter reaching zero precedes destruction of thread captures and
        // the CRT trampoline. A DLL consumer may unload immediately on return.
        JoinThreads();
        lock.lock();
        if (!graceful) throw InferenceClientError(failureCode, failure, failureRemoteCode);
    }
};

} // namespace detail

namespace {
// Explicit Release can race an already registered create/submit. Keep that
// operation alive until it either publishes its child owner or rolls back.
class OperationOwner {
public:
    explicit OperationOwner(std::shared_ptr<detail::InferenceConnection> value) : connection(std::move(value)) {
        connection->AddOwner();
    }
    ~OperationOwner() { connection->ReleaseOwner(); }
    OperationOwner(const OperationOwner&) = delete;
    OperationOwner& operator=(const OperationOwner&) = delete;
private:
    std::shared_ptr<detail::InferenceConnection> connection;
};
}

// Defined in the pipe transport translation unit; the client and fake
// tests have no SYCL dependencies or GPU runtime imports.
std::shared_ptr<InferenceTransport> StartInferencePipeTransport(
    const std::filesystem::path&, const std::filesystem::path&,
    const std::string&, ExpectedInferenceIdentity&,
    const std::vector<EnvironmentDelta>& environmentDeltas,
    const std::filesystem::path& stateCacheDir);

InferenceClient::InferenceClient(std::shared_ptr<detail::InferenceConnection> connection)
    : connection_(std::move(connection)) { connection_->AddOwner(); }
InferenceClient::~InferenceClient() { CloseLogStream(); CloseTelemetryStream(); connection_->ReleaseOwner(); }

std::shared_ptr<InferenceClient> InferenceClient::Start(
    const std::filesystem::path& runtime, const std::filesystem::path& executable,
    const std::string& buildId, InferenceClientOptions options) {
    wire::ValidationError error;
    if (!wire::validate_decode_batch_size(options.maxDecodeBatchSize, options.limits, error))
        throw InferenceClientError(ClientErrorCode::RemoteError, error.message, wire::ErrorCode::InvalidArgument);
    ExpectedInferenceIdentity expected;
    std::vector<EnvironmentDelta> deltas;
    deltas.reserve(options.environmentOverrides.size() + options.environmentDeltas.size());
    for (const auto& [name, value] : options.environmentOverrides) {
        deltas.push_back(EnvironmentDelta::Set(name, value));
    }
    deltas.insert(deltas.end(), options.environmentDeltas.begin(), options.environmentDeltas.end());
    auto transport = StartInferencePipeTransport(runtime, executable, buildId, expected, deltas, options.stateCacheDir);
    return Connect(std::move(transport), std::move(expected), std::move(options));
}

std::shared_ptr<InferenceClient> InferenceClient::Connect(
    std::shared_ptr<InferenceTransport> transport, ExpectedInferenceIdentity identity, InferenceClientOptions options) {
    wire::ValidationError error;
    if (!transport || !wire::validate_limits(options.limits, error, wire::absolute_limits()) ||
        !wire::validate_decode_batch_size(options.maxDecodeBatchSize, options.limits, error) || options.handshakeTimeout <= 0ms ||
        options.commandTimeout <= 0ms || options.shutdownTimeout <= 0ms) {
        throw InferenceClientError(ClientErrorCode::RemoteError, "Invalid inference client configuration: " + error.message,
                                   wire::ErrorCode::InvalidArgument);
    }
    if (options.limits.maxGeneratedTokens > wire::kExtendedMaxGeneratedTokens &&
        std::find(options.requiredCapabilities.begin(), options.requiredCapabilities.end(), "extended_generation_v2") == options.requiredCapabilities.end()) {
        options.requiredCapabilities.emplace_back("extended_generation_v2");
    } else if (options.limits.maxGeneratedTokens > wire::hard_limits().maxGeneratedTokens &&
        std::find(options.requiredCapabilities.begin(), options.requiredCapabilities.end(), "extended_generation_v1") == options.requiredCapabilities.end() &&
        std::find(options.requiredCapabilities.begin(), options.requiredCapabilities.end(), "extended_generation_v2") == options.requiredCapabilities.end()) {
        options.requiredCapabilities.emplace_back("extended_generation_v1");
    }
    // The context extension is a separate capability, so it is auto-required
    // only when the caller widened one of its five fields past the default.
    // A peer without it is rejected before the configure command is written.
    const wire::Limits defaults;
    if ((options.limits.maxPromptTokens > defaults.maxPromptTokens ||
         options.limits.maxAttachmentBytes > defaults.maxAttachmentBytes ||
         options.limits.maxPrefillChunkSize > defaults.maxPrefillChunkSize ||
         options.limits.maxOutstandingTokens > defaults.maxOutstandingTokens ||
         options.limits.maxIngressBytes > defaults.maxIngressBytes) &&
        std::find(options.requiredCapabilities.begin(), options.requiredCapabilities.end(), "extended_context_v1") == options.requiredCapabilities.end()) {
        options.requiredCapabilities.emplace_back("extended_context_v1");
    }
    if ((options.limits.maxActiveRequests > defaults.maxActiveRequests ||
         options.limits.maxSessions > defaults.maxSessions ||
         options.limits.maxOutstandingTokens > wire::kExtendedMaxOutstandingTokens) &&
        std::find(options.requiredCapabilities.begin(), options.requiredCapabilities.end(), "extended_sessions_v1") == options.requiredCapabilities.end()) {
        options.requiredCapabilities.emplace_back("extended_sessions_v1");
    }
    if (options.maxDecodeBatchSize > 1 &&
        std::find(options.requiredCapabilities.begin(), options.requiredCapabilities.end(), "continuous_batching_v1") == options.requiredCapabilities.end()) {
        options.requiredCapabilities.emplace_back("continuous_batching_v1");
    }
    auto connection = std::make_shared<detail::InferenceConnection>(std::move(transport), std::move(identity), std::move(options));
    connection->Initialize();
    try { return std::shared_ptr<InferenceClient>(new InferenceClient(connection)); }
    catch (...) { connection->Fail(ClientErrorCode::Closed, "Could not allocate inference client handle"); throw; }
}

std::shared_ptr<InferenceModel> InferenceClient::LoadQwen3(
    const std::string& directory, InferenceModelOptions options, std::chrono::milliseconds timeout) {
    return LoadModel(std::string(kBackendQwen3Nf4), directory, options, timeout);
}

std::shared_ptr<InferenceModel> InferenceClient::LoadQwen3Bf16(
    const std::string& directory, InferenceModelOptions options, std::chrono::milliseconds timeout) {
    return LoadModel(std::string(kBackendQwen3Bf16), directory, options, timeout);
}

std::shared_ptr<InferenceModel> InferenceClient::LoadQwen35(
    const std::string& directory, InferenceModelOptions options, std::chrono::milliseconds timeout) {
    return LoadModel(std::string(kBackendQwen35Nf4), directory, options, timeout);
}

std::shared_ptr<InferenceModel> InferenceClient::LoadQwen35Bf16(
    const std::string& directory, InferenceModelOptions options, std::chrono::milliseconds timeout) {
    return LoadModel(std::string(kBackendQwen35Bf16), directory, options, timeout);
}

std::shared_ptr<InferenceModel> InferenceClient::LoadQwen4Exp(
    const std::string& directory, InferenceModelOptions options, std::chrono::milliseconds timeout) {
    return LoadModel(std::string(kBackendQwen4ExpNf4), directory, options, timeout);
}

std::shared_ptr<InferenceModel> InferenceClient::LoadMuseGlimmer(
    const std::string& directory, InferenceModelOptions options, std::chrono::milliseconds timeout) {
    return LoadModel(std::string(kBackendMuseGlimmerMlx4), directory, options, timeout);
}

std::shared_ptr<InferenceModel> InferenceClient::LoadMuseGlimmerNf4(
    const std::string& directory, InferenceModelOptions options, std::chrono::milliseconds timeout) {
    return LoadModel(std::string(kBackendMuseGlimmerNf4), directory, options, timeout);
}

std::shared_ptr<InferenceModel> InferenceClient::LoadMistralLarge5(
    const std::string& directory, InferenceModelOptions options, std::chrono::milliseconds timeout) {
    return LoadModel(std::string(kBackendMistralLarge5Mxfp4), directory, options, timeout);
}

std::shared_ptr<InferenceModel> InferenceClient::LoadDory2Bf16(
    const std::string& directory, InferenceModelOptions options, std::chrono::milliseconds timeout) {
    return LoadModel(std::string(kBackendDory2Bf16), directory, options, timeout);
}

std::shared_ptr<InferenceModel> InferenceClient::LoadDory2Mlx(
    const std::string& directory, InferenceModelOptions options, std::chrono::milliseconds timeout) {
    return LoadModel(std::string(kBackendDory2Mlx), directory, options, timeout);
}

std::shared_ptr<InferenceModel> InferenceClient::LoadModel(
    const std::string& backend, const std::string& directory, InferenceModelOptions options,
    std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    wire::Command command;
    command.method = wire::Method::ModelLoad;
    command.backend = backend;
    command.modelDirectory = directory;
    command.maxSequenceLength = options.maxSequenceLength;
    command.maxSessions = options.maxSessions;
    command.maxSessionCacheBytes = options.maxSessionCacheBytes;
    command.allocationLimits = options.allocationLimits;
    command.kvType = options.kvType;
    const auto response = connection_->Call(std::move(command), timeout);
    std::unique_ptr<InferenceModel> handle;
    try { handle.reset(new InferenceModel(connection_, response.model)); }
    catch (...) { connection_->ReleaseObject(wire::ObjectType::Model, response.model.modelId); throw; }
    return std::shared_ptr<InferenceModel>(std::move(handle));
}

wire::WorkerInfo InferenceClient::Query(std::chrono::milliseconds timeout) {
    wire::Command command;
    command.method = wire::Method::WorkerQuery;
    return connection_->Call(std::move(command), timeout).worker;
}

bool InferenceClient::SupportsStateTransfer() const noexcept {
    if (!connection_) return false;
    std::lock_guard<std::mutex> lock(connection_->mutex);
    return std::find(connection_->capabilities.begin(), connection_->capabilities.end(),
                     "session_state_transfer_v1") != connection_->capabilities.end();
}
bool InferenceClient::SupportsStateSnapshotV2() const noexcept {
    if (!connection_) return false;
    std::lock_guard<std::mutex> lock(connection_->mutex);
    return std::find(connection_->capabilities.begin(), connection_->capabilities.end(),
                     "state_snapshot_v2") != connection_->capabilities.end();
}
bool InferenceClient::SupportsTrimMemory() const noexcept {
    if (!connection_) return false;
    std::lock_guard<std::mutex> lock(connection_->mutex);
    return std::find(connection_->capabilities.begin(), connection_->capabilities.end(),
                     "worker_trim_memory_v1") != connection_->capabilities.end();
}
wire::RuntimeMemoryInfo InferenceClient::TrimMemory(std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    wire::Command command;
    command.method = wire::Method::WorkerTrimMemory;
    return connection_->Call(std::move(command), timeout).runtimeMemory;
}
bool InferenceClient::SupportsEngineTelemetry() const noexcept {
    if (!connection_) return false;
    std::lock_guard<std::mutex> lock(connection_->mutex);
    return std::find(connection_->capabilities.begin(), connection_->capabilities.end(),
                     wire::kEngineTelemetryCapability) != connection_->capabilities.end();
}
void InferenceClient::ReleaseTransfer(std::string transferKey, std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    wire::Command command;
    command.method = wire::Method::SessionReleaseTransfer;
    command.transferKey = std::move(transferKey);
    (void)connection_->Call(std::move(command), timeout);
}
uint32_t InferenceClient::MaxVisionImages() const noexcept {
    std::lock_guard<std::mutex> lock(connection_->mutex);
    const auto& caps = connection_->capabilities;
    if (std::find(caps.begin(), caps.end(), "vision_images_16_v1") != caps.end()) {
        return wire::kMaxVisionImages;
    }
    return wire::kLegacyMaxVisionImages;
}
bool InferenceClient::SupportsVisionInlineBytes() const noexcept {
    if (!connection_) return false;
    std::lock_guard<std::mutex> lock(connection_->mutex);
    return std::find(connection_->capabilities.begin(), connection_->capabilities.end(),
                     wire::kVisionInlineBytesCapability) != connection_->capabilities.end();
}
uint32_t SafeInlineVisionBytes(const wire::Limits& limits) noexcept {
    // Both Host (CommandBytes) and Worker (Enqueue) account attachments at 2x
    // toward maxIngressBytes. Reserve an equal per-session share plus a fixed
    // margin for command headers, replies, and control commands so concurrent
    // sessions cannot trip ClientErrorCode::ResourceLimit or Worker ingress caps.
    const uint64_t slots = std::max<uint64_t>(2ULL, 2ULL * std::max<uint32_t>(1u, limits.maxSessions));
    const uint64_t perSlot = limits.maxIngressBytes / slots;
    const uint64_t margin = std::max<uint64_t>(
        256ULL * 1024ULL,
        2048ULL + 3ULL * static_cast<uint64_t>(limits.maxHeaderBytes) +
            static_cast<uint64_t>(limits.maxFinalFrameBytes));
    if (perSlot <= margin) return 0;
    const uint64_t budget = perSlot - margin;
    return static_cast<uint32_t>(std::min<uint64_t>(limits.maxAttachmentBytes, budget));
}

uint32_t InferenceClient::MaxAttachmentBytes() const noexcept {
    if (!connection_) return 0;
    std::lock_guard<std::mutex> lock(connection_->mutex);
    return connection_->limits.maxAttachmentBytes;
}
uint32_t InferenceClient::MaxInlineVisionBytes() const noexcept {
    if (!connection_) return 0;
    std::lock_guard<std::mutex> lock(connection_->mutex);
    return SafeInlineVisionBytes(connection_->limits);
}

InferenceClientSnapshot InferenceClient::Snapshot() const {
    std::lock_guard<std::mutex> lock(connection_->mutex);
    const auto& core = *connection_;
    return {core.status, core.hello.epoch, core.outstanding, core.routes.size(), core.pendingCount,
            core.queued.size(), core.reservedTokens, core.ingressBytes, core.transportBytes,
            core.peakIngress, core.peakTransport, core.lastOrdinal, core.droppedLogs, core.failure,
            core.logs.size(), core.logQueueBytes, core.peakLogQueueBytes};
}

InferenceLogReadResult InferenceClient::ReadLog(std::chrono::milliseconds timeout) {
    auto& core = *connection_;
    std::unique_lock<std::mutex> lock(core.mutex);
    core.changed.wait_for(lock, std::max(timeout, 0ms), [&] {
        return !core.logs.empty() || core.logsClosed || core.dead;
    });
    if (core.logs.empty()) return {core.logsClosed || core.dead ? InferenceReadStatus::Closed
        : InferenceReadStatus::Timeout, {}, core.droppedLogs};
    // Copy before consuming, so a host allocation failure leaves the message
    // available. The C boundary's following POD conversion cannot allocate.
    InferenceLogReadResult result{InferenceReadStatus::Event, core.logs.front().event, core.droppedLogs};
    core.logQueueBytes -= core.logs.front().bytes;
    core.logs.pop_front();
    return result;
}

void InferenceClient::CloseLogStream() noexcept {
    try {
        std::lock_guard<std::mutex> lock(connection_->mutex);
        connection_->logsClosed = true;
        connection_->droppedLogs += connection_->logs.size();
        connection_->logs.clear();
        connection_->logQueueBytes = 0;
        connection_->changed.notify_all();
    } catch (...) {}
}

InferenceTelemetryReadResult InferenceClient::ReadTelemetry(std::chrono::milliseconds timeout) {
    auto& core = *connection_;
    std::unique_lock<std::mutex> lock(core.mutex);
    core.changed.wait_for(lock, std::max(timeout, 0ms), [&] {
        return !core.telemetryQueue.empty() || core.telemetryClosed || core.dead;
    });
    if (core.telemetryQueue.empty()) {
        return {core.telemetryClosed || core.dead ? InferenceReadStatus::Closed
                : InferenceReadStatus::Timeout, {}, core.droppedTelemetry};
    }
    InferenceTelemetryReadResult result{InferenceReadStatus::Event, std::move(core.telemetryQueue.front()), core.droppedTelemetry};
    core.telemetryQueue.pop_front();
    return result;
}

void InferenceClient::CloseTelemetryStream() noexcept {
    try {
        std::lock_guard<std::mutex> lock(connection_->mutex);
        connection_->telemetryClosed = true;
        connection_->droppedTelemetry += connection_->telemetryQueue.size();
        connection_->telemetryQueue.clear();
        connection_->changed.notify_all();
    } catch (...) {}
}

void InferenceClient::SetLogLevel(uint32_t level, std::chrono::milliseconds timeout) {
    wire::Command command;
    command.method = wire::Method::WorkerSetLogLevel;
    command.logLevel = level;
    connection_->Call(std::move(command), timeout);
}

wire::RuntimeMemoryInfo InferenceClient::QueryMemory(std::chrono::milliseconds timeout) {
    wire::Command command;
    command.method = wire::Method::WorkerMemoryQuery;
    return connection_->Call(std::move(command), timeout).runtimeMemory;
}

void InferenceClient::Shutdown(std::chrono::milliseconds timeout) { connection_->Shutdown(timeout); }

InferenceModel::InferenceModel(std::shared_ptr<detail::InferenceConnection> connection, wire::ModelInfo info)
    : connection_(std::move(connection)), info_(std::move(info)), epoch_(connection_->hello.epoch) { connection_->AddOwner(); }
InferenceModel::~InferenceModel() { Release(); }
void InferenceModel::Release() noexcept {
    if (!released_.exchange(true)) {
        connection_->ReleaseObject(wire::ObjectType::Model, info_.modelId);
        connection_->ReleaseOwner();
    }
}
std::shared_ptr<InferenceSession> InferenceModel::CreateSession(std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference model is released");
    wire::Command command;
    command.method = wire::Method::SessionCreate;
    command.modelId = info_.modelId;
    command.maxSequenceLength = info_.maxSequenceLength;
    command.maxSessionCacheBytes = info_.sessionReservationBytes;
    const auto response = connection_->Call(std::move(command), timeout, false, {}, &released_);
    std::unique_ptr<InferenceSession> handle;
    try { handle.reset(new InferenceSession(connection_, response.session, info_.vocabSize)); }
    catch (...) { connection_->ReleaseObject(wire::ObjectType::Session, response.session.sessionId); throw; }
    return std::shared_ptr<InferenceSession>(std::move(handle));
}

InferenceSession::InferenceSession(std::shared_ptr<detail::InferenceConnection> connection,
                                   wire::SessionInfo info, uint32_t vocabSize)
    : connection_(std::move(connection)), info_(std::move(info)), vocabSize_(vocabSize), epoch_(connection_->hello.epoch) {
    connection_->AddOwner();
}
InferenceSession::~InferenceSession() { Release(); }
void InferenceSession::Release() noexcept {
    if (!released_.exchange(true)) {
        connection_->ReleaseObject(wire::ObjectType::Session, info_.sessionId);
        connection_->ReleaseOwner();
    }
}
std::shared_ptr<InferenceRequest> InferenceSession::Submit(
    std::vector<int32_t> tokens, InferenceRequestOptions options, std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference session is released");
    auto route = connection_->Submit(info_.modelId, info_.sessionId, vocabSize_, std::move(tokens), std::move(options), timeout, &released_);
    std::unique_ptr<InferenceRequest> handle;
    try { handle.reset(new InferenceRequest(connection_, route)); }
    catch (...) { connection_->ReleaseRequest(route); throw; }
    return std::shared_ptr<InferenceRequest>(std::move(handle));
}
std::shared_ptr<InferenceRequest> InferenceSession::Prefill(
    std::vector<int32_t> tokens, uint32_t chunkSize, std::chrono::milliseconds timeout) {
    InferenceRequestOptions options;
    options.generation.maxNewTokens = 0;
    options.prefillChunkSize = chunkSize;
    options.prefillOnly = true;
    return Submit(std::move(tokens), std::move(options), timeout);
}
wire::SessionInfo InferenceSession::Query(std::chrono::milliseconds timeout) {
    return ContextOperation(wire::Method::SessionQuery, 0, timeout);
}
wire::SessionInfo InferenceSession::Reset(std::chrono::milliseconds timeout) {
    return ContextOperation(wire::Method::SessionReset, 0, timeout);
}
wire::SessionInfo InferenceSession::Truncate(uint32_t length, std::chrono::milliseconds timeout) {
    return ContextOperation(wire::Method::SessionTruncate, length, timeout);
}
wire::VisionEncodeInfo InferenceSession::EncodeVision(std::vector<std::string> imagePaths,
                                                      std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference session is released");
    wire::Command command;
    command.method = wire::Method::SessionVisionEncode;
    command.sessionId = info_.sessionId;
    command.imagePaths = std::move(imagePaths);
    return connection_->Call(std::move(command), timeout, false, {}, &released_).vision;
}
bool InferenceSession::SupportsVisionInlineBytes() const noexcept {
    if (!connection_) return false;
    std::lock_guard<std::mutex> lock(connection_->mutex);
    return std::find(connection_->capabilities.begin(), connection_->capabilities.end(),
                     wire::kVisionInlineBytesCapability) != connection_->capabilities.end();
}
uint32_t InferenceSession::MaxAttachmentBytes() const noexcept {
    if (!connection_) return 0;
    std::lock_guard<std::mutex> lock(connection_->mutex);
    return connection_->limits.maxAttachmentBytes;
}
uint32_t InferenceSession::MaxInlineVisionBytes() const noexcept {
    if (!connection_) return 0;
    std::lock_guard<std::mutex> lock(connection_->mutex);
    return SafeInlineVisionBytes(connection_->limits);
}
wire::VisionEncodeInfo InferenceSession::EncodeVisionBytes(std::vector<std::byte> packedBytes,
                                                           std::vector<uint32_t> byteLengths,
                                                           std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference session is released");
    wire::Command command;
    command.method = wire::Method::SessionVisionEncode;
    command.sessionId = info_.sessionId;
    command.imageByteLengths = std::move(byteLengths);
    command.imageBytes = std::move(packedBytes);
    return connection_->Call(std::move(command), timeout, false, {}, &released_).vision;
}
wire::SessionInfo InferenceSession::ApplyVision(std::vector<int32_t> promptIds,
                                                std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference session is released");
    wire::Command command;
    command.method = wire::Method::SessionVisionApply;
    command.sessionId = info_.sessionId;
    command.modelId = info_.modelId;
    command.maxSequenceLength = info_.capacity;
    command.maxSessionCacheBytes = info_.cacheBytes;
    command.promptIds = std::move(promptIds);
    return connection_->Call(std::move(command), timeout, false, {}, &released_).session;
}
wire::StateTransferInfo InferenceSession::ExportState(std::string transferKey, std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference session is released");
    wire::Command command;
    command.method = wire::Method::SessionExportState;
    command.sessionId = info_.sessionId;
    command.modelId = info_.modelId;
    command.maxSequenceLength = info_.capacity;
    command.maxSessionCacheBytes = info_.cacheBytes;
    command.transferKey = std::move(transferKey);
    return connection_->Call(std::move(command), timeout, false, {}, &released_).stateTransfer;
}
wire::StateTransferInfo InferenceSession::ExportStateToFile(std::string transferFilePath, std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference session is released");
    wire::Command command;
    command.method = wire::Method::SessionExportState;
    command.sessionId = info_.sessionId;
    command.modelId = info_.modelId;
    command.maxSequenceLength = info_.capacity;
    command.maxSessionCacheBytes = info_.cacheBytes;
    command.transferFilePath = std::move(transferFilePath);
    return connection_->Call(std::move(command), timeout, false, {}, &released_).stateTransfer;
}
wire::SessionInfo InferenceSession::ImportState(std::string transferKey, uint64_t transferBytes,
                                                std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference session is released");
    wire::Command command;
    command.method = wire::Method::SessionImportState;
    command.sessionId = info_.sessionId;
    command.modelId = info_.modelId;
    command.maxSequenceLength = info_.capacity;
    command.maxSessionCacheBytes = info_.cacheBytes;
    command.transferKey = std::move(transferKey);
    command.transferBytes = transferBytes;
    return connection_->Call(std::move(command), timeout, false, {}, &released_).session;
}
wire::SessionInfo InferenceSession::ImportStateFromFile(std::string transferFilePath,
                                                        std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference session is released");
    wire::Command command;
    command.method = wire::Method::SessionImportState;
    command.sessionId = info_.sessionId;
    command.modelId = info_.modelId;
    command.maxSequenceLength = info_.capacity;
    command.maxSessionCacheBytes = info_.cacheBytes;
    command.transferFilePath = std::move(transferFilePath);
    return connection_->Call(std::move(command), timeout, false, {}, &released_).session;
}
wire::SessionInfo InferenceSession::ContextOperation(wire::Method method, uint32_t length,
                                                    std::chrono::milliseconds timeout) {
    OperationOwner operation(connection_);
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference session is released");
    wire::Command command;
    command.method = method;
    command.sessionId = info_.sessionId;
    command.modelId = info_.modelId;
    command.maxSequenceLength = info_.capacity;
    command.maxSessionCacheBytes = info_.cacheBytes;
    command.contextLength = length;
    return connection_->Call(std::move(command), timeout, false, {}, &released_).session;
}

InferenceRequest::InferenceRequest(std::shared_ptr<detail::InferenceConnection> connection,
                                   std::shared_ptr<detail::InferenceRoute> route)
    : connection_(std::move(connection)), route_(std::move(route)) { connection_->AddOwner(); }
InferenceRequest::~InferenceRequest() { Release(); }
uint64_t InferenceRequest::Id() const noexcept { return route_->identity.inferenceId; }
const std::string& InferenceRequest::Epoch() const noexcept { return route_->epoch; }
void InferenceRequest::Release() noexcept {
    if (!released_.exchange(true)) {
        connection_->ReleaseRequest(route_);
        connection_->ReleaseOwner();
    }
}
InferenceReadResult InferenceRequest::Read(std::chrono::milliseconds timeout) { return connection_->Read(route_, timeout); }
bool InferenceRequest::Cancel(std::chrono::milliseconds timeout) {
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference request is released");
    wire::Command command;
    command.method = wire::Method::RequestCancel;
    command.inferenceId = Id();
    return connection_->Call(std::move(command), timeout, false, route_, &released_).cancelRequested;
}
wire::RequestInfo InferenceRequest::Query(std::chrono::milliseconds timeout) {
    if (released_.load()) throw InferenceClientError(ClientErrorCode::InvalidHandle, "Inference request is released");
    wire::Command command;
    command.method = wire::Method::RequestQuery;
    command.inferenceId = Id();
    return connection_->Call(std::move(command), timeout, false, route_, &released_).request;
}
InferenceRequestSnapshot InferenceRequest::Snapshot() const {
    std::lock_guard<std::mutex> lock(connection_->mutex);
    const auto& route = *route_;
    InferenceRequestSnapshot result;
    result.inferenceId = route.identity.inferenceId;
    result.epoch = route.epoch;
    result.accepted = route.accepted;
    result.finalReceived = route.finalSeen;
    result.terminalReceived = route.terminalSeen;
    result.completionReady = route.complete;
    result.terminalConsumed = route.userTerminalConsumed;
    result.released = route.releaseWanted;
    result.deliveryAbandoned = route.abandoned;
    result.localFailure = route.localFailure;
    result.deliveredTokens = route.deliveredTokens;
    result.discardedPublishedTokens = route.discardedTokens;
    result.bufferedTokens = route.count;
    result.consumedSequence = route.consumed;
    result.acknowledgedSequence = route.acknowledged;
    result.summary = route.localFailure ? route.localSummary : route.terminalSeen ? route.terminal.summary : route.final.summary;
    return result;
}

} // namespace aila::runtime
