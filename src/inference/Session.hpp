#pragma once

#include "base/SessionStateEnvelope.hpp"
#include "models/DecodeWindowTypes.hpp"
#include "types/Types.hpp"
#include "ops/HostSampling.hpp"

#include <atomic>
#include <cstddef>
#include <functional>
#include <optional>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <vector>

namespace aila::inference {

enum class ErrorCode {
    InvalidArgument,
    Busy,
    ContextOverflow,
    UnsupportedModel,
    ResourceLimit,
    RuntimeFault,
    SchedulerStopped,
};

class Error : public std::runtime_error {
public:
    Error(ErrorCode code, const std::string& message)
        : std::runtime_error(message), errorCode(code) {}
    ErrorCode Code() const noexcept { return errorCode; }

private:
    ErrorCode errorCode;
};

struct ExecutionResult {
    int tokenId = -1; // No sample was requested.
    std::vector<float> logits; // Populated only when explicitly requested.
    // Non-zero when a backend yielded mid-prefill before consuming all tokenIds.
    size_t processedTokens = 0;
};

// Shared intra-prefill yield signal toggled by Scheduler when a short request
// arrives while a long prefill is executing across PP micro-chunks.
inline std::atomic<bool>& GlobalPrefillYieldSignal() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}

struct VisionSegmentMeta {
    int tokenCount = 0;
    int gridT = 1;
    int gridH = 1;
    int gridW = 1;
};

struct VisionEncodeResult {
    int imageTokenId = -1;
    std::vector<VisionSegmentMeta> segments;
};

inline constexpr size_t MaxDecodeBatchSize = 4;

class SessionBackend;

// One independent sequence per row. The token is consumed at that session's
// own position; row count must never be passed to a single-sequence Forward.
// All pointers are borrowed until the synchronous batch has drained.
struct BackendDecodeInput {
    SessionBackend* backend = nullptr;
    int tokenId = -1;
    const SamplingInput* sampling = nullptr;
    bool captureLogits = false;
};

struct BackendSpecPingPongInput {
    SessionBackend* backend = nullptr;
    int pendingToken = -1;
    int maxEmitTokens = 0;
    DecodeWindowSelector acceptToken;
    const SamplingInput* sampling = nullptr;
    bool draftNextIfContinuing = false;
    int nextMaxEmitTokens = 0;
    const SamplingInput* nextSampling = nullptr;
};

// Device-independent seam for a real model session and CPU test executors.
// Forward consumes its input and finishes its session/device consumers before
// returning. Model-owned preparation may retain a copy of a known next chunk.
// Implementations retain the model/runtime and serialize shared workspaces.
// SessionState serializes mutable per-session state and ContextLength reads;
// its constructor reads metadata before publishing the session to callers.
class SessionBackend {
public:
    virtual ~SessionBackend() = default;
    virtual int ContextLength() const = 0;
    virtual int Capacity() const = 0;
    virtual int VocabSize() const = 0;
    virtual size_t CacheBytes() const = 0;
    virtual void Reset() = 0;
    virtual int Truncate(int length) = 0;
    virtual ExecutionResult Forward(const std::vector<int>& tokenIds,
                                    const SamplingInput* sampling,
                                    bool captureLogits) = 0;
    // Prompt prefill chunk carrying the number of prompt tokens still queued
    // after this chunk (0 marks the final prefill slice); -1 for decode or an
    // unspecified phase. Backends that ignore prompt phase keep this default.
    // nextTokens/nextCount borrow at most one following prompt chunk through
    // this call; asynchronous preparation must own a copy of that input.
    virtual ExecutionResult ForwardPrefill(const std::vector<int>& tokenIds,
                                           const SamplingInput* sampling,
                                           bool captureLogits,
                                           int prefillRemaining,
                                           const int* nextTokens, int nextCount) {
        (void)prefillRemaining;
        (void)nextTokens;
        (void)nextCount;
        return Forward(tokenIds, sampling, captureLogits);
    }
    // Identity of immutable weights, adapter combination and execution slot.
    // A null key explicitly disables grouping; matching model paths/families
    // alone are insufficient. The key remains stable for this backend's life.
    virtual const void* DecodeBatchKey() const noexcept { return nullptr; }
    virtual bool SupportsDecodeWindow() const noexcept { return false; }
    virtual int MaxDecodeWindowWidth() const noexcept { return SupportsDecodeWindow() ? 4 : 1; }
    virtual std::optional<DecodeWindowResult> ForwardWindow(int pendingToken,
        const DecodeWindowSelector& acceptFirst, int maxWidth = 0,
        const SamplingInput* sampling = nullptr) {
        (void)pendingToken; (void)acceptFirst; (void)maxWidth; (void)sampling;
        return std::nullopt;
    }
    virtual std::vector<ExecutionResult> ForwardDecodeBatch(
        const std::vector<BackendDecodeInput>& rows);
    virtual bool SupportsPipelinePingPong() const noexcept { return false; }
    virtual void ExecutePipelinePingPongStep(
        const std::vector<BackendDecodeInput>& stage0Rows, uint32_t stage0Slot,
        const std::vector<BackendDecodeInput>& tailRows, uint32_t tailSlot,
        std::vector<ExecutionResult>& tailResults) {
        (void)stage0Rows; (void)stage0Slot; (void)tailRows; (void)tailSlot; (void)tailResults;
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support PP ping-pong");
    }
    virtual bool SupportsPipelineSpecPingPong() const noexcept { return false; }
    virtual bool SupportsPipelineSpecBatchVerify() const noexcept { return false; }
    virtual bool IsSpecWindowValid() const noexcept { return false; }
    virtual std::shared_ptr<void> BeginPipelineSpecPingPong(
        const std::vector<SessionBackend*>& members) {
        (void)members;
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support PP spec ping-pong");
    }
    virtual std::optional<DecodeWindowResult> ExecutePipelineSpecPingPongBeat(
        void* poolHandle,
        const BackendSpecPingPongInput* stage0In, uint32_t stage0Slot,
        const BackendSpecPingPongInput* tailIn, uint32_t tailSlot,
        const std::vector<BackendSpecPingPongInput>& preludeDrafts) {
        (void)poolHandle; (void)stage0In; (void)stage0Slot; (void)tailIn; (void)tailSlot; (void)preludeDrafts;
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support PP spec ping-pong");
    }
    virtual std::vector<std::optional<DecodeWindowResult>> ExecutePipelineSpecBatchVerify(
        void* poolHandle,
        const std::vector<BackendSpecPingPongInput>& rows,
        uint32_t slot) {
        (void)poolHandle; (void)rows; (void)slot;
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support PP spec batch verify");
    }
    virtual std::vector<std::optional<DecodeWindowResult>> ExecutePipelineSpecBatchPairBeat(
        void* poolHandle,
        const std::vector<BackendSpecPingPongInput>& stage0Inputs, uint32_t stage0Slot,
        const std::vector<BackendSpecPingPongInput>& tailInputs, uint32_t tailSlot,
        const std::vector<BackendSpecPingPongInput>& preludeDrafts) {
        (void)poolHandle; (void)stage0Inputs; (void)stage0Slot;
        (void)tailInputs; (void)tailSlot; (void)preludeDrafts;
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support PP spec batch pair ping-pong");
    }
    virtual VisionEncodeResult EncodeVisionImages(const std::vector<std::string>& imagePaths);
    virtual VisionEncodeResult EncodeVisionImageBytes(const std::vector<std::vector<uint8_t>>& imageBytes);
    virtual void ApplyVisionPrompt(const std::vector<int>& promptIds);
    virtual void OnLeaseAcquired() noexcept {}
    virtual void OnLeaseReleased() noexcept {}
    virtual bool IsLeased() const noexcept { return false; }
    virtual bool IsGpuSuspended() const noexcept { return false; }
    virtual bool SuspendGpuStateLocked() { return false; }
    struct StateSnapshotMeta {
        bool supported = false;
        bool supportsVisionMrope = false;
        bool supportsPipelineParallel = false;
        bool hasDraftState = false;
        aila::state::StateTruncationMode truncationMode = aila::state::StateTruncationMode::ExactOnly;
        size_t estimatedBytes = 0;
        std::string stateFingerprint;
        std::vector<uint32_t> checkpointLengths;
    };
    virtual bool SupportsStateTransfer() const noexcept { return false; }
    virtual StateSnapshotMeta DescribeStateSnapshot() const {
        return {};
    }
    virtual size_t EstimateStateTransferBytes() const {
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support state transfer");
    }
    virtual size_t ExportState(void* dst, size_t capacity) {
        (void)dst; (void)capacity;
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support state transfer");
    }
    virtual size_t ExportStateWithMeta(void* dst, size_t capacity, StateSnapshotMeta* outMeta) {
        if (outMeta) *outMeta = DescribeStateSnapshot();
        return ExportState(dst, capacity);
    }
    virtual size_t ExportStateToFile(const std::string& filePath, StateSnapshotMeta* outMeta = nullptr) {
        (void)filePath; (void)outMeta;
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support file state export");
    }
    virtual void ImportState(const void* src, size_t size) {
        (void)src; (void)size;
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support state transfer");
    }
    virtual void ImportStateFromFile(const std::string& filePath) {
        (void)filePath;
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support file state import");
    }
};

class RequestState;
class SessionState;

struct SessionDecodeInput {
    SessionState* session = nullptr;
    int tokenId = -1;
    const SamplingInput* sampling = nullptr;
    bool captureLogits = false;
};

struct SessionSpecPingPongInput {
    SessionState* session = nullptr;
    int pendingToken = -1;
    int maxEmitTokens = 0;
    DecodeWindowSelector acceptToken;
    const SamplingInput* sampling = nullptr;
    bool draftNextIfContinuing = false;
    int nextMaxEmitTokens = 0;
    const SamplingInput* nextSampling = nullptr;
};

// A session has one active request. Read-only snapshots may wait for a step;
// mutations fail with Busy instead of changing an active request's cache.
class SessionState final {
public:
    explicit SessionState(std::unique_ptr<SessionBackend> backend);
    SessionState(const SessionState&) = delete;
    SessionState& operator=(const SessionState&) = delete;

    int ContextLength() const;
    int Capacity() const noexcept { return capacity; }
    int VocabSize() const noexcept { return vocabSize; }
    size_t CacheBytes() const noexcept { return cacheBytes; }
    const void* DecodeBatchKey() const noexcept { return backend->DecodeBatchKey(); }
    bool Busy() const noexcept { return busy.load(); }
    bool SupportsDecodeWindow() const noexcept { return backend->SupportsDecodeWindow(); }
    bool SupportsPipelinePingPong() const noexcept { return backend->SupportsPipelinePingPong(); }
    bool SupportsPipelineSpecPingPong() const noexcept { return backend->SupportsPipelineSpecPingPong(); }
    bool SupportsPipelineSpecBatchVerify() const noexcept { return backend->SupportsPipelineSpecBatchVerify(); }
    bool IsSpecWindowValid() const noexcept { return backend->IsSpecWindowValid(); }
    int MaxDecodeWindowWidth() const noexcept { return backend->MaxDecodeWindowWidth(); }
    using StateSnapshotMeta = SessionBackend::StateSnapshotMeta;
    bool SupportsStateTransfer() const noexcept { return backend->SupportsStateTransfer(); }
    StateSnapshotMeta DescribeStateSnapshot() const;
    size_t EstimateStateTransferBytes() const;
    size_t ExportState(void* dst, size_t capacity, StateSnapshotMeta* outMeta = nullptr);
    size_t ExportStateToFile(const std::string& filePath, StateSnapshotMeta* outMeta = nullptr);
    void ImportState(const void* src, size_t size);
    void ImportStateFromFile(const std::string& filePath);

    void Reset();
    int Truncate(int length);
    VisionEncodeResult EncodeVisionImages(const std::vector<std::string>& imagePaths);
    VisionEncodeResult EncodeVisionImageBytes(const std::vector<std::vector<uint8_t>>& imageBytes);
    void ApplyVisionPrompt(const std::vector<int>& promptIds);
    std::vector<float> ForwardLogits(const std::vector<int>& tokenIds);
    // Explicit diagnostic/model API: acquires every idle session atomically
    // with respect to execution (Busy rolls all acquired leases back). Input
    // validation finishes for all rows before any backend work is submitted.
    static std::vector<std::vector<float>> ForwardDecodeBatchLogits(
        const std::vector<std::shared_ptr<SessionState>>& sessions,
        const std::vector<int>& tokenIds);

private:
    friend class RequestState;
    friend class LoadedModel;
    void Acquire();
    void Release() noexcept;
    std::optional<DecodeWindowResult> ExecuteWindow(int pendingToken,
        const DecodeWindowSelector& acceptFirst, int maxWidth = 0,
        const SamplingInput* sampling = nullptr);
    ExecutionResult Execute(const std::vector<int>& tokenIds,
                            const SamplingInput* sampling,
                            bool captureLogits = false,
                            int prefillRemaining = -1,
                            const int* nextTokens = nullptr, int nextCount = 0);
    static size_t ExecuteDecodeBatchInto(
        const SessionDecodeInput* rows,
        size_t count,
        std::array<ExecutionResult, MaxDecodeBatchSize>& outResults);
    static std::vector<ExecutionResult> ExecuteDecodeBatch(
        const std::vector<SessionDecodeInput>& rows);
    static std::vector<ExecutionResult> ExecutePipelinePingPongStep(
        const std::vector<SessionDecodeInput>& stage0Rows, uint32_t stage0Slot,
        const std::vector<SessionDecodeInput>& tailRows, uint32_t tailSlot);
    static std::shared_ptr<void> BeginPipelineSpecPingPong(
        const std::vector<SessionState*>& sessions);
    static std::optional<DecodeWindowResult> ExecutePipelineSpecPingPongBeat(
        SessionState* anchor, void* poolHandle,
        const SessionSpecPingPongInput* stage0In, uint32_t stage0Slot,
        const SessionSpecPingPongInput* tailIn, uint32_t tailSlot,
        const std::vector<SessionSpecPingPongInput>& preludeDrafts);
    static std::vector<std::optional<DecodeWindowResult>> ExecutePipelineSpecBatchVerify(
        SessionState* anchor, void* poolHandle,
        const std::vector<SessionSpecPingPongInput>& rows,
        uint32_t slot);
    static std::vector<std::optional<DecodeWindowResult>> ExecutePipelineSpecBatchPairBeat(
        SessionState* anchor, void* poolHandle,
        const std::vector<SessionSpecPingPongInput>& stage0Inputs, uint32_t stage0Slot,
        const std::vector<SessionSpecPingPongInput>& tailInputs, uint32_t tailSlot,
        const std::vector<SessionSpecPingPongInput>& preludeDrafts);

    std::unique_ptr<SessionBackend> backend;
    const int capacity;
    const int vocabSize;
    const size_t cacheBytes;
    mutable std::mutex operationMutex;
    std::atomic<bool> busy{false};
};

} // namespace aila::inference
