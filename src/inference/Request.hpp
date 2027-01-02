#pragma once

#include "inference/Session.hpp"
#include "base/ThinkingBudget.hpp"
#include "base/ToolCallGuard.hpp"

#include <array>
#include <optional>
#include <string>
#include <string_view>

namespace aila::inference {

enum class RequestStatus {
    Queued,
    Prefill,
    Decode,
    Finalizing,
    Completed,
    Cancelled,
    Failed,
};

bool IsTerminal(RequestStatus status) noexcept;

enum class RequestEndReason {
    None,
    Length,
    StopToken,
    Cancelled,
    OutputBackpressure,
    SchedulerStopped,
    RuntimeFault,
    Failed,
};

struct RequestOptions {
    GenerationConfig generation;
    int prefillChunkSize = 512;
    std::vector<int> stopTokenIds;
    // Honored by RequestState, Scheduler::Submit, StepDecodeBatch, ExecuteWindow,
    // InferenceWorker, and AilaServer. When generation.thinking_budget_tokens >= 0,
    // thinkingBudget is required and maxTokens must match it. Direct callers whose
    // rendered prompt already ends with <think> must set promptOpensThink = true.
    std::optional<aila::generation::ThinkingBudgetOptions> thinkingBudget;
    // Honored by RequestState, Scheduler::Submit, StepDecodeBatch, ExecuteWindow,
    // InferenceWorker, and AilaServer.
    std::optional<aila::generation::ToolCallGuardOptions> toolCallGuard;
    // Explicit replay request (RequestState, Scheduler::Submit, IPC worker, and
    // all Model backends). Requires max_new_tokens == 0, no stop tokens,
    // no thinking budget, and no tool call guard.
    bool prefillOnly = false;
    // Forces host-side sampling in RequestState (Step and StepDecodeBatch) and
    // IPC worker across all Model backends; disables device sampling and ExecuteWindow.
    bool forceHostSampling = false;
    // Honored by RequestState (disables ExecuteWindow), IPC worker, and Model
    // backends with fast prefill/decode paths (Qwen35HybridBackend, Qwen4ExpBnb4Backend:
    // skips PrepareDecodeGraph, (N-1)+1 prefill split, and DFlash2 aux capture).
    bool legacyPrefillLogits = false;
};

struct StepResult {
    RequestStatus status = RequestStatus::Queued;
    std::optional<int> tokenId;
    bool becameTerminal = false;
};

struct RequestSnapshot {
    RequestStatus status = RequestStatus::Queued;
    RequestEndReason endReason = RequestEndReason::None;
    std::optional<int> stopTokenId;
    size_t promptTokensProcessed = 0;
    std::vector<int> generatedIds;
    std::string error;
    std::optional<ErrorCode> errorCode;
};

// A bounded-size progress read for schedulers; it does not copy token history.
struct RequestProgress {
    RequestStatus status = RequestStatus::Queued;
    RequestEndReason endReason = RequestEndReason::None;
    std::optional<int> stopTokenId;
    size_t promptTokensProcessed = 0;
    size_t generatedTokens = 0;
    std::optional<ErrorCode> errorCode;
    // Intentionally left uninitialized on the hot path; valid bytes are [0, errorSize).
    std::array<char, 1024> errorText;
    size_t errorSize = 0;
    std::string_view ErrorMessage() const noexcept { return {errorText.data(), errorSize}; }
};

// Low-level token request: appends the supplied prompt to the session cache.
// One Step publishes at most one token. A decode window may consume two
// positions and retain an uncached, unpublished bonus for the next Step. Chat
// formatting and stream parsing belong to the caller. Thinking budgets require
// explicit tokenizer metadata. Forced close tokens consume generation slots
// and KV positions, but no sampling RNG; insufficient room for the complete
// closing sequence finishes with Length after flushing the last emitted token.
// A prefill-only request emits no tokens, consumes no sampling RNG, and ends
// with Completed/Length after its last prompt chunk has completed.
class RequestState final : public std::enable_shared_from_this<RequestState> {
public:
    static std::shared_ptr<RequestState> Create(
        std::shared_ptr<SessionState> session,
        std::vector<int> promptIds,
        RequestOptions options = {});
    ~RequestState();
    RequestState(const RequestState&) = delete;
    RequestState& operator=(const RequestState&) = delete;

    StepResult Step(size_t outputSlots = 2);
    // Stable model identity; null means this backend has no decode-batch path.
    // Does not wait for an executing step or inspect mutable request state.
    const void* DecodeBatchKey() const noexcept { return session->DecodeBatchKey(); }
    // Each live row must be in Decode or Finalizing and belong to the same
    // batch-capable model. Cancelled/terminal rows do not submit device work.
    // Results retain input order. One row uses Step's original execution path.
    // Batch execution failures fail all submitted rows; RuntimeFault remains
    // visible in each Progress so a Scheduler can stop its whole device domain.
    static std::vector<StepResult> StepDecodeBatch(
        const std::vector<std::shared_ptr<RequestState>>& requests);
    static size_t StepDecodeBatchInto(
        const std::shared_ptr<RequestState>* requests,
        size_t count,
        std::array<StepResult, MaxDecodeBatchSize>& outSteps);
    void Cancel() noexcept { cancelRequested.store(true); }
    void SetPrefillChunkCap(int cap) noexcept { prefillChunkCap.store(cap, std::memory_order_release); }
    // True when a decode-batch row can be fed pendingToken: a token is pending
    // and no unpublished decode-window bonus tokens (DFlash2/MTP) are held.
    bool DecodeBatchReady() const noexcept { return decodeBatchReady.load(std::memory_order_acquire); }
    bool SupportsPipelinePingPong() const noexcept { return session->SupportsPipelinePingPong(); }
    struct PingPongBatchState {
        std::vector<std::shared_ptr<RequestState>> requests;
        std::vector<size_t> activeRowIndices;
        std::vector<int> tokenIds;
        std::vector<bool> closeExceedsRemaining;
        std::vector<bool> suppressToolEos;
        std::vector<bool> wantSample;
        std::vector<StepResult> preSteps;
    };
    static std::vector<StepResult> StepPipelinePingPongBeat(
        const std::vector<std::shared_ptr<RequestState>>& stage0Requests,
        uint32_t stage0Slot,
        PingPongBatchState& outStage0State,
        PingPongBatchState* inflightTailState,
        uint32_t tailSlot);
    bool SupportsPipelineSpecPingPong() const noexcept { return session->SupportsPipelineSpecPingPong(); }
    bool SupportsPipelineSpecBatchVerify() const noexcept { return session->SupportsPipelineSpecBatchVerify(); }
    bool SpecWindowEligible(size_t outputSlots) const;
    struct SpecPingPongInflightState {
        std::shared_ptr<RequestState> request;
        int pendingToken = -1;
        int maxEmitTokens = 0;
        int totalRemBudget = 0;
        bool suppressToolEos = false;
        bool doSample = false;
    };
    static std::shared_ptr<void> BeginPipelineSpecPingPong(
        const std::vector<std::shared_ptr<RequestState>>& requests);
    static std::vector<StepResult> StepPipelineSpecPingPongBeat(
        const std::shared_ptr<RequestState>& anchor,
        void* poolHandle,
        const std::shared_ptr<RequestState>& stage0Req,
        size_t stage0OutputSlots,
        uint32_t stage0Slot,
        SpecPingPongInflightState& outStage0State,
        SpecPingPongInflightState* inflightTailState,
        size_t tailOutputSlots,
        uint32_t tailSlot,
        bool tailDraftNext,
        const std::vector<std::shared_ptr<RequestState>>& preludeDraftReqs);
    static std::vector<std::vector<StepResult>> StepPipelineSpecBatchVerify(
        const std::shared_ptr<RequestState>& anchor,
        void* poolHandle,
        const std::vector<std::shared_ptr<RequestState>>& requests,
        const std::vector<size_t>& outputSlots,
        const std::vector<bool>& draftNextFlags,
        uint32_t slot);
    static std::vector<std::vector<StepResult>> StepPipelineSpecBatchPairBeat(
        const std::shared_ptr<RequestState>& anchor,
        void* poolHandle,
        const std::vector<std::shared_ptr<RequestState>>& stage0Reqs,
        uint32_t stage0Slot,
        std::vector<SpecPingPongInflightState>& outStage0States,
        const std::vector<SpecPingPongInflightState>* inflightTailStates,
        const std::vector<size_t>& tailOutputSlots,
        uint32_t tailSlot,
        const std::vector<bool>& tailDraftNext,
        const std::vector<std::shared_ptr<RequestState>>& preludeDraftReqs);
    RequestSnapshot Snapshot() const;
    RequestProgress Progress() const;

private:
    RequestState(std::shared_ptr<SessionState> session,
                 std::vector<int> promptIds, RequestOptions options);
    StepResult Finish(RequestStatus status, std::string_view error = {},
                      std::optional<ErrorCode> errorCode = std::nullopt,
                      RequestEndReason endReason = RequestEndReason::None);
    StepResult StepLocked(size_t outputSlots);
    bool PrepareThinkingClose();
    StepResult PublishSample(ExecutionResult result, bool closeExceedsRemaining);

    std::shared_ptr<SessionState> session;
    std::vector<int> promptIds;
    RequestOptions options;
    std::mt19937 rng;
    std::atomic<bool> stepInProgress{false};
    mutable std::mutex stepMutex;
    std::atomic<bool> cancelRequested{false};
    std::atomic<int> prefillChunkCap{0};
    RequestSnapshot snapshot;
    ops::TokenFrequencyTracker tokenFrequencies;
    std::vector<int> singleTokenBuf_{0};
    int pendingToken = -1;
    // Verified but unpublished and uncached. The preceding output was already
    // committed by ExecuteWindow, so it must never be forwarded a second time.
    std::optional<int> verifiedBonus;
    // Scheduler hint: true only when a decode-batch row can be fed pendingToken.
    // False while a decode window has unpublished bonus tokens or no pending input.
    std::atomic<bool> decodeBatchReady{false};
    std::array<int, DecodeWindowResult::kMaxExtraBonus> verifiedExtraBonus{{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}};
    int verifiedExtraBonusCount = 0;
    int verifiedExtraBonusIdx = 0;
    bool usedDecodeWindow = false;
    bool ownsSession = false;
    bool insideThinking = false;
    size_t thinkingTokensUsed = 0;
    bool forcingThinkingClose = false;
    bool thinkingCloseWasForced = false;
    size_t thinkingCloseIndex = 0;
    bool insideToolCall = false;
    bool toolGuardInsideThinking = false;
    size_t toolCallTokensUsed = 0;
};

} // namespace aila::inference
