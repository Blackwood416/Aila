#include "inference/Request.hpp"
#include "base/Profiling.hpp"
#include "base/EnvUtils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace aila::inference {
namespace {

inline bool DeviceSamplingEnabled() noexcept {
    static const int enabled = aila::env::read_int_raw("AILA_DEVICE_SAMPLING", 1);
    return enabled != 0;
}

void ValidateOptions(const std::shared_ptr<SessionState>& session,
                     const std::vector<int>& promptIds,
                     const RequestOptions& options) {
    if (!session) {
        throw Error(ErrorCode::InvalidArgument, "Request session must not be null");
    }
    if (promptIds.empty()) {
        throw Error(ErrorCode::InvalidArgument, "Request prompt must not be empty");
    }
    if (options.prefillChunkSize <= 0 ||
        (options.prefillOnly ? options.generation.max_new_tokens != 0
                             : options.generation.max_new_tokens <= 0)) {
        throw Error(ErrorCode::InvalidArgument,
                    "Prefill chunk size must be positive; generation requires a positive token limit and replay requires zero");
    }
    if (options.prefillOnly && (!options.stopTokenIds.empty() || options.thinkingBudget ||
                               options.toolCallGuard ||
                               options.generation.thinking_budget_tokens != -1)) {
        throw Error(ErrorCode::InvalidArgument, "Prefill-only requests cannot have stop tokens, thinking budget, or tool call guard");
    }
    for (const int tokenId : promptIds) {
        if (tokenId < 0 || tokenId >= session->VocabSize()) {
            throw Error(ErrorCode::InvalidArgument,
                        "Prompt token ID is outside the model vocabulary");
        }
    }
    for (const int tokenId : options.stopTokenIds) {
        if (tokenId < 0 || tokenId >= session->VocabSize()) {
            throw Error(ErrorCode::InvalidArgument,
                        "Stop token ID is outside the model vocabulary");
        }
    }

    const auto& generation = options.generation;
    if (!std::isfinite(generation.temperature) || generation.temperature < 0.0f ||
        (generation.do_sample && generation.temperature == 0.0f)) {
        throw Error(ErrorCode::InvalidArgument,
                    "Temperature must be finite and nonnegative, and positive when sampling");
    }
    if (!std::isfinite(generation.top_p) || generation.top_p <= 0.0f ||
        generation.top_p > 1.0f || generation.top_k < 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "top_p must be finite in (0, 1] and top_k must be nonnegative");
    }
    if (!std::isfinite(generation.repetition_penalty) ||
        generation.repetition_penalty <= 0.0f ||
        !std::isfinite(generation.presence_penalty) ||
        !std::isfinite(generation.frequency_penalty)) {
        throw Error(ErrorCode::InvalidArgument,
                    "Penalties must be finite and repetition_penalty must be positive");
    }
    if (generation.thinking_budget_tokens < -1 ||
        (generation.thinking_budget_tokens >= 0 && !options.thinkingBudget)) {
        throw Error(ErrorCode::InvalidArgument,
                    "Thinking budgets require explicit marker and closing-token metadata");
    }
    if (options.thinkingBudget) {
        if (const char* error = aila::generation::ValidateThinkingBudget(
                *options.thinkingBudget, static_cast<uint32_t>(session->VocabSize()), options.stopTokenIds)) {
            throw Error(ErrorCode::InvalidArgument, error);
        }
        if (generation.thinking_budget_tokens >= 0 &&
            static_cast<uint32_t>(generation.thinking_budget_tokens) != options.thinkingBudget->maxTokens) {
            throw Error(ErrorCode::InvalidArgument, "Conflicting thinking budgets");
        }
    }
    if (options.toolCallGuard) {
        if (const char* error = aila::generation::ValidateToolCallGuard(
                *options.toolCallGuard, static_cast<uint32_t>(session->VocabSize()), options.stopTokenIds)) {
            throw Error(ErrorCode::InvalidArgument, error);
        }
    }

    const size_t capacity = static_cast<size_t>(session->Capacity());
    if (promptIds.size() > capacity ||
        static_cast<size_t>(generation.max_new_tokens) > capacity - promptIds.size()) {
        throw Error(ErrorCode::ContextOverflow,
                    "Prompt and maximum new tokens exceed the session context capacity");
    }
}

class StepFlagRelease final {
public:
    explicit StepFlagRelease(std::atomic<bool>& flag) noexcept : flag(flag) {}
    ~StepFlagRelease() { flag.store(false, std::memory_order_release); }

private:
    std::atomic<bool>& flag;
};

} // namespace

bool IsTerminal(RequestStatus status) noexcept {
    return status == RequestStatus::Completed ||
           status == RequestStatus::Cancelled ||
           status == RequestStatus::Failed;
}

std::shared_ptr<RequestState> RequestState::Create(
    std::shared_ptr<SessionState> session,
    std::vector<int> promptIds,
    RequestOptions options) {
    ValidateOptions(session, promptIds, options);
    session->Acquire();
    try {
        const size_t available =
            static_cast<size_t>(session->Capacity() - session->ContextLength());
        if (promptIds.size() > available ||
            static_cast<size_t>(options.generation.max_new_tokens) >
                available - promptIds.size()) {
            throw Error(ErrorCode::ContextOverflow,
                        "Cached context, prompt and maximum new tokens exceed session capacity");
        }
        auto request = std::shared_ptr<RequestState>(
            new RequestState(session, std::move(promptIds), std::move(options)));
        request->ownsSession = true;
        return request;
    } catch (...) {
        session->Release();
        throw;
    }
}

RequestState::RequestState(std::shared_ptr<SessionState> session,
                           std::vector<int> promptIds,
                           RequestOptions options)
    : session(std::move(session)),
      promptIds(std::move(promptIds)),
      options(std::move(options)),
      rng(this->options.prefillOnly ? 0u : this->options.generation.use_fixed_seed
              ? static_cast<uint32_t>(this->options.generation.sampling_seed)
              : std::random_device{}()) {
    // Error paths can publish a bounded message without allocating after a
    // backend failure. Request creation rolls the lease back if this fails.
    snapshot.error.reserve(1024);
    snapshot.generatedIds.reserve(static_cast<size_t>(this->options.generation.max_new_tokens));
    if (this->options.thinkingBudget) {
        insideThinking = this->options.thinkingBudget->promptOpensThink;
        this->options.generation.thinking_budget_tokens = static_cast<int>(this->options.thinkingBudget->maxTokens);
    }
    if (this->options.toolCallGuard) {
        toolGuardInsideThinking = this->options.toolCallGuard->promptOpensThink;
    }
}

RequestState::~RequestState() {
    if (ownsSession) {
        session->Release();
    }
}

StepResult RequestState::Finish(RequestStatus status, std::string_view error,
                                std::optional<ErrorCode> errorCode, RequestEndReason endReason) {
    if (IsTerminal(snapshot.status)) {
        return {snapshot.status, std::nullopt, false};
    }
    snapshot.status = status;
    snapshot.endReason = status == RequestStatus::Completed ? endReason
        : status == RequestStatus::Cancelled ? RequestEndReason::Cancelled
        : errorCode == ErrorCode::RuntimeFault ? RequestEndReason::RuntimeFault : RequestEndReason::Failed;
    snapshot.errorCode = errorCode;
    size_t errorSize = std::min(error.size(), size_t{1024});
    if (errorSize < error.size()) {
        while (errorSize && (static_cast<unsigned char>(error[errorSize]) & 0xc0) == 0x80) --errorSize;
    }
    snapshot.error.clear();
    if (errorSize) snapshot.error.assign(error.data(), errorSize);
    pendingToken = -1;
    verifiedBonus.reset();
    verifiedExtraBonusCount = 0;
    verifiedExtraBonusIdx = 0;
    tokenFrequencies.clear();
    decodeBatchReady.store(false, std::memory_order_release);
    // B4-5 opt-in accounting probe: records the session boundary at terminal
    // time so the MTP window path can be compared with plain T1 decode.
    // Raw int read: keep this TU free of the CLI-driven KV-quant override
    // symbol so lightweight worker/test targets can link it without CLI.cpp.
    static const bool s_account_log = aila::env::read_int_raw("AILA_Q4E_WINDOW_ACCOUNT_LOG", 0) != 0;
    if (s_account_log) {
        int ctx = -1;
        try { if (session) ctx = session->ContextLength(); } catch (...) {}
        AILA_LOG_INFO("[Q4E Account] status=%d emitted=%llu ctx=%d used_window=%d",
            static_cast<int>(status),
            static_cast<unsigned long long>(snapshot.generatedIds.size()), ctx, int(usedDecodeWindow));
    }
    if (ownsSession) {
        ownsSession = false;
        session->Release();
    }
    return {status, std::nullopt, true};
}

StepResult RequestState::Step(size_t outputSlots) {
    // A deferred log callback may release the caller's last request handle.
    // Keep this object alive until the step flag and all other guards unwind.
    auto keepAlive = shared_from_this();
    bool expected = false;
    if (!stepInProgress.compare_exchange_strong(expected, true,
                                                std::memory_order_acquire,
                                                std::memory_order_relaxed)) {
        throw Error(ErrorCode::Busy, "Request step is already in progress");
    }
    StepFlagRelease releaseFlag(stepInProgress);
    // Flush after releasing the snapshot/session/device locks, but while the
    // step guard still rejects recursive Step calls from a logging callback.
    aila::ScopedLogDeferral deferLogs;
    std::lock_guard<std::mutex> lock(stepMutex);

    return StepLocked(outputSlots);
}

bool RequestState::PrepareThinkingClose() {
    bool closeExceedsRemaining = false;
    if (options.thinkingBudget && !forcingThinkingClose && insideThinking &&
        (!options.thinkingBudget->closeOnce || !thinkingCloseWasForced) &&
        thinkingTokensUsed >= options.thinkingBudget->maxTokens) {
        const size_t remaining = static_cast<size_t>(options.generation.max_new_tokens) - snapshot.generatedIds.size();
        closeExceedsRemaining = options.thinkingBudget->closeTokenIds.size() > remaining;
        if (!closeExceedsRemaining) {
            forcingThinkingClose = true;
            thinkingCloseWasForced = true;
            thinkingCloseIndex = 0;
        }
    }
    return closeExceedsRemaining;
}

StepResult RequestState::PublishSample(ExecutionResult result, bool closeExceedsRemaining) {
    if (closeExceedsRemaining) {
        return Finish(RequestStatus::Completed, {}, std::nullopt, RequestEndReason::Length);
    }
    const bool forcedToken = forcingThinkingClose;
    if (forcedToken) {
        result.tokenId = options.thinkingBudget->closeTokenIds[thinkingCloseIndex++];
        if (thinkingCloseIndex == options.thinkingBudget->closeTokenIds.size()) {
            forcingThinkingClose = false;
            insideThinking = false;
        }
    }
    if (std::find(options.stopTokenIds.begin(), options.stopTokenIds.end(),
                  result.tokenId) != options.stopTokenIds.end()) {
        snapshot.stopTokenId = result.tokenId;
        return Finish(RequestStatus::Completed, {}, std::nullopt, RequestEndReason::StopToken);
    }

    snapshot.generatedIds.push_back(result.tokenId);
    if (options.generation.has_penalties()) {
        tokenFrequencies.record(result.tokenId);
    }
    if (options.thinkingBudget && !forcedToken) {
        const auto& budget = *options.thinkingBudget;
        if (result.tokenId == budget.openTokenId) insideThinking = true;
        else if (result.tokenId == budget.closeTokenId) insideThinking = false;
        else if (insideThinking) ++thinkingTokensUsed;
    }
    if (options.toolCallGuard && !forcedToken) {
        const auto& guard = *options.toolCallGuard;
        if (guard.thinkOpenTokenId >= 0 && result.tokenId == guard.thinkOpenTokenId) {
            toolGuardInsideThinking = true;
        } else if (guard.thinkCloseTokenId >= 0 && result.tokenId == guard.thinkCloseTokenId) {
            toolGuardInsideThinking = false;
        }
        const bool inThink = options.thinkingBudget ? insideThinking : toolGuardInsideThinking;
        if (!insideToolCall) {
            if (!inThink && result.tokenId == guard.openTokenId) {
                insideToolCall = true;
                toolCallTokensUsed = 0;
            }
        } else {
            if (result.tokenId == guard.closeTokenId) {
                insideToolCall = false;
                toolCallTokensUsed = 0;
            } else {
                ++toolCallTokensUsed;
            }
        }
    }
    pendingToken = result.tokenId;
    decodeBatchReady.store(pendingToken >= 0 && !verifiedBonus.has_value(), std::memory_order_release);
    snapshot.status = snapshot.generatedIds.size() ==
                              static_cast<size_t>(options.generation.max_new_tokens)
                          ? RequestStatus::Finalizing
                          : RequestStatus::Decode;
    return {snapshot.status, result.tokenId, false};
}

StepResult RequestState::StepLocked(size_t outputSlots) {

    if (IsTerminal(snapshot.status)) {
        return {snapshot.status, std::nullopt, false};
    }
    try {
        if (cancelRequested.load(std::memory_order_acquire)) {
            return Finish(RequestStatus::Cancelled);
        }
        ExecutionResult result;
        const bool suppressToolEos = options.toolCallGuard && insideToolCall && !options.stopTokenIds.empty() &&
            (options.toolCallGuard->maxToolTokens == 0 ||
             toolCallTokensUsed < options.toolCallGuard->maxToolTokens);
        SamplingInput sampling{options.generation, snapshot.generatedIds, rng,
                               options.forceHostSampling, options.legacyPrefillLogits,
                               suppressToolEos ? &options.stopTokenIds : nullptr,
                               options.generation.has_penalties() ? &tokenFrequencies : nullptr};
        const bool closeExceedsRemaining = PrepareThinkingClose();
        const SamplingInput* nextSample = options.prefillOnly || forcingThinkingClose || closeExceedsRemaining ? nullptr : &sampling;
        if (snapshot.status == RequestStatus::Queued ||
            snapshot.status == RequestStatus::Prefill) {
            snapshot.status = RequestStatus::Prefill;
            const size_t remaining = promptIds.size() - snapshot.promptTokensProcessed;
            const int cap = prefillChunkCap.load(std::memory_order_acquire);
            const int effPrefillChunk = (cap > 0) ? std::min(options.prefillChunkSize, cap) : options.prefillChunkSize;
            const size_t chunkSize =
                std::min(remaining, static_cast<size_t>(effPrefillChunk));
            const auto first = promptIds.begin() + snapshot.promptTokensProcessed;
            const bool finalChunk = chunkSize == remaining;
            // Prompt tokens still queued after this chunk; 0 marks the last
            // prefill slice so phase-aware backends can close the prefill.
            const int prefillRemaining = static_cast<int>(remaining - chunkSize);
            const int nextCount = std::min(prefillRemaining, effPrefillChunk);
            const int* nextTokens = nextCount ? promptIds.data() + snapshot.promptTokensProcessed + chunkSize : nullptr;
            result = session->Execute(std::vector<int>(first, first + chunkSize),
                                      finalChunk ? nextSample : nullptr,
                                      false, prefillRemaining, nextTokens, nextCount);
            const size_t processed = (result.processedTokens > 0 && result.processedTokens < chunkSize)
                ? result.processedTokens : chunkSize;
            snapshot.promptTokensProcessed += processed;
            if (cancelRequested.load(std::memory_order_acquire)) {
                return Finish(RequestStatus::Cancelled);
            }
            if (processed < remaining) {
                return {RequestStatus::Prefill, std::nullopt, false};
            }
            if (options.prefillOnly) {
                return Finish(RequestStatus::Completed, {}, std::nullopt, RequestEndReason::Length);
            }
        } else if (snapshot.status == RequestStatus::Decode) {
            if (verifiedBonus) {
                result.tokenId = *verifiedBonus;
                if (verifiedExtraBonusIdx < verifiedExtraBonusCount) {
                    verifiedBonus = verifiedExtraBonus[verifiedExtraBonusIdx++];
                } else {
                    verifiedBonus.reset();
                    verifiedExtraBonusCount = 0;
                    verifiedExtraBonusIdx = 0;
                }
                return PublishSample(std::move(result), false);
            }
            const auto& g = options.generation;
            const int effTopK = (g.top_k <= 0 || g.top_k > session->VocabSize())
                ? session->VocabSize() : g.top_k;
            const bool sampleWindowOk = !g.do_sample ||
                (effTopK > 0 && effTopK <= 64 && g.temperature > 0.0f && g.top_p > 0.0f &&
                 DeviceSamplingEnabled());
            size_t maxWindowLimit = std::min<size_t>(static_cast<size_t>(std::max(1, session->MaxDecodeWindowWidth())), size_t(g.max_new_tokens) - snapshot.generatedIds.size());
            bool thinkingWindowOk = !forcingThinkingClose && !closeExceedsRemaining;
            if (thinkingWindowOk && options.thinkingBudget && insideThinking &&
                (!options.thinkingBudget->closeOnce || !thinkingCloseWasForced)) {
                const size_t remThink = (options.thinkingBudget->maxTokens > thinkingTokensUsed)
                    ? size_t(options.thinkingBudget->maxTokens - thinkingTokensUsed) : 0;
                if (remThink < 2) thinkingWindowOk = false;
                else maxWindowLimit = std::min(maxWindowLimit, remThink);
            }
            if (suppressToolEos && options.toolCallGuard->maxToolTokens > 0) {
                const size_t remTool = size_t(options.toolCallGuard->maxToolTokens - toolCallTokensUsed);
                if (remTool < 2) thinkingWindowOk = false;
                else maxWindowLimit = std::min(maxWindowLimit, remTool);
            }
            const bool eligible = outputSlots >= 2 && session->SupportsDecodeWindow() && sampleWindowOk &&
                g.repetition_penalty == 1.0f && g.presence_penalty == 0.0f && g.frequency_penalty == 0.0f &&
                thinkingWindowOk && !options.forceHostSampling && !options.legacyPrefillLogits &&
                maxWindowLimit >= 2;
            if (eligible) {
                const int availWidth = static_cast<int>(maxWindowLimit);
                auto window = session->ExecuteWindow(pendingToken, [&](int first) {
                    if (cancelRequested.load(std::memory_order_acquire)) return false;
                    if (std::find(options.stopTokenIds.begin(), options.stopTokenIds.end(), first) !=
                        options.stopTokenIds.end()) return false;
                    if (options.thinkingBudget && first == options.thinkingBudget->openTokenId) return false;
                    if (options.toolCallGuard &&
                        (first == options.toolCallGuard->openTokenId ||
                         first == options.toolCallGuard->closeTokenId)) return false;
                    return true;
                }, availWidth, (g.do_sample || suppressToolEos) ? nextSample : nullptr);
                if (window) {
                    usedDecodeWindow = true;
                    pendingToken = -1;
                    if (cancelRequested.load(std::memory_order_acquire)) {
                        return Finish(RequestStatus::Cancelled);
                    }
                    result.tokenId = window->tokenId;
                    auto published = PublishSample(std::move(result), false);
                    if (window->firstTokenCached && !IsTerminal(published.status)) {
                        pendingToken = -1;
                        verifiedBonus = window->bonusTokenId;
                        verifiedExtraBonus = window->extraBonusTokenIds;
                        verifiedExtraBonusCount = window->extraBonusCount;
                        verifiedExtraBonusIdx = 0;
                        decodeBatchReady.store(false, std::memory_order_release);
                    }
                    return published;
                }
            }
            singleTokenBuf_[0] = pendingToken;
            result = session->Execute(singleTokenBuf_, nextSample);
            pendingToken = -1;
            if (cancelRequested.load(std::memory_order_acquire)) {
                return Finish(RequestStatus::Cancelled);
            }
        } else if (snapshot.status == RequestStatus::Finalizing) {
            // The last emitted token has not yet been consumed. Flush it so a
            // completed session is ready for an appended prompt without replay.
            singleTokenBuf_[0] = pendingToken;
            session->Execute(singleTokenBuf_, nullptr);
            pendingToken = -1;
            return Finish(cancelRequested.load(std::memory_order_acquire)
                              ? RequestStatus::Cancelled
                              : RequestStatus::Completed, {}, std::nullopt, RequestEndReason::Length);
        } else {
            return Finish(RequestStatus::Failed, "Invalid nonterminal request status");
        }

        return PublishSample(std::move(result), closeExceedsRemaining);
    } catch (const Error& error) {
        return Finish(RequestStatus::Failed, error.what(), error.Code());
    } catch (const std::exception& error) {
        return Finish(RequestStatus::Failed, error.what());
    } catch (...) {
        return Finish(RequestStatus::Failed, "Unknown session backend failure");
    }
}

size_t RequestState::StepDecodeBatchInto(
    const std::shared_ptr<RequestState>* requests,
    size_t count,
    std::array<StepResult, MaxDecodeBatchSize>& outSteps) {
    constexpr size_t MaxBatchSize = MaxDecodeBatchSize;
    if (!requests || count == 0 || count > MaxBatchSize) {
        throw Error(ErrorCode::InvalidArgument, "Decode batch must contain between one and four requests");
    }
    for (size_t i = 0; i < count; ++i) {
        if (!requests[i]) throw Error(ErrorCode::InvalidArgument, "Decode batch request must not be null");
        for (size_t j = 0; j < i; ++j) {
            if (requests[i] == requests[j]) {
                throw Error(ErrorCode::InvalidArgument, "Decode batch contains a duplicate request");
            }
        }
    }
    if (count == 1) {
        outSteps[0] = requests[0]->Step();
        return 1;
    }
    const void* batchKey = requests[0]->DecodeBatchKey();
    if (!batchKey) {
        throw Error(ErrorCode::InvalidArgument, "Decode batch requests must share a batch-capable model");
    }
    for (size_t i = 1; i < count; ++i) {
        if (requests[i]->DecodeBatchKey() != batchKey) {
            throw Error(ErrorCode::InvalidArgument, "Decode batch requests must share a batch-capable model");
        }
    }

    // Retain every row on the stack (no heap vector allocation) through deferred callbacks.
    std::array<std::shared_ptr<RequestState>, MaxBatchSize> retained;
    for (size_t i = 0; i < count; ++i) retained[i] = requests[i];

    struct ReleaseFlags {
        std::array<std::atomic<bool>*, MaxBatchSize> flags{};
        size_t count = 0;
        ~ReleaseFlags() {
            for (size_t i = 0; i < count; ++i) flags[i]->store(false, std::memory_order_release);
        }
    } releaseFlags;
    for (size_t i = 0; i < count; ++i) {
        bool expected = false;
        if (!retained[i]->stepInProgress.compare_exchange_strong(expected, true,
                std::memory_order_acquire, std::memory_order_relaxed)) {
            throw Error(ErrorCode::Busy, "Decode batch request step is already in progress");
        }
        releaseFlags.flags[releaseFlags.count++] = &retained[i]->stepInProgress;
    }
    aila::ScopedLogDeferral deferLogs;
    std::array<std::unique_lock<std::mutex>, MaxBatchSize> locks;
    for (size_t i = 0; i < count; ++i) {
        locks[i] = std::unique_lock<std::mutex>(retained[i]->stepMutex);
    }
    for (size_t i = 0; i < count; ++i) {
        const auto& request = retained[i];
        if (!IsTerminal(request->snapshot.status) &&
            !request->cancelRequested.load(std::memory_order_acquire) &&
            request->snapshot.status != RequestStatus::Decode &&
            request->snapshot.status != RequestStatus::Finalizing) {
            throw Error(ErrorCode::InvalidArgument, "Decode batch contains a request that still requires prefill");
        }
        if (!IsTerminal(request->snapshot.status) &&
            !request->cancelRequested.load(std::memory_order_acquire) &&
            !request->DecodeBatchReady()) {
            throw Error(ErrorCode::InvalidArgument,
                        "Decode batch contains a request with a pending decode window");
        }
    }
    for (size_t i = 0; i < count; ++i) {
        outSteps[i] = {retained[i]->snapshot.status, std::nullopt, false};
    }

    std::array<std::optional<SamplingInput>, MaxBatchSize> sampling;
    std::array<size_t, MaxBatchSize> rowIndices{};
    std::array<bool, MaxBatchSize> closeExceedsRemaining{};
    try {
        std::array<SessionDecodeInput, MaxBatchSize> rows;
        size_t rowCount = 0;
        for (size_t i = 0; i < count; ++i) {
            auto& request = *retained[i];
            if (IsTerminal(request.snapshot.status)) {
                outSteps[i] = {request.snapshot.status, std::nullopt, false};
                continue;
            }
            if (request.cancelRequested.load(std::memory_order_acquire)) {
                outSteps[i] = request.Finish(RequestStatus::Cancelled);
                continue;
            }
            closeExceedsRemaining[i] = request.PrepareThinkingClose();
            const bool suppressToolEos = request.options.toolCallGuard && request.insideToolCall &&
                !request.options.stopTokenIds.empty() &&
                (request.options.toolCallGuard->maxToolTokens == 0 ||
                 request.toolCallTokensUsed < request.options.toolCallGuard->maxToolTokens);
            sampling[i].emplace(SamplingInput{request.options.generation, request.snapshot.generatedIds,
                request.rng, request.options.forceHostSampling, request.options.legacyPrefillLogits,
                suppressToolEos ? &request.options.stopTokenIds : nullptr,
                request.options.generation.has_penalties() ? &request.tokenFrequencies : nullptr});
            const SamplingInput* nextSample =
                request.snapshot.status == RequestStatus::Finalizing || request.forcingThinkingClose ||
                closeExceedsRemaining[i] ? nullptr : &*sampling[i];
            rowIndices[rowCount] = i;
            rows[rowCount++] = {request.session.get(), request.pendingToken, nextSample, false};
        }
        if (rowCount == 0) return count;
        std::array<ExecutionResult, MaxBatchSize> results;
        const size_t resultCount = SessionState::ExecuteDecodeBatchInto(rows.data(), rowCount, results);
        if (resultCount != rowCount) {
            throw Error(ErrorCode::RuntimeFault, "Decode batch backend returned an invalid result count");
        }
        for (size_t row = 0; row < rowCount; ++row) {
            const size_t i = rowIndices[row];
            auto& request = *retained[i];
            request.pendingToken = -1;
            request.decodeBatchReady.store(false, std::memory_order_release);
            if (request.cancelRequested.load(std::memory_order_acquire)) {
                outSteps[i] = request.Finish(RequestStatus::Cancelled);
            } else if (request.snapshot.status == RequestStatus::Finalizing) {
                outSteps[i] = request.Finish(RequestStatus::Completed, {}, std::nullopt, RequestEndReason::Length);
            } else {
                outSteps[i] = request.PublishSample(std::move(results[row]), closeExceedsRemaining[i]);
            }
        }
    } catch (const Error& error) {
        for (size_t i = 0; i < count; ++i) {
            if (!IsTerminal(retained[i]->snapshot.status)) {
                outSteps[i] = retained[i]->Finish(RequestStatus::Failed, error.what(), error.Code());
            }
        }
    } catch (const std::exception& error) {
        for (size_t i = 0; i < count; ++i) {
            if (!IsTerminal(retained[i]->snapshot.status)) {
                outSteps[i] = retained[i]->Finish(RequestStatus::Failed, error.what());
            }
        }
    } catch (...) {
        for (size_t i = 0; i < count; ++i) {
            if (!IsTerminal(retained[i]->snapshot.status)) {
                outSteps[i] = retained[i]->Finish(RequestStatus::Failed, "Unknown decode batch failure");
            }
        }
    }
    return count;
}

std::vector<StepResult> RequestState::StepDecodeBatch(
    const std::vector<std::shared_ptr<RequestState>>& requests) {
    std::array<StepResult, MaxDecodeBatchSize> outSteps;
    const size_t n = StepDecodeBatchInto(requests.data(), requests.size(), outSteps);
    std::vector<StepResult> steps;
    steps.reserve(n);
    for (size_t i = 0; i < n; ++i) steps.push_back(std::move(outSteps[i]));
    return steps;
}

RequestSnapshot RequestState::Snapshot() const {
    std::lock_guard<std::mutex> lock(stepMutex);
    return snapshot;
}

RequestProgress RequestState::Progress() const {
    std::lock_guard<std::mutex> lock(stepMutex);
    RequestProgress result;
    result.status = snapshot.status;
    result.endReason = snapshot.endReason;
    result.stopTokenId = snapshot.stopTokenId;
    result.promptTokensProcessed = snapshot.promptTokensProcessed;
    result.generatedTokens = snapshot.generatedIds.size();
    result.errorCode = snapshot.errorCode;
    result.errorSize = std::min(snapshot.error.size(), result.errorText.size());
    if (result.errorSize > 0) {
        std::copy_n(snapshot.error.data(), result.errorSize, result.errorText.data());
    }
    return result;
}

std::vector<StepResult> RequestState::StepPipelinePingPongBeat(
    const std::vector<std::shared_ptr<RequestState>>& stage0Requests,
    uint32_t stage0Slot,
    PingPongBatchState& outStage0State,
    PingPongBatchState* inflightTailState,
    uint32_t tailSlot) {
    outStage0State = PingPongBatchState{};
    if (stage0Requests.size() > MaxDecodeBatchSize) {
        throw Error(ErrorCode::InvalidArgument, "PP ping-pong stage0 batch exceeds MaxDecodeBatchSize");
    }
    if (inflightTailState && inflightTailState->requests.size() > MaxDecodeBatchSize) {
        throw Error(ErrorCode::InvalidArgument, "PP ping-pong tail batch exceeds MaxDecodeBatchSize");
    }

    std::vector<std::shared_ptr<RequestState>> allRetained;
    allRetained.reserve(stage0Requests.size() + (inflightTailState ? inflightTailState->requests.size() : 0));
    for (const auto& r : stage0Requests) {
        if (!r) throw Error(ErrorCode::InvalidArgument, "PP ping-pong stage0 request is null");
        allRetained.push_back(r);
    }
    if (inflightTailState) {
        for (const auto& r : inflightTailState->requests) {
            if (!r) throw Error(ErrorCode::InvalidArgument, "PP ping-pong tail request is null");
            allRetained.push_back(r);
        }
    }
    if (allRetained.empty()) return {};

    struct ReleaseFlags {
        std::array<std::atomic<bool>*, MaxDecodeBatchSize * 2> flags{};
        size_t count = 0;
        ~ReleaseFlags() {
            for (size_t i = 0; i < count; ++i) flags[i]->store(false, std::memory_order_release);
        }
    } releaseFlags;
    for (const auto& r : allRetained) {
        bool expected = false;
        if (!r->stepInProgress.compare_exchange_strong(expected, true,
                std::memory_order_acquire, std::memory_order_relaxed)) {
            throw Error(ErrorCode::Busy, "PP ping-pong request step is already in progress");
        }
        releaseFlags.flags[releaseFlags.count++] = &r->stepInProgress;
    }

    aila::ScopedLogDeferral deferLogs;
    std::vector<RequestState*> lockOrder;
    lockOrder.reserve(allRetained.size());
    for (const auto& r : allRetained) lockOrder.push_back(r.get());
    std::sort(lockOrder.begin(), lockOrder.end());
    if (std::adjacent_find(lockOrder.begin(), lockOrder.end()) != lockOrder.end()) {
        throw Error(ErrorCode::InvalidArgument, "PP ping-pong stage0 and tail must be disjoint");
    }
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(lockOrder.size());
    for (auto* r : lockOrder) locks.emplace_back(r->stepMutex);

    outStage0State.requests = stage0Requests;
    outStage0State.preSteps.resize(stage0Requests.size());
    std::vector<SessionDecodeInput> stage0Rows;
    stage0Rows.reserve(stage0Requests.size());
    for (size_t i = 0; i < stage0Requests.size(); ++i) {
        auto& req = *stage0Requests[i];
        outStage0State.preSteps[i] = {req.snapshot.status, std::nullopt, false};
        if (IsTerminal(req.snapshot.status)) continue;
        if (req.cancelRequested.load(std::memory_order_acquire)) {
            outStage0State.preSteps[i] = req.Finish(RequestStatus::Cancelled);
            continue;
        }
        if ((req.snapshot.status != RequestStatus::Decode && req.snapshot.status != RequestStatus::Finalizing) ||
            !req.DecodeBatchReady()) {
            throw Error(ErrorCode::InvalidArgument, "PP ping-pong stage0 request is not decode-batch ready");
        }
        const bool closeEx = req.PrepareThinkingClose();
        const bool suppressEos = req.options.toolCallGuard && req.insideToolCall &&
            !req.options.stopTokenIds.empty() &&
            (req.options.toolCallGuard->maxToolTokens == 0 ||
             req.toolCallTokensUsed < req.options.toolCallGuard->maxToolTokens);
        const bool wantSamp = !(req.snapshot.status == RequestStatus::Finalizing ||
                                req.forcingThinkingClose || closeEx);
        outStage0State.activeRowIndices.push_back(i);
        outStage0State.tokenIds.push_back(req.pendingToken);
        outStage0State.closeExceedsRemaining.push_back(closeEx);
        outStage0State.suppressToolEos.push_back(suppressEos);
        outStage0State.wantSample.push_back(wantSamp);
        stage0Rows.push_back({req.session.get(), req.pendingToken, nullptr, false});
    }

    std::vector<StepResult> tailSteps;
    std::vector<SessionDecodeInput> tailRows;
    std::array<std::optional<SamplingInput>, MaxDecodeBatchSize> tailSampling;
    if (inflightTailState) {
        tailSteps = inflightTailState->preSteps;
        tailRows.reserve(inflightTailState->activeRowIndices.size());
        for (size_t r = 0; r < inflightTailState->activeRowIndices.size(); ++r) {
            const size_t idx = inflightTailState->activeRowIndices[r];
            auto& req = *inflightTailState->requests[idx];
            const SamplingInput* sampPtr = nullptr;
            if (inflightTailState->wantSample[r]) {
                tailSampling[r].emplace(SamplingInput{
                    req.options.generation, req.snapshot.generatedIds, req.rng,
                    req.options.forceHostSampling, req.options.legacyPrefillLogits,
                    inflightTailState->suppressToolEos[r] ? &req.options.stopTokenIds : nullptr,
                    req.options.generation.has_penalties() ? &req.tokenFrequencies : nullptr});
                sampPtr = &*tailSampling[r];
            }
            tailRows.push_back({req.session.get(), inflightTailState->tokenIds[r], sampPtr, false});
        }
    }

    try {
        auto tailResults = SessionState::ExecutePipelinePingPongStep(
            stage0Rows, stage0Slot, tailRows, tailSlot);

        for (size_t r = 0; r < outStage0State.activeRowIndices.size(); ++r) {
            auto& req = *outStage0State.requests[outStage0State.activeRowIndices[r]];
            req.pendingToken = -1;
            req.decodeBatchReady.store(false, std::memory_order_release);
        }

        if (inflightTailState) {
            for (size_t r = 0; r < inflightTailState->activeRowIndices.size(); ++r) {
                const size_t idx = inflightTailState->activeRowIndices[r];
                auto& req = *inflightTailState->requests[idx];
                if (req.cancelRequested.load(std::memory_order_acquire)) {
                    tailSteps[idx] = req.Finish(RequestStatus::Cancelled);
                } else if (req.snapshot.status == RequestStatus::Finalizing) {
                    tailSteps[idx] = req.Finish(RequestStatus::Completed, {}, std::nullopt, RequestEndReason::Length);
                } else {
                    tailSteps[idx] = req.PublishSample(std::move(tailResults[r]),
                                                       inflightTailState->closeExceedsRemaining[r]);
                }
            }
        }
    } catch (const Error& error) {
        for (const auto& r : allRetained) {
            if (!IsTerminal(r->snapshot.status)) {
                (void)r->Finish(RequestStatus::Failed, error.what(), error.Code());
            }
        }
        throw;
    } catch (const std::exception& error) {
        for (const auto& r : allRetained) {
            if (!IsTerminal(r->snapshot.status)) {
                (void)r->Finish(RequestStatus::Failed, error.what());
            }
        }
        throw;
    } catch (...) {
        for (const auto& r : allRetained) {
            if (!IsTerminal(r->snapshot.status)) {
                (void)r->Finish(RequestStatus::Failed, "Unknown PP ping-pong failure");
            }
        }
        throw;
    }
    return tailSteps;
}


bool RequestState::SpecWindowEligible(size_t outputSlots) const {
    std::lock_guard<std::mutex> lock(stepMutex);
    if (outputSlots < 2 || snapshot.status != RequestStatus::Decode ||
        cancelRequested.load(std::memory_order_acquire) ||
        verifiedBonus.has_value() || pendingToken < 0 ||
        !session || !session->SupportsDecodeWindow() || !session->IsSpecWindowValid()) {
        return false;
    }
    const auto& g = options.generation;
    if (g.repetition_penalty != 1.0f || g.presence_penalty != 0.0f || g.frequency_penalty != 0.0f ||
        options.forceHostSampling || options.legacyPrefillLogits || forcingThinkingClose) {
        return false;
    }
    const int effTopK = (g.top_k <= 0 || g.top_k > session->VocabSize())
        ? session->VocabSize() : g.top_k;
    const bool sampleWindowOk = !g.do_sample ||
        (effTopK > 0 && effTopK <= 64 && g.temperature > 0.0f && g.top_p > 0.0f &&
         DeviceSamplingEnabled());
    if (!sampleWindowOk) return false;
    if (static_cast<size_t>(g.max_new_tokens) <= snapshot.generatedIds.size()) return false;
    size_t maxWindowLimit = std::min<size_t>(
        static_cast<size_t>(std::max(1, session->MaxDecodeWindowWidth())),
        static_cast<size_t>(g.max_new_tokens) - snapshot.generatedIds.size());
    if (options.thinkingBudget && insideThinking &&
        (!options.thinkingBudget->closeOnce || !thinkingCloseWasForced)) {
        const size_t remThink = (options.thinkingBudget->maxTokens > thinkingTokensUsed)
            ? size_t(options.thinkingBudget->maxTokens - thinkingTokensUsed) : 0;
        if (remThink < 2) return false;
        maxWindowLimit = std::min(maxWindowLimit, remThink);
    }
    const bool suppressToolEos = options.toolCallGuard && insideToolCall && !options.stopTokenIds.empty() &&
        (options.toolCallGuard->maxToolTokens == 0 ||
         toolCallTokensUsed < options.toolCallGuard->maxToolTokens);
    if (suppressToolEos && options.toolCallGuard->maxToolTokens > 0) {
        const size_t remTool = size_t(options.toolCallGuard->maxToolTokens - toolCallTokensUsed);
        if (remTool < 2) return false;
        maxWindowLimit = std::min(maxWindowLimit, remTool);
    }
    return maxWindowLimit >= 2;
}

std::shared_ptr<void> RequestState::BeginPipelineSpecPingPong(
    const std::vector<std::shared_ptr<RequestState>>& requests) {
    if (requests.empty()) {
        throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong requires at least one request");
    }
    std::vector<SessionState*> sessions;
    sessions.reserve(requests.size());
    for (const auto& r : requests) {
        if (!r || !r->session) {
            throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong request/session is null");
        }
        sessions.push_back(r->session.get());
    }
    return SessionState::BeginPipelineSpecPingPong(sessions);
}

std::vector<StepResult> RequestState::StepPipelineSpecPingPongBeat(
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
    const std::vector<std::shared_ptr<RequestState>>& preludeDraftReqs) {
    outStage0State = SpecPingPongInflightState{};
    if (!anchor || !poolHandle) {
        throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong beat requires valid anchor and pool");
    }

    std::vector<std::shared_ptr<RequestState>> allRetained;
    if (stage0Req) allRetained.push_back(stage0Req);
    if (inflightTailState && inflightTailState->request) allRetained.push_back(inflightTailState->request);
    for (const auto& r : preludeDraftReqs) {
        if (r) allRetained.push_back(r);
    }
    if (allRetained.empty()) {
        (void)SessionState::ExecutePipelineSpecPingPongBeat(
            anchor->session.get(), poolHandle, nullptr, 0u, nullptr, 0u, {});
        return {};
    }

    // Deduplicate while preserving stepInProgress + lock order.
    std::vector<RequestState*> lockOrder;
    lockOrder.reserve(allRetained.size());
    for (const auto& r : allRetained) lockOrder.push_back(r.get());
    std::sort(lockOrder.begin(), lockOrder.end());
    lockOrder.erase(std::unique(lockOrder.begin(), lockOrder.end()), lockOrder.end());

    if (stage0Req && inflightTailState && inflightTailState->request &&
        stage0Req.get() == inflightTailState->request.get()) {
        throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong stage0 and tail must be disjoint");
    }

    struct ReleaseFlags {
        std::vector<std::atomic<bool>*> flags;
        ~ReleaseFlags() {
            for (auto* f : flags) f->store(false, std::memory_order_release);
        }
    } releaseFlags;
    releaseFlags.flags.reserve(lockOrder.size());
    for (auto* r : lockOrder) {
        bool expected = false;
        if (!r->stepInProgress.compare_exchange_strong(expected, true,
                std::memory_order_acquire, std::memory_order_relaxed)) {
            throw Error(ErrorCode::Busy, "PP spec ping-pong request step is already in progress");
        }
        releaseFlags.flags.push_back(&r->stepInProgress);
    }

    aila::ScopedLogDeferral deferLogs;
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(lockOrder.size());
    for (auto* r : lockOrder) locks.emplace_back(r->stepMutex);

    auto makeAcceptSelector = [](const RequestState& req) -> DecodeWindowSelector {
        return [&req](int tok) -> bool {
            if (req.cancelRequested.load(std::memory_order_acquire)) return false;
            if (std::find(req.options.stopTokenIds.begin(), req.options.stopTokenIds.end(), tok) !=
                req.options.stopTokenIds.end()) return false;
            if (req.options.thinkingBudget && tok == req.options.thinkingBudget->openTokenId) return false;
            if (req.options.toolCallGuard &&
                (tok == req.options.toolCallGuard->openTokenId ||
                 tok == req.options.toolCallGuard->closeTokenId)) return false;
            return true;
        };
    };

    auto computeWindowBudget = [](const RequestState& req, int& outTotalRem) -> int {
        const auto& g = req.options.generation;
        const size_t remTotal = (static_cast<size_t>(g.max_new_tokens) > req.snapshot.generatedIds.size())
            ? (static_cast<size_t>(g.max_new_tokens) - req.snapshot.generatedIds.size()) : 0;
        size_t lim = remTotal;
        if (req.options.thinkingBudget && req.insideThinking &&
            (!req.options.thinkingBudget->closeOnce || !req.thinkingCloseWasForced)) {
            const size_t remThink = (req.options.thinkingBudget->maxTokens > req.thinkingTokensUsed)
                ? size_t(req.options.thinkingBudget->maxTokens - req.thinkingTokensUsed) : 0;
            lim = std::min(lim, remThink);
        }
        const bool suppressToolEos = req.options.toolCallGuard && req.insideToolCall &&
            !req.options.stopTokenIds.empty() &&
            (req.options.toolCallGuard->maxToolTokens == 0 ||
             req.toolCallTokensUsed < req.options.toolCallGuard->maxToolTokens);
        if (suppressToolEos && req.options.toolCallGuard->maxToolTokens > 0) {
            const size_t remTool = size_t(req.options.toolCallGuard->maxToolTokens - req.toolCallTokensUsed);
            lim = std::min(lim, remTool);
        }
        outTotalRem = static_cast<int>(std::min<size_t>(lim, static_cast<size_t>(1 << 20)));
        const int maxW = std::max(1, req.session->MaxDecodeWindowWidth());
        return static_cast<int>(std::min<size_t>(lim, static_cast<size_t>(maxW)));
    };

    std::optional<SamplingInput> s0Sampling;
    SessionSpecPingPongInput s0Input{};
    const SessionSpecPingPongInput* s0Ptr = nullptr;
    if (stage0Req) {
        auto& req = *stage0Req;
        int totalRem = 0;
        const int maxEmit = computeWindowBudget(req, totalRem);
        const bool suppressToolEos = req.options.toolCallGuard && req.insideToolCall &&
            !req.options.stopTokenIds.empty() &&
            (req.options.toolCallGuard->maxToolTokens == 0 ||
             req.toolCallTokensUsed < req.options.toolCallGuard->maxToolTokens);
        if (req.options.generation.do_sample || suppressToolEos) {
            s0Sampling.emplace(SamplingInput{
                req.options.generation, req.snapshot.generatedIds, req.rng,
                req.options.forceHostSampling, req.options.legacyPrefillLogits,
                suppressToolEos ? &req.options.stopTokenIds : nullptr,
                req.options.generation.has_penalties() ? &req.tokenFrequencies : nullptr});
        }
        outStage0State.request = stage0Req;
        outStage0State.pendingToken = req.pendingToken;
        outStage0State.maxEmitTokens = maxEmit;
        outStage0State.totalRemBudget = totalRem;
        outStage0State.suppressToolEos = suppressToolEos;
        outStage0State.doSample = req.options.generation.do_sample;

        s0Input.session = req.session.get();
        s0Input.pendingToken = req.pendingToken;
        s0Input.maxEmitTokens = maxEmit;
        s0Input.acceptToken = makeAcceptSelector(req);
        s0Input.sampling = s0Sampling ? &*s0Sampling : nullptr;
        s0Ptr = &s0Input;
        (void)stage0OutputSlots;
    }

    std::optional<SamplingInput> tailSampling;
    SessionSpecPingPongInput tailInput{};
    const SessionSpecPingPongInput* tailPtr = nullptr;
    if (inflightTailState && inflightTailState->request) {
        auto& req = *inflightTailState->request;
        if (inflightTailState->doSample || inflightTailState->suppressToolEos) {
            tailSampling.emplace(SamplingInput{
                req.options.generation, req.snapshot.generatedIds, req.rng,
                req.options.forceHostSampling, req.options.legacyPrefillLogits,
                inflightTailState->suppressToolEos ? &req.options.stopTokenIds : nullptr,
                req.options.generation.has_penalties() ? &req.tokenFrequencies : nullptr});
        }
        tailInput.session = req.session.get();
        tailInput.pendingToken = inflightTailState->pendingToken;
        tailInput.maxEmitTokens = inflightTailState->maxEmitTokens;
        tailInput.acceptToken = makeAcceptSelector(req);
        tailInput.sampling = tailSampling ? &*tailSampling : nullptr;
        tailInput.draftNextIfContinuing = tailDraftNext;
        tailInput.nextMaxEmitTokens = inflightTailState->totalRemBudget;
        tailInput.nextSampling = tailSampling ? &*tailSampling : nullptr;
        tailPtr = &tailInput;
    }

    std::vector<std::optional<SamplingInput>> pdSamplings(preludeDraftReqs.size());
    std::vector<SessionSpecPingPongInput> pdInputs;
    pdInputs.reserve(preludeDraftReqs.size());
    for (size_t i = 0; i < preludeDraftReqs.size(); ++i) {
        auto& req = *preludeDraftReqs[i];
        int totalRem = 0;
        const int maxEmit = computeWindowBudget(req, totalRem);
        const bool suppressToolEos = req.options.toolCallGuard && req.insideToolCall &&
            !req.options.stopTokenIds.empty() &&
            (req.options.toolCallGuard->maxToolTokens == 0 ||
             req.toolCallTokensUsed < req.options.toolCallGuard->maxToolTokens);
        if (req.options.generation.do_sample || suppressToolEos) {
            pdSamplings[i].emplace(SamplingInput{
                req.options.generation, req.snapshot.generatedIds, req.rng,
                req.options.forceHostSampling, req.options.legacyPrefillLogits,
                suppressToolEos ? &req.options.stopTokenIds : nullptr,
                req.options.generation.has_penalties() ? &req.tokenFrequencies : nullptr});
        }
        SessionSpecPingPongInput in{};
        in.session = req.session.get();
        in.pendingToken = req.pendingToken;
        in.maxEmitTokens = maxEmit;
        in.acceptToken = makeAcceptSelector(req);
        in.sampling = pdSamplings[i] ? &*pdSamplings[i] : nullptr;
        pdInputs.push_back(std::move(in));
    }

    std::vector<StepResult> publishedSteps;
    try {
        auto tailWindow = SessionState::ExecutePipelineSpecPingPongBeat(
            anchor->session.get(), poolHandle, s0Ptr, stage0Slot, tailPtr, tailSlot, pdInputs);

        if (stage0Req) {
            stage0Req->pendingToken = -1;
            stage0Req->decodeBatchReady.store(false, std::memory_order_release);
        }

        if (inflightTailState && inflightTailState->request) {
            auto& req = *inflightTailState->request;
            if (req.cancelRequested.load(std::memory_order_acquire)) {
                publishedSteps.push_back(req.Finish(RequestStatus::Cancelled));
            } else if (tailWindow) {
                req.usedDecodeWindow = true;
                std::vector<int> tokens;
                tokens.reserve(static_cast<size_t>(1 + (tailWindow->firstTokenCached ? 1 + tailWindow->extraBonusCount : 0)));
                tokens.push_back(tailWindow->tokenId);
                if (tailWindow->firstTokenCached && tailWindow->bonusTokenId) {
                    tokens.push_back(*tailWindow->bonusTokenId);
                    for (int i = 0; i < tailWindow->extraBonusCount; ++i) {
                        tokens.push_back(tailWindow->extraBonusTokenIds[static_cast<size_t>(i)]);
                    }
                }
                const size_t maxPub = std::max<size_t>(1, tailOutputSlots);
                for (size_t k = 0; k < tokens.size(); ++k) {
                    if (k < maxPub) {
                        ExecutionResult er{tokens[k], {}};
                        StepResult sr = req.PublishSample(std::move(er), false);
                        publishedSteps.push_back(sr);
                        if (IsTerminal(sr.status)) break;
                    } else {
                        // Ring buffer filled mid-window: stash remaining verified tokens for zero-cost drain.
                        req.pendingToken = -1;
                        req.verifiedBonus = tokens[k];
                        req.verifiedExtraBonusCount = 0;
                        req.verifiedExtraBonusIdx = 0;
                        for (size_t j = k + 1; j < tokens.size() && req.verifiedExtraBonusCount < DecodeWindowResult::kMaxExtraBonus; ++j) {
                            req.verifiedExtraBonus[static_cast<size_t>(req.verifiedExtraBonusCount++)] = tokens[j];
                        }
                        req.decodeBatchReady.store(false, std::memory_order_release);
                        break;
                    }
                }
            }
        }
    } catch (const Error& error) {
        for (auto* r : lockOrder) {
            if (!IsTerminal(r->snapshot.status)) {
                (void)r->Finish(RequestStatus::Failed, error.what(), error.Code());
            }
        }
        throw;
    } catch (const std::exception& error) {
        for (auto* r : lockOrder) {
            if (!IsTerminal(r->snapshot.status)) {
                (void)r->Finish(RequestStatus::Failed, error.what());
            }
        }
        throw;
    } catch (...) {
        for (auto* r : lockOrder) {
            if (!IsTerminal(r->snapshot.status)) {
                (void)r->Finish(RequestStatus::Failed, "Unknown PP spec ping-pong failure");
            }
        }
        throw;
    }
    return publishedSteps;
}

std::vector<std::vector<StepResult>> RequestState::StepPipelineSpecBatchVerify(
    const std::shared_ptr<RequestState>& anchor,
    void* poolHandle,
    const std::vector<std::shared_ptr<RequestState>>& requests,
    const std::vector<size_t>& outputSlots,
    const std::vector<bool>& draftNextFlags,
    uint32_t slot) {
    const size_t count = requests.size();
    if (!anchor || !poolHandle || count < 2 || outputSlots.size() != count || draftNextFlags.size() != count) {
        throw Error(ErrorCode::InvalidArgument, "PP spec batch verify requires valid anchor, pool and >=2 requests");
    }
    std::vector<RequestState*> lockOrder;
    lockOrder.reserve(count);
    for (const auto& r : requests) lockOrder.push_back(r.get());
    std::sort(lockOrder.begin(), lockOrder.end());
    lockOrder.erase(std::unique(lockOrder.begin(), lockOrder.end()), lockOrder.end());
    if (lockOrder.size() != count) {
        throw Error(ErrorCode::InvalidArgument, "PP spec batch verify requests must be distinct");
    }

    struct ReleaseFlags {
        std::vector<std::atomic<bool>*> flags;
        ~ReleaseFlags() {
            for (auto* f : flags) f->store(false, std::memory_order_release);
        }
    } releaseFlags;
    releaseFlags.flags.reserve(count);
    for (auto* r : lockOrder) {
        bool expected = false;
        if (!r->stepInProgress.compare_exchange_strong(expected, true,
                std::memory_order_acquire, std::memory_order_relaxed)) {
            throw Error(ErrorCode::Busy, "PP spec batch verify request step is already in progress");
        }
        releaseFlags.flags.push_back(&r->stepInProgress);
    }

    aila::ScopedLogDeferral deferLogs;
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(count);
    for (auto* r : lockOrder) locks.emplace_back(r->stepMutex);

    auto makeAcceptSelector = [](const RequestState& req) -> DecodeWindowSelector {
        return [&req](int tok) -> bool {
            if (req.cancelRequested.load(std::memory_order_acquire)) return false;
            if (std::find(req.options.stopTokenIds.begin(), req.options.stopTokenIds.end(), tok) !=
                req.options.stopTokenIds.end()) return false;
            if (req.options.thinkingBudget && tok == req.options.thinkingBudget->openTokenId) return false;
            if (req.options.toolCallGuard &&
                (tok == req.options.toolCallGuard->openTokenId ||
                 tok == req.options.toolCallGuard->closeTokenId)) return false;
            return true;
        };
    };

    std::vector<std::optional<SamplingInput>> samplings(count);
    std::vector<SessionSpecPingPongInput> inputs(count);
    for (size_t i = 0; i < count; ++i) {
        auto& req = *requests[i];
        const auto& g = req.options.generation;
        const size_t remTotal = (static_cast<size_t>(g.max_new_tokens) > req.snapshot.generatedIds.size())
            ? (static_cast<size_t>(g.max_new_tokens) - req.snapshot.generatedIds.size()) : 0;
        size_t lim = remTotal;
        if (req.options.thinkingBudget && req.insideThinking &&
            (!req.options.thinkingBudget->closeOnce || !req.thinkingCloseWasForced)) {
            const size_t remThink = (req.options.thinkingBudget->maxTokens > req.thinkingTokensUsed)
                ? size_t(req.options.thinkingBudget->maxTokens - req.thinkingTokensUsed) : 0;
            lim = std::min(lim, remThink);
        }
        const bool suppressToolEos = req.options.toolCallGuard && req.insideToolCall &&
            !req.options.stopTokenIds.empty() &&
            (req.options.toolCallGuard->maxToolTokens == 0 ||
             req.toolCallTokensUsed < req.options.toolCallGuard->maxToolTokens);
        if (suppressToolEos && req.options.toolCallGuard->maxToolTokens > 0) {
            const size_t remTool = size_t(req.options.toolCallGuard->maxToolTokens - req.toolCallTokensUsed);
            lim = std::min(lim, remTool);
        }
        const int totalRem = static_cast<int>(std::min<size_t>(lim, static_cast<size_t>(1 << 20)));
        const int maxW = std::max(1, req.session->MaxDecodeWindowWidth());
        const int maxEmit = static_cast<int>(std::min<size_t>(lim, static_cast<size_t>(maxW)));
        if (g.do_sample || suppressToolEos) {
            samplings[i].emplace(SamplingInput{
                g, req.snapshot.generatedIds, req.rng,
                req.options.forceHostSampling, req.options.legacyPrefillLogits,
                suppressToolEos ? &req.options.stopTokenIds : nullptr,
                g.has_penalties() ? &req.tokenFrequencies : nullptr});
        }
        inputs[i].session = req.session.get();
        inputs[i].pendingToken = req.pendingToken;
        inputs[i].maxEmitTokens = maxEmit;
        inputs[i].acceptToken = makeAcceptSelector(req);
        inputs[i].sampling = samplings[i] ? &*samplings[i] : nullptr;
        inputs[i].draftNextIfContinuing = draftNextFlags[i];
        inputs[i].nextMaxEmitTokens = totalRem;
        inputs[i].nextSampling = samplings[i] ? &*samplings[i] : nullptr;
    }

    std::vector<std::vector<StepResult>> published(count);
    try {
        const auto windows = SessionState::ExecutePipelineSpecBatchVerify(
            anchor->session.get(), poolHandle, inputs, slot);
        for (size_t i = 0; i < count; ++i) {
            auto& req = *requests[i];
            req.pendingToken = -1;
            req.decodeBatchReady.store(false, std::memory_order_release);
            if (req.cancelRequested.load(std::memory_order_acquire)) {
                published[i].push_back(req.Finish(RequestStatus::Cancelled));
            } else if (i < windows.size() && windows[i]) {
                req.usedDecodeWindow = true;
                const auto& w = *windows[i];
                std::vector<int> tokens;
                tokens.reserve(static_cast<size_t>(1 + (w.firstTokenCached ? 1 + w.extraBonusCount : 0)));
                tokens.push_back(w.tokenId);
                if (w.firstTokenCached && w.bonusTokenId) {
                    tokens.push_back(*w.bonusTokenId);
                    for (int j = 0; j < w.extraBonusCount; ++j) {
                        tokens.push_back(w.extraBonusTokenIds[static_cast<size_t>(j)]);
                    }
                }
                const size_t maxPub = std::max<size_t>(1, outputSlots[i]);
                for (size_t k = 0; k < tokens.size(); ++k) {
                    if (k < maxPub) {
                        ExecutionResult er{tokens[k], {}};
                        StepResult sr = req.PublishSample(std::move(er), false);
                        published[i].push_back(sr);
                        if (IsTerminal(sr.status)) break;
                    } else {
                        req.pendingToken = -1;
                        req.verifiedBonus = tokens[k];
                        req.verifiedExtraBonusCount = 0;
                        req.verifiedExtraBonusIdx = 0;
                        for (size_t j = k + 1; j < tokens.size() && req.verifiedExtraBonusCount < DecodeWindowResult::kMaxExtraBonus; ++j) {
                            req.verifiedExtraBonus[static_cast<size_t>(req.verifiedExtraBonusCount++)] = tokens[j];
                        }
                        req.decodeBatchReady.store(false, std::memory_order_release);
                        break;
                    }
                }
            }
        }
    } catch (const Error& error) {
        for (auto* r : lockOrder) {
            if (!IsTerminal(r->snapshot.status)) (void)r->Finish(RequestStatus::Failed, error.what(), error.Code());
        }
        throw;
    } catch (const std::exception& error) {
        for (auto* r : lockOrder) {
            if (!IsTerminal(r->snapshot.status)) (void)r->Finish(RequestStatus::Failed, error.what());
        }
        throw;
    } catch (...) {
        for (auto* r : lockOrder) {
            if (!IsTerminal(r->snapshot.status)) (void)r->Finish(RequestStatus::Failed, "Unknown PP spec batch verify failure");
        }
        throw;
    }
    return published;
}

std::vector<std::vector<StepResult>> RequestState::StepPipelineSpecBatchPairBeat(
    const std::shared_ptr<RequestState>& anchor,
    void* poolHandle,
    const std::vector<std::shared_ptr<RequestState>>& stage0Reqs,
    uint32_t stage0Slot,
    std::vector<SpecPingPongInflightState>& outStage0States,
    const std::vector<SpecPingPongInflightState>* inflightTailStates,
    const std::vector<size_t>& tailOutputSlots,
    uint32_t tailSlot,
    const std::vector<bool>& tailDraftNext,
    const std::vector<std::shared_ptr<RequestState>>& preludeDraftReqs) {
    if (!anchor || !poolHandle) {
        throw Error(ErrorCode::InvalidArgument, "PP spec batch pair beat requires valid anchor and pool");
    }
    const size_t ct = inflightTailStates ? inflightTailStates->size() : 0u;
    if (ct > 0 && (tailOutputSlots.size() != ct || tailDraftNext.size() != ct)) {
        throw Error(ErrorCode::InvalidArgument, "PP spec batch pair beat tail vector mismatch");
    }

    std::vector<RequestState*> lockOrder;
    lockOrder.reserve(stage0Reqs.size() + ct + preludeDraftReqs.size());
    for (const auto& r : stage0Reqs) if (r) lockOrder.push_back(r.get());
    if (inflightTailStates) {
        for (const auto& st : *inflightTailStates) if (st.request) lockOrder.push_back(st.request.get());
    }
    for (const auto& r : preludeDraftReqs) if (r) lockOrder.push_back(r.get());
    std::sort(lockOrder.begin(), lockOrder.end());
    lockOrder.erase(std::unique(lockOrder.begin(), lockOrder.end()), lockOrder.end());

    struct ReleaseFlags {
        std::vector<std::atomic<bool>*> flags;
        ~ReleaseFlags() {
            for (auto* f : flags) f->store(false, std::memory_order_release);
        }
    } releaseFlags;
    releaseFlags.flags.reserve(lockOrder.size());
    for (auto* r : lockOrder) {
        bool expected = false;
        if (!r->stepInProgress.compare_exchange_strong(expected, true,
                std::memory_order_acquire, std::memory_order_relaxed)) {
            throw Error(ErrorCode::Busy, "PP spec batch pair request step is already in progress");
        }
        releaseFlags.flags.push_back(&r->stepInProgress);
    }

    aila::ScopedLogDeferral deferLogs;
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(lockOrder.size());
    for (auto* r : lockOrder) locks.emplace_back(r->stepMutex);

    auto makeAcceptSelector = [](const RequestState& req) -> DecodeWindowSelector {
        return [&req](int tok) -> bool {
            if (req.cancelRequested.load(std::memory_order_acquire)) return false;
            if (std::find(req.options.stopTokenIds.begin(), req.options.stopTokenIds.end(), tok) !=
                req.options.stopTokenIds.end()) return false;
            if (req.options.thinkingBudget && tok == req.options.thinkingBudget->openTokenId) return false;
            if (req.options.toolCallGuard &&
                (tok == req.options.toolCallGuard->openTokenId ||
                 tok == req.options.toolCallGuard->closeTokenId)) return false;
            return true;
        };
    };

    auto computeWindowBudget = [](const RequestState& req, int& outTotalRem) -> int {
        const auto& g = req.options.generation;
        const size_t remTotal = (static_cast<size_t>(g.max_new_tokens) > req.snapshot.generatedIds.size())
            ? (static_cast<size_t>(g.max_new_tokens) - req.snapshot.generatedIds.size()) : 0;
        size_t lim = remTotal;
        if (req.options.thinkingBudget && req.insideThinking &&
            (!req.options.thinkingBudget->closeOnce || !req.thinkingCloseWasForced)) {
            const size_t remThink = (req.options.thinkingBudget->maxTokens > req.thinkingTokensUsed)
                ? size_t(req.options.thinkingBudget->maxTokens - req.thinkingTokensUsed) : 0;
            lim = std::min(lim, remThink);
        }
        const bool suppressToolEos = req.options.toolCallGuard && req.insideToolCall &&
            !req.options.stopTokenIds.empty() &&
            (req.options.toolCallGuard->maxToolTokens == 0 ||
             req.toolCallTokensUsed < req.options.toolCallGuard->maxToolTokens);
        if (suppressToolEos && req.options.toolCallGuard->maxToolTokens > 0) {
            const size_t remTool = size_t(req.options.toolCallGuard->maxToolTokens - req.toolCallTokensUsed);
            lim = std::min(lim, remTool);
        }
        outTotalRem = static_cast<int>(std::min<size_t>(lim, static_cast<size_t>(1 << 20)));
        const int maxW = std::max(1, req.session->MaxDecodeWindowWidth());
        return static_cast<int>(std::min<size_t>(lim, static_cast<size_t>(maxW)));
    };

    outStage0States.assign(stage0Reqs.size(), SpecPingPongInflightState{});
    std::vector<std::optional<SamplingInput>> s0Samplings(stage0Reqs.size());
    std::vector<SessionSpecPingPongInput> s0Inputs(stage0Reqs.size());
    for (size_t i = 0; i < stage0Reqs.size(); ++i) {
        auto& req = *stage0Reqs[i];
        int totalRem = 0;
        const int maxEmit = computeWindowBudget(req, totalRem);
        const bool suppressToolEos = req.options.toolCallGuard && req.insideToolCall &&
            !req.options.stopTokenIds.empty() &&
            (req.options.toolCallGuard->maxToolTokens == 0 ||
             req.toolCallTokensUsed < req.options.toolCallGuard->maxToolTokens);
        if (req.options.generation.do_sample || suppressToolEos) {
            s0Samplings[i].emplace(SamplingInput{
                req.options.generation, req.snapshot.generatedIds, req.rng,
                req.options.forceHostSampling, req.options.legacyPrefillLogits,
                suppressToolEos ? &req.options.stopTokenIds : nullptr});
        }
        outStage0States[i].request = stage0Reqs[i];
        outStage0States[i].pendingToken = req.pendingToken;
        outStage0States[i].maxEmitTokens = maxEmit;
        outStage0States[i].totalRemBudget = totalRem;
        outStage0States[i].suppressToolEos = suppressToolEos;
        outStage0States[i].doSample = req.options.generation.do_sample;

        s0Inputs[i].session = req.session.get();
        s0Inputs[i].pendingToken = req.pendingToken;
        s0Inputs[i].maxEmitTokens = maxEmit;
        s0Inputs[i].acceptToken = makeAcceptSelector(req);
        s0Inputs[i].sampling = s0Samplings[i] ? &*s0Samplings[i] : nullptr;
    }

    std::vector<std::optional<SamplingInput>> tailSamplings(ct);
    std::vector<SessionSpecPingPongInput> tailInputs(ct);
    for (size_t i = 0; i < ct; ++i) {
        const auto& st = (*inflightTailStates)[i];
        auto& req = *st.request;
        if (st.doSample || st.suppressToolEos) {
            tailSamplings[i].emplace(SamplingInput{
                req.options.generation, req.snapshot.generatedIds, req.rng,
                req.options.forceHostSampling, req.options.legacyPrefillLogits,
                st.suppressToolEos ? &req.options.stopTokenIds : nullptr});
        }
        tailInputs[i].session = req.session.get();
        tailInputs[i].pendingToken = st.pendingToken;
        tailInputs[i].maxEmitTokens = st.maxEmitTokens;
        tailInputs[i].acceptToken = makeAcceptSelector(req);
        tailInputs[i].sampling = tailSamplings[i] ? &*tailSamplings[i] : nullptr;
        tailInputs[i].draftNextIfContinuing = tailDraftNext[i];
        tailInputs[i].nextMaxEmitTokens = st.totalRemBudget;
        tailInputs[i].nextSampling = tailInputs[i].sampling;
    }

    std::vector<std::optional<SamplingInput>> pdSamplings(preludeDraftReqs.size());
    std::vector<SessionSpecPingPongInput> pdInputs(preludeDraftReqs.size());
    for (size_t i = 0; i < preludeDraftReqs.size(); ++i) {
        auto& req = *preludeDraftReqs[i];
        int totalRem = 0;
        const int maxEmit = computeWindowBudget(req, totalRem);
        const bool suppressToolEos = req.options.toolCallGuard && req.insideToolCall &&
            !req.options.stopTokenIds.empty() &&
            (req.options.toolCallGuard->maxToolTokens == 0 ||
             req.toolCallTokensUsed < req.options.toolCallGuard->maxToolTokens);
        if (req.options.generation.do_sample || suppressToolEos) {
            pdSamplings[i].emplace(SamplingInput{
                req.options.generation, req.snapshot.generatedIds, req.rng,
                req.options.forceHostSampling, req.options.legacyPrefillLogits,
                suppressToolEos ? &req.options.stopTokenIds : nullptr});
        }
        pdInputs[i].session = req.session.get();
        pdInputs[i].pendingToken = req.pendingToken;
        pdInputs[i].maxEmitTokens = maxEmit;
        pdInputs[i].acceptToken = makeAcceptSelector(req);
        pdInputs[i].sampling = pdSamplings[i] ? &*pdSamplings[i] : nullptr;
    }

    std::vector<std::vector<StepResult>> published(ct);
    try {
        const auto windows = SessionState::ExecutePipelineSpecBatchPairBeat(
            anchor->session.get(), poolHandle, s0Inputs, stage0Slot, tailInputs, tailSlot, pdInputs);

        for (const auto& r : stage0Reqs) {
            r->pendingToken = -1;
            r->decodeBatchReady.store(false, std::memory_order_release);
        }
        for (size_t i = 0; i < ct; ++i) {
            auto& req = *(*inflightTailStates)[i].request;
            if (req.cancelRequested.load(std::memory_order_acquire)) {
                published[i].push_back(req.Finish(RequestStatus::Cancelled));
                continue;
            }
            if (i >= windows.size() || !windows[i]) continue;
            const auto& win = *windows[i];
            req.usedDecodeWindow = true;
            std::vector<int> tokens;
            tokens.reserve(static_cast<size_t>(1 + (win.firstTokenCached ? 1 + win.extraBonusCount : 0)));
            tokens.push_back(win.tokenId);
            if (win.firstTokenCached && win.bonusTokenId) {
                tokens.push_back(*win.bonusTokenId);
                for (int j = 0; j < win.extraBonusCount; ++j) {
                    tokens.push_back(win.extraBonusTokenIds[static_cast<size_t>(j)]);
                }
            }
            const size_t maxPub = std::max<size_t>(1, tailOutputSlots[i]);
            for (size_t k = 0; k < tokens.size(); ++k) {
                if (k < maxPub) {
                    ExecutionResult er{tokens[k], {}};
                    StepResult sr = req.PublishSample(std::move(er), false);
                    published[i].push_back(sr);
                    if (IsTerminal(sr.status)) break;
                } else {
                    req.pendingToken = -1;
                    req.verifiedBonus = tokens[k];
                    req.verifiedExtraBonusCount = 0;
                    req.verifiedExtraBonusIdx = 0;
                    for (size_t j = k + 1; j < tokens.size() && req.verifiedExtraBonusCount < DecodeWindowResult::kMaxExtraBonus; ++j) {
                        req.verifiedExtraBonus[static_cast<size_t>(req.verifiedExtraBonusCount++)] = tokens[j];
                    }
                    req.decodeBatchReady.store(false, std::memory_order_release);
                    break;
                }
            }
        }
    } catch (const Error& error) {
        for (auto* r : lockOrder) {
            if (!IsTerminal(r->snapshot.status)) {
                (void)r->Finish(RequestStatus::Failed, error.what(), error.Code());
            }
        }
        throw;
    } catch (const std::exception& error) {
        for (auto* r : lockOrder) {
            if (!IsTerminal(r->snapshot.status)) {
                (void)r->Finish(RequestStatus::Failed, error.what());
            }
        }
        throw;
    } catch (...) {
        for (auto* r : lockOrder) {
            if (!IsTerminal(r->snapshot.status)) {
                (void)r->Finish(RequestStatus::Failed, "Unknown PP spec batch pair failure");
            }
        }
        throw;
    }
    return published;
}

} // namespace aila::inference
