#include "inference/Session.hpp"
#include "base/VisionLimits.hpp"
#include "base/Profiling.hpp"

#include <algorithm>
#include <functional>
#include <utility>

namespace aila::inference {
namespace {

int CheckedContextLength(const SessionBackend& backend, int capacity) {
    const int length = backend.ContextLength();
    if (length < 0 || length > capacity) {
        throw Error(ErrorCode::RuntimeFault,
                    "Session backend reported an invalid context length");
    }
    return length;
}

void ValidateTokens(const std::vector<int>& tokenIds, int vocabSize) {
    if (tokenIds.empty()) {
        throw Error(ErrorCode::InvalidArgument, "Token input must not be empty");
    }
    for (const int tokenId : tokenIds) {
        if (tokenId < 0 || tokenId >= vocabSize) {
            throw Error(ErrorCode::InvalidArgument,
                        "Input token ID is outside the model vocabulary");
        }
    }
}

} // namespace

std::vector<ExecutionResult> SessionBackend::ForwardDecodeBatch(
    const std::vector<BackendDecodeInput>& rows) {
    if (rows.size() == 1 && rows[0].backend == this) {
        return {Forward({rows[0].tokenId}, rows[0].sampling, rows[0].captureLogits)};
    }
    throw Error(ErrorCode::UnsupportedModel, "Session backend does not support decode batching");
}

VisionEncodeResult SessionBackend::EncodeVisionImages(const std::vector<std::string>&) {
    throw Error(ErrorCode::UnsupportedModel, "Session backend does not support vision inputs");
}

VisionEncodeResult SessionBackend::EncodeVisionImageBytes(const std::vector<std::vector<uint8_t>>&) {
    throw Error(ErrorCode::UnsupportedModel, "Session backend does not support vision inputs");
}

void SessionBackend::ApplyVisionPrompt(const std::vector<int>&) {
    throw Error(ErrorCode::UnsupportedModel, "Session backend does not support vision inputs");
}

SessionState::SessionState(std::unique_ptr<SessionBackend> backend)
    : backend(std::move(backend)),
      capacity(this->backend ? this->backend->Capacity() : 0),
      vocabSize(this->backend ? this->backend->VocabSize() : 0),
      cacheBytes(this->backend ? this->backend->CacheBytes() : 0) {
    if (!this->backend) {
        throw Error(ErrorCode::InvalidArgument, "Session backend must not be null");
    }
    if (capacity <= 0 || vocabSize <= 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "Session capacity and vocabulary size must be positive");
    }
    CheckedContextLength(*this->backend, capacity);
}

int SessionState::ContextLength() const {
    std::lock_guard<std::mutex> lock(operationMutex);
    return CheckedContextLength(*backend, capacity);
}

void SessionState::Acquire() {
    bool expected = false;
    if (!busy.compare_exchange_strong(expected, true,
                                      std::memory_order_acquire,
                                      std::memory_order_relaxed)) {
        throw Error(ErrorCode::Busy, "Session already has an active operation or request");
    }
    backend->OnLeaseAcquired();
}

void SessionState::Release() noexcept {
    backend->OnLeaseReleased();
    busy.store(false, std::memory_order_release);
}

void SessionState::Reset() {
    aila::ScopedLogDeferral deferLogs;
    Acquire();
    try {
        std::lock_guard<std::mutex> lock(operationMutex);
        backend->Reset();
        if (CheckedContextLength(*backend, capacity) != 0) {
            throw Error(ErrorCode::RuntimeFault, "Session backend did not reset its context");
        }
    } catch (...) {
        Release();
        throw;
    }
    Release();
}

int SessionState::Truncate(int length) {
    aila::ScopedLogDeferral deferLogs;
    Acquire();
    int restoredLength = 0;
    try {
        std::lock_guard<std::mutex> lock(operationMutex);
        const int currentLength = CheckedContextLength(*backend, capacity);
        if (length < 0 || length > currentLength) {
            throw Error(ErrorCode::InvalidArgument,
                        "Truncate length must be between zero and the current context length");
        }
        restoredLength = backend->Truncate(length);
        if (restoredLength < 0 || restoredLength > length ||
            CheckedContextLength(*backend, capacity) != restoredLength) {
            throw Error(ErrorCode::RuntimeFault,
                        "Session backend reported an invalid restored context length");
        }
    } catch (...) {
        Release();
        throw;
    }
    Release();
    return restoredLength;
}

VisionEncodeResult SessionState::EncodeVisionImages(const std::vector<std::string>& imagePaths) {
    aila::ScopedLogDeferral deferLogs;
    Acquire();
    try {
        std::lock_guard<std::mutex> lock(operationMutex);
        if (imagePaths.empty() || imagePaths.size() > aila::vision::kMaxVisionImages) {
            throw Error(ErrorCode::InvalidArgument,
                        "Vision encoding requires between 1 and " +
                        std::to_string(aila::vision::kMaxVisionImages) + " image paths");
        }
        auto result = backend->EncodeVisionImages(imagePaths);
        Release();
        return result;
    } catch (...) {
        Release();
        throw;
    }
}

VisionEncodeResult SessionState::EncodeVisionImageBytes(const std::vector<std::vector<uint8_t>>& imageBytes) {
    aila::ScopedLogDeferral deferLogs;
    Acquire();
    try {
        std::lock_guard<std::mutex> lock(operationMutex);
        if (imageBytes.empty() || imageBytes.size() > aila::vision::kMaxVisionImages) {
            throw Error(ErrorCode::InvalidArgument,
                        "Vision encoding requires between 1 and " +
                        std::to_string(aila::vision::kMaxVisionImages) + " inline image payloads");
        }
        for (const auto& payload : imageBytes) {
            if (payload.empty()) {
                throw Error(ErrorCode::InvalidArgument,
                            "Inline vision image payload must not be empty");
            }
        }
        auto result = backend->EncodeVisionImageBytes(imageBytes);
        Release();
        return result;
    } catch (...) {
        Release();
        throw;
    }
}

SessionState::StateSnapshotMeta SessionState::DescribeStateSnapshot() const {
    std::lock_guard<std::mutex> lock(operationMutex);
    return backend->DescribeStateSnapshot();
}

size_t SessionState::EstimateStateTransferBytes() const {
    std::lock_guard<std::mutex> lock(operationMutex);
    return backend->EstimateStateTransferBytes();
}

size_t SessionState::ExportState(void* dst, size_t capacity, StateSnapshotMeta* outMeta) {
    aila::ScopedLogDeferral deferLogs;
    Acquire();
    try {
        std::lock_guard<std::mutex> lock(operationMutex);
        if (!dst || capacity == 0) {
            throw Error(ErrorCode::InvalidArgument, "ExportState destination buffer must be non-empty");
        }
        const size_t written = outMeta
            ? backend->ExportStateWithMeta(dst, capacity, outMeta)
            : backend->ExportState(dst, capacity);
        Release();
        return written;
    } catch (...) {
        Release();
        throw;
    }
}

size_t SessionState::ExportStateToFile(const std::string& filePath, StateSnapshotMeta* outMeta) {
    aila::ScopedLogDeferral deferLogs;
    Acquire();
    try {
        std::lock_guard<std::mutex> lock(operationMutex);
        if (!aila::state::IsValidTransferFilePath(filePath)) {
            throw Error(ErrorCode::InvalidArgument, "ExportStateToFile path is invalid");
        }
        const size_t written = backend->ExportStateToFile(filePath, outMeta);
        Release();
        return written;
    } catch (...) {
        Release();
        throw;
    }
}

void SessionState::ImportState(const void* src, size_t size) {
    aila::ScopedLogDeferral deferLogs;
    Acquire();
    try {
        std::lock_guard<std::mutex> lock(operationMutex);
        if (!src || size == 0) {
            throw Error(ErrorCode::InvalidArgument, "ImportState source buffer must be non-empty");
        }
        backend->ImportState(src, size);
        (void)CheckedContextLength(*backend, capacity);
        Release();
    } catch (...) {
        Release();
        throw;
    }
}

void SessionState::ImportStateFromFile(const std::string& filePath) {
    aila::ScopedLogDeferral deferLogs;
    Acquire();
    try {
        std::lock_guard<std::mutex> lock(operationMutex);
        if (!aila::state::IsValidTransferFilePath(filePath)) {
            throw Error(ErrorCode::InvalidArgument, "ImportStateFromFile path is invalid");
        }
        backend->ImportStateFromFile(filePath);
        (void)CheckedContextLength(*backend, capacity);
        Release();
    } catch (...) {
        Release();
        throw;
    }
}

void SessionState::ApplyVisionPrompt(const std::vector<int>& promptIds) {
    aila::ScopedLogDeferral deferLogs;
    Acquire();
    try {
        std::lock_guard<std::mutex> lock(operationMutex);
        ValidateTokens(promptIds, vocabSize);
        const int currentLength = CheckedContextLength(*backend, capacity);
        if (static_cast<size_t>(currentLength) > promptIds.size()) {
            throw Error(ErrorCode::InvalidArgument,
                        "Cached session context exceeds vision prompt length");
        }
        if (promptIds.size() > static_cast<size_t>(capacity)) {
            throw Error(ErrorCode::ContextOverflow,
                        "Vision prompt exceeds the session context capacity");
        }
        backend->ApplyVisionPrompt(promptIds);
        Release();
    } catch (...) {
        Release();
        throw;
    }
}

std::vector<float> SessionState::ForwardLogits(const std::vector<int>& tokenIds) {
    aila::ScopedLogDeferral deferLogs;
    Acquire();
    try {
        auto result = Execute(tokenIds, nullptr, true);
        Release();
        return std::move(result.logits);
    } catch (...) {
        Release();
        throw;
    }
}

ExecutionResult SessionState::Execute(const std::vector<int>& tokenIds,
                                      const SamplingInput* sampling,
                                      bool captureLogits,
                                      int prefillRemaining,
                                      const int* nextTokens, int nextCount) {
    std::lock_guard<std::mutex> lock(operationMutex);
    ValidateTokens(tokenIds, vocabSize);
    const int currentLength = CheckedContextLength(*backend, capacity);
    const size_t available = static_cast<size_t>(capacity - currentLength);
    if (tokenIds.size() > available) {
        throw Error(ErrorCode::ContextOverflow, "Token input exceeds the session context capacity");
    }

    // Only a real prompt chunk carries phase information; decode and the
    // final pending-token flush keep the unspecified default.
    auto result = prefillRemaining >= 0
        ? backend->ForwardPrefill(tokenIds, sampling, captureLogits, prefillRemaining, nextTokens, nextCount)
        : backend->Forward(tokenIds, sampling, captureLogits);
    const size_t consumed = (result.processedTokens > 0 && result.processedTokens < tokenIds.size())
        ? result.processedTokens : tokenIds.size();
    const int expectedLength = currentLength + static_cast<int>(consumed);
    if (CheckedContextLength(*backend, capacity) != expectedLength) {
        throw Error(ErrorCode::RuntimeFault,
                    "Session backend did not consume the complete input token sequence");
    }
    if (consumed == tokenIds.size() && sampling && (result.tokenId < 0 || result.tokenId >= vocabSize)) {
        throw Error(ErrorCode::RuntimeFault,
                    "Session backend sampled a token outside the model vocabulary");
    }
    if (captureLogits && result.logits.size() != static_cast<size_t>(vocabSize)) {
        throw Error(ErrorCode::RuntimeFault,
                    "Session backend returned an invalid logits vector size");
    }
    return result;
}

std::optional<DecodeWindowResult> SessionState::ExecuteWindow(
    int pendingToken, const DecodeWindowSelector& acceptFirst, int maxWidth,
    const SamplingInput* sampling) {
    std::lock_guard<std::mutex> lock(operationMutex);
    const int before = CheckedContextLength(*backend, capacity);
    if (pendingToken < 0 || pendingToken >= vocabSize)
        throw Error(ErrorCode::InvalidArgument, "Invalid pending token for decode window");
    if (capacity - before < 2) return std::nullopt;
    auto result = backend->ForwardWindow(pendingToken, acceptFirst, maxWidth, sampling);
    const int after = CheckedContextLength(*backend, capacity);
    if (!result) {
        if (after != before) throw Error(ErrorCode::RuntimeFault, "Declined decode window changed cache");
        return result;
    }
    const auto& r = *result;
    bool extraOk = (r.extraBonusCount >= 0 && r.extraBonusCount <= DecodeWindowResult::kMaxExtraBonus) &&
                   (r.extraBonusCount == 0 || r.bonusTokenId.has_value());
    for (int i = 0; i < r.extraBonusCount && extraOk; ++i) {
        if (r.extraBonusTokenIds[i] < 0 || r.extraBonusTokenIds[i] >= vocabSize) extraOk = false;
    }
    const int expectedConsumed = (r.firstTokenCached ? 2 : 1) + r.extraBonusCount;
    if (!extraOk || r.tokenId < 0 || r.tokenId >= vocabSize ||
        (r.bonusTokenId && (*r.bonusTokenId < 0 || *r.bonusTokenId >= vocabSize)) ||
        r.consumedInputs != expectedConsumed ||
        r.firstTokenCached != r.bonusTokenId.has_value() ||
        r.cacheLength != after || after != before + r.consumedInputs)
        throw Error(ErrorCode::RuntimeFault, "Invalid decode window prefix commit");
    return result;
}


size_t SessionState::ExecuteDecodeBatchInto(
    const SessionDecodeInput* rows,
    size_t count,
    std::array<ExecutionResult, MaxDecodeBatchSize>& outResults) {
    if (!rows || count == 0 || count > MaxDecodeBatchSize) {
        throw Error(ErrorCode::InvalidArgument, "Decode batch must contain between one and four rows");
    }
    std::array<SessionState*, MaxDecodeBatchSize> ordered{};
    for (size_t i = 0; i < count; ++i) {
        if (!rows[i].session) throw Error(ErrorCode::InvalidArgument, "Decode batch session must not be null");
        ordered[i] = rows[i].session;
    }
    for (size_t i = 1; i < count; ++i) {
        SessionState* cur = ordered[i];
        size_t j = i;
        while (j > 0 && std::less<SessionState*>{}(cur, ordered[j - 1])) {
            ordered[j] = ordered[j - 1];
            --j;
        }
        ordered[j] = cur;
    }
    for (size_t i = 1; i < count; ++i) {
        if (ordered[i] == ordered[i - 1]) {
            throw Error(ErrorCode::InvalidArgument, "Decode batch contains a duplicate session");
        }
    }
    if (count == 1) {
        thread_local std::vector<int> singleToken(1);
        singleToken[0] = rows[0].tokenId;
        outResults[0] = rows[0].session->Execute(singleToken, rows[0].sampling, rows[0].captureLogits);
        return 1;
    }
    const void* key = rows[0].session->DecodeBatchKey();
    if (!key) throw Error(ErrorCode::UnsupportedModel, "Session backend does not support decode batching");
    for (size_t i = 1; i < count; ++i) {
        if (rows[i].session->DecodeBatchKey() != key) {
            throw Error(ErrorCode::InvalidArgument, "Decode batch sessions must share the same loaded model and adapter");
        }
    }

    // Stable lock ordering on the stack (no heap allocations).
    std::array<std::unique_lock<std::mutex>, MaxDecodeBatchSize> locks;
    for (size_t i = 0; i < count; ++i) {
        locks[i] = std::unique_lock<std::mutex>(ordered[i]->operationMutex);
    }
    std::array<int, MaxDecodeBatchSize> positions{};
    thread_local std::vector<BackendDecodeInput> inputs;
    inputs.clear();
    struct InputsClearGuard {
        std::vector<BackendDecodeInput>& v;
        ~InputsClearGuard() { v.clear(); }
    } clearGuard{inputs};
    for (size_t i = 0; i < count; ++i) {
        auto& session = *rows[i].session;
        if (rows[i].tokenId < 0 || rows[i].tokenId >= session.vocabSize) {
            throw Error(ErrorCode::InvalidArgument, "Decode batch token ID is outside the model vocabulary");
        }
        const int position = CheckedContextLength(*session.backend, session.capacity);
        if (position == session.capacity) {
            throw Error(ErrorCode::ContextOverflow, "Decode batch token exceeds the session context capacity");
        }
        positions[i] = position;
        inputs.push_back({session.backend.get(), rows[i].tokenId, rows[i].sampling, rows[i].captureLogits});
    }
    auto results = rows[0].session->backend->ForwardDecodeBatch(inputs);
    if (results.size() != count) {
        throw Error(ErrorCode::RuntimeFault, "Session backend returned an invalid decode batch row count");
    }
    for (size_t i = 0; i < count; ++i) {
        const auto& session = *rows[i].session;
        if (CheckedContextLength(*session.backend, session.capacity) != positions[i] + 1) {
            throw Error(ErrorCode::RuntimeFault, "Session backend did not consume exactly one token per decode batch row");
        }
        if (rows[i].sampling && (results[i].tokenId < 0 || results[i].tokenId >= session.vocabSize)) {
            throw Error(ErrorCode::RuntimeFault, "Session backend sampled a token outside the model vocabulary");
        }
        if (rows[i].captureLogits && results[i].logits.size() != static_cast<size_t>(session.vocabSize)) {
            throw Error(ErrorCode::RuntimeFault, "Session backend returned an invalid decode batch logits size");
        }
        outResults[i] = std::move(results[i]);
    }
    return count;
}

std::vector<ExecutionResult> SessionState::ExecuteDecodeBatch(
    const std::vector<SessionDecodeInput>& rows) {
    std::array<ExecutionResult, MaxDecodeBatchSize> outResults;
    const size_t n = ExecuteDecodeBatchInto(rows.data(), rows.size(), outResults);
    std::vector<ExecutionResult> results;
    results.reserve(n);
    for (size_t i = 0; i < n; ++i) results.push_back(std::move(outResults[i]));
    return results;
}

std::vector<ExecutionResult> SessionState::ExecutePipelinePingPongStep(
    const std::vector<SessionDecodeInput>& stage0Rows, uint32_t stage0Slot,
    const std::vector<SessionDecodeInput>& tailRows, uint32_t tailSlot) {
    if (stage0Rows.empty() && tailRows.empty()) {
        return {};
    }
    if (stage0Rows.size() > MaxDecodeBatchSize || tailRows.size() > MaxDecodeBatchSize) {
        throw Error(ErrorCode::InvalidArgument, "PP ping-pong micro-batch exceeds MaxDecodeBatchSize");
    }
    std::vector<SessionState*> ordered;
    ordered.reserve(stage0Rows.size() + tailRows.size());
    for (const auto& row : stage0Rows) {
        if (!row.session) throw Error(ErrorCode::InvalidArgument, "PP ping-pong stage0 session must not be null");
        ordered.push_back(row.session);
    }
    for (const auto& row : tailRows) {
        if (!row.session) throw Error(ErrorCode::InvalidArgument, "PP ping-pong tail session must not be null");
        ordered.push_back(row.session);
    }
    std::sort(ordered.begin(), ordered.end(), std::less<SessionState*>{});
    if (std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end()) {
        throw Error(ErrorCode::InvalidArgument, "PP ping-pong requires disjoint stage0 and tail sessions");
    }
    SessionState* anchor = !stage0Rows.empty() ? stage0Rows.front().session : tailRows.front().session;
    const void* key = anchor->DecodeBatchKey();
    if (!key || !anchor->SupportsPipelinePingPong()) {
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support PP ping-pong");
    }
    for (auto* s : ordered) {
        if (s->DecodeBatchKey() != key) {
            throw Error(ErrorCode::InvalidArgument, "PP ping-pong sessions must share the same loaded model");
        }
    }

    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(ordered.size());
    for (auto* s : ordered) locks.emplace_back(s->operationMutex);

    std::vector<int> stage0Positions;
    std::vector<BackendDecodeInput> stage0Inputs;
    stage0Positions.reserve(stage0Rows.size());
    stage0Inputs.reserve(stage0Rows.size());
    for (const auto& row : stage0Rows) {
        auto& session = *row.session;
        if (row.tokenId < 0 || row.tokenId >= session.vocabSize) {
            throw Error(ErrorCode::InvalidArgument, "PP ping-pong stage0 token ID out of range");
        }
        const int position = CheckedContextLength(*session.backend, session.capacity);
        if (position == session.capacity) {
            throw Error(ErrorCode::ContextOverflow, "PP ping-pong stage0 token exceeds context capacity");
        }
        stage0Positions.push_back(position);
        stage0Inputs.push_back({session.backend.get(), row.tokenId, row.sampling, row.captureLogits});
    }

    std::vector<BackendDecodeInput> tailInputs;
    tailInputs.reserve(tailRows.size());
    for (const auto& row : tailRows) {
        auto& session = *row.session;
        tailInputs.push_back({session.backend.get(), row.tokenId, row.sampling, row.captureLogits});
    }

    std::vector<ExecutionResult> tailResults;
    anchor->backend->ExecutePipelinePingPongStep(
        stage0Inputs, stage0Slot, tailInputs, tailSlot, tailResults);

    for (size_t i = 0; i < stage0Rows.size(); ++i) {
        const auto& session = *stage0Rows[i].session;
        if (CheckedContextLength(*session.backend, session.capacity) != stage0Positions[i] + 1) {
            throw Error(ErrorCode::RuntimeFault, "PP ping-pong stage0 did not advance session length by 1");
        }
    }
    if (tailResults.size() != tailRows.size()) {
        throw Error(ErrorCode::RuntimeFault, "PP ping-pong tail returned invalid result count");
    }
    for (size_t i = 0; i < tailRows.size(); ++i) {
        const auto& session = *tailRows[i].session;
        if (tailRows[i].sampling && (tailResults[i].tokenId < 0 || tailResults[i].tokenId >= session.vocabSize)) {
            throw Error(ErrorCode::RuntimeFault, "PP ping-pong tail sampled invalid token ID");
        }
        if (tailRows[i].captureLogits && tailResults[i].logits.size() != static_cast<size_t>(session.vocabSize)) {
            throw Error(ErrorCode::RuntimeFault, "PP ping-pong tail returned invalid logits size");
        }
    }
    return tailResults;
}

std::vector<std::vector<float>> SessionState::ForwardDecodeBatchLogits(
    const std::vector<std::shared_ptr<SessionState>>& sessions,
    const std::vector<int>& tokenIds) {
    aila::ScopedLogDeferral deferLogs;
    if (sessions.empty() || sessions.size() > MaxDecodeBatchSize || sessions.size() != tokenIds.size()) {
        throw Error(ErrorCode::InvalidArgument, "Decode batch requires one token per session and one to four rows");
    }
    std::vector<SessionDecodeInput> inputs;
    inputs.reserve(sessions.size());
    for (size_t i = 0; i < sessions.size(); ++i) {
        if (!sessions[i]) throw Error(ErrorCode::InvalidArgument, "Decode batch session must not be null");
        if (std::find_if(inputs.begin(), inputs.end(), [&](const auto& row) {
                return row.session == sessions[i].get();
            }) != inputs.end()) {
            throw Error(ErrorCode::InvalidArgument, "Decode batch contains a duplicate session");
        }
        inputs.push_back({sessions[i].get(), tokenIds[i], nullptr, true});
    }
    size_t acquired = 0;
    try {
        for (const auto& session : sessions) {
            session->Acquire();
            ++acquired;
        }
        auto results = ExecuteDecodeBatch(inputs);
        std::vector<std::vector<float>> logits;
        logits.reserve(results.size());
        for (auto& result : results) logits.push_back(std::move(result.logits));
        for (const auto& session : sessions) session->Release();
        return logits;
    } catch (...) {
        for (size_t i = 0; i < acquired; ++i) sessions[i]->Release();
        throw;
    }
}


std::shared_ptr<void> SessionState::BeginPipelineSpecPingPong(
    const std::vector<SessionState*>& sessions) {
    if (sessions.empty()) {
        throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong requires at least one session");
    }
    std::vector<SessionState*> ordered = sessions;
    std::sort(ordered.begin(), ordered.end(), std::less<SessionState*>{});
    if (std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end()) {
        throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong sessions must be distinct");
    }
    SessionState* anchor = sessions.front();
    const void* key = anchor->DecodeBatchKey();
    if (!key || !anchor->SupportsPipelineSpecPingPong()) {
        throw Error(ErrorCode::UnsupportedModel, "Session backend does not support PP spec ping-pong");
    }
    for (auto* s : ordered) {
        if (!s || s->DecodeBatchKey() != key) {
            throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong sessions must share the same loaded model");
        }
    }
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(ordered.size());
    for (auto* s : ordered) locks.emplace_back(s->operationMutex);

    std::vector<SessionBackend*> backends;
    backends.reserve(sessions.size());
    for (auto* s : sessions) backends.push_back(s->backend.get());
    return anchor->backend->BeginPipelineSpecPingPong(backends);
}

std::optional<DecodeWindowResult> SessionState::ExecutePipelineSpecPingPongBeat(
    SessionState* anchor, void* poolHandle,
    const SessionSpecPingPongInput* stage0In, uint32_t stage0Slot,
    const SessionSpecPingPongInput* tailIn, uint32_t tailSlot,
    const std::vector<SessionSpecPingPongInput>& preludeDrafts) {
    if (!anchor || !poolHandle) {
        throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong beat requires valid anchor and pool");
    }
    std::vector<SessionState*> ordered;
    if (stage0In && stage0In->session) ordered.push_back(stage0In->session);
    if (tailIn && tailIn->session) ordered.push_back(tailIn->session);
    for (const auto& pd : preludeDrafts) {
        if (pd.session) ordered.push_back(pd.session);
    }
    std::sort(ordered.begin(), ordered.end(), std::less<SessionState*>{});
    ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());
    if (stage0In && tailIn && stage0In->session == tailIn->session) {
        throw Error(ErrorCode::InvalidArgument, "PP spec ping-pong stage0 and tail must be disjoint sessions");
    }

    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(ordered.size());
    for (auto* s : ordered) locks.emplace_back(s->operationMutex);

    auto convert = [](const SessionSpecPingPongInput& in) -> BackendSpecPingPongInput {
        BackendSpecPingPongInput out{};
        out.backend = in.session->backend.get();
        out.pendingToken = in.pendingToken;
        out.maxEmitTokens = in.maxEmitTokens;
        out.acceptToken = in.acceptToken;
        out.sampling = in.sampling;
        out.draftNextIfContinuing = in.draftNextIfContinuing;
        out.nextMaxEmitTokens = in.nextMaxEmitTokens;
        out.nextSampling = in.nextSampling;
        return out;
    };

    BackendSpecPingPongInput s0Converted{}, tailConverted{};
    const BackendSpecPingPongInput* s0Ptr = nullptr;
    const BackendSpecPingPongInput* tailPtr = nullptr;
    if (stage0In && stage0In->session) {
        s0Converted = convert(*stage0In);
        s0Ptr = &s0Converted;
    }
    if (tailIn && tailIn->session) {
        tailConverted = convert(*tailIn);
        tailPtr = &tailConverted;
    }
    std::vector<BackendSpecPingPongInput> pdConverted;
    pdConverted.reserve(preludeDrafts.size());
    for (const auto& pd : preludeDrafts) {
        if (pd.session) pdConverted.push_back(convert(pd));
    }

    return anchor->backend->ExecutePipelineSpecPingPongBeat(
        poolHandle, s0Ptr, stage0Slot, tailPtr, tailSlot, pdConverted);
}

std::vector<std::optional<DecodeWindowResult>> SessionState::ExecutePipelineSpecBatchVerify(
    SessionState* anchor, void* poolHandle,
    const std::vector<SessionSpecPingPongInput>& rows,
    uint32_t slot) {
    if (!anchor || !poolHandle || rows.empty()) {
        throw Error(ErrorCode::InvalidArgument, "PP spec batch verify requires valid anchor, pool and rows");
    }
    std::vector<SessionState*> ordered;
    ordered.reserve(rows.size());
    for (const auto& r : rows) {
        if (r.session) ordered.push_back(r.session);
    }
    std::sort(ordered.begin(), ordered.end(), std::less<SessionState*>{});
    ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(ordered.size());
    for (auto* s : ordered) locks.emplace_back(s->operationMutex);

    std::vector<BackendSpecPingPongInput> converted;
    converted.reserve(rows.size());
    for (const auto& in : rows) {
        BackendSpecPingPongInput out{};
        out.backend = in.session->backend.get();
        out.pendingToken = in.pendingToken;
        out.maxEmitTokens = in.maxEmitTokens;
        out.acceptToken = in.acceptToken;
        out.sampling = in.sampling;
        out.draftNextIfContinuing = in.draftNextIfContinuing;
        out.nextMaxEmitTokens = in.nextMaxEmitTokens;
        out.nextSampling = in.nextSampling;
        converted.push_back(std::move(out));
    }
    return anchor->backend->ExecutePipelineSpecBatchVerify(poolHandle, converted, slot);
}

std::vector<std::optional<DecodeWindowResult>> SessionState::ExecutePipelineSpecBatchPairBeat(
    SessionState* anchor, void* poolHandle,
    const std::vector<SessionSpecPingPongInput>& stage0Inputs, uint32_t stage0Slot,
    const std::vector<SessionSpecPingPongInput>& tailInputs, uint32_t tailSlot,
    const std::vector<SessionSpecPingPongInput>& preludeDrafts) {
    if (!anchor || !poolHandle) {
        throw Error(ErrorCode::InvalidArgument, "PP spec batch pair beat requires valid anchor and pool");
    }
    std::vector<SessionState*> ordered;
    ordered.reserve(stage0Inputs.size() + tailInputs.size() + preludeDrafts.size());
    for (const auto& in : stage0Inputs) if (in.session) ordered.push_back(in.session);
    for (const auto& in : tailInputs) if (in.session) ordered.push_back(in.session);
    for (const auto& in : preludeDrafts) if (in.session) ordered.push_back(in.session);
    std::sort(ordered.begin(), ordered.end(), std::less<SessionState*>{});
    ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());

    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(ordered.size());
    for (auto* s : ordered) locks.emplace_back(s->operationMutex);

    auto convertVec = [](const std::vector<SessionSpecPingPongInput>& src) {
        std::vector<BackendSpecPingPongInput> dst;
        dst.reserve(src.size());
        for (const auto& in : src) {
            if (!in.session) continue;
            BackendSpecPingPongInput out{};
            out.backend = in.session->backend.get();
            out.pendingToken = in.pendingToken;
            out.maxEmitTokens = in.maxEmitTokens;
            out.acceptToken = in.acceptToken;
            out.sampling = in.sampling;
            out.draftNextIfContinuing = in.draftNextIfContinuing;
            out.nextMaxEmitTokens = in.nextMaxEmitTokens;
            out.nextSampling = in.nextSampling;
            dst.push_back(std::move(out));
        }
        return dst;
    };
    return anchor->backend->ExecutePipelineSpecBatchPairBeat(
        poolHandle,
        convertVec(stage0Inputs), stage0Slot,
        convertVec(tailInputs), tailSlot,
        convertVec(preludeDrafts));
}

} // namespace aila::inference
