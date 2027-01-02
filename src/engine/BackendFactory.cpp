#include "models/BackendFactory.hpp"

#include "models/speculative/DFlash2Runtime.hpp"
#include "models/diffusion_gemma/DiffusionGemmaBnb4Backend.hpp"
#include "models/mistral_large5/MistralLarge5Backend.hpp"
#include "models/dory2/Dory2Backend.hpp"
#include "models/muse_glimmer/MuseGlimmerBackend.hpp"
#include "models/muse_glimmer/MuseGlimmerBnb4Backend.hpp"
#include "models/qwen35/Qwen35HybridBackend.hpp"
#include "models/audio/Qwen3ASRBackend.hpp"
#include "models/qwen3/Qwen3Backend.hpp"
#include "models/audio/Qwen3ForceAlignerBackend.hpp"
#include "models/audio/Qwen3TTSBackend.hpp"
#include "models/qwen4_exp/Qwen4ExpBnb4Backend.hpp"
#include "models/qwen4_exp/Qwen4ExpMtpRuntime.hpp"
#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"
#include "core/Context.hpp"
#include "memory/SessionMemory.hpp"
#include "ops/Ops.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aila::models {

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
constexpr size_t kMaxDecodeBatchSize = 4;

void ThrowNonfiniteSampledLogits(Context& ctx, const Tensor& logits,
                                 int vocabSize, int pos,
                                 const char* mode, int tokenId) {
    std::vector<uint16_t> rawBits(static_cast<size_t>(std::max(0, vocabSize)), 0);
    bool d2hOk = !rawBits.empty() && logits.valid();
    if (d2hOk) {
        try {
            ctx.memcpy_d2h(rawBits.data(), logits.data(), rawBits.size() * sizeof(uint16_t));
        } catch (...) {
            d2hOk = false;
        }
    }
    char diag[512];
    if (!d2hOk) {
        std::snprintf(diag, sizeof(diag),
            "Model returned nonfinite or invalid sampled logits "
            "(mode=%s idx=%d pos=%d vocab=%d d2h_failed=1)",
            mode ? mode : "unknown", tokenId, pos, vocabSize);
    } else {
        size_t nanCount = 0, posInfCount = 0, negInfCount = 0, finiteCount = 0;
        float minFinite = std::numeric_limits<float>::max();
        float maxFinite = std::numeric_limits<float>::lowest();
        std::string firstBad;
        for (size_t i = 0; i < rawBits.size(); ++i) {
            const uint16_t b = rawBits[i];
            if ((b & 0x7f80u) == 0x7f80u) {
                if ((b & 0x007fu) != 0u) ++nanCount;
                else if (b & 0x8000u) ++negInfCount;
                else ++posInfCount;
                if (nanCount + posInfCount + negInfCount <= 4) {
                    char buf[48];
                    std::snprintf(buf, sizeof(buf), "%s%zu:0x%04x",
                                  firstBad.empty() ? "" : ",", i, static_cast<unsigned>(b));
                    firstBad += buf;
                }
            } else {
                ++finiteCount;
                const uint32_t fbits = static_cast<uint32_t>(b) << 16;
                float v = 0.0f;
                std::memcpy(&v, &fbits, sizeof(v));
                if (v < minFinite) minFinite = v;
                if (v > maxFinite) maxFinite = v;
            }
        }
        std::snprintf(diag, sizeof(diag),
            "Model returned nonfinite or invalid sampled logits "
            "(mode=%s idx=%d pos=%d vocab=%d nan=%zu +inf=%zu -inf=%zu finite=%zu min=%g max=%g bad=[%s])",
            mode ? mode : "unknown", tokenId, pos, vocabSize,
            nanCount, posInfCount, negInfCount, finiteCount,
            finiteCount ? minFinite : 0.0f, finiteCount ? maxFinite : 0.0f,
            firstBad.c_str());
    }
    AILA_LOG_ERROR("[Q4E NonfiniteLogits] %s", diag);
    throw std::runtime_error(diag);
}

const aila::DFlash2DraftSamplingParams* BuildDFlash2SamplingParams(
    int vocabSize,
    const aila::inference::SamplingInput* sampling,
    aila::DFlash2DraftSamplingParams& out,
    bool* outRejected = nullptr) {
    if (outRejected) *outRejected = false;
    if (!sampling) return nullptr;
    const bool hasSample = sampling->config.do_sample;
    const bool canSample = hasSample &&
        !sampling->config.has_penalties() &&
        !sampling->forceHost &&
        ops::can_use_device_sampling_topk64(vocabSize, sampling->config);
    if (hasSample && !canSample) {
        if (outRejected) *outRejected = true;
        return nullptr;
    }
    out = aila::DFlash2DraftSamplingParams{};
    out.do_sample = canSample;
    out.inv_temperature = canSample ? (1.0f / std::max(sampling->config.temperature, 1e-6f)) : 1.0f;
    out.top_k = canSample ? sampling->config.top_k : 0;
    out.top_p = canSample ? std::clamp(sampling->config.top_p, 1e-6f, 1.0f) : 1.0f;
    out.banned_tokens = (sampling->bannedTokenIds && !sampling->bannedTokenIds->empty())
        ? sampling->bannedTokenIds : nullptr;
    out.rng = canSample ? &sampling->rng : nullptr;
    return (out.do_sample || out.banned_tokens) ? &out : nullptr;
}

const aila::DFlash2DraftSamplingParams* BuildLegacyDFlash2SamplingParams(
    int vocabSize,
    const GenerationConfig* samplingCfg,
    std::mt19937* rng,
    bool greedyFastPath,
    aila::DFlash2DraftSamplingParams& out) {
    if (greedyFastPath || !samplingCfg || !samplingCfg->do_sample ||
        samplingCfg->has_penalties() ||
        !ops::can_use_device_sampling_topk64(vocabSize, *samplingCfg)) {
        return nullptr;
    }
    out = aila::DFlash2DraftSamplingParams{};
    out.do_sample = true;
    out.inv_temperature = 1.0f / std::max(samplingCfg->temperature, 1e-6f);
    out.top_k = samplingCfg->top_k;
    out.top_p = std::clamp(samplingCfg->top_p, 1e-6f, 1.0f);
    out.rng = rng;
    return &out;
}

aila::inference::DecodeWindowResult BuildWindowResultFromStep(
    const aila::DFlash2StepResult& step, int cacheLength) {
    const int m = static_cast<int>(step.emitted_tokens.size());
    aila::inference::DecodeWindowResult r{};
    r.tokenId = step.emitted_tokens[0];
    if (m >= 2) {
        r.bonusTokenId = step.emitted_tokens[1];
        r.firstTokenCached = true;
        r.extraBonusCount = m - 2;
        for (int i = 0; i < r.extraBonusCount; ++i) {
            r.extraBonusTokenIds[static_cast<size_t>(i)] =
                step.emitted_tokens[static_cast<size_t>(2 + i)];
        }
    } else {
        r.firstTokenCached = false;
        r.extraBonusCount = 0;
    }
    r.consumedInputs = m;
    r.cacheLength = cacheLength;
    return r;
}

class DFlash2SessionState final : public ISpeculativeSessionState {
public:
    std::unique_ptr<aila::DFlash2DraftModel::State> state;
    bool valid = false;

    void Reset() override {
        if (state) state->Reset();
        valid = false;
    }
    size_t DeviceBytes() const noexcept override { return state ? state->device_bytes : 0; }
    void Invalidate() noexcept override { valid = false; }
};

class Qwen4ExpSpecSessionState final : public ISpeculativeSessionState {
public:
    std::unique_ptr<Qwen4ExpMtpRuntime::State> mtpState;
    std::unique_ptr<aila::DFlash2DraftModel::State> dflash2State;
    size_t mtpDeviceBytes = 0;
    bool dflash2Valid = false;

    void Reset() override {
        if (dflash2State) dflash2State->Reset();
        dflash2Valid = false;
        if (mtpState) mtpState->valid = false;
    }
    size_t DeviceBytes() const noexcept override {
        return (mtpState ? mtpDeviceBytes : 0) + (dflash2State ? dflash2State->device_bytes : 0);
    }
    void Invalidate() noexcept override {
        dflash2Valid = false;
        if (mtpState) mtpState->valid = false;
    }
};

// Generic DFlash2 speculative adapter for Qwen35HybridBackend and MuseGlimmerBackend.
template <typename TargetBackend>
class DFlash2SpeculativeAdapter final : public ISpeculativeCapability {
public:
    DFlash2SpeculativeAdapter(Context& ctx,
                              TargetBackend& backend,
                              std::unique_ptr<aila::DFlash2Runtime> dflash2,
                              int maxSeqLen,
                              size_t sessionKvBytes)
        : ctx_(ctx),
          backend_(backend),
          dflash2_(std::move(dflash2)),
          maxSeqLen_(maxSeqLen),
          sessionKvBytes_(sessionKvBytes) {}

    ~DFlash2SpeculativeAdapter() override { Shutdown(); }

    void Shutdown() noexcept override {
        if (!dflash2_) return;
        try { dflash2_->SyncPendingL0(); } catch (...) {}
        try { dflash2_->SyncDraftQueue(); } catch (...) {}
        legacyState_.reset();
        dflash2_.reset();
    }

    bool HasDFlash2() const noexcept override { return dflash2_ != nullptr; }
    bool SupportsDecodeWindow() const noexcept override { return dflash2_ != nullptr; }
    int MaxDecodeWindowWidth() const noexcept override {
        return dflash2_ ? dflash2_->Config().block_size : 1;
    }
    int DFlash2BlockSize() const noexcept override {
        return dflash2_ ? dflash2_->Config().block_size : 1;
    }

    std::unique_ptr<ISpeculativeSessionState> CreateSessionState(
        Context& ctx, int maxSeqLen) override {
        auto s = std::make_unique<DFlash2SessionState>();
        if (dflash2_) {
            s->state = dflash2_->CreateState(ctx, maxSeqLen);
        }
        return s;
    }

    size_t SessionStateBytes(const ISpeculativeSessionState* state) const noexcept override {
        return state ? state->DeviceBytes() : 0;
    }

    void SyncPendingL0() override {
        if (dflash2_) dflash2_->SyncPendingL0();
    }
    void SyncPendingL0NoThrow() noexcept override {
        if (dflash2_) {
            try { dflash2_->SyncPendingL0(); } catch (...) {}
        }
    }
    void SyncDraftQueue() override {
        if (dflash2_) dflash2_->SyncDraftQueue();
    }
    void SyncDraftQueueNoThrow() noexcept override {
        if (dflash2_) {
            try { dflash2_->SyncDraftQueue(); } catch (...) {}
        }
    }

    void OnSessionReset(Context& ctx, ISpeculativeSessionState& state) override {
        auto& ds = static_cast<DFlash2SessionState&>(state);
        if (dflash2_ && ds.state) {
            dflash2_->RestoreSnapshot(ctx, *ds.state, 0, false);
            dflash2_->SyncDraftQueue();
        } else if (ds.state) {
            ds.state->Reset();
        }
        ds.valid = false;
    }

    void OnSessionTruncate(Context& ctx, ISpeculativeSessionState& state, int restoredLen) override {
        auto& ds = static_cast<DFlash2SessionState&>(state);
        if (dflash2_ && ds.state) {
            const bool ok = dflash2_->RestoreSnapshot(ctx, *ds.state, restoredLen, ds.valid);
            ds.valid = (restoredLen > 0) && ok;
        }
    }

    void OnSessionDestroy(uint64_t sessionId, ISpeculativeSessionState* state) noexcept override {
        (void)sessionId;
        if (dflash2_) {
            try { dflash2_->SyncPendingL0(); } catch (...) {}
            try { dflash2_->SyncDraftQueue(); } catch (...) {}
        }
        if (state) {
            auto& ds = static_cast<DFlash2SessionState&>(*state);
            ds.state.reset();
        }
    }

    bool BeginForwardHook(Context& ctx, IBackendSession& session,
                          ISpeculativeSessionState& state,
                          const int* hostTokens, int count, int startPos,
                          bool visionActive, bool legacyPrefillLogits,
                          int prefillRemaining = -1) override {
        (void)prefillRemaining;
        (void)session;
        (void)hostTokens;
        auto& ds = static_cast<DFlash2SessionState&>(state);
        if (!dflash2_ || !ds.state) return false;
        const bool contiguous = (startPos == 0) || (ds.valid && ds.state->prefix_len == startPos);
        if (!visionActive && contiguous && !legacyPrefillLogits) {
            dflash2_->BeginAuxCapture(ctx, backend_, count);
            return true;
        }
        return false;
    }

    void EndForwardHook() noexcept override {
        if (dflash2_) dflash2_->EndAuxCapture(backend_);
    }

    void AfterForwardHook(Context& ctx, IBackendSession& session,
                          ISpeculativeSessionState& state,
                          const std::vector<int>& tokenIds, int startPos,
                          bool auxCaptured) override {
        (void)session;
        auto& ds = static_cast<DFlash2SessionState&>(state);
        if (!dflash2_ || !ds.state) return;
        if (auxCaptured) {
            if (startPos == 0) ds.state->Reset();
            dflash2_->CommitAuxCapture(ctx, *ds.state, startPos, static_cast<int>(tokenIds.size()));
            ds.valid = true;
        } else {
            ds.valid = false;
        }
    }

    std::optional<aila::inference::DecodeWindowResult> ForwardWindow(
        Context& ctx, IBackendSession& session, ISpeculativeSessionState& state,
        int pendingToken, const aila::inference::DecodeWindowSelector& selector,
        int maxWidth, const aila::inference::SamplingInput* sampling,
        int maxSeqLen, bool hasVisionSpans) override {
        if (!dflash2_) return std::nullopt;
        bool rejected = false;
        aila::DFlash2DraftSamplingParams dfSample{};
        const auto* dfSamplePtr = BuildDFlash2SamplingParams(
            backend_.vocab_size(), sampling, dfSample, &rejected);
        if (rejected) return std::nullopt;

        auto& ds = static_cast<DFlash2SessionState&>(state);
        auto& typedSession = static_cast<typename TargetBackend::Session&>(session);
        const int curLen = typedSession.CurrentLength();
        const int blockSize = dflash2_->Config().block_size;
        if (!ds.state || !ds.valid || ds.state->prefix_len != curLen ||
            curLen < 1 || curLen + 2 > maxSeqLen) {
            return std::nullopt;
        }
        if constexpr (std::is_same_v<TargetBackend, Qwen35HybridBackend>) {
            if (hasVisionSpans) return std::nullopt;
        } else {
            (void)hasVisionSpans;
        }
        const int effWidth = std::min(maxWidth > 0 ? maxWidth : blockSize,
                                      std::min(blockSize, maxSeqLen - curLen));
        if (effWidth < 2) return std::nullopt;
        const auto isStop = [&](int32_t tok) {
            return selector ? !selector(static_cast<int>(tok)) : false;
        };
        aila::DFlash2StepResult step;
        if constexpr (std::is_same_v<TargetBackend, Qwen35HybridBackend>) {
            step = dflash2_->StepQwen35(ctx, backend_, typedSession, *ds.state,
                                        pendingToken, effWidth, isStop, dfSamplePtr);
        } else {
            step = dflash2_->StepMuseGlimmer(ctx, backend_, typedSession, *ds.state,
                                             pendingToken, effWidth, isStop, dfSamplePtr);
        }
        if (step.emitted_tokens.empty()) return std::nullopt;
        return BuildWindowResultFromStep(step, typedSession.CurrentLength());
    }

    void ResetStats() override {
        if (dflash2_) dflash2_->ResetStats();
    }

    // Legacy single-session InferenceEngine hooks
    void LegacyResetState() override {
        if (legacyState_) legacyState_->Reset();
    }

    int32_t LegacyDFlash2Prefill(
        Context& ctx, const std::vector<int32_t>& promptIds,
        const GenerationConfig* samplingCfg, std::mt19937* rng) override {
        if (!dflash2_) throw std::runtime_error("DFlash2 is not active");
        EnsureLegacyState(ctx);
        auto& sess = GetDefaultSession(ctx);
        aila::DFlash2DraftSamplingParams dfSamp{};
        const auto* dfSampPtr = BuildLegacyDFlash2SamplingParams(
            backend_.vocab_size(), samplingCfg, rng, /*greedyFastPath=*/false, dfSamp);
        if constexpr (std::is_same_v<TargetBackend, Qwen35HybridBackend>) {
            return dflash2_->PrefillQwen35(ctx, backend_, sess, *legacyState_, promptIds, dfSampPtr);
        } else {
            return dflash2_->PrefillMuseGlimmer(ctx, backend_, sess, *legacyState_, promptIds, dfSampPtr);
        }
    }

    LegacyDFlash2StepOutput LegacyDFlash2Step(
        Context& ctx, int32_t anchorToken, int remainingBudget,
        const std::function<bool(int32_t)>& isEos,
        const GenerationConfig* samplingCfg, std::mt19937* rng,
        bool greedyFastPath) override {
        if (!dflash2_) throw std::runtime_error("DFlash2 is not active");
        EnsureLegacyState(ctx);
        auto& sess = GetDefaultSession(ctx);
        aila::DFlash2DraftSamplingParams dfSamp{};
        const auto* dfSampPtr = BuildLegacyDFlash2SamplingParams(
            backend_.vocab_size(), samplingCfg, rng, greedyFastPath, dfSamp);
        aila::DFlash2StepResult step;
        if constexpr (std::is_same_v<TargetBackend, Qwen35HybridBackend>) {
            step = dflash2_->StepQwen35(ctx, backend_, sess, *legacyState_,
                                        anchorToken, remainingBudget, isEos, dfSampPtr);
        } else {
            step = dflash2_->StepMuseGlimmer(ctx, backend_, sess, *legacyState_,
                                             anchorToken, remainingBudget, isEos, dfSampPtr);
        }
        LegacyDFlash2StepOutput out{};
        out.emitted_tokens = std::move(step.emitted_tokens);
        out.next_anchor = step.next_anchor;
        out.stopped_eos = step.stopped_eos;
        out.stopped_budget = step.stopped_budget;
        return out;
    }

    std::string LegacyDFlash2StatsSummary() const override {
        return dflash2_ ? dflash2_->Stats().FormatSummary() : std::string{};
    }

    size_t EstimatePdDraftBytes(const IBackendSession& session,
                                const ISpeculativeSessionState& state) const override {
        const int curLen = session.CurrentLength();
        if (curLen <= 0) return 0;
        const auto& ds = static_cast<const DFlash2SessionState&>(state);
        if (dflash2_ && ds.state && ds.valid && ds.state->prefix_len == curLen) {
            return dflash2_->EstimatePdDraftBytes(*ds.state);
        }
        return 0;
    }

    size_t ExportPdDraftState(Context& ctx, const IBackendSession& session,
                              const ISpeculativeSessionState& state,
                              void* dst, size_t capacity,
                              uint32_t* outHeaderFlag) const override {
        if (outHeaderFlag) *outHeaderFlag = 0;
        const int curLen = session.CurrentLength();
        if (curLen <= 0 || !dst || capacity == 0) return 0;
        const auto& ds = static_cast<const DFlash2SessionState&>(state);
        if (dflash2_ && ds.state && ds.valid && ds.state->prefix_len == curLen) {
            const size_t w = dflash2_->ExportPdDraftState(ctx, *ds.state, dst, capacity);
            if (w > 0 && outHeaderFlag) *outHeaderFlag = Qwen4ExpBnb4Backend::kPdFlagHasDFlash2Draft;
            return w;
        }
        return 0;
    }

    void ImportPdDraftState(Context& ctx, ISpeculativeSessionState& state,
                            const void* tailSrc, size_t tailAvail,
                            uint32_t headerFlags, int importedLen) override {
        auto& ds = static_cast<DFlash2SessionState&>(state);
        if (dflash2_ && ds.state) {
            bool ok = false;
            if (importedLen > 0 && tailSrc && tailAvail > 0 &&
                (headerFlags & Qwen4ExpBnb4Backend::kPdFlagHasDFlash2Draft) != 0) {
                ok = dflash2_->ImportPdDraftState(ctx, *ds.state, tailSrc, tailAvail, importedLen);
            }
            if (ok) {
                ds.valid = true;
            } else {
                dflash2_->RestoreSnapshot(ctx, *ds.state, 0, false);
                dflash2_->SyncDraftQueue();
                ds.valid = false;
            }
        } else if (ds.state) {
            ds.state->Reset();
            ds.valid = false;
        }
    }

private:
    typename TargetBackend::Session& GetDefaultSession(Context& ctx) {
        if constexpr (std::is_same_v<TargetBackend, Qwen35HybridBackend>) {
            return backend_.DefaultSessionForSpeculative(ctx);
        } else {
            return backend_.DefaultSession(ctx);
        }
    }

    void EnsureLegacyState(Context& ctx) {
        if (!legacyState_ && dflash2_) {
            legacyState_ = dflash2_->CreateState(ctx, maxSeqLen_);
        }
    }

    Context& ctx_;
    TargetBackend& backend_;
    std::unique_ptr<aila::DFlash2Runtime> dflash2_;
    std::unique_ptr<aila::DFlash2DraftModel::State> legacyState_;
    int maxSeqLen_ = 0;
    size_t sessionKvBytes_ = 0;
};

// Qwen4Exp speculative adapter supporting MTP, DFlash2, PP Ping-Pong, and PP Spec Ping-Pong.
class Qwen4ExpSpeculativeAdapter final : public ISpeculativeCapability {
public:
    Qwen4ExpSpeculativeAdapter(Context& ctx,
                               Qwen4ExpBnb4Backend& backend,
                               std::unique_ptr<Qwen4ExpMtpRuntime> mtp,
                               std::unique_ptr<aila::DFlash2Runtime> dflash2,
                               int maxSeqLen,
                               size_t dflash2SessionKvBytes)
        : ctx_(ctx),
          backend_(backend),
          mtp_(std::move(mtp)),
          dflash2_(std::move(dflash2)),
          maxSeqLen_(maxSeqLen),
          dflash2SessionKvBytes_(dflash2SessionKvBytes) {}

    ~Qwen4ExpSpeculativeAdapter() override { Shutdown(); }

    void Shutdown() noexcept override {
        if (dflash2_) {
            try { dflash2_->SyncPendingL0(); } catch (...) {}
            try { dflash2_->SyncDraftQueue(); } catch (...) {}
        }
        if (mtp_) {
            try { mtp_->SyncPendingL0(); } catch (...) {}
            try { mtp_->SyncDraftQueue(); } catch (...) {}
        }
        legacyDfState_.reset();
        legacyMtpState_.reset();
        tailSampledId_ = Tensor();
        dflash2_.reset();
        mtp_.reset();
    }

    bool HasMtp() const noexcept override { return mtp_ != nullptr; }
    bool HasDFlash2() const noexcept override { return dflash2_ != nullptr; }
    bool SupportsDecodeWindow() const noexcept override {
        return dflash2_ != nullptr || mtp_ != nullptr;
    }
    int MaxDecodeWindowWidth() const noexcept override {
        if (dflash2_) return dflash2_->Config().block_size;
        return mtp_ ? mtp_->MaxWidth() : 1;
    }
    int SpeculativeCapacity() const noexcept override {
        return mtp_ ? mtp_->Capacity() : maxSeqLen_;
    }
    int MaxMtpWidth() const noexcept override {
        return mtp_ ? mtp_->MaxWidth() : 1;
    }
    void ForceMtpWidth(int width) noexcept override {
        if (mtp_) mtp_->ForceWidth(width);
    }
    int DFlash2BlockSize() const noexcept override {
        return dflash2_ ? dflash2_->Config().block_size : 1;
    }

    std::unique_ptr<ISpeculativeSessionState> CreateSessionState(
        Context& ctx, int maxSeqLen) override {
        auto s = std::make_unique<Qwen4ExpSpecSessionState>();
        if (mtp_) {
            s->mtpState = mtp_->CreateState();
            s->mtpDeviceBytes = Qwen4ExpMtpRuntime::SessionBytes(
                mtp_->Capacity(), backend_.KvQuantInt8());
        }
        if (dflash2_) {
            s->dflash2State = dflash2_->CreateState(ctx, maxSeqLen);
        }
        return s;
    }

    size_t SessionStateBytes(const ISpeculativeSessionState* state) const noexcept override {
        return state ? state->DeviceBytes() : 0;
    }

    void SyncPendingL0() override {
        if (mtp_) mtp_->SyncPendingL0();
        if (dflash2_) dflash2_->SyncPendingL0();
    }
    void SyncPendingL0NoThrow() noexcept override {
        if (mtp_) {
            try { mtp_->SyncPendingL0(); } catch (...) {}
        }
        if (dflash2_) {
            try { dflash2_->SyncPendingL0(); } catch (...) {}
        }
    }
    void SyncDraftQueue() override {
        if (mtp_) mtp_->SyncDraftQueue();
        if (dflash2_) dflash2_->SyncDraftQueue();
    }
    void SyncDraftQueueNoThrow() noexcept override {
        if (mtp_) {
            try { mtp_->SyncDraftQueue(); } catch (...) {}
        }
        if (dflash2_) {
            try { dflash2_->SyncDraftQueue(); } catch (...) {}
        }
    }

    void OnSessionReset(Context& ctx, ISpeculativeSessionState& state) override {
        auto& qs = static_cast<Qwen4ExpSpecSessionState&>(state);
        if (mtp_ && qs.mtpState) {
            mtp_->RestoreSnapshot(*qs.mtpState, 0);
            mtp_->SyncDraftQueue();
        }
        if (dflash2_ && qs.dflash2State) {
            dflash2_->RestoreSnapshot(ctx, *qs.dflash2State, 0, false);
            dflash2_->SyncDraftQueue();
            qs.dflash2Valid = false;
        } else if (qs.dflash2State) {
            qs.dflash2State->Reset();
            qs.dflash2Valid = false;
        }
    }

    void OnSessionTruncate(Context& ctx, ISpeculativeSessionState& state, int restoredLen) override {
        auto& qs = static_cast<Qwen4ExpSpecSessionState&>(state);
        if (mtp_ && qs.mtpState) {
            mtp_->RestoreSnapshot(*qs.mtpState, restoredLen);
        }
        if (dflash2_ && qs.dflash2State) {
            const bool restoredOk = dflash2_->RestoreSnapshot(ctx, *qs.dflash2State, restoredLen, qs.dflash2Valid);
            qs.dflash2Valid = (restoredLen > 0) && restoredOk;
        }
    }

    void OnSessionDestroy(uint64_t sessionId, ISpeculativeSessionState* state) noexcept override {
        if (dflash2_) {
            try { dflash2_->SyncPendingL0(); } catch (...) {}
            try { dflash2_->SyncDraftQueue(); } catch (...) {}
        }
        if (mtp_) {
            try { mtp_->SyncPendingL0(); } catch (...) {}
            try { mtp_->SyncDraftQueue(); } catch (...) {}
        }
        if (state) {
            auto& qs = static_cast<Qwen4ExpSpecSessionState&>(*state);
            if (mtp_) {
                mtp_->InvalidateSession(sessionId, qs.mtpState.get());
            }
            qs.dflash2State.reset();
            qs.mtpState.reset();
        }
    }

    void OnVisionApplied(const IBackendSession& session, ISpeculativeSessionState& state, int curLen) noexcept override {
        auto& qs = static_cast<Qwen4ExpSpecSessionState&>(state);
        if (qs.mtpState && (!session.VisionTextReplayEnabled() || qs.mtpState->length != curLen)) {
            qs.mtpState->valid = false;
        }
    }

    bool BeginForwardHook(Context& ctx, IBackendSession& session,
                          ISpeculativeSessionState& state,
                          const int* hostTokens, int count, int startPos,
                          bool visionActive, bool legacyPrefillLogits,
                          int prefillRemaining = -1) override {
        (void)prefillRemaining;
        auto& qs = static_cast<Qwen4ExpSpecSessionState&>(state);
        bool captured = false;
        if (dflash2_ && qs.dflash2State) {
            const bool contiguous = (startPos == 0) || (qs.dflash2Valid && qs.dflash2State->prefix_len == startPos);
            // The drafter consumes target hidden rows, so image rows are ordinary context for it.
            const bool visionCapturable = session.VisionTextReplayEnabled() && !backend_.is_pipeline_head();
            if ((!visionActive || visionCapturable) && contiguous && !legacyPrefillLogits) {
                dflash2_->BeginAuxCapture(ctx, backend_, count);
                captured = true;
            }
        }
        if (mtp_ && qs.mtpState && backend_.is_pipeline_head() &&
            qs.mtpState->valid && qs.mtpState->length == session.CurrentLength() &&
            session.CurrentLength() + count <= mtp_->Capacity() &&
            count > 1 && hostTokens != nullptr) {
            const int mtpBaseStart = session.CurrentLength();
            auto* mtpStatePtr = qs.mtpState.get();
            backend_.SetPpTailHidden4Hook(
                [this, mtpStatePtr, mtpBaseStart, hostTokens, count](int chunkOff, int chunkLen, bool isLast) {
                    mtp_->ConsumePipelinedPrefillChunk(
                        *mtpStatePtr, mtpBaseStart, hostTokens, count, chunkOff, chunkLen, isLast);
                });
            ppMtpHookActive_ = true;
        }
        return captured;
    }

    void EndForwardHook() noexcept override {
        if (ppMtpHookActive_) {
            backend_.SetPpTailHidden4Hook({});
            ppMtpHookActive_ = false;
        }
        if (dflash2_) {
            dflash2_->EndAuxCapture(backend_);
        }
    }

    void AfterForwardHook(Context& ctx, IBackendSession& session,
                          ISpeculativeSessionState& state,
                          const std::vector<int>& tokenIds, int startPos,
                          bool auxCaptured) override {
        auto& qs = static_cast<Qwen4ExpSpecSessionState&>(state);
        if (dflash2_ && qs.dflash2State) {
            if (auxCaptured) {
                if (startPos == 0) qs.dflash2State->Reset();
                dflash2_->CommitAuxCapture(ctx, *qs.dflash2State, startPos, static_cast<int>(tokenIds.size()));
                qs.dflash2Valid = true;
                if (session.HasSnapshotAt(qs.dflash2State->prefix_len)) {
                    dflash2_->SaveSnapshot(ctx, *qs.dflash2State);
                }
            } else {
                qs.dflash2Valid = false;
            }
        }
        if (mtp_ && qs.mtpState) {
            mtp_->AfterForward(*qs.mtpState,
                               session.CurrentLength() - static_cast<int>(tokenIds.size()),
                               tokenIds);
            if (qs.mtpState->valid && session.HasSnapshotAt(qs.mtpState->length)) {
                mtp_->SaveSnapshot(*qs.mtpState);
            }
        }
    }

    std::optional<aila::inference::DecodeWindowResult> ForwardWindow(
        Context& ctx, IBackendSession& session, ISpeculativeSessionState& state,
        int pendingToken, const aila::inference::DecodeWindowSelector& selector,
        int maxWidth, const aila::inference::SamplingInput* sampling,
        int maxSeqLen, bool hasVisionSpans) override {
        (void)hasVisionSpans;
        auto& qs = static_cast<Qwen4ExpSpecSessionState&>(state);
        auto& q4eSession = static_cast<Qwen4ExpBnb4Backend::Session&>(session);

        if (dflash2_) {
            bool rejected = false;
            aila::DFlash2DraftSamplingParams dfSample{};
            const auto* dfSamplePtr = BuildDFlash2SamplingParams(
                backend_.vocab_size(), sampling, dfSample, &rejected);
            if (rejected) return std::nullopt;

            const int curLen = q4eSession.CurrentLength();
            const int blockSize = dflash2_->Config().block_size;
            if (!qs.dflash2State || !qs.dflash2Valid || qs.dflash2State->prefix_len != curLen ||
                curLen < 1 || curLen + 2 > maxSeqLen) {
                return std::nullopt;
            }
            // Same boundary as MTP: the whole four-token QSA block must be past the explicit MRoPE prompt.
            if (!q4eSession.CanReplayTextSuffix()) return std::nullopt;
            const int effWidth = std::min(maxWidth > 0 ? maxWidth : blockSize,
                                          std::min(blockSize, maxSeqLen - curLen));
            if (effWidth < 2) return std::nullopt;
            const auto isStop = [&](int32_t tok) {
                return selector ? !selector(static_cast<int>(tok)) : false;
            };
            const auto step = dflash2_->StepQwen4Exp(
                ctx, backend_, q4eSession, *qs.dflash2State,
                pendingToken, effWidth, isStop, dfSamplePtr);
            if (step.emitted_tokens.empty()) return std::nullopt;
            return BuildWindowResultFromStep(step, q4eSession.CurrentLength());
        }

        if (mtp_) {
            if (!qs.mtpState || !qs.mtpState->valid || qs.mtpState->length != q4eSession.CurrentLength() ||
                !q4eSession.CanReplayTextSuffix() ||
                q4eSession.CurrentLength() < 1 || q4eSession.CurrentLength() + 2 > mtp_->Capacity()) {
                return std::nullopt;
            }
            const int effWidth = maxWidth > 0
                ? std::min(maxWidth, mtp_->MaxWidth())
                : mtp_->MaxWidth();
            backend_.LogSessionBoundary(ctx, session, &state, "win-pre", effWidth, -1, pendingToken);
            auto window = mtp_->ForwardWindow(q4eSession, *qs.mtpState, pendingToken, selector, effWidth, sampling);
            backend_.LogSessionBoundary(ctx, session, &state, "win-post", effWidth, -1, window.tokenId);
            return window;
        }
        return std::nullopt;
    }

    void SuspendState(Context& ctx, ISpeculativeSessionState& state) override {
        auto& qs = static_cast<Qwen4ExpSpecSessionState&>(state);
        if (mtp_ && qs.mtpState) {
            mtp_->SuspendState(*qs.mtpState);
        }
        if (dflash2_ && qs.dflash2State) {
            dflash2_->SuspendState(ctx, *qs.dflash2State);
        }
    }

    void ResumeState(Context& ctx, ISpeculativeSessionState& state) override {
        auto& qs = static_cast<Qwen4ExpSpecSessionState&>(state);
        if (mtp_ && qs.mtpState) {
            mtp_->ResumeState(*qs.mtpState);
        }
        if (dflash2_ && qs.dflash2State) {
            dflash2_->ResumeState(ctx, *qs.dflash2State);
        }
    }

    size_t EstimatePdDraftBytes(const IBackendSession& session,
                                const ISpeculativeSessionState& state) const override {
        const int curLen = session.CurrentLength();
        if (curLen <= 0) return 0;
        const auto& qs = static_cast<const Qwen4ExpSpecSessionState&>(state);
        if (dflash2_ && qs.dflash2State && qs.dflash2Valid && qs.dflash2State->prefix_len == curLen) {
            return dflash2_->EstimatePdDraftBytes(*qs.dflash2State);
        }
        if (mtp_ && qs.mtpState && qs.mtpState->valid && qs.mtpState->length == curLen) {
            return mtp_->EstimatePdDraftBytes(*qs.mtpState);
        }
        return 0;
    }

    size_t ExportPdDraftState(Context& ctx, const IBackendSession& session,
                              const ISpeculativeSessionState& state,
                              void* dst, size_t capacity,
                              uint32_t* outHeaderFlag) const override {
        if (outHeaderFlag) *outHeaderFlag = 0;
        const int curLen = session.CurrentLength();
        if (curLen <= 0 || !dst || capacity == 0) return 0;
        const auto& qs = static_cast<const Qwen4ExpSpecSessionState&>(state);
        if (dflash2_ && qs.dflash2State && qs.dflash2Valid && qs.dflash2State->prefix_len == curLen) {
            const size_t w = dflash2_->ExportPdDraftState(ctx, *qs.dflash2State, dst, capacity);
            if (w > 0 && outHeaderFlag) *outHeaderFlag = Qwen4ExpBnb4Backend::kPdFlagHasDFlash2Draft;
            return w;
        }
        if (mtp_ && qs.mtpState && qs.mtpState->valid && qs.mtpState->length == curLen) {
            const size_t w = mtp_->ExportPdDraftState(*qs.mtpState, dst, capacity);
            if (w > 0 && outHeaderFlag) *outHeaderFlag = Qwen4ExpBnb4Backend::kPdFlagHasMtpDraft;
            return w;
        }
        return 0;
    }

    void ImportPdDraftState(Context& ctx, ISpeculativeSessionState& state,
                            const void* tailSrc, size_t tailAvail,
                            uint32_t headerFlags, int importedLen) override {
        auto& qs = static_cast<Qwen4ExpSpecSessionState&>(state);
        if (mtp_ && qs.mtpState) {
            bool ok = false;
            if (importedLen > 0 && tailSrc && tailAvail > 0 &&
                (headerFlags & Qwen4ExpBnb4Backend::kPdFlagHasMtpDraft) != 0) {
                ok = mtp_->ImportPdDraftState(*qs.mtpState, tailSrc, tailAvail, importedLen);
            }
            if (!ok) {
                mtp_->RestoreSnapshot(*qs.mtpState, 0);
                mtp_->SyncDraftQueue();
                if (importedLen > 0) {
                    qs.mtpState->length = importedLen;
                    qs.mtpState->valid = false;
                }
            }
        }
        if (dflash2_ && qs.dflash2State) {
            bool ok = false;
            if (importedLen > 0 && tailSrc && tailAvail > 0 &&
                (headerFlags & Qwen4ExpBnb4Backend::kPdFlagHasDFlash2Draft) != 0) {
                ok = dflash2_->ImportPdDraftState(ctx, *qs.dflash2State, tailSrc, tailAvail, importedLen);
            }
            if (ok) {
                qs.dflash2Valid = true;
            } else {
                dflash2_->RestoreSnapshot(ctx, *qs.dflash2State, 0, false);
                dflash2_->SyncDraftQueue();
                qs.dflash2Valid = false;
            }
        } else if (qs.dflash2State) {
            qs.dflash2State->Reset();
            qs.dflash2Valid = false;
        }
    }

    bool SupportsPipelinePingPong() const noexcept override {
        return backend_.SupportsPipelinePingPong();
    }

    void ExecutePipelinePingPongStep(
        Context& headCtx,
        const std::vector<SpecDecodeRowInput>& stage0Rows, uint32_t stage0Slot,
        const std::vector<SpecDecodeRowInput>& tailRows, uint32_t tailSlot,
        int vocabSize, int* headTokenIdsDevice,
        std::vector<SpecDecodeRowOutput>& tailResults) override {
        backend_.ExecutePipelinePingPongStep(
            headCtx, stage0Rows, stage0Slot, tailRows, tailSlot,
            vocabSize, headTokenIdsDevice, tailResults);
    }

    bool SupportsPipelineSpecPingPong() const noexcept override {
        return backend_.SupportsPipelinePingPong() && (dflash2_ != nullptr || mtp_ != nullptr);
    }

    bool IsSpecWindowValid(const IBackendSession& session,
                           const ISpeculativeSessionState* state,
                           int maxSeqLen) const noexcept override {
        if (!SupportsPipelineSpecPingPong() || !state) return false;
        const auto& qs = static_cast<const Qwen4ExpSpecSessionState&>(*state);
        const auto& q4eSession = static_cast<const Qwen4ExpBnb4Backend::Session&>(session);
        const int curLen = q4eSession.PipelineTailLength();
        if (curLen < 1 || curLen + 2 > maxSeqLen) return false;
        if (dflash2_) {
            return qs.dflash2State && qs.dflash2Valid &&
                   qs.dflash2State->prefix_len == curLen &&
                   !q4eSession.HasVisionOrMrope();
        }
        if (mtp_) {
            return qs.mtpState && qs.mtpState->valid &&
                   qs.mtpState->length == curLen &&
                   q4eSession.CanReplayTextSuffix() &&
                   curLen + 2 <= mtp_->Capacity();
        }
        return false;
    }

    struct SpecPingPongPool {
        Qwen4ExpSpeculativeAdapter* owner = nullptr;
        bool isDFlash2 = false;
        std::unordered_map<IBackendSession*, aila::DFlash2SpecSessionCtx> dfCtxs;
        std::unordered_map<IBackendSession*, Qwen4ExpMtpRuntime::SpecSessionCtx> mtpCtxs;
        std::array<aila::DFlash2PendingStage0Rollback, 2> pendingDfRb{};
        std::array<Qwen4ExpMtpRuntime::PendingStage0Rollback, 2> pendingMtpRb{};
        std::array<int, 2> inflightChunk{0, 0};

        void FlushAllStage0Rollbacks() noexcept {
            if (!owner) return;
            if (isDFlash2 && owner->dflash2_) {
                for (uint32_t s = 0; s < 2; ++s) {
                    if (pendingDfRb[s].valid) {
                        try { owner->dflash2_->FlushQwen4ExpSpecStage0Rollback(s, pendingDfRb[s]); } catch (...) {}
                        pendingDfRb[s].valid = false;
                    }
                }
            } else if (!isDFlash2 && owner->mtp_) {
                for (uint32_t s = 0; s < 2; ++s) {
                    if (pendingMtpRb[s].valid) {
                        try { owner->mtp_->FlushSpecStage0Rollback(s, pendingMtpRb[s]); } catch (...) {}
                        pendingMtpRb[s].valid = false;
                    }
                }
            }
        }

        ~SpecPingPongPool() { FlushAllStage0Rollbacks(); }
    };

    std::shared_ptr<void> BeginPipelineSpecPingPong(
        const std::vector<IBackendSession*>& members) override {
        if (!SupportsPipelineSpecPingPong()) {
            throw std::runtime_error("Qwen4Exp PP spec ping-pong is not enabled");
        }
        auto pool = std::make_shared<SpecPingPongPool>();
        pool->owner = this;
        pool->isDFlash2 = (dflash2_ != nullptr);
        for (auto* s : members) {
            if (pool->isDFlash2) {
                pool->dfCtxs[s] = aila::DFlash2SpecSessionCtx{};
            } else {
                pool->mtpCtxs[s] = Qwen4ExpMtpRuntime::SpecSessionCtx{};
            }
        }
        return pool;
    }

    std::optional<aila::inference::DecodeWindowResult> ExecutePipelineSpecPingPongBeat(
        Context& headCtx, void* poolHandle,
        const SpecPingPongRowInput* stage0In, uint32_t stage0Slot,
        const SpecPingPongRowInput* tailIn, uint32_t tailSlot,
        const std::vector<SpecPingPongRowInput>& preludeDrafts,
        int maxSeqLen, int vocabSize) override {
        auto* pool = static_cast<SpecPingPongPool*>(poolHandle);
        if (!pool || pool->owner != this) {
            throw std::invalid_argument("Invalid PP spec ping-pong pool handle");
        }
        IBackendSession* s0Sess = stage0In ? stage0In->session : nullptr;
        IBackendSession* tailSess = tailIn ? tailIn->session : nullptr;
        try {
            if (!s0Sess && !tailSess) {
                pool->FlushAllStage0Rollbacks();
                return std::nullopt;
            }
            if (pool->isDFlash2) {
                auto& df = *dflash2_;
                const int B = df.Config().block_size;
                int s0Chunk = 0;
                if (s0Sess) {
                    auto& q4eS0 = static_cast<Qwen4ExpBnb4Backend::Session&>(*s0Sess);
                    auto& qs0 = static_cast<Qwen4ExpSpecSessionState&>(*stage0In->specState);
                    auto& s0Ctx = pool->dfCtxs[s0Sess];
                    if (!s0Ctx.has_draft) {
                        aila::DFlash2DraftSamplingParams dfSamp{};
                        const auto* dfSampPtr = BuildDFlash2SamplingParams(vocabSize, stage0In->sampling, dfSamp);
                        df.DraftQwen4ExpSpecPingPong(
                            backend_, q4eS0, *qs0.dflash2State,
                            stage0In->pendingToken, dfSampPtr, s0Ctx);
                    }
                    const bool s0Sample = stage0In->sampling && stage0In->sampling->config.do_sample;
                    const int curLen = q4eS0.PipelineTailLength();
                    const int maxEmit = std::min(stage0In->maxEmitTokens, std::max(0, maxSeqLen - curLen));
                    s0Chunk = df.ChooseQwen4ExpVerifyChunk(s0Ctx, maxEmit, s0Sample);
                    if (s0Chunk < 2) s0Chunk = 2;
                    pool->inflightChunk[stage0Slot] = s0Chunk;
                }

                std::optional<aila::inference::DecodeWindowResult> tailResult;
                auto runTailFn = [&]() {
                    if (tailSess) {
                        auto& q4eTail = static_cast<Qwen4ExpBnb4Backend::Session&>(*tailSess);
                        auto& tailCtx = pool->dfCtxs[tailSess];
                        const int tailChunk = pool->inflightChunk[tailSlot];
                        aila::DFlash2DraftSamplingParams dfSamp{}, nextDfSamp{};
                        const auto* dfSampPtr = BuildDFlash2SamplingParams(vocabSize, tailIn->sampling, dfSamp);
                        const auto* nextDfSampPtr = BuildDFlash2SamplingParams(vocabSize, tailIn->nextSampling, nextDfSamp);
                        const int curLen = q4eTail.PipelineTailLength();
                        const int effMaxEmit = std::min(tailIn->maxEmitTokens, std::min(B, std::max(0, maxSeqLen - curLen)));
                        const auto isStop = [&](int32_t tok) {
                            return tailIn->acceptToken ? !tailIn->acceptToken(static_cast<int>(tok)) : false;
                        };
                        aila::DFlash2PendingStage0Rollback outRb{};
                        const auto step = df.RunQwen4ExpSpecStageTailAndDraft(
                            backend_, tailCtx, tailChunk, tailSlot, effMaxEmit, isStop, dfSampPtr,
                            outRb, tailIn->draftNextIfContinuing, nextDfSampPtr);
                        pool->pendingDfRb[tailSlot] = outRb;
                        if (!step.emitted_tokens.empty()) {
                            tailResult = BuildWindowResultFromStep(step, q4eTail.PipelineTailLength());
                        }
                    } else {
                        for (const auto& pd : preludeDrafts) {
                            if (!pd.session || !pd.specState) continue;
                            auto& pCtx = pool->dfCtxs[pd.session];
                            if (!pCtx.has_draft) {
                                auto& q4ePd = static_cast<Qwen4ExpBnb4Backend::Session&>(*pd.session);
                                auto& qPd = static_cast<Qwen4ExpSpecSessionState&>(*pd.specState);
                                aila::DFlash2DraftSamplingParams dfSamp{};
                                const auto* dfSampPtr = BuildDFlash2SamplingParams(vocabSize, pd.sampling, dfSamp);
                                df.DraftQwen4ExpSpecPingPong(
                                    backend_, q4ePd, *qPd.dflash2State,
                                    pd.pendingToken, dfSampPtr, pCtx);
                            }
                        }
                    }
                };

                const bool runTailWorker = (tailSess != nullptr || !preludeDrafts.empty());
                const bool runStage0 = (s0Sess != nullptr);
                const bool tailOnly = (!runStage0 && tailSess != nullptr);
                backend_.PipelineChannel()->RunTwoStageBeat(
                    runStage0, runStage0 ? runTailWorker : tailOnly,
                    [&]() {
                        auto& s0Ctx = pool->dfCtxs[s0Sess];
                        df.RunQwen4ExpSpecStage0(
                            headCtx, backend_, s0Ctx, s0Chunk, stage0Slot,
                            &pool->pendingDfRb[stage0Slot]);
                        pool->pendingDfRb[stage0Slot].valid = false;
                    },
                    runTailFn);
                if (tailOnly) {
                    pool->FlushAllStage0Rollbacks();
                }
                return tailResult;
            } else {
                auto& mtp = *mtp_;
                if (s0Sess) {
                    auto& q4eS0 = static_cast<Qwen4ExpBnb4Backend::Session&>(*s0Sess);
                    auto& qs0 = static_cast<Qwen4ExpSpecSessionState&>(*stage0In->specState);
                    auto& s0Ctx = pool->mtpCtxs[s0Sess];
                    if (!s0Ctx.hasDraft) {
                        const int effW = stage0In->maxEmitTokens > 0
                            ? std::min(stage0In->maxEmitTokens, mtp.ConfiguredWidth())
                            : mtp.ConfiguredWidth();
                        mtp.DraftForSpecPingPong(
                            q4eS0, *qs0.mtpState,
                            stage0In->pendingToken, effW, stage0In->sampling, s0Ctx);
                    }
                }

                std::optional<aila::inference::DecodeWindowResult> tailResult;
                auto runTailFn = [&]() {
                    if (tailSess) {
                        auto& q4eTail = static_cast<Qwen4ExpBnb4Backend::Session&>(*tailSess);
                        auto& qTail = static_cast<Qwen4ExpSpecSessionState&>(*tailIn->specState);
                        auto& tailCtx = pool->mtpCtxs[tailSess];
                        Qwen4ExpMtpRuntime::PendingStage0Rollback outRb{};
                        tailResult = mtp.RunSpecStageTailAndDraft(
                            q4eTail, *qTail.mtpState, tailCtx, tailSlot,
                            tailIn->acceptToken, tailIn->sampling, outRb,
                            tailIn->draftNextIfContinuing, tailIn->nextMaxEmitTokens, tailIn->nextSampling);
                        pool->pendingMtpRb[tailSlot] = outRb;
                    } else {
                        for (const auto& pd : preludeDrafts) {
                            if (!pd.session || !pd.specState) continue;
                            auto& pCtx = pool->mtpCtxs[pd.session];
                            if (!pCtx.hasDraft) {
                                auto& q4ePd = static_cast<Qwen4ExpBnb4Backend::Session&>(*pd.session);
                                auto& qPd = static_cast<Qwen4ExpSpecSessionState&>(*pd.specState);
                                const int effW = pd.maxEmitTokens > 0
                                    ? std::min(pd.maxEmitTokens, mtp.ConfiguredWidth())
                                    : mtp.ConfiguredWidth();
                                mtp.DraftForSpecPingPong(
                                    q4ePd, *qPd.mtpState,
                                    pd.pendingToken, effW, pd.sampling, pCtx);
                            }
                        }
                    }
                };

                const bool runTailWorker = (tailSess != nullptr || !preludeDrafts.empty());
                const bool runStage0 = (s0Sess != nullptr);
                const bool tailOnly = (!runStage0 && tailSess != nullptr);
                backend_.PipelineChannel()->RunTwoStageBeat(
                    runStage0, runStage0 ? runTailWorker : tailOnly,
                    [&]() {
                        auto& q4eS0 = static_cast<Qwen4ExpBnb4Backend::Session&>(*s0Sess);
                        auto& s0Ctx = pool->mtpCtxs[s0Sess];
                        mtp.RunSpecStage0(q4eS0, s0Ctx, stage0Slot, &pool->pendingMtpRb[stage0Slot]);
                        pool->pendingMtpRb[stage0Slot].valid = false;
                    },
                    runTailFn);
                if (tailOnly) {
                    pool->FlushAllStage0Rollbacks();
                }
                return tailResult;
            }
        } catch (...) {
            pool->FlushAllStage0Rollbacks();
            throw;
        }
    }

    void ResetStats() override {
        if (mtp_) mtp_->ResetStats();
        if (dflash2_) dflash2_->ResetStats();
    }

    // --- Legacy single-session InferenceEngine hooks ---
    bool LegacyMtpPrefillEligible(int nextEndPos) const noexcept override {
        return mtp_ && legacyMtpState_ && legacyMtpState_->valid &&
               nextEndPos <= mtp_->Capacity();
    }

    void LegacyBeforeForward(Context& ctx, const int* hostTokens, int startPos, int sliceLen) override {
        (void)ctx;
        if (mtp_ && legacyMtpState_ && backend_.is_pipeline_head() &&
            legacyMtpState_->valid && legacyMtpState_->length == startPos &&
            startPos + sliceLen <= mtp_->Capacity() && sliceLen > 1 && hostTokens != nullptr) {
            auto* st = legacyMtpState_.get();
            backend_.SetPpTailHidden4Hook(
                [this, st, startPos, hostTokens, sliceLen](int chunkOff, int chunkLen, bool isLast) {
                    mtp_->ConsumePipelinedPrefillChunk(
                        *st, startPos, hostTokens, sliceLen, chunkOff, chunkLen, isLast);
                });
            ppMtpHookActive_ = true;
        }
    }

    void LegacyEndForward() noexcept override {
        if (ppMtpHookActive_) {
            backend_.SetPpTailHidden4Hook({});
            ppMtpHookActive_ = false;
        }
    }

    void LegacyAfterForward(Context& ctx, int startPos, const std::vector<int>& sliceTokens) override {
        if (mtp_ && legacyMtpState_) {
            mtp_->AfterForward(*legacyMtpState_, startPos, sliceTokens);
            if (legacyMtpState_->valid &&
                backend_.DefaultSessionForSpeculative(ctx).HasSnapshotAt(legacyMtpState_->length)) {
                mtp_->SaveSnapshot(*legacyMtpState_);
            }
            mtp_->SyncDraftQueue();
        }
    }

    void LegacyRestoreSnapshot(int length) override {
        if (mtp_ && legacyMtpState_) {
            mtp_->RestoreSnapshot(*legacyMtpState_, length);
        }
    }

    void LegacyInvalidateMtp() noexcept override {
        if (legacyMtpState_) {
            legacyMtpState_->valid = false;
        }
    }

    void LegacyResetState() override {
        if (legacyDfState_) legacyDfState_->Reset();
        if (mtp_ && legacyMtpState_) {
            mtp_->RestoreSnapshot(*legacyMtpState_, 0);
            mtp_->SyncDraftQueue();
        }
    }

    int32_t LegacyDFlash2Prefill(
        Context& ctx, const std::vector<int32_t>& promptIds,
        const GenerationConfig* samplingCfg, std::mt19937* rng) override {
        if (!dflash2_) throw std::runtime_error("DFlash2 is not active");
        EnsureLegacyDfState(ctx);
        auto& sess = backend_.DefaultSessionForSpeculative(ctx);
        aila::DFlash2DraftSamplingParams dfSamp{};
        const auto* dfSampPtr = BuildLegacyDFlash2SamplingParams(
            backend_.vocab_size(), samplingCfg, rng, /*greedyFastPath=*/false, dfSamp);
        return dflash2_->PrefillQwen4Exp(ctx, backend_, sess, *legacyDfState_, promptIds, dfSampPtr);
    }

    LegacyDFlash2StepOutput LegacyDFlash2Step(
        Context& ctx, int32_t anchorToken, int remainingBudget,
        const std::function<bool(int32_t)>& isEos,
        const GenerationConfig* samplingCfg, std::mt19937* rng,
        bool greedyFastPath) override {
        if (!dflash2_) throw std::runtime_error("DFlash2 is not active");
        EnsureLegacyDfState(ctx);
        auto& sess = backend_.DefaultSessionForSpeculative(ctx);
        aila::DFlash2DraftSamplingParams dfSamp{};
        const auto* dfSampPtr = BuildLegacyDFlash2SamplingParams(
            backend_.vocab_size(), samplingCfg, rng, greedyFastPath, dfSamp);
        const auto step = dflash2_->StepQwen4Exp(
            ctx, backend_, sess, *legacyDfState_,
            anchorToken, remainingBudget, isEos, dfSampPtr);
        LegacyDFlash2StepOutput out{};
        out.emitted_tokens = step.emitted_tokens;
        out.next_anchor = step.next_anchor;
        out.stopped_eos = step.stopped_eos;
        out.stopped_budget = step.stopped_budget;
        return out;
    }

    std::string LegacyDFlash2StatsSummary() const override {
        return dflash2_ ? dflash2_->Stats().FormatSummary() : std::string{};
    }

    int LegacyMtpSelectFirstToken() override {
        if (!mtp_) return -1;
        return static_cast<int>(mtp_->Select(1)[0].index);
    }

    bool LegacyMtpWindowReady(Context& ctx, int& outAvailWidth, int remainingTokens) override {
        outAvailWidth = 0;
        if (!mtp_) return false;
        EnsureLegacyMtpState();
        if (!legacyMtpState_ || !legacyMtpState_->valid) return false;
        const int curLen = backend_.get_current_context_len();
        if (legacyMtpState_->length != curLen) return false;
        const int cap = mtp_->Capacity();
        if (curLen < 1 || curLen + 2 > cap) return false;
        auto& sess = backend_.DefaultSessionForSpeculative(ctx);
        if (!sess.CanReplayTextSuffix()) return false;
        outAvailWidth = std::min({mtp_->MaxWidth(), remainingTokens, cap - curLen});
        return outAvailWidth >= 2;
    }

    aila::inference::DecodeWindowResult LegacyMtpForwardWindow(
        Context& ctx, int pendingToken,
        const aila::inference::DecodeWindowSelector& selector,
        int availWidth, const aila::inference::SamplingInput* sampling) override {
        if (!mtp_) throw std::runtime_error("MTP is not active");
        EnsureLegacyMtpState();
        auto& sess = backend_.DefaultSessionForSpeculative(ctx);
        return mtp_->ForwardWindow(sess, *legacyMtpState_, pendingToken, selector, availWidth, sampling);
    }

    void LegacyWarmupMtp(Context& ctx, const int* warmupIdsDevice, const int* warmupIdsHost) override {
        if (!mtp_) return;
        EnsureLegacyMtpState();
        if (!legacyMtpState_) return;
        backend_.reset();
        legacyMtpState_->length = 0;
        legacyMtpState_->valid = true;
        std::vector<int> seed{warmupIdsHost[0], warmupIdsHost[1]};
        ForwardOptions opts{};
        opts.host_token_ids = warmupIdsHost;
        (void)backend_.forward(ctx, warmupIdsDevice, 2, opts);
        mtp_->AfterForward(*legacyMtpState_, 0, seed);
        auto& sess = backend_.DefaultSessionForSpeculative(ctx);
        (void)mtp_->ForwardWindow(sess, *legacyMtpState_, warmupIdsHost[0],
                                  [](int) { return false; }, 2, nullptr);
        for (int w = 2; w <= mtp_->MaxWidth(); ++w) {
            if (sess.CurrentLength() + w <= mtp_->Capacity()) {
                mtp_->ForceWidth(w);
                (void)mtp_->ForwardWindow(sess, *legacyMtpState_, warmupIdsHost[0],
                                          [](int) { return true; }, w, nullptr);
            }
        }
        mtp_->ForceWidth(0);
        mtp_->ResetStats();
        backend_.reset();
        mtp_->RestoreSnapshot(*legacyMtpState_, 0);
        mtp_->SyncDraftQueue();
    }

    void InitLegacyMtpStateIfNeeded() {
        EnsureLegacyMtpState();
    }

private:
    void EnsureLegacyDfState(Context& ctx) {
        if (!legacyDfState_ && dflash2_) {
            legacyDfState_ = dflash2_->CreateState(ctx, maxSeqLen_);
        }
    }

    void EnsureLegacyMtpState() {
        if (!legacyMtpState_ && mtp_) {
            legacyMtpState_ = mtp_->CreateState();
        }
    }

    Context& ctx_;
    Qwen4ExpBnb4Backend& backend_;
    std::unique_ptr<Qwen4ExpMtpRuntime> mtp_;
    std::unique_ptr<aila::DFlash2Runtime> dflash2_;
    std::unique_ptr<Qwen4ExpMtpRuntime::State> legacyMtpState_;
    std::unique_ptr<aila::DFlash2DraftModel::State> legacyDfState_;
    Tensor tailSampledId_;
    int maxSeqLen_ = 0;
    size_t dflash2SessionKvBytes_ = 0;
    bool ppMtpHookActive_ = false;
};

// MuseGlimmer BNB4/INT4Sym speculative adapter supporting DFlash2, PP Spec Ping-Pong,
// and batched DFlash2 verify (RunMuseVerifyBatchRound).
class MuseGlimmerBnb4SpeculativeAdapter final : public ISpeculativeCapability {
public:
    MuseGlimmerBnb4SpeculativeAdapter(Context& ctx,
                                      MuseGlimmerBnb4Backend& backend,
                                      std::unique_ptr<aila::DFlash2Runtime> dflash2,
                                      int maxSeqLen,
                                      size_t sessionKvBytes)
        : ctx_(ctx),
          backend_(backend),
          dflash2_(std::move(dflash2)),
          maxSeqLen_(maxSeqLen),
          sessionKvBytes_(sessionKvBytes) {}

    ~MuseGlimmerBnb4SpeculativeAdapter() override { Shutdown(); }

    void Shutdown() noexcept override {
        if (!dflash2_) return;
        try { dflash2_->SyncPendingL0(); } catch (...) {}
        try { dflash2_->SyncDraftQueue(); } catch (...) {}
        legacyState_.reset();
        dflash2_.reset();
    }

    bool HasDFlash2() const noexcept override { return dflash2_ != nullptr; }
    bool SupportsDecodeWindow() const noexcept override { return dflash2_ != nullptr; }
    int MaxDecodeWindowWidth() const noexcept override {
        return dflash2_ ? dflash2_->Config().block_size : 1;
    }
    int DFlash2BlockSize() const noexcept override {
        return dflash2_ ? dflash2_->Config().block_size : 1;
    }

    std::unique_ptr<ISpeculativeSessionState> CreateSessionState(
        Context& ctx, int maxSeqLen) override {
        auto s = std::make_unique<DFlash2SessionState>();
        if (dflash2_) {
            s->state = dflash2_->CreateState(ctx, maxSeqLen);
        }
        return s;
    }

    size_t SessionStateBytes(const ISpeculativeSessionState* state) const noexcept override {
        return state ? state->DeviceBytes() : 0;
    }

    void SyncPendingL0() override {
        if (dflash2_) dflash2_->SyncPendingL0();
    }
    void SyncPendingL0NoThrow() noexcept override {
        if (dflash2_) {
            try { dflash2_->SyncPendingL0(); } catch (...) {}
        }
    }
    void SyncDraftQueue() override {
        if (dflash2_) dflash2_->SyncDraftQueue();
    }
    void SyncDraftQueueNoThrow() noexcept override {
        if (dflash2_) {
            try { dflash2_->SyncDraftQueue(); } catch (...) {}
        }
    }

    void OnSessionReset(Context& ctx, ISpeculativeSessionState& state) override {
        auto& ds = static_cast<DFlash2SessionState&>(state);
        if (dflash2_ && ds.state) {
            dflash2_->RestoreSnapshot(ctx, *ds.state, 0, false);
            dflash2_->SyncDraftQueue();
        } else if (ds.state) {
            ds.state->Reset();
        }
        ds.valid = false;
    }

    void OnSessionTruncate(Context& ctx, ISpeculativeSessionState& state, int restoredLen) override {
        auto& ds = static_cast<DFlash2SessionState&>(state);
        if (dflash2_ && ds.state) {
            const bool ok = dflash2_->RestoreSnapshot(ctx, *ds.state, restoredLen, ds.valid);
            ds.valid = (restoredLen > 0) && ok;
        }
    }

    void OnSessionDestroy(uint64_t sessionId, ISpeculativeSessionState* state) noexcept override {
        (void)sessionId;
        if (dflash2_) {
            try { dflash2_->SyncPendingL0(); } catch (...) {}
            try { dflash2_->SyncDraftQueue(); } catch (...) {}
        }
        if (state) {
            auto& ds = static_cast<DFlash2SessionState&>(*state);
            ds.state.reset();
        }
    }

    void OnVisionApplied(const IBackendSession& session, ISpeculativeSessionState& state, int curLen) noexcept override {
        auto& ds = static_cast<DFlash2SessionState&>(state);
        if (ds.state && (!session.VisionTextReplayEnabled() || ds.state->prefix_len != curLen)) {
            ds.valid = false;
        }
    }

    bool BeginForwardHook(Context& ctx, IBackendSession& session,
                          ISpeculativeSessionState& state,
                          const int* hostTokens, int count, int startPos,
                          bool visionActive, bool legacyPrefillLogits,
                          int prefillRemaining = -1) override {
        (void)session;
        (void)hostTokens;
        auto& ds = static_cast<DFlash2SessionState&>(state);
        if (!dflash2_ || !ds.state) return false;
        const bool contiguous = (startPos == 0) || (ds.valid && ds.state->prefix_len == startPos);
        // Muse DFlash-2 only uses the trailing sliding_window (<=2048) tokens; skipping
        // intermediate chunk captures saves work on long prompts and allows intra-prefill yield.
        const bool needCapture = (prefillRemaining < 0) || (prefillRemaining <= 2048);
        if (needCapture && !visionActive && contiguous && !legacyPrefillLogits) {
            dflash2_->BeginAuxCapture(ctx, backend_, count);
            return true;
        }
        return false;
    }

    void EndForwardHook() noexcept override {
        if (dflash2_) dflash2_->EndAuxCapture(backend_);
    }

    void AfterForwardHook(Context& ctx, IBackendSession& session,
                          ISpeculativeSessionState& state,
                          const std::vector<int>& tokenIds, int startPos,
                          bool auxCaptured) override {
        (void)session;
        auto& ds = static_cast<DFlash2SessionState&>(state);
        if (!dflash2_ || !ds.state) return;
        if (auxCaptured) {
            if (startPos == 0) ds.state->Reset();
            dflash2_->CommitAuxCapture(ctx, *ds.state, startPos, static_cast<int>(tokenIds.size()));
            ds.state->RecordTokens(startPos, tokenIds.data(), static_cast<int>(tokenIds.size()));
            ds.valid = true;
        } else {
            ds.valid = false;
        }
    }

    std::optional<aila::inference::DecodeWindowResult> ForwardWindow(
        Context& ctx, IBackendSession& session, ISpeculativeSessionState& state,
        int pendingToken, const aila::inference::DecodeWindowSelector& selector,
        int maxWidth, const aila::inference::SamplingInput* sampling,
        int maxSeqLen, bool hasVisionSpans) override {
        (void)hasVisionSpans;
        if (!dflash2_) return std::nullopt;
        bool rejected = false;
        aila::DFlash2DraftSamplingParams dfSample{};
        const auto* dfSamplePtr = BuildDFlash2SamplingParams(
            backend_.vocab_size(), sampling, dfSample, &rejected);
        if (rejected) return std::nullopt;

        auto& ds = static_cast<DFlash2SessionState&>(state);
        auto& typedSession = static_cast<MuseGlimmerBnb4Backend::Session&>(session);
        const int curLen = typedSession.CurrentLength();
        const int blockSize = dflash2_->Config().block_size;
        if (!ds.state || !ds.valid || ds.state->prefix_len != curLen ||
            curLen < 1 || curLen + 2 > maxSeqLen) {
            return std::nullopt;
        }
        const int effWidth = std::min(maxWidth > 0 ? maxWidth : blockSize,
                                      std::min(blockSize, maxSeqLen - curLen));
        if (effWidth < 2) return std::nullopt;
        const auto isStop = [&](int32_t tok) {
            return selector ? !selector(static_cast<int>(tok)) : false;
        };
        const auto step = dflash2_->StepMuse(ctx, backend_, typedSession, *ds.state,
                                             pendingToken, effWidth, isStop, dfSamplePtr);
        if (step.emitted_tokens.empty()) return std::nullopt;
        return BuildWindowResultFromStep(step, typedSession.CurrentLength());
    }

    bool SupportsPipelineSpecPingPong() const noexcept override {
        return backend_.SupportsPipelinePingPong() && dflash2_ != nullptr;
    }

    bool SupportsPipelineSpecBatchVerify() const noexcept override {
        return SupportsPipelineSpecPingPong() && backend_.SupportsVerifyBatch();
    }

    bool IsSpecWindowValid(const IBackendSession& session,
                           const ISpeculativeSessionState* state,
                           int maxSeqLen) const noexcept override {
        if (!SupportsPipelineSpecPingPong() || !state) return false;
        const auto& ds = static_cast<const DFlash2SessionState&>(*state);
        const auto& typedSession = static_cast<const MuseGlimmerBnb4Backend::Session&>(session);
        const int curLen = typedSession.PipelineTailLength();
        return ds.state && ds.valid && ds.state->prefix_len == curLen &&
               curLen >= 1 && curLen + 2 <= maxSeqLen;
    }

    struct MuseSpecPingPongPool {
        MuseGlimmerBnb4SpeculativeAdapter* owner = nullptr;
        std::unordered_map<IBackendSession*, aila::DFlash2SpecSessionCtx> dfCtxs;
        std::array<aila::DFlash2PendingStage0Rollback, 2> pendingDfRb{};
        std::array<std::vector<aila::DFlash2PendingStage0Rollback>, 2> pendingBatchRb{};
        std::array<std::vector<int>, 2> pendingBatchChunk{};
        std::array<int, 2> inflightChunk{0, 0};

        void FlushAllStage0Rollbacks() noexcept {
            if (!owner || !owner->dflash2_) return;
            for (uint32_t s = 0; s < 2; ++s) {
                if (pendingDfRb[s].valid) {
                    try {
                        owner->dflash2_->FlushMuseSpecStage0Rollback(owner->backend_, pendingDfRb[s]);
                    } catch (...) {}
                    pendingDfRb[s].valid = false;
                }
                for (auto& rb : pendingBatchRb[s]) {
                    if (rb.valid) {
                        try {
                            owner->dflash2_->FlushMuseSpecStage0Rollback(owner->backend_, rb);
                        } catch (...) {}
                        rb.valid = false;
                    }
                }
                pendingBatchRb[s].clear();
            }
        }

        ~MuseSpecPingPongPool() { FlushAllStage0Rollbacks(); }
    };

    std::shared_ptr<void> BeginPipelineSpecPingPong(
        const std::vector<IBackendSession*>& members) override {
        if (!SupportsPipelineSpecPingPong()) {
            throw std::runtime_error("MuseGlimmer PP spec ping-pong is not enabled");
        }
        auto pool = std::make_shared<MuseSpecPingPongPool>();
        pool->owner = this;
        for (auto* s : members) {
            pool->dfCtxs[s] = aila::DFlash2SpecSessionCtx{};
        }
        return pool;
    }

    std::optional<aila::inference::DecodeWindowResult> ExecutePipelineSpecPingPongBeat(
        Context& headCtx, void* poolHandle,
        const SpecPingPongRowInput* stage0In, uint32_t stage0Slot,
        const SpecPingPongRowInput* tailIn, uint32_t tailSlot,
        const std::vector<SpecPingPongRowInput>& preludeDrafts,
        int maxSeqLen, int vocabSize) override {
        auto* pool = static_cast<MuseSpecPingPongPool*>(poolHandle);
        if (!pool || pool->owner != this) {
            throw std::invalid_argument("Invalid MuseGlimmer PP spec ping-pong pool handle");
        }
        IBackendSession* s0Sess = stage0In ? stage0In->session : nullptr;
        IBackendSession* tailSess = tailIn ? tailIn->session : nullptr;
        try {
            if (!s0Sess && !tailSess) {
                pool->FlushAllStage0Rollbacks();
                return std::nullopt;
            }
            auto& df = *dflash2_;
            const int B = df.Config().block_size;
            int s0Chunk = 0;
            if (s0Sess) {
                auto& mS0 = static_cast<MuseGlimmerBnb4Backend::Session&>(*s0Sess);
                auto& ds0 = static_cast<DFlash2SessionState&>(*stage0In->specState);
                auto& s0Ctx = pool->dfCtxs[s0Sess];
                if (!s0Ctx.has_draft) {
                    aila::DFlash2DraftSamplingParams dfSamp{};
                    const auto* dfSampPtr = BuildDFlash2SamplingParams(vocabSize, stage0In->sampling, dfSamp);
                    df.DraftMuseSpecPingPong(
                        backend_, mS0, *ds0.state,
                        stage0In->pendingToken, dfSampPtr, s0Ctx);
                }
                const int curLen = mS0.PipelineTailLength();
                const int maxEmit = std::min(stage0In->maxEmitTokens, std::max(0, maxSeqLen - curLen));
                s0Chunk = std::clamp(std::min(B, maxEmit), 2, B);
                pool->inflightChunk[stage0Slot] = s0Chunk;
            }

            std::optional<aila::inference::DecodeWindowResult> tailResult;
            auto runTailFn = [&]() {
                if (tailSess) {
                    auto& mTail = static_cast<MuseGlimmerBnb4Backend::Session&>(*tailSess);
                    auto& tailCtx = pool->dfCtxs[tailSess];
                    const int tailChunk = pool->inflightChunk[tailSlot];
                    aila::DFlash2DraftSamplingParams dfSamp{}, nextDfSamp{};
                    const auto* dfSampPtr = BuildDFlash2SamplingParams(vocabSize, tailIn->sampling, dfSamp);
                    const auto* nextDfSampPtr = BuildDFlash2SamplingParams(vocabSize, tailIn->nextSampling, nextDfSamp);
                    const int curLen = mTail.PipelineTailLength();
                    const int effMaxEmit = std::min(tailIn->maxEmitTokens, std::min(B, std::max(0, maxSeqLen - curLen)));
                    const auto isStop = [&](int32_t tok) {
                        return tailIn->acceptToken ? !tailIn->acceptToken(static_cast<int>(tok)) : false;
                    };
                    aila::DFlash2PendingStage0Rollback outRb{};
                    const auto step = df.RunMuseSpecStageTailAndDraft(
                        backend_, tailCtx, tailChunk, tailSlot, effMaxEmit, isStop, dfSampPtr,
                        outRb, tailIn->draftNextIfContinuing, nextDfSampPtr);
                    pool->pendingDfRb[tailSlot] = outRb;
                    if (!step.emitted_tokens.empty()) {
                        tailResult = BuildWindowResultFromStep(step, mTail.PipelineTailLength());
                    }
                } else {
                    for (const auto& pd : preludeDrafts) {
                        if (!pd.session || !pd.specState) continue;
                        auto& pCtx = pool->dfCtxs[pd.session];
                        if (!pCtx.has_draft) {
                            auto& mPd = static_cast<MuseGlimmerBnb4Backend::Session&>(*pd.session);
                            auto& dPd = static_cast<DFlash2SessionState&>(*pd.specState);
                            aila::DFlash2DraftSamplingParams dfSamp{};
                            const auto* dfSampPtr = BuildDFlash2SamplingParams(vocabSize, pd.sampling, dfSamp);
                            df.DraftMuseSpecPingPong(
                                backend_, mPd, *dPd.state,
                                pd.pendingToken, dfSampPtr, pCtx);
                        }
                    }
                }
            };

            const bool runTailWorker = (tailSess != nullptr || !preludeDrafts.empty());
            const bool runStage0 = (s0Sess != nullptr);
            const bool tailOnly = (!runStage0 && tailSess != nullptr);
            if (runStage0 && runTailWorker) {
                backend_.SubmitPipelineTailTask(runTailFn);
                std::exception_ptr s0Err;
                try {
                    auto& s0Ctx = pool->dfCtxs[s0Sess];
                    df.RunMuseSpecStage0(
                        headCtx, backend_, s0Ctx, s0Chunk, stage0Slot,
                        &pool->pendingDfRb[stage0Slot]);
                    pool->pendingDfRb[stage0Slot].valid = false;
                } catch (...) {
                    s0Err = std::current_exception();
                }
                std::exception_ptr tailErr = backend_.WaitPipelineTailTask();
                if (s0Err) std::rethrow_exception(s0Err);
                if (tailErr) std::rethrow_exception(tailErr);
            } else if (runStage0) {
                auto& s0Ctx = pool->dfCtxs[s0Sess];
                df.RunMuseSpecStage0(
                    headCtx, backend_, s0Ctx, s0Chunk, stage0Slot,
                    &pool->pendingDfRb[stage0Slot]);
                pool->pendingDfRb[stage0Slot].valid = false;
            } else if (tailOnly) {
                runTailFn();
                pool->FlushAllStage0Rollbacks();
            }
            return tailResult;
        } catch (...) {
            pool->FlushAllStage0Rollbacks();
            throw;
        }
    }

    std::vector<std::optional<aila::inference::DecodeWindowResult>> ExecutePipelineSpecBatchVerify(
        Context& headCtx,
        void* poolHandle,
        const std::vector<SpecPingPongRowInput>& rows,
        uint32_t slot,
        int maxSeqLen,
        int vocabSize) override {
        auto* pool = static_cast<MuseSpecPingPongPool*>(poolHandle);
        if (!pool || pool->owner != this) {
            throw std::invalid_argument("Invalid MuseGlimmer PP spec batch verify pool handle");
        }
        pool->FlushAllStage0Rollbacks();
        auto& df = *dflash2_;
        const int B = df.Config().block_size;
        const size_t c = rows.size();
        std::vector<aila::DFlash2SpecSessionCtx*> ctxs(c, nullptr);
        std::vector<int> chunks(c, 0);
        std::vector<int> maxEmits(c, 0);
        std::vector<std::function<bool(int32_t)>> isEosFns(c);
        std::vector<aila::DFlash2DraftSamplingParams> sampStorage(c), nextSampStorage(c);
        std::vector<const aila::DFlash2DraftSamplingParams*> samplings(c, nullptr);
        std::vector<const aila::DFlash2DraftSamplingParams*> nextSamplings(c, nullptr);
        std::vector<bool> draftNextFlags(c, false);

        static const int s_vb_max_chunk = std::clamp(
            aila::env::read_int_raw("AILA_MUSE_VB_MAX_CHUNK", 12), 2, 16);
        for (size_t i = 0; i < c; ++i) {
            auto& mSess = static_cast<MuseGlimmerBnb4Backend::Session&>(*rows[i].session);
            auto& dState = static_cast<DFlash2SessionState&>(*rows[i].specState);
            auto& sCtx = pool->dfCtxs[rows[i].session];
            samplings[i] = BuildDFlash2SamplingParams(vocabSize, rows[i].sampling, sampStorage[i]);
            nextSamplings[i] = BuildDFlash2SamplingParams(vocabSize, rows[i].nextSampling, nextSampStorage[i]);
            if (!sCtx.has_draft) {
                df.DraftMuseSpecPingPong(backend_, mSess, *dState.state, rows[i].pendingToken, samplings[i], sCtx);
            }
            const int curLen = mSess.PipelineTailLength();
            const int maxEmit = std::min(rows[i].maxEmitTokens, std::min(B, std::max(0, maxSeqLen - curLen)));
            const int effB = std::min(B, s_vb_max_chunk);
            ctxs[i] = &sCtx;
            chunks[i] = std::clamp(std::min(effB, maxEmit), 2, effB);
            maxEmits[i] = maxEmit;
            auto acceptFn = rows[i].acceptToken;
            isEosFns[i] = [acceptFn](int32_t tok) {
                return acceptFn ? !acceptFn(static_cast<int>(tok)) : false;
            };
            draftNextFlags[i] = rows[i].draftNextIfContinuing;
        }

        const auto steps = df.RunMuseVerifyBatchRound(
            headCtx, backend_, ctxs, chunks, maxEmits, isEosFns,
            samplings, draftNextFlags, nextSamplings, slot);
        std::vector<std::optional<aila::inference::DecodeWindowResult>> out(c);
        for (size_t i = 0; i < c; ++i) {
            if (!steps[i].emitted_tokens.empty()) {
                auto& mSess = static_cast<MuseGlimmerBnb4Backend::Session&>(*rows[i].session);
                out[i] = BuildWindowResultFromStep(steps[i], mSess.PipelineTailLength());
            }
        }
        return out;
    }

    std::vector<std::optional<aila::inference::DecodeWindowResult>> ExecutePipelineSpecBatchPairBeat(
        Context& headCtx,
        void* poolHandle,
        const std::vector<SpecPingPongRowInput>& stage0Rows, uint32_t stage0Slot,
        const std::vector<SpecPingPongRowInput>& tailRows, uint32_t tailSlot,
        const std::vector<SpecPingPongRowInput>& preludeDrafts,
        int maxSeqLen,
        int vocabSize) override {
        auto* pool = static_cast<MuseSpecPingPongPool*>(poolHandle);
        if (!pool || pool->owner != this) {
            throw std::invalid_argument("Invalid MuseGlimmer PP spec batch pair pool handle");
        }
        if ((!stage0Rows.empty() && (stage0Rows.size() < 2 || stage0Rows.size() > 4)) ||
            (!tailRows.empty() && (tailRows.size() < 2 || tailRows.size() > 4)) ||
            (!stage0Rows.empty() && !tailRows.empty() && stage0Slot == tailSlot) ||
            stage0Slot >= 2u || tailSlot >= 2u) {
            throw std::invalid_argument("Invalid MuseGlimmer PP spec batch pair beat args");
        }
        if (stage0Rows.empty() && tailRows.empty()) {
            pool->FlushAllStage0Rollbacks();
            return {};
        }
        try {
            auto& df = *dflash2_;
            const int B = df.Config().block_size;
            static const int s_vb_max_chunk = std::clamp(
                aila::env::read_int_raw("AILA_MUSE_VB_MAX_CHUNK", 12), 2, 16);

            std::vector<aila::DFlash2SpecSessionCtx*> s0Ctxs;
            std::vector<int> s0Chunks;
            if (!stage0Rows.empty()) {
                s0Ctxs.reserve(stage0Rows.size());
                s0Chunks.reserve(stage0Rows.size());
                for (const auto& row : stage0Rows) {
                    auto& mSess = static_cast<MuseGlimmerBnb4Backend::Session&>(*row.session);
                    auto& dState = static_cast<DFlash2SessionState&>(*row.specState);
                    auto& sCtx = pool->dfCtxs[row.session];
                    if (!sCtx.has_draft) {
                        aila::DFlash2DraftSamplingParams dfSamp{};
                        const auto* dfSampPtr = BuildDFlash2SamplingParams(vocabSize, row.sampling, dfSamp);
                        df.DraftMuseSpecPingPong(backend_, mSess, *dState.state, row.pendingToken, dfSampPtr, sCtx);
                    }
                    const int curLen = mSess.CurrentLength();
                    const int effB = std::min(B, s_vb_max_chunk);
                    const int ch = std::min(effB, std::max(0, maxSeqLen - curLen));
                    if (ch < 2) {
                        throw std::invalid_argument("Muse PP spec batch pair context window full");
                    }
                    s0Ctxs.push_back(&sCtx);
                    s0Chunks.push_back(ch);
                }
                pool->pendingBatchChunk[stage0Slot] = s0Chunks;
            }

            std::vector<std::optional<aila::inference::DecodeWindowResult>> tailOut;
            auto runTailFn = [&]() {
                if (!tailRows.empty()) {
                    const size_t ct = tailRows.size();
                    const auto& chunks = pool->pendingBatchChunk[tailSlot];
                    if (chunks.size() != ct) {
                        throw std::runtime_error("Muse PP spec batch pair chunk mismatch");
                    }
                    std::vector<aila::DFlash2SpecSessionCtx*> tCtxs(ct, nullptr);
                    std::vector<int> maxEmits(ct, 0);
                    std::vector<std::function<bool(int32_t)>> isEosFns(ct);
                    std::vector<aila::DFlash2DraftSamplingParams> sampBuf(ct), nextSampBuf(ct);
                    std::vector<const aila::DFlash2DraftSamplingParams*> sampPtrs(ct, nullptr), nextSampPtrs(ct, nullptr);
                    std::vector<bool> draftNextFlags(ct, false);
                    for (size_t s = 0; s < ct; ++s) {
                        auto& mSess = static_cast<MuseGlimmerBnb4Backend::Session&>(*tailRows[s].session);
                        tCtxs[s] = &pool->dfCtxs[tailRows[s].session];
                        sampPtrs[s] = BuildDFlash2SamplingParams(vocabSize, tailRows[s].sampling, sampBuf[s]);
                        nextSampPtrs[s] = BuildDFlash2SamplingParams(vocabSize, tailRows[s].nextSampling, nextSampBuf[s]);
                        const int curLen = mSess.PipelineTailLength();
                        maxEmits[s] = std::min(tailRows[s].maxEmitTokens, std::min(B, std::max(0, maxSeqLen - curLen)));
                        auto acceptFn = tailRows[s].acceptToken;
                        isEosFns[s] = [acceptFn](int32_t tok) {
                            return acceptFn ? !acceptFn(static_cast<int>(tok)) : false;
                        };
                        draftNextFlags[s] = tailRows[s].draftNextIfContinuing;
                    }
                    std::vector<aila::DFlash2PendingStage0Rollback> outRbs;
                    const auto steps = df.RunMuseVerifyBatchStageTailAndDraft(
                        backend_, tCtxs, chunks, maxEmits, isEosFns,
                        sampPtrs, draftNextFlags, nextSampPtrs,
                        &outRbs, /*defer_stage0_rollback=*/true, tailSlot);
                    pool->pendingBatchRb[tailSlot] = std::move(outRbs);
                    tailOut.resize(ct);
                    for (size_t s = 0; s < ct; ++s) {
                        if (!steps[s].emitted_tokens.empty()) {
                            auto& mSess = static_cast<MuseGlimmerBnb4Backend::Session&>(*tailRows[s].session);
                            tailOut[s] = BuildWindowResultFromStep(steps[s], mSess.PipelineTailLength());
                        }
                    }
                } else {
                    for (const auto& pd : preludeDrafts) {
                        auto& mSess = static_cast<MuseGlimmerBnb4Backend::Session&>(*pd.session);
                        auto& dState = static_cast<DFlash2SessionState&>(*pd.specState);
                        auto& pCtx = pool->dfCtxs[pd.session];
                        if (!pCtx.has_draft) {
                            aila::DFlash2DraftSamplingParams dfSamp{};
                            const auto* dfSampPtr = BuildDFlash2SamplingParams(vocabSize, pd.sampling, dfSamp);
                            df.DraftMuseSpecPingPong(backend_, mSess, *dState.state, pd.pendingToken, dfSampPtr, pCtx);
                        }
                    }
                }
            };

            const bool runTailWorker = (!tailRows.empty() || !preludeDrafts.empty());
            if (runTailWorker && !stage0Rows.empty()) {
                backend_.SubmitPipelineTailTask(runTailFn);
                std::exception_ptr s0Err;
                try {
                    df.RunMuseVerifyBatchStage0(
                        headCtx, backend_, s0Ctxs, s0Chunks, stage0Slot,
                        &pool->pendingBatchRb[stage0Slot]);
                    pool->pendingBatchRb[stage0Slot].clear();
                } catch (...) {
                    s0Err = std::current_exception();
                }
                std::exception_ptr tailErr = backend_.WaitPipelineTailTask();
                if (s0Err) std::rethrow_exception(s0Err);
                if (tailErr) std::rethrow_exception(tailErr);
            } else if (!stage0Rows.empty()) {
                df.RunMuseVerifyBatchStage0(
                    headCtx, backend_, s0Ctxs, s0Chunks, stage0Slot,
                    &pool->pendingBatchRb[stage0Slot]);
                pool->pendingBatchRb[stage0Slot].clear();
            } else if (!tailRows.empty()) {
                backend_.SubmitPipelineTailTask(runTailFn);
                std::exception_ptr tailErr = backend_.WaitPipelineTailTask();
                pool->FlushAllStage0Rollbacks();
                if (tailErr) std::rethrow_exception(tailErr);
            }
            return tailOut;
        } catch (...) {
            pool->FlushAllStage0Rollbacks();
            throw;
        }
    }

    void ResetStats() override {
        if (dflash2_) dflash2_->ResetStats();
    }

    void LegacyResetState() override {
        if (legacyState_) legacyState_->Reset();
    }

    int32_t LegacyDFlash2Prefill(
        Context& ctx, const std::vector<int32_t>& promptIds,
        const GenerationConfig* samplingCfg, std::mt19937* rng) override {
        if (!dflash2_) throw std::runtime_error("DFlash2 is not active");
        EnsureLegacyState(ctx);
        auto& sess = backend_.DefaultSession(ctx);
        aila::DFlash2DraftSamplingParams dfSamp{};
        const auto* dfSampPtr = BuildLegacyDFlash2SamplingParams(
            backend_.vocab_size(), samplingCfg, rng, /*greedyFastPath=*/false, dfSamp);
        return dflash2_->PrefillMuse(ctx, backend_, sess, *legacyState_, promptIds, dfSampPtr);
    }

    LegacyDFlash2StepOutput LegacyDFlash2Step(
        Context& ctx, int32_t anchorToken, int remainingBudget,
        const std::function<bool(int32_t)>& isEos,
        const GenerationConfig* samplingCfg, std::mt19937* rng,
        bool greedyFastPath) override {
        if (!dflash2_) throw std::runtime_error("DFlash2 is not active");
        EnsureLegacyState(ctx);
        auto& sess = backend_.DefaultSession(ctx);
        aila::DFlash2DraftSamplingParams dfSamp{};
        const auto* dfSampPtr = BuildLegacyDFlash2SamplingParams(
            backend_.vocab_size(), samplingCfg, rng, greedyFastPath, dfSamp);
        const auto step = dflash2_->StepMuse(ctx, backend_, sess, *legacyState_,
                                             anchorToken, remainingBudget, isEos, dfSampPtr);
        LegacyDFlash2StepOutput out{};
        out.emitted_tokens = step.emitted_tokens;
        out.next_anchor = step.next_anchor;
        out.stopped_eos = step.stopped_eos;
        out.stopped_budget = step.stopped_budget;
        return out;
    }

    std::string LegacyDFlash2StatsSummary() const override {
        return dflash2_ ? dflash2_->Stats().FormatSummary() : std::string{};
    }

private:
    void EnsureLegacyState(Context& ctx) {
        if (!legacyState_ && dflash2_) {
            legacyState_ = dflash2_->CreateState(ctx, maxSeqLen_);
        }
    }

    Context& ctx_;
    MuseGlimmerBnb4Backend& backend_;
    std::unique_ptr<aila::DFlash2Runtime> dflash2_;
    std::unique_ptr<aila::DFlash2DraftModel::State> legacyState_;
    int maxSeqLen_ = 0;
    size_t sessionKvBytes_ = 0;
};

}  // namespace

bool IsMuseGlimmerBnb4Spec(const ModelSpec& spec) noexcept {
    return spec.family == ModelFamily::MuseGlimmer &&
           (spec.is_bitsandbytes_4bit() || spec.quantization.quant_method == "aila_int4sym");
}

std::unique_ptr<IModelBackend> CreateModelBackendForSpec(const ModelSpec& spec) {
    if (IsMuseGlimmerBnb4Spec(spec)) {
        return std::make_unique<MuseGlimmerBnb4Backend>();
    }
    return CreateModelBackend(spec.family);
}

std::unique_ptr<IModelBackend> CreateModelBackend(ModelFamily family) {
    switch (family) {
        case ModelFamily::Qwen3Dense:
            return std::make_unique<Qwen3Backend>();
        case ModelFamily::Qwen35Hybrid:
            return std::make_unique<Qwen35HybridBackend>();
        case ModelFamily::Qwen4Exp:
            return std::make_unique<Qwen4ExpBnb4Backend>();
        case ModelFamily::MuseGlimmer:
            return std::make_unique<MuseGlimmerBackend>();
        case ModelFamily::MistralLarge5:
            return std::make_unique<MistralLarge5Backend>();
        case ModelFamily::Dory2:
            return std::make_unique<Dory2Backend>();
        case ModelFamily::DiffusionGemma:
            return std::make_unique<DiffusionGemmaBnb4Backend>();
        case ModelFamily::Qwen3TTS:
            return std::make_unique<Qwen3TTSBackend>();
        case ModelFamily::Qwen3ASR:
            return std::make_unique<Qwen3ASRBackend>();
        case ModelFamily::Qwen3ForceAligner:
            return std::make_unique<Qwen3ForceAlignerBackend>();
        default:
            return nullptr;
    }
}

bool ValidateSharedModelSpec(const ModelSpec& spec,
                             ModelFamily expectedFamily,
                             bool denseWeights,
                             std::string* errorMessage) {
    aila::modelspec::ModelQuantValidationOptions quantOpts;
    quantOpts.allowQwen35LinearDelta = aila::env::read_flag("AILA_Q35_LINEAR_DELTA", true);
    return aila::modelspec::ValidateSharedModelSpec(
        spec, expectedFamily, denseWeights, quantOpts, errorMessage);
}

SpeculativeSetupResult EstimatePreLoadSpeculativeMemory(
    ModelFamily family,
    int maxSeqLen,
    bool useInt8Kv,
    const SpeculativeSetupOptions& options) {
    SpeculativeSetupResult res{};
    if (family != ModelFamily::Qwen4Exp) {
        return res;
    }
    const bool enableDFlash2 = !options.dflash2Dir.empty();
    const bool requestedMtp = options.enableMtp ||
        aila::env::read_flag("AILA_Q4E_SERVER_MTP", false) ||
        aila::env::read_flag("AILA_Q4E_MTP_DRAFT", false);
    if (!requestedMtp || enableDFlash2) {
        return res;
    }
    const int mtpCap = Qwen4ExpMtpRuntime::EffectiveCapacity(maxSeqLen);
    if (maxSeqLen >= 2 && mtpCap >= 2 && mtpCap <= maxSeqLen) {
        res.enabled = true;
        res.hasMtp = true;
        res.capacity = mtpCap;
        res.sessionDeviceBytes = Qwen4ExpMtpRuntime::SessionBytes(mtpCap, useInt8Kv);
    }
    return res;
}

SpeculativeSetupResult AttachSpeculativeRuntime(
    Context& ctx,
    IModelBackend& backend,
    ModelWeights& weights,
    int maxSeqLen,
    const SpeculativeSetupOptions& options) {
    SpeculativeSetupResult result{};
    const ModelFamily family = backend.family();
    const bool dflash2Requested = !options.dflash2Dir.empty() &&
        (family == ModelFamily::Qwen4Exp ||
         family == ModelFamily::Qwen35Hybrid ||
         family == ModelFamily::MuseGlimmer);

    std::unique_ptr<Qwen4ExpMtpRuntime> mtp;
    std::unique_ptr<aila::DFlash2Runtime> dflash2;
    size_t dfSessionKvBytes = 0;

    if (family == ModelFamily::Qwen4Exp) {
        auto& q4e = static_cast<Qwen4ExpBnb4Backend&>(backend);
        const bool requestedMtp = options.enableMtp ||
            aila::env::read_flag("AILA_Q4E_MTP_DRAFT", false) ||
            aila::env::read_flag("AILA_Q4E_SERVER_MTP", false);
        if (requestedMtp) {
            if (dflash2Requested) {
                AILA_LOG_WARN("[DFlash2] Both --dflash2-model and --mtp were requested; "
                              "prioritizing DFlash 2 and disabling built-in MTP");
            } else {
                bool hasWeights = true;
                if (options.requireMtpWeightsCheck) {
                    hasWeights = weights.has_host("mtp.fc_embedding.weight") ||
                                 weights.has_host("mtp.layers.0.self_attn.q_proj.weight");
                    if (!hasWeights) {
                        AILA_LOG_WARN("[MTP] Checkpoint does not contain mtp.* weights; disabling built-in MTP");
                    }
                }
                const int mtpCap = Qwen4ExpMtpRuntime::EffectiveCapacity(maxSeqLen);
                if (hasWeights && maxSeqLen >= 2 && mtpCap >= 2 && mtpCap <= maxSeqLen) {
                    mtp = std::make_unique<Qwen4ExpMtpRuntime>(ctx, q4e, weights, mtpCap);
                    result.hasMtp = true;
                    result.enabled = true;
                    result.capacity = mtpCap;
                }
            }
        }
    }

    if (dflash2Requested) {
        const auto t_df0 = std::chrono::steady_clock::now();
        aila::DFlash2LoadOptions dfOpts;
        dfOpts.codebooks_on_host = !aila::env::read_flag("AILA_DFLASH2_GPU_CODEBOOKS", false);
        dfOpts.quant_mode = aila::ParseDFlash2QuantMode(
            aila::env::read_string("AILA_DFLASH2_QUANT", "nf4"));
        dfOpts.nf4_bf16_scales = true;
        if (family == ModelFamily::MuseGlimmer &&
            aila::env::read_flag("AILA_DFLASH2_ASYNC_PREQUANT", true) &&
            dynamic_cast<MuseGlimmerBnb4Backend*>(&backend) != nullptr) {
            const int dfThreads = std::clamp(
                aila::env::read_int_raw("AILA_DFLASH2_PREQUANT_THREADS", 8), 1, 32);
            dfOpts.cpu_prequant = aila::DFlash2DraftModel::PrewarmQuantCpu(
                options.dflash2Dir, dfOpts, dfThreads);
        }

        std::string dfErr;
        auto dfRt = std::make_unique<aila::DFlash2Runtime>();
        bool dfOk = false;
        if (family == ModelFamily::Qwen4Exp) {
            dfOk = dfRt->InitQwen4Exp(ctx, static_cast<Qwen4ExpBnb4Backend&>(backend),
                                      options.dflash2Dir, dfOpts, &dfErr);
        } else if (family == ModelFamily::Qwen35Hybrid) {
            dfOk = dfRt->InitQwen35(ctx, static_cast<Qwen35HybridBackend&>(backend),
                                    options.dflash2Dir, dfOpts, &dfErr);
        } else if (family == ModelFamily::MuseGlimmer) {
            if (auto* museBnb4 = dynamic_cast<MuseGlimmerBnb4Backend*>(&backend)) {
                dfOk = dfRt->InitMuse(ctx, *museBnb4, options.dflash2Dir, dfOpts, &dfErr);
            } else {
                dfOk = dfRt->InitMuseGlimmer(ctx, static_cast<MuseGlimmerBackend&>(backend),
                                             options.dflash2Dir, dfOpts, &dfErr);
            }
        }
        if (!dfOk) {
            throw std::runtime_error("Failed to initialize DFlash 2 drafter: " + dfErr);
        }

        const auto& dfCfg = dfRt->Config();
        const int dfTargetCap = (dfCfg.sliding_window >= 256)
            ? std::max(4096, dfCfg.sliding_window + dfCfg.block_size)
            : (dfCfg.sliding_window + dfCfg.block_size);
        const int dfKvCap = (dfCfg.sliding_window > 0)
            ? std::min(std::max(maxSeqLen, dfCfg.block_size), dfTargetCap)
            : std::max(maxSeqLen, dfCfg.block_size);
        dfSessionKvBytes =
            static_cast<size_t>(dfCfg.num_hidden_layers) * 2u *
            static_cast<size_t>(dfKvCap) *
            static_cast<size_t>(dfCfg.num_key_value_heads) *
            static_cast<size_t>(dfCfg.head_dim) *
            sizeof(bf16);

        const double df_load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_df0).count();
        const char* label = (options.roleLabel && options.roleLabel[0] != '\0') ? options.roleLabel : "Opt-in";
        AILA_LOG_INFO("[DFlash2] %s drafter ready from %s (quant=%s, codebooks_on_host=%d, block_size=%d, session_kv=%.1fMB, load_ms=%.1f)",
                      label,
                      options.dflash2Dir.c_str(),
                      aila::DFlash2QuantModeName(dfRt->Draft().QuantMode()),
                      dfOpts.codebooks_on_host ? 1 : 0,
                      dfCfg.block_size,
                      static_cast<double>(dfSessionKvBytes) / (1024.0 * 1024.0),
                      df_load_ms);

        dflash2 = std::move(dfRt);
        result.hasDFlash2 = true;
        result.enabled = true;
        result.sessionDeviceBytes = dfSessionKvBytes;
    }

    if (family == ModelFamily::Qwen4Exp) {
        auto& q4e = static_cast<Qwen4ExpBnb4Backend&>(backend);
        if (mtp || dflash2) {
            auto adapter = std::make_unique<Qwen4ExpSpeculativeAdapter>(
                ctx, q4e, std::move(mtp), std::move(dflash2), maxSeqLen, dfSessionKvBytes);
            if (options.requireMtpWeightsCheck && result.hasMtp) {
                adapter->InitLegacyMtpStateIfNeeded();
            }
            backend.AttachSpeculativeCapability(std::move(adapter));
        }
    } else if (family == ModelFamily::Qwen35Hybrid && dflash2) {
        auto adapter = std::make_unique<DFlash2SpeculativeAdapter<Qwen35HybridBackend>>(
            ctx, static_cast<Qwen35HybridBackend&>(backend), std::move(dflash2),
            maxSeqLen, dfSessionKvBytes);
        backend.AttachSpeculativeCapability(std::move(adapter));
    } else if (family == ModelFamily::MuseGlimmer && dflash2) {
        if (auto* museBnb4 = dynamic_cast<MuseGlimmerBnb4Backend*>(&backend)) {
            auto adapter = std::make_unique<MuseGlimmerBnb4SpeculativeAdapter>(
                ctx, *museBnb4, std::move(dflash2), maxSeqLen, dfSessionKvBytes);
            backend.AttachSpeculativeCapability(std::move(adapter));
        } else {
            auto adapter = std::make_unique<DFlash2SpeculativeAdapter<MuseGlimmerBackend>>(
                ctx, static_cast<MuseGlimmerBackend&>(backend), std::move(dflash2),
                maxSeqLen, dfSessionKvBytes);
            backend.AttachSpeculativeCapability(std::move(adapter));
        }
    }

    return result;
}

}  // namespace aila::models
