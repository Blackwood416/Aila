#pragma once

#include "DecodeWindowTypes.hpp"
#include "base/SessionStateEnvelope.hpp"
#include "../core/pipeline/PipelinePlan.hpp"
#include "../core/Context.hpp"
#include "../core/Tensor.hpp"
#include "../memory/SessionMemory.hpp"
#include "../utils/SafeTensors.hpp"
#include "../vision/IVisionEncoder.hpp"
#include "types/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>

class IModelBackend;

// Opaque polymorphic session state owned by a backend implementing ISessionCapability.
// Concrete backend Session classes inherit directly from IBackendSession so there is
// zero extra heap allocation on session creation or decode hot paths.
class IBackendSession {
public:
    virtual ~IBackendSession() = default;

    virtual int CurrentLength() const = 0;
    virtual int Capacity() const = 0;
    virtual size_t CacheBytes() const = 0;
    virtual uint64_t SessionInstanceId() const noexcept { return 0; }
    virtual uint32_t BatchSlotId() const noexcept { return 0xFFFFFFFFu; }
    virtual size_t MaxSnapshots() const noexcept { return 0; }
    virtual bool HasSnapshotAt(int length) const noexcept {
        (void)length;
        return false;
    }
    virtual int PipelineTailLength() const noexcept { return CurrentLength(); }
    virtual bool HasVisionOrMrope() const noexcept { return false; }
    virtual bool CanReplayTextSuffix() const noexcept { return false; }
    virtual bool VisionTextReplayEnabled() const noexcept { return false; }
};

// Opaque per-session speculative state (e.g. MTP / DFlash2 state).
class ISpeculativeSessionState {
public:
    virtual ~ISpeculativeSessionState() = default;
    virtual void Reset() = 0;
    virtual size_t DeviceBytes() const noexcept { return 0; }
    virtual void Invalidate() noexcept {}
};

// Non-owning hook implemented by PolymorphicSessionBackend so IResidencyCapability
// can query lease/suspension state and suspend idle peers without knowing about
// src/inference/SessionBackend.
class IResidencySessionHook {
public:
    virtual ~IResidencySessionHook() = default;
    virtual bool IsLeased() const noexcept = 0;
    virtual bool IsGpuSuspended() const noexcept = 0;
    virtual int ContextLength() const = 0;
    virtual bool SuspendGpuStateLocked() = 0;
};

// 1. Multi-session lifecycle & forward capability.
class ISessionCapability {
public:
    virtual ~ISessionCapability() = default;

    virtual bool ValidateAndEstimateSessionMemory(
        const ModelSpec& spec,
        int& maxSeqLen,
        size_t maxRecurrentSnapshots,
        bool useInt8Kv,
        int& outVocabSize,
        aila::memory::SessionMemoryReservation& outReservation,
        std::string* errorMessage) const = 0;

    virtual void UpdatePostLoadSessionMemory(
        const ModelSpec& spec,
        int maxSeqLen,
        size_t maxRecurrentSnapshots,
        bool useInt8Kv,
        aila::memory::SessionMemoryReservation& ioReservation) const {
        (void)spec;
        (void)maxSeqLen;
        (void)maxRecurrentSnapshots;
        (void)useInt8Kv;
        (void)ioReservation;
    }

    virtual std::unique_ptr<IBackendSession> CreateBackendSession(
        Context& ctx,
        size_t maxRecurrentSnapshots) = 0;

    virtual Tensor& ForwardSession(
        Context& ctx,
        IBackendSession& session,
        const int* tokenIdsDevice,
        int count,
        const ForwardOptions& options) = 0;

    virtual bool SupportsLegacyPrefillLogits() const noexcept { return false; }
    virtual Tensor& ForwardSessionLegacyLogits(
        Context& ctx,
        IBackendSession& session,
        const int* tokenIdsDevice,
        int count) {
        ForwardOptions opts{};
        return ForwardSession(ctx, session, tokenIdsDevice, count, opts);
    }

    virtual void ResetSession(IBackendSession& session) = 0;
    virtual int TruncateSession(IBackendSession& session, int newLength) = 0;

    // Optional decode graph preparation (e.g. Qwen3.5 Hybrid skips H2D token copy).
    virtual bool PrepareSessionDecodeGraph(Context& ctx, IBackendSession& session) {
        (void)ctx;
        (void)session;
        return false;
    }

    // Optional precomputed L0 argmax consumption for single-row greedy decode.
    virtual bool ConsumeLastSingleL0Argmax(int* outToken) {
        (void)outToken;
        return false;
    }

    // Whether single-row greedy decode uses ops::greedy_bf16 with nonfinite checks.
    virtual bool UsesStrictGreedyCheck() const noexcept { return false; }

    // Whether final prefill slice splits at promptEnd - 1 to anchor a recurrent snapshot.
    virtual bool SupportsRecurrentPrefillSplit() const noexcept { return false; }

    // Whether LoadedModel::Load should pre-allocate full-context ExecutionWorkspace
    // and greedy scratch buffers at model load time.
    virtual bool NeedsPreallocatedWorkspace() const noexcept { return false; }

    // Optional per-step host-wall profiling summary support.
    virtual bool SupportsWorkSummary() const noexcept { return false; }

    // Optional decode runtime buffer trim after final prefill chunk.
    virtual void TrimDecodeRuntimeBuffers(Context& ctx) { (void)ctx; }

    // Optional cooperative intra-prefill yield hooks (checked between PP micro-chunks).
    virtual void SetPrefillYieldFlag(const std::atomic<bool>* flag) noexcept { (void)flag; }
    virtual size_t LastPrefillProcessed(size_t fallbackCount) const noexcept { return fallbackCount; }

    // Optional cleanup hook when a session is destroyed (under device lock).
    virtual void OnSessionDestroy(uint64_t sessionId) noexcept { (void)sessionId; }

    // Optional diagnostic boundary dump hook (e.g. AILA_Q4E_MTP_BOUNDARY_DUMP).
    virtual void LogSessionBoundary(
        Context& ctx,
        const IBackendSession& session,
        const ISpeculativeSessionState* specState,
        const char* phase,
        int count,
        int prefillRemaining,
        int sampledToken) const {
        (void)ctx;
        (void)session;
        (void)specState;
        (void)phase;
        (void)count;
        (void)prefillRemaining;
        (void)sampledToken;
    }
};

// 2. Continuous decode batching capability.
class IBatchDecodeCapability {
public:
    virtual ~IBatchDecodeCapability() = default;

    virtual bool SupportsDecodeBatch() const noexcept = 0;
    virtual int MaxBatchSize() const noexcept { return 4; }
    // Whether the caller must copy token IDs to device staging before ForwardDecodeBatch.
    virtual bool NeedsDeviceTokenIdsH2D() const noexcept { return true; }

    virtual Tensor& ForwardDecodeBatchSessions(
        Context& ctx,
        const std::vector<IBackendSession*>& sessions,
        const int* tokenIdsDevice,
        const int* hostTokenIds,
        bool skipLogitsD2DIfL0Argmax) = 0;

    virtual bool ConsumeLastBatchArgmax(int expectedRows, int32_t* outTokens) {
        (void)expectedRows;
        (void)outTokens;
        return false;
    }
};

// Row descriptors for pipeline ping-pong & speculative ping-pong steps.
struct SpecDecodeRowInput {
    IBackendSession* session = nullptr;
    int tokenId = -1;
    const aila::inference::SamplingInput* sampling = nullptr;
    bool captureLogits = false;
};

struct SpecDecodeRowOutput {
    int tokenId = -1;
    std::vector<float> logits;
};

struct SpecPingPongRowInput {
    IBackendSession* session = nullptr;
    ISpeculativeSessionState* specState = nullptr;
    int pendingToken = -1;
    int maxEmitTokens = 0;
    aila::inference::DecodeWindowSelector acceptToken;
    const aila::inference::SamplingInput* sampling = nullptr;
    bool draftNextIfContinuing = false;
    int nextMaxEmitTokens = 0;
    const aila::inference::SamplingInput* nextSampling = nullptr;
};

// 3. Speculative decoding (MTP, DFlash2) & pipeline ping-pong capability.
class ISpeculativeCapability {
public:
    virtual ~ISpeculativeCapability() = default;

    virtual void Shutdown() noexcept = 0;

    virtual bool HasMtp() const noexcept { return false; }
    virtual bool HasDFlash2() const noexcept { return false; }
    virtual bool SupportsDecodeWindow() const noexcept = 0;
    virtual int MaxDecodeWindowWidth() const noexcept = 0;
    virtual int SpeculativeCapacity() const noexcept { return 0; }
    virtual int MaxMtpWidth() const noexcept { return 1; }
    // Load-time warmup only: run the next MTP windows at exactly this width (0 = normal policy).
    virtual void ForceMtpWidth(int width) noexcept { (void)width; }
    virtual int DFlash2BlockSize() const noexcept { return 1; }

    virtual std::unique_ptr<ISpeculativeSessionState> CreateSessionState(
        Context& ctx,
        int maxSeqLen) = 0;

    virtual size_t SessionStateBytes(const ISpeculativeSessionState* state) const noexcept = 0;

    virtual void SyncPendingL0() {}
    virtual void SyncPendingL0NoThrow() noexcept {}
    virtual void SyncDraftQueue() {}
    virtual void SyncDraftQueueNoThrow() noexcept {}

    // Session lifecycle hooks.
    virtual void OnSessionReset(Context& ctx, ISpeculativeSessionState& state) = 0;
    virtual void OnSessionTruncate(Context& ctx, ISpeculativeSessionState& state, int restoredLen) = 0;
    virtual void OnSessionDestroy(uint64_t sessionId, ISpeculativeSessionState* state) noexcept = 0;
    virtual void OnVisionApplied(const IBackendSession& session, ISpeculativeSessionState& state, int curLen) noexcept {
        (void)session;
        (void)state;
        (void)curLen;
    }

    // Forward pre/post hooks (aux hidden capture for DFlash2, PP tail hook & AfterForward for MTP).
    virtual bool BeginForwardHook(
        Context& ctx,
        IBackendSession& session,
        ISpeculativeSessionState& state,
        const int* hostTokens,
        int count,
        int startPos,
        bool visionActive,
        bool legacyPrefillLogits,
        int prefillRemaining = -1) = 0;

    virtual void EndForwardHook() noexcept = 0;

    virtual void AfterForwardHook(
        Context& ctx,
        IBackendSession& session,
        ISpeculativeSessionState& state,
        const std::vector<int>& tokenIds,
        int startPos,
        bool auxCaptured) = 0;

    // Single-session speculative decode window.
    virtual std::optional<aila::inference::DecodeWindowResult> ForwardWindow(
        Context& ctx,
        IBackendSession& session,
        ISpeculativeSessionState& state,
        int pendingToken,
        const aila::inference::DecodeWindowSelector& selector,
        int maxWidth,
        const aila::inference::SamplingInput* sampling,
        int maxSeqLen,
        bool hasVisionSpans) = 0;

    // GPU suspend/resume & PD state transfer hooks for draft state.
    virtual void SuspendState(Context& ctx, ISpeculativeSessionState& state) {
        (void)ctx;
        (void)state;
    }
    virtual void ResumeState(Context& ctx, ISpeculativeSessionState& state) {
        (void)ctx;
        (void)state;
    }
    virtual size_t EstimatePdDraftBytes(
        const IBackendSession& session,
        const ISpeculativeSessionState& state) const {
        (void)session;
        (void)state;
        return 0;
    }
    // Exports draft state into dst; sets outHeaderFlag to the PD header flag bit if written > 0.
    virtual size_t ExportPdDraftState(
        Context& ctx,
        const IBackendSession& session,
        const ISpeculativeSessionState& state,
        void* dst,
        size_t capacity,
        uint32_t* outHeaderFlag) const {
        (void)ctx;
        (void)session;
        (void)state;
        (void)dst;
        (void)capacity;
        if (outHeaderFlag) *outHeaderFlag = 0;
        return 0;
    }
    virtual void ImportPdDraftState(
        Context& ctx,
        ISpeculativeSessionState& state,
        const void* tailSrc,
        size_t tailAvail,
        uint32_t headerFlags,
        int importedLen) {
        (void)ctx;
        (void)state;
        (void)tailSrc;
        (void)tailAvail;
        (void)headerFlags;
        (void)importedLen;
    }

    // Pipeline ping-pong & speculative ping-pong.
    virtual bool SupportsPipelinePingPong() const noexcept { return false; }
    virtual void ExecutePipelinePingPongStep(
        Context& headCtx,
        const std::vector<SpecDecodeRowInput>& stage0Rows,
        uint32_t stage0Slot,
        const std::vector<SpecDecodeRowInput>& tailRows,
        uint32_t tailSlot,
        int vocabSize,
        int* headTokenIdsDevice,
        std::vector<SpecDecodeRowOutput>& tailResults) {
        (void)headCtx;
        (void)stage0Rows;
        (void)stage0Slot;
        (void)tailRows;
        (void)tailSlot;
        (void)vocabSize;
        (void)headTokenIdsDevice;
        (void)tailResults;
        throw std::runtime_error("Backend does not support pipeline ping-pong");
    }

    virtual bool SupportsPipelineSpecPingPong() const noexcept { return false; }
    virtual bool IsSpecWindowValid(
        const IBackendSession& session,
        const ISpeculativeSessionState* state,
        int maxSeqLen) const noexcept {
        (void)session;
        (void)state;
        (void)maxSeqLen;
        return false;
    }
    virtual std::shared_ptr<void> BeginPipelineSpecPingPong(
        const std::vector<IBackendSession*>& members) {
        (void)members;
        throw std::runtime_error("Backend does not support pipeline spec ping-pong");
    }
    virtual std::optional<aila::inference::DecodeWindowResult> ExecutePipelineSpecPingPongBeat(
        Context& headCtx,
        void* poolHandle,
        const SpecPingPongRowInput* stage0In,
        uint32_t stage0Slot,
        const SpecPingPongRowInput* tailIn,
        uint32_t tailSlot,
        const std::vector<SpecPingPongRowInput>& preludeDrafts,
        int maxSeqLen,
        int vocabSize) {
        (void)headCtx;
        (void)poolHandle;
        (void)stage0In;
        (void)stage0Slot;
        (void)tailIn;
        (void)tailSlot;
        (void)preludeDrafts;
        (void)maxSeqLen;
        (void)vocabSize;
        throw std::runtime_error("Backend does not support pipeline spec ping-pong");
    }

    virtual bool SupportsPipelineSpecBatchVerify() const noexcept { return false; }
    virtual std::vector<std::optional<aila::inference::DecodeWindowResult>> ExecutePipelineSpecBatchVerify(
        Context& headCtx,
        void* poolHandle,
        const std::vector<SpecPingPongRowInput>& rows,
        uint32_t slot,
        int maxSeqLen,
        int vocabSize) {
        (void)headCtx;
        (void)poolHandle;
        (void)rows;
        (void)slot;
        (void)maxSeqLen;
        (void)vocabSize;
        throw std::runtime_error("Backend does not support pipeline spec batch verify");
    }

    virtual std::vector<std::optional<aila::inference::DecodeWindowResult>> ExecutePipelineSpecBatchPairBeat(
        Context& headCtx,
        void* poolHandle,
        const std::vector<SpecPingPongRowInput>& stage0Rows, uint32_t stage0Slot,
        const std::vector<SpecPingPongRowInput>& tailRows, uint32_t tailSlot,
        const std::vector<SpecPingPongRowInput>& preludeDrafts,
        int maxSeqLen,
        int vocabSize) {
        (void)headCtx; (void)poolHandle;
        (void)stage0Rows; (void)stage0Slot;
        (void)tailRows; (void)tailSlot; (void)preludeDrafts;
        (void)maxSeqLen; (void)vocabSize;
        throw std::runtime_error("Backend does not support pipeline spec batch pair ping-pong");
    }

    virtual void ResetStats() {}

    // --- Legacy single-session InferenceEngine hooks ---
    virtual bool LegacyMtpPrefillEligible(int nextEndPos) const noexcept {
        (void)nextEndPos;
        return false;
    }
    virtual void LegacyBeforeForward(
        Context& ctx,
        const int* hostTokens,
        int startPos,
        int sliceLen) {
        (void)ctx;
        (void)hostTokens;
        (void)startPos;
        (void)sliceLen;
    }
    virtual void LegacyEndForward() noexcept {}
    virtual void LegacyAfterForward(
        Context& ctx,
        int startPos,
        const std::vector<int>& sliceTokens) {
        (void)ctx;
        (void)startPos;
        (void)sliceTokens;
    }
    virtual void LegacyRestoreSnapshot(int length) { (void)length; }
    virtual void LegacyInvalidateMtp() noexcept {}
    virtual void LegacyResetState() {}

    // Legacy DFlash2 prefill + decode step (default backend session).
    struct LegacyDFlash2StepOutput {
        std::vector<int32_t> emitted_tokens;
        int32_t next_anchor = 0;
        bool stopped_eos = false;
        bool stopped_budget = false;
    };
    virtual int32_t LegacyDFlash2Prefill(
        Context& ctx,
        const std::vector<int32_t>& promptIds,
        const GenerationConfig* samplingCfg,
        std::mt19937* rng) {
        (void)ctx;
        (void)promptIds;
        (void)samplingCfg;
        (void)rng;
        throw std::runtime_error("DFlash2 is not active on this backend");
    }
    virtual LegacyDFlash2StepOutput LegacyDFlash2Step(
        Context& ctx,
        int32_t anchorToken,
        int remainingBudget,
        const std::function<bool(int32_t)>& isEos,
        const GenerationConfig* samplingCfg,
        std::mt19937* rng,
        bool greedyFastPath = false) {
        (void)ctx;
        (void)anchorToken;
        (void)remainingBudget;
        (void)isEos;
        (void)samplingCfg;
        (void)rng;
        (void)greedyFastPath;
        throw std::runtime_error("DFlash2 is not active on this backend");
    }
    virtual std::string LegacyDFlash2StatsSummary() const { return {}; }

    // Legacy MTP single-session helpers.
    virtual int LegacyMtpSelectFirstToken() { return -1; }
    virtual bool LegacyMtpWindowReady(Context& ctx, int& outAvailWidth, int remainingTokens) {
        (void)ctx;
        (void)outAvailWidth;
        (void)remainingTokens;
        return false;
    }
    virtual aila::inference::DecodeWindowResult LegacyMtpForwardWindow(
        Context& ctx,
        int pendingToken,
        const aila::inference::DecodeWindowSelector& selector,
        int availWidth,
        const aila::inference::SamplingInput* sampling) {
        (void)ctx;
        (void)pendingToken;
        (void)selector;
        (void)availWidth;
        (void)sampling;
        throw std::runtime_error("MTP is not active on this backend");
    }
    virtual void LegacyWarmupMtp(Context& ctx, const int* warmupIdsDevice, const int* warmupIdsHost) {
        (void)ctx;
        (void)warmupIdsDevice;
        (void)warmupIdsHost;
    }
};

// 4. GPU session residency, idle offload, and PD state transfer capability.
// ============================================================================
// Pipeline Parallelism capability (multi-GPU layer staging & non-spec ping-pong)
// ============================================================================

class IPipelineParallelCapability {
public:
    virtual ~IPipelineParallelCapability() = default;

    virtual void ConfigurePipeline(const aila::pipeline::PipelineConfig& config) { (void)config; }
    virtual int PreferredLayerAlignment() const noexcept { return 1; }
    virtual bool IsPipelineEnabled() const noexcept = 0;
    virtual const aila::pipeline::PipelineStageSpec& StageSpec() const noexcept = 0;
    virtual const aila::pipeline::PipelinePlan* ActivePipelinePlan() const noexcept = 0;

    // Non-speculative 2-stage decode ping-pong (decoupled from ISpeculativeCapability).
    virtual bool SupportsPipelinePingPong() const noexcept { return false; }
    virtual void ExecutePipelinePingPongStep(
        Context& headCtx,
        const std::vector<SpecDecodeRowInput>& stage0Rows,
        uint32_t stage0Slot,
        const std::vector<SpecDecodeRowInput>& tailRows,
        uint32_t tailSlot,
        int vocabSize,
        int* headTokenIdsDevice,
        std::vector<SpecDecodeRowOutput>& tailResults) {
        (void)headCtx;
        (void)stage0Rows;
        (void)stage0Slot;
        (void)tailRows;
        (void)tailSlot;
        (void)vocabSize;
        (void)headTokenIdsDevice;
        (void)tailResults;
        throw std::runtime_error("Backend does not support pipeline ping-pong");
    }
};

class IResidencyCapability {
public:
    virtual ~IResidencyCapability() = default;

    // Pre-load configuration (e.g. requested resident sessions for Qwen4Exp).
    virtual void ConfigurePreLoadResidency(size_t maxSessions) { (void)maxSessions; }
    // Post-load configuration (resolves resident cap & idle offload toggle).
    virtual void ConfigurePostLoadResidency(int maxSeqLen) { (void)maxSeqLen; }

    virtual void RegisterSessionHook(IResidencySessionHook* hook) = 0;
    virtual void UnregisterSessionHook(IResidencySessionHook* hook, bool wasSuspended) = 0;
    virtual void SuspendIdlePeersForNewSessionLocked() = 0;
    virtual void EnsureResidentAndEvictIdlePeersLocked(
        Context& ctx,
        IResidencySessionHook* active,
        IBackendSession& session,
        bool& ioGpuSuspended,
        ISpeculativeCapability* specCap,
        ISpeculativeSessionState* specState) = 0;

    virtual bool SuspendSession(Context& ctx, IBackendSession& session) = 0;
    virtual void ResumeSession(Context& ctx, IBackendSession& session) = 0;

    virtual bool SupportsStateTransfer() const noexcept { return false; }
    virtual size_t EstimateStateTransferBytes(const IBackendSession& session) const {
        (void)session;
        throw std::runtime_error("Backend does not support PD state transfer");
    }
    virtual size_t ExportSessionState(
        Context& ctx,
        IBackendSession& session,
        void* dst,
        size_t capacity) {
        (void)ctx;
        (void)session;
        (void)dst;
        (void)capacity;
        throw std::runtime_error("Backend does not support PD state transfer");
    }
    virtual void PatchExportedStateHeader(
        void* dst,
        size_t totalBytes,
        uint32_t extraFlags,
        uint64_t draftBytes) const {
        (void)dst;
        (void)totalBytes;
        (void)extraFlags;
        (void)draftBytes;
    }
    virtual void ImportSessionState(
        Context& ctx,
        IBackendSession& session,
        const void* src,
        size_t size,
        size_t* outBaseConsumed,
        uint32_t* outHeaderFlags,
        uint64_t* outDraftBytes) {
        (void)ctx;
        (void)session;
        (void)src;
        (void)size;
        (void)outBaseConsumed;
        (void)outHeaderFlags;
        (void)outDraftBytes;
        throw std::runtime_error("Backend does not support PD state transfer");
    }
};

// 4b. Model-agnostic portable session state snapshot capability (AILASS01 envelope).
struct StateSnapshotDescriptor {
    bool supported = false;
    bool supportsVisionMrope = false;
    bool supportsPipelineParallel = false;
    aila::state::StateTruncationMode truncationMode = aila::state::StateTruncationMode::ExactOnly;
    uint32_t modelFamilyId = 0;
    uint32_t familyCodecVersion = 1;
    aila::state::StateKvDtype kvDtype = aila::state::StateKvDtype::Unknown;
    uint32_t numLayers = 0;
    size_t estimatedPayloadBytes = 0;
    std::vector<uint32_t> checkpointLengths;
};

class IStateSnapshotCapability {
public:
    virtual ~IStateSnapshotCapability() = default;

    // Static or load-time capability check (true if sessions can be snapshotted).
    virtual bool SupportsStateSnapshot() const noexcept = 0;

    // Model-level truncation capability (queryable before creating sessions).
    virtual aila::state::StateTruncationMode StateSnapshotTruncationMode() const noexcept {
        return aila::state::StateTruncationMode::ExactOnly;
    }

    // Describes snapshot geometry, estimated payload size, and current checkpoint lengths.
    virtual StateSnapshotDescriptor DescribeStateSnapshot(const IBackendSession& session) const = 0;

    // Emits model-owned sections (MainLayerState, optional RecurrentCheckpoints, etc.) into builder.
    // For pipeline-parallel models, the head stage coordinates all peer stages internally.
    virtual void ExportModelSections(
        Context& ctx,
        IBackendSession& session,
        aila::state::StateEnvelopeBuilder& builder) = 0;

    // Restores model-owned sections from a verified envelope reader. Returns restored context length.
    virtual int ImportModelSections(
        Context& ctx,
        IBackendSession& session,
        const aila::state::StateEnvelopeReader& reader) = 0;
};

// 5. Vision encoder ownership & per-session multimodal injection capability.
class IVisionCapability {
public:
    virtual ~IVisionCapability() = default;

    // True for Qwen4Exp (load vision encoder before backend->load() so VRAM is budgeted);
    // false for Qwen3.5 Hybrid / DiffusionGemma (load after backend->load()).
    virtual bool LoadVisionBeforeBackendWeights() const noexcept { return false; }

    // True for backends whose vision encoder should be attempted even if
    // spec.vision.enabled is not set (e.g. DiffusionGemma).
    virtual bool AlwaysTryLoadVision() const noexcept { return false; }

    // Loads and takes ownership of the backend's vision encoder (or falls back to text-only).
    virtual bool LoadVisionEncoder(
        Context& ctx,
        ModelWeights& weights,
        const ModelSpec& spec,
        const std::string& modelDir,
        const char* logPrefix,
        bool requireImageTokenId) = 0;

    virtual void ReleaseVisionEncoder() noexcept = 0;

    virtual bool VisionEnabled() const noexcept = 0;
    virtual int VisionImageTokenId() const noexcept = 0;
    virtual aila::vision::IVisionEncoder* VisionEncoder() noexcept = 0;
    virtual const aila::vision::IVisionEncoder* VisionEncoder() const noexcept = 0;

    // True for DiffusionGemma (flat 1D positions); false for Qwen3.5 / Qwen4Exp (3D MRoPE).
    virtual bool UsesFlatMropePositions() const noexcept { return false; }

    // Per-session multimodal hooks (shared-session path).
    virtual void SetSessionEmbeddingOverrides(
        IBackendSession& session,
        const std::vector<int>& positions,
        const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
        int hiddenSize) {
        (void)session;
        (void)positions;
        (void)embeddings;
        (void)hiddenSize;
    }
    virtual void ClearSessionEmbeddingOverrides(IBackendSession& session) { (void)session; }
    virtual void SetSessionMropePositions(
        Context& ctx,
        IBackendSession& session,
        const std::vector<int>& posT,
        const std::vector<int>& posH,
        const std::vector<int>& posW,
        int textPosDelta) {
        (void)ctx;
        (void)session;
        (void)posT;
        (void)posH;
        (void)posW;
        (void)textPosDelta;
    }
    virtual void ClearSessionMropePositions(IBackendSession& session) { (void)session; }
    virtual void TrimSessionVisionStateToLength(
        IBackendSession& session,
        int newLength,
        int newTextPosDelta) {
        (void)session;
        (void)newLength;
        (void)newTextPosDelta;
    }
};

// 6. Auxiliary model hooks (weight loading, Mimi vocoder, warmup, family metadata).
class IAuxiliaryModelCapability {
public:
    virtual ~IAuxiliaryModelCapability() = default;

    // Weight loading & shard release hooks.
    virtual bool PrefersLazyWeights(const ModelSpec& spec, bool hasLora) const noexcept {
        (void)spec;
        (void)hasLora;
        return false;
    }
    virtual bool IncludeVisualInLazyWeights(const ModelSpec& spec) const noexcept {
        (void)spec;
        return false;
    }
    virtual void PrepareWeightsBeforeLoad(ModelWeights& weights, const ModelSpec& spec) const {
        (void)weights;
        (void)spec;
    }
    virtual size_t ReleaseUnusedWeightShards(ModelWeights& weights, bool hasMtp) const {
        (void)weights;
        (void)hasMtp;
        return 0;
    }

    // Post-load auxiliary components (e.g. Qwen3TTS Mimi vocoder).
    virtual bool LoadAuxiliaryComponents(
        Context& ctx,
        const std::string& modelDir,
        std::string* errorMessage) {
        (void)ctx;
        (void)modelDir;
        (void)errorMessage;
        return true;
    }
    virtual bool RequiresMimiEncoder() const noexcept { return false; }
    virtual bool RequiresAudioEncoder() const noexcept { return false; }

    // Warmup & generation behavior hooks.
    virtual bool DefaultInitWarmupEnabled(const ModelSpec& spec) const noexcept {
        (void)spec;
        return true;
    }
    virtual bool ShouldSkipSharedWarmup() const noexcept { return false; }
    virtual void SetWarmupMode(bool entering) noexcept { (void)entering; }
    virtual void WarmupPrefillKernels(Context& ctx) { (void)ctx; }
    virtual int DefaultWarmupPrefillRows() const noexcept { return 2; }
    virtual bool UsesExtendedSharedWarmup() const noexcept { return false; }

    virtual int DefaultPrefillChunkSize(const ModelSpec& spec) const noexcept {
        (void)spec;
        return 0;
    }
    virtual bool PrefersHostTokenIds() const noexcept { return false; }
    virtual bool SupportsTokenwisePrefillDebug() const noexcept { return false; }
    virtual bool ForceDecodeChunkSizeOne() const noexcept { return false; }
    virtual bool SupportsRecurrentPrefillAnchor() const noexcept { return false; }
    virtual bool SupportsOpenThinkPrefixRestore() const noexcept { return false; }
    virtual bool SupportsThinkingSamplingTuning() const noexcept { return false; }
    virtual const char* ThinkingCloseTag() const noexcept { return "</think>"; }
    virtual bool ThinkingCloseAppendsNewlines() const noexcept { return true; }
    virtual const char* FamilyLogTag(bool denseWeights) const noexcept {
        (void)denseWeights;
        return "unknown";
    }

};

// 7. Block-diffusion generation capability (DiffusionGemma).
class IDiffusionCapability {
public:
    virtual ~IDiffusionCapability() = default;

    // Causal encoder prefill/decode: embeds tokens, runs all layers, appends
    // K/V to the internal cache. No logits are produced.
    virtual bool DiffusionEncode(
        Context& ctx,
        const int* tokenIdsDevice,
        int seqLen,
        std::string* errorMessage) = 0;

    // Bidirectional canvas decode over [cached KV + canvas KV]. Reads the KV
    // cache without writing; returns softcapped fp32 logits [canvas_len, vocab].
    virtual Tensor& DiffusionDecodeCanvas(
        Context& ctx,
        const int* canvasIdsDevice,
        const sycl::ext::oneapi::bfloat16* scEmbedsDevice,
        int canvasLen,
        float temperature = 1.0f) = 0;

    // Optional device buffers computed during fused post-logits decode.
    virtual int* DiffusionArgmaxDevice() noexcept { return nullptr; }
    virtual float* DiffusionEntropyDevice() noexcept { return nullptr; }

    // Computes soft embeddings = softmax(logits) @ embed^T * embed_scale (bf16).
    // logits: [canvas_len, vocab] fp32; out: [canvas_len, hidden] bf16.
    virtual Tensor& DiffusionComputeSoftEmbeds(
        Context& ctx,
        Tensor& logitsF32,
        int canvasLen) = 0;

    virtual int DiffusionHiddenSize() const noexcept = 0;
    virtual void DiffusionLastSoftEmbedTiming(
        double& softmaxSubmitMs,
        double& gemmSubmitMs) const noexcept {
        softmaxSubmitMs = 0.0;
        gemmSubmitMs = 0.0;
    }
    virtual void RunBlockDiffusionWarmup(Context& ctx, const ModelSpec& spec) = 0;
};
