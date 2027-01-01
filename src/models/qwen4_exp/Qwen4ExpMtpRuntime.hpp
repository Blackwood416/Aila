#pragma once
#include "Qwen4ExpMtpDraft.hpp"
#include "Qwen4ExpPromptLookup.hpp"
#include "models/DecodeWindowTypes.hpp"
#include "ops/GreedyOps.hpp"
#include <array>
#include <memory>
#include <vector>

// Called only under the owning DeviceRuntime execution mutex. Weights and
// rollback scratch are shared; each session owns its draft KV and last hidden.
// Under Pipeline Parallelism (PP), the draft model runs on the tail stage
// (where final_norm, lm_head, logits, and output hidden4 reside) while
// recurrent target checkpoints and rollbacks run stage-locally in parallel
// across all pipeline stages.
class Qwen4ExpMtpRuntime {
public:
    struct State {
        struct Snapshot {
            int length = -1;
            std::vector<sycl::ext::oneapi::bfloat16> lastHidden;
            std::vector<sycl::ext::oneapi::bfloat16> indexerKTail;
        };
        std::unique_ptr<Qwen4ExpMtpDraft::State> draft;
        Tensor lastHidden;
        int length = 0;
        int maxValidDraftLength = 0;
        bool valid = true;
        bool gpuSuspended = false;
        bool syclQueueIdleAfterTail = false;
        std::vector<sycl::ext::oneapi::bfloat16> suspendedLastHidden;
        std::vector<Snapshot> snapshots;
        Qwen4ExpPromptLookup history;   // committed tokens; only ever a source of draft guesses
    };
    struct SpecSessionCtx {
        Qwen4ExpBnb4Backend::Session* session = nullptr;
        State* state = nullptr;
        std::array<int, 4> proposal{};
        int width = 0;
        int start = 0;
        int savedDraftBlocksAfterStep1 = 0;
        int effK = 1;
        bool doSample = false;
        bool allDraftL0 = false;
        bool hasDraft = false;
        std::array<int32_t, 3 * 64> draftTopkIds{};
        std::array<float, 3 * 64> draftTopkProbs{};
    };
    struct PendingStage0Rollback {
        bool valid = false;
        Qwen4ExpBnb4Backend::Session* session = nullptr;
        std::array<int, 4> proposal{};
        int start = 0;
        int width = 0;
        int emitted = 0;
    };
    Qwen4ExpMtpRuntime(Context&, Qwen4ExpBnb4Backend&, ModelWeights&, int capacity);
    ~Qwen4ExpMtpRuntime();
    static size_t SessionBytes(int capacity, std::optional<bool> int8KvOverride = std::nullopt);
    // Load-time policy for the draft window, clamped to the model's sequence
    // budget. AILA_Q4E_MTP_MAX_CONTEXT (default 262144) keeps today's bound;
    // raising it only widens which sessions may draft, never the T1 path.
    static int EffectiveCapacity(int maxSequenceLength);
    // MTP service window in tokens. Decode windows are used only while the
    // session fits: AfterForward invalidates State past this length and the
    // caller's admission check must reject windows at Capacity()-1 or above,
    // so longer sessions silently take the plain T1 path.
    int Capacity() const noexcept { return capacity; }
    int ConfiguredWidth() const noexcept { return configuredWidth; }
    // Widest window ForwardWindow may choose by itself (AILA_Q4E_MTP_PROMPT_LOOKUP).
    int MaxWidth() const noexcept { return promptLookup_ ? 4 : configuredWidth; }
    // Load-time warmup only: run the next windows at exactly this width.
    void ForceWidth(int width) noexcept { forcedWidth_ = width; }
    void ResetStats() noexcept { windows = 0; accepted = 0; }
    std::array<ops::GreedyResult, 4> Select(int rows);
    std::unique_ptr<State> CreateState();
    void SyncPendingL0();
    void SyncDraftQueue();
    void InvalidateSession(uint64_t session_id, const State* state) noexcept;
    void SuspendState(State&);
    void ResumeState(State&);
    void SaveSnapshot(State&);
    bool RestoreSnapshot(State&, int length);
    size_t EstimatePdDraftBytes(const State&) const;
    size_t ExportPdDraftState(State&, void* dst, size_t capacity);
    bool ImportPdDraftState(State&, const void* src, size_t size, int expectedTargetLength);
    void ConsumePipelinedPrefillChunk(State&, int baseStart, const int* allTokens, int totalCount,
                                      int chunkOffset, int chunkLen, bool isLastChunk);
    void AfterForward(State&, int start, const std::vector<int>& tokens);
    aila::inference::DecodeWindowResult ForwardWindow(Qwen4ExpBnb4Backend::Session&,
        State&, int pending, const aila::inference::DecodeWindowSelector&, int maxWidth = 0,
        const aila::inference::SamplingInput* sampling = nullptr);
    // --- Overlapped PP=2 Speculative Ping-Pong hooks ---
    void DraftForSpecPingPong(Qwen4ExpBnb4Backend::Session&, State&, int pending, int maxWidth,
                              const aila::inference::SamplingInput* sampling, SpecSessionCtx& outCtx);
    void RunSpecStage0(Qwen4ExpBnb4Backend::Session&, const SpecSessionCtx&, uint32_t slot,
                       const PendingStage0Rollback* prevRb);
    aila::inference::DecodeWindowResult RunSpecStageTailAndDraft(
        Qwen4ExpBnb4Backend::Session&, State&, SpecSessionCtx&, uint32_t slot,
        const aila::inference::DecodeWindowSelector&, const aila::inference::SamplingInput* sampling,
        PendingStage0Rollback& outStage0Rb,
        bool draftNext, int nextPendingLimit, const aila::inference::SamplingInput* nextSampling);
    void FlushSpecStage0Rollback(uint32_t slot, PendingStage0Rollback& rb);
private:
    Context& headCtx;
    Qwen4ExpBnb4Backend& headTarget;
    Context* draftCtx_ = nullptr;
    Qwen4ExpBnb4Backend* draftTarget_ = nullptr;
    int capacity;
    int configuredWidth = 2;
    bool promptLookup_ = false;
    int forcedWidth_ = 0;
    int numLayers_ = 48;
    int hcHidden_ = 10240;
    int linearAllDim_ = 16480;
    int stateFloats_ = 48 * 128 * 128;
    int convFloats_ = 3 * 10240;
    int pleFloats_ = 9 * 10240;
    int stateChunks_ = (48 * 128 * 128) / 4;
    int convChunks_ = (3 * 10240) / 4;
    int layerChunks_ = (48 * 128 * 128 + 3 * 10240) / 4;
    size_t maxGdnVDim_ = 48u * 128u;
    std::unique_ptr<Qwen4ExpMtpDraft> draft;
    Tensor hiddenRows, ids, greedyPartials, greedyResult;
    ops::GreedyResult* greedyResultHost = nullptr;
    int32_t* sampleIdsHost_ = nullptr;
    int32_t* draftTopkIdsHost_ = nullptr;
    float* draftTopkProbsHost_ = nullptr;
    int32_t* targetTopkIdsHost_ = nullptr;
    float* targetTopkProbsHost_ = nullptr;
    uint64_t windows = 0, accepted = 0;
    uint64_t copyWindows_ = 0, copyProposed_ = 0, copyAccepted_ = 0;

    // Device pointers of one stage's recurrent checkpoint layout: stage DeltaNet
    // layers (state then conv ring, layer-major), followed on Stage 0 by the PLE conv ring.
    struct RecurrentCheckpointPtrs;
    struct L0CopyCapture;
    struct L0RollbackCache;
    struct StageState;
    std::vector<std::unique_ptr<StageState>> stages_;
    std::unique_ptr<StageState> stage0_slot1_;
    StageState& GetStage0Slot(uint32_t slot);

    Qwen4ExpBnb4Backend::Session& StageSession(Qwen4ExpBnb4Backend::Session& headSess, size_t stageIdx);
    void BindStageCheckpoint(StageState&, Qwen4ExpBnb4Backend::Session&, RecurrentCheckpointPtrs&);
    void SubmitStageCheckpoint(StageState&, const RecurrentCheckpointPtrs&, bool capture,
                               int keepPleRows = 1, bool skipLinearState = false);
    bool TrySubmitStageL0CopyCapture(StageState&, Qwen4ExpBnb4Backend::Session&,
                                     const RecurrentCheckpointPtrs&);
    bool TrySubmitStageL0Rollback(StageState&, Qwen4ExpBnb4Backend::Session&, int emitted, int ringSlots);
    void WaitStageL0Capture(StageState&);
    void WaitStageL0Rollback(StageState&);
    void WaitPendingL0Capture();
    void WaitPendingL0Rollback();
    bool CaptureStage(StageState&, Qwen4ExpBnb4Backend::Session&, bool syclAlreadyIdle);
    bool CaptureAll(Qwen4ExpBnb4Backend::Session&, bool tailSyclAlreadyIdle,
                    std::vector<bool>& stageUsedL0Copy);
    void RestoreStage(StageState&, Qwen4ExpBnb4Backend::Session&, int keepPleRows = 1,
                      bool skipLinearState = false, bool publishGdnHeads = true);
    // width is the verified window; 0 when the check left the indexer-K ring uncompacted.
    bool RollbackStage(StageState&, Qwen4ExpBnb4Backend::Session&,
                       const std::array<int, 4>& proposal, int start, int emitted, bool verifyOrder, int width = 0);
    bool RollbackAll(Qwen4ExpBnb4Backend::Session&, const std::array<int, 4>& proposal,
                     int start, int emitted, bool verifyOrder, int width = 0);
    // {saved, live} pointers of the indexer-K ring tail of every streamed full-attention layer of the stage.
    std::vector<std::pair<sycl::ext::oneapi::bfloat16*, sycl::ext::oneapi::bfloat16*>> IndexerTails(
        StageState&, Qwen4ExpBnb4Backend::Session&);
};
