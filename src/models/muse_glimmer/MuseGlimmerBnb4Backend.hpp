#pragma once

#include "models/IModelBackend.hpp"
#include "core/ExecutionPolicy.hpp"
#include "core/InterGpuTransport.hpp"
#include "core/Tensor.hpp"
#include "memory/KVCache.hpp"
#include "ops/Ops.hpp"
#include "ops/muse_glimmer/MuseKvqsa13Global.hpp"
#include "MusePrefixCache.hpp"
#include "MuseGlimmerW4A8Prefill.hpp"
#include "ops/Projection.hpp"
#include "utils/SafeTensors.hpp"
#include "types/Types.hpp"
#include "core/pipeline/PipelinePlan.hpp"
#include "core/pipeline/StageWorker.hpp"

#include <aurex/ops_hc_moe.hpp>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ops { struct MuseTreeVerifyCtrl; }

namespace aila { class DFlash2Runtime; }

// Per-layer bindings of the Muse Glimmer 1.5 dense NF4 text stack.
//
// Everything here is fixed at load time; the projections keep their mutable
// execution state inside the single backend execution slot, so a Session only
// owns KV state and no weight or scratch memory.
struct MuseGlimmerLayer {
    // Centered RMSNorm block weights, synthesized as (1 + w) in bf16 at load
    // time so the kernels apply x * rsqrt(mean(x^2) + eps) * (1 + w).
    Tensor* input_ln_weight = nullptr;      // eps = rms_norm_eps
    Tensor* pre_ff_ln_weight = nullptr;     // eps = rms_norm_eps
    Tensor* post_attn_ln_weight = nullptr;  // eps = post_norm_eps
    Tensor* post_ff_ln_weight = nullptr;    // eps = post_norm_eps

    // Weightless QK-norm weights (bf16 ones): the checkpoint has no q_norm or
    // k_norm tensors. Both bind the single shared ones vector of the backend.
    // Q is additionally scaled by qk_scale_factor, K is not.
    Tensor* q_norm_weight = nullptr;
    Tensor* k_norm_weight = nullptr;

    Projection qkv_proj;        // fused NF4 [q | k | v]
    Projection attn_gate_proj;  // NF4 self_attn.gate_proj (attention output gate)
    Projection o_proj;          // NF4 self_attn.o_proj
    Projection gate_up_proj;    // fused NF4 [mlp.gate | mlp.up]
    Projection down_proj;       // NF4 mlp.down_proj

    // Optional Aurex INT4Sym (U8 packed + BF16/F32 scales) path.
    struct Int4SymProj {
        Tensor packed;
        Tensor scales;
        int in_features = 0;
        int out_features = 0;
        int group_size = 64;
        bool s4_ba = false; // native Aurex INT4Sym (false)
        bool valid() const { return packed.valid() && scales.valid(); }
    };
    Int4SymProj int4_qkv_proj;
    Int4SymProj int4_attn_gate_proj;
    Int4SymProj int4_o_proj;
    Int4SymProj int4_gate_up_proj;
    Int4SymProj int4_down_proj;

    bool sliding = false;   // sliding_attention layer (causal + window)
    float ropeTheta = 0.0f; // 0 = NoPE (full_attention layer)
    int cacheIndex = 0;
};

// Dense (non-MoE) Muse Glimmer 1.5 text backend: bitsandbytes NF4 uint8
// projections + BF16 norms, embedding and untied lm_head.
//
// Math (see modeling_muse_glimmer.py / mg15_ref/muse_ref.py):
//   h = weightless RMSNorm(embed[token])
//   per layer: centered input norm (1e-5) -> gated GQA attention with
//     weightless QK norm (Q * 3.87), RoPE on sliding layers only, sliding
//     window 2048 on sliding layers, sigmoid(attn_gate) * attn_out ->
//     o_proj -> centered post-attention norm (1e-8) + residual ->
//     centered pre-FFN norm (1e-5) -> SwiGLU MLP -> centered post-FFN
//     norm (1e-8) + residual
//   h = weighted RMSNorm(h, 1e-5) -> lm_head -> x / sqrt(26) -> softcap 20
//
// Numeric delta sources vs the fp32 numpy reference (mg15_ref/muse_ref.py,
// golden.json produced with its bf16 emulation on):
//   * centered block RMSNorm weights are synthesized as bf16(1 + w) at load
//     time. For w near zero this rounds 1 + w at a scale of 1, so the
//     multiplier can be off by up to 2^-8 (~0.4%) where the reference keeps
//     fp32 (1 + w);
//   * the residual stream is a BF16 tensor, so every residual add
//     `hidden = residual + post_norm(sublayer)` rounds the sum to BF16, whereas
//     the HuggingFace path keeps the residual in fp32 and the reference only
//     rounds after the same add. The differences are largest exactly at
//     post_norm outputs near zero, where the bf16 ULP of the larger residual
//     dominates the small added value;
//   * lm_head accumulates in fp32 (gemv_bf16 / gemm_bf16_nt) and writes BF16,
//     then the epilogue runs in fp32 (scale, softcap) and stores BF16 again;
//   * attention is computed on BF16 KV with fp32 softmax accumulation.
// Together these give the measured |dlogit| ~0.03 / cosine ~0.9988 on the
// fixture; the greedy-margin tolerance in the session test is sized for that
// noise floor (see MuseGlimmerSessionTests.cpp).
class MuseGlimmerBnb4Backend : public IModelBackend,
                               public ISessionCapability,
                               public IBatchDecodeCapability,
                               public IPipelineParallelCapability,
                               public IVisionCapability,
                               public IAuxiliaryModelCapability,
                               public IStateSnapshotCapability {
    using bf16 = sycl::ext::oneapi::bfloat16;
    struct SessionOwner {};
    struct L0DecodePlan;
    struct L0DecodePlanDeleter {
        void operator()(L0DecodePlan* p) const noexcept;
    };
    struct L0VerifyPlan;
    struct L0VerifyPlanDeleter {
        void operator()(L0VerifyPlan* p) const noexcept;
    };
    struct L0BatchPlan;
    struct L0BatchPlanDeleter {
        void operator()(L0BatchPlan* p) const noexcept;
    };

public:
    // Shared pipeline-parallel primitives (src/models/PipelineParallel.hpp).
    using PipelineStageSpec = aila::pipeline::PipelineStageSpec;
    using StageWorker = aila::pipeline::StageWorker;

    // Sliding-window ring KV pool: the 39 sliding_attention layers keep only a
    // ring of min(capacity, 2 * sliding_window) rows per layer (one window is
    // the live attention set; the second window preserves the rows a Truncate
    // rewind of up to one window needs), while the 13 full_attention (NoPE)
    // layers keep the full [0, capacity) pool. Per-token cost for long
    // contexts is therefore 13 * 1024 B = 13 312 B/token plus a fixed
    // 39 * 1024 B * 2 * 2048 B ring (about 164 MB) instead of 53 248 B/token.
    // The ceiling matches the model's default max_position_embeddings; larger
    // requests are rejected at load/session creation and the device budget is
    // checked before any session allocation.
    static constexpr int kMaxContextTokens = 1048576;

    // Session resources are independent; the backend's projections, scratch
    // and logits remain one execution slot. Callers serialize all operations,
    // keep Context/model resources alive, and drain the queue before destroying
    // a Session. No weights or execution buffers are copied into a Session.
    class Session : public IBackendSession {
    public:
        ~Session() override;
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        Session(Session&&) = delete;
        Session& operator=(Session&&) = delete;

        int CurrentLength() const override { return currentLen_; }
        int PipelineTailLength() const noexcept override {
            return peer_sessions_.empty() || !peer_sessions_.back()
                ? currentLen_
                : peer_sessions_.back()->currentLen_;
        }
        Session* PipelineTailSession() noexcept {
            return peer_sessions_.empty() ? this : peer_sessions_.back().get();
        }
        const Session* PipelineTailSession() const noexcept {
            return peer_sessions_.empty() ? this : peer_sessions_.back().get();
        }
        int Capacity() const override { return capacity_; }
        // KV bytes owned by this stage (used by the per-stage memory reservation).
        std::size_t CacheBytes() const override { return cacheBytes_; }
        bool HasVisionOrMrope() const noexcept override { return has_vision_; }
        bool CanReplayTextSuffix() const noexcept override { return true; }
        // Own + follower-stage cache bytes (head sessions only).
        std::size_t TotalCacheBytes() const;
        // Test/diagnostic only: number of L0 decode command lists this session
        // has compiled. Distinguishes plan reuse from a rebuild without
        // depending on log wording.
        uint64_t L0PlanCompileCount() const noexcept { return l0PlanCompileCount_; }

    private:
        friend class MuseGlimmerBnb4Backend;
        // One layer's K/V pool. Full layers are [kv_heads, capacity, head_dim]
        // (BF16, or symmetric per-token/per-head INT8 with f32 scales when
        // AILA_MUSE_GLOBAL_KV_INT8=1); sliding layers are either the same
        // linear layout when capacity <= 2 * sliding_window (no wrap possible)
        // or a ring of [kv_heads, 2 * sliding_window, head_dim] rows addressed
        // by pos % rows. `ring` marks the wrapped layout.
        struct KvLayer {
            Tensor k;
            Tensor v;
            Tensor k_scale;
            Tensor v_scale;
            int rows = 0;
            int window = 0;
            bool ring = false;
            bool int8_kv = false;
            bool on_host = false;
        };
        Session(Context& ctx, const MuseGlimmerTextConfig& config, int capacity,
                int cacheLayerCount, int layerBegin,
                std::shared_ptr<const SessionOwner> owner);

        KvLayer& kv(std::size_t localIndex) { return kvLayers_[localIndex]; }
        const KvLayer& kv(std::size_t localIndex) const { return kvLayers_[localIndex]; }
        void advance(int count) { currentLen_ += count; }
        void reset() {
            currentLen_ = 0;
            embeddingOverridePositions_.clear();
            embeddingOverrideValues_.clear();
            embeddingOverrideHiddenSize_ = 0;
            has_vision_ = false;
        }
        void truncate(int length) { currentLen_ = length; }
        void DestroyL0Plan() noexcept;

        Context* context_ = nullptr;
        std::shared_ptr<const SessionOwner> owner_;
        std::vector<KvLayer> kvLayers_;
        std::unique_ptr<L0DecodePlan, L0DecodePlanDeleter> l0_plan_;
        std::unique_ptr<L0VerifyPlan, L0VerifyPlanDeleter> l0_verify_plan_;
        std::unique_ptr<ops::MuseKvqsa13Global::SessionState> kvqsa_state_;
        uint64_t l0PlanCompileCount_ = 0;
        int capacity_ = 0;
        int currentLen_ = 0;
        int cacheLayerCount_ = 0;
        std::size_t cacheBytes_ = 0;
        std::vector<int> token_history_;
        // Vision embedding overrides (already rms_norm_unweighted by MuseGlimmerVisionEncoder).
        std::vector<int> embeddingOverridePositions_;
        std::vector<bf16> embeddingOverrideValues_;
        int embeddingOverrideHiddenSize_ = 0;
        bool has_vision_ = false; // Sticky per session until Reset/Truncate(0): guards PrefixCache.
        // Follower-stage sessions created by the pipeline head (one per peer).
        std::vector<std::unique_ptr<Session>> peer_sessions_;
    };

    MuseGlimmerBnb4Backend() = default;
    ~MuseGlimmerBnb4Backend() override;

    bool load(Context& ctx, ModelWeights& weights, const ModelSpec& spec,
              int max_seq_len, std::string* error_message) override;
    Tensor& forward(Context& ctx, const int* token_ids_device, int seq_len) override;
    Tensor& forward(Context& ctx, const int* token_ids_device, int seq_len,
                    const ForwardOptions& options) override;
    void reset() override;
    bool truncate_kv_cache(int new_len) override;
    int get_current_context_len() const override {
        return defaultSession_ ? defaultSession_->CurrentLength() : 0;
    }
    int max_seq_len() const override { return max_seq_len_; }
    int vocab_size() const override { return cfg_.vocab_size; }
    int hidden_size() const noexcept { return hidden_size_; }
    int num_hidden_layers() const noexcept { return cfg_.num_hidden_layers; }
    ModelFamily family() const override { return ModelFamily::MuseGlimmer; }

    // --- Pipeline parallelism (PP) ---
    void SetPipelineStageSpec(const PipelineStageSpec& cfg) noexcept { stage_cfg_ = cfg; }
    const PipelineStageSpec& pipeline_stage_config() const noexcept { return stage_cfg_; }
    bool is_pipeline_stage() const noexcept { return stage_cfg_.is_pipeline(); }
    int pipeline_stage_count() const noexcept { return stage_cfg_.stage_count; }
    int stage_layer_begin() const noexcept {
        return std::clamp(stage_cfg_.layer_begin, 0,
                          (stage_cfg_.layer_end >= 0 && stage_cfg_.layer_end < cfg_.num_hidden_layers)
                              ? stage_cfg_.layer_end
                              : cfg_.num_hidden_layers);
    }
    int stage_layer_end() const noexcept {
        return stage_cfg_.layer_end < 0
            ? cfg_.num_hidden_layers
            : std::clamp(stage_cfg_.layer_end, stage_layer_begin(), cfg_.num_hidden_layers);
    }
    int stage_layer_count() const noexcept { return stage_layer_end() - stage_layer_begin(); }
    bool owns_layer(int layer_index) const noexcept {
        return layer_index >= stage_layer_begin() && layer_index < stage_layer_end();
    }
    // Layer ranges [begin, end) of every stage in the pipeline: this stage
    // first, then the follower stages held by the head backend. The session KV
    // reservation sums over all of them (see Model.cpp and SessionMemory.hpp).
    std::vector<std::pair<int, int>> pipeline_stage_layer_ranges() const;
    bool is_pipeline_head() const noexcept { return !pp_peers_.empty(); }
    bool SupportsPipelinePingPong() const noexcept override {
        static const bool s_pp = aila::env::read_flag("AILA_MUSE_PP_PINGPONG", true);
        return s_pp && pp_peers_.size() == 1 && pp_transport_ != nullptr;
    }
    int PipelinePeerCount() const noexcept { return static_cast<int>(pp_peers_.size()); }
    Context& PipelinePeerContext(int p) { return *pp_peers_[static_cast<size_t>(p)].ctx; }
    MuseGlimmerBnb4Backend& PipelinePeerBackend(int p) { return *pp_peers_[static_cast<size_t>(p)].backend; }
    Context& PipelineTailContext() { return *pp_peers_.back().ctx; }
    MuseGlimmerBnb4Backend& PipelineTailBackend() { return *pp_peers_.back().backend; }
    aila::multigpu::InterGpuTransport* PipelineTransport() noexcept { return pp_transport_.get(); }
    void SubmitPipelineTailTask(std::function<void()> fn) {
        pp_peers_.back().worker->Submit(std::move(fn));
    }
    std::exception_ptr WaitPipelineTailTask() { return pp_peers_.back().worker->Wait(); }
    // Writable hidden input of a follower stage (populated by transport Recv).
    void EnsureStageHiddenCapacity(Context& ctx, int rows) { ensure_runtime_buffers(ctx, rows); }
    void* StageHiddenData() { return buf_.hidden.data(); }
    void ensure_wire_i8_buffers(Context& ctx, int rows);
    void* StageWireI8Data() { return wire_i8_.data(); }
    void* StageWireScaleData() { return wire_scale_.data(); }
    std::size_t StageHiddenBytes(int rows) const {
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden_size_) * sizeof(sycl::ext::oneapi::bfloat16);
    }
    void* StageLogitsData() { return buf_.logits.data(); }

    // Explicit sessions require BF16 KV (AILA_KV_QUANT=0), like every other
    // shared-model backend.
    std::unique_ptr<Session> CreateSession(Context& ctx);
    // The returned logits belong to the execution slot and must be consumed
    // before the next forward call (including calls through the legacy API).
    Tensor& Forward(Context& ctx, Session& session,
                    const int* tokenIdsDevice, int count,
                    const int* host_token_ids = nullptr,
                    bool skip_logits_d2d_if_l0_argmax = false,
                    bool keep_logits_on_tail_stage = false,
                    bool save_prefix_checkpoint = true);
    bool ConsumeLastL0Argmax(int* out_token_id) noexcept {
        if (last_l0_argmax_rows_ != 1) return false;
        if (out_token_id) *out_token_id = last_l0_argmax_[0].index;
        last_l0_argmax_rows_ = 0;
        return true;
    }
    bool ConsumeLastL0ArgmaxRows(int rows, int32_t* out_ids) noexcept {
        if (rows <= 0 || last_l0_argmax_rows_ != rows) return false;
        for (int i = 0; i < rows; ++i) out_ids[i] = last_l0_argmax_[static_cast<size_t>(i)].index;
        last_l0_argmax_rows_ = 0;
        return true;
    }
    bool PrefixCacheEnabled() const noexcept { return prefix_cache_ && prefix_cache_->Enabled(); }
    bool HasPrefixCacheCheckpoint(const Session& session) const;
    void SavePrefixCacheCheckpoint(Session& session, aila::muse::MusePrefixCache::DraftKvBlob df2_kv);
    int TryRestorePrefixCache(Context& ctx, Session& session, const int* incoming_tokens, int max_skip,
                              const aila::muse::MusePrefixCache::DraftKvRestoreFn& restore_df2 = {},
                              bool* out_df2_restored = nullptr);
    const std::vector<int>& SessionTokenHistory(const Session& session) const noexcept {
        return session.token_history_;
    }

    // Vision embedding overrides (Stage 0 / single-GPU only; already rms_norm_unweighted).
    void SetEmbeddingOverrides(Session& session,
                               const std::vector<int>& positions,
                               const std::vector<bf16>& embeddings,
                               int hiddenSize);
    void ClearEmbeddingOverrides(Session& session) noexcept;
    bool HasEmbeddingOverrides(const Session& session) const noexcept {
        return session.has_vision_ || !session.embeddingOverridePositions_.empty();
    }

    // Default session for the legacy single-session API (EngineGeneration
    // DFlash 2 path and diagnostics); created lazily and owned by the backend.
    Session& DefaultSession(Context& ctx);
    // DFlash 2 target hooks: raw embed_tokens gather [count, hidden] (no
    // post-embedding RMSNorm, the draft conditions on raw token embeddings),
    // untied lm_head without the target logits epilogue (the draft selector
    // applies its own multiplier/softcap), and a multi-row forward that emits
    // epilogued logits for every row [count, vocab] (the speculative verify
    // needs all rows' greedy targets). None of these touch the KV cache beyond
    // the ordinary Forward contract.
    void EmbedTokens(Context& ctx, const int* tokenIdsDevice, int count, Tensor& dst);
    void ForwardLmHead(Context& ctx, Tensor& input, Tensor& output, int rows);
    // Note: on a PP-head model, ForwardLegacyLogits returns a view resident on
    // the TAIL stage device (*tail.ctx), NOT on head `ctx`.
    Tensor& ForwardLegacyLogits(Context& ctx, Session& session,
                                const int* tokenIdsDevice, int count,
                                const int* hostTokenIds = nullptr);
    // One token for each distinct Session, in the supplied row order. B=1
    // retains Forward's original decode path; B=2..4 shares each layer's
    // projection weight reads while attention, KV writes and the position of
    // every row stay per Session. The returned contiguous [B, vocab] BF16 view
    // uses the execution slot. Validate the whole group before submission.
    bool SupportsDecodeBatch() const noexcept override;
    Tensor& ForwardDecodeBatch(Context& ctx, const std::vector<Session*>& sessions,
                               const int* deviceTokenIds);
    void run_decode_batch_stage(Context& ctx, const std::vector<Session*>& sessions,
                                const int* deviceTokenIds, bool inputIsHidden,
                                bool emitLogits, const int* hostTokenIds = nullptr);
    bool TryForwardL0BatchStage(Context& ctx, const std::vector<Session*>& sessions,
                                const int* deviceTokenIds, bool inputIsHidden,
                                bool emitLogits, const int* hostTokenIds = nullptr);
    void ForwardDecodeStage0(Context& ctx, const std::vector<Session*>& sessions,
                             const int* tokenIdsDevice, const int* hostTokenIds,
                             uint32_t slot);
    Tensor& ForwardDecodeStageTail(const std::vector<Session*>& sessions, uint32_t slot,
                                   int* outL0ArgmaxRows = nullptr,
                                   std::array<aurex::ArgmaxMarginResult, 4>* outL0Argmax = nullptr);
    // C10-1: Overlapped PP=2 speculative ping-pong hooks (GPU 0 runs Stage 0
    // of request A while GPU 1 runs Stage 1 + draft of request B).
    void ForwardVerifyStage0(Context& ctx, Session& session,
                             const int* tokenIdsDevice, const int* hostTokenIds,
                             int count, uint32_t slot,
                             const void* auxSrcDev = nullptr, size_t auxBytes = 0,
                             const ops::MuseTreeVerifyCtrl* treeCtrl = nullptr);
    Tensor& ForwardVerifyStageTail(Session& session, int count, uint32_t slot,
                                   void* auxDstDev = nullptr, size_t auxDstCap = 0,
                                   const ops::MuseTreeVerifyCtrl* treeCtrl = nullptr);
    // Stage 2K: Optional per-slot draft tree metadata for VerifyBatch (node 0 = anchor, parent[n] < n).
    struct MuseVerifyTreeMeta {
        static constexpr int kMaxSlots = 4;
        static constexpr int kMaxNodes = 16;
        bool active = false;
        int8_t depth[kMaxSlots][kMaxNodes]{};
        uint16_t anc_mask[kMaxSlots][kMaxNodes]{};
    };
    struct TreeVerifySpec {
        uint32_t active = 0;
        int8_t depth[16]{};
        uint16_t anc_mask[16]{};
    };
    void ForwardVerifyStage0(Context& ctx, Session& session,
                             const int* tokenIdsDevice, const int* hostTokenIds,
                             int count, uint32_t slot,
                             const void* auxSrcDev, size_t auxBytes,
                             const TreeVerifySpec* treeSpec);
    Tensor& ForwardVerifyStageTail(Session& session, int count, uint32_t slot,
                                   void* auxDstDev, size_t auxDstCap,
                                   const TreeVerifySpec* treeSpec);
    void SetTreeVerifyCtrlAllStages(const TreeVerifySpec* spec) noexcept;

    // Stage 2B: Batched DFlash-2 verify across c=2..4 concurrent sessions
    // (M = sum(counts) <= 64), routing linear projections through Aurex native W4A8
    // ESIMD XMX kernels so weights are read 1x without oneDNN.
    bool SupportsVerifyBatch() const noexcept;
    void ForwardVerifyBatchStage0(Context& ctx, const std::vector<Session*>& sessions,
                                  const std::vector<int>& counts,
                                  const int* hostTokenIds, uint32_t slot,
                                  const void* auxSrcDev = nullptr, size_t auxBytes = 0,
                                  const MuseVerifyTreeMeta* treeMeta = nullptr);
    Tensor& ForwardVerifyBatchStageTail(const std::vector<Session*>& sessions,
                                        const std::vector<int>& counts,
                                        uint32_t slot,
                                        void* auxDstDev = nullptr, size_t auxDstCap = 0,
                                        const MuseVerifyTreeMeta* treeMeta = nullptr);
    void CompactTreeKvLocalStage(Session& session, int startPos, int commitLen, const int8_t* path);
    void SetTreeVerifyCtrlAllStages(const ops::MuseTreeVerifyCtrl* ctrl) noexcept;
    int TruncateLocalStage(Session& session, int newLength);
    // Optional cooperative intra-prefill yield checked between PP micro-chunks.
    void SetPrefillYieldFlag(const std::atomic<bool>* flag) noexcept override { prefill_yield_flag_ = flag; }
    size_t LastPrefillProcessed(size_t /*fallbackCount*/) const noexcept override { return last_prefill_processed_; }
    size_t LastPrefillProcessed() const noexcept { return last_prefill_processed_; }
    void Reset(Session& session);
    // Returns the restored length. Invalid lengths leave the Session intact.
    int Truncate(Session& session, int newLength);

    void SetExecutionPolicy(const aila::ExecutionPolicy& policy) override;
    const aila::ExecutionPolicy& GetExecutionPolicy() const { return policy_; }

    // Capability accessors
    ISessionCapability* AsSessionCapability() noexcept override { return this; }
    const ISessionCapability* AsSessionCapability() const noexcept override { return this; }
    IBatchDecodeCapability* AsBatchDecodeCapability() noexcept override { return this; }
    const IBatchDecodeCapability* AsBatchDecodeCapability() const noexcept override { return this; }
    IPipelineParallelCapability* AsPipelineParallelCapability() noexcept override { return this; }
    const IPipelineParallelCapability* AsPipelineParallelCapability() const noexcept override { return this; }
    IVisionCapability* AsVisionCapability() noexcept override { return this; }
    const IVisionCapability* AsVisionCapability() const noexcept override { return this; }
    IAuxiliaryModelCapability* AsAuxiliaryModelCapability() noexcept override { return this; }
    IStateSnapshotCapability* AsStateSnapshotCapability() noexcept override { return this; }

    bool SupportsStateSnapshot() const noexcept override { return sessionOwner_ != nullptr; }
    aila::state::StateTruncationMode StateSnapshotTruncationMode() const noexcept override {
        return aila::state::StateTruncationMode::ExactOnly;
    }
    StateSnapshotDescriptor DescribeStateSnapshot(const IBackendSession& session) const override;
    void ExportModelSections(Context& ctx,
                             IBackendSession& session,
                             aila::state::StateEnvelopeBuilder& builder) override;
    int ImportModelSections(Context& ctx,
                            IBackendSession& session,
                            const aila::state::StateEnvelopeReader& reader) override;
    const IAuxiliaryModelCapability* AsAuxiliaryModelCapability() const noexcept override { return this; }

    // ISessionCapability
    bool ValidateAndEstimateSessionMemory(
        const ModelSpec& spec, int& maxSeqLen, size_t maxRecurrentSnapshots,
        bool useInt8Kv, int& outVocabSize,
        aila::memory::SessionMemoryReservation& outReservation,
        std::string* errorMessage) const override;
    void UpdatePostLoadSessionMemory(
        const ModelSpec& spec, int maxSeqLen, size_t maxRecurrentSnapshots,
        bool useInt8Kv,
        aila::memory::SessionMemoryReservation& ioReservation) const override;
    std::unique_ptr<IBackendSession> CreateBackendSession(
        Context& ctx, size_t maxRecurrentSnapshots) override {
        (void)maxRecurrentSnapshots;
        return CreateSession(ctx);
    }
    Tensor& ForwardSession(Context& ctx, IBackendSession& session,
                           const int* tokenIdsDevice, int count,
                           const ForwardOptions& options) override {
        return Forward(ctx, static_cast<Session&>(session), tokenIdsDevice, count,
                       options.host_token_ids, options.skip_logits_d2d_if_l0_argmax, false);
    }
    bool SupportsLegacyPrefillLogits() const noexcept override { return true; }
    Tensor& ForwardSessionLegacyLogits(Context& ctx, IBackendSession& session,
                                       const int* tokenIdsDevice, int count) override {
        return ForwardLegacyLogits(ctx, static_cast<Session&>(session), tokenIdsDevice, count);
    }
    void ResetSession(IBackendSession& session) override {
        Reset(static_cast<Session&>(session));
    }
    int TruncateSession(IBackendSession& session, int newLength) override {
        return Truncate(static_cast<Session&>(session), newLength);
    }
    bool ConsumeLastSingleL0Argmax(int* outToken) override {
        return ConsumeLastL0Argmax(outToken);
    }

    // IBatchDecodeCapability
    int MaxBatchSize() const noexcept override { return 4; }
    Tensor& ForwardDecodeBatchSessions(
        Context& ctx, const std::vector<IBackendSession*>& sessions,
        const int* tokenIdsDevice, const int* hostTokenIds,
        bool skipLogitsD2DIfL0Argmax) override;
    bool ConsumeLastBatchArgmax(int expectedRows, int32_t* outTokens) override {
        return ConsumeLastL0ArgmaxRows(expectedRows, outTokens);
    }

    // IPipelineParallelCapability
    bool IsPipelineEnabled() const noexcept override {
        return is_pipeline_stage() || is_pipeline_head();
    }
    const aila::pipeline::PipelineStageSpec& StageSpec() const noexcept override {
        return stage_cfg_;
    }
    const aila::pipeline::PipelinePlan* ActivePipelinePlan() const noexcept override {
        return nullptr;
    }
    void ExecutePipelinePingPongStep(
        Context& headCtx,
        const std::vector<SpecDecodeRowInput>& stage0Rows, uint32_t stage0Slot,
        const std::vector<SpecDecodeRowInput>& tailRows, uint32_t tailSlot,
        int vocabSize, int* headTokenIdsDevice,
        std::vector<SpecDecodeRowOutput>& tailResults) override;

    // IVisionCapability (opt-in via AILA_MUSE_VISION=1)
    bool LoadVisionBeforeBackendWeights() const noexcept override { return true; }
    bool LoadVisionEncoder(Context& ctx, ModelWeights& weights, const ModelSpec& spec,
                           const std::string& modelDir, const char* logPrefix,
                           bool requireImageTokenId) override;
    void ReleaseVisionEncoder() noexcept override {
        vision_encoder_.reset();
        vision_enabled_ = false;
        vision_image_token_id_ = -1;
    }
    bool VisionEnabled() const noexcept override { return vision_enabled_; }
    int VisionImageTokenId() const noexcept override { return vision_image_token_id_; }
    aila::vision::IVisionEncoder* VisionEncoder() noexcept override { return vision_encoder_.get(); }
    const aila::vision::IVisionEncoder* VisionEncoder() const noexcept override { return vision_encoder_.get(); }
    bool UsesFlatMropePositions() const noexcept override { return true; }
    void SetSessionEmbeddingOverrides(
        IBackendSession& session,
        const std::vector<int>& positions,
        const std::vector<bf16>& embeddings,
        int hiddenSize) override {
        SetEmbeddingOverrides(static_cast<Session&>(session), positions, embeddings, hiddenSize);
    }
    void ClearSessionEmbeddingOverrides(IBackendSession& session) override {
        ClearEmbeddingOverrides(static_cast<Session&>(session));
    }

    // IModelBackend default-session multimodal bridge (used by CLI GenerateMessages).
    bool supports_vision_embedding_override() const override { return vision_enabled_; }
    void set_embedding_overrides(
        const std::vector<int>& positions,
        const std::vector<bf16>& embeddings,
        int hidden_size) override;
    void clear_embedding_overrides() override;

    // IAuxiliaryModelCapability
    bool PrefersLazyWeights(const ModelSpec& spec, bool hasLora) const noexcept override {
        (void)spec;
        (void)hasLora;
        return true;
    }
    bool IncludeVisualInLazyWeights(const ModelSpec& spec) const noexcept override {
        return spec.vision.enabled && aila::env::read_flag("AILA_MUSE_VISION", false);
    }
    int DefaultPrefillChunkSize(const ModelSpec& spec) const noexcept override {
        (void)spec;
        return 512;
    }
    bool PrefersHostTokenIds() const noexcept override { return true; }
    const char* ThinkingCloseTag() const noexcept override {
        return "<|eom|><|start|>assistant to=user<|message|>";
    }
    bool ThinkingCloseAppendsNewlines() const noexcept override { return false; }
    const char* FamilyLogTag(bool denseWeights) const noexcept override {
        (void)denseWeights;
        return "muse_glimmer_nf4";
    }

    // Test/diagnostic only: while a callback is installed, forward captures the
    // last row of the BF16 hidden state and hands it to the callback (after
    // draining the queue) as "embed" (post weightless embedding norm),
    // "layer_<i>" (after each decoder layer's residual) and "final_norm"
    // (after the final weighted norm). With no callback installed - the default
    // in production - every capture point is a single null check: no
    // synchronization, allocation or device work. Not thread safe for
    // concurrent forward calls; install it from the test thread only.
    using DebugHiddenCallback = void (*)(void* user, Context& ctx,
                                         const char* name, const void* bf16_data,
                                         size_t count);
    static void SetDebugHiddenCapture(DebugHiddenCallback callback, void* user);

private:
    friend class aila::DFlash2Runtime;

    // DFlash 2 auxiliary hidden capture: while installed (only by
    // DFlash2Runtime during prefill/verify forwards) forward copies the
    // residual hidden state [rows, hidden] at the entry of every layer listed
    // in capture_layer_indices (1-based: layer i + 1 means the state after
    // executing layer i) into aux_hidden_concat_dev [rows, taps * hidden].
    // Null when not installed: no allocation, no synchronization, one null
    // check per layer on the unchanged path.
    struct DFlash2CaptureHook {
        const std::vector<int>* capture_layer_indices = nullptr;
        sycl::ext::oneapi::bfloat16* aux_hidden_concat_dev = nullptr;
        int aux_max_rows = 0;
        int aux_row_offset = 0;
    };
    DFlash2CaptureHook dflash2_capture_{};

    struct Buffers {
        Tensor hidden;        // [cap, hidden]
        Tensor normed;        // [cap, hidden]
        Tensor qkv;           // [cap, q_dim + 2 * kv_dim]
        Tensor q;             // [cap, q_dim]
        Tensor k;             // [cap, kv_dim]
        Tensor v;             // [cap, kv_dim]
        Tensor attn_gate;     // [cap, q_dim] self_attn.gate_proj output
        Tensor attn_out;      // [cap, q_dim]
        Tensor proj_out;      // [cap, hidden] o_proj / down_proj output
        Tensor norm_scratch;  // [cap, hidden] post_norm_residual scratch
        Tensor gate_up;       // [cap, 2 * ff_dim]
        Tensor gate;          // [cap, ff_dim]
        Tensor up;            // [cap, ff_dim]
        Tensor logits;        // [4, vocab] bf16, returned to the caller
        Tensor logits_f32;    // [4, vocab] f32, epilogue working copy
        // Multi-token prompt workspace, grown lazily. The decode path never
        // touches it. See ensure_prefill_workspace for the memory note.
        Tensor mask;          // [q_cap, kv_cap] f32
        // Sliding-window prefill slice: at most sliding_window + chunk rows,
        // never the whole context.
        Tensor k_full;        // [kv_cap, kv_dim] bf16
        Tensor v_full;        // [kv_cap, kv_dim] bf16
        // Sliding-window ring decode gather: visible keys/values
        // [kv_heads, window, head_dim] ordered oldest -> newest, passed to
        // attention_decode as a contiguous cache.
        Tensor k_ring;        // [kv_heads, ring_cap, head_dim] bf16
        Tensor v_ring;        // [kv_heads, ring_cap, head_dim] bf16
        // attention_decode and attention_prefill_masked both ignore their
        // scores_buf argument today (the mask / causal flag drives softmax), so
        // one element keeps the contract without a per-head score matrix.
        Tensor scores_placeholder;  // [1] f32
    };

    std::unique_ptr<Session> CreateSessionInternal(Context& ctx, bool markExplicit);
    void ValidateSession(const Session& session) const;
    void execute_layer(Context& ctx, MuseGlimmerLayer& layer, int layerIndex,
                       Session& session, int start_pos, int rows, bool decode,
                       Tensor& hidden_state, bool skip_input_norm = false,
                       const Tensor* next_input_ln_weight = nullptr,
                       bool use_fused_norm = false);
    // Validation half of Truncate: runs against the head session and every
    // follower session before any of them mutates its logical length, so a
    // refusal (invalid length or a rewind deeper than the retained sliding
    // ring) leaves every stage untouched.
    void validate_truncate(const Session& session, int newLength) const;
    void truncate_local(Session& session, int newLength);
    // Runs this stage's owned layers (optionally starting from an incoming
    // hidden state instead of the embedding) and the tail epilogue when this is
    // the last stage. Advances this stage's KV cache length unless the caller
    // orchestrates several stages and commits the advance itself
    // (`advance_session == false` + explicit `start_pos`).
    // `emit_all_rows_logits` (single-stage DFlash 2 verify only) replaces the
    // last-row epilogue with all-rows final norm + lm_head + epilogue.
    struct L0DecodeRelay {
        void* slot_host = nullptr;
        void* in_hidden_dev = nullptr;
        void* out_hidden_dev = nullptr;
        std::size_t bytes = 0;
    };
    struct PpDecodeSlot {
        void* host = nullptr;
        std::size_t bytes = 0;
        ze_context_handle_t zctx = nullptr;
    };

    void mark_sycl_dirty() noexcept { sycl_dirty_ = true; }
    bool ensure_pp_decode_slots(Context& ctx);
    void free_pp_decode_slots() noexcept;

    void ForwardStage(Context& ctx, Session& session, const int* token_ids_device,
                      int rows, bool input_is_hidden, bool emit_logits,
                      bool emit_all_rows_logits = false, bool advance_session = true,
                      int explicit_start_pos = -1,
                      const int* host_token_ids = nullptr,
                      const L0DecodeRelay* relay = nullptr,
                      bool* used_l0 = nullptr);
    Tensor& ForwardPipelineHead(Context& ctx, Session& session,
                                const int* tokenIdsDevice, int count,
                                const int* host_token_ids = nullptr,
                                bool skip_logits_d2d_if_l0_argmax = false,
                                bool keep_logits_on_tail_stage = false);
    Tensor& ForwardPrefillPipelinedHead(Context& ctx, Session& session,
                                        const int* tokenIdsDevice, int count,
                                        int micro_chunk,
                                        const int* host_token_ids = nullptr);
    Tensor& ForwardVerifyPipelined(Context& ctx, Session& session,
                                   const int* tokenIdsDevice, int count,
                                   const int* hostTokenIds = nullptr);
    void apply_logits_epilogue(Context& ctx, int rows);
    void apply_logits_epilogue_tensors(Context& ctx, Tensor& logits_bf16,
                                       Tensor& logits_f32, int rows);
    void ensure_verify_logits(Context& ctx, int rows);
    // `seq_len` sizes buf_.hidden (the rows a PP boundary transport may write
    // directly into it); `scratch_seq` (0 = seq_len) sizes every other per-row
    // buffer and is capped at the internal prefill chunk size.
    void ensure_runtime_buffers(Context& ctx, int seq_len, int scratch_seq = 0);
    void ensure_prefill_workspace(Context& ctx, int q_len, int kv_len);
    // Lazy decode gather workspace for ring sliding layers: [kv_heads, rows,
    // head_dim] per K/V (rows = sliding_window).
    void ensure_ring_scratch(Context& ctx, int rows);
    void run_embed_lookup(Context& ctx, const int* token_ids_device, int count, Tensor& dst,
                          const int* host_token_ids = nullptr);
    void run_verify_batch_stage(Context& ctx, const std::vector<Session*>& sessions,
                                const std::vector<int>& counts,
                                const int* host_token_ids,
                                bool input_is_hidden, bool emit_logits,
                                const MuseVerifyTreeMeta* tree_meta = nullptr);
    void run_lm_head(Context& ctx, Tensor& input, Tensor& output, int rows);
    void free_host_embed_buffers() noexcept;
    void capture_debug_hidden(Context& ctx, const char* label, int index,
                              const void* data, size_t count);
    bool CanUseL0DecodeStage(bool input_is_hidden, bool emit_logits) const;
    bool BuildL0DecodePlan(Context& ctx, Session& session,
                           bool input_is_hidden, bool emit_logits,
                           const L0DecodeRelay* relay = nullptr);
    bool TryForwardL0DecodeStage(Context& ctx, Session& session,
                                 const int* token_ids_device,
                                 bool input_is_hidden, bool emit_logits,
                                 int start_pos,
                                 const int* host_token_ids = nullptr,
                                 const L0DecodeRelay* relay = nullptr);
    bool TryForwardL0VerifyStage(Context& ctx, Session& session,
                                 const int* token_ids_device,
                                 int rows, bool input_is_hidden,
                                 bool emit_logits, bool emit_all_rows_logits,
                                 int start_pos,
                                 const int* host_token_ids = nullptr,
                                 const ops::MuseTreeVerifyCtrl* tree_ctrl = nullptr);
    const ops::MuseTreeVerifyCtrl* pending_tree_ctrl_ = nullptr;
    static void InvalidateL0DecodePlan(Session& session) noexcept;

    MuseGlimmerTextConfig cfg_{};
    bool is_int4sym_ = false;
    int hidden_size_ = 0;
    int ff_dim_ = 0;
    int max_seq_len_ = 0;
    int q_dim_ = 0;
    int kv_dim_ = 0;
    int fused_qkv_dim_ = 0;  // q_dim_ + 2 * kv_dim_

    Context* context_ = nullptr;
    std::shared_ptr<const SessionOwner> sessionOwner_;
    std::unique_ptr<Session> defaultSession_;
    bool explicitSessionsCreated_ = false;

    std::vector<MuseGlimmerLayer> layers_;
    // Separate bf16 Q/K norm vectors: K stays constant 1.0, while Q folds
    // qk_scale_factor (3.87) so ops::scale_inplace is eliminated on every layer.
    Tensor qk_norm_ones_;
    Tensor q_norm_scaled_;
    ProjectionScratch linear_scratch_;

    Tensor* embed_weight_ = nullptr;
    HostTensorView embed_host_{};
    int* embed_host_ids_ = nullptr;
    uint8_t* embed_host_rows_ = nullptr;
    int embed_host_cap_ = 0;
    sycl::event embed_h2d_event_{};
    Tensor* final_norm_weight_ = nullptr;
    Linear lm_head_;
    Tensor lm_head_q8_weight_;
    Tensor lm_head_q8_scale_;
    bool lm_head_q8_enabled_ = false;
    Tensor lm_head_nf4_weight_;
    Tensor lm_head_nf4_absmax_;
    bool lm_head_nf4_enabled_ = false;
    bool lm_head_int4sym_enabled_ = false;
    bool lm_head_int4sym_s4_ba_ = false;

    Buffers buf_;
    // View over buf_.logits with the current call's [rows, vocab] shape.
    Tensor logitsView_;
    // Multi-row verify logits (DFlash 2 only, lazily allocated on first use).
    Tensor verify_logits_bf16_;
    Tensor verify_logits_f32_;
    int verify_logits_rows_ = 0;
    Tensor verifyLogitsView_;
    Tensor verify_attn_partials_;
    int verify_attn_partials_rows_ = 0;
    // C12-2c: Shared per-GPU VRAM staging buffer for host-resident global INT8 KV during prefill.
    Tensor host_kv_stage_k_;
    Tensor host_kv_stage_v_;
    Tensor host_kv_stage_ks_;
    Tensor host_kv_stage_vs_;
    int host_kv_stage_rows_ = 0;
    std::unique_ptr<ops::MuseKvqsa13Global> kvqsa_;
    std::unique_ptr<aila::muse::MusePrefixCache> prefix_cache_;
    std::unique_ptr<aila::muse::W4A8Scratch> w4a8_scratch_;
    std::vector<aila::muse::MusePrefixCache::StageKvView> BuildPrefixCacheViews(Session& session) const;

    int runtime_seq_capacity_ = 0;
    int runtime_hidden_capacity_ = 0;
    int mask_q_capacity_ = 0;
    int mask_kv_capacity_ = 0;
    int kv_full_capacity_ = 0;
    int ring_scratch_rows_ = 0;

    aila::ExecutionPolicy policy_{};
    bool has_explicit_policy_ = false;
    // Bumped whenever SetExecutionPolicy() really changes a policy field this
    // backend consumes. Every L0 decode plan records the epoch it was built
    // under, so an explicit Session (owned by the caller, invisible to the
    // backend) still rebuilds its command list on the next decode.
    uint64_t policy_epoch_ = 0;

    // Pipeline parallelism (PP). Declaration order keeps pp_transport_ after
    // pp_peers_ so the destructor can abort and drop the transport before the
    // follower stages (worker -> backend -> weights -> ctx). defaultSession_ is
    // declared above pp_peers_, so the destructor resets the head session
    // explicitly before clearing pp_peers_: the head Session still holds
    // follower peer sessions whose ~Session touches the peer contexts.
    PipelineStageSpec stage_cfg_{};
    struct PeerStage {
        std::unique_ptr<Context> ctx;
        ModelWeights weights;
        std::unique_ptr<MuseGlimmerBnb4Backend> backend;
        std::unique_ptr<StageWorker> worker;
        int device_index = 0;
    };
    std::vector<PeerStage> pp_peers_;
    std::vector<PpDecodeSlot> pp_decode_slots_;
    std::unique_ptr<aila::multigpu::InterGpuTransport> pp_transport_;
    // True after any SYCL work touches this backend's Context/scratch; drained
    // once before replaying a Level Zero command list (Context::synchronize only
    // waits on the SYCL queue, not ze_compute_queue). Stored on the backend
    // rather than per Session because ctx.queue() and buf_* are shared.
    bool sycl_dirty_ = false;
    std::array<aurex::ArgmaxMarginResult, 16> last_l0_argmax_{};
    int last_l0_argmax_rows_ = 0;
    std::unique_ptr<L0BatchPlan, L0BatchPlanDeleter> l0_batch_plan_;
    // C12-4: opt-in INT8 symmetric activation relay buffers for PP prefill (AILA_MUSE_WIRE_I8=1).
    Tensor wire_i8_;      // [cap, hidden] i8
    Tensor wire_scale_;   // [cap] f32
    int wire_cap_ = 0;

    // Opt-in vision encoder (loaded when AILA_MUSE_VISION=1).
    std::unique_ptr<aila::vision::IVisionEncoder> vision_encoder_;
    bool vision_enabled_ = false;
    int vision_image_token_id_ = -1;
    std::vector<int> pending_default_override_positions_;
    std::vector<bf16> pending_default_override_values_;
    int pending_default_override_hidden_size_ = 0;
    const std::atomic<bool>* prefill_yield_flag_ = nullptr;
    size_t last_prefill_processed_ = 0;
};
