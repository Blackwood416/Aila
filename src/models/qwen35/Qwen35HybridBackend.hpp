#pragma once

#include "models/IModelBackend.hpp"
#include "HybridLayerExecution.hpp"
#include "memory/BatchSlotManager.hpp"
#include "core/ExecutionPolicy.hpp"
#include "core/Tensor.hpp"
#include "ops/gdn/GdnChunkOps.hpp"
#include "ops/Ops.hpp"
#include "ops/Projection.hpp"
#include "utils/SafeTensors.hpp"
#include "types/Types.hpp"
#include <aurex/graph.hpp>
#include <aurex/memory.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <sycl/sycl.hpp>

namespace aila {
class DFlash2Runtime;
namespace aurex_bridge { struct DecodeGraphWorkspace; }
}

class Qwen35HybridBackend : public IModelBackend,
                            public ISessionCapability,
                            public IBatchDecodeCapability,
                            public IVisionCapability,
                            public IAuxiliaryModelCapability,
                            public IStateSnapshotCapability {
    struct SessionOwner {};

    struct LayerCache {
        Tensor k;
        Tensor v;
        void* host_k_pinned = nullptr;
        void* host_v_pinned = nullptr;
        std::size_t host_kv_bytes = 0;
        bool kv_on_host = false;
        Tensor linear_state;       // f32 [value_heads, key_dim, value_dim]
        Tensor linear_conv_state;  // f32 [kernel - 1, conv_channels]
        std::vector<float> host_linear_state;
        std::vector<float> host_linear_conv_state;
        bool device_state_dirty = false;
        int linear_conv_head = 0;
    };

    struct LayerStateSnapshot {
        std::vector<float> linear_state_host;
        std::vector<float> linear_conv_state_host;
        int linear_conv_head = 0;
    };

    struct StateSnapshot {
        std::vector<LayerStateSnapshot> layers;
    };

public:
    // Weights, projection bindings, scratch and logits remain one execution
    // slot. Callers serialize operations and keep the Context/model alive.
    // Every Session owns independent full-attention KV, recurrent state and history.
    class Session : public IBackendSession {
    public:
        ~Session() override;
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        Session(Session&&) = delete;
        Session& operator=(Session&&) = delete;

        int CurrentLength() const override { return currentLength_; }
        uint64_t session_instance_id() const noexcept { return slotHandle_.session_id; }
        uint64_t SessionInstanceId() const noexcept override { return slotHandle_.session_id; }
        uint32_t BatchSlotId() const noexcept override { return slotHandle_.slot_id; }
        int Capacity() const override { return capacity_; }
        std::size_t CacheBytes() const override { return cacheBytes_; }
        // Float payload reservation: persistent host mirrors plus the maximum
        // retained snapshots. Excludes STL metadata, allocator and driver use.
        std::size_t HostReservationBytes() const { return hostReservationBytes_; }
        std::size_t MaxSnapshots() const noexcept override { return boundedSnapshots_ ? maxSnapshots_ : 0; }
        bool HasSnapshotAt(int length) const noexcept override { return snapshots_.find(length) != snapshots_.end(); }

    private:
        friend class Qwen35HybridBackend;
        friend struct aila::models::HybridDecodeBatchExecutor;
        friend class aila::DFlash2Runtime;
        Session(Context& ctx, int capacity, std::shared_ptr<const SessionOwner> owner,
                bool boundedSnapshots, std::size_t maxSnapshots);

        void InvalidateDecodeGraph();

        Context* context_ = nullptr;
        std::shared_ptr<const SessionOwner> owner_;
        std::weak_ptr<aila::memory::BatchSlotManager> slotManager_;
        aila::memory::BatchSlotHandle slotHandle_{};
        int currentLength_ = 0;
        int capacity_ = 0;
        std::size_t cacheBytes_ = 0;
        std::size_t hostReservationBytes_ = 0;
        bool boundedSnapshots_ = true;
        std::size_t maxSnapshots_ = 4;
        std::vector<LayerCache> layerCaches_;
        std::unordered_map<int, StateSnapshot> snapshots_;
        Tensor mropePosT_, mropePosH_, mropePosW_;
        int mropePromptLength_ = 0;
        int mropeTextPositionDelta_ = 0;
        std::vector<int> embeddingOverridePositions_;
        std::vector<sycl::ext::oneapi::bfloat16> embeddingOverrideValues_;
        int embeddingOverrideHiddenSize_ = 0;

        // Zero-rebuild native Level Zero single-token decode graph (Aurex).
        // graphAurexCtx_ and decodeGraphWorkspace_ are declared before decodeGraph_
        // so aurex::Context and the shared arena outlive the compiled graph.
        struct alignas(64) DecodeGraphHostBlock {
            aurex::GraphControl ctrl{};
            alignas(64) int32_t argmax_out = 0;
            alignas(64) int32_t token_id = 0;
        };
        std::shared_ptr<aurex::Context> graphAurexCtx_;
        std::shared_ptr<aila::aurex_bridge::DecodeGraphWorkspace> decodeGraphWorkspace_;
        std::unique_ptr<aurex::ExecutableGraph> decodeGraph_;
#if defined(AILA_HAS_LEVEL_ZERO)
        ze_command_list_handle_t graphCtrlCmdList_ = nullptr;
        bool graphUsesKvOffload_ = false;
        ze_event_pool_handle_t graphKvEventPool_ = nullptr;
        std::vector<ze_event_handle_t> graphKvPrefetchDone_;
        std::vector<ze_event_handle_t> graphKvWritten_;
        ze_event_handle_t graphKvAllWritebackDone_ = nullptr;
#endif
        int32_t* graphTokenIdDev_ = nullptr;
        bf16* graphHiddenDev_ = nullptr;
        DecodeGraphHostBlock* graphHostBlock_ = nullptr;
        bf16* graphHostHidden_ = nullptr; // offset inside graphHostBlock_ allocation when embed_host_.valid()
        bool graphHasArgmax_ = false;
        bool graphNeedsSyclSync_ = true;
        const void* graphLogitsPtr_ = nullptr;
        std::shared_ptr<sycl::queue> kvCopyQueue_;
    };

    Qwen35HybridBackend();
    ~Qwen35HybridBackend() override;

    bool load(Context& ctx,
              ModelWeights& weights,
              const ModelSpec& spec,
              int max_seq_len,
              std::string* error_message) override;
    bool apply_lora(Context& ctx, const aila::lora::LoraAdapter& adapter,
                    std::string* error_message = nullptr) override;

    Tensor& forward(Context& ctx, const int* token_ids_device, int seq_len) override;
    void reset() override;
    bool truncate_kv_cache(int new_len) override;
    int get_current_context_len() const override {
        return defaultSession_ ? defaultSession_->CurrentLength() : 0;
    }
    int max_seq_len() const override { return max_seq_len_; }
    int vocab_size() const override { return cfg_.vocab_size; }
    ModelFamily family() const override { return ModelFamily::Qwen35Hybrid; }
    bool supports_vision_embedding_override() const override { return true; }

    // Explicit sessions require effective BF16 KV under AILA_VLM_KV_QUANT
    // (which falls back to AILA_KV_QUANT) and the DeltaNet path.
    std::unique_ptr<Session> CreateSession(Context& ctx, std::size_t maxSnapshots = 4);
    // Borrowed last-token row, consumed before another operation on the slot.
    Tensor& Forward(Context& ctx, Session& session, const int* tokenIdsDevice, int count,
                    const int* hostTokenIds = nullptr);
    Tensor& Forward(Context& ctx, Session& session, const int* tokenIdsDevice, int count,
                    const ForwardOptions& options);
    bool CanUseDecodeGraph(const Session& session) const;
    bool PrepareDecodeGraph(Context& ctx, Session& session);
    bool SupportsDecodeBatch() const noexcept override;
    Tensor& ForwardDecodeBatch(Context& ctx, const std::vector<Session*>& sessions,
                               const int* tokenIdsDevice,
                               const int* hostTokenIds = nullptr);
    bool ConsumeLastBatchGraphArgmax(int expectedRows, int32_t* outTokens);
    // Legacy text ABI compatibility: retain the original multi-row layout.
    Tensor& ForwardLegacyLogits(Context& ctx, Session& session, const int* tokenIdsDevice, int count);
    void Reset(Session& session);
    // Restore the nearest retained checkpoint <= length, or reset to zero.
    int Truncate(Session& session, int newLength);
    void SetEmbeddingOverrides(Session& session,
                               const std::vector<int>& positions,
                               const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
                               int hidden_size);
    void ClearEmbeddingOverrides(Session& session);
    void SetMropePositions(Context& ctx,
                           Session& session,
                           const std::vector<int>& pos_t,
                           const std::vector<int>& pos_h,
                           const std::vector<int>& pos_w,
                           int text_pos_delta);
    void ClearMropePositions(Session& session);
    void TrimVisionStateToLength(Session& session, int newLength, int newTextPosDelta);

    void SetExecutionPolicy(const aila::ExecutionPolicy& policy) override;
    const aila::ExecutionPolicy& GetExecutionPolicy() const { return policy_; }

    // Capability accessors
    ISessionCapability* AsSessionCapability() noexcept override { return this; }
    const ISessionCapability* AsSessionCapability() const noexcept override { return this; }
    IBatchDecodeCapability* AsBatchDecodeCapability() noexcept override { return this; }
    const IBatchDecodeCapability* AsBatchDecodeCapability() const noexcept override { return this; }
    IVisionCapability* AsVisionCapability() noexcept override { return this; }
    const IVisionCapability* AsVisionCapability() const noexcept override { return this; }
    IAuxiliaryModelCapability* AsAuxiliaryModelCapability() noexcept override { return this; }
    IStateSnapshotCapability* AsStateSnapshotCapability() noexcept override { return this; }

    bool SupportsStateSnapshot() const noexcept override { return decoderPlan_ != nullptr; }
    aila::state::StateTruncationMode StateSnapshotTruncationMode() const noexcept override {
        return (!decoderPlan_ || !decoderPlan_->hasRecurrentLayers)
            ? aila::state::StateTruncationMode::Arbitrary
            : aila::state::StateTruncationMode::Checkpoints;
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
        bool useInt8Kv, aila::memory::SessionMemoryReservation& ioReservation) const override;
    std::unique_ptr<IBackendSession> CreateBackendSession(
        Context& ctx, size_t maxRecurrentSnapshots) override {
        return CreateSession(ctx, maxRecurrentSnapshots);
    }
    Tensor& ForwardSession(Context& ctx, IBackendSession& session,
                           const int* tokenIdsDevice, int count,
                           const ForwardOptions& options) override {
        return Forward(ctx, static_cast<Session&>(session), tokenIdsDevice, count, options);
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
    bool PrepareSessionDecodeGraph(Context& ctx, IBackendSession& session) override {
        return PrepareDecodeGraph(ctx, static_cast<Session&>(session));
    }
    bool SupportsRecurrentPrefillSplit() const noexcept override { return true; }
    void OnSessionDestroy(uint64_t sessionId) noexcept override;

    // IBatchDecodeCapability
    bool NeedsDeviceTokenIdsH2D() const noexcept override { return true; }
    Tensor& ForwardDecodeBatchSessions(
        Context& ctx, const std::vector<IBackendSession*>& sessions,
        const int* tokenIdsDevice, const int* hostTokenIds,
        bool skipLogitsD2DIfL0Argmax) override;
    bool ConsumeLastBatchArgmax(int expectedRows, int32_t* outTokens) override {
        return ConsumeLastBatchGraphArgmax(expectedRows, outTokens);
    }

    // IVisionCapability
    bool LoadVisionEncoder(Context& ctx, ModelWeights& weights, const ModelSpec& spec,
                           const std::string& modelDir, const char* logPrefix,
                           bool requireImageTokenId) override;
    void ReleaseVisionEncoder() noexcept override {
        vision_encoder_.reset();
        vision_image_token_id_ = -1;
    }
    bool VisionEnabled() const noexcept override { return vision_encoder_ != nullptr; }
    int VisionImageTokenId() const noexcept override { return vision_image_token_id_; }
    aila::vision::IVisionEncoder* VisionEncoder() noexcept override { return vision_encoder_.get(); }
    const aila::vision::IVisionEncoder* VisionEncoder() const noexcept override { return vision_encoder_.get(); }
    void SetSessionEmbeddingOverrides(
        IBackendSession& session, const std::vector<int>& positions,
        const std::vector<sycl::ext::oneapi::bfloat16>& embeddings, int hiddenSize) override {
        SetEmbeddingOverrides(static_cast<Session&>(session), positions, embeddings, hiddenSize);
    }
    void ClearSessionEmbeddingOverrides(IBackendSession& session) override {
        ClearEmbeddingOverrides(static_cast<Session&>(session));
    }
    void SetSessionMropePositions(
        Context& ctx, IBackendSession& session,
        const std::vector<int>& posT, const std::vector<int>& posH,
        const std::vector<int>& posW, int textPosDelta) override {
        SetMropePositions(ctx, static_cast<Session&>(session), posT, posH, posW, textPosDelta);
    }
    void ClearSessionMropePositions(IBackendSession& session) override {
        ClearMropePositions(static_cast<Session&>(session));
    }
    void TrimSessionVisionStateToLength(
        IBackendSession& session, int newLength, int newTextPosDelta) override {
        TrimVisionStateToLength(static_cast<Session&>(session), newLength, newTextPosDelta);
    }

    // IAuxiliaryModelCapability
    bool PrefersLazyWeights(const ModelSpec& spec, bool hasLora) const noexcept override;
    bool IncludeVisualInLazyWeights(const ModelSpec& spec) const noexcept override;
    size_t ReleaseUnusedWeightShards(ModelWeights& weights, bool hasMtp) const override;
    bool DefaultInitWarmupEnabled(const ModelSpec& spec) const noexcept override;
    int DefaultPrefillChunkSize(const ModelSpec& spec) const noexcept override {
        return spec.qwen35_text.hidden_size >= 4096 ? 256 : 512;
    }
    bool SupportsTokenwisePrefillDebug() const noexcept override { return true; }
    bool SupportsRecurrentPrefillAnchor() const noexcept override { return true; }
    bool SupportsOpenThinkPrefixRestore() const noexcept override { return true; }
    bool SupportsThinkingSamplingTuning() const noexcept override { return true; }
    const char* FamilyLogTag(bool denseWeights) const noexcept override {
        return denseWeights ? "qwen3_5_hybrid_dense" : "qwen3_5_hybrid";
    }
    bool HasHostEmbedding() const noexcept { return embed_host_.valid(); }
    bool LmHeadQ8Enabled() const noexcept { return lm_head_q8_enabled_; }
    bool KvOffloadEnabled() const noexcept { return kv_offload_enabled_; }
    int num_hidden_layers() const noexcept { return cfg_.num_hidden_layers; }
    int hidden_size() const noexcept { return hidden_size_; }
    Session& DefaultSessionForSpeculative(Context& ctx) { return DefaultSession(ctx); }

    void set_embedding_overrides(const std::vector<int>& positions,
                                 const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
                                 int hidden_size) override;
    void clear_embedding_overrides() override;
    void set_mrope_positions(Context& ctx,
                             const std::vector<int>& pos_t,
                             const std::vector<int>& pos_h,
                             const std::vector<int>& pos_w,
                             int text_pos_delta) override;
    void clear_mrope_positions() override;

private:
    struct Layer {
        bool is_linear = false;

        Tensor* input_ln_weight = nullptr;
        Tensor* post_attn_ln_weight = nullptr;

        // full attention branch
        Projection qkv_proj;
        Projection o_proj;
        Tensor* qkv_weight_jm = nullptr;  // bf16 [full_fused_qkv_dim, hidden] (0.8B JM)
        Tensor* o_weight_jm = nullptr;    // bf16 [hidden, full_q_dim] (0.8B JM)
        Tensor* q_norm_weight = nullptr;
        Tensor* k_norm_weight = nullptr;

        // linear attention branch
        Projection linear_qkv_proj;
        Projection linear_z_proj;
        Projection linear_o_proj;
        Projection linear_all_proj;
        Tensor* linear_all_weight_jm = nullptr;  // bf16 [linear_all_dim, hidden] (0.8B JM)
        Tensor* linear_o_weight_jm = nullptr;    // bf16 [hidden, linear_kv_dim] (0.8B JM)
        Tensor* linear_norm_weight = nullptr;    // f32
        Tensor* linear_A_log = nullptr;          // f32
        Tensor* linear_dt_bias = nullptr;        // bf16
        Tensor* linear_conv1d_weight = nullptr;  // bf16 [channels, 1, kernel]

        // FFN
        Projection gate_up_proj;
        Projection down_proj;
        Tensor* gate_up_weight_jm = nullptr;     // bf16 [2 * ff_dim, hidden] (0.8B JM)
        Tensor* down_weight_jm = nullptr;        // bf16 [hidden, ff_dim] (0.8B JM)

        std::vector<float> host_linear_A_negexp;
        std::vector<float> host_linear_dt_bias;
        std::vector<float> host_linear_conv;     // [channels * kernel]
        std::vector<float> host_linear_norm;     // [head_dim]
    };

    struct Buffers {
        Tensor hidden;
        Tensor normed;
        Tensor qkv;
        Tensor linear_all;
        Tensor q;
        Tensor k;
        Tensor v;
        Tensor z;
        Tensor a;
        Tensor b;
        Tensor attn_out;
        Tensor full_qkv;
        Tensor gate_up;
        Tensor gate;
        Tensor up;
        Tensor logits;
        Tensor decode_logits;
        Tensor decode_scores;
        Tensor decode_attn_partials;
        Tensor scores;
        Tensor incr_scores;
        std::shared_ptr<aila::aurex_bridge::DecodeGraphWorkspace> decode_graph_workspace;
    } buf_;

    struct ProjectionWorkspace {
        ProjectionScratch& scratch;
    };

    friend struct aila::models::HybridLayerExecutor;
    friend struct aila::models::HybridDecodeBatchExecutor;
    friend class aila::DFlash2Runtime;

    struct DFlash2CaptureHook {
        const std::vector<int>* capture_layer_indices = nullptr;
        bf16* aux_hidden_concat_dev = nullptr;
        int aux_max_rows = 0;
        bf16* linear_inputs_dev = nullptr;
        int linear_inputs_stride = 0;
    };
    DFlash2CaptureHook dflash2_capture_{};
    using ExecutionPhase = aila::models::HybridExecutionPhase;
    using LayerKind = aila::models::HybridLayerKind;
    using LayerPlan = aila::models::HybridLayerPlan<Layer>;
    using DecoderPlan = aila::models::HybridDecoderPlan<Layer>;
    using LayerExecution = aila::models::HybridLayerExecution<
        Buffers, LayerCache, ProjectionWorkspace>;
    struct ProjectionPolicy;
    struct ProfileState;

    void BuildDecoderPlan();
    bool EnsureDecodeGraph(Context& ctx, Session& session);
    struct BatchDecodeGraph;
    bool TryForwardBatchDecodeGraph(Context& ctx, const std::vector<Session*>& sessions,
                                    const aila::memory::PreparedBatch& prepared,
                                    const int* tokenIdsDevice, const int* hostTokenIds);
    int FirstLinearConvHead(const Session& session) const noexcept;
    static constexpr size_t kMaxBatchDecodeGraphs = 4;
    std::shared_ptr<aila::memory::BatchSlotManager> slotManager_;
    aila::memory::BatchPlanCache<BatchDecodeGraph, kMaxBatchDecodeGraphs> batchDecodeGraphCache_;
    void ExecuteLayer(const LayerPlan& plan, const LayerExecution& execution);
    Tensor& ForwardImpl(Context& ctx, Session& session, const int* tokenIdsDevice,
                        int count, bool lastTokenOnly, const int* hostTokenIds = nullptr,
                        SnapshotPolicy snapshotPolicy = SnapshotPolicy::ReusablePrefix,
                        bool forceSnapshot = false);
    std::unique_ptr<Session> CreateSessionImpl(Context& ctx, bool quantizedKv,
                                              bool boundedSnapshots, std::size_t maxSnapshots);
    friend class InferenceEngine;
    Session& DefaultSession(Context& ctx);
    void ValidateSession(const Session& session) const;
    void CaptureSnapshot(Context& ctx, Session& session, int nextLength, int tokenCount,
                         bool force = false);

    void ensure_runtime_buffers(Context& ctx, int seq_len);
    void ensure_prefill_scores(Context& ctx, int seq_len);
    void ensure_incr_prefill_scores(Context& ctx, int seq_len, int total_len);
    void ensure_gdn_chunk_scratch(Context& ctx, int seq_len);
    void EnsureEmbedHostScratch(Context& ctx, int count);
    void ReleaseHostResources() noexcept;
    void EmbedTokens(Context& ctx, const int* token_ids_device, int count, Tensor& dst,
                     const int* host_token_ids = nullptr);
    void ForwardLmHead(Context& ctx, Tensor& input, Tensor& output, int rows);
    void PrefetchFullKvSlot(const LayerCache& cache, int slot_idx, int capacity, int length);
    void WritebackFullKvSlot(const LayerCache& cache, int slot_idx, int capacity, int start_pos, int count);
    void WaitKvWritebacks();

    void run_linear_delta_decode_gpu(Context& ctx, Layer& layer, LayerCache& cache,
                                     Tensor& qkv_src, Tensor& z_src,
                                     Tensor& a_src, Tensor& b_src);
    void run_linear_delta_decode_gpu(Context& ctx, Layer& layer, LayerCache& cache,
                                     Tensor& qkv_src, Tensor& z_src,
                                     Tensor& a_src, Tensor& b_src,
                                     Tensor& out_dst);
    void run_linear_delta_decode_rows_gpu(Context& ctx, Layer& layer,
                                          LayerCache* const* caches, int count,
                                          Tensor& linear_all_src, Tensor& out_dst);
    void run_linear_delta_prefill_gpu_batched(Context& ctx, Layer& layer, LayerCache& cache,
                                              Tensor& fused_all, Tensor& out_dst, int seq_len);

    bool use_decode_jm_custom_path(int seq_len) const;
    bool use_decode_ffn_custom_path(int seq_len) const;
    void run_decode_ffn_gate_up_swiglu_custom(Context& ctx, const Layer& layer,
                                              Tensor& input, Tensor& output);
    void run_decode_ffn_down_custom(Context& ctx, const Layer& layer,
                                    Tensor& input, Tensor& output);
    void run_decode_jm_matvec_custom(Context& ctx, Tensor& input,
                                     const Tensor& weight_jm,
                                     int in_dim, int out_dim, Tensor& output);
    void run_decode_jm_matvec_rows(Context& ctx, Tensor& input,
                                   const Tensor& weight_jm,
                                   int in_dim, int out_dim, Tensor& output, int rows);
    void run_decode_ffn_gate_up_swiglu_rows(Context& ctx, const Layer& layer,
                                            Tensor& input, Tensor& output, int rows);

    void debug_compare_linear_delta_decode(Context& ctx, int layer_idx,
                                           Layer& layer, LayerCache& cache,
                                           Tensor& qkv_src, Tensor& z_src,
                                           Tensor& a_src, Tensor& b_src);
    void run_linear_delta_host(Context& ctx, Layer& layer, LayerCache& cache,
                               Tensor& qkv_src, Tensor& z_src, Tensor& a_src, Tensor& b_src,
                               int seq_len);
    void run_linear_delta_host(Context& ctx, Layer& layer, LayerCache& cache,
                               Tensor& qkv_src, Tensor& z_src, Tensor& a_src, Tensor& b_src,
                               int seq_len, Tensor& out_dst);

    static float softplus(float x);
    static float silu(float x);
    static void head_l2_norm_inplace(std::vector<float>& x, int seq_len, int num_heads, int head_dim, float eps);
    static void head_rms_norm_and_silu_gate(std::vector<float>& x,
                                            const std::vector<float>& norm_weight,
                                            const std::vector<float>& z,
                                            int seq_len, int num_heads, int head_dim, float eps);

    ModelSpec spec_{};
    Qwen35TextConfig cfg_{};
    bool is_nf4_ = false;
    bool is_mlx_ = false;
    Tensor* embed_weight_ = nullptr;
    MlxAffineLinear embed_mlx_;
    HostTensorView embed_host_{};
    int* embed_host_ids_ = nullptr;
    uint8_t* embed_host_rows_ = nullptr;
    int embed_host_cap_ = 0;
    sycl::event embed_h2d_event_{};
    Tensor* final_norm_weight_ = nullptr;
    Linear lm_head_;
    MlxAffineLinear lm_head_mlx_;
    bool lm_head_q8_enabled_ = false;
    Tensor lm_head_q8_weight_;
    Tensor lm_head_q8_scale_;
    Tensor batchLogits_, batchLogitsView_;

    struct KvStageSlot {
        Tensor k;
        Tensor v;
        sycl::event prefetch_done;
        sycl::event compute_done;
        sycl::event writeback_done;
    };
    bool kv_offload_enabled_ = false;
    std::shared_ptr<sycl::queue> kv_copy_queue_;
    KvStageSlot kv_stage_[2];
    std::vector<int> full_layer_indices_;

    std::vector<Layer> layers_;
    std::vector<Tensor> fused_weights_;
    Context* context_ = nullptr;
    std::shared_ptr<const SessionOwner> sessionOwner_;
    std::unique_ptr<Session> defaultSession_;
    std::unique_ptr<const DecoderPlan> decoderPlan_;
    std::unique_ptr<ProfileState> profile_;
    Tensor lastTokenLogits_;
    bool explicitSessionsCreated_ = false;
    bool has_any_lora_ = false;
    bool legacyQuantizedKv_ = false;
    aila::ExecutionPolicy policy_{};
    bool has_explicit_policy_ = false;
    std::unique_ptr<aila::vision::IVisionEncoder> vision_encoder_;
    int vision_image_token_id_ = -1;

    int max_seq_len_ = 0;
    int runtime_seq_capacity_ = 0;
    int prefill_scores_capacity_ = 0;
    int incr_prefill_seq_cap_ = 0;
    int incr_prefill_total_cap_ = 0;

    int full_q_heads_ = 0;
    int full_kv_heads_ = 0;
    int full_head_dim_ = 0;
    int full_q_dim_ = 0;
    int full_kv_dim_ = 0;
    int full_q_proj_dim_ = 0;
    int full_fused_qkv_dim_ = 0;

    int linear_q_heads_ = 0;
    int linear_kv_heads_ = 0;
    int linear_head_dim_ = 0;
    int linear_q_dim_ = 0;
    int linear_kv_dim_ = 0;
    int linear_qkv_dim_ = 0;
    int linear_all_dim_ = 0;
    int linear_z_dim_ = 0;
    int linear_conv_kernel_dim_ = 4;
    int linear_conv_channels_ = 0;

    int hidden_size_ = 0;
    int ff_dim_ = 0;
    int max_attn_heads_ = 0;
    int max_qkv_dim_ = 0;
    int max_attn_dim_ = 0;
    bool use_delta_linear_ = false;
    bool decode_ffn_custom_enabled_ = false;

    ProjectionScratch linear_scratch_;

    struct LinearDeltaScratch {
        std::vector<sycl::ext::oneapi::bfloat16> h_qkv;
        std::vector<sycl::ext::oneapi::bfloat16> h_z;
        std::vector<sycl::ext::oneapi::bfloat16> h_a;
        std::vector<sycl::ext::oneapi::bfloat16> h_b;
        std::vector<float> conv_in;
        std::vector<float> z;
        std::vector<float> a;
        std::vector<float> b;
        std::vector<float> conv_out;
        std::vector<float> q;
        std::vector<float> k;
        std::vector<float> v;
        std::vector<float> out;
        std::vector<float> sk;
        std::vector<float> d;
        std::vector<sycl::ext::oneapi::bfloat16> out_bf16;
    } linear_delta_scratch_;
    ops::GdnChunkScratch gdn_chunk_scratch_;
};
