#pragma once

#include "models/IModelBackend.hpp"
#include "core/ExecutionPolicy.hpp"
#include "ops/Projection.hpp"
#include "ops/Ops.hpp"
#include "core/Tensor.hpp"
#include "memory/KVCache.hpp"
#include "memory/BatchSlotManager.hpp"
#include "types/Types.hpp"
#include <aurex/graph.hpp>
#include <aurex/memory.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aurex {
class Context;
class ExecutableGraph;
}
namespace aila::aurex_bridge {
struct DecodeGraphWorkspace;
}

struct Qwen3Layer {
    Tensor* input_ln_weight = nullptr;
    Tensor* post_attn_ln_weight = nullptr;
    Tensor* q_norm_weight = nullptr;
    Tensor* k_norm_weight = nullptr;

    Projection qkv_proj;      // fused Q/K/V (3-column horizontal concat)
    Projection o_proj;
    Projection gate_up_proj;  // fused gate/up (2-column horizontal concat)
    Projection down_proj;
};

class Qwen3Backend : public IModelBackend,
                     public ISessionCapability,
                     public IBatchDecodeCapability,
                     public IAuxiliaryModelCapability,
                     public IStateSnapshotCapability {
    struct SessionOwner {};

public:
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

        int CurrentLength() const override { return cache_.current_length(); }
        int Capacity() const override { return cache_.max_length(); }
        std::size_t CacheBytes() const override { return cacheBytes_; }
        uint64_t SessionInstanceId() const noexcept override { return slotHandle_.session_id; }
        uint32_t BatchSlotId() const noexcept override { return slotHandle_.slot_id; }
        bool GraphNeedsSyclSync() const noexcept { return graphNeedsSyclSync_; }

    private:
        friend class Qwen3Backend;
        Session(Context& ctx, const Qwen3Config& config, int capacity,
                bool quantizedKv, std::shared_ptr<const SessionOwner> owner);
        void InvalidateDecodeGraph();

        struct alignas(64) DecodeGraphHostBlock {
            aurex::GraphControl ctrl{};
            alignas(64) int32_t argmax_out = 0;
            alignas(64) int32_t token_id = 0;
        };

        Context* context_ = nullptr;
        std::shared_ptr<const SessionOwner> owner_;
        std::weak_ptr<aila::memory::BatchSlotManager> slotManager_;
        aila::memory::BatchSlotHandle slotHandle_{};
        KVCache cache_;
        std::size_t cacheBytes_ = 0;
        // Declared before decodeGraphWorkspace_ and decodeGraph_ so aurex::Context
        // outlives both even if Context::release_execution_resources() runs first.
        std::shared_ptr<aurex::Context> graphAurexCtx_;
        std::shared_ptr<aila::aurex_bridge::DecodeGraphWorkspace> decodeGraphWorkspace_;
        std::unique_ptr<aurex::ExecutableGraph> decodeGraph_;
#if defined(AILA_HAS_LEVEL_ZERO)
        ze_command_list_handle_t graphCtrlCmdList_ = nullptr;
#endif
        int32_t* graphTokenIdDev_ = nullptr;
        DecodeGraphHostBlock* graphHostBlock_ = nullptr;
        bool graphHasArgmax_ = false;
        bool graphNeedsSyclSync_ = true;
    };

    ~Qwen3Backend() override;

    bool load(Context& ctx, ModelWeights& weights, const ModelSpec& spec,
              int max_seq_len, std::string* error_message) override;
    bool apply_lora(Context& ctx, const aila::lora::LoraAdapter& adapter,
                    std::string* error_message = nullptr) override;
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
    ModelFamily family() const override { return ModelFamily::Qwen3Dense; }

    // Explicit sessions require BF16 KV (AILA_KV_QUANT=0).
    std::unique_ptr<Session> CreateSession(Context& ctx);
    // The returned logits belong to the execution slot and must be consumed
    // before the next forward call (including calls through the legacy API).
    Tensor& Forward(Context& ctx, Session& session,
                    const int* tokenIdsDevice, int count,
                    const int* hostTokenIds = nullptr);
    Tensor& Forward(Context& ctx, Session& session,
                    const int* tokenIdsDevice, int count,
                    const ForwardOptions& options);
    // One token for each distinct Session, in the supplied row order. B=1
    // retains Forward's original decode path; B=2..4 shares each layer's
    // projections while positional/KV attention stays per Session. The
    // returned contiguous [B, vocab] BF16 view uses the execution slot.
    // Validate the whole group before submission. After an execution failure
    // the caller must invalidate every participating Session, as with Forward.
    bool SupportsDecodeBatch() const noexcept override;
    Tensor& ForwardDecodeBatch(Context& ctx, const std::vector<Session*>& sessions,
                               const int* deviceTokenIds);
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
    IAuxiliaryModelCapability* AsAuxiliaryModelCapability() noexcept override { return this; }
    const IAuxiliaryModelCapability* AsAuxiliaryModelCapability() const noexcept override { return this; }
    IStateSnapshotCapability* AsStateSnapshotCapability() noexcept override { return this; }
    const IStateSnapshotCapability* AsStateSnapshotCapability() const noexcept override { return this; }

    // IStateSnapshotCapability
    bool SupportsStateSnapshot() const noexcept override {
        return cfg_.num_hidden_layers > 0 && max_seq_len_ > 0;
    }
    aila::state::StateTruncationMode StateSnapshotTruncationMode() const noexcept override {
        return aila::state::StateTruncationMode::Arbitrary;
    }
    StateSnapshotDescriptor DescribeStateSnapshot(const IBackendSession& session) const override;
    void ExportModelSections(Context& ctx, IBackendSession& session,
                             aila::state::StateEnvelopeBuilder& builder) override;
    int ImportModelSections(Context& ctx, IBackendSession& session,
                            const aila::state::StateEnvelopeReader& reader) override;

    // ISessionCapability
    bool ValidateAndEstimateSessionMemory(
        const ModelSpec& spec, int& maxSeqLen, size_t maxRecurrentSnapshots,
        bool useInt8Kv, int& outVocabSize,
        aila::memory::SessionMemoryReservation& outReservation,
        std::string* errorMessage) const override;
    std::unique_ptr<IBackendSession> CreateBackendSession(
        Context& ctx, size_t maxRecurrentSnapshots) override {
        (void)maxRecurrentSnapshots;
        return CreateSession(ctx);
    }
    Tensor& ForwardSession(Context& ctx, IBackendSession& session,
                           const int* tokenIdsDevice, int count,
                           const ForwardOptions& options) override {
        return Forward(ctx, static_cast<Session&>(session), tokenIdsDevice, count, options);
    }
    void ResetSession(IBackendSession& session) override {
        Reset(static_cast<Session&>(session));
    }
    int TruncateSession(IBackendSession& session, int newLength) override {
        return Truncate(static_cast<Session&>(session), newLength);
    }

    // IBatchDecodeCapability
    Tensor& ForwardDecodeBatchSessions(
        Context& ctx, const std::vector<IBackendSession*>& sessions,
        const int* tokenIdsDevice, const int* hostTokenIds,
        bool skipLogitsD2DIfL0Argmax) override;

    // IAuxiliaryModelCapability
    const char* FamilyLogTag(bool denseWeights) const noexcept override {
        return denseWeights ? "qwen3_dense" : "qwen3";
    }

private:
    enum class ExecutionPhase { Prefill, Decode };

    // A concrete full-GQA + dense-SwiGLU layer (BF16 or NF4). Bindings are
    // fixed at load time; mutable projection state stays in the single execution slot.
    struct LayerPlan {
        Qwen3Layer* layer = nullptr;
        Tensor* postMlpNormWeight = nullptr;
        int cacheIndex = 0;
    };

    struct DecoderPlan {
        Tensor* initialNormWeight = nullptr;
        std::vector<LayerPlan> layers;
    };

    struct LayerExecution;

    void BuildDecoderPlan();
    void ExecuteLayer(const LayerPlan& plan, const LayerExecution& execution);
    bool CanUseDecodeGraph(const Session& session) const;
    bool EnsureDecodeGraph(Context& ctx, Session& session);
    std::unique_ptr<Session> CreateSessionImpl(Context& ctx);
    void ValidateSession(const Session& session) const;
    void ensure_runtime_buffers(Context& ctx, int seq_len);
    void ensure_prefill_scores(Context& ctx, int seq_len);
    void ensure_incr_prefill_scores(Context& ctx, int seq_len, int total_len);
    void EmbedTokens(Context& ctx, const int* token_ids_device, int count, Tensor& dst);

    Qwen3Config cfg_{};
    int hidden_size_ = 0;
    int ff_dim_ = 0;
    int max_seq_len_ = 0;

    int q_dim_ = 0;
    int kv_dim_ = 0;
    int fused_qkv_dim_ = 0;  // q_dim_ + 2 * kv_dim_
    bool is_nf4_ = false;
    bool is_mlx_ = false;

    Context* context_ = nullptr;
    std::shared_ptr<const SessionOwner> sessionOwner_;
    std::shared_ptr<aila::memory::BatchSlotManager> slotManager_;
    std::unique_ptr<Session> defaultSession_;
    bool explicitSessionsCreated_ = false;

    std::vector<Qwen3Layer> layers_;
    std::unique_ptr<const DecoderPlan> decoderPlan_;
    std::vector<Tensor> fused_weights_;
    ProjectionScratch linear_scratch_;

    Tensor* embed_weight_ = nullptr;
    MlxAffineLinear embed_mlx_;
    Tensor* final_norm_weight_ = nullptr;
    Projection lm_head_;

    struct Buffers {
        Tensor hidden, normed, qkv;
        Tensor q, k, v, attn_out;
        Tensor gate_up, gate, up, logits;
        Tensor decode_batch_logits;
        Tensor decode_scores, scores, incr_scores;
        Tensor rope_freq;
        Tensor decode_attn_partials; // cache for head_dim=128/256 decode exact partials
        std::shared_ptr<aila::aurex_bridge::DecodeGraphWorkspace> decode_graph_workspace;
    } buf_;

    Tensor decodeBatchLogitsView_;

    int runtime_seq_capacity_ = 0;
    int prefill_scores_capacity_ = 0;
    int incr_prefill_seq_cap_ = 0;
    int incr_prefill_total_cap_ = 0;

    aila::ExecutionPolicy policy_{};
    bool has_explicit_policy_ = false;
    bool syclQueueDirtyForGraph_ = true;
};
