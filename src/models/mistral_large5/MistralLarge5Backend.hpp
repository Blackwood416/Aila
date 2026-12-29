#pragma once

#include "models/IModelBackend.hpp"
#include "MistralLarge5ExpertCache.hpp"
#include "memory/BatchSlotManager.hpp"
#include "core/ExecutionPolicy.hpp"
#include "core/Tensor.hpp"
#include "ops/MlxAffineLinear.hpp"
#include "types/Types.hpp"

#include <aurex/context.hpp>
#include <aurex/memory.hpp>
#include <aurex/ops_hc_moe.hpp>
#include <level_zero/ze_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class MistralLarge5Backend : public IModelBackend,
                             public ISessionCapability,
                             public IAuxiliaryModelCapability {
    using bf16 = sycl::ext::oneapi::bfloat16;
    struct SessionOwner {};

public:
    class Session : public IBackendSession {
    public:
        ~Session() override;
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        Session(Session&&) = delete;
        Session& operator=(Session&&) = delete;

        int CurrentLength() const noexcept override { return current_len_; }
        int Capacity() const noexcept override { return max_seq_len_; }
        std::size_t CacheBytes() const noexcept override { return cache_bytes_; }
        uint64_t SessionInstanceId() const noexcept override { return session_id_; }
        uint32_t BatchSlotId() const noexcept override { return slot_handle_.slot_id; }

    private:
        friend class MistralLarge5Backend;

        struct LayerState {
            bool is_linear = true;
            // GDP linear attention state
            Tensor q_conv_state; // [K-1, H * kd] bf16
            Tensor k_conv_state; // [K-1, H * nh * kd] bf16
            Tensor v_conv_state; // [K-1, H * nh * vd] bf16
            Tensor ssm_state;    // [H, vd, kd] f32
            // DSA sparse MQA state
            Tensor k_cache;      // [nkv, max_seq_len, hd] bf16
            Tensor v_cache;      // [nkv, max_seq_len, hd] bf16
            Tensor idx_k_cache;  // [max_seq_len, idx_hd] bf16
        };

        Session(Context& ctx, const MistralLarge5TextConfig& cfg, int max_seq_len,
                std::shared_ptr<const SessionOwner> owner);

        Context* context_ = nullptr;
        std::shared_ptr<const SessionOwner> owner_;
        std::weak_ptr<aila::memory::BatchSlotManager> slot_manager_;
        aila::memory::BatchSlotHandle slot_handle_{};
        std::vector<LayerState> layers_;
        uint64_t session_id_ = 0;
        uint64_t buffer_gen_ = 1;
        int max_seq_len_ = 0;
        int current_len_ = 0;
        std::size_t cache_bytes_ = 0;
    };

    ~MistralLarge5Backend() override;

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
        return default_session_ ? default_session_->CurrentLength() : 0;
    }
    int max_seq_len() const override { return max_seq_len_; }
    int vocab_size() const override { return cfg_.vocab_size; }
    ModelFamily family() const override { return ModelFamily::MistralLarge5; }

    std::unique_ptr<Session> CreateSession(Context& ctx);
    Session& DefaultSession(Context& ctx);
    Tensor& Forward(Context& ctx, Session& session,
                    const int* token_ids_device, int count,
                    const ForwardOptions& options = {});
    void Reset(Session& session);
    int Truncate(Session& session, int new_length);

    void SetExecutionPolicy(const aila::ExecutionPolicy& policy) override { policy_ = policy; }
    void SetAdaptiveEnabled(bool enabled) noexcept { expert_cache_.SetAdaptiveEnabled(enabled); }
    bool ConsumeLastL0Argmax(int* out_token);

    // Capability accessors
    ISessionCapability* AsSessionCapability() noexcept override { return this; }
    const ISessionCapability* AsSessionCapability() const noexcept override { return this; }
    IAuxiliaryModelCapability* AsAuxiliaryModelCapability() noexcept override { return this; }
    const IAuxiliaryModelCapability* AsAuxiliaryModelCapability() const noexcept override { return this; }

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
    bool ConsumeLastSingleL0Argmax(int* outToken) override {
        return ConsumeLastL0Argmax(outToken);
    }
    void OnSessionDestroy(uint64_t sessionId) noexcept override;

    // IAuxiliaryModelCapability
    bool PrefersLazyWeights(const ModelSpec& spec, bool hasLora) const noexcept override {
        (void)spec;
        (void)hasLora;
        return true;
    }
    void SetWarmupMode(bool entering) noexcept override {
        SetAdaptiveEnabled(!entering);
    }
    int DefaultPrefillChunkSize(const ModelSpec& spec) const noexcept override {
        (void)spec;
        return 128;
    }
    bool PrefersHostTokenIds() const noexcept override { return true; }
    bool ForceDecodeChunkSizeOne() const noexcept override { return true; }
    const char* ThinkingCloseTag() const noexcept override { return "[/THINK]"; }
    bool ThinkingCloseAppendsNewlines() const noexcept override { return false; }
    const char* FamilyLogTag(bool denseWeights) const noexcept override {
        (void)denseWeights;
        return "mistral_large5";
    }
    const MistralLarge5TextConfig& TextConfig() const noexcept { return cfg_; }
    const aila::MistralLarge5ExpertCache& ExpertCache() const noexcept { return expert_cache_; }
    size_t BackboneGpuBytes() const noexcept { return backbone_gpu_bytes_; }

private:
    struct OwnedMlx {
        Tensor w;
        Tensor s;
        Tensor b;
        MlxAffineLinear lin;
        bool valid() const noexcept { return lin.valid(); }
    };

    struct HostEmbed8 {
        std::vector<uint8_t> weight_bytes; // U32 [vocab, hidden*8/32]
        std::vector<uint8_t> scales_bytes; // F16 [vocab, hidden/64]
        std::vector<uint8_t> biases_bytes; // F16 [vocab, hidden/64]
        int64_t vocab = 0;
        int64_t hidden = 0;
        int group_size = 64;
    };

    struct LayerWeights {
        MistralLarge5BlockSpec spec{};
        int moe_idx = -1;

        Tensor attn_read_logit;
        Tensor attn_write_logit;
        Tensor attn_ret_logit;
        Tensor input_ln_w;

        // Shared attention projections
        OwnedMlx wo;

        // GDP linear attention (fused qkvg = [wq; wk; wv; wo_gate], fused w_decay_beta_w = [w_decay; w_beta])
        OwnedMlx qkvg;
        Tensor w_decay_beta_w;
        Tensor q_conv_w, k_conv_w, v_conv_w;
        Tensor a_log, dt_bias, o_norm_w;

        // DSA sparse MQA (fused qkv_idxk = [wq; wk; wv; idx_wk])
        OwnedMlx qkv_idxk;
        OwnedMlx idx_wq_b;
        Tensor idx_weights_proj_w;
        Tensor idx_q_norm_w, idx_q_norm_b;
        Tensor idx_k_norm_w, idx_k_norm_b;

        // FFN common
        Tensor ffn_read_logit;
        Tensor ffn_write_logit;
        Tensor ffn_ret_logit;
        Tensor post_attn_ln_w;

        // Dense FFN
        OwnedMlx dense_w1, dense_w2;

        // Shortcut Latent MoE (non-routed)
        Tensor shortcut_read_logit;
        Tensor shortcut_norm_w;
        Tensor gate_weight;
        Tensor router_biases;
        Tensor routed_norm_w;
        OwnedMlx down_proj, up_proj, shared_w1, shared_w2;
    };

    bool LoadOwnedMlxF16(Context& ctx, const ModelWeights& weights, const std::string& base_name,
                         int bits, int group_size, OwnedMlx& dst, std::string* error_message);
    bool LoadOwnedMlxF16Fused(Context& ctx, const ModelWeights& weights,
                              const std::vector<std::string>& base_names,
                              int bits, int group_size, OwnedMlx& dst, std::string* error_message);
    Tensor LoadFusedBf16Tensor(Context& ctx, const ModelWeights& weights,
                               const std::vector<std::string>& names);
    void EnsureScratch(Context& ctx, int max_chunk);
    void EmbedTokensHost(Context& ctx, const int* token_ids_dev, int count,
                         const int* host_token_ids, Tensor& dst);
    void EmbedTokensHostToPinned(const int* host_token_ids, int count, bf16* dst_host);

    struct L0DecodePlan {
        Context* owner_ctx = nullptr;
        aurex::Context* actx = nullptr;
        uint64_t session_id = 0;
        uint64_t session_gen = 0;
        uint64_t scratch_gen = 0;
        uint64_t slot_table_gen = 0;
        int num_moe_layers = 0;
        int top_k = 0;
        int latent_size = 0;
        int intermediate_size = 0;

        ze_command_list_handle_t sync_slots_cl = nullptr;
        ze_command_list_handle_t full_cl = nullptr;
        ze_command_list_handle_t sparse_cl = nullptr;

        int32_t* d_kv_pos = nullptr;
        int32_t* h_kv_pos = nullptr;
        int32_t* d_argmax_scratch = nullptr;
        aurex::ArgmaxMarginResult* d_argmax_out = nullptr;
        aurex::ArgmaxMarginResult* h_argmax_out = nullptr;
        int32_t* h_slot_table = nullptr;
        size_t slot_table_bytes = 0;
        bf16* h_embed_pinned = nullptr;
        int32_t* h_topk_ids = nullptr;   // [num_moe_layers * kMaxTopK]
        bf16* h_moe_z = nullptr;         // [num_moe_layers * latent_size]
        bf16* h_gpu_w1_h = nullptr;      // [num_moe_layers * top_k * intermediate_size]
        float* h_cpu_out = nullptr;      // [num_moe_layers * top_k * latent_size]
        uint64_t* h_cpu_mask = nullptr;  // [num_moe_layers]

        std::unique_ptr<aurex::EventPool> events;
        static constexpr int kMaxTopK = 32;

        ze_event_handle_t ev_route(int m) const { return events->event(static_cast<uint32_t>(m)); }
        ze_event_handle_t ev_w1_done(int m) const { return events->event(static_cast<uint32_t>(num_moe_layers + m)); }
        ze_event_handle_t ev_cpu_done(int m) const { return events->event(static_cast<uint32_t>(2 * num_moe_layers + m)); }
        ze_event_handle_t ev_head_done() const { return events->event(static_cast<uint32_t>(3 * num_moe_layers)); }

        void destroy() noexcept;
        ~L0DecodePlan() { destroy(); }
    };

    bool EnsureL0DecodePlan(Context& ctx, Session& session, bool use_sparse, std::string* error_message = nullptr);
    bool RecordL0DecodeCL(Context& ctx, Session& session, L0DecodePlan& plan, bool use_sparse, std::string* error_message);
    void ExecuteL0Decode(Context& ctx, Session& session, const int* host_token_ids, bool use_sparse);

    MistralLarge5TextConfig cfg_{};
    aila::ExecutionPolicy policy_{};
    int max_seq_len_ = 0;
    int prefill_chunk_ = 128;
    bool l0_decode_enabled_ = true;
    bool last_step_was_l0_ = false;
    bool last_l0_argmax_valid_ = false;
    aurex::ArgmaxMarginResult last_l0_argmax_{};
    bool host_thread_pinned_ = false;
    size_t backbone_gpu_bytes_ = 0;
    uint64_t scratch_gen_ = 1;
    std::unique_ptr<L0DecodePlan> l0_plan_;

    HostEmbed8 embed_host_{};
    Tensor wide_readout_logit_;
    Tensor final_norm_w_;
    OwnedMlx lm_head_;
    std::vector<LayerWeights> layers_;
    aila::MistralLarge5ExpertCache expert_cache_;

    // Scratch buffers
    int buf_cap_ = 0;
    Tensor embed_buf_;
    Tensor streams_;
    Tensor x_mix_;
    Tensor x_sc_;
    Tensor u_mix_;
    Tensor x_ffn_;
    Tensor u_ffn_;
    Tensor h_out_;
    Tensor logits_;

    // GDP scratch
    Tensor gdp_qkvg_;
    Tensor gdp_q_, gdp_k_, gdp_v_, gdp_gate_;
    Tensor gdp_qc_, gdp_kc_, gdp_vc_;
    Tensor gdp_decay_beta_;
    Tensor gdp_decay_, gdp_beta_, gdp_o_, gdp_o_norm_;

    // DSA scratch
    static constexpr int kIdxScoreBatch = 64;
    Tensor dsa_qkv_idxk_;
    Tensor dsa_q_, dsa_k_, dsa_v_, dsa_o_;
    Tensor idx_qn_, idx_q_, idx_k_, idx_kn_, idx_w_, idx_topk_;
    Tensor idx_scores_;

    // FFN / MoE scratch
    Tensor dense_h_, dense_act_;
    Tensor shared_h_, shared_act_, shared_out_;
    Tensor router_logits_, topk_ids_, topk_weights_;
    Tensor moe_z_, moe_rank_acc_, moe_y_lat_, moe_routed_out_;

    Context* ctx_ = nullptr;
    std::vector<int> host_ids_buf_;
    std::vector<bf16> host_embed_buf_;

    // Optional profiling accumulators (enabled by AILA_ML5_PROFILE=1 or 2)
    bool profile_enabled_ = false;
    int profile_level_ = 0;
    uint64_t prof_decode_steps_ = 0;
    double prof_router_down_ms_ = 0.0;
    double prof_attn_shared_ms_ = 0.0;
    double prof_gpu_moe_ms_ = 0.0;
    double prof_cpu_join_ms_ = 0.0;
    double prof_up_add_ms_ = 0.0;
    double prof_lm_head_ms_ = 0.0;
    double prof_total_ms_ = 0.0;
    void LogProfileSummary(const char* tag) const;

    std::shared_ptr<SessionOwner> session_owner_;
    std::shared_ptr<aila::memory::BatchSlotManager> slot_manager_;
    std::unique_ptr<Session> default_session_;
};
