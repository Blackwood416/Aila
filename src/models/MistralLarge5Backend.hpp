#pragma once

#include "IModelBackend.hpp"
#include "MistralLarge5ExpertCache.hpp"
#include "../core/ExecutionPolicy.hpp"
#include "../core/Tensor.hpp"
#include "../ops/MlxAffineLinear.hpp"
#include "engine/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class MistralLarge5Backend : public IModelBackend {
    using bf16 = sycl::ext::oneapi::bfloat16;
    struct SessionOwner {};

public:
    class Session {
    public:
        ~Session();
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        Session(Session&&) = delete;
        Session& operator=(Session&&) = delete;

        int CurrentLength() const noexcept { return current_len_; }
        int Capacity() const noexcept { return max_seq_len_; }
        std::size_t CacheBytes() const noexcept { return cache_bytes_; }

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
        std::vector<LayerState> layers_;
        int max_seq_len_ = 0;
        int current_len_ = 0;
        std::size_t cache_bytes_ = 0;
    };

    ~MistralLarge5Backend() override;

    bool load(Context& ctx, ModelWeights& weights, const ModelSpec& spec,
              int max_seq_len, std::string* error_message) override;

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

    void SetExecutionPolicy(const aila::ExecutionPolicy& policy) { policy_ = policy; }
    void SetAdaptiveEnabled(bool enabled) noexcept { expert_cache_.SetAdaptiveEnabled(enabled); }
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
        OwnedMlx wq, wk, wv, wo;

        // GDP linear attention extras
        OwnedMlx wo_gate;
        Tensor w_decay_w;
        Tensor w_beta_w;
        Tensor q_conv_w, k_conv_w, v_conv_w;
        Tensor a_log, dt_bias, o_norm_w;

        // DSA sparse MQA extras
        OwnedMlx idx_wq_b, idx_wk;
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
    void EnsureScratch(Context& ctx, int max_chunk);
    void EmbedTokensHost(Context& ctx, const int* token_ids_dev, int count,
                         const int* host_token_ids, Tensor& dst);

    MistralLarge5TextConfig cfg_{};
    aila::ExecutionPolicy policy_{};
    int max_seq_len_ = 0;
    int prefill_chunk_ = 128;
    size_t backbone_gpu_bytes_ = 0;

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
    Tensor gdp_q_, gdp_k_, gdp_v_, gdp_gate_;
    Tensor gdp_qc_, gdp_kc_, gdp_vc_;
    Tensor gdp_decay_, gdp_beta_, gdp_o_, gdp_o_norm_;

    // DSA scratch
    Tensor dsa_q_, dsa_k_, dsa_v_, dsa_o_;
    Tensor idx_qn_, idx_q_, idx_k_, idx_kn_, idx_w_, idx_topk_;

    // FFN / MoE scratch
    Tensor dense_h_, dense_act_;
    Tensor shared_h_, shared_act_, shared_out_;
    Tensor router_logits_, topk_ids_, topk_weights_;
    Tensor moe_z_, moe_rank_acc_, moe_y_lat_, moe_routed_out_;

    Context* ctx_ = nullptr;
    std::vector<int> host_ids_buf_;
    std::vector<bf16> host_embed_buf_;

    // Optional profiling accumulators (enabled by AILA_ML5_PROFILE=1)
    bool profile_enabled_ = false;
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
    std::unique_ptr<Session> default_session_;
};
