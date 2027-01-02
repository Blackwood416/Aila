#pragma once

#include "models/IModelBackend.hpp"
#include "core/ExecutionPolicy.hpp"
#include "core/Tensor.hpp"
#include "ops/Projection.hpp"
#include "types/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct Dory2L0DecodePlan;

// Native NVIDIA Nemotron-Labs Dory 2.0 4B backend.
// Looped hybrid: input block, recurrent block (Gated DeltaProduct + NoPE GQA
// attention + ReLU^2 MLP) run 1..4 times with loop conditioning, output block.
// Supports BF16 safetensors and Apple MLX affine checkpoints.
class Dory2Backend : public IModelBackend,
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
        std::size_t MaxSnapshots() const noexcept override { return max_snapshots_; }
        bool HasSnapshotAt(int length) const noexcept override {
            return snapshots_.find(length) != snapshots_.end();
        }

    private:
        friend class Dory2Backend;

        struct LayerState {
            bool is_gdp = false;
            bool is_attn = false;
            int kv_alias = -1;  // attention: virtual layer owning the shared KV cache
            Tensor conv_state;  // GDP: [K-1, conv_dim] bf16
            Tensor ssm_state;   // GDP: [hv, dv, dk] f32
            Tensor k_cache;     // attention: [nkv, max_seq, hd] bf16
            Tensor v_cache;     // attention: [nkv, max_seq, hd] bf16
        };

        struct LayerStateSnapshot {
            std::vector<bf16> conv_state;
            std::vector<float> ssm_state;
        };

        struct StateSnapshot {
            std::vector<LayerStateSnapshot> layers;
        };

        Session(Context& ctx, const Dory2TextConfig& cfg, int loops, int max_seq_len,
                std::shared_ptr<const SessionOwner> owner, std::size_t max_snapshots);

        Context* context_ = nullptr;
        std::shared_ptr<const SessionOwner> owner_;
        std::vector<LayerState> vlayers_;
        uint64_t session_id_ = 0;
        int max_seq_len_ = 0;
        int current_len_ = 0;
        std::size_t cache_bytes_ = 0;
        std::size_t max_snapshots_ = 0;
        std::unordered_map<int, StateSnapshot> snapshots_;
        std::unique_ptr<Dory2L0DecodePlan> l0_plan;
        bool l0_failed = false;
    };

    Dory2Backend();
    ~Dory2Backend() override;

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
    ModelFamily family() const override { return ModelFamily::Dory2; }

    std::unique_ptr<Session> CreateSession(Context& ctx, std::size_t max_snapshots = 4);
    Tensor& Forward(Context& ctx, Session& session, const int* token_ids_device, int count,
                    const ForwardOptions& options = {});
    void Reset(Session& session);
    int Truncate(Session& session, int new_length);
    void CaptureSnapshot(Context& ctx, Session& session, int next_length);

    void SetExecutionPolicy(const aila::ExecutionPolicy& policy) override { policy_ = policy; }

    // Capability accessors
    ISessionCapability* AsSessionCapability() noexcept override { return this; }
    const ISessionCapability* AsSessionCapability() const noexcept override { return this; }
    IAuxiliaryModelCapability* AsAuxiliaryModelCapability() noexcept override { return this; }
    const IAuxiliaryModelCapability* AsAuxiliaryModelCapability() const noexcept override {
        return this;
    }

    // ISessionCapability
    bool ValidateAndEstimateSessionMemory(
        const ModelSpec& spec, int& maxSeqLen, size_t maxRecurrentSnapshots,
        bool useInt8Kv, int& outVocabSize,
        aila::memory::SessionMemoryReservation& outReservation,
        std::string* errorMessage) const override;
    bool SupportsRecurrentPrefillSplit() const noexcept override { return true; }
    std::unique_ptr<IBackendSession> CreateBackendSession(
        Context& ctx, size_t maxRecurrentSnapshots) override {
        return CreateSession(ctx, maxRecurrentSnapshots);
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

    // IAuxiliaryModelCapability
    bool PrefersLazyWeights(const ModelSpec& spec, bool hasLora) const noexcept override {
        (void)spec;
        (void)hasLora;
        return true;
    }
    int DefaultPrefillChunkSize(const ModelSpec& spec) const noexcept override {
        (void)spec;
        return 128;
    }
    bool PrefersHostTokenIds() const noexcept override { return true; }
    bool SupportsRecurrentPrefillAnchor() const noexcept override { return true; }
    const char* FamilyLogTag(bool denseWeights) const noexcept override {
        (void)denseWeights;
        return "dory2";
    }

private:
    struct DLinear {
        Projection proj;
        Tensor w;      // BF16 dense [out, in] or MLX packed [out, cols] U32
        Tensor s;      // MLX scales
        Tensor b;      // MLX biases
        Tensor bias;   // optional BF16 [out]
        int in_features = 0;
        int out_features = 0;
        bool has_bias = false;
        bool valid() const noexcept { return proj.Valid(); }
    };

    struct CondVecs {
        // Per-loop precomputed vectors (BF16). Recurrent layers: [loops];
        // output layers: [1].
        std::vector<Tensor> gamma;  // gamma_head(c) + bias, [D]
        std::vector<Tensor> beta;   // beta_head(c) + bias, [D]
        std::vector<Tensor> gate;   // gate_head(c) + bias, [D]
        std::vector<Tensor> agate;  // adapter_gate(c) + bias, [rank] (if rank > 0)
    };

    struct LayerWeights {
        char kind = '-';
        int phys = 0;
        Tensor norm_w;  // [D] bf16
        bool has_cond = false;
        DLinear adapter_down;  // [rank, D]
        DLinear adapter_up;    // [D, rank]
        CondVecs vecs;
        // GDP ('M')
        DLinear q_proj, k_proj, v_proj, z_proj, a_proj, b_proj, out_proj;
        DLinear gdp_qkv;  // horizontal fusion of [v_proj, k_proj, q_proj]
        DLinear gdp_zab;  // horizontal fusion of [z_proj, a_proj, b_proj]
        bool fused_gdp = false;
        Tensor conv_w;   // [conv_dim, K] bf16
        Tensor a_log;    // [hv] bf16
        Tensor dt_bias;  // [hv] bf16
        Tensor gdp_norm; // [hv*dv] bf16
        // Attention ('*')
        DLinear aq_proj, ak_proj, av_proj, ao_proj;
        DLinear attn_qkv; // horizontal fusion of [aq_proj, ak_proj, av_proj]
        bool fused_attn = false;
        // MLP ('-')
        DLinear up_proj, down_proj;
    };

    struct VLayer {
        int phys = 0;
        char kind = '-';
        int loop = 0;          // recurrent loop index (0 outside the recurrent block)
        int cond_slot = 0;     // index into LayerWeights::vecs
        bool has_cond = false;
        int kv_alias = -1;     // attention: virtual layer owning the KV cache
    };

    // Loaders
    static void ReleaseLinearGroup(const std::vector<DLinear*>& srcs);
    static bool FuseLinearGroup(Context& ctx, const std::vector<DLinear*>& srcs,
                                DLinear& dst, std::string* err);
    void LoadDenseBf16(Context& ctx, const ModelWeights& weights, const std::string& name,
                       const std::vector<int64_t>& shape, Tensor& dst);
    bool LoadLinear(Context& ctx, const ModelWeights& weights, const std::string& base,
                    int group_size, DLinear& dst, bool require_bias, std::string* err);
    void LoadEmbedding(Context& ctx, const ModelWeights& weights, const std::string& base,
                       int group_size, Tensor& dst);
    void LoadOneD(Context& ctx, const ModelWeights& weights, const std::string& name,
                  int64_t count, Tensor& dst);
    void BuildConditioning(Context& ctx, const ModelWeights& weights, int group_size);
    void AllocateVirtualPlan();
    void EnsureScratch(Context& ctx, int max_chunk);
    void ExecuteLayer(Context& ctx, Session& session, int il, Tensor& h, int T, int kv_pos);
    void EmbedTokens(Context& ctx, const int* ids_device, const int* ids_host, int T,
                     Tensor& out);
    static bool ShouldCaptureBoundarySnapshot(const ForwardOptions& options) noexcept {
        return options.snapshot_policy == SnapshotPolicy::ReusablePrefix &&
               (options.capture_snapshot || options.prefill_remaining == 0);
    }
    // Native Level Zero decode graph (single-token decode).
    bool IsL0DecodeEligible(Context& ctx, const Session& session,
                            const ForwardOptions& options) const;
    std::vector<uint64_t> BuildL0Fingerprint(const Session& session) const;
    std::unique_ptr<Dory2L0DecodePlan> BuildL0DecodePlan(Context& ctx, Session& session,
                                                         bool token_host_mode,
                                                         const void* token_src_device,
                                                         std::vector<uint64_t> fingerprint);
    bool TryForwardL0Decode(Context& ctx, Session& session, const int* token_ids_device,
                            const ForwardOptions& options, Tensor*& out_logits);

    Dory2TextConfig cfg_{};
    aila::ExecutionPolicy policy_{};
    int loops_ = 0;
    bool last_loop_kv_ = false;
    int max_seq_len_ = 0;
    int prefill_chunk_ = 128;
    int hidden_ = 0;
    int n_input_ = 0;
    int n_recurrent_ = 0;
    int n_output_ = 0;
    int n_phys_ = 0;
    int n_virtual_ = 0;
    int m_ = 0;        // householder steps
    int hv_ = 0;       // value heads
    int hk_ = 0;       // key heads
    int dk_ = 0;       // key head dim
    int dv_ = 0;       // value head dim
    int vd_ = 0;       // hv*dv
    int kd_ = 0;       // hk*dk
    int conv_dim_ = 0; // m*vd + (m+1)*kd
    int group_size_ = 64;

    std::vector<VLayer> vlayers_;
    std::vector<LayerWeights> layers_;

    Tensor embed_w_;          // [vocab, D] bf16
    Tensor final_norm_;       // [D] bf16
    DLinear lm_head_;
    Tensor seam_entry_norm_;  // [D] bf16
    Tensor seam_entry_gamma_; // [loops, D] bf16
    Tensor seam_entry_beta_;  // [loops, D] bf16
    Tensor seam_input_mix_;   // [loops, D] bf16
    Tensor seam_exit_gate_;   // [loops, D] bf16
    Tensor state_alpha_f32_;  // [D] f32 (softplus(base_alpha_raw))
    DLinear state_proj_;      // [D, D] with bias

    ProjectionScratch linear_scratch_;
    int buf_cap_ = 0;
    Tensor embed_buf_, h_, norm_, mix_, u_, adapter_, adapter_g_, adapter_out_;
    Tensor mlp_up_, mlp_act_;
    Tensor q_, k_, v_, attn_out_, attn_qkv_;
    Tensor gdp_v_, gdp_k_, gdp_q_, gdp_a_, gdp_b_, gdp_z_, gdp_proj1_, gdp_proj2_;
    Tensor conv_out_, qkn_, gdp_o_, gdp_n_;
    Tensor input_h_, state_, loop_in_, proj_out_, beta_;
    Tensor logits_;
    Tensor decode_scores_;
    Tensor dummy_scores_;
    Tensor last_h_norm_;
    Tensor ids_dev_buf_;

    Context* ctx_ = nullptr;
    std::vector<int> host_ids_buf_;
    std::shared_ptr<SessionOwner> session_owner_;
    std::unique_ptr<Session> default_session_;
};
