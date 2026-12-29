#pragma once

#include "models/IModelBackend.hpp"
#include "models/speculative/DFlash2DraftModel.hpp"
#include "memory/BatchSlotManager.hpp"
#include "core/ExecutionPolicy.hpp"
#include "core/Tensor.hpp"
#include "ops/MlxAffineCpuOps.hpp"
#include "ops/MlxAffineLinear.hpp"
#include "ops/Ops.hpp"
#include "types/Types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <level_zero/ze_api.h>
#include <memory>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>

namespace aurex {
class EventPool;
}

namespace ops::cpu {
class CpuTilePool;
}

namespace aila {
class DFlash2Runtime;
}

class MuseGlimmerBackend : public IModelBackend,
                           public ISessionCapability,
                           public IBatchDecodeCapability,
                           public IAuxiliaryModelCapability {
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
        friend class MuseGlimmerBackend;
        friend class aila::DFlash2Runtime;

        struct LayerKv {
            Tensor k; // [num_kv_heads, kv_cap, head_dim] bf16
            Tensor v; // [num_kv_heads, kv_cap, head_dim] bf16
            int kv_cap = 0;
            bool is_sliding = false;
        };

        Session(Context& ctx, const MuseGlimmerTextConfig& cfg, int max_seq_len,
                std::shared_ptr<const SessionOwner> owner);

        Context* context_ = nullptr;
        std::shared_ptr<const SessionOwner> owner_;
        std::weak_ptr<aila::memory::BatchSlotManager> slot_manager_;
        aila::memory::BatchSlotHandle slot_handle_{};
        std::vector<LayerKv> layers_;
        uint64_t session_id_ = 0;
        uint64_t buffer_gen_ = 1;
        int max_seq_len_ = 0;
        int current_len_ = 0;
        std::size_t cache_bytes_ = 0;
    };

    ~MuseGlimmerBackend() override;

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
    ModelFamily family() const override { return ModelFamily::MuseGlimmer; }

    std::unique_ptr<Session> CreateSession(Context& ctx);
    Session& DefaultSession(Context& ctx);
    Tensor& Forward(Context& ctx, Session& session,
                    const int* token_ids_device, int count,
                    const ForwardOptions& options = {});
    Tensor& ForwardDecodeBatch(Context& ctx,
                               const std::vector<Session*>& sessions,
                               const int* token_ids_device,
                               const int* host_token_ids = nullptr);
    void Reset(Session& session);
    int Truncate(Session& session, int new_length);

    void SetExecutionPolicy(const aila::ExecutionPolicy& policy) override { policy_ = policy; }
    const aila::ExecutionPolicy& GetExecutionPolicy() const { return policy_; }

    // Capability accessors
    ISessionCapability* AsSessionCapability() noexcept override { return this; }
    const ISessionCapability* AsSessionCapability() const noexcept override { return this; }
    IBatchDecodeCapability* AsBatchDecodeCapability() noexcept override { return this; }
    const IBatchDecodeCapability* AsBatchDecodeCapability() const noexcept override { return this; }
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
    void OnSessionDestroy(uint64_t sessionId) noexcept override;

    // IBatchDecodeCapability
    bool SupportsDecodeBatch() const noexcept override {
        return !layers_.empty() && embed_host_.valid() && lm_head_mlx_.valid() && slot_manager_ != nullptr;
    }
    bool NeedsDeviceTokenIdsH2D() const noexcept override { return false; }
    int MaxBatchSize() const noexcept override {
        return static_cast<int>(aila::memory::kMaxBatchDecodeRows);
    }
    Tensor& ForwardDecodeBatchSessions(
        Context& ctx,
        const std::vector<IBackendSession*>& sessions,
        const int* tokenIdsDevice,
        const int* hostTokenIds,
        bool skipLogitsD2DIfL0Argmax) override;

    // IAuxiliaryModelCapability
    bool PrefersLazyWeights(const ModelSpec& spec, bool hasLora) const noexcept override {
        (void)spec;
        (void)hasLora;
        return true;
    }
    bool DefaultInitWarmupEnabled(const ModelSpec& spec) const noexcept override {
        (void)spec;
        return true;
    }
    bool ShouldSkipSharedWarmup() const noexcept override { return false; }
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
        return "muse_glimmer";
    }
    const MuseGlimmerTextConfig& TextConfig() const noexcept { return cfg_; }
    int NumGpuLayers() const noexcept { return num_full_gpu_layers_; }
    int NumSplitLayers() const noexcept { return num_split_layers_; }
    int NumStagingSlots() const noexcept { return num_chunk_staging_slots_; }
    size_t GpuWeightBytes() const noexcept { return gpu_weight_bytes_; }
    size_t HostOffloadBytes() const noexcept { return host_offload_bytes_; }

    // DFlash2 integration helpers (note: RAW embeddings bypass embed_norm!).
    void LookupRawEmbeddingsHost(const int32_t* token_ids, int count, bf16* dst_host) const;
    void ForwardLmHeadRaw(Context& ctx, const bf16* hidden_dev, bf16* logits_dev, int rows) const;
    aila::DFlash2LmHeadL0Desc GetLmHeadL0Desc() const noexcept;

private:
    friend class aila::DFlash2Runtime;

    struct DFlash2CaptureHook {
        const std::vector<int>* capture_layer_indices = nullptr; // strictly increasing
        bf16* aux_hidden_concat_dev = nullptr;
        int aux_max_rows = 0;
    };
    DFlash2CaptureHook dflash2_capture_{};

    struct MatSlice {
        size_t w_off = 0;
        size_t s_off = 0;
        size_t b_off = 0;
        int out_features = 0;
        int in_features = 0;
        int bits = 4;
        int group_size = 64;
    };

    struct HostMlpChunk {
        uint8_t* host_ptr = nullptr;
        size_t total_bytes = 0;
        int chunk_inter = 0;
        MatSlice gate_up{};
        MatSlice down{};
        ops::cpu::Mlx4CpuChunkDesc cpu_desc{};
    };

    struct HostArenaAlloc {
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
        bool is_large_pages = false;
    };

    struct OwnedMlxTensors {
        Tensor weight;
        Tensor scales;
        Tensor biases;
    };

    struct LayerWeights {
        bool is_sliding = false;
        float rope_theta = 0.0f;

        Tensor input_ln_w;
        Tensor post_attn_ln_w;
        Tensor pre_ffn_ln_w;
        Tensor post_ffn_ln_w;
        Tensor inv_freq_dev; // [head_dim/2] f32 for RoPE layers, empty for NoPE

        // 100% GPU-resident attention projections (all 52 layers)
        MlxAffineLinear qkvg_proj;
        MlxAffineLinear o_proj;

        // Sub-layer MLP split: gpu_inter + host_inter == cfg_.intermediate_size
        int gpu_inter = 0;
        int host_inter = 0;

        MlxAffineLinear gate_up_proj;
        MlxAffineLinear down_proj;
        OwnedMlxTensors gpu_gu_owned;
        OwnedMlxTensors gpu_down_owned;

        std::vector<HostMlpChunk> host_chunks;
    };

    struct HostMlxEmbed {
        const uint32_t* weight = nullptr;
        const bf16* scales = nullptr;
        const bf16* biases = nullptr;
        std::vector<uint8_t> owned_bytes; // keeps embed independent of shard mmaps
        int64_t vocab = 0;
        int64_t hidden = 0;
        int bits = 4;
        int group_size = 64;
        bool valid() const noexcept {
            return weight != nullptr && scales != nullptr && biases != nullptr &&
                   vocab > 0 && hidden > 0;
        }
    };

    static size_t ComputeChunkLayout(int H, int ci,
                                     MatSlice& gu_out,
                                     MatSlice& dn_out,
                                     int bits, int gs);

    void EnsureRuntimeBuffers(Context& ctx, int count);
    void EnsureUnfusedMlpBuffers(Context& ctx, int count);
    void EnsureEmbedHostScratch(Context& ctx, int count);
    void EnsurePartialMlpOutBuffer(Context& ctx, int count);
    void EmbedTokensNormalized(Context& ctx, const int* token_ids_dev, int count,
                               const int* host_token_ids, Tensor& dst);
    void RunMlxView(Context& ctx, const uint8_t* slab_dev, const MatSlice& m,
                    const bf16* x, bf16* y, int rows) const;
    bool RunMlxGateUpSwigluView(Context& ctx, const uint8_t* slab_dev, const MatSlice& m,
                                const bf16* x, bf16* y, int ff_dim, int rows) const;
    void RunHostChunksOnGpu(Context& ctx, const LayerWeights& lw, int count,
                            bool accumulate_into_proj_out,
                            double& copy_wait_ms, double& slot_wait_ms);
    void ExecuteMlpAndResidual(Context& ctx, LayerWeights& lw, int count,
                               bool prof_enabled,
                               double& d2h_wait_ms, double& cpu_mlp_ms,
                               double& copy_wait_ms, double& slot_wait_ms);
    void ValidateSession(const Session& session) const;
    void DestroyOffloadResources() noexcept;
    void DestroyL0Plans() noexcept;
    bool CanUseL0Segmented(int count) const noexcept;
    struct L0PlanKey {
        uint64_t session_id = 0;
        uint64_t buffer_gen = 0;
        uint64_t scratch_gen = 0;
        int count = 0;
        bool need_logits = false;
        bool decode_verification = false;
        bool has_capture = false;
        const void* aux_ptr = nullptr;
        bool operator==(const L0PlanKey& o) const noexcept {
            return session_id == o.session_id && buffer_gen == o.buffer_gen &&
                   scratch_gen == o.scratch_gen && count == o.count &&
                   need_logits == o.need_logits &&
                   decode_verification == o.decode_verification &&
                   has_capture == o.has_capture && aux_ptr == o.aux_ptr;
        }
    };
    struct L0SegmentedPlan {
        L0PlanKey key{};
        uint64_t last_use = 0;
        std::vector<ze_command_list_handle_t> segments; // size == num_split_layers_ + 1
        std::unique_ptr<aurex::EventPool> events;       // size == num_split_layers_ + 1
        int num_splits = 0;
    };
    L0SegmentedPlan* GetOrBuildL0Plan(Context& ctx, Session& session, int count,
                                      bool need_logits, bool decode_verification,
                                      const std::vector<int>* cap_layers, bf16* cap_buf);
    bool TryForwardL0Segmented(Context& ctx, Session& session,
                               const int* token_ids_device, int count,
                               const ForwardOptions& options,
                               Tensor*& out_logits);

    MuseGlimmerTextConfig cfg_{};
    aila::ExecutionPolicy policy_{};
    int max_seq_len_ = 0;
    int q_dim_ = 0;
    int kv_dim_ = 0;
    int qkvg_dim_ = 0;
    int num_full_gpu_layers_ = 0;
    int num_split_layers_ = 0;
    int num_host_mlp_layers_ = 0;
    int num_chunk_staging_slots_ = 0;
    int max_chunk_inter_ = 0;
    int cpu_threads_active_ = 0;
    bool cpu_exact_f32_ = false;
    bool host_using_large_pages_ = false;
    size_t max_chunk_bytes_ = 0;
    size_t gpu_weight_bytes_ = 0;
    size_t host_offload_bytes_ = 0;

    HostMlxEmbed embed_host_{};
    Tensor final_norm_w_;
    MlxAffineLinear lm_head_mlx_;
    Tensor lm_head_w_owned_;
    Tensor lm_head_s_owned_;
    Tensor lm_head_b_owned_;
    std::vector<LayerWeights> layers_;

    // Sub-layer Host MLP arena & Copy Engine chunk staging
    Context* offload_ctx_ = nullptr;
    std::vector<HostArenaAlloc> host_arenas_;
    std::unique_ptr<aurex::EventPool> copy_events_;
    std::vector<uint8_t*> chunk_staging_dev_;

    // CPU AVX2 MLP executor (hot-path zero allocations for count <= 16)
    std::unique_ptr<ops::cpu::CpuTilePool> cpu_pool_;
    ops::cpu::Mlx4CpuMlpScratch cpu_scratch_;
    bf16* cpu_x_h_ = nullptr;
    bf16* cpu_out_h_[2] = {nullptr, nullptr};
    sycl::event cpu_out_h2d_ev_[2]{};
    bool cpu_out_h2d_pending_[2] = {false, false};
    int cpu_buf_toggle_ = 0;

    // Scratch buffers (single execution slot)
    int buf_cap_ = 0;
    int mlp_unfused_cap_ = 0;
    int partial_out_cap_ = 0;
    Tensor hidden_;
    Tensor normed_;
    Tensor qkvg_;
    Tensor q_buf_;
    Tensor gate_buf_;
    Tensor attn_out_;
    Tensor proj_out_;
    Tensor partial_mlp_out_;
    Tensor mlp_hidden_;
    Tensor mlp_gate_;
    Tensor mlp_up_;
    Tensor mlp_act_;
    Tensor sdpa_splitk_scratch_;
    Tensor logits_;
    Tensor logits_single_;
    Tensor batch_logits_view_;
    int* host_ids_scratch_ = nullptr;
    bf16* host_embed_scratch_ = nullptr;
    int host_embed_cap_ = 0;

    // Native Level Zero segmented command-list engine (LRU 16)
    uint64_t scratch_gen_ = 1;
    uint64_t l0_use_clock_ = 0;
    bool last_forward_was_eager_ = false;
    bool l0_graph_enabled_ = true;
    bool has_any_lora_ = false;
    int32_t* d_start_pos_dev_ = nullptr;
    int32_t* h_start_pos_ = nullptr;
    std::vector<std::unique_ptr<L0SegmentedPlan>> l0_plans_;
    std::vector<ops::cpu::Mlx4CpuChunkDesc> cpu_descs_tmp_;

    std::shared_ptr<SessionOwner> session_owner_;
    std::shared_ptr<aila::memory::BatchSlotManager> slot_manager_;
    std::unique_ptr<Session> default_session_;
};
