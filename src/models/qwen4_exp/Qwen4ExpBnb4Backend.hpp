#pragma once

#include "models/IModelBackend.hpp"
#include "ops/Bnb4BitLinear.hpp"
#include "ops/MlxAffineLinear.hpp"
#include "ops/Projection.hpp"
#include "ops/gdn/GatedDeltaNetOps.hpp"
#include "ops/gdn/GdnChunkOps.hpp"
#include "ops/qwen4_exp/HyperConnectionOps.hpp"
#include "ops/moe/MoeExpertOps.hpp"
#include "ops/moe/MoeExpertXmx.hpp"
#include "ops/Ops.hpp"
#include "ops/qwen4_exp/QsaKvStreamOps.hpp"
#include "core/Tensor.hpp"
#include "core/InterGpuTransport.hpp"
#include "core/pipeline/StageChannel.hpp"
#include "memory/BatchSlotManager.hpp"
#include "utils/SafeTensors.hpp"
#include "Qwen4ExpExpertExecutor.hpp"
#include "Qwen4ExpHostArena.hpp"
#include "Qwen4ExpAdaptiveCache.hpp"
#include "Qwen4ExpPle.hpp"
#include "Qwen4ExpHotsetPolicy.hpp"
#include "types/Types.hpp"
#include <aurex/ops_hc_moe.hpp>
#include <aurex/ops_mlx_quant.hpp>

#include <cstddef>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace aila::lora {
class LoraTargetRegistry;
}
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct Qwen4ExpL0DecodePlan;
namespace aila { class DFlash2Runtime; }

struct Qwen4ExpHyperConnectionLayer {
    Tensor* hc_norm_weight = nullptr; // f32, preprocessed for grouped_rms_norm (1+w)
    Linear input_mix_weight_down;     // (10240, 320)
    Linear input_mix_weight_up;       // (320, 10240)
    Linear block_inject_weight;       // (10240, 4)
    // Raw [out, in] bf16 weights for the native decode GEMV path.
    Tensor* mix_down_w = nullptr;
    Tensor* mix_up_w = nullptr;
    Tensor* inject_w = nullptr;
    // W8A16 (INT8 group-64, BF16/F32 scales) quantized HC projections (AILA_Q4E_HC_W8A16=1).
    Tensor mix_down_q8_w;
    Tensor mix_down_q8_s;
    Tensor mix_up_q8_w;
    Tensor mix_up_q8_s;
    bool w8a16 = false;
    // MLX affine 4-bit (group-64, BF16 scales/biases) quantized HC projections.
    MlxAffineLinear mix_down_mlx;
    MlxAffineLinear mix_up_mlx;
    Tensor owned_inject_w; // BF16 [4, hc_hidden] sliced & dequantized from MLX [260, hc_hidden]
    bool mlx4 = false;
};

struct Qwen4ExpLayer {
    bool is_linear = false;

    // Hyper-connections
    Qwen4ExpHyperConnectionLayer attn_hc;
    Qwen4ExpHyperConnectionLayer mlp_hc;

    // Attention
    // Linear Attention (36/30 layers):
    Projection linear_all_proj; // in_proj_qkv, in_proj_z, a, b
    Projection linear_o_proj;   // hidden_size rows, in_features = linear_kv_dim
    Tensor* linear_norm_weight = nullptr; // [128] f32
    Tensor* linear_A_log = nullptr;       // [48/32] f32
    Tensor* linear_dt_bias = nullptr;     // [48/32] bf16
    Tensor* linear_conv1d_weight = nullptr; // [10240/8192, 4] bf16
    ops::DeltaNetGeometry geom;

    // Full Attention (12/10 layers):
    Projection qkv_proj;        // q (2*q_dim), k (kv_dim), v (kv_dim)
    Projection o_proj;          // hidden_size rows, in_features = q_dim
    Tensor* q_norm_weight = nullptr; // [256] bf16 (1+w)
    Tensor* k_norm_weight = nullptr; // [256] bf16 (1+w)

    // QSA Indexer (M2 & W2)
    Linear index_qk_proj;          // (hidden, 640) bf16
    Linear index_k_proj;           // (hidden, 128) bf16 (A2: K-only projection for <= 2051)
    Tensor owned_index_qk_weight;  // BF16 [640, hidden] dequantized at load for MLX
    Tensor* index_qk_weight = nullptr; // raw [640, hidden]
    Tensor index_k_weight;         // view [128, hidden] pointing to K rows of index_qk_weight
    Tensor* index_q_norm_weight = nullptr; // [128] bf16 (1+w)
    Tensor* index_k_norm_weight = nullptr; // [128] bf16 (1+w)

    // MoE
    Linear router_gate;            // (hidden, num_experts) bf16
    Linear shared_expert_gate;     // (hidden, 1) bf16
    Tensor owned_shared_expert_gate_w; // BF16 [1, hidden] dequantized at load for MLX
    Tensor* router_w = nullptr;          // raw [num_experts, hidden]
    Tensor* shared_expert_gate_w = nullptr; // raw [1, hidden]
    Projection shared_gate_up_proj; // (2*shared_inter, hidden)
    Projection shared_down_proj;    // (hidden, shared_inter)
};

struct Qwen4ExpLayerCache {
    // Full Attention
    Tensor k;
    Tensor v;
    // Opt-in INT8 KV: per-(kv_head, token) f32 dequantization scale for k/v.
    // Only allocated when AILA_KV_QUANT=1 AILA_KV_QUANT_FORMAT=int8.
    Tensor k_scale; // [2, capacity]
    Tensor v_scale; // [2, capacity]
    Tensor indexer_k; // [capacity, 128] bf16, or [8, 128] device tail when indexer_k_tail_only
    bool indexer_k_tail_only = false;
    Tensor indexer_compressed_k; // [capacity / 4, 128] bf16 (A1)
    int num_compressed_blocks = 0; // Number of complete blocks compressed (A1)
    // QSA KV Streaming (authoritative segmented host USM + device slot pool)
    bool kv_stream_enabled = false;
    int kv_host_segment_tokens = 0;
    int kv_host_last_segment_tokens = 0;
    int kv_host_total_segments = 0;
    std::vector<Tensor> host_k_segs; // each [2, seg_tokens, 256] bf16 or s8 (pinned host USM)
    std::vector<Tensor> host_v_segs; // each [2, seg_tokens, 256] bf16 or s8 (pinned host USM)
    std::vector<Tensor> host_k_scale_segs; // each [2, seg_tokens] f32 (int8 KV only)
    std::vector<Tensor> host_v_scale_segs; // each [2, seg_tokens] f32 (int8 KV only)
    ops::QsaKvStreamMap kv_stream_map;

    // Host backups populated only while the owning Session is GPU-suspended.
    std::vector<sycl::ext::oneapi::bfloat16> suspended_indexer_k_tail;
    std::vector<sycl::ext::oneapi::bfloat16> suspended_indexer_compressed_k;
    std::vector<uint8_t> suspended_k;
    std::vector<uint8_t> suspended_v;
    std::vector<float> suspended_k_scale;
    std::vector<float> suspended_v_scale;
    std::vector<sycl::ext::oneapi::bfloat16> suspended_indexer_k;
    int suspended_kv_tokens = 0;

    ops::QsaKvHostSegments KvHostSegments(int capacity) const noexcept {
        ops::QsaKvHostSegments segs{};
        segs.host_capacity = capacity;
        segs.segment_tokens = kv_host_segment_tokens;
        segs.last_segment_tokens = (static_cast<int>(host_k_segs.size()) == kv_host_total_segments)
            ? kv_host_last_segment_tokens
            : kv_host_segment_tokens;
        segs.num_segments = static_cast<int>(host_k_segs.size());
        for (int s = 0; s < segs.num_segments && s < ops::QsaKvHostSegments::kMaxSegments; ++s) {
            segs.k[s] = const_cast<void*>(host_k_segs[s].data());
            segs.v[s] = const_cast<void*>(host_v_segs[s].data());
            if (static_cast<size_t>(s) < host_k_scale_segs.size() && host_k_scale_segs[s].valid()) {
                segs.k_scale[s] = const_cast<float*>(host_k_scale_segs[s].data_as<float>());
                segs.v_scale[s] = const_cast<float*>(host_v_scale_segs[s].data_as<float>());
            }
        }
        return segs;
    }

    ops::QsaKvSingleHostSegments KvSingleHostSegments(int capacity, bool is_value) const noexcept {
        ops::QsaKvSingleHostSegments segs{};
        const auto& data_vecs = is_value ? host_v_segs : host_k_segs;
        const auto& scale_vecs = is_value ? host_v_scale_segs : host_k_scale_segs;
        segs.host_capacity = capacity;
        segs.segment_tokens = kv_host_segment_tokens;
        segs.last_segment_tokens = (static_cast<int>(data_vecs.size()) == kv_host_total_segments)
            ? kv_host_last_segment_tokens
            : kv_host_segment_tokens;
        segs.num_segments = static_cast<int>(data_vecs.size());
        for (int s = 0; s < segs.num_segments && s < ops::QsaKvSingleHostSegments::kMaxSegments; ++s) {
            segs.data[s] = const_cast<void*>(data_vecs[s].data());
            if (static_cast<size_t>(s) < scale_vecs.size() && scale_vecs[s].valid()) {
                segs.scale[s] = const_cast<float*>(scale_vecs[s].data_as<float>());
            }
        }
        return segs;
    }

    // Linear Attention
    Tensor linear_state;
    Tensor linear_conv_state;
    std::vector<float> host_linear_state;
    std::vector<float> host_linear_conv_state;
    int linear_conv_head = 0;
    bool device_state_dirty = false;
    // Opt-in device-authoritative GDN ring head. The pointer addresses one
    // [head, previous_head, arrivals] row in the Session-owned table below.
    // Host authority is the default and keeps linear_conv_head authoritative.
    int* linear_conv_head_dev = nullptr;
    bool linear_conv_head_device_authority = false;
    // True when the host mirror matches the device row. False does not block
    // reads while device authority owns the advancing head.
    bool linear_conv_head_device_synced = true;
};

struct Qwen4ExpBuffers {
    // Owns the opt-in phase scratch. Declared before views so it dies last.
    Tensor phase_scratch;
    Tensor hidden4;       // [max_seq, 10240]
    Tensor hc_N;          // [max_seq, 10240]
    Tensor hc_mix_down;   // [max_seq, 320]
    Tensor hc_mix_up;     // [max_seq, 10240]
    Tensor hc_inject_buf; // [max_seq, 4]
    Tensor hc_inject_f32; // [max_seq, 4]
    Tensor hc_inject_prev_f32; // [max_seq, 4] f32
    Tensor x;             // [max_seq, 2560]
    Tensor y;             // [max_seq, 2560]

    // Full Attention
    Tensor full_qkv;      // [max_seq, 13312]
    Tensor q;             // [max_seq, 6144]
    Tensor z;             // [max_seq, 6144]
    Tensor k;             // [max_seq, 512]
    Tensor v;             // [max_seq, 512]
    Tensor attn_out;      // [max_seq, 6144]
    Tensor decode_scores; // [24, max_seq]
    Tensor decode_attn_partials; // [24, 64 * 256]
    Tensor scores;        // [24, max_seq, max_seq]
    Tensor incr_scores;   // [24, max_seq, max_seq]

    // QSA Indexer
    Tensor indexer_qk;           // [max_seq, 640]
    Tensor indexer_q;            // [max_seq, 512]
    Tensor indexer_k_stage;      // [attn_cap + 4, 128] bf16 (device window for tail-only streamed indexer)
    Tensor indexer_block_scores; // [max_blocks] f32
    Tensor indexer_active_tokens;// [2051] s32
    Tensor indexer_active_blocks;// [516] s32 (Phase A3)
    Tensor qsa_tile_block_scores;// [kQsaQueryTile, max_blocks] f32 (Phase A4)
    Tensor qsa_tile_active_blocks;// [kQsaQueryTile, 516] s32 (Phase A4)
    Tensor qsa_tile_valid_counts;// [qsa_query_tile_, 2] s32 (Phase P2)
    Tensor qsa_resolved_blocks;  // [4, 516] s32 (KV stream resolved physical slots)
    Tensor qsa_resolved_tail_indices; // [16] s32 (KV stream tail-only token indices)
    bool kv_stream_stage_in_phase_scratch = false;
    size_t kv_stream_stage_k_max_bytes = 0;
    size_t kv_stream_stage_v_max_bytes = 0;
    size_t kv_stream_stage_scale_bytes = 0;
    size_t kv_stream_stage_v_offset = 0;
    size_t kv_stream_stage_k_scale_offset = 0;
    size_t kv_stream_stage_v_scale_offset = 0;
    Tensor kv_stream_stage_k;     // lazy fallback if phase_scratch unavailable
    Tensor kv_stream_stage_v;
    Tensor kv_stream_stage_k_scale;
    Tensor kv_stream_stage_v_scale;


    // Linear Attention
    Tensor linear_all;    // [max_seq, 16480]
    Tensor attn_xq;       // decode-only [max attention projection input] signed bytes
    Tensor attn_xs;       // decode-only [max attention projection input / 64] f32

    // MoE
    Tensor router_scores;      // [max_seq, 512]

    Tensor moe_h;              // [10, 640]
    Tensor shared_gate_buf;    // [max_seq, 1]
    Tensor shared_gate_up_buf; // [max_seq, 1280]
    Tensor shared_inter_buf;   // [max_seq, 640]
    Tensor shared_out_buf;     // [max_seq, 2560]
    Tensor moe_window_sum; // compact path [window,H] int64 Q36, independent of expert submission order
    Tensor moe_compact_invalid; // fail closed on nonfinite/out-of-range contributions
    Tensor moe_inverse_map; // [window,top_k] -> global activation index
    Tensor moe_down_acc;       // [max_seq, top_k, 2560] f32 (Phase S4 expert-major down accumulation)

    // Output
    Tensor logits;
};

class Qwen4ExpBnb4Backend : public IModelBackend,
                            public ISessionCapability,
                            public IBatchDecodeCapability,
                            public IResidencyCapability,
                            public IVisionCapability,
                            public IAuxiliaryModelCapability,
                            public IPipelineParallelCapability,
                            public IStateSnapshotCapability {
    struct SessionOwner {};

    struct LayerStateSnapshot {
        std::vector<float> linear_state_host;
        std::vector<float> linear_conv_state_host;
        std::vector<sycl::ext::oneapi::bfloat16> indexer_k_tail;
        int linear_conv_head = 0;
        int num_compressed_blocks = 0;
    };
    struct StateSnapshot {
        int length = -1;
        std::vector<LayerStateSnapshot> layers;
        Qwen4ExpPleSnapshot ple_snapshot;
    };

public:
    class Session : public IBackendSession {
    public:
        ~Session() override;
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        Session(Session&&) = delete;
        Session& operator=(Session&&) = delete;

        int CurrentLength() const override { return currentLength_; }
        int PipelineTailLength() const noexcept override { return (!peer_sessions_.empty() && peer_sessions_.back()) ? peer_sessions_.back()->CurrentLength() : currentLength_; }
        int Capacity() const override { return capacity_; }
        uint64_t session_instance_id() const { return session_instance_id_; }
        uint64_t SessionInstanceId() const noexcept override { return session_instance_id_; }
        uint32_t BatchSlotId() const noexcept override { return slot_handle_.slot_id; }
        uint64_t generation() const { return generation_; }
        uint64_t buffer_generation() const noexcept { return buffer_generation_; }
        uint64_t ple_ticket_epoch() const { return ple_ticket_epoch_; }
        void bump_generation() {
            ++generation_;
            InvalidatePleTickets();
        }
        void bump_buffer_generation() noexcept {
            ++buffer_generation_;
        }
        void InvalidatePleTickets() noexcept { ++ple_ticket_epoch_; }
        // MTP rollback changes device/host history without creating a new
        // session identity. Invalidate speculative PLE tickets, leaving
        // generation() reserved for Reset/Truncate semantics.
        void InvalidateMtpRestoreState() noexcept {
            InvalidatePleTickets();
        }
        // Exact device payload of the tensors this Session owns (Full K/V,
        // QSA indexer keys, DeltaNet state/conv history, PLE conv state).
        // Excludes model weights, expert cache and shared execution scratch.
        std::size_t CacheBytes() const override { return cacheBytes_; }
        std::size_t MaxSnapshots() const noexcept override { return snapshots_.size(); }

        const std::vector<StateSnapshot>& snapshot_slots_for_testing() const { return snapshots_; }
        const StateSnapshot* snapshot_for_testing(int length) const {
            for (const auto& snapshot : snapshots_) {
                if (snapshot.length == length) return &snapshot;
            }
            return nullptr;
        }
        bool HasSnapshotAt(int length) const noexcept override {
            for (const auto& snapshot : snapshots_) {
                if (snapshot.length == length) return true;
            }
            return false;
        }
        std::vector<Qwen4ExpLayerCache>& layer_caches_for_testing() { return layerCaches_; }
        int& current_length_for_testing() { return currentLength_; }
        int& consecutive_no_miss_layers_for_testing() { return consecutive_no_miss_layers_; }
        Qwen4ExpPleState& ple_state_for_testing() { return ple_state_; }
        int consecutive_no_miss_layers() const { return consecutive_no_miss_layers_; }
        bool HasVisionOrMrope() const noexcept override {
            return !embeddingOverridePositions_.empty() ||
                   mropePosT_.valid() || mropePosH_.valid() || mropePosW_.valid() ||
                   mropeTextPositionDelta_ != 0;
        }
        static bool VisionTextReplayEnabledStatic() noexcept;
        bool VisionTextReplayEnabled() const noexcept override { return VisionTextReplayEnabledStatic(); }
        bool CanReplayTextSuffix() const noexcept override;
        bool IsGpuSuspended() const noexcept { return gpu_suspended_; }
        void EnsureKvHostCapacity(Context& ctx, int requiredTokens);

    private:
        friend class Qwen4ExpBnb4Backend;
        friend struct Qwen4ExpGenerationTestAccess;
        friend struct Qwen4ExpMtpProbe;
        friend class Qwen4ExpMtpRuntime;
        friend class aila::DFlash2Runtime;
        Session(Context& ctx, int capacity,
                std::shared_ptr<const SessionOwner> owner,
                std::size_t maxSnapshots, uint64_t instanceId,
                int kvStreamResidentTokens = 0,
                int numLayers = 48,
                int linearValueHeads = 48,
                int linearConvChannels = 10240,
                int layerBegin = 0,
                int layerEnd = -1,
                std::optional<bool> kvQuantInt8 = std::nullopt);

        Context* context_ = nullptr;
        std::shared_ptr<const SessionOwner> owner_;
        std::weak_ptr<aila::memory::BatchSlotManager> slot_manager_;
        aila::memory::BatchSlotHandle slot_handle_{};
        uint64_t session_instance_id_ = 0;
        int currentLength_ = 0;
        int capacity_ = 0;
        int kv_stream_resident_tokens_ = 0;
        int linear_value_heads_ = 48;
        int linear_conv_channels_ = 10240;
        int kv_host_allocated_tokens_ = 0;
        bool kv_host_int8_ = false;
        bool gpu_suspended_ = false;
        std::size_t cacheBytes_ = 0;
        uint64_t generation_ = 1;
        uint64_t buffer_generation_ = 1;
        uint64_t ple_ticket_epoch_ = 1;
        int consecutive_no_miss_layers_ = 0;

        std::vector<Qwen4ExpLayerCache> layerCaches_;
        Qwen4ExpPleState ple_state_;
        Qwen4ExpPleSnapshot suspended_ple_snapshot_;
        std::vector<StateSnapshot> snapshots_;
        // Allocated only by AILA_Q4E_GRAPH_GDN_STATE=1. One row per layer
        // keeps addresses stable for a future whole-token graph capture.
        Tensor gdn_conv_heads_dev_;
        std::vector<int> gdn_conv_heads_host_;
        bool graph_gdn_state_enabled_ = false;

        Tensor mropePosT_, mropePosH_, mropePosW_;
        int mropePromptLength_ = 0;
        int mropeTextPositionDelta_ = 0;
        std::vector<int> embeddingOverridePositions_;
        std::vector<sycl::ext::oneapi::bfloat16> embeddingOverrideValues_;
        int embeddingOverrideHiddenSize_ = 0;
        static constexpr int kL0DecodePlanWays = 2;
        std::array<std::array<std::unique_ptr<Qwen4ExpL0DecodePlan>, kL0DecodePlanWays>, 4> l0_decode_plans_;
        std::array<int, 4> l0_decode_plan_next_evict_{};
        // Follower stage sessions when this backend is a pipeline head (size == pp_peers_.size()).
        std::vector<std::unique_ptr<Session>> peer_sessions_;
    };

    using PipelineStageConfig = aila::pipeline::PipelineStageSpec;
    using StageWorker = aila::pipeline::StageWorker;

    void SetPipelineStageConfig(const PipelineStageConfig& cfg) { stage_cfg_ = cfg; }
    void SetSharedEmbedHost(const HostTensorView& view) noexcept { embed_host_ = view; }
    void SetPpTailHidden4Hook(std::function<void(int, int, bool)> hook) {
        pp_tail_hidden4_hook_ = std::move(hook);
    }
    const PipelineStageConfig& pipeline_stage_config() const noexcept { return stage_cfg_; }
    bool is_pipeline_head() const noexcept { return !pp_peers_.empty(); }
    aila::pipeline::StageChannel* PipelineChannel() noexcept { return pp_channel_.get(); }
    const aila::pipeline::StageChannel* PipelineChannel() const noexcept { return pp_channel_.get(); }
    Context& PipelineTailContext() { return *pp_peers_.back().ctx; }
    void SubmitPipelineTailTask(std::function<void()> fn) { pp_peers_.back().worker->Submit(std::move(fn)); }
    std::exception_ptr WaitPipelineTailTask() { return pp_peers_.back().worker->Wait(); }

    // IPipelineParallelCapability
    void ConfigurePipeline(const aila::pipeline::PipelineConfig& config) override {
        pp_config_override_ = config;
    }
    int PreferredLayerAlignment() const noexcept override { return 4; }
    bool IsPipelineEnabled() const noexcept override { return stage_cfg_.is_pipeline(); }
    const aila::pipeline::PipelineStageSpec& StageSpec() const noexcept override { return stage_cfg_; }
    const aila::pipeline::PipelinePlan* ActivePipelinePlan() const noexcept override {
        return pp_plan_.has_value() ? &(*pp_plan_) : nullptr;
    }
    bool SupportsPipelinePingPong() const noexcept override {
        return pp_peers_.size() == 1 && pp_channel_ != nullptr;
    }
    void ExecutePipelinePingPongStep(
        Context& headCtx,
        const std::vector<SpecDecodeRowInput>& stage0Rows,
        uint32_t stage0Slot,
        const std::vector<SpecDecodeRowInput>& tailRows,
        uint32_t tailSlot,
        int vocabSize,
        int* headTokenIdsDevice,
        std::vector<SpecDecodeRowOutput>& tailResults) override;
    void ForwardDecodeStage0(Context& ctx, const std::vector<Session*>& sessions,
                             const int* tokenIdsDevice, const int* hostTokenIds, uint32_t slot);
    Tensor& ForwardDecodeStageTail(const std::vector<Session*>& sessions, uint32_t slot,
                                   int* outL0ArgmaxRows = nullptr,
                                   std::array<aurex::ArgmaxMarginResult, 4>* outL0Argmax = nullptr);
    void ForwardVerifyStage0(Context& ctx, Session& session,
                             const int* tokenIdsDevice, const int* hostTokenIds,
                             int count, uint32_t slot,
                             const void* stageAuxSrcDev = nullptr, size_t stageAuxBytes = 0);
    Tensor& ForwardVerifyStageTail(Session& headSession, int count, uint32_t slot,
                                   void* tailAuxDstDev = nullptr, size_t tailAuxCap = 0,
                                   int* outL0ArgmaxRows = nullptr,
                                   std::array<aurex::ArgmaxMarginResult, 4>* outL0Argmax = nullptr);
    bool is_pipeline_stage() const noexcept { return stage_cfg_.is_pipeline(); }
    int pipeline_stage_count() const noexcept { return stage_cfg_.stage_count; }
    int stage_layer_begin() const noexcept {
        return stage_cfg_.eff_layer_begin(cfg_.num_hidden_layers);
    }
    int stage_layer_end() const noexcept {
        return stage_cfg_.eff_layer_end(cfg_.num_hidden_layers);
    }
    bool owns_layer(int layer_idx) const noexcept {
        return stage_cfg_.owns_layer(layer_idx, cfg_.num_hidden_layers);
    }

    Qwen4ExpBnb4Backend();
    ~Qwen4ExpBnb4Backend() override;

    bool load(Context& ctx, ModelWeights& weights, const ModelSpec& spec,
              int max_seq_len, std::string* error_message) override;
    bool apply_lora(Context& ctx, const aila::lora::LoraAdapter& adapter,
                    std::string* error_message = nullptr) override;
    Tensor& forward(Context& ctx, const int* token_ids_device, int seq_len) override;
    bool supports_interior_checkpoint(int count, int checkpoint_after) const override;
    Tensor& forward(Context& ctx, const int* token_ids_device, int seq_len,
                    const ForwardOptions& options) override;
    void reset() override;
    bool truncate_kv_cache(int new_len) override;
    int get_current_context_len() const override {
        return defaultSession_ ? defaultSession_->CurrentLength() : 0;
    }
    int max_seq_len() const override { return max_seq_len_; }
    int vocab_size() const override { return cfg_.vocab_size; }
    int hidden_size() const { return hidden_size_; }
    int num_hidden_layers() const { return cfg_.num_hidden_layers; }
    ModelFamily family() const override { return ModelFamily::Qwen4Exp; }
    uint64_t runtime_generation() const noexcept { return runtime_generation_; }
    uint64_t residency_generation() const noexcept {
        return adaptive_cache_.ResidencyGeneration();
    }
    uint64_t descriptor_generation() const noexcept {
        return adaptive_cache_.DescriptorGeneration();
    }
    uint64_t topology_generation() const noexcept { return topology_generation_; }
    int ResolvedKvResidentTokens() const noexcept {
        return resolved_kv_resident_tokens_;
    }
    void SetResolvedKvResidentTokens(int tokens) noexcept {
        resolved_kv_resident_tokens_ = tokens;
    }
    void SetRequestedResidentSessions(size_t count) noexcept {
        requested_resident_sessions_ = count > 1 ? count : 1;
    }
    void SetKvQuantInt8(bool enabled) noexcept {
        kv_quant_int8_override_ = enabled;
    }
    bool KvQuantInt8() const noexcept;
    size_t ReservedResidentSessions() const noexcept {
        return reserved_resident_sessions_;
    }
    void SetExecutionPolicy(const aila::ExecutionPolicy& policy) override {
        policy_ = policy;
        has_explicit_policy_ = true;
    }
    const aila::ExecutionPolicy& GetExecutionPolicy() const noexcept { return policy_; }

    // Capability accessors
    ISessionCapability* AsSessionCapability() noexcept override { return this; }
    const ISessionCapability* AsSessionCapability() const noexcept override { return this; }
    IBatchDecodeCapability* AsBatchDecodeCapability() noexcept override { return this; }
    const IBatchDecodeCapability* AsBatchDecodeCapability() const noexcept override { return this; }
    IResidencyCapability* AsResidencyCapability() noexcept override { return this; }
    const IResidencyCapability* AsResidencyCapability() const noexcept override { return this; }
    IVisionCapability* AsVisionCapability() noexcept override { return this; }
    const IVisionCapability* AsVisionCapability() const noexcept override { return this; }
    IAuxiliaryModelCapability* AsAuxiliaryModelCapability() noexcept override { return this; }
    const IAuxiliaryModelCapability* AsAuxiliaryModelCapability() const noexcept override { return this; }
    IPipelineParallelCapability* AsPipelineParallelCapability() noexcept override { return this; }
    const IPipelineParallelCapability* AsPipelineParallelCapability() const noexcept override { return this; }
    IStateSnapshotCapability* AsStateSnapshotCapability() noexcept override { return this; }
    const IStateSnapshotCapability* AsStateSnapshotCapability() const noexcept override { return this; }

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
    bool ConsumeLastSingleL0Argmax(int* outToken) override {
        return ConsumeLastL0Argmax(outToken);
    }
    bool UsesStrictGreedyCheck() const noexcept override { return true; }
    bool SupportsRecurrentPrefillSplit() const noexcept override { return true; }
    bool NeedsPreallocatedWorkspace() const noexcept override { return true; }
    bool SupportsWorkSummary() const noexcept override { return true; }
    void TrimDecodeRuntimeBuffers(Context& ctx) override;
    void OnSessionDestroy(uint64_t sessionId) noexcept override {
        InvalidateBatchL0PlansForSession(sessionId);
        UnregisterPeerSessionIds(sessionId);
    }
    void LogSessionBoundary(
        Context& ctx, const IBackendSession& session,
        const ISpeculativeSessionState* specState,
        const char* phase, int count, int prefillRemaining,
        int sampledToken) const override;

    // IBatchDecodeCapability
    bool SupportsDecodeBatch() const noexcept override { return true; }
    bool NeedsDeviceTokenIdsH2D() const noexcept override { return false; }
    Tensor& ForwardDecodeBatchSessions(
        Context& ctx, const std::vector<IBackendSession*>& sessions,
        const int* tokenIdsDevice, const int* hostTokenIds,
        bool skipLogitsD2DIfL0Argmax) override;
    bool ConsumeLastBatchArgmax(int expectedRows, int32_t* outTokens) override {
        return ConsumeLastL0ArgmaxRows(expectedRows, outTokens);
    }

    // IResidencyCapability
    void ConfigurePreLoadResidency(size_t maxSessions) override;
    void ConfigurePostLoadResidency(int maxSeqLen) override;
    void RegisterSessionHook(IResidencySessionHook* hook) override;
    void UnregisterSessionHook(IResidencySessionHook* hook, bool wasSuspended) override;
    void SuspendIdlePeersForNewSessionLocked() override;
    void EnsureResidentAndEvictIdlePeersLocked(
        Context& ctx, IResidencySessionHook* active, IBackendSession& session,
        bool& ioGpuSuspended, ISpeculativeCapability* specCap,
        ISpeculativeSessionState* specState) override;
    bool SuspendSession(Context& ctx, IBackendSession& session) override {
        return SuspendSession(ctx, static_cast<Session&>(session));
    }
    void ResumeSession(Context& ctx, IBackendSession& session) override {
        ResumeSession(ctx, static_cast<Session&>(session));
    }
    bool SupportsStateTransfer() const noexcept override { return !is_pipeline_stage(); }
    // IStateSnapshotCapability (single-GPU + multi-GPU PP logical layer-indexed)
    bool SupportsStateSnapshot() const noexcept override {
        return !layers_.empty() && (!is_pipeline_stage() || stage_cfg_.is_first_stage());
    }
    aila::state::StateTruncationMode StateSnapshotTruncationMode() const noexcept override {
        return aila::state::StateTruncationMode::Checkpoints;
    }
    StateSnapshotDescriptor DescribeStateSnapshot(const IBackendSession& session) const override;
    void ExportModelSections(Context& ctx, IBackendSession& session,
                             aila::state::StateEnvelopeBuilder& builder) override;
    int ImportModelSections(Context& ctx, IBackendSession& session,
                            const aila::state::StateEnvelopeReader& reader) override;
    size_t EstimateStateTransferBytes(const IBackendSession& session) const override {
        return EstimateStateTransferBytes(static_cast<const Session&>(session));
    }
    size_t ExportSessionState(Context& ctx, IBackendSession& session,
                              void* dst, size_t capacity) override {
        return ExportSessionState(ctx, static_cast<Session&>(session), dst, capacity);
    }
    void PatchExportedStateHeader(void* dst, size_t totalBytes,
                                  uint32_t extraFlags, uint64_t draftBytes) const override {
        PatchExportedStateHeaderStatic(dst, totalBytes, extraFlags, draftBytes);
    }
    void ImportSessionState(Context& ctx, IBackendSession& session,
                            const void* src, size_t size,
                            size_t* outBaseConsumed, uint32_t* outHeaderFlags,
                            uint64_t* outDraftBytes) override {
        ImportSessionState(ctx, static_cast<Session&>(session), src, size,
                           outBaseConsumed, outHeaderFlags, outDraftBytes);
    }

    // IVisionCapability
    bool LoadVisionBeforeBackendWeights() const noexcept override { return true; }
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
    bool PrefersLazyWeights(const ModelSpec& spec, bool hasLora) const noexcept override {
        (void)spec;
        (void)hasLora;
        return true;
    }
    bool IncludeVisualInLazyWeights(const ModelSpec& spec) const noexcept override;
    size_t ReleaseUnusedWeightShards(ModelWeights& weights, bool hasMtp) const override;
    void SetWarmupMode(bool entering) noexcept override {
        SetColdEpochEnabled(!entering);
    }
    void WarmupPrefillKernels(Context& ctx) override;
    int DefaultWarmupPrefillRows() const noexcept override { return 16; }
    bool UsesExtendedSharedWarmup() const noexcept override { return true; }
    bool ShouldSkipSharedWarmup() const noexcept override {
        return !aila::env::read_string("AILA_Q4E_HOTSET_EXPORT", "").empty();
    }
    int DefaultPrefillChunkSize(const ModelSpec& spec) const noexcept override {
        (void)spec;
        return 8192;
    }
    bool PrefersHostTokenIds() const noexcept override { return true; }
    bool SupportsTokenwisePrefillDebug() const noexcept override { return true; }
    bool ForceDecodeChunkSizeOne() const noexcept override { return true; }
    bool SupportsRecurrentPrefillAnchor() const noexcept override { return true; }
    bool SupportsOpenThinkPrefixRestore() const noexcept override { return true; }
    const char* FamilyLogTag(bool denseWeights) const noexcept override {
        (void)denseWeights;
        return "qwen4_exp";
    }

    void CommitStreamedIndexerTail(Context& ctx, Session& session, int prevLen, int committedLen);

    std::unique_ptr<Session> CreateSession(Context& ctx, std::size_t maxSnapshots = 4);
    Tensor& ForwardDecodeBatch(Context& ctx, const std::vector<Session*>& sessions,
                               const int* tokenIdsDevice,
                               const int* hostTokenIds = nullptr,
                               bool skipLogitsD2DIfL0Argmax = false);
    Tensor& Forward(Context& ctx, Session& session,
                    const int* tokenIdsDevice, int count,
                    const ForwardOptions& options = {});
    Tensor& ForwardLegacyLogits(Context& ctx, Session& session,
                                const int* tokenIdsDevice, int count);
    void Reset(Session& session);
    void InvalidateBatchL0PlansForSession(uint64_t session_id) noexcept;
    int Truncate(Session& session, int newLength);
    bool SuspendSession(Context& ctx, Session& session);
    void ResumeSession(Context& ctx, Session& session);
    static constexpr uint32_t kPdFlagHasMtpDraft     = 1u << 0;
    static constexpr uint32_t kPdFlagHasDFlash2Draft = 1u << 1;

    static void PatchExportedStateHeaderStatic(void* dst, size_t totalBytes, uint32_t extraFlags, uint64_t draftBytes);
    Session& DefaultSessionForSpeculative(Context& ctx) { return DefaultSession(ctx); }
    size_t EstimateStateTransferBytes(const Session& session) const;
    size_t ExportSessionState(Context& ctx, Session& session, void* dst, size_t capacity);
    void ImportSessionState(Context& ctx, Session& session, const void* src, size_t size,
                            size_t* outBaseBytesConsumed = nullptr,
                            uint32_t* outHeaderFlags = nullptr,
                            uint64_t* outDraftBytes = nullptr);
    void PrepareDecodeVerification(Context& ctx);
    void EnsureStageHidden4Capacity(Context& ctx, int count);
    void* StageHidden4Data() noexcept { return buf_.hidden4.valid() ? buf_.hidden4.data() : nullptr; }
    size_t StageHidden4Bytes(int count) const noexcept {
        return static_cast<size_t>(std::max(0, count)) * 4u * static_cast<size_t>(hidden_size_) * sizeof(sycl::ext::oneapi::bfloat16);
    }
    Tensor& ForwardFollowerStage(Context& ctx, Session& session, int count, bool lastTokenOnly,
                                 const ForwardOptions& options);
    Tensor& ForwardDecodeBatchFollowerStage(Context& ctx, const std::vector<Session*>& sessions);
    bool TryForwardL0DecodeStage(Context& ctx, Session& session, const int* tokenIdsDevice,
                                 const ForwardOptions& options, int count);
    bool TryForwardL0BatchDecodeStage(Context& ctx, const std::vector<Session*>& sessions,
                                      const int* tokenIdsDevice, const int* hostTokenIds,
                                      bool skipLogitsD2DIfL0Argmax = false);
    bool ConsumeLastL0Argmax(int* outToken) {
        if (last_l0_argmax_rows_ == 1) {
            const auto& lr = last_l0_argmax_[0];
            last_l0_argmax_rows_ = 0;
            if (lr.nonfinite || lr.index < 0 || lr.index >= cfg_.vocab_size) {
                throw std::runtime_error("Qwen4Exp returned nonfinite or invalid L0 greedy logits");
            }
            if (outToken) *outToken = static_cast<int>(lr.index);
            return true;
        }
        return false;
    }
    bool ConsumeLastL0ArgmaxRows(int expectedRows, int32_t* outTokens) {
        if (last_l0_argmax_rows_ == expectedRows && expectedRows >= 1 && expectedRows <= 4) {
            for (int r = 0; r < expectedRows; ++r) {
                const auto& lr = last_l0_argmax_[static_cast<size_t>(r)];
                if (lr.nonfinite || lr.index < 0 || lr.index >= cfg_.vocab_size) {
                    last_l0_argmax_rows_ = 0;
                    throw std::runtime_error("Qwen4Exp returned nonfinite or invalid L0 greedy logits");
                }
                if (outTokens) outTokens[r] = static_cast<int32_t>(lr.index);
            }
            last_l0_argmax_rows_ = 0;
            return true;
        }
        return false;
    }

    void init_for_testing(Context& ctx, int num_layers = 4, int max_seq_len = 64) {
        context_ = &ctx;
        max_seq_len_ = max_seq_len;
        layers_.resize(num_layers);
        for (int i = 0; i < num_layers; ++i) {
            layers_[i].is_linear = ((i + 1) % 4 != 0);
        }
        ConfigureSlotManager();
    }
    void capture_snapshot_for_testing(Context& ctx, Session& session, int nextLength, int count = 1,
                                      bool force = false) {
        CaptureSnapshot(ctx, session, nextLength, count, force);
        session.currentLength_ = nextLength;
    }
    void ensure_runtime_buffers_for_testing(Context& ctx, int seq_len) {
        ensure_runtime_buffers(ctx, seq_len);
    }
    const Qwen4ExpBuffers& buf_for_testing() const { return buf_; }
    int qsa_query_tile() const { return qsa_query_tile_; }

    bool supports_vision_embedding_override() const override { return true; }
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
    void set_embedding_overrides(const std::vector<int>& positions,
                                 const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
                                 int hidden_size) override;
    void clear_embedding_overrides() override;
    void set_mrope_positions(Context& ctx, const std::vector<int>& pos_t,
                             const std::vector<int>& pos_h,
                             const std::vector<int>& pos_w,
                             int text_pos_delta) override;
    void clear_mrope_positions() override;

    void set_prefill_xmx(bool enabled) {
        ++topology_generation_;
        for (auto& layer : layers_) {
            if (layer.is_linear) {
                layer.linear_o_proj.SetAllowDenseXmx(enabled);
                layer.linear_all_proj.SetAllowDenseXmx(enabled);
            } else {
                layer.o_proj.SetAllowDenseXmx(enabled);
                layer.qkv_proj.SetAllowDenseXmx(enabled);
            }
            layer.shared_gate_up_proj.SetAllowDenseXmx(enabled);
            layer.shared_down_proj.SetAllowDenseXmx(enabled);
        }
        ple_.key_proj().SetAllowDenseXmx(enabled);
        ple_.value_proj().SetAllowDenseXmx(enabled);
    }

    void set_direct_prefill_io(bool enabled) {
        ++topology_generation_;
        for (auto& layer : layers_) {
            if (layer.is_linear) {
                layer.linear_o_proj.SetDirectPrefillIo(enabled);
                layer.linear_all_proj.SetDirectPrefillIo(enabled);
            } else {
                layer.o_proj.SetDirectPrefillIo(enabled);
                layer.qkv_proj.SetDirectPrefillIo(enabled);
            }
            layer.shared_gate_up_proj.SetDirectPrefillIo(enabled);
            layer.shared_down_proj.SetDirectPrefillIo(enabled);
        }
        ple_.key_proj().SetDirectPrefillIo(enabled);
        ple_.value_proj().SetDirectPrefillIo(enabled);
    }

    const aila::HeteroExecutionStats& hetero_stats() const { return expert_executor_.stats(); }
    bool LmHeadQ8Enabled() const { return lmHeadQ8Enabled_; }
    uint64_t LmHeadQ8ForwardCount() const { return lmHeadQ8ForwardCount_; }
    uint64_t LmHeadQ8RowCount() const { return lmHeadQ8RowCount_; }
    // Single LM-head entry point shared by the target forward, the MTP draft and
    // the 2..4-row verification window. The returned event covers the submitted
    // head arithmetic; it is empty when the head ran as n single-row GEMVs.
    sycl::event ForwardLmHead(Context& ctx, Tensor& input, Tensor& output, int rows);
    aila::Qwen4ExpExpertExecutor& expert_executor() { return expert_executor_; }
    void SetColdEpochEnabled(bool enabled) { cold_epoch_enabled_=enabled; }
    // Cold acceptance reference only. Drain GPU/CPU work and stop forwards
    // before changing this hook; it is false throughout normal runtime use.
    void SetDecodeHcReferenceForTest(bool enabled) { decodeHcReferenceForTest_ = enabled; }
    // Forces original resident and attention GPU projection arithmetic. Drain
    // work before toggling this hook; normal execution leaves it false.
    void SetGpuNf4Q8ReferenceForTest(bool enabled) { gpuNf4Q8ReferenceForTest_ = enabled; }
    uint64_t GdnHistoryFusionCount() const { return gdnHistoryFusionCount_; }
    // Actual submitted projections, ordered linear_all, linear_o, full_qkv, full_o.
    const std::array<uint64_t, 4>& AttentionNf4Q8ProjectionCounts() const { return attentionNf4Q8ProjectionCounts_; }
    uint64_t AttentionNf4Q8ProjectionCount() const {
        return attentionNf4Q8ProjectionCounts_[0] + attentionNf4Q8ProjectionCounts_[1] +
            attentionNf4Q8ProjectionCounts_[2] + attentionNf4Q8ProjectionCounts_[3];
    }

    const aila::Qwen4ExpHostArena& host_arena() const noexcept { return host_arena_; }
    aila::Qwen4ExpHostArena& host_arena() noexcept { return host_arena_; }
    const aila::Qwen4ExpAdaptiveCache& adaptive_cache() const noexcept { return adaptive_cache_; }
    aila::Qwen4ExpAdaptiveCache& adaptive_cache() noexcept { return adaptive_cache_; }
    bool HasResidentEmbedding() const noexcept { return (embed_host_.valid() || embed_mlx_host_.valid()) && resident_embedding_ != nullptr; }
    bool HasResidentPleShards() const noexcept { return ple_.has_resident_host_shards(); }
    bool IsMlxAffine() const noexcept { return is_mlx_; }
    const std::string& WeightPrefix() const noexcept { return weight_prefix_; }

private:
    bool decodeHcReferenceForTest_ = false;
    bool gpuNf4Q8ReferenceForTest_ = false;
    bool attentionNf4Q8Enabled_ = false;
    uint64_t gdnHistoryFusionCount_ = 0;
    bool attentionNf4Q8Logged_ = false;
    std::array<uint64_t, 4> attentionNf4Q8ProjectionCounts_{};
    bool moeFrontFusedGpu_ = false;
    bool moeFrontFusedLogged_ = false;
    bool verify_x_already_staged_ = false;
    // One forward owns this ticket. y/inject remain in their existing buffers
    // until the next HC norm consumes them on the in-order compute queue.
    struct DecodePendingMlpResidual {
        Context& ctx;
        sycl::ext::oneapi::bfloat16* hidden;
        const sycl::ext::oneapi::bfloat16* y;
        const float* inject;
        int hiddenSize;
        int rows = 1;
        bool plusOne = true;
        bool pending = false;
        uint64_t deferred = 0;
        uint64_t consumedNorm = 0;
        uint64_t materialized = 0;
        DecodePendingMlpResidual(Context& context, sycl::ext::oneapi::bfloat16* hiddenPtr,
            const sycl::ext::oneapi::bfloat16* yPtr, const float* injectPtr, int dim,
            int rowCount = 1, bool normPlusOne = true)
            : ctx(context), hidden(hiddenPtr), y(yPtr), inject(injectPtr), hiddenSize(dim),
              rows(rowCount), plusOne(normPlusOne) {}
        DecodePendingMlpResidual(const DecodePendingMlpResidual&) = delete;
        DecodePendingMlpResidual& operator=(const DecodePendingMlpResidual&) = delete;
        ~DecodePendingMlpResidual() noexcept;
        void Defer();
        void Materialize();
        void ConsumeNorm(const float* normWeight, float eps,
            sycl::ext::oneapi::bfloat16* normalized);
        // Marks a deferred MLP residual as consumed by a fused inject-add+norm
        // submission (e.g. aurex::hc_inject_add_grouped_rms_norm_bf16) so no
        // norm is re-submitted on unwind. Mirrors ConsumeNorm's clear-after-submit.
        void MarkConsumed();
    };
    Tensor& ForwardImpl(Context& ctx, Session& session,
                        const int* tokenIdsDevice, int count, bool lastTokenOnly,
                        const ForwardOptions& options, bool run_pp_relay = true);
    Tensor& ForwardPrefillPipelined(Context& ctx, Session& session,
                                    const int* tokenIdsDevice, int count,
                                    const ForwardOptions& options, int micro_chunk);
    sycl::event RunCompactExpertDown(Context& ctx, int first, int acts,
        int pairs, int quads, const sycl::event& ready);
    void RunAttentionLayerTile(Context& ctx, Session& session, int layer,
        Tensor& input, Tensor& output, int count, int startPos,
        StateSnapshot* interior, int checkpointAfter, bool allowQ8 = false);
    void RunAttentionWindow(Context& ctx, Session& session, int layer, int count,
        int startPos, StateSnapshot* interior, int checkpointAfter, bool allowQ8 = false);
    // Same tiling as RunAttentionWindow, but input/output rows start at
    // row_offset in buf_.x / buf_.y. Layer-major runs chunk 0 and chunk 1 as
    // two independent 4096-row attention windows inside one layer pass.
    void RunAttentionWindowAt(Context& ctx, Session& session, int layer, int count,
        int startPos, int row_offset, bool allowQ8 = false);
    void PrepareKvStagingBuffers(Context& ctx, int stageLen, bool int8Kv,
        bool sparsePrefill, Tensor& stageK, Tensor& stageV,
        Tensor& stageKScale, Tensor& stageVScale);
    Session& DefaultSession(Context& ctx);
    void ValidateSession(const Session& session) const;
    void CaptureSnapshot(Context& ctx, Session& session, int nextLength,
                         int tokenCount, bool force = false);
    StateSnapshot& ReserveSnapshot(Session& session, int nextLength);
    void ValidateGdnHeadPath(const Session& session, int count) const;
    bool PleTicketEpochMatches(const Session& session, const PleTicket& ticket) const noexcept;
    static bool GdnDeviceHeadReadable(const Qwen4ExpLayerCache& cache) noexcept;
    void SynchronizeGdnDeviceHeadsToHost(Context& ctx, Session& session);
    void PublishGdnHostHeadsToDevice(Context& ctx, Session& session);
    void PrepareGdnGraphState(Context& ctx, Session& session);
    void MarkGdnGraphStateDirty(Session& session);
    bool CanCaptureInteriorCheckpoint(const Session& session, int count, int checkpointAfter) const;
    friend struct Qwen4ExpGenerationTestAccess;
    friend struct Qwen4ExpMtpProbe;
    friend class Qwen4ExpMtpDraft;
    friend class Qwen4ExpMtpRuntime;
    friend class aila::DFlash2Runtime;

    struct DFlash2CaptureHook {
        const std::vector<int>* capture_layer_indices = nullptr;
        bf16* aux_hidden_concat_dev = nullptr;
        int aux_max_rows = 0;
        int aux_row_offset = 0;
        bf16* linear_inputs_dev = nullptr;
        int linear_inputs_stride = 0;
        // True when the caller (DFlash2Runtime) captures and restores indexer_k[0..2] tail
        // on rollback for this stage even if this stage owns 0 DFlash2 tap layers.
        bool indexer_tail_rollback_safe = false;
    };
    DFlash2CaptureHook dflash2_capture_{};
    friend class InferenceEngine;
    void ensure_runtime_buffers(Context& ctx, int seq_len);
    void free_pinned_host_buffers();
    sycl::event RunGroupedExperts(Context& ctx, int layer, int count,
        int firstUnique, int numUnique, int& actStart, int& tileStart,
        int minRows, const sycl::event& ready,
        int route_base = 0, int token_base = 0, const int* use_counts = nullptr,
        const sycl::ext::oneapi::bfloat16* x_base = nullptr,
        sycl::ext::oneapi::bfloat16* moe_h_base = nullptr,
        float* down_acc_base = nullptr,
        std::optional<sycl::event>* staging_consumer_out = nullptr);
    // R1 expert-XMX consumer (AILA_Q4E_PREFILL_EXPERT_XMX=1): usage-sorted
    // chunks of <=16 experts, dequantize-once bf16 weights, oneDNN batched
    // GEMMs. Replaces the ALU bucketing consumer for this segment only.
    sycl::event RunGroupedExpertsXmx(Context& ctx, int layer, int count,
        int firstUnique, int numUnique, int& actStart, const sycl::event& ready,
        std::optional<sycl::event>* staging_consumer_out = nullptr);
    // Writes count embedding rows into buf_.x, from VRAM or gathered from the host mmap,
    // applying any vision embedding overrides falling in [start_pos, start_pos + count).
    void GatherEmbedRowsToPinned(int count) const;
    void EmbedTokens(
        Context& ctx, const int* tokenIdsDevice, int count,
        const int* tokenIdsHost = nullptr,
        const Session* session = nullptr,
        int start_pos = 0);
    // bf16 Linear with raw [out, in] weight: native GEMV for one row, oneDNN otherwise.
    void DenseLinear(Context& ctx, Linear& linear, Tensor* raw_weight,
                     Tensor& input, Tensor& output, int count, int out_features, int in_features);
    // grouped norm -> low-rank mix -> x = mean_s(mix * N); optionally inject = 2*sigmoid(W N / 4).
    // Returns the x-writing (up-mix) submission event when this path produces
    // one so the caller can order the activation D2H behind it without a
    // compute-queue barrier. Only the count==1 fused decode branch reports it;
    // all other shapes return nullopt (callers keep their old behavior).
    std::optional<sycl::event> RunHyperConnection(Context& ctx, Qwen4ExpHyperConnectionLayer& hc,
                                                  int count, bool with_inject);
    // P1: Fused residual add + grouped norm across attention -> MLP boundary
    std::optional<sycl::event> RunHyperConnectionCombined(
        Context& ctx, Qwen4ExpHyperConnectionLayer& hc, int count, bool with_inject,
        const sycl::ext::oneapi::bfloat16* pending_y, const float* pending_inj,
        DecodePendingMlpResidual* pending_mlp = nullptr);

    ModelSpec spec_;
    Qwen4ExpTextConfig cfg_;
    bool is_mlx_ = false;
    std::string weight_prefix_ = "model.language_model.";
    // P3: opt-in routing collector for offline hotset profile export
    // (AILA_Q4E_HOTSET_EXPORT). Populated on the adaptive pipeline and written
    // as a full 24576-key profile at teardown.
    Qwen4ExpHotsetPolicy export_policy_;
    bool export_enabled_ = false;
    std::string export_path_;
    std::string export_identity_;
    int hidden_size_ = 2560;
    int max_seq_len_ = 2048;
    int full_q_heads_ = 24, full_kv_heads_ = 2, full_head_dim_ = 256;
    int full_q_dim_ = 6144, full_kv_dim_ = 512, full_q_proj_dim_ = 12288, full_fused_qkv_dim_ = 13312;
    int linear_q_heads_ = 16, linear_kv_heads_ = 48, linear_head_dim_ = 128;
    int linear_q_dim_ = 2048, linear_kv_dim_ = 6144, linear_qkv_dim_ = 10240;
    int linear_z_dim_ = 6144, linear_all_dim_ = 16480;
    // Borrowed MTP window scratch: [layers,4,linear_all_dim]. The runtime or
    // diagnostic caller owns it through verification and prefix replay.
    bf16* verification_linear_inputs_for_test_ = nullptr;
    bf16* verification_router_inputs_for_test_ = nullptr;
    // Opt-in alignment probe (B4-2). When set together with
    // verification_stage_rows_for_test_ > 0, decode_verification forwards with
    // count <= rows copy the per-layer attention output (post o_proj, pre
    // MLP-HC) and per-layer router input (post MLP-HC, pre MoE) for every row
    // into caller-owned [layers, rows, hidden] bf16 buffers. These copies ride
    // the in-order queue and never change arithmetic.
    bf16* verification_attn_out_for_test_ = nullptr;
    bf16* verification_router_x_for_test_ = nullptr;
    bf16* verification_hidden_in_for_test_ = nullptr;
    bf16* verification_attn_in_for_test_ = nullptr;   // HC output = attention module input, [layers, rows, hidden]
    bf16* verification_attn_raw_for_test_ = nullptr;  // attention module raw output (pre o_proj), [layers, rows, 6144]
    int verification_stage_rows_for_test_ = 0;
    // Opt-in alignment (AILA_Q4E_VERIFY_SMALL_ROWS): while a 2..4 row
    // decode_verification forward runs, route the attention/shared projections,
    // the hyper-connections, PLE and the LM head through the single-row decode
    // kernels so the window matches sequential B1 decode. Default false keeps
    // the legacy multi-row GEMM schedule byte-for-byte unchanged.
    bool verify_rows_alignment_ = false;
    // AILA_Q4E_VERIFY_DECODE_KERNELS: same 2..4 row window, but only the
    // projection kernels move to ForwardDecodeRows / the fused two-launch
    // hyper-connection. The LM head keeps its single-launch multi-row kernel
    // and the per-row verify shapes stay off, so it costs less than
    // verify_rows_alignment_ while still matching B1 projection arithmetic.
    bool verify_decode_kernels_ = false;
    std::optional<sycl::kernel_bundle<sycl::bundle_state::executable>> verification_attention_pair_bundle_;
    bool component_profile_active_for_test_ = false;
    std::array<double, 5> component_profile_ms_for_test_{};
    int qsa_query_tile_ = 64;
    int resolved_kv_resident_tokens_ = 0;
    size_t requested_resident_sessions_ = 1;
    size_t reserved_resident_sessions_ = 1;

    Context* context_ = nullptr;
    std::shared_ptr<const SessionOwner> sessionOwner_;
    std::shared_ptr<aila::memory::BatchSlotManager> slot_manager_;
    std::unique_ptr<Session> defaultSession_;
    void ConfigureSlotManager();
    aila::memory::KvSlotBinding MakeSessionSlotBinding(const Session& session) const noexcept;
    void SyncSessionSlot(const Session& session) noexcept;
    void RegisterPeerSessionIds(uint64_t head_session_id, std::vector<uint64_t> peer_ids);
    void UnregisterPeerSessionIds(uint64_t head_session_id) noexcept;
    void BuildLoraRegistry(aila::lora::LoraTargetRegistry& reg);
    void InvalidateAllLoraPlans() noexcept;
    void ClearLoraLocal() noexcept;
    mutable std::mutex peer_session_ids_mu_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> peer_session_ids_;

    std::vector<Qwen4ExpLayer> layers_;
    Qwen4ExpHyperConnectionLayer mixer_;
    Qwen4ExpPle ple_;
    PleTicket ple_ticket_;
    PleTicket ple_next_ticket_;
    Tensor pd_pinned_staging_;
    aila::Qwen4ExpExpertExecutor expert_executor_;
    aila::Qwen4ExpHostArena host_arena_;
    aila::Qwen4ExpAdaptiveCache adaptive_cache_;
    std::unique_ptr<sycl::queue> copy_q_;
    int ping_pong_index_ = 0;
    void* resident_embedding_ = nullptr;
    bool resident_embedding_large_pages_ = false;
    std::vector<ops::MoeExpertSlotDev> adaptive_prefill_slots_;
    sycl::event RunAdaptivePrefill(Context& ctx,int layer,bool fuse_shared,int count);
    int resident_decode_mode_ = 0; // 0 legacy, 1 host Ready binding, 2 GPU resident selection
    // Token-scoped Bresenham credit for the opt-in adaptive cold split.
    int cold_split_credit_ = 0;
    int cold_split_num_ = 0;
    bool direct_arena_stage_ = false;
    bool cold_split_this_forward_ = false;
    bool deferred_cpu_join_pending_ = false;
    sycl::event deferred_cpu_merge_event_{};
    bool defer_adaptive_swap_to_caller_ = false;
    bool pending_adaptive_swap_ = false;
    int pending_adaptive_max_swaps_ = 0;
    void RunPendingAdaptiveSwap(Context& ctx);
    int cold_mode_ = 0; // 0 dynamic, 1 frozen + GPU cold, 2 frozen + bounded CPU cold
    bool resident_prefill_ = false;
    bool cold_epoch_enabled_ = true; // disabled explicitly during synthetic engine warmup
    std::optional<bool> kv_quant_int8_override_;
    aila::ExecutionPolicy policy_{};
    bool has_explicit_policy_ = false;
    std::unique_ptr<aila::vision::IVisionEncoder> vision_encoder_;
    int vision_image_token_id_ = -1;
    std::vector<IResidencySessionHook*> residency_hooks_;
    size_t residency_resident_count_ = 0;
    size_t residency_max_resident_ = 1;
    bool residency_idle_offload_enabled_ = false;
    Tensor resident_down_, resident_weights_, resident_route_ids_, resident_selected_;
    // Opt-in adaptive multi-row verification scratch: device [4*top_k, hidden]
    // rank rows and [4*top_k] routed weights. Allocated only by
    // PrepareDecodeVerification, so ordinary decode never grows device memory.
    Tensor verify_down_, verify_weights_;
    int* resident_selected_host_ = nullptr;
    void* resident_probe_data_ = nullptr;
    void (*resident_probe_)(void*,Qwen4ExpBnb4Backend&,int) = nullptr;
    sycl::event RunResidentDecode(Context& ctx, int layer, bool fuse_shared, int count,
                                  bool verify_rows = false);
    bool BuildL0DecodePlan(Context& ctx, Session& session, int rows = 1, bool sparse_phase = false, int plan_way = 0);
    bool TryForwardL0Decode(Context& ctx, Session& session, const int* tokenIdsDevice,
                            const ForwardOptions& options, int count = 1);
    std::unique_ptr<Qwen4ExpL0DecodePlan> BuildL0BatchDecodePlan(
        Context& ctx, const std::vector<Session*>& sessions,
        uint32_t sparse_mask);
    bool TryForwardL0BatchDecode(Context& ctx, const std::vector<Session*>& sessions,
                                 const int* tokenIdsDevice, const int* hostTokenIds);
    static constexpr size_t kMaxBatchL0Plans = 8;
    aila::memory::BatchPlanCache<Qwen4ExpL0DecodePlan, kMaxBatchL0Plans> batch_l0_plan_cache_;
    Tensor batchLogits_;

    bool last_forward_was_l0_ = false;
    int consecutive_b1_decode_steps_ = 0;
    int last_l0_argmax_rows_ = 0;
    std::array<aurex::ArgmaxMarginResult, 4> last_l0_argmax_{};
    bool mtp_sycl_idle_for_l0_ = false;

    // Pipeline Parallelism (PP) stage configuration & head-stage peer orchestration.
    // Declaration order guarantees destruction: pp_tail_sampled_id_ -> pp_channel_ -> pp_peers_ (worker -> backend -> weights -> ctx).
    PipelineStageConfig stage_cfg_{};
    std::optional<aila::pipeline::PipelineConfig> pp_config_override_;
    std::optional<aila::pipeline::PipelinePlan> pp_plan_;
    struct PeerStage {
        std::unique_ptr<Context> ctx;
        ModelWeights weights;
        std::unique_ptr<Qwen4ExpBnb4Backend> backend;
        std::unique_ptr<StageWorker> worker;
        int device_index = 0;
    };
    std::vector<PeerStage> pp_peers_;
    std::unique_ptr<aila::pipeline::StageChannel> pp_channel_;
    Tensor pp_tail_sampled_id_;
    std::function<void(int, int, bool)> pp_tail_hidden4_hook_;

    Tensor* embed_weight_ = nullptr; // resident copy, only when AILA_Q4E_HOST_EMBED=0
    // Otherwise rows are gathered from the mmap per forward: decode needs one 5 KB row, and the
    // 1.3 GB table left in VRAM would displace ~460 expert slots.
    HostTensorView embed_host_{};
    struct MlxHostEmbedTable {
        const uint32_t* weight = nullptr; // [vocab, hidden / 8]
        const bf16* scales = nullptr;     // [vocab, hidden / 64]
        const bf16* biases = nullptr;     // [vocab, hidden / 64]
        int64_t vocab = 0;
        size_t total_bytes = 0;
        bool valid() const noexcept { return weight != nullptr && scales != nullptr && biases != nullptr && vocab > 0; }
    } embed_mlx_host_{};
    int* embed_host_ids_ = nullptr;      // pinned [runtime_seq_capacity_]
    uint8_t* embed_host_rows_ = nullptr; // pinned [runtime_seq_capacity_, hidden] bf16
    // Async H2D that reads embed_host_ids_ / embed_host_rows_. Their pinned
    // blocks may only be rewritten after it retires, so a host-id forward
    // waits on this event instead of draining the queue with a d2h readback.
    sycl::event embed_h2d_event_{};
    Tensor lm_head_weight_transposed_;
    Linear lm_head_;
    Tensor lm_head_q8_weight_;
    Tensor lm_head_q8_scale_;
    bool lmHeadQ8Enabled_ = false;
    Tensor lm_head_nf4_weight_;
    Tensor lm_head_nf4_absmax_;
    bool lmHeadNf4Enabled_ = false;
    MlxAffineLinear lm_head_mlx_;
    bool lmHeadMlxEnabled_ = false;
    uint64_t lmHeadQ8ForwardCount_ = 0, lmHeadQ8RowCount_ = 0;
    Tensor lastTokenLogits_;
    Tensor unusedLogits_; // Invalid output for forwards that only advance cached state.

    Qwen4ExpBuffers buf_;
    ops::GdnChunkScratch gdn_chunk_scratch_;
    int gdn_chunk_mode_ = 0; // 0 recurrence, 1 FP32 chunk control, 2 BF16 XMX products
    uint64_t gdn_chunk_calls_ = 0;
    // Pinned host [runtime_seq_capacity_, top_k] router outputs written directly by the top-k kernel.
    int* router_host_ids_ = nullptr;
    float* router_host_weights_ = nullptr;
    // Per-layer pinned host descriptors for Aurex ESIMD Nested256 MoE decode (48 layers x 2 banks hot/cold).
    aurex::MoeNf4NestedSlotDesc* esimd_moe_slots_host_ = nullptr;
    int* esimd_moe_ranks_host_ = nullptr;
    int* esimd_moe_tokens_host_ = nullptr;
    int* esimd_moe_r2r_host_ = nullptr;
    float* esimd_moe_weights_host_ = nullptr;
    // S1 Batched prefill MoE weights (device buffer).
    float* batch_weights_dev_ = nullptr;

    // Phase S4, W4 & G3: Expert-major prefill bucket sort and mapping tables (host pinned and device mirrors).
    int* expert_offsets_host_ = nullptr;
    int* expert_counts_host_ = nullptr;
    int* expert_curr_pos_host_ = nullptr;
    int* expert_eight_pos_host_ = nullptr;
    int* expert_quad_pos_host_ = nullptr;
    int* expert_pair_pos_host_ = nullptr;
    int* expert_single_pos_host_ = nullptr;
    int* expert_map_token_host_ = nullptr;
    int* expert_map_rank_host_ = nullptr;
    ops::MoeExpertSlotDev* expert_map_slot_host_ = nullptr;
    int* expert_map_token_dev_ = nullptr;
    int* expert_map_rank_dev_ = nullptr;
    ops::MoeExpertSlotDev* expert_map_slot_dev_ = nullptr;
    ops::MoeExpertTile* expert_tiles_host_ = nullptr;
    Tensor expert_tiles_dev_;
    bool grouped_xmx_supported_ = false;
    int grouped_xmx_min_rows_override_ = -1; // test harness only; -1 uses cached environment
    // R1 expert-XMX path. The plan staging holds the per-chunk bases/tokens/
    // ranks/slots; the ops scratch owns the bf16 weight banks and oneDNN
    // primitives and is allocated only when the flag is on.
    struct XmxPlanMember { int expert = 0; int offset = 0; int rows = 0; };
    std::vector<XmxPlanMember> xmx_members_;
    std::vector<unsigned char> xmx_plan_host_[2];
    unsigned char* xmx_plan_pinned_[2] = {nullptr, nullptr};
    unsigned char* xmx_plan_dev_[2] = {nullptr, nullptr};
    int xmx_plan_bytes_ = 0;
    int xmx_plan_cursor_ = 0;
    std::optional<sycl::event> xmx_plan_copy_ev_[2];
    bool xmx_route_bucketed_ = false;
    int xmx_tokens_off_ = 0;
    int xmx_ranks_off_ = 0;
    int xmx_slots_off_ = 0;
    int xmx_bank_ = 0;
    bool prefill_expert_xmx_ = false;
    ops::MoeExpertXmxScratch xmx_scratch_{};
    // Test-only override permits paired scheduling trials in one loaded model.
    int small_rows_resident_split_override_ = -1;
    bool expert_histogram_enabled_ = false;
    // Buckets 1,2,3-4,5-8,9-16,>16: requests, activations, resident hits, misses.
    std::array<std::array<uint64_t, 4>, 6> expert_histogram_{};
    uint64_t grouped_xmx_tiles_ = 0, grouped_xmx_acts_ = 0;
    // Optional bounded real-input acceptance hook; null in normal inference.
    void (*grouped_expert_probe_)(Qwen4ExpBnb4Backend&, int, int, int, int, int,
                                  const sycl::event&) = nullptr;
    // Test-only real-input/replacement seam. The returned event must cover all
    // extra slot readers before cache eviction; null for normal inference.
    void* expert_quality_probe_data_ = nullptr;
    sycl::event (*expert_quality_probe_)(void*, Qwen4ExpBnb4Backend&, int, int,
                                        int, int, const sycl::event&) = nullptr;

    // Prefill batched expert acquire scratch (expert -> slot / token uses for the current layer).
    std::vector<int> prefill_expert_slot_;
    std::vector<int> prefill_expert_uses_;
    std::vector<int> prefill_unique_;
    std::vector<int> prefill_unique_slots_;

    // Prefill speculative next-layer prefetch scratch.
    std::vector<int> prefill_pred_unique_;
    std::vector<int> prefill_pred_uses_;
    std::vector<int> sort_scratch_;

    // AILA_Q4E_PREDICT_STATS diagnostic counters (no buffers are owned here).
    uint64_t pred_total_ = 0, pred_overlap_ = 0, pred_miss_total_ = 0, pred_miss_hit_ = 0;
    ProjectionScratch linear_scratch_;
    int runtime_seq_capacity_ = 0;
    uint64_t runtime_generation_ = 0;
    uint64_t topology_generation_ = 0;
    int moe_compact_tile_ = 0; // bounded activation rows, separate from router window
    int prefill_attention_tile_ = 0; // opt-in; independent of the routing window
};
