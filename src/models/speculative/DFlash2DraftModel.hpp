#pragma once

#include "models/DecodeWindowTypes.hpp"

#include "DFlash2Config.hpp"
#include "SuffixDrafter.hpp"
#include "core/Context.hpp"
#include "core/Tensor.hpp"
#include "ops/Ops.hpp"
#include "utils/SafeTensors.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <random>
#include <vector>

namespace ops { struct DFlash2DraftTree; }

namespace aila::muse { class W4A8Scratch; }

namespace aila {

enum class DFlash2QuantMode {
    BF16 = 0,              // Q0: all weights BF16 (baseline)
    NF4Backbone = 1,       // Q1: 5-layer q/k/v/o/gate/up/down NF4 (gs=64, F32 absmax); fc/conv/selector BF16
    NF4BackboneFc = 2,     // Q2: Q1 + feature projection fc NF4; conv/selector BF16
    NF4AllLinear = 3,      // Q3: Q2 + conv kernel_projection + selector hidden_projection NF4; norms/codebooks BF16
    Mlx8BackboneFc = 4,    // MLX affine 8-bit: backbone + fc (gs=64); conv/selector BF16
    Mlx6BackboneFc = 5,    // MLX affine 6-bit: backbone + fc (gs=64); conv/selector BF16
    Mlx4BackboneFc = 6,    // MLX affine 4-bit: backbone + fc (gs=64); conv/selector BF16
    Mlx3BackboneFc = 7,    // MLX affine 3-bit: backbone + fc (gs=64); conv/selector BF16
    Mlx2BackboneFc = 8,    // MLX affine 2-bit: backbone + fc (gs=64); conv/selector BF16
    Mlx5BackboneFc = 9,    // MLX affine 5-bit: backbone + fc (gs=64); conv/selector BF16
    Mlx4AllLinear = 10,    // MLX affine 4-bit: backbone + fc + conv kernel_proj + selector hidden_proj
    INT4SymBackboneFc = 11, // Q4: 5-layer backbone + fc INT4Sym (gs=64, BF16 scales, scale-factored dpas)
    INT4SymAllLinear = 12,  // Q5: Q4 + conv kernel_projection + selector hidden_projection INT4Sym
};

inline int DFlash2QuantModeMlxBits(DFlash2QuantMode mode) noexcept {
    switch (mode) {
        case DFlash2QuantMode::Mlx2BackboneFc: return 2;
        case DFlash2QuantMode::Mlx3BackboneFc: return 3;
        case DFlash2QuantMode::Mlx4BackboneFc:
        case DFlash2QuantMode::Mlx4AllLinear:  return 4;
        case DFlash2QuantMode::Mlx5BackboneFc: return 5;
        case DFlash2QuantMode::Mlx6BackboneFc: return 6;
        case DFlash2QuantMode::Mlx8BackboneFc: return 8;
        default:                               return 0;
    }
}

inline bool DFlash2QuantModeIsMlx(DFlash2QuantMode mode) noexcept {
    return DFlash2QuantModeMlxBits(mode) > 0;
}

inline const char* DFlash2QuantModeName(DFlash2QuantMode mode) noexcept {
    switch (mode) {
        case DFlash2QuantMode::BF16:              return "Q0/bf16";
        case DFlash2QuantMode::NF4Backbone:       return "Q1/nf4-backbone";
        case DFlash2QuantMode::NF4BackboneFc:     return "Q2/nf4-backbone-fc";
        case DFlash2QuantMode::NF4AllLinear:      return "Q3/nf4-all-linear";
        case DFlash2QuantMode::Mlx8BackboneFc:    return "mlx8/backbone-fc";
        case DFlash2QuantMode::Mlx6BackboneFc:    return "mlx6/backbone-fc";
        case DFlash2QuantMode::Mlx4BackboneFc:    return "mlx4/backbone-fc";
        case DFlash2QuantMode::Mlx3BackboneFc:    return "mlx3/backbone-fc";
        case DFlash2QuantMode::Mlx2BackboneFc:    return "mlx2/backbone-fc";
        case DFlash2QuantMode::Mlx5BackboneFc:    return "mlx5/backbone-fc";
        case DFlash2QuantMode::Mlx4AllLinear:     return "mlx4/all-linear";
        case DFlash2QuantMode::INT4SymBackboneFc: return "Q4/int4sym-backbone-fc";
        case DFlash2QuantMode::INT4SymAllLinear:  return "Q5/int4sym-all-linear";
    }
    return "Q0/bf16";
}

inline DFlash2QuantMode ParseDFlash2QuantMode(const std::string& raw) {
    if (raw.empty() || raw == "bf16" || raw == "BF16" || raw == "q0" || raw == "Q0") return DFlash2QuantMode::BF16;
    if (raw == "q1" || raw == "Q1" || raw == "nf4-backbone") return DFlash2QuantMode::NF4Backbone;
    if (raw == "q2" || raw == "Q2" || raw == "nf4-backbone-fc" || raw == "nf4" || raw == "NF4") return DFlash2QuantMode::NF4BackboneFc;
    if (raw == "q3" || raw == "Q3" || raw == "nf4-all" || raw == "nf4-all-linear") return DFlash2QuantMode::NF4AllLinear;
    if (raw == "mlx8" || raw == "MLX8" || raw == "mlx8-backbone-fc") return DFlash2QuantMode::Mlx8BackboneFc;
    if (raw == "mlx6" || raw == "MLX6" || raw == "mlx6-backbone-fc") return DFlash2QuantMode::Mlx6BackboneFc;
    if (raw == "mlx5" || raw == "MLX5" || raw == "mlx5-backbone-fc") return DFlash2QuantMode::Mlx5BackboneFc;
    if (raw == "mlx4" || raw == "MLX4" || raw == "mlx4-backbone-fc") return DFlash2QuantMode::Mlx4BackboneFc;
    if (raw == "mlx3" || raw == "MLX3" || raw == "mlx3-backbone-fc") return DFlash2QuantMode::Mlx3BackboneFc;
    if (raw == "mlx2" || raw == "MLX2" || raw == "mlx2-backbone-fc") return DFlash2QuantMode::Mlx2BackboneFc;
    if (raw == "mlx4-all" || raw == "MLX4-ALL" || raw == "mlx4-all-linear") return DFlash2QuantMode::Mlx4AllLinear;
    if (raw == "q4" || raw == "Q4" || raw == "int4sym" || raw == "int4sym-backbone-fc") return DFlash2QuantMode::INT4SymBackboneFc;
    if (raw == "q5" || raw == "Q5" || raw == "int4sym-all" || raw == "int4sym-all-linear") return DFlash2QuantMode::INT4SymAllLinear;
    throw std::invalid_argument(
        "Unknown DFlash2 quant mode: " + raw +
        " (expected bf16|nf4|q1|q2|q3|q4|q5|int4sym|int4sym-all|mlx2|mlx3|mlx4|mlx4-all|mlx5|mlx6|mlx8)");
}

struct DFlash2CpuPreQuantEntry {
    std::vector<uint8_t> packed;
    std::vector<float> absmax;
};

struct DFlash2CpuPreQuantCache {
    std::string model_dir;
    DFlash2QuantMode quant_mode = DFlash2QuantMode::BF16;
    bool bf16_scales = true;
    bool valid = false;
    std::unordered_map<std::string, DFlash2CpuPreQuantEntry> entries;
};

struct DFlash2LoadOptions {
    // Keep predecessor/successor codebooks ([vocab, rank] x 2, ~242.5 MB for 248k vocab)
    // in host mmap memory rather than VRAM. Single-request greedy selector reads ~60 KB/step
    // on CPU in <0.05 ms while saving ~242.5 MB VRAM for MoE target weights.
    bool codebooks_on_host = false;
    // Weight quantization ablation mode (default Q0/BF16).
    DFlash2QuantMode quant_mode = DFlash2QuantMode::BF16;
    // Use compact BF16 absmax scales instead of F32 scales for NF4 weights.
    bool nf4_bf16_scales = true;
    // Optional pre-quantized CPU tensors built concurrently with target backend->load().
    std::shared_ptr<DFlash2CpuPreQuantCache> cpu_prequant;
};

struct DFlash2DraftSamplingParams {
    bool do_sample = false;
    float inv_temperature = 1.0f;
    int top_k = 0;
    float top_p = 1.0f;
    const std::vector<int>* banned_tokens = nullptr;
    std::mt19937* rng = nullptr;
};

struct DFlash2DraftDist {
    int top_k = 0;
    std::vector<int32_t> ids;     // [proposals * top_k]
    std::vector<float> probs;     // [proposals * top_k]
    std::vector<int> counts;      // [proposals]
    std::vector<float> confidences; // [proposals] = q(chosen)
};

// DFlash2LmHeadL0Desc is defined in models/DecodeWindowTypes.hpp.

class DFlash2DraftModel {
public:
    struct State {
        struct LayerKv {
            Tensor k; // [kv_capacity, num_kv_heads, head_dim] bf16
            Tensor v; // [kv_capacity, num_kv_heads, head_dim] bf16
        };
        struct Snapshot {
            int length = -1;
            int start_pos = 0;
            int count = 0;
            std::vector<bf16> kv_host;
        };
        uint64_t state_id = 0;
        uint64_t alloc_gen = 1;
        std::vector<LayerKv> layers;
        int kv_capacity = 0;
        int prefix_len = 0;
        size_t device_bytes = 0;
        bool gpu_suspended = false;
        std::vector<Snapshot> snapshots;
        std::vector<bf16> suspended_kv;
        int suspended_start_pos = 0;
        int suspended_count = 0;
        // C1l: Host-side token history for zero-VRAM Prompt Lookup inside DFlash-2.
        // lookup_tokens[i] mirrors KV position i (0 <= i < prefix_len).
        std::vector<int32_t> lookup_tokens;
        aila::spec::SuffixDrafter suffix_drafter;
        int lookup_cooldown = 0;
        // C10-2: Single-slot speculative Stage 0 prefetch on confident Prompt Lookup streaks.
        int lookup_full_streak = 0;
        bool spec_s0_valid = false;
        int spec_s0_start_pos = 0;
        int spec_s0_match_pos = -1;
        uint32_t spec_s0_slot = 0;
        std::vector<int32_t> spec_s0_ids;

        void ClearSpecS0() noexcept {
            spec_s0_valid = false;
            spec_s0_start_pos = 0;
            spec_s0_match_pos = -1;
            spec_s0_slot = 0;
            spec_s0_ids.clear();
        }

        void Reset() noexcept {
            prefix_len = 0;
            lookup_tokens.clear();
            suffix_drafter.reset();
            lookup_cooldown = 0;
            lookup_full_streak = 0;
            ClearSpecS0();
        }
        void TruncateTokens(int new_len) noexcept {
            if (new_len < 0) new_len = 0;
            if (static_cast<size_t>(new_len) < lookup_tokens.size()) {
                lookup_tokens.resize(static_cast<size_t>(new_len));
            }
            suffix_drafter.truncate(new_len);
            lookup_cooldown = 0;
            lookup_full_streak = 0;
            ClearSpecS0();
        }
        void RecordTokens(int start_pos, const int32_t* toks, int count) {
            if (!toks || count <= 0 || start_pos < 0) return;
            const size_t need = static_cast<size_t>(start_pos) + static_cast<size_t>(count);
            if (start_pos == 0) {
                lookup_tokens.assign(toks, toks + count);
                suffix_drafter.record(0, toks, count, /*is_prompt=*/true);
                return;
            }
            if (static_cast<size_t>(start_pos) <= lookup_tokens.size()) {
                if (need > lookup_tokens.size()) lookup_tokens.resize(need);
                for (int i = 0; i < count; ++i) {
                    lookup_tokens[static_cast<size_t>(start_pos + i)] = toks[i];
                }
                suffix_drafter.record(start_pos, toks, count, /*is_prompt=*/false);
            }
        }
    };

    DFlash2DraftModel();
    ~DFlash2DraftModel();

    DFlash2DraftModel(const DFlash2DraftModel&) = delete;
    DFlash2DraftModel& operator=(const DFlash2DraftModel&) = delete;

    // Load config + strictly validate all tensors in model_dir (rejecting missing/unexpected weights).
    static std::shared_ptr<DFlash2CpuPreQuantCache> PrewarmQuantCpu(
        const std::string& model_dir,
        const DFlash2LoadOptions& options,
        int max_threads = 16);

    bool Load(Context& ctx,
              const std::string& model_dir,
              const DFlash2LoadOptions& options = {},
              std::string* error_message = nullptr);

    const DFlash2Config& Config() const noexcept { return cfg_; }
    bool IsLoaded() const noexcept { return loaded_; }
    bool CodebooksOnHost() const noexcept { return codebooks_on_host_; }
    DFlash2QuantMode QuantMode() const noexcept { return quant_mode_; }
    size_t WeightDeviceBytes() const noexcept { return weight_device_bytes_; }
    size_t WeightHostBytes() const noexcept { return weight_host_bytes_; }

    // Allocate per-session draft KV cache. When sliding_window > 0, ring capacity is
    // min(max_seq_len, sliding_window + block_size) unless full_capacity_override > 0.
    std::unique_ptr<State> CreateState(Context& ctx, int max_seq_len) const;

    // Project target concatenated hidden states [count, num_taps * hidden_size] bf16
    // into draft context hidden [count, hidden_size] and materialize per-layer K/V into
    // state at logical positions [start_pos .. start_pos + count - 1].
    // Updates state.prefix_len = start_pos + count.
    void AppendTargetContext(Context& ctx,
                             State& state,
                             const bf16* target_hidden_concat_dev,
                             int start_pos,
                             int count);

    // Native Level Zero fast path for small decode context appends (count in 1..4).
    // Executes directly on actx.ze_compute_queue() with zero SYCL queue traffic.
    bool TryAppendTargetContextL0(Context& ctx,
                                  State& state,
                                  const bf16* target_hidden_concat_dev,
                                  int start_pos,
                                  int count);

    // Run one parallel DFlash 2 block forward pass for `block_embeds_dev` [block_size, hidden_size] bf16
    // at logical positions [start_pos .. start_pos + block_size - 1], attending over state prefix [0..start_pos).
    // Returns a borrowed view [block_size, hidden_size] bf16 of final normed draft hidden states.
    Tensor& ForwardBlock(Context& ctx,
                         const State& state,
                         const bf16* block_embeds_dev,
                         int start_pos);

    // Given unary logits [block_size - 1, vocab_size] bf16 computed by the shared target LM head
    // from ForwardBlock()[1..block_size-1], run Top-K + low-rank CandidateSelector greedy path walk.
    void SelectTokensFromLogits(Context& ctx,
                                const bf16* pred_hidden_dev,
                                const bf16* unary_logits_dev,
                                int anchor_token_id,
                                std::vector<int32_t>& out_tokens,
                                const DFlash2DraftSamplingParams* sample_params = nullptr,
                                DFlash2DraftDist* out_dist = nullptr,
                                std::vector<float>* out_margins = nullptr,
                                ::ops::DFlash2DraftTree* out_tree = nullptr,
                                int tree_max_children = 6);

    // Direct entry point from precomputed Top-K candidates (for unit testing & InferRef alignment).
    void SelectTokensFromTopK(Context& ctx,
                              const bf16* pred_hidden_dev,
                              const int32_t* cand_ids_dev,
                              const float* unary_vals_dev,
                              int anchor_token_id,
                              std::vector<int32_t>& out_tokens,
                              const DFlash2DraftSamplingParams* sample_params = nullptr,
                              DFlash2DraftDist* out_dist = nullptr,
                              std::vector<float>* out_margins = nullptr);

    // Monolithic Level Zero fused Draft + LM Head + TopK + Selector fast path.
    // Returns true if executed on L0; false if caller should fall back to eager SYCL.
    bool TryRunDraftAndSelectL0(Context& ctx,
                                const State& state,
                                const bf16* anchor_embed_host_src,
                                const bf16* mask_embeds_dev,
                                const bf16* block_embeds_dev_fallback,
                                int start_pos,
                                int anchor_token_id,
                                const DFlash2LmHeadL0Desc& lm_head,
                                bf16* logits_dev,
                                std::vector<int32_t>& out_tokens,
                                std::vector<float>* out_margins = nullptr,
                                const DFlash2DraftSamplingParams* sample_params = nullptr,
                                DFlash2DraftDist* out_dist = nullptr,
                                ::ops::DFlash2DraftTree* out_tree = nullptr,
                                int tree_max_children = 6);

    // Stage 2C: Batched draft forward across c=2..4 sessions (M = c * block_size <= 64).
    // Reads the 5 drafter layers ONCE through Aurex native W4A8 ESIMD XMX kernels
    // and writes the c * (block_size - 1) prediction hidden rows contiguously into out_pred_hidden.
    bool SupportsBatchDraft() const noexcept;
    bool ForwardBlockBatch(Context& ctx,
                           const std::vector<const State*>& states,
                           const std::vector<const bf16*>& anchor_embeds_host,
                           const bf16* mask_embeds_dev,
                           const std::vector<int>& start_positions,
                           bf16* out_pred_hidden_dev,
                           int out_prop = 0);
    // Batched Top-K + selector hidden projection across cd sessions (1 launch instead of cd).
    void BatchSelectTokensFromLogits(Context& ctx,
                                     const bf16* pred_hidden_dev,
                                     const bf16* unary_logits_dev,
                                     const std::vector<int32_t>& anchor_token_ids,
                                     std::vector<std::vector<int32_t>>& out_tokens,
                                     const std::vector<const DFlash2DraftSamplingParams*>& sample_params,
                                     std::vector<DFlash2DraftDist*>& out_dists,
                                     std::vector<std::vector<float>*>& out_margins,
                                     std::vector<::ops::DFlash2DraftTree*>* out_trees = nullptr,
                                     int tree_max_children = 4,
                                     int max_prop = 0);

    // Wait for any pending SYCL/L0 AppendTargetContext barriers before cross-queue/reset work.
    void WaitPendingContextSync();
    void WaitPendingL0ContextSync();

    // Snapshot & suspend/resume lifecycle for multi-session prefix cache parity.
    void SaveSnapshot(Context& ctx, State& state);
    bool RestoreSnapshot(Context& ctx, State& state, int target_len, bool was_valid);
    void SuspendState(Context& ctx, State& state);
    void ResumeState(Context& ctx, State& state);
    size_t EstimatePdDraftBytes(const State& state) const;
    size_t ExportPdDraftState(Context& ctx, State& state, void* dst, size_t capacity);
    bool ImportPdDraftState(Context& ctx, State& state, const void* src, size_t size, int expectedTargetLength);
    // C11-2b: Prefix-cache exact-aligned KV tail export/import (capped to sliding_window, no redundant SaveSnapshot).
    bool ExportPrefixCacheKv(Context& ctx, const State& state, int target_end_pos,
                             int& out_start_pos, int& out_count, std::vector<uint8_t>& out_bytes);
    bool ImportPrefixCacheKv(Context& ctx, State& state, int expected_prefix_len,
                             int start_pos, int count, const void* bytes, size_t byte_size);

private:
    struct Nf4LinearWeight {
        Tensor packed;   // [N, K/2] u8
        Tensor absmax;   // [N, K/64] f32 or bf16
        int out_features = 0;
        int in_features = 0;
        bool is_int4sym = false;
        bool s4_ba = false;
        bool valid() const noexcept { return packed.valid() && absmax.valid(); }
    };

    struct MlxLinearWeight {
        Tensor packed;   // [N, (K*bits)/32] u32
        Tensor scales;   // [N, K/64] f32 or bf16
        Tensor biases;   // [N, K/64] f32 or bf16
        int out_features = 0;
        int in_features = 0;
        int bits = 0;
        int group_size = 64;
        bool valid() const noexcept {
            return packed.valid() && scales.valid() && biases.valid() && bits > 0;
        }
    };

    struct GroupedConvWeights {
        Tensor base_kernel;      // [2, taps, hidden_size] bf16
        Tensor kernel_proj_w;    // [2*taps*num_groups, hidden_size] bf16
        Linear kernel_proj;
        Nf4LinearWeight kernel_proj_nf4;
        MlxLinearWeight kernel_proj_mlx;
    };

    struct LayerWeights {
        Tensor input_ln_w;
        Tensor post_attn_ln_w;
        GroupedConvWeights attn_conv;
        GroupedConvWeights mlp_conv;
        Tensor q_proj_w, k_proj_w, v_proj_w, o_proj_w;
        Linear q_proj, k_proj, v_proj, o_proj;
        Nf4LinearWeight q_proj_nf4, k_proj_nf4, v_proj_nf4, o_proj_nf4;
        MlxLinearWeight q_proj_mlx, k_proj_mlx, v_proj_mlx, o_proj_mlx;
        Nf4LinearWeight qkv_nf4; // optional fused [q_dim + 2*kv_dim, H/2] for ForwardBlockBatch (AILA_DFLASH2_FUSED_QKV=1)
        Tensor q_norm_w, k_norm_w;
        Tensor gate_proj_w, up_proj_w, down_proj_w;
        Linear gate_proj, up_proj, down_proj;
        Nf4LinearWeight gate_up_nf4; // fused [2*I, H/2] for gemv/gemm_nf4_gate_up_swiglu_bf16
        Nf4LinearWeight down_proj_nf4;
        MlxLinearWeight gate_up_mlx; // fused [2*I, (H*bits)/32] for gemv_mlx_affine_gate_up_swiglu_bf16
        MlxLinearWeight down_proj_mlx;
    };

    void EnsureScratch(Context& ctx, int max_ctx_chunk);
    void RunLinear(Context& ctx, Linear& lin, const Tensor& raw_w,
                   const Nf4LinearWeight& nf4_w,
                   const MlxLinearWeight& mlx_w,
                   Tensor& in, Tensor& out, int rows, int out_dim, int in_dim);

    Context* ctx_ = nullptr;
    DFlash2Config cfg_{};
    bool loaded_ = false;
    bool codebooks_on_host_ = false;
    DFlash2QuantMode quant_mode_ = DFlash2QuantMode::BF16;
    size_t weight_device_bytes_ = 0;
    size_t weight_host_bytes_ = 0;

    // Retains mmap alive when codebooks_on_host_ == true
    ModelWeights backing_weights_;

    Tensor fc_w_;
    Linear fc_;
    Nf4LinearWeight fc_nf4_;
    MlxLinearWeight fc_mlx_;
    Tensor hidden_norm_w_;
    Tensor final_norm_w_;
    std::vector<LayerWeights> layers_;

    Tensor selector_hidden_proj_w_;
    Linear selector_hidden_proj_;
    Nf4LinearWeight selector_hidden_proj_nf4_;
    MlxLinearWeight selector_hidden_proj_mlx_;
    Tensor pred_codebook_dev_;
    Tensor succ_codebook_dev_;
    std::vector<bf16> pred_codebook_owned_;
    std::vector<bf16> succ_codebook_owned_;
    const bf16* pred_codebook_host_ = nullptr;
    const bf16* succ_codebook_host_ = nullptr;

    // Reusable GPU scratch buffers
    int scratch_ctx_cap_ = 0;
    Tensor ctx_proj_buf_;      // [scratch_ctx_cap, H] bf16
    Tensor ctx_norm_buf_;      // [scratch_ctx_cap, H] bf16
    Tensor ctx_k_buf_;         // [scratch_ctx_cap, kv_dim] bf16
    Tensor ctx_v_buf_;         // [scratch_ctx_cap, kv_dim] bf16

    Tensor h_buf_;             // [B, H] bf16
    Tensor normed_buf_;        // [B, H] bf16
    Tensor conv_delta_buf_;    // [B, 2*taps*num_groups] bf16
    Tensor conv_out_buf_;      // [B, H] bf16
    Tensor q_buf_;             // [B, q_dim] bf16
    Tensor k_cur_buf_;         // [B, kv_dim] bf16
    Tensor v_cur_buf_;         // [B, kv_dim] bf16
    Tensor attn_out_buf_;      // [B, q_dim] bf16
    Tensor o_out_buf_;         // [B, H] bf16
    Tensor gate_buf_;          // [B, inter] bf16
    Tensor up_buf_;            // [B, inter] bf16
    Tensor gu_scratch_buf_;    // [B, 2*inter] bf16 (unfused b256 gate_up scratch)
    Tensor mlp_out_buf_;       // [B, H] bf16
    Tensor draft_hidden_out_;  // [B, H] bf16

    Tensor selector_proj_h_;   // [B-1, rank] bf16
    Tensor topk_scratch_vals_; // [(B-1) * num_chunks * K] f32
    Tensor topk_scratch_ids_;  // [(B-1) * num_chunks * K] s32
    Tensor topk_ids_dev_;      // [B-1, K] s32
    Tensor topk_vals_dev_;     // [B-1, K] f32
    Tensor selected_toks_dev_; // [B-1] s32
    Tensor selected_margins_dev_; // [B-1] f32
    // Stage 2C lazy batch draft scratch (M = c * B <= 64).
    int batch_cap_rows_ = 0;
    Tensor batch_h_buf_;
    Tensor batch_normed_buf_;
    Tensor batch_conv_delta_buf_;
    Tensor batch_conv_out_buf_;
    Tensor batch_q_buf_;
    Tensor batch_k_cur_buf_;
    Tensor batch_v_cur_buf_;
    Tensor batch_qkv_buf_;
    Tensor batch_attn_out_buf_;
    Tensor batch_o_out_buf_;
    Tensor batch_gate_buf_;
    Tensor batch_up_buf_;
    Tensor batch_gu_buf_;
    Tensor batch_mlp_out_buf_;
    Tensor batch_hidden_out_;
    Tensor batch_attn_partial_o_;
    Tensor batch_attn_partial_m_;
    Tensor batch_attn_partial_l_;
    Tensor batch_prefix_lens_dev_;
    int batch_topk_cap_rows_ = 0;
    Tensor batch_sel_proj_h_;
    Tensor batch_topk_scratch_vals_;
    Tensor batch_topk_scratch_ids_;
    Tensor batch_topk_ids_dev_;
    Tensor batch_topk_vals_dev_;
    int batch_host_cap_rows_ = 0;
    bf16* batch_sel_proj_h_host_ = nullptr;
    int32_t* batch_topk_ids_host_ = nullptr;
    float* batch_topk_vals_host_ = nullptr;
    struct TreePool;
    std::unique_ptr<TreePool> tree_pool_;
    struct DraftL0Plan;
    std::unique_ptr<DraftL0Plan> l0_plan_;
    struct CtxL0Plan;
    std::unique_ptr<CtxL0Plan> ctx_l0_plan_;
    std::unique_ptr<aila::muse::W4A8Scratch> w4a8_scratch_;
    sycl::event last_ctx_ev_{};
    bool has_pending_ctx_ev_ = false;
};

} // namespace aila
