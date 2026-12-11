#pragma once

#include "DFlash2DraftModel.hpp"
#include "Qwen35HybridBackend.hpp"
#include "Qwen4ExpBnb4Backend.hpp"
#include "../ops/GreedyOps.hpp"
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace aila {

struct DFlash2Stats {
    uint64_t verify_steps = 0;
    uint64_t total_emitted = 0;          // includes bonus token each step
    uint64_t total_accepted_draft = 0;   // accepted draft tokens (excluding bonus)
    std::vector<uint64_t> pos_accepts;   // [block_size - 1], count of steps accepting slot j
    double prefill_ctx_ms = 0.0;
    double draft_embed_ms = 0.0;
    double draft_forward_ms = 0.0;
    double draft_lmhead_ms = 0.0;
    double selector_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
    double ctx_append_ms = 0.0;

    void Reset(int num_proposals = 0) {
        verify_steps = 0;
        total_emitted = 0;
        total_accepted_draft = 0;
        pos_accepts.assign(static_cast<size_t>(std::max(0, num_proposals)), 0);
        prefill_ctx_ms = 0.0;
        draft_embed_ms = 0.0;
        draft_forward_ms = 0.0;
        draft_lmhead_ms = 0.0;
        selector_ms = 0.0;
        verify_ms = 0.0;
        rollback_ms = 0.0;
        ctx_append_ms = 0.0;
    }

    double Eal() const noexcept {
        return verify_steps > 0
            ? static_cast<double>(total_emitted) / static_cast<double>(verify_steps)
            : 0.0;
    }

    std::string FormatSummary() const;
};

struct DFlash2StepResult {
    // Tokens newly generated AFTER the input anchor_token:
    // [accepted_draft_0, ..., accepted_draft_{accept_len-1}, bonus_token], truncated by EOS/budget.
    std::vector<int32_t> emitted_tokens;
    int32_t next_anchor = -1;
    int accept_len = 0;   // number of accepted draft tokens (0 .. block_size-1)
    int commit_len = 1;   // number of tokens committed into target & draft KV (accept_len + 1)
    bool stopped_eos = false;
    bool stopped_budget = false;
};

class DFlash2Runtime {
public:
    DFlash2Runtime();
    ~DFlash2Runtime();

    DFlash2Runtime(const DFlash2Runtime&) = delete;
    DFlash2Runtime& operator=(const DFlash2Runtime&) = delete;

    bool InitQwen35(Context& ctx,
                    Qwen35HybridBackend& target,
                    const std::string& draft_model_dir,
                    const DFlash2LoadOptions& options = {},
                    std::string* error_message = nullptr);

    bool InitQwen4Exp(Context& ctx,
                      Qwen4ExpBnb4Backend& target,
                      const std::string& draft_model_dir,
                      const DFlash2LoadOptions& options = {},
                      std::string* error_message = nullptr);

    bool IsReady() const noexcept { return draft_.IsLoaded(); }
    const DFlash2Config& Config() const noexcept { return draft_.Config(); }
    const DFlash2DraftModel& Draft() const noexcept { return draft_; }
    DFlash2Stats& Stats() noexcept { return stats_; }
    const DFlash2Stats& Stats() const noexcept { return stats_; }
    void ResetStats() { stats_.Reset(draft_.Config().num_proposals()); }
    size_t RuntimeDeviceBytes() const noexcept { return runtime_device_bytes_; }

    std::unique_ptr<DFlash2DraftModel::State> CreateState(Context& ctx, int max_seq_len) const {
        return draft_.CreateState(ctx, max_seq_len);
    }

    // --- Qwen3.5 Hybrid Target execution ---
    int32_t PrefillQwen35(Context& ctx,
                          Qwen35HybridBackend& target,
                          Qwen35HybridBackend::Session& session,
                          DFlash2DraftModel::State& state,
                          const std::vector<int32_t>& prompt_tokens,
                          const DFlash2DraftSamplingParams* sampling = nullptr);

    DFlash2StepResult StepQwen35(Context& ctx,
                                 Qwen35HybridBackend& target,
                                 Qwen35HybridBackend::Session& session,
                                 DFlash2DraftModel::State& state,
                                 int32_t anchor_token,
                                 int max_emit_tokens,
                                 const std::function<bool(int32_t)>& is_eos,
                                 const DFlash2DraftSamplingParams* sampling = nullptr);

    DFlash2StepResult StepGreedyQwen35(Context& ctx,
                                       Qwen35HybridBackend& target,
                                       Qwen35HybridBackend::Session& session,
                                       DFlash2DraftModel::State& state,
                                       int32_t anchor_token,
                                       int max_emit_tokens,
                                       const std::function<bool(int32_t)>& is_eos) {
        return StepQwen35(ctx, target, session, state, anchor_token, max_emit_tokens, is_eos, nullptr);
    }

    // --- Qwen4Exp Target execution ---
    int32_t PrefillQwen4Exp(Context& ctx,
                            Qwen4ExpBnb4Backend& target,
                            Qwen4ExpBnb4Backend::Session& session,
                            DFlash2DraftModel::State& state,
                            const std::vector<int32_t>& prompt_tokens,
                            const DFlash2DraftSamplingParams* sampling = nullptr);

    DFlash2StepResult StepQwen4Exp(Context& ctx,
                                   Qwen4ExpBnb4Backend& target,
                                   Qwen4ExpBnb4Backend::Session& session,
                                   DFlash2DraftModel::State& state,
                                   int32_t anchor_token,
                                   int max_emit_tokens,
                                   const std::function<bool(int32_t)>& is_eos,
                                   const DFlash2DraftSamplingParams* sampling = nullptr);

    DFlash2StepResult StepGreedyQwen4Exp(Context& ctx,
                                         Qwen4ExpBnb4Backend& target,
                                         Qwen4ExpBnb4Backend::Session& session,
                                         DFlash2DraftModel::State& state,
                                         int32_t anchor_token,
                                         int max_emit_tokens,
                                         const std::function<bool(int32_t)>& is_eos) {
        return StepQwen4Exp(ctx, target, session, state, anchor_token, max_emit_tokens, is_eos, nullptr);
    }

    // --- Server/External chunked forward aux-hidden capture helpers ---
    void BeginAuxCapture(Context& ctx, Qwen4ExpBnb4Backend& target, int count);
    void EndAuxCapture(Qwen4ExpBnb4Backend& target) noexcept;
    void BeginAuxCapture(Context& ctx, Qwen35HybridBackend& target, int count);
    void EndAuxCapture(Qwen35HybridBackend& target) noexcept;
    void CommitAuxCapture(Context& ctx, DFlash2DraftModel::State& state, int start_pos, int count);
    void SyncPendingL0();
    void SaveSnapshot(Context& ctx, DFlash2DraftModel::State& state);
    bool RestoreSnapshot(Context& ctx, DFlash2DraftModel::State& state, int target_len, bool was_valid);
    void SuspendState(Context& ctx, DFlash2DraftModel::State& state);
    void ResumeState(Context& ctx, DFlash2DraftModel::State& state);

private:
    void EnsureCommonBuffers(Context& ctx);
    void EnsureQwen35Buffers(Context& ctx, Qwen35HybridBackend& target);
    void EnsureQwen4ExpBuffers(Context& ctx, Qwen4ExpBnb4Backend& target);
    void GreedyRows(Context& ctx, const bf16* logits_dev, int rows, int vocab,
                    std::vector<int32_t>& out_ids);

    void CaptureQwen35Gdn(Context& ctx, Qwen35HybridBackend& target,
                          Qwen35HybridBackend::Session& session);
    void RestoreAndReplayQwen35Gdn(Context& ctx, Qwen35HybridBackend& target,
                                   Qwen35HybridBackend::Session& session,
                                   int commit_len);

    struct Q4L0CopyCapture;
    struct Q4L0RollbackCache;
    void CaptureQwen4ExpState(Context& ctx, Qwen4ExpBnb4Backend& target,
                              Qwen4ExpBnb4Backend::Session& session,
                              bool sycl_already_idle = false);
    bool TrySubmitQ4L0CopyCapture(Context& ctx, Qwen4ExpBnb4Backend& target,
                                  Qwen4ExpBnb4Backend::Session& session);
    void WaitPendingQ4L0Capture();
    bool TrySubmitQ4L0Rollback(Context& ctx, Qwen4ExpBnb4Backend& target,
                               Qwen4ExpBnb4Backend::Session& session,
                               const int32_t* verify_tokens,
                               int commit_len,
                               int restore_idxk_tail_slots = 0);
    void WaitPendingQ4L0Rollback();
    bool RestoreAndReplayQwen4ExpState(Context& ctx, Qwen4ExpBnb4Backend& target,
                                       Qwen4ExpBnb4Backend::Session& session,
                                       const int32_t* verify_tokens,
                                       int commit_len,
                                       int restore_idxk_tail_slots = 0);

    Context* ctx_ = nullptr;
    DFlash2DraftModel draft_;
    DFlash2Stats stats_;
    size_t runtime_device_bytes_ = 0;

    static constexpr int kPrefillChunkCap = 512;
    Tensor aux_capture_buf_;    // [max(kPrefillChunkCap, B), num_taps * H] bf16
    Tensor aux_capture_tmp_;    // transient buffer when external chunk > kPrefillChunkCap
    int aux_capture_active_rows_ = 0;
    int aux_capture_row_offset_ = 0;
    Tensor block_ids_dev_;      // [max(kPrefillChunkCap, B)] s32
    Tensor block_embeds_dev_;   // [B, H] bf16
    Tensor draft_logits_dev_;   // [B-1, V] bf16
    Tensor greedy_partials_;    // [4 * GreedyGroups * sizeof(GreedyResult)] u8
    ::ops::GreedyResult* greedy_host_ = nullptr;
    int32_t* sample_ids_host_ = nullptr;
    int32_t* target_topk_ids_host_ = nullptr;
    float* target_topk_probs_host_ = nullptr;
    int sample_host_max_rows_ = 0;

    // Qwen3.5 GDN checkpoint & replay buffers
    Tensor q35_gdn_state_ckpt_;
    Tensor q35_gdn_conv_ckpt_;
    Tensor q35_linear_inputs_dev_;
    std::vector<int> q35_saved_conv_heads_;
    int q35_saved_len_ = 0;
    size_t q35_state_floats_ = 0;
    size_t q35_conv_floats_ = 0;

    // Qwen4Exp GDN + PLE + QSA checkpoint & replay buffers
    Tensor q4_gdn_state_ckpt_;
    Tensor q4_gdn_conv_ckpt_;
    Tensor q4_ple_conv_ckpt_;
    Tensor q4_indexer_k_tail_ckpt_;
    Tensor q4_linear_inputs_dev_;
    std::vector<int> q4_saved_conv_heads_;
    std::vector<int> q4_saved_compressed_blocks_;
    std::array<int, 2> q4_saved_ple_tokens_{};
    int q4_saved_ple_head_ = 0;
    int q4_saved_len_ = 0;
    int q4_saved_no_miss_ = 0;
    size_t q4_state_floats_ = 0;
    size_t q4_conv_floats_ = 0;
    size_t q4_ple_row_floats_ = 0;
    uint8_t* q4_anchor_embed_host_ = nullptr;
    bool q4_mask_embeds_cached_ = false;
    bool q4_last_step_sycl_rollback_ = false;
    sycl::event q4_rollback_ev_{};
    std::unique_ptr<Q4L0CopyCapture> q4_l0_capture_;
    std::unique_ptr<Q4L0RollbackCache> q4_l0_rollback_;
    int q4_last_swap_pos_ = 0;
};

} // namespace aila
