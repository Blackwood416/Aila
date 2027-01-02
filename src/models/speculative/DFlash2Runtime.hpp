#pragma once

#include "DFlash2DraftModel.hpp"
#include "models/muse_glimmer/MuseGlimmerBackend.hpp"
#include "models/muse_glimmer/MuseGlimmerBnb4Backend.hpp"
#include "models/qwen35/Qwen35HybridBackend.hpp"
#include "models/qwen4_exp/Qwen4ExpBnb4Backend.hpp"
#include "ops/GreedyOps.hpp"
#include "ops/speculative/DFlash2Ops.hpp"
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

struct DFlash2SpecSessionCtx {
    Qwen4ExpBnb4Backend::Session* session = nullptr;
    MuseGlimmerBnb4Backend::Session* muse_session = nullptr;
    DFlash2DraftModel::State* state = nullptr;
    int32_t anchor_token = -1;
    std::vector<int32_t> verify_ids;   // [B]: [anchor, prop_0, ..., prop_{B-2}]
    std::vector<float> draft_margins;  // [B-1]
    DFlash2DraftDist draft_dist{};
    int block_off = 0;                 // offset within current B-token draft block
    bool used_l0_draft = false;
    bool used_prompt_lookup = false;
    bool has_draft = false;
    bool has_tree = false;
    bool stage0_was_l0 = false;
    float ema_accept = 3.5f;
    ::ops::DFlash2DraftTree draft_tree{};
};

struct DFlash2PendingStage0Rollback {
    bool valid = false;
    Qwen4ExpBnb4Backend::Session* session = nullptr;
    MuseGlimmerBnb4Backend::Session* muse_session = nullptr;
    std::array<int32_t, 4> verify_tokens{};
    int chunk_start_pos = 0;
    int chunk = 0;
    int commit_len = 0;
    int restore_idxk_slots = 0;
    bool stage0_was_l0 = true;
    bool need_tree_compact = false;
    std::array<int8_t, 16> accept_path{};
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

    bool InitMuseGlimmer(Context& ctx,
                         MuseGlimmerBackend& target,
                         const std::string& draft_model_dir,
                         const DFlash2LoadOptions& options = {},
                         std::string* error_message = nullptr);

    // Muse Glimmer 1.5 BNB4/INT4Sym dense target (KV-only ring rollback, PP=2).
    bool InitMuse(Context& ctx,
                  MuseGlimmerBnb4Backend& target,
                  const std::string& draft_model_dir,
                  const DFlash2LoadOptions& options = {},
                  std::string* error_message = nullptr);

    void SetForceRejectAllForTest(bool enable) noexcept { force_reject_all_ = enable; }

    bool IsReady() const noexcept { return draft_.IsLoaded(); }
    const DFlash2Config& Config() const noexcept { return draft_.Config(); }
    const DFlash2DraftModel& Draft() const noexcept { return draft_; }
    DFlash2Stats& Stats() noexcept { return stats_; }
    const DFlash2Stats& Stats() const noexcept { return stats_; }
    void ResetStats() { stats_.Reset(draft_.Config().num_proposals()); }
    size_t RuntimeDeviceBytes() const noexcept { return runtime_device_bytes_; }

    std::unique_ptr<DFlash2DraftModel::State> CreateState(Context& ctx, int max_seq_len) const {
        return draft_.CreateState(ctx_ ? *ctx_ : ctx, max_seq_len);
    }
    void SyncDraftQueue() {
        if (ctx_ && head_ctx_ && ctx_ != head_ctx_) {
            ctx_->synchronize();
        }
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

    // --- MuseGlimmer Target execution (RAW embed_tokens, O(1) SWA ring rollback) ---
    int32_t PrefillMuseGlimmer(Context& ctx,
                               MuseGlimmerBackend& target,
                               MuseGlimmerBackend::Session& session,
                               DFlash2DraftModel::State& state,
                               const std::vector<int32_t>& prompt_tokens,
                               const DFlash2DraftSamplingParams* sampling = nullptr);

    DFlash2StepResult StepMuseGlimmer(Context& ctx,
                                      MuseGlimmerBackend& target,
                                      MuseGlimmerBackend::Session& session,
                                      DFlash2DraftModel::State& state,
                                      int32_t anchor_token,
                                      int max_emit_tokens,
                                      const std::function<bool(int32_t)>& is_eos,
                                      const DFlash2DraftSamplingParams* sampling = nullptr);

    // --- MuseGlimmer BNB4/INT4Sym Target execution ---
    int32_t PrefillMuse(Context& ctx,
                        MuseGlimmerBnb4Backend& target,
                        MuseGlimmerBnb4Backend::Session& session,
                        DFlash2DraftModel::State& state,
                        const std::vector<int32_t>& prompt_tokens,
                        const DFlash2DraftSamplingParams* sampling = nullptr);

    DFlash2StepResult StepMuse(Context& ctx,
                               MuseGlimmerBnb4Backend& target,
                               MuseGlimmerBnb4Backend::Session& session,
                               DFlash2DraftModel::State& state,
                               int32_t anchor_token,
                               int max_emit_tokens,
                               const std::function<bool(int32_t)>& is_eos,
                               const DFlash2DraftSamplingParams* sampling = nullptr);

    DFlash2StepResult StepGreedyMuse(Context& ctx,
                                     MuseGlimmerBnb4Backend& target,
                                     MuseGlimmerBnb4Backend::Session& session,
                                     DFlash2DraftModel::State& state,
                                     int32_t anchor_token,
                                     int max_emit_tokens,
                                     const std::function<bool(int32_t)>& is_eos) {
        return StepMuse(ctx, target, session, state, anchor_token, max_emit_tokens, is_eos, nullptr);
    }

    // --- Server/External chunked forward aux-hidden capture helpers ---
    void BeginAuxCapture(Context& ctx, Qwen4ExpBnb4Backend& target, int count);
    void EndAuxCapture(Qwen4ExpBnb4Backend& target) noexcept;
    void BeginAuxCapture(Context& ctx, Qwen35HybridBackend& target, int count);
    void EndAuxCapture(Qwen35HybridBackend& target) noexcept;
    void BeginAuxCapture(Context& ctx, MuseGlimmerBackend& target, int count);
    void EndAuxCapture(MuseGlimmerBackend& target) noexcept;
    void BeginAuxCapture(Context& ctx, MuseGlimmerBnb4Backend& target, int count);
    void EndAuxCapture(MuseGlimmerBnb4Backend& target) noexcept;
    void CommitAuxCapture(Context& ctx, DFlash2DraftModel::State& state, int start_pos, int count);
    void SyncPendingL0();
    void SaveSnapshot(Context& ctx, DFlash2DraftModel::State& state);
    bool RestoreSnapshot(Context& ctx, DFlash2DraftModel::State& state, int target_len, bool was_valid);
    void SuspendState(Context& ctx, DFlash2DraftModel::State& state);
    void ResumeState(Context& ctx, DFlash2DraftModel::State& state);
    size_t EstimatePdDraftBytes(const DFlash2DraftModel::State& state) const;
    size_t ExportPdDraftState(Context& ctx, DFlash2DraftModel::State& state, void* dst, size_t capacity);
    bool ImportPdDraftState(Context& ctx, DFlash2DraftModel::State& state, const void* src, size_t size, int expectedTargetLength);

    // --- Overlapped PP=2 Speculative Ping-Pong hooks (Qwen4Exp) ---
    void DraftQwen4ExpSpecPingPong(Qwen4ExpBnb4Backend& target,
                                   Qwen4ExpBnb4Backend::Session& session,
                                   DFlash2DraftModel::State& state,
                                   int32_t anchor_token,
                                   const DFlash2DraftSamplingParams* sampling,
                                   DFlash2SpecSessionCtx& out_ctx);
    int ChooseQwen4ExpVerifyChunk(const DFlash2SpecSessionCtx& sctx,
                                  int max_emit_tokens,
                                  bool do_sample) const;
    void RunQwen4ExpSpecStage0(Context& head_ctx,
                               Qwen4ExpBnb4Backend& head_target,
                               DFlash2SpecSessionCtx& sctx,
                               int chunk,
                               uint32_t slot,
                               const DFlash2PendingStage0Rollback* prev_rb);
    DFlash2StepResult RunQwen4ExpSpecStageTailAndDraft(
        Qwen4ExpBnb4Backend& head_target,
        DFlash2SpecSessionCtx& sctx,
        int chunk,
        uint32_t slot,
        int max_emit_tokens,
        const std::function<bool(int32_t)>& is_eos,
        const DFlash2DraftSamplingParams* sampling,
        DFlash2PendingStage0Rollback& out_stage0_rb,
        bool draft_next_if_continuing,
        const DFlash2DraftSamplingParams* next_sampling);
    void FlushQwen4ExpSpecStage0Rollback(uint32_t slot, DFlash2PendingStage0Rollback& rb);

    // --- Overlapped PP=2 Speculative Ping-Pong hooks (Muse Glimmer BNB4/INT4Sym) ---
    void DraftMuseSpecPingPong(MuseGlimmerBnb4Backend& head_target,
                               MuseGlimmerBnb4Backend::Session& session,
                               DFlash2DraftModel::State& state,
                               int32_t anchor_token,
                               const DFlash2DraftSamplingParams* sampling,
                               DFlash2SpecSessionCtx& out_ctx);
    void RunMuseSpecStage0(Context& head_ctx,
                           MuseGlimmerBnb4Backend& head_target,
                           DFlash2SpecSessionCtx& sctx,
                           int chunk,
                           uint32_t slot,
                           const DFlash2PendingStage0Rollback* prev_rb);
    DFlash2StepResult RunMuseSpecStageTailAndDraft(
        MuseGlimmerBnb4Backend& head_target,
        DFlash2SpecSessionCtx& sctx,
        int chunk,
        uint32_t slot,
        int max_emit_tokens,
        const std::function<bool(int32_t)>& is_eos,
        const DFlash2DraftSamplingParams* sampling,
        DFlash2PendingStage0Rollback& out_stage0_rb,
        bool draft_next_if_continuing,
        const DFlash2DraftSamplingParams* next_sampling);
    void FlushMuseSpecStage0Rollback(MuseGlimmerBnb4Backend& head_target,
                                     DFlash2PendingStage0Rollback& rb);

    // Batched PP=2 verify across c=2..4 DFlash-2 sessions (M = sum(chunks) <= 64).
    void RunMuseVerifyBatchStage0(
        Context& head_ctx,
        MuseGlimmerBnb4Backend& head_target,
        std::vector<DFlash2SpecSessionCtx*>& ctxs,
        const std::vector<int>& chunks,
        uint32_t slot,
        const std::vector<DFlash2PendingStage0Rollback>* prev_rbs);
    std::vector<DFlash2StepResult> RunMuseVerifyBatchStageTailAndDraft(
        MuseGlimmerBnb4Backend& head_target,
        std::vector<DFlash2SpecSessionCtx*>& ctxs,
        const std::vector<int>& chunks,
        const std::vector<int>& max_emit_tokens,
        const std::vector<std::function<bool(int32_t)>>& is_eos_fns,
        const std::vector<const DFlash2DraftSamplingParams*>& samplings,
        const std::vector<bool>& draft_next_flags,
        const std::vector<const DFlash2DraftSamplingParams*>& next_samplings,
        std::vector<DFlash2PendingStage0Rollback>* out_stage0_rbs,
        bool defer_stage0_rollback,
        uint32_t slot);
    std::vector<DFlash2StepResult> RunMuseVerifyBatchRound(
        Context& head_ctx,
        MuseGlimmerBnb4Backend& head_target,
        std::vector<DFlash2SpecSessionCtx*>& ctxs,
        const std::vector<int>& chunks,
        const std::vector<int>& max_emit_tokens,
        const std::vector<std::function<bool(int32_t)>>& is_eos_fns,
        const std::vector<const DFlash2DraftSamplingParams*>& samplings,
        const std::vector<bool>& draft_next_flags,
        const std::vector<const DFlash2DraftSamplingParams*>& next_samplings,
        uint32_t slot = 0);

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
    struct Q4StageState;
    struct MuseStageState;
    void EnsureMuseBuffers(Context& head_ctx, MuseGlimmerBnb4Backend& head_target);
    void BeginMuseCapture(MuseGlimmerBnb4Backend& head_target, bf16* tail_dst_dev, int cap_rows);
    void EndMuseCapture(MuseGlimmerBnb4Backend& head_target) noexcept;
    void MergeMusePeerAuxTapsToTail(MuseGlimmerBnb4Backend& head_target, bf16* tail_dst_dev, int rows);
    Qwen4ExpBnb4Backend::Session& Q4StageSession(Qwen4ExpBnb4Backend::Session& head_sess, size_t stage_idx);
    void MergePeerAuxTapsToTail(Qwen4ExpBnb4Backend& head_target, bf16* tail_dst_dev,
                                int rows, bool use_l0_decode_path);
    void ScatterReceivedStage0AuxToTail(bf16* tail_dst_dev, int rows, bool use_l0_decode_path);
    Q4StageState& GetQ4Stage0Slot(uint32_t slot);
    void CaptureQwen4ExpStage(Q4StageState& st, Qwen4ExpBnb4Backend::Session& session,
                              bool sycl_already_idle);
    void CaptureQwen4ExpState(Context& ctx, Qwen4ExpBnb4Backend& target,
                              Qwen4ExpBnb4Backend::Session& session,
                              bool sycl_already_idle = false);
    bool TrySubmitQ4StageL0CopyCapture(Q4StageState& st, Qwen4ExpBnb4Backend::Session& session);
    void WaitStageQ4L0Capture(Q4StageState& st);
    void WaitPendingQ4L0Capture();
    bool TrySubmitQ4StageL0Rollback(Q4StageState& st, Qwen4ExpBnb4Backend::Session& session,
                                    const int32_t* verify_tokens, int commit_len,
                                    int restore_idxk_tail_slots);
    void WaitStageQ4L0Rollback(Q4StageState& st);
    void WaitPendingQ4L0Rollback();
    bool RestoreAndReplayQwen4ExpStage(Q4StageState& st, Qwen4ExpBnb4Backend::Session& session,
                                       const int32_t* verify_tokens, int commit_len,
                                       int restore_idxk_tail_slots);
    bool RestoreAndReplayQwen4ExpState(Context& ctx, Qwen4ExpBnb4Backend& target,
                                       Qwen4ExpBnb4Backend::Session& session,
                                       const int32_t* verify_tokens,
                                       int commit_len,
                                       int restore_idxk_tail_slots = 0);

    Context* ctx_ = nullptr;          // Draft execution Context (PP tail stage, or head when PP=1)
    Context* head_ctx_ = nullptr;     // Head stage Context (for Stage 0 token IDs & sync checks)
    Qwen4ExpBnb4Backend* q4_head_target_ = nullptr;
    Qwen4ExpBnb4Backend* q4_draft_target_ = nullptr;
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

    // Qwen4Exp per-stage GDN + PLE + QSA checkpoint, replay, and cross-stage aux tap buffers
    std::vector<std::unique_ptr<Q4StageState>> q4_stages_;
    std::unique_ptr<Q4StageState> q4_stage0_slot1_;
    size_t q4_state_floats_ = 0;
    size_t q4_conv_floats_ = 0;
    size_t q4_ple_row_floats_ = 0;
    size_t q4_max_gdn_v_dim_ = 0;
    uint8_t* q4_anchor_embed_host_ = nullptr;
    bool q4_mask_embeds_cached_ = false;
    int q4_last_swap_pos_ = 0;

    // MuseGlimmer DFlash2 RAW embedding cache (bypasses embed_norm!)
    Tensor mg_mask_embeds_dev_;
    bf16* mg_anchor_embed_host_ = nullptr;
    bool mg_mask_embeds_cached_ = false;

    // MuseGlimmer BNB4/INT4Sym PP state (drafter co-located on tail stage)
    MuseGlimmerBnb4Backend* muse_head_target_ = nullptr;
    MuseGlimmerBnb4Backend* muse_tail_target_ = nullptr;
    std::vector<std::unique_ptr<MuseStageState>> muse_stages_;
    Tensor muse_head_ids_dev_;
    Tensor muse_head_embeds_dev_;
    bool muse_mask_embeds_cached_ = false;
    bool muse_embed_via_host_ = false;
    Tensor muse_vb_pred_hidden_;
    Tensor muse_vb_logits_;
    Tensor batch_greedy_partials_;
    Tensor batch_greedy_res_dev_;
    ::ops::GreedyResult* batch_greedy_host_ = nullptr;
    int batch_greedy_host_cap_ = 0;
    bool force_reject_all_ = false;
};

} // namespace aila
