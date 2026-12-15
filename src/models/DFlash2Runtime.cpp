#include "DFlash2Runtime.hpp"
#include "../ops/DFlash2Ops.hpp"
#include <aurex/ops_hc_moe.hpp>
#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>
#include "../ops/GatedDeltaNetOps.hpp"
#include "../ops/Ops.hpp"
#include "../profile/Profiling.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace aila {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void restore_ple_conv_partial(Context& ctx,
                              float* dst_conv,
                              const float* ckpt_conv,
                              int ple_head,
                              int keep_rows,
                              int row_floats) {
    if (!dst_conv || !ckpt_conv || row_floats <= 0) return;
    constexpr int kPleRows = Qwen4ExpPleState::CONV_STATE_LEN; // 9
    for (int row = 0; row < kPleRows; ++row) {
        const int rel = (row - ple_head + kPleRows) % kPleRows;
        if (rel < keep_rows) continue;
        const size_t off = static_cast<size_t>(row) * static_cast<size_t>(row_floats);
        ctx.queue().memcpy(dst_conv + off, ckpt_conv + off,
                           static_cast<size_t>(row_floats) * sizeof(float));
    }
}

void evaluate_linear_block_verify(const std::vector<int32_t>& proposals,
                                  const std::vector<int32_t>& target_top1,
                                  int block_size,
                                  int max_emit_tokens,
                                  const std::function<bool(int32_t)>& is_eos,
                                  DFlash2StepResult& res) {
    res.emitted_tokens.clear();
    res.emitted_tokens.reserve(static_cast<size_t>(std::min(block_size, max_emit_tokens)));
    int accept_len = 0;
    bool terminated = false;
    for (int j = 0; j < block_size - 1; ++j) {
        const int32_t p_j = target_top1[static_cast<size_t>(j)];
        res.emitted_tokens.push_back(p_j);
        res.next_anchor = p_j;
        if (is_eos && is_eos(p_j)) {
            res.stopped_eos = true;
            terminated = true;
            break;
        }
        if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) {
            res.stopped_budget = true;
            terminated = true;
            break;
        }
        if (proposals[static_cast<size_t>(j)] == p_j) {
            accept_len = j + 1;
        } else {
            terminated = true;
            break;
        }
    }
    if (!terminated) {
        const int32_t bonus = target_top1[static_cast<size_t>(block_size - 1)];
        res.emitted_tokens.push_back(bonus);
        res.next_anchor = bonus;
        if (is_eos && is_eos(bonus)) {
            res.stopped_eos = true;
        } else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) {
            res.stopped_budget = true;
        }
    }
    res.accept_len = accept_len;
    res.commit_len = static_cast<int>(res.emitted_tokens.size());
}

} // namespace

std::string DFlash2Stats::FormatSummary() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "[DFlash2 Stats] steps=" << verify_steps
        << " emitted=" << total_emitted
        << " accepted_draft=" << total_accepted_draft
        << " EAL=" << std::setprecision(3) << Eal();
    if (verify_steps > 0 && !pos_accepts.empty()) {
        oss << " pos_acc=[";
        for (size_t i = 0; i < pos_accepts.size(); ++i) {
            if (i) oss << ",";
            oss << std::setprecision(2)
                << (100.0 * static_cast<double>(pos_accepts[i]) / static_cast<double>(verify_steps))
                << "%";
        }
        oss << "]";
    }
    oss << std::setprecision(2)
        << " timing_ms(prefill_ctx=" << prefill_ctx_ms
        << " embed=" << draft_embed_ms
        << " draft=" << draft_forward_ms
        << " draft_lm=" << draft_lmhead_ms
        << " sel=" << selector_ms
        << " verify=" << verify_ms
        << " rollback=" << rollback_ms
        << " ctx_append=" << ctx_append_ms << ")";
    return oss.str();
}


struct DFlash2Runtime::Q4L0CopyCapture {
    aurex::Context* actx = nullptr;
    ze_command_queue_handle_t copy_q = nullptr;
    ze_command_list_handle_t cl = nullptr;
    std::unique_ptr<aurex::EventPool> events;
    uint64_t session_id = 0;
    uint64_t session_gen = 0;
    const void* state_ptr0 = nullptr;
    const void* ple_ptr = nullptr;
    const void* idxk_ptr0 = nullptr;
    bool has_idxk_tail = false;
    bool pending = false;

    void wait_pending() {
        if (!pending) return;
        if (events) (void)zeEventHostSynchronize(events->event(0), UINT64_MAX);
        pending = false;
    }

    ~Q4L0CopyCapture() {
        wait_pending();
        if (copy_q) (void)zeCommandQueueSynchronize(copy_q, UINT64_MAX);
        if (cl) (void)zeCommandListDestroy(cl);
        events.reset();
        if (copy_q) (void)zeCommandQueueDestroy(copy_q);
    }
};

DFlash2Runtime::DFlash2Runtime() = default;

struct DFlash2Runtime::Q4L0RollbackCache {
    static constexpr int kMaxLin = 36;
    aurex::Context* actx = nullptr;
    ze_command_list_handle_t gdn_cl[3]{nullptr, nullptr, nullptr};
    ze_command_list_handle_t ple_row_cl[9]{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    ze_command_list_handle_t idxk_restore_cl[2]{nullptr, nullptr};
    ze_command_list_handle_t signal_cl = nullptr;
    std::unique_ptr<aurex::EventPool> events;
    int* h_conv_heads = nullptr;
    int* d_conv_heads = nullptr;
    bool pending = false;

    uint64_t session_id = 0;
    uint64_t session_gen = 0;
    const void* state_ckpt_ptr = nullptr;
    const void* conv_ckpt_ptr = nullptr;
    const void* ple_ckpt_ptr = nullptr;
    const void* lin_in_ptr = nullptr;
    const void* state_ptr0 = nullptr;
    const void* ple_ptr = nullptr;
    const void* idxk_ptr0 = nullptr;
    const void* idxk_ckpt_ptr = nullptr;
    const void* dummy_out_ptr = nullptr;

    void wait_pending() {
        if (!pending) return;
        if (events) (void)zeEventHostSynchronize(events->event(0), UINT64_MAX);
        pending = false;
    }

    void destroy_cls() {
        wait_pending();
        if (actx) (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX);
        for (int i = 0; i < 3; ++i) {
            if (gdn_cl[i]) { (void)zeCommandListDestroy(gdn_cl[i]); gdn_cl[i] = nullptr; }
        }
        for (int i = 0; i < 9; ++i) {
            if (ple_row_cl[i]) { (void)zeCommandListDestroy(ple_row_cl[i]); ple_row_cl[i] = nullptr; }
        }
        for (int i = 0; i < 2; ++i) {
            if (idxk_restore_cl[i]) { (void)zeCommandListDestroy(idxk_restore_cl[i]); idxk_restore_cl[i] = nullptr; }
        }
        if (signal_cl) { (void)zeCommandListDestroy(signal_cl); signal_cl = nullptr; }
    }

    ~Q4L0RollbackCache() {
        destroy_cls();
        events.reset();
        if (actx) {
            if (h_conv_heads) { (void)zeMemFree(actx->ze_context(), h_conv_heads); h_conv_heads = nullptr; }
            if (d_conv_heads) { (void)zeMemFree(actx->ze_context(), d_conv_heads); d_conv_heads = nullptr; }
        }
    }
};

DFlash2Runtime::~DFlash2Runtime() {
    q4_l0_capture_.reset();
    q4_l0_rollback_.reset();
    if (ctx_) {
        try { ctx_->synchronize(); } catch (...) {}
        if (q4_anchor_embed_host_) {
            try { ctx_->free_host(q4_anchor_embed_host_); } catch (...) {}
            q4_anchor_embed_host_ = nullptr;
        }
        if (greedy_host_) {
            try { ctx_->free_host(greedy_host_); } catch (...) {}
            greedy_host_ = nullptr;
        }
        if (sample_ids_host_) {
            try { ctx_->free_host(sample_ids_host_); } catch (...) {}
            sample_ids_host_ = nullptr;
        }
        if (target_topk_ids_host_) {
            try { ctx_->free_host(target_topk_ids_host_); } catch (...) {}
            target_topk_ids_host_ = nullptr;
        }
        if (target_topk_probs_host_) {
            try { ctx_->free_host(target_topk_probs_host_); } catch (...) {}
            target_topk_probs_host_ = nullptr;
        }
    }
}

void DFlash2Runtime::EnsureCommonBuffers(Context& ctx) {
    const auto& cfg = draft_.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int max_aux_rows = std::max(kPrefillChunkCap, B);
    const int concat_dim = cfg.num_taps() * H;

    aux_capture_buf_ = Tensor::allocate(ctx, {max_aux_rows, concat_dim}, aila::DType::bf16);
    block_ids_dev_ = Tensor::allocate(ctx, {std::max(kPrefillChunkCap, B)}, aila::DType::s32);
    block_embeds_dev_ = Tensor::allocate(ctx, {B, H}, aila::DType::bf16);
    draft_logits_dev_ = Tensor::allocate(ctx, {B - 1, V}, aila::DType::bf16);
    greedy_partials_ = Tensor::allocate(
        ctx, {4 * ::ops::GreedyGroups * static_cast<int64_t>(sizeof(::ops::GreedyResult))},
        aila::DType::u8);
    if (!greedy_host_) {
        greedy_host_ = static_cast<::ops::GreedyResult*>(
            ctx.alloc_host(4 * sizeof(::ops::GreedyResult)));
    }
    const int need_sample_rows = std::max(B, 4);
    if (!sample_ids_host_ || sample_host_max_rows_ < need_sample_rows) {
        if (sample_ids_host_) ctx.free_host(sample_ids_host_);
        if (target_topk_ids_host_) ctx.free_host(target_topk_ids_host_);
        if (target_topk_probs_host_) ctx.free_host(target_topk_probs_host_);
        sample_host_max_rows_ = need_sample_rows;
        sample_ids_host_ = static_cast<int32_t*>(ctx.alloc_host(static_cast<size_t>(need_sample_rows) * sizeof(int32_t)));
        target_topk_ids_host_ = static_cast<int32_t*>(ctx.alloc_host(static_cast<size_t>(need_sample_rows) * 64u * sizeof(int32_t)));
        target_topk_probs_host_ = static_cast<float*>(ctx.alloc_host(static_cast<size_t>(need_sample_rows) * 64u * sizeof(float)));
    }
    runtime_device_bytes_ = aux_capture_buf_.size_bytes() + block_ids_dev_.size_bytes() +
                            block_embeds_dev_.size_bytes() + draft_logits_dev_.size_bytes() +
                            greedy_partials_.size_bytes();
}

void DFlash2Runtime::EnsureQwen35Buffers(Context& ctx, Qwen35HybridBackend& target) {
    const int B = draft_.Config().block_size;
    const int num_layers = target.num_hidden_layers();
    int num_linear = 0;
    for (const auto& layer : target.layers_) {
        if (layer.is_linear) ++num_linear;
    }
    q35_state_floats_ = static_cast<size_t>(target.linear_kv_heads_) *
                        static_cast<size_t>(target.linear_head_dim_) *
                        static_cast<size_t>(target.cfg_.linear_value_head_dim);
    const int conv_rows = std::max(0, target.linear_conv_kernel_dim_ - 1);
    q35_conv_floats_ = static_cast<size_t>(conv_rows) * static_cast<size_t>(target.linear_conv_channels_);

    if (num_linear > 0 && q35_state_floats_ > 0) {
        q35_gdn_state_ckpt_ = Tensor::allocate(
            ctx, {num_linear, static_cast<int64_t>(q35_state_floats_)}, aila::DType::f32);
        runtime_device_bytes_ += q35_gdn_state_ckpt_.size_bytes();
    }
    if (num_linear > 0 && q35_conv_floats_ > 0) {
        q35_gdn_conv_ckpt_ = Tensor::allocate(
            ctx, {num_linear, static_cast<int64_t>(q35_conv_floats_)}, aila::DType::f32);
        runtime_device_bytes_ += q35_gdn_conv_ckpt_.size_bytes();
    }
    if (target.linear_all_dim_ > 0) {
        q35_linear_inputs_dev_ = Tensor::allocate(
            ctx, {num_layers, B, target.linear_all_dim_}, aila::DType::bf16);
        runtime_device_bytes_ += q35_linear_inputs_dev_.size_bytes();
    }
    q35_saved_conv_heads_.assign(static_cast<size_t>(num_layers), 0);
}

void DFlash2Runtime::EnsureQwen4ExpBuffers(Context& ctx, Qwen4ExpBnb4Backend& target) {
    const int B = draft_.Config().block_size;
    const int num_layers = target.num_hidden_layers();
    int num_linear = 0;
    for (const auto& layer : target.layers_) {
        if (layer.is_linear) ++num_linear;
    }
    q4_state_floats_ = static_cast<size_t>(target.linear_kv_heads_) *
                       static_cast<size_t>(target.linear_head_dim_) *
                       static_cast<size_t>(target.linear_head_dim_);
    q4_conv_floats_ = 3u * static_cast<size_t>(target.linear_qkv_dim_);
    q4_ple_row_floats_ = static_cast<size_t>(target.cfg_.hc_count) * static_cast<size_t>(target.hidden_size_);

    if (num_linear > 0) {
        q4_gdn_state_ckpt_ = Tensor::allocate(
            ctx, {num_linear, static_cast<int64_t>(q4_state_floats_)}, aila::DType::f32);
        q4_gdn_conv_ckpt_ = Tensor::allocate(
            ctx, {num_linear, static_cast<int64_t>(q4_conv_floats_)}, aila::DType::f32);
        runtime_device_bytes_ += q4_gdn_state_ckpt_.size_bytes() + q4_gdn_conv_ckpt_.size_bytes();
    }
    q4_ple_conv_ckpt_ = Tensor::allocate(
        ctx, {Qwen4ExpPleState::CONV_STATE_LEN, static_cast<int64_t>(q4_ple_row_floats_)}, aila::DType::f32);
    const int num_full = num_layers - num_linear;
    if (num_full > 0 && target.cfg_.indexer_head_dim > 0) {
        q4_indexer_k_tail_ckpt_ = Tensor::allocate(
            ctx, {num_full, 3, target.cfg_.indexer_head_dim}, aila::DType::bf16);
        runtime_device_bytes_ += q4_indexer_k_tail_ckpt_.size_bytes();
    }
    q4_linear_inputs_dev_ = Tensor::allocate(
        ctx, {std::max(1, num_linear), B, target.linear_all_dim_}, aila::DType::bf16);
    runtime_device_bytes_ += q4_ple_conv_ckpt_.size_bytes() + q4_linear_inputs_dev_.size_bytes();

    q4_saved_conv_heads_.assign(static_cast<size_t>(num_layers), 0);
    q4_saved_compressed_blocks_.assign(static_cast<size_t>(num_layers), 0);
    target.ensure_runtime_buffers(ctx, std::max(B, 16));

    const size_t row_bytes = static_cast<size_t>(draft_.Config().hidden_size) * sizeof(bf16);
    if (!q4_anchor_embed_host_) {
        q4_anchor_embed_host_ = static_cast<uint8_t*>(ctx.alloc_host(row_bytes));
    }
    q4_mask_embeds_cached_ = false;
    const int mask_id = draft_.Config().mask_token_id;
    if (target.embed_host_.valid() && mask_id >= 0 && mask_id < target.embed_host_.shape[0]) {
        std::vector<uint8_t> mask_rows(static_cast<size_t>(B - 1) * row_bytes);
        const uint8_t* src_mask = target.embed_host_.ptr + static_cast<size_t>(mask_id) * row_bytes;
        for (int r = 0; r < B - 1; ++r) {
            std::memcpy(mask_rows.data() + static_cast<size_t>(r) * row_bytes, src_mask, row_bytes);
        }
        ctx.memcpy_h2d(static_cast<uint8_t*>(block_embeds_dev_.data()) + row_bytes,
                       mask_rows.data(), mask_rows.size());
        q4_mask_embeds_cached_ = true;
    }
}

bool DFlash2Runtime::InitQwen35(Context& ctx,
                                Qwen35HybridBackend& target,
                                const std::string& draft_model_dir,
                                const DFlash2LoadOptions& options,
                                std::string* error_message) {
    if (!draft_.Load(ctx, draft_model_dir, options, error_message)) {
        return false;
    }
    if (!ValidateDFlash2AgainstTarget(
            draft_.Config(), target.hidden_size(), target.vocab_size(),
            target.num_hidden_layers(), error_message)) {
        return false;
    }
    ctx_ = &ctx;
    EnsureCommonBuffers(ctx);
    EnsureQwen35Buffers(ctx, target);
    stats_.Reset(draft_.Config().num_proposals());
    AILA_LOG_INFO("[DFlash2Runtime] Initialized for Qwen3.5 target: runtime_scratch=%.1fMB draft_vram=%.1fMB",
                  static_cast<double>(runtime_device_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(draft_.WeightDeviceBytes()) / (1024.0 * 1024.0));
    return true;
}

bool DFlash2Runtime::InitQwen4Exp(Context& ctx,
                                  Qwen4ExpBnb4Backend& target,
                                  const std::string& draft_model_dir,
                                  const DFlash2LoadOptions& options,
                                  std::string* error_message) {
    if (!draft_.Load(ctx, draft_model_dir, options, error_message)) {
        return false;
    }
    if (!ValidateDFlash2AgainstTarget(
            draft_.Config(), target.hidden_size(), target.vocab_size(),
            target.num_hidden_layers(), error_message)) {
        return false;
    }
    if (draft_.Config().block_size > Qwen4ExpPleState::CONV_STATE_LEN) {
        if (error_message) {
            *error_message = "DFlash2 block_size exceeds Qwen4Exp PLE conv ring length (9)";
        }
        return false;
    }
    ctx_ = &ctx;
    EnsureCommonBuffers(ctx);
    EnsureQwen4ExpBuffers(ctx, target);
    target.PrepareDecodeVerification(ctx);
    stats_.Reset(draft_.Config().num_proposals());
    AILA_LOG_INFO("[DFlash2Runtime] Initialized for Qwen4Exp target: runtime_scratch=%.1fMB draft_vram=%.1fMB draft_host=%.1fMB",
                  static_cast<double>(runtime_device_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(draft_.WeightDeviceBytes()) / (1024.0 * 1024.0),
                  static_cast<double>(draft_.WeightHostBytes()) / (1024.0 * 1024.0));
    return true;
}

void DFlash2Runtime::GreedyRows(Context& ctx,
                                const bf16* logits_dev,
                                int rows,
                                int vocab,
                                std::vector<int32_t>& out_ids) {
    out_ids.resize(static_cast<size_t>(rows));
    int done = 0;
    while (done < rows) {
        const int chunk = std::min(4, rows - done);
        auto ev = ::ops::greedy_bf16(
            ctx,
            logits_dev + static_cast<size_t>(done) * static_cast<size_t>(vocab),
            vocab,
            greedy_partials_.data_as<::ops::GreedyResult>(),
            greedy_host_,
            chunk);
        ev.wait_and_throw();
        for (int r = 0; r < chunk; ++r) {
            if (greedy_host_[r].nonfinite || greedy_host_[r].index < 0 || greedy_host_[r].index >= vocab) {
                throw std::runtime_error("DFlash2Runtime::GreedyRows encountered non-finite or invalid logits");
            }
            out_ids[static_cast<size_t>(done + r)] = greedy_host_[r].index;
        }
        done += chunk;
    }
}

void DFlash2Runtime::CaptureQwen35Gdn(Context& ctx,
                                      Qwen35HybridBackend& target,
                                      Qwen35HybridBackend::Session& session) {
    q35_saved_len_ = session.currentLength_;
    int lin_idx = 0;
    const size_t num_layers = target.layers_.size();
    for (size_t l = 0; l < num_layers; ++l) {
        const auto& layer = target.layers_[l];
        auto& lc = session.layerCaches_[l];
        q35_saved_conv_heads_[l] = lc.linear_conv_head;
        if (!layer.is_linear) continue;
        if (lc.linear_state.valid() && q35_gdn_state_ckpt_.valid()) {
            ctx.queue().memcpy(
                q35_gdn_state_ckpt_.data_as<float>() + static_cast<size_t>(lin_idx) * q35_state_floats_,
                lc.linear_state.data(),
                q35_state_floats_ * sizeof(float));
        }
        if (lc.linear_conv_state.valid() && q35_gdn_conv_ckpt_.valid()) {
            ctx.queue().memcpy(
                q35_gdn_conv_ckpt_.data_as<float>() + static_cast<size_t>(lin_idx) * q35_conv_floats_,
                lc.linear_conv_state.data(),
                q35_conv_floats_ * sizeof(float));
        }
        ++lin_idx;
    }
}

void DFlash2Runtime::RestoreAndReplayQwen35Gdn(Context& ctx,
                                               Qwen35HybridBackend& target,
                                               Qwen35HybridBackend::Session& session,
                                               int commit_len) {
    int lin_idx = 0;
    const int B = draft_.Config().block_size;
    const size_t num_layers = target.layers_.size();
    for (size_t l = 0; l < num_layers; ++l) {
        auto& layer = target.layers_[l];
        auto& lc = session.layerCaches_[l];
        lc.linear_conv_head = q35_saved_conv_heads_[l];
        if (!layer.is_linear) continue;
        if (lc.linear_state.valid() && q35_gdn_state_ckpt_.valid()) {
            ctx.queue().memcpy(
                lc.linear_state.data(),
                q35_gdn_state_ckpt_.data_as<float>() + static_cast<size_t>(lin_idx) * q35_state_floats_,
                q35_state_floats_ * sizeof(float));
            lc.device_state_dirty = true;
        }
        if (lc.linear_conv_state.valid() && q35_gdn_conv_ckpt_.valid()) {
            ctx.queue().memcpy(
                lc.linear_conv_state.data(),
                q35_gdn_conv_ckpt_.data_as<float>() + static_cast<size_t>(lin_idx) * q35_conv_floats_,
                q35_conv_floats_ * sizeof(float));
        }
        if (commit_len > 0 && target.use_delta_linear_) {
            bf16* saved_lin_ptr = q35_linear_inputs_dev_.data_as<bf16>() +
                                  l * static_cast<size_t>(B) * static_cast<size_t>(target.linear_all_dim_);
            Tensor lin_view = Tensor::view(ctx, saved_lin_ptr, {commit_len, target.linear_all_dim_}, aila::DType::bf16);
            target.run_linear_delta_prefill_gpu_batched(
                ctx, layer, lc, lin_view, target.buf_.attn_out, commit_len);
        }
        ++lin_idx;
    }
    session.currentLength_ = q35_saved_len_ + commit_len;
}

int32_t DFlash2Runtime::PrefillQwen35(Context& ctx,
                                      Qwen35HybridBackend& target,
                                      Qwen35HybridBackend::Session& session,
                                      DFlash2DraftModel::State& state,
                                      const std::vector<int32_t>& prompt_tokens,
                                      const DFlash2DraftSamplingParams* sampling) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("DFlash2Runtime::PrefillQwen35: empty prompt_tokens");
    }
    state.Reset();
    const auto& cfg = draft_.Config();

    struct CaptureGuard {
        Qwen35HybridBackend& b;
        ~CaptureGuard() { b.dflash2_capture_ = {}; }
    } guard{target};

    Tensor* last_logits = nullptr;
    const int total = static_cast<int>(prompt_tokens.size());
    const int q35_chunk_cap = std::max(16, aila::env::read_int("AILA_Q35_PREFILL_CHUNK", 256));
    const int max_q35_chunk = std::min(total, q35_chunk_cap);
    Tensor q35_ids_tmp;
    Tensor q35_aux_tmp;
    int32_t* q35_ids_ptr = block_ids_dev_.data_as<int32_t>();
    bf16* q35_aux_ptr = aux_capture_buf_.data_as<bf16>();
    int q35_aux_cap = kPrefillChunkCap;
    if (max_q35_chunk > kPrefillChunkCap) {
        q35_ids_tmp = Tensor::allocate(ctx, {max_q35_chunk}, aila::DType::s32);
        q35_aux_tmp = Tensor::allocate(ctx, {max_q35_chunk, cfg.num_taps() * cfg.hidden_size}, aila::DType::bf16);
        q35_ids_ptr = q35_ids_tmp.data_as<int32_t>();
        q35_aux_ptr = q35_aux_tmp.data_as<bf16>();
        q35_aux_cap = max_q35_chunk;
    }
    for (int off = 0; off < total; off += q35_chunk_cap) {
        const int chunk = std::min(q35_chunk_cap, total - off);
        const int start_pos = session.CurrentLength();
        ctx.memcpy_h2d(q35_ids_ptr, prompt_tokens.data() + off,
                       static_cast<size_t>(chunk) * sizeof(int32_t));
        target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        target.dflash2_capture_.aux_hidden_concat_dev = q35_aux_ptr;
        target.dflash2_capture_.aux_max_rows = q35_aux_cap;
        target.dflash2_capture_.linear_inputs_dev = nullptr;
        target.dflash2_capture_.linear_inputs_stride = 0;

        last_logits = &target.Forward(ctx, session, q35_ids_ptr, chunk,
                                      prompt_tokens.data() + off);

        const auto tc0 = Clock::now();
        draft_.AppendTargetContext(ctx, state, q35_aux_ptr, start_pos, chunk);
        stats_.prefill_ctx_ms += elapsed_ms(tc0, Clock::now());
    }
    if (q35_aux_tmp.valid()) {
        draft_.WaitPendingContextSync();
    }

    const int V = target.vocab_size();
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    if (banned) {
        ::ops::mask_banned_logits_bf16(ctx, *last_logits, 1, V, *banned);
    }
    if (sampling && sampling->do_sample && sampling->rng) {
        const int eff_k = (sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k;
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        const float u0 = uniform(*sampling->rng);
        aurex::sample_topk_topp_bf16(
            ctx.aurex(), last_logits->data_as<bf16>(), V,
            sampling->inv_temperature, eff_k, sampling->top_p, u0,
            sample_ids_host_).wait_and_throw();
        return sample_ids_host_[0];
    }
    std::vector<int32_t> first_tok;
    GreedyRows(ctx, last_logits->data_as<bf16>(), 1, V, first_tok);
    return first_tok[0];
}

DFlash2StepResult DFlash2Runtime::StepQwen35(
    Context& ctx,
    Qwen35HybridBackend& target,
    Qwen35HybridBackend::Session& session,
    DFlash2DraftModel::State& state,
    int32_t anchor_token,
    int max_emit_tokens,
    const std::function<bool(int32_t)>& is_eos,
    const DFlash2DraftSamplingParams* sampling) {
    DFlash2StepResult res{};
    if (max_emit_tokens <= 0) {
        res.stopped_budget = true;
        return res;
    }

    const auto& cfg = draft_.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int start_pos = session.CurrentLength();

    const auto t0 = Clock::now();
    std::vector<int32_t> block_ids_host(static_cast<size_t>(B), cfg.mask_token_id);
    block_ids_host[0] = anchor_token;
    ctx.memcpy_h2d(block_ids_dev_.data(), block_ids_host.data(), static_cast<size_t>(B) * sizeof(int32_t));
    target.EmbedTokens(ctx, block_ids_dev_.data_as<int>(), B, block_embeds_dev_, block_ids_host.data());
    const auto t1 = Clock::now();

    Tensor& draft_hidden = draft_.ForwardBlock(ctx, state, block_embeds_dev_.data_as<bf16>(), start_pos);
    const auto t2 = Clock::now();

    bf16* pred_hidden_ptr = draft_hidden.data_as<bf16>() + H;
    Tensor pred_hidden_view = Tensor::view(ctx, pred_hidden_ptr, {B - 1, H}, aila::DType::bf16);
    target.ForwardLmHead(ctx, pred_hidden_view, draft_logits_dev_, B - 1);
    const auto t3 = Clock::now();

    const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    std::vector<int32_t> proposals;
    DFlash2DraftDist draft_dist{};
    draft_.SelectTokensFromLogits(ctx, pred_hidden_ptr, draft_logits_dev_.data_as<bf16>(),
                                  anchor_token, proposals,
                                  (do_sample || banned) ? sampling : nullptr,
                                  do_sample ? &draft_dist : nullptr);
    const auto t4 = Clock::now();

    std::vector<int32_t> verify_ids_host(static_cast<size_t>(B));
    verify_ids_host[0] = anchor_token;
    for (int j = 0; j < B - 1; ++j) {
        verify_ids_host[static_cast<size_t>(j + 1)] = proposals[static_cast<size_t>(j)];
    }
    ctx.memcpy_h2d(block_ids_dev_.data(), verify_ids_host.data(), static_cast<size_t>(B) * sizeof(int32_t));
    CaptureQwen35Gdn(ctx, target, session);

    Tensor* verify_logits = nullptr;
    {
        struct CaptureGuard {
            Qwen35HybridBackend& b;
            ~CaptureGuard() { b.dflash2_capture_ = {}; }
        } guard{target};

        target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        target.dflash2_capture_.aux_hidden_concat_dev = aux_capture_buf_.data_as<bf16>();
        target.dflash2_capture_.aux_max_rows = B;
        target.dflash2_capture_.linear_inputs_dev = q35_linear_inputs_dev_.data_as<bf16>();
        target.dflash2_capture_.linear_inputs_stride = B;

        verify_logits = &target.ForwardLegacyLogits(ctx, session, block_ids_dev_.data_as<int>(), B);
    }

    if (banned) {
        ::ops::mask_banned_logits_bf16(ctx, *verify_logits, B, V, *banned);
    }
    if (do_sample) {
        const int eff_k = (sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k;
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        std::vector<float> u_target(static_cast<size_t>(B), 0.0f);
        for (int r = 0; r < B; ++r) u_target[static_cast<size_t>(r)] = uniform(*sampling->rng);
        aurex::sample_topk_topp_rows_bf16(
            ctx.aurex(), verify_logits->data_as<bf16>(), B, V,
            sampling->inv_temperature, eff_k, sampling->top_p, u_target.data(),
            sample_ids_host_, target_topk_ids_host_, target_topk_probs_host_).wait_and_throw();
        const auto t5_s = Clock::now();
        res.emitted_tokens.clear();
        res.emitted_tokens.reserve(static_cast<size_t>(std::min(B, max_emit_tokens)));
        int accept_len = 0;
        bool terminated = false;
        const int K = draft_dist.top_k;
        for (int j = 0; j < B - 1; ++j) {
            const int32_t x = proposals[static_cast<size_t>(j)];
            const int32_t* t_ids = target_topk_ids_host_ + static_cast<size_t>(j) * static_cast<size_t>(eff_k);
            const float* t_probs = target_topk_probs_host_ + static_cast<size_t>(j) * static_cast<size_t>(eff_k);
            const int d_cnt = (j < static_cast<int>(draft_dist.counts.size())) ? draft_dist.counts[static_cast<size_t>(j)] : 0;
            const int32_t* d_ids = draft_dist.ids.data() + static_cast<size_t>(j) * static_cast<size_t>(K);
            const float* d_probs = draft_dist.probs.data() + static_cast<size_t>(j) * static_cast<size_t>(K);
            float p_x = 0.0f;
            for (int t = 0; t < eff_k; ++t) { if (t_ids[t] == x) { p_x = t_probs[t]; break; } }
            float q_x = 0.0f;
            for (int t = 0; t < d_cnt; ++t) { if (d_ids[t] == x) { q_x = d_probs[t]; break; } }
            const float alpha = (q_x > 0.0f) ? std::min(1.0f, p_x / q_x) : 0.0f;
            if (uniform(*sampling->rng) <= alpha) {
                res.emitted_tokens.push_back(x);
                res.next_anchor = x;
                accept_len = j + 1;
                if (is_eos && is_eos(x)) { res.stopped_eos = true; terminated = true; break; }
                if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) { res.stopped_budget = true; terminated = true; break; }
            } else {
                float res_probs[64]{};
                float res_sum = 0.0f;
                for (int t = 0; t < eff_k; ++t) {
                    const int id = t_ids[t];
                    const float pv = (id >= 0) ? t_probs[t] : 0.0f;
                    float qv = 0.0f;
                    if (id >= 0 && pv > 0.0f) {
                        for (int u = 0; u < d_cnt; ++u) { if (d_ids[u] == id) { qv = d_probs[u]; break; } }
                    }
                    const float rv = std::max(0.0f, pv - qv);
                    res_probs[t] = rv;
                    res_sum += rv;
                }
                int32_t chosen = sample_ids_host_[j];
                if (res_sum > 1e-12f) {
                    const float u_res = uniform(*sampling->rng) * res_sum;
                    float cdf = 0.0f;
                    for (int t = 0; t < eff_k; ++t) {
                        if (res_probs[t] <= 0.0f) continue;
                        cdf += res_probs[t];
                        chosen = t_ids[t];
                        if (u_res <= cdf) break;
                    }
                }
                res.emitted_tokens.push_back(chosen);
                res.next_anchor = chosen;
                if (is_eos && is_eos(chosen)) res.stopped_eos = true;
                else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) res.stopped_budget = true;
                terminated = true;
                break;
            }
        }
        if (!terminated) {
            const int32_t bonus = sample_ids_host_[B - 1];
            res.emitted_tokens.push_back(bonus);
            res.next_anchor = bonus;
            if (is_eos && is_eos(bonus)) res.stopped_eos = true;
            else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) res.stopped_budget = true;
        }
        res.accept_len = accept_len;
        res.commit_len = static_cast<int>(res.emitted_tokens.size());
        (void)t5_s;
    } else {
        std::vector<int32_t> target_top1;
        GreedyRows(ctx, verify_logits->data_as<bf16>(), B, V, target_top1);
        evaluate_linear_block_verify(proposals, target_top1, B, max_emit_tokens, is_eos, res);
    }
    const auto t5 = Clock::now();

    const auto t6 = Clock::now();
    if (res.commit_len < B) {
        RestoreAndReplayQwen35Gdn(ctx, target, session, res.commit_len);
    }
    const auto t7 = Clock::now();

    if (res.commit_len > 0) {
        draft_.AppendTargetContext(ctx, state, aux_capture_buf_.data_as<bf16>(),
                                   start_pos, res.commit_len);
    }
    const auto t8 = Clock::now();

    stats_.verify_steps += 1;
    stats_.total_emitted += static_cast<uint64_t>(res.commit_len);
    stats_.total_accepted_draft += static_cast<uint64_t>(res.accept_len);
    for (int j = 0; j < res.accept_len && j < static_cast<int>(stats_.pos_accepts.size()); ++j) {
        stats_.pos_accepts[static_cast<size_t>(j)] += 1;
    }
    stats_.draft_embed_ms += elapsed_ms(t0, t1);
    stats_.draft_forward_ms += elapsed_ms(t1, t2);
    stats_.draft_lmhead_ms += elapsed_ms(t2, t3);
    stats_.selector_ms += elapsed_ms(t3, t4);
    stats_.verify_ms += elapsed_ms(t4, t5);
    stats_.rollback_ms += elapsed_ms(t6, t7);
    stats_.ctx_append_ms += elapsed_ms(t7, t8);

    return res;
}

// ============================================================================
// Qwen4Exp Target Implementation
// ============================================================================

bool DFlash2Runtime::TrySubmitQ4L0CopyCapture(Context& ctx,
                                              Qwen4ExpBnb4Backend& target,
                                              Qwen4ExpBnb4Backend::Session& session) {
    static const bool s_l0_copy = aila::env::read_flag("AILA_DFLASH2_L0_COPY_CAPTURE", true);
    if (!s_l0_copy) return false;
    auto& actx = ctx.aurex();
    if (!actx.device_info().has_dedicated_copy_engine) return false;
    if (!q4_gdn_state_ckpt_.valid() || !q4_gdn_conv_ckpt_.valid() || !q4_ple_conv_ckpt_.valid()) return false;
    if (!session.ple_state_.conv_state.valid()) return false;

    const void* state_ptr0 = nullptr;
    const void* idxk_ptr0 = nullptr;
    bool has_idxk_tail = false;
    for (size_t l = 0; l < target.layers_.size(); ++l) {
        if (target.layers_[l].is_linear) {
            if (!state_ptr0) state_ptr0 = session.layerCaches_[l].linear_state.data();
        } else {
            auto& lc = session.layerCaches_[l];
            if (lc.indexer_k_tail_only && lc.indexer_k.valid()) {
                has_idxk_tail = true;
                if (!idxk_ptr0) idxk_ptr0 = lc.indexer_k.data();
            }
        }
    }
    if (!state_ptr0) return false;
    if (has_idxk_tail && !q4_indexer_k_tail_ckpt_.valid()) return false;

    if (!q4_l0_capture_) {
        q4_l0_capture_ = std::make_unique<Q4L0CopyCapture>();
        q4_l0_capture_->actx = &actx;
        ze_command_queue_desc_t qd{
            ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr,
            actx.copy_ordinal(), 0, 0,
            ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
            ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
        if (zeCommandQueueCreate(actx.ze_context(), actx.ze_device(), &qd, &q4_l0_capture_->copy_q) != ZE_RESULT_SUCCESS) {
            q4_l0_capture_.reset();
            return false;
        }
        q4_l0_capture_->events = std::make_unique<aurex::EventPool>(actx, 2, true, false);
    }
    auto& cap = *q4_l0_capture_;
    cap.wait_pending();
    WaitPendingQ4L0Rollback();

    const bool valid_cl = cap.cl != nullptr &&
        cap.session_id == session.session_instance_id() &&
        cap.session_gen == session.buffer_generation() &&
        cap.state_ptr0 == state_ptr0 &&
        cap.ple_ptr == session.ple_state_.conv_state.data() &&
        cap.has_idxk_tail == has_idxk_tail &&
        cap.idxk_ptr0 == idxk_ptr0;
    if (!valid_cl) {
        if (cap.cl) {
            (void)zeCommandQueueSynchronize(cap.copy_q, UINT64_MAX);
            (void)zeCommandListDestroy(cap.cl);
            cap.cl = nullptr;
        }
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.copy_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &cap.cl) != ZE_RESULT_SUCCESS) {
            return false;
        }
        const size_t state_bytes = q4_state_floats_ * sizeof(float);
        const size_t conv_bytes = q4_conv_floats_ * sizeof(float);
        int lin_idx = 0;
        for (size_t l = 0; l < target.layers_.size(); ++l) {
            if (!target.layers_[l].is_linear) continue;
            auto& lc = session.layerCaches_[l];
            float* dst_s = q4_gdn_state_ckpt_.data_as<float>() + static_cast<size_t>(lin_idx) * q4_state_floats_;
            float* dst_c = q4_gdn_conv_ckpt_.data_as<float>() + static_cast<size_t>(lin_idx) * q4_conv_floats_;
            if (zeCommandListAppendMemoryCopy(cap.cl, dst_s, lc.linear_state.data(), state_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendMemoryCopy(cap.cl, dst_c, lc.linear_conv_state.data(), conv_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(cap.cl);
                cap.cl = nullptr;
                return false;
            }
            ++lin_idx;
        }
        if (has_idxk_tail) {
            const size_t tail_elems = static_cast<size_t>(3) * static_cast<size_t>(target.cfg_.indexer_head_dim);
            const size_t tail_bytes = tail_elems * sizeof(bf16);
            int full_idx = 0;
            for (size_t l = 0; l < target.layers_.size(); ++l) {
                if (target.layers_[l].is_linear) continue;
                auto& lc = session.layerCaches_[l];
                if (lc.indexer_k_tail_only && lc.indexer_k.valid()) {
                    bf16* dst_k = q4_indexer_k_tail_ckpt_.data_as<bf16>() +
                                  static_cast<size_t>(full_idx) * tail_elems;
                    if (zeCommandListAppendMemoryCopy(cap.cl, dst_k, lc.indexer_k.data(),
                                                      tail_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                        (void)zeCommandListDestroy(cap.cl);
                        cap.cl = nullptr;
                        return false;
                    }
                }
                ++full_idx;
            }
        }
        const size_t ple_bytes = std::min(session.ple_state_.conv_state.size_bytes(),
                                          q4_ple_conv_ckpt_.size_bytes());
        if (zeCommandListAppendMemoryCopy(cap.cl, q4_ple_conv_ckpt_.data(), session.ple_state_.conv_state.data(),
                                          ple_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListAppendBarrier(cap.cl, cap.events->event(0), 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListClose(cap.cl) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(cap.cl);
            cap.cl = nullptr;
            return false;
        }
        cap.session_id = session.session_instance_id();
        cap.session_gen = session.buffer_generation();
        cap.state_ptr0 = state_ptr0;
        cap.ple_ptr = session.ple_state_.conv_state.data();
        cap.has_idxk_tail = has_idxk_tail;
        cap.idxk_ptr0 = idxk_ptr0;
    }
    cap.events->reset(0);
    if (zeCommandQueueExecuteCommandLists(cap.copy_q, 1, &cap.cl, nullptr) != ZE_RESULT_SUCCESS) {
        return false;
    }
    cap.pending = true;
    return true;
}

void DFlash2Runtime::WaitPendingQ4L0Capture() {
    if (q4_l0_capture_) q4_l0_capture_->wait_pending();
}

void DFlash2Runtime::CaptureQwen4ExpState(Context& ctx,
                                          Qwen4ExpBnb4Backend& target,
                                          Qwen4ExpBnb4Backend::Session& session,
                                          bool sycl_already_idle) {
    q4_saved_len_ = session.currentLength_;
    q4_saved_no_miss_ = session.consecutive_no_miss_layers_;
    q4_saved_ple_tokens_ = session.ple_state_.prev_tokens;
    q4_saved_ple_head_ = session.ple_state_.conv_head;
    const bool has_dev_heads = session.ple_state_.conv_head_dev.valid() || session.graph_gdn_state_enabled_;
    if (session.ple_state_.conv_head_dev.valid()) {
        ctx.memcpy_d2h(&q4_saved_ple_head_, session.ple_state_.conv_head_dev.data(),
                       sizeof(q4_saved_ple_head_));
    }
    if (has_dev_heads) {
        target.SynchronizeGdnDeviceHeadsToHost(ctx, session);
    }
    const size_t num_layers = target.layers_.size();
    for (size_t l = 0; l < num_layers; ++l) {
        auto& lc = session.layerCaches_[l];
        q4_saved_conv_heads_[l] = lc.linear_conv_head;
        q4_saved_compressed_blocks_[l] = lc.num_compressed_blocks;
    }
    if (sycl_already_idle && !has_dev_heads && TrySubmitQ4L0CopyCapture(ctx, target, session)) {
        return;
    }

    int lin_idx = 0;
    int full_idx = 0;
    const size_t idxk_tail_elems = static_cast<size_t>(3) * static_cast<size_t>(target.cfg_.indexer_head_dim);
    for (size_t l = 0; l < num_layers; ++l) {
        const auto& layer = target.layers_[l];
        auto& lc = session.layerCaches_[l];
        if (!layer.is_linear) {
            if (lc.indexer_k_tail_only && lc.indexer_k.valid() && q4_indexer_k_tail_ckpt_.valid()) {
                ctx.queue().memcpy(
                    q4_indexer_k_tail_ckpt_.data_as<bf16>() + static_cast<size_t>(full_idx) * idxk_tail_elems,
                    lc.indexer_k.data(),
                    idxk_tail_elems * sizeof(bf16));
            }
            ++full_idx;
            continue;
        }
        if (lc.linear_state.valid() && q4_gdn_state_ckpt_.valid()) {
            ctx.queue().memcpy(
                q4_gdn_state_ckpt_.data_as<float>() + static_cast<size_t>(lin_idx) * q4_state_floats_,
                lc.linear_state.data(),
                q4_state_floats_ * sizeof(float));
        }
        if (lc.linear_conv_state.valid() && q4_gdn_conv_ckpt_.valid()) {
            ctx.queue().memcpy(
                q4_gdn_conv_ckpt_.data_as<float>() + static_cast<size_t>(lin_idx) * q4_conv_floats_,
                lc.linear_conv_state.data(),
                q4_conv_floats_ * sizeof(float));
        }
        ++lin_idx;
    }
    if (session.ple_state_.conv_state.valid() && q4_ple_conv_ckpt_.valid()) {
        const size_t ple_bytes = std::min(session.ple_state_.conv_state.size_bytes(),
                                          q4_ple_conv_ckpt_.size_bytes());
        ctx.queue().memcpy(q4_ple_conv_ckpt_.data(), session.ple_state_.conv_state.data(), ple_bytes);
    }
}

void DFlash2Runtime::WaitPendingQ4L0Rollback() {
    if (q4_l0_rollback_) q4_l0_rollback_->wait_pending();
}

bool DFlash2Runtime::TrySubmitQ4L0Rollback(Context& ctx,
                                           Qwen4ExpBnb4Backend& target,
                                           Qwen4ExpBnb4Backend::Session& session,
                                           const int32_t* verify_tokens,
                                           int commit_len,
                                           int restore_idxk_tail_slots) {
    static const bool s_l0_rollback = aila::env::read_flag("AILA_DFLASH2_L0_ROLLBACK", true);
    if (!s_l0_rollback || commit_len < 1 || commit_len > 3) return false;
    if (restore_idxk_tail_slots < 0 || restore_idxk_tail_slots > 2) return false;
    if (restore_idxk_tail_slots > 0 && !q4_indexer_k_tail_ckpt_.valid()) return false;
    if (session.ple_state_.conv_head_dev.valid() || session.graph_gdn_state_enabled_) return false;
    if (!q4_gdn_state_ckpt_.valid() || !q4_gdn_conv_ckpt_.valid() ||
        !q4_ple_conv_ckpt_.valid() || !q4_linear_inputs_dev_.valid() ||
        !session.ple_state_.conv_state.valid()) {
        return false;
    }

    int num_linear = 0;
    size_t max_gdn_v_dim = 0;
    const void* state_ptr0 = nullptr;
    const void* idxk_ptr0 = nullptr;
    for (size_t l = 0; l < target.layers_.size(); ++l) {
        const auto& layer = target.layers_[l];
        if (!layer.is_linear) {
            auto& lc = session.layerCaches_[l];
            if (!idxk_ptr0 && lc.indexer_k_tail_only && lc.indexer_k.valid()) {
                idxk_ptr0 = lc.indexer_k.data();
            }
            continue;
        }
        if (!::ops::supports_default_grouped_linear_delta_fastpath(
                layer.geom.q_heads, layer.geom.v_heads,
                layer.geom.head_k_dim, layer.geom.head_v_dim,
                layer.geom.kernel, layer.geom.conv_rows)) {
            return false;
        }
        if (layer.geom.conv_rows != 3) return false;
        if (!state_ptr0) state_ptr0 = session.layerCaches_[l].linear_state.data();
        max_gdn_v_dim = std::max(max_gdn_v_dim,
            static_cast<size_t>(layer.geom.v_heads) * static_cast<size_t>(layer.geom.head_v_dim));
        ++num_linear;
    }
    if (num_linear <= 0 || num_linear > Q4L0RollbackCache::kMaxLin || !state_ptr0) return false;
    const size_t per_layer_dummy_elems = static_cast<size_t>(commit_len) * max_gdn_v_dim;
    if (!target.buf_.logits.valid() ||
        static_cast<size_t>(num_linear) * per_layer_dummy_elems > static_cast<size_t>(target.buf_.logits.numel())) {
        return false;
    }

    auto& actx = ctx.aurex();
    if (!q4_l0_rollback_) {
        q4_l0_rollback_ = std::make_unique<Q4L0RollbackCache>();
        q4_l0_rollback_->actx = &actx;
        ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
        ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
        const size_t hbytes = static_cast<size_t>(Q4L0RollbackCache::kMaxLin) * sizeof(int);
        if (zeMemAllocHost(actx.ze_context(), &hdesc, hbytes, 64,
                           reinterpret_cast<void**>(&q4_l0_rollback_->h_conv_heads)) != ZE_RESULT_SUCCESS ||
            zeMemAllocDevice(actx.ze_context(), &mdesc, hbytes, 64, actx.ze_device(),
                             reinterpret_cast<void**>(&q4_l0_rollback_->d_conv_heads)) != ZE_RESULT_SUCCESS) {
            q4_l0_rollback_.reset();
            return false;
        }
        q4_l0_rollback_->events = std::make_unique<aurex::EventPool>(actx, 2, true, false);
    }
    auto& rb = *q4_l0_rollback_;
    const int B = draft_.Config().block_size;
    bf16* dummy_base = target.buf_.logits.data_as<bf16>();
    const int actual_row_floats = static_cast<int>(
        session.ple_state_.conv_state.numel() / Qwen4ExpPleState::CONV_STATE_LEN);
    const bool valid_cache =
        rb.session_id == session.session_instance_id() &&
        rb.session_gen == session.buffer_generation() &&
        rb.state_ckpt_ptr == q4_gdn_state_ckpt_.data() &&
        rb.conv_ckpt_ptr == q4_gdn_conv_ckpt_.data() &&
        rb.ple_ckpt_ptr == q4_ple_conv_ckpt_.data() &&
        rb.lin_in_ptr == q4_linear_inputs_dev_.data() &&
        rb.state_ptr0 == state_ptr0 &&
        rb.ple_ptr == session.ple_state_.conv_state.data() &&
        rb.idxk_ptr0 == idxk_ptr0 &&
        rb.idxk_ckpt_ptr == (q4_indexer_k_tail_ckpt_.valid() ? q4_indexer_k_tail_ckpt_.data() : nullptr) &&
        rb.dummy_out_ptr == dummy_base &&
        rb.ple_row_cl[0] != nullptr;
    if (!valid_cache) {
        rb.destroy_cls();
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        const size_t pleRowBytes = static_cast<size_t>(actual_row_floats) * sizeof(float);
        float* ple_dst = session.ple_state_.conv_state.data_as<float>();
        const float* ple_src = q4_ple_conv_ckpt_.data_as<float>();
        for (int r = 0; r < 9; ++r) {
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(actual_row_floats);
            if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &rb.ple_row_cl[r]) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendMemoryCopy(rb.ple_row_cl[r], ple_dst + off, ple_src + off,
                                              pleRowBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListClose(rb.ple_row_cl[r]) != ZE_RESULT_SUCCESS) {
                rb.destroy_cls();
                return false;
            }
        }
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &rb.signal_cl) != ZE_RESULT_SUCCESS ||
            zeCommandListAppendBarrier(rb.signal_cl, rb.events->event(0), 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListClose(rb.signal_cl) != ZE_RESULT_SUCCESS) {
            rb.destroy_cls();
            return false;
        }
        rb.session_id = session.session_instance_id();
        rb.session_gen = session.buffer_generation();
        rb.state_ckpt_ptr = q4_gdn_state_ckpt_.data();
        rb.conv_ckpt_ptr = q4_gdn_conv_ckpt_.data();
        rb.ple_ckpt_ptr = q4_ple_conv_ckpt_.data();
        rb.lin_in_ptr = q4_linear_inputs_dev_.data();
        rb.state_ptr0 = state_ptr0;
        rb.ple_ptr = session.ple_state_.conv_state.data();
        rb.idxk_ptr0 = idxk_ptr0;
        rb.idxk_ckpt_ptr = q4_indexer_k_tail_ckpt_.valid() ? q4_indexer_k_tail_ckpt_.data() : nullptr;
        rb.dummy_out_ptr = dummy_base;
    }

    ze_command_list_handle_t& gcl = rb.gdn_cl[commit_len - 1];
    if (!gcl) {
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &gcl) != ZE_RESULT_SUCCESS) {
            gcl = nullptr;
            return false;
        }
        const size_t convBytes = q4_conv_floats_ * sizeof(float);
        const size_t headBytes = static_cast<size_t>(num_linear) * sizeof(int);
        if (zeCommandListAppendMemoryCopy(gcl, rb.d_conv_heads, rb.h_conv_heads, headBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
        }
        int li = 0;
        for (size_t l = 0; l < target.layers_.size(); ++l) {
            if (!target.layers_[l].is_linear) continue;
            const float* src_conv = q4_gdn_conv_ckpt_.data_as<float>() + static_cast<size_t>(li) * q4_conv_floats_;
            if (zeCommandListAppendMemoryCopy(gcl, session.layerCaches_[l].linear_conv_state.data(), src_conv, convBytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
            }
            ++li;
        }
        if (zeCommandListAppendBarrier(gcl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
        }
        li = 0;
        for (size_t l = 0; l < target.layers_.size(); ++l) {
            const auto& layer = target.layers_[l];
            if (!layer.is_linear) continue;
            auto& lc = session.layerCaches_[l];
            const float* ckpt_state = q4_gdn_state_ckpt_.data_as<float>() + static_cast<size_t>(li) * q4_state_floats_;
            const bf16* lin_in = q4_linear_inputs_dev_.data_as<bf16>() +
                                 static_cast<size_t>(li) * static_cast<size_t>(B) * static_cast<size_t>(target.linear_all_dim_);
            bf16* dummy_out = dummy_base + static_cast<size_t>(li) * per_layer_dummy_elems;
            if (commit_len == 1) {
                aurex::detail::append_gdn_decode_esimd_bf16_l0(
                    actx, gcl, lin_in,
                    layer.linear_conv1d_weight->data_as<bf16>(),
                    layer.linear_norm_weight->data_as<float>(),
                    layer.linear_A_log->data_as<float>(),
                    layer.linear_dt_bias->data_as<bf16>(),
                    lc.linear_state.data_as<float>(), lc.linear_conv_state.data_as<float>(), dummy_out,
                    0, &rb.d_conv_heads[li],
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale,
                    /*sigmoid_gate=*/true, /*commit_history=*/true,
                    /*state_in=*/ckpt_state);
            } else if (commit_len == 2) {
                aurex::detail::append_gdn_decode_2step_esimd_bf16_l0(
                    actx, gcl, lin_in,
                    layer.linear_conv1d_weight->data_as<bf16>(),
                    layer.linear_norm_weight->data_as<float>(),
                    layer.linear_A_log->data_as<float>(),
                    layer.linear_dt_bias->data_as<bf16>(),
                    lc.linear_state.data_as<float>(), lc.linear_conv_state.data_as<float>(), dummy_out,
                    0, &rb.d_conv_heads[li],
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale,
                    /*sigmoid_gate=*/true, /*commit_history=*/true,
                    /*state_in=*/ckpt_state);
            } else {
                aurex::detail::append_gdn_decode_3step_esimd_bf16_l0(
                    actx, gcl, lin_in,
                    layer.linear_conv1d_weight->data_as<bf16>(),
                    layer.linear_norm_weight->data_as<float>(),
                    layer.linear_A_log->data_as<float>(),
                    layer.linear_dt_bias->data_as<bf16>(),
                    lc.linear_state.data_as<float>(), lc.linear_conv_state.data_as<float>(), dummy_out,
                    0, &rb.d_conv_heads[li],
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale,
                    /*sigmoid_gate=*/true, /*commit_history=*/true,
                    /*state_in=*/ckpt_state);
            }
            ++li;
        }
        if (zeCommandListAppendBarrier(gcl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListClose(gcl) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
        }
    }

    ze_command_list_handle_t idxk_cl = nullptr;
    if (restore_idxk_tail_slots > 0) {
        ze_command_list_handle_t& slot_cl = rb.idxk_restore_cl[restore_idxk_tail_slots - 1];
        if (!slot_cl) {
            ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
            if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &slot_cl) != ZE_RESULT_SUCCESS) {
                return false;
            }
            const size_t ckpt_stride = static_cast<size_t>(3) * static_cast<size_t>(target.cfg_.indexer_head_dim);
            const size_t copy_bytes = static_cast<size_t>(restore_idxk_tail_slots) *
                                      static_cast<size_t>(target.cfg_.indexer_head_dim) * sizeof(bf16);
            int full_idx = 0;
            for (size_t l = 0; l < target.layers_.size(); ++l) {
                if (target.layers_[l].is_linear) continue;
                auto& lc = session.layerCaches_[l];
                if (lc.indexer_k_tail_only && lc.indexer_k.valid()) {
                    const bf16* src_k = q4_indexer_k_tail_ckpt_.data_as<bf16>() +
                                        static_cast<size_t>(full_idx) * ckpt_stride;
                    if (zeCommandListAppendMemoryCopy(slot_cl, lc.indexer_k.data(), src_k,
                                                      copy_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                        (void)zeCommandListDestroy(slot_cl); slot_cl = nullptr; return false;
                    }
                }
                ++full_idx;
            }
            if (zeCommandListAppendBarrier(slot_cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListClose(slot_cl) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(slot_cl); slot_cl = nullptr; return false;
            }
        }
        idxk_cl = slot_cl;
    }

    rb.wait_pending();
    session.InvalidateMtpRestoreState();
    int li = 0;
    for (size_t l = 0; l < target.layers_.size(); ++l) {
        auto& lc = session.layerCaches_[l];
        if (lc.indexer_k_tail_only) {
            const int ratio = target.cfg_.indexer_compress_ratio > 0 ? target.cfg_.indexer_compress_ratio : 4;
            lc.num_compressed_blocks = std::min(lc.num_compressed_blocks, (q4_saved_len_ + commit_len) / ratio);
        } else {
            lc.num_compressed_blocks = q4_saved_compressed_blocks_[l];
        }
        if (target.layers_[l].is_linear) {
            rb.h_conv_heads[li++] = q4_saved_conv_heads_[l] % 3;
            lc.linear_conv_head = (q4_saved_conv_heads_[l] + commit_len) % 3;
            lc.device_state_dirty = true;
            if (lc.linear_conv_head_dev != nullptr) {
                lc.linear_conv_head_device_authority = false;
                lc.linear_conv_head_device_synced = false;
            }
        }
    }
    session.ple_state_.conv_head = (q4_saved_ple_head_ + commit_len) % Qwen4ExpPleState::CONV_STATE_LEN;
    session.ple_state_.prev_tokens = q4_saved_ple_tokens_;
    std::array<int64_t, 256> ngrams{};
    std::array<int, 2> prev{};
    target.ple_.compute_ngram_ids_pure(session.ple_state_, verify_tokens, commit_len, ngrams.data(), prev);
    session.ple_state_.prev_tokens = prev;
    session.currentLength_ = q4_saved_len_ + commit_len;
    session.consecutive_no_miss_layers_ = 0;

    ze_command_list_handle_t exec_cls[12]{};
    uint32_t n_cls = 0;
    exec_cls[n_cls++] = gcl;
    constexpr int kPleRows = Qwen4ExpPleState::CONV_STATE_LEN;
    for (int row = 0; row < kPleRows; ++row) {
        const int rel = (row - q4_saved_ple_head_ + kPleRows) % kPleRows;
        if (rel < commit_len) continue;
        exec_cls[n_cls++] = rb.ple_row_cl[row];
    }
    if (idxk_cl) exec_cls[n_cls++] = idxk_cl;
    exec_cls[n_cls++] = rb.signal_cl;

    rb.events->reset(0);
    if (zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), n_cls, exec_cls, nullptr) != ZE_RESULT_SUCCESS) {
        return false;
    }
    rb.pending = true;
    return true;
}

bool DFlash2Runtime::RestoreAndReplayQwen4ExpState(Context& ctx,
                                                   Qwen4ExpBnb4Backend& target,
                                                   Qwen4ExpBnb4Backend::Session& session,
                                                   const int32_t* verify_tokens,
                                                   int commit_len,
                                                   int restore_idxk_tail_slots) {
    if (TrySubmitQ4L0Rollback(ctx, target, session, verify_tokens, commit_len, restore_idxk_tail_slots)) {
        return true;
    }
    WaitPendingQ4L0Rollback();
    session.InvalidateMtpRestoreState();
    const int B = draft_.Config().block_size;
    const size_t num_layers = target.layers_.size();
    int lin_idx = 0;
    int full_idx = 0;
    const size_t idxk_ckpt_stride = static_cast<size_t>(3) * static_cast<size_t>(target.cfg_.indexer_head_dim);

    for (size_t l = 0; l < num_layers; ++l) {
        auto& layer = target.layers_[l];
        auto& lc = session.layerCaches_[l];
        lc.linear_conv_head = q4_saved_conv_heads_[l];
        if (lc.indexer_k_tail_only) {
            const int ratio = target.cfg_.indexer_compress_ratio > 0 ? target.cfg_.indexer_compress_ratio : 4;
            lc.num_compressed_blocks = std::min(lc.num_compressed_blocks, (q4_saved_len_ + commit_len) / ratio);
        } else {
            lc.num_compressed_blocks = q4_saved_compressed_blocks_[l];
        }
        if (!layer.is_linear) {
            if (restore_idxk_tail_slots > 0 && lc.indexer_k_tail_only && lc.indexer_k.valid() && q4_indexer_k_tail_ckpt_.valid()) {
                const bf16* src_k = q4_indexer_k_tail_ckpt_.data_as<bf16>() +
                                    static_cast<size_t>(full_idx) * idxk_ckpt_stride;
                ctx.queue().memcpy(
                    lc.indexer_k.data(), src_k,
                    static_cast<size_t>(restore_idxk_tail_slots) * static_cast<size_t>(target.cfg_.indexer_head_dim) * sizeof(bf16));
            }
            ++full_idx;
            continue;
        }

        const float* ckpt_state = q4_gdn_state_ckpt_.data_as<float>() +
                                  static_cast<size_t>(lin_idx) * q4_state_floats_;
        const float* ckpt_conv = q4_gdn_conv_ckpt_.data_as<float>() +
                                 static_cast<size_t>(lin_idx) * q4_conv_floats_;
        ctx.queue().memcpy(lc.linear_conv_state.data(), ckpt_conv, q4_conv_floats_ * sizeof(float));

        const bf16* lin_in = q4_linear_inputs_dev_.data_as<bf16>() +
                             static_cast<size_t>(lin_idx) * static_cast<size_t>(B) * static_cast<size_t>(target.linear_all_dim_);
        ::ops::DeltaNetWeights d_weights{
            layer.linear_conv1d_weight->data_as<bf16>(),
            layer.linear_norm_weight->data_as<float>(),
            layer.linear_A_log->data_as<float>(),
            layer.linear_dt_bias->data_as<bf16>()
        };
        ::ops::DeltaNetState d_state{
            lc.linear_state.data_as<float>(),
            lc.linear_conv_state.data_as<float>(),
            lc.linear_conv_head,
            true
        };
        const bool use_esimd_replay =
            (commit_len >= 1 && commit_len <= 3) &&
            ::ops::supports_default_grouped_linear_delta_fastpath(
                layer.geom.q_heads, layer.geom.v_heads,
                layer.geom.head_k_dim, layer.geom.head_v_dim,
                layer.geom.kernel, layer.geom.conv_rows);
        if (use_esimd_replay) {
            if (commit_len == 1) {
                aurex::gdn_decode_esimd_bf16(
                    ctx.aurex(), lin_in, d_weights.conv_weight, d_weights.norm_weight,
                    d_weights.a_log, d_weights.dt_bias, lc.linear_state.data_as<float>(),
                    lc.linear_conv_state.data_as<float>(), target.buf_.attn_out.data_as<bf16>(),
                    d_state.conv_head, nullptr, layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale, /*sigmoid_gate=*/true,
                    /*commit_history=*/true, ckpt_state);
            } else if (commit_len == 2) {
                aurex::gdn_decode_2step_esimd_bf16(
                    ctx.aurex(), lin_in, d_weights.conv_weight, d_weights.norm_weight,
                    d_weights.a_log, d_weights.dt_bias, lc.linear_state.data_as<float>(),
                    lc.linear_conv_state.data_as<float>(), target.buf_.attn_out.data_as<bf16>(),
                    d_state.conv_head, nullptr, layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale, /*sigmoid_gate=*/true,
                    /*commit_history=*/true, ckpt_state);
            } else {
                aurex::gdn_decode_3step_esimd_bf16(
                    ctx.aurex(), lin_in, d_weights.conv_weight, d_weights.norm_weight,
                    d_weights.a_log, d_weights.dt_bias, lc.linear_state.data_as<float>(),
                    lc.linear_conv_state.data_as<float>(), target.buf_.attn_out.data_as<bf16>(),
                    d_state.conv_head, nullptr, layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale, /*sigmoid_gate=*/true,
                    /*commit_history=*/true, ckpt_state);
            }
            lc.linear_conv_head = (d_state.conv_head + commit_len) % layer.geom.conv_rows;
        } else {
            ::ops::run_linear_delta_prefill_gpu_batched(
                ctx, layer.geom, d_weights, d_state,
                lin_in, target.buf_.attn_out.data_as<bf16>(),
                commit_len, /*verify_order=*/false, /*skip_state_out=*/false,
                /*skip_conv_update=*/false, ckpt_state);
            lc.linear_conv_head = d_state.conv_head;
        }
        lc.device_state_dirty = true;
        if (lc.linear_conv_head_dev != nullptr) {
            lc.linear_conv_head_device_authority = false;
            lc.linear_conv_head_device_synced = false;
        }
        ++lin_idx;
    }

    // Restore PLE conv ring rows >= commit_len while keeping rows < commit_len
    if (session.ple_state_.conv_state.valid() && q4_ple_conv_ckpt_.valid()) {
        const int actual_row_floats = static_cast<int>(
            session.ple_state_.conv_state.numel() / Qwen4ExpPleState::CONV_STATE_LEN);
        restore_ple_conv_partial(ctx,
                                 session.ple_state_.conv_state.data_as<float>(),
                                 q4_ple_conv_ckpt_.data_as<float>(),
                                 q4_saved_ple_head_, commit_len, actual_row_floats);
    }
    session.ple_state_.conv_head = (q4_saved_ple_head_ + commit_len) % Qwen4ExpPleState::CONV_STATE_LEN;
    if (session.ple_state_.conv_head_dev.valid()) {
        ctx.memcpy_h2d(session.ple_state_.conv_head_dev.data(), &session.ple_state_.conv_head,
                       sizeof(session.ple_state_.conv_head));
    }
    session.ple_state_.prev_tokens = q4_saved_ple_tokens_;
    std::array<int64_t, 256> ngrams{};
    std::array<int, 2> prev{};
    target.ple_.compute_ngram_ids_pure(session.ple_state_, verify_tokens, commit_len, ngrams.data(), prev);
    session.ple_state_.prev_tokens = prev;

    target.PublishGdnHostHeadsToDevice(ctx, session);
    session.currentLength_ = q4_saved_len_ + commit_len;
    session.consecutive_no_miss_layers_ = 0;
    return false;
}

int32_t DFlash2Runtime::PrefillQwen4Exp(Context& ctx,
                                        Qwen4ExpBnb4Backend& target,
                                        Qwen4ExpBnb4Backend::Session& session,
                                        DFlash2DraftModel::State& state,
                                        const std::vector<int32_t>& prompt_tokens,
                                        const DFlash2DraftSamplingParams* sampling) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("DFlash2Runtime::PrefillQwen4Exp: empty prompt_tokens");
    }
    WaitPendingQ4L0Rollback();
    WaitPendingQ4L0Capture();
    state.Reset();
    q4_last_swap_pos_ = 0;
    const auto& cfg = draft_.Config();

    struct CaptureGuard {
        Qwen4ExpBnb4Backend& b;
        ~CaptureGuard() { b.dflash2_capture_ = {}; }
    } guard{target};

    Tensor* last_logits = nullptr;
    const int total = static_cast<int>(prompt_tokens.size());
    // Align with Qwen4ExpBnb4Backend default prefill chunk (8192 via AILA_Q35_PREFILL_CHUNK).
    const int prefill_chunk_cap = std::max(64, aila::env::read_int("AILA_Q35_PREFILL_CHUNK", 8192));
    const int max_needed_chunk = std::min(total, prefill_chunk_cap);
    const int max_capture_rows = (cfg.sliding_window > 0 && state.kv_capacity > 0)
        ? std::min(max_needed_chunk, state.kv_capacity)
        : max_needed_chunk;
    Tensor prefill_ids_tmp;
    Tensor prefill_aux_tmp;
    int32_t* ids_dev_ptr = block_ids_dev_.data_as<int32_t>();
    bf16* aux_dev_ptr = aux_capture_buf_.data_as<bf16>();
    int aux_cap_rows = kPrefillChunkCap;
    if (max_needed_chunk > kPrefillChunkCap) {
        prefill_ids_tmp = Tensor::allocate(ctx, {max_needed_chunk}, aila::DType::s32);
        ids_dev_ptr = prefill_ids_tmp.data_as<int32_t>();
    }
    if (max_capture_rows > kPrefillChunkCap) {
        prefill_aux_tmp = Tensor::allocate(ctx, {max_capture_rows, cfg.num_taps() * cfg.hidden_size}, aila::DType::bf16);
        aux_dev_ptr = prefill_aux_tmp.data_as<bf16>();
        aux_cap_rows = max_capture_rows;
    }

    for (int off = 0; off < total; off += prefill_chunk_cap) {
        const int chunk = std::min(prefill_chunk_cap, total - off);
        const int start_pos = session.CurrentLength();
        const int remaining_after = total - (off + chunk);
        const int capture_rows = (cfg.sliding_window > 0 && state.kv_capacity > 0)
            ? std::min(chunk, state.kv_capacity)
            : chunk;
        const int capture_off = chunk - capture_rows;
        ctx.memcpy_h2d(ids_dev_ptr, prompt_tokens.data() + off,
                       static_cast<size_t>(chunk) * sizeof(int32_t));
        target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        target.dflash2_capture_.aux_hidden_concat_dev = aux_dev_ptr;
        target.dflash2_capture_.aux_max_rows = aux_cap_rows;
        target.dflash2_capture_.aux_row_offset = capture_off;
        target.dflash2_capture_.linear_inputs_dev = nullptr;
        target.dflash2_capture_.linear_inputs_stride = 0;

        ForwardOptions opts{SnapshotPolicy::None, remaining_after == 0};
        opts.prefill_remaining = remaining_after;
        opts.host_token_ids = prompt_tokens.data() + off;
        last_logits = &target.Forward(ctx, session, ids_dev_ptr, chunk, opts);

        const auto tc0 = Clock::now();
        draft_.AppendTargetContext(ctx, state, aux_dev_ptr, start_pos + capture_off, capture_rows);
        stats_.prefill_ctx_ms += elapsed_ms(tc0, Clock::now());
    }
    if (prefill_aux_tmp.valid()) {
        // Ensure async AppendTargetContext finishes reading transient prefill_aux_tmp before freeing!
        draft_.WaitPendingContextSync();
    }

    const int V = target.vocab_size();
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    if (banned) {
        ::ops::mask_banned_logits_bf16(ctx, *last_logits, 1, V, *banned);
    }
    if (sampling && sampling->do_sample && sampling->rng) {
        const int eff_k = (sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k;
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        const float u0 = uniform(*sampling->rng);
        aurex::sample_topk_topp_bf16(
            ctx.aurex(), last_logits->data_as<bf16>(), V,
            sampling->inv_temperature, eff_k, sampling->top_p, u0,
            sample_ids_host_).wait_and_throw();
        return sample_ids_host_[0];
    }
    std::vector<int32_t> first_tok;
    GreedyRows(ctx, last_logits->data_as<bf16>(), 1, V, first_tok);
    return first_tok[0];
}

DFlash2StepResult DFlash2Runtime::StepQwen4Exp(
    Context& ctx,
    Qwen4ExpBnb4Backend& target,
    Qwen4ExpBnb4Backend::Session& session,
    DFlash2DraftModel::State& state,
    int32_t anchor_token,
    int max_emit_tokens,
    const std::function<bool(int32_t)>& is_eos,
    const DFlash2DraftSamplingParams* sampling) {
    DFlash2StepResult res{};
    if (max_emit_tokens <= 0) {
        res.stopped_budget = true;
        return res;
    }

    const auto& cfg = draft_.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int start_pos = session.CurrentLength();

    // 0. Kick off async Copy Engine GDN/PLE checkpoint capture BEFORE Drafter so it overlaps 100%!
    const auto t0 = Clock::now();
    if (q4_last_step_sycl_rollback_) {
        if (q4_rollback_ev_ != sycl::event{}) {
            q4_rollback_ev_.wait_and_throw();
            q4_rollback_ev_ = sycl::event{};
        } else {
            ctx.synchronize();
        }
        q4_last_step_sycl_rollback_ = false;
    }
    const bool pre_captured_chunk0 = (!session.ple_state_.conv_head_dev.valid() && !session.graph_gdn_state_enabled_);
    if (pre_captured_chunk0) {
        CaptureQwen4ExpState(ctx, target, session, /*sycl_already_idle=*/true);
    }

    const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    const DFlash2DraftSamplingParams* sel_sampling = (do_sample || banned) ? sampling : nullptr;

    // 1-4. Try Monolithic Level Zero Fused Draft + LM Head + TopK + Selector fast path!
    std::vector<int32_t> proposals;
    std::vector<float> draft_margins;
    DFlash2DraftDist draft_dist{};
    bool used_l0_draft = false;
    Clock::time_point t1 = t0, t2 = t0, t3 = t0, t4 = t0;

    {
        DFlash2LmHeadL0Desc lm_desc{};
        if (target.lmHeadNf4Enabled_) {
            lm_desc.kind = DFlash2LmHeadL0Desc::Kind::NF4;
            lm_desc.weight_ptr = target.lm_head_nf4_weight_.data();
            lm_desc.scale_ptr = target.lm_head_nf4_absmax_.data();
            lm_desc.scale_is_bf16 = (target.lm_head_nf4_absmax_.dtype() == aila::DType::bf16);
            lm_desc.group_size = 64;
        } else if (target.lmHeadQ8Enabled_) {
            lm_desc.kind = DFlash2LmHeadL0Desc::Kind::W8A16;
            lm_desc.weight_ptr = target.lm_head_q8_weight_.data();
            lm_desc.scale_ptr = target.lm_head_q8_scale_.data();
            lm_desc.weight_is_u8 = (target.lm_head_q8_weight_.dtype() == aila::DType::u8);
            lm_desc.scale_is_bf16 = (target.lm_head_q8_scale_.dtype() == aila::DType::bf16);
            lm_desc.group_size = 64;
        }

        const bool has_host_anchor = (q4_mask_embeds_cached_ && target.embed_host_.valid() &&
                                      anchor_token >= 0 && anchor_token < target.embed_host_.shape[0]);
        if (lm_desc.kind != DFlash2LmHeadL0Desc::Kind::None && has_host_anchor) {
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
            const bf16* anchor_host_src = reinterpret_cast<const bf16*>(
                target.embed_host_.ptr + static_cast<size_t>(anchor_token) * row_bytes);
            const bf16* mask_dev = block_embeds_dev_.data_as<bf16>() + H;
            t1 = Clock::now();
            used_l0_draft = draft_.TryRunDraftAndSelectL0(
                ctx, state, anchor_host_src, mask_dev, nullptr,
                start_pos, anchor_token, lm_desc, draft_logits_dev_.data_as<bf16>(),
                proposals, &draft_margins, sel_sampling, do_sample ? &draft_dist : nullptr);
            if (used_l0_draft) {
                t2 = Clock::now();
                t3 = t2;
                t4 = t2;
            }
        }
    }

    if (!used_l0_draft) {
        // Fallback: eager SYCL Draft + LM Head + Selector
        bf16* draft_input_embeds = nullptr;
        if (q4_mask_embeds_cached_ && target.embed_host_.valid() && q4_anchor_embed_host_ &&
            anchor_token >= 0 && anchor_token < target.embed_host_.shape[0]) {
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
            std::memcpy(q4_anchor_embed_host_,
                        target.embed_host_.ptr + static_cast<size_t>(anchor_token) * row_bytes,
                        row_bytes);
            (void)ctx.memcpy_h2d_async(block_embeds_dev_.data(), q4_anchor_embed_host_, row_bytes);
            draft_input_embeds = block_embeds_dev_.data_as<bf16>();
        } else {
            std::vector<int32_t> block_ids_host(static_cast<size_t>(B), cfg.mask_token_id);
            block_ids_host[0] = anchor_token;
            ctx.memcpy_h2d(block_ids_dev_.data(), block_ids_host.data(), static_cast<size_t>(B) * sizeof(int32_t));
            target.ensure_runtime_buffers(ctx, B);
            target.EmbedTokens(ctx, block_ids_dev_.data_as<int>(), B, block_ids_host.data(), nullptr, start_pos);
            if (target.embed_h2d_event_ != sycl::event{}) {
                target.embed_h2d_event_.wait_and_throw();
                target.embed_h2d_event_ = sycl::event{};
            }
            draft_input_embeds = target.buf_.x.data_as<bf16>();
        }
        t1 = Clock::now();

        Tensor& draft_hidden = draft_.ForwardBlock(ctx, state, draft_input_embeds, start_pos);
        t2 = Clock::now();

        bf16* pred_hidden_ptr = draft_hidden.data_as<bf16>() + H;
        Tensor pred_hidden_view = Tensor::view(ctx, pred_hidden_ptr, {B - 1, H}, aila::DType::bf16);
        (void)target.ForwardLmHead(ctx, pred_hidden_view, draft_logits_dev_, B - 1);
        t3 = Clock::now();

        draft_.SelectTokensFromLogits(ctx, pred_hidden_ptr, draft_logits_dev_.data_as<bf16>(),
                                      anchor_token, proposals, sel_sampling,
                                      do_sample ? &draft_dist : nullptr, &draft_margins);
        t4 = Clock::now();
    }

    for (int j = 0; j < B - 1; ++j) {
        if (proposals[static_cast<size_t>(j)] < 0 || proposals[static_cast<size_t>(j)] >= V) {
            throw std::runtime_error("DFlash2Runtime: invalid proposal[" + std::to_string(j) + "]=" + std::to_string(proposals[static_cast<size_t>(j)]));
        }
    }
    // 5-8. Chunked 4-row Monolithic L0 Verify with Early Exit!
    std::vector<int32_t> verify_ids_host(static_cast<size_t>(B));
    verify_ids_host[0] = anchor_token;
    for (int j = 0; j < B - 1; ++j) {
        verify_ids_host[static_cast<size_t>(j + 1)] = proposals[static_cast<size_t>(j)];
    }

    res.emitted_tokens.clear();
    res.emitted_tokens.reserve(static_cast<size_t>(B));
    res.accept_len = 0;
    res.commit_len = 0;
    res.stopped_eos = false;
    res.stopped_budget = false;

    double step_verify_ms = 0.0;
    double step_rollback_ms = 0.0;
    double step_ctx_ms = 0.0;

    struct DeferSwapGuard {
        Qwen4ExpBnb4Backend& backend;
        Qwen4ExpBnb4Backend::Session& session;
        Context& ctx;
        int& last_swap_pos;
        DeferSwapGuard(Qwen4ExpBnb4Backend& b, Qwen4ExpBnb4Backend::Session& s, Context& c, int& last_pos)
            : backend(b), session(s), ctx(c), last_swap_pos(last_pos) {
            backend.defer_adaptive_swap_to_caller_ = true;
        }
        ~DeferSwapGuard() {
            backend.defer_adaptive_swap_to_caller_ = false;
            if (backend.pending_adaptive_swap_) {
                static const int s_swap_interval = aila::env::read_int_raw("AILA_DFLASH2_SWAP_INTERVAL", 32);
                const int cur_pos = session.CurrentLength();
                if (s_swap_interval > 0 && (cur_pos < last_swap_pos || (cur_pos - last_swap_pos) >= s_swap_interval)) {
                    last_swap_pos = cur_pos;
                    try { backend.RunPendingAdaptiveSwap(ctx); } catch (...) {}
                } else {
                    backend.pending_adaptive_swap_ = false;
                }
            }
        }
    } deferSwapGuard(target, session, ctx, q4_last_swap_pos_);

    bool finished = false;
    constexpr int kVerifyChunk = 4;
    static const int s_adaptive_chunk = aila::env::read_int_raw("AILA_DFLASH2_ADAPTIVE_CHUNK", 1);
    static const int s_adaptive_chunk3 = aila::env::read_int_raw("AILA_DFLASH2_ADAPTIVE_CHUNK3", 1);
    static const bool s_has_c2_m0 = (std::getenv("AILA_DFLASH2_CHUNK2_M0") != nullptr);
    static const bool s_has_c2_m1 = (std::getenv("AILA_DFLASH2_CHUNK2_M1") != nullptr);
    static const bool s_has_c3_m2 = (std::getenv("AILA_DFLASH2_CHUNK3_M2") != nullptr);
    static const bool s_has_sc2_q0 = (std::getenv("AILA_DFLASH2_SAMPLE_CHUNK2_Q0") != nullptr);
    static const bool s_has_sc2_q01 = (std::getenv("AILA_DFLASH2_SAMPLE_CHUNK2_Q01") != nullptr);
    static const bool s_has_sc3_q012 = (std::getenv("AILA_DFLASH2_SAMPLE_CHUNK3_Q012") != nullptr);
    static const float s_chunk2_m0 = aila::env::read_float("AILA_DFLASH2_CHUNK2_M0", 2.0f);
    static const float s_chunk2_m1 = aila::env::read_float("AILA_DFLASH2_CHUNK2_M1", 1.5f);
    static const float s_chunk3_m2 = aila::env::read_float("AILA_DFLASH2_CHUNK3_M2", 1.5f);
    static const float s_sample_c2_q0 = aila::env::read_float("AILA_DFLASH2_SAMPLE_CHUNK2_Q0", 0.55f);
    static const float s_sample_c2_q01 = aila::env::read_float("AILA_DFLASH2_SAMPLE_CHUNK2_Q01", 0.30f);
    static const float s_sample_c3_q012 = aila::env::read_float("AILA_DFLASH2_SAMPLE_CHUNK3_Q012", 0.25f);
    static const bool s_log_margins = aila::env::read_flag("AILA_DFLASH2_LOG_MARGINS", false);
    // Under low GPU expert residency (<55%), extra verify rows trigger proportionally more
    // cold CPU expert GEMVs; tighten chunk=2/3 promotion thresholds unless user overrides via env.
    const int total_experts = target.cfg_.num_hidden_layers * target.cfg_.num_experts;
    const float gpu_residency = (total_experts > 0 && target.adaptive_cache_.IsAllocated())
        ? (static_cast<float>(target.adaptive_cache_.NumGpuSlots()) / static_cast<float>(total_experts))
        : 1.0f;
    const bool low_residency = (gpu_residency < 0.55f);
    const float eff_c2_m0 = (!s_has_c2_m0 && low_residency) ? 2.8f : s_chunk2_m0;
    const float eff_c2_m1 = (!s_has_c2_m1 && low_residency) ? 2.1f : s_chunk2_m1;
    const float eff_c3_m2 = (!s_has_c3_m2 && low_residency) ? 2.1f : s_chunk3_m2;
    const float eff_sc2_q0 = (!s_has_sc2_q0 && low_residency) ? 0.70f : s_sample_c2_q0;
    const float eff_sc2_q01 = (!s_has_sc2_q01 && low_residency) ? 0.45f : s_sample_c2_q01;
    const float eff_sc3_q012 = (!s_has_sc3_q012 && low_residency) ? 0.40f : s_sample_c3_q012;
    std::vector<int32_t> chunk_top1(kVerifyChunk, 0);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const int eff_k = do_sample ? ((sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k) : 1;

    for (int off = 0; off < B && !finished; ) {
        const int rem_block = B - off;
        const int rem_budget = max_emit_tokens - static_cast<int>(res.emitted_tokens.size());
        int chunk = std::min(kVerifyChunk, rem_block);
        // Never leave a 1-row tail (rows=1 L0 decode does not capture DFlash2 taps).
        if (rem_block - chunk == 1 && chunk > 2) chunk -= 1;
        const bool can_use_2 = (rem_block == 2 || rem_block >= 4);
        const bool can_use_3 = (rem_block == 3 || rem_block >= 5);

        if (rem_budget <= 2 && can_use_2) {
            chunk = 2;
        } else if (rem_budget == 3 && can_use_3) {
            chunk = 3;
        } else if (s_adaptive_chunk > 0 && chunk >= 3 &&
                   static_cast<int>(draft_margins.size()) >= off + 2) {
            if (do_sample) {
                const float q0 = draft_margins[static_cast<size_t>(off)];
                const float q1 = draft_margins[static_cast<size_t>(off + 1)];
                if (can_use_2 && (q0 < eff_sc2_q0 || (q0 * q1) < eff_sc2_q01)) {
                    chunk = 2;
                } else if (s_adaptive_chunk3 > 0 && chunk == 4 && can_use_3 &&
                           static_cast<int>(draft_margins.size()) >= off + 3) {
                    const float q2 = draft_margins[static_cast<size_t>(off + 2)];
                    if ((q0 * q1 * q2) < eff_sc3_q012) {
                        chunk = 3;
                    }
                }
            } else {
                const float m0 = draft_margins[static_cast<size_t>(off)];
                const float m1 = draft_margins[static_cast<size_t>(off + 1)];
                if (can_use_2 && (m0 < eff_c2_m0 || (m0 < eff_c2_m0 * 2.0f && m1 < eff_c2_m1))) {
                    chunk = 2;
                } else if (s_adaptive_chunk3 > 0 && chunk == 4 && can_use_3 &&
                           static_cast<int>(draft_margins.size()) >= off + 3) {
                    const float m2 = draft_margins[static_cast<size_t>(off + 2)];
                    if (m2 < eff_c3_m2) {
                        chunk = 3;
                    }
                }
            }
        }
        const int chunk_start_pos = session.CurrentLength();

        const auto tv0 = Clock::now();
        if (!target.embed_host_.valid()) {
            ctx.memcpy_h2d(block_ids_dev_.data(), verify_ids_host.data() + off,
                           static_cast<size_t>(chunk) * sizeof(int32_t));
        }
        if (off == 0 && pre_captured_chunk0) {
            WaitPendingQ4L0Capture();
        } else {
            CaptureQwen4ExpState(ctx, target, session, /*sycl_already_idle=*/(off > 0));
            WaitPendingQ4L0Capture();
        }

        Tensor* verify_logits = nullptr;
        {
            struct CaptureGuard {
                Qwen4ExpBnb4Backend& b;
                ~CaptureGuard() {
                    b.dflash2_capture_ = {};
                    b.mtp_sycl_idle_for_l0_ = false;
                }
            } guard{target};

            target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
            target.dflash2_capture_.aux_hidden_concat_dev = aux_capture_buf_.data_as<bf16>();
            target.dflash2_capture_.aux_max_rows = B;
            target.dflash2_capture_.linear_inputs_dev = q4_linear_inputs_dev_.data_as<bf16>();
            target.dflash2_capture_.linear_inputs_stride = B;
            target.mtp_sycl_idle_for_l0_ = (off == 0 && used_l0_draft && pre_captured_chunk0 && target.embed_host_.valid());

            ForwardOptions opts{SnapshotPolicy::None, true};
            opts.decode_verification = true;
            opts.host_token_ids = verify_ids_host.data() + off;
            verify_logits = &target.ForwardImpl(ctx, session, block_ids_dev_.data_as<int>(), chunk,
                                                /*lastTokenOnly=*/false, opts);
        }

        int chunk_commit = 0;
        if (banned) {
            ::ops::mask_banned_logits_bf16(ctx, *verify_logits, chunk, V, *banned);
        }
        if (do_sample) {
            std::array<float, kVerifyChunk> u_target{};
            for (int r = 0; r < chunk; ++r) u_target[static_cast<size_t>(r)] = uniform(*sampling->rng);
            aurex::sample_topk_topp_rows_bf16(
                ctx.aurex(), verify_logits->data_as<bf16>(), chunk, V,
                sampling->inv_temperature, eff_k, sampling->top_p, u_target.data(),
                sample_ids_host_, target_topk_ids_host_, target_topk_probs_host_).wait_and_throw();
            const auto tv1 = Clock::now();
            step_verify_ms += elapsed_ms(tv0, tv1);

            const int K = draft_dist.top_k;
            for (int i = 0; i < chunk; ++i) {
                const int global_idx = off + i;
                const bool has_next_draft = (global_idx + 1 < B);
                if (!has_next_draft) {
                    const int32_t bonus = sample_ids_host_[i];
                    res.emitted_tokens.push_back(bonus);
                    chunk_commit = i + 1;
                    if (is_eos && is_eos(bonus)) res.stopped_eos = true;
                    else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) res.stopped_budget = true;
                    finished = true;
                    break;
                }
                const int32_t x = verify_ids_host[static_cast<size_t>(global_idx + 1)];
                const int32_t* t_ids = target_topk_ids_host_ + static_cast<size_t>(i) * static_cast<size_t>(eff_k);
                const float* t_probs = target_topk_probs_host_ + static_cast<size_t>(i) * static_cast<size_t>(eff_k);
                const int d_cnt = (global_idx < static_cast<int>(draft_dist.counts.size()))
                    ? draft_dist.counts[static_cast<size_t>(global_idx)] : 0;
                const int32_t* d_ids = draft_dist.ids.data() + static_cast<size_t>(global_idx) * static_cast<size_t>(K);
                const float* d_probs = draft_dist.probs.data() + static_cast<size_t>(global_idx) * static_cast<size_t>(K);

                float p_x = 0.0f;
                for (int t = 0; t < eff_k; ++t) { if (t_ids[t] == x) { p_x = t_probs[t]; break; } }
                float q_x = 0.0f;
                for (int t = 0; t < d_cnt; ++t) { if (d_ids[t] == x) { q_x = d_probs[t]; break; } }
                const float alpha = (q_x > 0.0f) ? std::min(1.0f, p_x / q_x) : 0.0f;
                if (uniform(*sampling->rng) <= alpha) {
                    res.emitted_tokens.push_back(x);
                    chunk_commit = i + 1;
                    res.accept_len += 1;
                    if (is_eos && is_eos(x)) {
                        res.stopped_eos = true;
                        finished = true;
                        break;
                    }
                    if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) {
                        res.stopped_budget = true;
                        finished = true;
                        break;
                    }
                } else {
                    float res_probs[64]{};
                    float res_sum = 0.0f;
                    for (int t = 0; t < eff_k; ++t) {
                        const int id = t_ids[t];
                        const float pv = (id >= 0) ? t_probs[t] : 0.0f;
                        float qv = 0.0f;
                        if (id >= 0 && pv > 0.0f) {
                            for (int u = 0; u < d_cnt; ++u) { if (d_ids[u] == id) { qv = d_probs[u]; break; } }
                        }
                        const float rv = std::max(0.0f, pv - qv);
                        res_probs[t] = rv;
                        res_sum += rv;
                    }
                    int32_t chosen = sample_ids_host_[i];
                    if (res_sum > 1e-12f) {
                        const float u_res = uniform(*sampling->rng) * res_sum;
                        float cdf = 0.0f;
                        for (int t = 0; t < eff_k; ++t) {
                            if (res_probs[t] <= 0.0f) continue;
                            cdf += res_probs[t];
                            chosen = t_ids[t];
                            if (u_res <= cdf) break;
                        }
                    }
                    res.emitted_tokens.push_back(chosen);
                    chunk_commit = i + 1;
                    if (is_eos && is_eos(chosen)) res.stopped_eos = true;
                    else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) res.stopped_budget = true;
                    finished = true;
                    break;
                }
            }
        } else {
            chunk_top1.resize(static_cast<size_t>(chunk));
            if (banned || !target.ConsumeLastL0ArgmaxRows(chunk, chunk_top1.data())) {
                GreedyRows(ctx, verify_logits->data_as<bf16>(), chunk, V, chunk_top1);
            }
            const auto tv1 = Clock::now();
            step_verify_ms += elapsed_ms(tv0, tv1);

            for (int i = 0; i < chunk; ++i) {
                const int32_t pred = chunk_top1[static_cast<size_t>(i)];
                const int global_idx = off + i;
                const bool has_next_draft = (global_idx + 1 < B);
                const int32_t next_draft = has_next_draft ? verify_ids_host[static_cast<size_t>(global_idx + 1)] : -1;

                res.emitted_tokens.push_back(pred);
                chunk_commit = i + 1;

                if (is_eos && is_eos(pred)) {
                    res.stopped_eos = true;
                    finished = true;
                    break;
                }
                if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) {
                    res.stopped_budget = true;
                    finished = true;
                    break;
                }
                if (has_next_draft && pred == next_draft) {
                    res.accept_len += 1;
                } else {
                    finished = true;
                    break;
                }
            }
        }
        res.commit_len += chunk_commit;

        const bool used_l0_verify = target.last_forward_was_l0_;
        const int idx_ratio = target.cfg_.indexer_compress_ratio > 0 ? target.cfg_.indexer_compress_ratio : 4;
        const int r0 = chunk_start_pos % idx_ratio;
        int restore_idxk_slots = 0;
        if (used_l0_verify && chunk_commit < chunk && r0 > 0 &&
            (r0 + chunk > idx_ratio) && (r0 + chunk_commit < idx_ratio)) {
            for (size_t l = 0; l < target.layers_.size(); ++l) {
                if (!target.layers_[l].is_linear && session.layerCaches_[l].indexer_k_tail_only) {
                    restore_idxk_slots = r0;
                    break;
                }
            }
        }
        const auto tr0 = Clock::now();
        if (chunk_commit < chunk) {
            const bool used_l0_rb = RestoreAndReplayQwen4ExpState(
                ctx, target, session, verify_ids_host.data() + off, chunk_commit, restore_idxk_slots);
            if (!used_l0_rb) {
                q4_rollback_ev_ = ctx.queue().ext_oneapi_submit_barrier();
                q4_last_step_sycl_rollback_ = true;
            }
        }
        if (!used_l0_verify) {
            target.CommitStreamedIndexerTail(ctx, session, chunk_start_pos, chunk_start_pos + chunk_commit);
        }
        const auto tr1 = Clock::now();
        step_rollback_ms += elapsed_ms(tr0, tr1);

        if (chunk_commit > 0) {
            const auto tc0 = Clock::now();
            if (!draft_.TryAppendTargetContextL0(ctx, state, aux_capture_buf_.data_as<bf16>(),
                                                 chunk_start_pos, chunk_commit)) {
                draft_.AppendTargetContext(ctx, state, aux_capture_buf_.data_as<bf16>(),
                                           chunk_start_pos, chunk_commit);
            }
            const auto tc1 = Clock::now();
            step_ctx_ms += elapsed_ms(tc0, tc1);
        }
        off += chunk;
    }
    if (s_log_margins && !draft_margins.empty()) {
        std::ostringstream moss;
        moss << "[DF2Margin] acc=" << res.accept_len << " m=[";
        for (size_t i = 0; i < draft_margins.size(); ++i) {
            if (i) moss << ",";
            moss << std::fixed << std::setprecision(2) << draft_margins[i];
        }
        moss << "]";
        AILA_LOG_INFO("%s", moss.str().c_str());
    }

    if (!res.emitted_tokens.empty()) {
        res.next_anchor = res.emitted_tokens.back();
    }

    stats_.verify_steps += 1;
    stats_.total_emitted += static_cast<uint64_t>(res.commit_len);
    stats_.total_accepted_draft += static_cast<uint64_t>(res.accept_len);
    for (int j = 0; j < res.accept_len && j < static_cast<int>(stats_.pos_accepts.size()); ++j) {
        stats_.pos_accepts[static_cast<size_t>(j)] += 1;
    }
    stats_.draft_embed_ms += elapsed_ms(t0, t1);
    stats_.draft_forward_ms += elapsed_ms(t1, t2);
    stats_.draft_lmhead_ms += elapsed_ms(t2, t3);
    stats_.selector_ms += elapsed_ms(t3, t4);
    stats_.verify_ms += step_verify_ms;
    stats_.rollback_ms += step_rollback_ms;
    stats_.ctx_append_ms += step_ctx_ms;

    if (res.stopped_eos || res.stopped_budget) {
        SyncPendingL0();
    }
    return res;
}


void DFlash2Runtime::SyncPendingL0() {
    WaitPendingQ4L0Rollback();
    WaitPendingQ4L0Capture();
    draft_.WaitPendingContextSync();
    draft_.WaitPendingL0ContextSync();
}

void DFlash2Runtime::SaveSnapshot(Context& ctx, DFlash2DraftModel::State& state) {
    SyncPendingL0();
    draft_.SaveSnapshot(ctx, state);
}

bool DFlash2Runtime::RestoreSnapshot(Context& ctx, DFlash2DraftModel::State& state, int target_len, bool was_valid) {
    SyncPendingL0();
    return draft_.RestoreSnapshot(ctx, state, target_len, was_valid);
}

void DFlash2Runtime::SuspendState(Context& ctx, DFlash2DraftModel::State& state) {
    SyncPendingL0();
    draft_.SuspendState(ctx, state);
}

void DFlash2Runtime::ResumeState(Context& ctx, DFlash2DraftModel::State& state) {
    SyncPendingL0();
    draft_.ResumeState(ctx, state);
}

void DFlash2Runtime::BeginAuxCapture(Context& ctx, Qwen4ExpBnb4Backend& target, int count) {
    if (!IsReady() || count <= 0) return;
    SyncPendingL0();
    const auto& cfg = draft_.Config();
    const int sw_cap = (cfg.sliding_window > 0) ? (cfg.sliding_window + cfg.block_size) : count;
    const int capture_rows = std::min(count, sw_cap);
    const int capture_off = count - capture_rows;
    bf16* dst = aux_capture_buf_.data_as<bf16>();
    int cap = std::max(kPrefillChunkCap, cfg.block_size);
    if (capture_rows > cap) {
        aux_capture_tmp_ = Tensor::allocate(ctx, {capture_rows, cfg.num_taps() * cfg.hidden_size}, aila::DType::bf16);
        dst = aux_capture_tmp_.data_as<bf16>();
        cap = capture_rows;
    } else {
        aux_capture_tmp_ = Tensor{};
    }
    aux_capture_active_rows_ = count;
    aux_capture_row_offset_ = capture_off;
    target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
    target.dflash2_capture_.aux_hidden_concat_dev = dst;
    target.dflash2_capture_.aux_max_rows = cap;
    target.dflash2_capture_.aux_row_offset = capture_off;
    target.dflash2_capture_.linear_inputs_dev = nullptr;
    target.dflash2_capture_.linear_inputs_stride = 0;
}

void DFlash2Runtime::EndAuxCapture(Qwen4ExpBnb4Backend& target) noexcept {
    target.dflash2_capture_ = {};
}

void DFlash2Runtime::BeginAuxCapture(Context& ctx, Qwen35HybridBackend& target, int count) {
    if (!IsReady() || count <= 0) return;
    const auto& cfg = draft_.Config();
    bf16* dst = aux_capture_buf_.data_as<bf16>();
    int cap = std::max(kPrefillChunkCap, cfg.block_size);
    if (count > cap) {
        aux_capture_tmp_ = Tensor::allocate(ctx, {count, cfg.num_taps() * cfg.hidden_size}, aila::DType::bf16);
        dst = aux_capture_tmp_.data_as<bf16>();
        cap = count;
    } else {
        aux_capture_tmp_ = Tensor{};
    }
    aux_capture_active_rows_ = count;
    aux_capture_row_offset_ = 0;
    target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
    target.dflash2_capture_.aux_hidden_concat_dev = dst;
    target.dflash2_capture_.aux_max_rows = cap;
    target.dflash2_capture_.linear_inputs_dev = nullptr;
    target.dflash2_capture_.linear_inputs_stride = 0;
}

void DFlash2Runtime::EndAuxCapture(Qwen35HybridBackend& target) noexcept {
    target.dflash2_capture_ = {};
}

void DFlash2Runtime::CommitAuxCapture(Context& ctx, DFlash2DraftModel::State& state,
                                      int start_pos, int count) {
    if (!IsReady() || count <= 0 || aux_capture_active_rows_ < count) return;
    const bf16* src = aux_capture_tmp_.valid() ? aux_capture_tmp_.data_as<bf16>()
                                               : aux_capture_buf_.data_as<bf16>();
    const auto tc0 = Clock::now();
    const int cap_off = std::clamp(aux_capture_row_offset_, 0, count);
    const int cap_rows = count - cap_off;
    if (cap_rows > 0) {
        draft_.AppendTargetContext(ctx, state, src, start_pos + cap_off, cap_rows);
    }
    if (aux_capture_tmp_.valid()) {
        draft_.WaitPendingContextSync();
        aux_capture_tmp_ = Tensor{};
    }
    stats_.prefill_ctx_ms += elapsed_ms(tc0, Clock::now());
    aux_capture_active_rows_ = 0;
    aux_capture_row_offset_ = 0;
}

} // namespace aila
