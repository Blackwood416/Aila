#include "DFlash2Runtime.hpp"
#include "../ops/DFlash2Ops.hpp"
#include <aurex/ops_hc_moe.hpp>
#include "../ops/GatedDeltaNetOps.hpp"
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

DFlash2Runtime::~DFlash2Runtime() {
    if (ctx_) {
        try { ctx_->synchronize(); } catch (...) {}
        if (greedy_host_) {
            try { ctx_->free_host(greedy_host_); } catch (...) {}
            greedy_host_ = nullptr;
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
    q4_linear_inputs_dev_ = Tensor::allocate(
        ctx, {std::max(1, num_linear), B, target.linear_all_dim_}, aila::DType::bf16);
    runtime_device_bytes_ += q4_ple_conv_ckpt_.size_bytes() + q4_linear_inputs_dev_.size_bytes();

    q4_saved_conv_heads_.assign(static_cast<size_t>(num_layers), 0);
    q4_saved_compressed_blocks_.assign(static_cast<size_t>(num_layers), 0);
    target.ensure_runtime_buffers(ctx, std::max(B, 16));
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
                                      const std::vector<int32_t>& prompt_tokens) {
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
    for (int off = 0; off < total; off += kPrefillChunkCap) {
        const int chunk = std::min(kPrefillChunkCap, total - off);
        const int start_pos = session.CurrentLength();
        ctx.memcpy_h2d(block_ids_dev_.data(), prompt_tokens.data() + off,
                       static_cast<size_t>(chunk) * sizeof(int32_t));
        target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        target.dflash2_capture_.aux_hidden_concat_dev = aux_capture_buf_.data_as<bf16>();
        target.dflash2_capture_.aux_max_rows = kPrefillChunkCap;
        target.dflash2_capture_.linear_inputs_dev = nullptr;
        target.dflash2_capture_.linear_inputs_stride = 0;

        last_logits = &target.Forward(ctx, session, block_ids_dev_.data_as<int>(), chunk,
                                      prompt_tokens.data() + off);

        const auto tc0 = Clock::now();
        draft_.AppendTargetContext(ctx, state, aux_capture_buf_.data_as<bf16>(), start_pos, chunk);
        stats_.prefill_ctx_ms += elapsed_ms(tc0, Clock::now());
    }

    std::vector<int32_t> first_tok;
    GreedyRows(ctx, last_logits->data_as<bf16>(), 1, target.vocab_size(), first_tok);
    return first_tok[0];
}

DFlash2StepResult DFlash2Runtime::StepGreedyQwen35(
    Context& ctx,
    Qwen35HybridBackend& target,
    Qwen35HybridBackend::Session& session,
    DFlash2DraftModel::State& state,
    int32_t anchor_token,
    int max_emit_tokens,
    const std::function<bool(int32_t)>& is_eos) {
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

    std::vector<int32_t> proposals;
    draft_.SelectTokensFromLogits(ctx, pred_hidden_ptr, draft_logits_dev_.data_as<bf16>(),
                                  anchor_token, proposals);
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

    std::vector<int32_t> target_top1;
    GreedyRows(ctx, verify_logits->data_as<bf16>(), B, V, target_top1);
    const auto t5 = Clock::now();

    evaluate_linear_block_verify(proposals, target_top1, B, max_emit_tokens, is_eos, res);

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

void DFlash2Runtime::CaptureQwen4ExpState(Context& ctx,
                                          Qwen4ExpBnb4Backend& target,
                                          Qwen4ExpBnb4Backend::Session& session) {
    q4_saved_len_ = session.currentLength_;
    q4_saved_no_miss_ = session.consecutive_no_miss_layers_;
    q4_saved_ple_tokens_ = session.ple_state_.prev_tokens;
    q4_saved_ple_head_ = session.ple_state_.conv_head;
    if (session.ple_state_.conv_head_dev.valid()) {
        ctx.memcpy_d2h(&q4_saved_ple_head_, session.ple_state_.conv_head_dev.data(),
                       sizeof(q4_saved_ple_head_));
    }
    target.SynchronizeGdnDeviceHeadsToHost(ctx, session);

    int lin_idx = 0;
    const size_t num_layers = target.layers_.size();
    for (size_t l = 0; l < num_layers; ++l) {
        const auto& layer = target.layers_[l];
        auto& lc = session.layerCaches_[l];
        q4_saved_conv_heads_[l] = lc.linear_conv_head;
        q4_saved_compressed_blocks_[l] = lc.num_compressed_blocks;
        if (!layer.is_linear) continue;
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

void DFlash2Runtime::RestoreAndReplayQwen4ExpState(Context& ctx,
                                                   Qwen4ExpBnb4Backend& target,
                                                   Qwen4ExpBnb4Backend::Session& session,
                                                   const int32_t* verify_tokens,
                                                   int commit_len) {
    session.InvalidateMtpRestoreState();
    const int B = draft_.Config().block_size;
    const size_t num_layers = target.layers_.size();
    int lin_idx = 0;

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
        if (!layer.is_linear) continue;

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
}

int32_t DFlash2Runtime::PrefillQwen4Exp(Context& ctx,
                                        Qwen4ExpBnb4Backend& target,
                                        Qwen4ExpBnb4Backend::Session& session,
                                        DFlash2DraftModel::State& state,
                                        const std::vector<int32_t>& prompt_tokens) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("DFlash2Runtime::PrefillQwen4Exp: empty prompt_tokens");
    }
    state.Reset();
    const auto& cfg = draft_.Config();

    struct CaptureGuard {
        Qwen4ExpBnb4Backend& b;
        ~CaptureGuard() { b.dflash2_capture_ = {}; }
    } guard{target};

    Tensor* last_logits = nullptr;
    const int total = static_cast<int>(prompt_tokens.size());
    for (int off = 0; off < total; off += kPrefillChunkCap) {
        const int chunk = std::min(kPrefillChunkCap, total - off);
        const int start_pos = session.CurrentLength();
        const int remaining_after = total - (off + chunk);
        ctx.memcpy_h2d(block_ids_dev_.data(), prompt_tokens.data() + off,
                       static_cast<size_t>(chunk) * sizeof(int32_t));
        target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        target.dflash2_capture_.aux_hidden_concat_dev = aux_capture_buf_.data_as<bf16>();
        target.dflash2_capture_.aux_max_rows = kPrefillChunkCap;
        target.dflash2_capture_.linear_inputs_dev = nullptr;
        target.dflash2_capture_.linear_inputs_stride = 0;

        ForwardOptions opts{SnapshotPolicy::None, remaining_after == 0};
        opts.prefill_remaining = remaining_after;
        opts.host_token_ids = prompt_tokens.data() + off;
        last_logits = &target.Forward(ctx, session, block_ids_dev_.data_as<int>(), chunk, opts);

        const auto tc0 = Clock::now();
        draft_.AppendTargetContext(ctx, state, aux_capture_buf_.data_as<bf16>(), start_pos, chunk);
        stats_.prefill_ctx_ms += elapsed_ms(tc0, Clock::now());
    }

    std::vector<int32_t> first_tok;
    GreedyRows(ctx, last_logits->data_as<bf16>(), 1, target.vocab_size(), first_tok);
    return first_tok[0];
}

DFlash2StepResult DFlash2Runtime::StepGreedyQwen4Exp(
    Context& ctx,
    Qwen4ExpBnb4Backend& target,
    Qwen4ExpBnb4Backend::Session& session,
    DFlash2DraftModel::State& state,
    int32_t anchor_token,
    int max_emit_tokens,
    const std::function<bool(int32_t)>& is_eos) {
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

    // 1. Embed [anchor_token, MASK, ..., MASK] via shared target embedding into buf_.x
    const auto t0 = Clock::now();
    std::vector<int32_t> block_ids_host(static_cast<size_t>(B), cfg.mask_token_id);
    block_ids_host[0] = anchor_token;
    ctx.memcpy_h2d(block_ids_dev_.data(), block_ids_host.data(), static_cast<size_t>(B) * sizeof(int32_t));
    target.ensure_runtime_buffers(ctx, B);
    target.EmbedTokens(ctx, block_ids_dev_.data_as<int>(), B, block_ids_host.data(), nullptr, start_pos);
    if (target.embed_h2d_event_ != sycl::event{}) {
        target.embed_h2d_event_.wait_and_throw();
        target.embed_h2d_event_ = sycl::event{};
    }
    const auto t1 = Clock::now();

    // 2. Run parallel 5-layer DFlash 2 drafter
    Tensor& draft_hidden = draft_.ForwardBlock(ctx, state, target.buf_.x.data_as<bf16>(), start_pos);
    const auto t2 = Clock::now();

    // 3. Project proposal positions [1..B-1] via shared target LM head
    bf16* pred_hidden_ptr = draft_hidden.data_as<bf16>() + H;
    Tensor pred_hidden_view = Tensor::view(ctx, pred_hidden_ptr, {B - 1, H}, aila::DType::bf16);
    (void)target.ForwardLmHead(ctx, pred_hidden_view, draft_logits_dev_, B - 1);
    const auto t3 = Clock::now();

    // 4. Low-rank CandidateSelector greedy path walk
    std::vector<int32_t> proposals;
    draft_.SelectTokensFromLogits(ctx, pred_hidden_ptr, draft_logits_dev_.data_as<bf16>(),
                                  anchor_token, proposals);
    const auto t4 = Clock::now();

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

    bool finished = false;
    constexpr int kVerifyChunk = 4;
    std::vector<int32_t> chunk_top1(kVerifyChunk, 0);
    for (int off = 0; off < B && !finished; off += kVerifyChunk) {
        const int chunk = std::min(kVerifyChunk, B - off);
        const int chunk_start_pos = session.CurrentLength();

        const auto tv0 = Clock::now();
        ctx.memcpy_h2d(block_ids_dev_.data(), verify_ids_host.data() + off,
                       static_cast<size_t>(chunk) * sizeof(int32_t));
        CaptureQwen4ExpState(ctx, target, session);

        Tensor* verify_logits = nullptr;
        {
            struct CaptureGuard {
                Qwen4ExpBnb4Backend& b;
                ~CaptureGuard() { b.dflash2_capture_ = {}; }
            } guard{target};

            target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
            target.dflash2_capture_.aux_hidden_concat_dev = aux_capture_buf_.data_as<bf16>();
            target.dflash2_capture_.aux_max_rows = B;
            target.dflash2_capture_.linear_inputs_dev = q4_linear_inputs_dev_.data_as<bf16>();
            target.dflash2_capture_.linear_inputs_stride = B;

            ForwardOptions opts{SnapshotPolicy::None, true};
            opts.decode_verification = true;
            opts.host_token_ids = verify_ids_host.data() + off;
            verify_logits = &target.ForwardImpl(ctx, session, block_ids_dev_.data_as<int>(), chunk,
                                                /*lastTokenOnly=*/false, opts);
        }

        chunk_top1.resize(static_cast<size_t>(chunk));
        if (!target.ConsumeLastL0ArgmaxRows(chunk, chunk_top1.data())) {
            GreedyRows(ctx, verify_logits->data_as<bf16>(), chunk, V, chunk_top1);
        }
        const auto tv1 = Clock::now();
        step_verify_ms += elapsed_ms(tv0, tv1);

        int chunk_commit = 0;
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
        res.commit_len += chunk_commit;

        const auto tr0 = Clock::now();
        if (chunk_commit < chunk) {
            RestoreAndReplayQwen4ExpState(ctx, target, session, verify_ids_host.data() + off, chunk_commit);
        }
        target.CommitStreamedIndexerTail(ctx, session, chunk_start_pos, chunk_start_pos + chunk_commit);
        const auto tr1 = Clock::now();
        step_rollback_ms += elapsed_ms(tr0, tr1);

        if (chunk_commit > 0) {
            const auto tc0 = Clock::now();
            draft_.AppendTargetContext(ctx, state, aux_capture_buf_.data_as<bf16>(),
                                       chunk_start_pos, chunk_commit);
            const auto tc1 = Clock::now();
            step_ctx_ms += elapsed_ms(tc0, tc1);
        }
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

    return res;
}


void DFlash2Runtime::BeginAuxCapture(Context& ctx, Qwen4ExpBnb4Backend& target, int count) {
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
    target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
    target.dflash2_capture_.aux_hidden_concat_dev = dst;
    target.dflash2_capture_.aux_max_rows = cap;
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
    draft_.AppendTargetContext(ctx, state, src, start_pos, count);
    stats_.prefill_ctx_ms += elapsed_ms(tc0, Clock::now());
    aux_capture_tmp_ = Tensor{};
    aux_capture_active_rows_ = 0;
}

} // namespace aila
