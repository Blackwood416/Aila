#include "DFlash2Runtime.hpp"
#include "base/EnvUtils.hpp"
#include "base/ResourceConfig.hpp"
#include "ops/speculative/DFlash2Ops.hpp"
#include <aurex/ops_hc_moe.hpp>
#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>
#include "ops/gdn/GatedDeltaNetOps.hpp"
#include "ops/Ops.hpp"
#include "base/Profiling.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iomanip>
#include <random>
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

void sample_topk_topp_rows_chunked(aurex::Context& ctx,
                                   const bf16* logits,
                                   int rows,
                                   int vocab_size,
                                   float inv_temperature,
                                   int top_k,
                                   float top_p,
                                   const float* random_u_host,
                                   int32_t* d_result,
                                   int32_t* out_topk_ids,
                                   float* out_topk_probs) {
    constexpr int kMaxRowsPerCall = 4;
    if (rows <= 0) return;
    sycl::event last{};
    for (int off = 0; off < rows; off += kMaxRowsPerCall) {
        const int chunk = std::min(kMaxRowsPerCall, rows - off);
        const size_t logits_off = static_cast<size_t>(off) * static_cast<size_t>(vocab_size);
        const size_t topk_off = static_cast<size_t>(off) * static_cast<size_t>(top_k);
        last = aurex::sample_topk_topp_rows_bf16(
            ctx, logits + logits_off, chunk, vocab_size,
            inv_temperature, top_k, top_p, random_u_host + off,
            d_result + off,
            out_topk_ids ? out_topk_ids + topk_off : nullptr,
            out_topk_probs ? out_topk_probs + topk_off : nullptr);
    }
    last.wait_and_throw();
}

void evaluate_sampled_block_verify(
    const std::vector<int32_t>& proposals,
    const DFlash2DraftDist& draft_dist,
    const int32_t* target_topk_ids,
    const float* target_topk_probs,
    const int32_t* sampled_ids,
    int block_size,
    int eff_k,
    int max_emit_tokens,
    const DFlash2DraftSamplingParams* sampling,
    const std::function<bool(int32_t)>& is_eos,
    DFlash2StepResult& res) {
    const int K = draft_dist.top_k;
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    res.emitted_tokens.clear();
    res.emitted_tokens.reserve(static_cast<size_t>(std::min(block_size, max_emit_tokens)));
    int accept_len = 0;
    bool terminated = false;
    for (int j = 0; j < block_size - 1; ++j) {
        const int32_t x = proposals[static_cast<size_t>(j)];
        const int32_t* t_ids = target_topk_ids + static_cast<size_t>(j) * static_cast<size_t>(eff_k);
        const float* t_probs = target_topk_probs + static_cast<size_t>(j) * static_cast<size_t>(eff_k);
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
            std::vector<float> res_probs(static_cast<size_t>(std::max(1, eff_k)), 0.0f);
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
            int32_t chosen = sampled_ids[j];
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
        const int32_t bonus = sampled_ids[block_size - 1];
        res.emitted_tokens.push_back(bonus);
        res.next_anchor = bonus;
        if (is_eos && is_eos(bonus)) res.stopped_eos = true;
        else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) res.stopped_budget = true;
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
    static constexpr int kMaxEntries = 8;
    struct Entry {
        ze_command_list_handle_t cl = nullptr;
        uint64_t last_used = 0;
        uint64_t session_id = 0;
        uint64_t session_gen = 0;
        const void* state_ptr0 = nullptr;
        const void* ple_ptr = nullptr;
        const void* idxk_ptr0 = nullptr;
        bool has_idxk_tail = false;
    };
    aurex::Context* actx = nullptr;
    ze_command_queue_handle_t copy_q = nullptr;
    std::array<Entry, kMaxEntries> entries{};
    uint64_t use_clock = 0;
    std::unique_ptr<aurex::EventPool> events;
    bool pending = false;

    void wait_pending() {
        if (!pending) return;
        if (events) (void)zeEventHostSynchronize(events->event(0), UINT64_MAX);
        pending = false;
    }

    void destroy_entry(Entry& e) {
        if (e.cl) {
            wait_pending();
            if (copy_q) (void)zeCommandQueueSynchronize(copy_q, UINT64_MAX);
            (void)zeCommandListDestroy(e.cl);
            e.cl = nullptr;
        }
        e.session_id = 0;
        e.last_used = 0;
    }

    ~Q4L0CopyCapture() {
        wait_pending();
        if (copy_q) (void)zeCommandQueueSynchronize(copy_q, UINT64_MAX);
        for (auto& e : entries) {
            if (e.cl) { (void)zeCommandListDestroy(e.cl); e.cl = nullptr; }
        }
        events.reset();
        if (copy_q) (void)zeCommandQueueDestroy(copy_q);
    }
};

DFlash2Runtime::DFlash2Runtime() = default;

struct DFlash2Runtime::Q4L0RollbackCache {
    static constexpr int kMaxLin = 36;
    static constexpr int kMaxEntries = 8;
    struct Entry {
        ze_command_list_handle_t gdn_cl[3]{nullptr, nullptr, nullptr};
        ze_command_list_handle_t ple_row_cl[9]{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        ze_command_list_handle_t idxk_restore_cl[2]{nullptr, nullptr};
        uint64_t last_used = 0;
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
        bool valid = false;
    };
    aurex::Context* actx = nullptr;
    std::array<Entry, kMaxEntries> entries{};
    uint64_t use_clock = 0;
    ze_command_list_handle_t signal_cl = nullptr;
    std::unique_ptr<aurex::EventPool> events;
    int* h_conv_heads = nullptr;
    int* d_conv_heads = nullptr;
    bool pending = false;

    void wait_pending() {
        if (!pending) return;
        if (events) (void)zeEventHostSynchronize(events->event(0), UINT64_MAX);
        pending = false;
    }

    void destroy_entry(Entry& e) {
        wait_pending();
        bool any = false;
        for (int i = 0; i < 3; ++i) if (e.gdn_cl[i]) any = true;
        for (int i = 0; i < 9; ++i) if (e.ple_row_cl[i]) any = true;
        for (int i = 0; i < 2; ++i) if (e.idxk_restore_cl[i]) any = true;
        if (any && actx) (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX);
        for (int i = 0; i < 3; ++i) {
            if (e.gdn_cl[i]) { (void)zeCommandListDestroy(e.gdn_cl[i]); e.gdn_cl[i] = nullptr; }
        }
        for (int i = 0; i < 9; ++i) {
            if (e.ple_row_cl[i]) { (void)zeCommandListDestroy(e.ple_row_cl[i]); e.ple_row_cl[i] = nullptr; }
        }
        for (int i = 0; i < 2; ++i) {
            if (e.idxk_restore_cl[i]) { (void)zeCommandListDestroy(e.idxk_restore_cl[i]); e.idxk_restore_cl[i] = nullptr; }
        }
        e.valid = false;
        e.session_id = 0;
        e.last_used = 0;
    }

    void destroy_cls() {
        wait_pending();
        if (actx) (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX);
        for (auto& e : entries) {
            for (int i = 0; i < 3; ++i) {
                if (e.gdn_cl[i]) { (void)zeCommandListDestroy(e.gdn_cl[i]); e.gdn_cl[i] = nullptr; }
            }
            for (int i = 0; i < 9; ++i) {
                if (e.ple_row_cl[i]) { (void)zeCommandListDestroy(e.ple_row_cl[i]); e.ple_row_cl[i] = nullptr; }
            }
            for (int i = 0; i < 2; ++i) {
                if (e.idxk_restore_cl[i]) { (void)zeCommandListDestroy(e.idxk_restore_cl[i]); e.idxk_restore_cl[i] = nullptr; }
            }
            e.valid = false;
            e.session_id = 0;
            e.last_used = 0;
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

struct DFlash2Runtime::Q4StageState {
    Context* ctx = nullptr;
    Qwen4ExpBnb4Backend* backend = nullptr;
    bool is_first_stage = false;
    bool is_last_stage = false;
    int layer_begin = 0;
    int layer_end = 0;
    int num_stage_linear = 0;
    int num_stage_full = 0;
    Tensor gdn_state_ckpt;
    Tensor gdn_conv_ckpt;
    Tensor ple_conv_ckpt;
    Tensor indexer_k_tail_ckpt;
    Tensor linear_inputs_dev;
    Tensor rollback_dummy;
    std::vector<int> saved_conv_heads;
    std::vector<int> saved_compressed_blocks;
    std::array<int, 2> saved_ple_tokens{};
    int saved_ple_head = 0;
    int saved_len = 0;
    int saved_no_miss = 0;
    bool last_step_sycl_rollback = false;
    sycl::event rollback_ev{};
    bool sycl_queue_idle = false;
    std::unique_ptr<Q4L0CopyCapture> l0_capture;
    std::unique_ptr<Q4L0RollbackCache> l0_rollback;

    // Cross-stage DFlash2 tap capture buffers (used only on non-tail stages that own >=1 tap layer).
    std::vector<int> stage_tap_layer_indices;
    std::vector<int> stage_tap_global_slots;
    Tensor stage_aux_buf;      // [B, num_stage_taps * H] bf16 on *ctx
    Tensor stage_aux_tmp;      // transient prefill buffer on *ctx
    Tensor tail_aux_recv_buf;  // [B, num_stage_taps * H] bf16 on *tail_ctx
    Tensor tail_aux_recv_tmp;  // transient prefill recv buffer on *tail_ctx
    Context* tail_ctx = nullptr;
    std::array<ze_command_list_handle_t, 8> tail_scatter_cl{};
    const void* tail_scatter_dst_ptr = nullptr;
    const void* tail_scatter_src_ptr = nullptr;

    void destroy_scatter_cls() noexcept {
        if (tail_ctx) {
            try { tail_ctx->aurex().sync_compute(); } catch (...) {}
        }
        for (auto& c : tail_scatter_cl) {
            if (c) { (void)zeCommandListDestroy(c); c = nullptr; }
        }
        tail_scatter_dst_ptr = nullptr;
        tail_scatter_src_ptr = nullptr;
    }

    ~Q4StageState() {
        destroy_scatter_cls();
        l0_capture.reset();
        l0_rollback.reset();
        if (ctx) {
            try { ctx->synchronize(); } catch (...) {}
        }
    }
};

struct DFlash2Runtime::MuseStageState {
    Context* ctx = nullptr;
    MuseGlimmerBnb4Backend* backend = nullptr;
    bool is_last_stage = false;
    int layer_begin = 0;
    int layer_end = 0;
    std::vector<int> stage_tap_layer_indices;
    std::vector<int> stage_tap_global_slots;
    Tensor stage_aux_buf;
    Tensor stage_aux_buf_s1;
    Tensor stage_aux_tmp;
    Tensor tail_aux_recv_buf;
    Tensor tail_aux_recv_buf_s1;
    Tensor tail_aux_recv_tmp;
};

DFlash2Runtime::~DFlash2Runtime() {
    auto drain_ctx = [](Context* c) {
        if (!c) return;
        try { c->synchronize(); } catch (...) {}
    };
    drain_ctx(ctx_);
    if (head_ctx_ && head_ctx_ != ctx_) drain_ctx(head_ctx_);
    for (const auto& st : muse_stages_) {
        if (st && st->ctx && st->ctx != ctx_ && st->ctx != head_ctx_) drain_ctx(st->ctx);
    }
    muse_stages_.clear();
    q4_stage0_slot1_.reset();
    q4_stages_.clear();
    if (ctx_) {
        try { ctx_->synchronize(); } catch (...) {}
        if (q4_anchor_embed_host_) {
            try { ctx_->free_host(q4_anchor_embed_host_); } catch (...) {}
            q4_anchor_embed_host_ = nullptr;
        }
        if (mg_anchor_embed_host_) {
            try { ctx_->free_host(mg_anchor_embed_host_); } catch (...) {}
            mg_anchor_embed_host_ = nullptr;
        }
        if (greedy_host_) {
            try { ctx_->free_host(greedy_host_); } catch (...) {}
            greedy_host_ = nullptr;
        }
        if (batch_greedy_host_) {
            try { ctx_->free_host(batch_greedy_host_); } catch (...) {}
            batch_greedy_host_ = nullptr;
            batch_greedy_host_cap_ = 0;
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
    const int need_greedy_rows = std::max(B, 4);
    greedy_partials_ = Tensor::allocate(
        ctx, {static_cast<int64_t>(need_greedy_rows) * ::ops::GreedyGroups * static_cast<int64_t>(sizeof(::ops::GreedyResult))},
        aila::DType::u8);
    if (!greedy_host_ || sample_host_max_rows_ < need_greedy_rows) {
        if (greedy_host_) ctx.free_host(greedy_host_);
        greedy_host_ = static_cast<::ops::GreedyResult*>(
            ctx.alloc_host(static_cast<size_t>(need_greedy_rows) * sizeof(::ops::GreedyResult)));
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

void DFlash2Runtime::EnsureQwen4ExpBuffers(Context& head_ctx, Qwen4ExpBnb4Backend& head_target) {
    const auto& cfg = draft_.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int num_layers = head_target.num_hidden_layers();

    q4_state_floats_ = static_cast<size_t>(head_target.linear_kv_heads_) *
                       static_cast<size_t>(head_target.linear_head_dim_) *
                       static_cast<size_t>(head_target.linear_head_dim_);
    q4_conv_floats_ = 3u * static_cast<size_t>(head_target.linear_qkv_dim_);
    q4_ple_row_floats_ = static_cast<size_t>(head_target.cfg_.hc_count) * static_cast<size_t>(head_target.hidden_size_);
    q4_max_gdn_v_dim_ = 0;
    for (const auto& layer : head_target.layers_) {
        if (!layer.is_linear) continue;
        q4_max_gdn_v_dim_ = std::max(
            q4_max_gdn_v_dim_,
            static_cast<size_t>(layer.geom.v_heads) * static_cast<size_t>(layer.geom.head_v_dim));
    }
    if (q4_max_gdn_v_dim_ == 0) {
        q4_max_gdn_v_dim_ = static_cast<size_t>(head_target.linear_kv_heads_) * 128u;
    }

    q4_stages_.clear();
    auto add_stage = [&](Context& sctx, Qwen4ExpBnb4Backend& sb) {
        auto st = std::make_unique<Q4StageState>();
        st->ctx = &sctx;
        st->backend = &sb;
        st->tail_ctx = ctx_;
        st->is_first_stage = sb.pipeline_stage_config().is_first_stage();
        st->is_last_stage = sb.pipeline_stage_config().is_last_stage();
        st->layer_begin = sb.stage_layer_begin();
        st->layer_end = sb.stage_layer_end();
        int n_lin = 0;
        int n_full = 0;
        for (int l = st->layer_begin; l < st->layer_end; ++l) {
            if (sb.layers_[static_cast<size_t>(l)].is_linear) ++n_lin;
            else ++n_full;
        }
        st->num_stage_linear = n_lin;
        st->num_stage_full = n_full;
        if (n_lin > 0) {
            st->gdn_state_ckpt = Tensor::allocate(
                sctx, {n_lin, static_cast<int64_t>(q4_state_floats_)}, aila::DType::f32);
            st->gdn_conv_ckpt = Tensor::allocate(
                sctx, {n_lin, static_cast<int64_t>(q4_conv_floats_)}, aila::DType::f32);
            runtime_device_bytes_ += st->gdn_state_ckpt.size_bytes() + st->gdn_conv_ckpt.size_bytes();
        }
        if (st->is_first_stage) {
            st->ple_conv_ckpt = Tensor::allocate(
                sctx, {Qwen4ExpPleState::CONV_STATE_LEN, static_cast<int64_t>(q4_ple_row_floats_)}, aila::DType::f32);
            runtime_device_bytes_ += st->ple_conv_ckpt.size_bytes();
        }
        if (n_full > 0 && sb.cfg_.indexer_head_dim > 0) {
            st->indexer_k_tail_ckpt = Tensor::allocate(
                sctx, {n_full, 3, sb.cfg_.indexer_head_dim}, aila::DType::bf16);
            runtime_device_bytes_ += st->indexer_k_tail_ckpt.size_bytes();
        }
        st->linear_inputs_dev = Tensor::allocate(
            sctx, {std::max(1, n_lin), B, sb.linear_all_dim_}, aila::DType::bf16);
        const int64_t dummy_elems = static_cast<int64_t>(std::max(1, n_lin)) * 3LL * static_cast<int64_t>(q4_max_gdn_v_dim_);
        st->rollback_dummy = Tensor::allocate(sctx, {dummy_elems}, aila::DType::bf16);
        runtime_device_bytes_ += st->linear_inputs_dev.size_bytes() + st->rollback_dummy.size_bytes();

        st->saved_conv_heads.assign(static_cast<size_t>(num_layers), 0);
        st->saved_compressed_blocks.assign(static_cast<size_t>(num_layers), 0);
        sb.ensure_runtime_buffers(sctx, std::max(B, 16));

        if (!st->is_last_stage) {
            for (int t = 0; t < cfg.num_taps(); ++t) {
                const int tap_l = cfg.capture_layer_indices[static_cast<size_t>(t)];
                if (tap_l >= st->layer_begin && tap_l < st->layer_end) {
                    st->stage_tap_layer_indices.push_back(tap_l);
                    st->stage_tap_global_slots.push_back(t);
                }
            }
            if (!st->stage_tap_layer_indices.empty()) {
                const int nt = static_cast<int>(st->stage_tap_layer_indices.size());
                const int cap_rows = std::max(kPrefillChunkCap, B);
                st->stage_aux_buf = Tensor::allocate(sctx, {cap_rows, nt * H}, aila::DType::bf16);
                st->tail_aux_recv_buf = Tensor::allocate(*ctx_, {cap_rows, nt * H}, aila::DType::bf16);
                runtime_device_bytes_ += st->stage_aux_buf.size_bytes() + st->tail_aux_recv_buf.size_bytes();
            }
        }
        q4_stages_.push_back(std::move(st));
    };

    add_stage(head_ctx, head_target);
    if (head_target.is_pipeline_head()) {
        for (auto& peer : head_target.pp_peers_) {
            add_stage(*peer.ctx, *peer.backend);
        }
        // Keep block_ids_dev_ on Stage 0 (head_ctx) for fallback non-host-embed target forwards.
        block_ids_dev_ = Tensor::allocate(head_ctx, {std::max(kPrefillChunkCap, B)}, aila::DType::s32);
    }

    const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
    if (!q4_anchor_embed_host_) {
        q4_anchor_embed_host_ = static_cast<uint8_t*>(ctx_->alloc_host(row_bytes));
    }
    q4_mask_embeds_cached_ = false;
    const int mask_id = cfg.mask_token_id;
    const bool draft_has_emb = q4_draft_target_->embed_host_.valid() || q4_draft_target_->embed_mlx_host_.valid();
    const auto& emb_src = draft_has_emb ? *q4_draft_target_ : head_target;
    const int64_t emb_vocab = emb_src.embed_host_.valid() ? emb_src.embed_host_.shape[0] : emb_src.embed_mlx_host_.vocab;
    if (emb_vocab > 0 && mask_id >= 0 && mask_id < emb_vocab) {
        std::vector<uint8_t> mask_row(row_bytes);
        if (emb_src.embed_host_.valid()) {
            std::memcpy(mask_row.data(),
                        emb_src.embed_host_.ptr + static_cast<size_t>(mask_id) * row_bytes,
                        row_bytes);
        } else {
            const int words_per_row = H / 8;
            const int groups_per_row = H / 64;
            const uint32_t* w_row = emb_src.embed_mlx_host_.weight + static_cast<size_t>(mask_id) * words_per_row;
            const bf16* s_row = emb_src.embed_mlx_host_.scales + static_cast<size_t>(mask_id) * groups_per_row;
            const bf16* b_row = emb_src.embed_mlx_host_.biases + static_cast<size_t>(mask_id) * groups_per_row;
            auto* dst = reinterpret_cast<bf16*>(mask_row.data());
            for (int g = 0; g < groups_per_row; ++g) {
                const float sc = static_cast<float>(s_row[g]);
                const float bi = static_cast<float>(b_row[g]);
                for (int w = 0; w < 8; ++w) {
                    const uint32_t word = w_row[g * 8 + w];
                    const int base = g * 64 + w * 8;
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t q = (word >> (4 * j)) & 0xFu;
                        dst[base + j] = bf16(static_cast<float>(q) * sc + bi);
                    }
                }
            }
        }
        std::vector<uint8_t> mask_rows(static_cast<size_t>(B - 1) * row_bytes);
        for (int r = 0; r < B - 1; ++r) {
            std::memcpy(mask_rows.data() + static_cast<size_t>(r) * row_bytes, mask_row.data(), row_bytes);
        }
        ctx_->memcpy_h2d(static_cast<uint8_t*>(block_embeds_dev_.data()) + row_bytes,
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
    Context& draft_ctx = target.is_pipeline_head() ? *target.pp_peers_.back().ctx : ctx;
    Qwen4ExpBnb4Backend& draft_target = target.is_pipeline_head() ? *target.pp_peers_.back().backend : target;
    if (!draft_.Load(draft_ctx, draft_model_dir, options, error_message)) {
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
    ctx_ = &draft_ctx;
    head_ctx_ = &ctx;
    q4_head_target_ = &target;
    q4_draft_target_ = &draft_target;
    EnsureCommonBuffers(draft_ctx);
    EnsureQwen4ExpBuffers(ctx, target);
    target.PrepareDecodeVerification(ctx);
    stats_.Reset(draft_.Config().num_proposals());
    AILA_LOG_INFO("[DFlash2Runtime] Initialized for Qwen4Exp target (pp_stages=%zu): runtime_scratch=%.1fMB draft_vram=%.1fMB draft_host=%.1fMB",
                  q4_stages_.size(),
                  static_cast<double>(runtime_device_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(draft_.WeightDeviceBytes()) / (1024.0 * 1024.0),
                  static_cast<double>(draft_.WeightHostBytes()) / (1024.0 * 1024.0));
    return true;
}

bool DFlash2Runtime::InitMuseGlimmer(Context& ctx,
                                     MuseGlimmerBackend& target,
                                     const std::string& draft_model_dir,
                                     const DFlash2LoadOptions& options,
                                     std::string* error_message) {
    if (!draft_.Load(ctx, draft_model_dir, options, error_message)) {
        return false;
    }
    if (!ValidateDFlash2AgainstTarget(
            draft_.Config(), target.TextConfig().hidden_size, target.vocab_size(),
            target.TextConfig().num_hidden_layers, error_message)) {
        return false;
    }
    ctx_ = &ctx;
    head_ctx_ = &ctx;
    EnsureCommonBuffers(ctx);

    const auto& cfg = draft_.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    mg_mask_embeds_dev_ = Tensor::allocate(ctx, {B, H}, aila::DType::bf16);
    runtime_device_bytes_ += mg_mask_embeds_dev_.size_bytes();
    if (!mg_anchor_embed_host_) {
        mg_anchor_embed_host_ = static_cast<bf16*>(ctx.alloc_host(static_cast<size_t>(H) * sizeof(bf16)));
    }
    // Pre-cache RAW mask embeddings (bypassing target embed_norm!) once at init.
    std::vector<int32_t> mask_ids(static_cast<size_t>(B), cfg.mask_token_id);
    std::vector<bf16> mask_rows(static_cast<size_t>(B) * static_cast<size_t>(H));
    target.LookupRawEmbeddingsHost(mask_ids.data(), B, mask_rows.data());
    ctx.memcpy_h2d(mg_mask_embeds_dev_.data(), mask_rows.data(), mask_rows.size() * sizeof(bf16));
    mg_mask_embeds_cached_ = true;

    stats_.Reset(cfg.num_proposals());
    AILA_LOG_INFO("[DFlash2Runtime] Initialized for MuseGlimmer target: runtime_scratch=%.1fMB draft_vram=%.1fMB draft_host=%.1fMB",
                  static_cast<double>(runtime_device_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(draft_.WeightDeviceBytes()) / (1024.0 * 1024.0),
                  static_cast<double>(draft_.WeightHostBytes()) / (1024.0 * 1024.0));
    return true;
}

int32_t DFlash2Runtime::PrefillMuseGlimmer(Context& ctx,
                                           MuseGlimmerBackend& target,
                                           MuseGlimmerBackend::Session& session,
                                           DFlash2DraftModel::State& state,
                                           const std::vector<int32_t>& prompt_tokens,
                                           const DFlash2DraftSamplingParams* sampling) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("DFlash2Runtime::PrefillMuseGlimmer: empty prompt_tokens");
    }
    state.Reset();
    const auto& cfg = draft_.Config();

    struct CaptureGuard {
        MuseGlimmerBackend& b;
        ~CaptureGuard() { b.dflash2_capture_ = {}; }
    } guard{target};

    const int total = static_cast<int>(prompt_tokens.size());
    const int chunk_cap = std::max(16, aila::config::ResolvePrefillChunkSize(512, "AILA_MG_PREFILL_CHUNK"));
    Tensor aux_tmp;
    bf16* aux_ptr = aux_capture_buf_.data_as<bf16>();
    int aux_cap = std::max(kPrefillChunkCap, cfg.block_size);
    if (std::min(total, chunk_cap) > aux_cap) {
        aux_cap = std::min(total, chunk_cap);
        aux_tmp = Tensor::allocate(ctx, {aux_cap, cfg.num_taps() * cfg.hidden_size}, aila::DType::bf16);
        aux_ptr = aux_tmp.data_as<bf16>();
    }

    Tensor* last_logits = nullptr;
    for (int off = 0; off < total; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, total - off);
        const int start_pos = session.CurrentLength();
        const bool is_last = (off + chunk == total);

        ForwardOptions opts{};
        opts.need_logits = is_last;
        opts.host_token_ids = prompt_tokens.data() + off;

        target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        target.dflash2_capture_.aux_hidden_concat_dev = aux_ptr;
        target.dflash2_capture_.aux_max_rows = aux_cap;

        last_logits = &target.Forward(ctx, session, nullptr, chunk, opts);

        const auto tc0 = Clock::now();
        draft_.AppendTargetContext(ctx, state, aux_ptr, start_pos, chunk);
        const auto tc1 = Clock::now();
        stats_.prefill_ctx_ms += elapsed_ms(tc0, tc1);
    }

    const int V = target.vocab_size();
    const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
    const bool has_banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty());
    if (has_banned) {
        ::ops::mask_banned_logits_bf16(ctx, *last_logits, 1, V, *sampling->banned_tokens);
    }
    if (do_sample) {
        const int eff_k = (sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k;
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        float u = uniform(*sampling->rng);
        aurex::sample_topk_topp_rows_bf16(
            ctx.aurex(), last_logits->data_as<bf16>(), 1, V,
            sampling->inv_temperature, eff_k, sampling->top_p, &u,
            sample_ids_host_, target_topk_ids_host_, target_topk_probs_host_).wait_and_throw();
        return sample_ids_host_[0];
    }
    std::vector<int32_t> top1;
    GreedyRows(ctx, last_logits->data_as<bf16>(), 1, V, top1);
    return top1[0];
}

DFlash2StepResult DFlash2Runtime::StepMuseGlimmer(
    Context& ctx,
    MuseGlimmerBackend& target,
    MuseGlimmerBackend::Session& session,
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

    const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;

    // 1. Draft block_size - 1 tokens using RAW target embed_tokens (NO embed_norm!).
    const auto t0 = Clock::now();
    target.LookupRawEmbeddingsHost(&anchor_token, 1, mg_anchor_embed_host_);
    std::vector<int32_t> proposals;
    DFlash2DraftDist draft_dist{};
    const auto t1 = Clock::now();

    const auto lm_desc = target.GetLmHeadL0Desc();
    std::vector<float> draft_margins;
    bool used_l0 = draft_.TryRunDraftAndSelectL0(
        ctx, state,
        mg_anchor_embed_host_,
        mg_mask_embeds_cached_ ? mg_mask_embeds_dev_.data_as<bf16>() : nullptr,
        /*block_embeds_dev_fallback=*/nullptr,
        start_pos, anchor_token, lm_desc,
        draft_logits_dev_.data_as<bf16>(),
        proposals, &draft_margins,
        (do_sample || banned) ? sampling : nullptr,
        do_sample ? &draft_dist : nullptr);
    const auto t2 = Clock::now();
    double t_draft_ms = 0.0, t_lm_ms = 0.0, t_sel_ms = 0.0;
    if (used_l0) {
        t_draft_ms = elapsed_ms(t1, t2);
    } else {
        // Eager fallback: copy anchor row into slot 0 of mg_mask_embeds_dev_ -> ForwardBlock -> raw lm_head -> selector
        ctx.memcpy_h2d(mg_mask_embeds_dev_.data(), mg_anchor_embed_host_, static_cast<size_t>(H) * sizeof(bf16));
        Tensor& draft_hidden = draft_.ForwardBlock(ctx, state, mg_mask_embeds_dev_.data_as<bf16>(), start_pos);
        const auto te2 = Clock::now();
        bf16* pred_hidden_ptr = draft_hidden.data_as<bf16>() + H;
        target.ForwardLmHeadRaw(ctx, pred_hidden_ptr, draft_logits_dev_.data_as<bf16>(), B - 1);
        const auto te3 = Clock::now();
        draft_.SelectTokensFromLogits(
            ctx, pred_hidden_ptr, draft_logits_dev_.data_as<bf16>(),
            anchor_token, proposals,
            (do_sample || banned) ? sampling : nullptr,
            do_sample ? &draft_dist : nullptr,
            &draft_margins);
        const auto te4 = Clock::now();
        t_draft_ms = elapsed_ms(t1, te2);
        t_lm_ms = elapsed_ms(te2, te3);
        t_sel_ms = elapsed_ms(te3, te4);
    }

    // Dynamic confidence-truncated verification length in {4, 8, 12, 16} (100% lossless).
    static const bool s_dyn_vlen = aila::env::read_flag("AILA_MG_DFLASH2_DYN_VLEN", true);
    static const float s_margin_t = aila::env::read_float("AILA_MG_DFLASH2_MARGIN_T", 3.5f);
    static const float s_conf_t = aila::env::read_float("AILA_MG_DFLASH2_CONF_T", 0.45f);
    static const bool s_mg_prof_v = aila::env::read_flag("AILA_MG_PROFILE", false);
    int vlen = B;
    if (s_dyn_vlen && B >= 4) {
        const size_t n_sc = do_sample ? draft_dist.confidences.size() : draft_margins.size();
        if (n_sc >= static_cast<size_t>(B - 1)) {
            const float thr = do_sample ? s_conf_t : s_margin_t;
            const float* sc = do_sample ? draft_dist.confidences.data() : draft_margins.data();
            int first_low = B - 1;
            for (int j = 0; j < B - 1; ++j) {
                if (sc[j] < thr) {
                    first_low = j;
                    break;
                }
            }
            int raw_vlen = std::min(B, first_low + 1);
            if (max_emit_tokens > 0 && raw_vlen > max_emit_tokens) {
                raw_vlen = max_emit_tokens;
            }
            vlen = std::clamp(((raw_vlen + 3) / 4) * 4, 4, B);
        }
    }
    if (s_mg_prof_v) {
        AILA_LOG_INFO("[MG DynVlen] pos=%d vlen=%d m0=%.2f m1=%.2f m2=%.2f m3=%.2f",
                      start_pos, vlen,
                      (draft_margins.size() > 0 ? draft_margins[0] : -1.0f),
                      (draft_margins.size() > 1 ? draft_margins[1] : -1.0f),
                      (draft_margins.size() > 2 ? draft_margins[2] : -1.0f),
                      (draft_margins.size() > 3 ? draft_margins[3] : -1.0f));
    }

    // 2. Verify vlen tokens in ONE target forward pass (capturing aux hidden states).
    const auto tv0 = Clock::now();
    std::vector<int32_t> verify_ids_host(static_cast<size_t>(vlen));
    verify_ids_host[0] = anchor_token;
    for (int j = 0; j < vlen - 1; ++j) {
        verify_ids_host[static_cast<size_t>(j + 1)] = proposals[static_cast<size_t>(j)];
    }

    Tensor* verify_logits = nullptr;
    {
        struct CaptureGuard {
            MuseGlimmerBackend& b;
            ~CaptureGuard() { b.dflash2_capture_ = {}; }
        } guard{target};

        ForwardOptions opts{};
        opts.need_logits = true;
        opts.decode_verification = true;
        opts.host_token_ids = verify_ids_host.data();

        target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        target.dflash2_capture_.aux_hidden_concat_dev = aux_capture_buf_.data_as<bf16>();
        target.dflash2_capture_.aux_max_rows = std::max(kPrefillChunkCap, B);

        verify_logits = &target.Forward(ctx, session, nullptr, vlen, opts);
    }

    if (banned) {
        ::ops::mask_banned_logits_bf16(ctx, *verify_logits, vlen, V, *banned);
    }
    if (do_sample) {
        const int eff_k = (sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k;
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        std::vector<float> u_target(static_cast<size_t>(vlen), 0.0f);
        for (int r = 0; r < vlen; ++r) u_target[static_cast<size_t>(r)] = uniform(*sampling->rng);
        for (int done = 0; done < vlen; ) {
            const int chunk = std::min(4, vlen - done);
            aurex::sample_topk_topp_rows_bf16(
                ctx.aurex(),
                verify_logits->data_as<bf16>() + static_cast<size_t>(done) * static_cast<size_t>(V),
                chunk, V,
                sampling->inv_temperature, eff_k, sampling->top_p,
                u_target.data() + done,
                sample_ids_host_ + done,
                target_topk_ids_host_ + static_cast<size_t>(done) * static_cast<size_t>(eff_k),
                target_topk_probs_host_ + static_cast<size_t>(done) * static_cast<size_t>(eff_k)).wait_and_throw();
            done += chunk;
        }
        res.emitted_tokens.clear();
        res.emitted_tokens.reserve(static_cast<size_t>(std::min(vlen, max_emit_tokens)));
        int accept_len = 0;
        bool terminated = false;
        const int K = draft_dist.top_k;
        for (int j = 0; j < vlen - 1; ++j) {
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
                    float draw = uniform(*sampling->rng) * res_sum;
                    float cdf = 0.0f;
                    for (int t = 0; t < eff_k; ++t) {
                        if (res_probs[t] <= 0.0f) continue;
                        cdf += res_probs[t];
                        if (draw <= cdf) { chosen = t_ids[t]; break; }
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
            const int32_t bonus = sample_ids_host_[vlen - 1];
            res.emitted_tokens.push_back(bonus);
            res.next_anchor = bonus;
            if (is_eos && is_eos(bonus)) res.stopped_eos = true;
            else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) res.stopped_budget = true;
        }
        res.accept_len = accept_len;
        res.commit_len = static_cast<int>(res.emitted_tokens.size());
    } else {
        std::vector<int32_t> target_top1;
        GreedyRows(ctx, verify_logits->data_as<bf16>(), vlen, V, target_top1);
        evaluate_linear_block_verify(proposals, target_top1, vlen, max_emit_tokens, is_eos, res);
    }
    const auto tv1 = Clock::now();

    // 3. O(1) rollback: SWA ring keeps sliding_window + 32 slots, full layers are linear.
    const int target_keep_len = start_pos + res.commit_len;
    target.Truncate(session, target_keep_len);
    const auto tr1 = Clock::now();

    // 4. Append accepted target aux hidden states to draft KV cache.
    if (!draft_.TryAppendTargetContextL0(ctx, state, aux_capture_buf_.data_as<bf16>(),
                                         start_pos, res.commit_len)) {
        draft_.AppendTargetContext(ctx, state, aux_capture_buf_.data_as<bf16>(),
                                   start_pos, res.commit_len);
    }
    const auto tc1 = Clock::now();

    stats_.verify_steps += 1;
    stats_.total_emitted += static_cast<uint64_t>(res.emitted_tokens.size());
    stats_.total_accepted_draft += static_cast<uint64_t>(res.accept_len);
    for (int j = 0; j < res.accept_len && j < static_cast<int>(stats_.pos_accepts.size()); ++j) {
        stats_.pos_accepts[static_cast<size_t>(j)] += 1;
    }
    stats_.draft_embed_ms += elapsed_ms(t0, t1);
    stats_.draft_forward_ms += t_draft_ms;
    stats_.draft_lmhead_ms += t_lm_ms;
    stats_.selector_ms += t_sel_ms;
    stats_.verify_ms += elapsed_ms(tv0, tv1);
    stats_.rollback_ms += elapsed_ms(tv1, tr1);
    stats_.ctx_append_ms += elapsed_ms(tr1, tc1);
    return res;
}

void DFlash2Runtime::GreedyRows(Context& ctx,
                                const bf16* logits_dev,
                                int rows,
                                int vocab,
                                std::vector<int32_t>& out_ids) {
    out_ids.resize(static_cast<size_t>(rows));
    const int cap_rows = std::max(draft_.Config().block_size, 4);
    if (rows > cap_rows) {
        throw std::invalid_argument("DFlash2Runtime::GreedyRows: rows exceeds allocated buffer capacity");
    }
    int done = 0;
    sycl::event last_ev{};
    bool has_ev = false;
    while (done < rows) {
        const int chunk = std::min(4, rows - done);
        last_ev = ::ops::greedy_bf16(
            ctx,
            logits_dev + static_cast<size_t>(done) * static_cast<size_t>(vocab),
            vocab,
            greedy_partials_.data_as<::ops::GreedyResult>() + static_cast<size_t>(done) * ::ops::GreedyGroups,
            greedy_host_ + static_cast<size_t>(done),
            chunk);
        has_ev = true;
        done += chunk;
    }
    if (has_ev) {
        last_ev.wait_and_throw();
    }
    for (int r = 0; r < rows; ++r) {
        if (greedy_host_[r].nonfinite || greedy_host_[r].index < 0 || greedy_host_[r].index >= vocab) {
            throw std::runtime_error("DFlash2Runtime::GreedyRows encountered non-finite or invalid logits");
        }
        out_ids[static_cast<size_t>(r)] = greedy_host_[r].index;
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
    const int q35_chunk_cap = std::max(16, aila::config::ResolvePrefillChunkSize(256, "AILA_Q35_PREFILL_CHUNK"));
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
        if (sample_ids_host_[0] < 0 || sample_ids_host_[0] >= V) {
            throw std::runtime_error("DFlash2 Qwen35 first-token sampling returned nonfinite or invalid logits");
        }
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
        for (int r = 0; r < B; ++r) {
            if (sample_ids_host_[r] < 0 || sample_ids_host_[r] >= V) {
                throw std::runtime_error("DFlash2 Qwen35 verify sampling returned nonfinite or invalid logits");
            }
        }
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

Qwen4ExpBnb4Backend::Session& DFlash2Runtime::Q4StageSession(
    Qwen4ExpBnb4Backend::Session& head_sess, size_t stage_idx) {
    if (stage_idx == 0) return head_sess;
    if (stage_idx - 1 >= head_sess.peer_sessions_.size() || !head_sess.peer_sessions_[stage_idx - 1]) {
        throw std::runtime_error("DFlash2 PP peer session missing");
    }
    return *head_sess.peer_sessions_[stage_idx - 1];
}

void DFlash2Runtime::MergePeerAuxTapsToTail(
    Qwen4ExpBnb4Backend& head_target, bf16* tail_dst_dev, int rows, bool use_l0_decode_path) {
    if (rows <= 0 || q4_stages_.size() <= 1 || !head_target.PipelineChannel()) return;
    const auto& cfg = draft_.Config();
    const int H = cfg.hidden_size;
    const int total_taps = cfg.num_taps();
    Context& dctx = *ctx_;

    for (size_t s = 0; s + 1 < q4_stages_.size(); ++s) {
        auto& st = *q4_stages_[s];
        const int local_taps = static_cast<int>(st.stage_tap_layer_indices.size());
        if (local_taps == 0) continue;

        const bf16* src_stage = st.stage_aux_tmp.valid()
            ? st.stage_aux_tmp.data_as<bf16>()
            : st.stage_aux_buf.data_as<bf16>();
        const size_t copy_bytes = static_cast<size_t>(rows) * static_cast<size_t>(local_taps) *
                                  static_cast<size_t>(H) * sizeof(bf16);

        if (use_l0_decode_path && rows <= 8 && !st.stage_aux_tmp.valid() &&
            tail_dst_dev == aux_capture_buf_.data_as<bf16>()) {
            head_target.PipelineChannel()->CopyDeviceToDevice(
                *st.ctx, src_stage, dctx, st.tail_aux_recv_buf.data(), copy_bytes);

            auto& actx = dctx.aurex();
            const void* src_ptr = st.tail_aux_recv_buf.data();
            if (st.tail_scatter_dst_ptr != tail_dst_dev || st.tail_scatter_src_ptr != src_ptr) {
                st.destroy_scatter_cls();
                st.tail_scatter_dst_ptr = tail_dst_dev;
                st.tail_scatter_src_ptr = src_ptr;
            }
            ze_command_list_handle_t& scl = st.tail_scatter_cl[static_cast<size_t>(rows - 1)];
            if (!scl) {
                ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
                if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &scl) == ZE_RESULT_SUCCESS) {
                    const size_t vec_bytes = static_cast<size_t>(H) * sizeof(bf16);
                    bool ok = true;
                    for (int r = 0; r < rows && ok; ++r) {
                        for (int lt = 0; lt < local_taps && ok; ++lt) {
                            const int gt = st.stage_tap_global_slots[static_cast<size_t>(lt)];
                            bf16* dst_p = tail_dst_dev +
                                (static_cast<size_t>(r) * static_cast<size_t>(total_taps) +
                                 static_cast<size_t>(gt)) * static_cast<size_t>(H);
                            const bf16* src_p = st.tail_aux_recv_buf.data_as<bf16>() +
                                (static_cast<size_t>(r) * static_cast<size_t>(local_taps) +
                                 static_cast<size_t>(lt)) * static_cast<size_t>(H);
                            if (zeCommandListAppendMemoryCopy(scl, dst_p, src_p, vec_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                                ok = false;
                            }
                        }
                    }
                    if (!ok ||
                        zeCommandListAppendBarrier(scl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                        zeCommandListClose(scl) != ZE_RESULT_SUCCESS) {
                        (void)zeCommandListDestroy(scl);
                        scl = nullptr;
                    }
                }
            }
            if (scl) {
                if (zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), 1, &scl, nullptr) == ZE_RESULT_SUCCESS) {
                    continue;
                }
            }
        }

        // Prefill or fallback path: copy compact stage aux to tail GPU and scatter via SYCL kernel.
        bf16* recv_ptr = st.tail_aux_recv_buf.data_as<bf16>();
        if (rows > st.tail_aux_recv_buf.shape(0)) {
            st.tail_aux_recv_tmp = Tensor::allocate(dctx, {rows, local_taps * H}, aila::DType::bf16);
            recv_ptr = st.tail_aux_recv_tmp.data_as<bf16>();
        }
        head_target.PipelineChannel()->CopyDeviceToDevice(*st.ctx, src_stage, dctx, recv_ptr, copy_bytes);

        std::array<int, 16> slot_map{};
        for (int lt = 0; lt < local_taps && lt < 16; ++lt) {
            slot_map[static_cast<size_t>(lt)] = st.stage_tap_global_slots[static_cast<size_t>(lt)];
        }
        const int h_vec8 = H / 8;
        const size_t total_items = static_cast<size_t>(rows) * static_cast<size_t>(local_taps) * static_cast<size_t>(h_vec8);
        using vec8 = sycl::vec<bf16, 8>;
        const vec8* src8 = reinterpret_cast<const vec8*>(recv_ptr);
        vec8* dst8 = reinterpret_cast<vec8*>(tail_dst_dev);
        dctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(total_items), [=](sycl::id<1> idx) {
                const size_t i = idx[0];
                const size_t v = i % static_cast<size_t>(h_vec8);
                const size_t rl = i / static_cast<size_t>(h_vec8);
                const size_t lt = rl % static_cast<size_t>(local_taps);
                const size_t r = rl / static_cast<size_t>(local_taps);
                const size_t gt = static_cast<size_t>(slot_map[lt]);
                dst8[(r * static_cast<size_t>(total_taps) + gt) * static_cast<size_t>(h_vec8) + v] = src8[i];
            });
        });
        if (st.tail_aux_recv_tmp.valid()) {
            dctx.synchronize();
            st.tail_aux_recv_tmp = Tensor{};
        }
    }
}

bool DFlash2Runtime::TrySubmitQ4StageL0CopyCapture(Q4StageState& st,
                                                   Qwen4ExpBnb4Backend::Session& session) {
    static const bool s_l0_copy = aila::env::read_flag("AILA_DFLASH2_L0_COPY_CAPTURE", true);
    if (!s_l0_copy) return false;
    auto& actx = st.ctx->aurex();
    if (!actx.device_info().has_dedicated_copy_engine) return false;
    if (st.num_stage_linear > 0 && (!st.gdn_state_ckpt.valid() || !st.gdn_conv_ckpt.valid())) return false;
    if (st.is_first_stage && (!st.ple_conv_ckpt.valid() || !session.ple_state_.conv_state.valid())) return false;

    const void* state_ptr0 = nullptr;
    const void* idxk_ptr0 = nullptr;
    bool has_idxk_tail = false;
    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        if (st.backend->layers_[static_cast<size_t>(l)].is_linear) {
            if (!state_ptr0) state_ptr0 = session.layerCaches_[static_cast<size_t>(l)].linear_state.data();
        } else {
            auto& lc = session.layerCaches_[static_cast<size_t>(l)];
            if (lc.indexer_k_tail_only && lc.indexer_k.valid()) {
                has_idxk_tail = true;
                if (!idxk_ptr0) idxk_ptr0 = lc.indexer_k.data();
            }
        }
    }
    if (st.num_stage_linear > 0 && !state_ptr0) return false;
    if (has_idxk_tail && !st.indexer_k_tail_ckpt.valid()) return false;

    if (!st.l0_capture) {
        st.l0_capture = std::make_unique<Q4L0CopyCapture>();
        st.l0_capture->actx = &actx;
        ze_command_queue_desc_t qd{
            ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr,
            actx.copy_ordinal(), 0, 0,
            ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
            ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
        if (zeCommandQueueCreate(actx.ze_context(), actx.ze_device(), &qd, &st.l0_capture->copy_q) != ZE_RESULT_SUCCESS) {
            st.l0_capture.reset();
            return false;
        }
        st.l0_capture->events = std::make_unique<aurex::EventPool>(actx, 2, true, false);
    }
    auto& cap = *st.l0_capture;
    cap.wait_pending();
    WaitStageQ4L0Rollback(st);

    const void* ple_ptr = st.is_first_stage ? session.ple_state_.conv_state.data() : nullptr;
    int slot = -1;
    int empty_slot = -1;
    int lru_slot = 0;
    uint64_t lru_clock = UINT64_MAX;
    for (int i = 0; i < Q4L0CopyCapture::kMaxEntries; ++i) {
        const auto& e = cap.entries[static_cast<size_t>(i)];
        if (e.cl != nullptr &&
            e.session_id == session.session_instance_id() &&
            e.session_gen == session.buffer_generation() &&
            e.state_ptr0 == state_ptr0 &&
            e.ple_ptr == ple_ptr &&
            e.has_idxk_tail == has_idxk_tail &&
            e.idxk_ptr0 == idxk_ptr0) {
            slot = i;
            break;
        }
        if (e.cl == nullptr && empty_slot < 0) empty_slot = i;
        if (e.last_used < lru_clock) { lru_clock = e.last_used; lru_slot = i; }
    }
    if (slot < 0) {
        slot = (empty_slot >= 0) ? empty_slot : lru_slot;
        auto& e = cap.entries[static_cast<size_t>(slot)];
        cap.destroy_entry(e);
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.copy_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &e.cl) != ZE_RESULT_SUCCESS) {
            return false;
        }
        const size_t state_bytes = q4_state_floats_ * sizeof(float);
        const size_t conv_bytes = q4_conv_floats_ * sizeof(float);
        int lin_idx = 0;
        for (int l = st.layer_begin; l < st.layer_end; ++l) {
            if (!st.backend->layers_[static_cast<size_t>(l)].is_linear) continue;
            auto& lc = session.layerCaches_[static_cast<size_t>(l)];
            float* dst_s = st.gdn_state_ckpt.data_as<float>() + static_cast<size_t>(lin_idx) * q4_state_floats_;
            float* dst_c = st.gdn_conv_ckpt.data_as<float>() + static_cast<size_t>(lin_idx) * q4_conv_floats_;
            if (zeCommandListAppendMemoryCopy(e.cl, dst_s, lc.linear_state.data(), state_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendMemoryCopy(e.cl, dst_c, lc.linear_conv_state.data(), conv_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(e.cl);
                e.cl = nullptr;
                return false;
            }
            ++lin_idx;
        }
        if (has_idxk_tail) {
            const size_t tail_elems = static_cast<size_t>(3) * static_cast<size_t>(st.backend->cfg_.indexer_head_dim);
            const size_t tail_bytes = tail_elems * sizeof(bf16);
            int full_idx = 0;
            for (int l = st.layer_begin; l < st.layer_end; ++l) {
                if (st.backend->layers_[static_cast<size_t>(l)].is_linear) continue;
                auto& lc = session.layerCaches_[static_cast<size_t>(l)];
                if (lc.indexer_k_tail_only && lc.indexer_k.valid()) {
                    bf16* dst_k = st.indexer_k_tail_ckpt.data_as<bf16>() +
                                  static_cast<size_t>(full_idx) * tail_elems;
                    if (zeCommandListAppendMemoryCopy(e.cl, dst_k, lc.indexer_k.data(),
                                                      tail_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                        (void)zeCommandListDestroy(e.cl);
                        e.cl = nullptr;
                        return false;
                    }
                }
                ++full_idx;
            }
        }
        if (st.is_first_stage) {
            const size_t ple_bytes = std::min(session.ple_state_.conv_state.size_bytes(),
                                              st.ple_conv_ckpt.size_bytes());
            if (zeCommandListAppendMemoryCopy(e.cl, st.ple_conv_ckpt.data(), session.ple_state_.conv_state.data(),
                                              ple_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(e.cl);
                e.cl = nullptr;
                return false;
            }
        }
        if (zeCommandListAppendBarrier(e.cl, cap.events->event(0), 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListClose(e.cl) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(e.cl);
            e.cl = nullptr;
            return false;
        }
        e.session_id = session.session_instance_id();
        e.session_gen = session.buffer_generation();
        e.state_ptr0 = state_ptr0;
        e.ple_ptr = ple_ptr;
        e.has_idxk_tail = has_idxk_tail;
        e.idxk_ptr0 = idxk_ptr0;
    }
    auto& active_entry = cap.entries[static_cast<size_t>(slot)];
    active_entry.last_used = ++cap.use_clock;
    cap.events->reset(0);
    if (zeCommandQueueExecuteCommandLists(cap.copy_q, 1, &active_entry.cl, nullptr) != ZE_RESULT_SUCCESS) {
        return false;
    }
    cap.pending = true;
    return true;
}

void DFlash2Runtime::WaitStageQ4L0Capture(Q4StageState& st) {
    if (st.l0_capture) st.l0_capture->wait_pending();
}

void DFlash2Runtime::WaitPendingQ4L0Capture() {
    for (auto& st : q4_stages_) WaitStageQ4L0Capture(*st);
    if (q4_stage0_slot1_) WaitStageQ4L0Capture(*q4_stage0_slot1_);
}

void DFlash2Runtime::WaitStageQ4L0Rollback(Q4StageState& st) {
    if (st.l0_rollback) st.l0_rollback->wait_pending();
}

void DFlash2Runtime::WaitPendingQ4L0Rollback() {
    for (auto& st : q4_stages_) WaitStageQ4L0Rollback(*st);
    if (q4_stage0_slot1_) WaitStageQ4L0Rollback(*q4_stage0_slot1_);
}

void DFlash2Runtime::CaptureQwen4ExpStage(Q4StageState& st,
                                          Qwen4ExpBnb4Backend::Session& session,
                                          bool sycl_already_idle) {
    if (st.last_step_sycl_rollback) {
        if (st.rollback_ev != sycl::event{}) {
            st.rollback_ev.wait_and_throw();
            st.rollback_ev = sycl::event{};
        } else {
            st.ctx->synchronize();
        }
        st.last_step_sycl_rollback = false;
    }
    WaitStageQ4L0Rollback(st);
    st.saved_len = session.currentLength_;
    st.saved_no_miss = session.consecutive_no_miss_layers_;
    bool has_dev_heads = session.graph_gdn_state_enabled_;
    if (st.is_first_stage) {
        st.saved_ple_tokens = session.ple_state_.prev_tokens;
        st.saved_ple_head = session.ple_state_.conv_head;
        has_dev_heads = has_dev_heads || session.ple_state_.conv_head_dev.valid();
        if (session.ple_state_.conv_head_dev.valid()) {
            st.ctx->memcpy_d2h(&st.saved_ple_head, session.ple_state_.conv_head_dev.data(),
                               sizeof(st.saved_ple_head));
        }
    }
    if (has_dev_heads) {
        st.backend->SynchronizeGdnDeviceHeadsToHost(*st.ctx, session);
    }
    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        auto& lc = session.layerCaches_[static_cast<size_t>(l)];
        st.saved_conv_heads[static_cast<size_t>(l)] = lc.linear_conv_head;
        st.saved_compressed_blocks[static_cast<size_t>(l)] = lc.num_compressed_blocks;
    }
    if (sycl_already_idle && !has_dev_heads && TrySubmitQ4StageL0CopyCapture(st, session)) {
        return;
    }

    int lin_idx = 0;
    int full_idx = 0;
    const size_t idxk_tail_elems = static_cast<size_t>(3) * static_cast<size_t>(st.backend->cfg_.indexer_head_dim);
    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        const auto& layer = st.backend->layers_[static_cast<size_t>(l)];
        auto& lc = session.layerCaches_[static_cast<size_t>(l)];
        if (!layer.is_linear) {
            if (lc.indexer_k_tail_only && lc.indexer_k.valid() && st.indexer_k_tail_ckpt.valid()) {
                st.ctx->queue().memcpy(
                    st.indexer_k_tail_ckpt.data_as<bf16>() + static_cast<size_t>(full_idx) * idxk_tail_elems,
                    lc.indexer_k.data(),
                    idxk_tail_elems * sizeof(bf16));
            }
            ++full_idx;
            continue;
        }
        if (lc.linear_state.valid() && st.gdn_state_ckpt.valid()) {
            st.ctx->queue().memcpy(
                st.gdn_state_ckpt.data_as<float>() + static_cast<size_t>(lin_idx) * q4_state_floats_,
                lc.linear_state.data(),
                q4_state_floats_ * sizeof(float));
        }
        if (lc.linear_conv_state.valid() && st.gdn_conv_ckpt.valid()) {
            st.ctx->queue().memcpy(
                st.gdn_conv_ckpt.data_as<float>() + static_cast<size_t>(lin_idx) * q4_conv_floats_,
                lc.linear_conv_state.data(),
                q4_conv_floats_ * sizeof(float));
        }
        ++lin_idx;
    }
    if (st.is_first_stage && session.ple_state_.conv_state.valid() && st.ple_conv_ckpt.valid()) {
        const size_t ple_bytes = std::min(session.ple_state_.conv_state.size_bytes(),
                                          st.ple_conv_ckpt.size_bytes());
        st.ctx->queue().memcpy(st.ple_conv_ckpt.data(), session.ple_state_.conv_state.data(), ple_bytes);
    }
    st.sycl_queue_idle = false;
}

void DFlash2Runtime::CaptureQwen4ExpState(Context& /*ctx*/,
                                          Qwen4ExpBnb4Backend& head_target,
                                          Qwen4ExpBnb4Backend::Session& head_session,
                                          bool sycl_already_idle) {
    const size_t n = q4_stages_.size();
    if (n == 1) {
        CaptureQwen4ExpStage(*q4_stages_[0], head_session, sycl_already_idle);
        return;
    }
    for (size_t s = 1; s < n; ++s) {
        auto& peer = head_target.pp_peers_[s - 1];
        auto& peer_sess = Q4StageSession(head_session, s);
        const bool stage_idle = sycl_already_idle && (s == n - 1 || q4_stages_[s]->sycl_queue_idle);
        peer.worker->Submit([&, s, stage_idle]() {
            CaptureQwen4ExpStage(*q4_stages_[s], peer_sess, stage_idle);
        });
    }
    std::exception_ptr first_err;
    try {
        const bool stage0_idle = sycl_already_idle && q4_stages_[0]->sycl_queue_idle;
        CaptureQwen4ExpStage(*q4_stages_[0], head_session, stage0_idle);
    } catch (...) {
        first_err = std::current_exception();
    }
    for (size_t s = 1; s < n; ++s) {
        std::exception_ptr err = head_target.pp_peers_[s - 1].worker->Wait();
        if (!first_err && err) first_err = err;
    }
    if (first_err) std::rethrow_exception(first_err);
}

bool DFlash2Runtime::TrySubmitQ4StageL0Rollback(Q4StageState& st,
                                                Qwen4ExpBnb4Backend::Session& session,
                                                const int32_t* verify_tokens,
                                                int commit_len,
                                                int restore_idxk_tail_slots) {
    static const bool s_l0_rollback = aila::env::read_flag("AILA_DFLASH2_L0_ROLLBACK", true);
    if (!s_l0_rollback || commit_len < 1 || commit_len > 3) return false;
    if (restore_idxk_tail_slots < 0 || restore_idxk_tail_slots > 2) return false;
    if (restore_idxk_tail_slots > 0 && !st.indexer_k_tail_ckpt.valid()) return false;
    if ((st.is_first_stage && session.ple_state_.conv_head_dev.valid()) || session.graph_gdn_state_enabled_) return false;
    if (st.num_stage_linear > 0 && (!st.gdn_state_ckpt.valid() || !st.gdn_conv_ckpt.valid() || !st.linear_inputs_dev.valid())) {
        return false;
    }
    if (st.is_first_stage && (!st.ple_conv_ckpt.valid() || !session.ple_state_.conv_state.valid())) {
        return false;
    }

    int num_linear = 0;
    const void* state_ptr0 = nullptr;
    const void* idxk_ptr0 = nullptr;
    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        const auto& layer = st.backend->layers_[static_cast<size_t>(l)];
        if (!layer.is_linear) {
            auto& lc = session.layerCaches_[static_cast<size_t>(l)];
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
        if (!state_ptr0) state_ptr0 = session.layerCaches_[static_cast<size_t>(l)].linear_state.data();
        ++num_linear;
    }
    if (num_linear != st.num_stage_linear || num_linear > Q4L0RollbackCache::kMaxLin) return false;
    if (num_linear > 0 && !state_ptr0) return false;
    const size_t per_layer_dummy_elems = 3u * q4_max_gdn_v_dim_;
    if (!st.rollback_dummy.valid() ||
        static_cast<size_t>(std::max(1, num_linear)) * per_layer_dummy_elems > static_cast<size_t>(st.rollback_dummy.numel())) {
        return false;
    }

    auto& actx = st.ctx->aurex();
    if (!st.l0_rollback) {
        st.l0_rollback = std::make_unique<Q4L0RollbackCache>();
        st.l0_rollback->actx = &actx;
        ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
        ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
        const size_t hbytes = static_cast<size_t>(Q4L0RollbackCache::kMaxLin) * sizeof(int);
        if (zeMemAllocHost(actx.ze_context(), &hdesc, hbytes, 64,
                           reinterpret_cast<void**>(&st.l0_rollback->h_conv_heads)) != ZE_RESULT_SUCCESS ||
            zeMemAllocDevice(actx.ze_context(), &mdesc, hbytes, 64, actx.ze_device(),
                             reinterpret_cast<void**>(&st.l0_rollback->d_conv_heads)) != ZE_RESULT_SUCCESS) {
            st.l0_rollback.reset();
            return false;
        }
        st.l0_rollback->events = std::make_unique<aurex::EventPool>(actx, 2, true, false);
    }
    auto& rb = *st.l0_rollback;
    const int B = draft_.Config().block_size;
    bf16* dummy_base = st.rollback_dummy.data_as<bf16>();
    const void* ple_ptr = st.is_first_stage ? session.ple_state_.conv_state.data() : nullptr;
    const void* ple_ckpt_ptr = st.is_first_stage ? st.ple_conv_ckpt.data() : nullptr;
    const void* state_ckpt_ptr = st.gdn_state_ckpt.valid() ? st.gdn_state_ckpt.data() : nullptr;
    const void* conv_ckpt_ptr = st.gdn_conv_ckpt.valid() ? st.gdn_conv_ckpt.data() : nullptr;
    const void* idxk_ckpt_ptr = st.indexer_k_tail_ckpt.valid() ? st.indexer_k_tail_ckpt.data() : nullptr;
    if (!rb.signal_cl) {
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &rb.signal_cl) != ZE_RESULT_SUCCESS ||
            zeCommandListAppendBarrier(rb.signal_cl, rb.events->event(0), 0, nullptr) != ZE_RESULT_SUCCESS ||
            zeCommandListClose(rb.signal_cl) != ZE_RESULT_SUCCESS) {
            if (rb.signal_cl) { (void)zeCommandListDestroy(rb.signal_cl); rb.signal_cl = nullptr; }
            return false;
        }
    }
    int slot = -1;
    int empty_slot = -1;
    int lru_slot = 0;
    uint64_t lru_clock = UINT64_MAX;
    for (int i = 0; i < Q4L0RollbackCache::kMaxEntries; ++i) {
        const auto& e = rb.entries[static_cast<size_t>(i)];
        if (e.valid &&
            e.session_id == session.session_instance_id() &&
            e.session_gen == session.buffer_generation() &&
            e.state_ckpt_ptr == state_ckpt_ptr &&
            e.conv_ckpt_ptr == conv_ckpt_ptr &&
            e.ple_ckpt_ptr == ple_ckpt_ptr &&
            e.lin_in_ptr == st.linear_inputs_dev.data() &&
            e.state_ptr0 == state_ptr0 &&
            e.ple_ptr == ple_ptr &&
            e.idxk_ptr0 == idxk_ptr0 &&
            e.idxk_ckpt_ptr == idxk_ckpt_ptr &&
            e.dummy_out_ptr == dummy_base &&
            (!st.is_first_stage || e.ple_row_cl[0] != nullptr)) {
            slot = i;
            break;
        }
        if (!e.valid && empty_slot < 0) empty_slot = i;
        if (e.last_used < lru_clock) { lru_clock = e.last_used; lru_slot = i; }
    }
    if (slot < 0) {
        slot = (empty_slot >= 0) ? empty_slot : lru_slot;
        auto& e = rb.entries[static_cast<size_t>(slot)];
        rb.destroy_entry(e);
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        if (st.is_first_stage) {
            const int actual_row_floats = static_cast<int>(
                session.ple_state_.conv_state.numel() / Qwen4ExpPleState::CONV_STATE_LEN);
            const size_t ple_row_bytes = static_cast<size_t>(actual_row_floats) * sizeof(float);
            const float* ckpt_ple = st.ple_conv_ckpt.data_as<float>();
            float* dst_ple = session.ple_state_.conv_state.data_as<float>();
            for (int r = 0; r < Qwen4ExpPleState::CONV_STATE_LEN; ++r) {
                if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &e.ple_row_cl[r]) != ZE_RESULT_SUCCESS ||
                    zeCommandListAppendMemoryCopy(
                        e.ple_row_cl[r],
                        dst_ple + static_cast<size_t>(r) * static_cast<size_t>(actual_row_floats),
                        ckpt_ple + static_cast<size_t>(r) * static_cast<size_t>(actual_row_floats),
                        ple_row_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                    zeCommandListClose(e.ple_row_cl[r]) != ZE_RESULT_SUCCESS) {
                    rb.destroy_entry(e);
                    return false;
                }
            }
        }
        e.session_id = session.session_instance_id();
        e.session_gen = session.buffer_generation();
        e.state_ckpt_ptr = state_ckpt_ptr;
        e.conv_ckpt_ptr = conv_ckpt_ptr;
        e.ple_ckpt_ptr = ple_ckpt_ptr;
        e.lin_in_ptr = st.linear_inputs_dev.data();
        e.state_ptr0 = state_ptr0;
        e.ple_ptr = ple_ptr;
        e.idxk_ptr0 = idxk_ptr0;
        e.idxk_ckpt_ptr = idxk_ckpt_ptr;
        e.dummy_out_ptr = dummy_base;
        e.valid = true;
    }
    auto& entry = rb.entries[static_cast<size_t>(slot)];
    entry.last_used = ++rb.use_clock;

    ze_command_list_handle_t& gcl = entry.gdn_cl[commit_len - 1];
    if (!gcl) {
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &gcl) != ZE_RESULT_SUCCESS) {
            gcl = nullptr;
            return false;
        }
        if (num_linear > 0) {
            const size_t head_bytes = static_cast<size_t>(num_linear) * sizeof(int);
            const size_t conv_bytes = q4_conv_floats_ * sizeof(float);
            if (zeCommandListAppendMemoryCopy(gcl, rb.d_conv_heads, rb.h_conv_heads, head_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
            }
            int li = 0;
            for (int l = st.layer_begin; l < st.layer_end; ++l) {
                if (!st.backend->layers_[static_cast<size_t>(l)].is_linear) continue;
                auto& lc = session.layerCaches_[static_cast<size_t>(l)];
                const float* ckpt_conv = st.gdn_conv_ckpt.data_as<float>() + static_cast<size_t>(li) * q4_conv_floats_;
                if (zeCommandListAppendMemoryCopy(gcl, lc.linear_conv_state.data(), ckpt_conv, conv_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
                }
                ++li;
            }
            if (zeCommandListAppendBarrier(gcl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
            }
            li = 0;
            for (int l = st.layer_begin; l < st.layer_end; ++l) {
                const auto& layer = st.backend->layers_[static_cast<size_t>(l)];
                if (!layer.is_linear) continue;
                auto& lc = session.layerCaches_[static_cast<size_t>(l)];
                const float* ckpt_state = st.gdn_state_ckpt.data_as<float>() + static_cast<size_t>(li) * q4_state_floats_;
                const bf16* lin_in = st.linear_inputs_dev.data_as<bf16>() +
                    static_cast<size_t>(li) * static_cast<size_t>(B) * static_cast<size_t>(st.backend->linear_all_dim_);
                bf16* dummy_out = dummy_base + static_cast<size_t>(li) * per_layer_dummy_elems;
                if (commit_len == 1) {
                    aurex::l0::append_gdn_decode_esimd_bf16_l0(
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
                    aurex::l0::append_gdn_decode_2step_esimd_bf16_l0(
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
                    aurex::l0::append_gdn_decode_3step_esimd_bf16_l0(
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
            if (zeCommandListAppendBarrier(gcl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
            }
        }
        if (zeCommandListClose(gcl) != ZE_RESULT_SUCCESS) {
            (void)zeCommandListDestroy(gcl); gcl = nullptr; return false;
        }
    }

    ze_command_list_handle_t idxk_cl = nullptr;
    if (restore_idxk_tail_slots > 0 && idxk_ptr0 != nullptr) {
        ze_command_list_handle_t& slot_cl = entry.idxk_restore_cl[restore_idxk_tail_slots - 1];
        if (!slot_cl) {
            ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
            if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &slot_cl) != ZE_RESULT_SUCCESS) {
                return false;
            }
            const size_t ckpt_stride = static_cast<size_t>(3) * static_cast<size_t>(st.backend->cfg_.indexer_head_dim);
            const size_t copy_bytes = static_cast<size_t>(restore_idxk_tail_slots) *
                                      static_cast<size_t>(st.backend->cfg_.indexer_head_dim) * sizeof(bf16);
            int full_idx = 0;
            for (int l = st.layer_begin; l < st.layer_end; ++l) {
                if (st.backend->layers_[static_cast<size_t>(l)].is_linear) continue;
                auto& lc = session.layerCaches_[static_cast<size_t>(l)];
                if (lc.indexer_k_tail_only && lc.indexer_k.valid()) {
                    const bf16* src_k = st.indexer_k_tail_ckpt.data_as<bf16>() +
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
    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        auto& lc = session.layerCaches_[static_cast<size_t>(l)];
        if (lc.indexer_k_tail_only) {
            const int ratio = st.backend->cfg_.indexer_compress_ratio > 0 ? st.backend->cfg_.indexer_compress_ratio : 4;
            lc.num_compressed_blocks = std::min(lc.num_compressed_blocks, (st.saved_len + commit_len) / ratio);
        } else {
            lc.num_compressed_blocks = st.saved_compressed_blocks[static_cast<size_t>(l)];
        }
        if (st.backend->layers_[static_cast<size_t>(l)].is_linear) {
            rb.h_conv_heads[li++] = st.saved_conv_heads[static_cast<size_t>(l)] % 3;
            lc.linear_conv_head = (st.saved_conv_heads[static_cast<size_t>(l)] + commit_len) % 3;
            lc.device_state_dirty = true;
            if (lc.linear_conv_head_dev != nullptr) {
                lc.linear_conv_head_device_authority = false;
                lc.linear_conv_head_device_synced = false;
            }
        }
    }
    if (st.is_first_stage) {
        session.ple_state_.conv_head = (st.saved_ple_head + commit_len) % Qwen4ExpPleState::CONV_STATE_LEN;
        session.ple_state_.prev_tokens = st.saved_ple_tokens;
        std::array<int64_t, 256> ngrams{};
        std::array<int, 2> prev{};
        st.backend->ple_.compute_ngram_ids_pure(session.ple_state_, verify_tokens, commit_len, ngrams.data(), prev);
        session.ple_state_.prev_tokens = prev;
    }
    session.currentLength_ = st.saved_len + commit_len;
    session.consecutive_no_miss_layers_ = 0;

    ze_command_list_handle_t exec_cls[12]{};
    uint32_t n_cls = 0;
    exec_cls[n_cls++] = gcl;
    if (st.is_first_stage) {
        constexpr int kPleRows = Qwen4ExpPleState::CONV_STATE_LEN;
        for (int row = 0; row < kPleRows; ++row) {
            const int rel = (row - st.saved_ple_head + kPleRows) % kPleRows;
            if (rel < commit_len) continue;
            exec_cls[n_cls++] = entry.ple_row_cl[row];
        }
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

bool DFlash2Runtime::RestoreAndReplayQwen4ExpStage(Q4StageState& st,
                                                   Qwen4ExpBnb4Backend::Session& session,
                                                   const int32_t* verify_tokens,
                                                   int commit_len,
                                                   int restore_idxk_tail_slots) {
    if (TrySubmitQ4StageL0Rollback(st, session, verify_tokens, commit_len, restore_idxk_tail_slots)) {
        return true;
    }
    WaitStageQ4L0Rollback(st);
    session.InvalidateMtpRestoreState();
    const int B = draft_.Config().block_size;
    int lin_idx = 0;
    int full_idx = 0;
    const size_t idxk_ckpt_stride = static_cast<size_t>(3) * static_cast<size_t>(st.backend->cfg_.indexer_head_dim);

    for (int l = st.layer_begin; l < st.layer_end; ++l) {
        auto& layer = st.backend->layers_[static_cast<size_t>(l)];
        auto& lc = session.layerCaches_[static_cast<size_t>(l)];
        lc.linear_conv_head = st.saved_conv_heads[static_cast<size_t>(l)];
        if (lc.indexer_k_tail_only) {
            const int ratio = st.backend->cfg_.indexer_compress_ratio > 0 ? st.backend->cfg_.indexer_compress_ratio : 4;
            lc.num_compressed_blocks = std::min(lc.num_compressed_blocks, (st.saved_len + commit_len) / ratio);
        } else {
            lc.num_compressed_blocks = st.saved_compressed_blocks[static_cast<size_t>(l)];
        }
        if (!layer.is_linear) {
            if (restore_idxk_tail_slots > 0 && lc.indexer_k_tail_only && lc.indexer_k.valid() && st.indexer_k_tail_ckpt.valid()) {
                const bf16* src_k = st.indexer_k_tail_ckpt.data_as<bf16>() +
                                    static_cast<size_t>(full_idx) * idxk_ckpt_stride;
                st.ctx->queue().memcpy(
                    lc.indexer_k.data(), src_k,
                    static_cast<size_t>(restore_idxk_tail_slots) * static_cast<size_t>(st.backend->cfg_.indexer_head_dim) * sizeof(bf16));
            }
            ++full_idx;
            continue;
        }

        const float* ckpt_state = st.gdn_state_ckpt.data_as<float>() +
                                  static_cast<size_t>(lin_idx) * q4_state_floats_;
        const float* ckpt_conv = st.gdn_conv_ckpt.data_as<float>() +
                                 static_cast<size_t>(lin_idx) * q4_conv_floats_;
        st.ctx->queue().memcpy(lc.linear_conv_state.data(), ckpt_conv, q4_conv_floats_ * sizeof(float));

        const bf16* lin_in = st.linear_inputs_dev.data_as<bf16>() +
                             static_cast<size_t>(lin_idx) * static_cast<size_t>(B) * static_cast<size_t>(st.backend->linear_all_dim_);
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
                    st.ctx->aurex(), lin_in, d_weights.conv_weight, d_weights.norm_weight,
                    d_weights.a_log, d_weights.dt_bias, lc.linear_state.data_as<float>(),
                    lc.linear_conv_state.data_as<float>(), st.backend->buf_.attn_out.data_as<bf16>(),
                    lc.linear_conv_head, nullptr, layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale, true, true, ckpt_state);
            } else if (commit_len == 2) {
                aurex::gdn_decode_2step_esimd_bf16(
                    st.ctx->aurex(), lin_in, d_weights.conv_weight, d_weights.norm_weight,
                    d_weights.a_log, d_weights.dt_bias, lc.linear_state.data_as<float>(),
                    lc.linear_conv_state.data_as<float>(), st.backend->buf_.attn_out.data_as<bf16>(),
                    lc.linear_conv_head, nullptr, layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale, true, true, ckpt_state);
            } else {
                aurex::gdn_decode_3step_esimd_bf16(
                    st.ctx->aurex(), lin_in, d_weights.conv_weight, d_weights.norm_weight,
                    d_weights.a_log, d_weights.dt_bias, lc.linear_state.data_as<float>(),
                    lc.linear_conv_state.data_as<float>(), st.backend->buf_.attn_out.data_as<bf16>(),
                    lc.linear_conv_head, nullptr, layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale, true, true, ckpt_state);
            }
            lc.linear_conv_head = (lc.linear_conv_head + commit_len) % 3;
            lc.device_state_dirty = true;
        } else {
            ::ops::run_linear_delta_prefill_gpu_batched(
                *st.ctx, layer.geom, d_weights, d_state,
                lin_in, st.backend->buf_.attn_out.data_as<bf16>(),
                commit_len, false, false, false, ckpt_state);
            lc.linear_conv_head = d_state.conv_head;
            lc.device_state_dirty = d_state.device_state_dirty;
        }
        if (lc.linear_conv_head_dev != nullptr) {
            lc.linear_conv_head_device_authority = false;
            lc.linear_conv_head_device_synced = false;
        }
        ++lin_idx;
    }

    if (st.is_first_stage) {
        if (session.ple_state_.conv_state.valid() && st.ple_conv_ckpt.valid()) {
            const int actual_row_floats = static_cast<int>(
                session.ple_state_.conv_state.numel() / Qwen4ExpPleState::CONV_STATE_LEN);
            restore_ple_conv_partial(*st.ctx, session.ple_state_.conv_state.data_as<float>(),
                                     st.ple_conv_ckpt.data_as<float>(), st.saved_ple_head,
                                     commit_len, actual_row_floats);
        }
        session.ple_state_.conv_head = (st.saved_ple_head + commit_len) % Qwen4ExpPleState::CONV_STATE_LEN;
        if (session.ple_state_.conv_head_dev.valid()) {
            st.ctx->memcpy_h2d(session.ple_state_.conv_head_dev.data(), &session.ple_state_.conv_head,
                               sizeof(session.ple_state_.conv_head));
        }
        session.ple_state_.prev_tokens = st.saved_ple_tokens;
        std::array<int64_t, 256> ngrams{};
        std::array<int, 2> prev{};
        st.backend->ple_.compute_ngram_ids_pure(session.ple_state_, verify_tokens, commit_len, ngrams.data(), prev);
        session.ple_state_.prev_tokens = prev;
    }

    st.backend->PublishGdnHostHeadsToDevice(*st.ctx, session);
    session.currentLength_ = st.saved_len + commit_len;
    session.consecutive_no_miss_layers_ = 0;
    st.rollback_ev = st.ctx->queue().ext_oneapi_submit_barrier();
    st.last_step_sycl_rollback = true;
    st.sycl_queue_idle = false;
    return false;
}

bool DFlash2Runtime::RestoreAndReplayQwen4ExpState(Context& /*ctx*/,
                                                   Qwen4ExpBnb4Backend& head_target,
                                                   Qwen4ExpBnb4Backend::Session& head_session,
                                                   const int32_t* verify_tokens,
                                                   int commit_len,
                                                   int restore_idxk_tail_slots) {
    const size_t n = q4_stages_.size();
    if (n == 1) {
        return RestoreAndReplayQwen4ExpStage(
            *q4_stages_[0], head_session, verify_tokens, commit_len, restore_idxk_tail_slots);
    }
    std::vector<bool> ok(n, false);
    for (size_t s = 1; s < n; ++s) {
        auto& peer = head_target.pp_peers_[s - 1];
        auto& peer_sess = Q4StageSession(head_session, s);
        peer.worker->Submit([&, s]() {
            ok[s] = RestoreAndReplayQwen4ExpStage(
                *q4_stages_[s], peer_sess, verify_tokens, commit_len, restore_idxk_tail_slots);
        });
    }
    std::exception_ptr first_err;
    try {
        ok[0] = RestoreAndReplayQwen4ExpStage(
            *q4_stages_[0], head_session, verify_tokens, commit_len, restore_idxk_tail_slots);
    } catch (...) {
        first_err = std::current_exception();
    }
    for (size_t s = 1; s < n; ++s) {
        std::exception_ptr err = head_target.pp_peers_[s - 1].worker->Wait();
        if (!first_err && err) first_err = err;
    }
    if (first_err) std::rethrow_exception(first_err);
    return ok.back();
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
    for (auto& st : q4_stages_) st->sycl_queue_idle = false;
    if (q4_stage0_slot1_) q4_stage0_slot1_->sycl_queue_idle = false;
    state.Reset();
    q4_last_swap_pos_ = 0;
    const auto& cfg = draft_.Config();
    Context& dctx = ctx_ ? *ctx_ : ctx;

    struct CaptureGuard {
        std::vector<std::unique_ptr<Q4StageState>>& stages;
        ~CaptureGuard() {
            for (auto& st : stages) {
                st->backend->dflash2_capture_ = {};
                st->stage_aux_tmp = Tensor{};
            }
        }
    } guard{q4_stages_};

    Tensor* last_logits = nullptr;
    const int total = static_cast<int>(prompt_tokens.size());
    const bool has_sw_cap = (cfg.sliding_window > 0 && state.kv_capacity > 0);
    // Only the final `state.kv_capacity` prompt tokens survive in the draft sliding-window KV ring.
    // On PP, passing the full prompt in one Forward() call lets ForwardPrefillPipelined stream all
    // 4K micro-chunks back-to-back with zero inter-chunk pipeline bubbles and only capture taps on
    // the surviving tail window.
    const int global_cap_start = has_sw_cap ? std::max(0, total - state.kv_capacity) : 0;
    const int prefill_chunk_cap = (target.is_pipeline_head() && has_sw_cap)
        ? total
        : std::max(64, aila::config::ResolvePrefillChunkSize(8192, "AILA_Q35_PREFILL_CHUNK"));
    const int max_needed_chunk = std::min(total, prefill_chunk_cap);
    const int max_capture_rows = has_sw_cap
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
        prefill_aux_tmp = Tensor::allocate(dctx, {max_capture_rows, cfg.num_taps() * cfg.hidden_size}, aila::DType::bf16);
        aux_dev_ptr = prefill_aux_tmp.data_as<bf16>();
        aux_cap_rows = max_capture_rows;
        for (size_t s = 0; s + 1 < q4_stages_.size(); ++s) {
            auto& st = *q4_stages_[s];
            if (!st.stage_tap_layer_indices.empty()) {
                const int nt = static_cast<int>(st.stage_tap_layer_indices.size());
                st.stage_aux_tmp = Tensor::allocate(*st.ctx, {max_capture_rows, nt * cfg.hidden_size}, aila::DType::bf16);
            }
        }
    }

    for (int off = 0; off < total; off += prefill_chunk_cap) {
        const int chunk = std::min(prefill_chunk_cap, total - off);
        const int start_pos = session.CurrentLength();
        const int remaining_after = total - (off + chunk);
        const int chunk_end = off + chunk;
        const int cap_abs_begin = std::max(off, global_cap_start);
        const int capture_rows = (cap_abs_begin < chunk_end) ? (chunk_end - cap_abs_begin) : 0;
        const int capture_off = cap_abs_begin - off;
        ctx.memcpy_h2d(ids_dev_ptr, prompt_tokens.data() + off,
                       static_cast<size_t>(chunk) * sizeof(int32_t));
        for (size_t s = 0; s < q4_stages_.size(); ++s) {
            auto& st = *q4_stages_[s];
            if (capture_rows <= 0) {
                st.backend->dflash2_capture_ = {};
            } else if (st.is_last_stage) {
                st.backend->dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
                st.backend->dflash2_capture_.aux_hidden_concat_dev = aux_dev_ptr;
                st.backend->dflash2_capture_.aux_max_rows = aux_cap_rows;
                st.backend->dflash2_capture_.aux_row_offset = capture_off;
            } else if (!st.stage_tap_layer_indices.empty()) {
                bf16* st_aux = st.stage_aux_tmp.valid() ? st.stage_aux_tmp.data_as<bf16>()
                                                        : st.stage_aux_buf.data_as<bf16>();
                st.backend->dflash2_capture_.capture_layer_indices = &st.stage_tap_layer_indices;
                st.backend->dflash2_capture_.aux_hidden_concat_dev = st_aux;
                st.backend->dflash2_capture_.aux_max_rows = aux_cap_rows;
                st.backend->dflash2_capture_.aux_row_offset = capture_off;
            } else {
                st.backend->dflash2_capture_ = {};
            }
            st.backend->dflash2_capture_.linear_inputs_dev = nullptr;
            st.backend->dflash2_capture_.linear_inputs_stride = 0;
        }

        ForwardOptions opts{SnapshotPolicy::None, remaining_after == 0};
        opts.prefill_remaining = remaining_after;
        opts.host_token_ids = prompt_tokens.data() + off;
        opts.keep_logits_on_tail_stage = target.is_pipeline_head();
        last_logits = &target.Forward(ctx, session, ids_dev_ptr, chunk, opts);

        if (capture_rows > 0) {
            const auto tc0 = Clock::now();
            MergePeerAuxTapsToTail(target, aux_dev_ptr, capture_rows, /*use_l0_decode_path=*/false);
            draft_.AppendTargetContext(dctx, state, aux_dev_ptr, start_pos + capture_off, capture_rows);
            stats_.prefill_ctx_ms += elapsed_ms(tc0, Clock::now());
        }
    }
    if (prefill_aux_tmp.valid()) {
        draft_.WaitPendingContextSync();
    }

    const int V = target.vocab_size();
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    if (banned) {
        ::ops::mask_banned_logits_bf16(dctx, *last_logits, 1, V, *banned);
    }
    if (sampling && sampling->do_sample && sampling->rng) {
        const int eff_k = (sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k;
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        const float u0 = uniform(*sampling->rng);
        aurex::sample_topk_topp_bf16(
            dctx.aurex(), last_logits->data_as<bf16>(), V,
            sampling->inv_temperature, eff_k, sampling->top_p, u0,
            sample_ids_host_).wait_and_throw();
        if (sample_ids_host_[0] < 0 || sample_ids_host_[0] >= V) {
            throw std::runtime_error("DFlash2 Qwen4Exp first-token sampling returned nonfinite or invalid logits");
        }
        return sample_ids_host_[0];
    }
    std::vector<int32_t> first_tok;
    GreedyRows(dctx, last_logits->data_as<bf16>(), 1, V, first_tok);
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

    Context& dctx = ctx_ ? *ctx_ : ctx;
    Qwen4ExpBnb4Backend& dtarget = q4_draft_target_ ? *q4_draft_target_ : target;
    const bool draft_has_emb = dtarget.embed_host_.valid() || dtarget.embed_mlx_host_.valid();
    const auto& emb_src = draft_has_emb ? dtarget : target;
    const int64_t emb_vocab = emb_src.embed_host_.valid() ? emb_src.embed_host_.shape[0] : emb_src.embed_mlx_host_.vocab;
    const bool target_has_host_embed = target.embed_host_.valid() || target.embed_mlx_host_.valid();
    auto load_anchor_host_row = [&](int token_id, bf16* dst) {
        if (emb_src.embed_host_.valid()) {
            std::memcpy(dst,
                        emb_src.embed_host_.ptr + static_cast<size_t>(token_id) * static_cast<size_t>(H) * sizeof(bf16),
                        static_cast<size_t>(H) * sizeof(bf16));
        } else {
            const int words_per_row = H / 8;
            const int groups_per_row = H / 64;
            const uint32_t* w_row = emb_src.embed_mlx_host_.weight + static_cast<size_t>(token_id) * words_per_row;
            const bf16* s_row = emb_src.embed_mlx_host_.scales + static_cast<size_t>(token_id) * groups_per_row;
            const bf16* b_row = emb_src.embed_mlx_host_.biases + static_cast<size_t>(token_id) * groups_per_row;
            for (int g = 0; g < groups_per_row; ++g) {
                const float sc = static_cast<float>(s_row[g]);
                const float bi = static_cast<float>(b_row[g]);
                for (int w = 0; w < 8; ++w) {
                    const uint32_t word = w_row[g * 8 + w];
                    const int base = g * 64 + w * 8;
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t q = (word >> (4 * j)) & 0xFu;
                        dst[base + j] = bf16(static_cast<float>(q) * sc + bi);
                    }
                }
            }
        }
    };

    // 0. Kick off async Copy Engine GDN/PLE checkpoint capture across all stages BEFORE Drafter!
    const auto t0 = Clock::now();
    const bool pre_captured_chunk0 = (!session.ple_state_.conv_head_dev.valid() && !session.graph_gdn_state_enabled_);
    if (pre_captured_chunk0) {
        CaptureQwen4ExpState(ctx, target, session, /*sycl_already_idle=*/true);
    }

    const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    const DFlash2DraftSamplingParams* sel_sampling = (do_sample || banned) ? sampling : nullptr;

    // 1-4. Try Monolithic Level Zero Fused Draft + LM Head + TopK + Selector fast path on Tail GPU!
    std::vector<int32_t> proposals;
    std::vector<float> draft_margins;
    DFlash2DraftDist draft_dist{};
    bool used_l0_draft = false;
    Clock::time_point t1 = t0, t2 = t0, t3 = t0, t4 = t0;

    {
        DFlash2LmHeadL0Desc lm_desc{};
        if (dtarget.lmHeadMlxEnabled_ && dtarget.lm_head_mlx_.valid()) {
            lm_desc.kind = DFlash2LmHeadL0Desc::Kind::MLX;
            lm_desc.weight_ptr = dtarget.lm_head_mlx_.packed_weight_tensor()->data();
            lm_desc.scale_ptr = dtarget.lm_head_mlx_.scales_tensor()->data();
            lm_desc.bias_ptr = dtarget.lm_head_mlx_.biases_tensor()->data();
            lm_desc.scale_is_bf16 = (dtarget.lm_head_mlx_.scales_tensor()->dtype() == aila::DType::bf16);
            lm_desc.group_size = dtarget.lm_head_mlx_.group_size();
            lm_desc.bits = dtarget.lm_head_mlx_.bits();
        } else if (dtarget.lmHeadNf4Enabled_) {
            lm_desc.kind = DFlash2LmHeadL0Desc::Kind::NF4;
            lm_desc.weight_ptr = dtarget.lm_head_nf4_weight_.data();
            lm_desc.scale_ptr = dtarget.lm_head_nf4_absmax_.data();
            lm_desc.scale_is_bf16 = (dtarget.lm_head_nf4_absmax_.dtype() == aila::DType::bf16);
            lm_desc.group_size = 64;
        } else if (dtarget.lmHeadQ8Enabled_) {
            lm_desc.kind = DFlash2LmHeadL0Desc::Kind::W8A16;
            lm_desc.weight_ptr = dtarget.lm_head_q8_weight_.data();
            lm_desc.scale_ptr = dtarget.lm_head_q8_scale_.data();
            lm_desc.weight_is_u8 = (dtarget.lm_head_q8_weight_.dtype() == aila::DType::u8);
            lm_desc.scale_is_bf16 = (dtarget.lm_head_q8_scale_.dtype() == aila::DType::bf16);
            lm_desc.group_size = 64;
        }

        const bool has_host_anchor = (q4_mask_embeds_cached_ && q4_anchor_embed_host_ != nullptr &&
                                      emb_vocab > 0 && anchor_token >= 0 && anchor_token < emb_vocab);
        if (lm_desc.kind != DFlash2LmHeadL0Desc::Kind::None && has_host_anchor) {
            load_anchor_host_row(anchor_token, reinterpret_cast<bf16*>(q4_anchor_embed_host_));
            const bf16* mask_dev = block_embeds_dev_.data_as<bf16>() + H;
            t1 = Clock::now();
            used_l0_draft = draft_.TryRunDraftAndSelectL0(
                dctx, state, reinterpret_cast<const bf16*>(q4_anchor_embed_host_), mask_dev, nullptr,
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
        // Fallback: eager SYCL Draft + LM Head + Selector on Tail GPU
        bf16* draft_input_embeds = nullptr;
        if (q4_mask_embeds_cached_ && emb_vocab > 0 && q4_anchor_embed_host_ &&
            anchor_token >= 0 && anchor_token < emb_vocab) {
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
            load_anchor_host_row(anchor_token, reinterpret_cast<bf16*>(q4_anchor_embed_host_));
            (void)dctx.memcpy_h2d_async(block_embeds_dev_.data(), q4_anchor_embed_host_, row_bytes);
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
            if (target.is_pipeline_head() && target.PipelineChannel()) {
                target.PipelineChannel()->CopyDeviceToDevice(
                    ctx, target.buf_.x.data(), dctx, block_embeds_dev_.data(),
                    static_cast<size_t>(B) * static_cast<size_t>(H) * sizeof(bf16));
                draft_input_embeds = block_embeds_dev_.data_as<bf16>();
            } else {
                draft_input_embeds = target.buf_.x.data_as<bf16>();
            }
        }
        t1 = Clock::now();

        Tensor& draft_hidden = draft_.ForwardBlock(dctx, state, draft_input_embeds, start_pos);
        t2 = Clock::now();

        bf16* pred_hidden_ptr = draft_hidden.data_as<bf16>() + H;
        Tensor pred_hidden_view = Tensor::view(dctx, pred_hidden_ptr, {B - 1, H}, aila::DType::bf16);
        (void)dtarget.ForwardLmHead(dctx, pred_hidden_view, draft_logits_dev_, B - 1);
        t3 = Clock::now();

        draft_.SelectTokensFromLogits(dctx, pred_hidden_ptr, draft_logits_dev_.data_as<bf16>(),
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
        std::vector<std::unique_ptr<Q4StageState>>& stages;
        Qwen4ExpBnb4Backend::Session& session;
        int& last_swap_pos;
        DeferSwapGuard(std::vector<std::unique_ptr<Q4StageState>>& st_vec,
                       Qwen4ExpBnb4Backend::Session& s, int& last_pos)
            : stages(st_vec), session(s), last_swap_pos(last_pos) {
            for (auto& st : stages) st->backend->defer_adaptive_swap_to_caller_ = true;
        }
        ~DeferSwapGuard() {
            bool any_pending = false;
            for (auto& st : stages) {
                st->backend->defer_adaptive_swap_to_caller_ = false;
                if (st->backend->pending_adaptive_swap_) any_pending = true;
            }
            if (any_pending) {
                static const int s_swap_interval = aila::env::read_int_raw("AILA_DFLASH2_SWAP_INTERVAL", 32);
                const int cur_pos = session.CurrentLength();
                const bool do_swap = (s_swap_interval > 0 && (cur_pos < last_swap_pos || (cur_pos - last_swap_pos) >= s_swap_interval));
                if (do_swap) last_swap_pos = cur_pos;
                for (auto& st : stages) {
                    if (!st->backend->pending_adaptive_swap_) continue;
                    if (do_swap) {
                        try { st->backend->RunPendingAdaptiveSwap(*st->ctx); } catch (...) {}
                    } else {
                        st->backend->pending_adaptive_swap_ = false;
                    }
                }
            }
        }
    } deferSwapGuard(q4_stages_, session, q4_last_swap_pos_);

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
    // Sum GPU expert cache slots across all PP stages so multi-GPU 100% residency
    // is never misclassified as low_residency.
    const int total_experts = target.cfg_.num_hidden_layers * target.cfg_.num_experts;
    int total_gpu_slots = 0;
    for (const auto& st : q4_stages_) {
        if (st->backend->adaptive_cache_.IsAllocated()) {
            total_gpu_slots += st->backend->adaptive_cache_.NumGpuSlots();
        }
    }
    const float gpu_residency = (total_experts > 0 && total_gpu_slots > 0)
        ? (static_cast<float>(total_gpu_slots) / static_cast<float>(total_experts))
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
        if (!target_has_host_embed) {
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
                std::vector<std::unique_ptr<Q4StageState>>& stages;
                ~CaptureGuard() {
                    for (auto& st : stages) {
                        st->backend->dflash2_capture_ = {};
                        st->backend->mtp_sycl_idle_for_l0_ = false;
                    }
                }
            } guard{q4_stages_};

            for (size_t si = 0; si < q4_stages_.size(); ++si) {
                auto& st = *q4_stages_[si];
                if (st.is_last_stage) {
                    st.backend->dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
                    st.backend->dflash2_capture_.aux_hidden_concat_dev = aux_capture_buf_.data_as<bf16>();
                    st.backend->dflash2_capture_.aux_max_rows = B;
                } else if (!st.stage_tap_layer_indices.empty()) {
                    st.backend->dflash2_capture_.capture_layer_indices = &st.stage_tap_layer_indices;
                    st.backend->dflash2_capture_.aux_hidden_concat_dev = st.stage_aux_buf.data_as<bf16>();
                    st.backend->dflash2_capture_.aux_max_rows = B;
                } else {
                    st.backend->dflash2_capture_ = {};
                }
                st.backend->dflash2_capture_.aux_row_offset = 0;
                st.backend->dflash2_capture_.linear_inputs_dev = st.linear_inputs_dev.data_as<bf16>();
                st.backend->dflash2_capture_.linear_inputs_stride = B;
                st.backend->dflash2_capture_.indexer_tail_rollback_safe = true;
                const bool stage_idle = st.is_last_stage
                    ? (off == 0 && used_l0_draft && pre_captured_chunk0 && target_has_host_embed)
                    : (st.sycl_queue_idle && target_has_host_embed);
                st.backend->mtp_sycl_idle_for_l0_ = stage_idle;
            }

            ForwardOptions opts{SnapshotPolicy::None, true};
            opts.decode_verification = true;
            opts.host_token_ids = verify_ids_host.data() + off;
            opts.keep_logits_on_tail_stage = target.is_pipeline_head();
            verify_logits = &target.ForwardImpl(ctx, session, block_ids_dev_.data_as<int>(), chunk,
                                                /*lastTokenOnly=*/false, opts);
        }
        for (size_t si = 0; si + 1 < q4_stages_.size(); ++si) {
            q4_stages_[si]->sycl_queue_idle = q4_stages_[si]->backend->last_forward_was_l0_;
        }

        int chunk_commit = 0;
        if (banned) {
            ::ops::mask_banned_logits_bf16(dctx, *verify_logits, chunk, V, *banned);
        }
        if (do_sample) {
            std::array<float, kVerifyChunk> u_target{};
            for (int r = 0; r < chunk; ++r) u_target[static_cast<size_t>(r)] = uniform(*sampling->rng);
            aurex::sample_topk_topp_rows_bf16(
                dctx.aurex(), verify_logits->data_as<bf16>(), chunk, V,
                sampling->inv_temperature, eff_k, sampling->top_p, u_target.data(),
                sample_ids_host_, target_topk_ids_host_, target_topk_probs_host_).wait_and_throw();
            for (int r = 0; r < chunk; ++r) {
                if (sample_ids_host_[r] < 0 || sample_ids_host_[r] >= V) {
                    throw std::runtime_error("DFlash2 Qwen4Exp verify sampling returned nonfinite or invalid logits");
                }
            }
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
                GreedyRows(dctx, verify_logits->data_as<bf16>(), chunk, V, chunk_top1);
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

        const bool used_l0_verify = dtarget.last_forward_was_l0_;
        const int idx_ratio = target.cfg_.indexer_compress_ratio > 0 ? target.cfg_.indexer_compress_ratio : 4;
        const int r0 = chunk_start_pos % idx_ratio;
        int restore_idxk_slots = 0;
        if (used_l0_verify && chunk_commit < chunk && r0 > 0 &&
            (r0 + chunk > idx_ratio) && (r0 + chunk_commit < idx_ratio)) {
            for (size_t si = 0; si < q4_stages_.size() && restore_idxk_slots == 0; ++si) {
                auto& st = *q4_stages_[si];
                auto& st_sess = Q4StageSession(session, si);
                for (int l = st.layer_begin; l < st.layer_end; ++l) {
                    if (!st.backend->layers_[static_cast<size_t>(l)].is_linear &&
                        st_sess.layerCaches_[static_cast<size_t>(l)].indexer_k_tail_only) {
                        restore_idxk_slots = r0;
                        break;
                    }
                }
            }
        }
        const auto tr0 = Clock::now();
        if (chunk_commit < chunk) {
            (void)RestoreAndReplayQwen4ExpState(
                ctx, target, session, verify_ids_host.data() + off, chunk_commit, restore_idxk_slots);
        }
        for (size_t si = 0; si < q4_stages_.size(); ++si) {
            auto& st = *q4_stages_[si];
            if (!st.backend->last_forward_was_l0_) {
                auto& st_sess = Q4StageSession(session, si);
                st.backend->CommitStreamedIndexerTail(*st.ctx, st_sess, chunk_start_pos, chunk_start_pos + chunk_commit);
                st.sycl_queue_idle = false;
            }
        }
        const auto tr1 = Clock::now();
        step_rollback_ms += elapsed_ms(tr0, tr1);

        if (chunk_commit > 0) {
            const auto tc0 = Clock::now();
            MergePeerAuxTapsToTail(target, aux_capture_buf_.data_as<bf16>(), chunk_commit,
                                   /*use_l0_decode_path=*/used_l0_verify);
            if (!draft_.TryAppendTargetContextL0(dctx, state, aux_capture_buf_.data_as<bf16>(),
                                                 chunk_start_pos, chunk_commit)) {
                draft_.AppendTargetContext(dctx, state, aux_capture_buf_.data_as<bf16>(),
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
    draft_.SaveSnapshot(ctx_ ? *ctx_ : ctx, state);
}

bool DFlash2Runtime::RestoreSnapshot(Context& ctx, DFlash2DraftModel::State& state, int target_len, bool was_valid) {
    SyncPendingL0();
    for (auto& st : q4_stages_) st->sycl_queue_idle = false;
    return draft_.RestoreSnapshot(ctx_ ? *ctx_ : ctx, state, target_len, was_valid);
}

void DFlash2Runtime::SuspendState(Context& ctx, DFlash2DraftModel::State& state) {
    SyncPendingL0();
    draft_.SuspendState(ctx_ ? *ctx_ : ctx, state);
}

void DFlash2Runtime::ResumeState(Context& ctx, DFlash2DraftModel::State& state) {
    SyncPendingL0();
    draft_.ResumeState(ctx_ ? *ctx_ : ctx, state);
}

size_t DFlash2Runtime::EstimatePdDraftBytes(const DFlash2DraftModel::State& state) const {
    return draft_.EstimatePdDraftBytes(state);
}

size_t DFlash2Runtime::ExportPdDraftState(
    Context& ctx, DFlash2DraftModel::State& state, void* dst, size_t capacity) {
    SyncPendingL0();
    return draft_.ExportPdDraftState(ctx_ ? *ctx_ : ctx, state, dst, capacity);
}

bool DFlash2Runtime::ImportPdDraftState(
    Context& ctx, DFlash2DraftModel::State& state, const void* src, size_t size, int expectedTargetLength) {
    SyncPendingL0();
    for (auto& st : q4_stages_) st->sycl_queue_idle = false;
    return draft_.ImportPdDraftState(ctx_ ? *ctx_ : ctx, state, src, size, expectedTargetLength);
}

void DFlash2Runtime::BeginAuxCapture(Context& ctx, Qwen4ExpBnb4Backend& target, int count) {
    if (!IsReady() || count <= 0) return;
    SyncPendingL0();
    for (auto& st : q4_stages_) st->sycl_queue_idle = false;
    Context& dctx = ctx_ ? *ctx_ : ctx;
    const auto& cfg = draft_.Config();
    const int sw_cap = (cfg.sliding_window > 0) ? (cfg.sliding_window + cfg.block_size) : count;
    const int capture_rows = std::min(count, sw_cap);
    const int capture_off = count - capture_rows;
    bf16* dst = aux_capture_buf_.data_as<bf16>();
    int cap = std::max(kPrefillChunkCap, cfg.block_size);
    if (capture_rows > cap) {
        aux_capture_tmp_ = Tensor::allocate(dctx, {capture_rows, cfg.num_taps() * cfg.hidden_size}, aila::DType::bf16);
        dst = aux_capture_tmp_.data_as<bf16>();
        cap = capture_rows;
    } else {
        aux_capture_tmp_ = Tensor{};
    }
    aux_capture_active_rows_ = count;
    aux_capture_row_offset_ = capture_off;
    for (auto& st : q4_stages_) {
        if (st->is_last_stage) {
            st->backend->dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
            st->backend->dflash2_capture_.aux_hidden_concat_dev = dst;
            st->backend->dflash2_capture_.aux_max_rows = cap;
            st->backend->dflash2_capture_.aux_row_offset = capture_off;
        } else if (!st->stage_tap_layer_indices.empty()) {
            const int nt = static_cast<int>(st->stage_tap_layer_indices.size());
            bf16* st_dst = st->stage_aux_buf.data_as<bf16>();
            if (capture_rows > st->stage_aux_buf.shape(0)) {
                st->stage_aux_tmp = Tensor::allocate(*st->ctx, {capture_rows, nt * cfg.hidden_size}, aila::DType::bf16);
                st_dst = st->stage_aux_tmp.data_as<bf16>();
            } else {
                st->stage_aux_tmp = Tensor{};
            }
            st->backend->dflash2_capture_.capture_layer_indices = &st->stage_tap_layer_indices;
            st->backend->dflash2_capture_.aux_hidden_concat_dev = st_dst;
            st->backend->dflash2_capture_.aux_max_rows = cap;
            st->backend->dflash2_capture_.aux_row_offset = capture_off;
        } else {
            st->backend->dflash2_capture_ = {};
        }
        st->backend->dflash2_capture_.linear_inputs_dev = nullptr;
        st->backend->dflash2_capture_.linear_inputs_stride = 0;
    }
}

void DFlash2Runtime::EndAuxCapture(Qwen4ExpBnb4Backend& target) noexcept {
    target.dflash2_capture_ = {};
    for (auto& st : q4_stages_) {
        st->backend->dflash2_capture_ = {};
    }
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

void DFlash2Runtime::BeginAuxCapture(Context& ctx, MuseGlimmerBackend& target, int count) {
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
}

void DFlash2Runtime::EndAuxCapture(MuseGlimmerBackend& target) noexcept {
    target.dflash2_capture_ = {};
}

void DFlash2Runtime::BeginAuxCapture(Context& ctx, MuseGlimmerBnb4Backend& target, int count) {
    if (!IsReady() || count <= 0) return;
    const auto& cfg = draft_.Config();
    Context& dctx = ctx_ ? *ctx_ : ctx;
    const int sw_cap = (cfg.sliding_window > 0) ? (cfg.sliding_window + cfg.block_size) : count;
    const int capture_rows = std::min(count, sw_cap);
    const int capture_off = count - capture_rows;
    bf16* dst = aux_capture_buf_.data_as<bf16>();
    int cap = std::max(kPrefillChunkCap, cfg.block_size);
    if (capture_rows > cap) {
        aux_capture_tmp_ = Tensor::allocate(dctx, {capture_rows, cfg.num_taps() * cfg.hidden_size}, aila::DType::bf16);
        dst = aux_capture_tmp_.data_as<bf16>();
        cap = capture_rows;
    } else {
        aux_capture_tmp_ = Tensor{};
    }
    aux_capture_active_rows_ = count;
    aux_capture_row_offset_ = capture_off;
    BeginMuseCapture(target, dst, cap);
    if (capture_off > 0) {
        if (muse_stages_.size() <= 1) {
            target.dflash2_capture_.aux_row_offset = -capture_off;
        } else {
            for (auto& st : muse_stages_) {
                if (st->is_last_stage || !st->stage_tap_layer_indices.empty()) {
                    st->backend->dflash2_capture_.aux_row_offset = -capture_off;
                }
            }
        }
    }
}

void DFlash2Runtime::EndAuxCapture(MuseGlimmerBnb4Backend& target) noexcept {
    EndMuseCapture(target);
}

void DFlash2Runtime::CommitAuxCapture(Context& ctx, DFlash2DraftModel::State& state,
                                      int start_pos, int count) {
    if (!IsReady() || count <= 0 || aux_capture_active_rows_ < count) return;
    Context& dctx = ctx_ ? *ctx_ : ctx;
    bf16* src = aux_capture_tmp_.valid() ? aux_capture_tmp_.data_as<bf16>()
                                         : aux_capture_buf_.data_as<bf16>();
    const auto tc0 = Clock::now();
    const int cap_off = std::clamp(aux_capture_row_offset_, 0, count);
    const int cap_rows = count - cap_off;
    if (cap_rows > 0) {
        if (q4_head_target_ && q4_stages_.size() > 1) {
            MergePeerAuxTapsToTail(*q4_head_target_, src, cap_rows, /*use_l0_decode_path=*/false);
        } else if (muse_head_target_ && muse_stages_.size() > 1) {
            MergeMusePeerAuxTapsToTail(*muse_head_target_, src, cap_rows);
        }
        bool used_l0 = false;
        if (cap_rows <= 16) {
            dctx.synchronize();
            if (&dctx != &ctx) {
                ctx.synchronize();
            }
            used_l0 = draft_.TryAppendTargetContextL0(dctx, state, src, start_pos + cap_off, cap_rows);
        }
        if (!used_l0) {
            draft_.AppendTargetContext(dctx, state, src, start_pos + cap_off, cap_rows);
        }
    }
    if (aux_capture_tmp_.valid()) {
        draft_.WaitPendingContextSync();
        draft_.WaitPendingL0ContextSync();
        aux_capture_tmp_ = Tensor{};
    }
    for (auto& st : q4_stages_) {
        st->stage_aux_tmp = Tensor{};
    }
    for (auto& st : muse_stages_) {
        st->stage_aux_tmp = Tensor{};
    }
    stats_.prefill_ctx_ms += elapsed_ms(tc0, Clock::now());
    aux_capture_active_rows_ = 0;
    aux_capture_row_offset_ = 0;
}


DFlash2Runtime::Q4StageState& DFlash2Runtime::GetQ4Stage0Slot(uint32_t slot) {
    if (slot == 0 || q4_stages_.empty()) {
        return *q4_stages_[0];
    }
    if (!q4_stage0_slot1_) {
        const auto& src = *q4_stages_[0];
        auto& sctx = *src.ctx;
        auto& sb = *src.backend;
        const auto& cfg = draft_.Config();
        const int B = cfg.block_size;
        const int H = cfg.hidden_size;
        auto st = std::make_unique<Q4StageState>();
        st->ctx = src.ctx;
        st->backend = src.backend;
        st->tail_ctx = src.tail_ctx;
        st->is_first_stage = src.is_first_stage;
        st->is_last_stage = src.is_last_stage;
        st->layer_begin = src.layer_begin;
        st->layer_end = src.layer_end;
        st->num_stage_linear = src.num_stage_linear;
        st->num_stage_full = src.num_stage_full;
        if (st->num_stage_linear > 0) {
            st->gdn_state_ckpt = Tensor::allocate(
                sctx, {st->num_stage_linear, static_cast<int64_t>(q4_state_floats_)}, aila::DType::f32);
            st->gdn_conv_ckpt = Tensor::allocate(
                sctx, {st->num_stage_linear, static_cast<int64_t>(q4_conv_floats_)}, aila::DType::f32);
        }
        if (st->is_first_stage) {
            st->ple_conv_ckpt = Tensor::allocate(
                sctx, {Qwen4ExpPleState::CONV_STATE_LEN, static_cast<int64_t>(q4_ple_row_floats_)}, aila::DType::f32);
        }
        if (st->num_stage_full > 0 && sb.cfg_.indexer_head_dim > 0) {
            st->indexer_k_tail_ckpt = Tensor::allocate(
                sctx, {st->num_stage_full, 3, sb.cfg_.indexer_head_dim}, aila::DType::bf16);
        }
        st->linear_inputs_dev = Tensor::allocate(
            sctx, {std::max(1, st->num_stage_linear), B, sb.linear_all_dim_}, aila::DType::bf16);
        const int64_t dummy_elems = static_cast<int64_t>(std::max(1, st->num_stage_linear)) *
                                    3LL * static_cast<int64_t>(q4_max_gdn_v_dim_);
        st->rollback_dummy = Tensor::allocate(sctx, {dummy_elems}, aila::DType::bf16);
        st->saved_conv_heads.assign(src.saved_conv_heads.size(), 0);
        st->saved_compressed_blocks.assign(src.saved_compressed_blocks.size(), 0);
        st->stage_tap_layer_indices = src.stage_tap_layer_indices;
        st->stage_tap_global_slots = src.stage_tap_global_slots;
        if (!st->stage_tap_layer_indices.empty()) {
            const int nt = static_cast<int>(st->stage_tap_layer_indices.size());
            st->stage_aux_buf = Tensor::allocate(sctx, {B, nt * H}, aila::DType::bf16);
        }
        q4_stage0_slot1_ = std::move(st);
    }
    return *q4_stage0_slot1_;
}

void DFlash2Runtime::ScatterReceivedStage0AuxToTail(
    bf16* tail_dst_dev, int rows, bool use_l0_decode_path) {
    if (rows <= 0 || q4_stages_.size() <= 1) return;
    auto& st = *q4_stages_[0];
    const int local_taps = static_cast<int>(st.stage_tap_layer_indices.size());
    if (local_taps == 0) return;

    const auto& cfg = draft_.Config();
    const int H = cfg.hidden_size;
    const int total_taps = cfg.num_taps();
    Context& dctx = *ctx_;

    if (use_l0_decode_path && rows <= 8 &&
        tail_dst_dev == aux_capture_buf_.data_as<bf16>()) {
        auto& actx = dctx.aurex();
        const void* src_ptr = st.tail_aux_recv_buf.data();
        if (st.tail_scatter_dst_ptr != tail_dst_dev || st.tail_scatter_src_ptr != src_ptr) {
            st.destroy_scatter_cls();
            st.tail_scatter_dst_ptr = tail_dst_dev;
            st.tail_scatter_src_ptr = src_ptr;
        }
        ze_command_list_handle_t& scl = st.tail_scatter_cl[static_cast<size_t>(rows - 1)];
        if (!scl) {
            ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
            if (zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &scl) == ZE_RESULT_SUCCESS) {
                const size_t vec_bytes = static_cast<size_t>(H) * sizeof(bf16);
                bool ok = true;
                for (int r = 0; r < rows && ok; ++r) {
                    for (int lt = 0; lt < local_taps && ok; ++lt) {
                        const int gt = st.stage_tap_global_slots[static_cast<size_t>(lt)];
                        bf16* dst_p = tail_dst_dev +
                            (static_cast<size_t>(r) * static_cast<size_t>(total_taps) +
                             static_cast<size_t>(gt)) * static_cast<size_t>(H);
                        const bf16* src_p = st.tail_aux_recv_buf.data_as<bf16>() +
                            (static_cast<size_t>(r) * static_cast<size_t>(local_taps) +
                             static_cast<size_t>(lt)) * static_cast<size_t>(H);
                        if (zeCommandListAppendMemoryCopy(scl, dst_p, src_p, vec_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                            ok = false;
                        }
                    }
                }
                if (!ok ||
                    zeCommandListAppendBarrier(scl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                    zeCommandListClose(scl) != ZE_RESULT_SUCCESS) {
                    (void)zeCommandListDestroy(scl);
                    scl = nullptr;
                }
            }
        }
        if (scl &&
            zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), 1, &scl, nullptr) == ZE_RESULT_SUCCESS) {
            return;
        }
    }

    std::array<int, 16> slot_map{};
    for (int lt = 0; lt < local_taps && lt < 16; ++lt) {
        slot_map[static_cast<size_t>(lt)] = st.stage_tap_global_slots[static_cast<size_t>(lt)];
    }
    const int h_vec8 = H / 8;
    const size_t total_items = static_cast<size_t>(rows) * static_cast<size_t>(local_taps) * static_cast<size_t>(h_vec8);
    using vec8 = sycl::vec<bf16, 8>;
    const vec8* src8 = reinterpret_cast<const vec8*>(st.tail_aux_recv_buf.data_as<bf16>());
    vec8* dst8 = reinterpret_cast<vec8*>(tail_dst_dev);
    dctx.queue().submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::range<1>(total_items), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const size_t v = i % static_cast<size_t>(h_vec8);
            const size_t rl = i / static_cast<size_t>(h_vec8);
            const size_t lt = rl % static_cast<size_t>(local_taps);
            const size_t r = rl / static_cast<size_t>(local_taps);
            const size_t gt = static_cast<size_t>(slot_map[lt]);
            dst8[(r * static_cast<size_t>(total_taps) + gt) * static_cast<size_t>(h_vec8) + v] =
                src8[(r * static_cast<size_t>(local_taps) + lt) * static_cast<size_t>(h_vec8) + v];
        });
    });
}

void DFlash2Runtime::DraftQwen4ExpSpecPingPong(
    Qwen4ExpBnb4Backend& target,
    Qwen4ExpBnb4Backend::Session& session,
    DFlash2DraftModel::State& state,
    int32_t anchor_token,
    const DFlash2DraftSamplingParams* sampling,
    DFlash2SpecSessionCtx& out_ctx) {
    const auto& cfg = draft_.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;

    Context& dctx = *ctx_;
    Qwen4ExpBnb4Backend& dtarget = q4_draft_target_ ? *q4_draft_target_ : target;
    auto& tail_sess = Q4StageSession(session, q4_stages_.size() - 1);
    const int start_pos = tail_sess.CurrentLength();
    const bool draft_has_emb = dtarget.embed_host_.valid() || dtarget.embed_mlx_host_.valid();
    const auto& emb_src = draft_has_emb ? dtarget : target;
    const int64_t emb_vocab = emb_src.embed_host_.valid() ? emb_src.embed_host_.shape[0] : emb_src.embed_mlx_host_.vocab;
    auto load_anchor_host_row = [&](int token_id, bf16* dst) {
        if (emb_src.embed_host_.valid()) {
            std::memcpy(dst,
                        emb_src.embed_host_.ptr + static_cast<size_t>(token_id) * static_cast<size_t>(H) * sizeof(bf16),
                        static_cast<size_t>(H) * sizeof(bf16));
        } else {
            const int words_per_row = H / 8;
            const int groups_per_row = H / 64;
            const uint32_t* w_row = emb_src.embed_mlx_host_.weight + static_cast<size_t>(token_id) * words_per_row;
            const bf16* s_row = emb_src.embed_mlx_host_.scales + static_cast<size_t>(token_id) * groups_per_row;
            const bf16* b_row = emb_src.embed_mlx_host_.biases + static_cast<size_t>(token_id) * groups_per_row;
            for (int g = 0; g < groups_per_row; ++g) {
                const float sc = static_cast<float>(s_row[g]);
                const float bi = static_cast<float>(b_row[g]);
                for (int w = 0; w < 8; ++w) {
                    const uint32_t word = w_row[g * 8 + w];
                    const int base = g * 64 + w * 8;
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t q = (word >> (4 * j)) & 0xFu;
                        dst[base + j] = bf16(static_cast<float>(q) * sc + bi);
                    }
                }
            }
        }
    };

    const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    const DFlash2DraftSamplingParams* sel_sampling = (do_sample || banned) ? sampling : nullptr;

    std::vector<int32_t> proposals;
    out_ctx.draft_margins.clear();
    out_ctx.draft_dist = {};
    bool used_l0_draft = false;

    DFlash2LmHeadL0Desc lm_desc{};
    if (dtarget.lmHeadMlxEnabled_ && dtarget.lm_head_mlx_.valid()) {
        lm_desc.kind = DFlash2LmHeadL0Desc::Kind::MLX;
        lm_desc.weight_ptr = dtarget.lm_head_mlx_.packed_weight_tensor()->data();
        lm_desc.scale_ptr = dtarget.lm_head_mlx_.scales_tensor()->data();
        lm_desc.bias_ptr = dtarget.lm_head_mlx_.biases_tensor()->data();
        lm_desc.scale_is_bf16 = (dtarget.lm_head_mlx_.scales_tensor()->dtype() == aila::DType::bf16);
        lm_desc.group_size = dtarget.lm_head_mlx_.group_size();
        lm_desc.bits = dtarget.lm_head_mlx_.bits();
    } else if (dtarget.lmHeadNf4Enabled_) {
        lm_desc.kind = DFlash2LmHeadL0Desc::Kind::NF4;
        lm_desc.weight_ptr = dtarget.lm_head_nf4_weight_.data();
        lm_desc.scale_ptr = dtarget.lm_head_nf4_absmax_.data();
        lm_desc.scale_is_bf16 = (dtarget.lm_head_nf4_absmax_.dtype() == aila::DType::bf16);
        lm_desc.group_size = 64;
    } else if (dtarget.lmHeadQ8Enabled_) {
        lm_desc.kind = DFlash2LmHeadL0Desc::Kind::W8A16;
        lm_desc.weight_ptr = dtarget.lm_head_q8_weight_.data();
        lm_desc.scale_ptr = dtarget.lm_head_q8_scale_.data();
        lm_desc.weight_is_u8 = (dtarget.lm_head_q8_weight_.dtype() == aila::DType::u8);
        lm_desc.scale_is_bf16 = (dtarget.lm_head_q8_scale_.dtype() == aila::DType::bf16);
        lm_desc.group_size = 64;
    }

    const bool has_host_anchor = (q4_mask_embeds_cached_ && q4_anchor_embed_host_ != nullptr &&
                                  emb_vocab > 0 && anchor_token >= 0 && anchor_token < emb_vocab);
    if (lm_desc.kind != DFlash2LmHeadL0Desc::Kind::None && has_host_anchor) {
        load_anchor_host_row(anchor_token, reinterpret_cast<bf16*>(q4_anchor_embed_host_));
        const bf16* mask_dev = block_embeds_dev_.data_as<bf16>() + H;
        used_l0_draft = draft_.TryRunDraftAndSelectL0(
            dctx, state, reinterpret_cast<const bf16*>(q4_anchor_embed_host_), mask_dev, nullptr,
            start_pos, anchor_token, lm_desc, draft_logits_dev_.data_as<bf16>(),
            proposals, &out_ctx.draft_margins, sel_sampling,
            do_sample ? &out_ctx.draft_dist : nullptr);
    }

    if (!used_l0_draft) {
        if (!has_host_anchor || !q4_anchor_embed_host_) {
            throw std::runtime_error("DFlash2 PP-Spec-PingPong requires host-resident anchor embeddings");
        }
        const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
        load_anchor_host_row(anchor_token, reinterpret_cast<bf16*>(q4_anchor_embed_host_));
        (void)dctx.memcpy_h2d_async(block_embeds_dev_.data(), q4_anchor_embed_host_, row_bytes);
        Tensor& draft_hidden = draft_.ForwardBlock(dctx, state, block_embeds_dev_.data_as<bf16>(), start_pos);
        bf16* pred_hidden_ptr = draft_hidden.data_as<bf16>() + H;
        Tensor pred_hidden_view = Tensor::view(dctx, pred_hidden_ptr, {B - 1, H}, aila::DType::bf16);
        dtarget.ForwardLmHead(dctx, pred_hidden_view, draft_logits_dev_, B - 1);
        draft_.SelectTokensFromLogits(dctx, pred_hidden_ptr, draft_logits_dev_.data_as<bf16>(),
                                      anchor_token, proposals, sel_sampling,
                                      do_sample ? &out_ctx.draft_dist : nullptr, &out_ctx.draft_margins);
    }

    out_ctx.session = &session;
    out_ctx.state = &state;
    out_ctx.anchor_token = anchor_token;
    out_ctx.verify_ids.resize(static_cast<size_t>(B));
    out_ctx.verify_ids[0] = anchor_token;
    for (int j = 0; j < B - 1; ++j) {
        if (proposals[static_cast<size_t>(j)] < 0 || proposals[static_cast<size_t>(j)] >= V) {
            throw std::runtime_error("DFlash2Runtime PP-Spec: invalid proposal token");
        }
        out_ctx.verify_ids[static_cast<size_t>(j + 1)] = proposals[static_cast<size_t>(j)];
    }
    out_ctx.block_off = 0;
    out_ctx.used_l0_draft = used_l0_draft;
    out_ctx.has_draft = true;
}

int DFlash2Runtime::ChooseQwen4ExpVerifyChunk(
    const DFlash2SpecSessionCtx& sctx, int max_emit_tokens, bool do_sample) const {
    const int B = draft_.Config().block_size;
    const int off = sctx.block_off;
    const int rem_block = B - off;
    if (rem_block <= 1) return 0;
    constexpr int kVerifyChunk = 4;
    int chunk = std::min(kVerifyChunk, rem_block);
    if (rem_block - chunk == 1 && chunk > 2) chunk -= 1;
    const bool can_use_2 = (rem_block == 2 || rem_block >= 4);
    const bool can_use_3 = (rem_block == 3 || rem_block >= 5);

    static const int s_adaptive_chunk = aila::env::read_int_raw("AILA_DFLASH2_ADAPTIVE_CHUNK", 1);
    static const int s_adaptive_chunk3 = aila::env::read_int_raw("AILA_DFLASH2_ADAPTIVE_CHUNK3", 1);
    static const float s_chunk2_m0 = aila::env::read_float("AILA_DFLASH2_CHUNK2_M0", 2.0f);
    static const float s_chunk2_m1 = aila::env::read_float("AILA_DFLASH2_CHUNK2_M1", 1.5f);
    static const float s_chunk3_m2 = aila::env::read_float("AILA_DFLASH2_CHUNK3_M2", 1.5f);
    static const float s_sample_c2_q0 = aila::env::read_float("AILA_DFLASH2_SAMPLE_CHUNK2_Q0", 0.55f);
    static const float s_sample_c2_q01 = aila::env::read_float("AILA_DFLASH2_SAMPLE_CHUNK2_Q01", 0.30f);
    static const float s_sample_c3_q012 = aila::env::read_float("AILA_DFLASH2_SAMPLE_CHUNK3_Q012", 0.25f);

    if (max_emit_tokens <= 2 && can_use_2) {
        chunk = 2;
    } else if (max_emit_tokens == 3 && can_use_3) {
        chunk = 3;
    } else if (s_adaptive_chunk > 0 && chunk >= 3 &&
               static_cast<int>(sctx.draft_margins.size()) >= off + 2) {
        if (do_sample) {
            const float q0 = sctx.draft_margins[static_cast<size_t>(off)];
            const float q1 = sctx.draft_margins[static_cast<size_t>(off + 1)];
            if (can_use_2 && (q0 < s_sample_c2_q0 || (q0 * q1) < s_sample_c2_q01)) {
                chunk = 2;
            } else if (s_adaptive_chunk3 > 0 && chunk == 4 && can_use_3 &&
                       static_cast<int>(sctx.draft_margins.size()) >= off + 3) {
                const float q2 = sctx.draft_margins[static_cast<size_t>(off + 2)];
                if ((q0 * q1 * q2) < s_sample_c3_q012) chunk = 3;
            }
        } else {
            const float m0 = sctx.draft_margins[static_cast<size_t>(off)];
            const float m1 = sctx.draft_margins[static_cast<size_t>(off + 1)];
            if (can_use_2 && (m0 < s_chunk2_m0 || (m0 < s_chunk2_m0 * 2.0f && m1 < s_chunk2_m1))) {
                chunk = 2;
            } else if (s_adaptive_chunk3 > 0 && chunk == 4 && can_use_3 &&
                       static_cast<int>(sctx.draft_margins.size()) >= off + 3) {
                const float m2 = sctx.draft_margins[static_cast<size_t>(off + 2)];
                if (m2 < s_chunk3_m2) chunk = 3;
            }
        }
    }
    return chunk;
}

void DFlash2Runtime::FlushQwen4ExpSpecStage0Rollback(
    uint32_t slot, DFlash2PendingStage0Rollback& rb) {
    if (!rb.valid || !rb.session) {
        rb.valid = false;
        return;
    }
    auto& st0 = GetQ4Stage0Slot(slot);
    if (rb.commit_len < rb.chunk) {
        (void)RestoreAndReplayQwen4ExpStage(
            st0, *rb.session, rb.verify_tokens.data(), rb.commit_len, rb.restore_idxk_slots);
        WaitStageQ4L0Rollback(st0);
    }
    if (!rb.stage0_was_l0) {
        st0.backend->CommitStreamedIndexerTail(
            *st0.ctx, *rb.session, rb.chunk_start_pos, rb.chunk_start_pos + rb.commit_len);
        st0.sycl_queue_idle = false;
    }
    rb.valid = false;
}

void DFlash2Runtime::RunQwen4ExpSpecStage0(
    Context& head_ctx,
    Qwen4ExpBnb4Backend& head_target,
    DFlash2SpecSessionCtx& sctx,
    int chunk,
    uint32_t slot,
    const DFlash2PendingStage0Rollback* prev_rb) {
    auto& st0 = GetQ4Stage0Slot(slot);
    // 1. Execute any deferred Stage 0 rollback belonging to this slot before overwriting checkpoint!
    if (prev_rb && prev_rb->valid && prev_rb->session) {
        DFlash2PendingStage0Rollback rbCopy = *prev_rb;
        FlushQwen4ExpSpecStage0Rollback(slot, rbCopy);
    }
    // 2. Capture Stage 0 GDN/PLE/QSA checkpoint for next session.
    CaptureQwen4ExpStage(st0, *sctx.session, /*sycl_already_idle=*/st0.sycl_queue_idle);
    WaitStageQ4L0Capture(st0);

    const auto& cfg = draft_.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int local_taps = static_cast<int>(st0.stage_tap_layer_indices.size());
    const int off = sctx.block_off;

    const bool head_has_host_embed = head_target.embed_host_.valid() || head_target.embed_mlx_host_.valid();
    if (!head_has_host_embed) {
        head_ctx.memcpy_h2d(block_ids_dev_.data(), sctx.verify_ids.data() + off,
                            static_cast<size_t>(chunk) * sizeof(int32_t));
    }

    struct Stage0Guard {
        Qwen4ExpBnb4Backend* b;
        ~Stage0Guard() {
            b->dflash2_capture_ = {};
            b->mtp_sycl_idle_for_l0_ = false;
            b->defer_adaptive_swap_to_caller_ = false;
        }
    } guard{st0.backend};

    st0.backend->defer_adaptive_swap_to_caller_ = true;
    if (local_taps > 0) {
        st0.backend->dflash2_capture_.capture_layer_indices = &st0.stage_tap_layer_indices;
        st0.backend->dflash2_capture_.aux_hidden_concat_dev = st0.stage_aux_buf.data_as<bf16>();
        st0.backend->dflash2_capture_.aux_max_rows = B;
    } else {
        st0.backend->dflash2_capture_ = {};
    }
    st0.backend->dflash2_capture_.aux_row_offset = 0;
    st0.backend->dflash2_capture_.linear_inputs_dev = st0.linear_inputs_dev.data_as<bf16>();
    st0.backend->dflash2_capture_.linear_inputs_stride = B;
    st0.backend->dflash2_capture_.indexer_tail_rollback_safe = true;
    st0.backend->mtp_sycl_idle_for_l0_ = (st0.sycl_queue_idle && head_has_host_embed);

    const void* aux_src = (local_taps > 0) ? st0.stage_aux_buf.data() : nullptr;
    const size_t aux_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(local_taps) *
                             static_cast<size_t>(H) * sizeof(bf16);
    head_target.ForwardVerifyStage0(
        head_ctx, *sctx.session,
        head_has_host_embed ? nullptr : block_ids_dev_.data_as<int>(),
        sctx.verify_ids.data() + off, chunk, slot, aux_src, aux_bytes);

    sctx.stage0_was_l0 = st0.backend->last_forward_was_l0_;
    st0.sycl_queue_idle = sctx.stage0_was_l0;
}

DFlash2StepResult DFlash2Runtime::RunQwen4ExpSpecStageTailAndDraft(
    Qwen4ExpBnb4Backend& head_target,
    DFlash2SpecSessionCtx& sctx,
    int chunk,
    uint32_t slot,
    int max_emit_tokens,
    const std::function<bool(int32_t)>& is_eos,
    const DFlash2DraftSamplingParams* sampling,
    DFlash2PendingStage0Rollback& out_stage0_rb,
    bool draft_next_if_continuing,
    const DFlash2DraftSamplingParams* next_sampling) {
    out_stage0_rb = {};
    DFlash2StepResult res{};
    if (max_emit_tokens <= 0) {
        res.stopped_budget = true;
        return res;
    }

    const auto& cfg = draft_.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int off = sctx.block_off;

    Context& dctx = *ctx_;
    auto& st_tail = *q4_stages_.back();
    auto& st0_ref = *q4_stages_[0];
    auto& tail_sess = Q4StageSession(*sctx.session, q4_stages_.size() - 1);
    const int chunk_start_pos = tail_sess.CurrentLength();

    // 1. Capture Tail Stage checkpoint (overlapped with Stage 0 running on GPU 0!).
    CaptureQwen4ExpStage(st_tail, tail_sess, /*sycl_already_idle=*/st_tail.sycl_queue_idle);
    WaitStageQ4L0Capture(st_tail);

    const int local_taps = static_cast<int>(st0_ref.stage_tap_layer_indices.size());
    void* tail_aux_dst = (local_taps > 0) ? st0_ref.tail_aux_recv_buf.data() : nullptr;
    const size_t tail_aux_cap = (local_taps > 0) ? st0_ref.tail_aux_recv_buf.size_bytes() : 0u;

    Tensor* verify_logits = nullptr;
    int tail_argmax_rows = 0;
    std::array<aurex::ArgmaxMarginResult, 4> tail_argmax{};
    {
        struct TailGuard {
            Qwen4ExpBnb4Backend* b;
            ~TailGuard() {
                b->dflash2_capture_ = {};
                b->mtp_sycl_idle_for_l0_ = false;
                b->defer_adaptive_swap_to_caller_ = false;
            }
        } guard{st_tail.backend};

        st_tail.backend->defer_adaptive_swap_to_caller_ = true;
        st_tail.backend->dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        st_tail.backend->dflash2_capture_.aux_hidden_concat_dev = aux_capture_buf_.data_as<bf16>();
        st_tail.backend->dflash2_capture_.aux_max_rows = B;
        st_tail.backend->dflash2_capture_.aux_row_offset = 0;
        st_tail.backend->dflash2_capture_.linear_inputs_dev = st_tail.linear_inputs_dev.data_as<bf16>();
        st_tail.backend->dflash2_capture_.linear_inputs_stride = B;
        st_tail.backend->dflash2_capture_.indexer_tail_rollback_safe = true;
        st_tail.backend->mtp_sycl_idle_for_l0_ = st_tail.sycl_queue_idle;

        verify_logits = &head_target.ForwardVerifyStageTail(
            *sctx.session, chunk, slot, tail_aux_dst, tail_aux_cap,
            &tail_argmax_rows, &tail_argmax);
    }

    const bool used_l0_verify = st_tail.backend->last_forward_was_l0_;
    const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    const int eff_k = do_sample ? ((sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k) : 1;
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);

    bool finished_block = false;
    int chunk_commit = 0;
    if (banned) {
        ::ops::mask_banned_logits_bf16(dctx, *verify_logits, chunk, V, *banned);
    }
    if (do_sample) {
        std::array<float, 4> u_target{};
        for (int r = 0; r < chunk; ++r) u_target[static_cast<size_t>(r)] = uniform(*sampling->rng);
        aurex::sample_topk_topp_rows_bf16(
            dctx.aurex(), verify_logits->data_as<bf16>(), chunk, V,
            sampling->inv_temperature, eff_k, sampling->top_p, u_target.data(),
            sample_ids_host_, target_topk_ids_host_, target_topk_probs_host_).wait_and_throw();
        for (int r = 0; r < chunk; ++r) {
            if (sample_ids_host_[r] < 0 || sample_ids_host_[r] >= V) {
                throw std::runtime_error("DFlash2 Qwen4Exp PP verify sampling returned nonfinite or invalid logits");
            }
        }

        const int K = sctx.draft_dist.top_k;
        for (int i = 0; i < chunk; ++i) {
            const int global_idx = off + i;
            const bool has_next_draft = (global_idx + 1 < B);
            if (!has_next_draft) {
                const int32_t bonus = sample_ids_host_[i];
                res.emitted_tokens.push_back(bonus);
                chunk_commit = i + 1;
                if (is_eos && is_eos(bonus)) res.stopped_eos = true;
                else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) res.stopped_budget = true;
                finished_block = true;
                break;
            }
            const int32_t x = sctx.verify_ids[static_cast<size_t>(global_idx + 1)];
            const int32_t* t_ids = target_topk_ids_host_ + static_cast<size_t>(i) * static_cast<size_t>(eff_k);
            const float* t_probs = target_topk_probs_host_ + static_cast<size_t>(i) * static_cast<size_t>(eff_k);
            const int d_cnt = (global_idx < static_cast<int>(sctx.draft_dist.counts.size()))
                ? sctx.draft_dist.counts[static_cast<size_t>(global_idx)] : 0;
            const int32_t* d_ids = sctx.draft_dist.ids.data() + static_cast<size_t>(global_idx) * static_cast<size_t>(K);
            const float* d_probs = sctx.draft_dist.probs.data() + static_cast<size_t>(global_idx) * static_cast<size_t>(K);

            float p_x = 0.0f;
            for (int t = 0; t < eff_k; ++t) { if (t_ids[t] == x) { p_x = t_probs[t]; break; } }
            float q_x = 0.0f;
            for (int t = 0; t < d_cnt; ++t) { if (d_ids[t] == x) { q_x = d_probs[t]; break; } }
            const float alpha = (q_x > 0.0f) ? std::min(1.0f, p_x / q_x) : 0.0f;
            if (uniform(*sampling->rng) <= alpha) {
                res.emitted_tokens.push_back(x);
                chunk_commit = i + 1;
                res.accept_len += 1;
                if (is_eos && is_eos(x)) { res.stopped_eos = true; finished_block = true; break; }
                if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) {
                    res.stopped_budget = true; finished_block = true; break;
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
                finished_block = true;
                break;
            }
        }
    } else {
        std::vector<int32_t> chunk_top1(static_cast<size_t>(chunk), 0);
        if (!banned && tail_argmax_rows == chunk) {
            for (int i = 0; i < chunk; ++i) {
                const auto& lr = tail_argmax[static_cast<size_t>(i)];
                if (lr.nonfinite || lr.index < 0 || lr.index >= V) {
                    throw std::runtime_error("DFlash2 PP-Spec: nonfinite/invalid L0 argmax");
                }
                chunk_top1[static_cast<size_t>(i)] = lr.index;
            }
        } else {
            GreedyRows(dctx, verify_logits->data_as<bf16>(), chunk, V, chunk_top1);
        }
        for (int i = 0; i < chunk; ++i) {
            const int32_t pred = chunk_top1[static_cast<size_t>(i)];
            const int global_idx = off + i;
            const bool has_next_draft = (global_idx + 1 < B);
            const int32_t next_draft = has_next_draft ? sctx.verify_ids[static_cast<size_t>(global_idx + 1)] : -1;

            res.emitted_tokens.push_back(pred);
            chunk_commit = i + 1;

            if (is_eos && is_eos(pred)) { res.stopped_eos = true; finished_block = true; break; }
            if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) {
                res.stopped_budget = true; finished_block = true; break;
            }
            if (has_next_draft && pred == next_draft) {
                res.accept_len += 1;
            } else {
                finished_block = true;
                break;
            }
        }
    }
    res.commit_len = chunk_commit;
    if (!res.emitted_tokens.empty()) res.next_anchor = res.emitted_tokens.back();

    // 2. Roll back Tail Stage locally & schedule deferred Stage 0 rollback for GPU 0!
    const int idx_ratio = head_target.cfg_.indexer_compress_ratio > 0 ? head_target.cfg_.indexer_compress_ratio : 4;
    const int r0 = chunk_start_pos % idx_ratio;
    int restore_idxk_slots = 0;
    if (used_l0_verify && chunk_commit < chunk && r0 > 0 &&
        (r0 + chunk > idx_ratio) && (r0 + chunk_commit < idx_ratio)) {
        for (int l = st_tail.layer_begin; l < st_tail.layer_end; ++l) {
            if (!st_tail.backend->layers_[static_cast<size_t>(l)].is_linear &&
                tail_sess.layerCaches_[static_cast<size_t>(l)].indexer_k_tail_only) {
                restore_idxk_slots = r0;
                break;
            }
        }
        if (restore_idxk_slots == 0) {
            for (int l = st0_ref.layer_begin; l < st0_ref.layer_end; ++l) {
                if (!st0_ref.backend->layers_[static_cast<size_t>(l)].is_linear &&
                    sctx.session->layerCaches_[static_cast<size_t>(l)].indexer_k_tail_only) {
                    restore_idxk_slots = r0;
                    break;
                }
            }
        }
    }
    if (chunk_commit < chunk) {
        (void)RestoreAndReplayQwen4ExpStage(
            st_tail, tail_sess, sctx.verify_ids.data() + off, chunk_commit, restore_idxk_slots);
    }
    if (!used_l0_verify) {
        st_tail.backend->CommitStreamedIndexerTail(
            dctx, tail_sess, chunk_start_pos, chunk_start_pos + chunk_commit);
        st_tail.sycl_queue_idle = false;
    } else {
        st_tail.sycl_queue_idle = !do_sample && !banned;
    }

    if (chunk_commit < chunk || !sctx.stage0_was_l0) {
        out_stage0_rb.valid = true;
        out_stage0_rb.session = sctx.session;
        for (int i = 0; i < chunk && i < 4; ++i) {
            out_stage0_rb.verify_tokens[static_cast<size_t>(i)] = sctx.verify_ids[static_cast<size_t>(off + i)];
        }
        out_stage0_rb.chunk_start_pos = chunk_start_pos;
        out_stage0_rb.chunk = chunk;
        out_stage0_rb.commit_len = chunk_commit;
        out_stage0_rb.restore_idxk_slots = restore_idxk_slots;
        out_stage0_rb.stage0_was_l0 = sctx.stage0_was_l0;
    }

    // 3. Scatter already-received Stage 0 aux taps & append committed rows to Draft KV on GPU 1!
    if (chunk_commit > 0) {
        ScatterReceivedStage0AuxToTail(aux_capture_buf_.data_as<bf16>(), chunk_commit, used_l0_verify);
        if (!draft_.TryAppendTargetContextL0(dctx, *sctx.state, aux_capture_buf_.data_as<bf16>(),
                                             chunk_start_pos, chunk_commit)) {
            draft_.AppendTargetContext(dctx, *sctx.state, aux_capture_buf_.data_as<bf16>(),
                                       chunk_start_pos, chunk_commit);
        }
    }
    WaitStageQ4L0Rollback(st_tail);

    stats_.verify_steps += 1;
    stats_.total_emitted += static_cast<uint64_t>(res.emitted_tokens.size());
    stats_.total_accepted_draft += static_cast<uint64_t>(res.accept_len);

    // 4. Advance or re-draft on GPU 1 while GPU 0 is still crunching the next session!
    if (!finished_block && !res.stopped_eos && !res.stopped_budget && (off + chunk < B)) {
        sctx.block_off = off + chunk;
        sctx.has_draft = true;
    } else {
        sctx.block_off = 0;
        sctx.has_draft = false;
        if (draft_next_if_continuing && !res.stopped_eos && !res.stopped_budget && res.next_anchor >= 0) {
            DraftQwen4ExpSpecPingPong(head_target, *sctx.session, *sctx.state,
                                      res.next_anchor, next_sampling, sctx);
        }
    }
    return res;
}

void DFlash2Runtime::EnsureMuseBuffers(Context& head_ctx, MuseGlimmerBnb4Backend& head_target) {
    muse_stages_.clear();
    muse_mask_embeds_cached_ = false;
    muse_embed_via_host_ = false;
    if (!head_target.is_pipeline_head()) return;

    const auto& cfg = draft_.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int cap_rows = std::max(kPrefillChunkCap, B);
    muse_head_ids_dev_ = Tensor::allocate(head_ctx, {cap_rows}, aila::DType::s32);
    muse_head_embeds_dev_ = Tensor::allocate(head_ctx, {B, H}, aila::DType::bf16);
    runtime_device_bytes_ += muse_head_ids_dev_.size_bytes() + muse_head_embeds_dev_.size_bytes();

    auto add_stage = [&](Context& sctx, MuseGlimmerBnb4Backend& sb) {
        auto st = std::make_unique<MuseStageState>();
        st->ctx = &sctx;
        st->backend = &sb;
        st->is_last_stage = sb.pipeline_stage_config().is_last_stage();
        st->layer_begin = sb.stage_layer_begin();
        st->layer_end = sb.stage_layer_end();
        if (!st->is_last_stage) {
            for (int t = 0; t < cfg.num_taps(); ++t) {
                const int tap_l = cfg.capture_layer_indices[static_cast<size_t>(t)];
                // capture_layer_indices are 1-based (after executing layer tap_l - 1).
                const int producer_layer = tap_l - 1;
                if (producer_layer >= st->layer_begin && producer_layer < st->layer_end) {
                    st->stage_tap_layer_indices.push_back(tap_l);
                    st->stage_tap_global_slots.push_back(t);
                }
            }
            if (!st->stage_tap_layer_indices.empty()) {
                const int nt = static_cast<int>(st->stage_tap_layer_indices.size());
                st->stage_aux_buf = Tensor::allocate(sctx, {cap_rows, nt * H}, aila::DType::bf16);
                st->stage_aux_buf_s1 = Tensor::allocate(sctx, {cap_rows, nt * H}, aila::DType::bf16);
                st->tail_aux_recv_buf = Tensor::allocate(*ctx_, {cap_rows, nt * H}, aila::DType::bf16);
                st->tail_aux_recv_buf_s1 = Tensor::allocate(*ctx_, {cap_rows, nt * H}, aila::DType::bf16);
                runtime_device_bytes_ += st->stage_aux_buf.size_bytes() + st->stage_aux_buf_s1.size_bytes() +
                                         st->tail_aux_recv_buf.size_bytes() + st->tail_aux_recv_buf_s1.size_bytes();
            }
        }
        muse_stages_.push_back(std::move(st));
    };

    add_stage(head_ctx, head_target);
    for (int p = 0; p < head_target.PipelinePeerCount(); ++p) {
        add_stage(head_target.PipelinePeerContext(p), head_target.PipelinePeerBackend(p));
    }

    // Cache B-1 mask token embedding rows on the tail GPU when embeddings live
    // on host mmap (30B model): each StepMuse only uploads the 1 anchor row (13 KB).
    if (head_target.embed_host_.valid()) {
        const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
        const int mask_id = cfg.mask_token_id;
        if (mask_id >= 0 && mask_id < head_target.embed_host_.shape[0]) {
            std::vector<uint8_t> mask_rows(static_cast<size_t>(B - 1) * row_bytes);
            const uint8_t* src_mask = head_target.embed_host_.ptr + static_cast<size_t>(mask_id) * row_bytes;
            for (int r = 0; r < B - 1; ++r) {
                std::memcpy(mask_rows.data() + static_cast<size_t>(r) * row_bytes, src_mask, row_bytes);
            }
            ctx_->memcpy_h2d(static_cast<uint8_t*>(block_embeds_dev_.data()) + row_bytes,
                             mask_rows.data(), mask_rows.size());
            muse_mask_embeds_cached_ = true;
            muse_embed_via_host_ = true;
        }
    }
}

void DFlash2Runtime::BeginMuseCapture(MuseGlimmerBnb4Backend& head_target,
                                      bf16* tail_dst_dev, int cap_rows) {
    const auto& cfg = draft_.Config();
    const int H = cfg.hidden_size;
    if (muse_stages_.size() <= 1) {
        head_target.dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        head_target.dflash2_capture_.aux_hidden_concat_dev = tail_dst_dev;
        head_target.dflash2_capture_.aux_max_rows = cap_rows;
        head_target.dflash2_capture_.aux_row_offset = 0;
        return;
    }
    for (auto& st : muse_stages_) {
        if (st->is_last_stage) {
            st->backend->dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
            st->backend->dflash2_capture_.aux_hidden_concat_dev = tail_dst_dev;
            st->backend->dflash2_capture_.aux_max_rows = cap_rows;
            st->backend->dflash2_capture_.aux_row_offset = 0;
        } else if (!st->stage_tap_layer_indices.empty()) {
            const int nt = static_cast<int>(st->stage_tap_layer_indices.size());
            bf16* dst = st->stage_aux_buf.data_as<bf16>();
            int stage_cap = static_cast<int>(st->stage_aux_buf.shape(0));
            if (cap_rows > stage_cap) {
                st->stage_aux_tmp = Tensor::allocate(*st->ctx, {cap_rows, nt * H}, aila::DType::bf16);
                dst = st->stage_aux_tmp.data_as<bf16>();
                stage_cap = cap_rows;
            } else {
                st->stage_aux_tmp = Tensor{};
            }
            st->backend->dflash2_capture_.capture_layer_indices = &st->stage_tap_layer_indices;
            st->backend->dflash2_capture_.aux_hidden_concat_dev = dst;
            st->backend->dflash2_capture_.aux_max_rows = stage_cap;
            st->backend->dflash2_capture_.aux_row_offset = 0;
        } else {
            st->backend->dflash2_capture_ = {};
        }
    }
}

void DFlash2Runtime::EndMuseCapture(MuseGlimmerBnb4Backend& head_target) noexcept {
    if (muse_stages_.size() <= 1) {
        head_target.dflash2_capture_ = {};
        return;
    }
    for (auto& st : muse_stages_) {
        st->backend->dflash2_capture_ = {};
    }
}

void DFlash2Runtime::MergeMusePeerAuxTapsToTail(
    MuseGlimmerBnb4Backend& head_target, bf16* tail_dst_dev, int rows) {
    if (rows <= 0 || muse_stages_.size() <= 1) return;
    auto* transport = head_target.PipelineTransport();
    if (!transport) return;
    const auto& cfg = draft_.Config();
    const int H = cfg.hidden_size;
    const int total_taps = cfg.num_taps();
    Context& dctx = *ctx_;

    for (size_t s = 0; s + 1 < muse_stages_.size(); ++s) {
        auto& st = *muse_stages_[s];
        const int local_taps = static_cast<int>(st.stage_tap_layer_indices.size());
        if (local_taps == 0) continue;

        const bf16* src_stage = st.stage_aux_tmp.valid()
            ? st.stage_aux_tmp.data_as<bf16>()
            : st.stage_aux_buf.data_as<bf16>();
        const size_t copy_bytes = static_cast<size_t>(rows) * static_cast<size_t>(local_taps) *
                                  static_cast<size_t>(H) * sizeof(bf16);

        bf16* recv_ptr = st.tail_aux_recv_buf.data_as<bf16>();
        if (rows > st.tail_aux_recv_buf.shape(0)) {
            st.tail_aux_recv_tmp = Tensor::allocate(dctx, {rows, local_taps * H}, aila::DType::bf16);
            recv_ptr = st.tail_aux_recv_tmp.data_as<bf16>();
        }
        transport->CopyDeviceToDevice(*st.ctx, src_stage, dctx, recv_ptr, copy_bytes);

        if (local_taps > 16 || (H % 8) != 0) {
            throw std::runtime_error(
                "DFlash2Runtime: merge peer aux taps requires local_taps <= 16 and H % 8 == 0");
        }
        std::array<int, 16> slot_map{};
        for (int lt = 0; lt < local_taps; ++lt) {
            slot_map[static_cast<size_t>(lt)] = st.stage_tap_global_slots[static_cast<size_t>(lt)];
        }
        const int h_vec8 = H / 8;
        const size_t total_items = static_cast<size_t>(rows) * static_cast<size_t>(local_taps) * static_cast<size_t>(h_vec8);
        using vec8 = sycl::vec<bf16, 8>;
        const vec8* src8 = reinterpret_cast<const vec8*>(recv_ptr);
        vec8* dst8 = reinterpret_cast<vec8*>(tail_dst_dev);
        dctx.queue().submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(total_items), [=](sycl::id<1> idx) {
                const size_t i = idx[0];
                const size_t v = i % static_cast<size_t>(h_vec8);
                const size_t rl = i / static_cast<size_t>(h_vec8);
                const size_t lt = rl % static_cast<size_t>(local_taps);
                const size_t r = rl / static_cast<size_t>(local_taps);
                const size_t gt = static_cast<size_t>(slot_map[lt]);
                dst8[(r * static_cast<size_t>(total_taps) + gt) * static_cast<size_t>(h_vec8) + v] = src8[i];
            });
        });
        if (st.tail_aux_recv_tmp.valid()) {
            dctx.synchronize();
            st.tail_aux_recv_tmp = Tensor{};
        }
    }
}

bool DFlash2Runtime::InitMuse(Context& ctx,
                              MuseGlimmerBnb4Backend& target,
                              const std::string& draft_model_dir,
                              const DFlash2LoadOptions& options,
                              std::string* error_message) {
    if (target.is_pipeline_stage() && !target.is_pipeline_head()) {
        if (error_message) {
            *error_message =
                "DFlash 2 InitMuse must be called with the pipeline head stage (not a follower)";
        }
        return false;
    }
    const bool is_pp = target.is_pipeline_head();
    Context& draft_ctx = is_pp ? target.PipelineTailContext() : ctx;
    MuseGlimmerBnb4Backend& tail_target = is_pp ? target.PipelineTailBackend() : target;
    if (!draft_.Load(draft_ctx, draft_model_dir, options, error_message)) {
        return false;
    }
    if (!ValidateDFlash2AgainstTarget(
            draft_.Config(), target.hidden_size(), target.vocab_size(),
            target.num_hidden_layers(), error_message)) {
        return false;
    }
    ctx_ = &draft_ctx;
    head_ctx_ = &ctx;
    muse_head_target_ = &target;
    muse_tail_target_ = &tail_target;
    EnsureCommonBuffers(draft_ctx);
    EnsureMuseBuffers(ctx, target);
    stats_.Reset(draft_.Config().num_proposals());
    AILA_LOG_INFO("[DFlash2Runtime] Initialized for Muse Glimmer target (pp_stages=%zu): runtime_scratch=%.1fMB draft_vram=%.1fMB draft_host=%.1fMB",
                  std::max<size_t>(1, muse_stages_.size()),
                  static_cast<double>(runtime_device_bytes_) / (1024.0 * 1024.0),
                  static_cast<double>(draft_.WeightDeviceBytes()) / (1024.0 * 1024.0),
                  static_cast<double>(draft_.WeightHostBytes()) / (1024.0 * 1024.0));
    return true;
}


int32_t DFlash2Runtime::PrefillMuse(Context& ctx,
                                    MuseGlimmerBnb4Backend& target,
                                    MuseGlimmerBnb4Backend::Session& session,
                                    DFlash2DraftModel::State& state,
                                    const std::vector<int32_t>& prompt_tokens,
                                    const DFlash2DraftSamplingParams* sampling) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("DFlash2Runtime::PrefillMuse: empty prompt_tokens");
    }
    state.Reset();
    state.RecordTokens(0, prompt_tokens.data(), static_cast<int>(prompt_tokens.size()));
    const auto& cfg = draft_.Config();
    const int total = static_cast<int>(prompt_tokens.size());
    const int aux_cap = static_cast<int>(aux_capture_buf_.shape(0));
    const int chunk_cap = std::max(
        1, std::min(aux_cap, aila::env::read_int("AILA_MUSEGLIMMER_DFLASH2_PREFILL_CHUNK", 256)));
    const bool is_pp = (muse_stages_.size() > 1);
    Context& dctx = ctx_ ? *ctx_ : ctx;

    struct CaptureGuard {
        DFlash2Runtime& rt;
        MuseGlimmerBnb4Backend& b;
        ~CaptureGuard() { rt.EndMuseCapture(b); }
    } guard{*this, target};

    Tensor* last_logits = nullptr;
    bf16* aux_ptr = aux_capture_buf_.data_as<bf16>();
    int32_t* ids_ptr = is_pp ? muse_head_ids_dev_.data_as<int32_t>() : block_ids_dev_.data_as<int32_t>();
    for (int off = 0; off < total; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, total - off);
        const int start_pos = session.CurrentLength();
        ctx.memcpy_h2d(ids_ptr, prompt_tokens.data() + off,
                       static_cast<size_t>(chunk) * sizeof(int32_t));
        BeginMuseCapture(target, aux_ptr, aux_cap);
        last_logits = &target.Forward(ctx, session, ids_ptr, chunk);
        if (is_pp) {
            MergeMusePeerAuxTapsToTail(target, aux_ptr, chunk);
        }
        const auto tc0 = Clock::now();
        draft_.AppendTargetContext(dctx, state, aux_ptr, start_pos, chunk);
        stats_.prefill_ctx_ms += elapsed_ms(tc0, Clock::now());
    }
    draft_.WaitPendingContextSync();

    const int V = target.vocab_size();
    bf16* logits_for_sample = last_logits->data_as<bf16>();
    if (is_pp && target.PipelineTransport()) {
        // Copy the single final prefill logits row (404 KB) to tail scratch so
        // greedy/sampling reuses dctx's host-pinned buffers.
        target.PipelineTransport()->CopyDeviceToDevice(
            ctx, last_logits->data(), dctx, draft_logits_dev_.data(),
            static_cast<size_t>(V) * sizeof(bf16));
        logits_for_sample = draft_logits_dev_.data_as<bf16>();
    }
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    if (banned) {
        Tensor logits_view_for_ban = Tensor::view(dctx, logits_for_sample, {1, V}, aila::DType::bf16);
        ::ops::mask_banned_logits_bf16(dctx, logits_view_for_ban, 1, V, *banned);
    }
    if (sampling && sampling->do_sample && sampling->rng) {
        const int eff_k = (sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k;
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        const float u0 = uniform(*sampling->rng);
        aurex::sample_topk_topp_bf16(
            dctx.aurex(), logits_for_sample, V,
            sampling->inv_temperature, eff_k, sampling->top_p, u0,
            sample_ids_host_).wait_and_throw();
        return sample_ids_host_[0];
    }
    std::vector<int32_t> first_tok;
    GreedyRows(dctx, logits_for_sample, 1, V, first_tok);
    return first_tok[0];
}

DFlash2StepResult DFlash2Runtime::StepMuse(
    Context& ctx,
    MuseGlimmerBnb4Backend& target,
    MuseGlimmerBnb4Backend::Session& session,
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
    const bool is_pp = (muse_stages_.size() > 1);
    const int start_pos = is_pp ? session.PipelineTailLength() : session.CurrentLength();
    const int aux_cap = static_cast<int>(aux_capture_buf_.shape(0));
    Context& dctx = ctx_ ? *ctx_ : ctx;
    MuseGlimmerBnb4Backend& lm_target = (is_pp && muse_tail_target_) ? *muse_tail_target_ : target;
    int32_t* head_ids_ptr = is_pp ? muse_head_ids_dev_.data_as<int32_t>() : block_ids_dev_.data_as<int32_t>();

    const auto t0 = Clock::now();
    const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    const DFlash2DraftSamplingParams* sel_sampling = (do_sample || banned) ? sampling : nullptr;

    // C10-2: Consume a prefetched speculative Stage 0 block (if valid & matching anchor)
    // when in a confident 15/15 Prompt Lookup streak on PP=2 greedy decode.
    // Disabled by default: advancing Stage 0 ahead of Stage 1 violates
    // Session::ForwardWindow's committed-length invariant (after == before + consumedInputs)
    // on PP=2 server runs.
    static const int s_lookup_spec_s0 =
        aila::env::read_int_raw("AILA_MUSE_LOOKUP_SPEC_S0", 0);
    bool consumed_spec_s0 = false;
    uint32_t cur_spec_slot = 0u;
    int lookup_best_pos = -1;
    if (state.spec_s0_valid) {
        const bool can_consume =
            s_lookup_spec_s0 > 0 && is_pp && muse_stages_.size() == 2 &&
            !do_sample && !banned && !force_reject_all_ &&
            state.spec_s0_start_pos == start_pos &&
            static_cast<int>(state.spec_s0_ids.size()) == B &&
            state.spec_s0_ids[0] == anchor_token;
        if (can_consume) {
            consumed_spec_s0 = true;
            cur_spec_slot = state.spec_s0_slot;
            lookup_best_pos = state.spec_s0_match_pos;
        } else {
            // Discard the unconsumed Stage 0 prefetch slot and rewind Stage 0 cursor to Stage 1.
            if (is_pp && muse_stages_.size() == 2) {
                if (target.PipelineTransport()) {
                    target.PipelineTransport()->DiscardSlot(0, state.spec_s0_slot);
                }
                (void)target.TruncateLocalStage(session, start_pos);
            }
            state.lookup_full_streak = 0;
        }
        state.ClearSpecS0();
    }

    std::vector<int32_t> proposals;
    std::vector<float> draft_margins;
    DFlash2DraftDist draft_dist{};
    bool used_l0_draft = false;
    bool used_prompt_lookup = false;
    Clock::time_point t1 = t0, t2 = t0, t3 = t0, t4 = t0;

    if (consumed_spec_s0) {
        proposals.assign(state.lookup_tokens.begin() + (lookup_best_pos + 1),
                         state.lookup_tokens.begin() + (lookup_best_pos + B));
        used_prompt_lookup = true;
        used_l0_draft = true;
        t1 = Clock::now(); t2 = t1; t3 = t1; t4 = t1;
    }

    // C1l: Zero-VRAM Prompt Lookup inside DFlash-2 (greedy only).
    // When the recent suffix matches an earlier occurrence in the last 4096 tokens,
    // skip the ~16 ms drafter and verify the copied continuation directly.
    static const int s_muse_prompt_lookup =
        aila::env::read_int_raw("AILA_MUSE_PROMPT_LOOKUP", 1);
    static const bool s_muse_suffix_drafter =
        aila::env::read_flag("AILA_MUSE_SUFFIX_DRAFTER", true);
    static const int s_muse_lookup_min_ngram =
        std::clamp(aila::env::read_int_raw("AILA_MUSE_LOOKUP_MIN_NGRAM", 4), 2, 16);
    static const int s_muse_lookup_max_ngram =
        std::clamp(aila::env::read_int_raw("AILA_MUSE_LOOKUP_MAX_NGRAM", 8), s_muse_lookup_min_ngram, 32);
    static const int s_muse_lookup_window =
        std::max(64, aila::env::read_int_raw("AILA_MUSE_LOOKUP_WINDOW", 4096));
    if (!used_prompt_lookup && s_muse_prompt_lookup > 0 && !do_sample && B >= 5 && max_emit_tokens >= 2 &&
        state.lookup_tokens.size() >= static_cast<size_t>(s_muse_lookup_min_ngram) &&
        start_pos > 0 && static_cast<size_t>(start_pos) <= state.lookup_tokens.size()) {
        if (state.lookup_cooldown > 0) {
            state.lookup_cooldown -= 1;
        } else if (s_muse_suffix_drafter && state.suffix_drafter.size() == static_cast<size_t>(start_pos)) {
            const int min_avail = 4;
            int match_len = 0;
            int match_end = -1;
            bool hit_rename = false;
            std::vector<int32_t> tmp(static_cast<size_t>(B - 1), anchor_token);
            const int avail = state.suffix_drafter.propose_after(
                &anchor_token, 1, B - 1, tmp.data(), &match_len, &match_end, &hit_rename);
            if (match_len >= s_muse_lookup_min_ngram && avail >= min_avail) {
                proposals.resize(static_cast<size_t>(B - 1), anchor_token);
                for (int j = 0; j < avail; ++j) {
                    proposals[static_cast<size_t>(j)] = tmp[static_cast<size_t>(j)];
                }
                for (int j = avail; j < B - 1; ++j) {
                    proposals[static_cast<size_t>(j)] = tmp[static_cast<size_t>(j % avail)];
                }
                used_prompt_lookup = true;
                used_l0_draft = true;
                lookup_best_pos = hit_rename ? -1 : match_end;
                t1 = Clock::now();
                t2 = t1;
                t3 = t1;
                t4 = t1;
            }
        } else {
            const auto& hist = state.lookup_tokens;
            const int end_pos = start_pos;
            const int search_lo = std::max(s_muse_lookup_min_ngram - 1, end_pos - s_muse_lookup_window);
            const int min_avail = 4;
            int best_pos = -1;
            int best_len = 0;
            // Search backwards for the longest suffix match ending at anchor_token.
            for (int p = end_pos - 1 - min_avail; p >= search_lo; --p) {
                if (hist[static_cast<size_t>(p)] != anchor_token) continue;
                int mlen = 1;
                const int max_m = std::min({s_muse_lookup_max_ngram, p + 1, end_pos});
                while (mlen < max_m &&
                       hist[static_cast<size_t>(p - mlen)] == hist[static_cast<size_t>(end_pos - mlen)]) {
                    ++mlen;
                }
                if (mlen >= s_muse_lookup_min_ngram && mlen > best_len) {
                    best_len = mlen;
                    best_pos = p;
                    if (best_len == s_muse_lookup_max_ngram) break;
                }
            }
            if (best_pos >= 0) {
                const int avail = std::min(B - 1, end_pos - 1 - best_pos);
                if (avail >= min_avail) {
                    proposals.resize(static_cast<size_t>(B - 1), anchor_token);
                    for (int j = 0; j < avail; ++j) {
                        proposals[static_cast<size_t>(j)] = hist[static_cast<size_t>(best_pos + 1 + j)];
                    }
                    // If the match ends near the tip, cycle the repeat span for remaining draft slots.
                    for (int j = avail; j < B - 1; ++j) {
                        proposals[static_cast<size_t>(j)] = hist[static_cast<size_t>(best_pos + 1 + (j % avail))];
                    }
                    used_prompt_lookup = true;
                    used_l0_draft = true;
                    lookup_best_pos = best_pos;
                    t1 = Clock::now();
                    t2 = t1;
                    t3 = t1;
                    t4 = t1;
                }
            }
        }
    }

    // 1-4. Try monolithic Level Zero Draft + LM Head + TopK + Selector fast path on tail GPU.
    // This also activates the QTile=4 Split-K block attention kernel (C1e-dflash-attn) and
    // skips eager SYCL launch overhead for all 5 draft layers.
    static const bool s_c1_trees = aila::env::read_flag("AILA_MUSE_SPECPP_DRAFT_TREES", true);
    static const int s_c1_tree_k = std::clamp(
        aila::env::read_int_raw("AILA_MUSE_DRAFT_TREE_CHILDREN", 6), 1, 16);
    const bool want_c1_tree = s_c1_trees && !used_prompt_lookup && !do_sample && !sel_sampling && !force_reject_all_;
    ::ops::DFlash2DraftTree c1_tree{};
    bool has_c1_tree = false;
    if (!used_prompt_lookup) {
        DFlash2LmHeadL0Desc lm_desc{};
        if (lm_target.lm_head_nf4_enabled_) {
            lm_desc.kind = lm_target.lm_head_int4sym_enabled_
                ? DFlash2LmHeadL0Desc::Kind::INT4Sym
                : DFlash2LmHeadL0Desc::Kind::NF4;
            lm_desc.weight_ptr = lm_target.lm_head_nf4_weight_.data();
            lm_desc.scale_ptr = lm_target.lm_head_nf4_absmax_.data();
            lm_desc.scale_is_bf16 = (lm_target.lm_head_nf4_absmax_.dtype() == aila::DType::bf16);
            lm_desc.s4_ba = lm_target.lm_head_int4sym_s4_ba_;
            lm_desc.group_size = 64;
        } else if (lm_target.lm_head_q8_enabled_) {
            lm_desc.kind = DFlash2LmHeadL0Desc::Kind::W8A16;
            lm_desc.weight_ptr = lm_target.lm_head_q8_weight_.data();
            lm_desc.scale_ptr = lm_target.lm_head_q8_scale_.data();
            lm_desc.weight_is_u8 = (lm_target.lm_head_q8_weight_.dtype() == aila::DType::u8);
            lm_desc.scale_is_bf16 = (lm_target.lm_head_q8_scale_.dtype() == aila::DType::bf16);
            lm_desc.group_size = 64;
        }

        const bool has_host_anchor = (is_pp && muse_embed_via_host_ && muse_mask_embeds_cached_ &&
                                      target.embed_host_.valid() &&
                                      anchor_token >= 0 && anchor_token < target.embed_host_.shape[0]);
        if (lm_desc.kind != DFlash2LmHeadL0Desc::Kind::None && has_host_anchor) {
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
            const bf16* anchor_host_src = reinterpret_cast<const bf16*>(
                target.embed_host_.ptr + static_cast<size_t>(anchor_token) * row_bytes);
            const bf16* mask_dev = block_embeds_dev_.data_as<bf16>() + H;
            t1 = Clock::now();
            used_l0_draft = draft_.TryRunDraftAndSelectL0(
                dctx, state, anchor_host_src, mask_dev, nullptr,
                start_pos, anchor_token, lm_desc, draft_logits_dev_.data_as<bf16>(),
                proposals, &draft_margins, sel_sampling, do_sample ? &draft_dist : nullptr,
                want_c1_tree ? &c1_tree : nullptr, s_c1_tree_k);
            if (used_l0_draft) {
                has_c1_tree = (want_c1_tree && c1_tree.num_nodes >= B);
                t2 = Clock::now();
                t3 = t2;
                t4 = t2;
            }
        }
    }

    if (!used_l0_draft) {
        if (is_pp && muse_embed_via_host_ && muse_mask_embeds_cached_ && target.embed_host_.valid()) {
            // Fast PP path: mask rows [1..B-1] are cached on the tail GPU; only
            // copy the single anchor token embedding (13 KB) directly from host mmap.
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
            const int64_t vocab_rows = target.embed_host_.shape[0];
            if (anchor_token < 0 || anchor_token >= vocab_rows) {
                throw std::runtime_error("DFlash2Runtime::StepMuse: anchor token out of range");
            }
            dctx.memcpy_h2d(block_embeds_dev_.data(),
                            target.embed_host_.ptr + static_cast<size_t>(anchor_token) * row_bytes,
                            row_bytes);
        } else if (is_pp && target.PipelineTransport()) {
            std::vector<int32_t> block_ids_host(static_cast<size_t>(B), cfg.mask_token_id);
            block_ids_host[0] = anchor_token;
            ctx.memcpy_h2d(head_ids_ptr, block_ids_host.data(), static_cast<size_t>(B) * sizeof(int32_t));
            target.EmbedTokens(ctx, head_ids_ptr, B, muse_head_embeds_dev_);
            target.PipelineTransport()->CopyDeviceToDevice(
                ctx, muse_head_embeds_dev_.data(), dctx, block_embeds_dev_.data(),
                static_cast<size_t>(B) * static_cast<size_t>(H) * sizeof(bf16));
        } else {
            std::vector<int32_t> block_ids_host(static_cast<size_t>(B), cfg.mask_token_id);
            block_ids_host[0] = anchor_token;
            ctx.memcpy_h2d(block_ids_dev_.data(), block_ids_host.data(), static_cast<size_t>(B) * sizeof(int32_t));
            target.EmbedTokens(ctx, block_ids_dev_.data_as<int>(), B, block_embeds_dev_);
        }
        t1 = Clock::now();

        Tensor& draft_hidden = draft_.ForwardBlock(dctx, state, block_embeds_dev_.data_as<bf16>(), start_pos);
        t2 = Clock::now();

        bf16* pred_hidden_ptr = draft_hidden.data_as<bf16>() + H;
        Tensor pred_hidden_view = Tensor::view(dctx, pred_hidden_ptr, {B - 1, H}, aila::DType::bf16);
        lm_target.ForwardLmHead(dctx, pred_hidden_view, draft_logits_dev_, B - 1);
        t3 = Clock::now();

        draft_.SelectTokensFromLogits(dctx, pred_hidden_ptr, draft_logits_dev_.data_as<bf16>(),
                                      anchor_token, proposals, sel_sampling,
                                      do_sample ? &draft_dist : nullptr, &draft_margins);
        t4 = Clock::now();
    }

    // C1j: Adaptive verify / confidence cut.
    // On free-form chat, drafter acceptance drops sharply after slots 1..3 while
    // verify B=16 costs ~94 ms vs ~40 ms at B=4. Stopping verification once the
    // drafter's margin (greedy) or chosen probability (sampling) falls below
    // threshold preserves full B=16 speed on high-acceptance templates/code and
    // cuts wasted verify compute on uncertain steps.
    static const int s_muse_adaptive_verify =
        aila::env::read_int_raw("AILA_MUSE_ADAPTIVE_VERIFY", 0);
    static const int s_muse_adaptive_min_rows =
        std::clamp(aila::env::read_int_raw("AILA_MUSE_ADAPTIVE_MIN_ROWS", 4), 2, 16);
    static const float s_muse_margin_thr =
        aila::env::read_float("AILA_MUSE_VERIFY_MARGIN_THR", 1.5f);
    static const float s_muse_prob_thr =
        aila::env::read_float("AILA_MUSE_VERIFY_PROB_THR", 0.35f);
    static const int s_muse_max_consecutive_low =
        std::max(1, aila::env::read_int_raw("AILA_MUSE_VERIFY_LOW_PATIENCE", 1));
    static const bool s_muse_log_margins =
        aila::env::read_flag("AILA_MUSE_LOG_MARGINS", false);

    int verify_rows = B;
    if (!has_c1_tree && s_muse_adaptive_verify > 0 && static_cast<int>(draft_margins.size()) == B - 1) {
        const int min_rows = std::min(s_muse_adaptive_min_rows, B);
        int chosen = min_rows;
        int low_streak = 0;
        for (int e = 0; e < B - 1; ++e) {
            const float val = draft_margins[static_cast<size_t>(e)];
            const bool confident = do_sample ? (val >= s_muse_prob_thr) : (val >= s_muse_margin_thr);
            if (confident) {
                low_streak = 0;
                chosen = std::max(chosen, e + 2);
            } else {
                low_streak += 1;
                if (low_streak >= s_muse_max_consecutive_low && (e + 2) >= min_rows) {
                    chosen = std::max(min_rows, e + 2 - (low_streak - 1));
                    break;
                }
            }
        }
        verify_rows = std::clamp(chosen, min_rows, B);
    }
    if (s_muse_log_margins && !draft_margins.empty()) {
        std::string ms;
        ms.reserve(draft_margins.size() * 7);
        for (size_t e = 0; e < draft_margins.size(); ++e) {
            if (e) ms.push_back(',');
            char tmp[24];
            std::snprintf(tmp, sizeof(tmp), "%.2f", draft_margins[e]);
            ms.append(tmp);
        }
        AILA_LOG_INFO("[DFlash2 MuseMargin] step=%d verify_rows=%d/%d margins=[%s]",
                      stats_.verify_steps + 1, verify_rows, B, ms.c_str());
    }

    std::vector<int32_t> verify_ids_host(static_cast<size_t>(verify_rows));
    if (has_c1_tree && verify_rows == B) {
        for (int j = 0; j < B; ++j) {
            verify_ids_host[static_cast<size_t>(j)] = c1_tree.tokens[static_cast<size_t>(j)];
        }
    } else {
        verify_ids_host[0] = anchor_token;
        for (int j = 0; j < verify_rows - 1; ++j) {
            verify_ids_host[static_cast<size_t>(j + 1)] = proposals[static_cast<size_t>(j)];
        }
    }

    // C10-2 fast path: when in a confident 15/15 Prompt Lookup streak on PP=2 greedy,
    // overlap Stage 1 verify(cur_slot) on GPU 1 with speculative Stage 0(1-cur_slot)
    // for the next verbatim B-token block on GPU 0.
    const bool allow_spec_s0_path =
        s_lookup_spec_s0 > 0 && is_pp && muse_stages_.size() == 2 &&
        used_prompt_lookup && !do_sample && !banned && !force_reject_all_ &&
        verify_rows == B;
    if (allow_spec_s0_path) {
        DFlash2SpecSessionCtx cur_ctx{};
        cur_ctx.muse_session = &session;
        cur_ctx.state = &state;
        cur_ctx.anchor_token = anchor_token;
        cur_ctx.verify_ids = verify_ids_host;
        cur_ctx.used_prompt_lookup = true;
        cur_ctx.has_draft = true;

        if (!consumed_spec_s0) {
            cur_spec_slot = 0u;
            RunMuseSpecStage0(ctx, target, cur_ctx, B, cur_spec_slot, nullptr);
        }

        const int next_match_pos = lookup_best_pos + B;
        const bool can_prefetch_next =
            state.lookup_full_streak >= 1 &&
            lookup_best_pos >= 0 &&
            next_match_pos + B <= start_pos &&
            start_pos + 2 * B <= session.Capacity() &&
            max_emit_tokens >= B;

        DFlash2PendingStage0Rollback out_rb{};
        if (can_prefetch_next) {
            const uint32_t next_slot = 1u - cur_spec_slot;
            DFlash2SpecSessionCtx next_ctx{};
            next_ctx.muse_session = &session;
            next_ctx.state = &state;
            next_ctx.verify_ids.assign(
                state.lookup_tokens.begin() + next_match_pos,
                state.lookup_tokens.begin() + next_match_pos + B);
            next_ctx.anchor_token = next_ctx.verify_ids[0];
            next_ctx.used_prompt_lookup = true;
            next_ctx.has_draft = true;

            target.SubmitPipelineTailTask([&]() {
                res = RunMuseSpecStageTailAndDraft(
                    target, cur_ctx, B, cur_spec_slot, max_emit_tokens,
                    is_eos, nullptr, out_rb, /*draft_next_if_continuing=*/false, nullptr);
            });
            std::exception_ptr s0_err;
            try {
                RunMuseSpecStage0(ctx, target, next_ctx, B, next_slot, nullptr);
            } catch (...) {
                s0_err = std::current_exception();
            }
            std::exception_ptr tail_err = target.WaitPipelineTailTask();
            if (tail_err && !s0_err && target.PipelineTransport()) {
                target.PipelineTransport()->DiscardSlot(0, next_slot);
            }
            if (s0_err) std::rethrow_exception(s0_err);
            if (tail_err) std::rethrow_exception(tail_err);

            const bool hit =
                (res.commit_len == B) && !res.stopped_eos &&
                !res.emitted_tokens.empty() && res.emitted_tokens.back() == next_ctx.verify_ids[0];
            if (hit) {
                state.lookup_full_streak += 1;
                state.spec_s0_valid = true;
                state.spec_s0_start_pos = start_pos + B;
                state.spec_s0_match_pos = next_match_pos;
                state.spec_s0_slot = next_slot;
                state.spec_s0_ids = std::move(next_ctx.verify_ids);
            } else {
                // Release the unconsumed speculative Stage 0 slot and rewind Stage 0 to Stage 1.
                if (target.PipelineTransport()) {
                    target.PipelineTransport()->DiscardSlot(0, next_slot);
                }
                (void)target.TruncateLocalStage(session, start_pos + res.commit_len);
                state.lookup_full_streak = 0;
                state.ClearSpecS0();
            }
        } else {
            res = RunMuseSpecStageTailAndDraft(
                target, cur_ctx, B, cur_spec_slot, max_emit_tokens,
                is_eos, nullptr, out_rb, /*draft_next_if_continuing=*/false, nullptr);
            if (out_rb.valid) {
                FlushMuseSpecStage0Rollback(target, out_rb);
            }
            if (res.accept_len == B - 1 && res.commit_len == B && !res.stopped_eos) {
                state.lookup_full_streak += 1;
            } else {
                state.lookup_full_streak = 0;
            }
        }
        const auto t_spec_end = Clock::now();
        stats_.draft_embed_ms += elapsed_ms(t0, t1);
        stats_.verify_ms += elapsed_ms(t4, t_spec_end);
        static const bool s_log_spec = aila::env::read_flag("AILA_DFLASH2_LOG_STATS", false);
        if (s_log_spec) {
            AILA_LOG_INFO("[DFlash2 SpecS0] step=%d pos=%d consumed=%d prefetched=%d accept=%d/%d streak=%d",
                          stats_.verify_steps, start_pos, consumed_spec_s0 ? 1 : 0,
                          state.spec_s0_valid ? 1 : 0, res.accept_len, B - 1, state.lookup_full_streak);
        }
        return res;
    }

    ctx.memcpy_h2d(head_ids_ptr, verify_ids_host.data(), static_cast<size_t>(verify_rows) * sizeof(int32_t));

    Tensor* verify_logits = nullptr;
    const bool use_c1_tree = has_c1_tree && (verify_rows == B);
    MuseGlimmerBnb4Backend::TreeVerifySpec c1_tree_ctrl{};
    if (use_c1_tree) {
        c1_tree_ctrl.active = 1;
        for (int j = 0; j < B; ++j) {
            c1_tree_ctrl.depth[j] = c1_tree.depth[static_cast<size_t>(j)];
            c1_tree_ctrl.anc_mask[j] = c1_tree.anc_mask[static_cast<size_t>(j)];
        }
    }
    {
        struct CaptureGuard {
            DFlash2Runtime& rt;
            MuseGlimmerBnb4Backend& b;
            ~CaptureGuard() { b.SetTreeVerifyCtrlAllStages(static_cast<const MuseGlimmerBnb4Backend::TreeVerifySpec*>(nullptr)); rt.EndMuseCapture(b); }
        } guard{*this, target};
        BeginMuseCapture(target, aux_capture_buf_.data_as<bf16>(), aux_cap);
        if (use_c1_tree) target.SetTreeVerifyCtrlAllStages(&c1_tree_ctrl);
        verify_logits = &target.ForwardLegacyLogits(ctx, session, head_ids_ptr, verify_rows, verify_ids_host.data());
        target.SetTreeVerifyCtrlAllStages(static_cast<const MuseGlimmerBnb4Backend::TreeVerifySpec*>(nullptr));
        if (is_pp) {
            MergeMusePeerAuxTapsToTail(target, aux_capture_buf_.data_as<bf16>(), verify_rows);
        }
    }

    if (banned) {
        ::ops::mask_banned_logits_bf16(dctx, *verify_logits, verify_rows, V, *banned);
    }
    std::array<int8_t, 16> c1_accept_path{};
    for (int j = 0; j < 16; ++j) c1_accept_path[static_cast<size_t>(j)] = static_cast<int8_t>(j);
    if (do_sample) {
        const int eff_k = (sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k;
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        std::vector<float> u_target(static_cast<size_t>(verify_rows), 0.0f);
        for (int r = 0; r < verify_rows; ++r) u_target[static_cast<size_t>(r)] = uniform(*sampling->rng);
        sample_topk_topp_rows_chunked(
            dctx.aurex(), verify_logits->data_as<bf16>(), verify_rows, V,
            sampling->inv_temperature, eff_k, sampling->top_p, u_target.data(),
            sample_ids_host_, target_topk_ids_host_, target_topk_probs_host_);
        evaluate_sampled_block_verify(
            proposals, draft_dist, target_topk_ids_host_, target_topk_probs_host_,
            sample_ids_host_, verify_rows, eff_k, max_emit_tokens, sampling, is_eos, res);
    } else if (use_c1_tree) {
        std::vector<int32_t> target_top1;
        GreedyRows(dctx, verify_logits->data_as<bf16>(), verify_rows, V, target_top1);
        int cur = 0;
        int depth = 0;
        c1_accept_path[0] = 0;
        while (depth + 1 < verify_rows && !res.stopped_eos && !res.stopped_budget) {
            const int32_t pred = target_top1[static_cast<size_t>(cur)];
            if (is_eos && is_eos(pred)) {
                res.emitted_tokens.push_back(pred);
                res.stopped_eos = true;
                res.next_anchor = pred;
                break;
            }
            int match = -1;
            for (int nid = cur + 1; nid < verify_rows; ++nid) {
                if (c1_tree.parent[static_cast<size_t>(nid)] == cur &&
                    c1_tree.tokens[static_cast<size_t>(nid)] == pred) {
                    match = nid;
                    break;
                }
            }
            res.emitted_tokens.push_back(pred);
            if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) {
                res.stopped_budget = true;
                res.next_anchor = pred;
                break;
            }
            res.next_anchor = pred;
            if (match < 0) break;
            res.accept_len += 1;
            depth += 1;
            c1_accept_path[static_cast<size_t>(depth)] = static_cast<int8_t>(match);
            cur = match;
        }
        if (!res.stopped_eos && !res.stopped_budget && depth + 1 == verify_rows) {
            const int32_t bonus = target_top1[static_cast<size_t>(cur)];
            res.emitted_tokens.push_back(bonus);
            res.next_anchor = bonus;
            if (is_eos && is_eos(bonus)) res.stopped_eos = true;
            else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) res.stopped_budget = true;
        }
        res.commit_len = res.accept_len + 1;
    } else {
        std::vector<int32_t> target_top1;
        GreedyRows(dctx, verify_logits->data_as<bf16>(), verify_rows, V, target_top1);
        evaluate_linear_block_verify(proposals, target_top1, verify_rows, max_emit_tokens, is_eos, res);
        if (force_reject_all_ && res.commit_len > 1 && !res.emitted_tokens.empty()) {
            // Fault injection: keep only the first verified target token and
            // roll the rest back so the KV rewind path is exercised.
            res.emitted_tokens.resize(1);
            res.accept_len = 0;
            res.commit_len = 1;
            res.next_anchor = res.emitted_tokens[0];
            res.stopped_eos = is_eos && is_eos(res.next_anchor);
            res.stopped_budget = false;
        }
    }
    const auto t5 = Clock::now();

    const auto t6 = Clock::now();
    bool c1_need_compact = false;
    if (use_c1_tree && res.commit_len > 1) {
        for (int d = 1; d < res.commit_len; ++d) {
            if (c1_accept_path[static_cast<size_t>(d)] != d) { c1_need_compact = true; break; }
        }
    }
    if (c1_need_compact) {
        if (is_pp && session.PipelineTailSession()) {
            target.PipelineTailBackend().CompactTreeKvLocalStage(
                *session.PipelineTailSession(), start_pos, res.commit_len, c1_accept_path.data());
        }
        target.CompactTreeKvLocalStage(session, start_pos, res.commit_len, c1_accept_path.data());
    }
    if (res.commit_len < verify_rows) {
        // Muse KV is pure attention cache with a windowed ring per layer;
        // Truncate rewinds within one sliding window (block_size <= window),
        // so the rejected verify rows can be dropped without a replay.
        const int restored = target.Truncate(session, start_pos + res.commit_len);
        (void)restored;
    }
    const auto t7 = Clock::now();

    if (res.commit_len > 0) {
        if (c1_need_compact) {
            const int total_taps = cfg.num_taps();
            const int h_vec8 = H / 8;
            using vec8 = sycl::vec<bf16, 8>;
            const size_t total_items = static_cast<size_t>(total_taps) * static_cast<size_t>(h_vec8);
            vec8* aux8 = reinterpret_cast<vec8*>(aux_capture_buf_.data_as<bf16>());
            const auto p_arr = c1_accept_path;
            const int clen = res.commit_len;
            dctx.queue().submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::range<1>(total_items), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const size_t v = i % static_cast<size_t>(h_vec8);
                    const size_t t = i / static_cast<size_t>(h_vec8);
                    for (int d = 1; d < clen; ++d) {
                        const int src_r = static_cast<int>(p_arr[static_cast<size_t>(d)]);
                        if (src_r == d) continue;
                        aux8[(static_cast<size_t>(d) * static_cast<size_t>(total_taps) + t) * static_cast<size_t>(h_vec8) + v] =
                            aux8[(static_cast<size_t>(src_r) * static_cast<size_t>(total_taps) + t) * static_cast<size_t>(h_vec8) + v];
                    }
                });
            });
        }
        draft_.AppendTargetContext(dctx, state, aux_capture_buf_.data_as<bf16>(),
                                   start_pos, res.commit_len);
        state.RecordTokens(start_pos, &anchor_token, 1);
        if (res.commit_len > 1) {
            state.RecordTokens(start_pos + 1, res.emitted_tokens.data(), res.commit_len - 1);
        }
        if (used_prompt_lookup && res.accept_len < 3) {
            state.lookup_cooldown = 2;
        }
        state.lookup_full_streak = (used_prompt_lookup && res.accept_len == B - 1) ? 1 : 0;
    }
    const auto t8 = Clock::now();
    static const bool s_log_lookup = aila::env::read_flag("AILA_DFLASH2_LOG_STATS", false);
    if (s_log_lookup && used_prompt_lookup) {
        AILA_LOG_INFO("[DFlash2 Lookup] step=%d pos=%d accept=%d/%d (draft skipped!)",
                      stats_.verify_steps + 1, start_pos, res.accept_len, B - 1);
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
    stats_.verify_ms += elapsed_ms(t4, t5);
    stats_.rollback_ms += elapsed_ms(t6, t7);
    stats_.ctx_append_ms += elapsed_ms(t7, t8);

    static const bool s_log_stats = aila::env::read_flag("AILA_DFLASH2_LOG_STATS", false);
    if (s_log_stats && (res.stopped_eos || res.stopped_budget || (stats_.verify_steps % 8 == 0))) {
        AILA_LOG_INFO("%s", stats_.FormatSummary().c_str());
    }

    return res;
}


void DFlash2Runtime::DraftMuseSpecPingPong(
    MuseGlimmerBnb4Backend& head_target,
    MuseGlimmerBnb4Backend::Session& session,
    DFlash2DraftModel::State& state,
    int32_t anchor_token,
    const DFlash2DraftSamplingParams* sampling,
    DFlash2SpecSessionCtx& out_ctx) {
    const auto& cfg = draft_.Config();
    const int B = cfg.block_size;
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;

    Context& dctx = *ctx_;
    MuseGlimmerBnb4Backend& lm_target = muse_tail_target_ ? *muse_tail_target_ : head_target;
    const int start_pos = session.PipelineTailLength();

    const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    const DFlash2DraftSamplingParams* sel_sampling = (do_sample || banned) ? sampling : nullptr;

    std::vector<int32_t> proposals;
    out_ctx.draft_margins.clear();
    out_ctx.draft_dist = {};
    bool used_l0_draft = false;
    bool used_prompt_lookup = false;

    static const int s_muse_prompt_lookup =
        aila::env::read_int_raw("AILA_MUSE_PROMPT_LOOKUP", 1);
    static const bool s_muse_suffix_drafter =
        aila::env::read_flag("AILA_MUSE_SUFFIX_DRAFTER", true);
    static const int s_muse_lookup_min_ngram =
        std::clamp(aila::env::read_int_raw("AILA_MUSE_LOOKUP_MIN_NGRAM", 4), 2, 16);
    static const int s_muse_lookup_max_ngram =
        std::clamp(aila::env::read_int_raw("AILA_MUSE_LOOKUP_MAX_NGRAM", 8), s_muse_lookup_min_ngram, 32);
    static const int s_muse_lookup_window =
        std::max(64, aila::env::read_int_raw("AILA_MUSE_LOOKUP_WINDOW", 4096));
    if (s_muse_prompt_lookup > 0 && !do_sample && B >= 5 &&
        state.lookup_tokens.size() >= static_cast<size_t>(s_muse_lookup_min_ngram) &&
        start_pos > 0 && static_cast<size_t>(start_pos) <= state.lookup_tokens.size()) {
        if (state.lookup_cooldown > 0) {
            state.lookup_cooldown -= 1;
        } else if (s_muse_suffix_drafter && state.suffix_drafter.size() == static_cast<size_t>(start_pos)) {
            const int min_avail = 4;
            int match_len = 0;
            std::vector<int32_t> tmp(static_cast<size_t>(B - 1), anchor_token);
            const int avail = state.suffix_drafter.propose_after(
                &anchor_token, 1, B - 1, tmp.data(), &match_len);
            if (match_len >= s_muse_lookup_min_ngram && avail >= min_avail) {
                proposals.resize(static_cast<size_t>(B - 1), anchor_token);
                for (int j = 0; j < avail; ++j) {
                    proposals[static_cast<size_t>(j)] = tmp[static_cast<size_t>(j)];
                }
                for (int j = avail; j < B - 1; ++j) {
                    proposals[static_cast<size_t>(j)] = tmp[static_cast<size_t>(j % avail)];
                }
                used_prompt_lookup = true;
                used_l0_draft = true;
            }
        } else {
            const auto& hist = state.lookup_tokens;
            const int end_pos = start_pos;
            const int search_lo = std::max(s_muse_lookup_min_ngram - 1, end_pos - s_muse_lookup_window);
            const int min_avail = 4;
            int best_pos = -1;
            int best_len = 0;
            for (int p = end_pos - 1 - min_avail; p >= search_lo; --p) {
                if (hist[static_cast<size_t>(p)] != anchor_token) continue;
                int mlen = 1;
                const int max_m = std::min({s_muse_lookup_max_ngram, p + 1, end_pos});
                while (mlen < max_m &&
                       hist[static_cast<size_t>(p - mlen)] == hist[static_cast<size_t>(end_pos - mlen)]) {
                    ++mlen;
                }
                if (mlen >= s_muse_lookup_min_ngram && mlen > best_len) {
                    best_len = mlen;
                    best_pos = p;
                    if (best_len == s_muse_lookup_max_ngram) break;
                }
            }
            if (best_pos >= 0) {
                const int avail = std::min(B - 1, end_pos - 1 - best_pos);
                if (avail >= min_avail) {
                    proposals.resize(static_cast<size_t>(B - 1), anchor_token);
                    for (int j = 0; j < avail; ++j) {
                        proposals[static_cast<size_t>(j)] = hist[static_cast<size_t>(best_pos + 1 + j)];
                    }
                    for (int j = avail; j < B - 1; ++j) {
                        proposals[static_cast<size_t>(j)] = hist[static_cast<size_t>(best_pos + 1 + (j % avail))];
                    }
                    used_prompt_lookup = true;
                    used_l0_draft = true;
                }
            }
        }
    }

    static const bool s_specpp_trees = aila::env::read_flag("AILA_MUSE_SPECPP_DRAFT_TREES", true);
    static const int s_specpp_tree_k = std::clamp(
        aila::env::read_int_raw("AILA_MUSE_DRAFT_TREE_CHILDREN", 6), 1, 16);
    const bool want_tree = s_specpp_trees && !used_prompt_lookup && !do_sample && !sel_sampling;
    if (!used_prompt_lookup) {
        DFlash2LmHeadL0Desc lm_desc{};
        if (lm_target.lm_head_nf4_enabled_) {
            lm_desc.kind = lm_target.lm_head_int4sym_enabled_
                ? DFlash2LmHeadL0Desc::Kind::INT4Sym
                : DFlash2LmHeadL0Desc::Kind::NF4;
            lm_desc.weight_ptr = lm_target.lm_head_nf4_weight_.data();
            lm_desc.scale_ptr = lm_target.lm_head_nf4_absmax_.data();
            lm_desc.scale_is_bf16 = (lm_target.lm_head_nf4_absmax_.dtype() == aila::DType::bf16);
            lm_desc.s4_ba = lm_target.lm_head_int4sym_s4_ba_;
            lm_desc.group_size = 64;
        } else if (lm_target.lm_head_q8_enabled_) {
            lm_desc.kind = DFlash2LmHeadL0Desc::Kind::W8A16;
            lm_desc.weight_ptr = lm_target.lm_head_q8_weight_.data();
            lm_desc.scale_ptr = lm_target.lm_head_q8_scale_.data();
            lm_desc.weight_is_u8 = (lm_target.lm_head_q8_weight_.dtype() == aila::DType::u8);
            lm_desc.scale_is_bf16 = (lm_target.lm_head_q8_scale_.dtype() == aila::DType::bf16);
            lm_desc.group_size = 64;
        }

        const bool has_host_anchor = (muse_embed_via_host_ && muse_mask_embeds_cached_ &&
                                      head_target.embed_host_.valid() &&
                                      anchor_token >= 0 && anchor_token < head_target.embed_host_.shape[0]);
        if (lm_desc.kind != DFlash2LmHeadL0Desc::Kind::None && has_host_anchor) {
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
            const bf16* anchor_host_src = reinterpret_cast<const bf16*>(
                head_target.embed_host_.ptr + static_cast<size_t>(anchor_token) * row_bytes);
            const bf16* mask_dev = block_embeds_dev_.data_as<bf16>() + H;
            used_l0_draft = draft_.TryRunDraftAndSelectL0(
                dctx, state, anchor_host_src, mask_dev, nullptr,
                start_pos, anchor_token, lm_desc, draft_logits_dev_.data_as<bf16>(),
                proposals, &out_ctx.draft_margins, sel_sampling,
                do_sample ? &out_ctx.draft_dist : nullptr,
                want_tree ? &out_ctx.draft_tree : nullptr, s_specpp_tree_k);
        }

        if (!used_l0_draft) {
            if (!has_host_anchor) {
                throw std::runtime_error("DFlash2 Muse PP-Spec-PingPong requires host-resident anchor embeddings");
            }
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
            dctx.memcpy_h2d(block_embeds_dev_.data(),
                            head_target.embed_host_.ptr + static_cast<size_t>(anchor_token) * row_bytes,
                            row_bytes);
            Tensor& draft_hidden = draft_.ForwardBlock(dctx, state, block_embeds_dev_.data_as<bf16>(), start_pos);
            bf16* pred_hidden_ptr = draft_hidden.data_as<bf16>() + H;
            Tensor pred_hidden_view = Tensor::view(dctx, pred_hidden_ptr, {B - 1, H}, aila::DType::bf16);
            lm_target.ForwardLmHead(dctx, pred_hidden_view, draft_logits_dev_, B - 1);
            draft_.SelectTokensFromLogits(dctx, pred_hidden_ptr, draft_logits_dev_.data_as<bf16>(),
                                          anchor_token, proposals, sel_sampling,
                                          do_sample ? &out_ctx.draft_dist : nullptr, &out_ctx.draft_margins);
        }
    }

    out_ctx.muse_session = &session;
    out_ctx.state = &state;
    out_ctx.anchor_token = anchor_token;
    out_ctx.verify_ids.resize(static_cast<size_t>(B));
    out_ctx.verify_ids[0] = anchor_token;
    for (int j = 0; j < B - 1; ++j) {
        if (proposals[static_cast<size_t>(j)] < 0 || proposals[static_cast<size_t>(j)] >= V) {
            throw std::runtime_error("DFlash2Runtime Muse PP-Spec: invalid proposal token");
        }
        out_ctx.verify_ids[static_cast<size_t>(j + 1)] = proposals[static_cast<size_t>(j)];
    }
    out_ctx.block_off = 0;
    out_ctx.used_l0_draft = used_l0_draft;
    out_ctx.used_prompt_lookup = used_prompt_lookup;
    out_ctx.has_draft = true;
    out_ctx.has_tree = (want_tree && used_l0_draft && out_ctx.draft_tree.num_nodes >= B);
}

void DFlash2Runtime::FlushMuseSpecStage0Rollback(
    MuseGlimmerBnb4Backend& head_target, DFlash2PendingStage0Rollback& rb) {
    if (!rb.valid || !rb.muse_session) {
        rb.valid = false;
        return;
    }
    if (rb.need_tree_compact && rb.commit_len > 1) {
        head_target.CompactTreeKvLocalStage(*rb.muse_session, rb.chunk_start_pos,
                                            rb.commit_len, rb.accept_path.data());
    }
    if (rb.commit_len < rb.chunk) {
        (void)head_target.TruncateLocalStage(*rb.muse_session, rb.chunk_start_pos + rb.commit_len);
    }
    rb.valid = false;
    rb.need_tree_compact = false;
}

void DFlash2Runtime::RunMuseSpecStage0(
    Context& head_ctx,
    MuseGlimmerBnb4Backend& head_target,
    DFlash2SpecSessionCtx& sctx,
    int chunk,
    uint32_t slot,
    const DFlash2PendingStage0Rollback* prev_rb) {
    if (prev_rb && prev_rb->valid && prev_rb->muse_session) {
        DFlash2PendingStage0Rollback rbCopy = *prev_rb;
        FlushMuseSpecStage0Rollback(head_target, rbCopy);
    }
    if (muse_stages_.size() != 2) {
        throw std::runtime_error("DFlash2Runtime::RunMuseSpecStage0 requires PP=2");
    }
    auto& st0 = *muse_stages_[0];
    const auto& cfg = draft_.Config();
    const int H = cfg.hidden_size;
    const int local_taps = static_cast<int>(st0.stage_tap_layer_indices.size());
    const int* head_ids_ptr = muse_head_ids_dev_.data_as<int>();
    if (!head_target.embed_host_.valid()) {
        head_ctx.memcpy_h2d(muse_head_ids_dev_.data(), sctx.verify_ids.data(),
                            static_cast<size_t>(chunk) * sizeof(int32_t));
    }

    struct Stage0Guard {
        MuseGlimmerBnb4Backend* b;
        ~Stage0Guard() { b->dflash2_capture_ = {}; }
    } guard{st0.backend};

    const void* aux_src = nullptr;
    size_t aux_bytes = 0;
    if (local_taps > 0) {
        st0.backend->dflash2_capture_.capture_layer_indices = &st0.stage_tap_layer_indices;
        st0.backend->dflash2_capture_.aux_hidden_concat_dev = st0.stage_aux_buf.data_as<bf16>();
        st0.backend->dflash2_capture_.aux_max_rows = static_cast<int>(st0.stage_aux_buf.shape(0));
        st0.backend->dflash2_capture_.aux_row_offset = 0;
        aux_src = st0.stage_aux_buf.data();
        aux_bytes = static_cast<size_t>(chunk) * static_cast<size_t>(local_taps) *
                    static_cast<size_t>(H) * sizeof(bf16);
    } else {
        st0.backend->dflash2_capture_ = {};
    }

    const bool run_prof = aila::env::read_flag("AILA_MUSE_SPEC_PP_PROF", false);
    const auto t_s0_a = run_prof ? Clock::now() : Clock::time_point{};
    static const bool s_specpp_trees_s0 = aila::env::read_flag("AILA_MUSE_SPECPP_DRAFT_TREES", true);
    const bool use_tree_s0 = s_specpp_trees_s0 && sctx.has_tree && sctx.draft_tree.num_nodes >= chunk;
    MuseGlimmerBnb4Backend::TreeVerifySpec tree_ctrl_s0{};
    const int* s0_ids_host = sctx.verify_ids.data();
    if (use_tree_s0) {
        tree_ctrl_s0.active = 1;
        for (int j = 0; j < chunk; ++j) {
            tree_ctrl_s0.depth[j] = sctx.draft_tree.depth[static_cast<size_t>(j)];
            tree_ctrl_s0.anc_mask[j] = sctx.draft_tree.anc_mask[static_cast<size_t>(j)];
        }
        s0_ids_host = sctx.draft_tree.tokens.data();
    }
    head_target.ForwardVerifyStage0(
        head_ctx, *sctx.muse_session, head_ids_ptr, s0_ids_host,
        chunk, slot, aux_src, aux_bytes,
        use_tree_s0 ? &tree_ctrl_s0 : static_cast<const MuseGlimmerBnb4Backend::TreeVerifySpec*>(nullptr));
    if (run_prof) {
        static double s_s0_sum = 0.0;
        static int s_s0_cnt = 0;
        s_s0_sum += elapsed_ms(t_s0_a, Clock::now());
        s_s0_cnt += 1;
        if (s_s0_cnt == 20 || s_s0_cnt % 60 == 0) {
            AILA_LOG_INFO("[MuseSpecPP S0] n=%d avg_s0=%.2f ms", s_s0_cnt, s_s0_sum / s_s0_cnt);
        }
    }
}

DFlash2StepResult DFlash2Runtime::RunMuseSpecStageTailAndDraft(
    MuseGlimmerBnb4Backend& head_target,
    DFlash2SpecSessionCtx& sctx,
    int chunk,
    uint32_t slot,
    int max_emit_tokens,
    const std::function<bool(int32_t)>& is_eos,
    const DFlash2DraftSamplingParams* sampling,
    DFlash2PendingStage0Rollback& out_stage0_rb,
    bool draft_next_if_continuing,
    const DFlash2DraftSamplingParams* next_sampling) {
    out_stage0_rb = {};
    DFlash2StepResult res{};
    if (max_emit_tokens <= 0) {
        res.stopped_budget = true;
        return res;
    }
    if (muse_stages_.size() != 2) {
        throw std::runtime_error("DFlash2Runtime::RunMuseSpecStageTailAndDraft requires PP=2");
    }

    const auto& cfg = draft_.Config();
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int total_taps = cfg.num_taps();
    const int aux_cap = static_cast<int>(aux_capture_buf_.shape(0));

    Context& dctx = *ctx_;
    auto& st0 = *muse_stages_[0];
    auto& st_tail = *muse_stages_[1];
    auto& peer_sess = *sctx.muse_session->PipelineTailSession();
    const int chunk_start_pos = peer_sess.CurrentLength();
    const int local_taps = static_cast<int>(st0.stage_tap_layer_indices.size());

    void* tail_aux_dst = (local_taps > 0) ? st0.tail_aux_recv_buf.data() : nullptr;
    const size_t tail_aux_cap = (local_taps > 0) ? st0.tail_aux_recv_buf.size_bytes() : 0u;

    const bool run_prof = aila::env::read_flag("AILA_MUSE_SPEC_PP_PROF", false);
    const auto t_p0 = run_prof ? Clock::now() : Clock::time_point{};
    Tensor* verify_logits = nullptr;
    {
        struct TailGuard {
            MuseGlimmerBnb4Backend* b;
            ~TailGuard() { b->dflash2_capture_ = {}; }
        } guard{st_tail.backend};

        st_tail.backend->dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        st_tail.backend->dflash2_capture_.aux_hidden_concat_dev = aux_capture_buf_.data_as<bf16>();
        st_tail.backend->dflash2_capture_.aux_max_rows = aux_cap;
        st_tail.backend->dflash2_capture_.aux_row_offset = 0;

        static const bool s_specpp_trees_s1 = aila::env::read_flag("AILA_MUSE_SPECPP_DRAFT_TREES", true);
        const bool use_tree_s1 = s_specpp_trees_s1 && sctx.has_tree && sctx.draft_tree.num_nodes >= chunk;
        MuseGlimmerBnb4Backend::TreeVerifySpec tree_ctrl_s1{};
        if (use_tree_s1) {
            tree_ctrl_s1.active = 1;
            for (int j = 0; j < chunk; ++j) {
                tree_ctrl_s1.depth[j] = sctx.draft_tree.depth[static_cast<size_t>(j)];
                tree_ctrl_s1.anc_mask[j] = sctx.draft_tree.anc_mask[static_cast<size_t>(j)];
            }
        }
        verify_logits = &head_target.ForwardVerifyStageTail(
            *sctx.muse_session, chunk, slot, tail_aux_dst, tail_aux_cap,
            use_tree_s1 ? &tree_ctrl_s1 : static_cast<const MuseGlimmerBnb4Backend::TreeVerifySpec*>(nullptr));
    }
    const auto t_p1 = run_prof ? Clock::now() : Clock::time_point{};

    const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
    const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
        ? sampling->banned_tokens : nullptr;
    std::vector<int32_t> proposals(sctx.verify_ids.begin() + 1, sctx.verify_ids.begin() + chunk);

    if (banned) {
        ::ops::mask_banned_logits_bf16(dctx, *verify_logits, chunk, V, *banned);
    }
    static const bool s_specpp_trees_ev = aila::env::read_flag("AILA_MUSE_SPECPP_DRAFT_TREES", true);
    const bool use_tree_ev = s_specpp_trees_ev && sctx.has_tree && sctx.draft_tree.num_nodes >= chunk;
    std::array<int8_t, 16> accept_path{};
    for (int j = 0; j < 16; ++j) accept_path[static_cast<size_t>(j)] = static_cast<int8_t>(j);
    if (do_sample) {
        const int eff_k = (sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k;
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        std::vector<float> u_target(static_cast<size_t>(chunk), 0.0f);
        for (int r = 0; r < chunk; ++r) u_target[static_cast<size_t>(r)] = uniform(*sampling->rng);
        sample_topk_topp_rows_chunked(
            dctx.aurex(), verify_logits->data_as<bf16>(), chunk, V,
            sampling->inv_temperature, eff_k, sampling->top_p, u_target.data(),
            sample_ids_host_, target_topk_ids_host_, target_topk_probs_host_);
        evaluate_sampled_block_verify(
            proposals, sctx.draft_dist, target_topk_ids_host_, target_topk_probs_host_,
            sample_ids_host_, chunk, eff_k, max_emit_tokens, sampling, is_eos, res);
    } else if (use_tree_ev) {
        std::vector<int32_t> target_top1;
        GreedyRows(dctx, verify_logits->data_as<bf16>(), chunk, V, target_top1);
        const auto& tree = sctx.draft_tree;
        int cur = 0;
        int depth = 0;
        accept_path[0] = 0;
        while (depth + 1 < chunk && !res.stopped_eos && !res.stopped_budget) {
            const int32_t pred = target_top1[static_cast<size_t>(cur)];
            if (is_eos(pred)) {
                res.emitted_tokens.push_back(pred);
                res.stopped_eos = true;
                res.next_anchor = pred;
                break;
            }
            int match = -1;
            for (int nid = cur + 1; nid < chunk; ++nid) {
                if (tree.parent[static_cast<size_t>(nid)] == cur &&
                    tree.tokens[static_cast<size_t>(nid)] == pred) {
                    match = nid;
                    break;
                }
            }
            res.emitted_tokens.push_back(pred);
            if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) {
                res.stopped_budget = true;
                res.next_anchor = pred;
                break;
            }
            res.next_anchor = pred;
            if (match < 0) break;
            res.accept_len += 1;
            depth += 1;
            accept_path[static_cast<size_t>(depth)] = static_cast<int8_t>(match);
            cur = match;
        }
        if (!res.stopped_eos && !res.stopped_budget && depth + 1 == chunk) {
            const int32_t bonus = target_top1[static_cast<size_t>(cur)];
            res.emitted_tokens.push_back(bonus);
            res.next_anchor = bonus;
            if (is_eos(bonus)) res.stopped_eos = true;
            else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens) res.stopped_budget = true;
        }
        res.commit_len = res.accept_len + 1;
    } else {
        std::vector<int32_t> target_top1;
        GreedyRows(dctx, verify_logits->data_as<bf16>(), chunk, V, target_top1);
        evaluate_linear_block_verify(proposals, target_top1, chunk, max_emit_tokens, is_eos, res);
    }
    const auto t_p2 = run_prof ? Clock::now() : Clock::time_point{};

    bool need_compact = false;
    if (use_tree_ev && res.commit_len > 1) {
        for (int d = 1; d < res.commit_len; ++d) {
            if (accept_path[static_cast<size_t>(d)] != d) { need_compact = true; break; }
        }
    }
    if (need_compact) {
        st_tail.backend->CompactTreeKvLocalStage(peer_sess, chunk_start_pos, res.commit_len, accept_path.data());
    }
    // Rewind Tail Stage locally; defer Stage 0 compact/rewind to Stage 0's thread!
    if (res.commit_len < chunk || need_compact) {
        if (res.commit_len < chunk) {
            (void)st_tail.backend->TruncateLocalStage(peer_sess, chunk_start_pos + res.commit_len);
        }
        out_stage0_rb.valid = true;
        out_stage0_rb.muse_session = sctx.muse_session;
        out_stage0_rb.chunk_start_pos = chunk_start_pos;
        out_stage0_rb.chunk = chunk;
        out_stage0_rb.commit_len = res.commit_len;
        out_stage0_rb.need_tree_compact = need_compact;
        if (need_compact) out_stage0_rb.accept_path = accept_path;
    }

    // Scatter already-received Stage 0 aux taps (only committed rows!) into aux_capture_buf_.
    if (res.commit_len > 0) {
        const int h_vec8 = H / 8;
        using vec8 = sycl::vec<bf16, 8>;
        if (need_compact) {
            const size_t total_items = static_cast<size_t>(total_taps) * static_cast<size_t>(h_vec8);
            vec8* aux8 = reinterpret_cast<vec8*>(aux_capture_buf_.data_as<bf16>());
            const auto p_arr = accept_path;
            const int clen = res.commit_len;
            dctx.queue().submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::range<1>(total_items), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const size_t v = i % static_cast<size_t>(h_vec8);
                    const size_t t = i / static_cast<size_t>(h_vec8);
                    for (int d = 1; d < clen; ++d) {
                        const int src_r = static_cast<int>(p_arr[static_cast<size_t>(d)]);
                        if (src_r == d) continue;
                        aux8[(static_cast<size_t>(d) * static_cast<size_t>(total_taps) + t) * static_cast<size_t>(h_vec8) + v] =
                            aux8[(static_cast<size_t>(src_r) * static_cast<size_t>(total_taps) + t) * static_cast<size_t>(h_vec8) + v];
                    }
                });
            });
        }
        if (local_taps > 0) {
            if (local_taps > 16 || (H % 8) != 0) {
                throw std::runtime_error(
                    "DFlash2Runtime Muse PP-Spec: merge requires local_taps <= 16 and H % 8 == 0");
            }
            std::array<int, 16> slot_map{};
            for (int lt = 0; lt < local_taps; ++lt) {
                slot_map[static_cast<size_t>(lt)] = st0.stage_tap_global_slots[static_cast<size_t>(lt)];
            }
            const size_t total_items = static_cast<size_t>(res.commit_len) *
                                       static_cast<size_t>(local_taps) * static_cast<size_t>(h_vec8);
            const vec8* src8 = reinterpret_cast<const vec8*>(st0.tail_aux_recv_buf.data_as<bf16>());
            vec8* dst8 = reinterpret_cast<vec8*>(aux_capture_buf_.data_as<bf16>());
            const auto p_arr = accept_path;
            const bool use_p = need_compact;
            dctx.queue().submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::range<1>(total_items), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const size_t v = i % static_cast<size_t>(h_vec8);
                    const size_t rl = i / static_cast<size_t>(h_vec8);
                    const size_t lt = rl % static_cast<size_t>(local_taps);
                    const size_t r = rl / static_cast<size_t>(local_taps);
                    const size_t gt = static_cast<size_t>(slot_map[lt]);
                    const size_t sr = use_p ? static_cast<size_t>(p_arr[r]) : r;
                    dst8[(r * static_cast<size_t>(total_taps) + gt) * static_cast<size_t>(h_vec8) + v] =
                        src8[(sr * static_cast<size_t>(local_taps) + lt) * static_cast<size_t>(h_vec8) + v];
                });
            });
        }
        draft_.AppendTargetContext(dctx, *sctx.state, aux_capture_buf_.data_as<bf16>(),
                                   chunk_start_pos, res.commit_len);
        sctx.state->RecordTokens(chunk_start_pos, &sctx.anchor_token, 1);
        if (res.commit_len > 1) {
            sctx.state->RecordTokens(chunk_start_pos + 1, res.emitted_tokens.data(), res.commit_len - 1);
        }
        if (sctx.used_prompt_lookup && res.accept_len < 3) {
            sctx.state->lookup_cooldown = 2;
        }
    }
    const auto t_p3 = run_prof ? Clock::now() : Clock::time_point{};

    stats_.verify_steps += 1;
    stats_.total_emitted += static_cast<uint64_t>(res.emitted_tokens.size());
    stats_.total_accepted_draft += static_cast<uint64_t>(res.accept_len);
    for (int j = 0; j < res.accept_len && j < static_cast<int>(stats_.pos_accepts.size()); ++j) {
        stats_.pos_accepts[static_cast<size_t>(j)] += 1;
    }

    sctx.block_off = 0;
    sctx.has_draft = false;
    sctx.used_prompt_lookup = false;
    if (draft_next_if_continuing && !res.stopped_eos && !res.stopped_budget && res.next_anchor >= 0) {
        DraftMuseSpecPingPong(head_target, *sctx.muse_session, *sctx.state,
                              res.next_anchor, next_sampling, sctx);
    }
    if (run_prof) {
        const auto t_p4 = Clock::now();
        static double s_p[5]{};
        static int s_pn = 0;
        s_p[0] += elapsed_ms(t_p0, t_p1);
        s_p[1] += elapsed_ms(t_p1, t_p2);
        s_p[2] += elapsed_ms(t_p2, t_p3);
        s_p[3] += elapsed_ms(t_p3, t_p4);
        s_p[4] += elapsed_ms(t_p0, t_p4);
        s_pn += 1;
        if (s_pn == 20 || s_pn % 60 == 0) {
            const double inv = 1.0 / s_pn;
            AILA_LOG_INFO("[MuseSpecPP S1] n=%d avg_ms(verify=%.2f greedy=%.2f ctx=%.2f draft=%.2f tot=%.2f)",
                          s_pn, s_p[0]*inv, s_p[1]*inv, s_p[2]*inv, s_p[3]*inv, s_p[4]*inv);
        }
    }
    return res;
}

namespace {
void build_muse_vb_tree_meta(
    const std::vector<DFlash2SpecSessionCtx*>& ctxs,
    const std::vector<int>& chunks,
    bool draft_trees_enabled,
    MuseGlimmerBnb4Backend::MuseVerifyTreeMeta& out_meta,
    std::vector<int32_t>* out_host_ids,
    int& out_total_rows) {
    out_meta = {};
    if (out_host_ids) out_host_ids->clear();
    bool any_tree = false;
    int total_rows = 0;
    const size_t c = ctxs.size();
    for (size_t s = 0; s < c; ++s) {
        const auto* sctx = ctxs[s];
        const int ch = chunks[s];
        const bool use_tree_s = draft_trees_enabled && sctx->has_tree &&
                                sctx->draft_tree.num_nodes >= ch;
        if (use_tree_s) {
            any_tree = true;
            for (int j = 0; j < ch; ++j) {
                if (out_host_ids) out_host_ids->push_back(sctx->draft_tree.tokens[static_cast<size_t>(j)]);
                out_meta.depth[s][j] = sctx->draft_tree.depth[static_cast<size_t>(j)];
                out_meta.anc_mask[s][j] = sctx->draft_tree.anc_mask[static_cast<size_t>(j)];
            }
        } else {
            for (int j = 0; j < ch; ++j) {
                if (out_host_ids) out_host_ids->push_back(sctx->verify_ids[static_cast<size_t>(j)]);
                out_meta.depth[s][j] = static_cast<int8_t>(j);
                out_meta.anc_mask[s][j] = static_cast<uint16_t>((1u << (j + 1)) - 1u);
            }
        }
        total_rows += ch;
    }
    out_meta.active = any_tree;
    out_total_rows = total_rows;
}
} // namespace

void DFlash2Runtime::RunMuseVerifyBatchStage0(
    Context& head_ctx,
    MuseGlimmerBnb4Backend& head_target,
    std::vector<DFlash2SpecSessionCtx*>& ctxs,
    const std::vector<int>& chunks,
    uint32_t slot,
    const std::vector<DFlash2PendingStage0Rollback>* prev_rbs) {
    if (prev_rbs) {
        for (const auto& rb : *prev_rbs) {
            if (rb.valid && rb.muse_session) {
                DFlash2PendingStage0Rollback rbCopy = rb;
                FlushMuseSpecStage0Rollback(head_target, rbCopy);
            }
        }
    }
    const size_t c = ctxs.size();
    if (c < 2 || c > 4 || chunks.size() != c) {
        throw std::invalid_argument("DFlash2Runtime::RunMuseVerifyBatchStage0: invalid batch size");
    }
    if (muse_stages_.size() != 2) {
        throw std::runtime_error("DFlash2Runtime::RunMuseVerifyBatchStage0 requires PP=2");
    }
    const auto& cfg = draft_.Config();
    const int H = cfg.hidden_size;
    auto& st0 = *muse_stages_[0];
    const int local_taps = static_cast<int>(st0.stage_tap_layer_indices.size());
    static const bool s_draft_trees = aila::env::read_flag("AILA_MUSE_DRAFT_TREES", true);

    std::vector<MuseGlimmerBnb4Backend::Session*> head_sessions(c, nullptr);
    for (size_t s = 0; s < c; ++s) {
        auto* sctx = ctxs[s];
        if (!sctx || !sctx->has_draft || !sctx->muse_session || !sctx->state) {
            throw std::runtime_error("DFlash2Runtime::RunMuseVerifyBatchStage0: session missing draft");
        }
        const int ch = chunks[s];
        if (ch < 2 || ch > static_cast<int>(sctx->verify_ids.size()) || ch > 16) {
            throw std::invalid_argument("DFlash2Runtime::RunMuseVerifyBatchStage0: invalid chunk");
        }
        head_sessions[s] = sctx->muse_session;
    }

    std::vector<int32_t> batch_host_ids;
    MuseGlimmerBnb4Backend::MuseVerifyTreeMeta tree_meta{};
    int total_rows = 0;
    build_muse_vb_tree_meta(ctxs, chunks, s_draft_trees, tree_meta, &batch_host_ids, total_rows);
    const auto* tree_meta_ptr = tree_meta.active ? &tree_meta : nullptr;

    Tensor& s0_aux = (slot == 1u && st0.stage_aux_buf_s1.valid()) ? st0.stage_aux_buf_s1 : st0.stage_aux_buf;
    struct Stage0Guard {
        MuseGlimmerBnb4Backend* b;
        ~Stage0Guard() { b->dflash2_capture_ = {}; }
    } guard{st0.backend};
    const void* aux_src = nullptr;
    size_t aux_bytes = 0;
    if (local_taps > 0) {
        st0.backend->dflash2_capture_.capture_layer_indices = &st0.stage_tap_layer_indices;
        st0.backend->dflash2_capture_.aux_hidden_concat_dev = s0_aux.data_as<bf16>();
        st0.backend->dflash2_capture_.aux_max_rows = static_cast<int>(s0_aux.shape(0));
        st0.backend->dflash2_capture_.aux_row_offset = 0;
        aux_src = s0_aux.data();
        aux_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(local_taps) *
                    static_cast<size_t>(H) * sizeof(bf16);
    }
    head_target.ForwardVerifyBatchStage0(
        head_ctx, head_sessions, chunks, batch_host_ids.data(), slot, aux_src, aux_bytes, tree_meta_ptr);
}

std::vector<DFlash2StepResult> DFlash2Runtime::RunMuseVerifyBatchStageTailAndDraft(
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
    uint32_t slot) {
    if (out_stage0_rbs) out_stage0_rbs->clear();
    const size_t c = ctxs.size();
    if (c < 2 || c > 4 || chunks.size() != c || max_emit_tokens.size() != c ||
        is_eos_fns.size() != c || samplings.size() != c ||
        draft_next_flags.size() != c || next_samplings.size() != c) {
        throw std::invalid_argument("DFlash2Runtime::RunMuseVerifyBatchStageTailAndDraft: invalid batch size");
    }
    if (muse_stages_.size() != 2) {
        throw std::runtime_error("DFlash2Runtime::RunMuseVerifyBatchStageTailAndDraft requires PP=2");
    }

    const auto& cfg = draft_.Config();
    const int H = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int total_taps = cfg.num_taps();
    const int aux_cap = static_cast<int>(aux_capture_buf_.shape(0));

    Context& dctx = *ctx_;
    auto& st0 = *muse_stages_[0];
    auto& st_tail = *muse_stages_[1];
    const int local_taps = static_cast<int>(st0.stage_tap_layer_indices.size());

    static const bool s_draft_trees = aila::env::read_flag("AILA_MUSE_DRAFT_TREES", true);
    static const int s_tree_children = std::clamp(
        aila::env::read_int_raw("AILA_MUSE_DRAFT_TREE_CHILDREN", 6), 1, 16);

    std::vector<MuseGlimmerBnb4Backend::Session*> head_sessions(c, nullptr);
    std::vector<int> start_pos(c, 0);
    std::vector<int> row_offs(c, 0);
    int total_rows = 0;
    for (size_t s = 0; s < c; ++s) {
        auto* sctx = ctxs[s];
        const int ch = chunks[s];
        head_sessions[s] = sctx->muse_session;
        start_pos[s] = sctx->muse_session->PipelineTailLength();
        row_offs[s] = total_rows;
        total_rows += ch;
    }

    MuseGlimmerBnb4Backend::MuseVerifyTreeMeta tree_meta{};
    build_muse_vb_tree_meta(ctxs, chunks, s_draft_trees, tree_meta, nullptr, total_rows);
    const auto* tree_meta_ptr = tree_meta.active ? &tree_meta : nullptr;

    const bool run_prof = aila::env::read_flag("AILA_MUSE_VB_PROF", false);
    const auto t1 = run_prof ? Clock::now() : Clock::time_point{};

    // Stage 1 (GPU 1): Recv hidden & aux + run batched forward + lm_head + epilogue.
    Tensor& tail_aux_buf = (slot == 1u && st0.tail_aux_recv_buf_s1.valid())
        ? st0.tail_aux_recv_buf_s1 : st0.tail_aux_recv_buf;
    void* tail_aux_dst = (local_taps > 0) ? tail_aux_buf.data() : nullptr;
    const size_t tail_aux_cap = (local_taps > 0) ? tail_aux_buf.size_bytes() : 0u;
    Tensor* verify_logits = nullptr;
    {
        struct TailGuard {
            MuseGlimmerBnb4Backend* b;
            ~TailGuard() { b->dflash2_capture_ = {}; }
        } guard{st_tail.backend};
        st_tail.backend->dflash2_capture_.capture_layer_indices = &cfg.capture_layer_indices;
        st_tail.backend->dflash2_capture_.aux_hidden_concat_dev = aux_capture_buf_.data_as<bf16>();
        st_tail.backend->dflash2_capture_.aux_max_rows = aux_cap;
        st_tail.backend->dflash2_capture_.aux_row_offset = 0;
        verify_logits = &head_target.ForwardVerifyBatchStageTail(
            head_sessions, chunks, slot, tail_aux_dst, tail_aux_cap, tree_meta_ptr);
    }
    const auto t2 = run_prof ? Clock::now() : Clock::time_point{};

    std::vector<DFlash2StepResult> results(c);
    double acc_verify = 0.0, acc_ctx = 0.0, acc_draft = 0.0;

    std::array<int, 16> slot_map{};
    for (int lt = 0; lt < local_taps; ++lt) {
        slot_map[static_cast<size_t>(lt)] = st0.stage_tap_global_slots[static_cast<size_t>(lt)];
    }

    std::vector<size_t> draft_indices;
    draft_indices.reserve(c);
    static double s_vb_acc_tok = 0.0;
    static int s_vb_acc_slots = 0;
    static int s_vb_compact_cnt = 0;

    // Stage 2M: Batched Aurex ESIMD greedy_stats_bf16 (cuts verify ~-4.5 ms on c=3..4).
    static const bool s_vb_batch_greedy = aila::env::read_flag("AILA_MUSE_VB_BATCH_GREEDY", true);
    bool all_greedy_batch = s_vb_batch_greedy && (total_rows > 0 && total_rows <= 128);
    for (size_t s = 0; all_greedy_batch && s < c; ++s) {
        const auto* sampling = samplings[s];
        const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
        const bool has_banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty());
        if (do_sample || has_banned || max_emit_tokens[s] <= 0) all_greedy_batch = false;
    }
    std::vector<int32_t> batch_top1_host;
    if (all_greedy_batch) {
        const int64_t need_part_bytes =
            static_cast<int64_t>(total_rows) * ::ops::GreedyGroups * static_cast<int64_t>(sizeof(::ops::GreedyResult));
        const int64_t need_res_bytes =
            static_cast<int64_t>(total_rows) * static_cast<int64_t>(sizeof(::ops::GreedyResult));
        if (!batch_greedy_partials_.valid() || batch_greedy_partials_.shape(0) < need_part_bytes) {
            const int cap = std::max(total_rows, 64);
            batch_greedy_partials_ = Tensor::allocate(
                dctx, {static_cast<int64_t>(cap) * ::ops::GreedyGroups * static_cast<int64_t>(sizeof(::ops::GreedyResult))},
                aila::DType::u8);
            batch_greedy_res_dev_ = Tensor::allocate(
                dctx, {static_cast<int64_t>(cap) * static_cast<int64_t>(sizeof(::ops::GreedyResult))},
                aila::DType::u8);
        }
        if (batch_greedy_host_cap_ < total_rows) {
            if (batch_greedy_host_) dctx.free_host(batch_greedy_host_);
            const int cap = std::max(total_rows, 64);
            batch_greedy_host_ = static_cast<::ops::GreedyResult*>(
                dctx.alloc_host(static_cast<size_t>(cap) * sizeof(::ops::GreedyResult)));
            batch_greedy_host_cap_ = cap;
        }
        const auto tg0 = run_prof ? Clock::now() : Clock::time_point{};
        ::ops::greedy_bf16(
            dctx, verify_logits->data_as<bf16>(), V,
            batch_greedy_partials_.data_as<::ops::GreedyResult>(),
            batch_greedy_res_dev_.data_as<::ops::GreedyResult>(),
            total_rows);
        dctx.memcpy_d2h(batch_greedy_host_, batch_greedy_res_dev_.data(), static_cast<size_t>(need_res_bytes));
        batch_top1_host.resize(static_cast<size_t>(total_rows));
        for (int r = 0; r < total_rows; ++r) {
            const auto& gr = batch_greedy_host_[r];
            if (gr.nonfinite || gr.index < 0 || gr.index >= V) {
                throw std::runtime_error("DFlash2Runtime MuseVerifyBatch: non-finite or invalid greedy logits");
            }
            batch_top1_host[static_cast<size_t>(r)] = gr.index;
        }
        if (run_prof) acc_verify += elapsed_ms(tg0, Clock::now());
    }

    for (size_t s = 0; s < c; ++s) {
        auto& sctx = *ctxs[s];
        const int ch = chunks[s];
        const int ro = row_offs[s];
        const int sp = start_pos[s];
        auto& res = results[s];

        const auto tv0 = run_prof ? Clock::now() : Clock::time_point{};
        bf16* logits_row = verify_logits->data_as<bf16>() + static_cast<size_t>(ro) * static_cast<size_t>(V);
        const auto* sampling = samplings[s];
        const bool do_sample = (sampling != nullptr && sampling->do_sample && sampling->rng != nullptr);
        const std::vector<int>* banned = (sampling && sampling->banned_tokens && !sampling->banned_tokens->empty())
            ? sampling->banned_tokens : nullptr;
        std::vector<int32_t> proposals(sctx.verify_ids.begin() + 1, sctx.verify_ids.begin() + ch);
        const bool use_tree_s = s_draft_trees && sctx.has_tree && sctx.draft_tree.num_nodes >= ch;
        std::array<int8_t, 16> accept_path{};
        for (int j = 0; j < 16; ++j) accept_path[static_cast<size_t>(j)] = static_cast<int8_t>(j);
        auto eval_tree_greedy = [&](const std::vector<int32_t>& target_top1) {
            const auto& tree = sctx.draft_tree;
            int cur = 0;
            int depth = 0;
            accept_path[0] = 0;
            while (depth + 1 < ch && !res.stopped_eos && !res.stopped_budget) {
                const int32_t pred = target_top1[static_cast<size_t>(cur)];
                if (is_eos_fns[s](pred)) {
                    res.emitted_tokens.push_back(pred);
                    res.stopped_eos = true;
                    res.next_anchor = pred;
                    break;
                }
                int match = -1;
                for (int nid = cur + 1; nid < ch; ++nid) {
                    if (tree.parent[static_cast<size_t>(nid)] == cur &&
                        tree.tokens[static_cast<size_t>(nid)] == pred) {
                        match = nid;
                        break;
                    }
                }
                res.emitted_tokens.push_back(pred);
                if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens[s]) {
                    res.stopped_budget = true;
                    res.next_anchor = pred;
                    break;
                }
                res.next_anchor = pred;
                if (match < 0) break;
                res.accept_len += 1;
                depth += 1;
                accept_path[static_cast<size_t>(depth)] = static_cast<int8_t>(match);
                cur = match;
            }
            if (!res.stopped_eos && !res.stopped_budget && depth + 1 == ch) {
                const int32_t bonus = target_top1[static_cast<size_t>(cur)];
                res.emitted_tokens.push_back(bonus);
                res.next_anchor = bonus;
                if (is_eos_fns[s](bonus)) res.stopped_eos = true;
                else if (static_cast<int>(res.emitted_tokens.size()) >= max_emit_tokens[s]) res.stopped_budget = true;
            }
            res.commit_len = res.accept_len + 1;
        };

        if (max_emit_tokens[s] <= 0) {
            res.stopped_budget = true;
        } else {
            if (banned) {
                Tensor slice_view = Tensor::view(dctx, logits_row, {ch, static_cast<int64_t>(V)});
                ::ops::mask_banned_logits_bf16(dctx, slice_view, ch, V, *banned);
            }
            if (do_sample) {
                const int eff_k = (sampling->top_k <= 0 || sampling->top_k > V) ? V : sampling->top_k;
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                std::vector<float> u_target(static_cast<size_t>(ch), 0.0f);
                for (int r = 0; r < ch; ++r) u_target[static_cast<size_t>(r)] = uniform(*sampling->rng);
                sample_topk_topp_rows_chunked(
                    dctx.aurex(), logits_row, ch, V,
                    sampling->inv_temperature, eff_k, sampling->top_p, u_target.data(),
                    sample_ids_host_, target_topk_ids_host_, target_topk_probs_host_);
                evaluate_sampled_block_verify(
                    proposals, sctx.draft_dist, target_topk_ids_host_, target_topk_probs_host_,
                    sample_ids_host_, ch, eff_k, max_emit_tokens[s], sampling, is_eos_fns[s], res);
            } else if (all_greedy_batch) {
                std::vector<int32_t> target_top1(
                    batch_top1_host.begin() + ro,
                    batch_top1_host.begin() + ro + ch);
                if (use_tree_s) eval_tree_greedy(target_top1);
                else evaluate_linear_block_verify(proposals, target_top1, ch, max_emit_tokens[s], is_eos_fns[s], res);
            } else {
                std::vector<int32_t> target_top1;
                GreedyRows(dctx, logits_row, ch, V, target_top1);
                if (use_tree_s) eval_tree_greedy(target_top1);
                else evaluate_linear_block_verify(proposals, target_top1, ch, max_emit_tokens[s], is_eos_fns[s], res);
            }
        }
        const auto tv1 = run_prof ? Clock::now() : Clock::time_point{};

        // Compact accepted tree rows in-place before truncating rejected rows on BOTH stages.
        auto& peer_sess = *sctx.muse_session->PipelineTailSession();
        bool need_compact = false;
        if (use_tree_s && res.commit_len > 1) {
            for (int d = 1; d < res.commit_len; ++d) {
                if (accept_path[static_cast<size_t>(d)] != d) { need_compact = true; break; }
            }
        }
        if (need_compact) {
            st_tail.backend->CompactTreeKvLocalStage(peer_sess, sp, res.commit_len, accept_path.data());
            if (!defer_stage0_rollback) {
                st0.backend->CompactTreeKvLocalStage(*sctx.muse_session, sp, res.commit_len, accept_path.data());
            }
        }
        if (res.commit_len < ch) {
            (void)st_tail.backend->TruncateLocalStage(peer_sess, sp + res.commit_len);
            if (!defer_stage0_rollback) {
                (void)st0.backend->TruncateLocalStage(*sctx.muse_session, sp + res.commit_len);
            }
        }
        if (defer_stage0_rollback && (need_compact || res.commit_len < ch) && out_stage0_rbs) {
            DFlash2PendingStage0Rollback rb{};
            rb.valid = true;
            rb.muse_session = sctx.muse_session;
            rb.chunk_start_pos = sp;
            rb.chunk = ch;
            rb.commit_len = res.commit_len;
            rb.need_tree_compact = need_compact;
            if (need_compact) rb.accept_path = accept_path;
            out_stage0_rbs->push_back(rb);
        }

        if (res.commit_len > 0) {
            const int h_vec8 = H / 8;
            using vec8 = sycl::vec<bf16, 8>;
            if (need_compact) {
                if ((H % 8) != 0) {
                    throw std::runtime_error("DFlash2Runtime MuseVerifyBatch: tree compact requires H % 8 == 0");
                }
                const size_t total_items = static_cast<size_t>(total_taps) * static_cast<size_t>(h_vec8);
                vec8* aux8 = reinterpret_cast<vec8*>(aux_capture_buf_.data_as<bf16>()) +
                    static_cast<size_t>(ro) * static_cast<size_t>(total_taps) * static_cast<size_t>(h_vec8);
                const auto p_arr = accept_path;
                const int clen = res.commit_len;
                dctx.queue().submit([&](sycl::handler& cgh) {
                    cgh.parallel_for(sycl::range<1>(total_items), [=](sycl::id<1> idx) {
                        const size_t i = idx[0];
                        const size_t v = i % static_cast<size_t>(h_vec8);
                        const size_t t = i / static_cast<size_t>(h_vec8);
                        for (int d = 1; d < clen; ++d) {
                            const int src_r = static_cast<int>(p_arr[static_cast<size_t>(d)]);
                            if (src_r == d) continue;
                            aux8[(static_cast<size_t>(d) * static_cast<size_t>(total_taps) + t) * static_cast<size_t>(h_vec8) + v] =
                                aux8[(static_cast<size_t>(src_r) * static_cast<size_t>(total_taps) + t) * static_cast<size_t>(h_vec8) + v];
                        }
                    });
                });
            }
            if (local_taps > 0) {
                if (local_taps > 16 || (H % 8) != 0) {
                    throw std::runtime_error(
                        "DFlash2Runtime MuseVerifyBatch: merge requires local_taps <= 16 and H % 8 == 0");
                }
                const size_t total_items = static_cast<size_t>(res.commit_len) *
                                           static_cast<size_t>(local_taps) * static_cast<size_t>(h_vec8);
                const vec8* src8 = reinterpret_cast<const vec8*>(tail_aux_buf.data_as<bf16>()) +
                    static_cast<size_t>(ro) * static_cast<size_t>(local_taps) * static_cast<size_t>(h_vec8);
                vec8* dst8 = reinterpret_cast<vec8*>(aux_capture_buf_.data_as<bf16>()) +
                    static_cast<size_t>(ro) * static_cast<size_t>(total_taps) * static_cast<size_t>(h_vec8);
                const auto smap = slot_map;
                const auto p_arr = accept_path;
                const bool use_p = need_compact;
                dctx.queue().submit([&](sycl::handler& cgh) {
                    cgh.parallel_for(sycl::range<1>(total_items), [=](sycl::id<1> idx) {
                        const size_t i = idx[0];
                        const size_t v = i % static_cast<size_t>(h_vec8);
                        const size_t rl = i / static_cast<size_t>(h_vec8);
                        const size_t lt = rl % static_cast<size_t>(local_taps);
                        const size_t r = rl / static_cast<size_t>(local_taps);
                        const size_t gt = static_cast<size_t>(smap[lt]);
                        const size_t sr = use_p ? static_cast<size_t>(p_arr[r]) : r;
                        dst8[(r * static_cast<size_t>(total_taps) + gt) * static_cast<size_t>(h_vec8) + v] =
                            src8[(sr * static_cast<size_t>(local_taps) + lt) * static_cast<size_t>(h_vec8) + v];
                    });
                });
            }
            draft_.AppendTargetContext(
                dctx, *sctx.state,
                aux_capture_buf_.data_as<bf16>() +
                    static_cast<size_t>(ro) * static_cast<size_t>(total_taps) * static_cast<size_t>(H),
                sp, res.commit_len);
            sctx.state->RecordTokens(sp, &sctx.anchor_token, 1);
            if (res.commit_len > 1) {
                sctx.state->RecordTokens(sp + 1, res.emitted_tokens.data(), res.commit_len - 1);
            }
            if (sctx.used_prompt_lookup && res.accept_len < 3) {
                sctx.state->lookup_cooldown = 2;
            }
        }
        const auto tv2 = run_prof ? Clock::now() : Clock::time_point{};

        stats_.verify_steps += 1;
        stats_.total_emitted += static_cast<uint64_t>(res.emitted_tokens.size());
        stats_.total_accepted_draft += static_cast<uint64_t>(res.accept_len);
        sctx.ema_accept = 0.7f * sctx.ema_accept + 0.3f * static_cast<float>(res.accept_len);
        for (int j = 0; j < res.accept_len && j < static_cast<int>(stats_.pos_accepts.size()); ++j) {
            stats_.pos_accepts[static_cast<size_t>(j)] += 1;
        }
        sctx.block_off = 0;
        sctx.has_draft = false;
        sctx.has_tree = false;
        sctx.used_prompt_lookup = false;
        if (draft_next_flags[s] && !res.stopped_eos && !res.stopped_budget && res.next_anchor >= 0) {
            draft_indices.push_back(s);
        }
        if (run_prof) {
            s_vb_acc_tok += static_cast<double>(res.emitted_tokens.size());
            s_vb_acc_slots += 1;
            if (need_compact) s_vb_compact_cnt += 1;
            acc_verify += elapsed_ms(tv0, tv1);
            acc_ctx += elapsed_ms(tv1, tv2);
        }
    }

    // Stage 2C: Batched DFlash-2 draft across all continuing sessions (reads 5 drafter layers
    // + shared lm_head 1x instead of c x!). Prompt Lookup hits are handled at 0 ms first.
    const auto td0 = run_prof ? Clock::now() : Clock::time_point{};
    if (!draft_indices.empty()) {
        const int B = cfg.block_size;
        const int prop = B - 1;
        const bool can_batch_draft = draft_.SupportsBatchDraft() && muse_embed_via_host_ &&
                                     muse_mask_embeds_cached_ && head_target.embed_host_.valid();
        static const int s_pl_en = aila::env::read_int_raw("AILA_MUSE_PROMPT_LOOKUP", 1);
        static const bool s_pl_suffix = aila::env::read_flag("AILA_MUSE_SUFFIX_DRAFTER", true);
        static const int s_pl_min = std::clamp(aila::env::read_int_raw("AILA_MUSE_LOOKUP_MIN_NGRAM", 4), 2, 16);
        static const int s_pl_max = std::clamp(aila::env::read_int_raw("AILA_MUSE_LOOKUP_MAX_NGRAM", 8), s_pl_min, 32);
        static const int s_pl_win = std::max(64, aila::env::read_int_raw("AILA_MUSE_LOOKUP_WINDOW", 4096));

        std::vector<size_t> need_gpu_draft;
        need_gpu_draft.reserve(draft_indices.size());
        for (size_t s : draft_indices) {
            auto& sctx = *ctxs[s];
            const auto& res = results[s];
            const auto* ns = next_samplings[s];
            const bool do_sample = (ns != nullptr && ns->do_sample && ns->rng != nullptr);
            bool hit_lookup = false;
            bool hit_suffix = false;
            int pl_best_pos = -1;
            int pl_best_len = 0;
            std::vector<int32_t> suffix_tmp;
            int suffix_avail = 0;
            if (can_batch_draft && draft_indices.size() >= 2 && s_pl_en > 0 && !do_sample && B >= 5) {
                const int sp = sctx.muse_session->PipelineTailLength();
                const auto& hist = sctx.state->lookup_tokens;
                if (sctx.state->lookup_cooldown > 0) {
                    sctx.state->lookup_cooldown -= 1;
                } else if (s_pl_suffix && hist.size() >= static_cast<size_t>(s_pl_min) &&
                           sp > 0 && static_cast<size_t>(sp) <= hist.size() &&
                           sctx.state->suffix_drafter.size() == static_cast<size_t>(sp)) {
                    const int min_avail = 4;
                    suffix_tmp.assign(static_cast<size_t>(B - 1), res.next_anchor);
                    suffix_avail = sctx.state->suffix_drafter.propose_after(
                        &res.next_anchor, 1, B - 1, suffix_tmp.data(), &pl_best_len);
                    if (pl_best_len >= s_pl_min && suffix_avail >= min_avail) {
                        hit_lookup = true;
                        hit_suffix = true;
                    }
                } else if (hist.size() >= static_cast<size_t>(s_pl_min) &&
                           sp > 0 && static_cast<size_t>(sp) <= hist.size()) {
                    const int min_avail = 4;
                    const int lo = std::max(s_pl_min - 1, sp - s_pl_win);
                    for (int p = sp - 1 - min_avail; p >= lo; --p) {
                        if (hist[static_cast<size_t>(p)] != res.next_anchor) continue;
                        int mlen = 1;
                        const int max_m = std::min({s_pl_max, p + 1, sp});
                        while (mlen < max_m &&
                               hist[static_cast<size_t>(p - mlen)] == hist[static_cast<size_t>(sp - mlen)]) {
                            ++mlen;
                        }
                        if (mlen >= s_pl_min && mlen > pl_best_len) {
                            pl_best_len = mlen;
                            pl_best_pos = p;
                            if (pl_best_len == s_pl_max) break;
                        }
                    }
                    if (pl_best_pos >= 0 && (sp - 1 - pl_best_pos) >= min_avail) {
                        hit_lookup = true;
                    }
                }
            }
            if (hit_lookup) {
                sctx.anchor_token = res.next_anchor;
                sctx.verify_ids.assign(static_cast<size_t>(B), res.next_anchor);
                if (hit_suffix) {
                    for (int j = 0; j < suffix_avail; ++j) {
                        sctx.verify_ids[static_cast<size_t>(j + 1)] = suffix_tmp[static_cast<size_t>(j)];
                    }
                    for (int j = suffix_avail; j < B - 1; ++j) {
                        sctx.verify_ids[static_cast<size_t>(j + 1)] = suffix_tmp[static_cast<size_t>(j % suffix_avail)];
                    }
                } else {
                    const int sp = sctx.muse_session->PipelineTailLength();
                    const auto& hist = sctx.state->lookup_tokens;
                    const int avail = std::min(B - 1, sp - 1 - pl_best_pos);
                    for (int j = 0; j < avail; ++j) {
                        sctx.verify_ids[static_cast<size_t>(j + 1)] = hist[static_cast<size_t>(pl_best_pos + 1 + j)];
                    }
                    for (int j = avail; j < B - 1; ++j) {
                        sctx.verify_ids[static_cast<size_t>(j + 1)] = hist[static_cast<size_t>(pl_best_pos + 1 + (j % avail))];
                    }
                }
                sctx.draft_margins.clear();
                sctx.draft_dist = {};
                sctx.block_off = 0;
                sctx.used_l0_draft = true;
                sctx.used_prompt_lookup = true;
                sctx.has_draft = true;
                sctx.has_tree = false;
            } else {
                need_gpu_draft.push_back(s);
            }
        }

        if (can_batch_draft && need_gpu_draft.size() >= 2) {
            static const int s_vb_max_chunk_d = std::clamp(
                aila::env::read_int_raw("AILA_MUSE_VB_MAX_CHUNK", 12), 2, 16);
            static const bool s_trim_tail_prop = aila::env::read_flag("AILA_DF2_TRIM_TAIL_PROP", true);
            const int eff_prop = s_trim_tail_prop
                ? std::min(prop, std::max(1, s_vb_max_chunk_d - 1))
                : prop;
            const int cd = static_cast<int>(need_gpu_draft.size());
            const int total_prop = cd * eff_prop;
            if (!muse_vb_pred_hidden_.valid() || muse_vb_pred_hidden_.shape(0) < 4 * prop) {
                muse_vb_pred_hidden_ = Tensor::allocate(dctx, {4 * prop, H}, aila::DType::bf16);
                muse_vb_logits_ = Tensor::allocate(dctx, {4 * prop, V}, aila::DType::bf16);
            }
            std::vector<const DFlash2DraftModel::State*> d_states(need_gpu_draft.size());
            std::vector<const bf16*> d_anchors(need_gpu_draft.size());
            std::vector<int> d_pos(need_gpu_draft.size());
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
            for (size_t i = 0; i < need_gpu_draft.size(); ++i) {
                const size_t s = need_gpu_draft[i];
                const int anchor = results[s].next_anchor;
                d_states[i] = ctxs[s]->state;
                d_anchors[i] = reinterpret_cast<const bf16*>(
                    head_target.embed_host_.ptr + static_cast<size_t>(anchor) * row_bytes);
                d_pos[i] = ctxs[s]->muse_session->PipelineTailLength();
            }
            const bf16* mask_dev = block_embeds_dev_.data_as<bf16>() + H;
            const auto tb0 = run_prof ? Clock::now() : Clock::time_point{};
            if (draft_.ForwardBlockBatch(dctx, d_states, d_anchors, mask_dev, d_pos,
                                         muse_vb_pred_hidden_.data_as<bf16>(), eff_prop)) {
                if (run_prof) dctx.synchronize();
                const auto tb1 = run_prof ? Clock::now() : Clock::time_point{};
                MuseGlimmerBnb4Backend& lm_target = muse_tail_target_ ? *muse_tail_target_ : head_target;
                Tensor pred_view = Tensor::view(dctx, muse_vb_pred_hidden_.data_as<bf16>(), {total_prop, H}, aila::DType::bf16);
                Tensor logits_view = Tensor::view(dctx, muse_vb_logits_.data_as<bf16>(), {total_prop, V}, aila::DType::bf16);
                lm_target.ForwardLmHead(dctx, pred_view, logits_view, total_prop);
                if (run_prof) dctx.synchronize();
                const auto tb2 = run_prof ? Clock::now() : Clock::time_point{};

                std::vector<int32_t> b_anchors(need_gpu_draft.size());
                std::vector<const DFlash2DraftSamplingParams*> b_samps(need_gpu_draft.size(), nullptr);
                std::vector<DFlash2DraftDist*> b_dists(need_gpu_draft.size(), nullptr);
                std::vector<std::vector<float>*> b_margs(need_gpu_draft.size(), nullptr);
                std::vector<::ops::DFlash2DraftTree*> b_trees(need_gpu_draft.size(), nullptr);
                std::vector<std::vector<int32_t>> b_props;
                for (size_t i = 0; i < need_gpu_draft.size(); ++i) {
                    const size_t s = need_gpu_draft[i];
                    auto& sctx = *ctxs[s];
                    const auto* ns = next_samplings[s];
                    const bool do_sample = (ns != nullptr && ns->do_sample && ns->rng != nullptr);
                    const std::vector<int>* banned = (ns && ns->banned_tokens && !ns->banned_tokens->empty())
                        ? ns->banned_tokens : nullptr;
                    sctx.draft_margins.clear();
                    sctx.draft_dist = {};
                    b_anchors[i] = results[s].next_anchor;
                    b_samps[i] = (do_sample || banned) ? ns : nullptr;
                    b_dists[i] = do_sample ? &sctx.draft_dist : nullptr;
                    b_margs[i] = &sctx.draft_margins;
                    if (s_draft_trees && !do_sample && !banned) {
                        b_trees[i] = &sctx.draft_tree;
                    }
                }
                draft_.BatchSelectTokensFromLogits(
                    dctx, muse_vb_pred_hidden_.data_as<bf16>(), muse_vb_logits_.data_as<bf16>(),
                    b_anchors, b_props, b_samps, b_dists, b_margs,
                    s_draft_trees ? &b_trees : nullptr, s_tree_children, eff_prop);
                for (size_t i = 0; i < need_gpu_draft.size(); ++i) {
                    const size_t s = need_gpu_draft[i];
                    auto& sctx = *ctxs[s];
                    const int anchor = b_anchors[i];
                    sctx.anchor_token = anchor;
                    sctx.verify_ids.assign(static_cast<size_t>(B), anchor);
                    const int copy_n = std::min(eff_prop, static_cast<int>(b_props[i].size()));
                    for (int j = 0; j < copy_n; ++j) {
                        sctx.verify_ids[static_cast<size_t>(j + 1)] = b_props[i][static_cast<size_t>(j)];
                    }
                    sctx.block_off = 0;
                    sctx.used_l0_draft = false;
                    sctx.used_prompt_lookup = false;
                    sctx.has_draft = true;
                    sctx.has_tree = (b_trees[i] != nullptr && sctx.draft_tree.num_nodes >= std::min(B, eff_prop + 1));
                }
                if (run_prof) {
                    const auto tb3 = Clock::now();
                    static double s_db[3]{};
                    static int s_dbn = 0;
                    s_db[0] += elapsed_ms(tb0, tb1);
                    s_db[1] += elapsed_ms(tb1, tb2);
                    s_db[2] += elapsed_ms(tb2, tb3);
                    s_dbn += 1;
                    if (s_dbn == 5 || s_dbn % 25 == 0) {
                        const double inv = 1.0 / s_dbn;
                        AILA_LOG_INFO("[DF2BatchProf] cd=%d n=%d fwd5L=%.2f lm_head=%.2f sel=%.2f tot=%.2f ms (lookup=%zu)",
                                      cd, s_dbn, s_db[0]*inv, s_db[1]*inv, s_db[2]*inv,
                                      (s_db[0]+s_db[1]+s_db[2])*inv, draft_indices.size() - need_gpu_draft.size());
                    }
                }
            } else {
                for (size_t s : need_gpu_draft) {
                    DraftMuseSpecPingPong(head_target, *ctxs[s]->muse_session, *ctxs[s]->state,
                                          results[s].next_anchor, next_samplings[s], *ctxs[s]);
                }
            }
        } else {
            for (size_t s : need_gpu_draft) {
                DraftMuseSpecPingPong(head_target, *ctxs[s]->muse_session, *ctxs[s]->state,
                                      results[s].next_anchor, next_samplings[s], *ctxs[s]);
            }
        }
    }
    if (run_prof) acc_draft = elapsed_ms(td0, Clock::now());

    if (run_prof) {
        const auto t3 = Clock::now();
        static double s_vb[6]{};
        static int s_vbn = 0;
        s_vb[0] += 0.0;
        s_vb[1] += elapsed_ms(t1, t2);
        s_vb[2] += acc_verify;
        s_vb[3] += acc_ctx;
        s_vb[4] += acc_draft;
        s_vb[5] += elapsed_ms(t1, t3);
        s_vbn += 1;
        if (s_vbn == 10 || s_vbn % 30 == 0) {
            const double inv = 1.0 / s_vbn;
            AILA_LOG_INFO("[MuseVerifyBatchTail] c=%zu M=%d slot=%u n=%d avg_ms(s1=%.2f verify=%.2f ctx=%.2f draft=%.2f tot=%.2f) eal=%.2f compact=%d",
                          c, total_rows, slot, s_vbn,
                          s_vb[1]*inv, s_vb[2]*inv, s_vb[3]*inv, s_vb[4]*inv, s_vb[5]*inv,
                          (s_vb_acc_slots > 0) ? (s_vb_acc_tok / s_vb_acc_slots) : 0.0,
                          s_vb_compact_cnt);
        }
    }
    return results;
}

std::vector<DFlash2StepResult> DFlash2Runtime::RunMuseVerifyBatchRound(
    Context& head_ctx,
    MuseGlimmerBnb4Backend& head_target,
    std::vector<DFlash2SpecSessionCtx*>& ctxs,
    const std::vector<int>& chunks,
    const std::vector<int>& max_emit_tokens,
    const std::vector<std::function<bool(int32_t)>>& is_eos_fns,
    const std::vector<const DFlash2DraftSamplingParams*>& samplings,
    const std::vector<bool>& draft_next_flags,
    const std::vector<const DFlash2DraftSamplingParams*>& next_samplings,
    uint32_t slot) {
    RunMuseVerifyBatchStage0(head_ctx, head_target, ctxs, chunks, slot, nullptr);
    return RunMuseVerifyBatchStageTailAndDraft(
        head_target, ctxs, chunks, max_emit_tokens, is_eos_fns, samplings,
        draft_next_flags, next_samplings, nullptr, /*defer_stage0_rollback=*/false, slot);
}


} // namespace aila
