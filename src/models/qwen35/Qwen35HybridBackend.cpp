#include "Qwen35HybridBackend.hpp"
#include "lora/LoraApplier.hpp"
#include "base/ResourceConfig.hpp"
#include "memory/SessionMemory.hpp"
#include "vision/Qwen35VisionEncoder.hpp"
#include "HybridDecodeBatchExecutor.hpp"
#include "HybridLayerExecutor.hpp"
#include "core/AurexBridge.hpp"
#include "base/AllocationBudget.hpp"
#include "memory/SessionMemory.hpp"
#include "ops/gdn/GatedDeltaNetOps.hpp"
#if defined(AILA_HAS_LEVEL_ZERO)
#include <level_zero/ze_api.h>
#endif
#include "base/Profiling.hpp"
#include "base/DxgiMemory.hpp"
#include "base/EnvUtils.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>

using bf16 = sycl::ext::oneapi::bfloat16;
using aila::models::ProfileStage;
using aila::models::StageProfileTotals;
using aila::models::StageProfiler;

namespace {

int round_up_seq(int v, int granularity) {
    return ((v + granularity - 1) / granularity) * granularity;
}

constexpr int kDecodeFfnHidden = 1024;
constexpr int kDecodeFfnIntermediate = 3584;
constexpr int kDecodeFfnSubgroup = 8;

using ops::DeltaNetGeometry;
using ops::DeltaNetState;
using ops::DeltaNetWeights;
using ops::GateActivation;
using ops::linear_delta_gqa_group_size;
using ops::supports_default_grouped_linear_delta_fastpath;
using ops::supports_linear_delta_gqa_fastpath;

// Coalesce contiguous runs of multimodal embedding overrides into batched H2D copies
// instead of submitting one tiny queue memcpy per visual/audio token.
void ApplyContiguousEmbeddingOverrides(Context& ctx,
                                       const std::vector<int>& positions,
                                       const std::vector<bf16>& values,
                                       int start_pos,
                                       int seq_len,
                                       int hidden_size,
                                       bf16* hidden_ptr) {
    if (positions.empty() || hidden_size <= 0 || seq_len <= 0 || !hidden_ptr) {
        return;
    }
    const size_t row_elems = static_cast<size_t>(hidden_size);
    if (positions.size() > values.size() / row_elems) {
        return;
    }
    const size_t row_bytes = row_elems * sizeof(bf16);
    const int end_pos = start_pos + seq_len;
    size_t i = 0;
    while (i < positions.size()) {
        const int pos = positions[i];
        if (pos < start_pos || pos >= end_pos) {
            ++i;
            continue;
        }
        size_t run_end = i + 1;
        while (run_end < positions.size() &&
               positions[run_end] == positions[run_end - 1] + 1 &&
               positions[run_end] < end_pos) {
            ++run_end;
        }
        const int local_row = pos - start_pos;
        const size_t run_rows = run_end - i;
        const bf16* src = values.data() + i * row_elems;
        bf16* dst = hidden_ptr + static_cast<size_t>(local_row) * row_elems;
        ctx.memcpy_h2d(dst, src, run_rows * row_bytes);
        i = run_end;
    }
}

} // namespace

struct Qwen35HybridBackend::ProfileState {
    StageProfileTotals decode;
    StageProfileTotals prefill;
};

float Qwen35HybridBackend::softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

float Qwen35HybridBackend::silu(float x) {
    return x / (1.0f + std::exp(-x));
}

void Qwen35HybridBackend::head_l2_norm_inplace(std::vector<float>& x,
                                               int seq_len, int num_heads,
                                               int head_dim, float eps) {
    for (int s = 0; s < seq_len; ++s) {
        float* row = x.data() + static_cast<size_t>(s) * num_heads * head_dim;
        for (int h = 0; h < num_heads; ++h) {
            float* v = row + static_cast<size_t>(h) * head_dim;
            float sum_sq = 0.0f;
            for (int d = 0; d < head_dim; ++d) sum_sq += v[d] * v[d];
            float inv = 1.0f / std::sqrt(sum_sq + eps);
            for (int d = 0; d < head_dim; ++d) v[d] *= inv;
        }
    }
}

void Qwen35HybridBackend::head_rms_norm_and_silu_gate(std::vector<float>& x,
                                                      const std::vector<float>& norm_weight,
                                                      const std::vector<float>& z,
                                                      int seq_len, int num_heads,
                                                      int head_dim, float eps) {
    for (int s = 0; s < seq_len; ++s) {
        float* row = x.data() + static_cast<size_t>(s) * num_heads * head_dim;
        const float* z_row = z.data() + static_cast<size_t>(s) * num_heads * head_dim;
        for (int h = 0; h < num_heads; ++h) {
            float* v = row + static_cast<size_t>(h) * head_dim;
            const float* zg = z_row + static_cast<size_t>(h) * head_dim;
            float sum_sq = 0.0f;
            for (int d = 0; d < head_dim; ++d) sum_sq += v[d] * v[d];
            float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
            for (int d = 0; d < head_dim; ++d) {
                float n = v[d] * inv_rms * norm_weight[d];
                v[d] = n * silu(zg[d]);
            }
        }
    }
}

void Qwen35HybridBackend::ensure_runtime_buffers(Context& ctx, int seq_len) {
    if (seq_len <= runtime_seq_capacity_) return;

    // Replacing a shared execution buffer must not free USM still referenced
    // by the preceding Session's submitted work.
    if (buf_.hidden.valid()) ctx.synchronize();
    int new_cap = std::max(seq_len, std::min(max_seq_len_, round_up_seq(seq_len, 64)));
    buf_.hidden = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)hidden_size_});
    buf_.normed = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)hidden_size_});
    buf_.qkv = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_qkv_dim_});
    buf_.linear_all = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)linear_all_dim_});
    buf_.q = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_attn_dim_});
    buf_.k = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_attn_dim_});
    buf_.v = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_attn_dim_});
    buf_.z = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_attn_dim_});
    buf_.a = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)linear_kv_heads_});
    buf_.b = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)linear_kv_heads_});
    buf_.attn_out = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_attn_dim_});
    buf_.full_qkv = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)full_fused_qkv_dim_});
    buf_.gate_up = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)(2 * ff_dim_)});
    // Attention/down output uses hidden width; FFN activation uses ff_dim_.
    // Keep physical capacity sufficient for either logical row layout.
    const int projection_capacity = std::max(ff_dim_, hidden_size_);
    buf_.gate = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)projection_capacity});
    buf_.up = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)projection_capacity});

    runtime_seq_capacity_ = new_cap;
    AILA_LOG_INFO("[Qwen3.5] Runtime buffers resized: seq_cap=%d", runtime_seq_capacity_);
}

void Qwen35HybridBackend::ensure_prefill_scores(Context& ctx, int seq_len) {
    if (seq_len <= prefill_scores_capacity_) return;

    if (buf_.scores.valid()) ctx.synchronize();
    int new_cap = std::min(max_seq_len_, round_up_seq(seq_len, 64));
    buf_.scores = Tensor::allocate(
        ctx,
        {(int64_t)max_attn_heads_, (int64_t)new_cap, (int64_t)new_cap},
        aila::DType::f32);
    prefill_scores_capacity_ = new_cap;
    AILA_LOG_INFO("[Qwen3.5] Prefill score buffer resized: seq_cap=%d", prefill_scores_capacity_);
}

void Qwen35HybridBackend::ensure_incr_prefill_scores(Context& ctx, int seq_len, int total_len) {
    if (seq_len <= incr_prefill_seq_cap_ && total_len <= incr_prefill_total_cap_) return;

    if (buf_.incr_scores.valid()) ctx.synchronize();
    int new_seq_cap = std::max(seq_len, incr_prefill_seq_cap_);
    int new_total_cap = std::max(total_len, incr_prefill_total_cap_);
    new_seq_cap = round_up_seq(new_seq_cap, 16);
    new_total_cap = round_up_seq(new_total_cap, 64);

    buf_.incr_scores = Tensor::allocate(
        ctx,
        {(int64_t)max_attn_heads_, (int64_t)new_seq_cap, (int64_t)new_total_cap},
        aila::DType::f32);

    incr_prefill_seq_cap_ = new_seq_cap;
    incr_prefill_total_cap_ = new_total_cap;
    AILA_LOG_INFO("[Qwen3.5] Incremental prefill score buffer resized: seq_cap=%d total_cap=%d",
                  incr_prefill_seq_cap_, incr_prefill_total_cap_);
}

void Qwen35HybridBackend::ensure_gdn_chunk_scratch(Context& ctx, int seq_len) {
    if (seq_len < 16 || !use_delta_linear_) return;
    if (linear_head_dim_ != 128 || cfg_.linear_value_head_dim != 128 ||
        linear_conv_kernel_dim_ != 4 || linear_q_heads_ <= 0 ||
        linear_kv_heads_ <= 0 || (linear_kv_heads_ % linear_q_heads_) != 0) {
        return;
    }
    if (linear_kv_heads_ > linear_q_heads_ && policy_.q35_force_host_grouped_linear) return;
    const int new_cap = std::max(seq_len, std::min(max_seq_len_, round_up_seq(seq_len, 64)));
    gdn_chunk_scratch_.Reserve(ctx, new_cap, linear_kv_heads_);
}

bool Qwen35HybridBackend::use_decode_ffn_custom_path(int seq_len) const {
    return use_decode_jm_custom_path(seq_len);
}

bool Qwen35HybridBackend::use_decode_jm_custom_path(int seq_len) const {
    return !is_nf4_ && !is_mlx_ && !has_any_lora_ && decode_ffn_custom_enabled_ && policy_.bf16_gemv && seq_len == 1;
}

void Qwen35HybridBackend::run_decode_ffn_gate_up_swiglu_custom(
    Context& ctx, const Layer& layer, Tensor& input, Tensor& output) {
    run_decode_ffn_gate_up_swiglu_rows(ctx, layer, input, output, 1);
}

void Qwen35HybridBackend::run_decode_ffn_down_custom(
    Context& ctx, const Layer& layer, Tensor& input, Tensor& output) {
    run_decode_jm_matvec_custom(ctx, input, *layer.down_weight_jm,
                                kDecodeFfnIntermediate, kDecodeFfnHidden, output);
}

void Qwen35HybridBackend::run_decode_jm_matvec_custom(
    Context& ctx, Tensor& input, const Tensor& weight_jm,
    int in_dim, int out_dim, Tensor& output) {
    const auto w_view = aurex::TensorView::make_2d(
        const_cast<void*>(weight_jm.data()), out_dim, in_dim,
        aurex::DType::BF16, aurex::BLayout::ColMajorNT);
    const auto x_view = aurex::TensorView::make_1d(
        input.data(), in_dim, aurex::DType::BF16);
    const auto y_view = aurex::TensorView::make_1d(
        output.data(), out_dim, aurex::DType::BF16);
    aurex::gemv_bf16(ctx.aurex(), w_view, x_view, y_view);
}

void Qwen35HybridBackend::run_decode_jm_matvec_rows(
    Context& ctx, Tensor& input, const Tensor& weight_jm,
    int in_dim, int out_dim, Tensor& output, int rows) {
    if (rows < 1 || rows > 4) {
        throw std::invalid_argument("run_decode_jm_matvec_rows: rows must be in [1, 4]");
    }
    const auto w_view = aurex::TensorView::make_2d(
        const_cast<void*>(weight_jm.data()), out_dim, in_dim,
        aurex::DType::BF16, aurex::BLayout::ColMajorNT);
    const auto x_view = (rows == 1)
        ? aurex::TensorView::make_1d(input.data(), in_dim, aurex::DType::BF16)
        : aurex::TensorView::make_2d(input.data(), rows, in_dim, aurex::DType::BF16);
    const auto y_view = (rows == 1)
        ? aurex::TensorView::make_1d(output.data(), out_dim, aurex::DType::BF16)
        : aurex::TensorView::make_2d(output.data(), rows, out_dim, aurex::DType::BF16);
    aurex::gemv_bf16(ctx.aurex(), w_view, x_view, y_view);
}

void Qwen35HybridBackend::run_decode_ffn_gate_up_swiglu_rows(
    Context& ctx, const Layer& layer, Tensor& input, Tensor& output, int rows) {
    if (rows < 1 || rows > 4) {
        throw std::invalid_argument("run_decode_ffn_gate_up_swiglu_rows: rows must be in [1, 4]");
    }
    const auto w_view = aurex::TensorView::make_2d(
        const_cast<void*>(layer.gate_up_weight_jm->data()),
        2 * kDecodeFfnIntermediate, kDecodeFfnHidden,
        aurex::DType::BF16, aurex::BLayout::ColMajorNT);
    const auto x_view = (rows == 1)
        ? aurex::TensorView::make_1d(input.data(), kDecodeFfnHidden, aurex::DType::BF16)
        : aurex::TensorView::make_2d(input.data(), rows, kDecodeFfnHidden, aurex::DType::BF16);
    const auto y_view = (rows == 1)
        ? aurex::TensorView::make_1d(output.data(), kDecodeFfnIntermediate, aurex::DType::BF16)
        : aurex::TensorView::make_2d(output.data(), rows, kDecodeFfnIntermediate, aurex::DType::BF16);
    aurex::gemv_bf16_gate_up_swiglu(ctx.aurex(), w_view, x_view, y_view);
}

void Qwen35HybridBackend::EnsureEmbedHostScratch(Context& ctx, int count) {
    if (count <= embed_host_cap_) return;
    if (embed_h2d_event_ != sycl::event{}) {
        embed_h2d_event_.wait_and_throw();
        embed_h2d_event_ = sycl::event{};
    }
    if (embed_host_ids_) {
        ctx.free_host(embed_host_ids_);
        embed_host_ids_ = nullptr;
    }
    if (embed_host_rows_) {
        ctx.free_host(embed_host_rows_);
        embed_host_rows_ = nullptr;
    }
    const int new_cap = std::max(count, std::min(max_seq_len_, round_up_seq(count, 64)));
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
    embed_host_ids_ = static_cast<int*>(ctx.alloc_host(static_cast<size_t>(new_cap) * sizeof(int)));
    embed_host_rows_ = static_cast<uint8_t*>(ctx.alloc_host(static_cast<size_t>(new_cap) * row_bytes));
    embed_host_cap_ = new_cap;
}

void Qwen35HybridBackend::ReleaseHostResources() noexcept {
    if (kv_copy_queue_) {
        try { kv_copy_queue_->wait_and_throw(); } catch (...) {}
    }
    if (embed_h2d_event_ != sycl::event{}) {
        try { embed_h2d_event_.wait_and_throw(); } catch (...) {}
        embed_h2d_event_ = sycl::event{};
    }
    if (context_) {
        if (embed_host_ids_) {
            try { context_->free_host(embed_host_ids_); } catch (...) {}
            embed_host_ids_ = nullptr;
        }
        if (embed_host_rows_) {
            try { context_->free_host(embed_host_rows_); } catch (...) {}
            embed_host_rows_ = nullptr;
        }
    }
    embed_host_cap_ = 0;
    embed_host_ = HostTensorView{};
    for (int s = 0; s < 2; ++s) {
        kv_stage_[s] = KvStageSlot{};
    }
    kv_copy_queue_.reset();
    kv_offload_enabled_ = false;
    full_layer_indices_.clear();
    lm_head_q8_weight_ = Tensor{};
    lm_head_q8_scale_ = Tensor{};
    lm_head_q8_enabled_ = false;
}

void Qwen35HybridBackend::EmbedTokens(
    Context& ctx, const int* token_ids_device, int count, Tensor& dst,
    const int* host_token_ids) {
    if (embed_mlx_.valid()) {
        embed_mlx_.embedding_lookup(ctx, token_ids_device, count, dst);
        return;
    }
    if (!embed_host_.valid()) {
        ops::embedding_lookup(ctx, *embed_weight_, token_ids_device, count, dst, hidden_size_);
        return;
    }
    EnsureEmbedHostScratch(ctx, count);
    const int* ids_src = embed_host_ids_;
    int cached_id = 0;
    if (host_token_ids != nullptr) {
        if (embed_h2d_event_ != sycl::event{}) {
            embed_h2d_event_.wait_and_throw();
            embed_h2d_event_ = sycl::event{};
        }
        ids_src = host_token_ids;
    } else if (count == 1 && ctx.consume_cached_device_token(token_ids_device, &cached_id)) {
        if (embed_h2d_event_ != sycl::event{}) {
            embed_h2d_event_.wait_and_throw();
            embed_h2d_event_ = sycl::event{};
        }
        embed_host_ids_[0] = cached_id;
    } else {
        // Blocking D2H drains the compute queue (and any previous async H2D on it),
        // making embed_host_rows_ safe to overwrite.
        ctx.memcpy_d2h(embed_host_ids_, token_ids_device, static_cast<size_t>(count) * sizeof(int));
        embed_h2d_event_ = sycl::event{};
    }
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
    const int64_t vocab_rows = embed_host_.shape[0];
    for (int t = 0; t < count; ++t) {
        const int id = ids_src[t];
        if (id < 0 || id >= vocab_rows) {
            throw std::runtime_error("Qwen35HybridBackend: token id " + std::to_string(id) +
                                     " outside host embedding table");
        }
        std::memcpy(embed_host_rows_ + static_cast<size_t>(t) * row_bytes,
                    embed_host_.ptr + static_cast<size_t>(id) * row_bytes,
                    row_bytes);
    }
    embed_h2d_event_ = ctx.memcpy_h2d_async(dst.data(), embed_host_rows_,
                                            static_cast<size_t>(count) * row_bytes);
}

void Qwen35HybridBackend::ForwardLmHead(
    Context& ctx, Tensor& input, Tensor& output, int rows) {
    if (lm_head_mlx_.valid()) {
        if (rows >= 1 && rows <= 4) {
            lm_head_mlx_.ForwardDecodeRows(ctx, input, output, rows);
        } else {
            lm_head_mlx_.forward(ctx, input, output, rows);
        }
        return;
    }
    if (lm_head_q8_enabled_) {
        const auto w_v = aurex::TensorView::make_2d(
            lm_head_q8_weight_.data(), cfg_.vocab_size, hidden_size_, aurex::DType::I8);
        const auto s_v = aurex::TensorView::make_2d(
            lm_head_q8_scale_.data(), cfg_.vocab_size, hidden_size_ / 64, aurex::DType::F32);
        const auto x_v = aurex::TensorView::make_2d(
            input.data(), rows, hidden_size_, aurex::DType::BF16);
        const auto y_v = aurex::TensorView::make_2d(
            output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
        if (rows <= 4) {
            aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64);
        } else if (rows <= 16) {
            for (int off = 0; off < rows; off += 4) {
                const int chunk = std::min(4, rows - off);
                const auto xc = aurex::TensorView::make_2d(
                    input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_,
                    chunk, hidden_size_, aurex::DType::BF16);
                const auto yc = aurex::TensorView::make_2d(
                    output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size,
                    chunk, cfg_.vocab_size, aurex::DType::BF16);
                aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64);
            }
        } else {
            aurex::gemm_w8a16_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64);
        }
        return;
    }
    if (rows > 1 && rows <= 4) {
        lm_head_.ForwardDecodeRows(ctx, input, output, rows);
    } else {
        lm_head_.forward(ctx, input, output, rows);
    }
}

void Qwen35HybridBackend::PrefetchFullKvSlot(
    const LayerCache& cache, int slot_idx, int capacity, int length) {
    if (!kv_copy_queue_ || !cache.kv_on_host || length <= 0) return;
    auto& slot = kv_stage_[slot_idx];
    std::vector<sycl::event> deps;
    if (slot.compute_done != sycl::event{}) deps.push_back(slot.compute_done);
    if (slot.writeback_done != sycl::event{}) deps.push_back(slot.writeback_done);
    if (!deps.empty()) {
        kv_copy_queue_->ext_oneapi_submit_barrier(deps);
    }
    const size_t head_stride = static_cast<size_t>(capacity) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
    const size_t slice_bytes = static_cast<size_t>(length) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
    auto* dst_k = static_cast<uint8_t*>(slot.k.data());
    auto* dst_v = static_cast<uint8_t*>(slot.v.data());
    const auto* src_k = static_cast<const uint8_t*>(cache.host_k_pinned);
    const auto* src_v = static_cast<const uint8_t*>(cache.host_v_pinned);
    sycl::event last_ev{};
    for (int h = 0; h < full_kv_heads_; ++h) {
        const size_t off = static_cast<size_t>(h) * head_stride;
        kv_copy_queue_->memcpy(dst_k + off, src_k + off, slice_bytes);
        last_ev = kv_copy_queue_->memcpy(dst_v + off, src_v + off, slice_bytes);
    }
    slot.prefetch_done = last_ev;
}

void Qwen35HybridBackend::WritebackFullKvSlot(
    const LayerCache& cache, int slot_idx, int capacity, int start_pos, int count) {
    if (!kv_copy_queue_ || !cache.kv_on_host || count <= 0) return;
    auto& slot = kv_stage_[slot_idx];
    if (slot.compute_done != sycl::event{}) {
        kv_copy_queue_->ext_oneapi_submit_barrier(std::vector<sycl::event>{slot.compute_done});
    }
    const size_t head_stride = static_cast<size_t>(capacity) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
    const size_t pos_offset = static_cast<size_t>(start_pos) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
    const size_t slice_bytes = static_cast<size_t>(count) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
    const auto* src_k = static_cast<const uint8_t*>(slot.k.data());
    const auto* src_v = static_cast<const uint8_t*>(slot.v.data());
    auto* dst_k = static_cast<uint8_t*>(cache.host_k_pinned);
    auto* dst_v = static_cast<uint8_t*>(cache.host_v_pinned);
    sycl::event last_ev{};
    for (int h = 0; h < full_kv_heads_; ++h) {
        const size_t off = static_cast<size_t>(h) * head_stride + pos_offset;
        kv_copy_queue_->memcpy(dst_k + off, src_k + off, slice_bytes);
        last_ev = kv_copy_queue_->memcpy(dst_v + off, src_v + off, slice_bytes);
    }
    slot.writeback_done = last_ev;
}

void Qwen35HybridBackend::WaitKvWritebacks() {
    if (!kv_copy_queue_) return;
    for (int s = 0; s < 2; ++s) {
        if (kv_stage_[s].writeback_done != sycl::event{}) {
            kv_stage_[s].writeback_done.wait_and_throw();
            kv_stage_[s].writeback_done = sycl::event{};
        }
        kv_stage_[s].prefetch_done = sycl::event{};
        kv_stage_[s].compute_done = sycl::event{};
    }
}

Qwen35HybridBackend::Qwen35HybridBackend()
    : profile_(std::make_unique<ProfileState>()) {}

Qwen35HybridBackend::~Qwen35HybridBackend() {
    ReleaseAttachedCapabilities();
    // The runtime also drains its execution slot. Keep direct legacy users safe
    // before shared scratch, bindings and the default cache are released.
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
    }
    if (kv_copy_queue_) {
        try { kv_copy_queue_->wait_and_throw(); } catch (...) {}
    }
    batchDecodeGraphCache_.Clear();
    defaultSession_.reset();
    buf_.decode_graph_workspace.reset();
    ReleaseHostResources();
}

Qwen35HybridBackend::Session::Session(
    Context& ctx, int capacity, std::shared_ptr<const SessionOwner> owner,
    bool boundedSnapshots, std::size_t maxSnapshots)
    : context_(&ctx), owner_(std::move(owner)), capacity_(capacity),
      boundedSnapshots_(boundedSnapshots), maxSnapshots_(maxSnapshots) {}

void Qwen35HybridBackend::Session::InvalidateDecodeGraph() {
    if (graphAurexCtx_) {
        try { graphAurexCtx_->sync_all(); } catch (...) {}
    }
    if (decodeGraph_ && context_) {
        try { context_->synchronize(); } catch (...) {}
    }
#if defined(AILA_HAS_LEVEL_ZERO)
    if (graphCtrlCmdList_) {
        (void)zeCommandListDestroy(graphCtrlCmdList_);
        graphCtrlCmdList_ = nullptr;
    }
    if (graphKvAllWritebackDone_) {
        (void)zeEventDestroy(graphKvAllWritebackDone_);
        graphKvAllWritebackDone_ = nullptr;
    }
    for (auto ev : graphKvPrefetchDone_) {
        if (ev) (void)zeEventDestroy(ev);
    }
    graphKvPrefetchDone_.clear();
    for (auto ev : graphKvWritten_) {
        if (ev) (void)zeEventDestroy(ev);
    }
    graphKvWritten_.clear();
    if (graphKvEventPool_) {
        (void)zeEventPoolDestroy(graphKvEventPool_);
        graphKvEventPool_ = nullptr;
    }
    graphUsesKvOffload_ = false;
#endif
    decodeGraph_.reset();
    decodeGraphWorkspace_.reset();
    graphAurexCtx_.reset();
    graphTokenIdDev_ = nullptr;
    graphHiddenDev_ = nullptr;
    graphHostBlock_ = nullptr;
    graphHostHidden_ = nullptr;
    graphHasArgmax_ = false;
    graphNeedsSyclSync_ = true;
    graphLogitsPtr_ = nullptr;
}

Qwen35HybridBackend::Session::~Session() {
    // Covers asynchronous forward/reset as well as partially allocated sessions.
    // Context must outlive the Session, including when construction fails.
    InvalidateDecodeGraph();
    if (auto mgr = slotManager_.lock()) {
        mgr->ReleaseSlot(slotHandle_);
    }
    if (kvCopyQueue_) {
        try { kvCopyQueue_->wait_and_throw(); } catch (...) {}
    }
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
        for (auto& cache : layerCaches_) {
            if (cache.host_k_pinned) {
                try { context_->free_host(cache.host_k_pinned); } catch (...) {}
                cache.host_k_pinned = nullptr;
            }
            if (cache.host_v_pinned) {
                try { context_->free_host(cache.host_v_pinned); } catch (...) {}
                cache.host_v_pinned = nullptr;
            }
            cache.host_kv_bytes = 0;
            cache.kv_on_host = false;
        }
    }
}

std::unique_ptr<Qwen35HybridBackend::Session>
Qwen35HybridBackend::CreateSessionImpl(
    Context& ctx, bool quantizedKv, bool boundedSnapshots, std::size_t maxSnapshots) {
    if (!sessionOwner_ || !decoderPlan_) {
        throw std::logic_error("Qwen35HybridBackend::CreateSession: model is not loaded");
    }
    if (&ctx != context_) {
        throw std::invalid_argument(
            "Qwen35HybridBackend::CreateSession: context does not match the loaded model");
    }

    const bool useHostKv = kv_offload_enabled_ && !quantizedKv;
    const auto reservation = aila::memory::qwen35_session_memory(
        cfg_, max_seq_len_, boundedSnapshots ? maxSnapshots : 0, useHostKv);
    // The shared helper checked these dimensions and products before any
    // allocation; use the same reservation as model-level admission.
    const size_t recurrentElements = static_cast<size_t>(linear_kv_heads_) *
        static_cast<size_t>(linear_head_dim_) * static_cast<size_t>(cfg_.linear_value_head_dim);
    const size_t convElements = static_cast<size_t>(std::max(0, linear_conv_kernel_dim_ - 1)) *
        static_cast<size_t>(linear_conv_channels_);
    size_t actualCacheBytes = 0;

    // Own the Session before allocating any tensors: its destructor drains
    // queued initialization writes if a later allocation fails.
    if (!slotManager_) {
        throw std::logic_error("Qwen35HybridBackend::CreateSession: model is not loaded");
    }
    auto session = std::unique_ptr<Session>(
        new Session(ctx, max_seq_len_, sessionOwner_, boundedSnapshots, maxSnapshots));
    session->kvCopyQueue_ = kv_copy_queue_;
    session->layerCaches_.resize(layers_.size());
    const auto kvType = quantizedKv
        ? aila::DType::f8_e4m3 : aila::DType::bf16;
    for (const auto& plan : decoderPlan_->layers) {
        auto& cache = session->layerCaches_[static_cast<size_t>(plan.cacheIndex)];
        if (plan.kind == LayerKind::DeltaNet) {
            cache.linear_state = Tensor::allocate(
                ctx, {static_cast<int64_t>(linear_kv_heads_),
                      static_cast<int64_t>(linear_head_dim_),
                      static_cast<int64_t>(cfg_.linear_value_head_dim)},
                aila::DType::f32);
            if (convElements != 0) {
                cache.linear_conv_state = Tensor::allocate(
                    ctx, {static_cast<int64_t>(linear_conv_kernel_dim_ - 1),
                          static_cast<int64_t>(linear_conv_channels_)},
                    aila::DType::f32);
            }
            cache.host_linear_state.assign(recurrentElements, 0.0f);
            cache.host_linear_conv_state.assign(convElements, 0.0f);
            ctx.queue().memset(cache.linear_state.data(), 0, cache.linear_state.size_bytes());
            if (cache.linear_conv_state.valid()) {
                ctx.queue().memset(cache.linear_conv_state.data(), 0,
                                   cache.linear_conv_state.size_bytes());
            }
        } else {
            const bool legacyLinear = plan.kind == LayerKind::LegacyLinearAttention;
            const int keyHeads = legacyLinear ? linear_q_heads_ : full_kv_heads_;
            const int valueHeads = legacyLinear ? linear_kv_heads_ : full_kv_heads_;
            const int keyDim = legacyLinear ? linear_head_dim_ : full_head_dim_;
            const int valueDim = legacyLinear ? cfg_.linear_value_head_dim : full_head_dim_;
            if (!legacyLinear && useHostKv) {
                const size_t kvBytes = static_cast<size_t>(keyHeads) *
                    static_cast<size_t>(max_seq_len_) * static_cast<size_t>(keyDim) * sizeof(bf16);
                cache.host_k_pinned = ctx.alloc_host(kvBytes);
                cache.host_v_pinned = ctx.alloc_host(kvBytes);
                cache.host_kv_bytes = kvBytes;
                cache.kv_on_host = true;
                std::memset(cache.host_k_pinned, 0, kvBytes);
                std::memset(cache.host_v_pinned, 0, kvBytes);
            } else {
                cache.k = Tensor::allocate(
                    ctx, {static_cast<int64_t>(keyHeads), static_cast<int64_t>(max_seq_len_),
                          static_cast<int64_t>(keyDim)}, kvType);
                cache.v = Tensor::allocate(
                    ctx, {static_cast<int64_t>(valueHeads), static_cast<int64_t>(max_seq_len_),
                          static_cast<int64_t>(valueDim)}, kvType);
            }
        }
        for (const auto* tensor : {&cache.k, &cache.v, &cache.linear_state, &cache.linear_conv_state}) {
            actualCacheBytes = aila::memory::checked_memory_sum(actualCacheBytes, tensor->size_bytes());
        }
    }
    session->cacheBytes_ = actualCacheBytes;
    session->hostReservationBytes_ =
        (decoderPlan_->hasRecurrentLayers || useHostKv) ? reservation.hostBytes : 0;
    aila::memory::KvSlotBinding binding{};
    binding.backend_tag = static_cast<uint64_t>(max_seq_len_);
    for (const auto& plan : decoderPlan_->layers) {
        const auto& c = session->layerCaches_[static_cast<size_t>(plan.cacheIndex)];
        if (plan.kind == LayerKind::FullAttention && binding.device_ptrs[0] == nullptr) {
            binding.device_ptrs[0] = c.k.data();
        } else if (plan.kind == LayerKind::DeltaNet && binding.device_ptrs[1] == nullptr) {
            binding.device_ptrs[1] = c.linear_state.data();
        }
    }
    session->slotHandle_ = slotManager_->AcquireSlot(max_seq_len_, binding);
    session->slotManager_ = slotManager_;
    return session;
}

std::unique_ptr<Qwen35HybridBackend::Session>
Qwen35HybridBackend::CreateSession(Context& ctx, std::size_t maxSnapshots) {
    if (!use_delta_linear_) {
        throw std::invalid_argument(
            "Qwen3.5 shared sessions require the DeltaNet path; set AILA_Q35_LINEAR_DELTA=1");
    }
    const bool kv_quant = policy_.kv_quant ||
        (!has_explicit_policy_ && aila::env::read_scoped_kv_quant("AILA_VLM_KV_QUANT"));
    if (kv_quant) {
        throw std::invalid_argument(
            "Qwen3.5 shared sessions require BF16 KV; set AILA_VLM_KV_QUANT=0 "
            "(or AILA_KV_QUANT=0 when no scoped override is set)");
    }
    auto session = CreateSessionImpl(ctx, false, true, maxSnapshots);
    explicitSessionsCreated_ = true;
    return session;
}

Qwen35HybridBackend::Session&
Qwen35HybridBackend::DefaultSession(Context& ctx) {
    if (&ctx != context_ || !sessionOwner_) {
        throw std::invalid_argument(
            "Qwen35HybridBackend: default session requires the loaded model's context");
    }
    if (!defaultSession_) {
        defaultSession_ = CreateSessionImpl(ctx, legacyQuantizedKv_, false, 0);
    }
    return *defaultSession_;
}

void Qwen35HybridBackend::ValidateSession(const Session& session) const {
    if (!sessionOwner_ || !decoderPlan_ || !slotManager_) {
        throw std::logic_error("Qwen35HybridBackend: model is not loaded");
    }
    if (session.owner_ != sessionOwner_ || session.context_ != context_ ||
        !slotManager_->IsValid(session.slotHandle_)) {
        throw std::invalid_argument(
            "Qwen35HybridBackend: session does not belong to this loaded model");
    }
}

void Qwen35HybridBackend::OnSessionDestroy(uint64_t sessionId) noexcept {
    if (sessionId == 0) return;
    try {
        // Returned stale BatchDecodeGraph objects sync_compute() and destroy
        // native Level Zero command lists safely on scope exit.
        auto stale = batchDecodeGraphCache_.InvalidateSession(sessionId);
        (void)stale;
    } catch (...) {}
}

int Qwen35HybridBackend::FirstLinearConvHead(const Session& session) const noexcept {
    if (!decoderPlan_) return 0;
    for (const auto& plan : decoderPlan_->layers) {
        if (plan.kind == LayerKind::DeltaNet) {
            const auto idx = static_cast<size_t>(plan.cacheIndex);
            if (idx < session.layerCaches_.size()) {
                return session.layerCaches_[idx].linear_conv_head;
            }
            break;
        }
    }
    return 0;
}

bool Qwen35HybridBackend::apply_lora(Context& ctx, const aila::lora::LoraAdapter& adapter,
                                     std::string* error_message) {
    if (explicitSessionsCreated_) {
        if (error_message) {
            *error_message = "Qwen35HybridBackend: cannot change LoRA after explicit sessions have been created";
        }
        return false;
    }
    if (!sessionOwner_ || &ctx != context_) {
        if (error_message) {
            *error_message = "Qwen35HybridBackend: LoRA requires a loaded model and its original context";
        }
        return false;
    }

    aila::lora::LoraTargetRegistry reg;
    const int num_layers = static_cast<int>(layers_.size());
    for (int i = 0; i < num_layers; ++i) {
        auto& layer = layers_[static_cast<size_t>(i)];
        if (layer.is_linear) {
            if (layer.linear_all_proj.Valid()) {
                reg.AddFused(i, &layer.linear_all_proj, {
                    {"linear_attn.in_proj_qkv", linear_qkv_dim_},
                    {"linear_attn.in_proj_z", linear_z_dim_},
                    {"linear_attn.in_proj_a", linear_kv_heads_},
                    {"linear_attn.in_proj_b", linear_kv_heads_},
                });
            } else {
                if (layer.linear_qkv_proj.Valid()) {
                    reg.AddSingle(i, "linear_attn.in_proj_qkv", &layer.linear_qkv_proj);
                }
                if (layer.linear_z_proj.Valid()) {
                    reg.AddSingle(i, "linear_attn.in_proj_z", &layer.linear_z_proj);
                }
            }
            if (layer.linear_o_proj.Valid()) {
                reg.AddSingle(i, "linear_attn.out_proj", &layer.linear_o_proj);
            }
        } else {
            reg.AddFused(i, &layer.qkv_proj, {
                {"self_attn.q_proj", full_q_proj_dim_},
                {"self_attn.k_proj", full_kv_dim_},
                {"self_attn.v_proj", full_kv_dim_},
            });
            reg.AddSingle(i, "self_attn.o_proj", &layer.o_proj);
        }
        if (layer.gate_up_proj.Valid()) {
            reg.AddFused(i, &layer.gate_up_proj, {
                {"mlp.gate_proj", ff_dim_},
                {"mlp.up_proj", ff_dim_},
            });
        }
        if (layer.down_proj.Valid()) {
            reg.AddSingle(i, "mlp.down_proj", &layer.down_proj);
        }
    }
    if (lm_head_mlx_.valid()) {
        reg.AddGlobal("lm_head", &lm_head_mlx_);
    } else if (lm_head_.weight() != nullptr) {
        reg.AddGlobal("lm_head", &lm_head_);
    }

    aila::lora::LoraApplyOptions opts;
    opts.require_at_least_one = true;
    opts.log_tag = "Qwen3.5";
    aila::lora::LoraApplyResult res;
    if (!aila::lora::LoraApplier::Apply(ctx, adapter, reg, opts, &res, error_message)) {
        return false;
    }

    has_any_lora_ = (res.applied_pairs > 0);
    if (defaultSession_) {
        defaultSession_->InvalidateDecodeGraph();
    }
    batchDecodeGraphCache_.Clear();
    if (error_message) *error_message = "";
    return true;
}

bool Qwen35HybridBackend::load(Context& ctx,
                               ModelWeights& weights,
                               const ModelSpec& spec,
                               int max_seq_len,
                               std::string* error_message) {
    if (explicitSessionsCreated_) {
        if (error_message) {
            *error_message = "Qwen35HybridBackend: cannot reload after explicit sessions have been created";
        }
        return false;
    }
    if (spec.family != ModelFamily::Qwen35Hybrid) {
        if (error_message) *error_message = "Qwen35HybridBackend: invalid model family";
        return false;
    }
    const bool nf4 = spec.is_bitsandbytes_4bit();
    const bool mlx = spec.is_mlx_affine();
    if ((nf4 || mlx) && !is_supported_qwen35_hybrid_text_spec(spec.qwen35_text)) {
        if (error_message) *error_message = "Qwen35HybridBackend: only the supported Qwen3.5 hybrid specs are enabled for quantized weights";
        return false;
    }
    if (spec.is_quantized() && !nf4 && !mlx) {
        if (error_message) *error_message = "Qwen35HybridBackend: unsupported quantization format";
        return false;
    }
    if (max_seq_len <= 0 || spec.qwen35_text.num_hidden_layers <= 0 ||
        spec.qwen35_text.hidden_size <= 0 || spec.qwen35_text.intermediate_size <= 0) {
        if (error_message) *error_message = "Qwen35HybridBackend: context capacity and layer count must be positive";
        return false;
    }
    try {
        // Validate dimensions and layer types before replacing a loaded model.
        (void)aila::memory::qwen35_session_memory(spec.qwen35_text, max_seq_len, 0);
    } catch (const aila::memory::AllocationLimitExceeded&) {
        throw;
    } catch (const std::exception& ex) {
        if (error_message) *error_message = ex.what();
        return false;
    }

    if (!has_explicit_policy_) {
        policy_ = aila::ExecutionPolicy::Resolve({}, "AILA_VLM_KV_QUANT");
    }
    const bool requested_delta_linear = policy_.q35_linear_delta;
    if ((nf4 || mlx) && !requested_delta_linear) {
        if (error_message) *error_message = "Qwen35HybridBackend: AILA_Q35_LINEAR_DELTA=1 is required";
        return false;
    }

    if (context_) context_->synchronize();
    batchDecodeGraphCache_.Clear();
    has_any_lora_ = false;
    defaultSession_.reset();
    buf_.decode_graph_workspace.reset();
    ReleaseHostResources();
    decoderPlan_.reset();
    sessionOwner_.reset();
    slotManager_.reset();
    buf_ = Buffers();
    linear_scratch_ = ProjectionScratch();
    lm_head_ = Linear();
    lm_head_mlx_ = MlxAffineLinear();
    embed_mlx_ = MlxAffineLinear();
    embed_weight_ = nullptr;
    context_ = &ctx;
    profile_->decode.reset();
    profile_->prefill.reset();

    is_nf4_ = nf4;
    is_mlx_ = mlx;
    spec_ = spec;
    cfg_ = spec.qwen35_text;
    legacyQuantizedKv_ = policy_.kv_quant;

    hidden_size_ = cfg_.hidden_size;
    ff_dim_ = cfg_.intermediate_size;
    max_seq_len_ = max_seq_len;

    full_q_heads_ = cfg_.num_attention_heads;
    full_kv_heads_ = cfg_.num_key_value_heads;
    full_head_dim_ = cfg_.head_dim;
    full_q_dim_ = full_q_heads_ * full_head_dim_;
    full_kv_dim_ = full_kv_heads_ * full_head_dim_;
    full_q_proj_dim_ = cfg_.attn_output_gate ? (2 * full_q_dim_) : full_q_dim_;
    full_fused_qkv_dim_ = full_q_proj_dim_ + 2 * full_kv_dim_;

    linear_q_heads_ = cfg_.linear_num_key_heads;
    linear_kv_heads_ = cfg_.linear_num_value_heads;
    linear_head_dim_ = cfg_.linear_key_head_dim;
    linear_q_dim_ = linear_q_heads_ * linear_head_dim_;
    linear_kv_dim_ = linear_kv_heads_ * cfg_.linear_value_head_dim;
    linear_qkv_dim_ = linear_q_dim_ + linear_q_dim_ + linear_kv_dim_;
    linear_z_dim_ = linear_kv_dim_;
    linear_all_dim_ = linear_qkv_dim_ + linear_z_dim_ + 2 * linear_kv_heads_;
    linear_conv_kernel_dim_ = std::max(1, cfg_.linear_conv_kernel_dim);
    linear_conv_channels_ = linear_qkv_dim_;
    use_delta_linear_ = requested_delta_linear;

    bool force_direct_tied_lm_head = policy_.q35_direct_tied_lm_head;
    bool allow_unsupported_legacy_linear = policy_.q35_allow_unsupported_legacy_linear;
    bool experimental_gqa_fastpath = policy_.q35_experimental_gqa_fastpath;
    bool experimental_grouped_linear_gpu = policy_.q35_experimental_grouped_linear_gpu;
    bool force_host_grouped_linear = policy_.q35_force_host_grouped_linear;
    decode_ffn_custom_enabled_ = (!is_nf4_ && !is_mlx_ &&
                                  hidden_size_ == kDecodeFfnHidden &&
                                  ff_dim_ == kDecodeFfnIntermediate);
    bool is_exact_q35_0p8b_spec = is_exact_qwen35_hybrid_0p8b_spec(cfg_);
    if (!is_nf4_ && !is_mlx_ && !use_delta_linear_ && linear_kv_heads_ > linear_q_heads_ && !allow_unsupported_legacy_linear) {
        AILA_LOG_WARN("[Qwen3.5] Legacy linear-attn fallback is unsupported when value heads exceed key heads (q_heads=%d kv_heads=%d), forcing delta path. Set AILA_Q35_ALLOW_UNSUPPORTED_LEGACY_LINEAR=1 to override.",
                      linear_q_heads_, linear_kv_heads_);
        use_delta_linear_ = true;
    }

    int linear_conv_rows = std::max(0, linear_conv_kernel_dim_ - 1);
    bool default_grouped_linear_fastpath = supports_default_grouped_linear_delta_fastpath(
        linear_q_heads_,
        linear_kv_heads_,
        linear_head_dim_,
        cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_,
        linear_conv_rows);
    bool linear_fastpath_eligible = supports_linear_delta_gqa_fastpath(
        linear_q_heads_,
        linear_kv_heads_,
        linear_head_dim_,
        cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_,
        linear_conv_rows,
        experimental_gqa_fastpath || default_grouped_linear_fastpath);
    bool use_grouped_linear_gpu_default = !force_host_grouped_linear && default_grouped_linear_fastpath;
    bool use_grouped_linear_gpu_experimental =
        !use_grouped_linear_gpu_default && !force_host_grouped_linear && experimental_grouped_linear_gpu;
    int linear_gqa_group_size = linear_delta_gqa_group_size(linear_q_heads_, linear_kv_heads_);

    max_attn_heads_ = std::max(full_q_heads_, linear_q_heads_);
    max_qkv_dim_ = std::max(full_q_proj_dim_, linear_qkv_dim_);
    max_attn_dim_ = std::max(full_q_dim_, linear_kv_dim_);

    auto has_any_weight = [&](const std::string& name) -> bool {
        return weights.has(name) || weights.has_host(name);
    };
    std::string lang_prefix = "model.language_model.";
    if (!has_any_weight(lang_prefix + "embed_tokens.weight")) {
        if (has_any_weight("language_model.model.embed_tokens.weight")) {
            lang_prefix = "language_model.model.";
        } else if (has_any_weight("model.embed_tokens.weight")) {
            lang_prefix = "model.";
        }
    }

    auto ensure_weight = [&](const std::string& name) -> Tensor& {
        if (!weights.has(name) && weights.has_host(name)) {
            return weights.upload(name, ctx);
        }
        return weights.get(name);
    };
    auto transpose_weight = [&](const std::string& name) -> Tensor* {
        Tensor& src = ensure_weight(name);
        int64_t out_f = src.shape(0);
        int64_t in_f = src.shape(1);
        Tensor dst = Tensor::allocate(ctx, {in_f, out_f}, src.dtype());
        ops::transpose(ctx, src, dst);
        ctx.synchronize();
        weights.replace(name, std::move(dst));
        return &weights.get(name);
    };
    auto plus_one_norm_weight = [&](const std::string& name) -> Tensor* {
        Tensor& src = ensure_weight(name);
        // MLX Qwen3.5 checkpoints store RMSNorm weights already shifted by +1.0.
        if (is_mlx_ || src.dtype() != aila::DType::bf16) {
            return &src;
        }
        size_t n = (size_t)src.numel();
        std::vector<bf16> host(n);
        ctx.memcpy_d2h(host.data(), src.data(), n * sizeof(bf16));
        for (size_t i = 0; i < n; ++i) {
            host[i] = bf16(static_cast<float>(host[i]) + 1.0f);
        }
        Tensor dst = Tensor::allocate(ctx, src.shape(), src.dtype());
        ctx.memcpy_h2d(dst.data(), host.data(), n * sizeof(bf16));
        weights.replace(name, std::move(dst));
        return &weights.get(name);
    };
    auto ensure_f32_weight = [&](const std::string& name) -> Tensor* {
        Tensor& src = ensure_weight(name);
        if (src.dtype() == aila::DType::f32) {
            return &src;
        }
        if (src.dtype() != aila::DType::bf16) {
            if (error_message) {
                *error_message = "Qwen35HybridBackend: expected bf16/f32 tensor for " + name;
            }
            return nullptr;
        }
        size_t n = (size_t)src.numel();
        std::vector<bf16> host_bf16(n);
        std::vector<float> host_f32(n);
        ctx.memcpy_d2h(host_bf16.data(), src.data(), n * sizeof(bf16));
        for (size_t i = 0; i < n; ++i) {
            host_f32[i] = static_cast<float>(host_bf16[i]);
        }
        Tensor dst = Tensor::allocate(ctx, src.shape(), aila::DType::f32);
        ctx.memcpy_h2d(dst.data(), host_f32.data(), n * sizeof(float));
        weights.replace(name, std::move(dst));
        return &weights.get(name);
    };
    auto erase_language_weight = [&](const std::string& name) {
        if (name.rfind(lang_prefix, 0) == 0 && weights.has(name)) {
            weights.erase(name);
        }
    };
    auto erase_mlx_weight = [&](const std::string& name) {
        std::string p = name;
        const std::string suffix = ".weight";
        if (p.size() > suffix.size() &&
            p.compare(p.size() - suffix.size(), suffix.size(), suffix) == 0) {
            p.resize(p.size() - suffix.size());
        }
        erase_language_weight(p + ".weight");
        erase_language_weight(p + ".scales");
        erase_language_weight(p + ".biases");
    };
    auto init_mlx_proj = [&](const std::string& name, Projection& proj) -> bool {
        MlxAffineWeightRef ref;
        std::string local_error;
        if (!LoadMlxAffineWeightRef(ctx, weights, name, ref,
                                    spec.quantization.bits, spec.quantization.group_size,
                                    &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        if (!proj.InitMlxAffine(ctx, ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        return true;
    };
    auto erase_bnb_aux_only = [&](const std::string& name) {
        erase_language_weight(name + ".quant_state.bitsandbytes__nf4");
        erase_language_weight(name + ".absmax");
        erase_language_weight(name + ".nested_absmax");
        erase_language_weight(name + ".nested_quant_map");
        erase_language_weight(name + ".absmax.bitsandbytes__nf4");
        erase_language_weight(name + ".nested_absmax.bitsandbytes__nf4");
        erase_language_weight(name + ".nested_quant_map.bitsandbytes__nf4");
    };
    auto erase_bnb_weight = [&](const std::string& name) {
        erase_language_weight(name);
        erase_bnb_aux_only(name);
        // NOTE: quant_map is NOT erased — fused linears still reference it.
    };
    auto upload_bnb_weight = [&](const std::string& name) {
        const std::string suffixes[] = {
            "",
            ".absmax",
            ".quant_map",
            ".nested_absmax",
            ".nested_quant_map",
            ".quant_state.bitsandbytes__nf4",
        };
        for (const auto& suffix : suffixes) {
            const std::string full = name + suffix;
            if (!weights.has(full) && weights.has_host(full)) {
                weights.upload(full, ctx);
            }
        }
    };
    auto init_nf4_proj = [&](const std::string& name, Projection& proj) -> bool {
        upload_bnb_weight(name);
        Bnb4BitWeightRef ref;
        std::string local_error;
        if (!LoadBnb4BitWeightRef(ctx, weights, name, ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        if (!proj.InitNf4(ctx, ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        return true;
    };

    auto fuse_cols = [&](std::initializer_list<Tensor*> parts_list) {
        std::vector<aurex::TensorView> views;
        views.reserve(parts_list.size());
        int64_t rows = 0;
        int64_t total_cols = 0;
        aila::DType dtype = aila::DType::bf16;
        for (Tensor* t : parts_list) {
            if (views.empty()) {
                rows = t->shape(0);
                dtype = t->dtype();
            }
            views.push_back(aurex::TensorView::make_2d(
                t->data(), rows, t->shape(1), aurex::DType::BF16));
            total_cols += t->shape(1);
        }

        Tensor out = Tensor::allocate(ctx, {rows, total_cols}, dtype);
        const auto ov = aurex::TensorView::make_2d(
            out.data(), rows, total_cols, aurex::DType::BF16);
        aurex::concat(ctx.aurex(), views, ov, 1);
        return out;
    };

    auto populate_host_linear_params = [&](Layer& layer, const std::string& prefix) -> bool {
        layer.linear_norm_weight = ensure_f32_weight(prefix + "linear_attn.norm.weight");
        layer.linear_A_log = ensure_f32_weight(prefix + "linear_attn.A_log");
        layer.linear_dt_bias = &ensure_weight(prefix + "linear_attn.dt_bias");
        layer.linear_conv1d_weight = &ensure_weight(prefix + "linear_attn.conv1d.weight");
        if (!layer.linear_norm_weight || !layer.linear_A_log) {
            return false;
        }

        layer.host_linear_A_negexp.resize((size_t)linear_kv_heads_);
        layer.host_linear_dt_bias.resize((size_t)linear_kv_heads_);
        layer.host_linear_norm.resize((size_t)cfg_.linear_value_head_dim);
        layer.host_linear_conv.resize((size_t)linear_conv_channels_ * linear_conv_kernel_dim_);

        std::vector<float> host_a((size_t)linear_kv_heads_);
        ctx.memcpy_d2h(host_a.data(), layer.linear_A_log->data(),
                       host_a.size() * sizeof(float));
        for (int h = 0; h < linear_kv_heads_; ++h) {
            layer.host_linear_A_negexp[(size_t)h] = -std::exp(host_a[(size_t)h]);
        }

        {
            std::vector<bf16> host_dt((size_t)linear_kv_heads_);
            ctx.memcpy_d2h(host_dt.data(), layer.linear_dt_bias->data(),
                           host_dt.size() * sizeof(bf16));
            for (int h = 0; h < linear_kv_heads_; ++h) {
                layer.host_linear_dt_bias[(size_t)h] = static_cast<float>(host_dt[(size_t)h]);
            }
        }

        {
            std::vector<float> host_norm((size_t)cfg_.linear_value_head_dim);
            ctx.memcpy_d2h(host_norm.data(), layer.linear_norm_weight->data(),
                           host_norm.size() * sizeof(float));
            layer.host_linear_norm = std::move(host_norm);
        }

        {
            size_t n_conv = (size_t)linear_conv_channels_ * (size_t)linear_conv_kernel_dim_;
            std::vector<bf16> conv_raw(n_conv);
            ctx.memcpy_d2h(conv_raw.data(), layer.linear_conv1d_weight->data(),
                           n_conv * sizeof(bf16));
            for (size_t idx = 0; idx < n_conv; ++idx) {
                layer.host_linear_conv[idx] = static_cast<float>(conv_raw[idx]);
            }
        }
        return true;
    };

    const std::string embed_name = lang_prefix + "embed_tokens.weight";
    const bool embed_is_mlx = is_mlx_ && has_any_weight(lang_prefix + "embed_tokens.scales");
    const bool large_hybrid_model = (hidden_size_ >= 4096 || cfg_.num_hidden_layers >= 48);
    if (embed_is_mlx) {
        MlxAffineWeightRef embed_ref;
        std::string local_error;
        if (!LoadMlxAffineWeightRef(ctx, weights, embed_name, embed_ref,
                                    spec.quantization.bits, spec.quantization.group_size,
                                    &local_error) ||
            !embed_mlx_.init(ctx, embed_ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        embed_weight_ = nullptr;
        AILA_LOG_INFO("[Qwen3.5] embed_tokens loaded (mlx_%dbit, gs=%d)",
                      embed_mlx_.bits(), embed_mlx_.group_size());
    } else {
        bool want_host_embed = large_hybrid_model;
        aila::env::read_flag_if_present("AILA_Q35_HOST_EMBED", &want_host_embed);
        if (want_host_embed && weights.has_host(embed_name)) {
            const HostTensorView host_view = weights.host_view(embed_name);
            if (host_view.valid() && host_view.dtype == DT_BF16 &&
                host_view.shape.size() == 2 && host_view.shape[1] == hidden_size_) {
                embed_host_ = host_view;
                embed_weight_ = nullptr;
                if (weights.has(embed_name)) {
                    weights.erase(embed_name);
                }
                AILA_LOG_INFO("[Qwen3.5] embed_tokens kept on host mmap (%.1f MB VRAM saved)",
                              static_cast<double>(host_view.bytes) / (1024.0 * 1024.0));
            }
        }
        if (!embed_host_.valid()) {
            embed_weight_ = &ensure_weight(embed_name);
        }
    }

    layers_.clear();
    fused_weights_.clear();
    layers_.resize(cfg_.num_hidden_layers);
    fused_weights_.reserve(static_cast<size_t>(cfg_.num_hidden_layers) * 6 + 1);

    const bool q35_prefill_xmx = is_nf4_
        ? policy_.q35_prefill_xmx.value_or(false)
        : false;
    const bool compact_nf4_absmax = is_nf4_ && large_hybrid_model && !q35_prefill_xmx;
    size_t compact_absmax_saved_bytes = 0;
    const bool bf16_prepare_gemv = !decode_ffn_custom_enabled_;

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& layer = layers_[i];
        std::string prefix = lang_prefix + "layers." + std::to_string(i) + ".";
        std::vector<std::string> weights_to_erase;
        std::vector<std::string> bnb_aux_to_erase;

        // Qwen3.5 RMSNorm uses (1 + weight) instead of direct weight multiply.
        layer.input_ln_weight = plus_one_norm_weight(prefix + "input_layernorm.weight");
        layer.post_attn_ln_weight = plus_one_norm_weight(prefix + "post_attention_layernorm.weight");

        bool is_linear = true;
        if (i < static_cast<int>(cfg_.layer_types.size())) {
            is_linear = (cfg_.layer_types[(size_t)i] == "linear_attention");
        } else {
            is_linear = ((i + 1) % 4 != 0);
        }
        layer.is_linear = is_linear;

        if (is_nf4_) {
            if (is_linear) {
                if (!init_nf4_proj(prefix + "linear_attn.out_proj.weight", layer.linear_o_proj)) {
                    return false;
                }
                bnb_aux_to_erase.push_back(prefix + "linear_attn.out_proj.weight");
                Projection linear_qkv_proj;
                Projection linear_z_proj;
                Projection linear_a_proj;
                Projection linear_b_proj;
                if (!init_nf4_proj(prefix + "linear_attn.in_proj_qkv.weight", linear_qkv_proj) ||
                    !init_nf4_proj(prefix + "linear_attn.in_proj_z.weight", linear_z_proj) ||
                    !init_nf4_proj(prefix + "linear_attn.in_proj_a.weight", linear_a_proj) ||
                    !init_nf4_proj(prefix + "linear_attn.in_proj_b.weight", linear_b_proj)) {
                    return false;
                }
                std::string fused_error;
                if (!layer.linear_all_proj.InitNf4FusedRows(ctx,
                                                            linear_qkv_proj,
                                                            linear_z_proj,
                                                            linear_a_proj,
                                                            linear_b_proj,
                                                            &fused_error)) {
                    if (error_message) *error_message = fused_error;
                    return false;
                }
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_qkv.weight");
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_z.weight");
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_a.weight");
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_b.weight");

                if (!populate_host_linear_params(layer, prefix)) {
                    return false;
                }
            } else {
                if (!init_nf4_proj(prefix + "self_attn.o_proj.weight", layer.o_proj)) {
                    return false;
                }
                bnb_aux_to_erase.push_back(prefix + "self_attn.o_proj.weight");
                Projection q_proj;
                Projection k_proj;
                Projection v_proj;
                if (!init_nf4_proj(prefix + "self_attn.q_proj.weight", q_proj) ||
                    !init_nf4_proj(prefix + "self_attn.k_proj.weight", k_proj) ||
                    !init_nf4_proj(prefix + "self_attn.v_proj.weight", v_proj)) {
                    return false;
                }
                std::string fused_error;
                if (!layer.qkv_proj.InitNf4FusedRows(ctx, q_proj, k_proj, v_proj, &fused_error)) {
                    if (error_message) *error_message = fused_error;
                    return false;
                }
                weights_to_erase.push_back(prefix + "self_attn.q_proj.weight");
                weights_to_erase.push_back(prefix + "self_attn.k_proj.weight");
                weights_to_erase.push_back(prefix + "self_attn.v_proj.weight");
                layer.q_norm_weight = plus_one_norm_weight(prefix + "self_attn.q_norm.weight");
                layer.k_norm_weight = plus_one_norm_weight(prefix + "self_attn.k_norm.weight");
            }

            Projection gate_proj;
            Projection up_proj;
            if (!init_nf4_proj(prefix + "mlp.gate_proj.weight", gate_proj) ||
                !init_nf4_proj(prefix + "mlp.up_proj.weight", up_proj) ||
                !init_nf4_proj(prefix + "mlp.down_proj.weight", layer.down_proj)) {
                return false;
            }
            std::string fused_gate_up_error;
            if (!layer.gate_up_proj.InitNf4FusedRows(ctx, gate_proj, up_proj, &fused_gate_up_error)) {
                if (error_message) *error_message = fused_gate_up_error;
                return false;
            }
            auto configure_nf4_prefill = [&](Projection& p) {
                p.SetAllowAsyncDequant(true);
                p.SetDirectPrefillIo(true);
                if (q35_prefill_xmx) {
                    p.SetAllowDenseXmx(true);
                    if (embed_host_.valid() || cfg_.hidden_size >= 4096) {
                        p.SetForceDenseXmx(true);
                    }
                }
                if (compact_nf4_absmax && p.IsNf4()) {
                    const size_t before_bytes = p.AsNf4()->absmax_f32_tensor().valid()
                        ? p.AsNf4()->absmax_f32_tensor().size_bytes() : 0;
                    if (p.CompactAbsmaxToBf16(ctx) && before_bytes > 0) {
                        compact_absmax_saved_bytes += before_bytes / 2;
                    }
                }
            };
            configure_nf4_prefill(layer.linear_o_proj);
            configure_nf4_prefill(layer.linear_all_proj);
            configure_nf4_prefill(layer.linear_qkv_proj);
            configure_nf4_prefill(layer.linear_z_proj);
            configure_nf4_prefill(layer.o_proj);
            configure_nf4_prefill(layer.qkv_proj);
            configure_nf4_prefill(layer.gate_up_proj);
            configure_nf4_prefill(layer.down_proj);
            weights_to_erase.push_back(prefix + "mlp.gate_proj.weight");
            weights_to_erase.push_back(prefix + "mlp.up_proj.weight");
            bnb_aux_to_erase.push_back(prefix + "mlp.down_proj.weight");
        } else if (is_mlx_) {
            if (is_linear) {
                if (!init_mlx_proj(prefix + "linear_attn.out_proj.weight", layer.linear_o_proj)) {
                    return false;
                }
                Projection linear_qkv_proj;
                Projection linear_z_proj;
                Projection linear_a_proj;
                Projection linear_b_proj;
                if (!init_mlx_proj(prefix + "linear_attn.in_proj_qkv.weight", linear_qkv_proj) ||
                    !init_mlx_proj(prefix + "linear_attn.in_proj_z.weight", linear_z_proj) ||
                    !init_mlx_proj(prefix + "linear_attn.in_proj_a.weight", linear_a_proj) ||
                    !init_mlx_proj(prefix + "linear_attn.in_proj_b.weight", linear_b_proj)) {
                    return false;
                }
                std::string fused_error;
                if (!layer.linear_all_proj.InitMlxAffineFusedRows(ctx,
                                                                  linear_qkv_proj,
                                                                  linear_z_proj,
                                                                  linear_a_proj,
                                                                  linear_b_proj,
                                                                  &fused_error)) {
                    if (error_message) *error_message = fused_error;
                    return false;
                }
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_qkv.weight");
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_z.weight");
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_a.weight");
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_b.weight");

                if (!populate_host_linear_params(layer, prefix)) {
                    return false;
                }
            } else {
                if (!init_mlx_proj(prefix + "self_attn.o_proj.weight", layer.o_proj)) {
                    return false;
                }
                Projection q_proj;
                Projection k_proj;
                Projection v_proj;
                if (!init_mlx_proj(prefix + "self_attn.q_proj.weight", q_proj) ||
                    !init_mlx_proj(prefix + "self_attn.k_proj.weight", k_proj) ||
                    !init_mlx_proj(prefix + "self_attn.v_proj.weight", v_proj)) {
                    return false;
                }
                std::string fused_error;
                if (!layer.qkv_proj.InitMlxAffineFusedRows(ctx, q_proj, k_proj, v_proj, &fused_error)) {
                    if (error_message) *error_message = fused_error;
                    return false;
                }
                weights_to_erase.push_back(prefix + "self_attn.q_proj.weight");
                weights_to_erase.push_back(prefix + "self_attn.k_proj.weight");
                weights_to_erase.push_back(prefix + "self_attn.v_proj.weight");
                layer.q_norm_weight = plus_one_norm_weight(prefix + "self_attn.q_norm.weight");
                layer.k_norm_weight = plus_one_norm_weight(prefix + "self_attn.k_norm.weight");
            }

            Projection gate_proj;
            Projection up_proj;
            if (!init_mlx_proj(prefix + "mlp.gate_proj.weight", gate_proj) ||
                !init_mlx_proj(prefix + "mlp.up_proj.weight", up_proj) ||
                !init_mlx_proj(prefix + "mlp.down_proj.weight", layer.down_proj)) {
                return false;
            }
            std::string fused_gate_up_error;
            if (!layer.gate_up_proj.InitMlxAffineFusedRows(ctx, gate_proj, up_proj, &fused_gate_up_error)) {
                if (error_message) *error_message = fused_gate_up_error;
                return false;
            }
            weights_to_erase.push_back(prefix + "mlp.gate_proj.weight");
            weights_to_erase.push_back(prefix + "mlp.up_proj.weight");
        } else {
            if (is_linear) {
                Tensor* o_w = transpose_weight(prefix + "linear_attn.out_proj.weight");
                layer.linear_o_proj.InitBf16(ctx, *o_w, linear_kv_dim_, hidden_size_, true, bf16_prepare_gemv);

                if (use_delta_linear_) {
                    Tensor* qkv_w = transpose_weight(prefix + "linear_attn.in_proj_qkv.weight");
                    Tensor* z_w = transpose_weight(prefix + "linear_attn.in_proj_z.weight");
                    Tensor* a_w = transpose_weight(prefix + "linear_attn.in_proj_a.weight");
                    Tensor* b_w = transpose_weight(prefix + "linear_attn.in_proj_b.weight");
                    fused_weights_.push_back(fuse_cols({qkv_w, z_w, a_w, b_w}));
                    layer.linear_all_proj.InitBf16(ctx, fused_weights_.back(), hidden_size_, linear_all_dim_,
                                                   true, bf16_prepare_gemv);
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_qkv.weight");
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_z.weight");
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_a.weight");
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_b.weight");

                    if (decode_ffn_custom_enabled_) {
                        Tensor linear_all_jm = Tensor::allocate(ctx,
                                                                {(int64_t)linear_all_dim_, (int64_t)hidden_size_},
                                                                fused_weights_.back().dtype());
                        ops::transpose(ctx, fused_weights_.back(), linear_all_jm);
                        fused_weights_.push_back(std::move(linear_all_jm));
                        layer.linear_all_weight_jm = &fused_weights_.back();
                    }

                    if (!populate_host_linear_params(layer, prefix)) {
                        return false;
                    }
                } else {
                    Tensor* qkv_w = transpose_weight(prefix + "linear_attn.in_proj_qkv.weight");
                    Tensor* z_w = transpose_weight(prefix + "linear_attn.in_proj_z.weight");
                    layer.linear_qkv_proj.InitBf16(ctx, *qkv_w, hidden_size_, linear_qkv_dim_, true, bf16_prepare_gemv);
                    layer.linear_z_proj.InitBf16(ctx, *z_w, hidden_size_, linear_z_dim_, true, bf16_prepare_gemv);
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_a.weight");
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_b.weight");
                    layer.linear_norm_weight = nullptr;
                    layer.linear_A_log = nullptr;
                    layer.linear_dt_bias = nullptr;
                    layer.linear_conv1d_weight = nullptr;
                    layer.host_linear_A_negexp.clear();
                    layer.host_linear_dt_bias.clear();
                    layer.host_linear_norm.clear();
                    layer.host_linear_conv.clear();
                }

                if (decode_ffn_custom_enabled_) {
                    Tensor linear_o_jm = Tensor::allocate(ctx,
                                                          {(int64_t)hidden_size_, (int64_t)linear_kv_dim_},
                                                          o_w->dtype());
                    ops::transpose(ctx, *o_w, linear_o_jm);
                    fused_weights_.push_back(std::move(linear_o_jm));
                    layer.linear_o_weight_jm = &fused_weights_.back();
                }
            } else {
                Tensor* q_w = transpose_weight(prefix + "self_attn.q_proj.weight");
                Tensor* k_w = transpose_weight(prefix + "self_attn.k_proj.weight");
                Tensor* v_w = transpose_weight(prefix + "self_attn.v_proj.weight");
                Tensor* o_w = transpose_weight(prefix + "self_attn.o_proj.weight");
                fused_weights_.push_back(fuse_cols({q_w, k_w, v_w}));
                layer.qkv_proj.InitBf16(ctx, fused_weights_.back(), hidden_size_, full_fused_qkv_dim_,
                                        true, bf16_prepare_gemv);
                layer.o_proj.InitBf16(ctx, *o_w, full_q_dim_, hidden_size_, true, bf16_prepare_gemv);
                weights_to_erase.push_back(prefix + "self_attn.q_proj.weight");
                weights_to_erase.push_back(prefix + "self_attn.k_proj.weight");
                weights_to_erase.push_back(prefix + "self_attn.v_proj.weight");
                if (decode_ffn_custom_enabled_) {
                    Tensor qkv_jm = Tensor::allocate(ctx,
                                                     {(int64_t)full_fused_qkv_dim_, (int64_t)hidden_size_},
                                                     fused_weights_.back().dtype());
                    ops::transpose(ctx, fused_weights_.back(), qkv_jm);
                    fused_weights_.push_back(std::move(qkv_jm));
                    layer.qkv_weight_jm = &fused_weights_.back();

                    Tensor o_jm = Tensor::allocate(ctx,
                                                   {(int64_t)hidden_size_, (int64_t)full_q_dim_},
                                                   o_w->dtype());
                    ops::transpose(ctx, *o_w, o_jm);
                    fused_weights_.push_back(std::move(o_jm));
                    layer.o_weight_jm = &fused_weights_.back();
                }
                layer.q_norm_weight = plus_one_norm_weight(prefix + "self_attn.q_norm.weight");
                layer.k_norm_weight = plus_one_norm_weight(prefix + "self_attn.k_norm.weight");
            }

            Tensor* gate_w = transpose_weight(prefix + "mlp.gate_proj.weight");
            Tensor* up_w = transpose_weight(prefix + "mlp.up_proj.weight");
            Tensor* down_w = transpose_weight(prefix + "mlp.down_proj.weight");
            fused_weights_.push_back(fuse_cols({gate_w, up_w}));
            Tensor* gate_up_w = &fused_weights_.back();
            layer.gate_up_proj.InitBf16(ctx, *gate_up_w, hidden_size_, 2 * ff_dim_, true, bf16_prepare_gemv);
            layer.down_proj.InitBf16(ctx, *down_w, ff_dim_, hidden_size_, true, bf16_prepare_gemv);
            weights_to_erase.push_back(prefix + "mlp.gate_proj.weight");
            weights_to_erase.push_back(prefix + "mlp.up_proj.weight");

            if (decode_ffn_custom_enabled_) {
                Tensor gate_up_jm = Tensor::allocate(ctx,
                                                     {(int64_t)(2 * ff_dim_), (int64_t)hidden_size_},
                                                     gate_up_w->dtype());
                ops::transpose(ctx, *gate_up_w, gate_up_jm);
                fused_weights_.push_back(std::move(gate_up_jm));
                layer.gate_up_weight_jm = &fused_weights_.back();

                Tensor down_jm = Tensor::allocate(ctx,
                                                  {(int64_t)hidden_size_, (int64_t)ff_dim_},
                                                  down_w->dtype());
                ops::transpose(ctx, *down_w, down_jm);
                fused_weights_.push_back(std::move(down_jm));
                layer.down_weight_jm = &fused_weights_.back();
            }
        }

        if (!weights_to_erase.empty() || !bnb_aux_to_erase.empty()) {
            ctx.synchronize();
            for (const auto& name : weights_to_erase) {
                if (is_nf4_) erase_bnb_weight(name);
                else if (is_mlx_) erase_mlx_weight(name);
                else erase_language_weight(name);
            }
            for (const auto& name : bnb_aux_to_erase) {
                erase_bnb_aux_only(name);
            }
        }
    }

    if (compact_absmax_saved_bytes > 0) {
        AILA_LOG_INFO("[Qwen3.5] Compacted NF4 absmax scales to BF16 (%.1f MB VRAM saved)",
                      static_cast<double>(compact_absmax_saved_bytes) / (1024.0 * 1024.0));
    }

    final_norm_weight_ = plus_one_norm_weight(lang_prefix + "norm.weight");

    bool lm_head_loaded = false;
    const std::string mlx_lm_head_name =
        has_any_weight("language_model.lm_head.weight") ? "language_model.lm_head.weight" : "lm_head.weight";
    const std::string mlx_lm_head_scales =
        has_any_weight("language_model.lm_head.scales") ? "language_model.lm_head.scales" : "lm_head.scales";
    if (is_mlx_ && has_any_weight(mlx_lm_head_name) && has_any_weight(mlx_lm_head_scales)) {
        MlxAffineWeightRef lm_ref;
        std::string local_error;
        if (!LoadMlxAffineWeightRef(ctx, weights, mlx_lm_head_name, lm_ref,
                                    spec.quantization.bits, spec.quantization.group_size,
                                    &local_error) ||
            !lm_head_mlx_.init(ctx, lm_ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        lm_head_loaded = true;
        AILA_LOG_INFO("[Qwen3.5] lm_head loaded (standalone mlx_%dbit)", lm_head_mlx_.bits());
    } else if (is_mlx_ && embed_mlx_.valid() && cfg_.tie_word_embeddings) {
        MlxAffineWeightRef lm_ref;
        std::string local_error;
        if (!LoadMlxAffineWeightRef(ctx, weights, embed_name, lm_ref,
                                    spec.quantization.bits, spec.quantization.group_size,
                                    &local_error) ||
            !lm_head_mlx_.init(ctx, lm_ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        lm_head_loaded = true;
        AILA_LOG_INFO("[Qwen3.5] lm_head (tied, zero-copy mlx_%dbit)", lm_head_mlx_.bits());
    }
    const bool has_standalone_lm_head =
        !lm_head_loaded && (weights.has("lm_head.weight") || weights.has_host("lm_head.weight"));
    const bool lm_head_is_nf4 =
        weights.has("lm_head.weight.quant_state.bitsandbytes__nf4") ||
        weights.has_host("lm_head.weight.quant_state.bitsandbytes__nf4") ||
        (weights.has("lm_head.weight") && weights.get("lm_head.weight").dtype() == aila::DType::u8) ||
        (weights.has_host("lm_head.weight") && weights.host_view("lm_head.weight").dtype == DT_U8);
    if (has_standalone_lm_head && (!is_nf4_ || !lm_head_is_nf4)) {
        bool want_q8_head = large_hybrid_model;
        aila::env::read_flag_if_present("AILA_Q35_LM_HEAD_Q8", &want_q8_head);
        const bool can_q8_head =
            want_q8_head && ops::bf16_q8_head_supported(ctx, hidden_size_, cfg_.vocab_size);
        const HostTensorView lm_host =
            weights.has_host("lm_head.weight") ? weights.host_view("lm_head.weight") : HostTensorView{};
        if (can_q8_head &&
            ((lm_host.valid() && lm_host.dtype == DT_BF16 && lm_host.shape.size() == 2 &&
              lm_host.shape[0] == cfg_.vocab_size && lm_host.shape[1] == hidden_size_) ||
             (weights.has("lm_head.weight") &&
              weights.get("lm_head.weight").dtype() == aila::DType::bf16 &&
              weights.get("lm_head.weight").ndim() == 2 &&
              weights.get("lm_head.weight").shape(0) == cfg_.vocab_size &&
              weights.get("lm_head.weight").shape(1) == hidden_size_))) {
            lm_head_q8_weight_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_}, aila::DType::s8);
            lm_head_q8_scale_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_ / 64}, aila::DType::f32);
            if (!weights.has("lm_head.weight") && lm_host.valid()) {
                // Stream-quantize in 4096-row chunks (~40 MB staging) to avoid a 2.4 GB BF16 peak.
                constexpr int kChunkRows = 4096;
                const int stage_rows = std::min(kChunkRows, cfg_.vocab_size);
                Tensor stage_bf16 = Tensor::allocate(ctx, {stage_rows, hidden_size_}, aila::DType::bf16);
                const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
                const int scales_per_row = hidden_size_ / 64;
                for (int row0 = 0; row0 < cfg_.vocab_size; row0 += stage_rows) {
                    const int rows = std::min(stage_rows, cfg_.vocab_size - row0);
                    ctx.memcpy_h2d(stage_bf16.data(),
                                   lm_host.ptr + static_cast<size_t>(row0) * row_bytes,
                                   static_cast<size_t>(rows) * row_bytes);
                    Tensor raw_slice = Tensor::view(ctx, stage_bf16.data(), {rows, hidden_size_}, aila::DType::bf16);
                    Tensor q8_slice = Tensor::view(
                        ctx,
                        lm_head_q8_weight_.data_as<int8_t>() + static_cast<size_t>(row0) * static_cast<size_t>(hidden_size_),
                        {rows, hidden_size_}, aila::DType::s8);
                    Tensor sc_slice = Tensor::view(
                        ctx,
                        lm_head_q8_scale_.data_as<float>() + static_cast<size_t>(row0) * static_cast<size_t>(scales_per_row),
                        {rows, scales_per_row}, aila::DType::f32);
                    ops::quantize_bf16_weights_q8_64(ctx, raw_slice, q8_slice, sc_slice);
                    ctx.synchronize();
                }
            } else {
                Tensor& raw_lm = weights.get("lm_head.weight");
                ops::quantize_bf16_weights_q8_64(ctx, raw_lm, lm_head_q8_weight_, lm_head_q8_scale_);
                ctx.synchronize();
                weights.erase("lm_head.weight");
            }
            lm_head_q8_enabled_ = true;
            lm_head_loaded = true;
            const double raw_mb = static_cast<double>(size_t(cfg_.vocab_size) * size_t(hidden_size_) * sizeof(bf16)) / (1024.0 * 1024.0);
            const double q8_mb = static_cast<double>(lm_head_q8_weight_.size_bytes() + lm_head_q8_scale_.size_bytes()) / (1024.0 * 1024.0);
            AILA_LOG_INFO("[Qwen3.5] lm_head loaded (standalone Q8 block64: %.1f MB vs %.1f MB BF16)",
                          q8_mb, raw_mb);
        } else {
            // Keep raw [vocab, hidden] row-major layout directly (preprocessed=false) so Linear uses
            // Aurex gemv_bf16 / gemm_bf16_nt without allocating a duplicate 2.4 GB transpose copy.
            Tensor& raw_lm = ensure_weight("lm_head.weight");
            lm_head_.init(ctx, raw_lm, hidden_size_, cfg_.vocab_size, /*preprocessed=*/false, /*prepare_gemv=*/false);
            lm_head_loaded = true;
            AILA_LOG_INFO("[Qwen3.5] lm_head loaded (standalone%s direct row-major)", is_nf4_ ? " dense" : "");
        }
    } else if (!lm_head_loaded && (!is_nf4_ || cfg_.tie_word_embeddings)) {
        if (!embed_weight_) {
            embed_weight_ = &ensure_weight(embed_name);
        }
        bool tied_lm_head_ready = false;
        bool prefer_preprocessed_tied_lm_head = is_exact_q35_0p8b_spec && !force_direct_tied_lm_head;
        if (prefer_preprocessed_tied_lm_head) {
            try {
                Tensor& src = *embed_weight_;
                Tensor dst = Tensor::allocate(ctx, {src.shape(1), src.shape(0)}, src.dtype());
                ops::transpose(ctx, src, dst);
                ctx.synchronize();
                weights.put("model.language_model.lm_head.weight_preprocessed", std::move(dst));
                lm_head_.init(ctx, weights.get("model.language_model.lm_head.weight_preprocessed"),
                              hidden_size_, cfg_.vocab_size, true);
                tied_lm_head_ready = true;
                lm_head_loaded = true;
                AILA_LOG_INFO("[Qwen3.5] lm_head (tied, preprocessed copy)");
            } catch (const aila::memory::AllocationLimitExceeded&) {
                throw;
            } catch (const sycl::exception&) {
                throw;
            } catch (const std::exception& e) {
                AILA_LOG_WARN("[Qwen3.5] Failed to preprocess tied lm_head, falling back to direct embed weight: %s",
                              e.what());
            }
        }
        if (!tied_lm_head_ready) {
            lm_head_.init(ctx, *embed_weight_, hidden_size_, cfg_.vocab_size, false);
            lm_head_loaded = true;
            if (force_direct_tied_lm_head) {
                AILA_LOG_INFO("[Qwen3.5] lm_head (tied, direct embed weight forced via AILA_Q35_DIRECT_TIED_LM_HEAD=1)");
            } else if (prefer_preprocessed_tied_lm_head) {
                AILA_LOG_INFO("[Qwen3.5] lm_head (tied, direct embed weight fallback)");
            } else {
                AILA_LOG_INFO("[Qwen3.5] lm_head (tied, direct embed weight for hybrid spec)");
            }
        }
    }
    if (!lm_head_loaded) {
        // tie_word_embeddings=false with quantized lm_head — dequantize on GPU
        upload_bnb_weight("lm_head.weight");
        Bnb4BitWeightRef lm_ref;
        if (!LoadBnb4BitWeightRef(ctx, weights, "lm_head.weight", lm_ref, nullptr)) {
            throw std::runtime_error("Qwen3.5 BNB: tie_word_embeddings=false but failed to load lm_head.weight ref");
        }
        int64_t lm_in = lm_ref.logical_in_features();
        int64_t lm_out = lm_ref.logical_out_features();
        int lm_blocksize = lm_ref.quant_state.blocksize;

        Tensor lm_bf16 = Tensor::allocate(ctx, {lm_in, lm_out}, aila::DType::bf16);
        aurex::dequant_nf4_bf16(
            ctx.aurex(),
            static_cast<const uint8_t*>(lm_ref.packed_weight->data()),
            lm_ref.absmax->data(),
            aurex::DType::F32,
            static_cast<bf16*>(lm_bf16.data()),
            /*row_offset=*/0,
            static_cast<int>(lm_out),
            static_cast<int>(lm_in),
            lm_blocksize,
            /*transpose_out=*/true,
            static_cast<const float*>(lm_ref.quant_map->data()));
        ctx.synchronize();

        weights.put("model.language_model.lm_head.weight_dequantized", std::move(lm_bf16));
        lm_head_.init(ctx, weights.get("model.language_model.lm_head.weight_dequantized"),
                      hidden_size_, cfg_.vocab_size, true);
        AILA_LOG_INFO("[Qwen3.5] lm_head loaded (standalone, dequantized from NF4)");
    }

    ctx.synchronize();

    runtime_seq_capacity_ = 0;
    prefill_scores_capacity_ = 0;
    incr_prefill_seq_cap_ = 0;
    incr_prefill_total_cap_ = 0;
    clear_embedding_overrides();
    ensure_runtime_buffers(ctx, 1);
    buf_.logits = Tensor::allocate(ctx, {1, (int64_t)cfg_.vocab_size});
    buf_.decode_scores = Tensor::allocate(
        ctx, {(int64_t)max_attn_heads_, (int64_t)max_seq_len_},
        aila::DType::f32);
    if (full_head_dim_ == 256) {
        constexpr int kDecodeExactTile = 128;
        constexpr int kDecodeExactPartialStride = 272;
        const int max_tiles = (max_seq_len_ + kDecodeExactTile - 1) / kDecodeExactTile;
        // Per-sequence block so the multi-row exact merge can run one launch for
        // up to four independent decode rows.
        buf_.decode_attn_partials = Tensor::allocate(
            ctx,
            {4, (int64_t)max_attn_heads_, (int64_t)max_tiles,
             (int64_t)kDecodeExactPartialStride},
            aila::DType::f32);
    }

    const char* tag = is_mlx_ ? "[Qwen3.5 MLX]" : (is_nf4_ ? "[Qwen3.5 BnB4]" : "[Qwen3.5]");
    AILA_LOG_INFO("%s Hybrid backend loaded: storage=%s layers=%d hidden=%d vocab=%d",
                  tag, is_mlx_ ? "mlx_affine" : (is_nf4_ ? "nf4" : "bf16"),
                  cfg_.num_hidden_layers, hidden_size_, cfg_.vocab_size);
    AILA_LOG_INFO("%s Full attention: q_heads=%d kv_heads=%d head_dim=%d",
                  tag, full_q_heads_, full_kv_heads_, full_head_dim_);
    AILA_LOG_INFO("%s Linear attention: q_heads=%d kv_heads=%d key_dim=%d value_dim=%d conv_kernel=%d exact_0p8b=%d",
                  tag, linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
                  linear_conv_kernel_dim_, is_exact_q35_0p8b_spec ? 1 : 0);
    AILA_LOG_INFO("%s Linear fast path: eligible=%d gqa_group=%d head_dims_match=%d key_dim=%d value_dim=%d kernel=%d conv_rows=%d experimental_gqa=%d default_grouped=%d force_host=%d",
                  tag,
                  linear_fastpath_eligible ? 1 : 0,
                  linear_gqa_group_size,
                  (linear_head_dim_ == cfg_.linear_value_head_dim) ? 1 : 0,
                  linear_head_dim_,
                  cfg_.linear_value_head_dim,
                  linear_conv_kernel_dim_,
                  linear_conv_rows,
                  experimental_gqa_fastpath ? 1 : 0,
                  default_grouped_linear_fastpath ? 1 : 0,
                  force_host_grouped_linear ? 1 : 0);
    if (linear_kv_heads_ > linear_q_heads_) {
        const char* grouped_backend = "host-reference";
        if (use_grouped_linear_gpu_default) {
            grouped_backend = "gpu-fastpath-default";
        } else if (use_grouped_linear_gpu_experimental) {
            grouped_backend = "gpu-experimental";
        }
        AILA_LOG_INFO("%s Grouped linear delta backend: %s", tag, grouped_backend);
        if (force_host_grouped_linear) {
            AILA_LOG_INFO("%s Grouped linear host fallback forced by AILA_Q35_FORCE_HOST_GROUPED_LINEAR=1", tag);
        } else if (!default_grouped_linear_fastpath) {
            AILA_LOG_INFO("%s Set AILA_Q35_EXPERIMENTAL_GROUPED_LINEAR_GPU=1 to try the generic grouped GPU path", tag);
        }
    }
    if (!is_nf4_) {
        AILA_LOG_INFO("[Qwen3.5] Decode FFN custom path: enabled=%d (hidden=%d ff=%d)",
                      decode_ffn_custom_enabled_ ? 1 : 0,
                      hidden_size_,
                      ff_dim_);
        const char* linear_mode = use_delta_linear_
            ? "delta-prefill-gpu-iter/decode-gpu-ring"
            : "legacy-attn";
        AILA_LOG_INFO("[Qwen3.5] Linear mode: %s", linear_mode);
        if (linear_kv_heads_ > linear_q_heads_) {
            AILA_LOG_INFO("[Qwen3.5] Legacy linear-attn fallback is unsupported for grouped linear heads unless AILA_Q35_ALLOW_UNSUPPORTED_LEGACY_LINEAR=1 is set");
        } else {
            AILA_LOG_INFO("[Qwen3.5] Set AILA_Q35_LINEAR_DELTA=0 to force legacy-attn fallback");
        }
    }
    AILA_LOG_INFO("%s KV Cache config: quantized=%s", tag, legacyQuantizedKv_ ? "true" : "false");
    BuildDecoderPlan();
    full_layer_indices_.clear();
    for (int idx = 0; idx < static_cast<int>(decoderPlan_->layers.size()); ++idx) {
        if (decoderPlan_->layers[static_cast<size_t>(idx)].kind == LayerKind::FullAttention) {
            full_layer_indices_.push_back(idx);
        }
    }

    // Decide whether to offload full-attention KV caches to pinned host memory
    // with 2-slot double-buffered async prefetch over a dedicated copy queue.
    kv_offload_enabled_ = false;
    if (!legacyQuantizedKv_ && full_layer_indices_.size() > 2) {
        bool explicit_kv_offload = false;
        if (aila::env::read_flag_if_present("AILA_Q35_KV_OFFLOAD", &explicit_kv_offload)) {
            kv_offload_enabled_ = explicit_kv_offload;
        } else {
            const auto gpu_res = aila::memory::qwen35_session_memory(cfg_, max_seq_len_, 0, false);
            const auto offload_res = aila::memory::qwen35_session_memory(cfg_, max_seq_len_, 0, true);
            const size_t full_kv_bytes = gpu_res.deviceBytes > offload_res.deviceBytes
                ? (gpu_res.deviceBytes - offload_res.deviceBytes) : 0;
            const size_t stage_bytes = size_t(2) * size_t(2) * static_cast<size_t>(full_kv_heads_) *
                static_cast<size_t>(max_seq_len_) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
            size_t avail_vram = 0;
            const auto dxgi = aila::QueryDxgiLocalVram();
            if (dxgi.valid) {
                avail_vram = static_cast<size_t>(dxgi.availableBytes);
            }
            size_t sycl_total = ctx.queue().get_device().get_info<sycl::info::device::global_mem_size>();
            if (ctx.device_allocation_limit() > 0) {
                sycl_total = std::min(sycl_total, ctx.device_allocation_limit());
            }
            const size_t sycl_used = ctx.current_allocated_bytes();
            const size_t sycl_avail = sycl_total > sycl_used ? (sycl_total - sycl_used) : 0;
            if (avail_vram == 0 || (sycl_avail > 0 && sycl_avail < avail_vram)) {
                avail_vram = sycl_avail;
            }
            const size_t reserve_mb = static_cast<size_t>(
                aila::config::ResolveVramReserveMb(1400, "AILA_Q35_VRAM_RESERVE_MB"));
            const size_t runtime_scratch_est = large_hybrid_model ? (320ULL << 20) : (128ULL << 20);
            const size_t needed_for_gpu_kv =
                gpu_res.deviceBytes + runtime_scratch_est + (reserve_mb << 20);
            if (full_kv_bytes > stage_bytes && needed_for_gpu_kv > avail_vram) {
                kv_offload_enabled_ = true;
            }
        }
        if (kv_offload_enabled_) {
            kv_copy_queue_ = std::make_shared<sycl::queue>(
                ctx.queue().get_context(),
                ctx.queue().get_device(),
                sycl::property_list{sycl::property::queue::in_order()});
            for (int s = 0; s < 2; ++s) {
                kv_stage_[s].k = Tensor::allocate(
                    ctx, {static_cast<int64_t>(full_kv_heads_),
                          static_cast<int64_t>(max_seq_len_),
                          static_cast<int64_t>(full_head_dim_)},
                    aila::DType::bf16);
                kv_stage_[s].v = Tensor::allocate(
                    ctx, {static_cast<int64_t>(full_kv_heads_),
                          static_cast<int64_t>(max_seq_len_),
                          static_cast<int64_t>(full_head_dim_)},
                    aila::DType::bf16);
                kv_stage_[s].prefetch_done = sycl::event{};
                kv_stage_[s].compute_done = sycl::event{};
                kv_stage_[s].writeback_done = sycl::event{};
            }
            const double stage_mb = static_cast<double>(
                kv_stage_[0].k.size_bytes() * 4) / (1024.0 * 1024.0);
            const double full_mb = static_cast<double>(
                full_layer_indices_.size() * kv_stage_[0].k.size_bytes() * 2) / (1024.0 * 1024.0);
            AILA_LOG_INFO("%s Host KV Offload: enabled=1 full_layers=%zu max_seq=%d stage_vram_mb=%.1f host_kv_per_session_mb=%.1f",
                          tag, full_layer_indices_.size(), max_seq_len_, stage_mb, full_mb);
        }
    }
    for (auto& layer : layers_) {
        layer.qkv_proj.ApplyPolicy(policy_);
        layer.o_proj.ApplyPolicy(policy_);
        layer.linear_qkv_proj.ApplyPolicy(policy_);
        layer.linear_z_proj.ApplyPolicy(policy_);
        layer.linear_o_proj.ApplyPolicy(policy_);
        layer.linear_all_proj.ApplyPolicy(policy_);
        layer.gate_up_proj.ApplyPolicy(policy_);
        layer.down_proj.ApplyPolicy(policy_);
    }
    lm_head_.set_enable_bf16_gemv(policy_.bf16_gemv);
    {
        aila::memory::BatchSlotManager::Config slotCfg{};
        slotCfg.max_batch_size = static_cast<int>(aila::memory::kMaxBatchDecodeRows);
        slotCfg.max_slots = 256;
        slotCfg.vocab_size = cfg_.vocab_size;
        slotCfg.conv_ring_size = std::max(0, linear_conv_kernel_dim_ - 1);
        std::vector<aila::memory::KvLayerSpec> specs;
        if (decoderPlan_) {
            specs.reserve(decoderPlan_->layers.size());
            for (const auto& plan : decoderPlan_->layers) {
                aila::memory::KvLayerSpec ls{};
                if (plan.kind == LayerKind::FullAttention) {
                    ls.kind = aila::memory::KvLayerKind::FullAttention;
                    ls.kv_cap = max_seq_len_;
                } else {
                    ls.kind = aila::memory::KvLayerKind::RecurrentLinear;
                    ls.conv_ring_size = std::max(0, linear_conv_kernel_dim_ - 1);
                }
                specs.push_back(ls);
            }
        }
        slotCfg.layout = aila::memory::KvSlotLayout(std::move(specs));
        slotManager_ = std::make_shared<aila::memory::BatchSlotManager>(std::move(slotCfg));
    }
    sessionOwner_ = std::make_shared<const SessionOwner>();
    return true;
}

void Qwen35HybridBackend::SetExecutionPolicy(const aila::ExecutionPolicy& policy) {
    // Guard P1-3: flipping q35_force_host_grouped_linear after live sessions have
    // started accumulating DeltaNet conv ring state would mix host/GPU ring layouts.
    if (policy_.q35_force_host_grouped_linear != policy.q35_force_host_grouped_linear &&
        (explicitSessionsCreated_ || (defaultSession_ && defaultSession_->CurrentLength() > 0))) {
        AILA_LOG_WARN("[Qwen3.5] Ignoring runtime change to q35_force_host_grouped_linear while sessions are active");
    }
    const bool preserve_force_host =
        (explicitSessionsCreated_ || (defaultSession_ && defaultSession_->CurrentLength() > 0));
    const bool prev_force_host = policy_.q35_force_host_grouped_linear;
    policy_ = policy;
    if (preserve_force_host) {
        policy_.q35_force_host_grouped_linear = prev_force_host;
    }
    has_explicit_policy_ = true;
    legacyQuantizedKv_ = policy_.kv_quant;
    for (auto& layer : layers_) {
        layer.qkv_proj.ApplyPolicy(policy_);
        layer.o_proj.ApplyPolicy(policy_);
        layer.linear_qkv_proj.ApplyPolicy(policy_);
        layer.linear_z_proj.ApplyPolicy(policy_);
        layer.linear_o_proj.ApplyPolicy(policy_);
        layer.linear_all_proj.ApplyPolicy(policy_);
        layer.gate_up_proj.ApplyPolicy(policy_);
        layer.down_proj.ApplyPolicy(policy_);
    }
    lm_head_.set_enable_bf16_gemv(policy_.bf16_gemv);
    if (defaultSession_) {
        defaultSession_->InvalidateDecodeGraph();
    }
    batchDecodeGraphCache_.Clear();
}

bool Qwen35HybridBackend::CanUseDecodeGraph(const Session& session) const {
    if (!policy_.q35_decode_graph || policy_.q35_profile_decode ||
        policy_.q35_debug_layer_stats || policy_.q35_debug_layer_detail >= 0 ||
        policy_.q35_debug_linear_compare || policy_.q35_force_host_grouped_linear) {
        return false;
    }
    if (aila::env::read_int("AILA_ATTN_DECODE_WINDOW", 0) > 0) {
        return false;
    }
    if (!decoderPlan_ || !use_delta_linear_ || !cfg_.attn_output_gate || legacyQuantizedKv_) {
        return false;
    }
    if (kv_offload_enabled_) {
#if defined(AILA_HAS_LEVEL_ZERO)
        if (full_layer_indices_.empty() ||
            !kv_stage_[0].k.valid() || !kv_stage_[0].v.valid() ||
            !kv_stage_[1].k.valid() || !kv_stage_[1].v.valid()) {
            return false;
        }
#else
        return false;
#endif
    }
    const bool has_embed = embed_host_.valid() || embed_mlx_.valid() ||
        (embed_weight_ && embed_weight_->valid() && embed_weight_->dtype() == aila::DType::bf16);
    if (!has_embed || !final_norm_weight_ || !final_norm_weight_->valid() || layers_.empty()) {
        return false;
    }
    if (!session.embeddingOverridePositions_.empty() ||
        session.mropePosT_.valid() || session.mropePosH_.valid() || session.mropePosW_.valid() ||
        session.mropeTextPositionDelta_ != 0) {
        return false;
    }
    if (linear_head_dim_ != 128 || cfg_.linear_value_head_dim != 128 ||
        linear_conv_kernel_dim_ != 4 || linear_q_heads_ <= 0 || linear_kv_heads_ <= 0 ||
        (linear_kv_heads_ % linear_q_heads_) != 0) {
        return false;
    }
    if (full_head_dim_ <= 0 || (full_head_dim_ % 2) != 0 ||
        full_q_heads_ <= 0 || full_kv_heads_ <= 0 || (full_q_heads_ % full_kv_heads_) != 0) {
        return false;
    }
    // LM head must have MLX affine weights, standalone Q8 block64 weights, or a valid
    // [vocab_size, hidden_size] ColMajorNT BF16 GEMV weight.
    const bool lm_has_gemv = lm_head_mlx_.valid()
        ? lm_head_mlx_.supports_decode_graph()
        : lm_head_.has_lora()
        ? false
        : lm_head_q8_enabled_
        ? (lm_head_q8_weight_.valid() && lm_head_q8_scale_.valid() && (hidden_size_ % 64 == 0))
        : (lm_head_.enable_bf16_gemv() && (hidden_size_ % 8 == 0) &&
           (lm_head_.gemv_weight().valid() ||
            (!lm_head_.preprocessed() && lm_head_.weight() && lm_head_.weight()->valid() &&
             lm_head_.weight()->dtype() == aila::DType::bf16 &&
             lm_head_.weight()->shape(0) == cfg_.vocab_size &&
             lm_head_.weight()->shape(1) == hidden_size_)));
    if (!lm_has_gemv) return false;

    const bool use_jm = use_decode_jm_custom_path(1);
    auto proj_ok = [&](const Projection& proj, const Tensor* jm_weight) -> bool {
        if (!proj.Valid() || proj.HasLora()) return false;
        if (proj.IsBf16()) {
            if (use_jm && jm_weight && jm_weight->valid()) return true;
            const Linear* lin = proj.AsBf16();
            if (!lin || !lin->enable_bf16_gemv()) return false;
            return lin->gemv_weight().valid() ||
                   (!lin->preprocessed() && lin->weight() && lin->weight()->valid());
        }
        if (proj.IsNf4()) {
            const Bnb4BitLinear* nf4 = proj.AsNf4();
            return nf4 && nf4->supports_decode_graph() &&
                   nf4->packed_weight_tensor() && nf4->packed_weight_tensor()->valid() &&
                   nf4->has_valid_absmax() &&
                   nf4->quant_map_tensor() && nf4->quant_map_tensor()->valid() &&
                   nf4->blocksize() > 0;
        }
        if (proj.IsMlxAffine()) {
            const MlxAffineLinear* mlx = proj.AsMlxAffine();
            return mlx && mlx->supports_decode_graph();
        }
        return false;
    };

    for (const auto& plan : decoderPlan_->layers) {
        if (plan.kind == LayerKind::LegacyLinearAttention) return false;
        const auto& layer = *plan.layer;
        const auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
        if (!layer.input_ln_weight || !layer.post_attn_ln_weight) return false;
        if (!proj_ok(layer.gate_up_proj, layer.gate_up_weight_jm) ||
            !proj_ok(layer.down_proj, layer.down_weight_jm)) {
            return false;
        }
        if (plan.kind == LayerKind::DeltaNet) {
            if (!cache.linear_state.valid() || !cache.linear_conv_state.valid() ||
                !layer.linear_conv1d_weight || !layer.linear_norm_weight ||
                !layer.linear_A_log || !layer.linear_dt_bias ||
                !proj_ok(layer.linear_all_proj, layer.linear_all_weight_jm) ||
                !proj_ok(layer.linear_o_proj, layer.linear_o_weight_jm)) {
                return false;
            }
        } else {
            const bool kv_ok = (kv_offload_enabled_ && cache.kv_on_host)
                ? (cache.host_k_pinned != nullptr && cache.host_v_pinned != nullptr)
                : (cache.k.valid() && cache.v.valid() &&
                   cache.k.dtype() == aila::DType::bf16 && cache.v.dtype() == aila::DType::bf16);
            if (!kv_ok ||
                !layer.q_norm_weight || !layer.k_norm_weight ||
                !proj_ok(layer.qkv_proj, layer.qkv_weight_jm) ||
                !proj_ok(layer.o_proj, layer.o_weight_jm)) {
                return false;
            }
        }
    }
    return true;
}

bool Qwen35HybridBackend::PrepareDecodeGraph(Context& ctx, Session& session) {
    return CanUseDecodeGraph(session) && EnsureDecodeGraph(ctx, session);
}

bool Qwen35HybridBackend::EnsureDecodeGraph(Context& ctx, Session& session) {
    if (!buf_.decode_logits.valid()) {
        buf_.decode_logits = Tensor::allocate(ctx, {1, (int64_t)cfg_.vocab_size});
    }
    auto aurex_ctx = ctx.aurex_shared();
    if (session.decodeGraph_ &&
        session.graphAurexCtx_.get() == aurex_ctx.get() &&
        session.graphLogitsPtr_ == buf_.decode_logits.data()) {
        return true;
    }
    if (session.decodeGraph_) {
        session.InvalidateDecodeGraph();
    }

#if defined(AILA_HAS_LEVEL_ZERO)
    const bool use_kv_offload = kv_offload_enabled_;
    if (use_kv_offload &&
        (!aurex_ctx->device_info().has_dedicated_copy_engine ||
         aurex_ctx->ze_copy_imm_list() == nullptr ||
         full_layer_indices_.empty())) {
        return false;
    }
#else
    if (kv_offload_enabled_) return false;
#endif

    try {
        const size_t max_inter = static_cast<size_t>(
            std::max({2 * ff_dim_, full_fused_qkv_dim_, linear_all_dim_, hidden_size_, max_attn_dim_}));
        const int H = hidden_size_;
        const size_t est_bytes = std::max<size_t>(
            512 * 1024,
            static_cast<size_t>(10) * (max_inter * sizeof(bf16) + 256) +
            static_cast<size_t>(H) * sizeof(bf16) + 4096);
        const size_t header_bytes = (sizeof(Session::DecodeGraphHostBlock) + 63u) & ~size_t(63u);
        const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
        const size_t host_bytes = header_bytes + (embed_host_.valid() ? row_bytes : 0u);
        auto ws = aila::aurex_bridge::DecodeGraphWorkspace::Acquire(
            ctx, buf_.decode_graph_workspace, aurex_ctx, est_bytes, host_bytes);
        auto* arena = ws->arena.get();
        auto* token_id_dev = embed_host_.valid()
            ? nullptr
            : static_cast<int32_t*>(arena->allocate(sizeof(int32_t), 64));
        auto* hidden_dev = embed_host_.valid()
            ? static_cast<bf16*>(arena->allocate(static_cast<size_t>(H) * sizeof(bf16), 64))
            : nullptr;

        aurex::GraphBuilder gb(*aurex_ctx, *arena);
        const int cap = session.Capacity();
        const bool use_jm = use_decode_jm_custom_path(1);

        int full_rotary_dim = std::max(2, (int)std::floor(full_head_dim_ * cfg_.rope.partial_rotary_factor));
        full_rotary_dim = std::min(full_head_dim_, full_rotary_dim);
        if (full_rotary_dim & 1) --full_rotary_dim;
        if (full_rotary_dim <= 0) full_rotary_dim = std::min(2, full_head_dim_);

        auto tInitNorm = gb.bind_external(
            aurex::TensorView::make_1d(decoderPlan_->initialNormWeight->data(), H, aurex::DType::BF16));

        auto bf16_gemv_weight_ptr = [&](const Projection& proj, const Tensor* jm_weight) -> void* {
            if (use_jm && jm_weight && jm_weight->valid()) {
                return const_cast<void*>(jm_weight->data());
            }
            const Linear* lin = proj.AsBf16();
            if (lin->gemv_weight().valid()) {
                return const_cast<void*>(lin->gemv_weight().data());
            }
            return const_cast<void*>(lin->weight()->data());
        };

        auto record_proj = [&](const Projection& proj, const Tensor* jm_weight, aurex::TensorId x) -> aurex::TensorId {
            if (proj.IsBf16()) {
                auto tW = gb.bind_external(aurex::TensorView::make_2d(
                    bf16_gemv_weight_ptr(proj, jm_weight),
                    proj.OutFeatures(), proj.InFeatures(), aurex::DType::BF16, aurex::BLayout::ColMajorNT));
                return gb.gemv_bf16(tW, x);
            }
            if (proj.IsMlxAffine()) {
                const MlxAffineLinear* mlx = proj.AsMlxAffine();
                auto tW = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->packed_weight_tensor())));
                auto tS = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->scales_tensor())));
                auto tB = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->biases_tensor())));
                return gb.gemv_mlx_affine_bf16(tW, tS, tB, x, mlx->bits(), mlx->group_size());
            }
            const Bnb4BitLinear* nf4 = proj.AsNf4();
            const int bs = nf4->blocksize();
            auto tWp = gb.bind_external(aurex::TensorView::make_2d(
                const_cast<void*>(nf4->packed_weight_tensor()->data()),
                proj.OutFeatures(), proj.InFeatures() / 2, aurex::DType::U8));
            auto tAbs = gb.bind_external(aurex::TensorView::make_2d(
                const_cast<void*>(nf4->active_absmax_data()),
                proj.OutFeatures(), proj.InFeatures() / bs,
                nf4->has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32));
            aurex::TensorId tQmap{};
            if (!nf4->is_standard_nf4_qmap()) {
                tQmap = gb.bind_external(aurex::TensorView::make_1d(
                    const_cast<void*>(nf4->quant_map_tensor()->data()), 16, aurex::DType::F32));
            }
            return gb.gemv_nf4_bf16(tWp, tAbs, x, bs, tQmap);
        };

        auto* host_block = ws->host_block->as<Session::DecodeGraphHostBlock>();
        bf16* host_hidden = nullptr;
        new (host_block) Session::DecodeGraphHostBlock{};
        if (embed_host_.valid()) {
            host_hidden = reinterpret_cast<bf16*>(
                reinterpret_cast<uint8_t*>(host_block) + header_bytes);
        }

        aurex::TensorId tHidden;
        if (embed_host_.valid()) {
            tHidden = gb.bind_external(
                aurex::TensorView::make_2d(hidden_dev, 1, H, aurex::DType::BF16));
        } else if (embed_mlx_.valid()) {
            auto tTokenId = gb.bind_external(
                aurex::TensorView::make_1d(token_id_dev, 1, aurex::DType::I32));
            auto tEW = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                *const_cast<Tensor*>(embed_mlx_.packed_weight_tensor())));
            auto tES = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                *const_cast<Tensor*>(embed_mlx_.scales_tensor())));
            auto tEB = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                *const_cast<Tensor*>(embed_mlx_.biases_tensor())));
            tHidden = gb.embedding_lookup_mlx_affine_bf16(
                tEW, tES, tEB, tTokenId, embed_mlx_.bits(), embed_mlx_.group_size());
        } else {
            auto tTokenId = gb.bind_external(
                aurex::TensorView::make_1d(token_id_dev, 1, aurex::DType::I32));
            auto tEmbed = gb.bind_external(
                aurex::TensorView::make_2d(embed_weight_->data(), cfg_.vocab_size, H, aurex::DType::BF16));
            tHidden = gb.embedding_lookup_bf16(tEmbed, tTokenId);
        }
        auto tNormed = gb.rmsnorm_bf16(tHidden, tInitNorm, cfg_.rms_norm_eps);

#if defined(AILA_HAS_LEVEL_ZERO)
        ze_event_pool_handle_t kv_event_pool = nullptr;
        std::vector<ze_event_handle_t> kv_pref_done;
        std::vector<ze_event_handle_t> kv_written;
        ze_event_handle_t kv_all_wb_done = nullptr;
        struct KvEventsGuard {
            ze_event_pool_handle_t& pool;
            std::vector<ze_event_handle_t>& pref;
            std::vector<ze_event_handle_t>& written;
            ze_event_handle_t& all_wb;
            bool active = true;
            ~KvEventsGuard() {
                if (!active) return;
                if (all_wb) { (void)zeEventDestroy(all_wb); all_wb = nullptr; }
                for (auto e : pref) { if (e) (void)zeEventDestroy(e); }
                pref.clear();
                for (auto e : written) { if (e) (void)zeEventDestroy(e); }
                written.clear();
                if (pool) { (void)zeEventPoolDestroy(pool); pool = nullptr; }
            }
        } kv_events_guard{kv_event_pool, kv_pref_done, kv_written, kv_all_wb_done, true};

        if (use_kv_offload) {
            const size_t n_full = full_layer_indices_.size();
            ze_device_handle_t ze_dev = aurex_ctx->ze_device();
            ze_event_pool_desc_t ep_desc{
                ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr,
                ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
                static_cast<uint32_t>(n_full * 2 + 1)};
            if (zeEventPoolCreate(aurex_ctx->ze_context(), &ep_desc, 1, &ze_dev, &kv_event_pool) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: zeEventPoolCreate(kv_offload) failed");
            }
            auto make_ev = [&](uint32_t idx) -> ze_event_handle_t {
                ze_event_desc_t ed{
                    ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, idx,
                    ZE_EVENT_SCOPE_FLAG_DEVICE | ZE_EVENT_SCOPE_FLAG_HOST,
                    ZE_EVENT_SCOPE_FLAG_DEVICE | ZE_EVENT_SCOPE_FLAG_HOST};
                ze_event_handle_t ev = nullptr;
                if (zeEventCreate(kv_event_pool, &ed, &ev) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("EnsureDecodeGraph: zeEventCreate(kv_offload) failed");
                }
                return ev;
            };
            kv_pref_done.reserve(n_full);
            kv_written.reserve(n_full);
            for (size_t i = 0; i < n_full; ++i) {
                kv_pref_done.push_back(make_ev(static_cast<uint32_t>(i)));
                kv_written.push_back(make_ev(static_cast<uint32_t>(n_full + i)));
            }
            kv_all_wb_done = make_ev(static_cast<uint32_t>(n_full * 2));
        }
#endif

        size_t full_ordinal = 0;
        for (const auto& plan : decoderPlan_->layers) {
            auto& layer = *plan.layer;
            auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];

            auto tPostAttnNorm = gb.bind_external(aurex::TensorView::make_1d(
                layer.post_attn_ln_weight->data(), H, aurex::DType::BF16));
            auto tPostMlpNorm = gb.bind_external(aurex::TensorView::make_1d(
                plan.postMlpNormWeight->data(), H, aurex::DType::BF16));

            aurex::TensorId tMixerOut;
            if (plan.kind == LayerKind::DeltaNet) {
                auto tLinAll = record_proj(layer.linear_all_proj, layer.linear_all_weight_jm, tNormed);
                auto tConvW = gb.bind_external(aurex::TensorView::make_2d(
                    layer.linear_conv1d_weight->data(), linear_qkv_dim_, linear_conv_kernel_dim_, aurex::DType::BF16));
                auto tNormW = gb.bind_external(aurex::TensorView::make_1d(
                    layer.linear_norm_weight->data(), linear_head_dim_, aurex::DType::F32));
                auto tALog = gb.bind_external(aurex::TensorView::make_1d(
                    layer.linear_A_log->data(), linear_kv_heads_, aurex::DType::F32));
                auto tDtBias = gb.bind_external(aurex::TensorView::make_1d(
                    layer.linear_dt_bias->data(), linear_kv_heads_, aurex::DType::BF16));
                auto tState = gb.bind_external(aurex::TensorView::make_3d(
                    cache.linear_state.data(), linear_kv_heads_, linear_head_dim_,
                    cfg_.linear_value_head_dim, aurex::DType::F32));
                auto tConvS = gb.bind_external(aurex::TensorView::make_2d(
                    cache.linear_conv_state.data(), linear_conv_kernel_dim_ - 1,
                    linear_conv_channels_, aurex::DType::F32));
                auto tLinOut = gb.gdn_decode_bf16_ctrl(
                    tLinAll, tConvW, tNormW, tALog, tDtBias, tState, tConvS,
                    linear_q_heads_, linear_kv_heads_, cfg_.rms_norm_eps);
                tMixerOut = record_proj(layer.linear_o_proj, layer.linear_o_weight_jm, tLinOut);
            } else {
                const bool staged_kv = kv_offload_enabled_ && cache.kv_on_host;
                const int slot = static_cast<int>(full_ordinal & 1u);
                void* k_ptr = staged_kv ? kv_stage_[slot].k.data() : cache.k.data();
                void* v_ptr = staged_kv ? kv_stage_[slot].v.data() : cache.v.data();
                auto tKCache = gb.bind_external(aurex::TensorView::make_3d(
                    k_ptr, full_kv_heads_, cap, full_head_dim_, aurex::DType::BF16));
                auto tVCache = gb.bind_external(aurex::TensorView::make_3d(
                    v_ptr, full_kv_heads_, cap, full_head_dim_, aurex::DType::BF16));
                auto tQNorm = gb.bind_external(aurex::TensorView::make_1d(
                    layer.q_norm_weight->data(), full_head_dim_, aurex::DType::BF16));
                auto tKNorm = gb.bind_external(aurex::TensorView::make_1d(
                    layer.k_norm_weight->data(), full_head_dim_, aurex::DType::BF16));

                auto tFullQkv = record_proj(layer.qkv_proj, layer.qkv_weight_jm, tNormed);
#if defined(AILA_HAS_LEVEL_ZERO)
                if (staged_kv) {
                    ze_event_handle_t wait_ev = kv_pref_done[full_ordinal];
                    gb.custom_l0_node(
                        {tFullQkv}, {tKCache, tVCache},
                        [wait_ev](ze_command_list_handle_t cmd_list,
                                  const std::vector<void*>&,
                                  const std::vector<void*>&) {
                            ze_event_handle_t ev = wait_ev;
                            if (zeCommandListAppendWaitOnEvents(cmd_list, 1, &ev) != ZE_RESULT_SUCCESS) {
                                throw std::runtime_error("EnsureDecodeGraph: WaitOnEvents(kv_prefetch) failed");
                            }
                        },
                        "kv_offload_wait_prefetch");
                }
#endif
                auto tGate = gb.alloc_virtual_2d(1, full_q_dim_, aurex::DType::BF16);
                auto tQ = gb.decode_prepare_qgkv_partial_bf16_ctrl(
                    tFullQkv, tQNorm, tKNorm, tKCache, tVCache, tGate,
                    full_q_heads_, full_kv_heads_, full_head_dim_, full_rotary_dim,
                    cfg_.rope.rope_theta, cfg_.rms_norm_eps);
                auto tAttn = gb.sdpa_decode_bf16_ctrl(
                    tQ, tKCache, tVCache, full_q_heads_, full_kv_heads_, cap, 0.0f);
#if defined(AILA_HAS_LEVEL_ZERO)
                if (staged_kv) {
                    ze_event_handle_t sig_ev = kv_written[full_ordinal];
                    gb.custom_l0_node(
                        {tAttn}, {tKCache, tVCache},
                        [sig_ev](ze_command_list_handle_t cmd_list,
                                 const std::vector<void*>&,
                                 const std::vector<void*>&) {
                            if (zeCommandListAppendSignalEvent(cmd_list, sig_ev) != ZE_RESULT_SUCCESS) {
                                throw std::runtime_error("EnsureDecodeGraph: SignalEvent(kv_written) failed");
                            }
                        },
                        "kv_offload_signal_written");
                }
#endif
                auto tGated = gb.sigmoid_mul_bf16(tAttn, tGate, tAttn);
                tMixerOut = record_proj(layer.o_proj, layer.o_weight_jm, tGated);
                ++full_ordinal;
            }

            tNormed = gb.fused_add_rmsnorm_bf16(
                tHidden, tMixerOut, tPostAttnNorm, cfg_.rms_norm_eps, tHidden);

            aurex::TensorId tAct;
            if (layer.gate_up_proj.IsNf4()) {
                const Bnb4BitLinear* nf4 = layer.gate_up_proj.AsNf4();
                const int bs = nf4->blocksize();
                auto tWp = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(nf4->packed_weight_tensor()->data()),
                    layer.gate_up_proj.OutFeatures(), layer.gate_up_proj.InFeatures() / 2,
                    aurex::DType::U8));
                auto tAbs = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(nf4->active_absmax_data()),
                    layer.gate_up_proj.OutFeatures(), layer.gate_up_proj.InFeatures() / bs,
                    nf4->has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32));
                aurex::TensorId tQmap{};
                if (!nf4->is_standard_nf4_qmap()) {
                    tQmap = gb.bind_external(aurex::TensorView::make_1d(
                        const_cast<void*>(nf4->quant_map_tensor()->data()), 16, aurex::DType::F32));
                }
                tAct = gb.gemv_nf4_gate_up_swiglu_bf16(tWp, tAbs, tNormed, bs, tQmap);
            } else if (layer.gate_up_proj.IsMlxAffine()) {
                const MlxAffineLinear* mlx = layer.gate_up_proj.AsMlxAffine();
                auto tW = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->packed_weight_tensor())));
                auto tS = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->scales_tensor())));
                auto tB = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(mlx->biases_tensor())));
                tAct = gb.gemv_mlx_affine_gate_up_swiglu_bf16(
                    tW, tS, tB, tNormed, mlx->bits(), mlx->group_size());
            } else {
                auto tWgu = gb.bind_external(aurex::TensorView::make_2d(
                    bf16_gemv_weight_ptr(layer.gate_up_proj, layer.gate_up_weight_jm),
                    2 * ff_dim_, H, aurex::DType::BF16, aurex::BLayout::ColMajorNT));
                tAct = gb.gemv_bf16_gate_up_swiglu(tWgu, tNormed);
            }
            auto tDown = record_proj(layer.down_proj, layer.down_weight_jm, tAct);
            tNormed = gb.fused_add_rmsnorm_bf16(
                tHidden, tDown, tPostMlpNorm, cfg_.rms_norm_eps, tHidden);
        }

        auto tLogits = gb.bind_external(aurex::TensorView::make_2d(
            buf_.decode_logits.data(), 1, cfg_.vocab_size, aurex::DType::BF16));
        if (lm_head_mlx_.valid()) {
            auto tLmW = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                *const_cast<Tensor*>(lm_head_mlx_.packed_weight_tensor())));
            auto tLmS = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                *const_cast<Tensor*>(lm_head_mlx_.scales_tensor())));
            auto tLmB = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                *const_cast<Tensor*>(lm_head_mlx_.biases_tensor())));
            gb.gemv_mlx_affine_bf16(tLmW, tLmS, tLmB, tNormed,
                                    lm_head_mlx_.bits(), lm_head_mlx_.group_size(), tLogits);
        } else if (lm_head_q8_enabled_) {
            auto tLmQ8 = gb.bind_external(aurex::TensorView::make_2d(
                lm_head_q8_weight_.data(), cfg_.vocab_size, H, aurex::DType::I8));
            auto tLmScales = gb.bind_external(aurex::TensorView::make_2d(
                lm_head_q8_scale_.data(), cfg_.vocab_size, H / 64, aurex::DType::F32));
            gb.gemv_w8a16_bf16(tLmQ8, tLmScales, tNormed, 64, {}, {}, tLogits);
        } else {
            void* lm_w_ptr = lm_head_.gemv_weight().valid()
                ? const_cast<void*>(lm_head_.gemv_weight().data())
                : const_cast<void*>(lm_head_.weight()->data());
            auto tLmW = gb.bind_external(aurex::TensorView::make_2d(
                lm_w_ptr, cfg_.vocab_size, H, aurex::DType::BF16, aurex::BLayout::ColMajorNT));
            gb.gemv_bf16(tLmW, tNormed, tLogits);
        }

        gb.argmax_bf16(tLogits, {}, &host_block->argmax_out);
        const bool has_argmax = true;

        auto exec = gb.compile(/*enable_fusion=*/true, /*enable_tier3_jit=*/false);

#if defined(AILA_HAS_LEVEL_ZERO)
        ze_command_list_handle_t ctrl_cl = nullptr;
        struct CtrlClGuard {
            ze_command_list_handle_t& cl;
            bool active = true;
            ~CtrlClGuard() {
                if (active && cl) {
                    (void)zeCommandListDestroy(cl);
                    cl = nullptr;
                }
            }
        } ctrl_cl_guard{ctrl_cl, true};

        if (exec.device_control_ptr() != nullptr) {
            ze_command_list_desc_t cl_desc{
                ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, aurex_ctx->compute_ordinal(), 0};
            if (zeCommandListCreate(aurex_ctx->ze_context(), aurex_ctx->ze_device(),
                                    &cl_desc, &ctrl_cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: zeCommandListCreate(ctrl) failed");
            }
            if (zeCommandListAppendMemoryCopy(ctrl_cl, exec.device_control_ptr(), &host_block->ctrl,
                                              sizeof(aurex::GraphControl), nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: ctrl H2D append failed");
            }
            if (embed_host_.valid()) {
                if (zeCommandListAppendMemoryCopy(ctrl_cl, hidden_dev, host_hidden,
                                                  row_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("EnsureDecodeGraph: host_embed H2D append failed");
                }
            } else if (token_id_dev != nullptr) {
                if (zeCommandListAppendMemoryCopy(ctrl_cl, token_id_dev, &host_block->token_id,
                                                  sizeof(int32_t), nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("EnsureDecodeGraph: token_id H2D append failed");
                }
            }
            if (zeCommandListAppendBarrier(ctrl_cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: ctrl barrier append failed");
            }
            if (zeCommandListClose(ctrl_cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: zeCommandListClose(ctrl) failed");
            }
        }
#endif

        const auto& st = exec.stats();
        AILA_LOG_INFO("[Qwen3.5] Compiled Aurex decode graph (%s%s%s%s): ops=%zu kernels=%zu arena=%.1fKB compile=%.2fms",
                      is_mlx_ ? "mlx_affine" : (is_nf4_ ? "nf4" : "bf16"),
                      lm_head_mlx_.valid() ? "+mlxhead" : (lm_head_q8_enabled_ ? "+q8head" : ""),
                      kv_offload_enabled_ ? "+kvoffload" : "",
                      has_argmax ? "+argmax" : "",
                      st.recorded_ops, st.lowered_kernels,
                      st.arena_bytes_used / 1024.0, st.compile_us / 1000.0);

        session.graphAurexCtx_ = std::move(aurex_ctx);
        session.decodeGraphWorkspace_ = std::move(ws);
        session.graphTokenIdDev_ = token_id_dev;
        session.graphHiddenDev_ = hidden_dev;
        session.graphHostBlock_ = host_block;
        session.graphHostHidden_ = host_hidden;
        session.graphHasArgmax_ = has_argmax;
        session.graphNeedsSyclSync_ = true;
        session.graphLogitsPtr_ = buf_.decode_logits.data();
        session.decodeGraph_ = std::make_unique<aurex::ExecutableGraph>(std::move(exec));
#if defined(AILA_HAS_LEVEL_ZERO)
        session.graphCtrlCmdList_ = ctrl_cl;
        ctrl_cl_guard.active = false;
        session.graphUsesKvOffload_ = use_kv_offload;
        session.graphKvEventPool_ = kv_event_pool;
        session.graphKvPrefetchDone_ = std::move(kv_pref_done);
        session.graphKvWritten_ = std::move(kv_written);
        session.graphKvAllWritebackDone_ = kv_all_wb_done;
        kv_events_guard.active = false;
#endif
        return true;
    } catch (const std::exception& e) {
        AILA_LOG_WARN("[Qwen3.5] Aurex decode graph compilation failed; falling back to eager: %s", e.what());
        session.InvalidateDecodeGraph();
        return false;
    }
}

void Qwen35HybridBackend::BuildDecoderPlan() {
    auto plan = std::make_unique<DecoderPlan>();
    plan->initialNormWeight = layers_.front().input_ln_weight;
    plan->layers.reserve(layers_.size());
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto kind = !layers_[i].is_linear ? LayerKind::FullAttention
            : use_delta_linear_ ? LayerKind::DeltaNet : LayerKind::LegacyLinearAttention;
        plan->hasRecurrentLayers |= kind == LayerKind::DeltaNet;
        Tensor* postMlpNorm = i + 1 < layers_.size()
            ? layers_[i + 1].input_ln_weight : final_norm_weight_;
        // Projection addresses remain stable after loading; bind the existing
        // cross-layer residual + norm fusion rather than splitting its kernels.
        plan->layers.push_back({&layers_[i], postMlpNorm, static_cast<int>(i), kind});
    }
    decoderPlan_ = std::move(plan);
}

void Qwen35HybridBackend::SetEmbeddingOverrides(
    Session& session,
    const std::vector<int>& positions,
    const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
    int hidden_size) {
    ValidateSession(session);
    if (positions.empty() || embeddings.empty() || hidden_size <= 0 ||
        positions.size() > std::numeric_limits<size_t>::max() / static_cast<size_t>(hidden_size) ||
        embeddings.size() != positions.size() * static_cast<size_t>(hidden_size)) {
        ClearEmbeddingOverrides(session);
        return;
    }
    auto newPositions = positions;
    auto newValues = embeddings;
    // Forward borrows the host vectors for asynchronous copies.
    session.context_->synchronize();
    session.InvalidateDecodeGraph();
    session.embeddingOverridePositions_.swap(newPositions);
    session.embeddingOverrideValues_.swap(newValues);
    session.embeddingOverrideHiddenSize_ = hidden_size;
}

void Qwen35HybridBackend::ClearEmbeddingOverrides(Session& session) {
    ValidateSession(session);
    if (!session.embeddingOverrideValues_.empty()) session.context_->synchronize();
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
}

void Qwen35HybridBackend::SetMropePositions(Context& ctx,
                                            Session& session,
                                            const std::vector<int>& pos_t,
                                            const std::vector<int>& pos_h,
                                            const std::vector<int>& pos_w,
                                            int text_pos_delta) {
    ValidateSession(session);
    if (pos_t.empty() || pos_h.empty() || pos_w.empty() ||
        pos_t.size() != pos_h.size() || pos_t.size() != pos_w.size()) {
        ClearMropePositions(session);
        return;
    }
    if (pos_t.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Qwen35HybridBackend: too many MRoPE positions");
    }
    const size_t bytes = aila::memory::checked_memory_product(pos_t.size(), sizeof(int));
    const auto shape = std::vector<int64_t>{static_cast<int64_t>(pos_t.size())};
    auto newT = Tensor::allocate(ctx, shape, aila::DType::s32);
    auto newH = Tensor::allocate(ctx, shape, aila::DType::s32);
    auto newW = Tensor::allocate(ctx, shape, aila::DType::s32);
    ctx.memcpy_h2d(newT.data(), pos_t.data(), bytes);
    ctx.memcpy_h2d(newH.data(), pos_h.data(), bytes);
    ctx.memcpy_h2d(newW.data(), pos_w.data(), bytes);
    // These blocking copies also retire earlier work borrowing the old tensors.
    session.InvalidateDecodeGraph();
    session.mropePosT_ = std::move(newT);
    session.mropePosH_ = std::move(newH);
    session.mropePosW_ = std::move(newW);
    session.mropePromptLength_ = static_cast<int>(pos_t.size());
    session.mropeTextPositionDelta_ = text_pos_delta;
}

void Qwen35HybridBackend::ClearMropePositions(Session& session) {
    ValidateSession(session);
    if (session.mropePosT_.valid() || session.mropePosH_.valid() || session.mropePosW_.valid()) {
        session.context_->synchronize();
    }
    session.mropePosT_ = Tensor();
    session.mropePosH_ = Tensor();
    session.mropePosW_ = Tensor();
    session.mropePromptLength_ = 0;
    session.mropeTextPositionDelta_ = 0;
    session.graphNeedsSyclSync_ = true;
}

void Qwen35HybridBackend::TrimVisionStateToLength(
    Session& session, int newLength, int newTextPosDelta) {
    ValidateSession(session);
    if (newLength <= 0) {
        ClearEmbeddingOverrides(session);
        ClearMropePositions(session);
        return;
    }
    if (!session.embeddingOverridePositions_.empty() ||
        session.mropePosT_.valid() || session.mropePosH_.valid() || session.mropePosW_.valid()) {
        session.context_->synchronize();
    }
    if (!session.embeddingOverridePositions_.empty() && session.embeddingOverrideHiddenSize_ > 0) {
        const size_t stride = static_cast<size_t>(session.embeddingOverrideHiddenSize_);
        std::vector<int> keptPositions;
        std::vector<sycl::ext::oneapi::bfloat16> keptValues;
        keptPositions.reserve(session.embeddingOverridePositions_.size());
        keptValues.reserve(session.embeddingOverrideValues_.size());
        for (size_t i = 0; i < session.embeddingOverridePositions_.size(); ++i) {
            if (session.embeddingOverridePositions_[i] < newLength) {
                keptPositions.push_back(session.embeddingOverridePositions_[i]);
                const auto* src = session.embeddingOverrideValues_.data() + i * stride;
                keptValues.insert(keptValues.end(), src, src + stride);
            }
        }
        session.embeddingOverridePositions_ = std::move(keptPositions);
        session.embeddingOverrideValues_ = std::move(keptValues);
        if (session.embeddingOverridePositions_.empty()) {
            session.embeddingOverrideHiddenSize_ = 0;
        }
    }
    if (session.mropePromptLength_ > newLength) {
        session.mropePromptLength_ = newLength;
    }
    session.mropeTextPositionDelta_ = newTextPosDelta;
}

void Qwen35HybridBackend::set_embedding_overrides(
    const std::vector<int>& positions,
    const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
    int hidden_size) {
    if (positions.empty() || embeddings.empty() || hidden_size <= 0 ||
        positions.size() > std::numeric_limits<size_t>::max() / static_cast<size_t>(hidden_size) ||
        embeddings.size() != positions.size() * static_cast<size_t>(hidden_size)) {
        clear_embedding_overrides();
        return;
    }
    if (!context_ || !sessionOwner_) {
        throw std::logic_error("Qwen35HybridBackend: embedding overrides require a loaded model");
    }
    SetEmbeddingOverrides(DefaultSession(*context_), positions, embeddings, hidden_size);
}

void Qwen35HybridBackend::clear_embedding_overrides() {
    if (!defaultSession_) return;
    ClearEmbeddingOverrides(*defaultSession_);
}

void Qwen35HybridBackend::set_mrope_positions(Context& ctx,
                                              const std::vector<int>& pos_t,
                                              const std::vector<int>& pos_h,
                                              const std::vector<int>& pos_w,
                                              int text_pos_delta) {
    if (pos_t.empty() || pos_h.empty() || pos_w.empty() ||
        pos_t.size() != pos_h.size() || pos_t.size() != pos_w.size()) {
        clear_mrope_positions();
        return;
    }
    SetMropePositions(ctx, DefaultSession(ctx), pos_t, pos_h, pos_w, text_pos_delta);
}

void Qwen35HybridBackend::clear_mrope_positions() {
    if (!defaultSession_) return;
    ClearMropePositions(*defaultSession_);
}

void Qwen35HybridBackend::run_linear_delta_decode_gpu(Context& ctx, Layer& layer, LayerCache& cache,
                                                      Tensor& qkv_src, Tensor& z_src,
                                                      Tensor& a_src, Tensor& b_src) {
    run_linear_delta_decode_gpu(ctx, layer, cache, qkv_src, z_src, a_src, b_src, buf_.attn_out);
}

void Qwen35HybridBackend::run_linear_delta_decode_gpu(Context& ctx, Layer& layer, LayerCache& cache,
                                                      Tensor& qkv_src, Tensor& z_src,
                                                      Tensor& a_src, Tensor& b_src,
                                                      Tensor& out_dst) {
    DeltaNetGeometry geom = DeltaNetGeometry::create(
        linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_, cfg_.rms_norm_eps, GateActivation::Silu);
    DeltaNetWeights weights;
    weights.conv_weight = static_cast<const bf16*>(layer.linear_conv1d_weight->data());
    weights.norm_weight = static_cast<const float*>(layer.linear_norm_weight->data());
    weights.a_log = static_cast<const float*>(layer.linear_A_log->data());
    weights.dt_bias = static_cast<const bf16*>(layer.linear_dt_bias->data());

    DeltaNetState state;
    state.state = static_cast<float*>(cache.linear_state.data());
    state.conv_state = cache.linear_conv_state.valid()
        ? static_cast<float*>(cache.linear_conv_state.data())
        : nullptr;
    state.conv_head = cache.linear_conv_head;
    state.device_state_dirty = cache.device_state_dirty;

    ops::run_linear_delta_decode_gpu(
        ctx, geom, weights, state,
        static_cast<const bf16*>(qkv_src.data()),
        static_cast<const bf16*>(z_src.data()),
        static_cast<const bf16*>(a_src.data()),
        static_cast<const bf16*>(b_src.data()),
        static_cast<bf16*>(out_dst.data()));

    cache.linear_conv_head = state.conv_head;
    cache.device_state_dirty = state.device_state_dirty;
}

void Qwen35HybridBackend::run_linear_delta_decode_rows_gpu(
    Context& ctx, Layer& layer, LayerCache* const* caches, int count,
    Tensor& linear_all_src, Tensor& out_dst) {
    DeltaNetGeometry geom = DeltaNetGeometry::create(
        linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_, cfg_.rms_norm_eps, GateActivation::Silu);
    DeltaNetWeights weights;
    weights.conv_weight = static_cast<const bf16*>(layer.linear_conv1d_weight->data());
    weights.norm_weight = static_cast<const float*>(layer.linear_norm_weight->data());
    weights.a_log = static_cast<const float*>(layer.linear_A_log->data());
    weights.dt_bias = static_cast<const bf16*>(layer.linear_dt_bias->data());

    DeltaNetState states[4];
    DeltaNetState* statePtrs[4] = {};
    for (int r = 0; r < count; ++r) {
        states[r].state = static_cast<float*>(caches[r]->linear_state.data());
        states[r].conv_state = caches[r]->linear_conv_state.valid()
            ? static_cast<float*>(caches[r]->linear_conv_state.data())
            : nullptr;
        states[r].conv_head = caches[r]->linear_conv_head;
        states[r].device_state_dirty = caches[r]->device_state_dirty;
        statePtrs[r] = &states[r];
    }

    ops::run_linear_delta_decode_rows_gpu(
        ctx, geom, weights, statePtrs, count,
        static_cast<const bf16*>(linear_all_src.data()),
        static_cast<bf16*>(out_dst.data()));

    for (int r = 0; r < count; ++r) {
        caches[r]->linear_conv_head = states[r].conv_head;
        caches[r]->device_state_dirty = states[r].device_state_dirty;
    }
}

void Qwen35HybridBackend::run_linear_delta_prefill_gpu_batched(
    Context& ctx, Layer& layer, LayerCache& cache,
    Tensor& fused_all, Tensor& out_dst, int seq_len) {
    DeltaNetGeometry geom = DeltaNetGeometry::create(
        linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_, cfg_.rms_norm_eps, GateActivation::Silu);
    DeltaNetWeights weights;
    weights.conv_weight = static_cast<const bf16*>(layer.linear_conv1d_weight->data());
    weights.norm_weight = static_cast<const float*>(layer.linear_norm_weight->data());
    weights.a_log = static_cast<const float*>(layer.linear_A_log->data());
    weights.dt_bias = static_cast<const bf16*>(layer.linear_dt_bias->data());

    DeltaNetState state;
    state.state = static_cast<float*>(cache.linear_state.data());
    state.conv_state = cache.linear_conv_state.valid()
        ? static_cast<float*>(cache.linear_conv_state.data())
        : nullptr;
    state.conv_head = cache.linear_conv_head;
    state.device_state_dirty = cache.device_state_dirty;

    const bf16* fused_ptr = static_cast<const bf16*>(fused_all.data());
    bf16* out_ptr = static_cast<bf16*>(out_dst.data());
    if (seq_len >= 16 &&
        ops::try_linear_delta_prefill_chunked(
            ctx, geom, weights, state, gdn_chunk_scratch_,
            fused_ptr, out_ptr, seq_len, false)) {
        cache.linear_conv_head = state.conv_head;
        cache.device_state_dirty = state.device_state_dirty;
        return;
    }

    ops::run_linear_delta_prefill_gpu_batched(
        ctx, geom, weights, state, fused_ptr, out_ptr, seq_len);

    cache.linear_conv_head = state.conv_head;
    cache.device_state_dirty = state.device_state_dirty;
}

void Qwen35HybridBackend::debug_compare_linear_delta_decode(Context& ctx, int layer_idx,
                                                            Layer& layer, LayerCache& cache,
                                                            Tensor& qkv_src, Tensor& z_src,
                                                            Tensor& a_src, Tensor& b_src) {
    std::vector<float> orig_state(cache.host_linear_state.size(), 0.0f);
    std::vector<float> orig_conv(cache.host_linear_conv_state.size(), 0.0f);
    if (cache.linear_state.valid() && !orig_state.empty()) {
        ctx.memcpy_d2h(orig_state.data(), cache.linear_state.data(),
                       orig_state.size() * sizeof(float));
    }
    if (cache.linear_conv_state.valid() && !orig_conv.empty()) {
        ctx.memcpy_d2h(orig_conv.data(), cache.linear_conv_state.data(),
                       orig_conv.size() * sizeof(float));
    }

    run_linear_delta_decode_gpu(ctx, layer, cache, qkv_src, z_src, a_src, b_src);

    std::vector<bf16> gpu_out((size_t)linear_kv_dim_);
    std::vector<float> gpu_state(orig_state.size(), 0.0f);
    std::vector<float> gpu_conv(orig_conv.size(), 0.0f);
    ctx.memcpy_d2h(gpu_out.data(), buf_.attn_out.data(), gpu_out.size() * sizeof(bf16));
    if (cache.linear_state.valid() && !gpu_state.empty()) {
        ctx.memcpy_d2h(gpu_state.data(), cache.linear_state.data(),
                       gpu_state.size() * sizeof(float));
    }
    if (cache.linear_conv_state.valid() && !gpu_conv.empty()) {
        ctx.memcpy_d2h(gpu_conv.data(), cache.linear_conv_state.data(),
                       gpu_conv.size() * sizeof(float));
    }

    if (cache.linear_state.valid() && !orig_state.empty()) {
        ctx.memcpy_h2d(cache.linear_state.data(), orig_state.data(),
                       orig_state.size() * sizeof(float));
    }
    if (cache.linear_conv_state.valid() && !orig_conv.empty()) {
        ctx.memcpy_h2d(cache.linear_conv_state.data(), orig_conv.data(),
                       orig_conv.size() * sizeof(float));
    }
    cache.host_linear_state = orig_state;
    cache.host_linear_conv_state = orig_conv;
    cache.device_state_dirty = false;

    run_linear_delta_host(ctx, layer, cache, qkv_src, z_src, a_src, b_src, 1);

    std::vector<bf16> host_out((size_t)linear_kv_dim_);
    ctx.memcpy_d2h(host_out.data(), buf_.attn_out.data(), host_out.size() * sizeof(bf16));

    auto max_abs_bf16 = [](const std::vector<bf16>& a, const std::vector<bf16>& b,
                           size_t* idx_out, float* a_val_out, float* b_val_out) {
        float best = 0.0f;
        size_t best_idx = 0;
        float best_a = 0.0f;
        float best_b = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            float av = static_cast<float>(a[i]);
            float bv = static_cast<float>(b[i]);
            float diff = std::abs(av - bv);
            if (diff > best) {
                best = diff;
                best_idx = i;
                best_a = av;
                best_b = bv;
            }
        }
        if (idx_out) *idx_out = best_idx;
        if (a_val_out) *a_val_out = best_a;
        if (b_val_out) *b_val_out = best_b;
        return best;
    };
    auto max_abs_f32 = [](const std::vector<float>& a, const std::vector<float>& b,
                          size_t* idx_out, float* a_val_out, float* b_val_out) {
        float best = 0.0f;
        size_t best_idx = 0;
        float best_a = 0.0f;
        float best_b = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            float diff = std::abs(a[i] - b[i]);
            if (diff > best) {
                best = diff;
                best_idx = i;
                best_a = a[i];
                best_b = b[i];
            }
        }
        if (idx_out) *idx_out = best_idx;
        if (a_val_out) *a_val_out = best_a;
        if (b_val_out) *b_val_out = best_b;
        return best;
    };

    size_t out_idx = 0, state_idx = 0, conv_idx = 0;
    float gpu_out_val = 0.0f, host_out_val = 0.0f;
    float gpu_state_val = 0.0f, host_state_val = 0.0f;
    float gpu_conv_val = 0.0f, host_conv_val = 0.0f;
    float out_diff = max_abs_bf16(gpu_out, host_out, &out_idx, &gpu_out_val, &host_out_val);
    float state_diff = gpu_state.empty() ? 0.0f
        : max_abs_f32(gpu_state, cache.host_linear_state,
                      &state_idx, &gpu_state_val, &host_state_val);
    float conv_diff = gpu_conv.empty() ? 0.0f
        : max_abs_f32(gpu_conv, cache.host_linear_conv_state,
                      &conv_idx, &gpu_conv_val, &host_conv_val);

    AILA_LOG_INFO(
        "[Q35LinearCompare] layer=%d out_max=%.6g idx=%zu gpu=%.6g host=%.6g "
        "state_max=%.6g idx=%zu gpu=%.6g host=%.6g conv_max=%.6g idx=%zu gpu=%.6g host=%.6g",
        layer_idx, out_diff, out_idx, gpu_out_val, host_out_val,
        state_diff, state_idx, gpu_state_val, host_state_val,
        conv_diff, conv_idx, gpu_conv_val, host_conv_val);
}

void Qwen35HybridBackend::run_linear_delta_host(Context& ctx, Layer& layer, LayerCache& cache,
                                                Tensor& qkv_src, Tensor& z_src,
                                                Tensor& a_src, Tensor& b_src,
                                                int seq_len) {
    run_linear_delta_host(ctx, layer, cache, qkv_src, z_src, a_src, b_src, seq_len, buf_.attn_out);
}

void Qwen35HybridBackend::run_linear_delta_host(Context& ctx, Layer& layer, LayerCache& cache,
                                                Tensor& qkv_src, Tensor& z_src,
                                                Tensor& a_src, Tensor& b_src,
                                                int seq_len, Tensor& out_dst) {
    const int qkv_dim = linear_qkv_dim_;
    const int z_dim = linear_z_dim_;
    const int num_heads = linear_kv_heads_;
    const int head_k_dim = linear_head_dim_;
    const int head_v_dim = cfg_.linear_value_head_dim;
    const int kernel = linear_conv_kernel_dim_;

    if (cache.device_state_dirty) {
        if (!cache.host_linear_state.empty() && cache.linear_state.valid()) {
            ctx.memcpy_d2h(cache.host_linear_state.data(), cache.linear_state.data(),
                           cache.host_linear_state.size() * sizeof(float));
        }
        if (!cache.host_linear_conv_state.empty() && cache.linear_conv_state.valid()) {
            ctx.memcpy_d2h(cache.host_linear_conv_state.data(), cache.linear_conv_state.data(),
                           cache.host_linear_conv_state.size() * sizeof(float));
        }
        cache.device_state_dirty = false;
    }

    auto& scratch = linear_delta_scratch_;
    scratch.h_qkv.resize((size_t)seq_len * qkv_dim);
    scratch.h_z.resize((size_t)seq_len * z_dim);
    scratch.h_a.resize((size_t)seq_len * num_heads);
    scratch.h_b.resize((size_t)seq_len * num_heads);
    ctx.memcpy_d2h(scratch.h_qkv.data(), qkv_src.data(), scratch.h_qkv.size() * sizeof(bf16));
    ctx.memcpy_d2h(scratch.h_z.data(), z_src.data(), scratch.h_z.size() * sizeof(bf16));
    ctx.memcpy_d2h(scratch.h_a.data(), a_src.data(), scratch.h_a.size() * sizeof(bf16));
    ctx.memcpy_d2h(scratch.h_b.data(), b_src.data(), scratch.h_b.size() * sizeof(bf16));

    std::vector<float>& h_conv_state = cache.host_linear_conv_state;
    if (h_conv_state.size() != (size_t)std::max(0, kernel - 1) * (size_t)linear_conv_channels_) {
        h_conv_state.assign((size_t)std::max(0, kernel - 1) * (size_t)linear_conv_channels_, 0.0f);
    }

    std::vector<float>& state = cache.host_linear_state;
    if (state.size() != (size_t)num_heads * (size_t)head_k_dim * (size_t)head_v_dim) {
        state.assign((size_t)num_heads * (size_t)head_k_dim * (size_t)head_v_dim, 0.0f);
    }

    scratch.conv_in.resize((size_t)seq_len * qkv_dim);
    scratch.z.resize((size_t)seq_len * z_dim);
    scratch.a.resize((size_t)seq_len * num_heads);
    scratch.b.resize((size_t)seq_len * num_heads);
    for (size_t i = 0; i < scratch.conv_in.size(); ++i) scratch.conv_in[i] = static_cast<float>(scratch.h_qkv[i]);
    for (size_t i = 0; i < scratch.z.size(); ++i) scratch.z[i] = static_cast<float>(scratch.h_z[i]);
    for (size_t i = 0; i < scratch.a.size(); ++i) scratch.a[i] = static_cast<float>(scratch.h_a[i]);
    for (size_t i = 0; i < scratch.b.size(); ++i) scratch.b[i] = static_cast<float>(scratch.h_b[i]);

    scratch.conv_out.assign((size_t)seq_len * qkv_dim, 0.0f);
    for (int t = 0; t < seq_len; ++t) {
        const float* x_t = scratch.conv_in.data() + (size_t)t * qkv_dim;
        float* y_t = scratch.conv_out.data() + (size_t)t * qkv_dim;
        for (int c = 0; c < qkv_dim; ++c) {
            const float* w = layer.host_linear_conv.data() + (size_t)c * kernel;
            float v = 0.0f;
            for (int j = 0; j < kernel - 1; ++j) {
                if (kernel > 1) {
                    v += h_conv_state[(size_t)j * qkv_dim + c] * w[j];
                }
            }
            v += x_t[c] * w[kernel - 1];
            y_t[c] = silu(v);
        }
        if (kernel > 1) {
            if (kernel - 2 > 0) {
                std::memmove(h_conv_state.data(),
                             h_conv_state.data() + qkv_dim,
                             (size_t)(kernel - 2) * qkv_dim * sizeof(float));
            }
            std::memcpy(h_conv_state.data() + (size_t)(kernel - 2) * qkv_dim,
                        x_t, (size_t)qkv_dim * sizeof(float));
        }
    }

    scratch.q.resize((size_t)seq_len * linear_q_dim_);
    scratch.k.resize((size_t)seq_len * linear_q_dim_);
    scratch.v.resize((size_t)seq_len * linear_kv_dim_);
    for (int t = 0; t < seq_len; ++t) {
        const float* src = scratch.conv_out.data() + (size_t)t * qkv_dim;
        std::memcpy(scratch.q.data() + (size_t)t * linear_q_dim_, src, (size_t)linear_q_dim_ * sizeof(float));
        std::memcpy(scratch.k.data() + (size_t)t * linear_q_dim_, src + linear_q_dim_, (size_t)linear_q_dim_ * sizeof(float));
        std::memcpy(scratch.v.data() + (size_t)t * linear_kv_dim_, src + linear_q_dim_ + linear_q_dim_,
                    (size_t)linear_kv_dim_ * sizeof(float));
    }

    head_l2_norm_inplace(scratch.q, seq_len, linear_q_heads_, head_k_dim, cfg_.rms_norm_eps);
    head_l2_norm_inplace(scratch.k, seq_len, linear_q_heads_, head_k_dim, cfg_.rms_norm_eps);

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_k_dim));
    scratch.out.assign((size_t)seq_len * linear_kv_dim_, 0.0f);
    scratch.sk.resize((size_t)head_v_dim);
    scratch.d.resize((size_t)head_v_dim);

    for (int t = 0; t < seq_len; ++t) {
        for (int hv = 0; hv < num_heads; ++hv) {
            int hk = ops::linear_delta_key_head_for_value_head(hv, linear_q_heads_, num_heads);
            const float* q_h = scratch.q.data() + (size_t)t * linear_q_dim_ + (size_t)hk * head_k_dim;
            const float* k_h = scratch.k.data() + (size_t)t * linear_q_dim_ + (size_t)hk * head_k_dim;
            const float* v_h = scratch.v.data() + (size_t)t * linear_kv_dim_ + (size_t)hv * head_v_dim;

            float beta = 1.0f / (1.0f + std::exp(-scratch.b[(size_t)t * num_heads + hv]));
            float alpha = scratch.a[(size_t)t * num_heads + hv];
            float g_pre = softplus(alpha + layer.host_linear_dt_bias[(size_t)hv]) *
                          layer.host_linear_A_negexp[(size_t)hv];
            float decay = std::exp(g_pre);

            // S: [key_dim, value_dim] per head (row-major)
            float* S = state.data() + ((size_t)hv * head_k_dim * head_v_dim);
            for (int idx = 0; idx < head_k_dim * head_v_dim; ++idx) S[idx] *= decay;

            for (int dv = 0; dv < head_v_dim; ++dv) {
                float acc = 0.0f;
                for (int j = 0; j < head_k_dim; ++j) {
                    acc += S[(size_t)j * head_v_dim + dv] * k_h[j];
                }
                scratch.sk[(size_t)dv] = acc;
                scratch.d[(size_t)dv] = (v_h[dv] - acc) * beta;
            }

            for (int j = 0; j < head_k_dim; ++j) {
                float kj = k_h[j];
                float* row = S + (size_t)j * head_v_dim;
                for (int dv = 0; dv < head_v_dim; ++dv) {
                    row[dv] += kj * scratch.d[(size_t)dv];
                }
            }

            float* o_h = scratch.out.data() + (size_t)t * linear_kv_dim_ + (size_t)hv * head_v_dim;
            for (int dv = 0; dv < head_v_dim; ++dv) {
                float acc = 0.0f;
                for (int j = 0; j < head_k_dim; ++j) {
                    acc += S[(size_t)j * head_v_dim + dv] * q_h[j];
                }
                o_h[dv] = acc * scale;
            }
        }
    }

    head_rms_norm_and_silu_gate(scratch.out, layer.host_linear_norm, scratch.z, seq_len, num_heads,
                                head_v_dim, cfg_.rms_norm_eps);

    scratch.out_bf16.resize(scratch.out.size());
    for (size_t i = 0; i < scratch.out.size(); ++i) scratch.out_bf16[i] = bf16(scratch.out[i]);
    ctx.memcpy_h2d(out_dst.data(), scratch.out_bf16.data(), scratch.out_bf16.size() * sizeof(bf16));

    if (cache.linear_state.valid() && !cache.host_linear_state.empty()) {
        ctx.memcpy_h2d(cache.linear_state.data(), cache.host_linear_state.data(),
                       cache.host_linear_state.size() * sizeof(float));
    }
    if (cache.linear_conv_state.valid() && !cache.host_linear_conv_state.empty()) {
        ctx.memcpy_h2d(cache.linear_conv_state.data(), cache.host_linear_conv_state.data(),
                       cache.host_linear_conv_state.size() * sizeof(float));
    }
    cache.device_state_dirty = false;
}

struct Qwen35HybridBackend::ProjectionPolicy {
    Qwen35HybridBackend& model;
    ProjectionScratch& scratch;

    template <aila::models::HybridProjectionSlot Slot>
    void Forward(Context& ctx, Layer& layer, Tensor& input, Tensor& output, int count) const {
        using SlotKind = aila::models::HybridProjectionSlot;
        if (!model.is_nf4_) {
            if constexpr (Slot == SlotKind::FfnDown) {
                if (model.use_decode_ffn_custom_path(count)) {
                    model.run_decode_ffn_down_custom(ctx, layer, input, output);
                    return;
                }
            }
            Tensor* jmWeight = nullptr;
            int inputWidth = 0, outputWidth = 0;
            if constexpr (Slot == SlotKind::LinearAll) {
                jmWeight = layer.linear_all_weight_jm;
                inputWidth = model.hidden_size_;
                outputWidth = model.linear_all_dim_;
            } else if constexpr (Slot == SlotKind::LinearOutput) {
                jmWeight = layer.linear_o_weight_jm;
                inputWidth = model.linear_kv_dim_;
                outputWidth = model.hidden_size_;
            } else if constexpr (Slot == SlotKind::FullQkv) {
                jmWeight = layer.qkv_weight_jm;
                inputWidth = model.hidden_size_;
                outputWidth = model.full_fused_qkv_dim_;
            } else if constexpr (Slot == SlotKind::FullOutput) {
                jmWeight = layer.o_weight_jm;
                inputWidth = model.full_q_dim_;
                outputWidth = model.hidden_size_;
            }
            if (jmWeight && model.use_decode_jm_custom_path(count)) {
                model.run_decode_jm_matvec_custom(ctx, input, *jmWeight, inputWidth, outputWidth, output);
                return;
            }
        }
        aila::models::ProjectionFor<Slot>(layer).Forward(ctx, scratch, input, output, count);
    }

    template <aila::models::HybridProjectionSlot Slot>
    void ForwardDecodeRows(Context& ctx, Layer& layer, Tensor& input, Tensor& output, int count) const {
        using SlotKind = aila::models::HybridProjectionSlot;
        if (!model.is_nf4_ && model.use_decode_jm_custom_path(1)) {
            if (count == 1) {
                Forward<Slot>(ctx, layer, input, output, 1);
                return;
            }
            int inputWidth = model.hidden_size_, outputWidth = model.hidden_size_;
            Tensor* jmWeight = nullptr;
            if constexpr (Slot == SlotKind::LinearAll) {
                jmWeight = layer.linear_all_weight_jm;
                outputWidth = model.linear_all_dim_;
            } else if constexpr (Slot == SlotKind::LinearOutput) {
                jmWeight = layer.linear_o_weight_jm;
                inputWidth = model.linear_kv_dim_;
            } else if constexpr (Slot == SlotKind::FullQkv) {
                jmWeight = layer.qkv_weight_jm;
                outputWidth = model.full_fused_qkv_dim_;
            } else if constexpr (Slot == SlotKind::FullOutput) {
                jmWeight = layer.o_weight_jm;
                inputWidth = model.full_q_dim_;
            } else {
                static_assert(Slot == SlotKind::FfnDown, "Unsupported batched decode projection slot");
                jmWeight = layer.down_weight_jm;
                inputWidth = model.ff_dim_;
            }
            if (jmWeight) {
                model.run_decode_jm_matvec_rows(ctx, input, *jmWeight, inputWidth, outputWidth, output, count);
                return;
            }
        }
        aila::models::ProjectionFor<Slot>(layer).ForwardDecodeRows(ctx, scratch, input, output, count);
    }

    bool TryFusedGateUp(Context& ctx, Layer& layer, Tensor& input, Tensor& output, int width) const {
        if (model.use_decode_ffn_custom_path(1)) {
            model.run_decode_ffn_gate_up_swiglu_custom(ctx, layer, input, output);
            return true;
        }
        if (layer.gate_up_proj.IsNf4()) {
            const Bnb4BitLinear* nf4 = layer.gate_up_proj.AsNf4();
            if (nf4 && nf4->is_standard_nf4_qmap() && nf4->blocksize() == 64 &&
                width >= 4096 && (layer.gate_up_proj.InFeatures() & 511) == 0) {
                return false;
            }
        }
        return layer.gate_up_proj.TryForwardSwiGLU(ctx, input, output, width, 1);
    }

    bool TryFusedGateUpRows(Context& ctx, Layer& layer, Tensor& input, Tensor& output, int rows) const {
        if (rows < 2 || model.ff_dim_ <= 0) return false;
        if (model.use_decode_ffn_custom_path(1) && layer.gate_up_weight_jm) {
            model.run_decode_ffn_gate_up_swiglu_rows(ctx, layer, input, output, rows);
            return true;
        }
        return layer.gate_up_proj.TryForwardSwiGLU(ctx, input, output, model.ff_dim_, rows);
    }

    bool TryFusedGateUpPrefill(Context& ctx, Layer& layer, Buffers& buf, int seq_len) const {
        return layer.gate_up_proj.TryForwardSwiGLU(ctx, buf.normed, buf.gate, model.ff_dim_, seq_len);
    }
};

void Qwen35HybridBackend::ExecuteLayer(
    const LayerPlan& plan, const LayerExecution& execution) {
    aila::models::HybridLayerExecutor::Execute(
        *this, plan, execution, ProjectionPolicy{*this, execution.projection.scratch});
}

bool Qwen35HybridBackend::SupportsDecodeBatch() const noexcept {
    return aila::models::HybridDecodeBatchExecutor::Supported(*this);
}

struct Qwen35HybridBackend::BatchDecodeGraph {
    struct alignas(64) HostBlock {
        aurex::GraphControl ctrl[4]{};
        alignas(64) int32_t conv_heads[4]{};
        alignas(64) aurex::ArgmaxMarginResult argmax_out[4]{};
    };

    int rows = 0;
    const void* logits_ptr = nullptr;
    std::shared_ptr<aurex::Context> aurex_ctx;
    std::shared_ptr<aila::aurex_bridge::DecodeGraphWorkspace> workspace;
    std::unique_ptr<aurex::ExecutableGraph> graph;
#if defined(AILA_HAS_LEVEL_ZERO)
    ze_command_list_handle_t ctrl_cl = nullptr;
#endif
    aurex::GraphControl* d_ctrl = nullptr;
    int32_t* d_conv_heads = nullptr;
    bf16* d_hidden = nullptr;
    HostBlock* host_block = nullptr;
    bf16* host_hidden = nullptr;

    ~BatchDecodeGraph() noexcept {
        if (aurex_ctx) {
            try { aurex_ctx->sync_compute(); } catch (...) {}
        }
#if defined(AILA_HAS_LEVEL_ZERO)
        if (ctrl_cl) {
            (void)zeCommandListDestroy(ctrl_cl);
            ctrl_cl = nullptr;
        }
#endif
        graph.reset();
        workspace.reset();
        aurex_ctx.reset();
    }
};

bool Qwen35HybridBackend::ConsumeLastBatchGraphArgmax(int expectedRows, int32_t* outTokens) {
    return slotManager_ && slotManager_->Argmax().Consume(expectedRows, outTokens);
}

bool Qwen35HybridBackend::TryForwardBatchDecodeGraph(
    Context& ctx, const std::vector<Session*>& sessions,
    const aila::memory::PreparedBatch& prepared,
    const int* tokenIdsDevice, const int* hostTokenIds) {
#if !defined(AILA_HAS_LEVEL_ZERO)
    (void)ctx; (void)sessions; (void)prepared; (void)tokenIdsDevice; (void)hostTokenIds;
    return false;
#else
    const int count = prepared.batch_size;
    if (count < 2 || count > 4) return false;
    static const bool s_q35_batch_graph = aila::env::read_flag("AILA_Q35_BATCH_DECODE_GRAPH", true);
    if (!s_q35_batch_graph || kv_offload_enabled_ || !embed_host_.valid() || !decoderPlan_) return false;
    if (linear_head_dim_ != 128 || cfg_.linear_value_head_dim != 128 || linear_conv_kernel_dim_ != 4) return false;

    for (int r = 0; r < count; ++r) {
        const auto* s = sessions[static_cast<size_t>(r)];
        if (!s || !CanUseDecodeGraph(*s)) return false;
        if (s->embeddingOverrideHiddenSize_ == hidden_size_ && !s->embeddingOverridePositions_.empty()) {
            for (int pos : s->embeddingOverridePositions_) {
                if (pos == s->currentLength_) return false;
            }
        }
        if (s->currentLength_ >= s->Capacity()) return false;
    }

    auto aurex_ctx = ctx.aurex_shared();
    if (!aurex_ctx || !aurex_ctx->ze_compute_queue() || !aurex_ctx->ze_context() || !aurex_ctx->ze_device()) {
        return false;
    }

    if (!batchLogits_.valid()) {
        batchLogits_ = Tensor::allocate(ctx, {4, static_cast<int64_t>(cfg_.vocab_size)});
    }

    int first_lin_cache = -1;
    for (const auto& plan : decoderPlan_->layers) {
        if (plan.kind == LayerKind::DeltaNet && first_lin_cache < 0) {
            first_lin_cache = plan.cacheIndex;
            break;
        }
    }

    aila::memory::BatchIdentityKey cacheKey = prepared.identity_key;
    cacheKey.backend_extra =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(aurex_ctx.get())) ^
        (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(batchLogits_.data())) * 0x9e3779b97f4a7c15ULL);

    auto lookup = batchDecodeGraphCache_.LookupOrPrepareInstall(cacheKey);
    BatchDecodeGraph* bg_ptr = lookup.hit;
    if (bg_ptr && (bg_ptr->aurex_ctx.get() != aurex_ctx.get() ||
                   bg_ptr->logits_ptr != batchLogits_.data() ||
                   !bg_ptr->graph || !bg_ptr->ctrl_cl)) {
        bg_ptr = nullptr;
    }

    if (!bg_ptr) {
        // Evict stale graph (its destructor syncs compute & destroys L0 ctrl_cl) before compiling a new one.
        lookup.evicted.reset();
        try {
            auto bg = std::make_unique<BatchDecodeGraph>();
            bg->rows = count;
            bg->aurex_ctx = aurex_ctx;
            bg->logits_ptr = batchLogits_.data();

            const int H = hidden_size_;
            const size_t max_dim = static_cast<size_t>(std::max({
                H, linear_all_dim_, full_fused_qkv_dim_, full_q_dim_, 2 * ff_dim_}));
            const size_t est_bytes = std::max<size_t>(
                size_t(8) << 20,
                static_cast<size_t>(count) * max_dim * sizeof(bf16) * 24u + (size_t(2) << 20));
            const size_t header_bytes = (sizeof(BatchDecodeGraph::HostBlock) + 63u) & ~size_t(63u);
            const size_t hidden_bytes = static_cast<size_t>(count) * static_cast<size_t>(H) * sizeof(bf16);
            const size_t host_bytes = header_bytes + hidden_bytes;

            std::shared_ptr<aila::aurex_bridge::DecodeGraphWorkspace> ws_slot;
            auto ws = aila::aurex_bridge::DecodeGraphWorkspace::Acquire(
                ctx, ws_slot, aurex_ctx, est_bytes, host_bytes);
            auto* arena = ws->arena.get();

            auto* d_ctrl = static_cast<aurex::GraphControl*>(
                arena->allocate(static_cast<size_t>(count) * sizeof(aurex::GraphControl), 64));
            auto* d_conv_heads = static_cast<int32_t*>(
                arena->allocate(static_cast<size_t>(count) * sizeof(int32_t), 64));
            auto* d_hidden = static_cast<bf16*>(arena->allocate(hidden_bytes, 64));
            auto* d_argmax_scratch = static_cast<int32_t*>(
                arena->allocate(static_cast<size_t>(count) * 320u * sizeof(int32_t), 64));
            auto* d_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
                arena->allocate(static_cast<size_t>(count) * sizeof(aurex::ArgmaxMarginResult), 64));

            auto* host_block = ws->host_block->as<BatchDecodeGraph::HostBlock>();
            new (host_block) BatchDecodeGraph::HostBlock{};
            auto* host_hidden = reinterpret_cast<bf16*>(
                reinterpret_cast<uint8_t*>(host_block) + header_bytes);

            aurex::GraphBuilder gb(*aurex_ctx, *arena);
            const bool use_jm = use_decode_jm_custom_path(1);
            int full_rotary_dim = std::max(2, (int)std::floor(full_head_dim_ * cfg_.rope.partial_rotary_factor));
            full_rotary_dim = std::min(full_head_dim_, full_rotary_dim);
            if (full_rotary_dim & 1) --full_rotary_dim;
            if (full_rotary_dim <= 0) full_rotary_dim = std::min(2, full_head_dim_);

            auto bf16_gemv_weight_ptr = [&](const Projection& proj, const Tensor* jm_weight) -> void* {
                if (use_jm && jm_weight && jm_weight->valid()) {
                    return const_cast<void*>(jm_weight->data());
                }
                const Linear* lin = proj.AsBf16();
                if (lin->gemv_weight().valid()) {
                    return const_cast<void*>(lin->gemv_weight().data());
                }
                return const_cast<void*>(lin->weight()->data());
            };

            auto record_proj = [&](const Projection& proj, const Tensor* jm_weight, aurex::TensorId x) -> aurex::TensorId {
                if (proj.IsBf16()) {
                    auto tW = gb.bind_external(aurex::TensorView::make_2d(
                        bf16_gemv_weight_ptr(proj, jm_weight),
                        proj.OutFeatures(), proj.InFeatures(), aurex::DType::BF16, aurex::BLayout::ColMajorNT));
                    return gb.gemv_bf16(tW, x);
                }
                if (proj.IsMlxAffine()) {
                    const MlxAffineLinear* mlx = proj.AsMlxAffine();
                    auto tW = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                        *const_cast<Tensor*>(mlx->packed_weight_tensor())));
                    auto tS = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                        *const_cast<Tensor*>(mlx->scales_tensor())));
                    auto tB = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                        *const_cast<Tensor*>(mlx->biases_tensor())));
                    return gb.gemv_mlx_affine_bf16(tW, tS, tB, x, mlx->bits(), mlx->group_size());
                }
                const Bnb4BitLinear* nf4 = proj.AsNf4();
                const int bs = nf4->blocksize();
                auto tWp = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(nf4->packed_weight_tensor()->data()),
                    proj.OutFeatures(), proj.InFeatures() / 2, aurex::DType::U8));
                auto tAbs = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(nf4->active_absmax_data()),
                    proj.OutFeatures(), proj.InFeatures() / bs,
                    nf4->has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32));
                aurex::TensorId tQmap{};
                if (!nf4->is_standard_nf4_qmap()) {
                    tQmap = gb.bind_external(aurex::TensorView::make_1d(
                        const_cast<void*>(nf4->quant_map_tensor()->data()), 16, aurex::DType::F32));
                }
                return gb.gemv_nf4_bf16(tWp, tAbs, x, bs, tQmap);
            };

            auto tInitNorm = gb.bind_external(
                aurex::TensorView::make_1d(decoderPlan_->initialNormWeight->data(), H, aurex::DType::BF16));
            auto tHidden = gb.bind_external(
                aurex::TensorView::make_2d(d_hidden, count, H, aurex::DType::BF16));
            auto tNormed = gb.rmsnorm_bf16(tHidden, tInitNorm, cfg_.rms_norm_eps);

            const float gdn_scale = 1.0f / std::sqrt(static_cast<float>(linear_head_dim_));
            const float sdpa_scale = 1.0f / std::sqrt(static_cast<float>(full_head_dim_));
            aurex::Context* actx_raw = aurex_ctx.get();

            for (const auto& plan : decoderPlan_->layers) {
                auto& layer = *plan.layer;
                auto tPostAttnNorm = gb.bind_external(aurex::TensorView::make_1d(
                    layer.post_attn_ln_weight->data(), H, aurex::DType::BF16));
                auto tPostMlpNorm = gb.bind_external(aurex::TensorView::make_1d(
                    plan.postMlpNormWeight->data(), H, aurex::DType::BF16));

                aurex::TensorId tMixerOut;
                if (plan.kind == LayerKind::DeltaNet) {
                    auto tLinAll = record_proj(layer.linear_all_proj, layer.linear_all_weight_jm, tNormed);
                    auto tLinOut = gb.alloc_virtual_2d(count, linear_kv_dim_, aurex::DType::BF16);

                    std::array<float*, 4> r_state{};
                    std::array<float*, 4> r_conv{};
                    for (int r = 0; r < count; ++r) {
                        auto& rc = sessions[static_cast<size_t>(r)]->layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                        r_state[static_cast<size_t>(r)] = rc.linear_state.data_as<float>();
                        r_conv[static_cast<size_t>(r)] = rc.linear_conv_state.data_as<float>();
                    }
                    const bf16* conv_w_ptr = layer.linear_conv1d_weight->data_as<bf16>();
                    const float* norm_w_ptr = layer.linear_norm_weight->data_as<float>();
                    const float* a_log_ptr = layer.linear_A_log->data_as<float>();
                    const bf16* dt_bias_ptr = layer.linear_dt_bias->data_as<bf16>();
                    const int l_all_dim = linear_all_dim_;
                    const int l_kv_dim = linear_kv_dim_;
                    const int l_qh = linear_q_heads_;
                    const int l_vh = linear_kv_heads_;
                    const float eps = cfg_.rms_norm_eps;

                    gb.custom_l0_node(
                        {tLinAll}, {tLinOut},
                        [actx_raw, count, l_all_dim, l_kv_dim, l_qh, l_vh, eps, gdn_scale,
                         conv_w_ptr, norm_w_ptr, a_log_ptr, dt_bias_ptr, r_state, r_conv, d_conv_heads](
                            ze_command_list_handle_t cl,
                            const std::vector<void*>& ins,
                            const std::vector<void*>& outs) {
                            const auto* lin_all_base = static_cast<const bf16*>(ins[0]);
                            auto* lin_out_base = static_cast<bf16*>(outs[0]);
                            for (int r = 0; r < count; ++r) {
                                aurex::l0::append_gdn_decode_esimd_bf16_l0(
                                    *actx_raw, cl,
                                    lin_all_base + static_cast<size_t>(r) * l_all_dim,
                                    conv_w_ptr, norm_w_ptr, a_log_ptr, dt_bias_ptr,
                                    r_state[static_cast<size_t>(r)],
                                    r_conv[static_cast<size_t>(r)],
                                    lin_out_base + static_cast<size_t>(r) * l_kv_dim,
                                    0, &d_conv_heads[r],
                                    l_qh, l_vh, eps, gdn_scale,
                                    /*sigmoid_gate=*/false, /*commit_history=*/false);
                            }
                            if (zeCommandListAppendBarrier(cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                                throw std::runtime_error("Q35 BatchDecodeGraph: GDN barrier failed");
                            }
                            for (int r = 0; r < count; ++r) {
                                aurex::l0::append_gdn_commit_conv_history_esimd_l0(
                                    *actx_raw, cl,
                                    lin_all_base + static_cast<size_t>(r) * l_all_dim,
                                    r_conv[static_cast<size_t>(r)],
                                    0, &d_conv_heads[r],
                                    l_qh, l_vh, /*steps=*/1);
                            }
                        },
                        "q35_batch_gdn");
                    tMixerOut = record_proj(layer.linear_o_proj, layer.linear_o_weight_jm, tLinOut);
                } else {
                    auto tFullQkv = record_proj(layer.qkv_proj, layer.qkv_weight_jm, tNormed);
                    auto tQ = gb.alloc_virtual_2d(count, full_q_dim_, aurex::DType::BF16);
                    auto tGate = gb.alloc_virtual_2d(count, full_q_dim_, aurex::DType::BF16);
                    auto tAttn = gb.alloc_virtual_2d(count, full_q_dim_, aurex::DType::BF16);

                    std::array<void*, 4> r_k{}, r_v{};
                    std::array<int, 4> r_cap{};
                    for (int r = 0; r < count; ++r) {
                        auto& s = *sessions[static_cast<size_t>(r)];
                        auto& rc = s.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                        r_k[static_cast<size_t>(r)] = rc.k.data();
                        r_v[static_cast<size_t>(r)] = rc.v.data();
                        r_cap[static_cast<size_t>(r)] = s.Capacity();
                    }
                    const auto q_norm_v = aurex::TensorView::make_1d(
                        layer.q_norm_weight->data(), full_head_dim_, aurex::DType::BF16);
                    const auto k_norm_v = aurex::TensorView::make_1d(
                        layer.k_norm_weight->data(), full_head_dim_, aurex::DType::BF16);
                    const int fqkv_dim = full_fused_qkv_dim_;
                    const int fq_dim = full_q_dim_;
                    const int fq_heads = full_q_heads_;
                    const int fkv_heads = full_kv_heads_;
                    const int fhead_dim = full_head_dim_;
                    const float rope_theta = cfg_.rope.rope_theta;
                    const float eps = cfg_.rms_norm_eps;

                    gb.custom_l0_node(
                        {tFullQkv}, {tQ, tGate, tAttn},
                        [actx_raw, count, fqkv_dim, fq_dim, fq_heads, fkv_heads, fhead_dim,
                         full_rotary_dim, rope_theta, eps, sdpa_scale,
                         q_norm_v, k_norm_v, r_k, r_v, r_cap, d_ctrl](
                            ze_command_list_handle_t cl,
                            const std::vector<void*>& ins,
                            const std::vector<void*>& outs) {
                            const auto* fqkv_base = static_cast<const bf16*>(ins[0]);
                            auto* q_base = static_cast<bf16*>(outs[0]);
                            auto* gate_base = static_cast<bf16*>(outs[1]);
                            auto* attn_base = static_cast<bf16*>(outs[2]);
                            for (int r = 0; r < count; ++r) {
                                const auto fqkv_v = aurex::TensorView::make_2d(
                                    const_cast<bf16*>(fqkv_base + static_cast<size_t>(r) * fqkv_dim),
                                    1, fqkv_dim, aurex::DType::BF16);
                                const auto kc_v = aurex::TensorView::make_3d(
                                    r_k[static_cast<size_t>(r)], fkv_heads, r_cap[static_cast<size_t>(r)],
                                    fhead_dim, aurex::DType::BF16);
                                const auto vc_v = aurex::TensorView::make_3d(
                                    r_v[static_cast<size_t>(r)], fkv_heads, r_cap[static_cast<size_t>(r)],
                                    fhead_dim, aurex::DType::BF16);
                                const auto q_v = aurex::TensorView::make_2d(
                                    q_base + static_cast<size_t>(r) * fq_dim, 1, fq_dim, aurex::DType::BF16);
                                const auto g_v = aurex::TensorView::make_2d(
                                    gate_base + static_cast<size_t>(r) * fq_dim, 1, fq_dim, aurex::DType::BF16);
                                aurex::l0::append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
                                    *actx_raw, cl, fqkv_v, q_norm_v, k_norm_v, kc_v, vc_v, q_v, g_v,
                                    &d_ctrl[r], fq_heads, fkv_heads, fhead_dim, full_rotary_dim, rope_theta, eps);
                            }
                            if (zeCommandListAppendBarrier(cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                                throw std::runtime_error("Q35 BatchDecodeGraph: QGKV barrier failed");
                            }
                            for (int r = 0; r < count; ++r) {
                                const auto kc_v = aurex::TensorView::make_3d(
                                    r_k[static_cast<size_t>(r)], fkv_heads, r_cap[static_cast<size_t>(r)],
                                    fhead_dim, aurex::DType::BF16);
                                const auto vc_v = aurex::TensorView::make_3d(
                                    r_v[static_cast<size_t>(r)], fkv_heads, r_cap[static_cast<size_t>(r)],
                                    fhead_dim, aurex::DType::BF16);
                                const auto q_v = aurex::TensorView::make_2d(
                                    q_base + static_cast<size_t>(r) * fq_dim, 1, fq_dim, aurex::DType::BF16);
                                const auto a_v = aurex::TensorView::make_2d(
                                    attn_base + static_cast<size_t>(r) * fq_dim, 1, fq_dim, aurex::DType::BF16);
                                aurex::l0::append_sdpa_decode_bf16_ctrl_l0(
                                    *actx_raw, cl, q_v, kc_v, vc_v, a_v,
                                    &d_ctrl[r], fq_heads, fkv_heads, r_cap[static_cast<size_t>(r)], sdpa_scale);
                            }
                        },
                        "q35_batch_full_attn");
                    auto tGated = gb.sigmoid_mul_bf16(tAttn, tGate, tAttn);
                    tMixerOut = record_proj(layer.o_proj, layer.o_weight_jm, tGated);
                }

                tNormed = gb.fused_add_rmsnorm_bf16(
                    tHidden, tMixerOut, tPostAttnNorm, cfg_.rms_norm_eps, tHidden);

                aurex::TensorId tAct;
                if (layer.gate_up_proj.IsNf4()) {
                    const Bnb4BitLinear* nf4 = layer.gate_up_proj.AsNf4();
                    const int bs = nf4->blocksize();
                    auto tWp = gb.bind_external(aurex::TensorView::make_2d(
                        const_cast<void*>(nf4->packed_weight_tensor()->data()),
                        layer.gate_up_proj.OutFeatures(), layer.gate_up_proj.InFeatures() / 2,
                        aurex::DType::U8));
                    auto tAbs = gb.bind_external(aurex::TensorView::make_2d(
                        const_cast<void*>(nf4->active_absmax_data()),
                        layer.gate_up_proj.OutFeatures(), layer.gate_up_proj.InFeatures() / bs,
                        nf4->has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32));
                    aurex::TensorId tQmap{};
                    if (!nf4->is_standard_nf4_qmap()) {
                        tQmap = gb.bind_external(aurex::TensorView::make_1d(
                            const_cast<void*>(nf4->quant_map_tensor()->data()), 16, aurex::DType::F32));
                    }
                    tAct = gb.gemv_nf4_gate_up_swiglu_bf16(tWp, tAbs, tNormed, bs, tQmap);
                } else if (layer.gate_up_proj.IsMlxAffine()) {
                    const MlxAffineLinear* mlx = layer.gate_up_proj.AsMlxAffine();
                    auto tW = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                        *const_cast<Tensor*>(mlx->packed_weight_tensor())));
                    auto tS = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                        *const_cast<Tensor*>(mlx->scales_tensor())));
                    auto tB = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                        *const_cast<Tensor*>(mlx->biases_tensor())));
                    tAct = gb.gemv_mlx_affine_gate_up_swiglu_bf16(
                        tW, tS, tB, tNormed, mlx->bits(), mlx->group_size());
                } else {
                    auto tGu = record_proj(layer.gate_up_proj, layer.gate_up_weight_jm, tNormed);
                    tAct = gb.fused_gate_up_swiglu_bf16(tGu);
                }
                auto tMlpOut = record_proj(layer.down_proj, layer.down_weight_jm, tAct);
                tNormed = gb.fused_add_rmsnorm_bf16(
                    tHidden, tMlpOut, tPostMlpNorm, cfg_.rms_norm_eps, tHidden);
            }

            auto tLogits = gb.bind_external(aurex::TensorView::make_2d(
                batchLogits_.data(), count, cfg_.vocab_size, aurex::DType::BF16));
            if (lm_head_mlx_.valid()) {
                auto tLmW = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(lm_head_mlx_.packed_weight_tensor())));
                auto tLmS = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(lm_head_mlx_.scales_tensor())));
                auto tLmB = gb.bind_external(aila::aurex_bridge::to_tensor_view(
                    *const_cast<Tensor*>(lm_head_mlx_.biases_tensor())));
                gb.gemv_mlx_affine_bf16(tLmW, tLmS, tLmB, tNormed,
                                        lm_head_mlx_.bits(), lm_head_mlx_.group_size(), tLogits);
            } else if (lm_head_q8_enabled_) {
                auto tLmQ8 = gb.bind_external(aurex::TensorView::make_2d(
                    lm_head_q8_weight_.data(), cfg_.vocab_size, H, aurex::DType::I8));
                auto tLmScales = gb.bind_external(aurex::TensorView::make_2d(
                    lm_head_q8_scale_.data(), cfg_.vocab_size, H / 64, aurex::DType::F32));
                gb.gemv_w8a16_bf16(tLmQ8, tLmScales, tNormed, 64, {}, {}, tLogits);
            } else {
                void* lm_w_ptr = lm_head_.gemv_weight().valid()
                    ? const_cast<void*>(lm_head_.gemv_weight().data())
                    : const_cast<void*>(lm_head_.weight()->data());
                auto tLmW = gb.bind_external(aurex::TensorView::make_2d(
                    lm_w_ptr, cfg_.vocab_size, H, aurex::DType::BF16, aurex::BLayout::ColMajorNT));
                gb.gemv_bf16(tLmW, tNormed, tLogits);
            }

            const int vocab_sz = cfg_.vocab_size;
            auto* h_argmax_out = host_block->argmax_out;
            gb.custom_l0_node(
                {tLogits}, {},
                [actx_raw, count, vocab_sz, d_argmax_scratch, d_argmax_out, h_argmax_out](
                    ze_command_list_handle_t cl,
                    const std::vector<void*>& ins,
                    const std::vector<void*>&) {
                    aurex::l0::append_argmax_margin_rows_bf16_l0(
                        *actx_raw, cl,
                        static_cast<const bf16*>(ins[0]),
                        d_argmax_scratch, d_argmax_out, h_argmax_out,
                        count, vocab_sz);
                },
                "q35_batch_argmax");

            auto exec = gb.compile(/*enable_fusion=*/true, /*enable_tier3_jit=*/false);

            ze_command_list_desc_t cl_desc{
                ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, aurex_ctx->compute_ordinal(), 0};
            if (zeCommandListCreate(aurex_ctx->ze_context(), aurex_ctx->ze_device(),
                                    &cl_desc, &bg->ctrl_cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("Q35 BatchDecodeGraph: zeCommandListCreate(ctrl) failed");
            }
            if (zeCommandListAppendMemoryCopy(bg->ctrl_cl, d_ctrl, host_block->ctrl,
                                              static_cast<size_t>(count) * sizeof(aurex::GraphControl),
                                              nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendMemoryCopy(bg->ctrl_cl, d_conv_heads, host_block->conv_heads,
                                              static_cast<size_t>(count) * sizeof(int32_t),
                                              nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendMemoryCopy(bg->ctrl_cl, d_hidden, host_hidden,
                                              hidden_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendBarrier(bg->ctrl_cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListClose(bg->ctrl_cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("Q35 BatchDecodeGraph: ctrl_cl record failed");
            }

            const auto& st = exec.stats();
            AILA_LOG_INFO("[Qwen3.5] Compiled cross-session L0 decode batch graph rows=%d (%s%s): ops=%zu kernels=%zu arena=%.1fKB compile=%.2fms",
                          count, is_nf4_ ? "nf4" : "bf16", lm_head_q8_enabled_ ? "+q8head" : "",
                          st.recorded_ops, st.lowered_kernels,
                          st.arena_bytes_used / 1024.0, st.compile_us / 1000.0);

            bg->workspace = std::move(ws);
            bg->graph = std::make_unique<aurex::ExecutableGraph>(std::move(exec));
            bg->d_ctrl = d_ctrl;
            bg->d_conv_heads = d_conv_heads;
            bg->d_hidden = d_hidden;
            bg->host_block = host_block;
            bg->host_hidden = host_hidden;
            bg_ptr = bg.get();
            batchDecodeGraphCache_.Install(lookup.target_slot, cacheKey, std::move(bg));
        } catch (const std::exception& e) {
            AILA_LOG_WARN("[Qwen3.5] Cross-session L0 decode batch graph build failed (falling back to SYCL): %s", e.what());
            return false;
        }
    }

    auto& bg = *bg_ptr;

    std::array<int, 4> tokenIds{};
    bool drained_sycl = false;
    if (hostTokenIds != nullptr) {
        for (int r = 0; r < count; ++r) tokenIds[static_cast<size_t>(r)] = hostTokenIds[r];
    } else {
        ctx.memcpy_d2h(tokenIds.data(), tokenIdsDevice, static_cast<size_t>(count) * sizeof(int));
        drained_sycl = true;
    }

    bool anyNeedsSync = false;
    for (int r = 0; r < count; ++r) {
        if (sessions[static_cast<size_t>(r)]->graphNeedsSyclSync_) anyNeedsSync = true;
    }
    if (anyNeedsSync && !drained_sycl) {
        ctx.synchronize();
    }

    const int64_t vocab_rows = embed_host_.shape[0];
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
    for (int r = 0; r < count; ++r) {
        const int tid = tokenIds[static_cast<size_t>(r)];
        if (tid < 0 || tid >= vocab_rows) {
            throw std::runtime_error("Qwen35HybridBackend: batch token id outside host embedding table");
        }
        std::memcpy(bg.host_hidden + static_cast<size_t>(r) * hidden_size_,
                    embed_host_.ptr + static_cast<size_t>(tid) * row_bytes, row_bytes);
        auto& s = *sessions[static_cast<size_t>(r)];
        bg.host_block->ctrl[r] = aurex::GraphControl{};
        bg.host_block->ctrl[r].step = s.currentLength_;
        bg.host_block->ctrl[r].seq_len = s.currentLength_ + 1;
        int conv_head = 0;
        if (first_lin_cache >= 0) {
            conv_head = s.layerCaches_[static_cast<size_t>(first_lin_cache)].linear_conv_head;
        }
        bg.host_block->ctrl[r].slots[0] = conv_head;
        bg.host_block->conv_heads[r] = conv_head;
    }

    ze_command_list_handle_t cls[2] = { bg.ctrl_cl, bg.graph->native_command_list() };
    if (zeCommandQueueExecuteCommandLists(bg.aurex_ctx->ze_compute_queue(), 2, cls, nullptr) != ZE_RESULT_SUCCESS) {
        throw std::runtime_error("Qwen35HybridBackend: L0 batch decode execute failed");
    }
    bg.aurex_ctx->sync_compute();

    std::array<aila::memory::BatchArgmaxEntry, aila::memory::kMaxBatchDecodeRows> argmaxEntries{};
    for (int r = 0; r < count; ++r) {
        const auto& ar = bg.host_block->argmax_out[r];
        argmaxEntries[static_cast<size_t>(r)].token_id = ar.index;
        argmaxEntries[static_cast<size_t>(r)].nonfinite = (ar.nonfinite != 0);
    }
    slotManager_->Argmax().Publish(count, argmaxEntries.data(), cfg_.vocab_size);

    ctx.clear_precomputed_argmax();
    ctx.clear_cached_device_token();
    // Commit session lengths and batch slot positions atomically right after GPU sync,
    // before fallible snapshot capture, so an exception can never desync slot positions.
    for (int r = 0; r < count; ++r) {
        auto& s = *sessions[static_cast<size_t>(r)];
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind == LayerKind::DeltaNet) {
                auto& cache = s.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                cache.linear_conv_head = (cache.linear_conv_head + 1) % (linear_conv_kernel_dim_ - 1);
                cache.device_state_dirty = true;
            }
        }
        s.graphNeedsSyclSync_ = false;
        ++s.currentLength_;
    }
    slotManager_->CommitBatch(prepared);
    for (int r = 0; r < count; ++r) {
        auto& s = *sessions[static_cast<size_t>(r)];
        CaptureSnapshot(ctx, s, s.currentLength_, 1);
    }

    batchLogitsView_ = Tensor::view(ctx, batchLogits_.data(),
                                    {count, static_cast<int64_t>(cfg_.vocab_size)},
                                    batchLogits_.dtype());
    return true;
#endif
}

Tensor& Qwen35HybridBackend::ForwardDecodeBatch(
    Context& ctx, const std::vector<Session*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds) {
    if (!sessionOwner_ || !decoderPlan_ || !slotManager_) {
        throw std::logic_error("Qwen35HybridBackend::ForwardDecodeBatch: model is not loaded");
    }
    slotManager_->Argmax().Clear();
    const int count = static_cast<int>(sessions.size());
    if (count < 1 || count > static_cast<int>(aila::memory::kMaxBatchDecodeRows) ||
        !tokenIdsDevice || &ctx != context_) {
        throw std::invalid_argument("Hybrid decode batch requires the model context, token IDs and one to four rows");
    }
    std::array<aila::memory::BatchSlotHandle, aila::memory::kMaxBatchDecodeRows> handles{};
    for (int i = 0; i < count; ++i) {
        if (!sessions[static_cast<size_t>(i)]) {
            throw std::invalid_argument("Hybrid decode batch requires distinct non-null sessions");
        }
        ValidateSession(*sessions[static_cast<size_t>(i)]);
        handles[static_cast<size_t>(i)] = sessions[static_cast<size_t>(i)]->slotHandle_;
    }
    const auto prepared = slotManager_->PrepareBatch(handles.data(), static_cast<size_t>(count));
    if (count == 1) {
        return Forward(ctx, *sessions[0], tokenIdsDevice, 1);
    }
    if (TryForwardBatchDecodeGraph(ctx, sessions, prepared, tokenIdsDevice, hostTokenIds)) {
        return batchLogitsView_;
    }
    const bool grouped = linear_kv_heads_ > linear_q_heads_;
    const bool defaultFastpath = supports_default_grouped_linear_delta_fastpath(
        linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_, std::max(0, linear_conv_kernel_dim_ - 1));
    const bool experimental = policy_.q35_experimental_grouped_linear_gpu;
    const bool forceHost = policy_.q35_force_host_grouped_linear;
    const bool useHost = grouped && (forceHost || (!defaultFastpath && !experimental));
    return aila::models::HybridDecodeBatchExecutor::Execute(
        *this, ctx, sessions, prepared, tokenIdsDevice, ProjectionPolicy{*this, linear_scratch_}, useHost);
}

Tensor& Qwen35HybridBackend::forward(Context& ctx, const int* token_ids_device, int seq_len) {
    return ForwardImpl(ctx, DefaultSession(ctx), token_ids_device, seq_len, false);
}

Tensor& Qwen35HybridBackend::Forward(
    Context& ctx, Session& session, const int* token_ids_device, int seq_len,
    const int* host_token_ids) {
    return ForwardImpl(ctx, session, token_ids_device, seq_len, true, host_token_ids,
                       SnapshotPolicy::ReusablePrefix, false);
}

Tensor& Qwen35HybridBackend::Forward(
    Context& ctx, Session& session, const int* token_ids_device, int seq_len,
    const ForwardOptions& options) {
    return ForwardImpl(ctx, session, token_ids_device, seq_len, true, options.host_token_ids,
                       options.snapshot_policy, options.capture_snapshot);
}

Tensor& Qwen35HybridBackend::ForwardLegacyLogits(
    Context& ctx, Session& session, const int* token_ids_device, int seq_len) {
    return ForwardImpl(ctx, session, token_ids_device, seq_len, false, nullptr,
                       SnapshotPolicy::ReusablePrefix, false);
}

Tensor& Qwen35HybridBackend::ForwardImpl(
    Context& ctx, Session& session, const int* token_ids_device, int seq_len, bool lastTokenOnly,
    const int* host_token_ids, SnapshotPolicy snapshotPolicy, bool forceSnapshot) {
    ctx.clear_precomputed_argmax();
    ValidateSession(session);
    if (&ctx != context_) {
        throw std::invalid_argument(
            "Qwen35HybridBackend::Forward: context does not match the loaded model");
    }
    if (seq_len <= 0 || !token_ids_device) {
        throw std::invalid_argument(
            "Qwen35HybridBackend::Forward: token IDs must be non-null and count positive");
    }
    const int start_pos = session.currentLength_;
    if (seq_len > session.Capacity() - start_pos) {
        throw std::invalid_argument("Qwen35HybridBackend::Forward: context window exceeded");
    }
    const int cached_len = start_pos + seq_len;

    // On 27B-class models (host-offloaded embed or host KV offload), cap single
    // ForwardImpl prefill slices at 256 tokens (unless explicitly overridden via
    // AILA_Q35_PREFILL_CHUNK) so runtime + score + GDN scratch stays within 16 GB
    // physical VRAM and avoids WDDM host-memory eviction cliffs.
    if ((kv_offload_enabled_ || embed_host_.valid()) && seq_len > 256 &&
        (lastTokenOnly || seq_len > 16)) {
        const int max_slice = std::max(16, aila::config::ResolvePrefillChunkSize(256, "AILA_Q35_PREFILL_CHUNK"));
        if (seq_len > max_slice) {
            Tensor* result = nullptr;
            for (int off = 0; off < seq_len; off += max_slice) {
                const int step = std::min(max_slice, seq_len - off);
                const bool is_last_slice = (off + step == seq_len);
                result = &ForwardImpl(ctx, session, token_ids_device + off, step, lastTokenOnly,
                                      host_token_ids ? (host_token_ids + off) : nullptr,
                                      is_last_slice ? snapshotPolicy : SnapshotPolicy::ReusablePrefix,
                                      is_last_slice ? forceSnapshot : false);
            }
            return *result;
        }
    }

    // Zero-rebuild native Level Zero single-token decode graph fast path (Aurex).
    if (seq_len == 1 && !dflash2_capture_.aux_hidden_concat_dev && CanUseDecodeGraph(session) && EnsureDecodeGraph(ctx, session)) {
        int conv_head = 0;
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind == LayerKind::DeltaNet) {
                conv_head = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)].linear_conv_head;
                break;
            }
        }
        aurex::GraphControl ctrl{};
        ctrl.step = start_pos;
        ctrl.seq_len = cached_len;
        ctrl.slots[0] = conv_head;
#if defined(AILA_HAS_LEVEL_ZERO)
        if (session.graphCtrlCmdList_ != nullptr && session.graphHostBlock_ != nullptr) {
            int token_id = 0;
            bool drained_sycl = false;
            if (host_token_ids != nullptr) {
                token_id = host_token_ids[0];
                ctx.clear_cached_device_token();
            } else if (!ctx.consume_cached_device_token(token_ids_device, &token_id)) {
                ctx.memcpy_d2h(&token_id, token_ids_device, sizeof(int));
                drained_sycl = true;
            }
            if (session.graphNeedsSyclSync_) {
                if (!drained_sycl) {
                    ctx.synchronize();
                }
                if (kv_offload_enabled_) {
                    WaitKvWritebacks();
                }
            }
            if (embed_host_.valid()) {
                const int64_t vocab_rows = embed_host_.shape[0];
                if (token_id < 0 || token_id >= vocab_rows) {
                    throw std::runtime_error("Qwen35HybridBackend: token id " + std::to_string(token_id) +
                                             " outside host embedding table");
                }
                const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
                std::memcpy(session.graphHostHidden_,
                            embed_host_.ptr + static_cast<size_t>(token_id) * row_bytes,
                            row_bytes);
            } else {
                if (token_id < 0 || token_id >= cfg_.vocab_size) {
                    throw std::runtime_error("Qwen35HybridBackend: token id " + std::to_string(token_id) +
                                             " outside vocabulary");
                }
                session.graphHostBlock_->token_id = token_id;
            }
            session.graphHostBlock_->ctrl = ctrl;

            ze_command_list_handle_t cls[2] = {
                session.graphCtrlCmdList_,
                session.decodeGraph_->native_command_list()
            };
            if (session.graphUsesKvOffload_) {
                const size_t n_full = full_layer_indices_.size();
                ze_command_list_handle_t copy_cl = session.graphAurexCtx_->ze_copy_imm_list();
                auto ze_ok = [](ze_result_t r, const char* what) {
                    if (r != ZE_RESULT_SUCCESS) {
                        throw std::runtime_error(std::string("Qwen35HybridBackend: L0 kv_offload ") + what + " failed");
                    }
                };
                for (size_t i = 0; i < n_full; ++i) {
                    ze_ok(zeEventHostReset(session.graphKvPrefetchDone_[i]), "reset pref");
                    ze_ok(zeEventHostReset(session.graphKvWritten_[i]), "reset written");
                }
                ze_ok(zeEventHostReset(session.graphKvAllWritebackDone_), "reset all_wb");

                const size_t head_stride =
                    static_cast<size_t>(session.Capacity()) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
                const size_t pref_bytes =
                    static_cast<size_t>(start_pos) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
                const size_t wb_off = pref_bytes;
                const size_t wb_bytes = static_cast<size_t>(full_head_dim_) * sizeof(bf16);

                auto enqueue_prefetch = [&](size_t fi) {
                    const int slot = static_cast<int>(fi & 1u);
                    const auto& plan = decoderPlan_->layers[static_cast<size_t>(full_layer_indices_[fi])];
                    const auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                    if (pref_bytes > 0) {
                        auto* dst_k = static_cast<uint8_t*>(kv_stage_[slot].k.data());
                        auto* dst_v = static_cast<uint8_t*>(kv_stage_[slot].v.data());
                        const auto* src_k = static_cast<const uint8_t*>(cache.host_k_pinned);
                        const auto* src_v = static_cast<const uint8_t*>(cache.host_v_pinned);
                        for (int h = 0; h < full_kv_heads_; ++h) {
                            const size_t off = static_cast<size_t>(h) * head_stride;
                            ze_ok(zeCommandListAppendMemoryCopy(
                                      copy_cl, dst_k + off, src_k + off, pref_bytes, nullptr, 0, nullptr),
                                  "prefetch K");
                            ze_ok(zeCommandListAppendMemoryCopy(
                                      copy_cl, dst_v + off, src_v + off, pref_bytes, nullptr, 0, nullptr),
                                  "prefetch V");
                        }
                    }
                    ze_ok(zeCommandListAppendBarrier(
                              copy_cl, session.graphKvPrefetchDone_[fi], 0, nullptr),
                          "prefetch signal");
                };

                // Prime both ping-pong KV slots on Main Copy Engine before kicking Compute Engine.
                enqueue_prefetch(0);
                if (n_full > 1) {
                    enqueue_prefetch(1);
                }

                ze_ok(zeCommandQueueExecuteCommandLists(
                          session.graphAurexCtx_->ze_compute_queue(), 2, cls, nullptr),
                      "compute execute");

                // Pipeline writeback of slot (fi&1) + prefetch of layer (fi+2) on Main Copy Engine.
                for (size_t fi = 0; fi < n_full; ++fi) {
                    const int slot = static_cast<int>(fi & 1u);
                    const auto& plan = decoderPlan_->layers[static_cast<size_t>(full_layer_indices_[fi])];
                    const auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                    ze_event_handle_t wait_written = session.graphKvWritten_[fi];
                    ze_ok(zeCommandListAppendBarrier(copy_cl, nullptr, 1, &wait_written), "wait written");
                    const auto* src_k = static_cast<const uint8_t*>(kv_stage_[slot].k.data());
                    const auto* src_v = static_cast<const uint8_t*>(kv_stage_[slot].v.data());
                    auto* dst_k = static_cast<uint8_t*>(cache.host_k_pinned);
                    auto* dst_v = static_cast<uint8_t*>(cache.host_v_pinned);
                    for (int h = 0; h < full_kv_heads_; ++h) {
                        const size_t off = static_cast<size_t>(h) * head_stride + wb_off;
                        ze_ok(zeCommandListAppendMemoryCopy(
                                  copy_cl, dst_k + off, src_k + off, wb_bytes, nullptr, 0, nullptr),
                              "writeback K");
                        ze_ok(zeCommandListAppendMemoryCopy(
                                  copy_cl, dst_v + off, src_v + off, wb_bytes, nullptr, 0, nullptr),
                              "writeback V");
                    }
                    if (fi + 2 < n_full) {
                        ze_ok(zeCommandListAppendBarrier(copy_cl, nullptr, 0, nullptr), "wb->pref barrier");
                        enqueue_prefetch(fi + 2);
                    }
                    if (fi + 1 == n_full) {
                        ze_ok(zeCommandListAppendBarrier(
                                  copy_cl, session.graphKvAllWritebackDone_, 0, nullptr),
                              "all_wb signal");
                    }
                }

                ze_ok(zeCommandQueueSynchronize(session.graphAurexCtx_->ze_compute_queue(), UINT64_MAX),
                      "compute sync");
                ze_ok(zeEventHostSynchronize(session.graphKvAllWritebackDone_, UINT64_MAX),
                      "all_wb sync");
            } else {
                const ze_result_t r_exec = zeCommandQueueExecuteCommandLists(
                    session.graphAurexCtx_->ze_compute_queue(), 2, cls, nullptr);
                if (r_exec != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("Qwen35HybridBackend: L0 decode graph execute failed");
                }
                const ze_result_t r_sync = zeCommandQueueSynchronize(
                    session.graphAurexCtx_->ze_compute_queue(), UINT64_MAX);
                if (r_sync != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("Qwen35HybridBackend: L0 decode graph sync failed");
                }
            }
            session.graphNeedsSyclSync_ = false;
            if (session.graphHasArgmax_) {
                ctx.set_precomputed_argmax(
                    buf_.decode_logits.data(), cfg_.vocab_size, session.graphHostBlock_->argmax_out);
            }
        } else
#endif
        {
            if (embed_host_.valid()) {
                Tensor graphHiddenView = Tensor::view(
                    ctx, session.graphHiddenDev_, {1, static_cast<int64_t>(hidden_size_)}, aila::DType::bf16);
                EmbedTokens(ctx, token_ids_device, 1, graphHiddenView, host_token_ids);
            } else {
                ctx.queue().memcpy(session.graphTokenIdDev_, token_ids_device, sizeof(int32_t));
            }
            ctx.synchronize();
            session.decodeGraph_->update_control(ctrl);
            session.decodeGraph_->replay(/*sync=*/true);
            session.graphNeedsSyclSync_ = false;
            if (session.graphHasArgmax_ && session.graphHostBlock_ != nullptr) {
                ctx.set_precomputed_argmax(
                    buf_.decode_logits.data(), cfg_.vocab_size, session.graphHostBlock_->argmax_out);
            }
        }

        const int next_conv_head = (conv_head + 1) % (linear_conv_kernel_dim_ - 1);
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind == LayerKind::DeltaNet) {
                auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                cache.device_state_dirty = true;
                cache.linear_conv_head = next_conv_head;
            }
        }

        if (snapshotPolicy == SnapshotPolicy::ReusablePrefix) {
            CaptureSnapshot(ctx, session, cached_len, 1, forceSnapshot);
        }
        session.currentLength_ = cached_len;
        slotManager_->SyncPosition(session.slotHandle_, cached_len, FirstLinearConvHead(session));
        if (lastTokenOnly) {
            lastTokenLogits_ = Tensor::view(
                ctx, buf_.decode_logits.data(), {1, static_cast<int64_t>(cfg_.vocab_size)}, buf_.decode_logits.dtype());
            return lastTokenLogits_;
        }
        return buf_.decode_logits;
    }

    session.graphNeedsSyclSync_ = true;
    if (seq_len != 1) {
        ctx.clear_cached_device_token();
    }

    const bool s_profile_decode = policy_.q35_profile_decode;
    const bool s_profile_prefill = policy_.q35_profile_prefill;
    const int s_decode_every = std::max(1, policy_.q35_profile_decode_every);
    const int s_prefill_every = std::max(1, policy_.q35_profile_prefill_every);
    const bool s_profile_host_only = policy_.q35_profile_host_only;
    bool profile_decode = (seq_len == 1) && s_profile_decode;
    bool profile_prefill = (seq_len > 1) && s_profile_prefill;
    int profile_every = profile_decode ? s_decode_every : s_prefill_every;
    bool profile_enabled = profile_decode || profile_prefill;
    std::array<double, static_cast<size_t>(ProfileStage::Count)> stage_ms{};
    bool profile_host_only = profile_enabled && s_profile_host_only;
    const StageProfiler time_stage{ctx, stage_ms, profile_enabled, profile_host_only};

    ensure_runtime_buffers(ctx, seq_len);
    if (seq_len > 1) {
        if (start_pos == 0) {
            ensure_prefill_scores(ctx, seq_len);
        } else {
            ensure_incr_prefill_scores(ctx, seq_len, cached_len);
        }
        ensure_gdn_chunk_scratch(ctx, seq_len);
    }

    time_stage(ProfileStage::EmbedNorm, [&] {
        EmbedTokens(ctx, token_ids_device, seq_len, buf_.hidden, host_token_ids);
        if (!session.embeddingOverridePositions_.empty() && session.embeddingOverrideHiddenSize_ == hidden_size_) {
            ApplyContiguousEmbeddingOverrides(
                ctx, session.embeddingOverridePositions_, session.embeddingOverrideValues_,
                start_pos, seq_len, hidden_size_, static_cast<bf16*>(buf_.hidden.data()));
        }
        ops::rms_norm(ctx, buf_.hidden, *decoderPlan_->initialNormWeight, cfg_.rms_norm_eps,
                      buf_.normed, seq_len, hidden_size_);
    });

    int full_rotary_dim = std::max(2, (int)std::floor(full_head_dim_ * cfg_.rope.partial_rotary_factor));
    full_rotary_dim = std::min(full_head_dim_, full_rotary_dim);
    if (full_rotary_dim & 1) --full_rotary_dim;
    if (full_rotary_dim <= 0) full_rotary_dim = std::min(2, full_head_dim_);
    bool debug_layer_stats = policy_.q35_debug_layer_stats;
    int debug_layer_detail_idx = policy_.q35_debug_layer_detail;
    bool debug_linear_compare = policy_.q35_debug_linear_compare;
    int debug_linear_compare_layer = policy_.q35_debug_linear_compare_layer;
    bool grouped_linear_heads = linear_kv_heads_ > linear_q_heads_;
    int linear_conv_rows = std::max(0, linear_conv_kernel_dim_ - 1);
    bool default_grouped_linear_fastpath = supports_default_grouped_linear_delta_fastpath(
        linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_, linear_conv_rows);
    bool experimental_grouped_linear_gpu = policy_.q35_experimental_grouped_linear_gpu;
    bool force_host_grouped_linear = policy_.q35_force_host_grouped_linear;
    bool use_grouped_linear_gpu = grouped_linear_heads && !force_host_grouped_linear &&
                                  (default_grouped_linear_fastpath || experimental_grouped_linear_gpu);
    bool use_host_grouped_linear = grouped_linear_heads && !use_grouped_linear_gpu;

    // A one-token prompt still uses the existing decode kernel fast path.
    const auto phase = seq_len == 1 ? ExecutionPhase::Decode : ExecutionPhase::Prefill;
    if (kv_offload_enabled_ && start_pos > 0 && !full_layer_indices_.empty()) {
        const auto& first_plan = decoderPlan_->layers[static_cast<size_t>(full_layer_indices_[0])];
        PrefetchFullKvSlot(session.layerCaches_[static_cast<size_t>(first_plan.cacheIndex)],
                           /*slot_idx=*/0, session.Capacity(), start_pos);
    }
    size_t full_ordinal = 0;
    for (const auto& plan : decoderPlan_->layers) {
        auto& layer_cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
        const bool staged_full_kv =
            kv_offload_enabled_ && plan.kind == LayerKind::FullAttention && layer_cache.kv_on_host;
        int slot_idx = 0;
        if (staged_full_kv) {
            slot_idx = static_cast<int>(full_ordinal & 1u);
            if (start_pos > 0 && kv_stage_[slot_idx].prefetch_done != sycl::event{}) {
                ctx.queue().ext_oneapi_submit_barrier(
                    std::vector<sycl::event>{kv_stage_[slot_idx].prefetch_done});
            } else if (kv_stage_[slot_idx].writeback_done != sycl::event{}) {
                // On initial prefill (start_pos == 0) no prefetch is issued, so
                // wait for any prior async writeback from this slot before the
                // compute queue overwrites it for a later full-attention layer.
                ctx.queue().ext_oneapi_submit_barrier(
                    std::vector<sycl::event>{kv_stage_[slot_idx].writeback_done});
            }
            if (start_pos > 0 && full_ordinal + 1 < full_layer_indices_.size()) {
                const auto& next_plan =
                    decoderPlan_->layers[static_cast<size_t>(full_layer_indices_[full_ordinal + 1])];
                PrefetchFullKvSlot(session.layerCaches_[static_cast<size_t>(next_plan.cacheIndex)],
                                   static_cast<int>((full_ordinal + 1) & 1u),
                                   session.Capacity(), start_pos);
            }
            layer_cache.k = Tensor::view(ctx, kv_stage_[slot_idx].k.data(),
                                         kv_stage_[slot_idx].k.shape(), kv_stage_[slot_idx].k.dtype());
            layer_cache.v = Tensor::view(ctx, kv_stage_[slot_idx].v.data(),
                                         kv_stage_[slot_idx].v.shape(), kv_stage_[slot_idx].v.dtype());
        }
        struct StageViewGuard {
            LayerCache& cache;
            bool active;
            ~StageViewGuard() {
                if (active) {
                    cache.k = Tensor{};
                    cache.v = Tensor{};
                }
            }
        } stage_guard{layer_cache, staged_full_kv};

        const LayerExecution execution{
            ctx, buf_, layer_cache,
            phase, start_pos, seq_len, cached_len, session.Capacity(), full_rotary_dim,
            static_cast<const int*>(session.mropePosT_.data()),
            static_cast<const int*>(session.mropePosH_.data()),
            static_cast<const int*>(session.mropePosW_.data()),
            session.mropePromptLength_, session.mropeTextPositionDelta_,
            debug_layer_stats, debug_layer_detail_idx,
            debug_linear_compare, debug_linear_compare_layer, use_host_grouped_linear, time_stage,
            {linear_scratch_}
        };
        ExecuteLayer(plan, execution);

        if (staged_full_kv) {
            kv_stage_[slot_idx].compute_done = ctx.queue().ext_oneapi_submit_barrier();
            WritebackFullKvSlot(layer_cache, slot_idx, session.Capacity(), start_pos, seq_len);
            ++full_ordinal;
        }
    }

    int output_rows = 1;
    time_stage(ProfileStage::LmHead, [&] {
        if (seq_len > 1) {
            if (start_pos > 0 && (seq_len <= 16 || dflash2_capture_.linear_inputs_dev != nullptr)) {
                output_rows = seq_len;
                if (!buf_.logits.valid() || buf_.logits.shape(0) < seq_len) {
                    if (buf_.logits.valid()) ctx.synchronize();
                    buf_.logits = Tensor::allocate(ctx, {seq_len, (int64_t)cfg_.vocab_size});
                }
                ForwardLmHead(ctx, buf_.normed, buf_.logits, seq_len);
            } else {
                bf16* last_token_ptr = static_cast<bf16*>(buf_.normed.data()) + (seq_len - 1) * hidden_size_;
                Tensor last_hidden = Tensor::view(ctx, last_token_ptr, {1, (int64_t)hidden_size_});
                ForwardLmHead(ctx, last_hidden, buf_.logits, 1);
            }
        } else {
            if (!buf_.logits.valid() || buf_.logits.shape(0) < 1) {
                buf_.logits = Tensor::allocate(ctx, {1, (int64_t)cfg_.vocab_size});
            }
            ForwardLmHead(ctx, buf_.normed, buf_.logits, 1);
        }
    });
    // Wait for the final layer's KV writeback after queuing lm_head so the
    // copy overlaps with lm_head execution instead of introducing a GPU bubble.
    if (kv_offload_enabled_) {
        WaitKvWritebacks();
    }

    if (profile_enabled) {
        StageProfileTotals& totals = profile_decode ? profile_->decode : profile_->prefill;
        for (size_t i = 0; i < stage_ms.size(); ++i) {
            totals.stage_ms[i] += stage_ms[i];
        }
        totals.calls += 1;
        totals.tokens += profile_decode ? 1 : seq_len;

        if (totals.calls >= profile_every) {
            auto avg = [&](ProfileStage stage) {
                return totals.stage_ms[static_cast<size_t>(stage)] /
                       static_cast<double>(std::max(1, totals.calls));
            };
            auto per_token = [&](ProfileStage stage) {
                return totals.stage_ms[static_cast<size_t>(stage)] /
                       static_cast<double>(std::max(1, totals.tokens));
            };
            double total_ms = 0.0;
            for (double v : totals.stage_ms) total_ms += v;
            if (profile_decode) {
                AILA_LOG_INFO(
                    "[Q35DecodeProfile] tokens=%d total=%.3f embed=%.3f linear_proj=%.3f linear_delta=%.3f linear_o=%.3f "
                    "full_qkv=%.3f full_split=%.3f qk_rope=%.3f kv_copy=%.3f attn=%.3f attn_gate=%.3f full_o=%.3f "
                    "post_attn=%.3f ffn_proj=%.3f ffn_act=%.3f down=%.3f post_mlp=%.3f lm_head=%.3f",
                    totals.tokens,
                    total_ms / static_cast<double>(std::max(1, totals.tokens)),
                    avg(ProfileStage::EmbedNorm),
                    avg(ProfileStage::LinearProj),
                    avg(ProfileStage::LinearDelta),
                    avg(ProfileStage::LinearOProj),
                    avg(ProfileStage::FullQkvProj),
                    avg(ProfileStage::FullSplit),
                    avg(ProfileStage::QkNormRope),
                    avg(ProfileStage::KvCache),
                    avg(ProfileStage::Attention),
                    avg(ProfileStage::AttnGate),
                    avg(ProfileStage::FullOProj),
                    avg(ProfileStage::PostAttnNorm),
                    avg(ProfileStage::FfnProj),
                    avg(ProfileStage::FfnAct),
                    avg(ProfileStage::DownProj),
                    avg(ProfileStage::PostMlpNorm),
                    avg(ProfileStage::LmHead));
            } else {
                AILA_LOG_INFO(
                    "[Q35PrefillProfile] calls=%d tokens=%d total=%.3f total_tok=%.6f "
                    "embed=%.6f linear_proj=%.6f linear_delta=%.6f linear_o=%.6f "
                    "full_qkv=%.6f full_split=%.6f qk_rope=%.6f kv_copy=%.6f attn=%.6f attn_gate=%.6f full_o=%.6f "
                    "post_attn=%.6f ffn_proj=%.6f ffn_act=%.6f down=%.6f post_mlp=%.6f lm_head=%.6f",
                    totals.calls,
                    totals.tokens,
                    total_ms / static_cast<double>(std::max(1, totals.calls)),
                    total_ms / static_cast<double>(std::max(1, totals.tokens)),
                    per_token(ProfileStage::EmbedNorm),
                    per_token(ProfileStage::LinearProj),
                    per_token(ProfileStage::LinearDelta),
                    per_token(ProfileStage::LinearOProj),
                    per_token(ProfileStage::FullQkvProj),
                    per_token(ProfileStage::FullSplit),
                    per_token(ProfileStage::QkNormRope),
                    per_token(ProfileStage::KvCache),
                    per_token(ProfileStage::Attention),
                    per_token(ProfileStage::AttnGate),
                    per_token(ProfileStage::FullOProj),
                    per_token(ProfileStage::PostAttnNorm),
                    per_token(ProfileStage::FfnProj),
                    per_token(ProfileStage::FfnAct),
                    per_token(ProfileStage::DownProj),
                    per_token(ProfileStage::PostMlpNorm),
                    per_token(ProfileStage::LmHead));
            }
            totals.reset();
        }
    }

    if (snapshotPolicy == SnapshotPolicy::ReusablePrefix) {
        CaptureSnapshot(ctx, session, cached_len, seq_len, forceSnapshot);
    }
    session.currentLength_ = cached_len;
    slotManager_->SyncPosition(session.slotHandle_, cached_len, FirstLinearConvHead(session));
    if (lastTokenOnly) {
        auto* last = static_cast<bf16*>(buf_.logits.data()) +
            static_cast<size_t>(output_rows - 1) * static_cast<size_t>(cfg_.vocab_size);
        lastTokenLogits_ = Tensor::view(
            ctx, last, {1, static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
        return lastTokenLogits_;
    }
    return buf_.logits;
}

void Qwen35HybridBackend::CaptureSnapshot(
    Context& ctx, Session& session, int nextLength, int tokenCount, bool force) {
    if (!decoderPlan_->hasRecurrentLayers ||
        (session.boundedSnapshots_ && session.maxSnapshots_ == 0)) {
        return;
    }
    int step = policy_.q35_prefill_step;
    if (!has_explicit_policy_) {
        const int env_step = aila::env::read_int("AILA_Q35_PREFILL_STEP", 0);
        if (env_step > 0) {
            step = env_step;
        } else if (aila::env::g_q35_prefill_step_override > 0) {
            step = aila::env::g_q35_prefill_step_override;
        }
    }
    if (step <= 0) step = 64;
    if (!force && tokenCount <= 1 && nextLength % step != 0) return;

    // Preserve the existing checkpoint boundary. No per-layer synchronization
    // is introduced into normal execution.
    ctx.synchronize();
    auto& snapshots = session.snapshots_;
    StateSnapshot recycled{};
    bool has_recycled = false;
    if (session.boundedSnapshots_ && snapshots.find(nextLength) == snapshots.end() &&
        snapshots.size() >= session.maxSnapshots_) {
        const auto oldest = std::min_element(
            snapshots.begin(), snapshots.end(),
            [](const auto& left, const auto& right) { return left.first < right.first; });
        recycled = std::move(oldest->second);
        has_recycled = true;
        snapshots.erase(oldest);
    }
    // Evict before copying so snapshot payload never briefly exceeds its quota.
    auto& snapshot = snapshots[nextLength];
    if (has_recycled) {
        snapshot = std::move(recycled);
    }
    try {
        snapshot.layers.resize(session.layerCaches_.size());
        bool any_d2h = false;
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind != LayerKind::DeltaNet) continue;
            const auto index = static_cast<size_t>(plan.cacheIndex);
            auto& cache = session.layerCaches_[index];
            if (cache.device_state_dirty) {
                if (!cache.host_linear_state.empty() && cache.linear_state.valid()) {
                    ctx.memcpy_d2h_async(cache.host_linear_state.data(), cache.linear_state.data(),
                                         cache.host_linear_state.size() * sizeof(float));
                    any_d2h = true;
                }
                if (!cache.host_linear_conv_state.empty() && cache.linear_conv_state.valid()) {
                    ctx.memcpy_d2h_async(cache.host_linear_conv_state.data(), cache.linear_conv_state.data(),
                                         cache.host_linear_conv_state.size() * sizeof(float));
                    any_d2h = true;
                }
            }
        }
        if (any_d2h) {
            ctx.synchronize();
        }
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind != LayerKind::DeltaNet) continue;
            const auto index = static_cast<size_t>(plan.cacheIndex);
            auto& cache = session.layerCaches_[index];
            cache.device_state_dirty = false;
            auto& dst_state = snapshot.layers[index].linear_state_host;
            dst_state.resize(cache.host_linear_state.size());
            if (!cache.host_linear_state.empty()) {
                std::memcpy(dst_state.data(), cache.host_linear_state.data(),
                            cache.host_linear_state.size() * sizeof(float));
            }
            auto& dst_conv = snapshot.layers[index].linear_conv_state_host;
            dst_conv.resize(cache.host_linear_conv_state.size());
            if (!cache.host_linear_conv_state.empty()) {
                std::memcpy(dst_conv.data(), cache.host_linear_conv_state.data(),
                            cache.host_linear_conv_state.size() * sizeof(float));
            }
            snapshot.layers[index].linear_conv_head = cache.linear_conv_head;
        }
    } catch (...) {
        // Ensure any in-flight D2H into Session host mirrors has drained before unwinding.
        try { ctx.synchronize(); } catch (...) {}
        // A partial snapshot must never become a valid rollback checkpoint.
        snapshots.erase(nextLength);
        throw;
    }
}

void Qwen35HybridBackend::reset() {
    if (defaultSession_) Reset(*defaultSession_);
}

bool Qwen35HybridBackend::truncate_kv_cache(int new_len) {
    // Preserve the legacy bool API: a larger requested length is a no-op;
    // resetting/failing to find a recurrent checkpoint reports false.
    if (new_len >= get_current_context_len()) return true;
    if (new_len <= 0) {
        reset();
        return false;
    }
    return Truncate(*defaultSession_, new_len) > 0;
}

void Qwen35HybridBackend::Reset(Session& session) {
    ValidateSession(session);
    WaitKvWritebacks();
    session.context_->synchronize();
    session.InvalidateDecodeGraph();
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
    session.mropePosT_ = Tensor();
    session.mropePosH_ = Tensor();
    session.mropePosW_ = Tensor();
    session.mropePromptLength_ = 0;
    session.mropeTextPositionDelta_ = 0;
    session.snapshots_.clear();
    for (auto& cache : session.layerCaches_) {
        if (cache.linear_state.valid()) {
            session.context_->queue().memset(
                cache.linear_state.data(), 0, cache.linear_state.size_bytes());
        }
        if (cache.linear_conv_state.valid()) {
            session.context_->queue().memset(
                cache.linear_conv_state.data(), 0, cache.linear_conv_state.size_bytes());
        }
        std::fill(cache.host_linear_state.begin(), cache.host_linear_state.end(), 0.0f);
        std::fill(cache.host_linear_conv_state.begin(), cache.host_linear_conv_state.end(), 0.0f);
        cache.device_state_dirty = false;
        cache.linear_conv_head = 0;
    }
    session.graphNeedsSyclSync_ = true;
    session.currentLength_ = 0;
    slotManager_->ResetSlot(session.slotHandle_);
}

int Qwen35HybridBackend::Truncate(Session& session, int newLength) {
    ValidateSession(session);
    if (newLength < 0 || newLength > session.CurrentLength()) {
        throw std::invalid_argument(
            "Qwen35HybridBackend::Truncate: length must be between zero and the current length");
    }
    if (newLength == session.CurrentLength()) return newLength;
    if (newLength == 0) {
        Reset(session);
        return 0;
    }
    if (!decoderPlan_->hasRecurrentLayers) {
        session.currentLength_ = newLength;
        slotManager_->TruncateSlot(session.slotHandle_, newLength, 0);
        return newLength;
    }

    int bestCheckpoint = -1;
    for (const auto& [length, snapshot] : session.snapshots_) {
        if (length <= newLength && length > bestCheckpoint) bestCheckpoint = length;
    }
    if (bestCheckpoint < 0) {
        AILA_LOG_WARN(
            "[Qwen35HybridBackend] No suitable checkpoint found for truncate to %d, falling back to full reset",
            newLength);
        Reset(session);
        return 0;
    }

    // Host mirrors may be borrowed by earlier asynchronous operations.
    WaitKvWritebacks();
    session.context_->synchronize();
    const auto& snapshot = session.snapshots_.at(bestCheckpoint);
    for (const auto& plan : decoderPlan_->layers) {
        if (plan.kind != LayerKind::DeltaNet) continue;
        const auto index = static_cast<size_t>(plan.cacheIndex);
        auto& cache = session.layerCaches_[index];
        const auto& saved = snapshot.layers[index];
        std::copy(saved.linear_state_host.begin(), saved.linear_state_host.end(),
                  cache.host_linear_state.begin());
        std::copy(saved.linear_conv_state_host.begin(), saved.linear_conv_state_host.end(),
                  cache.host_linear_conv_state.begin());
        cache.linear_conv_head = saved.linear_conv_head;
        if (cache.linear_state.valid() && !cache.host_linear_state.empty()) {
            session.context_->queue().memcpy(
                cache.linear_state.data(), cache.host_linear_state.data(),
                cache.host_linear_state.size() * sizeof(float));
        }
        if (cache.linear_conv_state.valid() && !cache.host_linear_conv_state.empty()) {
            session.context_->queue().memcpy(
                cache.linear_conv_state.data(), cache.host_linear_conv_state.data(),
                cache.host_linear_conv_state.size() * sizeof(float));
        }
        cache.device_state_dirty = false;
    }
    // Drain once after all uploads, even if layer zero is a full-attention layer.
    // Returning only after the host borrows end makes immediate reset/destruction safe.
    session.context_->synchronize();
    session.currentLength_ = bestCheckpoint;
    slotManager_->TruncateSlot(session.slotHandle_, bestCheckpoint, FirstLinearConvHead(session));
    for (auto it = session.snapshots_.begin(); it != session.snapshots_.end();) {
        if (it->first > bestCheckpoint) it = session.snapshots_.erase(it);
        else ++it;
    }
    AILA_LOG_INFO(
        "[Qwen35HybridBackend] Restored Mamba recurrent state from checkpoint %d (requested truncate to %d)",
        bestCheckpoint, newLength);
    return bestCheckpoint;
}

bool Qwen35HybridBackend::ValidateAndEstimateSessionMemory(
    const ModelSpec& spec, int& maxSeqLen, size_t maxRecurrentSnapshots,
    bool useInt8Kv, int& outVocabSize,
    aila::memory::SessionMemoryReservation& outReservation,
    std::string* errorMessage) const {
    (void)useInt8Kv;
    const auto& config = spec.qwen35_text;
    if (!is_supported_qwen35_hybrid_text_spec(config)) {
        if (errorMessage) *errorMessage = "Unsupported Qwen3.5 Hybrid dimensions";
        return false;
    }
    if (config.vocab_size <= 0 || config.max_position_embeddings <= 0) {
        if (errorMessage) *errorMessage = "Invalid Qwen3.5 vocabulary or context capacity";
        return false;
    }
    maxSeqLen = std::min(maxSeqLen, config.max_position_embeddings);
    outReservation = aila::memory::qwen35_session_memory(
        config, maxSeqLen, maxRecurrentSnapshots);
    outVocabSize = config.vocab_size;
    return true;
}

void Qwen35HybridBackend::UpdatePostLoadSessionMemory(
    const ModelSpec& spec, int maxSeqLen, size_t maxRecurrentSnapshots,
    bool useInt8Kv, aila::memory::SessionMemoryReservation& ioReservation) const {
    (void)useInt8Kv;
    ioReservation = aila::memory::qwen35_session_memory(
        spec.qwen35_text, maxSeqLen, maxRecurrentSnapshots, KvOffloadEnabled());
}

Tensor& Qwen35HybridBackend::ForwardDecodeBatchSessions(
    Context& ctx, const std::vector<IBackendSession*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds,
    bool skipLogitsD2DIfL0Argmax) {
    (void)skipLogitsD2DIfL0Argmax;
    std::vector<Session*> typed;
    typed.reserve(sessions.size());
    for (auto* s : sessions) {
        typed.push_back(static_cast<Session*>(s));
    }
    return ForwardDecodeBatch(ctx, typed, tokenIdsDevice, hostTokenIds);
}

bool Qwen35HybridBackend::LoadVisionEncoder(
    Context& ctx, ModelWeights& weights, const ModelSpec& spec,
    const std::string& modelDir, const char* logPrefix,
    bool requireImageTokenId) {
    ReleaseVisionEncoder();
    const char* prefix = (logPrefix && logPrefix[0] != '\0') ? logPrefix : "[Vision]";
    const bool skip = aila::config::ResolveSkipVision("AILA_Q35_SKIP_VISION");
    if (skip) {
        AILA_LOG_INFO("%s Qwen3.5 vision encoder skipped via AILA_Q35_SKIP_VISION=1", prefix);
        return false;
    }
    if (!spec.vision.enabled) {
        return false;
    }
    auto encoder = std::make_unique<aila::vision::Qwen35VisionEncoder>();
    std::string vision_error;
    try {
        const bool loaded = encoder->load(ctx, weights, spec, modelDir, &vision_error);
        const bool ready = loaded &&
            (!requireImageTokenId || (encoder->ready() && spec.vision.image_token_id >= 0));
        if (ready) {
            vision_encoder_ = std::move(encoder);
            vision_image_token_id_ = spec.vision.image_token_id;
            if (requireImageTokenId) {
                AILA_LOG_INFO("%s Qwen3.5 vision encoder ready (out_hidden=%d image_token_id=%d)",
                              prefix, vision_encoder_->out_hidden_size(), vision_image_token_id_);
            } else {
                AILA_LOG_INFO("%s Qwen3.5 vision encoder loaded (out_hidden=%d)",
                              prefix, vision_encoder_->out_hidden_size());
            }
            return true;
        }
        AILA_LOG_WARN("%s Qwen3.5 vision encoder unavailable, falling back to text-only: %s",
                      prefix, vision_error.empty() ? "invalid vision config" : vision_error.c_str());
        encoder.reset();
        ctx.synchronize();
        weights.erase_with_prefix("model.visual.");
        weights.erase_with_prefix("visual.");
    } catch (const sycl::exception&) {
        throw;
    } catch (const aurex::AurexException&) {
        throw;
    } catch (const std::exception& ex) {
        AILA_LOG_WARN("%s Qwen3.5 vision encoder load failed, falling back to text-only: %s",
                      prefix, ex.what());
        encoder.reset();
        ctx.synchronize();
        weights.erase_with_prefix("model.visual.");
        weights.erase_with_prefix("visual.");
    }
    return false;
}

bool Qwen35HybridBackend::PrefersLazyWeights(const ModelSpec& spec, bool hasLora) const noexcept {
    return spec.is_bitsandbytes_4bit() || spec.is_mlx_affine() || !hasLora;
}

bool Qwen35HybridBackend::IncludeVisualInLazyWeights(const ModelSpec& spec) const noexcept {
    return spec.vision.enabled && !aila::config::ResolveSkipVision("AILA_Q35_SKIP_VISION");
}

size_t Qwen35HybridBackend::ReleaseUnusedWeightShards(ModelWeights& weights, bool hasMtp) const {
    (void)hasMtp;
    std::vector<std::string> keep_prefixes;
    if (HasHostEmbedding()) {
        keep_prefixes.emplace_back("model.language_model.embed_tokens.weight");
    }
    const size_t released_shards = weights.release_unused_shards(keep_prefixes);
    if (released_shards > 0) {
        AILA_LOG_INFO("[Qwen3.5] Released %zu unused safetensors shard mapping(s)",
                      released_shards);
    }
    return released_shards;
}

bool Qwen35HybridBackend::DefaultInitWarmupEnabled(const ModelSpec& spec) const noexcept {
    return is_supported_qwen35_hybrid_text_spec(spec.qwen35_text);
}

// ---------------------------------------------------------------------------
// IStateSnapshotCapability (Qwen3.5 Hybrid: FullAttention KV + DeltaNet + Checkpoints)
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kQ35SnapMagic = 0x51333553u; // "Q35S"
constexpr uint32_t kQ35SnapCodecVersion = 1u;

struct Q35SnapMainHeader {
    uint32_t magic = kQ35SnapMagic;
    uint32_t version = kQ35SnapCodecVersion;
    uint32_t currentLength = 0;
    uint32_t numLayers = 0;
    uint32_t fullKvHeads = 0;
    uint32_t fullHeadDim = 0;
    uint32_t linearKvHeads = 0;
    uint32_t linearHeadDim = 0;
    uint32_t linearValueHeadDim = 0;
    uint32_t linearConvKernel = 0;
    uint32_t linearConvChannels = 0;
    uint32_t kvElementBytes = 2;
};

struct Q35SnapLayerHeader {
    uint32_t layerIndex = 0;
    uint32_t kind = 0; // 0=FullAttention, 1=DeltaNet, 2=LegacyLinear
    int32_t linearConvHead = 0;
    uint32_t reserved = 0;
    uint64_t bytesA = 0; // FullAttention: K bytes; DeltaNet: linear_state bytes
    uint64_t bytesB = 0; // FullAttention: V bytes; DeltaNet: conv_state bytes
};

struct Q35SnapCheckpointHeader {
    uint32_t length = 0;
    uint32_t numDeltaLayers = 0;
};

struct Q35SnapCheckpointLayerHeader {
    uint32_t layerIndex = 0;
    int32_t linearConvHead = 0;
    uint64_t stateBytes = 0;
    uint64_t convBytes = 0;
};

} // namespace

StateSnapshotDescriptor Qwen35HybridBackend::DescribeStateSnapshot(
    const IBackendSession& baseSession) const {
    const auto& session = dynamic_cast<const Session&>(baseSession);
    const bool hasVisionMrope =
        session.mropePromptLength_ > 0 ||
        session.mropeTextPositionDelta_ != 0 ||
        !session.embeddingOverridePositions_.empty() ||
        session.mropePosT_.valid() || session.mropePosH_.valid() || session.mropePosW_.valid();
    StateSnapshotDescriptor desc;
    desc.supported = (decoderPlan_ != nullptr) && !hasVisionMrope;
    desc.modelFamilyId = static_cast<uint32_t>(ModelFamily::Qwen35Hybrid);
    desc.familyCodecVersion = kQ35SnapCodecVersion;
    desc.numLayers = static_cast<uint32_t>(layers_.size());
    desc.kvDtype = legacyQuantizedKv_ ? aila::state::StateKvDtype::Fp8E4M3 : aila::state::StateKvDtype::Bf16;
    if (!decoderPlan_ || !decoderPlan_->hasRecurrentLayers) {
        desc.truncationMode = aila::state::StateTruncationMode::Arbitrary;
    } else {
        desc.truncationMode = aila::state::StateTruncationMode::Checkpoints;
        desc.checkpointLengths.reserve(session.snapshots_.size());
        for (const auto& [len, _] : session.snapshots_) {
            if (len > 0 && len <= session.currentLength_) {
                desc.checkpointLengths.push_back(static_cast<uint32_t>(len));
            }
        }
        std::sort(desc.checkpointLengths.begin(), desc.checkpointLengths.end());
    }

    size_t est = sizeof(Q35SnapMainHeader);
    const size_t elemBytes = legacyQuantizedKv_ ? 1u : sizeof(bf16);
    const size_t validToks = static_cast<size_t>(std::max(0, session.currentLength_));
    if (decoderPlan_) {
        for (const auto& plan : decoderPlan_->layers) {
            const auto idx = static_cast<size_t>(plan.cacheIndex);
            if (idx >= session.layerCaches_.size()) continue;
            const auto& cache = session.layerCaches_[idx];
            est = aila::state::CheckedAddSize(est, sizeof(Q35SnapLayerHeader));
            if (plan.kind == LayerKind::DeltaNet) {
                est = aila::state::CheckedAddSize(est, cache.host_linear_state.size() * sizeof(float));
                est = aila::state::CheckedAddSize(est, cache.host_linear_conv_state.size() * sizeof(float));
            } else {
                const bool legacyLin = plan.kind == LayerKind::LegacyLinearAttention;
                const size_t kHeads = static_cast<size_t>(legacyLin ? linear_q_heads_ : full_kv_heads_);
                const size_t vHeads = static_cast<size_t>(legacyLin ? linear_kv_heads_ : full_kv_heads_);
                const size_t kDim = static_cast<size_t>(legacyLin ? linear_head_dim_ : full_head_dim_);
                const size_t vDim = static_cast<size_t>(legacyLin ? cfg_.linear_value_head_dim : full_head_dim_);
                est = aila::state::CheckedAddSize(est, kHeads * validToks * kDim * elemBytes);
                est = aila::state::CheckedAddSize(est, vHeads * validToks * vDim * elemBytes);
            }
        }
    }
    for (const auto& [len, snap] : session.snapshots_) {
        if (len <= 0 || len > session.currentLength_) continue;
        est = aila::state::CheckedAddSize(est, sizeof(Q35SnapCheckpointHeader));
        for (const auto& ls : snap.layers) {
            if (ls.linear_state_host.empty() && ls.linear_conv_state_host.empty()) continue;
            est = aila::state::CheckedAddSize(est, sizeof(Q35SnapCheckpointLayerHeader));
            est = aila::state::CheckedAddSize(est, ls.linear_state_host.size() * sizeof(float));
            est = aila::state::CheckedAddSize(est, ls.linear_conv_state_host.size() * sizeof(float));
        }
    }
    desc.estimatedPayloadBytes = est;
    return desc;
}

void Qwen35HybridBackend::ExportModelSections(Context& ctx,
                                              IBackendSession& baseSession,
                                              aila::state::StateEnvelopeBuilder& builder) {
    auto& session = dynamic_cast<Session&>(baseSession);
    ValidateSession(session);
    if (!decoderPlan_) {
        throw std::logic_error("Qwen35HybridBackend::ExportStateSections: model is not loaded");
    }
    if (session.mropePromptLength_ > 0 || session.mropeTextPositionDelta_ != 0 ||
        !session.embeddingOverridePositions_.empty() ||
        session.mropePosT_.valid() || session.mropePosH_.valid() || session.mropePosW_.valid()) {
        throw std::invalid_argument("Qwen35HybridBackend::ExportStateSections: vision/M-RoPE sessions are not supported");
    }
    WaitKvWritebacks();
    ctx.synchronize();

    const int validToks = std::max(0, session.currentLength_);
    const size_t elemBytes = legacyQuantizedKv_ ? 1u : sizeof(bf16);

    Q35SnapMainHeader hdr;
    hdr.currentLength = static_cast<uint32_t>(validToks);
    hdr.numLayers = static_cast<uint32_t>(layers_.size());
    hdr.fullKvHeads = static_cast<uint32_t>(full_kv_heads_);
    hdr.fullHeadDim = static_cast<uint32_t>(full_head_dim_);
    hdr.linearKvHeads = static_cast<uint32_t>(linear_kv_heads_);
    hdr.linearHeadDim = static_cast<uint32_t>(linear_head_dim_);
    hdr.linearValueHeadDim = static_cast<uint32_t>(cfg_.linear_value_head_dim);
    hdr.linearConvKernel = static_cast<uint32_t>(linear_conv_kernel_dim_);
    hdr.linearConvChannels = static_cast<uint32_t>(linear_conv_channels_);
    hdr.kvElementBytes = static_cast<uint32_t>(elemBytes);

    // Sync any dirty GPU DeltaNet states to host mirrors before streaming.
    bool syncedAnyDelta = false;
    for (const auto& plan : decoderPlan_->layers) {
        if (plan.kind != LayerKind::DeltaNet) continue;
        auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
        if (cache.device_state_dirty) {
            if (cache.linear_state.valid() && !cache.host_linear_state.empty()) {
                ctx.queue().memcpy(cache.host_linear_state.data(), cache.linear_state.data(),
                                   cache.host_linear_state.size() * sizeof(float));
                syncedAnyDelta = true;
            }
            if (cache.linear_conv_state.valid() && !cache.host_linear_conv_state.empty()) {
                ctx.queue().memcpy(cache.host_linear_conv_state.data(), cache.linear_conv_state.data(),
                                   cache.host_linear_conv_state.size() * sizeof(float));
                syncedAnyDelta = true;
            }
            cache.device_state_dirty = false;
        }
    }
    if (syncedAnyDelta) {
        ctx.synchronize();
    }

    builder.BeginSection(aila::state::StateSectionKind::MainLayerState, 0);
    builder.WriteSectionBytes(&hdr, sizeof(hdr));

    std::vector<uint8_t> staging;
    for (const auto& plan : decoderPlan_->layers) {
        const auto idx = static_cast<size_t>(plan.cacheIndex);
        auto& cache = session.layerCaches_[idx];
        Q35SnapLayerHeader lh;
        lh.layerIndex = static_cast<uint32_t>(idx);
        if (plan.kind == LayerKind::DeltaNet) {
            lh.kind = 1u;
            lh.linearConvHead = cache.linear_conv_head;
            lh.bytesA = cache.host_linear_state.size() * sizeof(float);
            lh.bytesB = cache.host_linear_conv_state.size() * sizeof(float);
            builder.WriteSectionBytes(&lh, sizeof(lh));
            if (lh.bytesA > 0) builder.WriteSectionBytes(cache.host_linear_state.data(), static_cast<size_t>(lh.bytesA));
            if (lh.bytesB > 0) builder.WriteSectionBytes(cache.host_linear_conv_state.data(), static_cast<size_t>(lh.bytesB));
        } else {
            const bool legacyLin = plan.kind == LayerKind::LegacyLinearAttention;
            lh.kind = legacyLin ? 2u : 0u;
            const size_t kHeads = static_cast<size_t>(legacyLin ? linear_q_heads_ : full_kv_heads_);
            const size_t vHeads = static_cast<size_t>(legacyLin ? linear_kv_heads_ : full_kv_heads_);
            const size_t kDim = static_cast<size_t>(legacyLin ? linear_head_dim_ : full_head_dim_);
            const size_t vDim = static_cast<size_t>(legacyLin ? cfg_.linear_value_head_dim : full_head_dim_);
            const size_t kHeadRowBytes = static_cast<size_t>(validToks) * kDim * elemBytes;
            const size_t vHeadRowBytes = static_cast<size_t>(validToks) * vDim * elemBytes;
            lh.bytesA = kHeads * kHeadRowBytes;
            lh.bytesB = vHeads * vHeadRowBytes;
            builder.WriteSectionBytes(&lh, sizeof(lh));

            if (validToks > 0) {
                const size_t cap = static_cast<size_t>(session.capacity_);
                if (!legacyLin && cache.kv_on_host && cache.host_k_pinned && cache.host_v_pinned) {
                    const uint8_t* kBase = static_cast<const uint8_t*>(cache.host_k_pinned);
                    const uint8_t* vBase = static_cast<const uint8_t*>(cache.host_v_pinned);
                    for (size_t h = 0; h < kHeads; ++h) {
                        builder.WriteSectionBytes(kBase + h * cap * kDim * elemBytes, kHeadRowBytes);
                    }
                    for (size_t h = 0; h < vHeads; ++h) {
                        builder.WriteSectionBytes(vBase + h * cap * vDim * elemBytes, vHeadRowBytes);
                    }
                } else {
                    const size_t needStaging = std::max(kHeadRowBytes, vHeadRowBytes);
                    if (staging.size() < needStaging) staging.resize(needStaging);
                    const uint8_t* kDev = static_cast<const uint8_t*>(cache.k.data());
                    const uint8_t* vDev = static_cast<const uint8_t*>(cache.v.data());
                    for (size_t h = 0; h < kHeads; ++h) {
                        ctx.queue().memcpy(staging.data(), kDev + h * cap * kDim * elemBytes, kHeadRowBytes).wait();
                        builder.WriteSectionBytes(staging.data(), kHeadRowBytes);
                    }
                    for (size_t h = 0; h < vHeads; ++h) {
                        ctx.queue().memcpy(staging.data(), vDev + h * cap * vDim * elemBytes, vHeadRowBytes).wait();
                        builder.WriteSectionBytes(staging.data(), vHeadRowBytes);
                    }
                }
            }
        }
    }
    builder.EndSection();

    if (decoderPlan_->hasRecurrentLayers && !session.snapshots_.empty()) {
        std::vector<int> ckKeys;
        ckKeys.reserve(session.snapshots_.size());
        for (const auto& [len, _] : session.snapshots_) {
            if (len > 0 && len <= validToks) ckKeys.push_back(len);
        }
        std::sort(ckKeys.begin(), ckKeys.end());
        if (!ckKeys.empty()) {
            builder.BeginSection(aila::state::StateSectionKind::RecurrentCheckpoints, 0);
            const uint32_t ckCount = static_cast<uint32_t>(ckKeys.size());
            builder.WriteSectionBytes(&ckCount, sizeof(ckCount));
            for (int ckLen : ckKeys) {
                const auto& snap = session.snapshots_.at(ckLen);
                uint32_t deltaCount = 0;
                for (const auto& plan : decoderPlan_->layers) {
                    if (plan.kind == LayerKind::DeltaNet &&
                        static_cast<size_t>(plan.cacheIndex) < snap.layers.size()) {
                        ++deltaCount;
                    }
                }
                Q35SnapCheckpointHeader ch;
                ch.length = static_cast<uint32_t>(ckLen);
                ch.numDeltaLayers = deltaCount;
                builder.WriteSectionBytes(&ch, sizeof(ch));
                for (const auto& plan : decoderPlan_->layers) {
                    if (plan.kind != LayerKind::DeltaNet) continue;
                    const auto idx = static_cast<size_t>(plan.cacheIndex);
                    if (idx >= snap.layers.size()) continue;
                    const auto& ls = snap.layers[idx];
                    Q35SnapCheckpointLayerHeader clh;
                    clh.layerIndex = static_cast<uint32_t>(idx);
                    clh.linearConvHead = ls.linear_conv_head;
                    clh.stateBytes = ls.linear_state_host.size() * sizeof(float);
                    clh.convBytes = ls.linear_conv_state_host.size() * sizeof(float);
                    builder.WriteSectionBytes(&clh, sizeof(clh));
                    if (clh.stateBytes > 0) {
                        builder.WriteSectionBytes(ls.linear_state_host.data(), static_cast<size_t>(clh.stateBytes));
                    }
                    if (clh.convBytes > 0) {
                        builder.WriteSectionBytes(ls.linear_conv_state_host.data(), static_cast<size_t>(clh.convBytes));
                    }
                }
            }
            builder.EndSection();
        }
    }
}

int Qwen35HybridBackend::ImportModelSections(Context& ctx,
                                             IBackendSession& baseSession,
                                             const aila::state::StateEnvelopeReader& reader) {
    auto& session = dynamic_cast<Session&>(baseSession);
    ValidateSession(session);
    if (!decoderPlan_) {
        throw std::logic_error("Qwen35HybridBackend::ImportModelSections: model is not loaded");
    }
    const auto* mainSec = reader.FindSection(aila::state::StateSectionKind::MainLayerState, 0);
    if (!mainSec) {
        throw std::invalid_argument("Qwen35HybridBackend::ImportModelSections: missing MainLayerState section");
    }

    struct SliceStream {
        const aila::state::StateEnvelopeReader& r;
        const aila::state::StateSectionDesc& sec;
        size_t pos = 0;
        void ReadExact(void* dst, size_t n) {
            if (n == 0) return;
            r.ReadSectionSlice(sec, pos, dst, n);
            pos += n;
        }
    };
    SliceStream stream{reader, *mainSec, 0};
    Q35SnapMainHeader hdr{};
    stream.ReadExact(&hdr, sizeof(hdr));
    const size_t elemBytes = legacyQuantizedKv_ ? 1u : sizeof(bf16);
    if (hdr.magic != kQ35SnapMagic || hdr.version != kQ35SnapCodecVersion) {
        throw std::invalid_argument("Qwen35HybridBackend::ImportStateSections: invalid header magic/version");
    }
    if (hdr.numLayers != layers_.size() ||
        hdr.fullKvHeads != static_cast<uint32_t>(full_kv_heads_) ||
        hdr.fullHeadDim != static_cast<uint32_t>(full_head_dim_) ||
        hdr.linearKvHeads != static_cast<uint32_t>(linear_kv_heads_) ||
        hdr.linearHeadDim != static_cast<uint32_t>(linear_head_dim_) ||
        hdr.linearValueHeadDim != static_cast<uint32_t>(cfg_.linear_value_head_dim) ||
        hdr.linearConvKernel != static_cast<uint32_t>(linear_conv_kernel_dim_) ||
        hdr.linearConvChannels != static_cast<uint32_t>(linear_conv_channels_) ||
        hdr.kvElementBytes != static_cast<uint32_t>(elemBytes)) {
        throw std::invalid_argument("Qwen35HybridBackend::ImportStateSections: model geometry/dtype mismatch");
    }
    if (session.capacity_ < 0 || hdr.currentLength > static_cast<uint32_t>(session.capacity_)) {
        throw std::invalid_argument("Qwen35HybridBackend::ImportStateSections: snapshot exceeds session capacity");
    }

    Reset(session);
    session.mropePosT_ = Tensor();
    session.mropePosH_ = Tensor();
    session.mropePosW_ = Tensor();
    session.mropePromptLength_ = 0;
    session.mropeTextPositionDelta_ = 0;
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
    WaitKvWritebacks();
    ctx.synchronize();

    const int validToks = static_cast<int>(hdr.currentLength);
    const size_t cap = static_cast<size_t>(session.capacity_);
    std::vector<uint8_t> staging;

    for (const auto& plan : decoderPlan_->layers) {
        Q35SnapLayerHeader lh{};
        stream.ReadExact(&lh, sizeof(lh));
        const auto idx = static_cast<size_t>(plan.cacheIndex);
        if (lh.layerIndex != idx) {
            throw std::invalid_argument("Qwen35HybridBackend::ImportStateSections: layer index order mismatch");
        }
        auto& cache = session.layerCaches_[idx];
        if (plan.kind == LayerKind::DeltaNet) {
            if (lh.kind != 1u ||
                lh.bytesA != cache.host_linear_state.size() * sizeof(float) ||
                lh.bytesB != cache.host_linear_conv_state.size() * sizeof(float)) {
                throw std::invalid_argument("Qwen35HybridBackend::ImportStateSections: DeltaNet state size mismatch");
            }
            if (lh.bytesA > 0) stream.ReadExact(cache.host_linear_state.data(), static_cast<size_t>(lh.bytesA));
            if (lh.bytesB > 0) stream.ReadExact(cache.host_linear_conv_state.data(), static_cast<size_t>(lh.bytesB));
            cache.linear_conv_head = lh.linearConvHead;
            if (cache.linear_state.valid() && lh.bytesA > 0) {
                ctx.queue().memcpy(cache.linear_state.data(), cache.host_linear_state.data(),
                                   static_cast<size_t>(lh.bytesA));
            }
            if (cache.linear_conv_state.valid() && lh.bytesB > 0) {
                ctx.queue().memcpy(cache.linear_conv_state.data(), cache.host_linear_conv_state.data(),
                                   static_cast<size_t>(lh.bytesB));
            }
            cache.device_state_dirty = false;
        } else {
            const bool legacyLin = plan.kind == LayerKind::LegacyLinearAttention;
            const size_t kHeads = static_cast<size_t>(legacyLin ? linear_q_heads_ : full_kv_heads_);
            const size_t vHeads = static_cast<size_t>(legacyLin ? linear_kv_heads_ : full_kv_heads_);
            const size_t kDim = static_cast<size_t>(legacyLin ? linear_head_dim_ : full_head_dim_);
            const size_t vDim = static_cast<size_t>(legacyLin ? cfg_.linear_value_head_dim : full_head_dim_);
            const size_t kHeadRowBytes = static_cast<size_t>(validToks) * kDim * elemBytes;
            const size_t vHeadRowBytes = static_cast<size_t>(validToks) * vDim * elemBytes;
            if (lh.bytesA != kHeads * kHeadRowBytes || lh.bytesB != vHeads * vHeadRowBytes) {
                throw std::invalid_argument("Qwen35HybridBackend::ImportStateSections: KV byte size mismatch");
            }
            if (validToks > 0) {
                if (!legacyLin && cache.kv_on_host && cache.host_k_pinned && cache.host_v_pinned) {
                    uint8_t* kBase = static_cast<uint8_t*>(cache.host_k_pinned);
                    uint8_t* vBase = static_cast<uint8_t*>(cache.host_v_pinned);
                    for (size_t h = 0; h < kHeads; ++h) {
                        stream.ReadExact(kBase + h * cap * kDim * elemBytes, kHeadRowBytes);
                    }
                    for (size_t h = 0; h < vHeads; ++h) {
                        stream.ReadExact(vBase + h * cap * vDim * elemBytes, vHeadRowBytes);
                    }
                } else {
                    const size_t needStaging = std::max(kHeadRowBytes, vHeadRowBytes);
                    if (staging.size() < needStaging) staging.resize(needStaging);
                    uint8_t* kDev = static_cast<uint8_t*>(cache.k.data());
                    uint8_t* vDev = static_cast<uint8_t*>(cache.v.data());
                    for (size_t h = 0; h < kHeads; ++h) {
                        stream.ReadExact(staging.data(), kHeadRowBytes);
                        ctx.queue().memcpy(kDev + h * cap * kDim * elemBytes, staging.data(), kHeadRowBytes).wait();
                    }
                    for (size_t h = 0; h < vHeads; ++h) {
                        stream.ReadExact(staging.data(), vHeadRowBytes);
                        ctx.queue().memcpy(vDev + h * cap * vDim * elemBytes, staging.data(), vHeadRowBytes).wait();
                    }
                }
            }
        }
    }
    ctx.synchronize();

    session.snapshots_.clear();
    if (const auto* ckSec = reader.FindSection(aila::state::StateSectionKind::RecurrentCheckpoints, 0)) {
        SliceStream ckStream{reader, *ckSec, 0};
        uint32_t ckCount = 0;
        ckStream.ReadExact(&ckCount, sizeof(ckCount));
        if (ckCount > aila::state::kMaxEnvelopeCheckpoints) {
            throw std::invalid_argument("Qwen35HybridBackend::ImportStateSections: checkpoint count exceeds limit");
        }
        std::vector<uint8_t> isDeltaLayer(layers_.size(), 0);
        uint32_t expectedDeltaLayers = 0;
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind == LayerKind::DeltaNet &&
                static_cast<size_t>(plan.cacheIndex) < isDeltaLayer.size()) {
                isDeltaLayer[static_cast<size_t>(plan.cacheIndex)] = 1;
                ++expectedDeltaLayers;
            }
        }
        std::vector<std::pair<int, StateSnapshot>> parsed;
        parsed.reserve(ckCount);
        for (uint32_t ci = 0; ci < ckCount; ++ci) {
            Q35SnapCheckpointHeader ch{};
            ckStream.ReadExact(&ch, sizeof(ch));
            if (ch.length == 0 || ch.length > static_cast<uint32_t>(validToks) ||
                ch.numDeltaLayers != expectedDeltaLayers) {
                throw std::invalid_argument("Qwen35HybridBackend::ImportStateSections: invalid checkpoint header");
            }
            StateSnapshot snap;
            snap.layers.resize(layers_.size());
            std::vector<uint8_t> seenDelta(layers_.size(), 0);
            for (uint32_t di = 0; di < ch.numDeltaLayers; ++di) {
                Q35SnapCheckpointLayerHeader clh{};
                ckStream.ReadExact(&clh, sizeof(clh));
                if (clh.layerIndex >= snap.layers.size() ||
                    clh.layerIndex >= session.layerCaches_.size() ||
                    !isDeltaLayer[clh.layerIndex] || seenDelta[clh.layerIndex]) {
                    throw std::invalid_argument("Qwen35HybridBackend::ImportStateSections: corrupt or duplicate checkpoint layer index");
                }
                seenDelta[clh.layerIndex] = 1;
                const auto& expectedCache = session.layerCaches_[clh.layerIndex];
                const uint64_t expectedStateBytes =
                    static_cast<uint64_t>(expectedCache.host_linear_state.size()) * sizeof(float);
                const uint64_t expectedConvBytes =
                    static_cast<uint64_t>(expectedCache.host_linear_conv_state.size()) * sizeof(float);
                if (clh.stateBytes != expectedStateBytes || clh.convBytes != expectedConvBytes) {
                    throw std::invalid_argument("Qwen35HybridBackend::ImportStateSections: checkpoint layer size mismatch");
                }
                auto& ls = snap.layers[clh.layerIndex];
                ls.linear_conv_head = clh.linearConvHead;
                ls.linear_state_host.resize(expectedCache.host_linear_state.size());
                ls.linear_conv_state_host.resize(expectedCache.host_linear_conv_state.size());
                if (clh.stateBytes > 0) ckStream.ReadExact(ls.linear_state_host.data(), static_cast<size_t>(clh.stateBytes));
                if (clh.convBytes > 0) ckStream.ReadExact(ls.linear_conv_state_host.data(), static_cast<size_t>(clh.convBytes));
            }
            parsed.emplace_back(static_cast<int>(ch.length), std::move(snap));
        }
        std::sort(parsed.begin(), parsed.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        const size_t startIdx = (session.boundedSnapshots_ && parsed.size() > session.maxSnapshots_)
            ? (parsed.size() - session.maxSnapshots_)
            : 0u;
        for (size_t i = startIdx; i < parsed.size(); ++i) {
            session.snapshots_[parsed[i].first] = std::move(parsed[i].second);
        }
    }

    session.currentLength_ = validToks;
    session.InvalidateDecodeGraph();
    if (slotManager_) {
        slotManager_->TruncateSlot(session.slotHandle_, validToks, FirstLinearConvHead(session));
    }
    return validToks;
}
