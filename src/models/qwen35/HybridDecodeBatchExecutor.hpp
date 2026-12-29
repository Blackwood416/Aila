#pragma once

#include "HybridLayerExecution.hpp"
#include "core/AurexBridge.hpp"
#include "core/Tensor.hpp"
#include "ops/Ops.hpp"

#include <aurex/ops.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace aila::models {

// Decode-only batch view: each row names an independent session and consumes
// one token at that session's own position. Projection, normalization, RoPE,
// attention and DeltaNet steps batch all rows in single launches while keeping
// each row's exact single-sequence numerical semantics and private state.
// No padding row can write a KV slot, convolution head or recurrent matrix.
struct HybridDecodeBatchExecutor {
    template <typename Backend>
    static bool Supported(const Backend& model) noexcept {
        // These old diagnostic modes assume a single sequence/row. Preserve
        // their complete original path by making such sessions ineligible.
        const bool profile = model.policy_.q35_profile_decode;
        const bool stats = model.policy_.q35_debug_layer_stats;
        const int detail = model.policy_.q35_debug_layer_detail;
        const bool compare = model.policy_.q35_debug_linear_compare;
        return model.decoderPlan_ && !model.kv_offload_enabled_ &&
            !profile && !stats && detail < 0 && !compare &&
            std::none_of(model.decoderPlan_->layers.begin(), model.decoderPlan_->layers.end(),
                         [](const auto& plan) { return plan.kind == HybridLayerKind::LegacyLinearAttention; });
    }

    template <typename Backend, typename Projection>
    static Tensor& Execute(Backend& model, Context& ctx,
                           const std::vector<typename Backend::Session*>& sessions,
                           const int* tokenIdsDevice, const Projection& projection,
                           bool useHostGroupedLinear) {
        using bf16 = sycl::ext::oneapi::bfloat16;
        using Slot = HybridProjectionSlot;
        const int count = static_cast<int>(sessions.size());
        if (count < 1 || count > 4 || !tokenIdsDevice || &ctx != model.context_) {
            throw std::invalid_argument("Hybrid decode batch requires the model context, token IDs and one to four rows");
        }
        for (size_t i = 0; i < sessions.size(); ++i) {
            if (!sessions[i] || std::find(sessions.begin(), sessions.begin() + i, sessions[i]) != sessions.begin() + i) {
                throw std::invalid_argument("Hybrid decode batch requires distinct non-null sessions");
            }
            model.ValidateSession(*sessions[i]);
            if (sessions[i]->currentLength_ >= sessions[i]->Capacity()) {
                throw std::invalid_argument("Hybrid decode batch exceeds session capacity");
            }
        }
        if (count == 1) return model.Forward(ctx, *sessions[0], tokenIdsDevice, 1);
        if (!Supported(model)) throw std::invalid_argument("Hybrid model/debug configuration does not support decode batching");

        model.ensure_runtime_buffers(ctx, count);
        auto& buf = model.buf_;
        if (!model.batchLogits_.valid()) {
            model.batchLogits_ = Tensor::allocate(ctx, {4, static_cast<int64_t>(model.cfg_.vocab_size)});
        }
        model.batchLogitsView_ = Tensor::view(ctx, model.batchLogits_.data(),
            {count, static_cast<int64_t>(model.cfg_.vocab_size)}, model.batchLogits_.dtype());
        auto row = [&](Tensor& storage, int index, int width) {
            // Storage capacity may have a larger width. Each producing kernel
            // writes logical-width packed rows; capacity is never a row stride.
            return Tensor::view(ctx, storage.template data_as<bf16>() + static_cast<size_t>(index) * width,
                                {1, static_cast<int64_t>(width)}, storage.dtype());
        };
        auto normalizeRows = [&](Tensor& input, Tensor& weight, Tensor& output) {
            ops::rms_norm_decode_rows(ctx, input, weight, model.cfg_.rms_norm_eps,
                                      output, count, model.hidden_size_);
        };
        auto addNormalizeRows = [&](Tensor& input, Tensor& residual, Tensor& weight, Tensor& output) {
            // Decode and prefill have different reduction/rounding boundaries.
            // fused_add_rms_norm_decode_rows executes the exact seq_len==1 body per row.
            ops::fused_add_rms_norm_decode_rows(ctx, input, residual, weight, model.cfg_.rms_norm_eps,
                                                output, count, model.hidden_size_);
        };
        model.EmbedTokens(ctx, tokenIdsDevice, count, buf.hidden);
        for (int r = 0; r < count; ++r) {
            auto& session = *sessions[static_cast<size_t>(r)];
            if (session.embeddingOverrideHiddenSize_ != model.hidden_size_) continue;
            for (size_t i = 0; i < session.embeddingOverridePositions_.size(); ++i) {
                if (session.embeddingOverridePositions_[i] != session.currentLength_) continue;
                auto* source = session.embeddingOverrideValues_.data() + i * static_cast<size_t>(model.hidden_size_);
                auto* target = buf.hidden.template data_as<bf16>() + static_cast<size_t>(r) * model.hidden_size_;
                ctx.queue().memcpy(target, source, static_cast<size_t>(model.hidden_size_) * sizeof(bf16));
            }
        }
        bool rowUseAurex[4] = {};
        bool anyAurexSymmetry = false;
        bool allAurexSymmetry = !useHostGroupedLinear;
        for (int r = 0; r < count; ++r) {
            rowUseAurex[r] = !useHostGroupedLinear && model.CanUseDecodeGraph(*sessions[static_cast<size_t>(r)]);
            anyAurexSymmetry = anyAurexSymmetry || rowUseAurex[r];
            allAurexSymmetry = allAurexSymmetry && rowUseAurex[r];
        }
        if (allAurexSymmetry) {
            const auto x_v = aurex::TensorView::make_2d(
                buf.hidden.data(), count, model.hidden_size_, aurex::DType::BF16);
            const auto w_v = aurex::TensorView::make_1d(
                model.decoderPlan_->initialNormWeight->data(), model.hidden_size_, aurex::DType::BF16);
            const auto o_v = aurex::TensorView::make_2d(
                buf.normed.data(), count, model.hidden_size_, aurex::DType::BF16);
            aurex::rmsnorm_bf16(ctx.aurex(), x_v, w_v, o_v, model.cfg_.rms_norm_eps);
        } else if (anyAurexSymmetry) {
            const auto w_v = aurex::TensorView::make_1d(
                model.decoderPlan_->initialNormWeight->data(), model.hidden_size_, aurex::DType::BF16);
            for (int r = 0; r < count; ++r) {
                if (rowUseAurex[r]) {
                    const auto x_v = aurex::TensorView::make_2d(
                        buf.hidden.template data_as<bf16>() + static_cast<size_t>(r) * model.hidden_size_,
                        1, model.hidden_size_, aurex::DType::BF16);
                    const auto o_v = aurex::TensorView::make_2d(
                        buf.normed.template data_as<bf16>() + static_cast<size_t>(r) * model.hidden_size_,
                        1, model.hidden_size_, aurex::DType::BF16);
                    aurex::rmsnorm_bf16(ctx.aurex(), x_v, w_v, o_v, model.cfg_.rms_norm_eps);
                } else {
                    auto in_row = row(buf.hidden, r, model.hidden_size_);
                    auto out_row = row(buf.normed, r, model.hidden_size_);
                    ops::rms_norm_decode_rows(ctx, in_row, *model.decoderPlan_->initialNormWeight,
                                              model.cfg_.rms_norm_eps, out_row, 1, model.hidden_size_);
                }
            }
        } else {
            normalizeRows(buf.hidden, *model.decoderPlan_->initialNormWeight, buf.normed);
        }
        int rotary = std::max(2, static_cast<int>(std::floor(model.full_head_dim_ * model.cfg_.rope.partial_rotary_factor)));
        rotary = std::min(model.full_head_dim_, rotary);
        if (rotary & 1) --rotary;
        if (rotary <= 0) rotary = std::min(2, model.full_head_dim_);

        for (const auto& plan : model.decoderPlan_->layers) {
            auto& layer = *plan.layer;
            if (plan.kind == HybridLayerKind::DeltaNet) {
                projection.template ForwardDecodeRows<Slot::LinearAll>(ctx, layer, buf.normed, buf.linear_all, count);
                if (useHostGroupedLinear) {
                    for (int r = 0; r < count; ++r) {
                        auto& cache = sessions[static_cast<size_t>(r)]->layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                        auto* fused = buf.linear_all.template data_as<bf16>() + static_cast<size_t>(r) * model.linear_all_dim_;
                        auto qkv = Tensor::view(ctx, fused, {1, static_cast<int64_t>(model.linear_qkv_dim_)});
                        auto z = Tensor::view(ctx, fused + model.linear_qkv_dim_, {1, static_cast<int64_t>(model.linear_z_dim_)});
                        auto a = Tensor::view(ctx, fused + model.linear_qkv_dim_ + model.linear_z_dim_,
                                              {1, static_cast<int64_t>(model.linear_kv_heads_)});
                        auto b = Tensor::view(ctx, fused + model.linear_qkv_dim_ + model.linear_z_dim_ + model.linear_kv_heads_,
                                              {1, static_cast<int64_t>(model.linear_kv_heads_)});
                        auto out = row(buf.attn_out, r, model.linear_kv_dim_);
                        model.run_linear_delta_host(ctx, layer, cache, qkv, z, a, b, 1, out);
                    }
                } else if (allAurexSymmetry) {
                    const auto conv_w_v = aurex::TensorView::make_2d(
                        layer.linear_conv1d_weight->data(), model.linear_qkv_dim_,
                        model.linear_conv_kernel_dim_, aurex::DType::BF16);
                    const auto norm_w_v = aurex::TensorView::make_1d(
                        layer.linear_norm_weight->data(), model.linear_head_dim_, aurex::DType::F32);
                    const auto a_log_v = aurex::TensorView::make_1d(
                        layer.linear_A_log->data(), model.linear_kv_heads_, aurex::DType::F32);
                    const auto dt_bias_v = aurex::TensorView::make_1d(
                        layer.linear_dt_bias->data(), model.linear_kv_heads_, aurex::DType::BF16);
                    for (int r = 0; r < count; ++r) {
                        auto& cache = sessions[static_cast<size_t>(r)]->layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                        const auto lin_all_v = aurex::TensorView::make_2d(
                            buf.linear_all.template data_as<bf16>() + static_cast<size_t>(r) * model.linear_all_dim_,
                            1, model.linear_all_dim_, aurex::DType::BF16);
                        const auto state_v = aurex::TensorView::make_3d(
                            cache.linear_state.data(), model.linear_kv_heads_,
                            model.linear_head_dim_, model.cfg_.linear_value_head_dim, aurex::DType::F32);
                        const auto conv_s_v = aurex::TensorView::make_2d(
                            cache.linear_conv_state.data(), model.linear_conv_kernel_dim_ - 1,
                            model.linear_conv_channels_, aurex::DType::F32);
                        const auto out_v = aurex::TensorView::make_2d(
                            buf.attn_out.template data_as<bf16>() + static_cast<size_t>(r) * model.linear_kv_dim_,
                            1, model.linear_kv_dim_, aurex::DType::BF16);
                        aurex::gdn_decode_bf16(
                            ctx.aurex(), lin_all_v, conv_w_v, norm_w_v, a_log_v, dt_bias_v,
                            state_v, conv_s_v, out_v, cache.linear_conv_head,
                            model.linear_q_heads_, model.linear_kv_heads_, model.cfg_.rms_norm_eps);
                        cache.device_state_dirty = true;
                        cache.linear_conv_head = (cache.linear_conv_head + 1) % (model.linear_conv_kernel_dim_ - 1);
                    }
                } else if (anyAurexSymmetry) {
                    const auto conv_w_v = aurex::TensorView::make_2d(
                        layer.linear_conv1d_weight->data(), model.linear_qkv_dim_,
                        model.linear_conv_kernel_dim_, aurex::DType::BF16);
                    const auto norm_w_v = aurex::TensorView::make_1d(
                        layer.linear_norm_weight->data(), model.linear_head_dim_, aurex::DType::F32);
                    const auto a_log_v = aurex::TensorView::make_1d(
                        layer.linear_A_log->data(), model.linear_kv_heads_, aurex::DType::F32);
                    const auto dt_bias_v = aurex::TensorView::make_1d(
                        layer.linear_dt_bias->data(), model.linear_kv_heads_, aurex::DType::BF16);
                    for (int r = 0; r < count; ++r) {
                        auto& cache = sessions[static_cast<size_t>(r)]->layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                        if (rowUseAurex[r]) {
                            const auto lin_all_v = aurex::TensorView::make_2d(
                                buf.linear_all.template data_as<bf16>() + static_cast<size_t>(r) * model.linear_all_dim_,
                                1, model.linear_all_dim_, aurex::DType::BF16);
                            const auto state_v = aurex::TensorView::make_3d(
                                cache.linear_state.data(), model.linear_kv_heads_,
                                model.linear_head_dim_, model.cfg_.linear_value_head_dim, aurex::DType::F32);
                            const auto conv_s_v = aurex::TensorView::make_2d(
                                cache.linear_conv_state.data(), model.linear_conv_kernel_dim_ - 1,
                                model.linear_conv_channels_, aurex::DType::F32);
                            const auto out_v = aurex::TensorView::make_2d(
                                buf.attn_out.template data_as<bf16>() + static_cast<size_t>(r) * model.linear_kv_dim_,
                                1, model.linear_kv_dim_, aurex::DType::BF16);
                            aurex::gdn_decode_bf16(
                                ctx.aurex(), lin_all_v, conv_w_v, norm_w_v, a_log_v, dt_bias_v,
                                state_v, conv_s_v, out_v, cache.linear_conv_head,
                                model.linear_q_heads_, model.linear_kv_heads_, model.cfg_.rms_norm_eps);
                            cache.device_state_dirty = true;
                            cache.linear_conv_head = (cache.linear_conv_head + 1) % (model.linear_conv_kernel_dim_ - 1);
                        } else {
                            decltype(&cache) singleCache[1] = {&cache};
                            auto lin_row = row(buf.linear_all, r, model.linear_all_dim_);
                            auto out_row = row(buf.attn_out, r, model.linear_kv_dim_);
                            model.run_linear_delta_decode_rows_gpu(ctx, layer, singleCache, 1, lin_row, out_row);
                        }
                    }
                } else {
                    decltype(&sessions[0]->layerCaches_[0]) layerCaches[4] = {};
                    for (int r = 0; r < count; ++r) {
                        layerCaches[r] = &sessions[static_cast<size_t>(r)]->layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                    }
                    model.run_linear_delta_decode_rows_gpu(ctx, layer, layerCaches, count, buf.linear_all, buf.attn_out);
                }
                projection.template ForwardDecodeRows<Slot::LinearOutput>(ctx, layer, buf.attn_out, buf.gate, count);
            } else {
                projection.template ForwardDecodeRows<Slot::FullQkv>(ctx, layer, buf.normed, buf.full_qkv, count);
                if (allAurexSymmetry) {
                    const auto q_norm_v = aurex::TensorView::make_1d(
                        layer.q_norm_weight->data(), model.full_head_dim_, aurex::DType::BF16);
                    const auto k_norm_v = aurex::TensorView::make_1d(
                        layer.k_norm_weight->data(), model.full_head_dim_, aurex::DType::BF16);
                    for (int r = 0; r < count; ++r) {
                        auto& session = *sessions[static_cast<size_t>(r)];
                        auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                        const int cap = session.Capacity();
                        const auto fqkv_v = aurex::TensorView::make_2d(
                            buf.full_qkv.template data_as<bf16>() + static_cast<size_t>(r) * model.full_fused_qkv_dim_,
                            1, model.full_fused_qkv_dim_, aurex::DType::BF16);
                        const auto q_v = aurex::TensorView::make_2d(
                            buf.q.template data_as<bf16>() + static_cast<size_t>(r) * model.full_q_dim_,
                            1, model.full_q_dim_, aurex::DType::BF16);
                        const auto gate_v = aurex::TensorView::make_2d(
                            buf.z.template data_as<bf16>() + static_cast<size_t>(r) * model.full_q_dim_,
                            1, model.full_q_dim_, aurex::DType::BF16);
                        const auto kc_v = aurex::TensorView::make_3d(
                            cache.k.data(), model.full_kv_heads_, cap, model.full_head_dim_, aurex::DType::BF16);
                        const auto vc_v = aurex::TensorView::make_3d(
                            cache.v.data(), model.full_kv_heads_, cap, model.full_head_dim_, aurex::DType::BF16);
                        const auto attn_v = aurex::TensorView::make_2d(
                            buf.attn_out.template data_as<bf16>() + static_cast<size_t>(r) * model.full_q_dim_,
                            1, model.full_q_dim_, aurex::DType::BF16);
                        aurex::decode_prepare_qgkv_partial_bf16(
                            ctx.aurex(), fqkv_v, q_norm_v, k_norm_v, kc_v, vc_v, q_v, gate_v,
                            session.currentLength_, model.full_q_heads_, model.full_kv_heads_,
                            model.full_head_dim_, rotary, model.cfg_.rope.rope_theta, model.cfg_.rms_norm_eps);
                        aurex::sdpa_decode_bf16(
                            ctx.aurex(), q_v, kc_v, vc_v, attn_v,
                            model.full_q_heads_, model.full_kv_heads_,
                            session.currentLength_ + 1, cap, 0.0f);
                        aurex::sigmoid_mul_bf16(ctx.aurex(), attn_v, gate_v, attn_v);
                    }
                    projection.template ForwardDecodeRows<Slot::FullOutput>(ctx, layer, buf.attn_out, buf.gate, count);
                } else if (anyAurexSymmetry) {
                    const auto q_norm_v = aurex::TensorView::make_1d(
                        layer.q_norm_weight->data(), model.full_head_dim_, aurex::DType::BF16);
                    const auto k_norm_v = aurex::TensorView::make_1d(
                        layer.k_norm_weight->data(), model.full_head_dim_, aurex::DType::BF16);
                    for (int r = 0; r < count; ++r) {
                        auto& session = *sessions[static_cast<size_t>(r)];
                        auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                        if (rowUseAurex[r]) {
                            const int cap = session.Capacity();
                            const auto fqkv_v = aurex::TensorView::make_2d(
                                buf.full_qkv.template data_as<bf16>() + static_cast<size_t>(r) * model.full_fused_qkv_dim_,
                                1, model.full_fused_qkv_dim_, aurex::DType::BF16);
                            const auto q_v = aurex::TensorView::make_2d(
                                buf.q.template data_as<bf16>() + static_cast<size_t>(r) * model.full_q_dim_,
                                1, model.full_q_dim_, aurex::DType::BF16);
                            const auto gate_v = aurex::TensorView::make_2d(
                                buf.z.template data_as<bf16>() + static_cast<size_t>(r) * model.full_q_dim_,
                                1, model.full_q_dim_, aurex::DType::BF16);
                            const auto kc_v = aurex::TensorView::make_3d(
                                cache.k.data(), model.full_kv_heads_, cap, model.full_head_dim_, aurex::DType::BF16);
                            const auto vc_v = aurex::TensorView::make_3d(
                                cache.v.data(), model.full_kv_heads_, cap, model.full_head_dim_, aurex::DType::BF16);
                            const auto attn_v = aurex::TensorView::make_2d(
                                buf.attn_out.template data_as<bf16>() + static_cast<size_t>(r) * model.full_q_dim_,
                                1, model.full_q_dim_, aurex::DType::BF16);
                            aurex::decode_prepare_qgkv_partial_bf16(
                                ctx.aurex(), fqkv_v, q_norm_v, k_norm_v, kc_v, vc_v, q_v, gate_v,
                                session.currentLength_, model.full_q_heads_, model.full_kv_heads_,
                                model.full_head_dim_, rotary, model.cfg_.rope.rope_theta, model.cfg_.rms_norm_eps);
                            aurex::sdpa_decode_bf16(
                                ctx.aurex(), q_v, kc_v, vc_v, attn_v,
                                model.full_q_heads_, model.full_kv_heads_,
                                session.currentLength_ + 1, cap, 0.0f);
                            aurex::sigmoid_mul_bf16(ctx.aurex(), attn_v, gate_v, attn_v);
                        } else {
                            ops::DecodePrepareQkvRow prepareRow{};
                            ops::DecodeRowGeometry attentionRow{};
                            prepareRow.k_cache = &cache.k;
                            prepareRow.v_cache = &cache.v;
                            prepareRow.start_pos = session.currentLength_;
                            prepareRow.pos_t = static_cast<const int*>(session.mropePosT_.data());
                            prepareRow.pos_h = static_cast<const int*>(session.mropePosH_.data());
                            prepareRow.pos_w = static_cast<const int*>(session.mropePosW_.data());
                            prepareRow.prompt_pos_len = session.mropePromptLength_;
                            prepareRow.text_pos_delta = session.mropeTextPositionDelta_;
                            attentionRow.k_cache = &cache.k;
                            attentionRow.v_cache = &cache.v;
                            attentionRow.cached_len = session.currentLength_ + 1;
                            auto fqkv_row = row(buf.full_qkv, r, model.full_fused_qkv_dim_);
                            auto q_row = row(buf.q, r, model.full_q_dim_);
                            auto z_row = row(buf.z, r, model.full_q_dim_);
                            auto out_row = row(buf.attn_out, r, model.full_q_dim_);
                            if (model.cfg_.attn_output_gate) {
                                ops::decode_prepare_qgkv_packed_partial_rows(
                                    ctx, fqkv_row, model.full_fused_qkv_dim_, q_row, z_row,
                                    *layer.q_norm_weight, *layer.k_norm_weight,
                                    &prepareRow, 1,
                                    model.full_q_heads_, model.full_kv_heads_, model.full_head_dim_, model.cfg_.rms_norm_eps,
                                    rotary, model.cfg_.rope.rope_theta, model.cfg_.rope.mrope_interleaved,
                                    model.cfg_.rope.mrope_section[0], model.cfg_.rope.mrope_section[1], model.cfg_.rope.mrope_section[2]);
                            } else {
                                ops::decode_prepare_qkv_partial_rows(
                                    ctx, fqkv_row, model.full_fused_qkv_dim_,
                                    *layer.q_norm_weight, *layer.k_norm_weight,
                                    &prepareRow, 1,
                                    model.full_q_heads_, model.full_kv_heads_, model.full_head_dim_, model.cfg_.rms_norm_eps,
                                    rotary, model.cfg_.rope.rope_theta, model.cfg_.rope.mrope_interleaved,
                                    model.cfg_.rope.mrope_section[0], model.cfg_.rope.mrope_section[1], model.cfg_.rope.mrope_section[2]);
                            }
                            Tensor& attentionQuery = model.cfg_.attn_output_gate ? q_row : fqkv_row;
                            const int attentionStride = model.cfg_.attn_output_gate
                                ? model.full_q_dim_ : model.full_fused_qkv_dim_;
                            ops::attention_decode_rows(ctx, attentionQuery, attentionStride,
                                                       out_row, buf.decode_scores,
                                                       &attentionRow, 1,
                                                       model.full_q_heads_, model.full_kv_heads_,
                                                       model.full_head_dim_, attentionRow.cached_len,
                                                       &buf.decode_attn_partials);
                            if (model.cfg_.attn_output_gate) {
                                ops::sigmoid_mul(ctx, out_row, z_row, out_row, model.full_q_dim_);
                            }
                        }
                    }
                    projection.template ForwardDecodeRows<Slot::FullOutput>(ctx, layer, buf.attn_out, buf.gate, count);
                } else {
                ops::DecodePrepareQkvRow prepareRows[4];
                ops::DecodeRowGeometry attentionRows[4];
                int maxAttentionLen = 0;
                for (int r = 0; r < count; ++r) {
                    auto& session = *sessions[static_cast<size_t>(r)];
                    auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                    prepareRows[r].k_cache = &cache.k;
                    prepareRows[r].v_cache = &cache.v;
                    prepareRows[r].start_pos = session.currentLength_;
                    prepareRows[r].pos_t = static_cast<const int*>(session.mropePosT_.data());
                    prepareRows[r].pos_h = static_cast<const int*>(session.mropePosH_.data());
                    prepareRows[r].pos_w = static_cast<const int*>(session.mropePosW_.data());
                    prepareRows[r].prompt_pos_len = session.mropePromptLength_;
                    prepareRows[r].text_pos_delta = session.mropeTextPositionDelta_;
                    attentionRows[r].k_cache = &cache.k;
                    attentionRows[r].v_cache = &cache.v;
                    attentionRows[r].cached_len = session.currentLength_ + 1;
                    maxAttentionLen = std::max(maxAttentionLen, attentionRows[r].cached_len);
                }
                if (model.cfg_.attn_output_gate) {
                    ops::decode_prepare_qgkv_packed_partial_rows(
                        ctx, buf.full_qkv, model.full_fused_qkv_dim_, buf.q, buf.z,
                        *layer.q_norm_weight, *layer.k_norm_weight,
                        prepareRows, count,
                        model.full_q_heads_, model.full_kv_heads_, model.full_head_dim_, model.cfg_.rms_norm_eps,
                        rotary, model.cfg_.rope.rope_theta, model.cfg_.rope.mrope_interleaved,
                        model.cfg_.rope.mrope_section[0], model.cfg_.rope.mrope_section[1], model.cfg_.rope.mrope_section[2]);
                } else {
                    ops::decode_prepare_qkv_partial_rows(
                        ctx, buf.full_qkv, model.full_fused_qkv_dim_,
                        *layer.q_norm_weight, *layer.k_norm_weight,
                        prepareRows, count,
                        model.full_q_heads_, model.full_kv_heads_, model.full_head_dim_, model.cfg_.rms_norm_eps,
                        rotary, model.cfg_.rope.rope_theta, model.cfg_.rope.mrope_interleaved,
                        model.cfg_.rope.mrope_section[0], model.cfg_.rope.mrope_section[1], model.cfg_.rope.mrope_section[2]);
                }
                {
                    // One multi-row decode launch for all independent sequences instead
                    // of one per row. Each row keeps the single-row kernel body and
                    // reduction order; attention_decode_rows falls back to the original
                    // per-row dispatch whenever a row would select another kernel.
                    // With the output gate, q lives in buf.q at full_q_dim_ stride;
                    // otherwise it sits inside the fused QKV row.
                    Tensor& attentionQuery =
                        model.cfg_.attn_output_gate ? buf.q : buf.full_qkv;
                    const int attentionStride = model.cfg_.attn_output_gate
                        ? model.full_q_dim_ : model.full_fused_qkv_dim_;
                    ops::attention_decode_rows(ctx, attentionQuery, attentionStride,
                                               buf.attn_out, buf.decode_scores,
                                               attentionRows, count,
                                               model.full_q_heads_, model.full_kv_heads_,
                                               model.full_head_dim_, maxAttentionLen,
                                               &buf.decode_attn_partials);
                    if (model.cfg_.attn_output_gate) {
                        if ((model.full_q_dim_ & 7) == 0) {
                            ops::sigmoid_mul(ctx, buf.attn_out, buf.z, buf.attn_out,
                                             count * model.full_q_dim_);
                        } else {
                            for (int r = 0; r < count; ++r) {
                                auto out = row(buf.attn_out, r, model.full_q_dim_);
                                auto z = row(buf.z, r, model.full_q_dim_);
                                ops::sigmoid_mul(ctx, out, z, out, model.full_q_dim_);
                            }
                        }
                    }
                }
                projection.template ForwardDecodeRows<Slot::FullOutput>(ctx, layer, buf.attn_out, buf.gate, count);
                }
            }
            addNormalizeRows(buf.hidden, buf.gate, *layer.post_attn_ln_weight, buf.normed);
            // Decode's fused gate/up keeps its original weight and activation
            // rounding boundaries. A prefill-shaped BF16 gate/up projection
            // changes those semantics, even with the same mathematical SiLU.
            // Backends that can fuse several rows in one launch do so here; the
            // per-row path remains the fallback and is numerically equivalent.
            if (anyAurexSymmetry && layer.gate_up_proj.IsBf16()) {
                const bool use_jm = model.use_decode_jm_custom_path(1);
                void* w_ptr = (use_jm && layer.gate_up_weight_jm && layer.gate_up_weight_jm->valid())
                    ? const_cast<void*>(layer.gate_up_weight_jm->data())
                    : (layer.gate_up_proj.AsBf16()->gemv_weight().valid()
                           ? const_cast<void*>(layer.gate_up_proj.AsBf16()->gemv_weight().data())
                           : const_cast<void*>(layer.gate_up_proj.AsBf16()->weight()->data()));
                const auto w_v = aurex::TensorView::make_2d(
                    w_ptr, 2 * model.ff_dim_, model.hidden_size_,
                    aurex::DType::BF16, aurex::BLayout::ColMajorNT);
                for (int r = 0; r < count; ++r) {
                    if (rowUseAurex[r]) {
                        const auto x_v = aurex::TensorView::make_2d(
                            buf.normed.template data_as<bf16>() + static_cast<size_t>(r) * model.hidden_size_,
                            1, model.hidden_size_, aurex::DType::BF16);
                        const auto y_v = aurex::TensorView::make_2d(
                            buf.gate.template data_as<bf16>() + static_cast<size_t>(r) * model.ff_dim_,
                            1, model.ff_dim_, aurex::DType::BF16);
                        aurex::gemv_bf16_gate_up_swiglu(ctx.aurex(), w_v, x_v, y_v);
                    } else {
                        auto input = row(buf.normed, r, model.hidden_size_);
                        auto gate = row(buf.gate, r, model.ff_dim_);
                        if (!projection.TryFusedGateUp(ctx, layer, input, gate, model.ff_dim_)) {
                            auto gateUp = row(buf.gate_up, r, 2 * model.ff_dim_);
                            projection.template Forward<Slot::FfnGateUp>(ctx, layer, input, gateUp, 1);
                            ops::fused_gate_up_swiglu(ctx, gateUp, gate, model.ff_dim_);
                        }
                    }
                }
            } else if (!projection.TryFusedGateUpRows(ctx, layer, buf.normed, buf.gate, count)) {
                for (int r = 0; r < count; ++r) {
                    auto input = row(buf.normed, r, model.hidden_size_);
                    auto gate = row(buf.gate, r, model.ff_dim_);
                    if (!projection.TryFusedGateUp(ctx, layer, input, gate, model.ff_dim_)) {
                        auto gateUp = row(buf.gate_up, r, 2 * model.ff_dim_);
                        projection.template Forward<Slot::FfnGateUp>(ctx, layer, input, gateUp, 1);
                        ops::fused_gate_up_swiglu(ctx, gateUp, gate, model.ff_dim_);
                    }
                }
            }
            projection.template ForwardDecodeRows<Slot::FfnDown>(ctx, layer, buf.gate, buf.up, count);
            addNormalizeRows(buf.hidden, buf.up, *plan.postMlpNormWeight, buf.normed);
        }
        // Batched LM head reads the vocabulary matrix once across all sequences
        // while keeping every row's single-row GEMV reduction order.
        model.ForwardLmHead(ctx, buf.normed, model.batchLogits_, count);
        ctx.clear_precomputed_argmax();
        ctx.clear_cached_device_token();
        for (auto* session : sessions) {
            session->graphNeedsSyclSync_ = true;
            model.CaptureSnapshot(ctx, *session, session->currentLength_ + 1, 1);
        }
        for (auto* session : sessions) ++session->currentLength_;
        return model.batchLogitsView_;
    }
};

} // namespace aila::models
