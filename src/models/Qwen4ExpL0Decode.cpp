#include "Qwen4ExpBnb4Backend.hpp"
#include "Qwen4ExpL0Decode.hpp"
#include "Qwen4ExpBackendInternal.hpp"
#include "../ops/CpuTilePool.hpp"
#include "../ops/QsaIndexerOps.hpp"
#include "../utils/EnvUtils.hpp"
#include "../profile/Profiling.hpp"

#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

using bf16 = sycl::ext::oneapi::bfloat16;
using aila::StagingBatch;

namespace {

inline void l0_check(ze_result_t res, const char* what) {
    if (res != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(std::string("Qwen4Exp L0 error at ") + what +
                                 " (ze_result=" + std::to_string(static_cast<int>(res)) + ")");
    }
}

inline void l0_barrier(ze_command_list_handle_t cl, ze_event_handle_t signal_ev = nullptr) {
    l0_check(zeCommandListAppendBarrier(cl, signal_ev, 0, nullptr), "zeCommandListAppendBarrier");
}

bool bnb4_l0_eligible(const Bnb4BitLinear& lin) {
    if (!lin.supports_decode_graph() || lin.has_lora()) return false;
    if (!lin.packed_weight_tensor() || !lin.packed_weight_tensor()->valid()) return false;
    if (!lin.has_valid_absmax()) return false;
    if (lin.blocksize() != 64 || lin.in_features() <= 0 || (lin.in_features() % 64) != 0) return false;
    if (!lin.is_standard_nf4_qmap() && (!lin.quant_map_tensor() || !lin.quant_map_tensor()->valid())) return false;
    return true;
}

void append_bnb4_gemv_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                         const Bnb4BitLinear& lin, void* x_ptr, void* y_ptr, int rows = 1) {
    const int N = lin.out_features();
    const int K = lin.in_features();
    const int gs = lin.blocksize();
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.packed_weight_tensor()->data()), N, K / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.active_absmax_data()), N, K / gs,
        lin.has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
    const auto x_v = (rows == 1)
        ? aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16)
        : aurex::TensorView::make_2d(x_ptr, rows, K, aurex::DType::BF16);
    const auto y_v = (rows == 1)
        ? aurex::TensorView::make_1d(y_ptr, N, aurex::DType::BF16)
        : aurex::TensorView::make_2d(y_ptr, rows, N, aurex::DType::BF16);
    if (lin.is_standard_nf4_qmap()) {
        aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, nullptr);
    } else {
        const auto q_v = aurex::TensorView::make_1d(
            const_cast<void*>(lin.quant_map_tensor()->data()), 16, aurex::DType::F32);
        aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, &q_v);
    }
}

void append_bnb4_gate_up_swiglu_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                   const Bnb4BitLinear& lin, void* x_ptr, void* y_ptr,
                                   int ff_dim, int rows = 1) {
    const int N = lin.out_features();
    const int K = lin.in_features();
    const int gs = lin.blocksize();
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.packed_weight_tensor()->data()), N, K / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.active_absmax_data()), N, K / gs,
        lin.has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
    const auto x_v = (rows == 1)
        ? aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16)
        : aurex::TensorView::make_2d(x_ptr, rows, K, aurex::DType::BF16);
    const auto y_v = (rows == 1)
        ? aurex::TensorView::make_1d(y_ptr, ff_dim, aurex::DType::BF16)
        : aurex::TensorView::make_2d(y_ptr, rows, ff_dim, aurex::DType::BF16);
    if (lin.is_standard_nf4_qmap()) {
        aurex::detail::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, nullptr);
    } else {
        const auto q_v = aurex::TensorView::make_1d(
            const_cast<void*>(lin.quant_map_tensor()->data()), 16, aurex::DType::F32);
        aurex::detail::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, &q_v);
    }
}

void append_hc_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                  const Qwen4ExpHyperConnectionLayer& hc,
                  Qwen4ExpBuffers& buf,
                  const bf16* pending_y, const float* pending_inj,
                  bool with_inject, float eps, int hidden_size, int lowrank, int rows = 1) {
    aurex::detail::append_hc_inject_add_grouped_rms_norm_bf16_l0(
        actx, cl,
        buf.hidden4.data_as<bf16>(),
        pending_y, pending_inj,
        hc.hc_norm_weight->data_as<float>(),
        buf.hc_N.data_as<bf16>(),
        eps, rows, 4, hidden_size, /*plus_one=*/true);
    l0_barrier(cl);
    aurex::detail::append_hc_decode_down_inject_bf16_l0(
        actx, cl,
        buf.hc_N.data_as<bf16>(),
        hc.mix_down_w->data_as<bf16>(),
        with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
        buf.hc_mix_down.data_as<bf16>(),
        with_inject ? buf.hc_inject_f32.data_as<float>() : nullptr,
        lowrank, hidden_size, 4, rows);
    l0_barrier(cl);
    aurex::detail::append_hc_decode_up_mix_bf16_l0(
        actx, cl,
        buf.hc_mix_down.data_as<bf16>(),
        hc.mix_up_w->data_as<bf16>(),
        buf.hc_N.data_as<bf16>(),
        buf.x.data_as<bf16>(),
        lowrank, hidden_size, 4, rows);
}

ze_command_list_handle_t create_regular_cl(aurex::Context& actx) {
    ze_command_list_desc_t desc{
        ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
        nullptr,
        actx.compute_ordinal(),
        0};
    ze_command_list_handle_t cl = nullptr;
    l0_check(zeCommandListCreate(actx.ze_context(), actx.ze_device(), &desc, &cl),
             "zeCommandListCreate(regular)");
    return cl;
}

} // namespace

bool Qwen4ExpBnb4Backend::BuildL0DecodePlan(Context& ctx, Session& session, int rows) {
    if (rows < 1 || rows > 4) return false;
    const bool dims_ok =
        (hidden_size_ == 2560 && cfg_.hc_lowrank == 320 && cfg_.num_experts == 512) ||
        (hidden_size_ == 2048 && cfg_.hc_lowrank == 256 && cfg_.num_experts == 256);
    if (cfg_.num_hidden_layers <= 0 ||
        cfg_.num_hidden_layers > Qwen4ExpL0DecodePlan::kMaxLayers ||
        !dims_ok || cfg_.num_experts_per_tok < 1 ||
        cfg_.num_experts_per_tok * rows > Qwen4ExpL0DecodePlan::kMaxTopK || !lmHeadQ8Enabled_ ||
        !lm_head_q8_weight_.valid() || !lm_head_q8_scale_.valid() ||
        !embed_host_.valid() || !embed_host_rows_ || !router_host_ids_ ||
        !router_host_weights_ || !esimd_moe_slots_host_ || !esimd_moe_ranks_host_ ||
        !esimd_moe_tokens_host_ || !esimd_moe_r2r_host_ || !esimd_moe_weights_host_) {
        return false;
    }
    if (rows > 1 && (!verify_down_.valid() || buf_.logits.shape(0) < rows)) {
        return false;
    }

    if (!mixer_.hc_norm_weight || !mixer_.mix_down_w || !mixer_.mix_up_w) return false;

    for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
        const auto& layer = layers_[L];
        const auto& cache = session.layerCaches_[L];
        if (!layer.attn_hc.hc_norm_weight || !layer.attn_hc.mix_down_w ||
            !layer.attn_hc.mix_up_w || !layer.attn_hc.inject_w ||
            !layer.mlp_hc.hc_norm_weight || !layer.mlp_hc.mix_down_w ||
            !layer.mlp_hc.mix_up_w || !layer.mlp_hc.inject_w ||
            !layer.router_w || !layer.shared_expert_gate_w ||
            !bnb4_l0_eligible(layer.shared_gate_up_proj) ||
            !bnb4_l0_eligible(layer.shared_down_proj)) {
            return false;
        }
        if (layer.is_linear) {
            if (!bnb4_l0_eligible(layer.linear_all_proj) ||
                !bnb4_l0_eligible(layer.linear_o_proj) ||
                !layer.linear_conv1d_weight || !layer.linear_norm_weight ||
                !layer.linear_A_log || !layer.linear_dt_bias ||
                !ops::supports_default_grouped_linear_delta_fastpath(
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.head_k_dim, layer.geom.head_v_dim,
                    layer.geom.kernel, layer.geom.conv_rows)) {
                return false;
            }
        } else {
            // Single-queue native L0 decode targets dense BF16 resident KV (zero L0<->SYCL ping-pong).
            if (!bnb4_l0_eligible(layer.qkv_proj) || !bnb4_l0_eligible(layer.o_proj) ||
                !layer.q_norm_weight || !layer.k_norm_weight ||
                cache.kv_stream_enabled || cache.k_scale.valid() || cache.v_scale.valid() ||
                !layer.index_k_weight.valid() || !cache.indexer_k.valid() ||
                cache.indexer_k_tail_only) {
                return false;
            }
        }
    }

    auto& actx = ctx.aurex();
    auto plan = std::make_unique<Qwen4ExpL0DecodePlan>();
    plan->actx = &actx;
    plan->session_id = session.session_instance_id();
    plan->runtime_gen = runtime_generation_;
    plan->topology_gen = topology_generation_;
    plan->session_capacity = session.Capacity();
    plan->rows = rows;
    plan->lm_head_q8 = lmHeadQ8Enabled_;
    plan->hidden4_ptr = buf_.hidden4.data();
    plan->x_ptr = buf_.x.data();
    plan->y_ptr = buf_.y.data();
    plan->logits_ptr = buf_.logits.data();
    plan->x_host_ptr = expert_executor_.x_host_ptr();
    plan->cpu_out_host_ptr = expert_executor_.cpu_out_host_ptr();
    plan->verify_down_ptr = (rows > 1) ? verify_down_.data() : nullptr;
    plan->linear_inputs_ptr = (rows > 1) ? verification_linear_inputs_for_test_ : nullptr;

    plan->events = std::make_unique<aurex::EventPool>(actx, Qwen4ExpL0DecodePlan::kTotalEvents, true, false);

    const size_t ctrl_bytes = static_cast<size_t>(rows) * sizeof(aurex::GraphControl);
    const size_t conv_bytes = static_cast<size_t>(rows) * 48u * sizeof(int);
    ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    void* ctrl_ptr = nullptr;
    l0_check(zeMemAllocDevice(actx.ze_context(), &mdesc, ctrl_bytes, 64, actx.ze_device(), &ctrl_ptr),
             "zeMemAllocDevice(d_ctrl)");
    plan->d_ctrl = static_cast<aurex::GraphControl*>(ctrl_ptr);

    void* conv_ptr = nullptr;
    l0_check(zeMemAllocDevice(actx.ze_context(), &mdesc, conv_bytes, 64, actx.ze_device(), &conv_ptr),
             "zeMemAllocDevice(d_conv_heads)");
    plan->d_conv_heads = static_cast<int*>(conv_ptr);

    void* h_ctrl_ptr = nullptr;
    l0_check(zeMemAllocHost(actx.ze_context(), &hdesc, ctrl_bytes, 64, &h_ctrl_ptr),
             "zeMemAllocHost(h_ctrl)");
    plan->h_ctrl = static_cast<aurex::GraphControl*>(h_ctrl_ptr);

    void* h_conv_ptr = nullptr;
    l0_check(zeMemAllocHost(actx.ze_context(), &hdesc, conv_bytes, 64, &h_conv_ptr),
             "zeMemAllocHost(h_conv_heads)");
    plan->h_conv_heads = static_cast<int*>(h_conv_ptr);

    // 1. Static embed_cl: uploads 4x repeated embedding row(s) + d_ctrl + d_conv_heads on comp_q.
    {
        ze_command_list_handle_t cl = create_regular_cl(actx);
        plan->embed_cl = cl;
        const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
        bf16* hidden4_dst = buf_.hidden4.data_as<bf16>();
        for (int r = 0; r < rows; ++r) {
            const uint8_t* src_row = embed_host_rows_ + static_cast<size_t>(r) * row_bytes;
            bf16* dst_row = hidden4_dst + static_cast<size_t>(r) * 4u * hidden_size_;
            for (int s = 0; s < 4; ++s) {
                l0_check(zeCommandListAppendMemoryCopy(
                             cl, dst_row + static_cast<size_t>(s) * hidden_size_,
                             src_row, row_bytes, nullptr, 0, nullptr),
                         "embed_cl copy hidden4");
            }
        }
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->d_ctrl, plan->h_ctrl, ctrl_bytes, nullptr, 0, nullptr),
                 "embed_cl copy d_ctrl");
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->d_conv_heads, plan->h_conv_heads, conv_bytes, nullptr, 0, nullptr),
                 "embed_cl copy d_conv_heads");
        l0_barrier(cl);
        l0_check(zeCommandListClose(cl), "zeCommandListClose(embed_cl)");
    }

    const int top_k = cfg_.num_experts_per_tok;
    const int k_dim = cfg_.indexer_kv_heads * cfg_.indexer_head_dim;
    const float full_sdpa_scale = 1.0f / std::sqrt(static_cast<float>(full_head_dim_));
    bf16* x_host_dst = expert_executor_.cpu_overlap_enabled() ? expert_executor_.x_host_ptr() : nullptr;

    auto record_post_attn = [&](ze_command_list_handle_t cl, int L) {
        const auto& layer = layers_[L];
        append_hc_l0(actx, cl, layer.mlp_hc, buf_,
                     buf_.y.data_as<bf16>(), buf_.hc_inject_f32.data_as<float>(),
                     /*with_inject=*/true, cfg_.rms_norm_eps, hidden_size_, cfg_.hc_lowrank, rows);
        l0_barrier(cl);
        aurex::detail::append_moe_front_fused_bf16_l0(
            actx, cl,
            layer.router_w->data_as<bf16>(),
            layer.shared_expert_gate_w->data_as<bf16>(),
            buf_.x.data_as<bf16>(),
            buf_.router_scores.data_as<bf16>(),
            buf_.shared_gate_buf.data_as<bf16>(),
            x_host_dst,
            hidden_size_, cfg_.num_experts, rows);
        l0_barrier(cl);
        if (cfg_.num_experts == 512) {
            aurex::detail::append_router_softmax_topk512_bf16_l0(
                actx, cl,
                buf_.router_scores.data_as<bf16>(),
                router_host_ids_, router_host_weights_,
                rows, top_k, true);
        } else {
            aurex::detail::append_router_softmax_topk256_bf16_l0(
                actx, cl,
                buf_.router_scores.data_as<bf16>(),
                router_host_ids_, router_host_weights_,
                rows, top_k, true);
        }
        l0_barrier(cl, plan->ev_route(L));
        append_bnb4_gate_up_swiglu_l0(
            actx, cl, layer.shared_gate_up_proj,
            buf_.x.data(), buf_.shared_inter_buf.data(),
            cfg_.shared_expert_intermediate_size, rows);
        l0_barrier(cl);
        append_bnb4_gemv_l0(
            actx, cl, layer.shared_down_proj,
            buf_.shared_inter_buf.data(), buf_.shared_out_buf.data(), rows);
        l0_barrier(cl);
    };

    auto* down_base = (rows == 1) ? resident_down_.data_as<float>() : verify_down_.data_as<float>();
    const float* cpu_out_host = expert_executor_.cpu_overlap_enabled()
        ? expert_executor_.cpu_out_host_ptr() : nullptr;
    auto* sh_out_base = buf_.shared_out_buf.data_as<bf16>();
    auto* sh_gate_base = buf_.shared_gate_buf.data_as<bf16>();
    auto* y_base = buf_.y.data_as<bf16>();
    const int full_qkv_stride = full_q_proj_dim_ + 2 * full_kv_dim_;

    for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
        auto& layer = layers_[L];
        auto& cache = session.layerCaches_[L];
        const bool has_pending_mlp = (L >= 2);
        const bf16* pending_y = has_pending_mlp ? buf_.y.data_as<bf16>() : nullptr;
        const float* pending_inj = has_pending_mlp ? buf_.hc_inject_f32.data_as<float>() : nullptr;

        ze_command_list_handle_t cl = create_regular_cl(actx);
        plan->layer_cl[L] = cl;
        append_hc_l0(actx, cl, layer.attn_hc, buf_,
                     pending_y, pending_inj,
                     /*with_inject=*/true, cfg_.rms_norm_eps, hidden_size_, cfg_.hc_lowrank, rows);
        l0_barrier(cl);

        if (layer.is_linear) {
            append_bnb4_gemv_l0(actx, cl, layer.linear_all_proj, buf_.x.data(), buf_.linear_all.data(), rows);
            l0_barrier(cl);
            if (rows > 1 && verification_linear_inputs_for_test_ != nullptr) {
                bf16* dst_lin = verification_linear_inputs_for_test_ +
                                static_cast<size_t>(L) * 4u * linear_all_dim_;
                l0_check(zeCommandListAppendMemoryCopy(
                             cl, dst_lin, buf_.linear_all.data(),
                             static_cast<size_t>(rows) * linear_all_dim_ * sizeof(bf16),
                             nullptr, 0, nullptr),
                         "layer_cl copy verification_linear_inputs");
            }
            const int gdn_v_dim = layer.geom.v_heads * layer.geom.head_v_dim;
            if (rows == 2) {
                aurex::detail::append_gdn_decode_2step_esimd_bf16_l0(
                    actx, cl,
                    buf_.linear_all.data_as<bf16>(),
                    layer.linear_conv1d_weight->data_as<bf16>(),
                    layer.linear_norm_weight->data_as<float>(),
                    layer.linear_A_log->data_as<float>(),
                    layer.linear_dt_bias->data_as<bf16>(),
                    cache.linear_state.data_as<float>(),
                    cache.linear_conv_state.data_as<float>(),
                    buf_.attn_out.data_as<bf16>(),
                    0, &plan->d_conv_heads[0 * 48 + L],
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale,
                    /*sigmoid_gate=*/true, /*commit_history=*/true);
                l0_barrier(cl);
            } else {
                for (int r = 0; r < rows; ++r) {
                    aurex::detail::append_gdn_decode_esimd_bf16_l0(
                        actx, cl,
                        buf_.linear_all.data_as<bf16>() + static_cast<size_t>(r) * linear_all_dim_,
                        layer.linear_conv1d_weight->data_as<bf16>(),
                        layer.linear_norm_weight->data_as<float>(),
                        layer.linear_A_log->data_as<float>(),
                        layer.linear_dt_bias->data_as<bf16>(),
                        cache.linear_state.data_as<float>(),
                        cache.linear_conv_state.data_as<float>(),
                        buf_.attn_out.data_as<bf16>() + static_cast<size_t>(r) * gdn_v_dim,
                        0, &plan->d_conv_heads[r * 48 + L],
                        layer.geom.q_heads, layer.geom.v_heads,
                        layer.geom.eps, layer.geom.scale,
                        /*sigmoid_gate=*/true, /*commit_history=*/true);
                    l0_barrier(cl);
                }
            }
            append_bnb4_gemv_l0(actx, cl, layer.linear_o_proj, buf_.attn_out.data(), buf_.y.data(), rows);
        } else {
            const auto w_idxk = aurex::TensorView::make_2d(
                const_cast<void*>(layer.index_k_weight.data()), k_dim, hidden_size_, aurex::DType::BF16);
            const auto x_v = (rows == 1)
                ? aurex::TensorView::make_1d(buf_.x.data(), hidden_size_, aurex::DType::BF16)
                : aurex::TensorView::make_2d(buf_.x.data(), rows, hidden_size_, aurex::DType::BF16);
            const auto idxk_out_v = (rows == 1)
                ? aurex::TensorView::make_1d(buf_.indexer_qk.data(), k_dim, aurex::DType::BF16)
                : aurex::TensorView::make_2d(buf_.indexer_qk.data(), rows, k_dim, aurex::DType::BF16);
            aurex::detail::append_gemv_bf16_l0(actx, cl, w_idxk, x_v, idxk_out_v);
            append_bnb4_gemv_l0(actx, cl, layer.qkv_proj, buf_.x.data(), buf_.full_qkv.data(), rows);
            l0_barrier(cl);

            // Static ctrl-indexed copy of indexer_k rows eliminates per-token dyn_hot_cl rebuilds.
            aurex::detail::append_copy_row_by_ctrl_bf16_l0(
                actx, cl,
                buf_.indexer_qk.data_as<bf16>(),
                cache.indexer_k.data_as<bf16>(),
                &plan->d_ctrl[0], k_dim, rows, 0);

            const auto qn_v = aurex::TensorView::make_1d(
                const_cast<void*>(layer.q_norm_weight->data()), full_head_dim_, aurex::DType::BF16);
            const auto kn_v = aurex::TensorView::make_1d(
                const_cast<void*>(layer.k_norm_weight->data()), full_head_dim_, aurex::DType::BF16);
            const auto kc_v = aurex::TensorView::make_3d(
                cache.k.data(), full_kv_heads_, session.Capacity(), full_head_dim_, aurex::DType::BF16);
            const auto vc_v = aurex::TensorView::make_3d(
                cache.v.data(), full_kv_heads_, session.Capacity(), full_head_dim_, aurex::DType::BF16);

            for (int r = 0; r < rows; ++r) {
                const auto qkv_v = aurex::TensorView::make_1d(
                    buf_.full_qkv.data_as<bf16>() + static_cast<size_t>(r) * full_qkv_stride,
                    full_qkv_stride, aurex::DType::BF16);
                const auto q_v = aurex::TensorView::make_2d(
                    buf_.q.data_as<bf16>() + static_cast<size_t>(r) * full_q_dim_,
                    full_q_heads_, full_head_dim_, aurex::DType::BF16);
                const auto z_v = aurex::TensorView::make_2d(
                    buf_.z.data_as<bf16>() + static_cast<size_t>(r) * full_q_dim_,
                    full_q_heads_, full_head_dim_, aurex::DType::BF16);
                aurex::detail::append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
                    actx, cl, qkv_v, qn_v, kn_v, kc_v, vc_v, q_v, z_v,
                    &plan->d_ctrl[r], full_q_heads_, full_kv_heads_, full_head_dim_,
                    /*rotary_dim=*/64, cfg_.rope.rope_theta, cfg_.rms_norm_eps);
            }
            l0_barrier(cl);
            for (int r = 0; r < rows; ++r) {
                const auto q_v_sdpa = aurex::TensorView::make_3d(
                    buf_.q.data_as<bf16>() + static_cast<size_t>(r) * full_q_dim_,
                    1, full_q_heads_, full_head_dim_, aurex::DType::BF16);
                const auto ao_v_sdpa = aurex::TensorView::make_3d(
                    buf_.attn_out.data_as<bf16>() + static_cast<size_t>(r) * full_q_dim_,
                    1, full_q_heads_, full_head_dim_, aurex::DType::BF16);
                aurex::detail::append_sdpa_decode_bf16_ctrl_l0(
                    actx, cl, q_v_sdpa, kc_v, vc_v, ao_v_sdpa,
                    &plan->d_ctrl[r], full_q_heads_, full_kv_heads_,
                    session.Capacity(), full_sdpa_scale);
            }
            l0_barrier(cl);
            const auto ao_flat = aurex::TensorView::make_1d(
                buf_.attn_out.data(), static_cast<int64_t>(rows) * full_q_dim_, aurex::DType::BF16);
            const auto z_flat = aurex::TensorView::make_1d(
                buf_.z.data(), static_cast<int64_t>(rows) * full_q_dim_, aurex::DType::BF16);
            aurex::detail::append_sigmoid_mul_bf16_l0(actx, cl, ao_flat, z_flat, ao_flat);
            l0_barrier(cl);
            append_bnb4_gemv_l0(actx, cl, layer.o_proj, buf_.attn_out.data(), buf_.y.data(), rows);
        }
        l0_barrier(cl);
        record_post_attn(cl, L);
        l0_check(zeCommandListClose(cl), "zeCommandListClose(layer_cl)");

        // Static acc_cl[L]: fixed-address moe_ordered_accumulate reading per-layer pinned r2r/weights.
        {
            ze_command_list_handle_t acl = create_regular_cl(actx);
            plan->acc_cl[L] = acl;
            for (int r = 0; r < rows; ++r) {
                const int* r2r_ptr = esimd_moe_r2r_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                const float* w_ptr = esimd_moe_weights_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                aurex::detail::append_moe_ordered_accumulate_bf16_l0(
                    actx, acl,
                    down_base + static_cast<size_t>(r) * top_k * hidden_size_,
                    cpu_out_host, r2r_ptr, w_ptr,
                    sh_out_base + static_cast<size_t>(r) * hidden_size_,
                    sh_gate_base + r,
                    y_base + static_cast<size_t>(r) * hidden_size_,
                    top_k, hidden_size_);
            }
            l0_barrier(acl, L == 0 ? plan->ev_l0_done() : nullptr);
            l0_check(zeCommandListClose(acl), "zeCommandListClose(acc_cl)");
        }

        // Recyclable dyn_hot_cl[L] (for rare GPU cold staging overflow only).
        {
            ze_command_list_handle_t dcl = create_regular_cl(actx);
            plan->dyn_hot_cl[L] = dcl;
            l0_check(zeCommandListClose(dcl), "zeCommandListClose(dyn_hot_cl init)");
        }
    }

    // Tail head_cl: final mixer HC (consuming last-layer pending MLP residual) + Q8 LM Head.
    {
        ze_command_list_handle_t cl = create_regular_cl(actx);
        plan->head_cl = cl;
        append_hc_l0(actx, cl, mixer_, buf_,
                     buf_.y.data_as<bf16>(), buf_.hc_inject_f32.data_as<float>(),
                     /*with_inject=*/false, cfg_.rms_norm_eps, hidden_size_, cfg_.hc_lowrank, rows);
        l0_barrier(cl);
        const auto w_v = aurex::TensorView::make_2d(
            lm_head_q8_weight_.data(), cfg_.vocab_size, hidden_size_, aurex::DType::I8);
        const auto s_v = aurex::TensorView::make_2d(
            lm_head_q8_scale_.data(), cfg_.vocab_size, hidden_size_ / 64, aurex::DType::F32);
        const auto x_v = aurex::TensorView::make_2d(
            buf_.x.data(), rows, hidden_size_, aurex::DType::BF16);
        const auto y_v = aurex::TensorView::make_2d(
            buf_.logits.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
        aurex::detail::append_gemv_w8a16_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64);
        l0_barrier(cl, plan->ev_head_done());
        l0_check(zeCommandListClose(cl), "zeCommandListClose(head)");
    }

    plan->compiled = true;
    l0_decode_plans_[static_cast<size_t>(rows - 1)] = std::move(plan);
    AILA_LOG_DEBUG("[Q4E L0Decode] compiled %d-layer rows=%d single-queue native L0 decode plan (hidden=%d, experts=%d, q8_head=1, capacity=%d)",
                   cfg_.num_hidden_layers, rows, hidden_size_, cfg_.num_experts, session.Capacity());
    return true;
}

bool Qwen4ExpBnb4Backend::TryForwardL0Decode(
    Context& ctx, Session& session, const int* tokenIdsDevice,
    const ForwardOptions& options, int count) {
    if (count < 1 || count > 4) return false;
    static const bool s_l0_decode = aila::env::read_flag("AILA_Q4E_L0_DECODE", true);
    if (!s_l0_decode) return false;

    auto& plan_slot = l0_decode_plans_[static_cast<size_t>(count - 1)];

    // For count==1, activate on the 2nd consecutive count==1 decode step so MTP mode
    // (which only runs count==1 once at token 0 before switching to count>=2 verify windows)
    // avoids building an unused single-token L0 plan.
    if (count == 1 && !plan_slot && consecutive_b1_decode_steps_ < 1) return false;

    static const std::string s_dump_dir = aila::env::read_string("AILA_DEBUG_Q4E_DUMP_DIR", "");
    static const bool s_profile = aila::env::read_flag("AILA_PROFILE_Q4E_DECODE", false);
    static const bool s_stages = aila::env::read_flag("AILA_PROFILE_Q4E_STAGES", false);
    static const bool s_decode_stage_events = aila::env::read_flag("AILA_Q4E_DECODE_STAGE_EVENTS", false);
    static const bool s_work_summary = aila::env::read_flag("AILA_Q4E_WORK_SUMMARY", false);
    static const bool s_fuse_shared = aila::env::read_flag("AILA_Q4E_MOE_SHARED_FUSED", true);
    static const bool s_decode_pending_mlp = aila::env::read_flag("AILA_Q4E_DECODE_PENDING_MLP_RESIDUAL", true);
    static const bool s_moe_front_fused = aila::env::read_flag("AILA_Q4E_MOE_FRONT_FUSED", true);

    if (!s_fuse_shared || !s_decode_pending_mlp || !s_moe_front_fused ||
        !s_dump_dir.empty() || s_stages || s_decode_stage_events || s_profile ||
        (count == 1 && options.decode_verification) ||
        (count > 1 && !options.decode_verification) ||
        options.prefill_remaining >= 0 ||
        !options.need_logits || options.checkpoint_after > 0 ||
        decodeHcReferenceForTest_ || gpuNf4Q8ReferenceForTest_ ||
        component_profile_active_for_test_ || resident_probe_ != nullptr ||
        session.HasVisionOrMrope() ||
        session.graph_gdn_state_enabled_ || !adaptive_cache_.IsAllocated() ||
        host_arena_.NumLayers() <= 0 || !lmHeadQ8Enabled_ || !embed_host_.valid()) {
        return false;
    }
    if (count > 1) {
        if (!verify_down_.valid() || buf_.logits.shape(0) < count ||
            verification_hidden_in_for_test_ || verification_attn_in_for_test_ ||
            verification_attn_raw_for_test_ || verification_attn_out_for_test_ ||
            verification_router_inputs_for_test_ || verification_router_x_for_test_) {
            return false;
        }
        if (expert_executor_.cpu_overlap_enabled() &&
            (!expert_executor_.CanExecuteArenaColdRows(count) || !expert_executor_.cpu_out_host_ptr())) {
            return false;
        }
    } else if (expert_executor_.cpu_overlap_enabled() && !expert_executor_.cpu_out_host_ptr()) {
        return false;
    }

    const int start_pos = session.currentLength_;
    const int cached_len = start_pos + count;
    if (cached_len > session.Capacity()) return false;

    const int compress_ratio = cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4;
    const int block_topk = (cfg_.indexer_budget > 0 ? cfg_.indexer_budget : 2048) / compress_ratio;
    const bool dense_phase = ((cached_len / compress_ratio) <= block_topk);
    // Above 2051 tokens (sparse QSA), stay on the pure SYCL Aurex ESIMD path to avoid
    // 10-12x L0<->SYCL queue drain round-trips per step.
    if (!dense_phase) return false;

    ensure_runtime_buffers(ctx, count);

    const void* expected_verify_down = (count > 1) ? verify_down_.data() : nullptr;
    const void* expected_linear_inputs = (count > 1) ? verification_linear_inputs_for_test_ : nullptr;
    const bool plan_valid = plan_slot && plan_slot->compiled &&
        plan_slot->rows == count &&
        plan_slot->session_id == session.session_instance_id() &&
        plan_slot->runtime_gen == runtime_generation_ &&
        plan_slot->topology_gen == topology_generation_ &&
        plan_slot->session_capacity == session.Capacity() &&
        plan_slot->lm_head_q8 == lmHeadQ8Enabled_ &&
        plan_slot->hidden4_ptr == buf_.hidden4.data() &&
        plan_slot->x_ptr == buf_.x.data() &&
        plan_slot->y_ptr == buf_.y.data() &&
        plan_slot->logits_ptr == buf_.logits.data() &&
        plan_slot->x_host_ptr == expert_executor_.x_host_ptr() &&
        plan_slot->cpu_out_host_ptr == expert_executor_.cpu_out_host_ptr() &&
        plan_slot->verify_down_ptr == expected_verify_down &&
        plan_slot->linear_inputs_ptr == expected_linear_inputs;
    if (!plan_valid) {
        plan_slot.reset();
        if (!BuildL0DecodePlan(ctx, session, count)) {
            return false;
        }
    }

    auto& plan = *plan_slot;
    auto& actx = *plan.actx;
    using prof_clock = std::chrono::steady_clock;
    auto prof_ms = [](prof_clock::time_point a, prof_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto prof_t0 = prof_clock::now();
    const auto adaptive_stats0 = adaptive_cache_.Stats();
    const auto cold_stats0 = expert_executor_.stats();
    double prof_router_sync_ms = 0.0;
    double prof_ple_ms = 0.0;
    double prof_experts_ms = 0.0;
    double prof_head_ms = 0.0;

    if (expert_executor_.cpu_overlap_enabled() &&
        ops::cpu::TilePoolPinningEnabled() && ops::cpu::PhysicalCoreCount() >= 6) {
        static thread_local bool s_host_pinned = false;
        if (!s_host_pinned) {
            ops::cpu::PinCurrentThreadToNonWorkerCores();
            s_host_pinned = true;
        }
    }

    if (count > 1 || !last_forward_was_l0_) {
        ctx.queue().wait_and_throw();
    }
    if (embed_h2d_event_ != sycl::event{}) {
        embed_h2d_event_.wait_and_throw();
        embed_h2d_event_ = sycl::event{};
    }

    // 1. Obtain token ID(s) and gather embedding row(s) from mmap into pinned embed_host_rows_.
    if (options.host_token_ids) {
        for (int r = 0; r < count; ++r) embed_host_ids_[r] = options.host_token_ids[r];
    } else {
        ctx.memcpy_d2h(embed_host_ids_, tokenIdsDevice, static_cast<size_t>(count) * sizeof(int));
    }
    const int64_t vocab_rows = embed_host_.shape[0];
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
    for (int r = 0; r < count; ++r) {
        const int token_id = embed_host_ids_[r];
        if (token_id < 0 || token_id >= vocab_rows) {
            throw std::runtime_error("Qwen4ExpBnb4Backend: token id " + std::to_string(token_id) + " outside the embedding table");
        }
        std::memcpy(embed_host_rows_ + static_cast<size_t>(r) * row_bytes,
                    embed_host_.ptr + static_cast<size_t>(token_id) * row_bytes, row_bytes);
    }

    ple_ticket_ = ple_.prepare(ctx, session.ple_state_, embed_host_ids_, count,
                               &session, session.generation(), start_pos,
                               session.ple_ticket_epoch());
    ple_next_ticket_.valid = false;

    if (count > 1 || start_pos == 0) {
        session.consecutive_no_miss_layers_ = 0;
    }
    cold_split_this_forward_ = (count == 1) && cold_split_num_ > 0 && direct_arena_stage_ && copy_q_ != nullptr;

    plan.events->reset_all();

    for (int r = 0; r < count; ++r) {
        plan.h_ctrl[r] = aurex::GraphControl{};
        plan.h_ctrl[r].step = start_pos + r;
        plan.h_ctrl[r].seq_len = start_pos + r + 1;
        for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
            plan.h_conv_heads[r * 48 + L] = layers_[L].is_linear
                ? ((session.layerCaches_[L].linear_conv_head + r) % 3)
                : 0;
        }
        for (int L = cfg_.num_hidden_layers; L < Qwen4ExpL0DecodePlan::kMaxLayers; ++L) {
            plan.h_conv_heads[r * 48 + L] = 0;
        }
    }

    const int top_k = cfg_.num_experts_per_tok;
    const int intermediate = cfg_.moe_intermediate_size;

    auto* h_base = buf_.moe_h.data_as<bf16>();
    auto* down_base = (count == 1) ? resident_down_.data_as<float>() : verify_down_.data_as<float>();
    auto* x_base = buf_.x.data_as<bf16>();
    auto* y_base = buf_.y.data_as<bf16>();

    ze_command_queue_handle_t comp_q = actx.ze_compute_queue();

    auto get_or_build_hot_cl = [&](int L, int h_cnt) -> ze_command_list_handle_t {
        ze_command_list_handle_t& slot_cl = plan.hot_cl[L][h_cnt];
        if (slot_cl) return slot_cl;
        const size_t bank = static_cast<size_t>((L * 2) * 4) * 16;
        const auto* dst_slots = esimd_moe_slots_host_ + bank;
        const int* dst_ranks = esimd_moe_ranks_host_ + bank;
        const int* dst_tokens = (count > 1) ? (esimd_moe_tokens_host_ + bank) : nullptr;
        ze_command_list_handle_t hcl = create_regular_cl(actx);
        aurex::detail::append_moe_nf4_nested256_gate_up_swiglu_bf16_l0(
            actx, hcl, dst_slots, nullptr, dst_tokens, nullptr,
            x_base, h_base, h_cnt, hidden_size_, intermediate);
        l0_barrier(hcl);
        aurex::detail::append_moe_nf4_nested256_down_to_rank_f32_l0(
            actx, hcl, dst_slots, nullptr, dst_ranks, dst_tokens, nullptr,
            h_base, down_base, h_cnt, top_k, intermediate, hidden_size_);
        l0_barrier(hcl);
        l0_check(zeCommandListClose(hcl), "zeCommandListClose(lazy hot_cl)");
        slot_cl = hcl;
        return slot_cl;
    };

    // 2. Submit static {embed_cl, layer_cl[0]} in ONE single WDDM submit.
    {
        ze_command_list_handle_t init_batch[2] = { plan.embed_cl, plan.layer_cl[0] };
        l0_check(zeCommandQueueExecuteCommandLists(comp_q, 2, init_batch, nullptr),
                 "exec {embed_cl, layer_cl[0]}");
    }

    struct L0CpuGuard {
        aila::Qwen4ExpExpertExecutor& exec;
        bool active = false;
        ~L0CpuGuard() noexcept {
            if (active) exec.AbortResidentCold();
        }
    } cpu_guard{expert_executor_};

    for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
        // Wait for router_softmax_topk (+ x_host mirror). GPU continues running shared expert on comp_q.
        {
            const auto t_r0 = prof_clock::now();
            if (L == 0 && adaptive_cache_.HasPendingSwaps()) {
                adaptive_cache_.CompletePendingSwaps();
            }
            l0_check(zeEventHostSynchronize(plan.ev_route(L), UINT64_MAX), "sync ev_route");
            if (expert_executor_.cpu_overlap_enabled()) {
                expert_executor_.MarkComputeQueueSyncedAfterRoute();
            }
            prof_router_sync_ms += prof_ms(t_r0, prof_clock::now());
        }

        const auto t_exp0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};

        // 3a. Classify hits vs misses across all rows via adaptive cache.
        int hit_count = 0;
        std::array<int, 32> hit_slots{}, hit_ranks{}, hit_tokens{};
        std::array<int, 4> row_miss_count{};
        std::array<std::array<int, 16>, 4> row_miss_experts{}, row_miss_ranks{};
        int total_misses = 0;
        for (int r = 0; r < count; ++r) {
            const int* r_ids = router_host_ids_ + r * top_k;
            for (int k = 0; k < top_k; ++k) {
                const int exp_id = r_ids[k];
                const int slot = adaptive_cache_.GetSlot(L, exp_id);
                if (slot >= 0) {
                    hit_slots[hit_count] = slot;
                    hit_ranks[hit_count] = k;
                    hit_tokens[hit_count] = r;
                    ++hit_count;
                } else {
                    const int m = row_miss_count[r]++;
                    row_miss_experts[r][m] = exp_id;
                    row_miss_ranks[r][m] = k;
                    ++total_misses;
                }
            }
            if (cold_epoch_enabled_) {
                adaptive_cache_.ObserveRouting(L, r_ids, top_k, 1.0f);
            }
            if (export_enabled_ && cold_epoch_enabled_) {
                export_policy_.Observe(L, r_ids, 1, top_k, false);
            }
        }
        if (count == 1) {
            if (total_misses > 0) session.consecutive_no_miss_layers_ = 0;
            else ++session.consecutive_no_miss_layers_;
        }

        // 3b. Launch CPU Cold Experts immediately (overlaps GPU shared expert + hot experts on comp_q).
        int total_cpu_count = 0;
        std::array<int, 4> row_cpu_begin{0, 0, 0, 0};
        std::array<int, 4> row_cpu_count{0, 0, 0, 0};
        bool direct_stage_for_row = direct_arena_stage_;
        int gpu_cold_count = 0;
        std::array<int, 32> gpu_cold_experts{}, gpu_cold_ranks{}, gpu_cold_tokens{};

        if (count == 1) {
            const int miss_count = row_miss_count[0];
            int cpu_count = 0;
            if (expert_executor_.cpu_overlap_enabled() && miss_count > 0) {
                int cpu_target = miss_count;
                if (cold_split_this_forward_ && cold_split_num_ > 0 && direct_arena_stage_) {
                    cold_split_credit_ += miss_count * cold_split_num_;
                    const int gpu_share = std::min(miss_count, cold_split_credit_ >> 8);
                    cold_split_credit_ &= 255;
                    cpu_target = miss_count - gpu_share;
                    direct_stage_for_row = true;
                }
                if (cpu_target > 0) {
                    cpu_count = expert_executor_.StartArenaCold(
                        host_arena_, L, row_miss_experts[0].data(), row_miss_ranks[0].data(),
                        cpu_target, nullptr, 0, 1);
                }
            }
            total_cpu_count = cpu_count;
            row_cpu_count[0] = cpu_count;
            for (int m = cpu_count; m < miss_count; ++m) {
                gpu_cold_experts[gpu_cold_count] = row_miss_experts[0][m];
                gpu_cold_ranks[gpu_cold_count] = row_miss_ranks[0][m];
                gpu_cold_tokens[gpu_cold_count] = 0;
                ++gpu_cold_count;
            }
        } else {
            if (expert_executor_.cpu_overlap_enabled() && total_misses > 0) {
                std::array<int, 32> flat_experts{}, flat_ranks{};
                int flat_n = 0;
                const int per_row_cap = std::max(0, expert_executor_.max_cpu_credits());
                for (int r = 0; r < count; ++r) {
                    row_cpu_begin[r] = flat_n;
                    const int take = std::min(row_miss_count[r], per_row_cap);
                    for (int m = 0; m < take; ++m) {
                        flat_experts[flat_n] = row_miss_experts[r][m];
                        flat_ranks[flat_n] = row_miss_ranks[r][m];
                        ++flat_n;
                    }
                    row_cpu_count[r] = take;
                    for (int m = take; m < row_miss_count[r]; ++m) {
                        gpu_cold_experts[gpu_cold_count] = row_miss_experts[r][m];
                        gpu_cold_ranks[gpu_cold_count] = row_miss_ranks[r][m];
                        gpu_cold_tokens[gpu_cold_count] = r;
                        ++gpu_cold_count;
                    }
                }
                if (flat_n > 0) {
                    total_cpu_count = expert_executor_.StartArenaColdRows(
                        host_arena_, L, count, flat_experts.data(), flat_ranks.data(),
                        row_cpu_begin.data(), row_cpu_count.data(), flat_n, nullptr);
                    if (total_cpu_count != flat_n) {
                        // Safety fallback: stage all misses on GPU if CPU worker refused batch.
                        total_cpu_count = 0;
                        row_cpu_begin = {0, 0, 0, 0};
                        row_cpu_count = {0, 0, 0, 0};
                        gpu_cold_count = 0;
                        for (int r = 0; r < count; ++r) {
                            for (int m = 0; m < row_miss_count[r]; ++m) {
                                gpu_cold_experts[gpu_cold_count] = row_miss_experts[r][m];
                                gpu_cold_ranks[gpu_cold_count] = row_miss_ranks[r][m];
                                gpu_cold_tokens[gpu_cold_count] = r;
                                ++gpu_cold_count;
                            }
                        }
                    }
                }
            } else if (total_misses > 0) {
                for (int r = 0; r < count; ++r) {
                    for (int m = 0; m < row_miss_count[r]; ++m) {
                        gpu_cold_experts[gpu_cold_count] = row_miss_experts[r][m];
                        gpu_cold_ranks[gpu_cold_count] = row_miss_ranks[r][m];
                        gpu_cold_tokens[gpu_cold_count] = r;
                        ++gpu_cold_count;
                    }
                }
            }
        }
        cpu_guard.active = (total_cpu_count > 0);

        StagingBatch staging{};
        if (gpu_cold_count > 0) {
            sycl::queue& dma_q = copy_q_ ? *copy_q_ : ctx.queue();
            staging = adaptive_cache_.StageColdExpertsAsync(
                host_arena_, dma_q, L, gpu_cold_experts.data(), gpu_cold_count,
                ping_pong_index_, &expert_executor_, direct_stage_for_row);
            ping_pong_index_ ^= 1;
        }

        // 3c. Prepare lazily-cached static hot_cl[L][hit_count].
        const auto& nested_meta = host_arena_.GetLayerNestedMetadata(L);
        if (hit_count > 0) {
            const size_t bank = static_cast<size_t>((L * 2) * 4) * 16;
            auto* dst_slots = esimd_moe_slots_host_ + bank;
            auto* dst_ranks = esimd_moe_ranks_host_ + bank;
            auto* dst_tokens = esimd_moe_tokens_host_ + bank;
            static_assert(sizeof(aurex::MoeNf4NestedSlotDesc) == sizeof(ops::MoeExpertSlotDev),
                          "MoeNf4NestedSlotDesc layout mismatch");
            for (int i = 0; i < hit_count; ++i) {
                const auto dev = adaptive_cache_.GetResidentSlotDev(hit_slots[i], &nested_meta);
                std::memcpy(&dst_slots[i], &dev, sizeof(dev));
                dst_ranks[i] = hit_ranks[i];
                if (count > 1) dst_tokens[i] = hit_tokens[i];
            }
        }

        ze_command_list_handle_t pending_cls[4]{};
        uint32_t pending_n = 0;

        if (staging.count > 0) {
            ze_command_list_handle_t dcl = plan.dyn_hot_cl[L];
            l0_check(zeCommandListReset(dcl), "zeCommandListReset(dyn_hot_cl)");
            staging.ready_event.wait_and_throw();
            const size_t bank = static_cast<size_t>((L * 2 + 1) * 4) * 16;
            auto* dst_slots = esimd_moe_slots_host_ + bank;
            auto* dst_ranks = esimd_moe_ranks_host_ + bank;
            auto* dst_tokens = esimd_moe_tokens_host_ + bank;
            for (int i = 0; i < staging.count; ++i) {
                const auto dev = adaptive_cache_.GetStagingSlotDev(
                    staging.ping_pong_index, staging.staging_slots[i], &nested_meta);
                std::memcpy(&dst_slots[i], &dev, sizeof(dev));
                dst_ranks[i] = gpu_cold_ranks[i];
                if (count > 1) dst_tokens[i] = gpu_cold_tokens[i];
            }
            const int* cold_tokens_ptr = (count > 1) ? dst_tokens : nullptr;
            auto* cold_h = h_base + static_cast<size_t>(hit_count) * intermediate;
            aurex::detail::append_moe_nf4_nested256_gate_up_swiglu_bf16_l0(
                actx, dcl, dst_slots, nullptr, cold_tokens_ptr,
                dst_slots[0].gate_up_nested.nested_quant_map,
                x_base, cold_h, staging.count, hidden_size_, intermediate);
            l0_barrier(dcl);
            aurex::detail::append_moe_nf4_nested256_down_to_rank_f32_l0(
                actx, dcl, dst_slots, nullptr, dst_ranks, cold_tokens_ptr,
                dst_slots[0].down_nested.nested_quant_map,
                cold_h, down_base, staging.count, top_k, intermediate, hidden_size_);
            l0_barrier(dcl);
            l0_check(zeCommandListClose(dcl), "zeCommandListClose(dyn_hot_cl)");
            if (hit_count > 0) pending_cls[pending_n++] = get_or_build_hot_cl(L, hit_count);
            pending_cls[pending_n++] = dcl;
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, pending_n, pending_cls, nullptr), "exec hot+staging");
            pending_n = 0;
        } else {
            if (hit_count > 0) {
                pending_cls[pending_n++] = get_or_build_hot_cl(L, hit_count);
            }
            if (total_cpu_count > 0 && pending_n > 0) {
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, pending_n, pending_cls, nullptr),
                         "exec static hot_cl");
                pending_n = 0;
            }
        }

        // 3d. Fill per-layer pinned weights & join CPU Cold Experts.
        for (int r = 0; r < count; ++r) {
            int* dst_r2r = esimd_moe_r2r_host_ + static_cast<size_t>(L * 4 + r) * 16u;
            float* dst_weights = esimd_moe_weights_host_ + static_cast<size_t>(L * 4 + r) * 16u;
            std::fill_n(dst_r2r, 16, -1);
            std::memcpy(dst_weights, router_host_weights_ + static_cast<size_t>(r) * top_k,
                        static_cast<size_t>(top_k) * sizeof(float));
        }

        if (total_cpu_count > 0) {
            if (count == 1) {
                (void)expert_executor_.JoinResidentCold(down_base, nullptr);
                cpu_guard.active = false;
                const auto* cpu_rows = expert_executor_.ResidentCpuHostRows();
                if (cpu_rows) {
                    int* dst_r2r = esimd_moe_r2r_host_ + static_cast<size_t>(L * 4) * 16u;
                    std::memcpy(dst_r2r, cpu_rows->rank_to_row.data(), 16 * sizeof(int));
                }
                expert_executor_.FinishResidentCpuRead(sycl::event{});
            } else {
                for (int r = 0; r < count; ++r) {
                    (void)expert_executor_.JoinArenaColdRowsRow(
                        down_base + static_cast<size_t>(r) * top_k * hidden_size_, r, nullptr);
                    const auto* cpu_rows = expert_executor_.ResidentCpuHostRows();
                    if (cpu_rows && row_cpu_count[r] > 0) {
                        int* dst_r2r = esimd_moe_r2r_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                        for (int k = 0; k < top_k; ++k) {
                            const int local_row = cpu_rows->rank_to_row[static_cast<size_t>(k)];
                            if (local_row >= 0) {
                                dst_r2r[k] = row_cpu_begin[r] + local_row;
                            }
                        }
                    }
                    expert_executor_.FinishResidentCpuRead(sycl::event{});
                }
                cpu_guard.active = false;
            }
        }

        // 3e. Submit [pending_cls...] + static acc_cl[L] + NEXT layer (or head_cl) in ONE WDDM batch.
        if (staging.count > 0) {
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.acc_cl[L], nullptr), "exec acc_cl[L] staging");
            l0_check(zeCommandQueueSynchronize(comp_q, UINT64_MAX), "sync staging acc_cl");
            adaptive_cache_.RecordStagingConsumer(staging.ping_pong_index, sycl::event{});
            if (L == 0) {
                const auto t_ple0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};
                ops::hc_inject_add(ctx, buf_.hidden4.data_as<bf16>(), y_base,
                                   buf_.hc_inject_f32.data_as<float>(), count, hidden_size_, 4);
                ple_.consume(ctx, ple_ticket_, session.ple_state_,
                             buf_.hidden4.data_as<bf16>(), nullptr, buf_.hidden4.data_as<bf16>(), 0,
                             nullptr,
                             buf_.phase_scratch.valid() ? buf_.phase_scratch.data() : nullptr,
                             buf_.phase_scratch.valid() ? buf_.phase_scratch.size_bytes() : 0);
                ple_.commit(ple_ticket_, session.ple_state_);
                ctx.queue().wait_and_throw();
                if (s_work_summary) prof_ple_ms += prof_ms(t_ple0, prof_clock::now());
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.layer_cl[1], nullptr), "exec layer_cl[1]");
            } else if (L + 1 < cfg_.num_hidden_layers) {
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.layer_cl[L + 1], nullptr), "exec layer_cl[L+1]");
            } else {
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.head_cl, nullptr), "exec head_cl");
            }
        } else if (L == 0) {
            pending_cls[pending_n++] = plan.acc_cl[0];
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, pending_n, pending_cls, nullptr), "exec acc_cl[0]");
            const auto t_ple0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};
            l0_check(zeEventHostSynchronize(plan.ev_l0_done(), UINT64_MAX), "sync ev_l0_done before PLE");
            ops::hc_inject_add(ctx, buf_.hidden4.data_as<bf16>(), y_base,
                               buf_.hc_inject_f32.data_as<float>(), count, hidden_size_, 4);
            ple_.consume(ctx, ple_ticket_, session.ple_state_,
                         buf_.hidden4.data_as<bf16>(), nullptr, buf_.hidden4.data_as<bf16>(), 0,
                         nullptr,
                         buf_.phase_scratch.valid() ? buf_.phase_scratch.data() : nullptr,
                         buf_.phase_scratch.valid() ? buf_.phase_scratch.size_bytes() : 0);
            ple_.commit(ple_ticket_, session.ple_state_);
            ctx.queue().wait_and_throw();
            if (s_work_summary) prof_ple_ms += prof_ms(t_ple0, prof_clock::now());
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.layer_cl[1], nullptr), "exec layer_cl[1]");
        } else if (L + 1 < cfg_.num_hidden_layers) {
            pending_cls[pending_n++] = plan.acc_cl[L];
            pending_cls[pending_n++] = plan.layer_cl[L + 1];
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, pending_n, pending_cls, nullptr),
                     "exec {acc_cl[L], layer_cl[L+1]}");
        } else {
            pending_cls[pending_n++] = plan.acc_cl[L];
            pending_cls[pending_n++] = plan.head_cl;
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, pending_n, pending_cls, nullptr),
                     "exec {acc_cl[last], head_cl}");
        }

        if (s_work_summary) prof_experts_ms += prof_ms(t_exp0, prof_clock::now());
    }

    // 4. Update linear conv_head host mirrors while head_cl executes on GPU.
    const auto t_head0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};
    ++lmHeadQ8ForwardCount_;
    lmHeadQ8RowCount_ += static_cast<uint64_t>(count);
    for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
        if (layers_[L].is_linear) {
            auto& cache = session.layerCaches_[L];
            cache.linear_conv_head = (cache.linear_conv_head + count) % 3;
            cache.device_state_dirty = true;
        }
    }

    l0_check(zeEventHostSynchronize(plan.ev_head_done(), UINT64_MAX), "sync ev_head_done");
    if (s_work_summary) prof_head_ms += prof_ms(t_head0, prof_clock::now());

    lastTokenLogits_ = Tensor::view(ctx, buf_.logits.data(),
                                    {static_cast<int64_t>(count), static_cast<int64_t>(cfg_.vocab_size)},
                                    buf_.logits.dtype());

    // 5. Adaptive hotset swap (runs asynchronously on copy_q_ while host samples next token).
    bool run_adaptive_swap_now = false;
    int adaptive_max_swaps = 4;
    if (adaptive_cache_.IsAllocated() && cold_epoch_enabled_) {
        static const int s_adaptive_swap_freq = aila::env::read_int_raw("AILA_Q4E_ADAPTIVE_SWAP_FREQ", 8);
        static const int s_max_swaps = aila::env::read_int_raw("AILA_Q4E_MAX_SWAPS", 4);
        static const int s_swap_min_pos = aila::env::read_int_raw("AILA_Q4E_ADAPTIVE_SWAP_MIN_POS", 48);
        adaptive_max_swaps = s_max_swaps;
        if (s_adaptive_swap_freq > 0 && cached_len >= s_swap_min_pos &&
            ((cached_len / s_adaptive_swap_freq) > (start_pos / s_adaptive_swap_freq))) {
            run_adaptive_swap_now = true;
        }
    }
    if (run_adaptive_swap_now) {
        if (defer_adaptive_swap_to_caller_) {
            pending_adaptive_swap_ = true;
            pending_adaptive_max_swaps_ = adaptive_max_swaps;
        } else {
            static const int s_max_per_layer = std::max(1, aila::env::read_int_raw("AILA_Q4E_MAX_SWAPS_PER_LAYER", 2));
            auto swap_plans = adaptive_cache_.PlanSwaps(s_max_per_layer, adaptive_max_swaps);
            if (!swap_plans.empty()) {
                sycl::queue& dma_q = copy_q_ ? *copy_q_ : ctx.queue();
                if (copy_q_) {
                    adaptive_cache_.BeginSwapsAsync(host_arena_, dma_q, swap_plans, direct_arena_stage_);
                } else {
                    adaptive_cache_.ExecuteSwapsAsync(host_arena_, dma_q, swap_plans, direct_arena_stage_);
                }
            }
            static const bool s_adaptive_swap_decay = aila::env::read_flag("AILA_Q4E_ADAPTIVE_SWAP_DECAY", true);
            if (s_adaptive_swap_decay) {
                adaptive_cache_.Decay(0.85f);
            }
        }
    }

    // 6. Batch incremental QSA indexer key-block compression every 4 tokens (dense phase).
    bool used_sycl_tail = false;
    static const bool s_qsa_compressed_k = aila::env::read_flag("AILA_QSA_COMPRESSED_K", true);
    const int num_complete_blocks = cached_len / compress_ratio;
    if (s_qsa_compressed_k && num_complete_blocks > 0) {
        for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
            if (layers_[L].is_linear) continue;
            auto& layer = layers_[L];
            auto& cache = session.layerCaches_[L];
            if (num_complete_blocks > cache.num_compressed_blocks &&
                cache.indexer_compressed_k.valid() && layer.index_k_norm_weight) {
                const int blocks_to_compress = num_complete_blocks - cache.num_compressed_blocks;
                ops::qsa_compress_key_blocks(
                    ctx, cache.indexer_k, *layer.index_k_norm_weight, cache.indexer_compressed_k,
                    cache.num_compressed_blocks, blocks_to_compress, cfg_.rope.rope_theta,
                    cfg_.rope.mrope_interleaved,
                    nullptr, nullptr, nullptr, 0, 0,
                    cfg_.rope.mrope_section[0], cfg_.rope.mrope_section[1], cfg_.rope.mrope_section[2],
                    0);
                cache.num_compressed_blocks = num_complete_blocks;
                used_sycl_tail = true;
            }
        }
    }

    if (options.snapshot_policy == SnapshotPolicy::ReusablePrefix) {
        static const bool s_decode_stride_snapshot =
            aila::env::read_flag("AILA_Q4E_DECODE_STRIDE_SNAPSHOT", false);
        if (options.capture_snapshot || s_decode_stride_snapshot) {
            CaptureSnapshot(ctx, session, cached_len, count, options.capture_snapshot);
            used_sycl_tail = true;
        }
    }

    session.currentLength_ = cached_len;
    last_forward_was_l0_ = (count == 1 && !used_sycl_tail);

    if (s_work_summary) {
        const auto& a = adaptive_cache_.Stats();
        const auto& c = expert_executor_.stats();
        const double submitted_ms_now = prof_ms(prof_t0, prof_clock::now());
        AILA_LOG_INFO("[Q4E AdaptiveWork] pos=%d count=%d ple_reused=0 "
            "submitted_ms=%.3f router_wait_ms=%.3f "
            "ple_host_ms=%.3f hc_host_ms=0.000 linear_host_ms=0.000 full_host_ms=0.000 "
            "experts_host_ms=%.3f head_host_ms=%.3f fill_ms=%.3f bank_wait_ms=%.3f swap_ms=%.3f "
            "cpu_compute_ms=%.3f cpu_join_ms=%.3f cpu_tasks=%llu hits=%llu misses=%llu staged=%llu h2d_mb=%.3f l0_replay=%d",
            start_pos, count, submitted_ms_now, prof_router_sync_ms,
            prof_ple_ms, prof_experts_ms, prof_head_ms,
            (a.staging_fill_ns - adaptive_stats0.staging_fill_ns) * 1e-6,
            (a.staging_wait_ns - adaptive_stats0.staging_wait_ns) * 1e-6,
            (a.swap_host_ns - adaptive_stats0.swap_host_ns) * 1e-6,
            (c.cpu_compute_ns - cold_stats0.cpu_compute_ns) * 1e-6,
            (c.cpu_join_wait_ns - cold_stats0.cpu_join_wait_ns) * 1e-6,
            (unsigned long long)(c.cpu_tasks_completed - cold_stats0.cpu_tasks_completed),
            (unsigned long long)(a.cache_hits - adaptive_stats0.cache_hits),
            (unsigned long long)(a.cache_misses - adaptive_stats0.cache_misses),
            (unsigned long long)(a.cold_experts_staged - adaptive_stats0.cold_experts_staged),
            (a.cold_bytes_transferred - adaptive_stats0.cold_bytes_transferred) / 1048576.0,
            count);
    }

    return true;
}
