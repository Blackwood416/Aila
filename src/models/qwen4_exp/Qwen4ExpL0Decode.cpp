#include "Qwen4ExpBnb4Backend.hpp"
#include <random>
#include "Qwen4ExpL0Decode.hpp"
#include "Qwen4ExpBackendInternal.hpp"
#include "ops/CpuTilePool.hpp"
#include "ops/qwen4_exp/QsaIndexerOps.hpp"
#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"

#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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

bool quant_l0_eligible(const Projection& proj) {
    if (proj.IsBf16()) {
        const auto* lin = proj.AsBf16();
        return lin && lin->supports_decode_graph() &&
               lin->weight() && lin->weight()->valid() &&
               lin->weight()->dtype() == aila::DType::bf16 &&
               lin->in_features() > 0 && lin->out_features() > 0;
    }
    if (proj.IsNf4()) return bnb4_l0_eligible(*proj.AsNf4());
    if (proj.IsMlxAffine()) {
        const auto* lin = proj.AsMlxAffine();
        const int bits = lin ? lin->bits() : 0;
        const bool bits_ok = (bits == 2 || bits == 3 || bits == 4 ||
                              bits == 5 || bits == 6 || bits == 8);
        return lin && lin->valid() && !lin->has_lora() &&
               bits_ok &&
               lin->group_size() == 64 &&
               lin->in_features() > 0 && (lin->in_features() % 64) == 0 &&
               lin->packed_weight_tensor() && lin->packed_weight_tensor()->valid() &&
               lin->scales_tensor() && lin->scales_tensor()->valid() &&
               lin->biases_tensor() && lin->biases_tensor()->valid();
    }
    return false;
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
        aurex::l0::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, nullptr);
    } else {
        const auto q_v = aurex::TensorView::make_1d(
            const_cast<void*>(lin.quant_map_tensor()->data()), 16, aurex::DType::F32);
        aurex::l0::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, &q_v);
    }
}

void append_mlx_gemv_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                        const MlxAffineLinear& lin, void* x_ptr, void* y_ptr, int rows = 1) {
    const int N = lin.out_features();
    const int K = lin.in_features();
    const int gs = lin.group_size();
    const int bits = lin.bits();
    const int k_words = static_cast<int>((static_cast<int64_t>(K) * bits) / 32);
    const auto s_dt = (lin.scales_tensor()->dtype() == aila::DType::bf16)
        ? aurex::DType::BF16 : aurex::DType::F32;
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.packed_weight_tensor()->data()), N, k_words, aurex::DType::U32);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.scales_tensor()->data()), N, K / gs, s_dt);
    const auto b_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.biases_tensor()->data()), N, K / gs, s_dt);
    const auto x_v = (rows == 1)
        ? aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16)
        : aurex::TensorView::make_2d(x_ptr, rows, K, aurex::DType::BF16);
    const auto y_v = (rows == 1)
        ? aurex::TensorView::make_1d(y_ptr, N, aurex::DType::BF16)
        : aurex::TensorView::make_2d(y_ptr, rows, N, aurex::DType::BF16);
    aurex::l0::append_gemv_mlx_affine_bf16_l0(actx, cl, w_v, s_v, b_v, x_v, y_v, bits, gs);
}

void append_quant_gemv_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                          const Projection& proj, void* x_ptr, void* y_ptr, int rows = 1) {
    if (proj.IsBf16()) {
        const Linear& lin = *proj.AsBf16();
        const int N = lin.out_features();
        const int K = lin.in_features();
        const auto w_v = aurex::TensorView::make_2d(
            const_cast<void*>(lin.weight()->data()), N, K, aurex::DType::BF16);
        const auto x_v = (rows == 1)
            ? aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16)
            : aurex::TensorView::make_2d(x_ptr, rows, K, aurex::DType::BF16);
        const auto y_v = (rows == 1)
            ? aurex::TensorView::make_1d(y_ptr, N, aurex::DType::BF16)
            : aurex::TensorView::make_2d(y_ptr, rows, N, aurex::DType::BF16);
        aurex::detail::append_gemv_bf16_l0(actx, cl, w_v, x_v, y_v);
        return;
    }
    if (proj.IsMlxAffine()) {
        append_mlx_gemv_l0(actx, cl, *proj.AsMlxAffine(), x_ptr, y_ptr, rows);
    } else {
        append_bnb4_gemv_l0(actx, cl, *proj.AsNf4(), x_ptr, y_ptr, rows);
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
        aurex::l0::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, nullptr);
    } else {
        const auto q_v = aurex::TensorView::make_1d(
            const_cast<void*>(lin.quant_map_tensor()->data()), 16, aurex::DType::F32);
        aurex::l0::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, &q_v);
    }
}

void append_quant_gate_up_swiglu_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                    const Projection& proj, void* x_ptr, void* y_ptr,
                                    int ff_dim, int rows = 1) {
    if (proj.IsBf16()) {
        const Linear& lin = *proj.AsBf16();
        const int K = lin.in_features();
        if (lin.out_features() != 2 * ff_dim) {
            throw std::runtime_error("Qwen4Exp L0 BF16 gate_up shape mismatch");
        }
        const auto w_v = aurex::TensorView::make_2d(
            const_cast<void*>(lin.weight()->data()), 2 * ff_dim, K, aurex::DType::BF16);
        const auto x_v = (rows == 1)
            ? aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16)
            : aurex::TensorView::make_2d(x_ptr, rows, K, aurex::DType::BF16);
        const auto y_v = (rows == 1)
            ? aurex::TensorView::make_1d(y_ptr, ff_dim, aurex::DType::BF16)
            : aurex::TensorView::make_2d(y_ptr, rows, ff_dim, aurex::DType::BF16);
        aurex::detail::append_gemv_bf16_gate_up_swiglu_l0(actx, cl, w_v, x_v, y_v);
        return;
    }
    if (proj.IsMlxAffine()) {
        const auto& lin = *proj.AsMlxAffine();
        const int N = lin.out_features();
        const int K = lin.in_features();
        const int gs = lin.group_size();
        const int bits = lin.bits();
        const int k_words = static_cast<int>((static_cast<int64_t>(K) * bits) / 32);
        const auto s_dt = (lin.scales_tensor()->dtype() == aila::DType::bf16)
            ? aurex::DType::BF16 : aurex::DType::F32;
        const auto w_v = aurex::TensorView::make_2d(
            const_cast<void*>(lin.packed_weight_tensor()->data()), N, k_words, aurex::DType::U32);
        const auto s_v = aurex::TensorView::make_2d(
            const_cast<void*>(lin.scales_tensor()->data()), N, K / gs, s_dt);
        const auto b_v = aurex::TensorView::make_2d(
            const_cast<void*>(lin.biases_tensor()->data()), N, K / gs, s_dt);
        const auto x_v = (rows == 1)
            ? aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16)
            : aurex::TensorView::make_2d(x_ptr, rows, K, aurex::DType::BF16);
        const auto y_v = (rows == 1)
            ? aurex::TensorView::make_1d(y_ptr, ff_dim, aurex::DType::BF16)
            : aurex::TensorView::make_2d(y_ptr, rows, ff_dim, aurex::DType::BF16);
        aurex::l0::append_gemv_mlx_affine_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, b_v, x_v, y_v, bits, gs);
        return;
    }
    append_bnb4_gate_up_swiglu_l0(actx, cl, *proj.AsNf4(), x_ptr, y_ptr, ff_dim, rows);
}

void append_hc_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                  const Qwen4ExpHyperConnectionLayer& hc,
                  Qwen4ExpBuffers& buf,
                  const bf16* pending_y, const float* pending_inj,
                  bool with_inject, float eps, int hidden_size, int lowrank,
                  int rows = 1, bool plus_one = true) {
    aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(
        actx, cl,
        buf.hidden4.data_as<bf16>(),
        pending_y, pending_inj,
        hc.hc_norm_weight->data_as<float>(),
        buf.hc_N.data_as<bf16>(),
        eps, rows, 4, hidden_size, plus_one);
    l0_barrier(cl);
    if (hc.mlx4) {
        aurex::l0::append_hc_decode_down_inject_mlx4_bf16_l0(
            actx, cl,
            buf.hc_N.data_as<bf16>(),
            hc.mix_down_mlx.packed_weight_tensor()->data(),
            hc.mix_down_mlx.scales_tensor()->data_as<bf16>(),
            hc.mix_down_mlx.biases_tensor()->data_as<bf16>(),
            with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
            buf.hc_mix_down.data_as<bf16>(),
            with_inject ? buf.hc_inject_f32.data_as<float>() : nullptr,
            lowrank, hidden_size, 4, rows);
        l0_barrier(cl);
        aurex::l0::append_hc_decode_up_mix_mlx4_bf16_l0(
            actx, cl,
            buf.hc_mix_down.data_as<bf16>(),
            hc.mix_up_mlx.packed_weight_tensor()->data(),
            hc.mix_up_mlx.scales_tensor()->data_as<bf16>(),
            hc.mix_up_mlx.biases_tensor()->data_as<bf16>(),
            buf.hc_N.data_as<bf16>(),
            buf.x.data_as<bf16>(),
            lowrank, hidden_size, 4, rows);
        return;
    }
    if (hc.w8a16) {
        const aurex::DType sd_dt = (hc.mix_down_q8_s.dtype() == aila::DType::bf16)
            ? aurex::DType::BF16 : aurex::DType::F32;
        const aurex::DType su_dt = (hc.mix_up_q8_s.dtype() == aila::DType::bf16)
            ? aurex::DType::BF16 : aurex::DType::F32;
        aurex::l0::append_hc_decode_down_inject_w8a16_bf16_l0(
            actx, cl,
            buf.hc_N.data_as<bf16>(),
            hc.mix_down_q8_w.data_as<int8_t>(),
            hc.mix_down_q8_s.data(), sd_dt,
            with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
            buf.hc_mix_down.data_as<bf16>(),
            with_inject ? buf.hc_inject_f32.data_as<float>() : nullptr,
            lowrank, hidden_size, 4, rows);
        l0_barrier(cl);
        aurex::l0::append_hc_decode_up_mix_w8a16_bf16_l0(
            actx, cl,
            buf.hc_mix_down.data_as<bf16>(),
            hc.mix_up_q8_w.data_as<int8_t>(),
            hc.mix_up_q8_s.data(), su_dt,
            buf.hc_N.data_as<bf16>(),
            buf.x.data_as<bf16>(),
            lowrank, hidden_size, 4, rows);
        return;
    }
    aurex::l0::append_hc_decode_down_inject_bf16_l0(
        actx, cl,
        buf.hc_N.data_as<bf16>(),
        hc.mix_down_w->data_as<bf16>(),
        with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
        buf.hc_mix_down.data_as<bf16>(),
        with_inject ? buf.hc_inject_f32.data_as<float>() : nullptr,
        lowrank, hidden_size, 4, rows);
    l0_barrier(cl);
    aurex::l0::append_hc_decode_up_mix_bf16_l0(
        actx, cl,
        buf.hc_mix_down.data_as<bf16>(),
        hc.mix_up_w->data_as<bf16>(),
        buf.hc_N.data_as<bf16>(),
        buf.x.data_as<bf16>(),
        lowrank, hidden_size, 4, rows);
}

bool hc_l0_ready(const Qwen4ExpHyperConnectionLayer& hc, bool with_inject) {
    if (!hc.hc_norm_weight) return false;
    if (with_inject && !hc.inject_w) return false;
    if (hc.mlx4) {
        return hc.mix_down_mlx.valid() && hc.mix_up_mlx.valid() &&
               hc.mix_down_mlx.bits() == 4 && hc.mix_down_mlx.group_size() == 64 &&
               hc.mix_up_mlx.bits() == 4 && hc.mix_up_mlx.group_size() == 64 &&
               hc.mix_down_mlx.scales_tensor()->dtype() == aila::DType::bf16 &&
               hc.mix_up_mlx.scales_tensor()->dtype() == aila::DType::bf16;
    }
    if (hc.w8a16) {
        return hc.mix_down_q8_w.valid() && hc.mix_down_q8_s.valid() &&
               hc.mix_up_q8_w.valid() && hc.mix_up_q8_s.valid();
    }
    return hc.mix_down_w != nullptr && hc.mix_up_w != nullptr;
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

void fill_kv_stream_write_desc(aurex::KvStreamWriteDesc& dst,
                               const Qwen4ExpLayerCache& cache,
                               int session_capacity) {
    const auto segs = cache.KvHostSegments(session_capacity);
    dst = aurex::KvStreamWriteDesc{};
    for (int s = 0; s < segs.num_segments && s < 16; ++s) {
        dst.host_k[s] = segs.k[s];
        dst.host_v[s] = segs.v[s];
        dst.host_k_scale[s] = segs.k_scale[s];
        dst.host_v_scale[s] = segs.v_scale[s];
    }
    dst.page_table = cache.kv_stream_map.page_table.data_as<int32_t>();
    dst.host_capacity = segs.host_capacity;
    dst.segment_tokens = segs.segment_tokens;
    dst.last_segment_tokens = segs.last_segment_tokens;
    dst.num_segments = segs.num_segments;
}

} // namespace

bool Qwen4ExpBnb4Backend::BuildL0DecodePlan(Context& ctx, Session& session, int rows, bool sparse_phase, int plan_way) {
    if (rows < 1 || rows > 4) return false;
    const bool dims_ok =
        (hidden_size_ == 2560 && cfg_.hc_lowrank == 320 && cfg_.num_experts == 512) ||
        (hidden_size_ == 2048 && cfg_.hc_lowrank == 256 && cfg_.num_experts == 256);
    const int compress_ratio = cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4;
    const int block_topk = (cfg_.indexer_budget > 0 ? cfg_.indexer_budget : 2048) / compress_ratio;
    const int heads_per_kv = (full_kv_heads_ > 0 && (full_q_heads_ % full_kv_heads_) == 0)
        ? (full_q_heads_ / full_kv_heads_)
        : 0;
    const bool sdpa_hpk_ok = (heads_per_kv == 4 || heads_per_kv == 8 || heads_per_kv == 12);
    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    const bool is_first = stage_cfg_.is_first_stage();
    const bool is_last = stage_cfg_.is_last_stage();
    const bool head_l0_ok = !is_last ||
        (lmHeadNf4Enabled_ && lm_head_nf4_weight_.valid() && lm_head_nf4_absmax_.valid()) ||
        (lmHeadQ8Enabled_ && lm_head_q8_weight_.valid() && lm_head_q8_scale_.valid()) ||
        (lmHeadMlxEnabled_ && lm_head_mlx_.valid());
    const bool embed_ready = is_mlx_ ? embed_mlx_host_.valid() : embed_host_.valid();
    if (cfg_.num_hidden_layers <= 0 ||
        cfg_.num_hidden_layers > Qwen4ExpL0DecodePlan::kMaxLayers ||
        !dims_ok || !sdpa_hpk_ok || full_head_dim_ != 256 ||
        compress_ratio != 4 || cfg_.indexer_n_heads != 4 ||
        cfg_.indexer_kv_heads != 1 || cfg_.indexer_head_dim != 128 ||
        cfg_.num_experts_per_tok < 1 ||
        cfg_.num_experts_per_tok * rows > Qwen4ExpL0DecodePlan::kMaxTopK || !head_l0_ok ||
        !adaptive_cache_.IsAllocated() || !adaptive_cache_.DeviceSlotTable() ||
        adaptive_cache_.NumGpuSlots() <= 0 ||
        (is_first && (!embed_ready || !embed_host_rows_)) || !router_host_ids_ ||
        !router_host_weights_ || !esimd_moe_slots_host_ || !esimd_moe_ranks_host_ ||
        !esimd_moe_tokens_host_ || !esimd_moe_r2r_host_ || !esimd_moe_weights_host_) {
        return false;
    }
    if (rows > 1 && (!verify_down_.valid() || (is_last && buf_.logits.shape(0) < rows))) {
        return false;
    }
    if (is_last && !hc_l0_ready(mixer_, false)) return false;
    if (sparse_phase) {
        if (!buf_.qsa_tile_block_scores.valid() ||
            buf_.qsa_tile_block_scores.shape(0) < rows ||
            buf_.qsa_tile_block_scores.shape(1) < (session.Capacity() / compress_ratio) ||
            !buf_.qsa_tile_active_blocks.valid() ||
            buf_.qsa_tile_active_blocks.shape(0) < rows ||
            buf_.qsa_tile_active_blocks.shape(1) < block_topk + 4) {
            return false;
        }
    }

    int num_full = 0;
    int first_full_L = -1;
    bool any_kv_stream = false;
    bool any_kv_int8 = false;
    bool any_tail_only = false;
    std::array<int, Qwen4ExpL0DecodePlan::kMaxLayers> full_layer_of{};
    full_layer_of.fill(-1);

    for (int L = l_begin; L < l_end; ++L) {
        const auto& layer = layers_[L];
        const auto& cache = session.layerCaches_[L];
        const auto& nested_meta = host_arena_.GetLayerNestedMetadata(L);
        if (!hc_l0_ready(layer.attn_hc, true) || !hc_l0_ready(layer.mlp_hc, true) ||
            !layer.router_w || !layer.shared_expert_gate_w ||
            !quant_l0_eligible(layer.shared_gate_up_proj) ||
            !quant_l0_eligible(layer.shared_down_proj) ||
            (!expert_is_mlx4_ && (!nested_meta.valid || !nested_meta.gu_nested_quant_map_dev ||
                                   !nested_meta.dn_nested_quant_map_dev))) {
            return false;
        }
        if (layer.is_linear) {
            if (!quant_l0_eligible(layer.linear_all_proj) ||
                !quant_l0_eligible(layer.linear_o_proj) ||
                !layer.linear_conv1d_weight || !layer.linear_norm_weight ||
                !layer.linear_A_log || !layer.linear_dt_bias ||
                !ops::supports_default_grouped_linear_delta_fastpath(
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.head_k_dim, layer.geom.head_v_dim,
                    layer.geom.kernel, layer.geom.conv_rows)) {
                return false;
            }
        } else {
            if (num_full >= Qwen4ExpL0DecodePlan::kMaxFullLayers) return false;
            const bool is_i8 = (cache.k.dtype() == aila::DType::s8);
            const bool is_bf16 = (cache.k.dtype() == aila::DType::bf16);
            if ((!is_bf16 && !is_i8) || cache.v.dtype() != cache.k.dtype()) return false;
            if (is_i8 && (!cache.k_scale.valid() || !cache.v_scale.valid())) return false;
            if (!quant_l0_eligible(layer.qkv_proj) || !quant_l0_eligible(layer.o_proj) ||
                !layer.q_norm_weight || !layer.k_norm_weight ||
                !layer.index_k_weight.valid() || !layer.index_k_norm_weight ||
                !cache.indexer_k.valid() || !cache.indexer_compressed_k.valid()) {
                return false;
            }
            if (sparse_phase && (!layer.index_qk_weight || !layer.index_q_norm_weight)) {
                return false;
            }
            // tail_only ring wrap inside prepare_q_compress_k is rollback-exact for rows <= 2,
            // and for rows <= 4 when DFlash2 or MTP captures and restores the pre-chunk indexer_k[0..2] tail.
            if (rows > 2 && cache.indexer_k_tail_only &&
                !dflash2_capture_.indexer_tail_rollback_safe &&
                dflash2_capture_.aux_hidden_concat_dev == nullptr) return false;
            if (cache.kv_stream_enabled) {
                if (!cache.kv_stream_map.valid() || !buf_.qsa_resolved_blocks.valid() ||
                    buf_.qsa_resolved_blocks.shape(0) < rows ||
                    buf_.qsa_resolved_blocks.shape(1) < block_topk + 4) {
                    return false;
                }
            }
            if (first_full_L < 0) {
                first_full_L = L;
                any_kv_stream = cache.kv_stream_enabled;
                any_kv_int8 = is_i8;
                any_tail_only = cache.indexer_k_tail_only;
            } else if (cache.kv_stream_enabled != any_kv_stream ||
                       is_i8 != any_kv_int8 ||
                       cache.indexer_k_tail_only != any_tail_only) {
                return false;
            }
            full_layer_of[L] = num_full++;
        }
    }

    auto& actx = ctx.aurex();
    auto plan = std::make_unique<Qwen4ExpL0DecodePlan>();
    plan->actx = &actx;
    plan->session_id = session.session_instance_id();
    plan->session_gen = session.buffer_generation();
    plan->runtime_gen = runtime_generation_;
    plan->topology_gen = topology_generation_;
    plan->session_capacity = session.Capacity();
    plan->rows = rows;
    plan->num_full_layers = num_full;
    plan->num_resident_slots = adaptive_cache_.NumGpuSlots();
    plan->sdpa_split = 64;
    plan->lm_head_q8 = lmHeadQ8Enabled_;
    plan->lm_head_nf4 = lmHeadNf4Enabled_;
    plan->lm_head_mlx = lmHeadMlxEnabled_;
    plan->is_mlx4 = expert_is_mlx4_ && !expert_is_awq_g128_;
    plan->is_awq_g128 = expert_is_awq_g128_;
    static const bool s_head_argmax = aila::env::read_flag("AILA_Q4E_L0_HEAD_ARGMAX", true);
    static const bool s_monolithic = aila::env::read_flag("AILA_Q4E_L0_MONOLITHIC", true);
    plan->head_argmax_enabled = s_head_argmax && is_last;
    const bool ple_l0_ok = is_first && ple_.is_initialized() &&
        ple_.embed_dim() == hidden_size_ &&
        ple_.hc_hidden_size() == 4 * hidden_size_ &&
        ple_.pinned_staging_embed_slot0() != nullptr &&
        quant_l0_eligible(ple_.key_proj()) &&
        quant_l0_eligible(ple_.value_proj()) &&
        ple_.norm_key_weight().valid() &&
        ple_.norm_query_weight().valid() &&
        ple_.norm_conv_weight().valid() &&
        ple_.conv1d_weight_ptr() != nullptr &&
        session.ple_state_.conv_state.valid() &&
        !session.ple_state_.conv_head_dev.valid();
    if (ple_l0_ok) {
        ple_.ensure_l0_compute_capacity(ctx, rows);
    }
    plan->ple_l0_enabled = ple_l0_ok;
    plan->monolithic_enabled = s_monolithic && (!is_first || ple_l0_ok) &&
        expert_executor_.cpu_overlap_enabled() &&
        expert_executor_.max_cpu_credits() >= cfg_.num_experts_per_tok &&
        rows * cfg_.num_experts_per_tok <= ops::cpu::kMaxExpertBatchTasks &&
        cold_split_num_ == 0 &&
        (rows == 1 || expert_executor_.CanExecuteArenaColdRows(rows));
    if (expert_is_mlx4_ && !expert_is_awq_g128_ && !plan->monolithic_enabled) return false;
    plan->ple_conv_state_ptr = ple_l0_ok ? session.ple_state_.conv_state.data() : nullptr;
    plan->ple_workspace_gen = ple_l0_ok ? ple_.workspace_generation() : 0;
    plan->sparse_phase = sparse_phase;
    plan->kv_stream_enabled = any_kv_stream;
    plan->kv_int8 = any_kv_int8;
    plan->tail_only = any_tail_only;
    plan->resident_desc_gen = 0; // Forces initial h_resident_slots -> d_resident_slots sync on first replay.
    plan->full_layer_of = full_layer_of;

    plan->hidden4_ptr = buf_.hidden4.data();
    plan->x_ptr = buf_.x.data();
    plan->y_ptr = buf_.y.data();
    plan->logits_ptr = buf_.logits.data();
    plan->moe_h_ptr = buf_.moe_h.data();
    plan->partials_ptr = buf_.decode_attn_partials.valid() ? buf_.decode_attn_partials.data() : nullptr;
    plan->x_host_ptr = expert_executor_.x_host_ptr();
    plan->cpu_out_host_ptr = expert_executor_.cpu_out_host_ptr();
    plan->verify_down_ptr = (rows > 1) ? verify_down_.data() : nullptr;
    plan->linear_inputs_ptr = (rows > 1) ? verification_linear_inputs_for_test_ : nullptr;
    plan->dflash2_aux_ptr = (rows > 1) ? dflash2_capture_.aux_hidden_concat_dev : nullptr;
    plan->dflash2_linear_ptr = (rows > 1) ? dflash2_capture_.linear_inputs_dev : nullptr;
    plan->slot_table_dev_ptr = adaptive_cache_.DeviceSlotTable();
    plan->qsa_scores_ptr = sparse_phase ? buf_.qsa_tile_block_scores.data() : nullptr;
    plan->qsa_active_ptr = sparse_phase ? buf_.qsa_tile_active_blocks.data() : nullptr;
    plan->qsa_resolved_ptr = any_kv_stream ? buf_.qsa_resolved_blocks.data() : nullptr;
    if (first_full_L >= 0) {
        const auto& c0 = session.layerCaches_[first_full_L];
        plan->k_ptr0 = c0.k.data();
        plan->v_ptr0 = c0.v.data();
        plan->k_scale_ptr0 = c0.k_scale.valid() ? c0.k_scale.data() : nullptr;
        plan->v_scale_ptr0 = c0.v_scale.valid() ? c0.v_scale.data() : nullptr;
        plan->indexer_k_ptr0 = c0.indexer_k.data();
        plan->compressed_k_ptr0 = c0.indexer_compressed_k.data();
        plan->page_table_ptr0 = any_kv_stream ? c0.kv_stream_map.page_table.data() : nullptr;
    }

    plan->events = std::make_unique<aurex::EventPool>(actx, Qwen4ExpL0DecodePlan::kTotalEvents, true, false);

    const size_t ctrl_bytes = static_cast<size_t>(rows) * sizeof(aurex::GraphControl);
    const size_t conv_bytes = static_cast<size_t>(rows) * 48u * sizeof(int);
    const size_t resident_slots_bytes = expert_is_awq_g128_
        ? (static_cast<size_t>(plan->num_resident_slots) * sizeof(aurex::MoeAwqG128SlotDesc))
        : (expert_is_mlx4_
            ? (static_cast<size_t>(plan->num_resident_slots) * sizeof(aurex::MoeMlx4SlotDesc))
            : (static_cast<size_t>(plan->num_resident_slots) * sizeof(aurex::MoeNf4NestedSlotDesc)));
    ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};

    auto alloc_dev = [&](size_t bytes, const char* what) -> void* {
        void* p = nullptr;
        l0_check(zeMemAllocDevice(actx.ze_context(), &mdesc, bytes, 64, actx.ze_device(), &p), what);
        return p;
    };
    auto alloc_host = [&](size_t bytes, const char* what) -> void* {
        void* p = nullptr;
        l0_check(zeMemAllocHost(actx.ze_context(), &hdesc, bytes, 64, &p), what);
        return p;
    };

    plan->d_ctrl = static_cast<aurex::GraphControl*>(alloc_dev(ctrl_bytes, "zeMemAllocDevice(d_ctrl)"));
    plan->d_conv_heads = static_cast<int*>(alloc_dev(conv_bytes, "zeMemAllocDevice(d_conv_heads)"));
    plan->d_ple_conv_head = static_cast<int*>(alloc_dev(64, "zeMemAllocDevice(d_ple_conv_head)"));
    if (expert_is_awq_g128_) {
        plan->d_resident_awq_slots = static_cast<aurex::MoeAwqG128SlotDesc*>(
            alloc_dev(resident_slots_bytes, "zeMemAllocDevice(d_resident_awq_slots)"));
    } else if (expert_is_mlx4_) {
        plan->d_resident_mlx4_slots = static_cast<aurex::MoeMlx4SlotDesc*>(
            alloc_dev(resident_slots_bytes, "zeMemAllocDevice(d_resident_mlx4_slots)"));
    } else {
        plan->d_resident_slots = static_cast<aurex::MoeNf4NestedSlotDesc*>(
            alloc_dev(resident_slots_bytes, "zeMemAllocDevice(d_resident_slots)"));
    }
    if (plan->head_argmax_enabled) {
        plan->d_argmax_scratch = static_cast<int32_t*>(
            alloc_dev(static_cast<size_t>(rows) * 320u * sizeof(int32_t), "zeMemAllocDevice(d_argmax_scratch)"));
        plan->d_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
            alloc_dev(static_cast<size_t>(rows) * sizeof(aurex::ArgmaxMarginResult), "zeMemAllocDevice(d_argmax_out)"));
        plan->h_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
            alloc_host(static_cast<size_t>(rows) * sizeof(aurex::ArgmaxMarginResult), "zeMemAllocHost(h_argmax_out)"));
    }
    plan->h_ctrl = static_cast<aurex::GraphControl*>(alloc_host(ctrl_bytes, "zeMemAllocHost(h_ctrl)"));
    plan->h_conv_heads = static_cast<int*>(alloc_host(conv_bytes, "zeMemAllocHost(h_conv_heads)"));
    plan->h_ple_conv_head = static_cast<int*>(alloc_host(64, "zeMemAllocHost(h_ple_conv_head)"));
    if (expert_is_awq_g128_) {
        plan->h_resident_awq_slots = static_cast<aurex::MoeAwqG128SlotDesc*>(
            alloc_host(resident_slots_bytes, "zeMemAllocHost(h_resident_awq_slots)"));
    } else if (expert_is_mlx4_) {
        plan->h_resident_mlx4_slots = static_cast<aurex::MoeMlx4SlotDesc*>(
            alloc_host(resident_slots_bytes, "zeMemAllocHost(h_resident_mlx4_slots)"));
    } else {
        plan->h_resident_slots = static_cast<aurex::MoeNf4NestedSlotDesc*>(
            alloc_host(resident_slots_bytes, "zeMemAllocHost(h_resident_slots)"));
    }

    const size_t need_sdpa_partials =
        static_cast<size_t>(rows) * static_cast<size_t>(full_q_heads_) *
        static_cast<size_t>(plan->sdpa_split) * 272u;
    float* sdpa_partials_ptr = nullptr;
    if (buf_.decode_attn_partials.valid() &&
        buf_.decode_attn_partials.dtype() == aila::DType::f32 &&
        buf_.decode_attn_partials.numel() >= static_cast<int64_t>(need_sdpa_partials)) {
        sdpa_partials_ptr = buf_.decode_attn_partials.data_as<float>();
    } else {
        plan->d_sdpa_partials = static_cast<float*>(
            alloc_dev(need_sdpa_partials * sizeof(float), "zeMemAllocDevice(d_sdpa_partials)"));
        sdpa_partials_ptr = plan->d_sdpa_partials;
    }

    size_t kv_segs_bytes = 0;
    if (any_kv_stream && num_full > 0) {
        kv_segs_bytes = static_cast<size_t>(num_full) * sizeof(aurex::KvStreamWriteDesc);
        const size_t kv_maps_bytes =
            static_cast<size_t>(num_full) * sizeof(aurex::QsaKvStreamMapDesc);
        plan->d_kv_segs = static_cast<aurex::KvStreamWriteDesc*>(
            alloc_dev(kv_segs_bytes, "zeMemAllocDevice(d_kv_segs)"));
        plan->h_kv_segs = static_cast<aurex::KvStreamWriteDesc*>(
            alloc_host(kv_segs_bytes, "zeMemAllocHost(h_kv_segs)"));
        plan->d_kv_maps = static_cast<aurex::QsaKvStreamMapDesc*>(
            alloc_dev(kv_maps_bytes, "zeMemAllocDevice(d_kv_maps)"));

        std::vector<aurex::QsaKvStreamMapDesc> h_maps(static_cast<size_t>(num_full));
        for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
            const int fidx = full_layer_of[L];
            if (fidx < 0) continue;
            auto& m = session.layerCaches_[L].kv_stream_map;
            auto& d = h_maps[static_cast<size_t>(fidx)];
            d.page_table = m.page_table.data_as<int32_t>();
            d.slot_block = m.slot_block.data_as<int32_t>();
            d.slot_stamp = m.slot_stamp.data_as<int32_t>();
            d.slot_ref = m.slot_ref.data_as<int32_t>();
            d.miss_block = m.miss_block.data_as<int32_t>();
            d.miss_slot = m.miss_slot.data_as<int32_t>();
            d.ctl = m.ctl.data_as<int32_t>();
            d.n_blocks = m.n_blocks;
            d.n_slots = m.n_slots;
        }
        ctx.memcpy_h2d(plan->d_kv_maps, h_maps.data(), kv_maps_bytes);
    }

    // 0. Static sync_slots_cl: uploads resident expert descriptor table on swap generation change.
    {
        ze_command_list_handle_t cl = create_regular_cl(actx);
        plan->sync_slots_cl = cl;
        void* dst_slots_ptr = expert_is_awq_g128_
            ? static_cast<void*>(plan->d_resident_awq_slots)
            : (expert_is_mlx4_ ? static_cast<void*>(plan->d_resident_mlx4_slots)
                               : static_cast<void*>(plan->d_resident_slots));
        const void* src_slots_ptr = expert_is_awq_g128_
            ? static_cast<const void*>(plan->h_resident_awq_slots)
            : (expert_is_mlx4_ ? static_cast<const void*>(plan->h_resident_mlx4_slots)
                               : static_cast<const void*>(plan->h_resident_slots));
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, dst_slots_ptr, src_slots_ptr, resident_slots_bytes,
                     nullptr, 0, nullptr),
                 "sync_slots_cl copy d_resident_slots");
        l0_barrier(cl);
        l0_check(zeCommandListClose(cl), "zeCommandListClose(sync_slots_cl)");
    }

    // 1. Embed H2D upload helper (4x repeated embedding row(s) + d_ctrl + d_conv_heads (+ d_kv_segs)).
    auto append_embed_body = [&](ze_command_list_handle_t cl) {
        if (is_first) {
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
        }
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->d_ctrl, plan->h_ctrl, ctrl_bytes, nullptr, 0, nullptr),
                 "embed_cl copy d_ctrl");
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->d_conv_heads, plan->h_conv_heads, conv_bytes, nullptr, 0, nullptr),
                 "embed_cl copy d_conv_heads");
        if (plan->ple_l0_enabled) {
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan->d_ple_conv_head, plan->h_ple_conv_head, sizeof(int), nullptr, 0, nullptr),
                     "embed_cl copy d_ple_conv_head");
        }
        if (any_kv_stream && kv_segs_bytes > 0) {
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan->d_kv_segs, plan->h_kv_segs, kv_segs_bytes, nullptr, 0, nullptr),
                     "embed_cl copy d_kv_segs");
        }
        l0_barrier(cl);
    };

    if (!plan->monolithic_enabled) {
        ze_command_list_handle_t cl = create_regular_cl(actx);
        plan->embed_cl = cl;
        append_embed_body(cl);
        l0_check(zeCommandListClose(cl), "zeCommandListClose(embed_cl)");
    }

    auto append_ple_body = [&](ze_command_list_handle_t pcl, bool copy_embed_here) {
        if (copy_embed_here) {
            const size_t ple_embed_bytes = static_cast<size_t>(rows) * static_cast<size_t>(ple_.embed_dim()) * sizeof(bf16);
            l0_check(zeCommandListAppendMemoryCopy(
                         pcl, ple_.dev_embed_slot0(), ple_.pinned_staging_embed_slot0(),
                         ple_embed_bytes, nullptr, 0, nullptr),
                     "ple_cl copy dev_embed");
        }
        aurex::l0::append_hc_inject_add_bf16_l0(
            actx, pcl,
            buf_.hidden4.data_as<bf16>(), buf_.y.data_as<bf16>(),
            buf_.hc_inject_f32.data_as<float>(), aurex::DType::F32,
            rows, hidden_size_, 4);
        l0_barrier(pcl);
        append_quant_gemv_l0(actx, pcl, ple_.key_proj(), ple_.dev_embed_slot0(), ple_.key_buf_ptr(), rows);
        append_quant_gemv_l0(actx, pcl, ple_.value_proj(), ple_.dev_embed_slot0(), ple_.value_buf_ptr(), rows);
        aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(
            actx, pcl,
            buf_.hidden4.data_as<bf16>(), nullptr, nullptr,
            ple_.norm_query_weight().data_as<float>(), ple_.query_normed_ptr(),
            ple_.eps(), rows, 4, hidden_size_, ple_.norm_plus_one());
        l0_barrier(pcl);
        aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(
            actx, pcl,
            ple_.key_buf_ptr(), nullptr, nullptr,
            ple_.norm_key_weight().data_as<float>(), ple_.key_normed_ptr(),
            ple_.eps(), rows, 4, hidden_size_, ple_.norm_plus_one());
        l0_barrier(pcl);
        aurex::l0::append_ple_gate_value_bf16_l0(
            actx, pcl,
            ple_.key_normed_ptr(), ple_.query_normed_ptr(), ple_.value_buf_ptr(),
            ple_.gv_buf_ptr(), rows, 4, hidden_size_);
        l0_barrier(pcl);
        aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(
            actx, pcl,
            ple_.gv_buf_ptr(), nullptr, nullptr,
            ple_.norm_conv_weight().data_as<float>(), ple_.gv_normed_ptr(),
            ple_.eps(), rows, 4, hidden_size_, ple_.norm_plus_one());
        l0_barrier(pcl);
        aurex::l0::append_ple_dilated_conv_silu_add_bf16_l0(
            actx, pcl,
            ple_.gv_normed_ptr(), ple_.gv_buf_ptr(),
            session.ple_state_.conv_state.data_as<float>(),
            0, plan->d_ple_conv_head, ple_.conv1d_weight_ptr(),
            nullptr, buf_.hidden4.data_as<bf16>(), rows, 4 * hidden_size_);
        l0_barrier(pcl);
    };

    // 1b. Static ple_cl: native L0 Layer-1 PLE (inlined in full_cl when monolithic_enabled).
    if (plan->ple_l0_enabled && !plan->monolithic_enabled) {
        ze_command_list_handle_t pcl = create_regular_cl(actx);
        plan->ple_cl = pcl;
        append_ple_body(pcl, /*copy_embed_here=*/true);
        l0_check(zeCommandListClose(pcl), "zeCommandListClose(ple_cl)");
    }

    const int top_k = cfg_.num_experts_per_tok;
    const int intermediate = cfg_.moe_intermediate_size;
    const int k_dim = cfg_.indexer_kv_heads * cfg_.indexer_head_dim;
    const int idx_qk_dim = (cfg_.indexer_n_heads + cfg_.indexer_kv_heads) * cfg_.indexer_head_dim;
    const float full_sdpa_scale = 1.0f / std::sqrt(static_cast<float>(full_head_dim_));
    bf16* x_host_dst = expert_executor_.cpu_overlap_enabled() ? expert_executor_.x_host_ptr() : nullptr;

    auto* down_base = (rows == 1) ? resident_down_.data_as<float>() : verify_down_.data_as<float>();
    const float* cpu_out_host = expert_executor_.cpu_overlap_enabled()
        ? expert_executor_.cpu_out_host_ptr() : nullptr;
    auto* sh_out_base = buf_.shared_out_buf.data_as<bf16>();
    auto* sh_gate_base = buf_.shared_gate_buf.data_as<bf16>();
    auto* y_base = buf_.y.data_as<bf16>();

    auto record_post_attn = [&](ze_command_list_handle_t cl, int L) {
        const auto& layer = layers_[L];
        const auto& nested_meta = host_arena_.GetLayerNestedMetadata(L);
        const int32_t* layer_slot_map =
            adaptive_cache_.DeviceSlotTable() + static_cast<size_t>(L) * cfg_.num_experts;

        append_hc_l0(actx, cl, layer.mlp_hc, buf_,
                     buf_.y.data_as<bf16>(), buf_.hc_inject_f32.data_as<float>(),
                     /*with_inject=*/true, cfg_.rms_norm_eps, hidden_size_, cfg_.hc_lowrank, rows, !raw_hf_norms_);
        l0_barrier(cl);
        aurex::l0::append_moe_front_fused_bf16_l0(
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
            aurex::l0::append_router_softmax_topk512_bf16_l0(
                actx, cl,
                buf_.router_scores.data_as<bf16>(),
                router_host_ids_, router_host_weights_,
                rows, top_k, true);
        } else {
            aurex::l0::append_router_softmax_topk256_bf16_l0(
                actx, cl,
                buf_.router_scores.data_as<bf16>(),
                router_host_ids_, router_host_weights_,
                rows, top_k, true);
        }
        l0_barrier(cl, plan->ev_route(L));

        // Overlap shared expert + device-routed resident MoE hot experts in the same static CL.
        append_quant_gate_up_swiglu_l0(
            actx, cl, layer.shared_gate_up_proj,
            buf_.x.data(), buf_.shared_inter_buf.data(),
            cfg_.shared_expert_intermediate_size, rows);
        if (expert_is_awq_g128_) {
            aurex::l0::append_moe_awq_gate_up_swiglu_routed_bf16_l0(
                actx, cl,
                plan->d_resident_awq_slots, layer_slot_map, router_host_ids_,
                buf_.x.data_as<bf16>(), buf_.moe_h.data_as<bf16>(),
                rows, top_k, hidden_size_, intermediate);
        } else if (expert_is_mlx4_) {
            aurex::l0::append_moe_mlx4_gate_up_swiglu_routed_bf16_l0(
                actx, cl,
                plan->d_resident_mlx4_slots, layer_slot_map, router_host_ids_,
                buf_.x.data_as<bf16>(), buf_.moe_h.data_as<bf16>(),
                rows, top_k, hidden_size_, intermediate);
        } else {
            aurex::l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
                actx, cl,
                plan->d_resident_slots, layer_slot_map, router_host_ids_,
                nested_meta.gu_nested_quant_map_dev,
                buf_.x.data_as<bf16>(), buf_.moe_h.data_as<bf16>(),
                rows, top_k, hidden_size_, intermediate);
        }
        l0_barrier(cl);

        append_quant_gemv_l0(
            actx, cl, layer.shared_down_proj,
            buf_.shared_inter_buf.data(), buf_.shared_out_buf.data(), rows);
        if (expert_is_awq_g128_) {
            aurex::l0::append_moe_awq_down_to_rank_routed_f32_l0(
                actx, cl,
                plan->d_resident_awq_slots, layer_slot_map, router_host_ids_,
                buf_.moe_h.data_as<bf16>(), down_base,
                rows, top_k, intermediate, hidden_size_);
        } else if (expert_is_mlx4_) {
            aurex::l0::append_moe_mlx4_down_to_rank_routed_f32_l0(
                actx, cl,
                plan->d_resident_mlx4_slots, layer_slot_map, router_host_ids_,
                buf_.moe_h.data_as<bf16>(), down_base,
                rows, top_k, intermediate, hidden_size_);
        } else {
            aurex::l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
                actx, cl,
                plan->d_resident_slots, layer_slot_map, router_host_ids_,
                nested_meta.dn_nested_quant_map_dev,
                buf_.moe_h.data_as<bf16>(), down_base,
                rows, top_k, intermediate, hidden_size_);
        }
        l0_barrier(cl);
    };

    ze_command_list_handle_t full_cl = nullptr;
    if (plan->monolithic_enabled) {
        full_cl = create_regular_cl(actx);
        plan->full_cl = full_cl;
        append_embed_body(full_cl);
    }

    int dflash2_lin_idx = 0;
    for (int L = l_begin; L < l_end; ++L) {
        auto& layer = layers_[L];
        auto& cache = session.layerCaches_[L];
        const bool has_pending_mlp = (L > l_begin && L != 1);
        const bf16* pending_y = has_pending_mlp ? buf_.y.data_as<bf16>() : nullptr;
        const float* pending_inj = has_pending_mlp ? buf_.hc_inject_f32.data_as<float>() : nullptr;

        ze_command_list_handle_t cl = plan->monolithic_enabled ? full_cl : create_regular_cl(actx);
        if (!plan->monolithic_enabled) plan->layer_cl[L] = cl;
        append_hc_l0(actx, cl, layer.attn_hc, buf_,
                     pending_y, pending_inj,
                     /*with_inject=*/true, cfg_.rms_norm_eps, hidden_size_, cfg_.hc_lowrank, rows, !raw_hf_norms_);
        l0_barrier(cl);
        if (rows > 1 && dflash2_capture_.aux_hidden_concat_dev != nullptr &&
            dflash2_capture_.capture_layer_indices != nullptr &&
            rows <= dflash2_capture_.aux_max_rows) {
            const auto& caps = *dflash2_capture_.capture_layer_indices;
            const int num_taps = static_cast<int>(caps.size());
            for (int tap_idx = 0; tap_idx < num_taps; ++tap_idx) {
                if (caps[static_cast<size_t>(tap_idx)] == L) {
                    for (int r = 0; r < rows; ++r) {
                        bf16* dst = dflash2_capture_.aux_hidden_concat_dev +
                                    (static_cast<size_t>(r) * static_cast<size_t>(num_taps) +
                                     static_cast<size_t>(tap_idx)) * static_cast<size_t>(hidden_size_);
                        const bf16* src = buf_.x.data_as<bf16>() +
                                          static_cast<size_t>(r) * static_cast<size_t>(hidden_size_);
                        l0_check(zeCommandListAppendMemoryCopy(
                                     cl, dst, src,
                                     static_cast<size_t>(hidden_size_) * sizeof(bf16),
                                     nullptr, 0, nullptr),
                                 "layer_cl copy dflash2_aux_tap");
                    }
                    break;
                }
            }
        }

        if (layer.is_linear) {
            append_quant_gemv_l0(actx, cl, layer.linear_all_proj, buf_.x.data(), buf_.linear_all.data(), rows);
            l0_barrier(cl);
            if (rows > 1 && verification_linear_inputs_for_test_ != nullptr) {
                bf16* dst_lin = verification_linear_inputs_for_test_ +
                                static_cast<size_t>(L - l_begin) * 4u * linear_all_dim_;
                l0_check(zeCommandListAppendMemoryCopy(
                             cl, dst_lin, buf_.linear_all.data(),
                             static_cast<size_t>(rows) * linear_all_dim_ * sizeof(bf16),
                             nullptr, 0, nullptr),
                         "layer_cl copy verification_linear_inputs");
            }
            if (rows > 1 && dflash2_capture_.linear_inputs_dev != nullptr &&
                rows <= dflash2_capture_.linear_inputs_stride) {
                bf16* dst_lin = dflash2_capture_.linear_inputs_dev +
                                static_cast<size_t>(dflash2_lin_idx) *
                                static_cast<size_t>(dflash2_capture_.linear_inputs_stride) *
                                static_cast<size_t>(linear_all_dim_);
                l0_check(zeCommandListAppendMemoryCopy(
                             cl, dst_lin, buf_.linear_all.data(),
                             static_cast<size_t>(rows) * linear_all_dim_ * sizeof(bf16),
                             nullptr, 0, nullptr),
                         "layer_cl copy dflash2_linear_inputs");
            }
            ++dflash2_lin_idx;
            const int gdn_v_dim = layer.geom.v_heads * layer.geom.head_v_dim;
            if (rows == 2) {
                aurex::l0::append_gdn_decode_2step_esimd_bf16_l0(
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
                    /*sigmoid_gate=*/true, /*commit_history=*/false);
                l0_barrier(cl);
                // Overlap conv-history commit with linear_o_proj (eliminates 1 PIPE_CONTROL barrier/layer!).
                aurex::l0::append_gdn_commit_conv_history_esimd_l0(
                    actx, cl, buf_.linear_all.data_as<bf16>(),
                    cache.linear_conv_state.data_as<float>(),
                    0, &plan->d_conv_heads[0 * 48 + L],
                    layer.geom.q_heads, layer.geom.v_heads, /*steps=*/2);
            } else if (rows == 1) {
                aurex::l0::append_gdn_decode_esimd_bf16_l0(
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
                    /*sigmoid_gate=*/true, /*commit_history=*/false);
                l0_barrier(cl);
                // Overlap conv-history commit with linear_o_proj (eliminates 30 PIPE_CONTROL barriers/tok!).
                aurex::l0::append_gdn_commit_conv_history_esimd_l0(
                    actx, cl, buf_.linear_all.data_as<bf16>(),
                    cache.linear_conv_state.data_as<float>(),
                    0, &plan->d_conv_heads[0 * 48 + L],
                    layer.geom.q_heads, layer.geom.v_heads, /*steps=*/1);
            } else if (rows == 3 || rows == 4) {
                if (rows == 3) {
                    aurex::l0::append_gdn_decode_3step_esimd_bf16_l0(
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
                        /*sigmoid_gate=*/true, /*commit_history=*/false);
                } else {
                    aurex::l0::append_gdn_decode_4step_esimd_bf16_l0(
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
                        /*sigmoid_gate=*/true, /*commit_history=*/false);
                }
                l0_barrier(cl);
                // Overlap conv-history commit (3 rows max) with linear_o_proj!
                aurex::l0::append_gdn_commit_conv_history_esimd_l0(
                    actx, cl, buf_.linear_all.data_as<bf16>(),
                    cache.linear_conv_state.data_as<float>(),
                    0, &plan->d_conv_heads[0 * 48 + L],
                    layer.geom.q_heads, layer.geom.v_heads, /*steps=*/rows);
            } else {
                for (int r = 0; r < rows; ++r) {
                    aurex::l0::append_gdn_decode_esimd_bf16_l0(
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
            append_quant_gemv_l0(actx, cl, layer.linear_o_proj, buf_.attn_out.data(), buf_.y.data(), rows);
        } else {
            const int fidx = plan->full_layer_of[L];
            const int kv_stride = static_cast<int>(cache.k.shape(1));
            const aurex::DType kv_dtype = any_kv_int8 ? aurex::DType::I8 : aurex::DType::BF16;
            float* k_sc_ptr = any_kv_int8 ? cache.k_scale.data_as<float>() : nullptr;
            float* v_sc_ptr = any_kv_int8 ? cache.v_scale.data_as<float>() : nullptr;
            const aurex::KvStreamWriteDesc* seg_ptr =
                any_kv_stream ? &plan->d_kv_segs[fidx] : nullptr;

            const auto x_v = (rows == 1)
                ? aurex::TensorView::make_1d(buf_.x.data(), hidden_size_, aurex::DType::BF16)
                : aurex::TensorView::make_2d(buf_.x.data(), rows, hidden_size_, aurex::DType::BF16);
            if (!sparse_phase) {
                const auto w_idxk = aurex::TensorView::make_2d(
                    const_cast<void*>(layer.index_k_weight.data()), k_dim, hidden_size_, aurex::DType::BF16);
                const auto idxk_out_v = (rows == 1)
                    ? aurex::TensorView::make_1d(buf_.indexer_qk.data(), k_dim, aurex::DType::BF16)
                    : aurex::TensorView::make_2d(buf_.indexer_qk.data(), rows, k_dim, aurex::DType::BF16);
                aurex::l0::append_gemv_bf16_l0(actx, cl, w_idxk, x_v, idxk_out_v);
            } else {
                const auto w_idxqk = aurex::TensorView::make_2d(
                    const_cast<void*>(layer.index_qk_weight->data()), idx_qk_dim, hidden_size_, aurex::DType::BF16);
                const auto idxqk_out_v = (rows == 1)
                    ? aurex::TensorView::make_1d(buf_.indexer_qk.data(), idx_qk_dim, aurex::DType::BF16)
                    : aurex::TensorView::make_2d(buf_.indexer_qk.data(), rows, idx_qk_dim, aurex::DType::BF16);
                aurex::l0::append_gemv_bf16_l0(actx, cl, w_idxqk, x_v, idxqk_out_v);
            }
            append_quant_gemv_l0(actx, cl, layer.qkv_proj, buf_.x.data(), buf_.full_qkv.data(), rows);
            l0_barrier(cl);

            // QSA Indexer Q prepare + raw K write + automatic 4-token block compression,
            // overlapped with multi-row Q/K RMSNorm + partial RoPE + BF16/INT8 KV write (direct or streamed).
            aurex::l0::append_qsa_prepare_q_compress_k_ctrl_l0(
                actx, cl,
                buf_.indexer_qk.data_as<bf16>(),
                sparse_phase ? layer.index_q_norm_weight->data_as<bf16>() : nullptr,
                layer.index_k_norm_weight->data_as<bf16>(),
                cache.indexer_k.data_as<bf16>(),
                cache.indexer_compressed_k.data_as<bf16>(),
                sparse_phase ? buf_.indexer_q.data_as<bf16>() : nullptr,
                &plan->d_ctrl[0], rows, cfg_.rope.rope_theta, cache.indexer_k_tail_only);
            aurex::l0::append_decode_prepare_qgkv_partial_ext_ctrl_l0(
                actx, cl,
                buf_.full_qkv.data_as<bf16>(),
                layer.q_norm_weight->data_as<bf16>(),
                layer.k_norm_weight->data_as<bf16>(),
                buf_.q.data_as<bf16>(),
                buf_.z.data_as<bf16>(),
                cache.k.data(), cache.v.data(), kv_dtype,
                k_sc_ptr, v_sc_ptr, seg_ptr,
                &plan->d_ctrl[0],
                rows, full_q_heads_, full_kv_heads_, full_head_dim_,
                /*rotary_dim=*/64, kv_stride, cfg_.rope.rope_theta, cfg_.rms_norm_eps);
            l0_barrier(cl);

            if (sparse_phase) {
                const int score_stride = static_cast<int>(buf_.qsa_tile_block_scores.shape(1));
                aurex::l0::append_qsa_score_and_select_blocks_ctrl_l0(
                    actx, cl,
                    buf_.indexer_q.data_as<bf16>(),
                    cache.indexer_compressed_k.data_as<bf16>(),
                    buf_.qsa_tile_block_scores.data_as<float>(),
                    buf_.qsa_tile_active_blocks.data_as<int32_t>(),
                    &plan->d_ctrl[0], rows, score_stride, block_topk);
                l0_barrier(cl);
            }

            if (any_kv_stream) {
                aurex::l0::append_qsa_kv_stream_resolve_ctrl_l0(
                    actx, cl,
                    &plan->d_kv_maps[fidx],
                    &plan->d_kv_segs[fidx],
                    cache.k.data(), cache.v.data(), kv_dtype,
                    k_sc_ptr, v_sc_ptr,
                    sparse_phase ? buf_.qsa_tile_active_blocks.data_as<int32_t>() : nullptr,
                    buf_.qsa_resolved_blocks.data_as<int32_t>(),
                    &plan->d_ctrl[0],
                    rows, full_kv_heads_, kv_stride, full_head_dim_, block_topk);
                l0_barrier(cl);
            }

            const int* sdpa_ab = any_kv_stream
                ? buf_.qsa_resolved_blocks.data_as<int32_t>()
                : (sparse_phase ? buf_.qsa_tile_active_blocks.data_as<int32_t>() : nullptr);
            const int sdpa_ab_stride = (sdpa_ab != nullptr) ? (block_topk + 4) : 0;
            aurex::l0::append_sdpa_decode_qsa_d256_ctrl_l0(
                actx, cl,
                buf_.q.data_as<bf16>(),
                cache.k.data(), cache.v.data(), kv_dtype,
                k_sc_ptr, v_sc_ptr,
                buf_.z.data_as<bf16>(),
                buf_.attn_out.data_as<bf16>(),
                sdpa_partials_ptr,
                &plan->d_ctrl[0],
                rows, full_q_heads_, full_kv_heads_, kv_stride, plan->sdpa_split,
                block_topk, sdpa_ab, sdpa_ab_stride, full_sdpa_scale);
            l0_barrier(cl);
            append_quant_gemv_l0(actx, cl, layer.o_proj, buf_.attn_out.data(), buf_.y.data(), rows);
        }
        l0_barrier(cl);
        record_post_attn(cl, L);

        if (plan->monolithic_enabled) {
            ze_event_handle_t ev_cpu = plan->ev_cpu_done(L);
            l0_check(zeCommandListAppendWaitOnEvents(full_cl, 1, &ev_cpu),
                     "append WaitOnEvents(ev_cpu_done)");
            for (int r = 0; r < rows; ++r) {
                const int* r2r_ptr = esimd_moe_r2r_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                const float* w_ptr = esimd_moe_weights_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                aurex::l0::append_moe_ordered_accumulate_bf16_l0(
                    actx, full_cl,
                    down_base + static_cast<size_t>(r) * top_k * hidden_size_,
                    cpu_out_host, r2r_ptr, w_ptr,
                    sh_out_base + static_cast<size_t>(r) * hidden_size_,
                    sh_gate_base + r,
                    y_base + static_cast<size_t>(r) * hidden_size_,
                    top_k, hidden_size_);
            }
            l0_barrier(full_cl);
            if (L == 0) {
                append_ple_body(full_cl, /*copy_embed_here=*/true);
            }
        } else {
            l0_check(zeCommandListClose(cl), "zeCommandListClose(layer_cl)");

            // Static acc_cl[L]: fixed-address moe_ordered_accumulate reading per-layer pinned r2r/weights.
            {
                ze_command_list_handle_t acl = create_regular_cl(actx);
                plan->acc_cl[L] = acl;
                for (int r = 0; r < rows; ++r) {
                    const int* r2r_ptr = esimd_moe_r2r_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                    const float* w_ptr = esimd_moe_weights_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                    aurex::l0::append_moe_ordered_accumulate_bf16_l0(
                        actx, acl,
                        down_base + static_cast<size_t>(r) * top_k * hidden_size_,
                        cpu_out_host, r2r_ptr, w_ptr,
                        sh_out_base + static_cast<size_t>(r) * hidden_size_,
                        sh_gate_base + r,
                        y_base + static_cast<size_t>(r) * hidden_size_,
                        top_k, hidden_size_);
                }
                l0_barrier(acl, (L == 0 && !plan->ple_l0_enabled) ? plan->ev_l0_done() : nullptr);
                l0_check(zeCommandListClose(acl), "zeCommandListClose(acc_cl)");
            }

            // Recyclable dyn_hot_cl[L] (for rare GPU cold staging overflow only).
            {
                ze_command_list_handle_t dcl = create_regular_cl(actx);
                plan->dyn_hot_cl[L] = dcl;
                l0_check(zeCommandListClose(dcl), "zeCommandListClose(dyn_hot_cl init)");
            }
        }
    }

    // Tail head_cl (or inline end of full_cl):
    // - Last stage: final mixer HC + Q8/NF4 LM Head + optional Argmax+Margin.
    // - Non-last stage: materialize final layer's pending MLP into buf_.hidden4 for InterGpuTransport.
    {
        ze_command_list_handle_t cl = plan->monolithic_enabled ? full_cl : create_regular_cl(actx);
        if (!plan->monolithic_enabled) plan->head_cl = cl;
        if (!is_last) {
            if (l_end > 1) {
                aurex::l0::append_hc_inject_add_bf16_l0(
                    actx, cl,
                    buf_.hidden4.data_as<bf16>(), buf_.y.data_as<bf16>(),
                    buf_.hc_inject_f32.data(), aurex::DType::F32,
                    rows, hidden_size_, 4);
            }
        } else {
        append_hc_l0(actx, cl, mixer_, buf_,
                     buf_.y.data_as<bf16>(), buf_.hc_inject_f32.data_as<float>(),
                     /*with_inject=*/false, cfg_.rms_norm_eps, hidden_size_, cfg_.hc_lowrank, rows, !raw_hf_norms_);
        l0_barrier(cl);
        if (lmHeadMlxEnabled_) {
            append_mlx_gemv_l0(actx, cl, lm_head_mlx_, buf_.x.data(), buf_.logits.data(), rows);
        } else if (lmHeadNf4Enabled_) {
            const auto w_v = aurex::TensorView::make_2d(
                lm_head_nf4_weight_.data(), cfg_.vocab_size, hidden_size_ / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(
                lm_head_nf4_absmax_.data(), cfg_.vocab_size, hidden_size_ / 64,
                lm_head_nf4_absmax_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = (rows == 1)
                ? aurex::TensorView::make_1d(buf_.x.data(), hidden_size_, aurex::DType::BF16)
                : aurex::TensorView::make_2d(buf_.x.data(), rows, hidden_size_, aurex::DType::BF16);
            const auto y_v = (rows == 1)
                ? aurex::TensorView::make_1d(buf_.logits.data(), cfg_.vocab_size, aurex::DType::BF16)
                : aurex::TensorView::make_2d(buf_.logits.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
            aurex::l0::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64, nullptr);
        } else {
            const auto w_v = aurex::TensorView::make_2d(
                lm_head_q8_weight_.data(), cfg_.vocab_size, hidden_size_, aurex::DType::I8);
            const auto s_v = aurex::TensorView::make_2d(
                lm_head_q8_scale_.data(), cfg_.vocab_size, hidden_size_ / 64,
                lm_head_q8_scale_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_2d(
                buf_.x.data(), rows, hidden_size_, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(
                buf_.logits.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
            aurex::l0::append_gemv_w8a16_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64);
        }
        if (plan->head_argmax_enabled) {
            l0_barrier(cl);
            aurex::l0::append_argmax_margin_rows_bf16_l0(
                actx, cl,
                buf_.logits.data_as<bf16>(),
                plan->d_argmax_scratch,
                plan->d_argmax_out,
                plan->h_argmax_out,
                rows, cfg_.vocab_size);
        }
        } // end is_last
        l0_barrier(cl, plan->ev_head_done());
        l0_check(zeCommandListClose(cl), "zeCommandListClose(head)");
    }

    plan->compiled = true;
    const bool dbg_mono = plan->monolithic_enabled;
    session.l0_decode_plans_[static_cast<size_t>(rows - 1)][static_cast<size_t>(plan_way)] = std::move(plan);
    AILA_LOG_DEBUG("[Q4E L0Decode] compiled %d-layer rows=%d single-queue native L0 decode plan "
                   "(hidden=%d, experts=%d, q8_head=1, monolithic=%d, sparse=%d, kv_stream=%d, kv_i8=%d, tail_only=%d, capacity=%d)",
                   cfg_.num_hidden_layers, rows, hidden_size_, cfg_.num_experts,
                   dbg_mono ? 1 : 0,
                   sparse_phase ? 1 : 0, any_kv_stream ? 1 : 0, any_kv_int8 ? 1 : 0,
                   any_tail_only ? 1 : 0, session.Capacity());
    return true;
}

bool Qwen4ExpBnb4Backend::TryForwardL0Decode(
    Context& ctx, Session& session, const int* tokenIdsDevice,
    const ForwardOptions& options, int count) {
    if (count < 1 || count > 4) return false;
    static const bool s_l0_decode = aila::env::read_flag("AILA_Q4E_L0_DECODE", true);
    if (!s_l0_decode) return false;

    auto& plan_ways = session.l0_decode_plans_[static_cast<size_t>(count - 1)];
    const bool has_any_plan = (plan_ways[0] != nullptr || plan_ways[1] != nullptr);

    // For count==1, activate on the 2nd consecutive count==1 decode step so MTP mode
    // (which only runs count==1 once at token 0 before switching to count>=2 verify windows)
    // avoids building an unused single-token L0 plan.
    if (count == 1 && !has_any_plan && stage_cfg_.is_first_stage() && consecutive_b1_decode_steps_ < 1) return false;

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
        !session.CanReplayTextSuffix() ||
        session.graph_gdn_state_enabled_ || !adaptive_cache_.IsAllocated() ||
        host_arena_.NumLayers() <= 0 ||
        (stage_cfg_.is_last_stage() && !lmHeadQ8Enabled_ && !lmHeadNf4Enabled_ && !lmHeadMlxEnabled_) ||
        (stage_cfg_.is_first_stage() && (is_mlx_ ? !embed_mlx_host_.valid() : !embed_host_.valid()))) {
        return false;
    }
    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    const bool is_first = stage_cfg_.is_first_stage();
    const bool is_last = stage_cfg_.is_last_stage();
    if (count > 1) {
        if (!verify_down_.valid() || (is_last && buf_.logits.shape(0) < count) ||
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
    const bool sparse_phase = ((cached_len / compress_ratio) > block_topk);

    ensure_runtime_buffers(ctx, count);

    int first_full_L = -1;
    for (int L = l_begin; L < l_end; ++L) {
        if (!layers_[L].is_linear) {
            first_full_L = L;
            break;
        }
    }
    const Qwen4ExpLayerCache* c0 = (first_full_L >= 0) ? &session.layerCaches_[first_full_L] : nullptr;
    const bool cur_kv_stream = c0 ? c0->kv_stream_enabled : false;
    const bool cur_kv_i8 = c0 ? (c0->k.dtype() == aila::DType::s8) : false;
    const bool cur_tail_only = c0 ? c0->indexer_k_tail_only : false;

    const void* expected_verify_down = (count > 1) ? verify_down_.data() : nullptr;
    const void* expected_linear_inputs = (count > 1) ? verification_linear_inputs_for_test_ : nullptr;
    const void* expected_dflash2_aux = (count > 1) ? dflash2_capture_.aux_hidden_concat_dev : nullptr;
    const void* expected_dflash2_linear = (count > 1) ? dflash2_capture_.linear_inputs_dev : nullptr;
    const void* expected_partials = buf_.decode_attn_partials.valid() ? buf_.decode_attn_partials.data() : nullptr;
    const void* expected_qsa_scores = (sparse_phase && buf_.qsa_tile_block_scores.valid())
        ? buf_.qsa_tile_block_scores.data() : nullptr;
    const void* expected_qsa_active = (sparse_phase && buf_.qsa_tile_active_blocks.valid())
        ? buf_.qsa_tile_active_blocks.data() : nullptr;
    const void* expected_qsa_resolved = (cur_kv_stream && buf_.qsa_resolved_blocks.valid())
        ? buf_.qsa_resolved_blocks.data() : nullptr;

    auto is_plan_valid = [&](const std::unique_ptr<Qwen4ExpL0DecodePlan>& plan_slot) -> bool {
        return plan_slot && plan_slot->compiled &&
        plan_slot->rows == count &&
        plan_slot->sparse_phase == sparse_phase &&
        plan_slot->kv_stream_enabled == cur_kv_stream &&
        plan_slot->kv_int8 == cur_kv_i8 &&
        plan_slot->tail_only == cur_tail_only &&
        (!plan_slot->monolithic_enabled ||
         (expert_executor_.cpu_overlap_enabled() &&
          expert_executor_.max_cpu_credits() >= cfg_.num_experts_per_tok &&
          count * cfg_.num_experts_per_tok <= ops::cpu::kMaxExpertBatchTasks &&
          cold_split_num_ == 0 &&
          (count == 1 || expert_executor_.CanExecuteArenaColdRows(count)))) &&
        plan_slot->session_id == session.session_instance_id() &&
        plan_slot->session_gen == session.buffer_generation() &&
        plan_slot->runtime_gen == runtime_generation_ &&
        plan_slot->topology_gen == topology_generation_ &&
        plan_slot->session_capacity == session.Capacity() &&
        plan_slot->lm_head_q8 == lmHeadQ8Enabled_ &&
        plan_slot->lm_head_nf4 == lmHeadNf4Enabled_ &&
        plan_slot->lm_head_mlx == lmHeadMlxEnabled_ &&
        plan_slot->is_mlx4 == (expert_is_mlx4_ && !expert_is_awq_g128_) &&
        plan_slot->is_awq_g128 == expert_is_awq_g128_ &&
        (!plan_slot->ple_l0_enabled || (plan_slot->ple_conv_state_ptr == session.ple_state_.conv_state.data() &&
                                        plan_slot->ple_workspace_gen == ple_.workspace_generation() &&
                                        !session.ple_state_.conv_head_dev.valid())) &&
        plan_slot->num_resident_slots == adaptive_cache_.NumGpuSlots() &&
        plan_slot->slot_table_dev_ptr == adaptive_cache_.DeviceSlotTable() &&
        plan_slot->hidden4_ptr == buf_.hidden4.data() &&
        plan_slot->x_ptr == buf_.x.data() &&
        plan_slot->y_ptr == buf_.y.data() &&
        plan_slot->logits_ptr == buf_.logits.data() &&
        plan_slot->moe_h_ptr == buf_.moe_h.data() &&
        plan_slot->partials_ptr == expected_partials &&
        plan_slot->x_host_ptr == expert_executor_.x_host_ptr() &&
        plan_slot->cpu_out_host_ptr == expert_executor_.cpu_out_host_ptr() &&
        plan_slot->verify_down_ptr == expected_verify_down &&
        plan_slot->linear_inputs_ptr == expected_linear_inputs &&
        plan_slot->dflash2_aux_ptr == expected_dflash2_aux &&
        plan_slot->dflash2_linear_ptr == expected_dflash2_linear &&
        plan_slot->qsa_scores_ptr == expected_qsa_scores &&
        plan_slot->qsa_active_ptr == expected_qsa_active &&
        plan_slot->qsa_resolved_ptr == expected_qsa_resolved &&
        (!c0 || (plan_slot->k_ptr0 == c0->k.data() &&
                 plan_slot->v_ptr0 == c0->v.data() &&
                 plan_slot->k_scale_ptr0 == (c0->k_scale.valid() ? c0->k_scale.data() : nullptr) &&
                 plan_slot->v_scale_ptr0 == (c0->v_scale.valid() ? c0->v_scale.data() : nullptr) &&
                 plan_slot->indexer_k_ptr0 == c0->indexer_k.data() &&
                 plan_slot->compressed_k_ptr0 == c0->indexer_compressed_k.data() &&
                 plan_slot->page_table_ptr0 == (cur_kv_stream ? c0->kv_stream_map.page_table.data() : nullptr)));
    };
    int matched_way = -1;
    for (int w = 0; w < Session::kL0DecodePlanWays; ++w) {
        if (is_plan_valid(plan_ways[static_cast<size_t>(w)])) {
            matched_way = w;
            break;
        }
    }
    if (matched_way < 0) {
        int target_way = -1;
        for (int w = 0; w < Session::kL0DecodePlanWays; ++w) {
            if (!plan_ways[static_cast<size_t>(w)]) { target_way = w; break; }
        }
        if (target_way < 0) {
            int& next_ev = session.l0_decode_plan_next_evict_[static_cast<size_t>(count - 1)];
            target_way = next_ev;
            next_ev = (next_ev + 1) % Session::kL0DecodePlanWays;
        }
        plan_ways[static_cast<size_t>(target_way)].reset();
        if (!BuildL0DecodePlan(ctx, session, count, sparse_phase, target_way)) {
            return false;
        }
        matched_way = target_way;
    }

    auto& plan = *plan_ways[static_cast<size_t>(matched_way)];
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
        ops::cpu::TilePoolPinningEnabled() &&
        (ops::cpu::CpuCorePartitionInfo().partitioned || ops::cpu::PhysicalCoreCount() >= 6)) {
        static thread_local bool s_host_pinned = false;
        if (!s_host_pinned) {
            ops::cpu::PinCurrentThreadToNonWorkerCoresForPlan(
                expert_executor_.cpu_core_partition());
            s_host_pinned = true;
        }
    }

    // Ensure any prior uncompressed complete QSA indexer blocks are compressed before entering L0.
    bool compressed_catchup = false;
    const int expected_start_blocks = start_pos / compress_ratio;
    for (int L = l_begin; L < l_end; ++L) {
        if (layers_[L].is_linear) continue;
        auto& cache = session.layerCaches_[L];
        if (!cache.indexer_k_tail_only && cache.indexer_compressed_k.valid() &&
            layers_[L].index_k_norm_weight && cache.num_compressed_blocks < expected_start_blocks) {
            const int to_comp = expected_start_blocks - cache.num_compressed_blocks;
            ops::qsa_compress_key_blocks(
                ctx, cache.indexer_k, *layers_[L].index_k_norm_weight, cache.indexer_compressed_k,
                cache.num_compressed_blocks, to_comp, cfg_.rope.rope_theta,
                cfg_.rope.mrope_interleaved,
                session.mropePosT_.valid() ? session.mropePosT_.data_as<int>() : nullptr,
                session.mropePosH_.valid() ? session.mropePosH_.data_as<int>() : nullptr,
                session.mropePosW_.valid() ? session.mropePosW_.data_as<int>() : nullptr,
                session.mropePromptLength_, session.mropeTextPositionDelta_,
                cfg_.rope.mrope_section[0], cfg_.rope.mrope_section[1], cfg_.rope.mrope_section[2], 0);
            cache.num_compressed_blocks = expected_start_blocks;
            compressed_catchup = true;
        }
    }

    const bool skip_sycl_wait =
        (count == 1 && last_forward_was_l0_) || (count > 1 && mtp_sycl_idle_for_l0_);
    if (!skip_sycl_wait || compressed_catchup) {
        ctx.queue().wait_and_throw();
    }
    if (embed_h2d_event_ != sycl::event{}) {
        embed_h2d_event_.wait_and_throw();
        embed_h2d_event_ = sycl::event{};
    }

    // Complete any background adaptive swaps on copy_q_ BEFORE submitting layer_cl[0], because
    // layer_cl[0] now executes device-routed resident MoE experts directly from slot_table_dev_.
    if (adaptive_cache_.HasPendingSwaps()) {
        adaptive_cache_.CompletePendingSwaps();
    }
    bool need_sync_slots = false;
    const uint64_t cur_desc_gen = adaptive_cache_.DescriptorGeneration();
    if (plan.resident_desc_gen != cur_desc_gen) {
        if (plan.is_awq_g128) {
            for (int s = 0; s < plan.num_resident_slots; ++s) {
                const auto entry = adaptive_cache_.GetResidentEntry(s);
                if (entry.layer >= 0 && entry.expert_id >= 0) {
                    plan.h_resident_awq_slots[s] = adaptive_cache_.GetResidentAwqSlotDesc(s);
                } else {
                    plan.h_resident_awq_slots[s] = aurex::MoeAwqG128SlotDesc{};
                }
            }
        } else if (plan.is_mlx4) {
            for (int s = 0; s < plan.num_resident_slots; ++s) {
                const auto entry = adaptive_cache_.GetResidentEntry(s);
                if (entry.layer >= 0 && entry.expert_id >= 0) {
                    plan.h_resident_mlx4_slots[s] = adaptive_cache_.GetResidentMlx4SlotDesc(s);
                } else {
                    plan.h_resident_mlx4_slots[s] = aurex::MoeMlx4SlotDesc{};
                }
            }
        } else {
            static_assert(sizeof(aurex::MoeNf4NestedSlotDesc) == sizeof(ops::MoeExpertSlotDev),
                          "MoeNf4NestedSlotDesc layout mismatch");
            for (int s = 0; s < plan.num_resident_slots; ++s) {
                const auto entry = adaptive_cache_.GetResidentEntry(s);
                if (entry.layer >= 0 && entry.expert_id >= 0) {
                    const auto& meta = host_arena_.GetLayerNestedMetadata(entry.layer);
                    const auto dev = adaptive_cache_.GetResidentSlotDev(s, &meta);
                    std::memcpy(&plan.h_resident_slots[s], &dev, sizeof(dev));
                } else {
                    plan.h_resident_slots[s] = aurex::MoeNf4NestedSlotDesc{};
                }
            }
        }
        plan.resident_desc_gen = cur_desc_gen;
        need_sync_slots = true;
    }

    // 1. Obtain token ID(s) and gather embedding row(s) from mmap/RAM into pinned embed_host_rows_.
    if (is_first) {
    if (options.host_token_ids) {
        for (int r = 0; r < count; ++r) embed_host_ids_[r] = options.host_token_ids[r];
    } else {
        ctx.memcpy_d2h(embed_host_ids_, tokenIdsDevice, static_cast<size_t>(count) * sizeof(int));
    }
    GatherEmbedRowsToPinned(count);

    if (plan.ple_l0_enabled) {
        ple_ticket_ = ple_.prepare_host_fixed_slot(ctx, session.ple_state_, embed_host_ids_, count,
                                                   &session, session.generation(), start_pos,
                                                   session.ple_ticket_epoch());
        plan.h_ple_conv_head[0] = session.ple_state_.conv_head;
    } else {
        ple_ticket_ = ple_.prepare(ctx, session.ple_state_, embed_host_ids_, count,
                                   &session, session.generation(), start_pos,
                                   session.ple_ticket_epoch());
    }
    ple_next_ticket_.valid = false;
    } // end is_first

    if (count > 1 || start_pos == 0) {
        session.consecutive_no_miss_layers_ = 0;
    }
    cold_split_this_forward_ = (count == 1) && cold_split_num_ > 0 && direct_arena_stage_ && copy_q_ != nullptr;

    for (int L = l_begin; L < l_end; ++L) {
        plan.events->reset(Qwen4ExpL0DecodePlan::kEvRouteBase + static_cast<uint32_t>(L));
        if (plan.monolithic_enabled) {
            plan.events->reset(Qwen4ExpL0DecodePlan::kEvCpuDoneBase + static_cast<uint32_t>(L));
        }
    }
    if (!plan.monolithic_enabled) {
        plan.events->reset(Qwen4ExpL0DecodePlan::kEvL0Done);
    }
    plan.events->reset(Qwen4ExpL0DecodePlan::kEvHeadDone);

    for (int r = 0; r < count; ++r) {
        plan.h_ctrl[r] = aurex::GraphControl{};
        plan.h_ctrl[r].step = start_pos + r;
        plan.h_ctrl[r].reserved0 = session.mropeTextPositionDelta_;
        plan.h_ctrl[r].seq_len = start_pos + r + 1;
        for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
            plan.h_conv_heads[r * 48 + L] = (owns_layer(L) && layers_[L].is_linear)
                ? ((session.layerCaches_[L].linear_conv_head + r) % 3)
                : 0;
        }
        for (int L = cfg_.num_hidden_layers; L < Qwen4ExpL0DecodePlan::kMaxLayers; ++L) {
            plan.h_conv_heads[r * 48 + L] = 0;
        }
    }
    if (plan.kv_stream_enabled) {
        for (int L = l_begin; L < l_end; ++L) {
            const int fidx = plan.full_layer_of[L];
            if (fidx >= 0) {
                fill_kv_stream_write_desc(plan.h_kv_segs[fidx], session.layerCaches_[L], session.Capacity());
            }
        }
    }

    const int top_k = cfg_.num_experts_per_tok;
    const int intermediate = cfg_.moe_intermediate_size;

    auto* h_base = buf_.moe_h.data_as<bf16>();
    auto* down_base = (count == 1) ? resident_down_.data_as<float>() : verify_down_.data_as<float>();
    auto* x_base = buf_.x.data_as<bf16>();
    auto* y_base = buf_.y.data_as<bf16>();

    ze_command_queue_handle_t comp_q = actx.ze_compute_queue();

    struct L0MonolithicGuard {
        int num_layers = 0;
        Qwen4ExpL0DecodePlan* plan_ptr = nullptr;
        ze_event_handle_t ev_done = nullptr;
        bool active = false;
        ~L0MonolithicGuard() noexcept {
            if (active && plan_ptr) {
                for (int l = 0; l < num_layers; ++l) {
                    (void)zeEventHostSignal(plan_ptr->ev_cpu_done(l));
                }
                if (ev_done) {
                    (void)zeEventHostSynchronize(ev_done, 5000000000ULL);
                }
            }
        }
    } mono_guard{cfg_.num_hidden_layers, &plan, plan.ev_head_done(), false};

    // 2. Submit command list(s) in ONE WDDM submit.
    if (plan.monolithic_enabled) {
        ze_command_list_handle_t init_batch[2]{};
        uint32_t init_n = 0;
        if (need_sync_slots) init_batch[init_n++] = plan.sync_slots_cl;
        init_batch[init_n++] = plan.full_cl;
        l0_check(zeCommandQueueExecuteCommandLists(comp_q, init_n, init_batch, nullptr),
                 "exec {[sync_slots_cl], full_cl}");
        mono_guard.active = true;
    } else {
        ze_command_list_handle_t init_batch[3]{};
        uint32_t init_n = 0;
        if (need_sync_slots) init_batch[init_n++] = plan.sync_slots_cl;
        init_batch[init_n++] = plan.embed_cl;
        init_batch[init_n++] = plan.layer_cl[l_begin];
        l0_check(zeCommandQueueExecuteCommandLists(comp_q, init_n, init_batch, nullptr),
                 "exec {[sync_slots_cl], embed_cl, layer_cl[l_begin]}");
    }

    struct L0CpuGuard {
        aila::Qwen4ExpExpertExecutor& exec;
        bool active = false;
        ~L0CpuGuard() noexcept {
            if (active) exec.AbortResidentCold();
        }
    } cpu_guard{expert_executor_};

    for (int L = l_begin; L < l_end; ++L) {
        // Wait for router_softmax_topk (+ x_host mirror). GPU immediately continues running
        // shared expert + device-routed MoE hot experts with zero host bubble!
        {
            const auto t_r0 = prof_clock::now();
            l0_check(zeEventHostSynchronize(plan.ev_route(L), UINT64_MAX), "sync ev_route");
            if (expert_executor_.cpu_overlap_enabled()) {
                expert_executor_.MarkComputeQueueSyncedAfterRoute();
            }
            prof_router_sync_ms += prof_ms(t_r0, prof_clock::now());
        }

        const auto t_exp0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};

        // 3a. Classify misses across all rows via adaptive cache (resident hits are already running on GPU).
        std::array<int, 4> row_miss_count{};
        std::array<std::array<int, Qwen4ExpL0DecodePlan::kMaxTopK>, 4> row_miss_experts{}, row_miss_ranks{};
        int total_misses = 0;
        for (int r = 0; r < count; ++r) {
            const int* r_ids = router_host_ids_ + r * top_k;
            for (int k = 0; k < top_k; ++k) {
                const int exp_id = r_ids[k];
                const int slot = adaptive_cache_.GetSlot(L, exp_id);
                if (slot < 0) {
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

        // 3b. Launch CPU Cold Experts immediately (overlaps GPU shared + routed hot experts in layer_cl[L]).
        int total_cpu_count = 0;
        std::array<int, 4> row_cpu_begin{0, 0, 0, 0};
        std::array<int, 4> row_cpu_count{0, 0, 0, 0};
        bool direct_stage_for_row = direct_arena_stage_;
        int gpu_cold_count = 0;
        std::array<int, Qwen4ExpL0DecodePlan::kMaxTopK> gpu_cold_experts{}, gpu_cold_ranks{}, gpu_cold_tokens{};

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
                std::array<int, Qwen4ExpL0DecodePlan::kMaxTopK> flat_experts{}, flat_ranks{};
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

        if (plan.monolithic_enabled && gpu_cold_count > 0) {
            throw std::runtime_error(
                "Qwen4Exp L0 monolithic unexpected GPU cold staging overflow at layer=" +
                std::to_string(L) + " gpu_cold_count=" + std::to_string(gpu_cold_count));
        }

        StagingBatch staging{};
        if (gpu_cold_count > 0) {
            sycl::queue& dma_q = copy_q_ ? *copy_q_ : ctx.queue();
            staging = adaptive_cache_.StageColdExpertsAsync(
                host_arena_, dma_q, L, gpu_cold_experts.data(), gpu_cold_count,
                ping_pong_index_, &expert_executor_, direct_stage_for_row);
            ping_pong_index_ ^= 1;
        }

        // 3c. Rare GPU cold staging overflow path (reuses h_base safely after layer_cl[L] on in-order comp_q).
        if (staging.count > 0) {
            const auto& nested_meta = host_arena_.GetLayerNestedMetadata(L);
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
            aurex::l0::append_moe_nf4_nested256_gate_up_swiglu_bf16_l0(
                actx, dcl, dst_slots, nullptr, cold_tokens_ptr,
                nested_meta.gu_nested_quant_map_dev,
                x_base, h_base, staging.count, hidden_size_, intermediate);
            l0_barrier(dcl);
            aurex::l0::append_moe_nf4_nested256_down_to_rank_f32_l0(
                actx, dcl, dst_slots, nullptr, dst_ranks, cold_tokens_ptr,
                nested_meta.dn_nested_quant_map_dev,
                h_base, down_base, staging.count, top_k, intermediate, hidden_size_);
            l0_barrier(dcl);
            l0_check(zeCommandListClose(dcl), "zeCommandListClose(dyn_hot_cl)");
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &dcl, nullptr), "exec dyn_hot_cl");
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

        // 3e. Signal GPU (monolithic full_cl) or submit static acc_cl[L] + NEXT CL.
        if (plan.monolithic_enabled) {
            if (L == 0) {
                const auto t_ple0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};
                ple_.wait_host_prepared(ple_ticket_);
                ple_.commit(ple_ticket_, session.ple_state_);
                session.ple_state_.conv_head = (session.ple_state_.conv_head + count) % Qwen4ExpPle::CONV_STATE_LEN;
                if (s_work_summary) prof_ple_ms += prof_ms(t_ple0, prof_clock::now());
            }
            std::atomic_thread_fence(std::memory_order_release);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
            _mm_sfence();
#endif
            l0_check(zeEventHostSignal(plan.ev_cpu_done(L)), "zeEventHostSignal(ev_cpu_done)");
        } else if (staging.count > 0) {
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.acc_cl[L], nullptr), "exec acc_cl[L] staging");
            l0_check(zeCommandQueueSynchronize(comp_q, UINT64_MAX), "sync staging acc_cl");
            adaptive_cache_.RecordStagingConsumer(staging.ping_pong_index, sycl::event{});
            if (L == 0) {
                const auto t_ple0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};
                if (plan.ple_l0_enabled) {
                    ple_.wait_host_prepared(ple_ticket_);
                    ple_.commit(ple_ticket_, session.ple_state_);
                    session.ple_state_.conv_head = (session.ple_state_.conv_head + count) % Qwen4ExpPle::CONV_STATE_LEN;
                    if (s_work_summary) prof_ple_ms += prof_ms(t_ple0, prof_clock::now());
                    ze_command_list_handle_t pair[2] = { plan.ple_cl, plan.layer_cl[1] };
                    l0_check(zeCommandQueueExecuteCommandLists(comp_q, 2, pair, nullptr), "exec {ple_cl, layer_cl[1]}");
                } else {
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
                }
            } else if (L + 1 < l_end) {
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.layer_cl[L + 1], nullptr), "exec layer_cl[L+1]");
            } else {
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.head_cl, nullptr), "exec head_cl");
            }
        } else if (L == 0) {
            if (plan.ple_l0_enabled) {
                const auto t_ple0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};
                ple_.wait_host_prepared(ple_ticket_);
                ple_.commit(ple_ticket_, session.ple_state_);
                session.ple_state_.conv_head = (session.ple_state_.conv_head + count) % Qwen4ExpPle::CONV_STATE_LEN;
                if (s_work_summary) prof_ple_ms += prof_ms(t_ple0, prof_clock::now());
                ze_command_list_handle_t triple[3] = { plan.acc_cl[0], plan.ple_cl, plan.layer_cl[1] };
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, 3, triple, nullptr),
                         "exec {acc_cl[0], ple_cl, layer_cl[1]}");
            } else {
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.acc_cl[0], nullptr), "exec acc_cl[0]");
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
            }
        } else if (L + 1 < l_end) {
            ze_command_list_handle_t pair[2] = { plan.acc_cl[L], plan.layer_cl[L + 1] };
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 2, pair, nullptr),
                     "exec {acc_cl[L], layer_cl[L+1]}");
        } else {
            ze_command_list_handle_t pair[2] = { plan.acc_cl[L], plan.head_cl };
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 2, pair, nullptr),
                     "exec {acc_cl[last], head_cl}");
        }

        if (s_work_summary) prof_experts_ms += prof_ms(t_exp0, prof_clock::now());
    }

    // 4. Update linear conv_head & QSA compressed block host mirrors while head_cl executes on GPU.
    const auto t_head0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};
    ++lmHeadQ8ForwardCount_;
    lmHeadQ8RowCount_ += static_cast<uint64_t>(count);
    const int num_complete_blocks = cached_len / compress_ratio;
    for (int L = l_begin; L < l_end; ++L) {
        auto& cache = session.layerCaches_[L];
        if (layers_[L].is_linear) {
            cache.linear_conv_head = (cache.linear_conv_head + count) % 3;
            cache.device_state_dirty = true;
        } else {
            cache.num_compressed_blocks = num_complete_blocks;
        }
    }

    l0_check(zeEventHostSynchronize(plan.ev_head_done(), UINT64_MAX), "sync ev_head_done");
    mono_guard.active = false;
    if (plan.head_argmax_enabled && plan.h_argmax_out != nullptr) {
        for (int r = 0; r < count; ++r) {
            last_l0_argmax_[static_cast<size_t>(r)] = plan.h_argmax_out[r];
        }
        last_l0_argmax_rows_ = count;
    }
    if (s_work_summary) prof_head_ms += prof_ms(t_head0, prof_clock::now());

    if (is_last) {
        lastTokenLogits_ = Tensor::view(ctx, buf_.logits.data(),
                                        {static_cast<int64_t>(count), static_cast<int64_t>(cfg_.vocab_size)},
                                        buf_.logits.dtype());
    }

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

    bool used_sycl_tail = false;
    if (options.snapshot_policy == SnapshotPolicy::ReusablePrefix) {
        static const bool s_decode_stride_snapshot =
            aila::env::read_flag("AILA_Q4E_DECODE_STRIDE_SNAPSHOT", false);
        if (options.capture_snapshot || s_decode_stride_snapshot) {
            CaptureSnapshot(ctx, session, cached_len, count, options.capture_snapshot);
            used_sycl_tail = true;
        }
    }

    session.currentLength_ = cached_len;
    SyncSessionSlot(session);
    last_forward_was_l0_ = !used_sycl_tail;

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

// ============================================================================
// Cross-Session Native Level Zero Decode Batching (rows = 2..4 independent sessions)
// ============================================================================

void Qwen4ExpBnb4Backend::InvalidateBatchL0PlansForSession(uint64_t session_id) noexcept {
    if (session_id != 0) {
        try {
            auto stale = batch_l0_plan_cache_.InvalidateSession(session_id);
            (void)stale;
        } catch (...) {}
    }
    if (pp_peers_.empty()) return;
    std::vector<uint64_t> peer_ids;
    try {
        std::lock_guard<std::mutex> lock(peer_session_ids_mu_);
        const auto it = peer_session_ids_.find(session_id);
        if (it != peer_session_ids_.end()) {
            peer_ids = it->second;
        }
    } catch (...) {}
    for (size_t p = 0; p < pp_peers_.size(); ++p) {
        auto& peer = pp_peers_[p];
        if (!peer.backend) continue;
        const uint64_t target_id = (p < peer_ids.size() && peer_ids[p] != 0) ? peer_ids[p] : session_id;
        peer.backend->InvalidateBatchL0PlansForSession(target_id);
    }
}

std::unique_ptr<Qwen4ExpL0DecodePlan> Qwen4ExpBnb4Backend::BuildL0BatchDecodePlan(
    Context& ctx, const std::vector<Session*>& sessions,
    uint32_t sparse_mask) {
    if (is_mlx_ || is_ct_int4_) return nullptr;
    const int rows = static_cast<int>(sessions.size());
    if (rows < 2 || rows > 4) return nullptr;
    const bool any_sparse = (sparse_mask != 0);

    const bool dims_ok =
        (hidden_size_ == 2560 && cfg_.hc_lowrank == 320 && cfg_.num_experts == 512) ||
        (hidden_size_ == 2048 && cfg_.hc_lowrank == 256 && cfg_.num_experts == 256);
    const int compress_ratio = cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4;
    const int block_topk = (cfg_.indexer_budget > 0 ? cfg_.indexer_budget : 2048) / compress_ratio;
    const int heads_per_kv = (full_kv_heads_ > 0 && (full_q_heads_ % full_kv_heads_) == 0)
        ? (full_q_heads_ / full_kv_heads_)
        : 0;
    const bool sdpa_hpk_ok = (heads_per_kv == 4 || heads_per_kv == 8 || heads_per_kv == 12);
    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    const bool is_first = stage_cfg_.is_first_stage();
    const bool is_last = stage_cfg_.is_last_stage();
    const bool head_l0_ok = !is_last ||
        (lmHeadNf4Enabled_ && lm_head_nf4_weight_.valid() && lm_head_nf4_absmax_.valid()) ||
        (lmHeadQ8Enabled_ && lm_head_q8_weight_.valid() && lm_head_q8_scale_.valid()) ||
        (lmHeadMlxEnabled_ && lm_head_mlx_.valid());
    const bool embed_ready = is_mlx_ ? embed_mlx_host_.valid() : embed_host_.valid();
    if (cfg_.num_hidden_layers <= 0 ||
        cfg_.num_hidden_layers > Qwen4ExpL0DecodePlan::kMaxLayers ||
        !dims_ok || !sdpa_hpk_ok || full_head_dim_ != 256 ||
        compress_ratio != 4 || cfg_.indexer_n_heads != 4 ||
        cfg_.indexer_kv_heads != 1 || cfg_.indexer_head_dim != 128 ||
        cfg_.num_experts_per_tok < 1 ||
        cfg_.num_experts_per_tok * rows > Qwen4ExpL0DecodePlan::kMaxTopK || !head_l0_ok ||
        !adaptive_cache_.IsAllocated() || !adaptive_cache_.DeviceSlotTable() ||
        adaptive_cache_.NumGpuSlots() <= 0 ||
        (is_first && (!embed_ready || !embed_host_rows_)) || !router_host_ids_ ||
        !router_host_weights_ || !esimd_moe_slots_host_ || !esimd_moe_ranks_host_ ||
        !esimd_moe_tokens_host_ || !esimd_moe_r2r_host_ || !esimd_moe_weights_host_) {
        return nullptr;
    }
    if (!verify_down_.valid() || (is_last && buf_.logits.shape(0) < rows)) return nullptr;
    if (is_last && !hc_l0_ready(mixer_, false)) return nullptr;

    int max_session_cap = 0;
    for (int r = 0; r < rows; ++r) {
        if (!sessions[static_cast<size_t>(r)]) return nullptr;
        max_session_cap = std::max(max_session_cap, sessions[static_cast<size_t>(r)]->Capacity());
    }
    if (any_sparse) {
        if (!buf_.qsa_tile_block_scores.valid() ||
            buf_.qsa_tile_block_scores.shape(0) < rows ||
            buf_.qsa_tile_block_scores.shape(1) < (max_session_cap / compress_ratio) ||
            !buf_.qsa_tile_active_blocks.valid() ||
            buf_.qsa_tile_active_blocks.shape(0) < rows ||
            buf_.qsa_tile_active_blocks.shape(1) < block_topk + 4) {
            return nullptr;
        }
    }

    int num_full = 0;
    int first_full_L = -1;
    int first_lin_L = -1;
    bool any_kv_stream = false;
    bool any_kv_int8 = false;
    bool any_tail_only = false;
    std::array<int, Qwen4ExpL0DecodePlan::kMaxLayers> full_layer_of{};
    full_layer_of.fill(-1);

    for (int L = l_begin; L < l_end; ++L) {
        const auto& layer = layers_[L];
        const auto& nested_meta = host_arena_.GetLayerNestedMetadata(L);
        if (!hc_l0_ready(layer.attn_hc, true) || !hc_l0_ready(layer.mlp_hc, true) ||
            !layer.router_w || !layer.shared_expert_gate_w ||
            !quant_l0_eligible(layer.shared_gate_up_proj) ||
            !quant_l0_eligible(layer.shared_down_proj) ||
            !nested_meta.valid || !nested_meta.gu_nested_quant_map_dev ||
            !nested_meta.dn_nested_quant_map_dev) {
            return nullptr;
        }
        if (layer.is_linear) {
            if (first_lin_L < 0) first_lin_L = L;
            if (!quant_l0_eligible(layer.linear_all_proj) ||
                !quant_l0_eligible(layer.linear_o_proj) ||
                !layer.linear_conv1d_weight || !layer.linear_norm_weight ||
                !layer.linear_A_log || !layer.linear_dt_bias ||
                !ops::supports_default_grouped_linear_delta_fastpath(
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.head_k_dim, layer.geom.head_v_dim,
                    layer.geom.kernel, layer.geom.conv_rows)) {
                return nullptr;
            }
        } else {
            if (num_full >= Qwen4ExpL0DecodePlan::kMaxFullLayers) return nullptr;
            if (!quant_l0_eligible(layer.qkv_proj) || !quant_l0_eligible(layer.o_proj) ||
                !layer.q_norm_weight || !layer.k_norm_weight ||
                !layer.index_k_weight.valid() || !layer.index_k_norm_weight) {
                return nullptr;
            }
            if (any_sparse && (!layer.index_qk_weight || !layer.index_q_norm_weight)) return nullptr;

            for (int r = 0; r < rows; ++r) {
                const auto& cache = sessions[static_cast<size_t>(r)]->layerCaches_[L];
                const bool is_i8 = (cache.k.dtype() == aila::DType::s8);
                const bool is_bf16 = (cache.k.dtype() == aila::DType::bf16);
                if ((!is_bf16 && !is_i8) || cache.v.dtype() != cache.k.dtype()) return nullptr;
                if (is_i8 && (!cache.k_scale.valid() || !cache.v_scale.valid())) return nullptr;
                if (!cache.indexer_k.valid() || !cache.indexer_compressed_k.valid()) return nullptr;
                if (cache.kv_stream_enabled) {
                    if (!cache.kv_stream_map.valid() || !buf_.qsa_resolved_blocks.valid() ||
                        buf_.qsa_resolved_blocks.shape(0) < rows ||
                        buf_.qsa_resolved_blocks.shape(1) < block_topk + 4) {
                        return nullptr;
                    }
                }
                if (first_full_L < 0 && r == 0) {
                    any_kv_stream = cache.kv_stream_enabled;
                    any_kv_int8 = is_i8;
                    any_tail_only = cache.indexer_k_tail_only;
                } else {
                    if (cache.kv_stream_enabled != any_kv_stream ||
                        is_i8 != any_kv_int8 ||
                        cache.indexer_k_tail_only != any_tail_only) {
                        return nullptr;
                    }
                }
            }
            if (first_full_L < 0) first_full_L = L;
            full_layer_of[L] = num_full++;
        }
    }

    auto& actx = ctx.aurex();
    if (!actx.ze_compute_queue() || !actx.ze_context() || !actx.ze_device()) return nullptr;

    if (is_first) {
        bool ple_l0_ok = ple_.is_initialized() &&
            ple_.embed_dim() == hidden_size_ &&
            ple_.hc_hidden_size() == 4 * hidden_size_ &&
            ple_.pinned_staging_embed_slot0() != nullptr &&
            ple_.dev_embed_slot0() != nullptr &&
            quant_l0_eligible(ple_.key_proj()) &&
            quant_l0_eligible(ple_.value_proj()) &&
            ple_.norm_key_weight().valid() &&
            ple_.norm_query_weight().valid() &&
            ple_.norm_conv_weight().valid() &&
            ple_.conv1d_weight_ptr() != nullptr;
        for (int r = 0; r < rows && ple_l0_ok; ++r) {
            const auto& s = *sessions[static_cast<size_t>(r)];
            if (!s.ple_state_.conv_state.valid() || s.ple_state_.conv_head_dev.valid()) {
                ple_l0_ok = false;
            }
        }
        if (!ple_l0_ok) return nullptr;
        ple_.ensure_l0_compute_capacity(ctx, rows);
    }

    auto plan = std::make_unique<Qwen4ExpL0DecodePlan>();
    plan->actx = &actx;
    plan->cross_session_batch = true;
    plan->rows = rows;
    plan->sparse_mask = sparse_mask;
    plan->sparse_phase = any_sparse;
    plan->runtime_gen = runtime_generation_;
    plan->topology_gen = topology_generation_;
    plan->num_full_layers = num_full;
    plan->num_resident_slots = adaptive_cache_.NumGpuSlots();
    plan->sdpa_split = 64;
    plan->lm_head_q8 = lmHeadQ8Enabled_;
    plan->lm_head_nf4 = lmHeadNf4Enabled_;
    static const bool s_head_argmax = aila::env::read_flag("AILA_Q4E_L0_HEAD_ARGMAX", true);
    plan->head_argmax_enabled = s_head_argmax && is_last;
    plan->ple_l0_enabled = is_first;
    plan->ple_workspace_gen = is_first ? ple_.workspace_generation() : 0;
    static const bool s_monolithic_flag = aila::env::read_flag("AILA_Q4E_L0_MONOLITHIC", true);
    plan->monolithic_enabled = s_monolithic_flag &&
        expert_executor_.cpu_overlap_enabled() &&
        expert_executor_.max_cpu_credits() >= cfg_.num_experts_per_tok &&
        rows * cfg_.num_experts_per_tok <= ops::cpu::kMaxExpertBatchTasks &&
        cold_split_num_ == 0 &&
        expert_executor_.CanExecuteArenaColdRows(rows);
    plan->kv_stream_enabled = any_kv_stream;
    plan->kv_int8 = any_kv_int8;
    plan->tail_only = any_tail_only;
    plan->resident_desc_gen = 0;
    plan->full_layer_of = full_layer_of;

    plan->hidden4_ptr = buf_.hidden4.data();
    plan->x_ptr = buf_.x.data();
    plan->y_ptr = buf_.y.data();
    plan->logits_ptr = buf_.logits.data();
    plan->moe_h_ptr = buf_.moe_h.data();
    plan->partials_ptr = buf_.decode_attn_partials.valid() ? buf_.decode_attn_partials.data() : nullptr;
    plan->x_host_ptr = expert_executor_.x_host_ptr();
    plan->cpu_out_host_ptr = expert_executor_.cpu_out_host_ptr();
    plan->verify_down_ptr = verify_down_.data();
    plan->slot_table_dev_ptr = adaptive_cache_.DeviceSlotTable();
    plan->qsa_scores_ptr = any_sparse ? buf_.qsa_tile_block_scores.data() : nullptr;
    plan->qsa_active_ptr = any_sparse ? buf_.qsa_tile_active_blocks.data() : nullptr;
    plan->qsa_resolved_ptr = any_kv_stream ? buf_.qsa_resolved_blocks.data() : nullptr;

    for (int r = 0; r < rows; ++r) {
        const auto& s = *sessions[static_cast<size_t>(r)];
        plan->batch_session_ids[static_cast<size_t>(r)] = s.session_instance_id();
        plan->batch_session_gens[static_cast<size_t>(r)] = s.buffer_generation();
        plan->batch_session_caps[static_cast<size_t>(r)] = s.Capacity();
        plan->batch_ple_conv_ptr[static_cast<size_t>(r)] = is_first ? s.ple_state_.conv_state.data() : nullptr;
        if (first_lin_L >= 0) {
            plan->batch_lin_ptr0[static_cast<size_t>(r)] = s.layerCaches_[first_lin_L].linear_state.data();
        }
        if (first_full_L >= 0) {
            const auto& c0 = s.layerCaches_[first_full_L];
            plan->batch_k_ptr0[static_cast<size_t>(r)] = c0.k.data();
            plan->batch_v_ptr0[static_cast<size_t>(r)] = c0.v.data();
            plan->batch_k_scale_ptr0[static_cast<size_t>(r)] = c0.k_scale.valid() ? c0.k_scale.data() : nullptr;
            plan->batch_v_scale_ptr0[static_cast<size_t>(r)] = c0.v_scale.valid() ? c0.v_scale.data() : nullptr;
            plan->batch_indexer_k_ptr0[static_cast<size_t>(r)] = c0.indexer_k.data();
            plan->batch_compressed_k_ptr0[static_cast<size_t>(r)] = c0.indexer_compressed_k.data();
            plan->batch_page_table_ptr0[static_cast<size_t>(r)] = any_kv_stream ? c0.kv_stream_map.page_table.data() : nullptr;
        }
    }

    plan->events = std::make_unique<aurex::EventPool>(actx, Qwen4ExpL0DecodePlan::kTotalEvents, true, false);

    const size_t ctrl_bytes = static_cast<size_t>(rows) * sizeof(aurex::GraphControl);
    const size_t conv_bytes = static_cast<size_t>(rows) * 48u * sizeof(int);
    const size_t resident_slots_bytes =
        static_cast<size_t>(plan->num_resident_slots) * sizeof(aurex::MoeNf4NestedSlotDesc);
    ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
    ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};

    auto alloc_dev = [&](size_t bytes, const char* what) -> void* {
        void* ptr = nullptr;
        l0_check(zeMemAllocDevice(actx.ze_context(), &mdesc, bytes, 64, actx.ze_device(), &ptr), what);
        return ptr;
    };
    auto alloc_host = [&](size_t bytes, const char* what) -> void* {
        void* ptr = nullptr;
        l0_check(zeMemAllocHost(actx.ze_context(), &hdesc, bytes, 64, &ptr), what);
        return ptr;
    };

    plan->d_ctrl = static_cast<aurex::GraphControl*>(alloc_dev(ctrl_bytes, "batch zeMemAllocDevice(d_ctrl)"));
    plan->d_conv_heads = static_cast<int*>(alloc_dev(conv_bytes, "batch zeMemAllocDevice(d_conv_heads)"));
    plan->d_ple_conv_head = static_cast<int*>(alloc_dev(64, "batch zeMemAllocDevice(d_ple_conv_head)"));
    plan->d_resident_slots = static_cast<aurex::MoeNf4NestedSlotDesc*>(
        alloc_dev(resident_slots_bytes, "batch zeMemAllocDevice(d_resident_slots)"));
    if (plan->head_argmax_enabled) {
        plan->d_argmax_scratch = static_cast<int32_t*>(
            alloc_dev(static_cast<size_t>(rows) * 320u * sizeof(int32_t), "batch zeMemAllocDevice(d_argmax_scratch)"));
        plan->d_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
            alloc_dev(static_cast<size_t>(rows) * sizeof(aurex::ArgmaxMarginResult), "batch zeMemAllocDevice(d_argmax_out)"));
        plan->h_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
            alloc_host(static_cast<size_t>(rows) * sizeof(aurex::ArgmaxMarginResult), "batch zeMemAllocHost(h_argmax_out)"));
    }
    plan->h_ctrl = static_cast<aurex::GraphControl*>(alloc_host(ctrl_bytes, "batch zeMemAllocHost(h_ctrl)"));
    plan->h_conv_heads = static_cast<int*>(alloc_host(conv_bytes, "batch zeMemAllocHost(h_conv_heads)"));
    plan->h_ple_conv_head = static_cast<int*>(alloc_host(64, "batch zeMemAllocHost(h_ple_conv_head)"));
    plan->h_resident_slots = static_cast<aurex::MoeNf4NestedSlotDesc*>(
        alloc_host(resident_slots_bytes, "batch zeMemAllocHost(h_resident_slots)"));

    const size_t per_row_sdpa_partials =
        static_cast<size_t>(full_q_heads_) * static_cast<size_t>(plan->sdpa_split) * 272u;
    const size_t need_sdpa_partials = static_cast<size_t>(rows) * per_row_sdpa_partials;
    float* sdpa_partials_ptr = nullptr;
    if (buf_.decode_attn_partials.valid() &&
        buf_.decode_attn_partials.dtype() == aila::DType::f32 &&
        buf_.decode_attn_partials.numel() >= static_cast<int64_t>(need_sdpa_partials)) {
        sdpa_partials_ptr = buf_.decode_attn_partials.data_as<float>();
    } else {
        plan->d_sdpa_partials = static_cast<float*>(
            alloc_dev(need_sdpa_partials * sizeof(float), "batch zeMemAllocDevice(d_sdpa_partials)"));
        sdpa_partials_ptr = plan->d_sdpa_partials;
    }

    size_t kv_segs_bytes = 0;
    if (any_kv_stream && num_full > 0) {
        const size_t total_kv_entries = static_cast<size_t>(rows) * static_cast<size_t>(num_full);
        kv_segs_bytes = total_kv_entries * sizeof(aurex::KvStreamWriteDesc);
        const size_t kv_maps_bytes = total_kv_entries * sizeof(aurex::QsaKvStreamMapDesc);
        plan->d_kv_segs = static_cast<aurex::KvStreamWriteDesc*>(
            alloc_dev(kv_segs_bytes, "batch zeMemAllocDevice(d_kv_segs)"));
        plan->h_kv_segs = static_cast<aurex::KvStreamWriteDesc*>(
            alloc_host(kv_segs_bytes, "batch zeMemAllocHost(h_kv_segs)"));
        plan->d_kv_maps = static_cast<aurex::QsaKvStreamMapDesc*>(
            alloc_dev(kv_maps_bytes, "batch zeMemAllocDevice(d_kv_maps)"));

        std::vector<aurex::QsaKvStreamMapDesc> h_maps(total_kv_entries);
        for (int r = 0; r < rows; ++r) {
            auto& s = *sessions[static_cast<size_t>(r)];
            for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
                const int fidx = full_layer_of[L];
                if (fidx < 0) continue;
                auto& m = s.layerCaches_[L].kv_stream_map;
                auto& d = h_maps[static_cast<size_t>(r * num_full + fidx)];
                d.page_table = m.page_table.data_as<int32_t>();
                d.slot_block = m.slot_block.data_as<int32_t>();
                d.slot_stamp = m.slot_stamp.data_as<int32_t>();
                d.slot_ref = m.slot_ref.data_as<int32_t>();
                d.miss_block = m.miss_block.data_as<int32_t>();
                d.miss_slot = m.miss_slot.data_as<int32_t>();
                d.ctl = m.ctl.data_as<int32_t>();
                d.n_blocks = m.n_blocks;
                d.n_slots = m.n_slots;
            }
        }
        ctx.memcpy_h2d(plan->d_kv_maps, h_maps.data(), kv_maps_bytes);
    }

    // 0. sync_slots_cl
    {
        ze_command_list_handle_t cl = create_regular_cl(actx);
        plan->sync_slots_cl = cl;
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->d_resident_slots, plan->h_resident_slots, resident_slots_bytes,
                     nullptr, 0, nullptr),
                 "batch sync_slots_cl copy");
        l0_barrier(cl);
        l0_check(zeCommandListClose(cl), "batch close sync_slots_cl");
    }

    // 1. embed upload body
    auto append_embed_body = [&](ze_command_list_handle_t cl) {
        if (is_first) {
            const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
            bf16* hidden4_dst = buf_.hidden4.data_as<bf16>();
            for (int r = 0; r < rows; ++r) {
                const uint8_t* src_row = embed_host_rows_ + static_cast<size_t>(r) * row_bytes;
                bf16* dst_row = hidden4_dst + static_cast<size_t>(r) * 4u * hidden_size_;
                for (int s = 0; s < 4; ++s) {
                    l0_check(zeCommandListAppendMemoryCopy(
                                 cl, dst_row + static_cast<size_t>(s) * hidden_size_,
                                 src_row, row_bytes, nullptr, 0, nullptr),
                             "batch embed copy hidden4");
                }
            }
        }
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->d_ctrl, plan->h_ctrl, ctrl_bytes, nullptr, 0, nullptr),
                 "batch embed copy d_ctrl");
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->d_conv_heads, plan->h_conv_heads, conv_bytes, nullptr, 0, nullptr),
                 "batch embed copy d_conv_heads");
        if (plan->ple_l0_enabled) {
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan->d_ple_conv_head, plan->h_ple_conv_head,
                         static_cast<size_t>(rows) * sizeof(int), nullptr, 0, nullptr),
                     "batch embed copy d_ple_conv_head");
        }
        if (any_kv_stream && kv_segs_bytes > 0) {
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan->d_kv_segs, plan->h_kv_segs, kv_segs_bytes, nullptr, 0, nullptr),
                     "batch embed copy d_kv_segs");
        }
        l0_barrier(cl);
    };

    if (!plan->monolithic_enabled) {
        ze_command_list_handle_t cl = create_regular_cl(actx);
        plan->embed_cl = cl;
        append_embed_body(cl);
        l0_check(zeCommandListClose(cl), "batch close embed_cl");
    }

    // 1b. Cross-session PLE body: batched projections/norms + independent per-session conv1d (no inter-row barriers!)
    auto append_ple_body = [&](ze_command_list_handle_t pcl) {
        const size_t ple_embed_bytes = static_cast<size_t>(rows) * static_cast<size_t>(ple_.embed_dim()) * sizeof(bf16);
        l0_check(zeCommandListAppendMemoryCopy(
                     pcl, ple_.dev_embed_slot0(), ple_.pinned_staging_embed_slot0(),
                     ple_embed_bytes, nullptr, 0, nullptr),
                 "batch ple copy dev_embed");
        aurex::l0::append_hc_inject_add_bf16_l0(
            actx, pcl,
            buf_.hidden4.data_as<bf16>(), buf_.y.data_as<bf16>(),
            buf_.hc_inject_f32.data_as<float>(), aurex::DType::F32,
            rows, hidden_size_, 4);
        l0_barrier(pcl);
        append_quant_gemv_l0(actx, pcl, ple_.key_proj(), ple_.dev_embed_slot0(), ple_.key_buf_ptr(), rows);
        append_quant_gemv_l0(actx, pcl, ple_.value_proj(), ple_.dev_embed_slot0(), ple_.value_buf_ptr(), rows);
        aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(
            actx, pcl,
            buf_.hidden4.data_as<bf16>(), nullptr, nullptr,
            ple_.norm_query_weight().data_as<float>(), ple_.query_normed_ptr(),
            ple_.eps(), rows, 4, hidden_size_, true);
        l0_barrier(pcl);
        aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(
            actx, pcl,
            ple_.key_buf_ptr(), nullptr, nullptr,
            ple_.norm_key_weight().data_as<float>(), ple_.key_normed_ptr(),
            ple_.eps(), rows, 4, hidden_size_, true);
        l0_barrier(pcl);
        aurex::l0::append_ple_gate_value_bf16_l0(
            actx, pcl,
            ple_.key_normed_ptr(), ple_.query_normed_ptr(), ple_.value_buf_ptr(),
            ple_.gv_buf_ptr(), rows, 4, hidden_size_);
        l0_barrier(pcl);
        aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(
            actx, pcl,
            ple_.gv_buf_ptr(), nullptr, nullptr,
            ple_.norm_conv_weight().data_as<float>(), ple_.gv_normed_ptr(),
            ple_.eps(), rows, 4, hidden_size_, true);
        l0_barrier(pcl);
        const size_t hc_ch = static_cast<size_t>(4 * hidden_size_);
        for (int r = 0; r < rows; ++r) {
            aurex::l0::append_ple_dilated_conv_silu_add_bf16_l0(
                actx, pcl,
                ple_.gv_normed_ptr() + static_cast<size_t>(r) * hc_ch,
                ple_.gv_buf_ptr() + static_cast<size_t>(r) * hc_ch,
                sessions[static_cast<size_t>(r)]->ple_state_.conv_state.data_as<float>(),
                0, &plan->d_ple_conv_head[r], ple_.conv1d_weight_ptr(),
                nullptr, buf_.hidden4.data_as<bf16>() + static_cast<size_t>(r) * hc_ch,
                /*rows=*/1, 4 * hidden_size_);
        }
        l0_barrier(pcl);
    };

    if (plan->ple_l0_enabled && !plan->monolithic_enabled) {
        ze_command_list_handle_t pcl = create_regular_cl(actx);
        plan->ple_cl = pcl;
        append_ple_body(pcl);
        l0_check(zeCommandListClose(pcl), "batch close ple_cl");
    }

    const int top_k = cfg_.num_experts_per_tok;
    const int intermediate = cfg_.moe_intermediate_size;
    const int k_dim = cfg_.indexer_kv_heads * cfg_.indexer_head_dim;
    const int idx_q_dim = cfg_.indexer_n_heads * cfg_.indexer_head_dim;
    const int idx_qk_dim = idx_q_dim + k_dim;
    const int ab_stride = block_topk + 4;
    const int score_stride = any_sparse ? static_cast<int>(buf_.qsa_tile_block_scores.shape(1)) : 0;
    const float full_sdpa_scale = 1.0f / std::sqrt(static_cast<float>(full_head_dim_));
    bf16* x_host_dst = expert_executor_.cpu_overlap_enabled() ? expert_executor_.x_host_ptr() : nullptr;

    auto* down_base = verify_down_.data_as<float>();
    const float* cpu_out_host = expert_executor_.cpu_overlap_enabled()
        ? expert_executor_.cpu_out_host_ptr() : nullptr;
    auto* sh_out_base = buf_.shared_out_buf.data_as<bf16>();
    auto* sh_gate_base = buf_.shared_gate_buf.data_as<bf16>();
    auto* y_base = buf_.y.data_as<bf16>();

    auto record_post_attn = [&](ze_command_list_handle_t cl, int L) {
        const auto& layer = layers_[L];
        const auto& nested_meta = host_arena_.GetLayerNestedMetadata(L);
        const int32_t* layer_slot_map =
            adaptive_cache_.DeviceSlotTable() + static_cast<size_t>(L) * cfg_.num_experts;

        append_hc_l0(actx, cl, layer.mlp_hc, buf_,
                     buf_.y.data_as<bf16>(), buf_.hc_inject_f32.data_as<float>(),
                     /*with_inject=*/true, cfg_.rms_norm_eps, hidden_size_, cfg_.hc_lowrank, rows);
        l0_barrier(cl);
        aurex::l0::append_moe_front_fused_bf16_l0(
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
            aurex::l0::append_router_softmax_topk512_bf16_l0(
                actx, cl,
                buf_.router_scores.data_as<bf16>(),
                router_host_ids_, router_host_weights_,
                rows, top_k, true);
        } else {
            aurex::l0::append_router_softmax_topk256_bf16_l0(
                actx, cl,
                buf_.router_scores.data_as<bf16>(),
                router_host_ids_, router_host_weights_,
                rows, top_k, true);
        }
        l0_barrier(cl, plan->ev_route(L));

        append_quant_gate_up_swiglu_l0(
            actx, cl, layer.shared_gate_up_proj,
            buf_.x.data(), buf_.shared_inter_buf.data(),
            cfg_.shared_expert_intermediate_size, rows);
        aurex::l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
            actx, cl,
            plan->d_resident_slots, layer_slot_map, router_host_ids_,
            nested_meta.gu_nested_quant_map_dev,
            buf_.x.data_as<bf16>(), buf_.moe_h.data_as<bf16>(),
            rows, top_k, hidden_size_, intermediate);
        l0_barrier(cl);

        append_quant_gemv_l0(
            actx, cl, layer.shared_down_proj,
            buf_.shared_inter_buf.data(), buf_.shared_out_buf.data(), rows);
        aurex::l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
            actx, cl,
            plan->d_resident_slots, layer_slot_map, router_host_ids_,
            nested_meta.dn_nested_quant_map_dev,
            buf_.moe_h.data_as<bf16>(), down_base,
            rows, top_k, intermediate, hidden_size_);
        l0_barrier(cl);
    };

    ze_command_list_handle_t full_cl = nullptr;
    if (plan->monolithic_enabled) {
        full_cl = create_regular_cl(actx);
        plan->full_cl = full_cl;
        append_embed_body(full_cl);
    }

    for (int L = l_begin; L < l_end; ++L) {
        auto& layer = layers_[L];
        const bool has_pending_mlp = (L > l_begin && L != 1);
        const bf16* pending_y = has_pending_mlp ? buf_.y.data_as<bf16>() : nullptr;
        const float* pending_inj = has_pending_mlp ? buf_.hc_inject_f32.data_as<float>() : nullptr;

        ze_command_list_handle_t cl = plan->monolithic_enabled ? full_cl : create_regular_cl(actx);
        if (!plan->monolithic_enabled) plan->layer_cl[L] = cl;
        append_hc_l0(actx, cl, layer.attn_hc, buf_,
                     pending_y, pending_inj,
                     /*with_inject=*/true, cfg_.rms_norm_eps, hidden_size_, cfg_.hc_lowrank, rows);
        l0_barrier(cl);

        if (layer.is_linear) {
            append_quant_gemv_l0(actx, cl, layer.linear_all_proj, buf_.x.data(), buf_.linear_all.data(), rows);
            l0_barrier(cl);
            const int gdn_v_dim = layer.geom.v_heads * layer.geom.head_v_dim;
            // All B sessions have independent GDN states: launch concurrently with ZERO inter-row barriers!
            for (int r = 0; r < rows; ++r) {
                auto& r_cache = sessions[static_cast<size_t>(r)]->layerCaches_[L];
                aurex::l0::append_gdn_decode_esimd_bf16_l0(
                    actx, cl,
                    buf_.linear_all.data_as<bf16>() + static_cast<size_t>(r) * linear_all_dim_,
                    layer.linear_conv1d_weight->data_as<bf16>(),
                    layer.linear_norm_weight->data_as<float>(),
                    layer.linear_A_log->data_as<float>(),
                    layer.linear_dt_bias->data_as<bf16>(),
                    r_cache.linear_state.data_as<float>(),
                    r_cache.linear_conv_state.data_as<float>(),
                    buf_.attn_out.data_as<bf16>() + static_cast<size_t>(r) * gdn_v_dim,
                    0, &plan->d_conv_heads[r * 48 + L],
                    layer.geom.q_heads, layer.geom.v_heads,
                    layer.geom.eps, layer.geom.scale,
                    /*sigmoid_gate=*/true, /*commit_history=*/false);
            }
            l0_barrier(cl);
            // Overlap conv-history commit for all B sessions with batched linear_o_proj!
            for (int r = 0; r < rows; ++r) {
                auto& r_cache = sessions[static_cast<size_t>(r)]->layerCaches_[L];
                aurex::l0::append_gdn_commit_conv_history_esimd_l0(
                    actx, cl,
                    buf_.linear_all.data_as<bf16>() + static_cast<size_t>(r) * linear_all_dim_,
                    r_cache.linear_conv_state.data_as<float>(),
                    0, &plan->d_conv_heads[r * 48 + L],
                    layer.geom.q_heads, layer.geom.v_heads, /*steps=*/1);
            }
            append_quant_gemv_l0(actx, cl, layer.linear_o_proj, buf_.attn_out.data(), buf_.y.data(), rows);
        } else {
            const int fidx = plan->full_layer_of[L];
            const aurex::DType kv_dtype = any_kv_int8 ? aurex::DType::I8 : aurex::DType::BF16;
            const auto x_v = aurex::TensorView::make_2d(buf_.x.data(), rows, hidden_size_, aurex::DType::BF16);
            if (!any_sparse) {
                const auto w_idxk = aurex::TensorView::make_2d(
                    const_cast<void*>(layer.index_k_weight.data()), k_dim, hidden_size_, aurex::DType::BF16);
                const auto idxk_out_v = aurex::TensorView::make_2d(
                    buf_.indexer_qk.data(), rows, k_dim, aurex::DType::BF16);
                aurex::l0::append_gemv_bf16_l0(actx, cl, w_idxk, x_v, idxk_out_v);
            } else {
                const auto w_idxqk = aurex::TensorView::make_2d(
                    const_cast<void*>(layer.index_qk_weight->data()), idx_qk_dim, hidden_size_, aurex::DType::BF16);
                const auto idxqk_out_v = aurex::TensorView::make_2d(
                    buf_.indexer_qk.data(), rows, idx_qk_dim, aurex::DType::BF16);
                aurex::l0::append_gemv_bf16_l0(actx, cl, w_idxqk, x_v, idxqk_out_v);
            }
            append_quant_gemv_l0(actx, cl, layer.qkv_proj, buf_.x.data(), buf_.full_qkv.data(), rows);
            l0_barrier(cl);

            // Per-session QSA indexer prepare + Q/K RoPE & KV write (ZERO inter-row barriers!)
            const int idx_row_stride = any_sparse ? idx_qk_dim : k_dim;
            for (int r = 0; r < rows; ++r) {
                auto& r_cache = sessions[static_cast<size_t>(r)]->layerCaches_[L];
                const int r_kv_stride = static_cast<int>(r_cache.k.shape(1));
                float* rk_sc = any_kv_int8 ? r_cache.k_scale.data_as<float>() : nullptr;
                float* rv_sc = any_kv_int8 ? r_cache.v_scale.data_as<float>() : nullptr;
                const aurex::KvStreamWriteDesc* r_seg_ptr =
                    any_kv_stream ? &plan->d_kv_segs[r * num_full + fidx] : nullptr;

                aurex::l0::append_qsa_prepare_q_compress_k_ctrl_l0(
                    actx, cl,
                    buf_.indexer_qk.data_as<bf16>() + static_cast<size_t>(r) * idx_row_stride,
                    any_sparse ? layer.index_q_norm_weight->data_as<bf16>() : nullptr,
                    layer.index_k_norm_weight->data_as<bf16>(),
                    r_cache.indexer_k.data_as<bf16>(),
                    r_cache.indexer_compressed_k.data_as<bf16>(),
                    any_sparse ? (buf_.indexer_q.data_as<bf16>() + static_cast<size_t>(r) * idx_q_dim) : nullptr,
                    &plan->d_ctrl[r], /*rows=*/1, cfg_.rope.rope_theta, r_cache.indexer_k_tail_only);
                aurex::l0::append_decode_prepare_qgkv_partial_ext_ctrl_l0(
                    actx, cl,
                    buf_.full_qkv.data_as<bf16>() + static_cast<size_t>(r) * full_fused_qkv_dim_,
                    layer.q_norm_weight->data_as<bf16>(),
                    layer.k_norm_weight->data_as<bf16>(),
                    buf_.q.data_as<bf16>() + static_cast<size_t>(r) * full_q_dim_,
                    buf_.z.data_as<bf16>() + static_cast<size_t>(r) * full_q_dim_,
                    r_cache.k.data(), r_cache.v.data(), kv_dtype,
                    rk_sc, rv_sc, r_seg_ptr,
                    &plan->d_ctrl[r],
                    /*rows=*/1, full_q_heads_, full_kv_heads_, full_head_dim_,
                    /*rotary_dim=*/64, r_kv_stride, cfg_.rope.rope_theta, cfg_.rms_norm_eps);
            }
            l0_barrier(cl);

            if (any_sparse) {
                // append_qsa_score_and_select_blocks_ctrl_l0 reuses actx.scratch_buffer()
                // for wg_hist and has no trailing barrier, so serialize per active row to
                // prevent row r+1 scoring from overwriting wg_hist while row r selects top-k.
                for (int r = 0; r < rows; ++r) {
                    if ((sparse_mask & (1u << r)) == 0) continue;
                    auto& r_cache = sessions[static_cast<size_t>(r)]->layerCaches_[L];
                    aurex::l0::append_qsa_score_and_select_blocks_ctrl_l0(
                        actx, cl,
                        buf_.indexer_q.data_as<bf16>() + static_cast<size_t>(r) * idx_q_dim,
                        r_cache.indexer_compressed_k.data_as<bf16>(),
                        buf_.qsa_tile_block_scores.data_as<float>() + static_cast<size_t>(r) * score_stride,
                        buf_.qsa_tile_active_blocks.data_as<int32_t>() + static_cast<size_t>(r) * ab_stride,
                        &plan->d_ctrl[r], /*rows=*/1, score_stride, block_topk);
                    l0_barrier(cl);
                }
            }

            if (any_kv_stream) {
                for (int r = 0; r < rows; ++r) {
                    const bool r_sparse = (sparse_mask & (1u << r)) != 0;
                    auto& r_cache = sessions[static_cast<size_t>(r)]->layerCaches_[L];
                    const int r_kv_stride = static_cast<int>(r_cache.k.shape(1));
                    float* rk_sc = any_kv_int8 ? r_cache.k_scale.data_as<float>() : nullptr;
                    float* rv_sc = any_kv_int8 ? r_cache.v_scale.data_as<float>() : nullptr;
                    aurex::l0::append_qsa_kv_stream_resolve_ctrl_l0(
                        actx, cl,
                        &plan->d_kv_maps[r * num_full + fidx],
                        &plan->d_kv_segs[r * num_full + fidx],
                        r_cache.k.data(), r_cache.v.data(), kv_dtype,
                        rk_sc, rv_sc,
                        r_sparse ? (buf_.qsa_tile_active_blocks.data_as<int32_t>() + static_cast<size_t>(r) * ab_stride) : nullptr,
                        buf_.qsa_resolved_blocks.data_as<int32_t>() + static_cast<size_t>(r) * ab_stride,
                        &plan->d_ctrl[r],
                        /*rows=*/1, full_kv_heads_, r_kv_stride, full_head_dim_, block_topk);
                }
                l0_barrier(cl);
            }

            // Per-session SDPA (independent KV caches & partial buffers: ZERO inter-row barriers!)
            for (int r = 0; r < rows; ++r) {
                const bool r_sparse = (sparse_mask & (1u << r)) != 0;
                auto& r_cache = sessions[static_cast<size_t>(r)]->layerCaches_[L];
                const int r_kv_stride = static_cast<int>(r_cache.k.shape(1));
                float* rk_sc = any_kv_int8 ? r_cache.k_scale.data_as<float>() : nullptr;
                float* rv_sc = any_kv_int8 ? r_cache.v_scale.data_as<float>() : nullptr;
                const int* r_sdpa_ab = any_kv_stream
                    ? (buf_.qsa_resolved_blocks.data_as<int32_t>() + static_cast<size_t>(r) * ab_stride)
                    : (r_sparse ? (buf_.qsa_tile_active_blocks.data_as<int32_t>() + static_cast<size_t>(r) * ab_stride) : nullptr);
                const int r_sdpa_ab_stride = (r_sdpa_ab != nullptr) ? ab_stride : 0;
                aurex::l0::append_sdpa_decode_qsa_d256_ctrl_l0(
                    actx, cl,
                    buf_.q.data_as<bf16>() + static_cast<size_t>(r) * full_q_dim_,
                    r_cache.k.data(), r_cache.v.data(), kv_dtype,
                    rk_sc, rv_sc,
                    buf_.z.data_as<bf16>() + static_cast<size_t>(r) * full_q_dim_,
                    buf_.attn_out.data_as<bf16>() + static_cast<size_t>(r) * full_q_dim_,
                    sdpa_partials_ptr + static_cast<size_t>(r) * per_row_sdpa_partials,
                    &plan->d_ctrl[r],
                    /*rows=*/1, full_q_heads_, full_kv_heads_, r_kv_stride, plan->sdpa_split,
                    block_topk, r_sdpa_ab, r_sdpa_ab_stride, full_sdpa_scale);
            }
            l0_barrier(cl);
            append_quant_gemv_l0(actx, cl, layer.o_proj, buf_.attn_out.data(), buf_.y.data(), rows);
        }
        l0_barrier(cl);
        record_post_attn(cl, L);

        if (plan->monolithic_enabled) {
            ze_event_handle_t ev_cpu = plan->ev_cpu_done(L);
            l0_check(zeCommandListAppendWaitOnEvents(full_cl, 1, &ev_cpu), "batch WaitOnEvents(ev_cpu_done)");
            for (int r = 0; r < rows; ++r) {
                const int* r2r_ptr = esimd_moe_r2r_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                const float* w_ptr = esimd_moe_weights_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                aurex::l0::append_moe_ordered_accumulate_bf16_l0(
                    actx, full_cl,
                    down_base + static_cast<size_t>(r) * top_k * hidden_size_,
                    cpu_out_host, r2r_ptr, w_ptr,
                    sh_out_base + static_cast<size_t>(r) * hidden_size_,
                    sh_gate_base + r,
                    y_base + static_cast<size_t>(r) * hidden_size_,
                    top_k, hidden_size_);
            }
            l0_barrier(full_cl);
            if (L == 0) {
                append_ple_body(full_cl);
            }
        } else {
            l0_check(zeCommandListClose(cl), "batch close layer_cl");
            {
                ze_command_list_handle_t acl = create_regular_cl(actx);
                plan->acc_cl[L] = acl;
                for (int r = 0; r < rows; ++r) {
                    const int* r2r_ptr = esimd_moe_r2r_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                    const float* w_ptr = esimd_moe_weights_host_ + static_cast<size_t>(L * 4 + r) * 16u;
                    aurex::l0::append_moe_ordered_accumulate_bf16_l0(
                        actx, acl,
                        down_base + static_cast<size_t>(r) * top_k * hidden_size_,
                        cpu_out_host, r2r_ptr, w_ptr,
                        sh_out_base + static_cast<size_t>(r) * hidden_size_,
                        sh_gate_base + r,
                        y_base + static_cast<size_t>(r) * hidden_size_,
                        top_k, hidden_size_);
                }
                l0_barrier(acl);
                l0_check(zeCommandListClose(acl), "batch close acc_cl");
            }
            {
                ze_command_list_handle_t dcl = create_regular_cl(actx);
                plan->dyn_hot_cl[L] = dcl;
                l0_check(zeCommandListClose(dcl), "batch close dyn_hot_cl");
            }
        }
    }

    // Tail head_cl (or inline end of full_cl)
    {
        ze_command_list_handle_t cl = plan->monolithic_enabled ? full_cl : create_regular_cl(actx);
        if (!plan->monolithic_enabled) plan->head_cl = cl;
        if (!is_last) {
            if (l_end > 1) {
                aurex::l0::append_hc_inject_add_bf16_l0(
                    actx, cl,
                    buf_.hidden4.data_as<bf16>(), buf_.y.data_as<bf16>(),
                    buf_.hc_inject_f32.data(), aurex::DType::F32,
                    rows, hidden_size_, 4);
            }
        } else {
        append_hc_l0(actx, cl, mixer_, buf_,
                     buf_.y.data_as<bf16>(), buf_.hc_inject_f32.data_as<float>(),
                     /*with_inject=*/false, cfg_.rms_norm_eps, hidden_size_, cfg_.hc_lowrank, rows, !raw_hf_norms_);
        l0_barrier(cl);
        if (lmHeadMlxEnabled_) {
            append_mlx_gemv_l0(actx, cl, lm_head_mlx_, buf_.x.data(), buf_.logits.data(), rows);
        } else if (lmHeadNf4Enabled_) {
            const auto w_v = aurex::TensorView::make_2d(
                lm_head_nf4_weight_.data(), cfg_.vocab_size, hidden_size_ / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(
                lm_head_nf4_absmax_.data(), cfg_.vocab_size, hidden_size_ / 64,
                lm_head_nf4_absmax_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_2d(buf_.x.data(), rows, hidden_size_, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(buf_.logits.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
            aurex::l0::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64, nullptr);
        } else {
            const auto w_v = aurex::TensorView::make_2d(
                lm_head_q8_weight_.data(), cfg_.vocab_size, hidden_size_, aurex::DType::I8);
            const auto s_v = aurex::TensorView::make_2d(
                lm_head_q8_scale_.data(), cfg_.vocab_size, hidden_size_ / 64,
                lm_head_q8_scale_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_2d(buf_.x.data(), rows, hidden_size_, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(buf_.logits.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
            aurex::l0::append_gemv_w8a16_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64);
        }
        if (plan->head_argmax_enabled) {
            l0_barrier(cl);
            aurex::l0::append_argmax_margin_rows_bf16_l0(
                actx, cl,
                buf_.logits.data_as<bf16>(),
                plan->d_argmax_scratch,
                plan->d_argmax_out,
                plan->h_argmax_out,
                rows, cfg_.vocab_size);
        }
        } // end is_last
        l0_barrier(cl, plan->ev_head_done());
        l0_check(zeCommandListClose(cl), "batch close head");
    }

    plan->compiled = true;
    const bool dbg_mono = plan->monolithic_enabled;
    AILA_LOG_DEBUG("[Q4E L0BatchDecode] compiled %d-layer cross-session rows=%d native L0 plan "
                   "(monolithic=%d, sparse_mask=0x%x, kv_stream=%d, kv_i8=%d)",
                   cfg_.num_hidden_layers, rows, dbg_mono ? 1 : 0, sparse_mask,
                   any_kv_stream ? 1 : 0, any_kv_int8 ? 1 : 0);
    return plan;
}

bool Qwen4ExpBnb4Backend::TryForwardL0BatchDecode(
    Context& ctx, const std::vector<Session*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds) {
    const int count = static_cast<int>(sessions.size());
    if (count < 2 || count > 4) return false;
    static const bool s_l0_decode = aila::env::read_flag("AILA_Q4E_L0_DECODE", true);
    static const bool s_l0_batch_decode = aila::env::read_flag("AILA_Q4E_L0_BATCH_DECODE", true);
    if (!s_l0_decode || !s_l0_batch_decode) return false;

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
        decodeHcReferenceForTest_ || gpuNf4Q8ReferenceForTest_ ||
        component_profile_active_for_test_ || resident_probe_ != nullptr ||
        !adaptive_cache_.IsAllocated() || host_arena_.NumLayers() <= 0 ||
        (stage_cfg_.is_last_stage() && !lmHeadQ8Enabled_ && !lmHeadNf4Enabled_ && !lmHeadMlxEnabled_) ||
        (stage_cfg_.is_first_stage() && (is_mlx_ ? !embed_mlx_host_.valid() : !embed_host_.valid()))) {
        return false;
    }
    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    const bool is_first = stage_cfg_.is_first_stage();
    const bool is_last = stage_cfg_.is_last_stage();

    for (int r = 0; r < count; ++r) {
        const auto* s = sessions[static_cast<size_t>(r)];
        if (!s || s->HasVisionOrMrope() || s->graph_gdn_state_enabled_ ||
            s->currentLength_ + 1 > s->Capacity()) {
            return false;
        }
    }

    ensure_runtime_buffers(ctx, count);
    if (!verify_down_.valid() || !buf_.logits.valid() || buf_.logits.shape(0) < count) {
        PrepareDecodeVerification(ctx);
    }
    if (expert_executor_.cpu_overlap_enabled() &&
        (!expert_executor_.CanExecuteArenaColdRows(count) || !expert_executor_.cpu_out_host_ptr())) {
        return false;
    }

    const int compress_ratio = cfg_.indexer_compress_ratio > 0 ? cfg_.indexer_compress_ratio : 4;
    const int block_topk = (cfg_.indexer_budget > 0 ? cfg_.indexer_budget : 2048) / compress_ratio;
    uint32_t sparse_mask = 0;
    for (int r = 0; r < count; ++r) {
        const int next_len = sessions[static_cast<size_t>(r)]->currentLength_ + 1;
        if ((next_len / compress_ratio) > block_topk) {
            sparse_mask |= (1u << r);
        }
    }
    const bool any_sparse = (sparse_mask != 0);

    int first_full_L = -1;
    int first_lin_L = -1;
    for (int L = l_begin; L < l_end; ++L) {
        if (layers_[L].is_linear) {
            if (first_lin_L < 0) first_lin_L = L;
        } else {
            if (first_full_L < 0) first_full_L = L;
        }
    }
    const auto* c0 = (first_full_L >= 0) ? &sessions[0]->layerCaches_[first_full_L] : nullptr;
    const bool cur_kv_stream = c0 ? c0->kv_stream_enabled : false;
    const bool cur_kv_i8 = c0 ? (c0->k.dtype() == aila::DType::s8) : false;
    const bool cur_tail_only = c0 ? c0->indexer_k_tail_only : false;

    const void* expected_partials = buf_.decode_attn_partials.valid() ? buf_.decode_attn_partials.data() : nullptr;
    const void* expected_qsa_scores = (any_sparse && buf_.qsa_tile_block_scores.valid())
        ? buf_.qsa_tile_block_scores.data() : nullptr;
    const void* expected_qsa_active = (any_sparse && buf_.qsa_tile_active_blocks.valid())
        ? buf_.qsa_tile_active_blocks.data() : nullptr;
    const void* expected_qsa_resolved = (cur_kv_stream && buf_.qsa_resolved_blocks.valid())
        ? buf_.qsa_resolved_blocks.data() : nullptr;

    // Build canonical BatchIdentityKey via BatchSlotManager + runtime fingerprint.
    std::array<aila::memory::BatchSlotHandle, aila::memory::kMaxBatchDecodeRows> handles{};
    for (int r = 0; r < count; ++r) {
        auto& s = *sessions[static_cast<size_t>(r)];
        SyncSessionSlot(s);
        handles[static_cast<size_t>(r)] = s.slot_handle_;
    }
    uint64_t rt_hash = runtime_generation_ ^ (topology_generation_ * 0x9e3779b97f4a7c15ULL);
    rt_hash ^= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buf_.hidden4.data())) * 0xbf58476d1ce4e5b9ULL;
    rt_hash ^= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buf_.logits.data())) * 0x94d049bb133111ebULL;
    rt_hash ^= static_cast<uint64_t>(adaptive_cache_.NumGpuSlots()) << 40;
    if (cur_kv_stream) rt_hash ^= 0x101ULL;
    if (cur_kv_i8) rt_hash ^= 0x202ULL;
    if (cur_tail_only) rt_hash ^= 0x404ULL;

    const auto prepared = slot_manager_->PrepareBatch(handles.data(), static_cast<size_t>(count), rt_hash);
    aila::memory::BatchIdentityKey cacheKey = prepared.identity_key;
    cacheKey.sparse_mask = sparse_mask;

    auto plan_matches = [&](const Qwen4ExpL0DecodePlan* p) -> bool {
        if (!p || !p->compiled || !p->cross_session_batch ||
            p->rows != count || p->sparse_mask != sparse_mask ||
            p->kv_stream_enabled != cur_kv_stream || p->kv_int8 != cur_kv_i8 ||
            p->tail_only != cur_tail_only ||
            p->runtime_gen != runtime_generation_ || p->topology_gen != topology_generation_ ||
            p->lm_head_q8 != lmHeadQ8Enabled_ || p->lm_head_nf4 != lmHeadNf4Enabled_ ||
            (is_first && p->ple_workspace_gen != ple_.workspace_generation()) ||
            p->num_resident_slots != adaptive_cache_.NumGpuSlots() ||
            p->slot_table_dev_ptr != adaptive_cache_.DeviceSlotTable() ||
            p->hidden4_ptr != buf_.hidden4.data() ||
            p->x_ptr != buf_.x.data() || p->y_ptr != buf_.y.data() ||
            p->logits_ptr != buf_.logits.data() || p->moe_h_ptr != buf_.moe_h.data() ||
            p->partials_ptr != expected_partials ||
            p->x_host_ptr != expert_executor_.x_host_ptr() ||
            p->cpu_out_host_ptr != expert_executor_.cpu_out_host_ptr() ||
            p->verify_down_ptr != verify_down_.data() ||
            p->qsa_scores_ptr != expected_qsa_scores ||
            p->qsa_active_ptr != expected_qsa_active ||
            p->qsa_resolved_ptr != expected_qsa_resolved) {
            return false;
        }
        if (p->monolithic_enabled &&
            !(expert_executor_.cpu_overlap_enabled() &&
              expert_executor_.max_cpu_credits() >= cfg_.num_experts_per_tok &&
              count * cfg_.num_experts_per_tok <= ops::cpu::kMaxExpertBatchTasks &&
              cold_split_num_ == 0 &&
              expert_executor_.CanExecuteArenaColdRows(count))) {
            return false;
        }
        for (int r = 0; r < count; ++r) {
            const auto& s = *sessions[static_cast<size_t>(r)];
            if (p->batch_session_ids[static_cast<size_t>(r)] != s.session_instance_id() ||
                p->batch_session_gens[static_cast<size_t>(r)] != s.buffer_generation() ||
                p->batch_session_caps[static_cast<size_t>(r)] != s.Capacity() ||
                (is_first && (p->batch_ple_conv_ptr[static_cast<size_t>(r)] != s.ple_state_.conv_state.data() ||
                              s.ple_state_.conv_head_dev.valid()))) {
                return false;
            }
            if (first_lin_L >= 0 &&
                p->batch_lin_ptr0[static_cast<size_t>(r)] != s.layerCaches_[first_lin_L].linear_state.data()) {
                return false;
            }
            if (first_full_L >= 0) {
                const auto& rc = s.layerCaches_[first_full_L];
                if (p->batch_k_ptr0[static_cast<size_t>(r)] != rc.k.data() ||
                    p->batch_v_ptr0[static_cast<size_t>(r)] != rc.v.data() ||
                    p->batch_k_scale_ptr0[static_cast<size_t>(r)] != (rc.k_scale.valid() ? rc.k_scale.data() : nullptr) ||
                    p->batch_v_scale_ptr0[static_cast<size_t>(r)] != (rc.v_scale.valid() ? rc.v_scale.data() : nullptr) ||
                    p->batch_indexer_k_ptr0[static_cast<size_t>(r)] != rc.indexer_k.data() ||
                    p->batch_compressed_k_ptr0[static_cast<size_t>(r)] != rc.indexer_compressed_k.data() ||
                    p->batch_page_table_ptr0[static_cast<size_t>(r)] != (cur_kv_stream ? rc.kv_stream_map.page_table.data() : nullptr)) {
                    return false;
                }
            }
        }
        return true;
    };

    auto lookup = batch_l0_plan_cache_.LookupOrPrepareInstall(cacheKey);
    Qwen4ExpL0DecodePlan* plan_ptr = (lookup.hit && plan_matches(lookup.hit)) ? lookup.hit : nullptr;
    if (!plan_ptr) {
        lookup.evicted.reset();
        auto built = BuildL0BatchDecodePlan(ctx, sessions, sparse_mask);
        if (!built) {
            return false;
        }
        plan_ptr = built.get();
        batch_l0_plan_cache_.Install(lookup.target_slot, cacheKey, std::move(built));
    }

    auto& plan = *plan_ptr;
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
        ops::cpu::TilePoolPinningEnabled() &&
        (ops::cpu::CpuCorePartitionInfo().partitioned || ops::cpu::PhysicalCoreCount() >= 6)) {
        static thread_local bool s_host_pinned = false;
        if (!s_host_pinned) {
            ops::cpu::PinCurrentThreadToNonWorkerCoresForPlan(
                expert_executor_.cpu_core_partition());
            s_host_pinned = true;
        }
    }

    // Ensure uncompressed QSA indexer blocks & KV host capacity for each session.
    bool compressed_catchup = false;
    for (int r = 0; r < count; ++r) {
        auto& s = *sessions[static_cast<size_t>(r)];
        if (plan.kv_stream_enabled) {
            s.EnsureKvHostCapacity(ctx, s.currentLength_ + 1);
        }
        const int expected_start_blocks = s.currentLength_ / compress_ratio;
        for (int L = l_begin; L < l_end; ++L) {
            if (layers_[L].is_linear) continue;
            auto& cache = s.layerCaches_[L];
            if (!cache.indexer_k_tail_only && cache.indexer_compressed_k.valid() &&
                layers_[L].index_k_norm_weight && cache.num_compressed_blocks < expected_start_blocks) {
                const int to_comp = expected_start_blocks - cache.num_compressed_blocks;
                ops::qsa_compress_key_blocks(
                    ctx, cache.indexer_k, *layers_[L].index_k_norm_weight, cache.indexer_compressed_k,
                    cache.num_compressed_blocks, to_comp, cfg_.rope.rope_theta,
                    cfg_.rope.mrope_interleaved,
                    nullptr, nullptr, nullptr, 0, 0,
                    cfg_.rope.mrope_section[0], cfg_.rope.mrope_section[1], cfg_.rope.mrope_section[2], 0);
                cache.num_compressed_blocks = expected_start_blocks;
                compressed_catchup = true;
            }
        }
    }

    if (!last_forward_was_l0_ || compressed_catchup) {
        ctx.queue().wait_and_throw();
    }
    if (embed_h2d_event_ != sycl::event{}) {
        embed_h2d_event_.wait_and_throw();
        embed_h2d_event_ = sycl::event{};
    }

    if (adaptive_cache_.HasPendingSwaps()) {
        adaptive_cache_.CompletePendingSwaps();
    }
    bool need_sync_slots = false;
    const uint64_t cur_desc_gen = adaptive_cache_.DescriptorGeneration();
    if (plan.resident_desc_gen != cur_desc_gen) {
        for (int s = 0; s < plan.num_resident_slots; ++s) {
            const auto entry = adaptive_cache_.GetResidentEntry(s);
            if (entry.layer >= 0 && entry.expert_id >= 0) {
                const auto& meta = host_arena_.GetLayerNestedMetadata(entry.layer);
                const auto dev = adaptive_cache_.GetResidentSlotDev(s, &meta);
                std::memcpy(&plan.h_resident_slots[s], &dev, sizeof(dev));
            } else {
                plan.h_resident_slots[s] = aurex::MoeNf4NestedSlotDesc{};
            }
        }
        plan.resident_desc_gen = cur_desc_gen;
        need_sync_slots = true;
    }

    // 1. Gather embeddings for all B sessions into pinned embed_host_rows_.
    if (is_first) {
    if (hostTokenIds) {
        for (int r = 0; r < count; ++r) embed_host_ids_[r] = hostTokenIds[r];
    } else {
        ctx.memcpy_d2h(embed_host_ids_, tokenIdsDevice, static_cast<size_t>(count) * sizeof(int));
    }
    const int64_t vocab_rows = embed_host_.shape[0];
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
    std::array<std::array<int, 2>, 4> batch_prev_tokens{};
    for (int r = 0; r < count; ++r) {
        const int token_id = embed_host_ids_[r];
        if (token_id < 0 || token_id >= vocab_rows) {
            throw std::runtime_error("Qwen4ExpBnb4Backend: batch token id outside embedding table");
        }
        std::memcpy(embed_host_rows_ + static_cast<size_t>(r) * row_bytes,
                    embed_host_.ptr + static_cast<size_t>(token_id) * row_bytes, row_bytes);
        batch_prev_tokens[static_cast<size_t>(r)] = sessions[static_cast<size_t>(r)]->ple_state_.prev_tokens;
        plan.h_ple_conv_head[r] = sessions[static_cast<size_t>(r)]->ple_state_.conv_head;
    }

    ple_ticket_ = ple_.prepare_host_fixed_slot_batch(ctx, batch_prev_tokens, embed_host_ids_, count);
    ple_next_ticket_.valid = false;
    } // end is_first
    cold_split_this_forward_ = false;

    for (int L = l_begin; L < l_end; ++L) {
        plan.events->reset(Qwen4ExpL0DecodePlan::kEvRouteBase + static_cast<uint32_t>(L));
        if (plan.monolithic_enabled) {
            plan.events->reset(Qwen4ExpL0DecodePlan::kEvCpuDoneBase + static_cast<uint32_t>(L));
        }
    }
    plan.events->reset(Qwen4ExpL0DecodePlan::kEvHeadDone);

    for (int r = 0; r < count; ++r) {
        const auto& s = *sessions[static_cast<size_t>(r)];
        plan.h_ctrl[r] = aurex::GraphControl{};
        plan.h_ctrl[r].step = s.currentLength_;
        plan.h_ctrl[r].seq_len = s.currentLength_ + 1;
        for (int L = 0; L < cfg_.num_hidden_layers; ++L) {
            plan.h_conv_heads[r * 48 + L] = (owns_layer(L) && layers_[L].is_linear)
                ? s.layerCaches_[L].linear_conv_head
                : 0;
        }
        for (int L = cfg_.num_hidden_layers; L < Qwen4ExpL0DecodePlan::kMaxLayers; ++L) {
            plan.h_conv_heads[r * 48 + L] = 0;
        }
        if (plan.kv_stream_enabled) {
            for (int L = l_begin; L < l_end; ++L) {
                const int fidx = plan.full_layer_of[L];
                if (fidx >= 0) {
                    fill_kv_stream_write_desc(
                        plan.h_kv_segs[r * plan.num_full_layers + fidx],
                        s.layerCaches_[L], s.Capacity());
                }
            }
        }
    }

    const int top_k = cfg_.num_experts_per_tok;
    const int intermediate = cfg_.moe_intermediate_size;
    auto* h_base = buf_.moe_h.data_as<bf16>();
    auto* down_base = verify_down_.data_as<float>();
    auto* x_base = buf_.x.data_as<bf16>();
    ze_command_queue_handle_t comp_q = actx.ze_compute_queue();

    struct L0MonolithicGuard {
        int num_layers = 0;
        Qwen4ExpL0DecodePlan* plan_ptr = nullptr;
        ze_event_handle_t ev_done = nullptr;
        bool active = false;
        ~L0MonolithicGuard() noexcept {
            if (active && plan_ptr) {
                for (int l = 0; l < num_layers; ++l) {
                    (void)zeEventHostSignal(plan_ptr->ev_cpu_done(l));
                }
                if (ev_done) {
                    (void)zeEventHostSynchronize(ev_done, 5000000000ULL);
                }
            }
        }
    } mono_guard{cfg_.num_hidden_layers, &plan, plan.ev_head_done(), false};

    if (plan.monolithic_enabled) {
        ze_command_list_handle_t init_batch[2]{};
        uint32_t init_n = 0;
        if (need_sync_slots) init_batch[init_n++] = plan.sync_slots_cl;
        init_batch[init_n++] = plan.full_cl;
        l0_check(zeCommandQueueExecuteCommandLists(comp_q, init_n, init_batch, nullptr),
                 "batch exec {[sync_slots_cl], full_cl}");
        mono_guard.active = true;
    } else {
        ze_command_list_handle_t init_batch[3]{};
        uint32_t init_n = 0;
        if (need_sync_slots) init_batch[init_n++] = plan.sync_slots_cl;
        init_batch[init_n++] = plan.embed_cl;
        init_batch[init_n++] = plan.layer_cl[l_begin];
        l0_check(zeCommandQueueExecuteCommandLists(comp_q, init_n, init_batch, nullptr),
                 "batch exec {[sync_slots_cl], embed_cl, layer_cl[l_begin]}");
    }

    struct L0CpuGuard {
        aila::Qwen4ExpExpertExecutor& exec;
        bool active = false;
        ~L0CpuGuard() noexcept {
            if (active) exec.AbortResidentCold();
        }
    } cpu_guard{expert_executor_};

    for (int L = l_begin; L < l_end; ++L) {
        {
            const auto t_r0 = prof_clock::now();
            l0_check(zeEventHostSynchronize(plan.ev_route(L), UINT64_MAX),
                     ("batch sync ev_route L=" + std::to_string(L) + " mono=" + std::to_string(plan.monolithic_enabled ? 1 : 0)).c_str());
            if (expert_executor_.cpu_overlap_enabled()) {
                expert_executor_.MarkComputeQueueSyncedAfterRoute();
            }
            prof_router_sync_ms += prof_ms(t_r0, prof_clock::now());
        }

        const auto t_exp0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};

        std::array<int, 4> row_miss_count{};
        std::array<std::array<int, Qwen4ExpL0DecodePlan::kMaxTopK>, 4> row_miss_experts{}, row_miss_ranks{};
        int total_misses = 0;
        for (int r = 0; r < count; ++r) {
            const int* r_ids = router_host_ids_ + r * top_k;
            for (int k = 0; k < top_k; ++k) {
                const int exp_id = r_ids[k];
                const int slot = adaptive_cache_.GetSlot(L, exp_id);
                if (slot < 0) {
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

        int total_cpu_count = 0;
        std::array<int, 4> row_cpu_begin{0, 0, 0, 0};
        std::array<int, 4> row_cpu_count{0, 0, 0, 0};
        int gpu_cold_count = 0;
        std::array<int, Qwen4ExpL0DecodePlan::kMaxTopK> gpu_cold_experts{}, gpu_cold_ranks{}, gpu_cold_tokens{};

        if (expert_executor_.cpu_overlap_enabled() && total_misses > 0) {
            std::array<int, Qwen4ExpL0DecodePlan::kMaxTopK> flat_experts{}, flat_ranks{};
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
        cpu_guard.active = (total_cpu_count > 0);

        if (plan.monolithic_enabled && gpu_cold_count > 0) {
            throw std::runtime_error(
                "Qwen4Exp L0 batch monolithic unexpected GPU cold staging overflow at layer=" +
                std::to_string(L));
        }

        StagingBatch staging{};
        if (gpu_cold_count > 0) {
            sycl::queue& dma_q = copy_q_ ? *copy_q_ : ctx.queue();
            staging = adaptive_cache_.StageColdExpertsAsync(
                host_arena_, dma_q, L, gpu_cold_experts.data(), gpu_cold_count,
                ping_pong_index_, &expert_executor_, direct_arena_stage_);
            ping_pong_index_ ^= 1;
        }

        if (staging.count > 0) {
            const auto& nested_meta = host_arena_.GetLayerNestedMetadata(L);
            ze_command_list_handle_t dcl = plan.dyn_hot_cl[L];
            l0_check(zeCommandListReset(dcl), "batch reset dyn_hot_cl");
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
                dst_tokens[i] = gpu_cold_tokens[i];
            }
            aurex::l0::append_moe_nf4_nested256_gate_up_swiglu_bf16_l0(
                actx, dcl, dst_slots, nullptr, dst_tokens,
                nested_meta.gu_nested_quant_map_dev,
                x_base, h_base, staging.count, hidden_size_, intermediate);
            l0_barrier(dcl);
            aurex::l0::append_moe_nf4_nested256_down_to_rank_f32_l0(
                actx, dcl, dst_slots, nullptr, dst_ranks, dst_tokens,
                nested_meta.dn_nested_quant_map_dev,
                h_base, down_base, staging.count, top_k, intermediate, hidden_size_);
            l0_barrier(dcl);
            l0_check(zeCommandListClose(dcl), "batch close dyn_hot_cl");
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &dcl, nullptr), "batch exec dyn_hot_cl");
        }

        for (int r = 0; r < count; ++r) {
            int* dst_r2r = esimd_moe_r2r_host_ + static_cast<size_t>(L * 4 + r) * 16u;
            float* dst_weights = esimd_moe_weights_host_ + static_cast<size_t>(L * 4 + r) * 16u;
            std::fill_n(dst_r2r, 16, -1);
            std::memcpy(dst_weights, router_host_weights_ + static_cast<size_t>(r) * top_k,
                        static_cast<size_t>(top_k) * sizeof(float));
        }

        if (total_cpu_count > 0) {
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
        if (s_work_summary) prof_experts_ms += prof_ms(t_exp0, prof_clock::now());

        if (L == 0) {
            const auto t_ple0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};
            ple_.wait_host_prepared(ple_ticket_);
            ple_ticket_.valid = false;
            for (int r = 0; r < count; ++r) {
                auto& ps = sessions[static_cast<size_t>(r)]->ple_state_;
                ps.prev_tokens[0] = ps.prev_tokens[1];
                ps.prev_tokens[1] = embed_host_ids_[r];
                ps.conv_head = (ps.conv_head + 1) % Qwen4ExpPle::CONV_STATE_LEN;
            }
            if (s_work_summary) prof_ple_ms += prof_ms(t_ple0, prof_clock::now());
        }

        if (plan.monolithic_enabled) {
            std::atomic_thread_fence(std::memory_order_release);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
            _mm_sfence();
#endif
            l0_check(zeEventHostSignal(plan.ev_cpu_done(L)), "batch zeEventHostSignal(ev_cpu_done)");
        } else if (staging.count > 0) {
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.acc_cl[L], nullptr), "batch exec acc_cl staging");
            l0_check(zeCommandQueueSynchronize(comp_q, UINT64_MAX), "batch sync staging acc_cl");
            adaptive_cache_.RecordStagingConsumer(staging.ping_pong_index, sycl::event{});
            if (L == 0) {
                ze_command_list_handle_t pair[2] = { plan.ple_cl, plan.layer_cl[1] };
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, 2, pair, nullptr), "batch exec {ple_cl, layer_cl[1]}");
            } else if (L + 1 < l_end) {
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.layer_cl[L + 1], nullptr), "batch exec layer_cl[L+1]");
            } else {
                l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.head_cl, nullptr), "batch exec head_cl");
            }
        } else if (L == 0) {
            ze_command_list_handle_t triple[3] = { plan.acc_cl[0], plan.ple_cl, plan.layer_cl[1] };
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 3, triple, nullptr),
                     "batch exec {acc_cl[0], ple_cl, layer_cl[1]}");
        } else if (L + 1 < l_end) {
            ze_command_list_handle_t pair[2] = { plan.acc_cl[L], plan.layer_cl[L + 1] };
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 2, pair, nullptr), "batch exec {acc_cl, layer_cl[L+1]}");
        } else {
            ze_command_list_handle_t pair[2] = { plan.acc_cl[L], plan.head_cl };
            l0_check(zeCommandQueueExecuteCommandLists(comp_q, 2, pair, nullptr), "batch exec {acc_cl, head_cl}");
        }
    }

    // 4. Synchronize GPU completion before advancing per-session state and committing slots.
    const auto t_head0 = s_work_summary ? prof_clock::now() : prof_clock::time_point{};
    l0_check(zeEventHostSynchronize(plan.ev_head_done(), UINT64_MAX), "batch sync ev_head_done");
    mono_guard.active = false;
    ++lmHeadQ8ForwardCount_;
    lmHeadQ8RowCount_ += static_cast<uint64_t>(count);
    for (int r = 0; r < count; ++r) {
        auto& s = *sessions[static_cast<size_t>(r)];
        const int next_len = s.currentLength_ + 1;
        const int num_complete_blocks = next_len / compress_ratio;
        for (int L = l_begin; L < l_end; ++L) {
            auto& cache = s.layerCaches_[L];
            if (layers_[L].is_linear) {
                cache.linear_conv_head = (cache.linear_conv_head + 1) % 3;
                cache.device_state_dirty = true;
            } else {
                cache.num_compressed_blocks = num_complete_blocks;
            }
        }
        s.currentLength_ = next_len;
        s.consecutive_no_miss_layers_ = 0;
    }
    slot_manager_->CommitBatch(prepared);
    if (plan.head_argmax_enabled && plan.h_argmax_out != nullptr) {
        for (int r = 0; r < count; ++r) {
            last_l0_argmax_[static_cast<size_t>(r)] = plan.h_argmax_out[r];
        }
        last_l0_argmax_rows_ = count;
    } else {
        last_l0_argmax_rows_ = 0;
    }
    if (s_work_summary) prof_head_ms += prof_ms(t_head0, prof_clock::now());

    if (is_last) {
        lastTokenLogits_ = Tensor::view(ctx, buf_.logits.data(),
                                        {static_cast<int64_t>(count), static_cast<int64_t>(cfg_.vocab_size)},
                                        buf_.logits.dtype());
    }

    // 5. Adaptive hotset swap (runs asynchronously on copy_q_).
    if (adaptive_cache_.IsAllocated() && cold_epoch_enabled_) {
        static const int s_adaptive_swap_freq = aila::env::read_int_raw("AILA_Q4E_ADAPTIVE_SWAP_FREQ", 8);
        static const int s_max_swaps = aila::env::read_int_raw("AILA_Q4E_MAX_SWAPS", 4);
        static const int s_swap_min_pos = aila::env::read_int_raw("AILA_Q4E_ADAPTIVE_SWAP_MIN_POS", 48);
        bool run_swap = false;
        if (s_adaptive_swap_freq > 0) {
            for (int r = 0; r < count; ++r) {
                const int cur = sessions[static_cast<size_t>(r)]->currentLength_;
                if (cur >= s_swap_min_pos && ((cur / s_adaptive_swap_freq) > ((cur - 1) / s_adaptive_swap_freq))) {
                    run_swap = true;
                    break;
                }
            }
        }
        if (run_swap) {
            static const int s_max_per_layer = std::max(1, aila::env::read_int_raw("AILA_Q4E_MAX_SWAPS_PER_LAYER", 2));
            auto swap_plans = adaptive_cache_.PlanSwaps(s_max_per_layer, s_max_swaps);
            if (!swap_plans.empty()) {
                sycl::queue& dma_q = copy_q_ ? *copy_q_ : ctx.queue();
                if (copy_q_) {
                    adaptive_cache_.BeginSwapsAsync(host_arena_, dma_q, swap_plans, direct_arena_stage_);
                } else {
                    adaptive_cache_.ExecuteSwapsAsync(host_arena_, dma_q, swap_plans, direct_arena_stage_);
                }
            }
            static const bool s_adaptive_swap_decay = aila::env::read_flag("AILA_Q4E_ADAPTIVE_SWAP_DECAY", true);
            if (s_adaptive_swap_decay) adaptive_cache_.Decay(0.85f);
        }
    }

    last_forward_was_l0_ = true;

    if (s_work_summary) {
        const auto& a = adaptive_cache_.Stats();
        const auto& c = expert_executor_.stats();
        const double submitted_ms_now = prof_ms(prof_t0, prof_clock::now());
        AILA_LOG_INFO("[Q4E AdaptiveWork] pos=%d count=%d cross_batch=1 "
            "submitted_ms=%.3f router_wait_ms=%.3f ple_host_ms=%.3f experts_host_ms=%.3f head_host_ms=%.3f "
            "swap_ms=%.3f cpu_compute_ms=%.3f cpu_join_ms=%.3f cpu_tasks=%llu hits=%llu misses=%llu l0_replay=%d",
            sessions[0]->currentLength_ - 1, count, submitted_ms_now, prof_router_sync_ms,
            prof_ple_ms, prof_experts_ms, prof_head_ms,
            (a.swap_host_ns - adaptive_stats0.swap_host_ns) * 1e-6,
            (c.cpu_compute_ns - cold_stats0.cpu_compute_ns) * 1e-6,
            (c.cpu_join_wait_ns - cold_stats0.cpu_join_wait_ns) * 1e-6,
            (unsigned long long)(c.cpu_tasks_completed - cold_stats0.cpu_tasks_completed),
            (unsigned long long)(a.cache_hits - adaptive_stats0.cache_hits),
            (unsigned long long)(a.cache_misses - adaptive_stats0.cache_misses),
            count);
    }

    return true;
}

Tensor& Qwen4ExpBnb4Backend::ForwardDecodeBatch(
    Context& ctx, const std::vector<Session*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds,
    bool skipLogitsD2DIfL0Argmax) {
    const int count = static_cast<int>(sessions.size());
    if (count < 1 || count > static_cast<int>(aila::memory::kMaxBatchDecodeRows) ||
        (!tokenIdsDevice && !hostTokenIds) || &ctx != context_) {
        throw std::invalid_argument("Qwen4ExpBnb4Backend::ForwardDecodeBatch requires 1..4 sessions and model context");
    }
    std::array<aila::memory::BatchSlotHandle, aila::memory::kMaxBatchDecodeRows> handles{};
    for (int i = 0; i < count; ++i) {
        if (!sessions[static_cast<size_t>(i)]) {
            throw std::invalid_argument("Qwen4ExpBnb4Backend::ForwardDecodeBatch: null session");
        }
        ValidateSession(*sessions[static_cast<size_t>(i)]);
        SyncSessionSlot(*sessions[static_cast<size_t>(i)]);
        handles[static_cast<size_t>(i)] = sessions[static_cast<size_t>(i)]->slot_handle_;
    }
    (void)slot_manager_->PrepareBatch(handles.data(), static_cast<size_t>(count));
    if (count == 1) {
        ForwardOptions opts;
        opts.need_logits = true;
        opts.host_token_ids = hostTokenIds;
        opts.skip_logits_d2d_if_l0_argmax = skipLogitsD2DIfL0Argmax;
        return Forward(ctx, *sessions[0], tokenIdsDevice, 1, opts);
    }
    if (TryForwardL0BatchDecodeStage(ctx, sessions, tokenIdsDevice, hostTokenIds, skipLogitsD2DIfL0Argmax)) {
        return lastTokenLogits_;
    }

    // Fallback: sequential per-session Forward into contiguous batchLogits_.
    if (!batchLogits_.valid() || batchLogits_.shape(0) < count) {
        batchLogits_ = Tensor::allocate(ctx, {4, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::bf16);
    }
    std::array<int, 4> hostIds{};
    if (hostTokenIds) {
        for (int r = 0; r < count; ++r) hostIds[static_cast<size_t>(r)] = hostTokenIds[r];
    } else {
        ctx.memcpy_d2h(hostIds.data(), tokenIdsDevice, static_cast<size_t>(count) * sizeof(int));
    }
    for (int r = 0; r < count; ++r) {
        ForwardOptions opts;
        opts.need_logits = true;
        opts.host_token_ids = &hostIds[static_cast<size_t>(r)];
        Tensor& rowLogits = Forward(ctx, *sessions[static_cast<size_t>(r)],
                                    tokenIdsDevice ? (tokenIdsDevice + r) : nullptr, 1, opts);
        ctx.queue().memcpy(
            batchLogits_.data_as<bf16>() + static_cast<size_t>(r) * cfg_.vocab_size,
            rowLogits.data(),
            static_cast<size_t>(cfg_.vocab_size) * sizeof(bf16));
    }
    last_l0_argmax_rows_ = 0;
    lastTokenLogits_ = Tensor::view(ctx, batchLogits_.data(),
                                    {static_cast<int64_t>(count), static_cast<int64_t>(cfg_.vocab_size)},
                                    batchLogits_.dtype());
    return lastTokenLogits_;
}


bool Qwen4ExpBnb4Backend::TryForwardL0DecodeStage(
    Context& ctx, Session& session, const int* tokenIdsDevice,
    const ForwardOptions& options, int count) {
    if (!is_pipeline_head()) {
        return TryForwardL0Decode(ctx, session, tokenIdsDevice, options, count);
    }
    if (session.peer_sessions_.size() != pp_peers_.size()) {
        return false;
    }
    if (!TryForwardL0Decode(ctx, session, tokenIdsDevice, options, count)) {
        return false;
    }
    const size_t h4_bytes = StageHidden4Bytes(count);
    pp_channel_->RelaySync(
        buf_.hidden4.data(), h4_bytes, count, 0,
        [&](int p) -> void* {
            auto& peer = pp_peers_[static_cast<size_t>(p)];
            peer.backend->EnsureStageHidden4Capacity(*peer.ctx, count);
            return peer.backend->StageHidden4Data();
        },
        [&](int p) {
            auto& peer = pp_peers_[static_cast<size_t>(p)];
            auto& peer_sess = *session.peer_sessions_[static_cast<size_t>(p)];
            ForwardOptions peer_opts = options;
            peer_opts.host_token_ids = nullptr;
            peer_opts.next_prefill_tokens = nullptr;
            peer_opts.next_prefill_count = 0;
            peer_opts.need_logits = options.need_logits && peer.backend->pipeline_stage_config().is_last_stage();
            if (!peer.backend->TryForwardL0Decode(*peer.ctx, peer_sess, nullptr, peer_opts, count)) {
                const bool peer_last_only = (count == 1 && !options.decode_verification);
                (void)peer.backend->ForwardFollowerStage(*peer.ctx, peer_sess, count, peer_last_only, peer_opts);
            }
        },
        [&](int p) -> int {
            return session.peer_sessions_[static_cast<size_t>(p)]->currentLength_;
        });

    auto& tail = pp_peers_.back();
    last_l0_argmax_ = tail.backend->last_l0_argmax_;
    last_l0_argmax_rows_ = tail.backend->last_l0_argmax_rows_;
    if (options.need_logits) {
        const bool skip_d2d = options.keep_logits_on_tail_stage ||
                              (options.skip_logits_d2d_if_l0_argmax && (last_l0_argmax_rows_ == count));
        if (!skip_d2d) {
            if (!buf_.logits.valid() || buf_.logits.shape(0) < count) {
                buf_.logits = Tensor::allocate(ctx, {std::max(4, count), cfg_.vocab_size}, aila::DType::bf16);
            }
            const size_t logit_bytes = static_cast<size_t>(count) * static_cast<size_t>(cfg_.vocab_size) * sizeof(bf16);
            pp_channel_->FetchFromTail(tail.backend->lastTokenLogits_.data(), buf_.logits.data(), logit_bytes);
            lastTokenLogits_ = Tensor::view(
                ctx, buf_.logits.data(),
                {static_cast<int64_t>(count), static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
        } else if (options.keep_logits_on_tail_stage) {
            lastTokenLogits_ = Tensor::view(
                *tail.ctx, tail.backend->lastTokenLogits_.data(),
                {static_cast<int64_t>(count), static_cast<int64_t>(cfg_.vocab_size)},
                tail.backend->lastTokenLogits_.dtype());
        } else {
            if (!buf_.logits.valid() || buf_.logits.shape(0) < count) {
                buf_.logits = Tensor::allocate(ctx, {std::max(4, count), cfg_.vocab_size}, aila::DType::bf16);
            }
            lastTokenLogits_ = Tensor::view(
                ctx, buf_.logits.data(),
                {static_cast<int64_t>(count), static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
        }
    }
    last_forward_was_l0_ = true;
    return true;
}

bool Qwen4ExpBnb4Backend::TryForwardL0BatchDecodeStage(
    Context& ctx, const std::vector<Session*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds,
    bool skipLogitsD2DIfL0Argmax) {
    if (!is_pipeline_head()) {
        return TryForwardL0BatchDecode(ctx, sessions, tokenIdsDevice, hostTokenIds);
    }
    const int count = static_cast<int>(sessions.size());
    for (auto* s : sessions) {
        if (!s || s->peer_sessions_.size() != pp_peers_.size()) return false;
    }
    if (!TryForwardL0BatchDecode(ctx, sessions, tokenIdsDevice, hostTokenIds)) {
        return false;
    }
    const size_t h4_bytes = StageHidden4Bytes(count);
    pp_channel_->RelaySync(
        buf_.hidden4.data(), h4_bytes, count, 0,
        [&](int p) -> void* {
            auto& peer = pp_peers_[static_cast<size_t>(p)];
            peer.backend->EnsureStageHidden4Capacity(*peer.ctx, count);
            return peer.backend->StageHidden4Data();
        },
        [&](int p) {
            auto& peer = pp_peers_[static_cast<size_t>(p)];
            std::vector<Session*> peer_sessions;
            peer_sessions.reserve(sessions.size());
            for (auto* s : sessions) {
                peer_sessions.push_back(s->peer_sessions_[static_cast<size_t>(p)].get());
            }
            if (!peer.backend->TryForwardL0BatchDecode(*peer.ctx, peer_sessions, nullptr, nullptr)) {
                (void)peer.backend->ForwardDecodeBatchFollowerStage(*peer.ctx, peer_sessions);
            }
        });

    auto& tail = pp_peers_.back();
    last_l0_argmax_ = tail.backend->last_l0_argmax_;
    last_l0_argmax_rows_ = tail.backend->last_l0_argmax_rows_;
    if (!buf_.logits.valid() || buf_.logits.shape(0) < count) {
        buf_.logits = Tensor::allocate(ctx, {4, cfg_.vocab_size}, aila::DType::bf16);
    }
    const bool skip_d2d = skipLogitsD2DIfL0Argmax && (last_l0_argmax_rows_ == count);
    if (!skip_d2d) {
        const size_t logit_bytes = static_cast<size_t>(count) * static_cast<size_t>(cfg_.vocab_size) * sizeof(bf16);
        pp_channel_->FetchFromTail(tail.backend->lastTokenLogits_.data(), buf_.logits.data(), logit_bytes);
    }
    lastTokenLogits_ = Tensor::view(
        ctx, buf_.logits.data(),
        {static_cast<int64_t>(count), static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
    last_forward_was_l0_ = true;
    return true;
}

Tensor& Qwen4ExpBnb4Backend::ForwardDecodeBatchFollowerStage(
    Context& ctx, const std::vector<Session*>& sessions) {
    const int count = static_cast<int>(sessions.size());
    const size_t row_bytes = StageHidden4Bytes(1);
    Tensor saved_h4 = Tensor::allocate(ctx, {count, static_cast<int64_t>(4 * hidden_size_)}, aila::DType::bf16);
    ctx.queue().memcpy(saved_h4.data(), buf_.hidden4.data(), static_cast<size_t>(count) * row_bytes).wait_and_throw();

    if (stage_cfg_.is_last_stage() && (!batchLogits_.valid() || batchLogits_.shape(0) < count)) {
        batchLogits_ = Tensor::allocate(ctx, {4, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::bf16);
    }
    Tensor out_h4;
    if (!stage_cfg_.is_last_stage()) {
        out_h4 = Tensor::allocate(ctx, {count, static_cast<int64_t>(4 * hidden_size_)}, aila::DType::bf16);
    }
    for (int r = 0; r < count; ++r) {
        ctx.queue().memcpy(buf_.hidden4.data(),
                           static_cast<const uint8_t*>(saved_h4.data()) + static_cast<size_t>(r) * row_bytes,
                           row_bytes).wait_and_throw();
        ForwardOptions opts;
        opts.need_logits = stage_cfg_.is_last_stage();
        Tensor& rowLogits = ForwardFollowerStage(ctx, *sessions[static_cast<size_t>(r)], 1, true, opts);
        if (stage_cfg_.is_last_stage()) {
            ctx.queue().memcpy(
                batchLogits_.data_as<bf16>() + static_cast<size_t>(r) * cfg_.vocab_size,
                rowLogits.data(),
                static_cast<size_t>(cfg_.vocab_size) * sizeof(bf16)).wait_and_throw();
        } else {
            ctx.queue().memcpy(
                static_cast<uint8_t*>(out_h4.data()) + static_cast<size_t>(r) * row_bytes,
                buf_.hidden4.data(),
                row_bytes).wait_and_throw();
        }
    }
    if (!stage_cfg_.is_last_stage()) {
        ctx.queue().memcpy(buf_.hidden4.data(), out_h4.data(), static_cast<size_t>(count) * row_bytes).wait_and_throw();
        return unusedLogits_;
    }
    last_l0_argmax_rows_ = 0;
    lastTokenLogits_ = Tensor::view(ctx, batchLogits_.data(),
                                    {static_cast<int64_t>(count), static_cast<int64_t>(cfg_.vocab_size)},
                                    batchLogits_.dtype());
    return lastTokenLogits_;
}


void Qwen4ExpBnb4Backend::ForwardDecodeStage0(
    Context& ctx, const std::vector<Session*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds, uint32_t slot) {
    if (!SupportsPipelinePingPong()) {
        throw std::runtime_error("Qwen4Exp PP Ping-Pong requires 2-stage pipeline head");
    }
    const int count = static_cast<int>(sessions.size());
    if (count < 1 || count > 4) {
        throw std::invalid_argument("ForwardDecodeStage0: count must be in 1..4");
    }
    for (auto* s : sessions) {
        if (!s || s->peer_sessions_.size() != pp_peers_.size()) {
            throw std::runtime_error("ForwardDecodeStage0: peer session mismatch");
        }
    }
    if (count == 1) {
        ForwardOptions opts;
        // Stage 0 has no LM head; need_logits=true signals steady decode so TryForwardL0Decode activates.
        opts.need_logits = true;
        opts.host_token_ids = hostTokenIds;
        if (consecutive_b1_decode_steps_ < 1) consecutive_b1_decode_steps_ = 1;
        if (!TryForwardL0Decode(ctx, *sessions[0], tokenIdsDevice, opts, 1)) {
            opts.need_logits = false;
            (void)ForwardImpl(ctx, *sessions[0], tokenIdsDevice, 1, true, opts, /*run_pp_relay=*/false);
        }
    } else {
        if (!TryForwardL0BatchDecode(ctx, sessions, tokenIdsDevice, hostTokenIds)) {
            std::vector<int> hostIds(static_cast<size_t>(count), 0);
            if (hostTokenIds) {
                std::memcpy(hostIds.data(), hostTokenIds, static_cast<size_t>(count) * sizeof(int));
            } else if (tokenIdsDevice) {
                ctx.memcpy_d2h(hostIds.data(), tokenIdsDevice, static_cast<size_t>(count) * sizeof(int));
            }
            const size_t row_bytes = StageHidden4Bytes(1);
            Tensor packed_h4 = Tensor::allocate(ctx, {count, static_cast<int64_t>(4 * hidden_size_)}, aila::DType::bf16);
            for (int r = 0; r < count; ++r) {
                ForwardOptions opts;
                opts.need_logits = false;
                opts.host_token_ids = &hostIds[static_cast<size_t>(r)];
                (void)ForwardImpl(ctx, *sessions[static_cast<size_t>(r)],
                                  tokenIdsDevice ? (tokenIdsDevice + r) : nullptr,
                                  1, true, opts, /*run_pp_relay=*/false);
                ctx.queue().memcpy(
                    static_cast<uint8_t*>(packed_h4.data()) + static_cast<size_t>(r) * row_bytes,
                    buf_.hidden4.data(), row_bytes).wait_and_throw();
            }
            EnsureStageHidden4Capacity(ctx, count);
            ctx.queue().memcpy(buf_.hidden4.data(), packed_h4.data(),
                               static_cast<size_t>(count) * row_bytes).wait_and_throw();
        }
    }
    const size_t h4_bytes = StageHidden4Bytes(count);
    aila::multigpu::TransferMeta meta{};
    meta.rows = count;
    meta.hidden_bytes = h4_bytes;
    pp_channel_->SendActivation(0, slot, buf_.hidden4.data(), h4_bytes, nullptr, 0, meta);
}

Tensor& Qwen4ExpBnb4Backend::ForwardDecodeStageTail(
    const std::vector<Session*>& sessions, uint32_t slot,
    int* outL0ArgmaxRows, std::array<aurex::ArgmaxMarginResult, 4>* outL0Argmax) {
    if (!SupportsPipelinePingPong()) {
        throw std::runtime_error("Qwen4Exp PP Ping-Pong requires 2-stage pipeline head");
    }
    const int count = static_cast<int>(sessions.size());
    if (count < 1 || count > 4) {
        throw std::invalid_argument("ForwardDecodeStageTail: count must be in 1..4");
    }
    auto& tail = pp_peers_.back();
    std::vector<Session*> peer_sessions;
    peer_sessions.reserve(sessions.size());
    for (auto* s : sessions) {
        if (!s || s->peer_sessions_.empty() || !s->peer_sessions_.back()) {
            throw std::runtime_error("ForwardDecodeStageTail: missing peer session");
        }
        peer_sessions.push_back(s->peer_sessions_.back().get());
    }
    const size_t h4_bytes = StageHidden4Bytes(count);
    tail.backend->EnsureStageHidden4Capacity(*tail.ctx, count);
    (void)pp_channel_->RecvActivation(0, slot, tail.backend->StageHidden4Data(), h4_bytes, nullptr, 0);

    if (count == 1) {
        ForwardOptions peer_opts;
        peer_opts.need_logits = true;
        if (!tail.backend->TryForwardL0Decode(*tail.ctx, *peer_sessions[0], nullptr, peer_opts, 1)) {
            (void)tail.backend->ForwardFollowerStage(*tail.ctx, *peer_sessions[0], 1, true, peer_opts);
        }
    } else {
        if (!tail.backend->TryForwardL0BatchDecode(*tail.ctx, peer_sessions, nullptr, nullptr)) {
            (void)tail.backend->ForwardDecodeBatchFollowerStage(*tail.ctx, peer_sessions);
        }
    }
    if (outL0ArgmaxRows) *outL0ArgmaxRows = tail.backend->last_l0_argmax_rows_;
    if (outL0Argmax) *outL0Argmax = tail.backend->last_l0_argmax_;
    return tail.backend->lastTokenLogits_;
}

void Qwen4ExpBnb4Backend::ForwardVerifyStage0(
    Context& ctx, Session& session,
    const int* tokenIdsDevice, const int* hostTokenIds,
    int count, uint32_t slot,
    const void* stageAuxSrcDev, size_t stageAuxBytes) {
    if (!SupportsPipelinePingPong()) {
        throw std::runtime_error("Qwen4Exp PP Verify Ping-Pong requires 2-stage pipeline head");
    }
    if (count < 2 || count > 4) {
        throw std::invalid_argument("ForwardVerifyStage0: count must be in 2..4");
    }
    if (session.peer_sessions_.size() != pp_peers_.size() || !session.peer_sessions_.back()) {
        throw std::runtime_error("ForwardVerifyStage0: peer session mismatch");
    }
    ForwardOptions opts{SnapshotPolicy::None, true};
    opts.decode_verification = true;
    opts.host_token_ids = hostTokenIds;
    opts.keep_logits_on_tail_stage = true;
    if (!TryForwardL0Decode(ctx, session, tokenIdsDevice, opts, count)) {
        (void)ForwardImpl(ctx, session, tokenIdsDevice, count, /*lastTokenOnly=*/false, opts,
                          /*run_pp_relay=*/false);
    }
    const size_t h4_bytes = StageHidden4Bytes(count);
    aila::multigpu::TransferMeta meta{};
    meta.rows = count;
    meta.start_pos = session.currentLength_ - count;
    meta.hidden_bytes = h4_bytes;
    meta.aux_bytes = stageAuxBytes;
    pp_channel_->SendActivation(0, slot, buf_.hidden4.data(), h4_bytes,
                                stageAuxSrcDev, stageAuxBytes, meta);
}

Tensor& Qwen4ExpBnb4Backend::ForwardVerifyStageTail(
    Session& headSession, int count, uint32_t slot,
    void* tailAuxDstDev, size_t tailAuxCap,
    int* outL0ArgmaxRows, std::array<aurex::ArgmaxMarginResult, 4>* outL0Argmax) {
    if (!SupportsPipelinePingPong()) {
        throw std::runtime_error("Qwen4Exp PP Verify Ping-Pong requires 2-stage pipeline head");
    }
    if (count < 2 || count > 4) {
        throw std::invalid_argument("ForwardVerifyStageTail: count must be in 2..4");
    }
    if (headSession.peer_sessions_.empty() || !headSession.peer_sessions_.back()) {
        throw std::runtime_error("ForwardVerifyStageTail: missing peer session");
    }
    auto& tail = pp_peers_.back();
    auto& peer_sess = *headSession.peer_sessions_.back();
    const size_t h4_bytes = StageHidden4Bytes(count);
    tail.backend->EnsureStageHidden4Capacity(*tail.ctx, count);
    (void)pp_channel_->RecvActivation(0, slot, tail.backend->StageHidden4Data(), h4_bytes,
                                      tailAuxDstDev, tailAuxCap);

    ForwardOptions peer_opts{SnapshotPolicy::None, true};
    peer_opts.decode_verification = true;
    peer_opts.need_logits = true;
    peer_opts.keep_logits_on_tail_stage = true;
    if (!tail.backend->TryForwardL0Decode(*tail.ctx, peer_sess, nullptr, peer_opts, count)) {
        (void)tail.backend->ForwardFollowerStage(*tail.ctx, peer_sess, count, /*lastTokenOnly=*/false, peer_opts);
    }
    last_l0_argmax_ = tail.backend->last_l0_argmax_;
    last_l0_argmax_rows_ = tail.backend->last_l0_argmax_rows_;
    if (outL0ArgmaxRows) *outL0ArgmaxRows = tail.backend->last_l0_argmax_rows_;
    if (outL0Argmax) *outL0Argmax = tail.backend->last_l0_argmax_;
    return tail.backend->lastTokenLogits_;
}


void Qwen4ExpBnb4Backend::ExecutePipelinePingPongStep(
    Context& headCtx,
    const std::vector<SpecDecodeRowInput>& stage0Rows,
    uint32_t stage0Slot,
    const std::vector<SpecDecodeRowInput>& tailRows,
    uint32_t tailSlot,
    int vocabSize,
    int* headTokenIdsDevice,
    std::vector<SpecDecodeRowOutput>& tailResults) {
    constexpr size_t kMaxBatch = 4;
    tailResults.clear();
    if (stage0Rows.empty() && tailRows.empty()) return;
    if (!SupportsPipelinePingPong()) {
        throw std::runtime_error("Qwen4Exp PP ping-pong is not enabled");
    }
    std::vector<Session*> stage0Caches, tailCaches;
    std::vector<int> stage0Tokens;
    stage0Caches.reserve(stage0Rows.size());
    stage0Tokens.reserve(stage0Rows.size());
    for (const auto& row : stage0Rows) {
        stage0Caches.push_back(static_cast<Session*>(row.session));
        stage0Tokens.push_back(row.tokenId);
    }
    tailCaches.reserve(tailRows.size());
    for (const auto& row : tailRows) {
        tailCaches.push_back(static_cast<Session*>(row.session));
    }

    auto& tailCtx = PipelineTailContext();
    if (!tailRows.empty() && !pp_tail_sampled_id_.valid()) {
        pp_tail_sampled_id_ = Tensor::allocate(
            tailCtx, {static_cast<int64_t>(kMaxBatch)}, aila::DType::s32);
    }
    tailResults.resize(tailRows.size());
    const bool runTail = !tailRows.empty();
    const bool runStage0 = !stage0Rows.empty();

    auto run_tail_fn = [&]() {
        int tailArgmaxRows = 0;
        std::array<aurex::ArgmaxMarginResult, 4> tailArgmax{};
        Tensor& tailLogits = ForwardDecodeStageTail(
            tailCaches, tailSlot, &tailArgmaxRows, &tailArgmax);
        const size_t batchCount = tailRows.size();
        bool allGreedyNoCapture = true;
        for (size_t i = 0; i < batchCount; ++i) {
            const auto* s = tailRows[i].sampling;
            const bool hasBanned = s && s->bannedTokenIds && !s->bannedTokenIds->empty();
            if (!s || s->config.do_sample || hasBanned || tailRows[i].captureLogits) {
                allGreedyNoCapture = false;
                break;
            }
        }
        if (allGreedyNoCapture && tailArgmaxRows == static_cast<int>(batchCount)) {
            for (size_t i = 0; i < batchCount; ++i) {
                if (tailArgmax[i].nonfinite || tailArgmax[i].index < 0 ||
                    tailArgmax[i].index >= vocabSize) {
                    throw std::runtime_error("PP ping-pong tail L0 argmax nonfinite/invalid");
                }
                tailResults[i].tokenId = tailArgmax[i].index;
            }
            return;
        }
        std::array<bool, kMaxBatch> deviceSampled{};
        bool anyDeviceSampled = false;
        for (size_t i = 0; i < batchCount; ++i) {
            const auto* sampling = tailRows[i].sampling;
            if (!sampling) continue;
            if (!sampling->config.do_sample ||
                (!sampling->forceHost && ops::can_use_device_sampling(vocabSize, sampling->config))) {
                Tensor rowLogits = Tensor::view(tailCtx,
                    tailLogits.data_as<bf16>() + i * static_cast<size_t>(vocabSize),
                    {1, static_cast<int64_t>(vocabSize)}, tailLogits.dtype());
                if (sampling->bannedTokenIds && !sampling->bannedTokenIds->empty()) {
                    ops::mask_banned_logits_bf16(tailCtx, rowLogits, 1, vocabSize, *sampling->bannedTokenIds);
                }
                if (!sampling->config.do_sample) {
                    ops::argmax(tailCtx, rowLogits, vocabSize, pp_tail_sampled_id_.data_as<int>() + i);
                } else {
                    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                    ops::sample_with_config_device(tailCtx, rowLogits, vocabSize, sampling->config,
                                                   uniform(sampling->rng), pp_tail_sampled_id_.data_as<int>() + i);
                }
                deviceSampled[i] = true;
                anyDeviceSampled = true;
            }
        }
        bool queueDrained = false;
        if (anyDeviceSampled) {
            std::array<int, kMaxBatch> sampledIds{};
            tailCtx.memcpy_d2h(sampledIds.data(), pp_tail_sampled_id_.data(), batchCount * sizeof(int));
            queueDrained = true;
            for (size_t i = 0; i < batchCount; ++i) {
                if (deviceSampled[i]) {
                    if (sampledIds[i] < 0 || sampledIds[i] >= vocabSize) {
                        throw std::runtime_error("PP ping-pong tail device sample produced invalid/nonfinite token");
                    }
                    tailResults[i].tokenId = sampledIds[i];
                }
            }
        }
        for (size_t i = 0; i < batchCount; ++i) {
            const bool needHostSample = tailRows[i].sampling && !deviceSampled[i];
            if (!needHostSample && !tailRows[i].captureLogits) continue;
            Tensor rowLogits = Tensor::view(tailCtx,
                tailLogits.data_as<bf16>() + i * static_cast<size_t>(vocabSize),
                {1, static_cast<int64_t>(vocabSize)}, tailLogits.dtype());
            if (needHostSample) {
                tailResults[i].tokenId = tailRows[i].sampling->tokenFrequencies
                    ? ops::sample_with_config(
                        tailCtx, rowLogits, vocabSize,
                        tailRows[i].sampling->config, *tailRows[i].sampling->tokenFrequencies,
                        tailRows[i].sampling->rng, tailRows[i].sampling->bannedTokenIds)
                    : ops::sample_with_config(
                        tailCtx, rowLogits, vocabSize,
                        tailRows[i].sampling->config, tailRows[i].sampling->generatedIds,
                        tailRows[i].sampling->rng, tailRows[i].sampling->bannedTokenIds);
                if (tailResults[i].tokenId < 0 || tailResults[i].tokenId >= vocabSize) {
                    throw std::runtime_error("PP ping-pong tail host sample produced invalid/nonfinite token");
                }
                queueDrained = true;
            }
            if (tailRows[i].captureLogits) {
                std::vector<bf16> hostLogits(static_cast<size_t>(vocabSize));
                tailCtx.memcpy_d2h(hostLogits.data(), rowLogits.data(), hostLogits.size() * sizeof(bf16));
                tailResults[i].logits.resize(hostLogits.size());
                std::transform(hostLogits.begin(), hostLogits.end(), tailResults[i].logits.begin(),
                               [](bf16 v) { return static_cast<float>(v); });
                queueDrained = true;
            }
        }
        if (!queueDrained) {
            tailCtx.synchronize();
        }
    };

    pp_channel_->RunTwoStageBeat(
        runStage0, runTail,
        [&]() {
            ForwardDecodeStage0(headCtx, stage0Caches, headTokenIdsDevice,
                                stage0Tokens.data(), stage0Slot);
        },
        run_tail_fn);
}
