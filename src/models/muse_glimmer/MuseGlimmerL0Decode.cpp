#include "MuseGlimmerBnb4Backend.hpp"
#include "ops/muse_glimmer/MuseGlimmerBnb4L0Ops.hpp"
#include "ops/muse_glimmer/MuseGlobalKvInt8.hpp"
#include "base/EnvUtils.hpp"
#include "base/Profiling.hpp"

#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

inline void l0_check(ze_result_t res, const char* what) {
    if (res != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(std::string("MuseGlimmer L0Decode error at ") + what +
                                 " (ze_result=" + std::to_string(static_cast<int>(res)) + ")");
    }
}

inline void l0_barrier(ze_command_list_handle_t cl, ze_event_handle_t signal_ev = nullptr) {
    l0_check(zeCommandListAppendBarrier(cl, signal_ev, 0, nullptr), "zeCommandListAppendBarrier");
}

bool bnb4_proj_l0_eligible(const Projection& proj) {
    if (!proj.Valid() || proj.HasLora() || !proj.IsNf4()) return false;
    const Bnb4BitLinear* lin = proj.AsNf4();
    if (!lin || !lin->supports_decode_graph()) return false;
    if (!lin->packed_weight_tensor() || !lin->packed_weight_tensor()->valid()) return false;
    if (!lin->has_valid_absmax()) return false;
    if (lin->blocksize() != 64 || lin->in_features() <= 0 || (lin->in_features() % 64) != 0) return false;
    if (!lin->is_standard_nf4_qmap() &&
        (!lin->quant_map_tensor() || !lin->quant_map_tensor()->valid())) {
        return false;
    }
    return true;
}

bool int4_proj_l0_eligible(const MuseGlimmerLayer::Int4SymProj& p) {
    if (!p.valid()) return false;
    if (p.group_size != 64 || p.in_features <= 0 || (p.in_features % 256) != 0) return false;
    return true;
}

// Resolve the dense BF16 lm_head weight the same way Linear::forward's GEMV
// fast path does: the pre-transposed gemv_weight_ when valid, otherwise the
// zero-copy NT weight_ when the Linear was not preprocessed. Null when the
// bf16 GEMV path is unavailable (disabled, shape/dtype mismatch, or the
// in_features % 8 == 0 precondition of Linear::forward is not met).
const Tensor* dense_lm_head_gemv_weight(const Linear& lm_head, int vocab_size,
                                        int hidden_size) {
    if (!lm_head.enable_bf16_gemv() || (hidden_size % 8) != 0) return nullptr;
    if (lm_head.gemv_weight().valid()) return &lm_head.gemv_weight();
    if (lm_head.preprocessed()) return nullptr;
    const Tensor* weight = lm_head.weight();
    if (weight && weight->valid() && weight->dtype() == aila::DType::bf16 &&
        weight->ndim() == 2 && weight->shape(0) == vocab_size &&
        weight->shape(1) == hidden_size) {
        return weight;
    }
    return nullptr;
}

void append_int4_gemv_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                         const MuseGlimmerLayer::Int4SymProj& p, void* x_ptr, void* y_ptr) {
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(p.packed.data()), p.out_features, p.in_features / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(p.scales.data()), p.out_features, p.in_features / p.group_size,
        p.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
    const auto x_v = aurex::TensorView::make_1d(x_ptr, p.in_features, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_1d(y_ptr, p.out_features, aurex::DType::BF16);
    aurex::detail::append_gemv_int4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, p.group_size, p.s4_ba);
}

void append_int4_gate_up_swiglu_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                   const MuseGlimmerLayer::Int4SymProj& p, void* x_ptr,
                                   void* y_ptr, int ff_dim) {
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(p.packed.data()), p.out_features, p.in_features / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(p.scales.data()), p.out_features, p.in_features / p.group_size,
        p.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
    const auto x_v = aurex::TensorView::make_1d(x_ptr, p.in_features, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_1d(y_ptr, ff_dim, aurex::DType::BF16);
    aurex::detail::append_gemv_int4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, p.group_size, p.s4_ba);
}

void append_bnb4_gemv_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                         const Bnb4BitLinear& lin, void* x_ptr, void* y_ptr) {
    const int N = lin.out_features();
    const int K = lin.in_features();
    const int gs = lin.blocksize();
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.packed_weight_tensor()->data()), N, K / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.active_absmax_data()), N, K / gs,
        lin.has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
    const auto x_v = aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_1d(y_ptr, N, aurex::DType::BF16);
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
                                   int ff_dim) {
    const int N = lin.out_features();
    const int K = lin.in_features();
    const int gs = lin.blocksize();
    const auto w_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.packed_weight_tensor()->data()), N, K / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        const_cast<void*>(lin.active_absmax_data()), N, K / gs,
        lin.has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32);
    const auto x_v = aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_1d(y_ptr, ff_dim, aurex::DType::BF16);
    if (lin.is_standard_nf4_qmap()) {
        aurex::detail::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, nullptr);
    } else {
        const auto q_v = aurex::TensorView::make_1d(
            const_cast<void*>(lin.quant_map_tensor()->data()), 16, aurex::DType::F32);
        aurex::detail::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, &q_v);
    }
}

} // namespace

struct MuseGlimmerBnb4Backend::L0DecodePlan {
    aurex::Context* actx = nullptr;
    ze_command_list_handle_t cl = nullptr;
    ze_event_pool_handle_t ev_pool = nullptr;
    ze_event_handle_t ev_done = nullptr;

    aurex::GraphControl* d_ctrl = nullptr;
    aurex::GraphControl* h_ctrl = nullptr;
    bf16* h_embed_row = nullptr;
    int32_t* d_token_id = nullptr;
    int32_t* h_token_id = nullptr;
    float* attn_partials = nullptr;
    int32_t* d_argmax_scratch = nullptr;
    aurex::ArgmaxMarginResult* d_argmax_out = nullptr;
    aurex::ArgmaxMarginResult* h_argmax_out = nullptr;
    bool head_argmax_enabled = false;
    void* relay_in_host = nullptr;
    void* relay_out_host = nullptr;
    void* relay_in_dev = nullptr;
    void* relay_out_dev = nullptr;
    std::size_t relay_bytes = 0;

    bool input_is_hidden = false;
    bool emit_logits = false;
    bool host_embed = false;
    size_t embed_row_bytes = 0;
    // Backend policy epoch this command list was compiled under. The closed
    // list bakes in the per-projection kernel form picked from the execution
    // policy, so a policy change must retire it instead of replaying it.
    uint64_t policy_epoch = 0;

    // Key pointers used to detect reallocation / invalidation.
    const void* key_hidden = nullptr;
    const void* key_normed = nullptr;
    const void* key_qkv = nullptr;
    const void* key_attn_gate = nullptr;
    const void* key_attn_out = nullptr;
    const void* key_proj_out = nullptr;
    const void* key_gate = nullptr;
    const void* key_logits = nullptr;
    const void* key_k0 = nullptr;
    const void* key_v0 = nullptr;

    ~L0DecodePlan() {
        if (actx && actx->ze_compute_queue() && ev_done) {
            try {
                (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX);
            } catch (...) {}
        }
        if (cl) { zeCommandListDestroy(cl); cl = nullptr; }
        if (ev_done) { zeEventDestroy(ev_done); ev_done = nullptr; }
        if (ev_pool) { zeEventPoolDestroy(ev_pool); ev_pool = nullptr; }
        if (actx && actx->ze_context()) {
            auto zctx = actx->ze_context();
            if (d_ctrl) { zeMemFree(zctx, d_ctrl); d_ctrl = nullptr; }
            if (h_ctrl) { zeMemFree(zctx, h_ctrl); h_ctrl = nullptr; }
            if (h_embed_row) { zeMemFree(zctx, h_embed_row); h_embed_row = nullptr; }
            if (d_token_id) { zeMemFree(zctx, d_token_id); d_token_id = nullptr; }
            if (h_token_id) { zeMemFree(zctx, h_token_id); h_token_id = nullptr; }
            if (attn_partials) { zeMemFree(zctx, attn_partials); attn_partials = nullptr; }
            if (d_argmax_scratch) { zeMemFree(zctx, d_argmax_scratch); d_argmax_scratch = nullptr; }
            if (d_argmax_out) { zeMemFree(zctx, d_argmax_out); d_argmax_out = nullptr; }
            if (h_argmax_out) { zeMemFree(zctx, h_argmax_out); h_argmax_out = nullptr; }
        }
    }
};

void MuseGlimmerBnb4Backend::L0DecodePlanDeleter::operator()(L0DecodePlan* p) const noexcept {
    delete p;
}

void MuseGlimmerBnb4Backend::InvalidateL0DecodePlan(Session& session) noexcept {
    session.l0_plan_.reset();
    session.l0_verify_plan_.reset();
}

void MuseGlimmerBnb4Backend::Session::DestroyL0Plan() noexcept {
    l0_plan_.reset();
    l0_verify_plan_.reset();
}

bool MuseGlimmerBnb4Backend::CanUseL0DecodeStage(bool input_is_hidden, bool emit_logits) const {
    static const bool s_enabled = aila::env::read_flag("AILA_MUSE_DECODE_GRAPH", true);
    if (!s_enabled) return false;
    const int head_dim = cfg_.head_dim;
    if (head_dim != 32 && head_dim != 64 && head_dim != 128 && head_dim != 256) return false;
    if (cfg_.num_attention_heads <= 0 || cfg_.num_key_value_heads <= 0 ||
        (cfg_.num_attention_heads % cfg_.num_key_value_heads) != 0) {
        return false;
    }
    if (!input_is_hidden) {
        if (!stage_cfg_.is_first_stage()) return false;
        if (!embed_host_.valid() && !embed_weight_) return false;
        if (embed_host_.valid() && !embed_host_ids_) return false;
    }
    const bool want_head = stage_cfg_.is_last_stage() && emit_logits;
    if (want_head) {
        if (!final_norm_weight_) return false;
        if (lm_head_nf4_enabled_) {
            if (!lm_head_nf4_weight_.valid() || !lm_head_nf4_absmax_.valid()) return false;
        } else if (lm_head_q8_enabled_) {
            if (!lm_head_q8_weight_.valid() || !lm_head_q8_scale_.valid()) return false;
        } else {
            if (!dense_lm_head_gemv_weight(lm_head_, cfg_.vocab_size, hidden_size_)) return false;
        }
    }
    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    if (l_end <= l_begin) return false;
    for (int i = l_begin; i < l_end; ++i) {
        const auto& layer = layers_[static_cast<size_t>(i)];
        if (!layer.input_ln_weight || !layer.pre_ff_ln_weight ||
            !layer.post_attn_ln_weight || !layer.post_ff_ln_weight ||
            !layer.q_norm_weight || !layer.k_norm_weight) {
            return false;
        }
        if (is_int4sym_) {
            if (!int4_proj_l0_eligible(layer.int4_qkv_proj) ||
                !int4_proj_l0_eligible(layer.int4_attn_gate_proj) ||
                !int4_proj_l0_eligible(layer.int4_o_proj) ||
                !int4_proj_l0_eligible(layer.int4_gate_up_proj) ||
                !int4_proj_l0_eligible(layer.int4_down_proj)) {
                return false;
            }
        } else if (!bnb4_proj_l0_eligible(layer.qkv_proj) ||
                   !bnb4_proj_l0_eligible(layer.attn_gate_proj) ||
                   !bnb4_proj_l0_eligible(layer.o_proj) ||
                   !bnb4_proj_l0_eligible(layer.gate_up_proj) ||
                   !bnb4_proj_l0_eligible(layer.down_proj)) {
            return false;
        }
    }
    return true;
}

bool MuseGlimmerBnb4Backend::BuildL0DecodePlan(Context& ctx, Session& session,
                                               bool input_is_hidden, bool emit_logits,
                                               const L0DecodeRelay* relay) {
    auto& actx = ctx.aurex();
    if (!actx.ze_compute_queue() || !actx.ze_context() || !actx.ze_device()) return false;

    auto plan = std::unique_ptr<L0DecodePlan, L0DecodePlanDeleter>(new L0DecodePlan());
    plan->actx = &actx;
    plan->input_is_hidden = input_is_hidden;
    plan->emit_logits = emit_logits;
    plan->policy_epoch = policy_epoch_;
    plan->host_embed = (!input_is_hidden && embed_host_.valid());
    plan->embed_row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);

    auto zctx = actx.ze_context();
    auto zdev = actx.ze_device();

    auto alloc_dev = [&](size_t bytes) -> void* {
        ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
        void* p = nullptr;
        l0_check(zeMemAllocDevice(zctx, &dd, bytes, 64, zdev, &p), "zeMemAllocDevice");
        return p;
    };
    auto alloc_host = [&](size_t bytes) -> void* {
        ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
        void* p = nullptr;
        l0_check(zeMemAllocHost(zctx, &hd, bytes, 64, &p), "zeMemAllocHost");
        return p;
    };

    plan->d_ctrl = static_cast<aurex::GraphControl*>(alloc_dev(sizeof(aurex::GraphControl)));
    plan->h_ctrl = static_cast<aurex::GraphControl*>(alloc_host(sizeof(aurex::GraphControl)));
    std::memset(plan->h_ctrl, 0, sizeof(aurex::GraphControl));

    if (!input_is_hidden) {
        if (plan->host_embed) {
            plan->h_embed_row = static_cast<bf16*>(alloc_host(plan->embed_row_bytes));
        } else {
            plan->d_token_id = static_cast<int32_t*>(alloc_dev(sizeof(int32_t)));
            plan->h_token_id = static_cast<int32_t*>(alloc_host(sizeof(int32_t)));
            *plan->h_token_id = 0;
        }
    }

    ze_event_pool_desc_t epd{
        ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1};
    l0_check(zeEventPoolCreate(zctx, &epd, 1, &zdev, &plan->ev_pool), "zeEventPoolCreate");
    ze_event_desc_t ed{
        ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
    l0_check(zeEventCreate(plan->ev_pool, &ed, &plan->ev_done), "zeEventCreate");

    ze_command_list_desc_t cld{
        ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
    l0_check(zeCommandListCreate(zctx, zdev, &cld, &plan->cl), "zeCommandListCreate");
    ze_command_list_handle_t cl = plan->cl;

    const int H = hidden_size_;
    const int FF = ff_dim_;
    const int V = cfg_.vocab_size;
    const int headDim = cfg_.head_dim;
    const int nHeads = cfg_.num_attention_heads;
    const int nKv = cfg_.num_key_value_heads;
    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    const bool want_head = stage_cfg_.is_last_stage() && emit_logits;
    const bool attn_split = aila::env::read_flag("AILA_MUSE_ATTN_GQA_SPLIT", true);
    if (attn_split && headDim == 128 && nKv > 0 && (nHeads % nKv) == 0 &&
        (nHeads / nKv) == ops::kMuseAttnGqaSplitK) {
        plan->attn_partials = static_cast<float*>(
            alloc_dev(ops::muse_attn_ring_split_partials_bytes(nHeads, headDim)));
    }

    bf16* hidden_ptr = buf_.hidden.data_as<bf16>();
    bf16* normed_ptr = buf_.normed.data_as<bf16>();
    bf16* qkv_ptr = buf_.qkv.data_as<bf16>();
    bf16* q_ptr = qkv_ptr;
    bf16* k_ptr = qkv_ptr + q_dim_;
    bf16* v_ptr = qkv_ptr + q_dim_ + kv_dim_;
    bf16* attn_gate_ptr = buf_.attn_gate.data_as<bf16>();
    bf16* attn_out_ptr = buf_.attn_out.data_as<bf16>();
    bf16* proj_out_ptr = buf_.proj_out.data_as<bf16>();
    bf16* gate_ptr = buf_.gate.data_as<bf16>();
    bf16* logits_ptr = buf_.logits.data_as<bf16>();

    plan->key_hidden = hidden_ptr;
    plan->key_normed = normed_ptr;
    plan->key_qkv = qkv_ptr;
    plan->key_attn_gate = attn_gate_ptr;
    plan->key_attn_out = attn_out_ptr;
    plan->key_proj_out = proj_out_ptr;
    plan->key_gate = gate_ptr;
    plan->key_logits = logits_ptr;
    plan->key_k0 = session.kv(0).k.data();
    plan->key_v0 = session.kv(0).v.data();
    plan->relay_in_host = (relay && relay->in_hidden_dev && relay->slot_host && relay->bytes > 0)
        ? relay->slot_host : nullptr;
    plan->relay_out_host = (relay && relay->out_hidden_dev && relay->slot_host && relay->bytes > 0)
        ? relay->slot_host : nullptr;
    plan->relay_in_dev = plan->relay_in_host ? relay->in_hidden_dev : nullptr;
    plan->relay_out_dev = plan->relay_out_host ? relay->out_hidden_dev : nullptr;
    plan->relay_bytes = (plan->relay_in_host || plan->relay_out_host) ? relay->bytes : 0;

    // 0. Optional baked PP relay H2D (follower stage) + per-step control block.
    if (plan->relay_in_host && plan->relay_in_dev && plan->relay_bytes > 0) {
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->relay_in_dev, plan->relay_in_host, plan->relay_bytes,
                     nullptr, 0, nullptr),
                 "relay H2D");
    }
    l0_check(zeCommandListAppendMemoryCopy(
                 cl, plan->d_ctrl, plan->h_ctrl, sizeof(aurex::GraphControl), nullptr, 0, nullptr),
             "copy d_ctrl");
    if (!input_is_hidden) {
        if (plan->host_embed) {
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, normed_ptr, plan->h_embed_row, plan->embed_row_bytes, nullptr, 0, nullptr),
                     "copy h_embed_row");
            l0_barrier(cl);
        } else {
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan->d_token_id, plan->h_token_id, sizeof(int32_t), nullptr, 0, nullptr),
                     "copy d_token_id");
            l0_barrier(cl);
            ops::append_muse_embed_lookup_bf16_l0(
                actx, cl, embed_weight_->data_as<bf16>(), plan->d_token_id, normed_ptr, V, H);
            l0_barrier(cl);
        }
        ops::append_muse_rms_norm_bf16_l0(
            actx, cl, normed_ptr, nullptr, hidden_ptr, H, cfg_.rms_norm_eps);
    }
    l0_barrier(cl);

    // 1. All owned decoder layers in one closed command list.
    //    Fuse post_norm_residual + the next RMSNorm across every sublayer and
    //    layer boundary (saves ~102 launches + barriers per token on 52 layers).
    const auto& first_layer = layers_[static_cast<size_t>(l_begin)];
    ops::append_muse_rms_norm_bf16_l0(
        actx, cl, hidden_ptr, first_layer.input_ln_weight->data_as<bf16>(),
        normed_ptr, H, cfg_.rms_norm_eps);
    l0_barrier(cl);

    for (int i = l_begin; i < l_end; ++i) {
        const auto& layer = layers_[static_cast<size_t>(i)];
        const int local_idx = i - l_begin;
        auto& kvLayer = session.kv(static_cast<std::size_t>(local_idx));
        bf16* k_cache = kvLayer.k.data_as<bf16>();
        bf16* v_cache = kvLayer.v.data_as<bf16>();
        const int ring_rows = kvLayer.rows;
        const int window = layer.sliding ? cfg_.sliding_window : 0;

        // QKV and attention output gate share the same normalized input — no barrier between them!
        if (layer.int4_qkv_proj.valid()) {
            append_int4_gemv_l0(actx, cl, layer.int4_qkv_proj, normed_ptr, qkv_ptr);
            append_int4_gemv_l0(actx, cl, layer.int4_attn_gate_proj, normed_ptr, attn_gate_ptr);
        } else {
            append_bnb4_gemv_l0(actx, cl, *layer.qkv_proj.AsNf4(), normed_ptr, qkv_ptr);
            append_bnb4_gemv_l0(actx, cl, *layer.attn_gate_proj.AsNf4(), normed_ptr, attn_gate_ptr);
        }
        l0_barrier(cl);

        // Weightless QK norm (q_norm already folds 3.87) + optional RoPE + KV cache write.
        if (kvLayer.int8_kv && !layer.sliding && layer.ropeTheta == 0.0f &&
            headDim == 128 && plan->attn_partials != nullptr) {
            ops::append_muse_decode_prepare_qkv_global_int8_d128_ctrl_l0(
                actx, cl, q_ptr, k_ptr, v_ptr,
                layer.q_norm_weight->data_as<bf16>(),
                layer.k_norm_weight->data_as<bf16>(),
                kvLayer.k.data_as<int8_t>(), kvLayer.v.data_as<int8_t>(),
                kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                plan->d_ctrl, nHeads, nKv, ring_rows, cfg_.rms_norm_eps);
            l0_barrier(cl);

            const int gi = kvqsa_ ? kvqsa_->GlobalIndex(i) : -1;
            if (gi >= 0) {
                if (!session.kvqsa_state_) {
                    session.kvqsa_state_ = kvqsa_->CreateSessionState(ctx.queue(), session.capacity_);
                }
                if (!kvqsa_->AppendDecodeL0(
                        actx, cl, *session.kvqsa_state_, gi,
                        normed_ptr, q_ptr,
                        kvLayer.k.data_as<int8_t>(), kvLayer.v.data_as<int8_t>(),
                        kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                        plan->attn_partials, plan->d_ctrl,
                        nHeads, nKv, ring_rows)) {
                    throw std::runtime_error("MuseKvqsa13Global::AppendDecodeL0 returned false");
                }
                l0_barrier(cl);
                ops::append_muse_gi8_stage2_l0(
                    actx, cl, plan->attn_partials, attn_gate_ptr, attn_out_ptr, 1, nHeads);
            } else if (!ops::append_muse_attention_decode_global_int8_d128_ctrl_l0(
                    actx, cl, q_ptr,
                    kvLayer.k.data_as<int8_t>(), kvLayer.v.data_as<int8_t>(),
                    kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                    attn_out_ptr, attn_gate_ptr, plan->attn_partials, plan->d_ctrl,
                    nHeads, nKv, ring_rows)) {
                throw std::runtime_error("append_muse_attention_decode_global_int8_d128_ctrl_l0 returned false");
            }
            l0_barrier(cl);
        } else {
            ops::append_muse_decode_prepare_qkv_ctrl_l0(
                actx, cl, q_ptr, k_ptr, v_ptr,
                layer.q_norm_weight->data_as<bf16>(),
                layer.k_norm_weight->data_as<bf16>(),
                k_cache, v_cache, plan->d_ctrl,
                nHeads, nKv, headDim, ring_rows, kvLayer.ring,
                cfg_.rms_norm_eps, layer.ropeTheta);
            l0_barrier(cl);

            // Barrier-free 32xSG16 direct ring/linear SDPA with fused sigmoid gate.
            ops::append_muse_attention_decode_ring_ctrl_l0(
                actx, cl, q_ptr, k_cache, v_cache, attn_out_ptr, attn_gate_ptr,
                plan->attn_partials, plan->d_ctrl, nHeads, nKv, headDim, ring_rows, window);
            l0_barrier(cl);
        }

        // o_proj + fused (post-attention norm residual + pre-FFN RMSNorm).
        if (layer.int4_o_proj.valid()) {
            append_int4_gemv_l0(actx, cl, layer.int4_o_proj, attn_out_ptr, proj_out_ptr);
        } else {
            append_bnb4_gemv_l0(actx, cl, *layer.o_proj.AsNf4(), attn_out_ptr, proj_out_ptr);
        }
        l0_barrier(cl);
        ops::append_muse_post_norm_residual_and_rmsnorm_bf16_l0(
            actx, cl, hidden_ptr, proj_out_ptr,
            layer.post_attn_ln_weight->data_as<bf16>(),
            layer.pre_ff_ln_weight->data_as<bf16>(),
            normed_ptr, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
        l0_barrier(cl);

        // Fused gate_up+SwiGLU -> down_proj -> fused post-FFN norm residual (+ next norm).
        if (layer.int4_gate_up_proj.valid()) {
            append_int4_gate_up_swiglu_l0(actx, cl, layer.int4_gate_up_proj, normed_ptr, gate_ptr, FF);
        } else {
            append_bnb4_gate_up_swiglu_l0(actx, cl, *layer.gate_up_proj.AsNf4(), normed_ptr, gate_ptr, FF);
        }
        l0_barrier(cl);
        if (layer.int4_down_proj.valid()) {
            append_int4_gemv_l0(actx, cl, layer.int4_down_proj, gate_ptr, proj_out_ptr);
        } else {
            append_bnb4_gemv_l0(actx, cl, *layer.down_proj.AsNf4(), gate_ptr, proj_out_ptr);
        }
        l0_barrier(cl);
        if (i + 1 < l_end) {
            const auto& next_layer = layers_[static_cast<size_t>(i + 1)];
            ops::append_muse_post_norm_residual_and_rmsnorm_bf16_l0(
                actx, cl, hidden_ptr, proj_out_ptr,
                layer.post_ff_ln_weight->data_as<bf16>(),
                next_layer.input_ln_weight->data_as<bf16>(),
                normed_ptr, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
            l0_barrier(cl);
        } else if (want_head) {
            ops::append_muse_post_norm_residual_and_rmsnorm_bf16_l0(
                actx, cl, hidden_ptr, proj_out_ptr,
                layer.post_ff_ln_weight->data_as<bf16>(),
                final_norm_weight_->data_as<bf16>(),
                normed_ptr, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
            l0_barrier(cl);
        } else {
            ops::append_muse_post_norm_residual_bf16_l0(
                actx, cl, hidden_ptr, proj_out_ptr,
                layer.post_ff_ln_weight->data_as<bf16>(), H, cfg_.post_norm_eps);
        }
    }

    // 2. Last-stage LM Head + fused BF16 logits epilogue (final RMSNorm already fused above).
    if (want_head) {
        if (lm_head_nf4_enabled_) {
            const auto w_v = aurex::TensorView::make_2d(
                lm_head_nf4_weight_.data(), V, H / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(
                lm_head_nf4_absmax_.data(), V, H / 64,
                lm_head_nf4_absmax_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_1d(normed_ptr, H, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_1d(logits_ptr, V, aurex::DType::BF16);
            if (lm_head_int4sym_enabled_) {
                aurex::detail::append_gemv_int4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64, lm_head_int4sym_s4_ba_);
            } else {
                aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64, nullptr);
            }
        } else if (lm_head_q8_enabled_) {
            const auto w_v = aurex::TensorView::make_2d(
                lm_head_q8_weight_.data(), V, H, aurex::DType::I8);
            const auto s_v = aurex::TensorView::make_2d(
                lm_head_q8_scale_.data(), V, H / 64,
                lm_head_q8_scale_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
            const auto x_v = aurex::TensorView::make_2d(normed_ptr, 1, H, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(logits_ptr, 1, V, aurex::DType::BF16);
            aurex::detail::append_gemv_w8a16_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, 64);
        } else {
            const Tensor* lm_head_weight =
                dense_lm_head_gemv_weight(lm_head_, V, H);
            if (!lm_head_weight) return false;
            const auto w_v = aurex::TensorView::make_2d(
                const_cast<void*>(lm_head_weight->data()), V, H, aurex::DType::BF16);
            const auto x_v = aurex::TensorView::make_1d(normed_ptr, H, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_1d(logits_ptr, V, aurex::DType::BF16);
            aurex::detail::append_gemv_bf16_l0(actx, cl, w_v, x_v, y_v);
        }
        l0_barrier(cl);
        ops::append_muse_logits_scale_softcap_bf16_l0(
            actx, cl, logits_ptr, static_cast<int64_t>(V),
            cfg_.output_multiplier, cfg_.final_logit_softcapping);
        const bool want_argmax = aila::env::read_flag("AILA_MUSE_L0_HEAD_ARGMAX", true);
        if (want_argmax) {
            // 5 * kArgmaxGroups (5 * 64 = 320 int32s) in Aurex hybrid_decode_ops.cpp.
            plan->d_argmax_scratch = static_cast<int32_t*>(alloc_dev(320 * sizeof(int32_t)));
            plan->d_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
                alloc_dev(sizeof(aurex::ArgmaxMarginResult)));
            plan->h_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
                alloc_host(sizeof(aurex::ArgmaxMarginResult)));
            std::memset(plan->h_argmax_out, 0, sizeof(aurex::ArgmaxMarginResult));
            plan->head_argmax_enabled = true;
            l0_barrier(cl);
            aurex::detail::append_argmax_margin_rows_bf16_l0(
                actx, cl, logits_ptr, plan->d_argmax_scratch,
                plan->d_argmax_out, plan->h_argmax_out, /*rows=*/1, V);
        }
    }

    if (plan->relay_out_host && plan->relay_out_dev && plan->relay_bytes > 0) {
        l0_barrier(cl);
        l0_check(zeCommandListAppendMemoryCopy(
                     cl, plan->relay_out_host, plan->relay_out_dev, plan->relay_bytes,
                     nullptr, 0, nullptr),
                 "relay D2H");
    }

    l0_barrier(cl, plan->ev_done);
    l0_check(zeCommandListClose(cl), "zeCommandListClose");
    session.l0_plan_ = std::move(plan);
    ++session.l0PlanCompileCount_;

    AILA_LOG_INFO("[MuseGlimmer L0Decode] compiled stage layers=[%d,%d) input_hidden=%d emit_logits=%d "
                   "host_embed=%d head=%s relay_in=%d relay_out=%d argmax=%d",
                   l_begin, l_end, input_is_hidden ? 1 : 0, emit_logits ? 1 : 0,
                   (!input_is_hidden && embed_host_.valid()) ? 1 : 0,
                   lm_head_int4sym_enabled_ ? "int4sym" : (lm_head_nf4_enabled_ ? "nf4" : (lm_head_q8_enabled_ ? "q8" : "bf16")),
                   session.l0_plan_->relay_in_host ? 1 : 0,
                   session.l0_plan_->relay_out_host ? 1 : 0,
                   session.l0_plan_->head_argmax_enabled ? 1 : 0);
    return true;
}

bool MuseGlimmerBnb4Backend::TryForwardL0DecodeStage(Context& ctx, Session& session,
                                                     const int* token_ids_device,
                                                     bool input_is_hidden, bool emit_logits,
                                                     int start_pos,
                                                     const int* host_token_ids,
                                                     const L0DecodeRelay* relay) {
    if (!CanUseL0DecodeStage(input_is_hidden, emit_logits)) return false;

    void* const want_relay_in_host = (relay && relay->in_hidden_dev && relay->slot_host && relay->bytes > 0)
        ? relay->slot_host : nullptr;
    void* const want_relay_out_host = (relay && relay->out_hidden_dev && relay->slot_host && relay->bytes > 0)
        ? relay->slot_host : nullptr;
    void* const want_relay_in_dev = want_relay_in_host ? relay->in_hidden_dev : nullptr;
    void* const want_relay_out_dev = want_relay_out_host ? relay->out_hidden_dev : nullptr;
    const std::size_t want_relay_bytes = (want_relay_in_host || want_relay_out_host) ? relay->bytes : 0;

    const bool want_head_argmax =
        emit_logits && stage_cfg_.is_last_stage() &&
        aila::env::read_flag("AILA_MUSE_L0_HEAD_ARGMAX", true);

    auto& actx = ctx.aurex();
    const bool need_rebuild =
        !session.l0_plan_ ||
        session.l0_plan_->actx != &actx ||
        session.l0_plan_->input_is_hidden != input_is_hidden ||
        session.l0_plan_->emit_logits != emit_logits ||
        session.l0_plan_->head_argmax_enabled != want_head_argmax ||
        session.l0_plan_->policy_epoch != policy_epoch_ ||
        session.l0_plan_->key_hidden != buf_.hidden.data() ||
        session.l0_plan_->key_normed != buf_.normed.data() ||
        session.l0_plan_->key_qkv != buf_.qkv.data() ||
        session.l0_plan_->key_attn_gate != buf_.attn_gate.data() ||
        session.l0_plan_->key_attn_out != buf_.attn_out.data() ||
        session.l0_plan_->key_proj_out != buf_.proj_out.data() ||
        session.l0_plan_->key_gate != buf_.gate.data() ||
        session.l0_plan_->key_logits != buf_.logits.data() ||
        session.l0_plan_->key_k0 != session.kv(0).k.data() ||
        session.l0_plan_->key_v0 != session.kv(0).v.data() ||
        session.l0_plan_->relay_in_host != want_relay_in_host ||
        session.l0_plan_->relay_out_host != want_relay_out_host ||
        session.l0_plan_->relay_in_dev != want_relay_in_dev ||
        session.l0_plan_->relay_out_dev != want_relay_out_dev ||
        session.l0_plan_->relay_bytes != want_relay_bytes;

    if (need_rebuild) {
        session.l0_plan_.reset();
        try {
            if (!BuildL0DecodePlan(ctx, session, input_is_hidden, emit_logits, relay)) {
                return false;
            }
        } catch (const std::exception& e) {
            AILA_LOG_WARN("[MuseGlimmer L0Decode] build failed; falling back to eager: %s", e.what());
            session.l0_plan_.reset();
            return false;
        }
    }

    auto& plan = *session.l0_plan_;
    plan.h_ctrl->step = start_pos;
    plan.h_ctrl->seq_len = start_pos + 1;

    bool drained_sycl = false;
    if (!input_is_hidden) {
        int32_t tok = 0;
        if (host_token_ids != nullptr) {
            tok = host_token_ids[0];
            ctx.clear_cached_device_token();
        } else if (!ctx.consume_cached_device_token(token_ids_device, &tok)) {
            ctx.memcpy_d2h(&tok, token_ids_device, sizeof(int32_t));
            drained_sycl = true;
        }
        if (plan.host_embed) {
            const int64_t vocab_rows = embed_host_.shape[0];
            if (tok < 0 || tok >= vocab_rows) {
                throw std::runtime_error("MuseGlimmerBnb4Backend: token id " +
                                         std::to_string(tok) + " outside embedding table");
            }
            std::memcpy(plan.h_embed_row,
                        embed_host_.ptr + static_cast<size_t>(tok) * plan.embed_row_bytes,
                        plan.embed_row_bytes);
        } else {
            *plan.h_token_id = tok;
        }
    }

    // Context::synchronize() drains only ctx.queue(), never ze_compute_queue;
    // drain once whenever SYCL work touched this backend since the last L0 replay.
    if (sycl_dirty_ && !drained_sycl) {
        ctx.synchronize();
    }
    sycl_dirty_ = false;

    l0_check(zeEventHostReset(plan.ev_done), "zeEventHostReset");
    ze_command_queue_handle_t comp_q = actx.ze_compute_queue();
    l0_check(zeCommandQueueExecuteCommandLists(comp_q, 1, &plan.cl, nullptr),
             "zeCommandQueueExecuteCommandLists");
    l0_check(zeEventHostSynchronize(plan.ev_done, UINT64_MAX), "zeEventHostSynchronize");
    if (plan.head_argmax_enabled && plan.h_argmax_out) {
        last_l0_argmax_[0] = plan.h_argmax_out[0];
        last_l0_argmax_rows_ = 1;
    } else {
        last_l0_argmax_rows_ = 0;
    }
    return true;
}

// =========================================================================
// C1k: Multi-row Level Zero Verify Command Lists (rows in [2..16], INT4Sym)
// Eliminates ~1000+ eager SYCL submissions per verify step across 52 layers.
// =========================================================================
struct MuseGlimmerBnb4Backend::L0VerifyPlan {
    static constexpr size_t kMaxSlots = 16;
    struct Entry {
        ze_command_list_handle_t cl = nullptr;
        int rows = 0;
        bool input_is_hidden = false;
        bool emit_logits = false;
        bool emit_all_rows_logits = false;
        bool dflash_capture = false;
        const void* capture_dst = nullptr;
        const void* capture_caps = nullptr;
        int capture_taps = 0;
        uint64_t policy_epoch = 0;
        const void* key_hidden = nullptr;
        const void* key_normed = nullptr;
        const void* key_qkv = nullptr;
        const void* key_q = nullptr;
        const void* key_attn_gate = nullptr;
        const void* key_attn_out = nullptr;
        const void* key_proj_out = nullptr;
        const void* key_gate = nullptr;
        const void* key_logits = nullptr;
        const void* key_k0 = nullptr;
        const void* key_v0 = nullptr;
        uint64_t last_used = 0;
    };

    aurex::Context* actx = nullptr;
    ze_event_pool_handle_t ev_pool = nullptr;
    ze_event_handle_t ev_done = nullptr;
    aurex::GraphControl* d_ctrl = nullptr;
    aurex::GraphControl* h_ctrl = nullptr;
    ops::MuseTreeVerifyCtrl* d_tree = nullptr;
    ops::MuseTreeVerifyCtrl* h_tree = nullptr;
    bf16* h_embed_rows = nullptr; // [16, H] pinned host staging
    size_t embed_row_bytes = 0;
    float* attn_partials = nullptr;
    float* splitk_part_scratch = nullptr;
    size_t splitk_part_bytes = 0;
    float* splitk_down_scratch = nullptr; // Dedicated SplitK buffer (avoids L2 thrash with gu_v)
    uint64_t* h_prof_ts = nullptr;
    double prof_tick_ns = 0.0;
    int prof_steps = 0;
    double prof_sum[10]{};
    uint64_t clock = 0;
    std::array<Entry, kMaxSlots> entries{};

    ~L0VerifyPlan() {
        if (actx && actx->ze_compute_queue() && ev_done) {
            try { (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX); } catch (...) {}
        }
        for (auto& e : entries) {
            if (e.cl) { zeCommandListDestroy(e.cl); e.cl = nullptr; }
        }
        if (ev_done) { zeEventDestroy(ev_done); ev_done = nullptr; }
        if (ev_pool) { zeEventPoolDestroy(ev_pool); ev_pool = nullptr; }
        if (actx && actx->ze_context()) {
            auto zctx = actx->ze_context();
            if (d_ctrl) { zeMemFree(zctx, d_ctrl); d_ctrl = nullptr; }
            if (h_ctrl) { zeMemFree(zctx, h_ctrl); h_ctrl = nullptr; }
            if (d_tree) { zeMemFree(zctx, d_tree); d_tree = nullptr; }
            if (h_tree) { zeMemFree(zctx, h_tree); h_tree = nullptr; }
            if (h_embed_rows) { zeMemFree(zctx, h_embed_rows); h_embed_rows = nullptr; }
            if (attn_partials) { zeMemFree(zctx, attn_partials); attn_partials = nullptr; }
            if (splitk_part_scratch) { zeMemFree(zctx, splitk_part_scratch); splitk_part_scratch = nullptr; }
            if (splitk_down_scratch) { zeMemFree(zctx, splitk_down_scratch); splitk_down_scratch = nullptr; }
            if (h_prof_ts) { zeMemFree(zctx, h_prof_ts); h_prof_ts = nullptr; }
        }
    }
};

void MuseGlimmerBnb4Backend::L0VerifyPlanDeleter::operator()(L0VerifyPlan* p) const noexcept {
    delete p;
}

bool MuseGlimmerBnb4Backend::TryForwardL0VerifyStage(Context& ctx, Session& session,
                                                     const int* token_ids_device,
                                                     int rows, bool input_is_hidden,
                                                     bool emit_logits, bool emit_all_rows_logits,
                                                     int start_pos,
                                                     const int* host_token_ids,
                                                     const ops::MuseTreeVerifyCtrl* tree_ctrl) {
    static const bool s_enabled = aila::env::read_flag("AILA_MUSE_VERIFY_GRAPH", true);
    if (!s_enabled) return false;
    if (!is_int4sym_ || rows < 2 || rows > 16) return false;
    if (cfg_.head_dim != 128 || cfg_.num_key_value_heads <= 0 ||
        cfg_.num_attention_heads != cfg_.num_key_value_heads * 16) {
        return false;
    }
    if ((hidden_size_ & 7) != 0) return false;
    if (!input_is_hidden && (!stage_cfg_.is_first_stage() || !embed_host_.valid())) return false;
    const bool want_head = stage_cfg_.is_last_stage() && emit_logits;
    if (want_head && (!emit_all_rows_logits || !final_norm_weight_ ||
                      (!lm_head_nf4_enabled_ && !lm_head_q8_enabled_))) {
        return false;
    }
    const bool dflash_capture = (dflash2_capture_.aux_hidden_concat_dev != nullptr &&
                                 dflash2_capture_.capture_layer_indices != nullptr);
    if (dflash_capture && dflash2_capture_.aux_row_offset != 0) return false;
    if (dflash_capture && dflash2_capture_.aux_max_rows < rows) return false;

    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    if (l_end <= l_begin) return false;
    for (int i = l_begin; i < l_end; ++i) {
        const auto& layer = layers_[static_cast<size_t>(i)];
        if (!layer.input_ln_weight || !layer.pre_ff_ln_weight ||
            !layer.post_attn_ln_weight || !layer.post_ff_ln_weight ||
            !layer.q_norm_weight || !layer.k_norm_weight) {
            return false;
        }
        if (!int4_proj_l0_eligible(layer.int4_qkv_proj) ||
            !int4_proj_l0_eligible(layer.int4_attn_gate_proj) ||
            !int4_proj_l0_eligible(layer.int4_o_proj) ||
            !int4_proj_l0_eligible(layer.int4_gate_up_proj) ||
            !int4_proj_l0_eligible(layer.int4_down_proj)) {
            return false;
        }
    }

    auto& actx = ctx.aurex();
    if (!actx.ze_compute_queue() || !actx.ze_context() || !actx.ze_device()) return false;

    if (!session.l0_verify_plan_ || session.l0_verify_plan_->actx != &actx) {
        session.l0_verify_plan_.reset();
        auto plan = std::unique_ptr<L0VerifyPlan, L0VerifyPlanDeleter>(new L0VerifyPlan());
        plan->actx = &actx;
        plan->embed_row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
        auto zctx = actx.ze_context();
        auto zdev = actx.ze_device();
        auto alloc_dev = [&](size_t bytes) -> void* {
            ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
            void* p = nullptr;
            l0_check(zeMemAllocDevice(zctx, &dd, bytes, 64, zdev, &p), "L0Verify zeMemAllocDevice");
            return p;
        };
        auto alloc_host = [&](size_t bytes) -> void* {
            ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
            void* p = nullptr;
            l0_check(zeMemAllocHost(zctx, &hd, bytes, 64, &p), "L0Verify zeMemAllocHost");
            return p;
        };
        plan->d_ctrl = static_cast<aurex::GraphControl*>(alloc_dev(sizeof(aurex::GraphControl)));
        plan->h_ctrl = static_cast<aurex::GraphControl*>(alloc_host(sizeof(aurex::GraphControl)));
        plan->d_tree = static_cast<ops::MuseTreeVerifyCtrl*>(alloc_dev(sizeof(ops::MuseTreeVerifyCtrl)));
        plan->h_tree = static_cast<ops::MuseTreeVerifyCtrl*>(alloc_host(sizeof(ops::MuseTreeVerifyCtrl)));
        if (plan->h_tree) *plan->h_tree = ops::MuseTreeVerifyCtrl{};
        std::memset(plan->h_ctrl, 0, sizeof(aurex::GraphControl));
        if (!input_is_hidden) {
            plan->h_embed_rows = static_cast<bf16*>(alloc_host(16u * plan->embed_row_bytes));
        }
        plan->attn_partials = static_cast<float*>(
            alloc_dev(ops::muse_attn_verify_partials_bytes(16, cfg_.num_attention_heads, 128)));
        // Largest SplitK=4 target projection: grid_n <= 64 -> N <= 8192, M <= 16, SK=4, float.
        plan->splitk_part_bytes = static_cast<size_t>(4) * 16u * 8192u * sizeof(float);
        plan->splitk_part_scratch = static_cast<float*>(alloc_dev(plan->splitk_part_bytes));
        plan->splitk_down_scratch = static_cast<float*>(alloc_dev(plan->splitk_part_bytes));

        ze_event_pool_desc_t epd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1};
        l0_check(zeEventPoolCreate(zctx, &epd, 1, &zdev, &plan->ev_pool), "L0Verify zeEventPoolCreate");
        ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
        l0_check(zeEventCreate(plan->ev_pool, &ed, &plan->ev_done), "L0Verify zeEventCreate");
        static const bool s_vprof = aila::env::read_flag("AILA_MUSE_VERIFY_L0_PROF", false);
        if (s_vprof) {
            plan->h_prof_ts = static_cast<uint64_t*>(alloc_host(12 * sizeof(uint64_t)));
            std::memset(plan->h_prof_ts, 0, 12 * sizeof(uint64_t));
            ze_device_properties_t dp{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES, nullptr};
            if (zeDeviceGetProperties(zdev, &dp) == ZE_RESULT_SUCCESS && dp.timerResolution > 0) {
                plan->prof_tick_ns = (dp.timerResolution > 1000000ULL)
                    ? (1e9 / static_cast<double>(dp.timerResolution))
                    : static_cast<double>(dp.timerResolution);
            }
        }
        session.l0_verify_plan_ = std::move(plan);
    }

    auto& plan = *session.l0_verify_plan_;
    if (!input_is_hidden && !plan.h_embed_rows) {
        ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
        void* p = nullptr;
        l0_check(zeMemAllocHost(actx.ze_context(), &hd, 16u * plan.embed_row_bytes, 64, &p),
                 "L0Verify h_embed_rows");
        plan.h_embed_rows = static_cast<bf16*>(p);
    }

    bf16* hidden_ptr = buf_.hidden.data_as<bf16>();
    bf16* normed_ptr = buf_.normed.data_as<bf16>();
    bf16* qkv_ptr = buf_.qkv.data_as<bf16>();
    bf16* q_ptr = buf_.q.data_as<bf16>();
    bf16* attn_gate_ptr = buf_.attn_gate.data_as<bf16>();
    bf16* attn_out_ptr = buf_.attn_out.data_as<bf16>();
    bf16* proj_out_ptr = buf_.proj_out.data_as<bf16>();
    bf16* gate_ptr = buf_.gate.data_as<bf16>();
    bf16* logits_ptr = want_head ? verify_logits_bf16_.data_as<bf16>() : nullptr;
    const void* k0 = session.kv(0).k.data();
    const void* v0 = session.kv(0).v.data();
    const void* cap_dst = dflash_capture ? static_cast<const void*>(dflash2_capture_.aux_hidden_concat_dev) : nullptr;
    const void* cap_caps = dflash_capture ? static_cast<const void*>(dflash2_capture_.capture_layer_indices) : nullptr;
    const int cap_taps = dflash_capture ? static_cast<int>(dflash2_capture_.capture_layer_indices->size()) : 0;

    int slot = -1;
    for (size_t s = 0; s < L0VerifyPlan::kMaxSlots; ++s) {
        const auto& e = plan.entries[s];
        if (e.cl && e.rows == rows && e.input_is_hidden == input_is_hidden &&
            e.emit_logits == emit_logits && e.emit_all_rows_logits == emit_all_rows_logits &&
            e.dflash_capture == dflash_capture && e.capture_dst == cap_dst &&
            e.capture_caps == cap_caps && e.capture_taps == cap_taps &&
            e.policy_epoch == policy_epoch_ &&
            e.key_hidden == hidden_ptr && e.key_normed == normed_ptr &&
            e.key_qkv == qkv_ptr && e.key_q == q_ptr &&
            e.key_attn_gate == attn_gate_ptr && e.key_attn_out == attn_out_ptr &&
            e.key_proj_out == proj_out_ptr && e.key_gate == gate_ptr &&
            e.key_logits == logits_ptr && e.key_k0 == k0 && e.key_v0 == v0) {
            slot = static_cast<int>(s);
            break;
        }
    }

    if (slot < 0) {
        size_t victim = 0;
        for (size_t s = 1; s < L0VerifyPlan::kMaxSlots; ++s) {
            if (!plan.entries[s].cl) { victim = s; break; }
            if (plan.entries[s].last_used < plan.entries[victim].last_used) victim = s;
        }
        auto& entry = plan.entries[victim];
        if (entry.cl) {
            zeCommandListDestroy(entry.cl);
            entry.cl = nullptr;
        }
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        ze_command_list_handle_t cl = nullptr;
        try {
            l0_check(zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &cl), "L0Verify cmdListCreate");
            const int H = hidden_size_;
            const int FF = ff_dim_;
            const int V = cfg_.vocab_size;
            const int nHeads = cfg_.num_attention_heads;
            const int nKv = cfg_.num_key_value_heads;

            auto append_i4_proj = [&](const MuseGlimmerLayer::Int4SymProj& p, bf16* x_p, bf16* y_p) -> bool {
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(p.packed.data()), p.out_features, p.in_features / 2, aurex::DType::U8);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(p.scales.data()), p.out_features, p.in_features / p.group_size,
                    p.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto x_v = aurex::TensorView::make_2d(x_p, rows, p.in_features, aurex::DType::BF16);
                const auto y_v = aurex::TensorView::make_2d(y_p, rows, p.out_features, aurex::DType::BF16);
                return aurex::detail::append_gemm_int4_16x128_splitk_l0(
                    actx, cl, w_v, s_v, x_v, y_v, plan.splitk_down_scratch, plan.splitk_part_bytes, p.group_size, p.s4_ba);
            };
            static const bool s_sk_epilogue = aila::env::read_flag("AILA_MUSE_SPLITK_EPILOGUE", true);
            auto append_i4_proj_pnrnr = [&](const MuseGlimmerLayer::Int4SymProj& p, bf16* x_p,
                                            bf16* hid_p, const bf16* post_w_p, const bf16* next_w_p, bf16* out_norm_p) -> bool {
                if (!s_sk_epilogue) return false;
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(p.packed.data()), p.out_features, p.in_features / 2, aurex::DType::U8);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(p.scales.data()), p.out_features, p.in_features / p.group_size,
                    p.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto x_v = aurex::TensorView::make_2d(x_p, rows, p.in_features, aurex::DType::BF16);
                return aurex::detail::append_gemm_int4_16x256_splitk_post_norm_rms_l0(
                    actx, cl, w_v, s_v, x_v, hid_p, post_w_p, next_w_p, out_norm_p,
                    cfg_.post_norm_eps, cfg_.rms_norm_eps,
                    plan.splitk_down_scratch, plan.splitk_part_bytes, p.group_size, p.s4_ba);
            };
            auto append_i4_gu_swiglu = [&](const MuseGlimmerLayer::Int4SymProj& p, bf16* x_p, bf16* y_p) -> bool {
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(p.packed.data()), p.out_features, p.in_features / 2, aurex::DType::U8);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(p.scales.data()), p.out_features, p.in_features / p.group_size,
                    p.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto x_v = aurex::TensorView::make_2d(x_p, rows, p.in_features, aurex::DType::BF16);
                const auto y_v = aurex::TensorView::make_2d(y_p, rows, FF, aurex::DType::BF16);
                // C1m: Unfused BK=256 (340.6 GB/s) + vectorized SwiGLU beats fused BK=128 (238 GB/s)
                // by 1.37x (0.432 vs 0.593 ms/layer = -8.4 ms across 52 layers) with zero extra VRAM.
                const size_t gu_bytes = static_cast<size_t>(rows) * static_cast<size_t>(2 * FF) * sizeof(bf16);
                if (plan.splitk_part_scratch && plan.splitk_part_bytes >= gu_bytes &&
                    p.out_features == 2 * FF && (p.in_features & 255) == 0 && (FF & 15) == 0) {
                    const auto gu_v = aurex::TensorView::make_2d(
                        reinterpret_cast<bf16*>(plan.splitk_part_scratch), rows, 2 * FF, aurex::DType::BF16);
                    if (aurex::detail::append_gemm_int4_16x128_l0(actx, cl, w_v, s_v, x_v, gu_v, p.group_size, p.s4_ba)) {
                        l0_barrier(cl);
                        return aurex::detail::append_swiglu_rows_bf16_l0(actx, cl, gu_v, y_v);
                    }
                }
                return aurex::detail::append_gemm_int4_gate_up_swiglu_16x128_l0(
                    actx, cl, w_v, s_v, x_v, y_v, p.group_size, p.s4_ba);
            };

            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan.d_ctrl, plan.h_ctrl, sizeof(aurex::GraphControl), nullptr, 0, nullptr),
                     "L0Verify copy d_ctrl");
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan.d_tree, plan.h_tree, sizeof(ops::MuseTreeVerifyCtrl), nullptr, 0, nullptr),
                     "L0Verify copy d_tree");
            if (!input_is_hidden) {
                l0_check(zeCommandListAppendMemoryCopy(
                             cl, normed_ptr, plan.h_embed_rows,
                             static_cast<size_t>(rows) * plan.embed_row_bytes, nullptr, 0, nullptr),
                         "L0Verify copy h_embed_rows");
                l0_barrier(cl);
                ops::append_muse_rms_norm_rows_bf16_l0(
                    actx, cl, normed_ptr, nullptr, hidden_ptr, rows, H, cfg_.rms_norm_eps);
            }
            l0_barrier(cl);

            const auto& first_layer = layers_[static_cast<size_t>(l_begin)];
            ops::append_muse_rms_norm_rows_bf16_l0(
                actx, cl, hidden_ptr, first_layer.input_ln_weight->data_as<bf16>(),
                normed_ptr, rows, H, cfg_.rms_norm_eps);
            l0_barrier(cl);
            if (plan.h_prof_ts) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 0, nullptr, 0, nullptr);

            for (int i = l_begin; i < l_end; ++i) {
                const bool ts_l = (plan.h_prof_ts != nullptr) && (i == l_begin);
                const auto& layer = layers_[static_cast<size_t>(i)];
                const int local_idx = i - l_begin;
                auto& kvLayer = session.kv(static_cast<std::size_t>(local_idx));
                bf16* k_cache = kvLayer.k.data_as<bf16>();
                bf16* v_cache = kvLayer.v.data_as<bf16>();
                const int window = layer.sliding ? cfg_.sliding_window : 0;

                // C1m-2: Dual-output qkv+attn_gate in ONE L0 launch (36+32=68 WGs filling A770's 64 slots).
                const auto& pq = layer.int4_qkv_proj;
                const auto& pg = layer.int4_attn_gate_proj;
                const auto wq_v = aurex::TensorView::make_2d(
                    const_cast<void*>(pq.packed.data()), pq.out_features, pq.in_features / 2, aurex::DType::U8);
                const auto sq_v = aurex::TensorView::make_2d(
                    const_cast<void*>(pq.scales.data()), pq.out_features, pq.in_features / pq.group_size,
                    pq.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto cq_v = aurex::TensorView::make_2d(qkv_ptr, rows, pq.out_features, aurex::DType::BF16);
                const auto wg_v = aurex::TensorView::make_2d(
                    const_cast<void*>(pg.packed.data()), pg.out_features, pg.in_features / 2, aurex::DType::U8);
                const auto sg_v = aurex::TensorView::make_2d(
                    const_cast<void*>(pg.scales.data()), pg.out_features, pg.in_features / pg.group_size,
                    pg.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto cg_v = aurex::TensorView::make_2d(attn_gate_ptr, rows, pg.out_features, aurex::DType::BF16);
                const auto xn_v = aurex::TensorView::make_2d(normed_ptr, rows, pq.in_features, aurex::DType::BF16);
                if (!aurex::detail::append_gemm_int4_dual_16x256_l0(
                        actx, cl, wq_v, sq_v, cq_v, wg_v, sg_v, cg_v, xn_v, pq.group_size, pq.s4_ba && pg.s4_ba)) {
                    if (!append_i4_proj(pq, normed_ptr, qkv_ptr) ||
                        !append_i4_proj(pg, normed_ptr, attn_gate_ptr)) {
                        throw std::runtime_error("append_i4_proj(qkv/gate) returned false");
                    }
                }
                l0_barrier(cl);
                if (ts_l) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 1, nullptr, 0, nullptr);

                if (kvLayer.int8_kv && !layer.sliding && layer.ropeTheta == 0.0f) {
                    ops::append_muse_verify_prepare_qkv_global_int8_d128_ctrl_l0(
                        actx, cl, qkv_ptr, q_ptr,
                        layer.q_norm_weight->data_as<bf16>(),
                        layer.k_norm_weight->data_as<bf16>(),
                        kvLayer.k.data_as<int8_t>(), kvLayer.v.data_as<int8_t>(),
                        kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                        plan.d_ctrl, rows, nHeads, nKv, kvLayer.rows, cfg_.rms_norm_eps);
                    l0_barrier(cl);
                    if (ts_l) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 2, nullptr, 0, nullptr);

                    const int gi = kvqsa_ ? kvqsa_->GlobalIndex(i) : -1;
                    if (gi >= 0) {
                        if (!session.kvqsa_state_) {
                            session.kvqsa_state_ = kvqsa_->CreateSessionState(ctx.queue(), session.capacity_);
                        }
                        if (!kvqsa_->AppendVerifyL0(
                                actx, cl, *session.kvqsa_state_, gi,
                                normed_ptr, q_ptr,
                                kvLayer.k.data_as<int8_t>(), kvLayer.v.data_as<int8_t>(),
                                kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                                plan.attn_partials, plan.d_ctrl,
                                rows, nHeads, nKv, kvLayer.rows, plan.d_tree)) {
                            throw std::runtime_error("MuseKvqsa13Global::AppendVerifyL0 returned false");
                        }
                        l0_barrier(cl);
                        ops::append_muse_gi8_stage2_l0(
                            actx, cl, plan.attn_partials, attn_gate_ptr, attn_out_ptr, rows, nHeads);
                    } else if (!ops::append_muse_attention_verify_global_int8_d128_ctrl_l0(
                            actx, cl, q_ptr,
                            kvLayer.k.data_as<int8_t>(), kvLayer.v.data_as<int8_t>(),
                            kvLayer.k_scale.data_as<float>(), kvLayer.v_scale.data_as<float>(),
                            attn_gate_ptr, attn_out_ptr, plan.attn_partials, plan.d_ctrl,
                            rows, nHeads, nKv, kvLayer.rows, plan.d_tree)) {
                        throw std::runtime_error("append_muse_attention_verify_global_int8_d128_ctrl_l0 returned false");
                    }
                    l0_barrier(cl);
                    if (ts_l) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 3, nullptr, 0, nullptr);
                } else {
                    ops::append_muse_verify_prepare_qkv_d128_ctrl_l0(
                        actx, cl, qkv_ptr, q_ptr,
                        layer.q_norm_weight->data_as<bf16>(),
                        layer.k_norm_weight->data_as<bf16>(),
                        k_cache, v_cache, plan.d_ctrl,
                        rows, nHeads, nKv, kvLayer.rows, kvLayer.ring,
                        cfg_.rms_norm_eps, layer.ropeTheta, plan.d_tree);
                    l0_barrier(cl);
                    if (ts_l) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 2, nullptr, 0, nullptr);

                    if (!ops::append_muse_attention_verify_gqa16_ctrl_l0(
                            actx, cl, q_ptr, k_cache, v_cache, attn_gate_ptr, attn_out_ptr,
                            plan.attn_partials, plan.d_ctrl,
                            rows, nHeads, nKv, 128, kvLayer.rows, window, kvLayer.ring, plan.d_tree)) {
                        throw std::runtime_error("append_muse_attention_verify_gqa16_ctrl_l0 returned false");
                    }
                    l0_barrier(cl);
                    if (ts_l) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 3, nullptr, 0, nullptr);
                }

                const bool fused_o_n1 = append_i4_proj_pnrnr(
                    layer.int4_o_proj, attn_out_ptr, hidden_ptr,
                    layer.post_attn_ln_weight->data_as<bf16>(),
                    layer.pre_ff_ln_weight->data_as<bf16>(),
                    normed_ptr);
                if (!fused_o_n1) {
                    if (!append_i4_proj(layer.int4_o_proj, attn_out_ptr, proj_out_ptr)) {
                        throw std::runtime_error("append_i4_proj(o_proj) returned false");
                    }
                    l0_barrier(cl);
                    if (ts_l) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 4, nullptr, 0, nullptr);

                    ops::append_muse_post_norm_residual_and_rmsnorm_rows_bf16_l0(
                        actx, cl, hidden_ptr, proj_out_ptr,
                        layer.post_attn_ln_weight->data_as<bf16>(),
                        layer.pre_ff_ln_weight->data_as<bf16>(),
                        normed_ptr, rows, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
                } else if (ts_l) {
                    (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 4, nullptr, 0, nullptr);
                }
                l0_barrier(cl);
                if (ts_l) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 5, nullptr, 0, nullptr);

                if (!append_i4_gu_swiglu(layer.int4_gate_up_proj, normed_ptr, gate_ptr)) {
                    throw std::runtime_error("append_i4_gu_swiglu returned false");
                }
                l0_barrier(cl);
                if (ts_l) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 6, nullptr, 0, nullptr);

                const bf16* next_ln_w = (i + 1 < l_end)
                    ? layers_[static_cast<size_t>(i + 1)].input_ln_weight->data_as<bf16>()
                    : (want_head ? final_norm_weight_->data_as<bf16>() : nullptr);
                const bool fused_dn_n2 = next_ln_w && append_i4_proj_pnrnr(
                    layer.int4_down_proj, gate_ptr, hidden_ptr,
                    layer.post_ff_ln_weight->data_as<bf16>(),
                    next_ln_w, normed_ptr);
                if (!fused_dn_n2) {
                    if (!append_i4_proj(layer.int4_down_proj, gate_ptr, proj_out_ptr)) {
                        throw std::runtime_error("append_i4_proj(down_proj) returned false");
                    }
                    l0_barrier(cl);
                    if (ts_l) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 7, nullptr, 0, nullptr);

                    if (i + 1 < l_end) {
                        const auto& next_layer = layers_[static_cast<size_t>(i + 1)];
                        ops::append_muse_post_norm_residual_and_rmsnorm_rows_bf16_l0(
                            actx, cl, hidden_ptr, proj_out_ptr,
                            layer.post_ff_ln_weight->data_as<bf16>(),
                            next_layer.input_ln_weight->data_as<bf16>(),
                            normed_ptr, rows, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
                    } else if (want_head) {
                        ops::append_muse_post_norm_residual_and_rmsnorm_rows_bf16_l0(
                            actx, cl, hidden_ptr, proj_out_ptr,
                            layer.post_ff_ln_weight->data_as<bf16>(),
                            final_norm_weight_->data_as<bf16>(),
                            normed_ptr, rows, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
                    } else {
                        ops::append_muse_post_norm_residual_rows_bf16_l0(
                            actx, cl, hidden_ptr, proj_out_ptr,
                            layer.post_ff_ln_weight->data_as<bf16>(),
                            rows, H, cfg_.post_norm_eps);
                    }
                } else if (ts_l) {
                    (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 7, nullptr, 0, nullptr);
                }
                l0_barrier(cl);
                if (ts_l) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 8, nullptr, 0, nullptr);

                if (dflash_capture) {
                    const auto& caps = *dflash2_capture_.capture_layer_indices;
                    for (int tap = 0; tap < static_cast<int>(caps.size()); ++tap) {
                        if (caps[static_cast<size_t>(tap)] == i + 1) {
                            ops::append_muse_dflash2_scatter_tap_bf16_l0(
                                actx, cl, hidden_ptr, dflash2_capture_.aux_hidden_concat_dev,
                                rows, H, static_cast<int>(caps.size()), tap);
                            l0_barrier(cl);
                            break;
                        }
                    }
                }
            }

            if (plan.h_prof_ts) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 9, nullptr, 0, nullptr);
            if (want_head) {
                if (lm_head_nf4_enabled_) {
                    const auto w_v = aurex::TensorView::make_2d(
                        lm_head_nf4_weight_.data(), V, H / 2, aurex::DType::U8);
                    const auto s_v = aurex::TensorView::make_2d(
                        lm_head_nf4_absmax_.data(), V, H / 64,
                        lm_head_nf4_absmax_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                    const auto x_v = aurex::TensorView::make_2d(normed_ptr, rows, H, aurex::DType::BF16);
                    const auto y_v = aurex::TensorView::make_2d(logits_ptr, rows, V, aurex::DType::BF16);
                    const bool used_16 = lm_head_int4sym_enabled_
                        ? ((rows >= 2) && aurex::detail::append_gemm_int4_16x128_l0(actx, cl, w_v, s_v, x_v, y_v, 64, lm_head_int4sym_s4_ba_))
                        : ((rows >= 5) && aurex::detail::append_gemm_nf4_16x128_l0(actx, cl, w_v, s_v, x_v, y_v, 64));
                    if (!used_16) {
                        for (int off = 0; off < rows; off += 4) {
                            const int chunk = std::min(4, rows - off);
                            const auto xc = aurex::TensorView::make_2d(normed_ptr + static_cast<size_t>(off) * H, chunk, H, aurex::DType::BF16);
                            const auto yc = aurex::TensorView::make_2d(logits_ptr + static_cast<size_t>(off) * V, chunk, V, aurex::DType::BF16);
                            if (lm_head_int4sym_enabled_) {
                                aurex::detail::append_gemv_int4_bf16_l0(actx, cl, w_v, s_v, xc, yc, 64, lm_head_int4sym_s4_ba_);
                            } else {
                                aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, xc, yc, 64, nullptr);
                            }
                        }
                    }
                } else {
                    const auto w_v = aurex::TensorView::make_2d(
                        lm_head_q8_weight_.data(), V, H, aurex::DType::I8);
                    const auto s_v = aurex::TensorView::make_2d(
                        lm_head_q8_scale_.data(), V, H / 64,
                        lm_head_q8_scale_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                    for (int off = 0; off < rows; off += 4) {
                        const int chunk = std::min(4, rows - off);
                        const auto xc = aurex::TensorView::make_2d(normed_ptr + static_cast<size_t>(off) * H, chunk, H, aurex::DType::BF16);
                        const auto yc = aurex::TensorView::make_2d(logits_ptr + static_cast<size_t>(off) * V, chunk, V, aurex::DType::BF16);
                        aurex::detail::append_gemv_w8a16_bf16_l0(actx, cl, w_v, s_v, xc, yc, 64);
                    }
                }
                l0_barrier(cl);
                ops::append_muse_logits_scale_softcap_bf16_l0(
                    actx, cl, logits_ptr, static_cast<int64_t>(rows) * static_cast<int64_t>(V),
                    cfg_.output_multiplier, cfg_.final_logit_softcapping);
            }
            if (plan.h_prof_ts) (void)zeCommandListAppendWriteGlobalTimestamp(cl, plan.h_prof_ts + 10, nullptr, 0, nullptr);

            l0_barrier(cl, plan.ev_done);
            l0_check(zeCommandListClose(cl), "L0Verify zeCommandListClose");
        } catch (const std::exception& ex) {
            if (cl) zeCommandListDestroy(cl);
            AILA_LOG_WARN("[MuseGlimmer L0Verify] build failed (rows=%d layers=[%d,%d)), falling back to eager: %s",
                          rows, l_begin, l_end, ex.what());
            return false;
        }

        entry.cl = cl;
        entry.rows = rows;
        entry.input_is_hidden = input_is_hidden;
        entry.emit_logits = emit_logits;
        entry.emit_all_rows_logits = emit_all_rows_logits;
        entry.dflash_capture = dflash_capture;
        entry.capture_dst = cap_dst;
        entry.capture_caps = cap_caps;
        entry.capture_taps = cap_taps;
        entry.policy_epoch = policy_epoch_;
        entry.key_hidden = hidden_ptr;
        entry.key_normed = normed_ptr;
        entry.key_qkv = qkv_ptr;
        entry.key_q = q_ptr;
        entry.key_attn_gate = attn_gate_ptr;
        entry.key_attn_out = attn_out_ptr;
        entry.key_proj_out = proj_out_ptr;
        entry.key_gate = gate_ptr;
        entry.key_logits = logits_ptr;
        entry.key_k0 = k0;
        entry.key_v0 = v0;
        slot = static_cast<int>(victim);
        AILA_LOG_INFO("[MuseGlimmer L0Verify] compiled stage layers=[%d,%d) rows=%d input_hidden=%d emit_logits=%d capture=%d head=%s",
                      l_begin, l_end, rows, input_is_hidden ? 1 : 0, emit_logits ? 1 : 0,
                      dflash_capture ? 1 : 0,
                      lm_head_int4sym_enabled_ ? "int4sym" : (lm_head_nf4_enabled_ ? "nf4" : "q8"));
    }

    auto& active = plan.entries[static_cast<size_t>(slot)];
    active.last_used = ++plan.clock;
    plan.h_ctrl->step = start_pos;
    plan.h_ctrl->seq_len = start_pos + rows;
    if (plan.h_tree) {
        if (tree_ctrl && tree_ctrl->active) *plan.h_tree = *tree_ctrl;
        else plan.h_tree->active = 0;
    }

    bool drained_sycl = false;
    if (!input_is_hidden) {
        int32_t tmp_ids[16]{};
        const int32_t* ids_src = host_token_ids;
        if (!ids_src) {
            ctx.memcpy_d2h(tmp_ids, token_ids_device, static_cast<size_t>(rows) * sizeof(int32_t));
            drained_sycl = true;
            ids_src = tmp_ids;
        }
        const int64_t vocab_rows = embed_host_.shape[0];
        for (int r = 0; r < rows; ++r) {
            const int32_t tok = ids_src[r];
            if (tok < 0 || tok >= vocab_rows) {
                throw std::runtime_error("MuseGlimmerBnb4Backend: verify token id out of range");
            }
            std::memcpy(plan.h_embed_rows + static_cast<size_t>(r) * static_cast<size_t>(hidden_size_),
                        embed_host_.ptr + static_cast<size_t>(tok) * plan.embed_row_bytes,
                        plan.embed_row_bytes);
        }
    }

    if (sycl_dirty_ && !drained_sycl) {
        ctx.synchronize();
    }
    sycl_dirty_ = false;

    l0_check(zeEventHostReset(plan.ev_done), "L0Verify zeEventHostReset");
    l0_check(zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), 1, &active.cl, nullptr),
             "L0Verify zeCommandQueueExecuteCommandLists");
    l0_check(zeEventHostSynchronize(plan.ev_done, UINT64_MAX), "L0Verify zeEventHostSynchronize");
    if (plan.h_prof_ts && plan.prof_tick_ns > 0.0 && rows == 16) {
        const double ms = plan.prof_tick_ns * 1e-6;
        for (int k = 0; k < 8; ++k) {
            plan.prof_sum[k] += static_cast<double>(plan.h_prof_ts[k + 1] - plan.h_prof_ts[k]) * ms;
        }
        plan.prof_sum[8] += static_cast<double>(plan.h_prof_ts[9] - plan.h_prof_ts[0]) * ms;
        plan.prof_sum[9] += static_cast<double>(plan.h_prof_ts[10] - plan.h_prof_ts[9]) * ms;
        plan.prof_steps += 1;
        if (plan.prof_steps == 20 || plan.prof_steps % 60 == 0) {
            const double inv = 1.0 / static_cast<double>(plan.prof_steps);
            AILA_LOG_INFO("[MuseVerify L0Prof] layers=[%d,%d) steps=%d avg_ms(L0:qkvg=%.3f prep=%.3f attn=%.3f o=%.3f n1=%.3f gu=%.3f dn=%.3f n2=%.3f | bb=%.3f head=%.3f tot=%.3f)",
                          l_begin, l_end, plan.prof_steps,
                          plan.prof_sum[0] * inv, plan.prof_sum[1] * inv, plan.prof_sum[2] * inv, plan.prof_sum[3] * inv,
                          plan.prof_sum[4] * inv, plan.prof_sum[5] * inv, plan.prof_sum[6] * inv, plan.prof_sum[7] * inv,
                          plan.prof_sum[8] * inv, plan.prof_sum[9] * inv, (plan.prof_sum[8] + plan.prof_sum[9]) * inv);
        }
    }
    return true;
}

// =========================================================================
// C2-b: Multi-session Level Zero Decode Batch Command List (B=2..4, INT4Sym)
// Reuses C1m-2 BK=256 + dual qkv+attn_gate + unfused mlp_gu+SwiGLU + per-row
// control blocks to eliminate ~1000+ eager SYCL launches per batch step.
// =========================================================================
struct MuseGlimmerBnb4Backend::L0BatchPlan {
    static constexpr int kMaxBatch = 16;
    struct Entry {
        ze_command_list_handle_t cl = nullptr;
        int batch_size = 0;
        bool input_is_hidden = false;
        bool emit_logits = false;
        uint64_t policy_epoch = 0;
        int full_rows = 0;
        int sw_rows = 0;
        bool full_ring = false;
        bool full_int8 = false;
        bool sw_ring = false;
        const void* key_hidden = nullptr;
        const void* key_normed = nullptr;
        const void* key_qkv = nullptr;
        const void* key_attn_gate = nullptr;
        const void* key_attn_out = nullptr;
        const void* key_proj_out = nullptr;
        const void* key_gate = nullptr;
        const void* key_logits = nullptr;
        uint64_t last_used = 0;
    };

    aurex::Context* actx = nullptr;
    ze_event_pool_handle_t ev_pool = nullptr;
    ze_event_handle_t ev_done = nullptr;
    aurex::GraphControl* d_ctrl = nullptr; // [kMaxBatch]
    aurex::GraphControl* h_ctrl = nullptr; // [kMaxBatch]
    int n_layers = 0;
    bf16** d_k_ptrs = nullptr;             // [n_layers * kMaxBatch]
    bf16** h_k_ptrs = nullptr;             // [n_layers * kMaxBatch]
    bf16** d_v_ptrs = nullptr;             // [n_layers * kMaxBatch]
    bf16** h_v_ptrs = nullptr;             // [n_layers * kMaxBatch]
    float** d_ks_ptrs = nullptr;           // [n_layers * kMaxBatch] (global INT8 KV)
    float** h_ks_ptrs = nullptr;           // [n_layers * kMaxBatch]
    float** d_vs_ptrs = nullptr;           // [n_layers * kMaxBatch]
    float** h_vs_ptrs = nullptr;           // [n_layers * kMaxBatch]
    bf16* h_embed_rows = nullptr;          // [kMaxBatch, H]
    size_t embed_row_bytes = 0;
    float* attn_partials = nullptr;        // [kMaxBatch] slices
    size_t attn_partials_stride_f32 = 0;
    bf16* gu_scratch = nullptr;            // [kMaxBatch, 2 * FF]
    size_t gu_scratch_bytes = 0;
    float* splitk_down_scratch = nullptr;
    size_t splitk_down_bytes = 0;
    uint64_t clock = 0;
    std::array<Entry, 16> entries{};

    ~L0BatchPlan() {
        if (actx && actx->ze_compute_queue() && ev_done) {
            try { (void)zeCommandQueueSynchronize(actx->ze_compute_queue(), UINT64_MAX); } catch (...) {}
        }
        for (auto& e : entries) {
            if (e.cl) { zeCommandListDestroy(e.cl); e.cl = nullptr; }
        }
        if (ev_done) zeEventDestroy(ev_done);
        if (ev_pool) zeEventPoolDestroy(ev_pool);
        if (actx && actx->ze_context()) {
            if (d_ctrl) zeMemFree(actx->ze_context(), d_ctrl);
            if (h_ctrl) zeMemFree(actx->ze_context(), h_ctrl);
            if (d_k_ptrs) zeMemFree(actx->ze_context(), d_k_ptrs);
            if (h_k_ptrs) zeMemFree(actx->ze_context(), h_k_ptrs);
            if (d_v_ptrs) zeMemFree(actx->ze_context(), d_v_ptrs);
            if (h_v_ptrs) zeMemFree(actx->ze_context(), h_v_ptrs);
            if (d_ks_ptrs) zeMemFree(actx->ze_context(), d_ks_ptrs);
            if (h_ks_ptrs) zeMemFree(actx->ze_context(), h_ks_ptrs);
            if (d_vs_ptrs) zeMemFree(actx->ze_context(), d_vs_ptrs);
            if (h_vs_ptrs) zeMemFree(actx->ze_context(), h_vs_ptrs);
            if (h_embed_rows) zeMemFree(actx->ze_context(), h_embed_rows);
            if (attn_partials) zeMemFree(actx->ze_context(), attn_partials);
            if (gu_scratch) zeMemFree(actx->ze_context(), gu_scratch);
            if (splitk_down_scratch) zeMemFree(actx->ze_context(), splitk_down_scratch);
        }
    }
};

void MuseGlimmerBnb4Backend::L0BatchPlanDeleter::operator()(L0BatchPlan* p) const noexcept {
    delete p;
}

bool MuseGlimmerBnb4Backend::TryForwardL0BatchStage(
    Context& ctx, const std::vector<Session*>& sessions, const int* deviceTokenIds,
    bool inputIsHidden, bool emitLogits, const int* hostTokenIds) {
    static const bool s_enable = aila::env::read_flag("AILA_MUSE_BATCH_GRAPH", true);
    if (!s_enable || !is_int4sym_) return false;
    const int B = static_cast<int>(sessions.size());
    if (B < 2 || B > L0BatchPlan::kMaxBatch) return false;
    if (cfg_.head_dim != 128 || cfg_.num_attention_heads != 16 * cfg_.num_key_value_heads) return false;
    if (!inputIsHidden && !embed_host_.valid()) return false;

    const int l_begin = stage_layer_begin();
    const int l_end = stage_layer_end();
    if (l_end <= l_begin) return false;
    for (int i = l_begin; i < l_end; ++i) {
        const auto& l = layers_[static_cast<size_t>(i)];
        if (!l.int4_qkv_proj.valid() || !l.int4_attn_gate_proj.valid() ||
            !l.int4_o_proj.valid() || !l.int4_gate_up_proj.valid() ||
            !l.int4_down_proj.valid()) {
            return false;
        }
        const int local_idx = i - l_begin;
        const auto& kv0 = sessions[0]->kv(static_cast<std::size_t>(local_idx));
        if (kv0.int8_kv && (l.sliding || l.ropeTheta != 0.0f)) {
            return false;
        }
    }
    if (emitLogits && !lm_head_nf4_enabled_ && !lm_head_q8_enabled_) return false;
    if (emitLogits && !final_norm_weight_) return false;

    ensure_runtime_buffers(ctx, B);
    auto& actx = ctx.aurex();
    if (!actx.ze_context() || !actx.ze_device() || !actx.ze_compute_queue()) return false;

    if (!l0_batch_plan_) {
        auto plan = std::unique_ptr<L0BatchPlan, L0BatchPlanDeleter>(new L0BatchPlan());
        plan->actx = &actx;
        plan->embed_row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
        auto zctx = actx.ze_context();
        auto zdev = actx.ze_device();
        auto alloc_dev = [&](size_t bytes) -> void* {
            ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
            void* p = nullptr;
            l0_check(zeMemAllocDevice(zctx, &dd, bytes, 64, zdev, &p), "L0Batch zeMemAllocDevice");
            return p;
        };
        auto alloc_host = [&](size_t bytes) -> void* {
            ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
            void* p = nullptr;
            l0_check(zeMemAllocHost(zctx, &hd, bytes, 64, &p), "L0Batch zeMemAllocHost");
            return p;
        };
        const int n_stage_layers = l_end - l_begin;
        plan->n_layers = n_stage_layers;
        plan->d_ctrl = static_cast<aurex::GraphControl*>(alloc_dev(L0BatchPlan::kMaxBatch * sizeof(aurex::GraphControl)));
        plan->h_ctrl = static_cast<aurex::GraphControl*>(alloc_host(L0BatchPlan::kMaxBatch * sizeof(aurex::GraphControl)));
        std::memset(plan->h_ctrl, 0, L0BatchPlan::kMaxBatch * sizeof(aurex::GraphControl));
        const size_t ptr_table_bytes = static_cast<size_t>(n_stage_layers) * L0BatchPlan::kMaxBatch * sizeof(bf16*);
        plan->d_k_ptrs = static_cast<bf16**>(alloc_dev(ptr_table_bytes));
        plan->h_k_ptrs = static_cast<bf16**>(alloc_host(ptr_table_bytes));
        plan->d_v_ptrs = static_cast<bf16**>(alloc_dev(ptr_table_bytes));
        plan->h_v_ptrs = static_cast<bf16**>(alloc_host(ptr_table_bytes));
        plan->d_ks_ptrs = static_cast<float**>(alloc_dev(ptr_table_bytes));
        plan->h_ks_ptrs = static_cast<float**>(alloc_host(ptr_table_bytes));
        plan->d_vs_ptrs = static_cast<float**>(alloc_dev(ptr_table_bytes));
        plan->h_vs_ptrs = static_cast<float**>(alloc_host(ptr_table_bytes));
        std::memset(plan->h_k_ptrs, 0, ptr_table_bytes);
        std::memset(plan->h_v_ptrs, 0, ptr_table_bytes);
        std::memset(plan->h_ks_ptrs, 0, ptr_table_bytes);
        std::memset(plan->h_vs_ptrs, 0, ptr_table_bytes);
        if (embed_host_.valid()) {
            plan->h_embed_rows = static_cast<bf16*>(alloc_host(L0BatchPlan::kMaxBatch * plan->embed_row_bytes));
        }
        const size_t per_row_part_bytes = ops::muse_attn_ring_split_partials_bytes(cfg_.num_attention_heads, 128);
        plan->attn_partials_stride_f32 = per_row_part_bytes / sizeof(float);
        plan->attn_partials = static_cast<float*>(alloc_dev(L0BatchPlan::kMaxBatch * per_row_part_bytes));
        plan->gu_scratch_bytes = static_cast<size_t>(L0BatchPlan::kMaxBatch) * static_cast<size_t>(2 * ff_dim_) * sizeof(bf16);
        plan->gu_scratch = static_cast<bf16*>(alloc_dev(plan->gu_scratch_bytes));
        plan->splitk_down_bytes = static_cast<size_t>(4) * static_cast<size_t>(L0BatchPlan::kMaxBatch) * 8192u * sizeof(float);
        plan->splitk_down_scratch = static_cast<float*>(alloc_dev(plan->splitk_down_bytes));
        ze_event_pool_desc_t epd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1};
        l0_check(zeEventPoolCreate(zctx, &epd, 1, &zdev, &plan->ev_pool), "L0Batch zeEventPoolCreate");
        ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
        l0_check(zeEventCreate(plan->ev_pool, &ed, &plan->ev_done), "L0Batch zeEventCreate");
        l0_batch_plan_ = std::move(plan);
    }

    auto& plan = *l0_batch_plan_;
    bf16* hidden_ptr = buf_.hidden.data_as<bf16>();
    bf16* normed_ptr = buf_.normed.data_as<bf16>();
    bf16* qkv_ptr = buf_.qkv.data_as<bf16>();
    bf16* attn_gate_ptr = buf_.attn_gate.data_as<bf16>();
    bf16* attn_out_ptr = buf_.attn_out.data_as<bf16>();
    bf16* proj_out_ptr = buf_.proj_out.data_as<bf16>();
    bf16* gate_ptr = buf_.gate.data_as<bf16>();
    bf16* logits_ptr = emitLogits ? buf_.logits.data_as<bf16>() : nullptr;

    int full_rows = 0, sw_rows = 0;
    bool full_ring = false, full_int8 = false, sw_ring = false;
    bool saw_full = false, saw_sw = false;
    for (int i = l_begin; i < l_end; ++i) {
        const auto& layer = layers_[static_cast<size_t>(i)];
        const int local_idx = i - l_begin;
        const auto& kv0 = sessions[0]->kv(static_cast<std::size_t>(local_idx));
        if (layer.sliding) {
            if (kv0.int8_kv) return false;
            if (!saw_sw) { sw_rows = kv0.rows; sw_ring = kv0.ring; saw_sw = true; }
            else if (kv0.rows != sw_rows || kv0.ring != sw_ring) return false;
        } else {
            if (!saw_full) { full_rows = kv0.rows; full_ring = kv0.ring; full_int8 = kv0.int8_kv; saw_full = true; }
            else if (kv0.rows != full_rows || kv0.ring != full_ring || kv0.int8_kv != full_int8) return false;
        }
        for (int r = 1; r < B; ++r) {
            const auto& kvr = sessions[static_cast<size_t>(r)]->kv(static_cast<std::size_t>(local_idx));
            if (kvr.rows != kv0.rows || kvr.ring != kv0.ring || kvr.int8_kv != kv0.int8_kv) return false;
        }
    }

    int slot = -1;
    for (size_t s = 0; s < plan.entries.size(); ++s) {
        const auto& e = plan.entries[s];
        if (e.cl && e.batch_size == B && e.input_is_hidden == inputIsHidden &&
            e.emit_logits == emitLogits && e.policy_epoch == policy_epoch_ &&
            e.full_rows == full_rows && e.sw_rows == sw_rows &&
            e.full_ring == full_ring && e.full_int8 == full_int8 && e.sw_ring == sw_ring &&
            e.key_hidden == hidden_ptr && e.key_normed == normed_ptr &&
            e.key_qkv == qkv_ptr && e.key_attn_gate == attn_gate_ptr &&
            e.key_attn_out == attn_out_ptr && e.key_proj_out == proj_out_ptr &&
            e.key_gate == gate_ptr && e.key_logits == logits_ptr) {
            slot = static_cast<int>(s);
            break;
        }
    }

    if (slot < 0) {
        size_t victim = 0;
        for (size_t s = 1; s < plan.entries.size(); ++s) {
            if (!plan.entries[s].cl) { victim = s; break; }
            if (plan.entries[s].last_used < plan.entries[victim].last_used) victim = s;
        }
        auto& entry = plan.entries[victim];
        if (entry.cl) { zeCommandListDestroy(entry.cl); entry.cl = nullptr; }

        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        ze_command_list_handle_t cl = nullptr;
        try {
            l0_check(zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &cl), "L0Batch cmdListCreate");
            const int H = hidden_size_;
            const int FF = ff_dim_;
            const int V = cfg_.vocab_size;
            const int nHeads = cfg_.num_attention_heads;
            const int nKv = cfg_.num_key_value_heads;

            auto append_i4_proj = [&](const MuseGlimmerLayer::Int4SymProj& p, bf16* x_p, bf16* y_p) -> bool {
                const auto w_v = aurex::TensorView::make_2d(
                    const_cast<void*>(p.packed.data()), p.out_features, p.in_features / 2, aurex::DType::U8);
                const auto s_v = aurex::TensorView::make_2d(
                    const_cast<void*>(p.scales.data()), p.out_features, p.in_features / p.group_size,
                    p.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto x_v = aurex::TensorView::make_2d(x_p, B, p.in_features, aurex::DType::BF16);
                const auto y_v = aurex::TensorView::make_2d(y_p, B, p.out_features, aurex::DType::BF16);
                return aurex::detail::append_gemm_int4_16x128_splitk_l0(
                    actx, cl, w_v, s_v, x_v, y_v, plan.splitk_down_scratch, plan.splitk_down_bytes, p.group_size, p.s4_ba);
            };

            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan.d_ctrl, plan.h_ctrl,
                         static_cast<size_t>(B) * sizeof(aurex::GraphControl), nullptr, 0, nullptr),
                     "L0Batch copy d_ctrl");
            const size_t ptr_copy_bytes = static_cast<size_t>(plan.n_layers) * L0BatchPlan::kMaxBatch * sizeof(bf16*);
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan.d_k_ptrs, plan.h_k_ptrs, ptr_copy_bytes, nullptr, 0, nullptr),
                     "L0Batch copy d_k_ptrs");
            l0_check(zeCommandListAppendMemoryCopy(
                         cl, plan.d_v_ptrs, plan.h_v_ptrs, ptr_copy_bytes, nullptr, 0, nullptr),
                     "L0Batch copy d_v_ptrs");
            if (full_int8) {
                l0_check(zeCommandListAppendMemoryCopy(
                             cl, plan.d_ks_ptrs, plan.h_ks_ptrs, ptr_copy_bytes, nullptr, 0, nullptr),
                         "L0Batch copy d_ks_ptrs");
                l0_check(zeCommandListAppendMemoryCopy(
                             cl, plan.d_vs_ptrs, plan.h_vs_ptrs, ptr_copy_bytes, nullptr, 0, nullptr),
                         "L0Batch copy d_vs_ptrs");
            }
            if (!inputIsHidden) {
                l0_check(zeCommandListAppendMemoryCopy(
                             cl, normed_ptr, plan.h_embed_rows,
                             static_cast<size_t>(B) * plan.embed_row_bytes, nullptr, 0, nullptr),
                         "L0Batch copy h_embed_rows");
                l0_barrier(cl);
                ops::append_muse_rms_norm_rows_bf16_l0(
                    actx, cl, normed_ptr, nullptr, hidden_ptr, B, H, cfg_.rms_norm_eps);
            }
            l0_barrier(cl);

            const auto& first_layer = layers_[static_cast<size_t>(l_begin)];
            ops::append_muse_rms_norm_rows_bf16_l0(
                actx, cl, hidden_ptr, first_layer.input_ln_weight->data_as<bf16>(),
                normed_ptr, B, H, cfg_.rms_norm_eps);
            l0_barrier(cl);

            for (int i = l_begin; i < l_end; ++i) {
                const auto& layer = layers_[static_cast<size_t>(i)];
                const int local_idx = i - l_begin;
                const int window = layer.sliding ? cfg_.sliding_window : 0;

                const auto& pq = layer.int4_qkv_proj;
                const auto& pg = layer.int4_attn_gate_proj;
                const auto wq_v = aurex::TensorView::make_2d(
                    const_cast<void*>(pq.packed.data()), pq.out_features, pq.in_features / 2, aurex::DType::U8);
                const auto sq_v = aurex::TensorView::make_2d(
                    const_cast<void*>(pq.scales.data()), pq.out_features, pq.in_features / pq.group_size,
                    pq.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto cq_v = aurex::TensorView::make_2d(qkv_ptr, B, pq.out_features, aurex::DType::BF16);
                const auto wg_v = aurex::TensorView::make_2d(
                    const_cast<void*>(pg.packed.data()), pg.out_features, pg.in_features / 2, aurex::DType::U8);
                const auto sg_v = aurex::TensorView::make_2d(
                    const_cast<void*>(pg.scales.data()), pg.out_features, pg.in_features / pg.group_size,
                    pg.scales.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto cg_v = aurex::TensorView::make_2d(attn_gate_ptr, B, pg.out_features, aurex::DType::BF16);
                const auto xn_v = aurex::TensorView::make_2d(normed_ptr, B, pq.in_features, aurex::DType::BF16);
                if (!aurex::detail::append_gemm_int4_dual_16x256_l0(
                        actx, cl, wq_v, sq_v, cq_v, wg_v, sg_v, cg_v, xn_v, pq.group_size, pq.s4_ba && pg.s4_ba)) {
                    if (!append_i4_proj(pq, normed_ptr, qkv_ptr) ||
                        !append_i4_proj(pg, normed_ptr, attn_gate_ptr)) {
                        throw std::runtime_error("L0Batch append qkv/gate failed");
                    }
                }
                l0_barrier(cl);

                const int l_rows = layer.sliding ? sw_rows : full_rows;
                const bool l_ring = layer.sliding ? sw_ring : full_ring;
                const size_t ptr_base = static_cast<size_t>(local_idx) * L0BatchPlan::kMaxBatch;
                bf16** k_ptrs_l = plan.d_k_ptrs + ptr_base;
                bf16** v_ptrs_l = plan.d_v_ptrs + ptr_base;
                if (!layer.sliding && full_int8 && layer.ropeTheta == 0.0f) {
                    int8_t* const* k_i8_ptrs = reinterpret_cast<int8_t* const*>(k_ptrs_l);
                    int8_t* const* v_i8_ptrs = reinterpret_cast<int8_t* const*>(v_ptrs_l);
                    float* const* ks_ptrs_l = plan.d_ks_ptrs + ptr_base;
                    float* const* vs_ptrs_l = plan.d_vs_ptrs + ptr_base;
                    ops::append_muse_decode_prepare_qkv_global_int8_batch_ctrl_l0(
                        actx, cl, qkv_ptr, fused_qkv_dim_,
                        layer.q_norm_weight->data_as<bf16>(),
                        layer.k_norm_weight->data_as<bf16>(),
                        k_i8_ptrs, v_i8_ptrs, ks_ptrs_l, vs_ptrs_l,
                        plan.d_ctrl, B, nHeads, nKv, l_rows, cfg_.rms_norm_eps);
                    l0_barrier(cl);

                    if (!ops::append_muse_attention_decode_global_int8_batch_ctrl_l0(
                            actx, cl, qkv_ptr, fused_qkv_dim_,
                            k_i8_ptrs, v_i8_ptrs, ks_ptrs_l, vs_ptrs_l,
                            attn_out_ptr, attn_gate_ptr, plan.attn_partials,
                            plan.d_ctrl, B, nHeads, nKv, l_rows)) {
                        throw std::runtime_error("L0Batch append global_int8 attention failed");
                    }
                    l0_barrier(cl);
                } else {
                    ops::append_muse_decode_prepare_qkv_batch_ctrl_l0(
                        actx, cl, qkv_ptr, fused_qkv_dim_,
                        layer.q_norm_weight->data_as<bf16>(),
                        layer.k_norm_weight->data_as<bf16>(),
                        k_ptrs_l, v_ptrs_l,
                        plan.d_ctrl, B, nHeads, nKv, l_rows, l_ring,
                        cfg_.rms_norm_eps, layer.ropeTheta);
                    l0_barrier(cl);

                    ops::append_muse_attention_decode_ring_batch_ctrl_l0(
                        actx, cl, qkv_ptr, fused_qkv_dim_,
                        k_ptrs_l, v_ptrs_l,
                        attn_out_ptr, q_dim_, attn_gate_ptr,
                        plan.attn_partials, static_cast<int>(plan.attn_partials_stride_f32),
                        plan.d_ctrl, B, nHeads, nKv, l_rows, window);
                    l0_barrier(cl);
                }

                if (!append_i4_proj(layer.int4_o_proj, attn_out_ptr, proj_out_ptr)) {
                    throw std::runtime_error("L0Batch append o_proj failed");
                }
                l0_barrier(cl);

                ops::append_muse_post_norm_residual_and_rmsnorm_rows_bf16_l0(
                    actx, cl, hidden_ptr, proj_out_ptr,
                    layer.post_attn_ln_weight->data_as<bf16>(),
                    layer.pre_ff_ln_weight->data_as<bf16>(),
                    normed_ptr, B, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
                l0_barrier(cl);

                if (!append_i4_proj(layer.int4_gate_up_proj, normed_ptr, plan.gu_scratch)) {
                    throw std::runtime_error("L0Batch append mlp_gu failed");
                }
                l0_barrier(cl);
                const auto gu_v = aurex::TensorView::make_2d(plan.gu_scratch, B, 2 * FF, aurex::DType::BF16);
                const auto g_out_v = aurex::TensorView::make_2d(gate_ptr, B, FF, aurex::DType::BF16);
                if (!aurex::detail::append_swiglu_rows_bf16_l0(actx, cl, gu_v, g_out_v)) {
                    throw std::runtime_error("L0Batch append swiglu failed");
                }
                l0_barrier(cl);

                if (!append_i4_proj(layer.int4_down_proj, gate_ptr, proj_out_ptr)) {
                    throw std::runtime_error("L0Batch append mlp_down failed");
                }
                l0_barrier(cl);

                if (i + 1 < l_end) {
                    const auto& next_layer = layers_[static_cast<size_t>(i + 1)];
                    ops::append_muse_post_norm_residual_and_rmsnorm_rows_bf16_l0(
                        actx, cl, hidden_ptr, proj_out_ptr,
                        layer.post_ff_ln_weight->data_as<bf16>(),
                        next_layer.input_ln_weight->data_as<bf16>(),
                        normed_ptr, B, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
                } else if (emitLogits) {
                    ops::append_muse_post_norm_residual_and_rmsnorm_rows_bf16_l0(
                        actx, cl, hidden_ptr, proj_out_ptr,
                        layer.post_ff_ln_weight->data_as<bf16>(),
                        final_norm_weight_->data_as<bf16>(),
                        normed_ptr, B, H, cfg_.post_norm_eps, cfg_.rms_norm_eps);
                } else {
                    ops::append_muse_post_norm_residual_rows_bf16_l0(
                        actx, cl, hidden_ptr, proj_out_ptr,
                        layer.post_ff_ln_weight->data_as<bf16>(),
                        B, H, cfg_.post_norm_eps);
                }
                l0_barrier(cl);
            }

            if (emitLogits) {
                if (lm_head_nf4_enabled_) {
                    const auto w_v = aurex::TensorView::make_2d(
                        lm_head_nf4_weight_.data(), V, H / 2, aurex::DType::U8);
                    const auto s_v = aurex::TensorView::make_2d(
                        lm_head_nf4_absmax_.data(), V, H / 64,
                        lm_head_nf4_absmax_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                    const auto x_v = aurex::TensorView::make_2d(normed_ptr, B, H, aurex::DType::BF16);
                    const auto y_v = aurex::TensorView::make_2d(logits_ptr, B, V, aurex::DType::BF16);
                    const bool used_16 = lm_head_int4sym_enabled_
                        ? ((B >= 2) && aurex::detail::append_gemm_int4_16x128_l0(actx, cl, w_v, s_v, x_v, y_v, 64, lm_head_int4sym_s4_ba_))
                        : ((B >= 5) && aurex::detail::append_gemm_nf4_16x128_l0(actx, cl, w_v, s_v, x_v, y_v, 64));
                    if (!used_16) {
                        for (int off = 0; off < B; off += 4) {
                            const int chunk = std::min(4, B - off);
                            const auto xc = aurex::TensorView::make_2d(normed_ptr + static_cast<size_t>(off) * H, chunk, H, aurex::DType::BF16);
                            const auto yc = aurex::TensorView::make_2d(logits_ptr + static_cast<size_t>(off) * V, chunk, V, aurex::DType::BF16);
                            if (lm_head_int4sym_enabled_) {
                                aurex::detail::append_gemv_int4_bf16_l0(actx, cl, w_v, s_v, xc, yc, 64, lm_head_int4sym_s4_ba_);
                            } else {
                                aurex::detail::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, xc, yc, 64, nullptr);
                            }
                        }
                    }
                } else {
                    const auto w_v = aurex::TensorView::make_2d(
                        lm_head_q8_weight_.data(), V, H, aurex::DType::I8);
                    const auto s_v = aurex::TensorView::make_2d(
                        lm_head_q8_scale_.data(), V, H / 64,
                        lm_head_q8_scale_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                    for (int off = 0; off < B; off += 4) {
                        const int chunk = std::min(4, B - off);
                        const auto xc = aurex::TensorView::make_2d(normed_ptr + static_cast<size_t>(off) * H, chunk, H, aurex::DType::BF16);
                        const auto yc = aurex::TensorView::make_2d(logits_ptr + static_cast<size_t>(off) * V, chunk, V, aurex::DType::BF16);
                        aurex::detail::append_gemv_w8a16_bf16_l0(actx, cl, w_v, s_v, xc, yc, 64);
                    }
                }
                l0_barrier(cl);
                ops::append_muse_logits_scale_softcap_bf16_l0(
                    actx, cl, logits_ptr, static_cast<int64_t>(B) * static_cast<int64_t>(V),
                    cfg_.output_multiplier, cfg_.final_logit_softcapping);
            }

            l0_barrier(cl, plan.ev_done);
            l0_check(zeCommandListClose(cl), "L0Batch zeCommandListClose");
        } catch (const std::exception& ex) {
            if (cl) zeCommandListDestroy(cl);
            AILA_LOG_WARN("[MuseGlimmer L0Batch] build failed (B=%d layers=[%d,%d)), falling back to eager: %s",
                          B, l_begin, l_end, ex.what());
            return false;
        }

        entry.cl = cl;
        entry.batch_size = B;
        entry.input_is_hidden = inputIsHidden;
        entry.emit_logits = emitLogits;
        entry.policy_epoch = policy_epoch_;
        entry.full_rows = full_rows;
        entry.sw_rows = sw_rows;
        entry.full_ring = full_ring;
        entry.full_int8 = full_int8;
        entry.sw_ring = sw_ring;
        entry.key_hidden = hidden_ptr;
        entry.key_normed = normed_ptr;
        entry.key_qkv = qkv_ptr;
        entry.key_attn_gate = attn_gate_ptr;
        entry.key_attn_out = attn_out_ptr;
        entry.key_proj_out = proj_out_ptr;
        entry.key_gate = gate_ptr;
        entry.key_logits = logits_ptr;
        slot = static_cast<int>(victim);
        AILA_LOG_INFO("[MuseGlimmer L0Batch] compiled stage layers=[%d,%d) B=%d input_hidden=%d emit_logits=%d full_int8=%d head=%s",
                      l_begin, l_end, B, inputIsHidden ? 1 : 0, emitLogits ? 1 : 0,
                      full_int8 ? 1 : 0,
                      lm_head_int4sym_enabled_ ? "int4sym" : (lm_head_nf4_enabled_ ? "nf4" : "q8"));
    }

    auto& active = plan.entries[static_cast<size_t>(slot)];
    active.last_used = ++plan.clock;
    for (int r = 0; r < B; ++r) {
        const int pos = sessions[static_cast<size_t>(r)]->CurrentLength();
        plan.h_ctrl[r].step = pos;
        plan.h_ctrl[r].seq_len = pos + 1;
    }
    for (int local_idx = 0; local_idx < plan.n_layers; ++local_idx) {
        const size_t base = static_cast<size_t>(local_idx) * L0BatchPlan::kMaxBatch;
        for (int r = 0; r < B; ++r) {
            auto& kvLayer = sessions[static_cast<size_t>(r)]->kv(static_cast<std::size_t>(local_idx));
            plan.h_k_ptrs[base + static_cast<size_t>(r)] = kvLayer.k.data_as<bf16>();
            plan.h_v_ptrs[base + static_cast<size_t>(r)] = kvLayer.v.data_as<bf16>();
            if (kvLayer.int8_kv) {
                plan.h_ks_ptrs[base + static_cast<size_t>(r)] = kvLayer.k_scale.data_as<float>();
                plan.h_vs_ptrs[base + static_cast<size_t>(r)] = kvLayer.v_scale.data_as<float>();
            }
        }
    }

    bool drained_sycl = false;
    if (!inputIsHidden) {
        int32_t tmp_ids[L0BatchPlan::kMaxBatch]{};
        if (hostTokenIds) {
            std::memcpy(tmp_ids, hostTokenIds, static_cast<size_t>(B) * sizeof(int32_t));
        } else {
            ctx.memcpy_d2h(tmp_ids, deviceTokenIds, static_cast<size_t>(B) * sizeof(int32_t));
            drained_sycl = true;
        }
        const int64_t vocab_rows = embed_host_.shape[0];
        for (int r = 0; r < B; ++r) {
            const int32_t tok = tmp_ids[r];
            if (tok < 0 || tok >= vocab_rows) {
                throw std::runtime_error("MuseGlimmerBnb4Backend: batch token id out of range");
            }
            std::memcpy(plan.h_embed_rows + static_cast<size_t>(r) * static_cast<size_t>(hidden_size_),
                        embed_host_.ptr + static_cast<size_t>(tok) * plan.embed_row_bytes,
                        plan.embed_row_bytes);
        }
    }

    if (sycl_dirty_ && !drained_sycl) {
        ctx.synchronize();
    }
    sycl_dirty_ = false;

    l0_check(zeEventHostReset(plan.ev_done), "L0Batch zeEventHostReset");
    l0_check(zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), 1, &active.cl, nullptr),
             "L0Batch zeCommandQueueExecuteCommandLists");
    l0_check(zeEventHostSynchronize(plan.ev_done, UINT64_MAX), "L0Batch zeEventHostSynchronize");
    return true;
}
