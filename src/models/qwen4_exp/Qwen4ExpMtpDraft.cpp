#include "Qwen4ExpMtpDraft.hpp"

#include "memory/SessionMemory.hpp"
#include "ops/qwen4_exp/QsaIndexerOps.hpp"
#include "ops/qwen4_exp/QsaKvStreamOps.hpp"
#include "base/EnvUtils.hpp"
#include <aurex/aurex.hpp>
#include <level_zero/ze_api.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#ifdef _WIN32
#include <windows.h>
#include <memoryapi.h>
#endif

struct Qwen4ExpMtpDraft::L0DraftCache {
    struct Entry {
        uint64_t state_id = 0;
        uint64_t buffer_gen = 0;
        uint64_t runtime_gen = 0;
        const void* hidden_ptr = nullptr;
        const void* k_ptr = nullptr;
        const void* v_ptr = nullptr;
        const void* k_scale_ptr = nullptr;
        const void* v_scale_ptr = nullptr;
        const void* idx_k_ptr = nullptr;
        const void* comp_k_ptr = nullptr;
        const void* pt_ptr = nullptr;
        const void* hidden4_ptr = nullptr;
        const void* x_ptr = nullptr;
        const void* y_ptr = nullptr;
        const void* logits_ptr = nullptr;
        const void* partials_ptr = nullptr;
        const void* qsa_scores_ptr = nullptr;
        const void* qsa_active_ptr = nullptr;
        int capacity = 0;
        int ring_bank = 0;
        int kv_slot = -1;
        bool kv_only = false;
        bool sparse_phase = false;
        bool kv_stream = false;
        bool kv_int8 = false;
        bool tail_only = false;
        bool lm_head_nf4 = false;
        bool lm_head_q8 = false;
        bool with_argmax = false;
        bool partial_slots = false;
        ze_command_list_handle_t cl = nullptr;
        aurex::QsaKvStreamMapDesc* d_kv_maps = nullptr;
    };

    struct CopyEntry {
        uint64_t state_id = 0;
        uint64_t runtime_gen = 0;
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
        ze_command_list_handle_t cl = nullptr;
    };

    aurex::Context* actx = nullptr;
    std::unique_ptr<aurex::EventPool> events;
    aurex::GraphControl* d_ctrl = nullptr;
    aurex::GraphControl* h_ctrl = nullptr;
    bf16* h_embed_row = nullptr;
    std::array<aurex::GraphControl*, 3> h_ctrl_kv{};
    std::array<bf16*, 3> h_embed_row_kv{};
    std::array<aurex::KvStreamWriteDesc*, 3> h_kv_segs_kv{};
    int32_t* d_router_ids = nullptr;
    float* d_router_weights = nullptr;
    // Partial-slot hybrid path host buffers (only allocated when num_slots_ < num_experts_).
    bf16* h_x = nullptr;
    int32_t* h_router_ids = nullptr;
    float* h_cpu_out = nullptr;
    int32_t* h_cpu_rank_to_row = nullptr;
    aurex::KvStreamWriteDesc* d_kv_segs = nullptr;
    aurex::KvStreamWriteDesc* h_kv_segs = nullptr;
    float* d_sdpa_partials = nullptr;
    int32_t* d_argmax_scratch = nullptr;
    aurex::ArgmaxMarginResult* d_argmax_out = nullptr;
    aurex::ArgmaxMarginResult* h_argmax_out = nullptr;
    int sdpa_split = 64;
    bool last_step_was_l0 = false;
    int last_async_ev = -1;
    uint64_t runtime_gen = 0;
    std::vector<Entry> entries;
    std::vector<CopyEntry> copy_entries;

    void purge_for_runtime_gen(uint64_t cur_runtime_gen) noexcept {
        if (runtime_gen == cur_runtime_gen) return;
        if ((!entries.empty() || !copy_entries.empty() || last_async_ev >= 0) && actx) {
            try { actx->sync_compute(); } catch (...) {}
        }
        for (auto& e : entries) {
            if (e.cl) {
                (void)zeCommandListDestroy(e.cl);
                e.cl = nullptr;
            }
            if (e.d_kv_maps && actx && actx->ze_context()) {
                (void)zeMemFree(actx->ze_context(), e.d_kv_maps);
                e.d_kv_maps = nullptr;
            }
        }
        entries.clear();
        for (auto& c : copy_entries) {
            if (c.cl) {
                (void)zeCommandListDestroy(c.cl);
                c.cl = nullptr;
            }
        }
        copy_entries.clear();
        last_async_ev = -1;
        last_step_was_l0 = false;
        runtime_gen = cur_runtime_gen;
    }

    void destroy() noexcept {
        if (actx) {
            try { actx->sync_compute(); } catch (...) {}
        }
        for (auto& e : entries) {
            if (e.cl) {
                (void)zeCommandListDestroy(e.cl);
                e.cl = nullptr;
            }
            if (e.d_kv_maps && actx && actx->ze_context()) {
                (void)zeMemFree(actx->ze_context(), e.d_kv_maps);
                e.d_kv_maps = nullptr;
            }
        }
        entries.clear();
        for (auto& c : copy_entries) {
            if (c.cl) {
                (void)zeCommandListDestroy(c.cl);
                c.cl = nullptr;
            }
        }
        copy_entries.clear();
        events.reset();
        if (actx && actx->ze_context()) {
            auto free_m = [zctx = actx->ze_context()](auto*& p) {
                if (p) { (void)zeMemFree(zctx, p); p = nullptr; }
            };
            free_m(d_ctrl);
            free_m(h_ctrl);
            free_m(h_embed_row);
            for (auto& p : h_ctrl_kv) free_m(p);
            for (auto& p : h_embed_row_kv) free_m(p);
            for (auto& p : h_kv_segs_kv) free_m(p);
            free_m(d_router_ids);
            free_m(d_router_weights);
            free_m(h_x);
            free_m(h_router_ids);
            free_m(h_cpu_out);
            free_m(h_cpu_rank_to_row);
            free_m(d_kv_segs);
            free_m(h_kv_segs);
            free_m(d_sdpa_partials);
            free_m(d_argmax_scratch);
            free_m(d_argmax_out);
            free_m(h_argmax_out);
        }
        actx = nullptr;
        last_step_was_l0 = false;
        last_async_ev = -1;
    }

    ~L0DraftCache() noexcept { destroy(); }
};

Qwen4ExpMtpDraft::Qwen4ExpMtpDraft(Context& ctx, Qwen4ExpBnb4Backend& target, ModelWeights& weights)
    : ctx_(ctx), target_(target), weights_(weights) {
    try {
        hidden_ = target_.hidden_size_;
        hc_hidden_ = 4 * hidden_;
        hc_lowrank_ = target_.cfg_.hc_lowrank > 0 ? target_.cfg_.hc_lowrank : (hidden_ / 8);
        num_experts_ = target_.cfg_.num_experts;
        top_k_ = target_.cfg_.num_experts_per_tok;
        intermediate_ = target_.cfg_.moe_intermediate_size;
        shared_inter_ = target_.cfg_.shared_expert_intermediate_size > 0
            ? target_.cfg_.shared_expert_intermediate_size
            : intermediate_;
        q_heads_ = target_.full_q_heads_;
        kv_heads_ = target_.full_kv_heads_;
        head_dim_ = target_.full_head_dim_;
        q_dim_ = target_.full_q_dim_;
        kv_dim_ = target_.full_kv_dim_;
        q_proj_dim_ = target_.full_q_proj_dim_;
        fused_qkv_dim_ = target_.full_fused_qkv_dim_;
        eps_ = target_.cfg_.rms_norm_eps;
        Require(num_experts_ > 0 && num_experts_ <= kMaxMtpExperts &&
                top_k_ > 0 && top_k_ <= kMaxMtpExpertsPerStep,
                "Unexpected MTP expert geometry");
        const int default_slots = (num_experts_ <= 256) ? num_experts_ : 64;
        num_slots_ = std::clamp(
            aila::env::read_int("AILA_Q4E_MTP_DRAFT_SLOTS", default_slots),
            std::min(num_experts_, 64), num_experts_);
        slot_pool_.resize(static_cast<size_t>(num_slots_));

        normEmbedding_ = Norm("mtp.pre_fc_norm_embedding.weight");
        normHidden_ = Norm("mtp.pre_fc_norm_hidden.weight");
        Quant("mtp.fc_embedding.weight", fcEmbedding_);
        Quant("mtp.fc_hidden.weight", fcHidden_);
        auto projection_dims = [](const Projection& proj, int* in_f, int* out_f) {
            if (proj.IsBf16()) {
                const auto* l = proj.AsBf16();
                if (!l) return false;
                *in_f = l->in_features();
                *out_f = l->out_features();
                return true;
            }
            if (proj.IsNf4()) {
                const auto* l = proj.AsNf4();
                if (!l) return false;
                *in_f = l->in_features();
                *out_f = l->out_features();
                return true;
            }
            if (proj.IsMlxAffine()) {
                const auto* l = proj.AsMlxAffine();
                if (!l) return false;
                *in_f = l->in_features();
                *out_f = l->out_features();
                return true;
            }
            return false;
        };
        int fc_embed_in = 0, fc_embed_out = 0, fc_hidden_in = 0, fc_hidden_out = 0;
        Require(projection_dims(fcEmbedding_, &fc_embed_in, &fc_embed_out) &&
                    projection_dims(fcHidden_, &fc_hidden_in, &fc_hidden_out) &&
                    fc_embed_in == hidden_ && fc_embed_out == hidden_ &&
                    fc_hidden_in == hidden_ && fc_hidden_out == hidden_,
                "Unexpected MTP FC geometry");
        Hc("mtp.layers.0.attn_hyper_connection.", layer_.attn_hc, true);
        Hc("mtp.layers.0.mlp_hyper_connection.", layer_.mlp_hc, true);
        Hc("mtp.hyper_connection_mixer.", mixer_, false);
        auto is_bf16_weight = [&](const std::string& name) {
            if (!weights_.has_host(name)) return false;
            const HostTensorView hv = weights_.host_view(name);
            return hv.dtype == DT_BF16 && !weights_.has_host(name + ".absmax");
        };
        auto init_bf16_fused = [&](Projection& dst,
                                   const std::vector<std::string>& names,
                                   int total_out, const std::string& keep_key) {
            Tensor fused = Allocate(total_out, hidden_);
            int64_t row = 0;
            for (const auto& n : names) {
                Tensor& t = weights_.upload(n, ctx_);
                Require(t.dtype() == aila::DType::bf16 && t.ndim() == 2 &&
                            t.shape(1) == hidden_,
                        "Unexpected BF16 MTP fused source: " + n);
                const int64_t r = t.shape(0);
                Require(row + r <= total_out, "MTP BF16 fused rows overflow");
                ctx_.queue().memcpy(static_cast<bf16*>(fused.data()) + row * hidden_,
                                    t.data(), static_cast<size_t>(r) * hidden_ * sizeof(bf16));
                row += r;
            }
            ctx_.synchronize();
            Require(row == total_out, "MTP BF16 fused rows underflow");
            for (const auto& n : names) weights_.erase(n);
            weights_.replace(keep_key, std::move(fused));
            Require(dst.InitBf16(ctx_, weights_.get(keep_key), hidden_, total_out,
                                 /*preprocessed=*/false, /*prepare_gemv=*/false),
                    "MTP BF16 fused init failed: " + keep_key);
        };
        std::string error;
        if (is_bf16_weight("mtp.layers.0.self_attn.q_proj.weight")) {
            init_bf16_fused(layer_.qkv_proj,
                            {"mtp.layers.0.self_attn.q_proj.weight",
                             "mtp.layers.0.self_attn.k_proj.weight",
                             "mtp.layers.0.self_attn.v_proj.weight"},
                            fused_qkv_dim_, "mtp.layers.0.self_attn.qkv_proj.__bf16");
        } else {
            Projection q, k, v;
            Quant("mtp.layers.0.self_attn.q_proj.weight", q);
            Quant("mtp.layers.0.self_attn.k_proj.weight", k);
            Quant("mtp.layers.0.self_attn.v_proj.weight", v);
            Require(layer_.qkv_proj.InitNf4FusedRows(ctx_, q, k, v, &error), error);
            for (const auto* name : {"q_proj", "k_proj", "v_proj"})
                EraseFusedSource(std::string("mtp.layers.0.self_attn.") + name + ".weight");
        }
        Quant("mtp.layers.0.self_attn.o_proj.weight", layer_.o_proj);
        layer_.q_norm_weight = Norm("mtp.layers.0.self_attn.q_norm.weight", true);
        layer_.k_norm_weight = Norm("mtp.layers.0.self_attn.k_norm.weight", true);
        layer_.index_qk_weight = &weights_.upload("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", ctx_);
        layer_.index_k_weight = Tensor::view(ctx_, layer_.index_qk_weight->data_as<bf16>() + 512 * hidden_,
                                             {128, hidden_});
        layer_.index_k_proj.init(ctx_, layer_.index_k_weight, hidden_, 128, false);
        layer_.index_k_norm_weight = Norm("mtp.layers.0.self_attn.indexer.k_layernorm.weight", true);
        layer_.index_q_norm_weight = Norm("mtp.layers.0.self_attn.indexer.q_layernorm.weight", true);
        layer_.router_w = &weights_.upload("mtp.layers.0.mlp.gate.weight", ctx_);
        layer_.shared_expert_gate_w = &weights_.upload("mtp.layers.0.mlp.shared_expert_gate.weight", ctx_);
        if (is_bf16_weight("mtp.layers.0.mlp.shared_expert.gate_proj.weight")) {
            init_bf16_fused(layer_.shared_gate_up_proj,
                            {"mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                             "mtp.layers.0.mlp.shared_expert.up_proj.weight"},
                            2 * shared_inter_, "mtp.layers.0.mlp.shared_gate_up_proj.__bf16");
        } else {
            Projection g, u;
            Quant("mtp.layers.0.mlp.shared_expert.gate_proj.weight", g);
            Quant("mtp.layers.0.mlp.shared_expert.up_proj.weight", u);
            Require(layer_.shared_gate_up_proj.InitNf4FusedRows(ctx_, g, u, &error), error);
            EraseFusedSource("mtp.layers.0.mlp.shared_expert.gate_proj.weight");
            EraseFusedSource("mtp.layers.0.mlp.shared_expert.up_proj.weight");
        }
        Quant("mtp.layers.0.mlp.shared_expert.down_proj.weight", layer_.shared_down_proj);

        embed_ = Allocate(1, hidden_);
        embedNorm_ = Allocate(1, hidden_);
        embedFc_ = Allocate(1, hidden_);
        hiddenNorm_ = Allocate(4, hidden_);
        draftH_ = Allocate(top_k_, intermediate_);
        draftDown_ = Allocate(top_k_, hidden_, aila::DType::f32);
        resolvedBlocks_ = Tensor::allocate(ctx_, {4, 516}, aila::DType::s32);
        resolvedTailIndices_ = Tensor::allocate(ctx_, {16}, aila::DType::s32);
        indexerKStage_ = Allocate(kMtpBatchEmbedTile + 4, 128);
        hostEmbed_ = static_cast<bf16*>(ctx_.alloc_host(
            static_cast<size_t>(kMtpHostEmbedRing) * static_cast<size_t>(hidden_) * sizeof(bf16)));
        embeddingTable_ = (target_.embed_host_.valid() && target_.embed_host_.dtype == DT_BF16)
            ? target_.embed_host_
            : weights_.host_view("model.language_model.embed_tokens.weight");
        Require(embeddingTable_.valid() && embeddingTable_.dtype == DT_BF16, "MTP shared embedding missing");

        InitExpertCache();
        ctx_.synchronize();
    } catch (...) {
        try {
            if (copy_q_) copy_q_->wait_and_throw();
            ctx_.synchronize();
        } catch (...) {}
        ReleaseL0DraftCache();
        ReleaseExpertCache();
        FreeHostEmbed();
        throw;
    }
}

Qwen4ExpMtpDraft::~Qwen4ExpMtpDraft() {
    try {
        if (copy_q_) copy_q_->wait_and_throw();
        ctx_.synchronize();
    } catch (...) {}
    ReleaseL0DraftCache();
    ReleaseExpertCache();
    FreeHostEmbed();
}

void Qwen4ExpMtpDraft::FreeHostEmbed() noexcept {
    if (batchEmbedHost_) {
        try {
            if (batchEmbedEvent_ != sycl::event{}) batchEmbedEvent_.wait_and_throw();
        } catch (...) {}
        batchEmbedEvent_ = sycl::event{};
        try { ctx_.free_host(batchEmbedHost_); } catch (...) {}
        batchEmbedHost_ = nullptr;
    }
    if (!hostEmbed_) return;
    for (auto& ev : hostEmbedEvents_) {
        try {
            if (ev != sycl::event{}) ev.wait_and_throw();
        } catch (...) {}
        ev = sycl::event{};
    }
    try { ctx_.free_host(hostEmbed_); } catch (...) {}
    hostEmbed_ = nullptr;
}

void Qwen4ExpMtpDraft::Require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

Tensor Qwen4ExpMtpDraft::Allocate(int rows, int cols, aila::DType type) {
    return Tensor::allocate(ctx_, {rows, cols}, type);
}

Tensor* Qwen4ExpMtpDraft::Norm(const std::string& name, bool addOneBf16) {
    auto v = weights_.host_view(name);
    Require(v.valid() && v.dtype == DT_BF16, "MTP norm missing: " + name);
    std::vector<bf16> src(v.bytes / 2);
    std::memcpy(src.data(), v.ptr, v.bytes);
    if (addOneBf16) {
        for (auto& x : src) x = bf16(float(x) + 1.0f);
        auto t = Allocate(1, int(src.size()));
        ctx_.memcpy_h2d(t.data(), src.data(), v.bytes);
        weights_.put(name, std::move(t));
    } else {
        std::vector<float> f(src.size());
        std::transform(src.begin(), src.end(), f.begin(), [](bf16 x) { return float(x); });
        auto t = Allocate(1, int(f.size()), aila::DType::f32);
        ctx_.memcpy_h2d(t.data(), f.data(), f.size() * sizeof(float));
        weights_.put(name, std::move(t));
    }
    return &weights_.get(name);
}

void Qwen4ExpMtpDraft::Quant(const std::string& name, Bnb4BitLinear& projection) {
    for (const auto* suffix :
         {"", ".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map", ".quant_state.bitsandbytes__nf4"})
        if (weights_.has_host(name + suffix)) weights_.upload(name + suffix, ctx_);
    Bnb4BitWeightRef ref;
    std::string error;
    Require(LoadBnb4BitWeightRef(ctx_, weights_, name, ref, &error), error);
    Require(projection.init(ctx_, ref, &error), error);
}

void Qwen4ExpMtpDraft::Quant(const std::string& name, Projection& projection) {
    if (weights_.has_host(name)) {
        const HostTensorView hv = weights_.host_view(name);
        if (hv.dtype == DT_BF16 && !weights_.has_host(name + ".absmax")) {
            Require(hv.valid() && hv.shape.size() == 2 &&
                        hv.shape[0] > 0 && hv.shape[1] > 0,
                    "Invalid MTP BF16 projection: " + name);
            Tensor& raw = weights_.upload(name, ctx_);
            Require(projection.InitBf16(ctx_, raw, static_cast<int>(hv.shape[1]),
                                        static_cast<int>(hv.shape[0]),
                                        /*preprocessed=*/false, /*prepare_gemv=*/false),
                    "MTP BF16 projection init failed: " + name);
            return;
        }
    }
    for (const auto* suffix :
         {"", ".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map", ".quant_state.bitsandbytes__nf4"})
        if (weights_.has_host(name + suffix)) weights_.upload(name + suffix, ctx_);
    Bnb4BitWeightRef ref;
    std::string error;
    Require(LoadBnb4BitWeightRef(ctx_, weights_, name, ref, &error), error);
    Require(projection.InitNf4(ctx_, ref, &error), error);
}

void Qwen4ExpMtpDraft::EraseFusedSource(const std::string& name) {
    for (const auto* suffix :
         {"", ".absmax", ".nested_absmax", ".nested_quant_map", ".quant_state.bitsandbytes__nf4"})
        if (weights_.has(name + suffix)) weights_.erase(name + suffix);
}

void Qwen4ExpMtpDraft::Hc(const std::string& prefix, Qwen4ExpHyperConnectionLayer& hc, bool inject) {
    hc.hc_norm_weight = Norm(prefix + "hc_norm.weight");
    static const bool s_hc_w8a16 = aila::env::read_flag("AILA_Q4E_HC_W8A16", true);
    static const bool s_bf16_absmax = aila::env::read_flag("AILA_Q4E_BF16_ABSMAX", true);
    const bool use_hc_w8a16 = s_hc_w8a16 && (hc_hidden_ % 256) == 0 &&
        (hc_lowrank_ == 256 || hc_lowrank_ == 320) &&
        ops::bf16_q8_head_supported(ctx_, hc_hidden_, hc_lowrank_) &&
        ops::bf16_q8_head_supported(ctx_, hc_lowrank_, hc_hidden_);
    auto quantize_hc_proj = [&](const std::string& name, int out_dim, int in_dim,
                                Tensor& out_q, Tensor& out_s) {
        Tensor& raw = weights_.upload(name, ctx_);
        out_q = Tensor::allocate(ctx_, {out_dim, in_dim}, aila::DType::s8);
        Tensor s_f32 = Tensor::allocate(ctx_, {out_dim, in_dim / 64}, aila::DType::f32);
        ops::quantize_bf16_weights_q8_64(ctx_, raw, out_q, s_f32);
        if (s_bf16_absmax) {
            out_s = Tensor::allocate(ctx_, {out_dim, in_dim / 64}, aila::DType::bf16);
            aurex::cast_tensor(
                ctx_.aurex(),
                aurex::TensorView::make_1d(s_f32.data(), s_f32.numel(), aurex::DType::F32),
                aurex::TensorView::make_1d(out_s.data(), out_s.numel(), aurex::DType::BF16));
            ctx_.synchronize();
        } else {
            ctx_.synchronize();
            out_s = std::move(s_f32);
        }
        weights_.erase(name);
    };
    if (use_hc_w8a16) {
        quantize_hc_proj(prefix + "input_mix_weight_down.weight", hc_lowrank_, hc_hidden_,
                         hc.mix_down_q8_w, hc.mix_down_q8_s);
        quantize_hc_proj(prefix + "input_mix_weight_up.weight", hc_hidden_, hc_lowrank_,
                         hc.mix_up_q8_w, hc.mix_up_q8_s);
        hc.w8a16 = true;
        hc.mix_down_w = nullptr;
        hc.mix_up_w = nullptr;
    } else {
        hc.mix_down_w = &weights_.upload(prefix + "input_mix_weight_down.weight", ctx_);
        hc.input_mix_weight_down.init(ctx_, *hc.mix_down_w, hc_hidden_, hc_lowrank_, false);
        hc.mix_up_w = &weights_.upload(prefix + "input_mix_weight_up.weight", ctx_);
        hc.input_mix_weight_up.init(ctx_, *hc.mix_up_w, hc_lowrank_, hc_hidden_, false);
        hc.w8a16 = false;
    }
    if (inject) {
        hc.inject_w = &weights_.upload(prefix + "block_inject_weight.weight", ctx_);
        hc.block_inject_weight.init(ctx_, *hc.inject_w, hc_hidden_, 4, false);
    }
}

void Qwen4ExpMtpDraft::InitExpertCache() {
    std::string error;
    Require(LoadBnb4BitHostRef(weights_, "mtp.layers.0.mlp.experts.gate_up_proj", gu_, &error, hidden_),
            error);
    Require(LoadBnb4BitHostRef(weights_, "mtp.layers.0.mlp.experts.down_proj", dn_, &error, intermediate_),
            error);
    Require(gu_.quant_state.blocksize == kMtpBlocksize && dn_.quant_state.blocksize == kMtpBlocksize,
            "MTP experts must be NF4 with blocksize 64");
    Require(gu_.quant_state.nested_blocksize == kMtpNestedBlocksize &&
                dn_.quant_state.nested_blocksize == kMtpNestedBlocksize,
            "MTP experts must use nested quantization with blocksize 256");
    Require(gu_.nested_absmax.valid() && dn_.nested_absmax.valid() &&
                gu_.nested_quant_map.numel() == 256 && dn_.nested_quant_map.numel() == 256,
            "MTP expert nested scales are missing");

    layout_.gu_packed_bytes = size_t(2 * intermediate_) * size_t(hidden_ / 2);
    layout_.gu_absmax_bytes = size_t(2 * intermediate_) * size_t(hidden_ / kMtpBlocksize);
    layout_.dn_packed_bytes = size_t(hidden_) * size_t(intermediate_ / 2);
    layout_.dn_absmax_bytes = size_t(hidden_) * size_t(intermediate_ / kMtpBlocksize);
    layout_.gu_packed_offset = 0;
    layout_.gu_absmax_offset = layout_.gu_packed_bytes;
    layout_.dn_packed_offset = layout_.gu_absmax_offset + layout_.gu_absmax_bytes;
    layout_.dn_absmax_offset = layout_.dn_packed_offset + layout_.dn_packed_bytes;
    layout_.slot_bytes = layout_.dn_absmax_offset + layout_.dn_absmax_bytes;

    const size_t experts = size_t(num_experts_);
    Require(gu_.packed_weight.bytes == experts * layout_.gu_packed_bytes &&
                dn_.packed_weight.bytes == experts * layout_.dn_packed_bytes,
            "MTP expert packed weight size mismatch");
    Require(gu_.absmax.bytes == experts * layout_.gu_absmax_bytes &&
                dn_.absmax.bytes == experts * layout_.dn_absmax_bytes,
            "MTP expert absmax code size mismatch (compact nested format required)");

    gu_nested_per_expert_ = layout_.gu_absmax_bytes / size_t(kMtpNestedBlocksize);
    dn_nested_per_expert_ = layout_.dn_absmax_bytes / size_t(kMtpNestedBlocksize);
    Require(gu_.nested_absmax.bytes == size_t(gu_.nested_absmax.numel()) * sizeof(float) &&
                dn_.nested_absmax.bytes == size_t(dn_.nested_absmax.numel()) * sizeof(float) &&
                gu_.nested_absmax.numel() >= int64_t(experts * gu_nested_per_expert_) &&
                dn_.nested_absmax.numel() >= int64_t(experts * dn_nested_per_expert_),
            "MTP expert nested_absmax does not cover all experts");
    gu_nested_offset_ = gu_.quant_state.nested_offset;
    dn_nested_offset_ = dn_.quant_state.nested_offset;

    copy_q_ = std::make_unique<sycl::queue>(
        ctx_.queue().get_context(), ctx_.queue().get_device(),
        sycl::property_list{sycl::property::queue::in_order()});

    slot_pool_dev_ = static_cast<uint8_t*>(ctx_.alloc_device(size_t(num_slots_) * layout_.slot_bytes));
    slot_staging_host_ =
        static_cast<uint8_t*>(ctx_.alloc_host(size_t(top_k_) * layout_.slot_bytes));
    esimdSlotsHost_ = static_cast<aurex::MoeNf4NestedSlotDesc*>(
        ctx_.alloc_host(size_t(kMaxMtpExpertsPerStep) * sizeof(aurex::MoeNf4NestedSlotDesc)));
    esimdRanksHost_ = static_cast<int*>(
        ctx_.alloc_host(size_t(kMaxMtpExpertsPerStep) * sizeof(int)));
    gu_nested_absmax_dev_ =
        static_cast<float*>(ctx_.alloc_device(size_t(gu_.nested_absmax.numel()) * sizeof(float)));
    dn_nested_absmax_dev_ =
        static_cast<float*>(ctx_.alloc_device(size_t(dn_.nested_absmax.numel()) * sizeof(float)));
    gu_nested_quant_map_dev_ = static_cast<float*>(ctx_.alloc_device(256 * sizeof(float)));
    dn_nested_quant_map_dev_ = static_cast<float*>(ctx_.alloc_device(256 * sizeof(float)));

    ctx_.memcpy_h2d(gu_nested_absmax_dev_, gu_.nested_absmax.ptr, gu_.nested_absmax.bytes);
    ctx_.memcpy_h2d(dn_nested_absmax_dev_, dn_.nested_absmax.ptr, dn_.nested_absmax.bytes);
    ctx_.memcpy_h2d(gu_nested_quant_map_dev_, gu_.nested_quant_map.ptr, 256 * sizeof(float));
    ctx_.memcpy_h2d(dn_nested_quant_map_dev_, dn_.nested_quant_map.ptr, 256 * sizeof(float));

    const auto touch_span = [](const uint8_t* ptr, size_t bytes) {
        if (!ptr || bytes == 0) return;
#ifdef _WIN32
        WIN32_MEMORY_RANGE_ENTRY entry{const_cast<uint8_t*>(ptr), bytes};
        (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#endif
        volatile uint8_t sink = 0;
        for (size_t off = 0; off < bytes; off += 4096) {
            sink = static_cast<uint8_t>(sink ^ ptr[off]);
        }
        sink = static_cast<uint8_t>(sink ^ ptr[bytes - 1]);
        (void)sink;
    };
    touch_span(gu_.packed_weight.ptr, gu_.packed_weight.bytes);
    touch_span(gu_.absmax.ptr, gu_.absmax.bytes);
    touch_span(dn_.packed_weight.ptr, dn_.packed_weight.bytes);
    touch_span(dn_.absmax.ptr, dn_.absmax.bytes);

    const float* gu_nested_absmax_host = reinterpret_cast<const float*>(gu_.nested_absmax.ptr);
    const float* dn_nested_absmax_host = reinterpret_cast<const float*>(dn_.nested_absmax.ptr);
    const float* gu_nested_qmap_host = reinterpret_cast<const float*>(gu_.nested_quant_map.ptr);
    const float* dn_nested_qmap_host = reinterpret_cast<const float*>(dn_.nested_quant_map.ptr);
    for (int e = 0; e < num_experts_; ++e) {
        auto& hs = host_slots_[size_t(e)];
        hs = ops::MoeExpertSlotHost{};
        hs.gate_up_packed = gu_.packed_weight.ptr + size_t(e) * layout_.gu_packed_bytes;
        hs.down_packed = dn_.packed_weight.ptr + size_t(e) * layout_.dn_packed_bytes;
        hs.gate_up_nested.codes = gu_.absmax.ptr + size_t(e) * layout_.gu_absmax_bytes;
        hs.down_nested.codes = dn_.absmax.ptr + size_t(e) * layout_.dn_absmax_bytes;
        hs.gate_up_nested.nested_absmax = gu_nested_absmax_host + size_t(e) * gu_nested_per_expert_;
        hs.down_nested.nested_absmax = dn_nested_absmax_host + size_t(e) * dn_nested_per_expert_;
        hs.gate_up_nested.nested_quant_map = gu_nested_qmap_host;
        hs.down_nested.nested_quant_map = dn_nested_qmap_host;
        hs.gate_up_nested.offset = gu_nested_offset_;
        hs.down_nested.offset = dn_nested_offset_;
        hs.gate_up_nested.blocksize = kMtpNestedBlocksize;
        hs.down_nested.blocksize = kMtpNestedBlocksize;
    }

    for (auto& s : slot_pool_) s = SlotEntry{};
    for (int i = 0; i < kMaxMtpExpertsPerStep; ++i) staging_copy_valid_[i] = false;
    routeScore_.fill(0.0f);
    draftStepCount_ = 0;
    pendingSwapCount_ = 0;
    pendingSwapEvent_ = sycl::event{};
    tick_ = 0;
    const int init_slots = std::min(num_slots_, num_experts_);
    for (int s = 0; s < init_slots; ++s) {
        StageExpert(slot_staging_host_, s);
        ctx_.memcpy_h2d(slot_pool_dev_ + size_t(s) * layout_.slot_bytes,
                        slot_staging_host_, layout_.slot_bytes);
        slot_pool_[size_t(s)].expert = s;
        slot_pool_[size_t(s)].last_used = ++tick_;
    }

    if (num_slots_ > 0 && num_slots_ <= num_experts_) {
        static_assert(sizeof(aurex::MoeNf4NestedSlotDesc) == sizeof(ops::MoeExpertSlotDev),
                      "MoeNf4NestedSlotDesc layout mismatch");
        // Full-resident path: slot s holds expert s and map[e] == e.
        // Partial-slot path: slots hold the initial experts 0..num_slots_-1;
        // map[e] is the resident slot or -1 for a CPU-cold expert.
        h_draft_slots_.assign(static_cast<size_t>(num_slots_), {});
        h_draft_slot_map_.assign(static_cast<size_t>(num_experts_), -1);
        for (int s = 0; s < num_slots_; ++s) {
            const int e = slot_pool_[size_t(s)].expert;
            ops::MoeExpertSlotDev dev{};
            BuildSlotDev(s, e, dev);
            std::memcpy(&h_draft_slots_[size_t(s)], &dev, sizeof(dev));
            if (e >= 0 && e < num_experts_) h_draft_slot_map_[size_t(e)] = s;
        }
        d_draft_slots_ = static_cast<aurex::MoeNf4NestedSlotDesc*>(
            ctx_.alloc_device(h_draft_slots_.size() * sizeof(aurex::MoeNf4NestedSlotDesc)));
        d_draft_slot_map_ = static_cast<int32_t*>(
            ctx_.alloc_device(h_draft_slot_map_.size() * sizeof(int32_t)));
        ctx_.memcpy_h2d(d_draft_slots_, h_draft_slots_.data(),
                        h_draft_slots_.size() * sizeof(aurex::MoeNf4NestedSlotDesc));
        ctx_.memcpy_h2d(d_draft_slot_map_, h_draft_slot_map_.data(),
                        h_draft_slot_map_.size() * sizeof(int32_t));
        draft_slot_map_dirty_ = false;
    }
}

void Qwen4ExpMtpDraft::CompletePendingDraftSwaps() {
    if (pendingSwapCount_ <= 0) return;
    if (pendingSwapEvent_ != sycl::event{}) {
        pendingSwapEvent_.wait_and_throw();
        pendingSwapEvent_ = sycl::event{};
    }
    bool mirrors_changed = false;
    for (int i = 0; i < pendingSwapCount_; ++i) {
        const int s = pendingSwapSlots_[size_t(i)];
        const int e = pendingSwapExperts_[size_t(i)];
        if (s >= 0 && s < num_slots_ && e >= 0 && e < num_experts_) {
            if (!h_draft_slot_map_.empty() &&
                h_draft_slots_.size() == static_cast<size_t>(num_slots_)) {
                // The victim mapping is still the pre-swap expert in the host
                // mirror; clear it, publish the new owner, and refresh the
                // descriptor (slot base + new expert nested scale pointer).
                for (int old = 0; old < num_experts_; ++old) {
                    if (h_draft_slot_map_[size_t(old)] == s) {
                        h_draft_slot_map_[size_t(old)] = -1;
                        break;
                    }
                }
                h_draft_slot_map_[size_t(e)] = s;
                ops::MoeExpertSlotDev dev{};
                BuildSlotDev(s, e, dev);
                std::memcpy(&h_draft_slots_[size_t(s)], &dev, sizeof(dev));
                mirrors_changed = true;
            }
            slot_pool_[size_t(s)].expert = e;
            slot_pool_[size_t(s)].last_used = ++tick_;
        }
    }
    pendingSwapCount_ = 0;
    if (mirrors_changed) draft_slot_map_dirty_ = true;
    if (draft_slot_map_dirty_ && l0_cache_ && d_draft_slots_ && d_draft_slot_map_) {
        // Publish the tiny descriptor/map delta before the next draft_cl is
        // submitted; blocking h2d guarantees visibility and never races an
        // in-flight draft command list (the previous step synced ev_done).
        ctx_.memcpy_h2d(d_draft_slots_, h_draft_slots_.data(),
                        h_draft_slots_.size() * sizeof(aurex::MoeNf4NestedSlotDesc));
        ctx_.memcpy_h2d(d_draft_slot_map_, h_draft_slot_map_.data(),
                        h_draft_slot_map_.size() * sizeof(int32_t));
        draft_slot_map_dirty_ = false;
    }
}

void Qwen4ExpMtpDraft::ScheduleDraftSwaps(
    const std::vector<bool>& used_slot,
    const std::array<bool, kMaxMtpExperts>& resident_expert_in) {
    if (!(target_.cold_epoch_enabled_ && copy_q_ && slot_staging_host_ &&
          num_experts_ > num_slots_)) {
        return;
    }
    ++draftStepCount_;
    const bool should_swap = (draftStepCount_ <= 32u) ? ((draftStepCount_ & 1u) == 0u)
                                                      : ((draftStepCount_ & 3u) == 0u);
    if (!should_swap) return;
    auto resident_expert = resident_expert_in;
    int planned = 0;
    std::vector<bool> victim_taken = used_slot;
    for (int sw = 0; sw < kMaxDraftPendingSwaps; ++sw) {
        int best_cold = -1;
        float best_cold_score = 0.0f;
        for (int e = 0; e < num_experts_; ++e) {
            if (resident_expert[size_t(e)]) continue;
            if (routeScore_[size_t(e)] > best_cold_score) {
                best_cold_score = routeScore_[size_t(e)];
                best_cold = e;
            }
        }
        if (best_cold < 0 || best_cold_score < 1.5f) break;
        int victim = -1;
        float worst_hot_score = 1e30f;
        uint64_t oldest_tick = UINT64_MAX;
        for (int s = 0; s < num_slots_; ++s) {
            if (victim_taken[size_t(s)]) continue;
            const int he = slot_pool_[size_t(s)].expert;
            const float hs = (he >= 0 && he < num_experts_) ? routeScore_[size_t(he)] : -1.0f;
            if (hs < worst_hot_score ||
                (hs == worst_hot_score && slot_pool_[size_t(s)].last_used < oldest_tick)) {
                worst_hot_score = hs;
                oldest_tick = slot_pool_[size_t(s)].last_used;
                victim = s;
            }
        }
        if (victim < 0 || best_cold_score <= worst_hot_score * 1.15f + 0.5f) break;
        victim_taken[size_t(victim)] = true;
        resident_expert[size_t(best_cold)] = true;
        slot_pool_[size_t(victim)].expert = -1;
        uint8_t* staged = slot_staging_host_ + size_t(planned) * layout_.slot_bytes;
        StageExpert(staged, best_cold);
        pendingSwapEvent_ = copy_q_->memcpy(
            slot_pool_dev_ + size_t(victim) * layout_.slot_bytes, staged, layout_.slot_bytes);
        pendingSwapSlots_[size_t(planned)] = victim;
        pendingSwapExperts_[size_t(planned)] = best_cold;
        ++planned;
    }
    pendingSwapCount_ = planned;
    if ((draftStepCount_ & 15u) == 0u) {
        for (int e = 0; e < num_experts_; ++e) routeScore_[size_t(e)] *= 0.85f;
    }
}

void Qwen4ExpMtpDraft::ReleaseExpertCache() noexcept {
    if (copy_q_) {
        try { copy_q_->wait_and_throw(); } catch (...) {}
    }
    pendingSwapCount_ = 0;
    pendingSwapEvent_ = sycl::event{};
    for (auto& s : slot_pool_) s = SlotEntry{};
    h_draft_slots_.clear();
    h_draft_slot_map_.clear();
    draft_slot_map_dirty_ = false;
    if (d_draft_slots_) {
        try { ctx_.free_device(d_draft_slots_); } catch (...) {}
        d_draft_slots_ = nullptr;
    }
    if (d_draft_slot_map_) {
        try { ctx_.free_device(d_draft_slot_map_); } catch (...) {}
        d_draft_slot_map_ = nullptr;
    }
    if (esimdSlotsHost_) {
        try { ctx_.free_host(esimdSlotsHost_); } catch (...) {}
        esimdSlotsHost_ = nullptr;
    }
    if (esimdRanksHost_) {
        try { ctx_.free_host(esimdRanksHost_); } catch (...) {}
        esimdRanksHost_ = nullptr;
    }
    if (slot_pool_dev_) {
        try { ctx_.free_device(slot_pool_dev_); } catch (...) {}
        slot_pool_dev_ = nullptr;
    }
    if (slot_staging_host_) {
        try { ctx_.free_host(slot_staging_host_); } catch (...) {}
        slot_staging_host_ = nullptr;
    }
    if (gu_nested_absmax_dev_) {
        try { ctx_.free_device(gu_nested_absmax_dev_); } catch (...) {}
        gu_nested_absmax_dev_ = nullptr;
    }
    if (dn_nested_absmax_dev_) {
        try { ctx_.free_device(dn_nested_absmax_dev_); } catch (...) {}
        dn_nested_absmax_dev_ = nullptr;
    }
    if (gu_nested_quant_map_dev_) {
        try { ctx_.free_device(gu_nested_quant_map_dev_); } catch (...) {}
        gu_nested_quant_map_dev_ = nullptr;
    }
    if (dn_nested_quant_map_dev_) {
        try { ctx_.free_device(dn_nested_quant_map_dev_); } catch (...) {}
        dn_nested_quant_map_dev_ = nullptr;
    }
    copy_q_.reset();
}

void Qwen4ExpMtpDraft::StageExpert(uint8_t* dst, int expert) const {
    const size_t e = size_t(expert);
    std::memcpy(dst + layout_.gu_packed_offset, gu_.packed_weight.ptr + e * layout_.gu_packed_bytes,
                layout_.gu_packed_bytes);
    std::memcpy(dst + layout_.gu_absmax_offset, gu_.absmax.ptr + e * layout_.gu_absmax_bytes,
                layout_.gu_absmax_bytes);
    std::memcpy(dst + layout_.dn_packed_offset, dn_.packed_weight.ptr + e * layout_.dn_packed_bytes,
                layout_.dn_packed_bytes);
    std::memcpy(dst + layout_.dn_absmax_offset, dn_.absmax.ptr + e * layout_.dn_absmax_bytes,
                layout_.dn_absmax_bytes);
}

void Qwen4ExpMtpDraft::BuildSlotDev(int slot, int expert, ops::MoeExpertSlotDev& out) const {
    out = ops::MoeExpertSlotDev{};
    if (slot < 0 || slot >= num_slots_ || expert < 0 || expert >= num_experts_) return;
    const uint8_t* base = slot_pool_dev_ + size_t(slot) * layout_.slot_bytes;
    out.gate_up_packed = base + layout_.gu_packed_offset;
    out.down_packed = base + layout_.dn_packed_offset;
    out.gate_up_nested.codes = base + layout_.gu_absmax_offset;
    out.down_nested.codes = base + layout_.dn_absmax_offset;
    out.gate_up_nested.nested_absmax = gu_nested_absmax_dev_ + size_t(expert) * gu_nested_per_expert_;
    out.down_nested.nested_absmax = dn_nested_absmax_dev_ + size_t(expert) * dn_nested_per_expert_;
    out.gate_up_nested.nested_quant_map = gu_nested_quant_map_dev_;
    out.down_nested.nested_quant_map = dn_nested_quant_map_dev_;
    out.gate_up_nested.offset = gu_nested_offset_;
    out.down_nested.offset = dn_nested_offset_;
    out.gate_up_nested.blocksize = kMtpNestedBlocksize;
    out.down_nested.blocksize = kMtpNestedBlocksize;
}

std::optional<sycl::event> Qwen4ExpMtpDraft::AcquireExperts(const int* expert_ids, int count, int* out_slots) {
    Require(expert_ids != nullptr && out_slots != nullptr && count > 0 && count <= top_k_,
            "MTP expert acquire bounds");
    Require(copy_q_ && slot_pool_dev_ && slot_staging_host_, "MTP expert cache is not initialized");

    std::array<int, kMaxMtpExpertsPerStep> requested{};
    std::vector<bool> reserved(static_cast<size_t>(num_slots_), false);
    for (int i = 0; i < count; ++i) {
        const int e = expert_ids[i];
        Require(e >= 0 && e < num_experts_, "MTP expert id out of range");
        requested[i] = e;
        out_slots[i] = -1;
        for (int j = 0; j < i; ++j) {
            if (requested[j] == e) {
                out_slots[i] = out_slots[j];
                break;
            }
        }
        if (out_slots[i] >= 0) {
            reserved[out_slots[i]] = true;
            continue;
        }
        for (int s = 0; s < num_slots_; ++s) {
            if (slot_pool_[s].expert != e) continue;
            slot_pool_[s].last_used = ++tick_;
            out_slots[i] = s;
            reserved[s] = true;
            break;
        }
    }

    sycl::event last{};
    bool copied = false;
    for (int i = 0; i < count; ++i) {
        if (out_slots[i] >= 0) continue;
        int victim = -1;
        uint64_t oldest = 0;
        for (int s = 0; s < num_slots_; ++s) {
            if (reserved[s]) continue;
            if (victim < 0 || slot_pool_[s].last_used < oldest) {
                victim = s;
                oldest = slot_pool_[s].last_used;
            }
        }
        Require(victim >= 0, "MTP expert slot starvation");
        reserved[victim] = true;
        if (slot_pool_[victim].reader_valid) {
            slot_pool_[victim].reader.wait_and_throw();
            slot_pool_[victim].reader_valid = false;
        }
        if (staging_copy_valid_[i]) {
            staging_copy_[i].wait_and_throw();
            staging_copy_valid_[i] = false;
        }
        uint8_t* staged = slot_staging_host_ + size_t(i) * layout_.slot_bytes;
        StageExpert(staged, requested[i]);
        last = copy_q_->memcpy(slot_pool_dev_ + size_t(victim) * layout_.slot_bytes, staged,
                               layout_.slot_bytes);
        staging_copy_[i] = last;
        staging_copy_valid_[i] = true;
        copied = true;
        slot_pool_[victim].expert = requested[i];
        slot_pool_[victim].last_used = ++tick_;
        out_slots[i] = victim;
    }

    for (int i = 0; i < count; ++i) BuildSlotDev(out_slots[i], requested[i], slots_[i]);
    if (!copied) return std::nullopt;
    return last;
}

void Qwen4ExpMtpDraft::RecordSlotReaders(const int* slots, int count, const sycl::event& consumer) {
    for (int i = 0; i < count; ++i) {
        const int s = slots[i];
        if (s < 0 || s >= num_slots_) continue;
        slot_pool_[s].reader = consumer;
        slot_pool_[s].reader_valid = true;
    }
}

size_t Qwen4ExpMtpDraft::StateDeviceBytes(int capacity, std::optional<bool> int8KvOverride) {
    if (capacity <= 0) return 0;
    if (!ShouldStreamKv(capacity)) {
        return aila::memory::checked_memory_sum(
            aila::memory::checked_memory_product(static_cast<size_t>(capacity), size_t{2304}),
            static_cast<size_t>(std::max(1, capacity / 4)) * size_t{256});
    }
    const bool int8_kv = int8KvOverride.has_value()
        ? *int8KvOverride
        : [&]() {
              const auto resolved = aila::ExecutionPolicy::Resolve();
              return resolved.kv_quant && resolved.kv_quant_int8;
          }();
    const size_t elem_bytes = int8_kv ? size_t{1} : sizeof(bf16);
    const size_t slot_tokens = static_cast<size_t>(kMtpStreamResidentTokens);
    const int n_slots = kMtpStreamResidentTokens / 4;
    const int n_blocks = (capacity + 3) / 4;
    const size_t kv_bytes = size_t{2} * size_t{2} * slot_tokens * size_t{256} * elem_bytes;
    const size_t scale_bytes = int8_kv ? (size_t{2} * size_t{2} * slot_tokens * sizeof(float)) : size_t{0};
    const size_t map_bytes = aila::memory::qwen4exp_kv_stream_map_bytes_per_layer(n_blocks, n_slots);
    const size_t indexer_k_tail_bytes = size_t{8} * size_t{128} * sizeof(bf16);
    const size_t indexer_comp_bytes = static_cast<size_t>(std::max(1, capacity / 4)) * size_t{128} * sizeof(bf16);
    size_t total = aila::memory::checked_memory_sum(kv_bytes, scale_bytes);
    total = aila::memory::checked_memory_sum(total, map_bytes);
    total = aila::memory::checked_memory_sum(total, indexer_k_tail_bytes);
    total = aila::memory::checked_memory_sum(total, indexer_comp_bytes);
    return total;
}

std::unique_ptr<Qwen4ExpMtpDraft::State> Qwen4ExpMtpDraft::CreateState(int capacity) {
    Require(capacity > 0 && capacity <= target_.max_seq_len(),
            "MTP draft capacity exceeds the target sequence budget");
    static std::atomic<uint64_t> s_next_mtp_state_id{1};
    auto state = std::make_unique<State>();
    state->state_id = s_next_mtp_state_id.fetch_add(1, std::memory_order_relaxed);
    state->capacity = capacity;
    auto& cache = state->cache;
    if (ShouldStreamKv(capacity)) {
        const bool int8_kv = target_.KvQuantInt8();
        const auto kv_dtype = int8_kv ? aila::DType::s8 : aila::DType::bf16;
        const int slot_tokens = kMtpStreamResidentTokens;
        cache.kv_stream_enabled = true;
        state->kv_host_int8 = int8_kv;
        cache.k = Tensor::allocate(ctx_, {2, slot_tokens, 256}, kv_dtype);
        cache.v = Tensor::allocate(ctx_, {2, slot_tokens, 256}, kv_dtype);
        if (int8_kv) {
            cache.k_scale = Tensor::allocate(ctx_, {2, slot_tokens}, aila::DType::f32);
            cache.v_scale = Tensor::allocate(ctx_, {2, slot_tokens}, aila::DType::f32);
        }
        int seg_tokens = std::clamp(
            aila::env::read_int("AILA_Q4E_KV_HOST_SEGMENT_TOKENS", 16384),
            4096, std::max(4096, capacity));
        seg_tokens = ((seg_tokens + 3) / 4) * 4;
        const int min_seg = (((capacity + ops::QsaKvHostSegments::kMaxSegments - 1) /
                              ops::QsaKvHostSegments::kMaxSegments + 3) / 4) * 4;
        seg_tokens = std::max(seg_tokens, min_seg);
        seg_tokens = std::min(seg_tokens, capacity);
        const int total_segs = (capacity + seg_tokens - 1) / seg_tokens;
        cache.kv_host_segment_tokens = seg_tokens;
        cache.kv_host_total_segments = total_segs;
        cache.kv_host_last_segment_tokens = capacity - (total_segs - 1) * seg_tokens;
        ops::qsa_kv_stream_init_map(ctx_, cache.kv_stream_map, capacity, slot_tokens / 4);
        cache.indexer_k_tail_only = true;
        cache.indexer_k = Allocate(8, 128);
        ctx_.queue().memset(cache.indexer_k.data(), 0, cache.indexer_k.size_bytes());
        cache.indexer_compressed_k = Allocate(std::max(1, capacity / 4), 128);
        cache.num_compressed_blocks = 0;
        EnsureKvHostCapacity(*state, 1);
    } else {
        cache.k = Tensor::allocate(ctx_, {2, capacity, 256}, aila::DType::bf16);
        cache.v = Tensor::allocate(ctx_, {2, capacity, 256}, aila::DType::bf16);
        cache.indexer_k = Allocate(capacity, 128);
        cache.indexer_compressed_k = Allocate(std::max(1, capacity / 4), 128);
        cache.num_compressed_blocks = 0;
    }
    return state;
}

void Qwen4ExpMtpDraft::EnsureKvHostCapacity(State& state, int requiredTokens) {
    auto& cache = state.cache;
    if (!cache.kv_stream_enabled) return;
    const int needed = std::min(state.capacity, std::max(1, requiredTokens));
    if (needed <= state.kv_host_allocated_tokens) return;
    const auto kv_dtype = state.kv_host_int8 ? aila::DType::s8 : aila::DType::bf16;
    const int seg_tokens = cache.kv_host_segment_tokens;
    const int total_segs = cache.kv_host_total_segments;
    const int target_segs = std::min(total_segs, (needed + seg_tokens - 1) / seg_tokens);
    while (static_cast<int>(cache.host_k_segs.size()) < target_segs) {
        const int s = static_cast<int>(cache.host_k_segs.size());
        const int rows = (s + 1 == total_segs) ? cache.kv_host_last_segment_tokens : seg_tokens;
        cache.host_k_segs.push_back(Tensor::allocate_host(ctx_, {2, rows, 256}, kv_dtype));
        cache.host_v_segs.push_back(Tensor::allocate_host(ctx_, {2, rows, 256}, kv_dtype));
        if (state.kv_host_int8) {
            Tensor ks = Tensor::allocate_host(ctx_, {2, rows}, aila::DType::f32);
            Tensor vs = Tensor::allocate_host(ctx_, {2, rows}, aila::DType::f32);
            std::memset(ks.data(), 0, ks.size_bytes());
            std::memset(vs.data(), 0, vs.size_bytes());
            cache.host_k_scale_segs.push_back(std::move(ks));
            cache.host_v_scale_segs.push_back(std::move(vs));
        }
    }
    state.kv_host_allocated_tokens = (target_segs == total_segs) ? state.capacity : (target_segs * seg_tokens);
}

void Qwen4ExpMtpDraft::SuspendState(State& state, int validTokenCount) {
    if (state.gpu_suspended) return;
    FlushAsyncL0Kv();
    auto& cache = state.cache;
    const int valid_toks = std::clamp(validTokenCount, 0, state.capacity);
    state.suspended_token_count = valid_toks;
    if (cache.num_compressed_blocks > 0 && cache.indexer_compressed_k.valid()) {
        const size_t elems = static_cast<size_t>(cache.num_compressed_blocks) * 128u;
        state.suspended_indexer_compressed_k.resize(elems);
        ctx_.memcpy_d2h(state.suspended_indexer_compressed_k.data(),
                        cache.indexer_compressed_k.data(), elems * sizeof(bf16));
    } else {
        state.suspended_indexer_compressed_k.clear();
    }
    if (cache.kv_stream_enabled) {
        if (cache.indexer_k_tail_only && cache.indexer_k.valid() && valid_toks > 0) {
            state.suspended_indexer_k_tail.resize(8u * 128u);
            ctx_.memcpy_d2h(state.suspended_indexer_k_tail.data(),
                            cache.indexer_k.data(), 8u * 128u * sizeof(bf16));
        } else {
            state.suspended_indexer_k_tail.clear();
        }
        cache.kv_stream_map = ops::QsaKvStreamMap{};
    } else if (valid_toks > 0) {
        const size_t elem_bytes = (cache.k.dtype() == aila::DType::s8) ? 1u : sizeof(bf16);
        const size_t row_bytes = 256u * elem_bytes;
        const size_t head_stride_bytes = static_cast<size_t>(state.capacity) * row_bytes;
        state.suspended_k.resize(2u * static_cast<size_t>(valid_toks) * row_bytes);
        state.suspended_v.resize(2u * static_cast<size_t>(valid_toks) * row_bytes);
        for (int h = 0; h < 2; ++h) {
            ctx_.memcpy_d2h(state.suspended_k.data() + size_t(h) * size_t(valid_toks) * row_bytes,
                            static_cast<const uint8_t*>(cache.k.data()) + size_t(h) * head_stride_bytes,
                            size_t(valid_toks) * row_bytes);
            ctx_.memcpy_d2h(state.suspended_v.data() + size_t(h) * size_t(valid_toks) * row_bytes,
                            static_cast<const uint8_t*>(cache.v.data()) + size_t(h) * head_stride_bytes,
                            size_t(valid_toks) * row_bytes);
        }
        if (cache.indexer_k.valid()) {
            state.suspended_indexer_k.resize(static_cast<size_t>(valid_toks) * 128u);
            ctx_.memcpy_d2h(state.suspended_indexer_k.data(), cache.indexer_k.data(),
                            static_cast<size_t>(valid_toks) * 128u * sizeof(bf16));
        }
    } else {
        state.suspended_k.clear();
        state.suspended_v.clear();
        state.suspended_indexer_k.clear();
    }
    cache.k = Tensor();
    cache.v = Tensor();
    cache.k_scale = Tensor();
    cache.v_scale = Tensor();
    cache.indexer_k = Tensor();
    cache.indexer_compressed_k = Tensor();
    state.gpu_suspended = true;
    ++state.buffer_gen;
    InvalidateState(state.state_id);
}

void Qwen4ExpMtpDraft::ResumeState(State& state) {
    if (!state.gpu_suspended) return;
    auto& cache = state.cache;
    const int capacity = state.capacity;
    if (cache.kv_stream_enabled) {
        const auto kv_dtype = state.kv_host_int8 ? aila::DType::s8 : aila::DType::bf16;
        const int slot_tokens = kMtpStreamResidentTokens;
        cache.k = Tensor::allocate(ctx_, {2, slot_tokens, 256}, kv_dtype);
        cache.v = Tensor::allocate(ctx_, {2, slot_tokens, 256}, kv_dtype);
        if (state.kv_host_int8) {
            cache.k_scale = Tensor::allocate(ctx_, {2, slot_tokens}, aila::DType::f32);
            cache.v_scale = Tensor::allocate(ctx_, {2, slot_tokens}, aila::DType::f32);
        }
        ops::qsa_kv_stream_init_map(ctx_, cache.kv_stream_map, capacity, slot_tokens / 4);
        cache.indexer_k = Allocate(8, 128);
        if (!state.suspended_indexer_k_tail.empty()) {
            ctx_.memcpy_h2d(cache.indexer_k.data(), state.suspended_indexer_k_tail.data(),
                            state.suspended_indexer_k_tail.size() * sizeof(bf16));
        } else {
            ctx_.queue().memset(cache.indexer_k.data(), 0, cache.indexer_k.size_bytes());
        }
    } else {
        cache.k = Tensor::allocate(ctx_, {2, capacity, 256}, aila::DType::bf16);
        cache.v = Tensor::allocate(ctx_, {2, capacity, 256}, aila::DType::bf16);
        cache.indexer_k = Allocate(capacity, 128);
        const int valid_toks = state.suspended_token_count;
        if (valid_toks > 0 && !state.suspended_k.empty()) {
            const size_t row_bytes = 256u * sizeof(bf16);
            const size_t head_stride_bytes = static_cast<size_t>(capacity) * row_bytes;
            for (int h = 0; h < 2; ++h) {
                ctx_.memcpy_h2d(static_cast<uint8_t*>(cache.k.data()) + size_t(h) * head_stride_bytes,
                                state.suspended_k.data() + size_t(h) * size_t(valid_toks) * row_bytes,
                                size_t(valid_toks) * row_bytes);
                ctx_.memcpy_h2d(static_cast<uint8_t*>(cache.v.data()) + size_t(h) * head_stride_bytes,
                                state.suspended_v.data() + size_t(h) * size_t(valid_toks) * row_bytes,
                                size_t(valid_toks) * row_bytes);
            }
        }
        if (valid_toks > 0 && !state.suspended_indexer_k.empty()) {
            ctx_.memcpy_h2d(cache.indexer_k.data(), state.suspended_indexer_k.data(),
                            state.suspended_indexer_k.size() * sizeof(bf16));
        }
    }
    cache.indexer_compressed_k = Allocate(std::max(1, capacity / 4), 128);
    if (!state.suspended_indexer_compressed_k.empty()) {
        ctx_.memcpy_h2d(cache.indexer_compressed_k.data(),
                        state.suspended_indexer_compressed_k.data(),
                        state.suspended_indexer_compressed_k.size() * sizeof(bf16));
    }
    std::vector<bf16>().swap(state.suspended_indexer_k_tail);
    std::vector<bf16>().swap(state.suspended_indexer_compressed_k);
    std::vector<uint8_t>().swap(state.suspended_k);
    std::vector<uint8_t>().swap(state.suspended_v);
    std::vector<bf16>().swap(state.suspended_indexer_k);
    state.suspended_token_count = 0;
    state.gpu_suspended = false;
    ++state.buffer_gen;
}

void Qwen4ExpMtpDraft::Step(State& state, const sycl::ext::oneapi::bfloat16* hidden, int token,
                            int position, bool kvOnly,
                            void (*onBeforeCpuCold)(void*), void* onBeforeCpuColdCtx,
                            int* greedyOutToken, float* greedyOutMargin,
                            bool syclQueueIdle, int asyncKvSlot) {
    if (TryStepL0(state, hidden, token, position, kvOnly, onBeforeCpuCold, onBeforeCpuColdCtx,
                  greedyOutToken, greedyOutMargin, syclQueueIdle, asyncKvSlot)) {
        return;
    }
    FlushAsyncL0Kv();
    if (l0_cache_) l0_cache_->last_step_was_l0 = false;
    auto& cache = state.cache;
    const int capacity = state.capacity > 0 ? state.capacity : static_cast<int>(cache.k.shape(1));
    Require(position >= 0 && position < capacity, "MTP position outside draft capacity");
    if (cache.kv_stream_enabled) {
        EnsureKvHostCapacity(state, position + 1);
    }
    auto& b = target_.buf_;
    auto& scratch = target_.linear_scratch_;
    Require(token >= 0 && token < target_.cfg_.vocab_size, "MTP token out of range");
    // The previous step's async row upload must have finished reading the
    // staging block before it is overwritten. Waiting on that copy keeps the
    // compute queue running, unlike the blocking ctx_.memcpy_h2d it replaces.
    const size_t ringSlot = static_cast<size_t>((hostEmbedTick_++) % kMtpHostEmbedRing);
    const size_t fenceSlot = ringSlot | 15u;
    bf16* stagedRow = hostEmbed_ + ringSlot * static_cast<size_t>(hidden_);
    if (hostEmbedEvents_[fenceSlot] != sycl::event{}) {
        hostEmbedEvents_[fenceSlot].wait_and_throw();
        hostEmbedEvents_[fenceSlot] = sycl::event{};
    }
    std::memcpy(stagedRow, embeddingTable_.ptr + size_t(token) * size_t(hidden_) * sizeof(bf16),
                size_t(hidden_) * sizeof(bf16));
    ops::grouped_rms_norm(ctx_, stagedRow, normEmbedding_->data_as<float>(), eps_,
                          embedNorm_.data_as<bf16>(), 1, 1, hidden_, true);
    if ((ringSlot & 15u) == 15u)
        hostEmbedEvents_[ringSlot] = ctx_.queue().ext_oneapi_submit_barrier();
    fcEmbedding_.ForwardDecodeRows(ctx_, scratch, embedNorm_, embedFc_, 1);
    ops::grouped_rms_norm(ctx_, hidden, normHidden_->data_as<float>(), eps_,
                          hiddenNorm_.data_as<bf16>(), 1, 1, hc_hidden_, true);
    fcHidden_.ForwardDecodeRows(ctx_, scratch, hiddenNorm_, b.hidden4, 4);
    auto* h = b.hidden4.data_as<bf16>();
    auto* e = embedFc_.data_as<bf16>();
    const int h_dim = hidden_;
    const int hc_dim = hc_hidden_;
    ctx_.queue().parallel_for(sycl::range<1>(static_cast<size_t>(hc_dim)), [=](sycl::id<1> i) {
        h[i] = bf16(float(h[i]) + float(e[i % h_dim]));
    });
    target_.RunHyperConnectionCombined(ctx_, layer_.attn_hc, 1, true, nullptr, nullptr);
    layer_.qkv_proj.ForwardDecodeRows(ctx_, scratch, b.x, b.full_qkv, 1);
    auto* p = b.full_qkv.data_as<bf16>();
    auto q = Tensor::view(ctx_, p, {1, q_proj_dim_});
    auto k = Tensor::view(ctx_, p + q_proj_dim_, {1, kv_dim_});
    auto v = Tensor::view(ctx_, p + q_proj_dim_ + kv_dim_, {1, kv_dim_});
    ops::QsaKvStreamWriteTarget stream_write_target{};
    if (cache.kv_stream_enabled) {
        stream_write_target.segments = cache.KvHostSegments(capacity);
        stream_write_target.page_table = cache.kv_stream_map.page_table.data_as<int32_t>();
        stream_write_target.host_capacity = capacity;
    }
    const ops::QsaKvStreamWriteTarget* stream_write_ptr =
        cache.kv_stream_enabled ? &stream_write_target : nullptr;
    ops::decode_prepare_qgkv_packed_partial(ctx_, q, k, v, b.q, b.z, *layer_.q_norm_weight,
                                            *layer_.k_norm_weight, cache.k, cache.v, position,
                                            q_heads_, kv_heads_, head_dim_,
                                            eps_, 64, target_.cfg_.rope.rope_theta, true, nullptr, nullptr, nullptr, 0, 0,
                                            target_.cfg_.rope.mrope_section[0],
                                            target_.cfg_.rope.mrope_section[1],
                                            target_.cfg_.rope.mrope_section[2],
                                            cache.k_scale.valid() ? &cache.k_scale : nullptr,
                                            cache.v_scale.valid() ? &cache.v_scale : nullptr,
                                            1, 0, stream_write_ptr);
    const int* active_indices = nullptr;
    int num_active_tokens = 0;
    const int* active_blocks = nullptr;
    int num_active_blocks = 0;
    // 2-block rolling ring for tail-only indexer_k: even blocks live in [0..3],
    // odd blocks in [4..7], so width<=4 speculative drafts never clobber the
    // preceding partial block on rollback.
    const int idx_k_base = cache.indexer_k_tail_only ? (((position / 4) & ~1) * 4) : 0;
    const bool sparse_qsa = !kvOnly && ((position + 1) / 4 > 512) &&
                            layer_.index_q_norm_weight != nullptr &&
                            cache.indexer_compressed_k.valid();
    if (!sparse_qsa) {
        ops::bf16_gemv_bf16(ctx_, layer_.index_k_weight, b.x.data_as<bf16>(),
                            cache.indexer_k.data_as<bf16>() + size_t(position - idx_k_base) * 128, 128, hidden_);
        if ((position + 1) % 4 == 0) {
            ops::qsa_compress_key_blocks(ctx_, cache.indexer_k, *layer_.index_k_norm_weight,
                                         cache.indexer_compressed_k, position / 4, 1, target_.cfg_.rope.rope_theta,
                                         true, nullptr, nullptr, nullptr, 0, 0,
                                         target_.cfg_.rope.mrope_section[0],
                                         target_.cfg_.rope.mrope_section[1],
                                         target_.cfg_.rope.mrope_section[2],
                                         idx_k_base);
            cache.num_compressed_blocks = (position + 1) / 4;
        }
        if (kvOnly) return;
    } else {
        ops::bf16_gemv_bf16(ctx_, *layer_.index_qk_weight, b.x.data_as<bf16>(),
                            b.indexer_qk.data_as<bf16>(), 640, hidden_);
        num_active_blocks = ops::qsa_prepare_causal_query_and_select_blocks(
            ctx_, b.indexer_qk, *layer_.index_q_norm_weight, *layer_.index_k_norm_weight,
            cache.indexer_k, b.indexer_q, b.indexer_block_scores, b.indexer_active_blocks,
            position, 512, 4, target_.cfg_.rope.rope_theta, true, nullptr, nullptr, nullptr, 0, 0,
            target_.cfg_.rope.mrope_section[0],
            target_.cfg_.rope.mrope_section[1],
            target_.cfg_.rope.mrope_section[2],
            &cache.indexer_compressed_k, &cache.num_compressed_blocks, idx_k_base);
        if (num_active_blocks > 0) {
            active_blocks = b.indexer_active_blocks.data_as<int>();
        }
    }
    if (cache.kv_stream_enabled) {
        const int visible_len = position + 1;
        const int num_complete_blocks = visible_len / 4;
        ops::qsa_kv_stream_resolve(
            ctx_, cache.kv_stream_map, cache.k, cache.v,
            cache.k_scale.valid() ? &cache.k_scale : nullptr,
            cache.v_scale.valid() ? &cache.v_scale : nullptr,
            stream_write_target.segments,
            active_blocks, 1, position, 512, 4,
            resolvedBlocks_, &resolvedTailIndices_);
        if (num_complete_blocks > 0) {
            active_blocks = resolvedBlocks_.data_as<int>();
            num_active_blocks = std::min(num_complete_blocks, 512);
            active_indices = nullptr;
            num_active_tokens = 0;
        } else {
            active_blocks = nullptr;
            num_active_blocks = 0;
            active_indices = resolvedTailIndices_.data_as<int>();
            num_active_tokens = visible_len;
        }
    }
    ops::attention_decode(ctx_, b.q, cache.k, cache.v, b.attn_out, b.decode_scores,
                          q_heads_, kv_heads_, head_dim_, position + 1,
                          &b.decode_attn_partials, &b.z, active_indices, num_active_tokens,
                          active_blocks, num_active_blocks,
                          cache.k_scale.valid() ? &cache.k_scale : nullptr,
                          cache.v_scale.valid() ? &cache.v_scale : nullptr);
    layer_.o_proj.ForwardDecodeRows(ctx_, scratch, b.attn_out, b.y, 1);
    target_.RunHyperConnectionCombined(ctx_, layer_.mlp_hc, 1, true, b.y.data_as<bf16>(),
                                       b.hc_inject_f32.data_as<float>());
    const bool use_cpu_cold = target_.expert_executor_.cpu_overlap_enabled() &&
                              target_.expert_executor_.x_host_ptr() != nullptr;
    aurex::moe_front_fused_bf16(ctx_.aurex(), layer_.router_w->data_as<bf16>(),
                                layer_.shared_expert_gate_w->data_as<bf16>(), b.x.data_as<bf16>(),
                                b.router_scores.data_as<bf16>(), b.shared_gate_buf.data_as<bf16>(),
                                use_cpu_cold ? target_.expert_executor_.x_host_ptr() : nullptr,
                                hidden_, num_experts_, 1);
    auto route = (num_experts_ == 512)
        ? aurex::router_softmax_topk512_bf16(
              ctx_.aurex(), b.router_scores.data_as<bf16>(),
              target_.router_host_ids_, target_.router_host_weights_, 1, top_k_, true)
        : ((num_experts_ == 256)
           ? aurex::router_softmax_topk256_bf16(
                 ctx_.aurex(), b.router_scores.data_as<bf16>(),
                 target_.router_host_ids_, target_.router_host_weights_, 1, top_k_, true)
           : ops::router_softmax_topk_device(
                 ctx_, b.router_scores.data_as<bf16>(), nullptr,
                 target_.router_host_ids_, target_.router_host_weights_, 1, num_experts_, top_k_, true));
    try { (void)route.get_info<sycl::info::event::command_execution_status>(); } catch (...) {}
    if (!layer_.shared_gate_up_proj.TryForwardSwiGLU(ctx_, b.x,
                                                     b.shared_inter_buf, shared_inter_, 1)) {
        layer_.shared_gate_up_proj.ForwardDecodeRows(ctx_, scratch, b.x, b.shared_gate_up_buf, 1);
        ops::moe_silu_gate_up_mul_flat(ctx_, b.shared_gate_up_buf.data_as<bf16>(),
                                       b.shared_inter_buf.data_as<bf16>(), 1, shared_inter_);
    }
    layer_.shared_down_proj.ForwardDecodeRows(ctx_, scratch, b.shared_inter_buf, b.shared_out_buf, 1);
    route.wait_and_throw();
    CompletePendingDraftSwaps();
    std::vector<bool> used_slot(static_cast<size_t>(num_slots_), false);
    std::array<bool, kMaxMtpExperts> resident_expert{};
    if (use_cpu_cold) {
        target_.expert_executor_.MarkComputeQueueSyncedAfterRoute();
        std::array<ops::MoeExpertSlotDev, kMaxMtpExpertsPerStep> gpu_slots{};
        std::array<int, kMaxMtpExpertsPerStep> gpu_ranks{};
        std::array<ops::MoeExpertSlotHost, kMaxMtpExpertsPerStep> cpu_sources{};
        std::array<int, kMaxMtpExpertsPerStep> cpu_ids{}, cpu_ranks{};
        for (int s = 0; s < num_slots_; ++s) {
            const int re = slot_pool_[size_t(s)].expert;
            if (re >= 0 && re < num_experts_) resident_expert[size_t(re)] = true;
        }
        int gpu_count = 0, cpu_count = 0;
        for (int r = 0; r < top_k_; ++r) {
            const int e = target_.router_host_ids_[r];
            Require(e >= 0 && e < num_experts_, "MTP expert id out of range");
            if (target_.cold_epoch_enabled_) {
                routeScore_[size_t(e)] += 1.0f;
            }
            int hit_slot = -1;
            for (int s = 0; s < num_slots_; ++s) {
                if (slot_pool_[size_t(s)].expert == e) {
                    hit_slot = s;
                    slot_pool_[size_t(s)].last_used = ++tick_;
                    used_slot[size_t(s)] = true;
                    break;
                }
            }
            if (hit_slot >= 0) {
                BuildSlotDev(hit_slot, e, gpu_slots[size_t(gpu_count)]);
                gpu_ranks[size_t(gpu_count)] = r;
                ++gpu_count;
            } else {
                cpu_sources[size_t(cpu_count)] = host_slots_[size_t(e)];
                cpu_ids[size_t(cpu_count)] = e;
                cpu_ranks[size_t(cpu_count)] = r;
                ++cpu_count;
            }
        }
        sycl::event last_gpu{};
        bool gpu_live = false;
        if (gpu_count > 0) {
            if (esimdSlotsHost_ && esimdRanksHost_ &&
                (hidden_ & 255) == 0 && (intermediate_ & 127) == 0 && (hidden_ & 3) == 0) {
                static_assert(sizeof(aurex::MoeNf4NestedSlotDesc) == sizeof(ops::MoeExpertSlotDev),
                              "MoeNf4NestedSlotDesc layout mismatch");
                for (int i = 0; i < gpu_count; ++i) {
                    std::memcpy(&esimdSlotsHost_[i], &gpu_slots[size_t(i)], sizeof(ops::MoeExpertSlotDev));
                    esimdRanksHost_[i] = gpu_ranks[size_t(i)];
                }
                last_gpu = aurex::moe_nf4_nested256_gate_up_swiglu_bf16(
                    ctx_.aurex(), esimdSlotsHost_, nullptr, nullptr, gu_nested_quant_map_dev_,
                    b.x.data_as<bf16>(), draftH_.data_as<bf16>(), gpu_count, hidden_, intermediate_);
                last_gpu = aurex::moe_nf4_nested256_down_to_rank_f32(
                    ctx_.aurex(), esimdSlotsHost_, nullptr, esimdRanksHost_, nullptr, dn_nested_quant_map_dev_,
                    draftH_.data_as<bf16>(), draftDown_.data_as<float>(), gpu_count, top_k_, intermediate_, hidden_,
                    &last_gpu);
            } else {
                last_gpu = ops::moe_decode_gate_up_swiglu_grouped(
                    ctx_, gpu_slots.data(), nullptr, b.x.data_as<bf16>(),
                    draftH_.data_as<bf16>(), gpu_count, hidden_, intermediate_, 64,
                    nullptr, nullptr, true, true);
                last_gpu = ops::moe_decode_down_to_rank_f32(
                    ctx_, gpu_slots.data(), gpu_ranks.data(), draftH_.data_as<bf16>(),
                    draftDown_.data_as<float>(), gpu_count, top_k_, intermediate_, hidden_, 64,
                    nullptr, nullptr, &last_gpu, true, true);
            }
            gpu_live = true;
        }
        if (cpu_count > 0) {
            if (onBeforeCpuCold) {
                onBeforeCpuCold(onBeforeCpuColdCtx);
                onBeforeCpuCold = nullptr;
            }
            last_gpu = ctx_.queue().ext_oneapi_submit_barrier();
            gpu_live = true;
            try { (void)last_gpu.get_info<sycl::info::event::command_execution_status>(); } catch (...) {}
            const auto* cpu_rows = target_.expert_executor_.ExecuteDraftCold(
                cpu_sources.data(), cpu_ids.data(), cpu_ranks.data(), cpu_count);
            ops::MoeCpuHostDownRows rows_with_weights = *cpu_rows;
            rows_with_weights.has_host_weights = true;
            for (int r = 0; r < top_k_; ++r) {
                rows_with_weights.host_weights[size_t(r)] = target_.router_host_weights_[r];
            }
            auto done = ops::moe_ordered_accumulate_cpu_host_rows(
                ctx_, draftDown_.data_as<float>(), nullptr, b.y.data_as<bf16>(),
                1, top_k_, hidden_, rows_with_weights,
                b.shared_out_buf.data_as<bf16>(), b.shared_gate_buf.data_as<bf16>(),
                gpu_live ? &last_gpu : nullptr);
            target_.expert_executor_.RecordDraftMergeEvent(done);
        } else {
            ops::MoeCpuHostDownRows empty_rows{};
            empty_rows.values = target_.expert_executor_.cpu_out_host_ptr();
            empty_rows.rows = 1;
            empty_rows.rank_to_row.fill(-1);
            empty_rows.has_host_weights = true;
            for (int r = 0; r < top_k_; ++r) {
                empty_rows.host_weights[size_t(r)] = target_.router_host_weights_[r];
            }
            (void)ops::moe_ordered_accumulate_cpu_host_rows(
                ctx_, draftDown_.data_as<float>(), nullptr, b.y.data_as<bf16>(),
                1, top_k_, hidden_, empty_rows,
                b.shared_out_buf.data_as<bf16>(), b.shared_gate_buf.data_as<bf16>(),
                gpu_live ? &last_gpu : nullptr);
        }
    } else {
        if (auto ev = AcquireExperts(target_.router_host_ids_, top_k_, slotIds_.data())) {
            slot_ready_ = *ev;
            slot_ready_valid_ = true;
        } else {
            slot_ready_valid_ = false;
        }
        ops::moe_decode_gate_up_swiglu_grouped(ctx_, slots_.data(), nullptr, b.x.data_as<bf16>(),
                                               b.moe_h.data_as<bf16>(), top_k_, hidden_, intermediate_, 64,
                                               slot_ready_valid_ ? &slot_ready_ : nullptr);
        auto done = ops::moe_decode_down_weighted_accumulate(
            ctx_, slots_.data(), nullptr, target_.router_host_weights_, b.moe_h.data_as<bf16>(), nullptr,
            b.y.data_as<bf16>(), top_k_, intermediate_, hidden_, 64, b.shared_out_buf.data_as<bf16>(),
            b.shared_gate_buf.data_as<bf16>());
        RecordSlotReaders(slotIds_.data(), top_k_, done);
    }
    target_.RunHyperConnectionCombined(ctx_, mixer_, 1, false,
                                       b.y.data_as<bf16>(), b.hc_inject_f32.data_as<float>());
    target_.ForwardLmHead(ctx_, b.x, b.logits, 1);

    // Async hot-expert promotion on copy_q_ for slots NOT read by this step.
    // Executed after ForwardLmHead is enqueued so host StageExpert overlaps GPU tail work,
    // and the async copy_q_ H2D overlaps the upcoming 40-layer target verify window.
    ScheduleDraftSwaps(used_slot, resident_expert);
}

void Qwen4ExpMtpDraft::StepBatchKvOnly(State& state, const bf16* hidden,
                                       const int* tokens, int count, int startPosition) {
    if (count <= 0) return;
    FlushAsyncL0Kv();
    if (l0_cache_) l0_cache_->last_step_was_l0 = false;
    const size_t hc_stride = static_cast<size_t>(hc_hidden_);
    const size_t h_stride = static_cast<size_t>(hidden_);
    if (count == 1 || target_.runtime_seq_capacity_ <= 1) {
        for (int i = 0; i < count; ++i) {
            Step(state, hidden + size_t(i) * hc_stride, tokens[i], startPosition + i, true);
        }
        return;
    }
    auto& cache = state.cache;
    const int capacity = state.capacity > 0 ? state.capacity : static_cast<int>(cache.k.shape(1));
    Require(startPosition >= 0 && startPosition + count <= capacity,
            "MTP batched position outside draft capacity");
    if (cache.kv_stream_enabled) {
        EnsureKvHostCapacity(state, startPosition + count);
    }
    ops::QsaKvSingleHostSegments stream_k_segs{};
    ops::QsaKvSingleHostSegments stream_v_segs{};
    if (cache.kv_stream_enabled) {
        stream_k_segs = cache.KvSingleHostSegments(capacity, false);
        stream_v_segs = cache.KvSingleHostSegments(capacity, true);
    }
    if (!batchEmbedHost_) {
        batchEmbedHost_ = static_cast<bf16*>(ctx_.alloc_host(
            static_cast<size_t>(kMtpBatchEmbedTile) * h_stride * sizeof(bf16)));
    }
    const int vocabSize = target_.cfg_.vocab_size;
    const int maxTile = std::min(kMtpBatchEmbedTile, target_.runtime_seq_capacity_);
    auto& b = target_.buf_;
    auto& scratch = target_.linear_scratch_;

    for (int offset = 0; offset < count;) {
        const int n = std::min(count - offset, maxTile);
        const int pos = startPosition + offset;
        if (n == 1) {
            Step(state, hidden + size_t(offset) * hc_stride, tokens[offset], pos, true);
            offset += 1;
            continue;
        }
        if (batchEmbedEvent_ != sycl::event{}) {
            batchEmbedEvent_.wait_and_throw();
            batchEmbedEvent_ = sycl::event{};
        }
        for (int r = 0; r < n; ++r) {
            const int tok = tokens[offset + r];
            Require(tok >= 0 && tok < vocabSize, "MTP token out of range");
            std::memcpy(batchEmbedHost_ + size_t(r) * h_stride,
                        embeddingTable_.ptr + size_t(tok) * h_stride * sizeof(bf16),
                        h_stride * sizeof(bf16));
        }
        ctx_.queue().memcpy(b.x.data(), batchEmbedHost_, size_t(n) * h_stride * sizeof(bf16));
        batchEmbedEvent_ = ctx_.queue().ext_oneapi_submit_barrier();

        ops::grouped_rms_norm(ctx_, b.x.data_as<bf16>(), normEmbedding_->data_as<float>(), eps_,
                              b.y.data_as<bf16>(), n, 1, hidden_, true);
        auto fcEmbIn = Tensor::view(ctx_, b.y.data_as<bf16>(), {n, hidden_});
        auto fcEmbOut = Tensor::view(ctx_, b.attn_out.data_as<bf16>(), {n, hidden_});
        fcEmbedding_.Forward(ctx_, scratch, fcEmbIn, fcEmbOut, n);

        auto hidNormOut = Tensor::view(ctx_, b.full_qkv.data_as<bf16>(), {4 * n, hidden_});
        ops::grouped_rms_norm(ctx_, hidden + size_t(offset) * hc_stride, normHidden_->data_as<float>(), eps_,
                              hidNormOut.data_as<bf16>(), n, 4, hidden_, true);
        auto hidFcOut = Tensor::view(ctx_, b.hidden4.data_as<bf16>(), {4 * n, hidden_});
        fcHidden_.Forward(ctx_, scratch, hidNormOut, hidFcOut, 4 * n);

        auto* h = b.hidden4.data_as<bf16>();
        const auto* e = b.attn_out.data_as<bf16>();
        const size_t total = static_cast<size_t>(n) * hc_stride;
        ctx_.queue().parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const size_t row = i / hc_stride;
            const size_t col = i % h_stride;
            h[i] = bf16(float(h[i]) + float(e[row * h_stride + col]));
        });

        target_.RunHyperConnectionCombined(ctx_, layer_.attn_hc, n, true, nullptr, nullptr);

        auto xIn = Tensor::view(ctx_, b.x.data_as<bf16>(), {n, hidden_});
        auto qkvOut = Tensor::view(ctx_, b.full_qkv.data_as<bf16>(), {n, fused_qkv_dim_});
        layer_.qkv_proj.Forward(ctx_, scratch, xIn, qkvOut, n);

        auto qView = Tensor::view(ctx_, b.q.data_as<bf16>(), {n, q_dim_});
        auto zView = Tensor::view(ctx_, b.z.data_as<bf16>(), {n, q_dim_});
        auto kView = Tensor::view(ctx_, b.k.data_as<bf16>(), {n, kv_dim_});
        auto vView = Tensor::view(ctx_, b.v.data_as<bf16>(), {n, kv_dim_});
        ops::split_qgkv(ctx_, qkvOut, qView, zView, kView, vView, n, q_heads_, kv_heads_, head_dim_);
        ops::head_rms_norm(ctx_, qView, *layer_.q_norm_weight, eps_, n, q_heads_, head_dim_);
        ops::head_rms_norm(ctx_, kView, *layer_.k_norm_weight, eps_, n, kv_heads_, head_dim_);
        ops::apply_rope_partial(ctx_, qView, kView, n, pos, q_heads_, kv_heads_, head_dim_, 64,
                                target_.cfg_.rope.rope_theta, true,
                                nullptr, nullptr, nullptr, 0, 0,
                                target_.cfg_.rope.mrope_section[0],
                                target_.cfg_.rope.mrope_section[1],
                                target_.cfg_.rope.mrope_section[2]);
        const int kvStride = static_cast<int>(cache.k.shape(1));
        ops::copy_to_cache(ctx_, kView, cache.k, n, pos, kv_heads_, head_dim_, kvStride,
                           cache.k_scale.valid() ? &cache.k_scale : nullptr,
                           nullptr,
                           cache.kv_stream_enabled ? &cache.kv_stream_map.page_table : nullptr,
                           nullptr,
                           cache.kv_stream_enabled ? &stream_k_segs : nullptr);
        ops::copy_to_cache(ctx_, vView, cache.v, n, pos, kv_heads_, head_dim_, kvStride,
                           cache.v_scale.valid() ? &cache.v_scale : nullptr,
                           nullptr,
                           cache.kv_stream_enabled ? &cache.kv_stream_map.page_table : nullptr,
                           nullptr,
                           cache.kv_stream_enabled ? &stream_v_segs : nullptr);

        if (cache.indexer_k_tail_only) {
            const int base_block = pos / 4;
            const int idx_k_base = base_block * 4;
            const int rem_in = pos - idx_k_base;
            if (rem_in > 0) {
                const int ring_in_off = (base_block & 1) * 4;
                ctx_.queue().memcpy(
                    indexerKStage_.data(),
                    cache.indexer_k.data_as<bf16>() + size_t(ring_in_off) * 128u,
                    size_t(rem_in) * 128u * sizeof(bf16));
            }
            auto idxKOut = Tensor::view(ctx_, indexerKStage_.data_as<bf16>() + size_t(rem_in) * 128u, {n, 128});
            layer_.index_k_proj.forward(ctx_, xIn, idxKOut, n);

            const int end_pos = pos + n;
            const int num_complete_blocks = end_pos / 4;
            if (num_complete_blocks > cache.num_compressed_blocks && cache.indexer_compressed_k.valid()) {
                const int blocks_to_compress = num_complete_blocks - cache.num_compressed_blocks;
                ops::qsa_compress_key_blocks(ctx_, indexerKStage_, *layer_.index_k_norm_weight,
                                             cache.indexer_compressed_k, cache.num_compressed_blocks,
                                             blocks_to_compress, target_.cfg_.rope.rope_theta, true, nullptr, nullptr,
                                             nullptr, 0, 0,
                                             target_.cfg_.rope.mrope_section[0],
                                             target_.cfg_.rope.mrope_section[1],
                                             target_.cfg_.rope.mrope_section[2],
                                             idx_k_base);
                cache.num_compressed_blocks = num_complete_blocks;
            }
            const int rem_out = end_pos % 4;
            if (rem_out > 0) {
                const int ring_out_off = ((end_pos / 4) & 1) * 4;
                const int src_off = (end_pos - rem_out) - idx_k_base;
                ctx_.queue().memcpy(
                    cache.indexer_k.data_as<bf16>() + size_t(ring_out_off) * 128u,
                    indexerKStage_.data_as<bf16>() + size_t(src_off) * 128u,
                    size_t(rem_out) * 128u * sizeof(bf16));
            }
        } else {
            auto idxKOut = Tensor::view(ctx_, cache.indexer_k.data_as<bf16>() + size_t(pos) * 128, {n, 128});
            layer_.index_k_proj.forward(ctx_, xIn, idxKOut, n);

            const int num_complete_blocks = (pos + n) / 4;
            if (num_complete_blocks > cache.num_compressed_blocks && cache.indexer_compressed_k.valid()) {
                const int blocks_to_compress = num_complete_blocks - cache.num_compressed_blocks;
                ops::qsa_compress_key_blocks(ctx_, cache.indexer_k, *layer_.index_k_norm_weight,
                                             cache.indexer_compressed_k, cache.num_compressed_blocks,
                                             blocks_to_compress, target_.cfg_.rope.rope_theta, true, nullptr, nullptr,
                                             nullptr, 0, 0,
                                             target_.cfg_.rope.mrope_section[0],
                                             target_.cfg_.rope.mrope_section[1],
                                             target_.cfg_.rope.mrope_section[2]);
                cache.num_compressed_blocks = num_complete_blocks;
            }
        }
        offset += n;
    }
}

namespace {

inline void draft_l0_check(ze_result_t res, const char* what) {
    if (res != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(std::string("Qwen4ExpMtpDraft L0 error at ") + what +
                                 " (ze_result=" + std::to_string(static_cast<int>(res)) + ")");
    }
}

inline void draft_l0_barrier(ze_command_list_handle_t cl, ze_event_handle_t sig = nullptr) {
    draft_l0_check(zeCommandListAppendBarrier(cl, sig, 0, nullptr), "zeCommandListAppendBarrier");
}

bool draft_bnb4_l0_eligible(const Bnb4BitLinear& lin) {
    if (!lin.supports_decode_graph() || lin.has_lora()) return false;
    if (!lin.packed_weight_tensor() || !lin.packed_weight_tensor()->valid()) return false;
    if (!lin.has_valid_absmax()) return false;
    if (lin.blocksize() != 64 || lin.in_features() <= 0 || (lin.in_features() % 64) != 0) return false;
    if (!lin.is_standard_nf4_qmap() && (!lin.quant_map_tensor() || !lin.quant_map_tensor()->valid())) return false;
    return true;
}

bool draft_bnb4_l0_eligible(const Projection& proj) {
    if (proj.IsNf4()) return draft_bnb4_l0_eligible(*proj.AsNf4());
    if (proj.IsBf16()) {
        const auto* lin = proj.AsBf16();
        return lin && lin->supports_decode_graph() &&
               lin->weight() && lin->weight()->valid() &&
               lin->weight()->dtype() == aila::DType::bf16 &&
               lin->in_features() > 0 && lin->out_features() > 0;
    }
    return false;
}

bool draft_hc_l0_ready(const Qwen4ExpHyperConnectionLayer& hc, bool with_inject) {
    if (!hc.hc_norm_weight) return false;
    if (with_inject && !hc.inject_w) return false;
    if (hc.w8a16) {
        return hc.mix_down_q8_w.valid() && hc.mix_down_q8_s.valid() &&
               hc.mix_up_q8_w.valid() && hc.mix_up_q8_s.valid();
    }
    return hc.mix_down_w != nullptr && hc.mix_up_w != nullptr;
}

void draft_append_bnb4_gemv_l0(aurex::Context& actx, ze_command_list_handle_t cl,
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

void draft_append_bnb4_gemv_l0(aurex::Context& actx, ze_command_list_handle_t cl,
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
        aurex::l0::append_gemv_bf16_l0(actx, cl, w_v, x_v, y_v);
        return;
    }
    draft_append_bnb4_gemv_l0(actx, cl, *proj.AsNf4(), x_ptr, y_ptr, rows);
}

void draft_append_bnb4_gate_up_swiglu_l0(aurex::Context& actx, ze_command_list_handle_t cl,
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
        aurex::l0::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, nullptr);
    } else {
        const auto q_v = aurex::TensorView::make_1d(
            const_cast<void*>(lin.quant_map_tensor()->data()), 16, aurex::DType::F32);
        aurex::l0::append_gemv_nf4_gate_up_swiglu_bf16_l0(actx, cl, w_v, s_v, x_v, y_v, gs, &q_v);
    }
}

void draft_append_bnb4_gate_up_swiglu_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                                         const Projection& proj, void* x_ptr, void* y_ptr,
                                         int ff_dim) {
    if (proj.IsBf16()) {
        const Linear& lin = *proj.AsBf16();
        const int K = lin.in_features();
        if (lin.out_features() != 2 * ff_dim) {
            throw std::runtime_error("Qwen4ExpMtpDraft L0 BF16 gate_up shape mismatch");
        }
        const auto w_v = aurex::TensorView::make_2d(
            const_cast<void*>(lin.weight()->data()), 2 * ff_dim, K, aurex::DType::BF16);
        const auto x_v = aurex::TensorView::make_1d(x_ptr, K, aurex::DType::BF16);
        const auto y_v = aurex::TensorView::make_1d(y_ptr, ff_dim, aurex::DType::BF16);
        aurex::detail::append_gemv_bf16_gate_up_swiglu_l0(actx, cl, w_v, x_v, y_v);
        return;
    }
    draft_append_bnb4_gate_up_swiglu_l0(actx, cl, *proj.AsNf4(), x_ptr, y_ptr, ff_dim);
}

void draft_append_hc_l0(aurex::Context& actx, ze_command_list_handle_t cl,
                        const Qwen4ExpHyperConnectionLayer& hc,
                        Qwen4ExpBuffers& buf,
                        const bf16* pending_y, const float* pending_inj,
                        bool with_inject, float eps, int hidden_size, int lowrank) {
    aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(
        actx, cl,
        buf.hidden4.data_as<bf16>(),
        pending_y, pending_inj,
        hc.hc_norm_weight->data_as<float>(),
        buf.hc_N.data_as<bf16>(),
        eps, 1, 4, hidden_size, /*plus_one=*/true);
    draft_l0_barrier(cl);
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
            lowrank, hidden_size, 4, 1);
        draft_l0_barrier(cl);
        aurex::l0::append_hc_decode_up_mix_w8a16_bf16_l0(
            actx, cl,
            buf.hc_mix_down.data_as<bf16>(),
            hc.mix_up_q8_w.data_as<int8_t>(),
            hc.mix_up_q8_s.data(), su_dt,
            buf.hc_N.data_as<bf16>(),
            buf.x.data_as<bf16>(),
            lowrank, hidden_size, 4, 1);
        return;
    }
    aurex::l0::append_hc_decode_down_inject_bf16_l0(
        actx, cl,
        buf.hc_N.data_as<bf16>(),
        hc.mix_down_w->data_as<bf16>(),
        with_inject ? hc.inject_w->data_as<bf16>() : nullptr,
        buf.hc_mix_down.data_as<bf16>(),
        with_inject ? buf.hc_inject_f32.data_as<float>() : nullptr,
        lowrank, hidden_size, 4, 1);
    draft_l0_barrier(cl);
    aurex::l0::append_hc_decode_up_mix_bf16_l0(
        actx, cl,
        buf.hc_mix_down.data_as<bf16>(),
        hc.mix_up_w->data_as<bf16>(),
        buf.hc_N.data_as<bf16>(),
        buf.x.data_as<bf16>(),
        lowrank, hidden_size, 4, 1);
}

} // namespace

void Qwen4ExpMtpDraft::ReleaseL0DraftCache() noexcept {
    if (l0_cache_) {
        l0_cache_->destroy();
        l0_cache_.reset();
    }
}

void Qwen4ExpMtpDraft::FlushAsyncL0Kv() {
    if (l0_cache_ && l0_cache_->last_async_ev >= 0 && l0_cache_->events) {
        draft_l0_check(
            zeEventHostSynchronize(
                l0_cache_->events->event(static_cast<uint32_t>(l0_cache_->last_async_ev)),
                UINT64_MAX),
            "sync draft async kvOnly");
        l0_cache_->last_async_ev = -1;
    }
}

void Qwen4ExpMtpDraft::InvalidateState(uint64_t state_id) noexcept {
    if (state_id == 0 || !l0_cache_) return;
    try { FlushAsyncL0Kv(); } catch (...) {}
    auto& dc = *l0_cache_;
    for (auto it = dc.entries.begin(); it != dc.entries.end(); ) {
        if (it->state_id == state_id) {
            if (it->cl) (void)zeCommandListDestroy(it->cl);
            if (it->d_kv_maps && dc.actx && dc.actx->ze_context()) {
                (void)zeMemFree(dc.actx->ze_context(), it->d_kv_maps);
            }
            it = dc.entries.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = dc.copy_entries.begin(); it != dc.copy_entries.end(); ) {
        if (it->state_id == state_id) {
            if (it->cl) (void)zeCommandListDestroy(it->cl);
            it = dc.copy_entries.erase(it);
        } else {
            ++it;
        }
    }
}

bool Qwen4ExpMtpDraft::LastStepUsedL0() const noexcept {
    return l0_cache_ && l0_cache_->last_step_was_l0;
}

bool Qwen4ExpMtpDraft::TryCopyHiddenL0Async(bf16* dst, const bf16* src, size_t elems, uint64_t state_id) {
    if (!l0_cache_ || !l0_cache_->actx || !l0_cache_->events || !dst || !src || elems == 0) {
        return false;
    }
    auto& dc = *l0_cache_;
    auto& actx = *dc.actx;
    const uint64_t cur_runtime_gen = target_.runtime_generation();
    dc.purge_for_runtime_gen(cur_runtime_gen);
    const size_t bytes = elems * sizeof(bf16);
    L0DraftCache::CopyEntry* found = nullptr;
    for (auto& c : dc.copy_entries) {
        if (c.state_id == state_id && c.runtime_gen == cur_runtime_gen &&
            c.dst == dst && c.src == src && c.bytes == bytes) {
            found = &c;
            break;
        }
    }
    if (!found) {
        if (dc.copy_entries.size() >= 16) {
            actx.sync_compute();
            for (auto& c : dc.copy_entries) {
                if (c.cl) (void)zeCommandListDestroy(c.cl);
            }
            dc.copy_entries.clear();
        }
        L0DraftCache::CopyEntry ce{};
        ce.state_id = state_id;
        ce.runtime_gen = cur_runtime_gen;
        ce.dst = dst;
        ce.src = src;
        ce.bytes = bytes;
        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        draft_l0_check(zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &ce.cl),
                       "draft copy_hidden cl create");
        draft_l0_check(zeCommandListAppendMemoryCopy(ce.cl, dst, src, bytes, nullptr, 0, nullptr),
                       "draft copy_hidden append");
        draft_l0_barrier(ce.cl, dc.events->event(1));
        draft_l0_check(zeCommandListClose(ce.cl), "draft copy_hidden close");
        dc.copy_entries.push_back(ce);
        found = &dc.copy_entries.back();
    }
    dc.events->reset(1);
    draft_l0_check(
        zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), 1, &found->cl, nullptr),
        "exec draft copy_hidden");
    dc.last_async_ev = 1;
    return true;
}

bool Qwen4ExpMtpDraft::TryStepL0(
    State& state, const bf16* hidden, int token, int position, bool kvOnly,
    void (*onBeforeCpuCold)(void*), void* onBeforeCpuColdCtx,
    int* greedyOutToken, float* greedyOutMargin,
    bool syclQueueIdle, int asyncKvSlot) {
    static const bool s_l0_draft = aila::env::read_flag("AILA_Q4E_MTP_L0_DRAFT", true);
    const bool partial_slots = (num_slots_ < num_experts_);
    // Keep legacy SYCL overlapped kvOnly (asyncKvSlot < 0) on ctx_.queue(); use native L0 for
    // full draft steps and async L0 kvOnly tail slots (0..2). Partial-slot full steps need the
    // target executor's CPU cold path and host x mirror; kvOnly never touches MoE.
    if ((kvOnly && (asyncKvSlot < 0 || asyncKvSlot >= 3)) ||
        (!kvOnly && asyncKvSlot >= 0) ||
        !s_l0_draft || !d_draft_slots_ || !d_draft_slot_map_ ||
        num_slots_ <= 0 || num_slots_ > num_experts_ ||
        (!kvOnly && partial_slots &&
         (!target_.expert_executor_.cpu_overlap_enabled() ||
          target_.expert_executor_.x_host_ptr() == nullptr))) {
        return false;
    }
    const bool dims_ok =
        (hidden_ == 2048 && hc_lowrank_ == 256 && num_experts_ == 256) ||
        (hidden_ == 2560 && hc_lowrank_ == 320 && num_experts_ == 512);
    const int heads_per_kv = (kv_heads_ > 0 && (q_heads_ % kv_heads_) == 0) ? (q_heads_ / kv_heads_) : 0;
    const bool sdpa_ok = (heads_per_kv == 4 || heads_per_kv == 8 || heads_per_kv == 12) && head_dim_ == 256;
    const bool head_ok =
        (target_.lmHeadNf4Enabled_ && target_.lm_head_nf4_weight_.valid() && target_.lm_head_nf4_absmax_.valid()) ||
        (target_.lmHeadQ8Enabled_ && target_.lm_head_q8_weight_.valid() && target_.lm_head_q8_scale_.valid());
    if (!dims_ok || !sdpa_ok || !head_ok ||
        !draft_bnb4_l0_eligible(fcEmbedding_) || !draft_bnb4_l0_eligible(fcHidden_) ||
        !draft_bnb4_l0_eligible(layer_.qkv_proj) || !draft_bnb4_l0_eligible(layer_.o_proj) ||
        !draft_bnb4_l0_eligible(layer_.shared_gate_up_proj) || !draft_bnb4_l0_eligible(layer_.shared_down_proj) ||
        !draft_hc_l0_ready(layer_.attn_hc, true) || !draft_hc_l0_ready(layer_.mlp_hc, true) ||
        !draft_hc_l0_ready(mixer_, false) ||
        !normEmbedding_ || !normHidden_ || !layer_.q_norm_weight || !layer_.k_norm_weight ||
        !layer_.index_k_norm_weight || !layer_.index_q_norm_weight || !layer_.index_qk_weight ||
        !layer_.router_w || !layer_.shared_expert_gate_w) {
        return false;
    }

    auto& cache = state.cache;
    const int capacity = state.capacity > 0 ? state.capacity : static_cast<int>(cache.k.shape(1));
    Require(position >= 0 && position < capacity, "MTP position outside draft capacity");
    Require(token >= 0 && token < target_.cfg_.vocab_size, "MTP token out of range");
    if (cache.kv_stream_enabled) {
        EnsureKvHostCapacity(state, position + 1);
    }

    const bool sparse_phase = !kvOnly && ((position + 1) / 4 > 512) &&
                              cache.indexer_compressed_k.valid();
    auto& b = target_.buf_;
    if (sparse_phase) {
        if (!b.qsa_tile_block_scores.valid() ||
            b.qsa_tile_block_scores.shape(1) < (capacity / 4) ||
            !b.qsa_tile_active_blocks.valid() ||
            b.qsa_tile_active_blocks.shape(1) < 516) {
            return false;
        }
    }

    aurex::Context& actx = ctx_.aurex();
    if (!l0_cache_) {
        l0_cache_ = std::make_unique<L0DraftCache>();
        l0_cache_->actx = &actx;
        l0_cache_->events = std::make_unique<aurex::EventPool>(actx, 8, true, false);
        l0_cache_->sdpa_split = std::clamp(aila::env::read_int("AILA_Q4E_L0_SDPA_SPLIT", 64), 32, 128);
        ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
        ze_host_mem_alloc_desc_t hdesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
        auto alloc_d = [&](size_t bytes) -> void* {
            void* p = nullptr;
            draft_l0_check(zeMemAllocDevice(actx.ze_context(), &mdesc, bytes, 64, actx.ze_device(), &p), "draft alloc_d");
            return p;
        };
        auto alloc_h = [&](size_t bytes) -> void* {
            void* p = nullptr;
            draft_l0_check(zeMemAllocHost(actx.ze_context(), &hdesc, bytes, 64, &p), "draft alloc_h");
            return p;
        };
        l0_cache_->d_ctrl = static_cast<aurex::GraphControl*>(alloc_d(sizeof(aurex::GraphControl)));
        l0_cache_->h_ctrl = static_cast<aurex::GraphControl*>(alloc_h(sizeof(aurex::GraphControl)));
        l0_cache_->h_embed_row = static_cast<bf16*>(alloc_h(static_cast<size_t>(hidden_) * sizeof(bf16)));
        for (int ks = 0; ks < 3; ++ks) {
            l0_cache_->h_ctrl_kv[ks] = static_cast<aurex::GraphControl*>(alloc_h(sizeof(aurex::GraphControl)));
            l0_cache_->h_embed_row_kv[ks] = static_cast<bf16*>(alloc_h(static_cast<size_t>(hidden_) * sizeof(bf16)));
            l0_cache_->h_kv_segs_kv[ks] = static_cast<aurex::KvStreamWriteDesc*>(
                alloc_h(sizeof(aurex::KvStreamWriteDesc)));
        }
        l0_cache_->d_router_ids = static_cast<int32_t*>(alloc_d(64));
        l0_cache_->d_router_weights = static_cast<float*>(alloc_d(64));
        l0_cache_->d_kv_segs = static_cast<aurex::KvStreamWriteDesc*>(alloc_d(sizeof(aurex::KvStreamWriteDesc)));
        l0_cache_->h_kv_segs = static_cast<aurex::KvStreamWriteDesc*>(alloc_h(sizeof(aurex::KvStreamWriteDesc)));
        l0_cache_->d_argmax_scratch = static_cast<int32_t*>(alloc_d(320 * sizeof(int32_t)));
        l0_cache_->d_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(alloc_d(sizeof(aurex::ArgmaxMarginResult)));
        l0_cache_->h_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(alloc_h(sizeof(aurex::ArgmaxMarginResult)));
        if (partial_slots) {
            l0_cache_->h_x = static_cast<bf16*>(alloc_h(static_cast<size_t>(hidden_) * sizeof(bf16)));
            l0_cache_->h_router_ids = static_cast<int32_t*>(alloc_h(static_cast<size_t>(top_k_) * sizeof(int32_t)));
            l0_cache_->h_cpu_out = static_cast<float*>(alloc_h(
                static_cast<size_t>(top_k_) * static_cast<size_t>(hidden_) * sizeof(float)));
            l0_cache_->h_cpu_rank_to_row = static_cast<int32_t*>(
                alloc_h(static_cast<size_t>(top_k_) * sizeof(int32_t)));
        }
    }

    auto& dc = *l0_cache_;
    const bool with_argmax = (!kvOnly && greedyOutToken != nullptr);
    const bool kv_stream = cache.kv_stream_enabled;
    const bool kv_int8 = (cache.k.dtype() == aila::DType::s8);
    const bool tail_only = cache.indexer_k_tail_only;
    const int ring_bank = tail_only ? ((position / 4) & 1) : 0;

    const size_t need_partials = static_cast<size_t>(q_heads_) * static_cast<size_t>(dc.sdpa_split) * 272u;
    float* sdpa_partials_ptr = nullptr;
    if (b.decode_attn_partials.valid() &&
        b.decode_attn_partials.dtype() == aila::DType::f32 &&
        b.decode_attn_partials.numel() >= static_cast<int64_t>(need_partials)) {
        sdpa_partials_ptr = b.decode_attn_partials.data_as<float>();
    } else {
        if (!dc.d_sdpa_partials) {
            ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
            draft_l0_check(zeMemAllocDevice(actx.ze_context(), &mdesc, need_partials * sizeof(float), 64,
                                            actx.ze_device(), reinterpret_cast<void**>(&dc.d_sdpa_partials)),
                           "draft alloc d_sdpa_partials");
        }
        sdpa_partials_ptr = dc.d_sdpa_partials;
    }

    const void* k_ptr = cache.k.data();
    const void* v_ptr = cache.v.data();
    const void* ks_ptr = cache.k_scale.valid() ? cache.k_scale.data() : nullptr;
    const void* vs_ptr = cache.v_scale.valid() ? cache.v_scale.data() : nullptr;
    const void* ik_ptr = cache.indexer_k.data();
    const void* ck_ptr = cache.indexer_compressed_k.valid() ? cache.indexer_compressed_k.data() : nullptr;
    const void* pt_ptr = kv_stream ? cache.kv_stream_map.page_table.data() : nullptr;
    const void* sc_ptr = sparse_phase ? b.qsa_tile_block_scores.data() : nullptr;
    const void* ab_ptr = sparse_phase ? b.qsa_tile_active_blocks.data() : nullptr;

    const int kv_slot = kvOnly ? asyncKvSlot : -1;
    bf16* h_embed_ptr = (kv_slot >= 0) ? dc.h_embed_row_kv[kv_slot] : dc.h_embed_row;
    aurex::GraphControl* h_ctrl_ptr = (kv_slot >= 0) ? dc.h_ctrl_kv[kv_slot] : dc.h_ctrl;
    aurex::KvStreamWriteDesc* h_kv_segs_ptr = (kv_slot >= 0) ? dc.h_kv_segs_kv[kv_slot] : dc.h_kv_segs;
    const uint32_t sig_ev_idx = (kv_slot >= 0) ? static_cast<uint32_t>(2 + kv_slot) : 0u;

    const uint64_t cur_runtime_gen = target_.runtime_generation();
    dc.purge_for_runtime_gen(cur_runtime_gen);

    L0DraftCache::Entry* found = nullptr;
    for (auto& e : dc.entries) {
        if (e.state_id == state.state_id && e.buffer_gen == state.buffer_gen &&
            e.runtime_gen == cur_runtime_gen &&
            e.hidden_ptr == hidden && e.k_ptr == k_ptr && e.v_ptr == v_ptr &&
            e.k_scale_ptr == ks_ptr && e.v_scale_ptr == vs_ptr &&
            e.idx_k_ptr == ik_ptr && e.comp_k_ptr == ck_ptr && e.pt_ptr == pt_ptr &&
            e.hidden4_ptr == b.hidden4.data() && e.x_ptr == b.x.data() &&
            e.y_ptr == b.y.data() && e.logits_ptr == b.logits.data() &&
            e.partials_ptr == sdpa_partials_ptr && e.qsa_scores_ptr == sc_ptr &&
            e.qsa_active_ptr == ab_ptr && e.capacity == capacity &&
            e.ring_bank == ring_bank && e.kv_slot == kv_slot && e.kv_only == kvOnly &&
            e.sparse_phase == sparse_phase && e.kv_stream == kv_stream &&
            e.kv_int8 == kv_int8 && e.tail_only == tail_only &&
            e.lm_head_nf4 == target_.lmHeadNf4Enabled_ && e.lm_head_q8 == target_.lmHeadQ8Enabled_ &&
            e.with_argmax == with_argmax && e.partial_slots == partial_slots) {
            found = &e;
            break;
        }
    }

    if (!found) {
        if (dc.entries.size() >= 24) {
            actx.sync_compute();
            for (auto& e : dc.entries) {
                if (e.cl) (void)zeCommandListDestroy(e.cl);
                if (e.d_kv_maps && dc.actx && dc.actx->ze_context()) {
                    (void)zeMemFree(dc.actx->ze_context(), e.d_kv_maps);
                }
            }
            dc.entries.clear();
        }
        L0DraftCache::Entry entry{};
        if (kv_stream) {
            ze_device_mem_alloc_desc_t mdesc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
            draft_l0_check(zeMemAllocDevice(actx.ze_context(), &mdesc,
                                            sizeof(aurex::QsaKvStreamMapDesc), 64,
                                            actx.ze_device(),
                                            reinterpret_cast<void**>(&entry.d_kv_maps)),
                           "draft alloc entry.d_kv_maps");
            auto& m = cache.kv_stream_map;
            aurex::QsaKvStreamMapDesc h_map{};
            h_map.page_table = m.page_table.data_as<int32_t>();
            h_map.slot_block = m.slot_block.data_as<int32_t>();
            h_map.slot_stamp = m.slot_stamp.data_as<int32_t>();
            h_map.slot_ref = m.slot_ref.data_as<int32_t>();
            h_map.miss_block = m.miss_block.data_as<int32_t>();
            h_map.miss_slot = m.miss_slot.data_as<int32_t>();
            h_map.ctl = m.ctl.data_as<int32_t>();
            h_map.n_blocks = m.n_blocks;
            h_map.n_slots = m.n_slots;
            ctx_.memcpy_h2d(entry.d_kv_maps, &h_map, sizeof(h_map));
        }
        entry.state_id = state.state_id;
        entry.buffer_gen = state.buffer_gen;
        entry.runtime_gen = cur_runtime_gen;
        entry.hidden_ptr = hidden;
        entry.k_ptr = k_ptr;
        entry.v_ptr = v_ptr;
        entry.k_scale_ptr = ks_ptr;
        entry.v_scale_ptr = vs_ptr;
        entry.idx_k_ptr = ik_ptr;
        entry.comp_k_ptr = ck_ptr;
        entry.pt_ptr = pt_ptr;
        entry.hidden4_ptr = b.hidden4.data();
        entry.x_ptr = b.x.data();
        entry.y_ptr = b.y.data();
        entry.logits_ptr = b.logits.data();
        entry.partials_ptr = sdpa_partials_ptr;
        entry.qsa_scores_ptr = sc_ptr;
        entry.qsa_active_ptr = ab_ptr;
        entry.capacity = capacity;
        entry.ring_bank = ring_bank;
        entry.kv_slot = kv_slot;
        entry.kv_only = kvOnly;
        entry.sparse_phase = sparse_phase;
        entry.kv_stream = kv_stream;
        entry.kv_int8 = kv_int8;
        entry.tail_only = tail_only;
        entry.lm_head_nf4 = target_.lmHeadNf4Enabled_;
        entry.lm_head_q8 = target_.lmHeadQ8Enabled_;
        entry.with_argmax = with_argmax;
        entry.partial_slots = partial_slots;

        ze_command_list_desc_t cld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
        draft_l0_check(zeCommandListCreate(actx.ze_context(), actx.ze_device(), &cld, &entry.cl), "draft cl create");
        ze_command_list_handle_t cl = entry.cl;

        // 1. Upload staged embedding row + GraphControl (+ KvStreamWriteDesc if streamed).
        draft_l0_check(zeCommandListAppendMemoryCopy(
                           cl, embed_.data(), h_embed_ptr, static_cast<size_t>(hidden_) * sizeof(bf16),
                           nullptr, 0, nullptr),
                       "draft copy embed");
        draft_l0_check(zeCommandListAppendMemoryCopy(
                           cl, dc.d_ctrl, h_ctrl_ptr, sizeof(aurex::GraphControl),
                           nullptr, 0, nullptr),
                       "draft copy d_ctrl");
        if (kv_stream) {
            draft_l0_check(zeCommandListAppendMemoryCopy(
                               cl, dc.d_kv_segs, h_kv_segs_ptr, sizeof(aurex::KvStreamWriteDesc),
                               nullptr, 0, nullptr),
                           "draft copy d_kv_segs");
        }
        draft_l0_barrier(cl);

        // 2. Pre-FC RMSNorms (in parallel) + FC projections (in parallel) + broadcast add.
        aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(
            actx, cl, embed_.data_as<bf16>(), nullptr, nullptr,
            normEmbedding_->data_as<float>(), embedNorm_.data_as<bf16>(),
            eps_, 1, 1, hidden_, true);
        aurex::l0::append_hc_inject_add_grouped_rms_norm_bf16_l0(
            actx, cl, const_cast<bf16*>(hidden), nullptr, nullptr,
            normHidden_->data_as<float>(), hiddenNorm_.data_as<bf16>(),
            eps_, 1, 1, hc_hidden_, true);
        draft_l0_barrier(cl);

        draft_append_bnb4_gemv_l0(actx, cl, fcEmbedding_, embedNorm_.data(), embedFc_.data(), 1);
        draft_append_bnb4_gemv_l0(actx, cl, fcHidden_, hiddenNorm_.data(), b.hidden4.data(), 4);
        draft_l0_barrier(cl);

        aurex::l0::append_broadcast_add_rows_bf16_l0(
            actx, cl, b.hidden4.data_as<bf16>(), embedFc_.data_as<bf16>(), 4, hidden_);
        draft_l0_barrier(cl);

        // 3. Attention HC + QKV + Indexer K/QK.
        draft_append_hc_l0(actx, cl, layer_.attn_hc, b, nullptr, nullptr,
                           /*with_inject=*/true, eps_, hidden_, hc_lowrank_);
        draft_l0_barrier(cl);

        const auto x_v = aurex::TensorView::make_1d(b.x.data(), hidden_, aurex::DType::BF16);
        if (!sparse_phase) {
            const auto w_idxk = aurex::TensorView::make_2d(
                const_cast<void*>(layer_.index_k_weight.data()), 128, hidden_, aurex::DType::BF16);
            const auto out_v = aurex::TensorView::make_1d(b.indexer_qk.data(), 128, aurex::DType::BF16);
            aurex::l0::append_gemv_bf16_l0(actx, cl, w_idxk, x_v, out_v);
        } else {
            const auto w_idxqk = aurex::TensorView::make_2d(
                const_cast<void*>(layer_.index_qk_weight->data()), 640, hidden_, aurex::DType::BF16);
            const auto out_v = aurex::TensorView::make_1d(b.indexer_qk.data(), 640, aurex::DType::BF16);
            aurex::l0::append_gemv_bf16_l0(actx, cl, w_idxqk, x_v, out_v);
        }
        draft_append_bnb4_gemv_l0(actx, cl, layer_.qkv_proj, b.x.data(), b.full_qkv.data(), 1);
        draft_l0_barrier(cl);

        const int kv_stride = static_cast<int>(cache.k.shape(1));
        const aurex::DType kv_dtype = kv_int8 ? aurex::DType::I8 : aurex::DType::BF16;
        bf16* idx_k_bank_ptr = cache.indexer_k.data_as<bf16>() + static_cast<size_t>(ring_bank) * 4u * 128u;
        aurex::l0::append_qsa_prepare_q_compress_k_ctrl_l0(
            actx, cl,
            b.indexer_qk.data_as<bf16>(),
            sparse_phase ? layer_.index_q_norm_weight->data_as<bf16>() : nullptr,
            layer_.index_k_norm_weight->data_as<bf16>(),
            idx_k_bank_ptr,
            cache.indexer_compressed_k.data_as<bf16>(),
            sparse_phase ? b.indexer_q.data_as<bf16>() : nullptr,
            dc.d_ctrl, 1, target_.cfg_.rope.rope_theta, tail_only);
        aurex::l0::append_decode_prepare_qgkv_partial_ext_ctrl_l0(
            actx, cl,
            b.full_qkv.data_as<bf16>(),
            layer_.q_norm_weight->data_as<bf16>(),
            layer_.k_norm_weight->data_as<bf16>(),
            b.q.data_as<bf16>(),
            b.z.data_as<bf16>(),
            cache.k.data(), cache.v.data(), kv_dtype,
            cache.k_scale.valid() ? cache.k_scale.data_as<float>() : nullptr,
            cache.v_scale.valid() ? cache.v_scale.data_as<float>() : nullptr,
            kv_stream ? dc.d_kv_segs : nullptr,
            dc.d_ctrl,
            1, q_heads_, kv_heads_, head_dim_,
            /*rotary_dim=*/64, kv_stride, target_.cfg_.rope.rope_theta, eps_);

        if (kvOnly) {
            draft_l0_barrier(cl, dc.events->event(sig_ev_idx));
            draft_l0_check(zeCommandListClose(cl), "draft cl close (kvOnly)");
        } else {
            draft_l0_barrier(cl);
            if (sparse_phase) {
                const int score_stride = static_cast<int>(b.qsa_tile_block_scores.shape(1));
                aurex::l0::append_qsa_score_and_select_blocks_ctrl_l0(
                    actx, cl,
                    b.indexer_q.data_as<bf16>(),
                    cache.indexer_compressed_k.data_as<bf16>(),
                    b.qsa_tile_block_scores.data_as<float>(),
                    b.qsa_tile_active_blocks.data_as<int32_t>(),
                    dc.d_ctrl, 1, score_stride, 512);
                draft_l0_barrier(cl);
            }
            if (kv_stream) {
                aurex::l0::append_qsa_kv_stream_resolve_ctrl_l0(
                    actx, cl,
                    entry.d_kv_maps, dc.d_kv_segs,
                    cache.k.data(), cache.v.data(), kv_dtype,
                    cache.k_scale.valid() ? cache.k_scale.data_as<float>() : nullptr,
                    cache.v_scale.valid() ? cache.v_scale.data_as<float>() : nullptr,
                    sparse_phase ? b.qsa_tile_active_blocks.data_as<int32_t>() : nullptr,
                    resolvedBlocks_.data_as<int32_t>(),
                    dc.d_ctrl, 1, kv_heads_, kv_stride, head_dim_, 512);
                draft_l0_barrier(cl);
            }

            const int* sdpa_ab = kv_stream
                ? resolvedBlocks_.data_as<int32_t>()
                : (sparse_phase ? b.qsa_tile_active_blocks.data_as<int32_t>() : nullptr);
            const int sdpa_ab_stride = (sdpa_ab != nullptr) ? 516 : 0;
            const float sdpa_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
            aurex::l0::append_sdpa_decode_qsa_d256_ctrl_l0(
                actx, cl,
                b.q.data_as<bf16>(),
                cache.k.data(), cache.v.data(), kv_dtype,
                cache.k_scale.valid() ? cache.k_scale.data_as<float>() : nullptr,
                cache.v_scale.valid() ? cache.v_scale.data_as<float>() : nullptr,
                b.z.data_as<bf16>(),
                b.attn_out.data_as<bf16>(),
                sdpa_partials_ptr,
                dc.d_ctrl,
                1, q_heads_, kv_heads_, kv_stride, dc.sdpa_split,
                512, sdpa_ab, sdpa_ab_stride, sdpa_scale);
            draft_l0_barrier(cl);

            draft_append_bnb4_gemv_l0(actx, cl, layer_.o_proj, b.attn_out.data(), b.y.data(), 1);
            draft_l0_barrier(cl);

            // 4. MLP HC + Router + 100%-GPU-Resident Routed MoE + Shared Expert + Accumulate.
            draft_append_hc_l0(actx, cl, layer_.mlp_hc, b,
                               b.y.data_as<bf16>(), b.hc_inject_f32.data_as<float>(),
                               /*with_inject=*/true, eps_, hidden_, hc_lowrank_);
            draft_l0_barrier(cl);

            aurex::l0::append_moe_front_fused_bf16_l0(
                actx, cl,
                layer_.router_w->data_as<bf16>(),
                layer_.shared_expert_gate_w->data_as<bf16>(),
                b.x.data_as<bf16>(),
                b.router_scores.data_as<bf16>(),
                b.shared_gate_buf.data_as<bf16>(),
                partial_slots ? dc.h_x : nullptr, hidden_, num_experts_, 1);
            draft_l0_barrier(cl);

            if (num_experts_ == 512) {
                aurex::l0::append_router_softmax_topk512_bf16_l0(
                    actx, cl, b.router_scores.data_as<bf16>(),
                    dc.d_router_ids, dc.d_router_weights, 1, top_k_, true);
            } else {
                aurex::l0::append_router_softmax_topk256_bf16_l0(
                    actx, cl, b.router_scores.data_as<bf16>(),
                    dc.d_router_ids, dc.d_router_weights, 1, top_k_, true);
            }
            draft_l0_barrier(cl);
            if (partial_slots) {
                draft_l0_check(zeCommandListAppendMemoryCopy(
                                   cl, dc.h_router_ids, dc.d_router_ids,
                                   static_cast<size_t>(top_k_) * sizeof(int32_t), nullptr, 0, nullptr),
                               "draft copy router ids");
                draft_l0_barrier(cl, dc.events->event(5));
            }

            draft_append_bnb4_gate_up_swiglu_l0(
                actx, cl, layer_.shared_gate_up_proj, b.x.data(), b.shared_inter_buf.data(), shared_inter_);
            aurex::l0::append_moe_nf4_nested256_gate_up_swiglu_routed_bf16_l0(
                actx, cl, d_draft_slots_, d_draft_slot_map_, dc.d_router_ids,
                gu_nested_quant_map_dev_, b.x.data_as<bf16>(), draftH_.data_as<bf16>(),
                1, top_k_, hidden_, intermediate_);
            draft_l0_barrier(cl);

            draft_append_bnb4_gemv_l0(
                actx, cl, layer_.shared_down_proj, b.shared_inter_buf.data(), b.shared_out_buf.data(), 1);
            aurex::l0::append_moe_nf4_nested256_down_to_rank_routed_f32_l0(
                actx, cl, d_draft_slots_, d_draft_slot_map_, dc.d_router_ids,
                dn_nested_quant_map_dev_, draftH_.data_as<bf16>(), draftDown_.data_as<float>(),
                1, top_k_, intermediate_, hidden_);
            draft_l0_barrier(cl);

            if (partial_slots) {
                ze_event_handle_t ev_cpu_done = dc.events->event(6);
                draft_l0_check(zeCommandListAppendWaitOnEvents(cl, 1, &ev_cpu_done),
                               "draft wait ev_cpu_done");
                aurex::l0::append_moe_ordered_accumulate_bf16_l0(
                    actx, cl, draftDown_.data_as<float>(), dc.h_cpu_out, dc.h_cpu_rank_to_row,
                    dc.d_router_weights, b.shared_out_buf.data_as<bf16>(), b.shared_gate_buf.data_as<bf16>(),
                    b.y.data_as<bf16>(), top_k_, hidden_);
            } else {
                aurex::l0::append_moe_ordered_accumulate_bf16_l0(
                    actx, cl, draftDown_.data_as<float>(), nullptr, nullptr,
                    dc.d_router_weights, b.shared_out_buf.data_as<bf16>(), b.shared_gate_buf.data_as<bf16>(),
                    b.y.data_as<bf16>(), top_k_, hidden_);
            }
            draft_l0_barrier(cl);

            // 5. Final Mixer HC + LM Head (NF4 or Q8).
            draft_append_hc_l0(actx, cl, mixer_, b,
                               b.y.data_as<bf16>(), b.hc_inject_f32.data_as<float>(),
                               /*with_inject=*/false, eps_, hidden_, hc_lowrank_);
            draft_l0_barrier(cl);

            if (target_.lmHeadNf4Enabled_) {
                const auto w_v = aurex::TensorView::make_2d(
                    target_.lm_head_nf4_weight_.data(), target_.cfg_.vocab_size, hidden_ / 2, aurex::DType::U8);
                const auto s_v = aurex::TensorView::make_2d(
                    target_.lm_head_nf4_absmax_.data(), target_.cfg_.vocab_size, hidden_ / 64,
                    target_.lm_head_nf4_absmax_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto lx_v = aurex::TensorView::make_1d(b.x.data(), hidden_, aurex::DType::BF16);
                const auto ly_v = aurex::TensorView::make_1d(b.logits.data(), target_.cfg_.vocab_size, aurex::DType::BF16);
                aurex::l0::append_gemv_nf4_bf16_l0(actx, cl, w_v, s_v, lx_v, ly_v, 64, nullptr);
            } else {
                const auto w_v = aurex::TensorView::make_2d(
                    target_.lm_head_q8_weight_.data(), target_.cfg_.vocab_size, hidden_, aurex::DType::I8);
                const auto s_v = aurex::TensorView::make_2d(
                    target_.lm_head_q8_scale_.data(), target_.cfg_.vocab_size, hidden_ / 64,
                    target_.lm_head_q8_scale_.dtype() == aila::DType::bf16 ? aurex::DType::BF16 : aurex::DType::F32);
                const auto lx_v = aurex::TensorView::make_2d(b.x.data(), 1, hidden_, aurex::DType::BF16);
                const auto ly_v = aurex::TensorView::make_2d(b.logits.data(), 1, target_.cfg_.vocab_size, aurex::DType::BF16);
                aurex::l0::append_gemv_w8a16_bf16_l0(actx, cl, w_v, s_v, lx_v, ly_v, 64);
            }
            if (with_argmax) {
                draft_l0_barrier(cl);
                aurex::l0::append_argmax_margin_rows_bf16_l0(
                    actx, cl,
                    b.logits.data_as<bf16>(),
                    dc.d_argmax_scratch,
                    dc.d_argmax_out,
                    dc.h_argmax_out,
                    1, target_.cfg_.vocab_size);
            }
            draft_l0_barrier(cl, dc.events->event(0));
            draft_l0_check(zeCommandListClose(cl), "draft cl close (full)");
        }

        dc.entries.push_back(entry);
        found = &dc.entries.back();
    }

    // Ensure prior SYCL writes to `hidden` (e.g. lastHidden or hiddenRows) are visible on L0 compute queue.
    if (!syclQueueIdle && !(dc.last_step_was_l0 && hidden == b.hidden4.data())) {
        ctx_.queue().wait_and_throw();
    }

    std::memcpy(h_embed_ptr,
                embeddingTable_.ptr + static_cast<size_t>(token) * static_cast<size_t>(hidden_) * sizeof(bf16),
                static_cast<size_t>(hidden_) * sizeof(bf16));
    h_ctrl_ptr[0] = aurex::GraphControl{};
    h_ctrl_ptr[0].step = position;
    h_ctrl_ptr[0].seq_len = position + 1;
    if (kv_stream) {
        const auto segs = cache.KvHostSegments(capacity);
        auto& dst = h_kv_segs_ptr[0];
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

    if (!kvOnly && partial_slots) {
        CompletePendingDraftSwaps();
        dc.events->reset(5);  // ev_route
        dc.events->reset(6);  // ev_cpu_done
        dc.events->reset(0);  // ev_done
        draft_l0_check(
            zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), 1, &found->cl, nullptr),
            "exec draft_cl (partial)");
        struct PartialL0Guard {
            ze_event_handle_t ev_cpu_done = nullptr;
            ze_event_handle_t ev_done = nullptr;
            bool cpu_signal_pending = false;
            bool done_sync_pending = false;
            void release_gpu() noexcept {
                if (cpu_signal_pending && ev_cpu_done) {
                    (void)zeEventHostSignal(ev_cpu_done);
                    cpu_signal_pending = false;
                }
                if (done_sync_pending && ev_done) {
                    (void)zeEventHostSynchronize(ev_done, 5000000000ULL);
                    done_sync_pending = false;
                }
            }
            ~PartialL0Guard() noexcept { release_gpu(); }
        } guard{dc.events->event(6), dc.events->event(0)};
        guard.cpu_signal_pending = true;
        guard.done_sync_pending = true;

        if (onBeforeCpuCold) {
            onBeforeCpuCold(onBeforeCpuColdCtx);
            onBeforeCpuCold = nullptr;
        }
        draft_l0_check(zeEventHostSynchronize(dc.events->event(5), UINT64_MAX),
                       "sync draft ev_route");

        std::vector<bool> used_slot(static_cast<size_t>(num_slots_), false);
        std::array<bool, kMaxMtpExperts> resident_expert{};
        for (int s = 0; s < num_slots_; ++s) {
            const int re = slot_pool_[size_t(s)].expert;
            if (re >= 0 && re < num_experts_) resident_expert[size_t(re)] = true;
        }
        std::array<ops::MoeExpertSlotHost, kMaxMtpExpertsPerStep> cpu_sources{};
        std::array<int, kMaxMtpExpertsPerStep> cpu_ids{}, cpu_ranks{};
        int cpu_count = 0;
        std::fill_n(dc.h_cpu_rank_to_row, top_k_, -1);
        for (int r = 0; r < top_k_; ++r) {
            const int e = dc.h_router_ids[r];
            Require(e >= 0 && e < num_experts_, "MTP draft routed expert id out of range");
            if (target_.cold_epoch_enabled_) routeScore_[size_t(e)] += 1.0f;
            const int hit_slot = h_draft_slot_map_[size_t(e)];
            if (hit_slot >= 0 && hit_slot < num_slots_ &&
                slot_pool_[size_t(hit_slot)].expert == e) {
                slot_pool_[size_t(hit_slot)].last_used = ++tick_;
                used_slot[size_t(hit_slot)] = true;
            } else {
                Require(cpu_count < kMaxMtpExpertsPerStep, "MTP draft CPU cold count overflow");
                cpu_sources[size_t(cpu_count)] = host_slots_[size_t(e)];
                cpu_ids[size_t(cpu_count)] = e;
                cpu_ranks[size_t(cpu_count)] = r;
                ++cpu_count;
            }
        }
        if (cpu_count > 0) {
            target_.expert_executor_.MarkComputeQueueSyncedAfterRoute();
            std::memcpy(target_.expert_executor_.x_host_ptr(), dc.h_x,
                        static_cast<size_t>(hidden_) * sizeof(bf16));
            try {
                const auto* cpu_rows = target_.expert_executor_.ExecuteDraftCold(
                    cpu_sources.data(), cpu_ids.data(), cpu_ranks.data(), cpu_count);
                Require(cpu_rows && cpu_rows->values && cpu_rows->rows == cpu_count,
                        "MTP draft CPU cold result mismatch");
                std::memcpy(dc.h_cpu_out, cpu_rows->values,
                            static_cast<size_t>(cpu_count) * static_cast<size_t>(hidden_) * sizeof(float));
                for (int r = 0; r < top_k_; ++r) {
                    const int local = cpu_rows->rank_to_row[static_cast<size_t>(r)];
                    if (local >= 0 && local < cpu_count) dc.h_cpu_rank_to_row[r] = local;
                }
            } catch (...) {
                guard.release_gpu();
                try { target_.expert_executor_.AbortResidentCold(); } catch (...) {}
                throw;
            }
        }
        std::atomic_thread_fence(std::memory_order_release);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
        _mm_sfence();
#endif
        draft_l0_check(zeEventHostSignal(dc.events->event(6)), "signal draft ev_cpu_done");
        guard.cpu_signal_pending = false;
        draft_l0_check(zeEventHostSynchronize(dc.events->event(0), UINT64_MAX),
                       "sync draft_cl (partial)");
        guard.done_sync_pending = false;
        dc.last_async_ev = -1;
        if (with_argmax) {
            const auto& res = dc.h_argmax_out[0];
            if (res.nonfinite) {
                *greedyOutToken = -1;
            } else {
                *greedyOutToken = static_cast<int>(res.index);
                if (greedyOutMargin != nullptr) {
                    const float m = res.top1 - res.top2;
                    *greedyOutMargin = std::isfinite(m) ? std::max(0.0f, m) : 0.0f;
                }
            }
        }
        if ((position + 1) % 4 == 0) {
            cache.num_compressed_blocks = (position + 1) / 4;
        }
        ++target_.lmHeadQ8ForwardCount_;
        target_.lmHeadQ8RowCount_ += 1;
        ScheduleDraftSwaps(used_slot, resident_expert);
        dc.last_step_was_l0 = true;
        return true;
    }

    dc.events->reset(sig_ev_idx);
    draft_l0_check(
        zeCommandQueueExecuteCommandLists(actx.ze_compute_queue(), 1, &found->cl, nullptr),
        kvOnly ? "exec draft_cl (kvOnly)" : "exec draft_cl");

    if (kvOnly) {
        dc.last_async_ev = static_cast<int>(sig_ev_idx);
        if ((position + 1) % 4 == 0) {
            cache.num_compressed_blocks = (position + 1) / 4;
        }
        dc.last_step_was_l0 = true;
        return true;
    }

    // Overlap target recurrent checkpoint capture (on L0 Main Copy Engine ordinal 1) while draft_cl runs on ordinal 0!
    if (onBeforeCpuCold) {
        onBeforeCpuCold(onBeforeCpuColdCtx);
    }

    draft_l0_check(zeEventHostSynchronize(dc.events->event(0), UINT64_MAX), "sync draft_cl");
    dc.last_async_ev = -1;
    if (with_argmax) {
        const auto& res = dc.h_argmax_out[0];
        if (res.nonfinite) {
            *greedyOutToken = -1;
        } else {
            *greedyOutToken = static_cast<int>(res.index);
            if (greedyOutMargin != nullptr) {
                const float m = res.top1 - res.top2;
                *greedyOutMargin = std::isfinite(m) ? std::max(0.0f, m) : 0.0f;
            }
        }
    }
    if ((position + 1) % 4 == 0) {
        cache.num_compressed_blocks = (position + 1) / 4;
    }
    ++target_.lmHeadQ8ForwardCount_;
    target_.lmHeadQ8RowCount_ += 1;
    dc.last_step_was_l0 = true;
    return true;
}
