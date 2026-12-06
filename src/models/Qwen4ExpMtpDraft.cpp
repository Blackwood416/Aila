#include "Qwen4ExpMtpDraft.hpp"

#include "../memory/SessionMemory.hpp"
#include "../ops/QsaIndexerOps.hpp"
#include "../ops/QsaKvStreamOps.hpp"
#include "../utils/EnvUtils.hpp"
#include <aurex/aurex.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <memoryapi.h>
#endif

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

        normEmbedding_ = Norm("mtp.pre_fc_norm_embedding.weight");
        normHidden_ = Norm("mtp.pre_fc_norm_hidden.weight");
        Quant("mtp.fc_embedding.weight", fcEmbedding_);
        Quant("mtp.fc_hidden.weight", fcHidden_);
        Require(fcEmbedding_.in_features() == hidden_ && fcEmbedding_.out_features() == hidden_ &&
                fcHidden_.in_features() == hidden_ && fcHidden_.out_features() == hidden_,
                "Unexpected MTP FC geometry");
        Hc("mtp.layers.0.attn_hyper_connection.", layer_.attn_hc, true);
        Hc("mtp.layers.0.mlp_hyper_connection.", layer_.mlp_hc, true);
        Hc("mtp.hyper_connection_mixer.", mixer_, false);
        Bnb4BitLinear q, k, v, g, u;
        Quant("mtp.layers.0.self_attn.q_proj.weight", q);
        Quant("mtp.layers.0.self_attn.k_proj.weight", k);
        Quant("mtp.layers.0.self_attn.v_proj.weight", v);
        std::string error;
        Require(layer_.qkv_proj.init_fused_rows(ctx_, q, k, v, &error), error);
        for (const auto* name : {"q_proj", "k_proj", "v_proj"})
            EraseFusedSource(std::string("mtp.layers.0.self_attn.") + name + ".weight");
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
        Quant("mtp.layers.0.mlp.shared_expert.gate_proj.weight", g);
        Quant("mtp.layers.0.mlp.shared_expert.up_proj.weight", u);
        Require(layer_.shared_gate_up_proj.init_fused_rows(ctx_, g, u, &error), error);
        EraseFusedSource("mtp.layers.0.mlp.shared_expert.gate_proj.weight");
        EraseFusedSource("mtp.layers.0.mlp.shared_expert.up_proj.weight");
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

void Qwen4ExpMtpDraft::EraseFusedSource(const std::string& name) {
    for (const auto* suffix :
         {"", ".absmax", ".nested_absmax", ".nested_quant_map", ".quant_state.bitsandbytes__nf4"})
        if (weights_.has(name + suffix)) weights_.erase(name + suffix);
}

void Qwen4ExpMtpDraft::Hc(const std::string& prefix, Qwen4ExpHyperConnectionLayer& hc, bool inject) {
    hc.hc_norm_weight = Norm(prefix + "hc_norm.weight");
    hc.mix_down_w = &weights_.upload(prefix + "input_mix_weight_down.weight", ctx_);
    hc.input_mix_weight_down.init(ctx_, *hc.mix_down_w, hc_hidden_, hc_lowrank_, false);
    hc.mix_up_w = &weights_.upload(prefix + "input_mix_weight_up.weight", ctx_);
    hc.input_mix_weight_up.init(ctx_, *hc.mix_up_w, hc_lowrank_, hc_hidden_, false);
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

    slot_pool_dev_ = static_cast<uint8_t*>(ctx_.alloc_device(size_t(kMtpExpertSlots) * layout_.slot_bytes));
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
    const int init_slots = std::min(kMtpExpertSlots, num_experts_);
    for (int s = 0; s < init_slots; ++s) {
        StageExpert(slot_staging_host_, s);
        ctx_.memcpy_h2d(slot_pool_dev_ + size_t(s) * layout_.slot_bytes,
                        slot_staging_host_, layout_.slot_bytes);
        slot_pool_[size_t(s)].expert = s;
        slot_pool_[size_t(s)].last_used = ++tick_;
    }
}

void Qwen4ExpMtpDraft::CompletePendingDraftSwaps() {
    if (pendingSwapCount_ <= 0) return;
    if (pendingSwapEvent_ != sycl::event{}) {
        pendingSwapEvent_.wait_and_throw();
        pendingSwapEvent_ = sycl::event{};
    }
    for (int i = 0; i < pendingSwapCount_; ++i) {
        const int s = pendingSwapSlots_[size_t(i)];
        const int e = pendingSwapExperts_[size_t(i)];
        if (s >= 0 && s < kMtpExpertSlots && e >= 0 && e < num_experts_) {
            slot_pool_[size_t(s)].expert = e;
            slot_pool_[size_t(s)].last_used = ++tick_;
        }
    }
    pendingSwapCount_ = 0;
}

void Qwen4ExpMtpDraft::ReleaseExpertCache() noexcept {
    if (copy_q_) {
        try { copy_q_->wait_and_throw(); } catch (...) {}
    }
    pendingSwapCount_ = 0;
    pendingSwapEvent_ = sycl::event{};
    for (auto& s : slot_pool_) s = SlotEntry{};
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
    if (slot < 0 || slot >= kMtpExpertSlots || expert < 0 || expert >= num_experts_) return;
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

sycl::event Qwen4ExpMtpDraft::AcquireExperts(const int* expert_ids, int count, int* out_slots) {
    Require(expert_ids != nullptr && out_slots != nullptr && count > 0 && count <= top_k_,
            "MTP expert acquire bounds");
    Require(copy_q_ && slot_pool_dev_ && slot_staging_host_, "MTP expert cache is not initialized");

    std::array<int, kMaxMtpExpertsPerStep> requested{};
    std::array<bool, kMtpExpertSlots> reserved{};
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
        for (int s = 0; s < kMtpExpertSlots; ++s) {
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
        for (int s = 0; s < kMtpExpertSlots; ++s) {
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
    return copied ? last : sycl::event{};
}

void Qwen4ExpMtpDraft::RecordSlotReaders(const int* slots, int count, const sycl::event& consumer) {
    for (int i = 0; i < count; ++i) {
        const int s = slots[i];
        if (s < 0 || s >= kMtpExpertSlots) continue;
        slot_pool_[s].reader = consumer;
        slot_pool_[s].reader_valid = true;
    }
}

size_t Qwen4ExpMtpDraft::StateDeviceBytes(int capacity) {
    if (capacity <= 0) return 0;
    if (!ShouldStreamKv(capacity)) {
        return aila::memory::checked_memory_sum(
            aila::memory::checked_memory_product(static_cast<size_t>(capacity), size_t{2304}),
            static_cast<size_t>(std::max(1, capacity / 4)) * size_t{256});
    }
    const bool int8_kv = aila::env::read_flag("AILA_KV_QUANT", false) &&
                         aila::env::kv_quant_format_is_int8();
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
    auto state = std::make_unique<State>();
    state->capacity = capacity;
    auto& cache = state->cache;
    if (ShouldStreamKv(capacity)) {
        const bool int8_kv = aila::env::read_flag("AILA_KV_QUANT", false) &&
                             aila::env::kv_quant_format_is_int8();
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
}

void Qwen4ExpMtpDraft::Step(State& state, const sycl::ext::oneapi::bfloat16* hidden, int token,
                            int position, bool kvOnly,
                            void (*onBeforeCpuCold)(void*), void* onBeforeCpuColdCtx) {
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
    if (!Bnb4BitLinear::try_forward_decode_gate_up_swiglu(ctx_, layer_.shared_gate_up_proj, b.x,
                                                          b.shared_inter_buf, shared_inter_)) {
        layer_.shared_gate_up_proj.ForwardDecodeRows(ctx_, scratch, b.x, b.shared_gate_up_buf, 1);
        ops::moe_silu_gate_up_mul_flat(ctx_, b.shared_gate_up_buf.data_as<bf16>(),
                                       b.shared_inter_buf.data_as<bf16>(), 1, shared_inter_);
    }
    layer_.shared_down_proj.ForwardDecodeRows(ctx_, scratch, b.shared_inter_buf, b.shared_out_buf, 1);
    route.wait_and_throw();
    CompletePendingDraftSwaps();
    bool plan_draft_swap = false;
    std::array<bool, kMtpExpertSlots> used_slot{};
    std::array<bool, kMaxMtpExperts> resident_expert{};
    if (use_cpu_cold) {
        target_.expert_executor_.MarkComputeQueueSyncedAfterRoute();
        std::array<ops::MoeExpertSlotDev, kMaxMtpExpertsPerStep> gpu_slots{};
        std::array<int, kMaxMtpExpertsPerStep> gpu_ranks{};
        std::array<ops::MoeExpertSlotHost, kMaxMtpExpertsPerStep> cpu_sources{};
        std::array<int, kMaxMtpExpertsPerStep> cpu_ids{}, cpu_ranks{};
        for (int s = 0; s < kMtpExpertSlots; ++s) {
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
            for (int s = 0; s < kMtpExpertSlots; ++s) {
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
        plan_draft_swap = target_.cold_epoch_enabled_ && copy_q_ && slot_staging_host_ &&
                          num_experts_ > kMtpExpertSlots;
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
        slot_ready_ = AcquireExperts(target_.router_host_ids_, top_k_, slotIds_.data());
        slot_ready_valid_ = (slot_ready_ != sycl::event{});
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
    if (plan_draft_swap) {
        ++draftStepCount_;
        const bool should_swap = (draftStepCount_ <= 32u) ? ((draftStepCount_ & 1u) == 0u)
                                                          : ((draftStepCount_ & 3u) == 0u);
        if (should_swap) {
            int planned = 0;
            std::array<bool, kMtpExpertSlots> victim_taken = used_slot;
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
                for (int s = 0; s < kMtpExpertSlots; ++s) {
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
    }
}

void Qwen4ExpMtpDraft::StepBatchKvOnly(State& state, const bf16* hidden,
                                       const int* tokens, int count, int startPosition) {
    if (count <= 0) return;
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
        fcEmbedding_.forward(ctx_, scratch, fcEmbIn, fcEmbOut, n);

        auto hidNormOut = Tensor::view(ctx_, b.full_qkv.data_as<bf16>(), {4 * n, hidden_});
        ops::grouped_rms_norm(ctx_, hidden + size_t(offset) * hc_stride, normHidden_->data_as<float>(), eps_,
                              hidNormOut.data_as<bf16>(), n, 4, hidden_, true);
        auto hidFcOut = Tensor::view(ctx_, b.hidden4.data_as<bf16>(), {4 * n, hidden_});
        fcHidden_.forward(ctx_, scratch, hidNormOut, hidFcOut, 4 * n);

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
        layer_.qkv_proj.forward(ctx_, scratch, xIn, qkvOut, n);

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
