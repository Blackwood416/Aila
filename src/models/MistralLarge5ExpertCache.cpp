#include "MistralLarge5ExpertCache.hpp"
#include "../profile/Profiling.hpp"
#include "../utils/DxgiMemory.hpp"
#include "../utils/EnvUtils.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <malloc.h>
#include <stdexcept>
#include <unordered_map>

namespace aila {

namespace {

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

} // namespace

Mxfp4SlotGeometry Mxfp4SlotGeometry::Make(int L, int Eh) {
    Mxfp4SlotGeometry g{};
    const size_t l = static_cast<size_t>(L);
    const size_t e = static_cast<size_t>(Eh);
    g.w1_weight_bytes = e * (l / 8) * sizeof(uint32_t);
    g.w1_scales_bytes = e * (l / 32) * sizeof(uint8_t);
    g.w2_weight_bytes = l * (e / 8) * sizeof(uint32_t);
    g.w2_scales_bytes = l * (e / 32) * sizeof(uint8_t);
    size_t off = 0;
    g.w1_weight_offset = off; off = align_up(off + g.w1_weight_bytes, 64);
    g.w1_scales_offset = off; off = align_up(off + g.w1_scales_bytes, 64);
    g.w2_weight_offset = off; off = align_up(off + g.w2_weight_bytes, 64);
    g.w2_scales_offset = off; off = align_up(off + g.w2_scales_bytes, 64);
    g.slot_bytes = align_up(off, 4096);
    return g;
}

bool MistralLarge5ExpertCache::ValidateNoE8m0NaN(const uint8_t* scales, size_t bytes) {
    if (!scales) return false;
    for (size_t i = 0; i < bytes; ++i) {
        if (scales[i] == 0xFFu) return false;
    }
    return true;
}

MistralLarge5ExpertCache::~MistralLarge5ExpertCache() {
    Release();
}

void MistralLarge5ExpertCache::Release() noexcept {
    if (copy_q_) {
        try { copy_q_->wait(); } catch (...) {}
    }
    if (ctx_) {
        try { ctx_->synchronize(); } catch (...) {}
        auto free_dev = [&](void*& p) {
            if (p) {
                ctx_->free_device(p);
                p = nullptr;
            }
        };
        for (uint8_t* c : gpu_chunks_) {
            if (c) ctx_->free_device(c);
        }
        gpu_chunks_.clear();
        gpu_slot_ptrs_.clear();

        if (resident_descs_dev_) {
            ctx_->free_device(resident_descs_dev_);
            resident_descs_dev_ = nullptr;
        }
        for (int b = 0; b < 2; ++b) {
            if (staging_dev_[b]) {
                ctx_->free_device(staging_dev_[b]);
                staging_dev_[b] = nullptr;
            }
            if (staging_descs_dev_[b]) {
                ctx_->free_device(staging_descs_dev_[b]);
                staging_descs_dev_[b] = nullptr;
            }
            if (pinned_host_[b]) {
                sycl::free(pinned_host_[b], ctx_->queue());
                pinned_host_[b] = nullptr;
            }
            staging_descs_h_[b].clear();
        }
        void* p = nullptr;
        p = disp_h_dev_; free_dev(p); disp_h_dev_ = nullptr;
        p = disp_sel_dev_; free_dev(p); disp_sel_dev_ = nullptr;
        p = disp_ranks_dev_; free_dev(p); disp_ranks_dev_ = nullptr;
        p = disp_toks_dev_; free_dev(p); disp_toks_dev_ = nullptr;
        p = grp_a_dev_; free_dev(p); grp_a_dev_ = nullptr;
        p = grp_h_dev_; free_dev(p); grp_h_dev_ = nullptr;
        p = grp_o_dev_; free_dev(p); grp_o_dev_ = nullptr;
        p = grp_off_dev_; free_dev(p); grp_off_dev_ = nullptr;
    }
    copy_q_.reset();

    for (uint8_t* hc : host_chunks_) {
        if (hc) _aligned_free(hc);
    }
    host_chunks_.clear();
    host_expert_ptrs_.clear();
    resident_descs_h_.clear();
    slot_table_.clear();
    disp_cap_ = 0;
    grp_cap_ = 0;
    num_gpu_slots_ = 0;
    gpu_pool_bytes_ = 0;
    staging_vram_bytes_ = 0;
    host_arena_bytes_ = 0;
    ctx_ = nullptr;
}

aurex::MoeMxfp4SlotDesc MistralLarge5ExpertCache::MakeDesc(uint8_t* base) const noexcept {
    aurex::MoeMxfp4SlotDesc d{};
    d.w1_weight = reinterpret_cast<const uint32_t*>(base + geom_.w1_weight_offset);
    d.w1_scales = base + geom_.w1_scales_offset;
    d.w2_weight = reinterpret_cast<const uint32_t*>(base + geom_.w2_weight_offset);
    d.w2_scales = base + geom_.w2_scales_offset;
    return d;
}

uint8_t* MistralLarge5ExpertCache::HostExpertPtr(int moe_idx, int expert_id) const noexcept {
    const size_t idx = static_cast<size_t>(moe_idx) * cfg_.num_experts_per_layer + expert_id;
    return (idx < host_expert_ptrs_.size()) ? host_expert_ptrs_[idx] : nullptr;
}

bool MistralLarge5ExpertCache::AllocatePools(Context& ctx, int num_gpu_slots, std::string* error_message) {
    Release();
    ctx_ = &ctx;
    geom_ = Mxfp4SlotGeometry::Make(cfg_.latent_size, cfg_.intermediate_size);
    total_experts_ = cfg_.num_moe_layers * cfg_.num_experts_per_layer;
    num_gpu_slots_ = std::clamp(num_gpu_slots, 0, total_experts_);
    slot_table_.assign(static_cast<size_t>(total_experts_), -1);

    // 1. Evenly assign initial GPU resident experts across MoE layers.
    int assigned = 0;
    if (num_gpu_slots_ > 0) {
        const int base_per_layer = num_gpu_slots_ / cfg_.num_moe_layers;
        const int rem = num_gpu_slots_ % cfg_.num_moe_layers;
        for (int l = 0; l < cfg_.num_moe_layers; ++l) {
            const int take = std::min(cfg_.num_experts_per_layer,
                                      base_per_layer + (l < rem ? 1 : 0));
            for (int e = 0; e < take; ++e) {
                slot_table_[static_cast<size_t>(l) * cfg_.num_experts_per_layer + e] = assigned++;
            }
        }
    }
    num_gpu_slots_ = assigned;

    // 2. Allocate GPU resident pool in chunks of <= 64 slots (~204 MB each).
    constexpr int kGpuSlotsPerChunk = 64;
    gpu_slot_ptrs_.reserve(static_cast<size_t>(num_gpu_slots_));
    resident_descs_h_.reserve(static_cast<size_t>(num_gpu_slots_));
    int left = num_gpu_slots_;
    while (left > 0) {
        const int take = std::min(left, kGpuSlotsPerChunk);
        const size_t bytes = static_cast<size_t>(take) * geom_.slot_bytes;
        auto* chunk = static_cast<uint8_t*>(ctx.alloc_device(bytes));
        if (!chunk) {
            Release();
            set_err(error_message, "MistralLarge5ExpertCache: failed to allocate GPU resident chunk");
            return false;
        }
        gpu_chunks_.push_back(chunk);
        gpu_pool_bytes_ += bytes;
        for (int i = 0; i < take; ++i) {
            uint8_t* ptr = chunk + static_cast<size_t>(i) * geom_.slot_bytes;
            gpu_slot_ptrs_.push_back(ptr);
            resident_descs_h_.push_back(MakeDesc(ptr));
        }
        left -= take;
    }
    if (num_gpu_slots_ > 0) {
        resident_descs_dev_ = static_cast<aurex::MoeMxfp4SlotDesc*>(
            ctx.alloc_device(static_cast<size_t>(num_gpu_slots_) * sizeof(aurex::MoeMxfp4SlotDesc)));
        ctx.memcpy_h2d(resident_descs_dev_, resident_descs_h_.data(),
                       resident_descs_h_.size() * sizeof(aurex::MoeMxfp4SlotDesc));
    }

    // 3. Allocate double-buffered staging banks + dedicated copy queue.
    const int s_slots = std::max(1, cfg_.staging_slots);
    cfg_.staging_slots = s_slots;
    const size_t bank_bytes = static_cast<size_t>(s_slots) * geom_.slot_bytes;
    copy_q_ = std::make_unique<sycl::queue>(
        ctx.queue().get_context(), ctx.queue().get_device(),
        sycl::property_list{sycl::property::queue::in_order()});
    for (int b = 0; b < 2; ++b) {
        staging_dev_[b] = static_cast<uint8_t*>(ctx.alloc_device(bank_bytes));
        pinned_host_[b] = static_cast<uint8_t*>(sycl::malloc_host(bank_bytes, ctx.queue()));
        staging_descs_dev_[b] = static_cast<aurex::MoeMxfp4SlotDesc*>(
            ctx.alloc_device(static_cast<size_t>(s_slots) * sizeof(aurex::MoeMxfp4SlotDesc)));
        if (!staging_dev_[b] || !pinned_host_[b] || !staging_descs_dev_[b]) {
            Release();
            set_err(error_message, "MistralLarge5ExpertCache: failed to allocate staging buffers");
            return false;
        }
        staging_vram_bytes_ += bank_bytes + static_cast<size_t>(s_slots) * sizeof(aurex::MoeMxfp4SlotDesc);
        staging_descs_h_[b].resize(static_cast<size_t>(s_slots));
        for (int s = 0; s < s_slots; ++s) {
            staging_descs_h_[b][s] = MakeDesc(staging_dev_[b] + static_cast<size_t>(s) * geom_.slot_bytes);
        }
        ctx.memcpy_h2d(staging_descs_dev_[b], staging_descs_h_[b].data(),
                       staging_descs_h_[b].size() * sizeof(aurex::MoeMxfp4SlotDesc));
    }

    // 4. Allocate complementary Host RAM arena (only for non-GPU experts).
    const int num_host = total_experts_ - num_gpu_slots_;
    host_expert_ptrs_.assign(static_cast<size_t>(total_experts_), nullptr);
    constexpr int kHostSlotsPerChunk = 64;
    int h_left = num_host;
    std::vector<uint8_t*> free_host_slots;
    free_host_slots.reserve(static_cast<size_t>(num_host));
    while (h_left > 0) {
        const int take = std::min(h_left, kHostSlotsPerChunk);
        const size_t bytes = static_cast<size_t>(take) * geom_.slot_bytes;
        auto* hc = static_cast<uint8_t*>(_aligned_malloc(bytes, 64));
        if (!hc) {
            Release();
            set_err(error_message, "MistralLarge5ExpertCache: Host RAM allocation failed");
            return false;
        }
        host_chunks_.push_back(hc);
        host_arena_bytes_ += bytes;
        for (int i = 0; i < take; ++i) {
            free_host_slots.push_back(hc + static_cast<size_t>(i) * geom_.slot_bytes);
        }
        h_left -= take;
    }
    size_t h_cursor = 0;
    for (int idx = 0; idx < total_experts_; ++idx) {
        if (slot_table_[idx] < 0) {
            host_expert_ptrs_[idx] = free_host_slots[h_cursor++];
        }
    }
    return true;
}

bool MistralLarge5ExpertCache::LoadFromModelWeights(
    Context& ctx,
    const ModelWeights& weights,
    const std::vector<std::string>& moe_layer_prefixes,
    const MistralLarge5CacheConfig& cfg,
    std::string* error_message) {
    cfg_ = cfg;
    cfg_.num_moe_layers = static_cast<int>(moe_layer_prefixes.size());
    const Mxfp4SlotGeometry g = Mxfp4SlotGeometry::Make(cfg_.latent_size, cfg_.intermediate_size);
    const int total = cfg_.num_moe_layers * cfg_.num_experts_per_layer;

    int target_gpu_slots = cfg_.num_gpu_slots;
    if (target_gpu_slots < 0) {
        std::array<uint8_t, 8> luid{};
        DxgiLocalVramInfo vram{};
        if (ctx.query_device_luid(luid)) vram = QueryDxgiLocalVramByLuid(luid.data());
        else vram = QueryDxgiLocalVram();
        const size_t avail = vram.valid
            ? static_cast<size_t>(vram.availableBytes)
            : (static_cast<size_t>(10) << 30);
        const size_t reserve_bytes = (static_cast<size_t>(cfg_.vram_reserve_mb) << 20) +
                                     (static_cast<size_t>(2) * cfg_.staging_slots * g.slot_bytes) +
                                     (static_cast<size_t>(384) << 20);
        const size_t budget = (avail > reserve_bytes) ? (avail - reserve_bytes) : 0;
        target_gpu_slots = std::min(total, static_cast<int>(budget / g.slot_bytes));
        AILA_LOG_INFO("[ML5 ExpertCache] avail=%.1fMB reserve=%dMB staging=%.1fMB slot=%.2fMB -> gpu_slots=%d/%d (%.2fGB GPU, %.2fGB Host)",
                      avail / (1024.0 * 1024.0), cfg_.vram_reserve_mb,
                      (2.0 * cfg_.staging_slots * g.slot_bytes) / (1024.0 * 1024.0),
                      g.slot_bytes / (1024.0 * 1024.0),
                      target_gpu_slots, total,
                      (target_gpu_slots * g.slot_bytes) / (1024.0 * 1024.0 * 1024.0),
                      ((total - target_gpu_slots) * g.slot_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    if (!AllocatePools(ctx, target_gpu_slots, error_message)) {
        return false;
    }

    const int E = cfg_.num_experts_per_layer;
    for (int l = 0; l < cfg_.num_moe_layers; ++l) {
        const std::string& p = moe_layer_prefixes[static_cast<size_t>(l)];
        const auto w1_w = weights.host_view(p + "experts_w1.weight");
        const auto w1_s = weights.host_view(p + "experts_w1.scales");
        const auto w2_w = weights.host_view(p + "experts_w2.weight");
        const auto w2_s = weights.host_view(p + "experts_w2.scales");
        if (!w1_w.valid() || !w1_s.valid() || !w2_w.valid() || !w2_s.valid()) {
            Release();
            set_err(error_message, "MistralLarge5ExpertCache: missing experts under " + p);
            return false;
        }
        if (w1_w.bytes != static_cast<size_t>(E) * geom_.w1_weight_bytes ||
            w1_s.bytes != static_cast<size_t>(E) * geom_.w1_scales_bytes ||
            w2_w.bytes != static_cast<size_t>(E) * geom_.w2_weight_bytes ||
            w2_s.bytes != static_cast<size_t>(E) * geom_.w2_scales_bytes) {
            Release();
            set_err(error_message, "MistralLarge5ExpertCache: expert byte size mismatch under " + p);
            return false;
        }
        if (!ValidateNoE8m0NaN(w1_s.ptr, w1_s.bytes) || !ValidateNoE8m0NaN(w2_s.ptr, w2_s.bytes)) {
            Release();
            set_err(error_message, "MistralLarge5ExpertCache: invalid E8M0 scale byte 0xFF (NaN) under " + p);
            return false;
        }

        // Pack GPU-resident experts through pinned_host_[0] in batches, and copy cold experts
        // straight into complementary Host Arena.
        int gpu_staged = 0;
        std::vector<uint8_t*> gpu_dsts;
        gpu_dsts.reserve(static_cast<size_t>(cfg_.staging_slots));
        auto flush_gpu_batch = [&]() {
            if (gpu_staged == 0) return;
            for (int i = 0; i < gpu_staged; ++i) {
                copy_q_->memcpy(gpu_dsts[i],
                                pinned_host_[0] + static_cast<size_t>(i) * geom_.slot_bytes,
                                geom_.slot_bytes);
            }
            copy_q_->wait();
            gpu_staged = 0;
            gpu_dsts.clear();
        };

        auto pack_slot = [&](uint8_t* dst, int e) {
            std::memcpy(dst + geom_.w1_weight_offset, w1_w.ptr + static_cast<size_t>(e) * geom_.w1_weight_bytes, geom_.w1_weight_bytes);
            std::memcpy(dst + geom_.w1_scales_offset, w1_s.ptr + static_cast<size_t>(e) * geom_.w1_scales_bytes, geom_.w1_scales_bytes);
            std::memcpy(dst + geom_.w2_weight_offset, w2_w.ptr + static_cast<size_t>(e) * geom_.w2_weight_bytes, geom_.w2_weight_bytes);
            std::memcpy(dst + geom_.w2_scales_offset, w2_s.ptr + static_cast<size_t>(e) * geom_.w2_scales_bytes, geom_.w2_scales_bytes);
        };

        for (int e = 0; e < E; ++e) {
            const size_t flat = static_cast<size_t>(l) * E + e;
            const int32_t gpu_slot = slot_table_[flat];
            if (gpu_slot >= 0) {
                pack_slot(pinned_host_[0] + static_cast<size_t>(gpu_staged) * geom_.slot_bytes, e);
                gpu_dsts.push_back(gpu_slot_ptrs_[gpu_slot]);
                ++gpu_staged;
                if (gpu_staged == cfg_.staging_slots) flush_gpu_batch();
            } else {
                pack_slot(host_expert_ptrs_[flat], e);
            }
        }
        flush_gpu_batch();

        if ((l + 1) % 7 == 0 || l + 1 == cfg_.num_moe_layers) {
            AILA_LOG_INFO("[ML5 ExpertCache] Loaded MoE layer %d/%d", l + 1, cfg_.num_moe_layers);
        }
    }
    return true;
}

bool MistralLarge5ExpertCache::AllocateSynthetic(
    Context& ctx,
    const MistralLarge5CacheConfig& cfg,
    int num_gpu_slots,
    std::string* error_message) {
    cfg_ = cfg;
    return AllocatePools(ctx, num_gpu_slots, error_message);
}

void MistralLarge5ExpertCache::WriteSyntheticExpert(
    int moe_idx, int expert_id,
    const uint32_t* w1_w, const uint8_t* w1_s,
    const uint32_t* w2_w, const uint8_t* w2_s) {
    if (!ValidateNoE8m0NaN(w1_s, geom_.w1_scales_bytes) ||
        !ValidateNoE8m0NaN(w2_s, geom_.w2_scales_bytes)) {
        throw std::runtime_error("WriteSyntheticExpert: invalid E8M0 scale 0xFF (NaN)");
    }
    const size_t flat = static_cast<size_t>(moe_idx) * cfg_.num_experts_per_layer + expert_id;
    const int32_t gpu_slot = slot_table_[flat];
    auto pack = [&](uint8_t* dst) {
        std::memcpy(dst + geom_.w1_weight_offset, w1_w, geom_.w1_weight_bytes);
        std::memcpy(dst + geom_.w1_scales_offset, w1_s, geom_.w1_scales_bytes);
        std::memcpy(dst + geom_.w2_weight_offset, w2_w, geom_.w2_weight_bytes);
        std::memcpy(dst + geom_.w2_scales_offset, w2_s, geom_.w2_scales_bytes);
    };
    if (gpu_slot >= 0) {
        pack(pinned_host_[0]);
        copy_q_->memcpy(gpu_slot_ptrs_[gpu_slot], pinned_host_[0], geom_.slot_bytes).wait();
    } else {
        pack(host_expert_ptrs_[flat]);
    }
}

void MistralLarge5ExpertCache::EnsureDispatchScratch(Context& ctx, int max_dispatches) {
    if (max_dispatches <= disp_cap_) return;
    ctx.synchronize();
    if (disp_h_dev_) ctx.free_device(disp_h_dev_);
    if (disp_sel_dev_) ctx.free_device(disp_sel_dev_);
    if (disp_ranks_dev_) ctx.free_device(disp_ranks_dev_);
    if (disp_toks_dev_) ctx.free_device(disp_toks_dev_);
    disp_cap_ = std::max(max_dispatches, 64);
    disp_h_dev_ = static_cast<bf16*>(ctx.alloc_device(static_cast<size_t>(disp_cap_) * cfg_.intermediate_size * sizeof(bf16)));
    disp_sel_dev_ = static_cast<int*>(ctx.alloc_device(static_cast<size_t>(disp_cap_) * sizeof(int)));
    disp_ranks_dev_ = static_cast<int*>(ctx.alloc_device(static_cast<size_t>(disp_cap_) * sizeof(int)));
    disp_toks_dev_ = static_cast<int*>(ctx.alloc_device(static_cast<size_t>(disp_cap_) * sizeof(int)));
}

void MistralLarge5ExpertCache::EnsureGroupedScratch(Context& ctx, int max_rows) {
    if (max_rows <= grp_cap_) return;
    ctx.synchronize();
    if (grp_a_dev_) ctx.free_device(grp_a_dev_);
    if (grp_h_dev_) ctx.free_device(grp_h_dev_);
    if (grp_o_dev_) ctx.free_device(grp_o_dev_);
    if (grp_off_dev_) ctx.free_device(grp_off_dev_);
    grp_cap_ = std::max(max_rows, 256);
    grp_a_dev_ = static_cast<bf16*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * cfg_.latent_size * sizeof(bf16)));
    grp_h_dev_ = static_cast<bf16*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * cfg_.intermediate_size * sizeof(bf16)));
    grp_o_dev_ = static_cast<float*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * cfg_.latent_size * sizeof(float)));
    grp_off_dev_ = static_cast<int32_t*>(ctx.alloc_device(static_cast<size_t>(cfg_.num_experts_per_layer + 1) * sizeof(int32_t)));
}

void MistralLarge5ExpertCache::ForwardLayer(
    Context& ctx,
    int moe_idx,
    const bf16* latent_in_bf16,
    const int32_t* topk_ids_dev,
    float* rank_acc_f32,
    int tokens) {
    if (tokens <= 0) return;
    const int K = cfg_.top_k;
    const int L = cfg_.latent_size;
    const int Eh = cfg_.intermediate_size;
    const int E = cfg_.num_experts_per_layer;
    const int total_pairs = tokens * K;

    std::vector<int32_t> ids_h(static_cast<size_t>(total_pairs));
    ctx.memcpy_d2h(ids_h.data(), topk_ids_dev, ids_h.size() * sizeof(int32_t));
    stats_.route_queries += static_cast<uint64_t>(total_pairs);

    // ---------------------------------------------------------
    // Decode / small batch (T <= 4): direct dispatched ESIMD GEMV
    // ---------------------------------------------------------
    if (tokens <= 4) {
        std::vector<int> hit_slots, hit_ranks, hit_toks;
        std::vector<int> miss_eids, miss_ranks, miss_toks;
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < K; ++r) {
                const int e = ids_h[static_cast<size_t>(t) * K + r];
                if (e < 0 || e >= E) continue;
                const int32_t slot = slot_table_[static_cast<size_t>(moe_idx) * E + e];
                if (slot >= 0) {
                    hit_slots.push_back(slot);
                    hit_ranks.push_back(r);
                    hit_toks.push_back(t);
                    ++stats_.cache_hits;
                } else {
                    miss_eids.push_back(e);
                    miss_ranks.push_back(r);
                    miss_toks.push_back(t);
                    ++stats_.cache_misses;
                }
            }
        }
        EnsureDispatchScratch(ctx, std::max(total_pairs, 1));

        // 1. Resident hits (zero PCIe DMA)
        if (!hit_slots.empty()) {
            const int n = static_cast<int>(hit_slots.size());
            ctx.memcpy_h2d(disp_sel_dev_, hit_slots.data(), static_cast<size_t>(n) * sizeof(int));
            ctx.memcpy_h2d(disp_ranks_dev_, hit_ranks.data(), static_cast<size_t>(n) * sizeof(int));
            ctx.memcpy_h2d(disp_toks_dev_, hit_toks.data(), static_cast<size_t>(n) * sizeof(int));
            aurex::moe_mxfp4_w1_clamped_relu2_bf16(
                ctx.aurex(), resident_descs_dev_, disp_sel_dev_, disp_toks_dev_,
                latent_in_bf16, disp_h_dev_, n, L, Eh, cfg_.clamp_scale);
            aurex::moe_mxfp4_w2_to_rank_f32(
                ctx.aurex(), resident_descs_dev_, disp_sel_dev_, disp_ranks_dev_, disp_toks_dev_,
                disp_h_dev_, rank_acc_f32, n, K, Eh, L);
            ctx.synchronize();
        }

        // 2. Cold misses via double-buffered staging (deduplicate identical experts within batch)
        if (!miss_eids.empty()) {
            std::vector<int> unique_eids;
            std::unordered_map<int, int> eid_to_local;
            for (int e : miss_eids) {
                if (eid_to_local.find(e) == eid_to_local.end()) {
                    eid_to_local[e] = static_cast<int>(unique_eids.size());
                    unique_eids.push_back(e);
                }
            }
            const int num_u = static_cast<int>(unique_eids.size());
            int bank = 0;
            for (int start = 0; start < num_u; start += cfg_.staging_slots) {
                const int cnt = std::min(cfg_.staging_slots, num_u - start);
                std::unordered_map<int, int> local_slot;
                for (int i = 0; i < cnt; ++i) {
                    const int e = unique_eids[start + i];
                    local_slot[e] = i;
                    std::memcpy(pinned_host_[bank] + static_cast<size_t>(i) * geom_.slot_bytes,
                                HostExpertPtr(moe_idx, e), geom_.slot_bytes);
                }
                const size_t xfer_bytes = static_cast<size_t>(cnt) * geom_.slot_bytes;
                stats_.cold_bytes_h2d += xfer_bytes;
                sycl::event dma_ev = copy_q_->memcpy(staging_dev_[bank], pinned_host_[bank], xfer_bytes);

                std::vector<int> b_slots, b_ranks, b_toks;
                for (size_t i = 0; i < miss_eids.size(); ++i) {
                    auto it = local_slot.find(miss_eids[i]);
                    if (it != local_slot.end()) {
                        b_slots.push_back(it->second);
                        b_ranks.push_back(miss_ranks[i]);
                        b_toks.push_back(miss_toks[i]);
                    }
                }
                const int n = static_cast<int>(b_slots.size());
                ctx.memcpy_h2d(disp_sel_dev_, b_slots.data(), static_cast<size_t>(n) * sizeof(int));
                ctx.memcpy_h2d(disp_ranks_dev_, b_ranks.data(), static_cast<size_t>(n) * sizeof(int));
                ctx.memcpy_h2d(disp_toks_dev_, b_toks.data(), static_cast<size_t>(n) * sizeof(int));
                aurex::moe_mxfp4_w1_clamped_relu2_bf16(
                    ctx.aurex(), staging_descs_dev_[bank], disp_sel_dev_, disp_toks_dev_,
                    latent_in_bf16, disp_h_dev_, n, L, Eh, cfg_.clamp_scale, &dma_ev);
                aurex::moe_mxfp4_w2_to_rank_f32(
                    ctx.aurex(), staging_descs_dev_[bank], disp_sel_dev_, disp_ranks_dev_, disp_toks_dev_,
                    disp_h_dev_, rank_acc_f32, n, K, Eh, L);
                ctx.synchronize();
                bank ^= 1;
            }
        }
        return;
    }

    // ---------------------------------------------------------
    // Prefill (T > 4): bucket by expert & run grouped XMX MXFP4
    // ---------------------------------------------------------
    EnsureGroupedScratch(ctx, total_pairs);
    std::vector<bf16> latent_h(static_cast<size_t>(tokens) * L);
    ctx.memcpy_d2h(latent_h.data(), latent_in_bf16, latent_h.size() * sizeof(bf16));

    std::vector<std::vector<std::pair<int, int>>> hit_buckets(static_cast<size_t>(num_gpu_slots_));
    std::unordered_map<int, std::vector<std::pair<int, int>>> miss_buckets;
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < K; ++r) {
            const int e = ids_h[static_cast<size_t>(t) * K + r];
            if (e < 0 || e >= E) continue;
            const int32_t slot = slot_table_[static_cast<size_t>(moe_idx) * E + e];
            if (slot >= 0) {
                hit_buckets[static_cast<size_t>(slot)].emplace_back(t, r);
                ++stats_.cache_hits;
            } else {
                miss_buckets[e].emplace_back(t, r);
                ++stats_.cache_misses;
            }
        }
    }

    std::vector<float> rank_acc_h(static_cast<size_t>(total_pairs) * L, 0.0f);

    auto run_grouped_batch = [&](const aurex::MoeMxfp4SlotDesc* descs_dev,
                                 const std::vector<int32_t>& offsets,
                                 const std::vector<std::pair<int, int>>& row_meta,
                                 int num_experts_in_batch,
                                 const sycl::event* dep_ev) {
        const int rows = static_cast<int>(row_meta.size());
        if (rows == 0) return;
        std::vector<bf16> a_pack(static_cast<size_t>(rows) * L);
        for (int i = 0; i < rows; ++i) {
            const int tok = row_meta[static_cast<size_t>(i)].first;
            std::memcpy(a_pack.data() + static_cast<size_t>(i) * L,
                        latent_h.data() + static_cast<size_t>(tok) * L,
                        static_cast<size_t>(L) * sizeof(bf16));
        }
        ctx.memcpy_h2d(grp_a_dev_, a_pack.data(), a_pack.size() * sizeof(bf16));
        ctx.memcpy_h2d(grp_off_dev_, offsets.data(), offsets.size() * sizeof(int32_t));
        aurex::grouped_mxfp4_w1_clamped_relu2_bf16(
            ctx.aurex(), grp_a_dev_, descs_dev, grp_off_dev_, grp_h_dev_,
            num_experts_in_batch, rows, Eh, L, cfg_.clamp_scale, dep_ev);
        aurex::grouped_mxfp4_w2_f32(
            ctx.aurex(), grp_h_dev_, descs_dev, grp_off_dev_, grp_o_dev_,
            num_experts_in_batch, rows, L, Eh);
        std::vector<float> out_h(static_cast<size_t>(rows) * L);
        ctx.memcpy_d2h(out_h.data(), grp_o_dev_, out_h.size() * sizeof(float));
        for (int i = 0; i < rows; ++i) {
            const int tok = row_meta[static_cast<size_t>(i)].first;
            const int r = row_meta[static_cast<size_t>(i)].second;
            std::memcpy(rank_acc_h.data() + (static_cast<size_t>(tok) * K + r) * L,
                        out_h.data() + static_cast<size_t>(i) * L,
                        static_cast<size_t>(L) * sizeof(float));
        }
    };

    // 1. Run resident experts (compact non-empty range for this layer).
    const int layer_slot_begin = (moe_idx >= 0) ? [&]() {
        int mn = num_gpu_slots_;
        for (int e = 0; e < E; ++e) {
            const int32_t s = slot_table_[static_cast<size_t>(moe_idx) * E + e];
            if (s >= 0 && s < mn) mn = s;
        }
        return mn;
    }() : 0;
    const int layer_slot_end = (moe_idx >= 0) ? [&]() {
        int mx = -1;
        for (int e = 0; e < E; ++e) {
            const int32_t s = slot_table_[static_cast<size_t>(moe_idx) * E + e];
            if (s >= 0 && s > mx) mx = s;
        }
        return mx + 1;
    }() : 0;

    if (layer_slot_end > layer_slot_begin) {
        const int span = layer_slot_end - layer_slot_begin;
        std::vector<int32_t> offsets(static_cast<size_t>(span + 1), 0);
        std::vector<std::pair<int, int>> row_meta;
        for (int i = 0; i < span; ++i) {
            const auto& b = hit_buckets[static_cast<size_t>(layer_slot_begin + i)];
            offsets[static_cast<size_t>(i)] = static_cast<int32_t>(row_meta.size());
            row_meta.insert(row_meta.end(), b.begin(), b.end());
        }
        offsets[static_cast<size_t>(span)] = static_cast<int32_t>(row_meta.size());
        run_grouped_batch(resident_descs_dev_ + layer_slot_begin, offsets, row_meta, span, nullptr);
    }

    // 2. Run cold experts in batches of staging_slots via double-buffered H2D.
    if (!miss_buckets.empty()) {
        std::vector<int> cold_eids;
        cold_eids.reserve(miss_buckets.size());
        for (const auto& [e, _] : miss_buckets) cold_eids.push_back(e);
        std::sort(cold_eids.begin(), cold_eids.end());

        int bank = 0;
        for (size_t start = 0; start < cold_eids.size(); start += static_cast<size_t>(cfg_.staging_slots)) {
            const int cnt = static_cast<int>(
                std::min(static_cast<size_t>(cfg_.staging_slots), cold_eids.size() - start));
            std::vector<int32_t> offsets(static_cast<size_t>(cnt + 1), 0);
            std::vector<std::pair<int, int>> row_meta;
            for (int i = 0; i < cnt; ++i) {
                const int e = cold_eids[start + static_cast<size_t>(i)];
                std::memcpy(pinned_host_[bank] + static_cast<size_t>(i) * geom_.slot_bytes,
                            HostExpertPtr(moe_idx, e), geom_.slot_bytes);
                offsets[static_cast<size_t>(i)] = static_cast<int32_t>(row_meta.size());
                const auto& b = miss_buckets[e];
                row_meta.insert(row_meta.end(), b.begin(), b.end());
            }
            offsets[static_cast<size_t>(cnt)] = static_cast<int32_t>(row_meta.size());
            const size_t xfer_bytes = static_cast<size_t>(cnt) * geom_.slot_bytes;
            stats_.cold_bytes_h2d += xfer_bytes;
            sycl::event dma_ev = copy_q_->memcpy(staging_dev_[bank], pinned_host_[bank], xfer_bytes);
            run_grouped_batch(staging_descs_dev_[bank], offsets, row_meta, cnt, &dma_ev);
            bank ^= 1;
        }
    }

    ctx.memcpy_h2d(rank_acc_f32, rank_acc_h.data(), rank_acc_h.size() * sizeof(float));
}

} // namespace aila
