#include "MistralLarge5ExpertCache.hpp"
#include "../memory/LargePages.hpp"
#include "../ops/MistralLarge5Ops.hpp"
#include "../profile/Profiling.hpp"
#include "../utils/DxgiMemory.hpp"
#include "../utils/EnvUtils.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <malloc.h>
#include <stdexcept>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <memoryapi.h>
#include <psapi.h>
#endif

namespace aila {

namespace {

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

#ifdef _WIN32
void prefetch_source_range(const uint8_t* base, size_t bytes, size_t chunk_bytes = 1ULL << 20) {
    if (!base || !bytes) return;
    constexpr size_t kBatch = 64;
    WIN32_MEMORY_RANGE_ENTRY ranges[kBatch];
    const HANDLE process = GetCurrentProcess();
    size_t count = 0;
    for (size_t off = 0; off < bytes; off += chunk_bytes) {
        ranges[count].VirtualAddress = const_cast<uint8_t*>(base + off);
        ranges[count].NumberOfBytes = std::min(chunk_bytes, bytes - off);
        if (++count == kBatch) {
            PrefetchVirtualMemory(process, count, ranges, 0);
            count = 0;
        }
    }
    if (count) PrefetchVirtualMemory(process, count, ranges, 0);
}

void log_process_memory(const char* tag) {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    const bool ok_p = GetProcessMemoryInfo(
        GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)) != 0;
    const bool ok_m = GlobalMemoryStatusEx(&ms) != 0;
    if (ok_p && ok_m) {
        AILA_LOG_INFO("[ML5 Memory] %s: WS=%.2f GiB, Private=%.2f GiB, AvailPhys=%.2f/%.2f GiB, AvailPageFile=%.2f/%.2f GiB",
                      tag,
                      pmc.WorkingSetSize / (1024.0 * 1024.0 * 1024.0),
                      pmc.PrivateUsage / (1024.0 * 1024.0 * 1024.0),
                      ms.ullAvailPhys / (1024.0 * 1024.0 * 1024.0),
                      ms.ullTotalPhys / (1024.0 * 1024.0 * 1024.0),
                      ms.ullAvailPageFile / (1024.0 * 1024.0 * 1024.0),
                      ms.ullTotalPageFile / (1024.0 * 1024.0 * 1024.0));
    }
}
#else
void prefetch_source_range(const uint8_t*, size_t, size_t = 0) {}
void log_process_memory(const char*) {}
#endif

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

void MistralLarge5ExpertCache::StartCpuCoordinator() {
    StopCpuCoordinator();
    const int default_threads = std::clamp(ops::cpu::PhysicalCoreCount() - 2, 1, 16);
    const int req_threads = (cfg_.cpu_threads > 0) ? cfg_.cpu_threads : default_threads;
    cpu_threads_active_ = std::clamp(req_threads, 1, 18);
    cpu_pool_ = std::make_unique<ops::cpu::CpuTilePool>(cpu_threads_active_, 3);
    coord_stop_ = false;
    job_pending_ = false;
    route_parsed_ = false;
    job_done_ = false;
    job_in_flight_ = false;
    cpu_overlap_active_ = true;
    coord_thread_ = std::thread([this]() { CpuCoordinatorLoop(); });
}

void MistralLarge5ExpertCache::StopCpuCoordinator() noexcept {
    if (coord_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            coord_stop_ = true;
            coord_cv_.notify_all();
        }
        coord_thread_.join();
    }
    cpu_pool_.reset();
    cpu_overlap_active_ = false;
    cpu_threads_active_ = 0;
    job_pending_ = false;
    route_parsed_ = false;
    job_done_ = false;
    job_in_flight_ = false;
}

void MistralLarge5ExpertCache::CpuCoordinatorLoop() {
    if (ops::cpu::TilePoolPinningEnabled()) {
        ops::cpu::PinCurrentThreadToCore(ops::cpu::CpuWorkerCore());
    }
    const int K = cfg_.top_k;
    const int L = cfg_.latent_size;
    const int Eh = cfg_.intermediate_size;
    const int E = cfg_.num_experts_per_layer;

    for (;;) {
        int moe_idx = 0;
        int tokens = 0;
        int bank = 0;
        sycl::event route_ev{};
        {
            std::unique_lock<std::mutex> lock(coord_mutex_);
            coord_cv_.wait(lock, [&]() { return coord_stop_ || job_pending_; });
            if (coord_stop_ && !job_pending_) break;
            moe_idx = job_moe_idx_;
            tokens = job_tokens_;
            bank = job_bank_;
            route_ev = job_route_ev_;
        }

        // 1. Wait for non-blocking D2H of topk_ids + latent z
        try { route_ev.wait(); } catch (...) {}

        // 2. Parse routing table into GPU hits & CPU misses
        const int total_pairs = tokens * K;
        stats_.route_queries += static_cast<uint64_t>(total_pairs);
        ObserveRouting(moe_idx, pinned_ids_h_, total_pairs, 1.0f);

        hit_slots_h_.clear();
        hit_ranks_h_.clear();
        hit_toks_h_.clear();
        miss_flat_h_.clear();
        miss_tasks_h_.clear();
        uint64_t mask = 0ULL;
        const size_t layer_off = static_cast<size_t>(moe_idx) * static_cast<size_t>(E);

        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < K; ++r) {
                const int flat = t * K + r;
                const int e = pinned_ids_h_[flat];
                if (e < 0 || e >= E) continue;
                const int32_t slot = slot_table_[layer_off + static_cast<size_t>(e)];
                if (slot >= 0) {
                    hit_slots_h_.push_back(slot);
                    hit_ranks_h_.push_back(r);
                    hit_toks_h_.push_back(t);
                    ++stats_.cache_hits;
                } else {
                    const uint8_t* base = host_expert_ptrs_[layer_off + static_cast<size_t>(e)];
                    if (!base) continue;
                    ops::cpu::Mxfp4CpuTask task{};
                    task.slot.w1_weight = reinterpret_cast<const uint32_t*>(base + geom_.w1_weight_offset);
                    task.slot.w1_scales = base + geom_.w1_scales_offset;
                    task.slot.w2_weight = reinterpret_cast<const uint32_t*>(base + geom_.w2_weight_offset);
                    task.slot.w2_scales = base + geom_.w2_scales_offset;
                    task.token = t;
                    miss_tasks_h_.push_back(task);
                    miss_flat_h_.push_back(flat);
                    if (flat < 64) mask |= (1ULL << flat);
                    ++stats_.cache_misses;
                    ++stats_.cpu_cold_experts;
                }
            }
        }

        // Release main thread to enqueue GPU hits while CPU computes cold experts!
        {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            route_parsed_ = true;
            coord_cv_.notify_all();
        }

        // 3. Execute cold experts in parallel on CpuTilePool (AVX2/FMA)
        const int miss_n = static_cast<int>(miss_tasks_h_.size());
        if (miss_n > 0) {
            ops::cpu::mxfp4_cpu_expert_batch_forward(
                miss_tasks_h_.data(), miss_n,
                pinned_z_h_, tokens,
                cpu_tmp_out_h_.data(),
                L, Eh, cfg_.clamp_scale,
                cpu_pool_.get(),
                cfg_.cpu_exact_f32);

            // Ensure GPU has finished reading this output bank before overwriting it.
            if (cpu_out_reader_pending_[bank]) {
                try { cpu_out_reader_ev_[bank].wait(); } catch (...) {}
                cpu_out_reader_pending_[bank] = false;
            }
            float* dst_bank = pinned_cpu_out_h_[bank];
            for (int c = 0; c < miss_n; ++c) {
                const int flat = miss_flat_h_[static_cast<size_t>(c)];
                std::memcpy(dst_bank + static_cast<size_t>(flat) * L,
                            cpu_tmp_out_h_.data() + static_cast<size_t>(c) * L,
                            static_cast<size_t>(L) * sizeof(float));
            }
        }

        {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            cpu_rank_mask_ = mask;
            job_pending_ = false;
            job_done_ = true;
            coord_cv_.notify_all();
        }
    }
}

void MistralLarge5ExpertCache::WaitPrefillBankCompute(int bank) {
    if (bank < 0 || bank >= 2) return;
    if (bank_compute_pending_[bank]) {
        try { bank_compute_ev_[bank].wait(); } catch (...) {}
        bank_compute_pending_[bank] = false;
        bank_compute_ev_[bank] = sycl::event{};
    }
}

void MistralLarge5ExpertCache::Release() noexcept {
    StopCpuCoordinator();
    if (swap_in_flight_) {
        try { swap_d2h_ev_.wait(); } catch (...) {}
        swap_in_flight_ = false;
        pending_swaps_.clear();
    }
    WaitPrefillBankCompute(0);
    WaitPrefillBankCompute(1);
    for (int b = 0; b < 2; ++b) {
        if (cpu_out_reader_pending_[b]) {
            try { cpu_out_reader_ev_[b].wait(); } catch (...) {}
            cpu_out_reader_pending_[b] = false;
        }
    }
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
        if (slot_table_dev_) {
            ctx_->free_device(slot_table_dev_);
            slot_table_dev_ = nullptr;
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
            if (pinned_cpu_out_h_[b]) {
                sycl::free(pinned_cpu_out_h_[b], ctx_->queue());
                pinned_cpu_out_h_[b] = nullptr;
            }
            staging_descs_h_[b].clear();
        }
        if (pinned_ids_h_) { sycl::free(pinned_ids_h_, ctx_->queue()); pinned_ids_h_ = nullptr; }
        if (pinned_z_h_) { sycl::free(pinned_z_h_, ctx_->queue()); pinned_z_h_ = nullptr; }
        if (pinned_disp_sel_h_) { sycl::free(pinned_disp_sel_h_, ctx_->queue()); pinned_disp_sel_h_ = nullptr; }
        if (pinned_disp_ranks_h_) { sycl::free(pinned_disp_ranks_h_, ctx_->queue()); pinned_disp_ranks_h_ = nullptr; }
        if (pinned_disp_toks_h_) { sycl::free(pinned_disp_toks_h_, ctx_->queue()); pinned_disp_toks_h_ = nullptr; }

        void* p = nullptr;
        p = disp_h_dev_; free_dev(p); disp_h_dev_ = nullptr;
        p = disp_sel_dev_; free_dev(p); disp_sel_dev_ = nullptr;
        p = disp_ranks_dev_; free_dev(p); disp_ranks_dev_ = nullptr;
        p = disp_toks_dev_; free_dev(p); disp_toks_dev_ = nullptr;
        p = grp_a_dev_; free_dev(p); grp_a_dev_ = nullptr;
        p = grp_h_dev_; free_dev(p); grp_h_dev_ = nullptr;
        p = grp_o_dev_; free_dev(p); grp_o_dev_ = nullptr;
        p = grp_off_dev_; free_dev(p); grp_off_dev_ = nullptr;
        p = grp_tok_dev_; free_dev(p); grp_tok_dev_ = nullptr;
        p = grp_rank_dev_; free_dev(p); grp_rank_dev_ = nullptr;
    }
    copy_q_.reset();

    for (size_t i = 0; i < host_chunks_.size(); ++i) {
        uint8_t* hc = host_chunks_[i];
        if (!hc) continue;
        if (i < host_chunk_large_.size() && host_chunk_large_[i] && ctx_) {
            try { ctx_->free_host(hc); } catch (...) {}
        } else {
            _aligned_free(hc);
        }
    }
    host_chunks_.clear();
    host_chunk_large_.clear();
    host_expert_ptrs_.clear();
    resident_descs_h_.clear();
    slot_table_.clear();
    slot_to_expert_.clear();
    layer_slot_begin_.clear();
    layer_slot_end_.clear();
    usage_.clear();
    access_count_.clear();
    disp_cap_ = 0;
    grp_cap_ = 0;
    num_gpu_slots_ = 0;
    gpu_pool_bytes_ = 0;
    staging_vram_bytes_ = 0;
    host_arena_bytes_ = 0;
    using_large_pages_ = false;
    swap_step_counter_ = 0;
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

int32_t MistralLarge5ExpertCache::GetSlot(int moe_idx, int expert_id) const noexcept {
    if (moe_idx < 0 || moe_idx >= cfg_.num_moe_layers ||
        expert_id < 0 || expert_id >= cfg_.num_experts_per_layer) {
        return -1;
    }
    const size_t idx = static_cast<size_t>(moe_idx) * cfg_.num_experts_per_layer + expert_id;
    return (idx < slot_table_.size()) ? slot_table_[idx] : -1;
}

uint8_t* MistralLarge5ExpertCache::HostExpertPtr(int moe_idx, int expert_id) const noexcept {
    const size_t idx = static_cast<size_t>(moe_idx) * cfg_.num_experts_per_layer + expert_id;
    return (idx < host_expert_ptrs_.size()) ? host_expert_ptrs_[idx] : nullptr;
}

void MistralLarge5ExpertCache::ExchangeHostOwner(int moe_idx, int incoming_expert, int outgoing_expert) noexcept {
    const size_t base = static_cast<size_t>(moe_idx) * cfg_.num_experts_per_layer;
    const size_t in_idx = base + static_cast<size_t>(incoming_expert);
    const size_t out_idx = base + static_cast<size_t>(outgoing_expert);
    host_expert_ptrs_[out_idx] = host_expert_ptrs_[in_idx];
    host_expert_ptrs_[in_idx] = nullptr;
}

bool MistralLarge5ExpertCache::AllocatePools(Context& ctx, int num_gpu_slots, std::string* error_message) {
    Release();
    ctx_ = &ctx;
    geom_ = Mxfp4SlotGeometry::Make(cfg_.latent_size, cfg_.intermediate_size);
    total_experts_ = cfg_.num_moe_layers * cfg_.num_experts_per_layer;
    num_gpu_slots_ = std::clamp(num_gpu_slots, 0, total_experts_);
    slot_table_.assign(static_cast<size_t>(total_experts_), -1);
    usage_.assign(static_cast<size_t>(total_experts_), 0.0f);
    access_count_.assign(static_cast<size_t>(total_experts_), 0);
    layer_slot_begin_.assign(static_cast<size_t>(cfg_.num_moe_layers), 0);
    layer_slot_end_.assign(static_cast<size_t>(cfg_.num_moe_layers), 0);

    // 1. Evenly assign initial GPU resident experts across MoE layers (contiguous per layer).
    int assigned = 0;
    if (num_gpu_slots_ > 0) {
        const int base_per_layer = num_gpu_slots_ / cfg_.num_moe_layers;
        const int rem = num_gpu_slots_ % cfg_.num_moe_layers;
        for (int l = 0; l < cfg_.num_moe_layers; ++l) {
            const int take = std::min(cfg_.num_experts_per_layer,
                                      base_per_layer + (l < rem ? 1 : 0));
            layer_slot_begin_[static_cast<size_t>(l)] = assigned;
            for (int e = 0; e < take; ++e) {
                slot_table_[static_cast<size_t>(l) * cfg_.num_experts_per_layer + e] = assigned++;
            }
            layer_slot_end_[static_cast<size_t>(l)] = assigned;
        }
    }
    num_gpu_slots_ = assigned;
    slot_to_expert_.assign(static_cast<size_t>(num_gpu_slots_), ResidentEntry{-1, -1});
    for (int l = 0; l < cfg_.num_moe_layers; ++l) {
        for (int e = 0; e < cfg_.num_experts_per_layer; ++e) {
            const int32_t s = slot_table_[static_cast<size_t>(l) * cfg_.num_experts_per_layer + e];
            if (s >= 0) slot_to_expert_[static_cast<size_t>(s)] = ResidentEntry{l, e};
        }
    }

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
    if (total_experts_ > 0) {
        slot_table_dev_ = static_cast<int32_t*>(
            ctx.alloc_device(static_cast<size_t>(total_experts_) * sizeof(int32_t)));
        if (!slot_table_dev_) {
            Release();
            set_err(error_message, "MistralLarge5ExpertCache: failed to allocate device slot table");
            return false;
        }
        ctx.memcpy_h2d(slot_table_dev_, slot_table_.data(), slot_table_.size() * sizeof(int32_t));
        ++slot_table_gen_;
    }

    // 3. Allocate double-buffered staging banks + dedicated copy queue + tiny async host buffers.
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
        pinned_cpu_out_h_[b] = static_cast<float*>(
            sycl::malloc_host(static_cast<size_t>(kMaxAsyncPairs) * cfg_.latent_size * sizeof(float), ctx.queue()));
        if (!staging_dev_[b] || !pinned_host_[b] || !staging_descs_dev_[b] || !pinned_cpu_out_h_[b]) {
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

    const size_t disp_ring_elems = static_cast<size_t>(cfg_.num_moe_layers) * kMaxAsyncPairs;
    pinned_ids_h_ = static_cast<int32_t*>(sycl::malloc_host(kMaxAsyncPairs * sizeof(int32_t), ctx.queue()));
    pinned_z_h_ = static_cast<bf16*>(sycl::malloc_host(4ULL * cfg_.latent_size * sizeof(bf16), ctx.queue()));
    pinned_disp_sel_h_ = static_cast<int*>(sycl::malloc_host(disp_ring_elems * sizeof(int), ctx.queue()));
    pinned_disp_ranks_h_ = static_cast<int*>(sycl::malloc_host(disp_ring_elems * sizeof(int), ctx.queue()));
    pinned_disp_toks_h_ = static_cast<int*>(sycl::malloc_host(disp_ring_elems * sizeof(int), ctx.queue()));
    if (!pinned_ids_h_ || !pinned_z_h_ || !pinned_disp_sel_h_ || !pinned_disp_ranks_h_ || !pinned_disp_toks_h_) {
        Release();
        set_err(error_message, "MistralLarge5ExpertCache: failed to allocate async pinned buffers");
        return false;
    }

    hit_slots_h_.reserve(kMaxAsyncPairs);
    hit_ranks_h_.reserve(kMaxAsyncPairs);
    hit_toks_h_.reserve(kMaxAsyncPairs);
    miss_flat_h_.reserve(kMaxAsyncPairs);
    miss_tasks_h_.reserve(kMaxAsyncPairs);
    cpu_tmp_out_h_.resize(static_cast<size_t>(kMaxAsyncPairs) * cfg_.latent_size);
    direct_tasks_h_.reserve(kMaxAsyncPairs);
    direct_tmp_out_h_.resize(static_cast<size_t>(kMaxAsyncPairs) * cfg_.latent_size);

    // 4. Allocate complementary Host RAM arena (2MB large pages preferred to prevent paging/WorkingSet bloat).
    const int num_host = total_experts_ - num_gpu_slots_;
    host_expert_ptrs_.assign(static_cast<size_t>(total_experts_), nullptr);
    constexpr int kHostSlotsPerChunk = 64; // ~204 MiB per chunk (fits <= 256 MiB large-page chunking)
    int h_left = num_host;
    bool try_large = cfg_.use_large_pages;
    bool large_warned = false;
    size_t large_chunks = 0;
    size_t pageable_chunks = 0;
    std::vector<uint8_t*> free_host_slots;
    free_host_slots.reserve(static_cast<size_t>(num_host));
    while (h_left > 0) {
        const int take = std::min(h_left, kHostSlotsPerChunk);
        const size_t raw_bytes = static_cast<size_t>(take) * geom_.slot_bytes;
        uint8_t* hc = nullptr;
        size_t alloc_bytes = raw_bytes;
        bool is_large = false;
        if (try_large) {
            try {
                const size_t rounded = memory::LargePageAllocationSize(raw_bytes);
                hc = static_cast<uint8_t*>(ctx.alloc_large_host(rounded));
                if (hc) {
                    alloc_bytes = rounded;
                    is_large = true;
                    ++large_chunks;
                }
            } catch (const std::exception& e) {
                if (!large_warned) {
                    AILA_LOG_WARN("[ML5 ExpertCache] Large-page Host Arena unavailable (%s); falling back to _aligned_malloc", e.what());
                    large_warned = true;
                }
                try_large = false;
            }
        }
        if (!hc) {
            hc = static_cast<uint8_t*>(_aligned_malloc(raw_bytes, 64));
            if (!hc) {
                Release();
                set_err(error_message, "MistralLarge5ExpertCache: Host RAM allocation failed");
                return false;
            }
            alloc_bytes = raw_bytes;
            is_large = false;
            ++pageable_chunks;
        }
        host_chunks_.push_back(hc);
        host_chunk_large_.push_back(is_large);
        host_arena_bytes_ += alloc_bytes;
        for (int i = 0; i < take; ++i) {
            free_host_slots.push_back(hc + static_cast<size_t>(i) * geom_.slot_bytes);
        }
        h_left -= take;
    }
    using_large_pages_ = (large_chunks > 0 && pageable_chunks == 0);
    if (num_host > 0) {
        AILA_LOG_INFO("[ML5 ExpertCache] Host Arena allocated: %.2f GiB (%zu large-page chunk(s), %zu pageable chunk(s))",
                      host_arena_bytes_ / (1024.0 * 1024.0 * 1024.0), large_chunks, pageable_chunks);
    }
    size_t h_cursor = 0;
    for (int idx = 0; idx < total_experts_; ++idx) {
        if (slot_table_[idx] < 0) {
            host_expert_ptrs_[idx] = free_host_slots[h_cursor++];
        }
    }

    // 5. Start CPU cold-expert overlap coordinator if requested.
    if (cfg_.enable_cpu_overlap) {
        StartCpuCoordinator();
    }
    EnsureDispatchScratch(ctx, kMaxAsyncPairs);
    return true;
}

bool MistralLarge5ExpertCache::LoadFromModelWeights(
    Context& ctx,
    ModelWeights& weights,
    const std::vector<std::string>& moe_layer_prefixes,
    const MistralLarge5CacheConfig& cfg,
    std::string* error_message) {
    cfg_ = cfg;
    cfg_.num_moe_layers = static_cast<int>(moe_layer_prefixes.size());
    const Mxfp4SlotGeometry g = Mxfp4SlotGeometry::Make(cfg_.latent_size, cfg_.intermediate_size);
    const int total = cfg_.num_moe_layers * cfg_.num_experts_per_layer;
    const int E = cfg_.num_experts_per_layer;

    // 0. Validate metadata & compute per-shard reference counts before releasing unused shards.
    struct LayerViews {
        HostTensorView w1_w, w1_s, w2_w, w2_s;
        std::array<int32_t, 4> shards{-1, -1, -1, -1};
    };
    const size_t num_shards = weights.shard_count();
    std::vector<int> shard_remaining(num_shards, 0);
    std::vector<LayerViews> layer_views(static_cast<size_t>(cfg_.num_moe_layers));

    for (int l = 0; l < cfg_.num_moe_layers; ++l) {
        const std::string& p = moe_layer_prefixes[static_cast<size_t>(l)];
        auto& lv = layer_views[static_cast<size_t>(l)];
        lv.w1_w = weights.host_view(p + "experts_w1.weight");
        lv.w1_s = weights.host_view(p + "experts_w1.scales");
        lv.w2_w = weights.host_view(p + "experts_w2.weight");
        lv.w2_s = weights.host_view(p + "experts_w2.scales");
        if (!lv.w1_w.valid() || !lv.w1_s.valid() || !lv.w2_w.valid() || !lv.w2_s.valid()) {
            set_err(error_message, "MistralLarge5ExpertCache: missing experts under " + p);
            return false;
        }
        if (lv.w1_w.bytes != static_cast<size_t>(E) * g.w1_weight_bytes ||
            lv.w1_s.bytes != static_cast<size_t>(E) * g.w1_scales_bytes ||
            lv.w2_w.bytes != static_cast<size_t>(E) * g.w2_weight_bytes ||
            lv.w2_s.bytes != static_cast<size_t>(E) * g.w2_scales_bytes) {
            set_err(error_message, "MistralLarge5ExpertCache: expert byte size mismatch under " + p);
            return false;
        }
        const std::array<int32_t, 4> sids = {
            lv.w1_w.file_span.shard_id, lv.w1_s.file_span.shard_id,
            lv.w2_w.file_span.shard_id, lv.w2_s.file_span.shard_id
        };
        lv.shards = sids;
        for (int32_t sid : sids) {
            if (sid >= 0 && static_cast<size_t>(sid) < num_shards) {
                ++shard_remaining[static_cast<size_t>(sid)];
            }
        }
    }

    // Immediately unmap any shards holding only non-expert/vision weights (e.g. shard 0 & shard 12).
    size_t released_early = 0;
    for (size_t sid = 0; sid < num_shards; ++sid) {
        if (shard_remaining[sid] == 0) {
            released_early += weights.release_shard(sid);
        }
    }
    if (released_early > 0) {
        AILA_LOG_INFO("[ML5 ExpertCache] Released %zu non-expert safetensors shard(s) prior to arena allocation",
                      released_early);
    }

    int target_gpu_slots = cfg_.num_gpu_slots;
    if (target_gpu_slots < 0) {
        std::array<uint8_t, 8> luid{};
        DxgiLocalVramInfo vram{};
        if (ctx.query_device_luid(luid)) vram = QueryDxgiLocalVramByLuid(luid.data());
        else vram = QueryDxgiLocalVram();
        const size_t avail = vram.valid
            ? static_cast<size_t>(vram.availableBytes)
            : (static_cast<size_t>(10) << 30);
        const size_t est_extra = (cfg_.session_and_scratch_est_bytes > 0)
            ? cfg_.session_and_scratch_est_bytes
            : (static_cast<size_t>(384) << 20);
        const size_t reserve_bytes = (static_cast<size_t>(cfg_.vram_reserve_mb) << 20) +
                                     (static_cast<size_t>(2) * cfg_.staging_slots * g.slot_bytes) +
                                     est_extra;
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

    const bool do_prefetch = aila::env::read_flag("AILA_ML5_HOST_ARENA_PREFETCH", true);
    const int fill_threads = std::clamp(aila::env::read_int("AILA_ML5_ARENA_FILL_THREADS", 4), 1, 16);
#ifdef _WIN32
    const bool do_ws_trim = aila::env::read_flag("AILA_ML5_ARENA_WORKING_SET_TRIM", using_large_pages_);
#endif
    log_process_memory("Before expert fill");

    std::atomic<bool> nan_ok{true};
    size_t released_during = 0;

    for (int l = 0; l < cfg_.num_moe_layers; ++l) {
        const auto& lv = layer_views[static_cast<size_t>(l)];
        if (do_prefetch) {
            prefetch_source_range(lv.w1_w.ptr, lv.w1_w.bytes);
            prefetch_source_range(lv.w1_s.ptr, lv.w1_s.bytes);
            prefetch_source_range(lv.w2_w.ptr, lv.w2_w.bytes);
            prefetch_source_range(lv.w2_s.ptr, lv.w2_s.bytes);
        }

        auto pack_and_validate = [&](uint8_t* dst, int e) {
            const uint8_t* w1s_src = lv.w1_s.ptr + static_cast<size_t>(e) * geom_.w1_scales_bytes;
            const uint8_t* w2s_src = lv.w2_s.ptr + static_cast<size_t>(e) * geom_.w2_scales_bytes;
            if (!ValidateNoE8m0NaN(w1s_src, geom_.w1_scales_bytes) ||
                !ValidateNoE8m0NaN(w2s_src, geom_.w2_scales_bytes)) {
                nan_ok.store(false, std::memory_order_relaxed);
            }
            std::memcpy(dst + geom_.w1_weight_offset, lv.w1_w.ptr + static_cast<size_t>(e) * geom_.w1_weight_bytes, geom_.w1_weight_bytes);
            std::memcpy(dst + geom_.w1_scales_offset, w1s_src, geom_.w1_scales_bytes);
            std::memcpy(dst + geom_.w2_weight_offset, lv.w2_w.ptr + static_cast<size_t>(e) * geom_.w2_weight_bytes, geom_.w2_weight_bytes);
            std::memcpy(dst + geom_.w2_scales_offset, w2s_src, geom_.w2_scales_bytes);
        };

        // 1. Fill Host Arena experts in parallel across fill_threads.
        auto fill_host_range = [&](int begin, int end) {
            for (int e = begin; e < end; ++e) {
                const size_t flat = static_cast<size_t>(l) * E + e;
                if (slot_table_[flat] < 0) {
                    pack_and_validate(host_expert_ptrs_[flat], e);
                }
            }
        };
        if (fill_threads > 1) {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(fill_threads));
            const int per = (E + fill_threads - 1) / fill_threads;
            for (int t = 0; t < fill_threads; ++t) {
                const int b = t * per;
                const int end = std::min(E, b + per);
                if (b < end) workers.emplace_back(fill_host_range, b, end);
            }
            for (auto& th : workers) th.join();
        } else {
            fill_host_range(0, E);
        }

        // 2. Pack GPU-resident experts through pinned_host_[0] in batches.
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
        for (int e = 0; e < E; ++e) {
            const size_t flat = static_cast<size_t>(l) * E + e;
            const int32_t gpu_slot = slot_table_[flat];
            if (gpu_slot >= 0) {
                pack_and_validate(pinned_host_[0] + static_cast<size_t>(gpu_staged) * geom_.slot_bytes, e);
                gpu_dsts.push_back(gpu_slot_ptrs_[gpu_slot]);
                ++gpu_staged;
                if (gpu_staged == cfg_.staging_slots) flush_gpu_batch();
            }
        }
        flush_gpu_batch();

        if (!nan_ok.load(std::memory_order_relaxed)) {
            Release();
            set_err(error_message, "MistralLarge5ExpertCache: invalid E8M0 scale byte 0xFF (NaN) under " +
                                   moe_layer_prefixes[static_cast<size_t>(l)]);
            return false;
        }

        // 3. Incrementally unmap any shard whose last MoE tensor was just consumed.
        for (int32_t sid : lv.shards) {
            if (sid >= 0 && static_cast<size_t>(sid) < num_shards) {
                if (--shard_remaining[static_cast<size_t>(sid)] == 0) {
                    released_during += weights.release_shard(static_cast<size_t>(sid));
                }
            }
        }

#ifdef _WIN32
        if (do_ws_trim) {
            SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1));
        }
#endif

        if ((l + 1) % 7 == 0 || l + 1 == cfg_.num_moe_layers) {
            AILA_LOG_INFO("[ML5 ExpertCache] Loaded MoE layer %d/%d (shards released=%zu)",
                          l + 1, cfg_.num_moe_layers, released_early + released_during);
        }
    }

    log_process_memory("After expert fill");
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
    if (grp_tok_dev_) ctx.free_device(grp_tok_dev_);
    if (grp_rank_dev_) ctx.free_device(grp_rank_dev_);
    grp_cap_ = std::max(max_rows, 256);
    grp_a_dev_ = static_cast<bf16*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * cfg_.latent_size * sizeof(bf16)));
    grp_h_dev_ = static_cast<bf16*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * cfg_.intermediate_size * sizeof(bf16)));
    grp_o_dev_ = static_cast<float*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * cfg_.latent_size * sizeof(float)));
    grp_off_dev_ = static_cast<int32_t*>(ctx.alloc_device(static_cast<size_t>(cfg_.num_experts_per_layer + 1) * sizeof(int32_t)));
    grp_tok_dev_ = static_cast<int32_t*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * sizeof(int32_t)));
    grp_rank_dev_ = static_cast<int32_t*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * sizeof(int32_t)));
}

// -------------------------------------------------------------------------
// Adaptive hotset tracking & intra-layer replacement
// -------------------------------------------------------------------------

void MistralLarge5ExpertCache::ObserveRouting(int moe_idx, const int32_t* expert_ids, int count, float weight) {
    if (!adaptive_enabled_ || !expert_ids || count <= 0 ||
        moe_idx < 0 || moe_idx >= cfg_.num_moe_layers) {
        return;
    }
    const size_t base = static_cast<size_t>(moe_idx) * cfg_.num_experts_per_layer;
    for (int i = 0; i < count; ++i) {
        const int e = expert_ids[i];
        if (e < 0 || e >= cfg_.num_experts_per_layer) continue;
        usage_[base + static_cast<size_t>(e)] += weight;
        ++access_count_[base + static_cast<size_t>(e)];
    }
}

void MistralLarge5ExpertCache::Decay(float factor) {
    const float f = (factor > 0.0f) ? factor : cfg_.adaptive_swap_decay;
    for (float& u : usage_) u *= f;
}

std::vector<MistralLarge5SwapPlan> MistralLarge5ExpertCache::PlanSwaps(int max_per_layer, int max_total) const {
    std::vector<MistralLarge5SwapPlan> plans;
    if (num_gpu_slots_ <= 0 || cfg_.num_moe_layers <= 0) return plans;

    const int E = cfg_.num_experts_per_layer;
    for (int l = 0; l < cfg_.num_moe_layers; ++l) {
        const size_t base = static_cast<size_t>(l) * E;
        std::vector<int> victims;
        std::vector<int> candidates;
        for (int e = 0; e < E; ++e) {
            const size_t idx = base + static_cast<size_t>(e);
            if (slot_table_[idx] >= 0) {
                victims.push_back(e);
            } else if (usage_[idx] >= cfg_.candidate_min_usage) {
                candidates.push_back(e);
            }
        }
        if (victims.empty() || candidates.empty()) continue;

        std::sort(victims.begin(), victims.end(), [&](int a, int b) {
            const float ua = usage_[base + static_cast<size_t>(a)];
            const float ub = usage_[base + static_cast<size_t>(b)];
            if (ua != ub) return ua < ub;
            return slot_table_[base + static_cast<size_t>(a)] > slot_table_[base + static_cast<size_t>(b)];
        });
        std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
            const float ua = usage_[base + static_cast<size_t>(a)];
            const float ub = usage_[base + static_cast<size_t>(b)];
            if (ua != ub) return ua > ub;
            return a < b;
        });

        const size_t lim = std::min(victims.size(), candidates.size());
        int layer_swaps = 0;
        for (size_t i = 0; i < lim; ++i) {
            const int cand = candidates[i];
            const int vic = victims[i];
            const float gain = usage_[base + static_cast<size_t>(cand)] -
                               usage_[base + static_cast<size_t>(vic)];
            if (gain <= cfg_.hysteresis_threshold) break;
            plans.push_back(MistralLarge5SwapPlan{
                l, cand, vic, slot_table_[base + static_cast<size_t>(vic)], gain
            });
            if (max_per_layer > 0 && ++layer_swaps >= max_per_layer) break;
        }
    }

    std::sort(plans.begin(), plans.end(), [](const MistralLarge5SwapPlan& a, const MistralLarge5SwapPlan& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        return a.moe_idx < b.moe_idx;
    });
    if (max_total > 0 && plans.size() > static_cast<size_t>(max_total)) {
        plans.resize(static_cast<size_t>(max_total));
    }
    return plans;
}

void MistralLarge5ExpertCache::BeginSwapsAsync(int max_per_layer, int max_total, const sycl::event* compute_dep) {
    if (!adaptive_enabled_ || num_gpu_slots_ <= 0) return;
    if (swap_in_flight_) CompletePendingSwaps();
    if (job_in_flight_) JoinDecodeCpuCold(nullptr);
    WaitPrefillBankCompute(0);
    WaitPrefillBankCompute(1);

    auto plans = PlanSwaps(max_per_layer, max_total);
    if (plans.empty()) return;

    const size_t count = std::min(plans.size(), static_cast<size_t>(cfg_.staging_slots));
    pending_swaps_.assign(plans.begin(), plans.begin() + static_cast<std::ptrdiff_t>(count));

    for (size_t i = 0; i < count; ++i) {
        const auto& p = pending_swaps_[i];
        uint8_t* gpu_slot = gpu_slot_ptrs_[static_cast<size_t>(p.victim_slot)];
        uint8_t* stage_dev = staging_dev_[0] + i * geom_.slot_bytes;
        uint8_t* cand_host = HostExpertPtr(p.moe_idx, p.candidate_expert);
        uint8_t* stage_h_in = pinned_host_[0] + i * geom_.slot_bytes;
        uint8_t* stage_h_out = pinned_host_[1] + i * geom_.slot_bytes;
        if (!cand_host) {
            throw std::logic_error("MistralLarge5ExpertCache::BeginSwapsAsync: candidate missing from host arena");
        }
        // 1. Preserve GPU victim payload in staging_dev_[0]
        if (i == 0 && compute_dep != nullptr) {
            copy_q_->memcpy(stage_dev, gpu_slot, geom_.slot_bytes, *compute_dep);
        } else {
            copy_q_->memcpy(stage_dev, gpu_slot, geom_.slot_bytes);
        }
        // 2. Stage incoming candidate into pinned_host_[0] and upload to GPU slot (after D2D completes on in-order copy_q_)
        std::memcpy(stage_h_in, cand_host, geom_.slot_bytes);
        copy_q_->memcpy(gpu_slot, stage_h_in, geom_.slot_bytes);
        // 3. Download preserved victim payload into pinned_host_[1]
        swap_d2h_ev_ = copy_q_->memcpy(stage_h_out, stage_dev, geom_.slot_bytes);
    }
    swap_in_flight_ = true;
}

void MistralLarge5ExpertCache::CompletePendingSwaps() {
    if (!swap_in_flight_) return;
    swap_d2h_ev_.wait();
    const int E = cfg_.num_experts_per_layer;
    for (size_t i = 0; i < pending_swaps_.size(); ++i) {
        const auto& p = pending_swaps_[i];
        uint8_t* cand_host = HostExpertPtr(p.moe_idx, p.candidate_expert);
        std::memcpy(cand_host, pinned_host_[1] + i * geom_.slot_bytes, geom_.slot_bytes);
        ExchangeHostOwner(p.moe_idx, p.candidate_expert, p.victim_expert);
        const size_t base = static_cast<size_t>(p.moe_idx) * E;
        slot_table_[base + static_cast<size_t>(p.victim_expert)] = -1;
        slot_table_[base + static_cast<size_t>(p.candidate_expert)] = p.victim_slot;
        slot_to_expert_[static_cast<size_t>(p.victim_slot)] = ResidentEntry{p.moe_idx, p.candidate_expert};
        ++stats_.swaps_executed;
    }
    pending_swaps_.clear();
    swap_in_flight_ = false;
    ++slot_table_gen_;
}

void MistralLarge5ExpertCache::SyncSlotTableToDevice(Context& ctx) {
    if (!slot_table_dev_ || slot_table_.empty()) return;
    ctx.memcpy_h2d(slot_table_dev_, slot_table_.data(), slot_table_.size() * sizeof(int32_t));
}

uint64_t MistralLarge5ExpertCache::RunCpuColdExpertsDirect(
    int moe_idx,
    const bf16* latent_host,
    const int32_t* miss_eids,
    const int32_t* miss_ranks,
    int miss_count,
    int top_k,
    float* out_rank_host) {
    if (miss_count <= 0 || !latent_host || !miss_eids || !miss_ranks || !out_rank_host) {
        return 0ULL;
    }
    const int E = cfg_.num_experts_per_layer;
    const int L = cfg_.latent_size;
    const int Eh = cfg_.intermediate_size;
    const size_t layer_off = static_cast<size_t>(moe_idx) * static_cast<size_t>(E);

    direct_tasks_h_.clear();
    uint64_t mask = 0ULL;
    for (int i = 0; i < miss_count; ++i) {
        const int e = miss_eids[i];
        const int rk = miss_ranks[i];
        if (e < 0 || e >= E || rk < 0 || rk >= top_k || rk >= 64) continue;
        const uint8_t* base = host_expert_ptrs_[layer_off + static_cast<size_t>(e)];
        if (!base) continue;
        ops::cpu::Mxfp4CpuTask task{};
        task.slot.w1_weight = reinterpret_cast<const uint32_t*>(base + geom_.w1_weight_offset);
        task.slot.w1_scales = base + geom_.w1_scales_offset;
        task.slot.w2_weight = reinterpret_cast<const uint32_t*>(base + geom_.w2_weight_offset);
        task.slot.w2_scales = base + geom_.w2_scales_offset;
        task.token = 0;
        direct_tasks_h_.push_back(task);
        mask |= (1ULL << rk);
    }
    const int valid_n = static_cast<int>(direct_tasks_h_.size());
    if (valid_n <= 0) return 0ULL;

    stats_.cache_misses += static_cast<uint64_t>(valid_n);
    stats_.cpu_cold_experts += static_cast<uint64_t>(valid_n);
    ops::cpu::mxfp4_cpu_expert_batch_forward(
        direct_tasks_h_.data(), valid_n,
        latent_host, 1,
        direct_tmp_out_h_.data(),
        L, Eh, cfg_.clamp_scale,
        cpu_pool_.get(),
        cfg_.cpu_exact_f32);

    int out_idx = 0;
    for (int i = 0; i < miss_count; ++i) {
        const int e = miss_eids[i];
        const int rk = miss_ranks[i];
        if (e < 0 || e >= E || rk < 0 || rk >= top_k || rk >= 64) continue;
        if (!host_expert_ptrs_[layer_off + static_cast<size_t>(e)]) continue;
        std::memcpy(out_rank_host + static_cast<size_t>(rk) * L,
                    direct_tmp_out_h_.data() + static_cast<size_t>(out_idx++) * L,
                    static_cast<size_t>(L) * sizeof(float));
    }
    return mask;
}

void MistralLarge5ExpertCache::AdaptiveSwapIfDue(int current_seq_len, const sycl::event* compute_dep) {
    if (!adaptive_enabled_ || !cfg_.enable_adaptive_swap || cfg_.adaptive_swap_freq <= 0) return;
    if (current_seq_len < cfg_.adaptive_swap_min_pos) return;
    ++swap_step_counter_;
    if (swap_step_counter_ < cfg_.adaptive_swap_freq) return;
    swap_step_counter_ = 0;
    BeginSwapsAsync(/*max_per_layer=*/1, cfg_.adaptive_max_swaps, compute_dep);
    Decay(cfg_.adaptive_swap_decay);
}

// -------------------------------------------------------------------------
// Async CPU cold-expert overlap API
// -------------------------------------------------------------------------

void MistralLarge5ExpertCache::StartDecodeLayerAsync(
    Context& ctx,
    int moe_idx,
    const bf16* latent_in_bf16,
    const int32_t* topk_ids_dev,
    int tokens) {
    if (tokens <= 0 || tokens * cfg_.top_k > kMaxAsyncPairs) {
        throw std::invalid_argument("StartDecodeLayerAsync: tokens * top_k exceeds kMaxAsyncPairs");
    }
    if (swap_in_flight_) CompletePendingSwaps();
    if (job_in_flight_) JoinDecodeCpuCold(nullptr);
    WaitPrefillBankCompute(0);
    WaitPrefillBankCompute(1);

    const int next_bank = active_out_bank_;
    ctx.queue().memcpy(pinned_ids_h_, topk_ids_dev, static_cast<size_t>(tokens) * cfg_.top_k * sizeof(int32_t));
    sycl::event route_ev = ctx.queue().memcpy(
        pinned_z_h_, latent_in_bf16, static_cast<size_t>(tokens) * cfg_.latent_size * sizeof(bf16));

    {
        std::lock_guard<std::mutex> lock(coord_mutex_);
        job_moe_idx_ = moe_idx;
        job_tokens_ = tokens;
        job_bank_ = next_bank;
        job_route_ev_ = route_ev;
        route_parsed_ = false;
        job_done_ = false;
        job_pending_ = true;
        job_in_flight_ = true;
    }
    coord_cv_.notify_one();
}

void MistralLarge5ExpertCache::SubmitDecodeGpuHits(
    Context& ctx,
    int moe_idx,
    const bf16* latent_in_bf16,
    float* rank_acc_f32) {
    {
        std::unique_lock<std::mutex> lock(coord_mutex_);
        coord_cv_.wait(lock, [&]() { return route_parsed_; });
    }
    const int n = static_cast<int>(hit_slots_h_.size());
    if (n <= 0) return;

    const size_t ring_off = static_cast<size_t>(moe_idx) * kMaxAsyncPairs;
    int* h_sel = pinned_disp_sel_h_ + ring_off;
    int* h_ranks = pinned_disp_ranks_h_ + ring_off;
    int* h_toks = pinned_disp_toks_h_ + ring_off;
    std::memcpy(h_sel, hit_slots_h_.data(), static_cast<size_t>(n) * sizeof(int));
    std::memcpy(h_ranks, hit_ranks_h_.data(), static_cast<size_t>(n) * sizeof(int));
    std::memcpy(h_toks, hit_toks_h_.data(), static_cast<size_t>(n) * sizeof(int));

    ctx.queue().memcpy(disp_sel_dev_, h_sel, static_cast<size_t>(n) * sizeof(int));
    ctx.queue().memcpy(disp_ranks_dev_, h_ranks, static_cast<size_t>(n) * sizeof(int));
    ctx.queue().memcpy(disp_toks_dev_, h_toks, static_cast<size_t>(n) * sizeof(int));
    aurex::moe_mxfp4_w1_clamped_relu2_bf16(
        ctx.aurex(), resident_descs_dev_, disp_sel_dev_, disp_toks_dev_,
        latent_in_bf16, disp_h_dev_, n, cfg_.latent_size, cfg_.intermediate_size, cfg_.clamp_scale);
    aurex::moe_mxfp4_w2_to_rank_f32(
        ctx.aurex(), resident_descs_dev_, disp_sel_dev_, disp_ranks_dev_, disp_toks_dev_,
        disp_h_dev_, rank_acc_f32, n, cfg_.top_k, cfg_.intermediate_size, cfg_.latent_size);
}

uint64_t MistralLarge5ExpertCache::JoinDecodeCpuCold(const float** out_cpu_host_ptr) {
    uint64_t mask = 0ULL;
    int bank = active_out_bank_;
    if (job_in_flight_) {
        std::unique_lock<std::mutex> lock(coord_mutex_);
        coord_cv_.wait(lock, [&]() { return job_done_; });
        mask = cpu_rank_mask_;
        bank = job_bank_;
        job_in_flight_ = false;
    }
    if (out_cpu_host_ptr) {
        *out_cpu_host_ptr = (mask != 0ULL) ? pinned_cpu_out_h_[bank] : nullptr;
    }
    return mask;
}

void MistralLarge5ExpertCache::RecordCpuOutConsumer(Context& ctx) {
    const int bank = active_out_bank_;
    cpu_out_reader_ev_[bank] = ctx.queue().ext_oneapi_submit_barrier();
    cpu_out_reader_pending_[bank] = true;
    active_out_bank_ ^= 1;
}

// -------------------------------------------------------------------------
// Synchronous / prefill execution path
// -------------------------------------------------------------------------

void MistralLarge5ExpertCache::ForwardLayer(
    Context& ctx,
    int moe_idx,
    const bf16* latent_in_bf16,
    const int32_t* topk_ids_dev,
    float* rank_acc_f32,
    int tokens) {
    if (tokens <= 0) return;
    if (swap_in_flight_) CompletePendingSwaps();
    if (job_in_flight_) JoinDecodeCpuCold(nullptr);

    const int K = cfg_.top_k;
    const int L = cfg_.latent_size;
    const int Eh = cfg_.intermediate_size;
    const int E = cfg_.num_experts_per_layer;
    const int total_pairs = tokens * K;

    sync_ids_h_.resize(static_cast<size_t>(total_pairs));
    ctx.memcpy_d2h(sync_ids_h_.data(), topk_ids_dev, sync_ids_h_.size() * sizeof(int32_t));
    stats_.route_queries += static_cast<uint64_t>(total_pairs);
    ObserveRouting(moe_idx, sync_ids_h_.data(), total_pairs, (tokens <= 4) ? 1.0f : 0.25f);

    // ---------------------------------------------------------
    // Decode / small batch (T <= 4): direct dispatched ESIMD GEMV
    // ---------------------------------------------------------
    if (tokens <= 4) {
        WaitPrefillBankCompute(0);
        WaitPrefillBankCompute(1);
        sync_hit_slots_.clear(); sync_hit_ranks_.clear(); sync_hit_toks_.clear();
        sync_miss_eids_.clear(); sync_miss_ranks_.clear(); sync_miss_toks_.clear();
        const size_t layer_off = static_cast<size_t>(moe_idx) * E;
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < K; ++r) {
                const int e = sync_ids_h_[static_cast<size_t>(t) * K + r];
                if (e < 0 || e >= E) continue;
                const int32_t slot = slot_table_[layer_off + static_cast<size_t>(e)];
                if (slot >= 0) {
                    sync_hit_slots_.push_back(slot);
                    sync_hit_ranks_.push_back(r);
                    sync_hit_toks_.push_back(t);
                    ++stats_.cache_hits;
                } else {
                    sync_miss_eids_.push_back(e);
                    sync_miss_ranks_.push_back(r);
                    sync_miss_toks_.push_back(t);
                    ++stats_.cache_misses;
                }
            }
        }
        EnsureDispatchScratch(ctx, std::max(total_pairs, 1));

        // 1. Resident hits (zero PCIe DMA)
        if (!sync_hit_slots_.empty()) {
            const int n = static_cast<int>(sync_hit_slots_.size());
            ctx.memcpy_h2d(disp_sel_dev_, sync_hit_slots_.data(), static_cast<size_t>(n) * sizeof(int));
            ctx.memcpy_h2d(disp_ranks_dev_, sync_hit_ranks_.data(), static_cast<size_t>(n) * sizeof(int));
            ctx.memcpy_h2d(disp_toks_dev_, sync_hit_toks_.data(), static_cast<size_t>(n) * sizeof(int));
            aurex::moe_mxfp4_w1_clamped_relu2_bf16(
                ctx.aurex(), resident_descs_dev_, disp_sel_dev_, disp_toks_dev_,
                latent_in_bf16, disp_h_dev_, n, L, Eh, cfg_.clamp_scale);
            aurex::moe_mxfp4_w2_to_rank_f32(
                ctx.aurex(), resident_descs_dev_, disp_sel_dev_, disp_ranks_dev_, disp_toks_dev_,
                disp_h_dev_, rank_acc_f32, n, K, Eh, L);
        }

        // 2. Cold misses via double-buffered H2D staging
        if (!sync_miss_eids_.empty()) {
            std::vector<int> unique_eids;
            std::unordered_map<int, int> eid_to_local;
            for (int e : sync_miss_eids_) {
                if (eid_to_local.find(e) == eid_to_local.end()) {
                    eid_to_local[e] = static_cast<int>(unique_eids.size());
                    unique_eids.push_back(e);
                }
            }
            const int num_u = static_cast<int>(unique_eids.size());
            int bank = 0;
            for (int start = 0; start < num_u; start += cfg_.staging_slots) {
                const int cnt = std::min(cfg_.staging_slots, num_u - start);
                WaitPrefillBankCompute(bank);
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
                for (size_t i = 0; i < sync_miss_eids_.size(); ++i) {
                    auto it = local_slot.find(sync_miss_eids_[i]);
                    if (it != local_slot.end()) {
                        b_slots.push_back(it->second);
                        b_ranks.push_back(sync_miss_ranks_[i]);
                        b_toks.push_back(sync_miss_toks_[i]);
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
                bank_compute_ev_[bank] = ctx.queue().ext_oneapi_submit_barrier();
                bank_compute_pending_[bank] = true;
                bank ^= 1;
            }
        }
        return;
    }

    // ---------------------------------------------------------
    // Prefill (T > 4): bucket by expert, GPU gather/scatter,
    //                  true A/B double-buffered H2D staging.
    // ---------------------------------------------------------
    EnsureGroupedScratch(ctx, total_pairs);

    const int slot_begin = (moe_idx >= 0 && moe_idx < cfg_.num_moe_layers) ? layer_slot_begin_[static_cast<size_t>(moe_idx)] : 0;
    const int slot_end = (moe_idx >= 0 && moe_idx < cfg_.num_moe_layers) ? layer_slot_end_[static_cast<size_t>(moe_idx)] : 0;
    const int span = std::max(0, slot_end - slot_begin);

    std::vector<std::vector<std::pair<int, int>>> hit_buckets(static_cast<size_t>(span));
    std::unordered_map<int, std::vector<std::pair<int, int>>> miss_buckets;
    const size_t layer_off = static_cast<size_t>(moe_idx) * E;
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < K; ++r) {
            const int e = sync_ids_h_[static_cast<size_t>(t) * K + r];
            if (e < 0 || e >= E) continue;
            const int32_t slot = slot_table_[layer_off + static_cast<size_t>(e)];
            if (slot >= 0) {
                hit_buckets[static_cast<size_t>(slot - slot_begin)].emplace_back(t, r);
                ++stats_.cache_hits;
            } else {
                miss_buckets[e].emplace_back(t, r);
                ++stats_.cache_misses;
            }
        }
    }

    auto run_grouped_gpu = [&](const aurex::MoeMxfp4SlotDesc* descs_dev,
                               const std::vector<int32_t>& offsets,
                               const std::vector<int32_t>& row_toks,
                               const std::vector<int32_t>& row_ranks,
                               int num_experts_in_batch,
                               const sycl::event* dep_ev) {
        const int rows = static_cast<int>(row_toks.size());
        if (rows == 0) return;
        ctx.memcpy_h2d(grp_off_dev_, offsets.data(), offsets.size() * sizeof(int32_t));
        ctx.memcpy_h2d(grp_tok_dev_, row_toks.data(), row_toks.size() * sizeof(int32_t));
        ctx.memcpy_h2d(grp_rank_dev_, row_ranks.data(), row_ranks.size() * sizeof(int32_t));
        ops::mxfp4_gather_rows_bf16(ctx, latent_in_bf16, grp_tok_dev_, grp_a_dev_, rows, L);
        aurex::grouped_mxfp4_w1_clamped_relu2_bf16(
            ctx.aurex(), grp_a_dev_, descs_dev, grp_off_dev_, grp_h_dev_,
            num_experts_in_batch, rows, Eh, L, cfg_.clamp_scale, dep_ev);
        aurex::grouped_mxfp4_w2_f32(
            ctx.aurex(), grp_h_dev_, descs_dev, grp_off_dev_, grp_o_dev_,
            num_experts_in_batch, rows, L, Eh);
        ops::mxfp4_scatter_rank_f32(ctx, grp_o_dev_, grp_tok_dev_, grp_rank_dev_, rank_acc_f32, rows, K, L);
    };

    // 2. Cold experts: optionally split tiny cold buckets (<= prefill_cpu_max_rows)
    //    to AVX2 CPU in parallel with GPU resident + large-bucket double-buffered XMX GEMM.
    std::vector<int> cold_eids;
    std::vector<int> small_cpu_eids;
    const int cpu_max_rows = cpu_overlap_active_ ? std::max(0, cfg_.prefill_cpu_max_rows) : 0;
    if (!miss_buckets.empty()) {
        cold_eids.reserve(miss_buckets.size());
        for (const auto& [e, b] : miss_buckets) {
            if (cpu_max_rows > 0 && b.size() <= static_cast<size_t>(cpu_max_rows) && HostExpertPtr(moe_idx, e)) {
                small_cpu_eids.push_back(e);
            } else {
                cold_eids.push_back(e);
            }
        }
        std::sort(cold_eids.begin(), cold_eids.end());
        std::sort(small_cpu_eids.begin(), small_cpu_eids.end());
    }

    std::thread cpu_th;
    std::exception_ptr cpu_err;
    if (!small_cpu_eids.empty()) {
        prefill_lat_h_.resize(static_cast<size_t>(tokens) * L);
        ctx.memcpy_d2h(prefill_lat_h_.data(), latent_in_bf16, prefill_lat_h_.size() * sizeof(bf16));

        prefill_cpu_tasks_.clear();
        prefill_cpu_toks_.clear();
        prefill_cpu_ranks_.clear();
        for (int e : small_cpu_eids) {
            const uint8_t* base = HostExpertPtr(moe_idx, e);
            for (const auto& [tok, rk] : miss_buckets[e]) {
                ops::cpu::Mxfp4CpuTask task{};
                task.slot.w1_weight = reinterpret_cast<const uint32_t*>(base + geom_.w1_weight_offset);
                task.slot.w1_scales = base + geom_.w1_scales_offset;
                task.slot.w2_weight = reinterpret_cast<const uint32_t*>(base + geom_.w2_weight_offset);
                task.slot.w2_scales = base + geom_.w2_scales_offset;
                task.token = tok;
                prefill_cpu_tasks_.push_back(task);
                prefill_cpu_toks_.push_back(tok);
                prefill_cpu_ranks_.push_back(rk);
            }
        }
        const int cpu_rows = static_cast<int>(prefill_cpu_tasks_.size());
        prefill_cpu_out_h_.resize(static_cast<size_t>(cpu_rows) * L);
        stats_.cpu_cold_experts += static_cast<uint64_t>(cpu_rows);

        cpu_th = std::thread([this, cpu_rows, tokens, L, Eh, &cpu_err]() {
            try {
                if (ops::cpu::TilePoolPinningEnabled()) {
                    ops::cpu::PinCurrentThreadToCore(ops::cpu::CpuWorkerCore());
                }
                ops::cpu::mxfp4_cpu_expert_batch_forward(
                    prefill_cpu_tasks_.data(), cpu_rows,
                    prefill_lat_h_.data(), tokens,
                    prefill_cpu_out_h_.data(),
                    L, Eh, cfg_.clamp_scale,
                    cpu_pool_.get(),
                    cfg_.cpu_exact_f32);
            } catch (...) {
                cpu_err = std::current_exception();
            }
        });
    }

    struct ThreadJoinGuard {
        std::thread& t;
        ~ThreadJoinGuard() { if (t.joinable()) t.join(); }
    } join_guard{cpu_th};

    // 1. Resident experts (GPU-only, zero H2D)
    if (span > 0) {
        std::vector<int32_t> offsets(static_cast<size_t>(span + 1), 0);
        std::vector<int32_t> row_toks, row_ranks;
        for (int i = 0; i < span; ++i) {
            const auto& b = hit_buckets[static_cast<size_t>(i)];
            offsets[static_cast<size_t>(i)] = static_cast<int32_t>(row_toks.size());
            for (const auto& [tok, rk] : b) {
                row_toks.push_back(tok);
                row_ranks.push_back(rk);
            }
        }
        offsets[static_cast<size_t>(span)] = static_cast<int32_t>(row_toks.size());
        run_grouped_gpu(resident_descs_dev_ + slot_begin, offsets, row_toks, row_ranks, span, nullptr);
    }

    // 2b. Large cold-expert buckets with overlapped A/B double-buffered H2D staging
    if (!cold_eids.empty()) {
        const size_t n_batches = (cold_eids.size() + static_cast<size_t>(cfg_.staging_slots) - 1) /
                                 static_cast<size_t>(cfg_.staging_slots);
        struct BatchPlan {
            int cnt = 0;
            std::vector<int32_t> offsets;
            std::vector<int32_t> row_toks;
            std::vector<int32_t> row_ranks;
            sycl::event dma_ev{};
        };
        auto stage_batch = [&](size_t b_idx, BatchPlan& bp) {
            const int bank = static_cast<int>(b_idx & 1u);
            const size_t start = b_idx * static_cast<size_t>(cfg_.staging_slots);
            bp.cnt = static_cast<int>(std::min(static_cast<size_t>(cfg_.staging_slots), cold_eids.size() - start));
            bp.offsets.assign(static_cast<size_t>(bp.cnt + 1), 0);
            bp.row_toks.clear();
            bp.row_ranks.clear();
            WaitPrefillBankCompute(bank);
            for (int i = 0; i < bp.cnt; ++i) {
                const int e = cold_eids[start + static_cast<size_t>(i)];
                std::memcpy(pinned_host_[bank] + static_cast<size_t>(i) * geom_.slot_bytes,
                            HostExpertPtr(moe_idx, e), geom_.slot_bytes);
                bp.offsets[static_cast<size_t>(i)] = static_cast<int32_t>(bp.row_toks.size());
                for (const auto& [tok, rk] : miss_buckets[e]) {
                    bp.row_toks.push_back(tok);
                    bp.row_ranks.push_back(rk);
                }
            }
            bp.offsets[static_cast<size_t>(bp.cnt)] = static_cast<int32_t>(bp.row_toks.size());
            const size_t xfer_bytes = static_cast<size_t>(bp.cnt) * geom_.slot_bytes;
            stats_.cold_bytes_h2d += xfer_bytes;
            bp.dma_ev = copy_q_->memcpy(staging_dev_[bank], pinned_host_[bank], xfer_bytes);
        };

        BatchPlan bp_cur, bp_next;
        stage_batch(0, bp_cur);
        for (size_t b_idx = 0; b_idx < n_batches; ++b_idx) {
            const int bank = static_cast<int>(b_idx & 1u);
            run_grouped_gpu(staging_descs_dev_[bank], bp_cur.offsets, bp_cur.row_toks, bp_cur.row_ranks,
                            bp_cur.cnt, &bp_cur.dma_ev);
            bank_compute_ev_[bank] = ctx.queue().ext_oneapi_submit_barrier();
            bank_compute_pending_[bank] = true;
            if (b_idx + 1 < n_batches) {
                stage_batch(b_idx + 1, bp_next);
                std::swap(bp_cur, bp_next);
            }
        }
    }

    // 3. Join async CPU small-bucket cold experts and scatter into rank_acc_f32 (disjoint rows).
    if (cpu_th.joinable()) {
        cpu_th.join();
        if (cpu_err) std::rethrow_exception(cpu_err);
        const int cpu_rows = static_cast<int>(prefill_cpu_tasks_.size());
        ctx.memcpy_h2d(grp_o_dev_, prefill_cpu_out_h_.data(), static_cast<size_t>(cpu_rows) * L * sizeof(float));
        ctx.memcpy_h2d(grp_tok_dev_, prefill_cpu_toks_.data(), static_cast<size_t>(cpu_rows) * sizeof(int32_t));
        ctx.memcpy_h2d(grp_rank_dev_, prefill_cpu_ranks_.data(), static_cast<size_t>(cpu_rows) * sizeof(int32_t));
        ops::mxfp4_scatter_rank_f32(ctx, grp_o_dev_, grp_tok_dev_, grp_rank_dev_, rank_acc_f32, cpu_rows, K, L);
    }
}

} // namespace aila
