#include "MistralLarge5ExpertCache.hpp"
#include "base/ResourceConfig.hpp"
#include "base/LargePages.hpp"
#include "../ops/MistralLarge5Ops.hpp"
#include "base/Profiling.hpp"
#include "base/DxgiMemory.hpp"
#include "base/EnvUtils.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <stdexcept>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <unordered_map>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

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

inline void* platform_aligned_malloc(size_t size, size_t alignment) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    const size_t aligned_size = align_up(size, alignment);
    return std::aligned_alloc(alignment, aligned_size > 0 ? aligned_size : alignment);
#endif
}

inline void platform_aligned_free(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// Non-temporal AVX2 streaming copy into pinned H2D staging buffers:
// eliminates write-allocate RFO memory traffic and avoids polluting shared L3
// while CpuTilePool workers execute cpu_cold / cpu_w2 concurrently.
// Caller must invoke stream_copy_fence() before submitting GPU DMA.
inline void stream_copy_to_pinned(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
#if defined(__AVX2__)
    if (bytes >= 256 && ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0u)) {
        size_t i = 0;
        const size_t n128 = bytes & ~size_t(127);
        for (; i < n128; i += 128) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
        }
        for (; i + 32 <= bytes; i += 32) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

inline void stream_copy_fence() noexcept {
#if defined(__AVX2__)
    _mm_sfence();
#endif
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
    g.w1_slot_bytes = align_up(off, 4096);
    g.w2_weight_offset = off; off = align_up(off + g.w2_weight_bytes, 64);
    g.w2_scales_offset = off; off = align_up(off + g.w2_scales_bytes, 64);
    g.slot_bytes = align_up(off, 4096);
    g.w2_local_scales_offset = align_up(g.w2_weight_bytes, 64);
    g.w2_slot_bytes = align_up(g.w2_local_scales_offset + g.w2_scales_bytes, 4096);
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
        hit_eids_h_.clear();
        hit_ranks_h_.clear();
        hit_toks_h_.clear();
        hit_flat_h_.clear();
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
                    hit_eids_h_.push_back(e);
                    hit_ranks_h_.push_back(r);
                    hit_toks_h_.push_back(t);
                    hit_flat_h_.push_back(flat);
                    ++stats_.cache_hits;
                } else {
                    const uint8_t* w1_base = w1_host_ptrs_[layer_off + static_cast<size_t>(e)];
                    const uint8_t* w2_base = w2_host_ptrs_[layer_off + static_cast<size_t>(e)];
                    if (!w1_base || !w2_base) continue;
                    ops::cpu::Mxfp4CpuTask task{};
                    task.slot.w1_weight = reinterpret_cast<const uint32_t*>(w1_base + geom_.w1_weight_offset);
                    task.slot.w1_scales = w1_base + geom_.w1_scales_offset;
                    task.slot.w2_weight = reinterpret_cast<const uint32_t*>(w2_base);
                    task.slot.w2_scales = w2_base + geom_.w2_local_scales_offset;
                    task.slot.w2_col_major = true;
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

void MistralLarge5ExpertCache::WaitPrefillW1Idx(int slot) {
    if (slot < 0 || slot >= 2) return;
    if (grp_w1_idx_pending_[slot]) {
        try { grp_w1_idx_ev_[slot].wait(); } catch (...) {}
        grp_w1_idx_pending_[slot] = false;
        grp_w1_idx_ev_[slot] = sycl::event{};
    }
}

void MistralLarge5ExpertCache::WaitPrefillScatterBank(int bank) {
    if (bank < 0 || bank >= 2) return;
    if (prefill_scatter_pending_[bank]) {
        try { prefill_scatter_ev_[bank].wait(); } catch (...) {}
        prefill_scatter_pending_[bank] = false;
        prefill_scatter_ev_[bank] = sycl::event{};
    }
}

void MistralLarge5ExpertCache::StartPrefillWorker() {
    if (prefill_cpu_th_.joinable()) return;
    {
        std::lock_guard<std::mutex> lock(prefill_mu_);
        prefill_worker_stop_ = false;
        prefill_job_pending_ = false;
        prefill_job_done_ = true;
    }
    prefill_cpu_th_ = std::thread([this]() { PrefillWorkerLoop(); });
}

void MistralLarge5ExpertCache::StopPrefillWorker() noexcept {
    StopPrefillAsync();
    if (prefill_cpu_th_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(prefill_mu_);
            prefill_worker_stop_ = true;
            prefill_w2_has_work_ = false;
            prefill_w2_ready_ = true;
            prefill_cv_.notify_all();
        }
        prefill_cpu_th_.join();
    }
    prefill_worker_stop_ = false;
    prefill_job_pending_ = false;
    prefill_job_done_ = true;
}

void MistralLarge5ExpertCache::StopPrefillAsync() noexcept {
    if (prefill_async_active_) {
        std::unique_lock<std::mutex> lock(prefill_mu_);
        if (!prefill_w2_ready_) {
            prefill_w2_has_work_ = false;
            prefill_w2_ready_ = true;
            prefill_cv_.notify_all();
        }
        prefill_cv_.wait(lock, [&]() { return prefill_job_done_; });
    }
    prefill_async_active_ = false;
    prefill_route_ready_ = false;
    prefill_w2_ready_ = false;
    prefill_w2_has_work_ = false;
    prefill_route_ev_ = sycl::event{};
    prefill_lat_ev_ = sycl::event{};
    prefill_small_hit_w1_ev_ = sycl::event{};
}

void MistralLarge5ExpertCache::ResetPrefillProfile() noexcept {
    pf_layers_ = 0;
    pf_route_wait_ms_ = pf_gpu_w1_ms_ = pf_pcie_xmx_ms_ = pf_cpu_wait_ms_ = pf_cpu_w2_ms_ = 0.0;
    pf_cpu_cold_exec_ms_ = pf_small_w1_sync_ms_ = pf_large_w1_sync_ms_ = 0.0;
    pf_lh_pack_ms_ = pf_lh_dma_xmx_ms_ = pf_cold_pack_ms_ = pf_cold_dma_xmx_ms_ = 0.0;
    pf_cpu_cold_exp_ = pf_gpu_cold_exp_ = pf_cpu_w2_exp_ = pf_gpu_w2_exp_ = 0;
}

void MistralLarge5ExpertCache::LogPrefillProfile(const char* tag) const {
    if (!profile_enabled_ || pf_layers_ == 0) return;
    AILA_LOG_INFO("[ML5 PrefillProfile:%s] moe_layers=%llu route_wait=%.2fms gpu_w1=%.2fms pcie_xmx=%.2fms cpu_wait=%.2fms cpu_w2=%.2fms (cpu_cold=%llu gpu_cold=%llu cpu_w2=%llu gpu_w2=%llu hit=%.1f%%)",
                  tag,
                  static_cast<unsigned long long>(pf_layers_),
                  pf_route_wait_ms_,
                  pf_gpu_w1_ms_,
                  pf_pcie_xmx_ms_,
                  pf_cpu_wait_ms_,
                  pf_cpu_w2_ms_,
                  static_cast<unsigned long long>(pf_cpu_cold_exp_),
                  static_cast<unsigned long long>(pf_gpu_cold_exp_),
                  static_cast<unsigned long long>(pf_cpu_w2_exp_),
                  static_cast<unsigned long long>(pf_gpu_w2_exp_),
                  stats_.hit_rate() * 100.0);
    if (profile_level_ >= 2) {
        AILA_LOG_INFO("[ML5 PrefillMoEDetail:%s] small_w1_d2h=%.2fms large_w1=%.2fms lh_pack=%.2fms lh_dma_xmx=%.2fms cold_pack=%.2fms cold_dma_xmx=%.2fms cpu_cold_exec=%.2fms cpu_w2=%.2fms",
                      tag, pf_small_w1_sync_ms_, pf_large_w1_sync_ms_, pf_lh_pack_ms_,
                      pf_lh_dma_xmx_ms_, pf_cold_pack_ms_, pf_cold_dma_xmx_ms_,
                      pf_cpu_cold_exec_ms_, pf_cpu_w2_ms_);
    }
}

void MistralLarge5ExpertCache::Release() noexcept {
    StopPrefillWorker();
    StopCpuCoordinator();
    if (swap_in_flight_) {
        try { swap_d2h_ev_.wait(); } catch (...) {}
        swap_in_flight_ = false;
        pending_swaps_.clear();
    }
    if (hit_w1_pending_) {
        try { hit_w1_ev_.wait(); } catch (...) {}
        hit_w1_pending_ = false;
    }
    WaitPrefillBankCompute(0);
    WaitPrefillBankCompute(1);
    WaitPrefillW1Idx(0);
    WaitPrefillW1Idx(1);
    WaitPrefillScatterBank(0);
    WaitPrefillScatterBank(1);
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
        try { ctx_->aurex().sync_copy(); } catch (...) {}
    }
    prefill_ce_events_.reset();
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
            if (staging_w2_descs_dev_[b]) {
                ctx_->free_device(staging_w2_descs_dev_[b]);
                staging_w2_descs_dev_[b] = nullptr;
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
            staging_w2_descs_h_[b].clear();
        }
        if (pinned_ids_h_) { sycl::free(pinned_ids_h_, ctx_->queue()); pinned_ids_h_ = nullptr; }
        if (pinned_z_h_) { sycl::free(pinned_z_h_, ctx_->queue()); pinned_z_h_ = nullptr; }
        if (pinned_hit_h_) { sycl::free(pinned_hit_h_, ctx_->queue()); pinned_hit_h_ = nullptr; }
        if (pinned_disp_sel_h_) { sycl::free(pinned_disp_sel_h_, ctx_->queue()); pinned_disp_sel_h_ = nullptr; }
        if (pinned_disp_ranks_h_) { sycl::free(pinned_disp_ranks_h_, ctx_->queue()); pinned_disp_ranks_h_ = nullptr; }
        if (pinned_disp_toks_h_) { sycl::free(pinned_disp_toks_h_, ctx_->queue()); pinned_disp_toks_h_ = nullptr; }
        if (prefill_ids_pinned_) { sycl::free(prefill_ids_pinned_, ctx_->queue()); prefill_ids_pinned_ = nullptr; }
        if (prefill_lat_pinned_) { sycl::free(prefill_lat_pinned_, ctx_->queue()); prefill_lat_pinned_ = nullptr; }
        if (prefill_hit_h_pinned_) { sycl::free(prefill_hit_h_pinned_, ctx_->queue()); prefill_hit_h_pinned_ = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (prefill_cpu_out_pinned_[b]) { sycl::free(prefill_cpu_out_pinned_[b], ctx_->queue()); prefill_cpu_out_pinned_[b] = nullptr; }
            if (prefill_cpu_w2_out_pinned_[b]) { sycl::free(prefill_cpu_w2_out_pinned_[b], ctx_->queue()); prefill_cpu_w2_out_pinned_[b] = nullptr; }
            if (prefill_cpu_toks_pinned_[b]) { sycl::free(prefill_cpu_toks_pinned_[b], ctx_->queue()); prefill_cpu_toks_pinned_[b] = nullptr; }
            if (prefill_cpu_ranks_pinned_[b]) { sycl::free(prefill_cpu_ranks_pinned_[b], ctx_->queue()); prefill_cpu_ranks_pinned_[b] = nullptr; }
        }
        prefill_scatter_bank_ = 0;
        for (int b = 0; b < 2; ++b) {
            if (grp_off_pinned_[b]) { sycl::free(grp_off_pinned_[b], ctx_->queue()); grp_off_pinned_[b] = nullptr; }
            if (grp_tok_pinned_[b]) { sycl::free(grp_tok_pinned_[b], ctx_->queue()); grp_tok_pinned_[b] = nullptr; }
            if (grp_rank_pinned_[b]) { sycl::free(grp_rank_pinned_[b], ctx_->queue()); grp_rank_pinned_[b] = nullptr; }
            if (grp_w1_off_pinned_[b]) { sycl::free(grp_w1_off_pinned_[b], ctx_->queue()); grp_w1_off_pinned_[b] = nullptr; }
            if (grp_w1_tok_pinned_[b]) { sycl::free(grp_w1_tok_pinned_[b], ctx_->queue()); grp_w1_tok_pinned_[b] = nullptr; }
        }
        if (grp_active_descs_pinned_) { sycl::free(grp_active_descs_pinned_, ctx_->queue()); grp_active_descs_pinned_ = nullptr; }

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
        p = grp_active_descs_dev_; free_dev(p); grp_active_descs_dev_ = nullptr;
        prefill_pin_tok_cap_ = 0;
        prefill_pin_row_cap_ = 0;
    }
    copy_q_.reset();

    for (size_t i = 0; i < host_chunks_.size(); ++i) {
        uint8_t* hc = host_chunks_[i];
        if (!hc) continue;
        if (i < host_chunk_large_.size() && host_chunk_large_[i] && ctx_) {
            try { ctx_->free_host(hc); } catch (...) {}
        } else {
            platform_aligned_free(hc);
        }
    }
    host_chunks_.clear();
    host_chunk_large_.clear();
    w1_host_ptrs_.clear();
    w2_host_ptrs_.clear();
    staging_w2_slots_ = 0;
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

aurex::MoeMxfp4SlotDesc MistralLarge5ExpertCache::MakeW1Desc(uint8_t* w1_base) const noexcept {
    aurex::MoeMxfp4SlotDesc d{};
    d.w1_weight = reinterpret_cast<const uint32_t*>(w1_base + geom_.w1_weight_offset);
    d.w1_scales = w1_base + geom_.w1_scales_offset;
    return d;
}

aurex::MoeMxfp4SlotDesc MistralLarge5ExpertCache::MakeW2Desc(uint8_t* w2_base) const noexcept {
    aurex::MoeMxfp4SlotDesc d{};
    d.w2_weight = reinterpret_cast<const uint32_t*>(w2_base);
    d.w2_scales = w2_base + geom_.w2_local_scales_offset;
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

uint8_t* MistralLarge5ExpertCache::HostW1Ptr(int moe_idx, int expert_id) const noexcept {
    const size_t idx = static_cast<size_t>(moe_idx) * cfg_.num_experts_per_layer + expert_id;
    return (idx < w1_host_ptrs_.size()) ? w1_host_ptrs_[idx] : nullptr;
}

uint8_t* MistralLarge5ExpertCache::HostW2Ptr(int moe_idx, int expert_id) const noexcept {
    const size_t idx = static_cast<size_t>(moe_idx) * cfg_.num_experts_per_layer + expert_id;
    return (idx < w2_host_ptrs_.size()) ? w2_host_ptrs_[idx] : nullptr;
}

void MistralLarge5ExpertCache::ExchangeHostW1Owner(int moe_idx, int incoming_expert, int outgoing_expert) noexcept {
    const size_t base = static_cast<size_t>(moe_idx) * cfg_.num_experts_per_layer;
    const size_t in_idx = base + static_cast<size_t>(incoming_expert);
    const size_t out_idx = base + static_cast<size_t>(outgoing_expert);
    w1_host_ptrs_[out_idx] = w1_host_ptrs_[in_idx];
    w1_host_ptrs_[in_idx] = nullptr;
}

void MistralLarge5ExpertCache::PackHostExpertToRowMajor(
    uint8_t* dst_full_slot, const uint8_t* src_w1, const uint8_t* src_w2_col) const {
    std::memcpy(dst_full_slot + geom_.w1_weight_offset, src_w1 + geom_.w1_weight_offset, geom_.w1_weight_bytes);
    std::memcpy(dst_full_slot + geom_.w1_scales_offset, src_w1 + geom_.w1_scales_offset, geom_.w1_scales_bytes);
    ops::cpu::transpose_mxfp4_w2_col_to_row(
        src_w2_col, src_w2_col + geom_.w2_local_scales_offset,
        dst_full_slot + geom_.w2_weight_offset, dst_full_slot + geom_.w2_scales_offset,
        cfg_.latent_size, cfg_.intermediate_size);
}

void MistralLarge5ExpertCache::PackHostExpertToColMajorStaging(
    uint8_t* dst_full_slot, const uint8_t* src_w1, const uint8_t* src_w2_col) const {
    stream_copy_to_pinned(dst_full_slot + geom_.w1_weight_offset, src_w1 + geom_.w1_weight_offset, geom_.w1_weight_bytes);
    stream_copy_to_pinned(dst_full_slot + geom_.w1_scales_offset, src_w1 + geom_.w1_scales_offset, geom_.w1_scales_bytes);
    stream_copy_to_pinned(dst_full_slot + geom_.w2_weight_offset, src_w2_col, geom_.w2_weight_bytes);
    stream_copy_to_pinned(dst_full_slot + geom_.w2_scales_offset, src_w2_col + geom_.w2_local_scales_offset, geom_.w2_scales_bytes);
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

    // 1. Evenly assign initial GPU resident experts across MoE layers (contiguous slot span per layer).
    int assigned = 0;
    if (num_gpu_slots_ > 0) {
        const int base_per_layer = num_gpu_slots_ / cfg_.num_moe_layers;
        const int rem = num_gpu_slots_ % cfg_.num_moe_layers;
        std::vector<int> order(static_cast<size_t>(cfg_.num_experts_per_layer));
        for (int l = 0; l < cfg_.num_moe_layers; ++l) {
            for (int e = 0; e < cfg_.num_experts_per_layer; ++e) order[static_cast<size_t>(e)] = e;
            if (static_cast<size_t>(l) < cfg_.init_router_biases.size() &&
                cfg_.init_router_biases[static_cast<size_t>(l)].size() ==
                    static_cast<size_t>(cfg_.num_experts_per_layer)) {
                const auto& rb = cfg_.init_router_biases[static_cast<size_t>(l)];
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    const float ba = rb[static_cast<size_t>(a)];
                    const float bb = rb[static_cast<size_t>(b)];
                    if (ba != bb) return ba > bb;
                    return a < b;
                });
            }
            const int take = std::min(cfg_.num_experts_per_layer,
                                      base_per_layer + (l < rem ? 1 : 0));
            layer_slot_begin_[static_cast<size_t>(l)] = assigned;
            for (int i = 0; i < take; ++i) {
                const int e = order[static_cast<size_t>(i)];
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

    // 2. Allocate W1-only GPU resident pool in chunks of <= 128 slots (~204 MB each).
    constexpr int kGpuSlotsPerChunk = 128;
    gpu_slot_ptrs_.reserve(static_cast<size_t>(num_gpu_slots_));
    resident_descs_h_.reserve(static_cast<size_t>(num_gpu_slots_));
    int left = num_gpu_slots_;
    while (left > 0) {
        const int take = std::min(left, kGpuSlotsPerChunk);
        const size_t bytes = static_cast<size_t>(take) * geom_.w1_slot_bytes;
        auto* chunk = static_cast<uint8_t*>(ctx.alloc_device(bytes));
        if (!chunk) {
            Release();
            set_err(error_message, "MistralLarge5ExpertCache: failed to allocate GPU resident W1 chunk");
            return false;
        }
        gpu_chunks_.push_back(chunk);
        gpu_pool_bytes_ += bytes;
        for (int i = 0; i < take; ++i) {
            uint8_t* ptr = chunk + static_cast<size_t>(i) * geom_.w1_slot_bytes;
            gpu_slot_ptrs_.push_back(ptr);
            resident_descs_h_.push_back(MakeW1Desc(ptr));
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
    staging_w2_slots_ = std::max(1, std::min(
        static_cast<int>(bank_bytes / geom_.w2_slot_bytes),
        std::max(1, cfg_.num_experts_per_layer)));
    copy_q_ = std::make_unique<sycl::queue>(
        ctx.queue().get_context(), ctx.queue().get_device(),
        sycl::property_list{sycl::property::queue::in_order()});
    prefill_ce_events_ = std::make_unique<aurex::EventPool>(ctx.aurex(), 2, /*host_visible=*/true);
    for (int b = 0; b < 2; ++b) {
        staging_dev_[b] = static_cast<uint8_t*>(ctx.alloc_device(bank_bytes));
        pinned_host_[b] = static_cast<uint8_t*>(sycl::malloc_host(bank_bytes, ctx.queue()));
        staging_descs_dev_[b] = static_cast<aurex::MoeMxfp4SlotDesc*>(
            ctx.alloc_device(static_cast<size_t>(s_slots) * sizeof(aurex::MoeMxfp4SlotDesc)));
        staging_w2_descs_dev_[b] = static_cast<aurex::MoeMxfp4SlotDesc*>(
            ctx.alloc_device(static_cast<size_t>(staging_w2_slots_) * sizeof(aurex::MoeMxfp4SlotDesc)));
        pinned_cpu_out_h_[b] = static_cast<float*>(
            sycl::malloc_host(static_cast<size_t>(kMaxAsyncPairs) * cfg_.latent_size * sizeof(float), ctx.queue()));
        if (!staging_dev_[b] || !pinned_host_[b] || !staging_descs_dev_[b] ||
            !staging_w2_descs_dev_[b] || !pinned_cpu_out_h_[b]) {
            Release();
            set_err(error_message, "MistralLarge5ExpertCache: failed to allocate staging buffers");
            return false;
        }
        staging_vram_bytes_ += bank_bytes +
            (static_cast<size_t>(s_slots) + static_cast<size_t>(staging_w2_slots_)) * sizeof(aurex::MoeMxfp4SlotDesc);
        staging_descs_h_[b].resize(static_cast<size_t>(s_slots));
        for (int s = 0; s < s_slots; ++s) {
            staging_descs_h_[b][s] = MakeDesc(staging_dev_[b] + static_cast<size_t>(s) * geom_.slot_bytes);
        }
        ctx.memcpy_h2d(staging_descs_dev_[b], staging_descs_h_[b].data(),
                       staging_descs_h_[b].size() * sizeof(aurex::MoeMxfp4SlotDesc));
        staging_w2_descs_h_[b].resize(static_cast<size_t>(staging_w2_slots_));
        for (int s = 0; s < staging_w2_slots_; ++s) {
            staging_w2_descs_h_[b][s] = MakeW2Desc(staging_dev_[b] + static_cast<size_t>(s) * geom_.w2_slot_bytes);
        }
        ctx.memcpy_h2d(staging_w2_descs_dev_[b], staging_w2_descs_h_[b].data(),
                       staging_w2_descs_h_[b].size() * sizeof(aurex::MoeMxfp4SlotDesc));
    }

    const size_t disp_ring_elems = static_cast<size_t>(cfg_.num_moe_layers) * kMaxAsyncPairs;
    pinned_ids_h_ = static_cast<int32_t*>(sycl::malloc_host(kMaxAsyncPairs * sizeof(int32_t), ctx.queue()));
    pinned_z_h_ = static_cast<bf16*>(sycl::malloc_host(4ULL * cfg_.latent_size * sizeof(bf16), ctx.queue()));
    pinned_hit_h_ = static_cast<bf16*>(
        sycl::malloc_host(static_cast<size_t>(kMaxAsyncPairs) * cfg_.intermediate_size * sizeof(bf16), ctx.queue()));
    pinned_disp_sel_h_ = static_cast<int*>(sycl::malloc_host(disp_ring_elems * sizeof(int), ctx.queue()));
    pinned_disp_ranks_h_ = static_cast<int*>(sycl::malloc_host(disp_ring_elems * sizeof(int), ctx.queue()));
    pinned_disp_toks_h_ = static_cast<int*>(sycl::malloc_host(disp_ring_elems * sizeof(int), ctx.queue()));
    if (!pinned_ids_h_ || !pinned_z_h_ || !pinned_hit_h_ ||
        !pinned_disp_sel_h_ || !pinned_disp_ranks_h_ || !pinned_disp_toks_h_) {
        Release();
        set_err(error_message, "MistralLarge5ExpertCache: failed to allocate async pinned buffers");
        return false;
    }

    hit_slots_h_.reserve(kMaxAsyncPairs);
    hit_eids_h_.reserve(kMaxAsyncPairs);
    hit_ranks_h_.reserve(kMaxAsyncPairs);
    hit_toks_h_.reserve(kMaxAsyncPairs);
    hit_flat_h_.reserve(kMaxAsyncPairs);
    miss_flat_h_.reserve(kMaxAsyncPairs);
    miss_tasks_h_.reserve(kMaxAsyncPairs);
    async_w2_tasks_h_.reserve(kMaxAsyncPairs);
    cpu_tmp_out_h_.resize(static_cast<size_t>(kMaxAsyncPairs) * cfg_.latent_size);
    direct_tasks_h_.reserve(kMaxAsyncPairs);
    direct_w2_tasks_h_.reserve(kMaxAsyncPairs);
    direct_tmp_out_h_.resize(static_cast<size_t>(kMaxAsyncPairs) * cfg_.latent_size);

    // 4. Allocate Host RAM arena (2MB large pages preferred):
    //    - complementary W1 slots for host-only experts
    //    - full W2_col slots for ALL experts (never moved during decode swaps)
    w1_host_ptrs_.assign(static_cast<size_t>(total_experts_), nullptr);
    w2_host_ptrs_.assign(static_cast<size_t>(total_experts_), nullptr);
    bool try_large = cfg_.use_large_pages;
    bool large_warned = false;
    size_t large_chunks = 0;
    size_t pageable_chunks = 0;
    auto alloc_host_slots = [&](int count, size_t slot_sz, int per_chunk, std::vector<uint8_t*>& out_ptrs) -> bool {
        out_ptrs.clear();
        out_ptrs.reserve(static_cast<size_t>(count));
        int h_left = count;
        while (h_left > 0) {
            const int take = std::min(h_left, per_chunk);
            const size_t raw_bytes = static_cast<size_t>(take) * slot_sz;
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
                hc = static_cast<uint8_t*>(platform_aligned_malloc(raw_bytes, 64));
                if (!hc) return false;
                alloc_bytes = raw_bytes;
                is_large = false;
                ++pageable_chunks;
            }
            host_chunks_.push_back(hc);
            host_chunk_large_.push_back(is_large);
            host_arena_bytes_ += alloc_bytes;
            for (int i = 0; i < take; ++i) {
                out_ptrs.push_back(hc + static_cast<size_t>(i) * slot_sz);
            }
            h_left -= take;
        }
        return true;
    };
    const int num_host_w1 = total_experts_ - num_gpu_slots_;
    std::vector<uint8_t*> free_w1_slots, free_w2_slots;
    if (!alloc_host_slots(num_host_w1, geom_.w1_slot_bytes, 128, free_w1_slots) ||
        !alloc_host_slots(total_experts_, geom_.w2_slot_bytes, 128, free_w2_slots)) {
        Release();
        set_err(error_message, "MistralLarge5ExpertCache: Host RAM allocation failed");
        return false;
    }
    using_large_pages_ = (large_chunks > 0 && pageable_chunks == 0);
    AILA_LOG_INFO("[ML5 ExpertCache] Host Arena allocated: %.2f GiB (%zu large-page chunk(s), %zu pageable chunk(s); %d host W1 + %d full W2_col)",
                  host_arena_bytes_ / (1024.0 * 1024.0 * 1024.0), large_chunks, pageable_chunks,
                  num_host_w1, total_experts_);
    size_t w1_cursor = 0;
    for (int idx = 0; idx < total_experts_; ++idx) {
        if (slot_table_[idx] < 0) {
            w1_host_ptrs_[idx] = free_w1_slots[w1_cursor++];
        }
        w2_host_ptrs_[idx] = free_w2_slots[static_cast<size_t>(idx)];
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
        target_gpu_slots = std::min(total, static_cast<int>(budget / g.w1_slot_bytes));
        const double host_gb = (static_cast<double>(total - target_gpu_slots) * g.w1_slot_bytes +
                                static_cast<double>(total) * g.w2_slot_bytes) / (1024.0 * 1024.0 * 1024.0);
        AILA_LOG_INFO("[ML5 ExpertCache] W1-only GPU: avail=%.1fMB reserve=%dMB staging=%.1fMB w1_slot=%.2fMB -> gpu_slots=%d/%d (%.2fGB GPU, %.2fGB Host)",
                      avail / (1024.0 * 1024.0), cfg_.vram_reserve_mb,
                      (2.0 * cfg_.staging_slots * g.slot_bytes) / (1024.0 * 1024.0),
                      g.w1_slot_bytes / (1024.0 * 1024.0),
                      target_gpu_slots, total,
                      (target_gpu_slots * g.w1_slot_bytes) / (1024.0 * 1024.0 * 1024.0),
                      host_gb);
    }

    if (!AllocatePools(ctx, target_gpu_slots, error_message)) {
        return false;
    }

    const bool do_prefetch = aila::env::read_flag("AILA_ML5_HOST_ARENA_PREFETCH", true);
    const int fill_threads = aila::config::ResolveArenaFillThreads(4, "AILA_ML5_ARENA_FILL_THREADS");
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

        // 1. Validate E8M0 scales, transpose ALL W2 to col-major Host Arena, and fill host-only W1 slots.
        auto fill_host_range = [&](int begin, int end) {
            for (int e = begin; e < end; ++e) {
                const uint8_t* w1s_src = lv.w1_s.ptr + static_cast<size_t>(e) * geom_.w1_scales_bytes;
                const uint8_t* w2s_src = lv.w2_s.ptr + static_cast<size_t>(e) * geom_.w2_scales_bytes;
                if (!ValidateNoE8m0NaN(w1s_src, geom_.w1_scales_bytes) ||
                    !ValidateNoE8m0NaN(w2s_src, geom_.w2_scales_bytes)) {
                    nan_ok.store(false, std::memory_order_relaxed);
                }
                const size_t flat = static_cast<size_t>(l) * E + e;
                uint8_t* w2_dst = w2_host_ptrs_[flat];
                ops::cpu::transpose_mxfp4_w2_row_to_col(
                    lv.w2_w.ptr + static_cast<size_t>(e) * geom_.w2_weight_bytes,
                    w2s_src,
                    w2_dst,
                    w2_dst + geom_.w2_local_scales_offset,
                    cfg_.latent_size, cfg_.intermediate_size);
                if (slot_table_[flat] < 0) {
                    uint8_t* w1_dst = w1_host_ptrs_[flat];
                    std::memcpy(w1_dst + geom_.w1_weight_offset,
                                lv.w1_w.ptr + static_cast<size_t>(e) * geom_.w1_weight_bytes,
                                geom_.w1_weight_bytes);
                    std::memcpy(w1_dst + geom_.w1_scales_offset, w1s_src, geom_.w1_scales_bytes);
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

        // 2. Pack GPU-resident W1-only slots through pinned_host_[0] in batches.
        const int gpu_batch_cap = std::max(1, static_cast<int>(
            (static_cast<size_t>(cfg_.staging_slots) * geom_.slot_bytes) / geom_.w1_slot_bytes));
        int gpu_staged = 0;
        std::vector<uint8_t*> gpu_dsts;
        gpu_dsts.reserve(static_cast<size_t>(gpu_batch_cap));
        auto flush_gpu_batch = [&]() {
            if (gpu_staged == 0) return;
            for (int i = 0; i < gpu_staged; ++i) {
                copy_q_->memcpy(gpu_dsts[i],
                                pinned_host_[0] + static_cast<size_t>(i) * geom_.w1_slot_bytes,
                                geom_.w1_slot_bytes);
            }
            copy_q_->wait();
            gpu_staged = 0;
            gpu_dsts.clear();
        };
        for (int e = 0; e < E; ++e) {
            const size_t flat = static_cast<size_t>(l) * E + e;
            const int32_t gpu_slot = slot_table_[flat];
            if (gpu_slot >= 0) {
                uint8_t* dst = pinned_host_[0] + static_cast<size_t>(gpu_staged) * geom_.w1_slot_bytes;
                std::memcpy(dst + geom_.w1_weight_offset,
                            lv.w1_w.ptr + static_cast<size_t>(e) * geom_.w1_weight_bytes,
                            geom_.w1_weight_bytes);
                std::memcpy(dst + geom_.w1_scales_offset,
                            lv.w1_s.ptr + static_cast<size_t>(e) * geom_.w1_scales_bytes,
                            geom_.w1_scales_bytes);
                gpu_dsts.push_back(gpu_slot_ptrs_[gpu_slot]);
                ++gpu_staged;
                if (gpu_staged == gpu_batch_cap) flush_gpu_batch();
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
    // W2 is always stored column-major in the Host Arena.
    uint8_t* w2_dst = w2_host_ptrs_[flat];
    ops::cpu::transpose_mxfp4_w2_row_to_col(
        reinterpret_cast<const uint8_t*>(w2_w), w2_s,
        w2_dst, w2_dst + geom_.w2_local_scales_offset,
        cfg_.latent_size, cfg_.intermediate_size);
    const int32_t gpu_slot = slot_table_[flat];
    if (gpu_slot >= 0) {
        std::memcpy(pinned_host_[0] + geom_.w1_weight_offset, w1_w, geom_.w1_weight_bytes);
        std::memcpy(pinned_host_[0] + geom_.w1_scales_offset, w1_s, geom_.w1_scales_bytes);
        copy_q_->memcpy(gpu_slot_ptrs_[gpu_slot], pinned_host_[0], geom_.w1_slot_bytes).wait();
    } else {
        uint8_t* w1_dst = w1_host_ptrs_[flat];
        std::memcpy(w1_dst + geom_.w1_weight_offset, w1_w, geom_.w1_weight_bytes);
        std::memcpy(w1_dst + geom_.w1_scales_offset, w1_s, geom_.w1_scales_bytes);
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
    if (max_rows <= grp_cap_ && grp_active_descs_dev_ != nullptr &&
        grp_off_pinned_[0] != nullptr && grp_w1_off_pinned_[0] != nullptr) return;
    WaitPrefillBankCompute(0);
    WaitPrefillBankCompute(1);
    WaitPrefillW1Idx(0);
    WaitPrefillW1Idx(1);
    ctx.synchronize();
    if (grp_a_dev_) ctx.free_device(grp_a_dev_);
    if (grp_h_dev_) ctx.free_device(grp_h_dev_);
    if (grp_o_dev_) ctx.free_device(grp_o_dev_);
    if (grp_off_dev_) ctx.free_device(grp_off_dev_);
    if (grp_tok_dev_) ctx.free_device(grp_tok_dev_);
    if (grp_rank_dev_) ctx.free_device(grp_rank_dev_);
    for (int b = 0; b < 2; ++b) {
        if (grp_off_pinned_[b]) { sycl::free(grp_off_pinned_[b], ctx.queue()); grp_off_pinned_[b] = nullptr; }
        if (grp_tok_pinned_[b]) { sycl::free(grp_tok_pinned_[b], ctx.queue()); grp_tok_pinned_[b] = nullptr; }
        if (grp_rank_pinned_[b]) { sycl::free(grp_rank_pinned_[b], ctx.queue()); grp_rank_pinned_[b] = nullptr; }
        if (grp_w1_off_pinned_[b]) { sycl::free(grp_w1_off_pinned_[b], ctx.queue()); grp_w1_off_pinned_[b] = nullptr; }
        if (grp_w1_tok_pinned_[b]) { sycl::free(grp_w1_tok_pinned_[b], ctx.queue()); grp_w1_tok_pinned_[b] = nullptr; }
    }
    if (!grp_active_descs_dev_) {
        const size_t desc_bytes = static_cast<size_t>(std::max(1, cfg_.num_experts_per_layer)) *
                                  sizeof(aurex::MoeMxfp4SlotDesc);
        grp_active_descs_dev_ = static_cast<aurex::MoeMxfp4SlotDesc*>(ctx.alloc_device(desc_bytes));
        grp_active_descs_pinned_ = static_cast<aurex::MoeMxfp4SlotDesc*>(
            sycl::malloc_host(desc_bytes, ctx.queue()));
        if (!grp_active_descs_dev_ || !grp_active_descs_pinned_) {
            throw std::runtime_error("MistralLarge5ExpertCache: failed to allocate active descriptor buffers");
        }
    }
    grp_cap_ = std::max({max_rows, grp_cap_, 256});
    const size_t off_bytes = static_cast<size_t>(cfg_.num_experts_per_layer + 1) * sizeof(int32_t);
    const size_t idx_bytes = static_cast<size_t>(grp_cap_) * sizeof(int32_t);
    grp_a_dev_ = static_cast<bf16*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * cfg_.latent_size * sizeof(bf16)));
    grp_h_dev_ = static_cast<bf16*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * cfg_.intermediate_size * sizeof(bf16)));
    grp_o_dev_ = static_cast<float*>(ctx.alloc_device(static_cast<size_t>(grp_cap_) * cfg_.latent_size * sizeof(float)));
    grp_off_dev_ = static_cast<int32_t*>(ctx.alloc_device(off_bytes));
    grp_tok_dev_ = static_cast<int32_t*>(ctx.alloc_device(idx_bytes));
    grp_rank_dev_ = static_cast<int32_t*>(ctx.alloc_device(idx_bytes));
    for (int b = 0; b < 2; ++b) {
        grp_off_pinned_[b] = static_cast<int32_t*>(sycl::malloc_host(off_bytes, ctx.queue()));
        grp_tok_pinned_[b] = static_cast<int32_t*>(sycl::malloc_host(idx_bytes, ctx.queue()));
        grp_rank_pinned_[b] = static_cast<int32_t*>(sycl::malloc_host(idx_bytes, ctx.queue()));
        grp_w1_off_pinned_[b] = static_cast<int32_t*>(sycl::malloc_host(off_bytes, ctx.queue()));
        grp_w1_tok_pinned_[b] = static_cast<int32_t*>(sycl::malloc_host(idx_bytes, ctx.queue()));
        if (!grp_off_pinned_[b] || !grp_tok_pinned_[b] || !grp_rank_pinned_[b] ||
            !grp_w1_off_pinned_[b] || !grp_w1_tok_pinned_[b]) {
            throw std::runtime_error("MistralLarge5ExpertCache: failed to allocate pinned grouped index buffers");
        }
    }
}

void MistralLarge5ExpertCache::EnsurePrefillPinned(Context& ctx, int max_tokens, int max_rows) {
    if (max_tokens <= prefill_pin_tok_cap_ && max_rows <= prefill_pin_row_cap_) return;
    StopPrefillAsync();
    WaitPrefillScatterBank(0);
    WaitPrefillScatterBank(1);
    ctx.synchronize();
    auto& q = ctx.queue();
    if (max_tokens > prefill_pin_tok_cap_) {
        if (prefill_lat_pinned_) sycl::free(prefill_lat_pinned_, q);
        prefill_pin_tok_cap_ = std::max(max_tokens, 64);
        prefill_lat_pinned_ = static_cast<bf16*>(
            sycl::malloc_host(static_cast<size_t>(prefill_pin_tok_cap_) * cfg_.latent_size * sizeof(bf16), q));
        if (!prefill_lat_pinned_) {
            throw std::runtime_error("MistralLarge5ExpertCache: failed to allocate prefill_lat_pinned_");
        }
    }
    if (max_rows > prefill_pin_row_cap_) {
        if (prefill_ids_pinned_) sycl::free(prefill_ids_pinned_, q);
        if (prefill_hit_h_pinned_) sycl::free(prefill_hit_h_pinned_, q);
        for (int b = 0; b < 2; ++b) {
            if (prefill_cpu_out_pinned_[b]) sycl::free(prefill_cpu_out_pinned_[b], q);
            if (prefill_cpu_w2_out_pinned_[b]) sycl::free(prefill_cpu_w2_out_pinned_[b], q);
            if (prefill_cpu_toks_pinned_[b]) sycl::free(prefill_cpu_toks_pinned_[b], q);
            if (prefill_cpu_ranks_pinned_[b]) sycl::free(prefill_cpu_ranks_pinned_[b], q);
        }
        prefill_pin_row_cap_ = std::max(max_rows, 256);
        const size_t rc = static_cast<size_t>(prefill_pin_row_cap_);
        prefill_ids_pinned_ = static_cast<int32_t*>(sycl::malloc_host(rc * sizeof(int32_t), q));
        prefill_hit_h_pinned_ = static_cast<bf16*>(sycl::malloc_host(rc * cfg_.intermediate_size * sizeof(bf16), q));
        for (int b = 0; b < 2; ++b) {
            prefill_cpu_out_pinned_[b] = static_cast<float*>(sycl::malloc_host(rc * cfg_.latent_size * sizeof(float), q));
            prefill_cpu_w2_out_pinned_[b] = static_cast<float*>(sycl::malloc_host(rc * cfg_.latent_size * sizeof(float), q));
            prefill_cpu_toks_pinned_[b] = static_cast<int32_t*>(sycl::malloc_host(rc * sizeof(int32_t), q));
            prefill_cpu_ranks_pinned_[b] = static_cast<int32_t*>(sycl::malloc_host(rc * sizeof(int32_t), q));
            if (!prefill_cpu_out_pinned_[b] || !prefill_cpu_w2_out_pinned_[b] ||
                !prefill_cpu_toks_pinned_[b] || !prefill_cpu_ranks_pinned_[b]) {
                throw std::runtime_error("MistralLarge5ExpertCache: failed to allocate prefill scatter pinned banks");
            }
        }
        if (!prefill_ids_pinned_ || !prefill_hit_h_pinned_) {
            throw std::runtime_error("MistralLarge5ExpertCache: failed to allocate prefill pinned buffers");
        }
    }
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
    WaitPrefillScatterBank(0);
    WaitPrefillScatterBank(1);

    auto plans = PlanSwaps(max_per_layer, max_total);
    if (plans.empty()) return;

    const size_t count = std::min(plans.size(), static_cast<size_t>(cfg_.staging_slots));
    pending_swaps_.assign(plans.begin(), plans.begin() + static_cast<std::ptrdiff_t>(count));

    for (size_t i = 0; i < count; ++i) {
        const auto& p = pending_swaps_[i];
        const uint8_t* cand_w1 = HostW1Ptr(p.moe_idx, p.candidate_expert);
        if (!cand_w1) {
            throw std::logic_error("MistralLarge5ExpertCache::BeginSwapsAsync: candidate W1 missing from host arena");
        }
        std::memcpy(pinned_host_[0] + i * geom_.w1_slot_bytes, cand_w1, geom_.w1_slot_bytes);
    }

    for (size_t i = 0; i < count; ++i) {
        const auto& p = pending_swaps_[i];
        uint8_t* gpu_slot = gpu_slot_ptrs_[static_cast<size_t>(p.victim_slot)];
        uint8_t* stage_dev = staging_dev_[0] + i * geom_.w1_slot_bytes;
        uint8_t* stage_h_in = pinned_host_[0] + i * geom_.w1_slot_bytes;
        uint8_t* stage_h_out = pinned_host_[1] + i * geom_.w1_slot_bytes;
        // 1. Preserve GPU victim W1 payload in staging_dev_[0] (zero W2 movement/transpose!)
        if (i == 0 && compute_dep != nullptr) {
            copy_q_->memcpy(stage_dev, gpu_slot, geom_.w1_slot_bytes, *compute_dep);
        } else {
            copy_q_->memcpy(stage_dev, gpu_slot, geom_.w1_slot_bytes);
        }
        // 2. Upload candidate W1 from pinned_host_[0] to GPU slot
        copy_q_->memcpy(gpu_slot, stage_h_in, geom_.w1_slot_bytes);
        // 3. Download preserved victim W1 payload into pinned_host_[1]
        swap_d2h_ev_ = copy_q_->memcpy(stage_h_out, stage_dev, geom_.w1_slot_bytes);
    }
    swap_in_flight_ = true;
}

void MistralLarge5ExpertCache::CompletePendingSwaps() {
    if (!swap_in_flight_) return;
    swap_d2h_ev_.wait();
    const int E = cfg_.num_experts_per_layer;
    const size_t n_sw = pending_swaps_.size();
    for (size_t i = 0; i < n_sw; ++i) {
        const auto& p = pending_swaps_[i];
        uint8_t* cand_host = HostW1Ptr(p.moe_idx, p.candidate_expert);
        std::memcpy(cand_host, pinned_host_[1] + i * geom_.w1_slot_bytes, geom_.w1_slot_bytes);
        ExchangeHostW1Owner(p.moe_idx, p.candidate_expert, p.victim_expert);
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
        const uint8_t* w1_base = w1_host_ptrs_[layer_off + static_cast<size_t>(e)];
        const uint8_t* w2_base = w2_host_ptrs_[layer_off + static_cast<size_t>(e)];
        if (!w1_base || !w2_base) continue;
        ops::cpu::Mxfp4CpuTask task{};
        task.slot.w1_weight = reinterpret_cast<const uint32_t*>(w1_base + geom_.w1_weight_offset);
        task.slot.w1_scales = w1_base + geom_.w1_scales_offset;
        task.slot.w2_weight = reinterpret_cast<const uint32_t*>(w2_base);
        task.slot.w2_scales = w2_base + geom_.w2_local_scales_offset;
        task.slot.w2_col_major = true;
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
        if (!w1_host_ptrs_[layer_off + static_cast<size_t>(e)] ||
            !w2_host_ptrs_[layer_off + static_cast<size_t>(e)]) continue;
        std::memcpy(out_rank_host + static_cast<size_t>(rk) * L,
                    direct_tmp_out_h_.data() + static_cast<size_t>(out_idx++) * L,
                    static_cast<size_t>(L) * sizeof(float));
    }
    return mask;
}

uint64_t MistralLarge5ExpertCache::RunCpuW2ColDirect(
    int moe_idx,
    const bf16* h_rank_host,
    const int32_t* hit_eids,
    const int32_t* hit_ranks,
    int hit_count,
    int top_k,
    float* out_rank_host) {
    if (hit_count <= 0 || !h_rank_host || !hit_eids || !hit_ranks || !out_rank_host) {
        return 0ULL;
    }
    const int E = cfg_.num_experts_per_layer;
    const int L = cfg_.latent_size;
    const int Eh = cfg_.intermediate_size;
    const size_t layer_off = static_cast<size_t>(moe_idx) * static_cast<size_t>(E);

    direct_w2_tasks_h_.clear();
    uint64_t mask = 0ULL;
    for (int i = 0; i < hit_count; ++i) {
        const int e = hit_eids[i];
        const int rk = hit_ranks[i];
        if (e < 0 || e >= E || rk < 0 || rk >= top_k || rk >= 64) continue;
        const uint8_t* w2_base = w2_host_ptrs_[layer_off + static_cast<size_t>(e)];
        if (!w2_base) continue;
        ops::cpu::Mxfp4CpuW2OnlyTask task{};
        task.w2_weight = reinterpret_cast<const uint32_t*>(w2_base);
        task.w2_scales = w2_base + geom_.w2_local_scales_offset;
        task.h_bf16 = h_rank_host + static_cast<size_t>(rk) * Eh;
        task.out_ptr = out_rank_host + static_cast<size_t>(rk) * L;
        direct_w2_tasks_h_.push_back(task);
        mask |= (1ULL << rk);
    }
    const int valid_n = static_cast<int>(direct_w2_tasks_h_.size());
    if (valid_n <= 0) return 0ULL;

    ops::cpu::mxfp4_cpu_w2_col_batch_forward(
        direct_w2_tasks_h_.data(), valid_n, nullptr, L, Eh, cpu_pool_.get());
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
    WaitPrefillScatterBank(0);
    WaitPrefillScatterBank(1);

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
    float* /*rank_acc_f32*/) {
    {
        std::unique_lock<std::mutex> lock(coord_mutex_);
        coord_cv_.wait(lock, [&]() { return route_parsed_; });
    }
    const int n = static_cast<int>(hit_slots_h_.size());
    if (n <= 0) {
        hit_w1_pending_ = false;
        return;
    }

    const size_t ring_off = static_cast<size_t>(moe_idx) * kMaxAsyncPairs;
    int* h_sel = pinned_disp_sel_h_ + ring_off;
    int* h_toks = pinned_disp_toks_h_ + ring_off;
    std::memcpy(h_sel, hit_slots_h_.data(), static_cast<size_t>(n) * sizeof(int));
    std::memcpy(h_toks, hit_toks_h_.data(), static_cast<size_t>(n) * sizeof(int));

    ctx.queue().memcpy(disp_sel_dev_, h_sel, static_cast<size_t>(n) * sizeof(int));
    ctx.queue().memcpy(disp_toks_dev_, h_toks, static_cast<size_t>(n) * sizeof(int));
    aurex::moe_mxfp4_w1_clamped_relu2_bf16(
        ctx.aurex(), resident_descs_dev_, disp_sel_dev_, disp_toks_dev_,
        latent_in_bf16, disp_h_dev_, n, cfg_.latent_size, cfg_.intermediate_size, cfg_.clamp_scale);
    hit_w1_ev_ = ctx.queue().memcpy(
        pinned_hit_h_, disp_h_dev_, static_cast<size_t>(n) * cfg_.intermediate_size * sizeof(bf16));
    hit_w1_pending_ = true;
}

uint64_t MistralLarge5ExpertCache::JoinDecodeCpuCold(const float** out_cpu_host_ptr) {
    uint64_t mask = 0ULL;
    int bank = active_out_bank_;
    int moe_idx = job_moe_idx_;
    if (job_in_flight_) {
        std::unique_lock<std::mutex> lock(coord_mutex_);
        coord_cv_.wait(lock, [&]() { return job_done_; });
        mask = cpu_rank_mask_;
        bank = job_bank_;
        moe_idx = job_moe_idx_;
        job_in_flight_ = false;
    }
    if (hit_w1_pending_) {
        hit_w1_ev_.wait();
        hit_w1_pending_ = false;
        if (cpu_out_reader_pending_[bank]) {
            try { cpu_out_reader_ev_[bank].wait(); } catch (...) {}
            cpu_out_reader_pending_[bank] = false;
        }
        const int n = static_cast<int>(hit_eids_h_.size());
        const int L = cfg_.latent_size;
        const int Eh = cfg_.intermediate_size;
        const size_t layer_off = static_cast<size_t>(moe_idx) * cfg_.num_experts_per_layer;
        float* dst_bank = pinned_cpu_out_h_[bank];
        async_w2_tasks_h_.clear();
        for (int i = 0; i < n; ++i) {
            const int e = hit_eids_h_[static_cast<size_t>(i)];
            const int flat = hit_flat_h_[static_cast<size_t>(i)];
            const uint8_t* w2_base = w2_host_ptrs_[layer_off + static_cast<size_t>(e)];
            if (!w2_base || flat < 0 || flat >= kMaxAsyncPairs) continue;
            ops::cpu::Mxfp4CpuW2OnlyTask task{};
            task.w2_weight = reinterpret_cast<const uint32_t*>(w2_base);
            task.w2_scales = w2_base + geom_.w2_local_scales_offset;
            task.h_bf16 = pinned_hit_h_ + static_cast<size_t>(i) * Eh;
            task.out_ptr = dst_bank + static_cast<size_t>(flat) * L;
            async_w2_tasks_h_.push_back(task);
            if (flat < 64) mask |= (1ULL << flat);
        }
        if (!async_w2_tasks_h_.empty()) {
            ops::cpu::mxfp4_cpu_w2_col_batch_forward(
                async_w2_tasks_h_.data(), static_cast<int>(async_w2_tasks_h_.size()),
                nullptr, L, Eh, cpu_pool_.get());
        }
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
        sync_hit_slots_.clear(); sync_hit_eids_.clear(); sync_hit_ranks_.clear(); sync_hit_toks_.clear();
        sync_miss_eids_.clear(); sync_miss_ranks_.clear(); sync_miss_toks_.clear();
        const size_t layer_off = static_cast<size_t>(moe_idx) * E;
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < K; ++r) {
                const int e = sync_ids_h_[static_cast<size_t>(t) * K + r];
                if (e < 0 || e >= E) continue;
                const int32_t slot = slot_table_[layer_off + static_cast<size_t>(e)];
                if (slot >= 0) {
                    sync_hit_slots_.push_back(slot);
                    sync_hit_eids_.push_back(e);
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

        // 1. Resident W1 hits on GPU -> D2H h -> sparse W2_col on CPU -> H2D rank_acc_f32
        if (!sync_hit_slots_.empty()) {
            const int n = static_cast<int>(sync_hit_slots_.size());
            ctx.memcpy_h2d(disp_sel_dev_, sync_hit_slots_.data(), static_cast<size_t>(n) * sizeof(int));
            ctx.memcpy_h2d(disp_toks_dev_, sync_hit_toks_.data(), static_cast<size_t>(n) * sizeof(int));
            aurex::moe_mxfp4_w1_clamped_relu2_bf16(
                ctx.aurex(), resident_descs_dev_, disp_sel_dev_, disp_toks_dev_,
                latent_in_bf16, disp_h_dev_, n, L, Eh, cfg_.clamp_scale);
            const size_t h_elems = static_cast<size_t>(n) * Eh;
            prefill_hit_h_h_.resize(h_elems);
            ctx.memcpy_d2h(prefill_hit_h_h_.data(), disp_h_dev_, h_elems * sizeof(bf16));

            direct_w2_tasks_h_.clear();
            direct_tmp_out_h_.resize(static_cast<size_t>(n) * L);
            for (int i = 0; i < n; ++i) {
                const uint8_t* w2_base = w2_host_ptrs_[layer_off + static_cast<size_t>(sync_hit_eids_[static_cast<size_t>(i)])];
                ops::cpu::Mxfp4CpuW2OnlyTask task{};
                task.w2_weight = reinterpret_cast<const uint32_t*>(w2_base);
                task.w2_scales = w2_base + geom_.w2_local_scales_offset;
                task.h_bf16 = prefill_hit_h_h_.data() + static_cast<size_t>(i) * Eh;
                task.out_ptr = direct_tmp_out_h_.data() + static_cast<size_t>(i) * L;
                direct_w2_tasks_h_.push_back(task);
            }
            ops::cpu::mxfp4_cpu_w2_col_batch_forward(
                direct_w2_tasks_h_.data(), n, nullptr, L, Eh, cpu_pool_.get());
            for (int i = 0; i < n; ++i) {
                const size_t dst_off = (static_cast<size_t>(sync_hit_toks_[static_cast<size_t>(i)]) * K +
                                        sync_hit_ranks_[static_cast<size_t>(i)]) * L;
                ctx.memcpy_h2d(rank_acc_f32 + dst_off,
                               direct_tmp_out_h_.data() + static_cast<size_t>(i) * L,
                               static_cast<size_t>(L) * sizeof(float));
            }
        }

        // 2. Cold misses via double-buffered H2D staging (full row-major W1+W2)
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
                    PackHostExpertToRowMajor(
                        pinned_host_[bank] + static_cast<size_t>(i) * geom_.slot_bytes,
                        HostW1Ptr(moe_idx, e), HostW2Ptr(moe_idx, e));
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
    // Prefill (T > 4): zero-transpose W2_col + compact resident
    //   descriptors + pinned staging + multi-row CPU reuse.
    // ---------------------------------------------------------
    BeginPrefillLayerAsync(ctx, moe_idx, latent_in_bf16, topk_ids_dev, tokens);
    FinishPrefillImpl(ctx, moe_idx, latent_in_bf16, rank_acc_f32, tokens, /*from_async=*/true);
}

void MistralLarge5ExpertCache::PrefillWorkerLoop() {
    if (ops::cpu::TilePoolPinningEnabled()) {
        ops::cpu::PinCurrentThreadToCore(ops::cpu::CpuWorkerCore());
    }
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(prefill_mu_);
            prefill_cv_.wait(lock, [&]() { return prefill_worker_stop_ || prefill_job_pending_; });
            if (prefill_worker_stop_ && !prefill_job_pending_) break;
            prefill_job_pending_ = false;
        }
        RunPrefillAsyncBucketAndCpu();
        {
            std::lock_guard<std::mutex> lock(prefill_mu_);
            prefill_route_ready_ = true;
            prefill_job_done_ = true;
            prefill_cv_.notify_all();
        }
    }
}

void MistralLarge5ExpertCache::RunPrefillAsyncBucketAndCpu() {
    try {
        // 1. Wait only for non-blocking topk_ids D2H so GPU FinishPrefillLayer can proceed immediately.
        prefill_route_ev_.wait();

        const int moe_idx = prefill_async_moe_idx_;
        const int tokens = prefill_async_tokens_;
        const int K = cfg_.top_k;
        const int E = cfg_.num_experts_per_layer;
        const int L = cfg_.latent_size;
        const int Eh = cfg_.intermediate_size;
        const int total_pairs = tokens * K;

        stats_.route_queries += static_cast<uint64_t>(total_pairs);
        ObserveRouting(moe_idx, prefill_ids_pinned_, total_pairs, 0.25f);

        const int slot_begin = (moe_idx >= 0 && moe_idx < cfg_.num_moe_layers)
            ? layer_slot_begin_[static_cast<size_t>(moe_idx)] : 0;
        const int slot_end = (moe_idx >= 0 && moe_idx < cfg_.num_moe_layers)
            ? layer_slot_end_[static_cast<size_t>(moe_idx)] : 0;
        const int span = std::max(0, slot_end - slot_begin);

        if (prefill_hit_buckets_.size() < static_cast<size_t>(span)) {
            prefill_hit_buckets_.resize(static_cast<size_t>(span));
        }
        for (int i = 0; i < span; ++i) prefill_hit_buckets_[static_cast<size_t>(i)].clear();
        if (prefill_miss_buckets_.size() < static_cast<size_t>(E)) {
            prefill_miss_buckets_.resize(static_cast<size_t>(E));
        }
        for (int e : prefill_touched_miss_eids_) prefill_miss_buckets_[static_cast<size_t>(e)].clear();
        prefill_touched_miss_eids_.clear();

        const size_t layer_off = static_cast<size_t>(moe_idx) * E;
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < K; ++r) {
                const int e = prefill_ids_pinned_[static_cast<size_t>(t) * K + r];
                if (e < 0 || e >= E) continue;
                const int32_t slot = slot_table_[layer_off + static_cast<size_t>(e)];
                if (slot >= 0) {
                    prefill_hit_buckets_[static_cast<size_t>(slot - slot_begin)].emplace_back(t, r);
                    ++stats_.cache_hits;
                } else {
                    auto& mb = prefill_miss_buckets_[static_cast<size_t>(e)];
                    if (mb.empty()) prefill_touched_miss_eids_.push_back(e);
                    mb.emplace_back(t, r);
                    ++stats_.cache_misses;
                }
            }
        }

        const int cpu_max_rows = cpu_overlap_active_ ? std::max(0, cfg_.prefill_cpu_max_rows) : 0;
        const int hit_w2_cpu_max_rows = (cpu_max_rows > 0) ? std::max(cpu_max_rows * 4, 24) : 0;

        prefill_small_hit_locals_.clear();
        prefill_large_hit_locals_.clear();
        for (int i = 0; i < span; ++i) {
            const auto& b = prefill_hit_buckets_[static_cast<size_t>(i)];
            if (b.empty()) continue;
            if (hit_w2_cpu_max_rows > 0 && b.size() <= static_cast<size_t>(hit_w2_cpu_max_rows)) {
                prefill_small_hit_locals_.push_back(i);
            } else {
                prefill_large_hit_locals_.push_back(i);
            }
        }

        prefill_cold_eids_.clear();
        prefill_small_cpu_eids_.clear();
        for (int e : prefill_touched_miss_eids_) {
            const auto& b = prefill_miss_buckets_[static_cast<size_t>(e)];
            if (cpu_max_rows > 0 && b.size() <= static_cast<size_t>(cpu_max_rows) && HostW1Ptr(moe_idx, e)) {
                prefill_small_cpu_eids_.push_back(e);
            } else {
                prefill_cold_eids_.push_back(e);
            }
        }
        std::sort(prefill_cold_eids_.begin(), prefill_cold_eids_.end());
        std::sort(prefill_small_cpu_eids_.begin(), prefill_small_cpu_eids_.end());

        // Build CPU grouped cold-expert tasks directly from flat O(1) miss buckets.
        prefill_cpu_grp_experts_.clear();
        prefill_cpu_toks_.clear();
        prefill_cpu_ranks_.clear();
        if (!prefill_small_cpu_eids_.empty()) {
            for (int e : prefill_small_cpu_eids_) {
                const uint8_t* w1_base = HostW1Ptr(moe_idx, e);
                const uint8_t* w2_base = HostW2Ptr(moe_idx, e);
                const auto& b = prefill_miss_buckets_[static_cast<size_t>(e)];
                ops::cpu::Mxfp4CpuGroupedExpert ge{};
                ge.slot.w1_weight = reinterpret_cast<const uint32_t*>(w1_base + geom_.w1_weight_offset);
                ge.slot.w1_scales = w1_base + geom_.w1_scales_offset;
                ge.slot.w2_weight = reinterpret_cast<const uint32_t*>(w2_base);
                ge.slot.w2_scales = w2_base + geom_.w2_local_scales_offset;
                ge.slot.w2_col_major = true;
                ge.row_start = static_cast<int>(prefill_cpu_toks_.size());
                ge.row_count = static_cast<int>(b.size());
                prefill_cpu_grp_experts_.push_back(ge);
                for (const auto& [tok, rk] : b) {
                    prefill_cpu_toks_.push_back(tok);
                    prefill_cpu_ranks_.push_back(rk);
                }
            }
            stats_.cpu_cold_experts += static_cast<uint64_t>(prefill_cpu_toks_.size());
        }

        {
            std::lock_guard<std::mutex> lock(prefill_mu_);
            prefill_route_ready_ = true;
            prefill_cv_.notify_all();
        }

        const int sb = prefill_async_scatter_bank_;
        // 2a. Run grouped AVX2 W1 + grouped W2_col cold experts concurrently with GPU backbone & XMX!
        if (!prefill_cpu_grp_experts_.empty()) {
            prefill_lat_ev_.wait();
            WaitPrefillScatterBank(sb);
            const auto t_cc0 = (profile_level_ >= 2) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            mxfp4_cpu_grouped_expert_batch_forward(
                prefill_cpu_grp_experts_.data(),
                static_cast<int>(prefill_cpu_grp_experts_.size()),
                prefill_cpu_toks_.data(),
                static_cast<int>(prefill_cpu_toks_.size()),
                prefill_lat_pinned_,
                tokens,
                prefill_cpu_out_pinned_[sb],
                L, Eh, cfg_.clamp_scale,
                cpu_pool_.get(),
                cfg_.cpu_exact_f32);
            if (profile_level_ >= 2) {
                pf_cpu_cold_exec_ms_ += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_cc0).count();
            }
        }

        // 2b. Immediately chain small W1-hit grouped CPU W2_col on this background thread while GPU runs Step 1b + Step 2!
        {
            std::unique_lock<std::mutex> lock(prefill_mu_);
            prefill_cv_.wait(lock, [&]() { return prefill_w2_ready_ || prefill_worker_stop_; });
        }
        if (prefill_w2_has_work_ && !prefill_cpu_w2_grp_experts_.empty()) {
            const auto tw0 = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            prefill_small_hit_w1_ev_.wait();
            WaitPrefillScatterBank(sb);
            ops::cpu::mxfp4_cpu_grouped_w2_col_batch_forward(
                prefill_cpu_w2_grp_experts_.data(),
                static_cast<int>(prefill_cpu_w2_grp_experts_.size()),
                L, Eh, cpu_pool_.get());
            if (profile_enabled_) {
                pf_cpu_w2_ms_ += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw0).count();
            }
        }
    } catch (...) {
        prefill_cpu_err_ = std::current_exception();
    }
}

void MistralLarge5ExpertCache::BeginPrefillLayerAsync(
    Context& ctx,
    int moe_idx,
    const bf16* latent_in_bf16,
    const int32_t* topk_ids_dev,
    int tokens) {
    if (tokens <= 0) return;
    if (swap_in_flight_) CompletePendingSwaps();
    if (job_in_flight_) JoinDecodeCpuCold(nullptr);
    StopPrefillAsync();
    StartPrefillWorker();

    const int K = cfg_.top_k;
    const int L = cfg_.latent_size;
    const int total_pairs = tokens * K;
    EnsureGroupedScratch(ctx, total_pairs);
    EnsurePrefillPinned(ctx, tokens, total_pairs);

    prefill_cpu_err_ = nullptr;
    prefill_async_moe_idx_ = moe_idx;
    prefill_async_tokens_ = tokens;
    prefill_async_scatter_bank_ = prefill_scatter_bank_;

    prefill_route_ev_ = ctx.queue().memcpy(
        prefill_ids_pinned_, topk_ids_dev, static_cast<size_t>(total_pairs) * sizeof(int32_t));
    prefill_lat_ev_ = ctx.queue().memcpy(
        prefill_lat_pinned_, latent_in_bf16, static_cast<size_t>(tokens) * L * sizeof(bf16));
    {
        std::lock_guard<std::mutex> lock(prefill_mu_);
        prefill_route_ready_ = false;
        prefill_w2_ready_ = false;
        prefill_w2_has_work_ = false;
        prefill_job_done_ = false;
        prefill_job_pending_ = true;
    }
    prefill_async_active_ = true;
    prefill_cv_.notify_all();
}

void MistralLarge5ExpertCache::FinishPrefillLayer(
    Context& ctx,
    int moe_idx,
    const bf16* latent_in_bf16,
    float* rank_acc_f32,
    int tokens) {
    FinishPrefillImpl(ctx, moe_idx, latent_in_bf16, rank_acc_f32, tokens, /*from_async=*/true);
}

void MistralLarge5ExpertCache::FinishPrefillImpl(
    Context& ctx,
    int moe_idx,
    const bf16* latent_in_bf16,
    float* rank_acc_f32,
    int tokens,
    bool /*from_async*/) {
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const bool prof = profile_enabled_;
    if (!prefill_async_active_) return;

    struct JoinGuard {
        MistralLarge5ExpertCache* self;
        ~JoinGuard() {
            if (self->prefill_async_active_) {
                self->StopPrefillAsync();
            }
        }
    } jguard{this};

    const auto tr0 = prof ? clk::now() : clk::time_point{};
    {
        std::unique_lock<std::mutex> lock(prefill_mu_);
        prefill_cv_.wait(lock, [&]() { return prefill_route_ready_; });
    }
    if (prof) {
        pf_route_wait_ms_ += ms_since(tr0, clk::now());
        ++pf_layers_;
    }

    const int K = cfg_.top_k;
    const int L = cfg_.latent_size;
    const int Eh = cfg_.intermediate_size;
    const int sb = prefill_async_scatter_bank_;
    const int slot_begin = (moe_idx >= 0 && moe_idx < cfg_.num_moe_layers)
        ? layer_slot_begin_[static_cast<size_t>(moe_idx)] : 0;
    const bool use_ce_pin = prefill_ce_events_ &&
                            ctx.aurex().device_info().has_dedicated_copy_engine;

    auto run_grouped_gpu_col_async = [&](const aurex::MoeMxfp4SlotDesc* descs_dev,
                                         int bank,
                                         int off_count,
                                         int rows,
                                         int num_experts_in_batch,
                                         const sycl::event* dep_ev) {
        if (rows == 0) return;
        ctx.queue().memcpy(grp_off_dev_, grp_off_pinned_[bank], static_cast<size_t>(off_count) * sizeof(int32_t));
        ctx.queue().memcpy(grp_tok_dev_, grp_tok_pinned_[bank], static_cast<size_t>(rows) * sizeof(int32_t));
        ctx.queue().memcpy(grp_rank_dev_, grp_rank_pinned_[bank], static_cast<size_t>(rows) * sizeof(int32_t));
        ops::mxfp4_gather_rows_bf16(ctx, latent_in_bf16, grp_tok_dev_, grp_a_dev_, rows, L);
        aurex::grouped_mxfp4_w1_clamped_relu2_bf16(
            ctx.aurex(), grp_a_dev_, descs_dev, grp_off_dev_, grp_h_dev_,
            num_experts_in_batch, rows, Eh, L, cfg_.clamp_scale, dep_ev);
        aurex::grouped_mxfp4_w2_col_f32(
            ctx.aurex(), grp_h_dev_, descs_dev, grp_off_dev_, grp_o_dev_,
            num_experts_in_batch, rows, L, Eh);
        ops::mxfp4_scatter_rank_f32(ctx, grp_o_dev_, grp_tok_dev_, grp_rank_dev_, rank_acc_f32, rows, K, L);
    };

    const auto tg0 = prof ? clk::now() : clk::time_point{};

    // 1a. Compact GPU resident W1 for small W1-hit buckets -> pinned D2H h -> hand off immediately to background CPU thread!
    bool has_small_hit = !prefill_small_hit_locals_.empty();
    const int small_active_n = has_small_hit ? static_cast<int>(prefill_small_hit_locals_.size()) : 0;
    prefill_cpu_w2_grp_experts_.clear();
    prefill_cpu_w2_toks_.clear();
    prefill_cpu_w2_ranks_.clear();
    int s_rows = 0;
    if (has_small_hit) {
        WaitPrefillW1Idx(0);
        WaitPrefillW1Idx(1);
        const int active_n = small_active_n;
        int32_t* s_off_p = grp_w1_off_pinned_[0];
        int32_t* s_tok_p = grp_w1_tok_pinned_[0];
        prefill_cpu_w2_grp_experts_.reserve(static_cast<size_t>(active_n));
        for (int a = 0; a < active_n; ++a) {
            const int loc = prefill_small_hit_locals_[static_cast<size_t>(a)];
            grp_active_descs_pinned_[a] = resident_descs_h_[static_cast<size_t>(slot_begin + loc)];
            const int eid = slot_to_expert_[static_cast<size_t>(slot_begin + loc)].expert_id;
            const auto& b = prefill_hit_buckets_[static_cast<size_t>(loc)];
            const int row0 = s_rows;
            s_off_p[a] = row0;
            for (const auto& [tok, rk] : b) {
                s_tok_p[s_rows++] = tok;
                prefill_cpu_w2_toks_.push_back(tok);
                prefill_cpu_w2_ranks_.push_back(rk);
            }
            const uint8_t* w2_base = HostW2Ptr(moe_idx, eid);
            ops::cpu::Mxfp4CpuGroupedW2Expert ge{};
            ge.w2_weight = reinterpret_cast<const uint32_t*>(w2_base);
            ge.w2_scales = w2_base + geom_.w2_local_scales_offset;
            ge.h_bf16 = prefill_hit_h_pinned_ + static_cast<size_t>(row0) * Eh;
            ge.out_ptr = prefill_cpu_w2_out_pinned_[sb] + static_cast<size_t>(row0) * L;
            ge.row_count = static_cast<int>(b.size());
            prefill_cpu_w2_grp_experts_.push_back(ge);
        }
        s_off_p[active_n] = s_rows;
        ctx.queue().memcpy(grp_active_descs_dev_, grp_active_descs_pinned_,
                           static_cast<size_t>(active_n) * sizeof(aurex::MoeMxfp4SlotDesc));
        ctx.queue().memcpy(grp_off_dev_, s_off_p, static_cast<size_t>(active_n + 1) * sizeof(int32_t));
        grp_w1_idx_ev_[0] = ctx.queue().memcpy(grp_tok_dev_, s_tok_p, static_cast<size_t>(s_rows) * sizeof(int32_t));
        grp_w1_idx_pending_[0] = true;
        ops::mxfp4_gather_rows_bf16(ctx, latent_in_bf16, grp_tok_dev_, grp_a_dev_, s_rows, L);
        aurex::grouped_mxfp4_w1_clamped_relu2_bf16(
            ctx.aurex(), grp_a_dev_, grp_active_descs_dev_, grp_off_dev_, grp_h_dev_,
            active_n, s_rows, Eh, L, cfg_.clamp_scale, nullptr);
        prefill_small_hit_w1_ev_ = ctx.queue().memcpy(
            prefill_hit_h_pinned_, grp_h_dev_, static_cast<size_t>(s_rows) * Eh * sizeof(bf16));
        if (profile_level_ >= 2) {
            ctx.synchronize();
            pf_small_w1_sync_ms_ += ms_since(tg0, clk::now());
        }
        if (prof) pf_cpu_w2_exp_ += static_cast<uint64_t>(active_n);
    }
    // Release background worker to start grouped CPU W2_col immediately after cpu_cold!
    {
        std::lock_guard<std::mutex> lock(prefill_mu_);
        prefill_w2_has_work_ = (has_small_hit && s_rows > 0);
        prefill_w2_ready_ = true;
        prefill_cv_.notify_all();
    }

    if (prof) pf_gpu_w1_ms_ += ms_since(tg0, clk::now());
    const auto tp0 = prof ? clk::now() : clk::time_point{};

    // 1b. Large W1-hit buckets: compact GPU W1 once + streaming NT-store ordinal-1 CE W2_col DMA + XMX.
    if (!prefill_large_hit_locals_.empty()) {
        WaitPrefillW1Idx(1);
        const int active_n = static_cast<int>(prefill_large_hit_locals_.size());
        aurex::MoeMxfp4SlotDesc* lh_descs_pinned = grp_active_descs_pinned_ + small_active_n;
        int32_t* lh_off_p = grp_w1_off_pinned_[1];
        int32_t* lh_tok_p = grp_w1_tok_pinned_[1];
        if (prof) pf_gpu_w2_exp_ += static_cast<uint64_t>(active_n);
        std::vector<int32_t> lh_toks, lh_ranks;
        struct LhEntry { int eid; int32_t row_start; int32_t row_cnt; };
        std::vector<LhEntry> lh_entries;
        lh_entries.reserve(static_cast<size_t>(active_n));
        int lh_total_rows = 0;
        for (int a = 0; a < active_n; ++a) {
            const int loc = prefill_large_hit_locals_[static_cast<size_t>(a)];
            lh_descs_pinned[a] = resident_descs_h_[static_cast<size_t>(slot_begin + loc)];
            const auto& b = prefill_hit_buckets_[static_cast<size_t>(loc)];
            const int32_t start = lh_total_rows;
            lh_off_p[a] = start;
            for (const auto& [tok, rk] : b) {
                lh_tok_p[lh_total_rows++] = tok;
                lh_toks.push_back(tok);
                lh_ranks.push_back(rk);
            }
            lh_entries.push_back(LhEntry{
                slot_to_expert_[static_cast<size_t>(slot_begin + loc)].expert_id,
                start,
                static_cast<int32_t>(b.size())
            });
        }
        lh_off_p[active_n] = lh_total_rows;
        ctx.queue().memcpy(grp_active_descs_dev_, lh_descs_pinned,
                           static_cast<size_t>(active_n) * sizeof(aurex::MoeMxfp4SlotDesc));
        ctx.queue().memcpy(grp_off_dev_, lh_off_p, static_cast<size_t>(active_n + 1) * sizeof(int32_t));
        grp_w1_idx_ev_[1] = ctx.queue().memcpy(grp_tok_dev_, lh_tok_p, static_cast<size_t>(lh_total_rows) * sizeof(int32_t));
        grp_w1_idx_pending_[1] = true;
        ops::mxfp4_gather_rows_bf16(ctx, latent_in_bf16, grp_tok_dev_, grp_a_dev_, lh_total_rows, L);
        aurex::grouped_mxfp4_w1_clamped_relu2_bf16(
            ctx.aurex(), grp_a_dev_, grp_active_descs_dev_, grp_off_dev_, grp_h_dev_,
            active_n, lh_total_rows, Eh, L, cfg_.clamp_scale, nullptr);
        if (profile_level_ >= 2) {
            ctx.synchronize();
            pf_large_w1_sync_ms_ += ms_since(tp0, clk::now());
        }

        const size_t n_w2_batches = (lh_entries.size() + static_cast<size_t>(staging_w2_slots_) - 1) /
                                    static_cast<size_t>(staging_w2_slots_);
        struct W2BatchPlan {
            int cnt = 0;
            int row_start = 0;
            int batch_rows = 0;
            sycl::event dma_ev{};
        };
        auto stage_w2_batch = [&](size_t b_idx, W2BatchPlan& bp) {
            const int bank = static_cast<int>(b_idx & 1u);
            const size_t start = b_idx * static_cast<size_t>(staging_w2_slots_);
            bp.cnt = static_cast<int>(std::min(static_cast<size_t>(staging_w2_slots_), lh_entries.size() - start));
            bp.row_start = lh_entries[start].row_start;
            WaitPrefillBankCompute(bank);
            int32_t* off_p = grp_off_pinned_[bank];
            int32_t* tok_p = grp_tok_pinned_[bank];
            int32_t* rnk_p = grp_rank_pinned_[bank];
            int b_rows = 0;
            const auto tpk0 = (profile_level_ >= 2) ? clk::now() : clk::time_point{};
            for (int i = 0; i < bp.cnt; ++i) {
                const auto& ent = lh_entries[start + static_cast<size_t>(i)];
                stream_copy_to_pinned(pinned_host_[bank] + static_cast<size_t>(i) * geom_.w2_slot_bytes,
                                      HostW2Ptr(moe_idx, ent.eid), geom_.w2_slot_bytes);
                off_p[i] = b_rows;
                for (int r = 0; r < ent.row_cnt; ++r) {
                    tok_p[b_rows] = lh_toks[static_cast<size_t>(ent.row_start + r)];
                    rnk_p[b_rows] = lh_ranks[static_cast<size_t>(ent.row_start + r)];
                    ++b_rows;
                }
            }
            stream_copy_fence();
            const size_t xfer_bytes = static_cast<size_t>(bp.cnt) * geom_.w2_slot_bytes;
            stats_.cold_bytes_h2d += xfer_bytes;
            if (use_ce_pin) {
                ze_event_handle_t ev = prefill_ce_events_->event(static_cast<uint32_t>(bank));
                zeEventHostReset(ev);
                ctx.aurex().copy_async(staging_dev_[bank], pinned_host_[bank], xfer_bytes, ev);
                bp.dma_ev = sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
                    {ev, sycl::ext::oneapi::level_zero::ownership::keep},
                    ctx.queue().get_context());
            } else {
                bp.dma_ev = copy_q_->memcpy(staging_dev_[bank], pinned_host_[bank], xfer_bytes);
            }
            if (profile_level_ >= 2) pf_lh_pack_ms_ += ms_since(tpk0, clk::now());
            bp.batch_rows = b_rows;
            off_p[bp.cnt] = b_rows;
        };
        const auto tlh_d0 = (profile_level_ >= 2) ? clk::now() : clk::time_point{};
        W2BatchPlan wbp_cur, wbp_next;
        stage_w2_batch(0, wbp_cur);
        for (size_t b_idx = 0; b_idx < n_w2_batches; ++b_idx) {
            const int bank = static_cast<int>(b_idx & 1u);
            ctx.queue().memcpy(grp_off_dev_, grp_off_pinned_[bank], static_cast<size_t>(wbp_cur.cnt + 1) * sizeof(int32_t));
            ctx.queue().memcpy(grp_tok_dev_, grp_tok_pinned_[bank], static_cast<size_t>(wbp_cur.batch_rows) * sizeof(int32_t));
            ctx.queue().memcpy(grp_rank_dev_, grp_rank_pinned_[bank], static_cast<size_t>(wbp_cur.batch_rows) * sizeof(int32_t));
            aurex::grouped_mxfp4_w2_col_f32(
                ctx.aurex(),
                grp_h_dev_ + static_cast<size_t>(wbp_cur.row_start) * Eh,
                staging_w2_descs_dev_[bank], grp_off_dev_, grp_o_dev_,
                wbp_cur.cnt, wbp_cur.batch_rows, L, Eh, &wbp_cur.dma_ev);
            ops::mxfp4_scatter_rank_f32(ctx, grp_o_dev_, grp_tok_dev_, grp_rank_dev_,
                                        rank_acc_f32, wbp_cur.batch_rows, K, L);
            bank_compute_ev_[bank] = ctx.queue().ext_oneapi_submit_barrier();
            bank_compute_pending_[bank] = true;
            if (b_idx + 1 < n_w2_batches) {
                stage_w2_batch(b_idx + 1, wbp_next);
                std::swap(wbp_cur, wbp_next);
            }
        }
        if (profile_level_ >= 2) {
            ctx.synchronize();
            pf_lh_dma_xmx_ms_ += ms_since(tlh_d0, clk::now());
        }
    }

    // 2. Large cold-expert buckets: zero-memcpy ordinal-1 CE direct W1+W2_col DMA + XMX.
    if (!prefill_cold_eids_.empty()) {
        if (prof) pf_gpu_cold_exp_ += static_cast<uint64_t>(prefill_cold_eids_.size());
        const size_t n_batches = (prefill_cold_eids_.size() + static_cast<size_t>(cfg_.staging_slots) - 1) /
                                 static_cast<size_t>(cfg_.staging_slots);
        struct BatchPlan {
            int cnt = 0;
            int rows = 0;
            sycl::event dma_ev{};
        };
        auto stage_batch = [&](size_t b_idx, BatchPlan& bp) {
            const int bank = static_cast<int>(b_idx & 1u);
            const size_t start = b_idx * static_cast<size_t>(cfg_.staging_slots);
            bp.cnt = static_cast<int>(std::min(static_cast<size_t>(cfg_.staging_slots), prefill_cold_eids_.size() - start));
            WaitPrefillBankCompute(bank);
            int32_t* off_p = grp_off_pinned_[bank];
            int32_t* tok_p = grp_tok_pinned_[bank];
            int32_t* rnk_p = grp_rank_pinned_[bank];
            int b_rows = 0;
            const auto tpk0 = (profile_level_ >= 2) ? clk::now() : clk::time_point{};
            for (int i = 0; i < bp.cnt; ++i) {
                const int e = prefill_cold_eids_[start + static_cast<size_t>(i)];
                PackHostExpertToColMajorStaging(
                    pinned_host_[bank] + static_cast<size_t>(i) * geom_.slot_bytes,
                    HostW1Ptr(moe_idx, e), HostW2Ptr(moe_idx, e));
                off_p[i] = b_rows;
                for (const auto& [tok, rk] : prefill_miss_buckets_[static_cast<size_t>(e)]) {
                    tok_p[b_rows] = tok;
                    rnk_p[b_rows] = rk;
                    ++b_rows;
                }
            }
            stream_copy_fence();
            const size_t xfer_bytes = static_cast<size_t>(bp.cnt) * geom_.slot_bytes;
            stats_.cold_bytes_h2d += xfer_bytes;
            if (use_ce_pin) {
                ze_event_handle_t ev = prefill_ce_events_->event(static_cast<uint32_t>(bank));
                zeEventHostReset(ev);
                ctx.aurex().copy_async(staging_dev_[bank], pinned_host_[bank], xfer_bytes, ev);
                bp.dma_ev = sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
                    {ev, sycl::ext::oneapi::level_zero::ownership::keep},
                    ctx.queue().get_context());
            } else {
                bp.dma_ev = copy_q_->memcpy(staging_dev_[bank], pinned_host_[bank], xfer_bytes);
            }
            if (profile_level_ >= 2) pf_cold_pack_ms_ += ms_since(tpk0, clk::now());
            bp.rows = b_rows;
            off_p[bp.cnt] = b_rows;
        };

        const auto tcd0 = (profile_level_ >= 2) ? clk::now() : clk::time_point{};
        BatchPlan bp_cur, bp_next;
        stage_batch(0, bp_cur);
        for (size_t b_idx = 0; b_idx < n_batches; ++b_idx) {
            const int bank = static_cast<int>(b_idx & 1u);
            run_grouped_gpu_col_async(staging_descs_dev_[bank], bank, bp_cur.cnt + 1, bp_cur.rows,
                                      bp_cur.cnt, &bp_cur.dma_ev);
            bank_compute_ev_[bank] = ctx.queue().ext_oneapi_submit_barrier();
            bank_compute_pending_[bank] = true;
            if (b_idx + 1 < n_batches) {
                stage_batch(b_idx + 1, bp_next);
                std::swap(bp_cur, bp_next);
            }
        }
        if (profile_level_ >= 2) {
            ctx.synchronize();
            pf_cold_dma_xmx_ms_ += ms_since(tcd0, clk::now());
        }
    }

    if (prof) {
        pf_pcie_xmx_ms_ += ms_since(tp0, clk::now());
        pf_cpu_cold_exp_ += static_cast<uint64_t>(prefill_small_cpu_eids_.size());
    }

    // 3. Wait for persistent background worker (both cpu_cold AND overlapped grouped cpu_w2 are now complete!).
    const auto tc0 = prof ? clk::now() : clk::time_point{};
    {
        std::unique_lock<std::mutex> lock(prefill_mu_);
        prefill_cv_.wait(lock, [&]() { return prefill_job_done_; });
    }
    prefill_async_active_ = false;
    if (prefill_cpu_err_) std::rethrow_exception(prefill_cpu_err_);
    if (prof) pf_cpu_wait_ms_ += ms_since(tc0, clk::now());

    // 4. Async pinned H2D + scatter for both cpu_cold and cpu_w2 into rank_acc_f32 (double-buffered, zero queue.wait!).
    const int cpu_cold_rows = static_cast<int>(prefill_cpu_toks_.size());
    const int cpu_w2_rows = has_small_hit ? static_cast<int>(prefill_cpu_w2_toks_.size()) : 0;
    if (cpu_cold_rows > 0 || cpu_w2_rows > 0) {
        WaitPrefillScatterBank(sb);
        if (cpu_cold_rows > 0) {
            std::memcpy(prefill_cpu_toks_pinned_[sb], prefill_cpu_toks_.data(), static_cast<size_t>(cpu_cold_rows) * sizeof(int32_t));
            std::memcpy(prefill_cpu_ranks_pinned_[sb], prefill_cpu_ranks_.data(), static_cast<size_t>(cpu_cold_rows) * sizeof(int32_t));
            ctx.queue().memcpy(grp_o_dev_, prefill_cpu_out_pinned_[sb], static_cast<size_t>(cpu_cold_rows) * L * sizeof(float));
            ctx.queue().memcpy(grp_tok_dev_, prefill_cpu_toks_pinned_[sb], static_cast<size_t>(cpu_cold_rows) * sizeof(int32_t));
            ctx.queue().memcpy(grp_rank_dev_, prefill_cpu_ranks_pinned_[sb], static_cast<size_t>(cpu_cold_rows) * sizeof(int32_t));
            ops::mxfp4_scatter_rank_f32(ctx, grp_o_dev_, grp_tok_dev_, grp_rank_dev_, rank_acc_f32, cpu_cold_rows, K, L);
        }
        if (cpu_w2_rows > 0) {
            int32_t* w2_toks_pinned = prefill_cpu_toks_pinned_[sb] + cpu_cold_rows;
            int32_t* w2_ranks_pinned = prefill_cpu_ranks_pinned_[sb] + cpu_cold_rows;
            std::memcpy(w2_toks_pinned, prefill_cpu_w2_toks_.data(), static_cast<size_t>(cpu_w2_rows) * sizeof(int32_t));
            std::memcpy(w2_ranks_pinned, prefill_cpu_w2_ranks_.data(), static_cast<size_t>(cpu_w2_rows) * sizeof(int32_t));
            ctx.queue().memcpy(grp_o_dev_, prefill_cpu_w2_out_pinned_[sb], static_cast<size_t>(cpu_w2_rows) * L * sizeof(float));
            ctx.queue().memcpy(grp_tok_dev_, w2_toks_pinned, static_cast<size_t>(cpu_w2_rows) * sizeof(int32_t));
            ctx.queue().memcpy(grp_rank_dev_, w2_ranks_pinned, static_cast<size_t>(cpu_w2_rows) * sizeof(int32_t));
            ops::mxfp4_scatter_rank_f32(ctx, grp_o_dev_, grp_tok_dev_, grp_rank_dev_, rank_acc_f32, cpu_w2_rows, K, L);
        }
        prefill_scatter_ev_[sb] = ctx.queue().ext_oneapi_submit_barrier();
        prefill_scatter_pending_[sb] = true;
        prefill_scatter_bank_ = sb ^ 1;
    }
}

} // namespace aila
