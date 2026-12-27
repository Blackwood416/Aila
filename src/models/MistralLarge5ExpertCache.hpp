#pragma once

#include "../core/Context.hpp"
#include "../ops/MistralLarge5CpuExpertOps.hpp"
#include "../utils/SafeTensors.hpp"
#include <aurex/memory.hpp>
#include <aurex/ops_mxfp4.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <sycl/sycl.hpp>

namespace aila {

using bf16 = sycl::ext::oneapi::bfloat16;

struct Mxfp4SlotGeometry {
    size_t w1_weight_offset = 0;
    size_t w1_weight_bytes = 0;
    size_t w1_scales_offset = 0;
    size_t w1_scales_bytes = 0;
    size_t w1_slot_bytes = 0;          // W1-only GPU/Host slot size (page-aligned)
    size_t w2_weight_offset = 0;
    size_t w2_weight_bytes = 0;
    size_t w2_scales_offset = 0;
    size_t w2_scales_bytes = 0;
    size_t w2_local_scales_offset = 0; // scales offset inside a standalone W2 slot
    size_t w2_slot_bytes = 0;          // standalone W2 slot size (page-aligned)
    size_t slot_bytes = 0;             // combined W1+W2 staging slot size (page-aligned)

    static Mxfp4SlotGeometry Make(int L, int Eh);
};

struct MistralLarge5CacheConfig {
    int num_moe_layers = 28;
    int num_experts_per_layer = 512;
    int latent_size = 768;
    int intermediate_size = 4096;
    int top_k = 10;
    float clamp_scale = 16.0f;
    int num_gpu_slots = -1;            // -1 => auto from DXGI VRAM
    int staging_slots = 6;             // per ping-pong bank
    int vram_reserve_mb = 950;
    size_t session_and_scratch_est_bytes = 0; // 0 => fallback 384 MiB
    bool use_large_pages = true;       // Windows 2MB large pages for Host Arena
    bool enable_cpu_overlap = true;    // AVX2 CPU cold-expert overlap via CpuTilePool
    int cpu_threads = -1;              // -1 => clamp(PhysicalCoreCount() - 2, 1, 16)
    bool cpu_exact_f32 = false;        // false => Q8-AVX2, true => FP32-AVX2
    int prefill_cpu_max_rows = 36;     // cold-expert buckets <= this route to CPU during prefill (0=off)
    bool enable_adaptive_swap = true;  // online hysteresis cache replacement
    int adaptive_swap_freq = 8;        // token interval
    int adaptive_max_swaps = 4;        // total swaps per interval
    int adaptive_swap_min_pos = 16;    // min sequence length before swapping
    float adaptive_swap_decay = 0.85f; // usage decay factor per interval
    float hysteresis_threshold = 1.5f;
    float candidate_min_usage = 2.0f;
    std::vector<std::vector<float>> init_router_biases; // optional per-layer biases: descending init order when provided
};

struct MistralLarge5SwapPlan {
    int moe_idx = -1;
    int candidate_expert = -1; // incoming host expert
    int victim_expert = -1;    // outgoing GPU expert
    int victim_slot = -1;      // GPU slot index (stays inside moe_idx's span)
    float gain = 0.0f;
};

struct MistralLarge5CacheStats {
    uint64_t route_queries = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t cold_bytes_h2d = 0;
    uint64_t cpu_cold_experts = 0;
    uint64_t swaps_executed = 0;

    double hit_rate() const noexcept {
        const uint64_t tot = cache_hits + cache_misses;
        return tot > 0 ? static_cast<double>(cache_hits) / static_cast<double>(tot) : 0.0;
    }
};

// Two-tier OCP MXFP4 expert storage:
//   - GPU resident pool (chunked allocations <= 64 slots)
//   - Complementary Host RAM arena (2MB large pages preferred, incremental shard release)
//   - Double-buffered pinned H2D staging + dedicated in-order copy queue
//   - Optional async AVX2 CPU cold-expert coordinator (overlaps self_attn + shared expert)
//   - Online intra-layer hysteresis adaptive replacement overlapped with lm_head
class MistralLarge5ExpertCache {
public:
    MistralLarge5ExpertCache() = default;
    ~MistralLarge5ExpertCache();

    MistralLarge5ExpertCache(const MistralLarge5ExpertCache&) = delete;
    MistralLarge5ExpertCache& operator=(const MistralLarge5ExpertCache&) = delete;

    // Allocates GPU pool, staging banks, and complementary Host Arena, then streams
    // every MoE layer's experts from ModelWeights (validating no 0xFF E8M0 bytes) and
    // incrementally releases safetensors shard mappings as soon as their last MoE layer completes.
    bool LoadFromModelWeights(Context& ctx,
                              ModelWeights& weights,
                              const std::vector<std::string>& moe_layer_prefixes,
                              const MistralLarge5CacheConfig& cfg,
                              std::string* error_message = nullptr);

    // Synthetic initializer for unit tests (populates GPU resident pool + Host Arena).
    bool AllocateSynthetic(Context& ctx,
                           const MistralLarge5CacheConfig& cfg,
                           int num_gpu_slots,
                           std::string* error_message = nullptr);

    void WriteSyntheticExpert(int moe_idx, int expert_id,
                              const uint32_t* w1_w, const uint8_t* w1_s,
                              const uint32_t* w2_w, const uint8_t* w2_s);

    // -------------------------------------------------------------------------
    // Async decode overlap API (used by MistralLarge5Backend when T <= 4 && CpuOverlapEnabled)
    // -------------------------------------------------------------------------
    bool CpuOverlapEnabled() const noexcept { return cpu_overlap_active_; }
    void StartDecodeLayerAsync(Context& ctx,
                               int moe_idx,
                               const bf16* latent_in_bf16,
                               const int32_t* topk_ids_dev,
                               int tokens);
    void SubmitDecodeGpuHits(Context& ctx,
                             int moe_idx,
                             const bf16* latent_in_bf16,
                             float* rank_acc_f32);
    // Returns bitmask where bit (t * top_k + r) == 1 indicates row is in *out_cpu_host_ptr.
    uint64_t JoinDecodeCpuCold(const float** out_cpu_host_ptr);
    // Records GPU completion dependency for the pinned CPU output bank used by the last join.
    void RecordCpuOutConsumer(Context& ctx);

    // -------------------------------------------------------------------------
    // Synchronous / prefill / fallback execution API
    // -------------------------------------------------------------------------
    void ForwardLayer(Context& ctx,
                      int moe_idx,
                      const bf16* latent_in_bf16,
                      const int32_t* topk_ids_dev,
                      float* rank_acc_f32,
                      int tokens);

    // Overlapped prefill MoE API (T > 4): submits non-blocking pinned D2H of topk_ids + latent z
    // and starts CPU small-cold-expert execution while GPU runs GDP/DSA + shared expert.
    void BeginPrefillLayerAsync(Context& ctx,
                                int moe_idx,
                                const bf16* latent_in_bf16,
                                const int32_t* topk_ids_dev,
                                int tokens);
    void FinishPrefillLayer(Context& ctx,
                            int moe_idx,
                            const bf16* latent_in_bf16,
                            float* rank_acc_f32,
                            int tokens);
    void SetProfileEnabled(bool enabled) noexcept { profile_enabled_ = enabled; }
    void SetProfileLevel(int level) noexcept { profile_enabled_ = (level > 0); profile_level_ = level; }
    void LogPrefillProfile(const char* tag) const;
    void ResetPrefillProfile() noexcept;

    // Direct synchronous cold-expert execution on the caller thread using cpu_pool_
    // (zero mutex/cv wakeup latency for monolithic L0 decode).
    uint64_t RunCpuColdExpertsDirect(int moe_idx,
                                     const bf16* latent_host,
                                     const int32_t* miss_eids,
                                     const int32_t* miss_ranks,
                                     int miss_count,
                                     int top_k,
                                     float* out_rank_host);

    // Direct synchronous column-sparse W2-only execution on CPU for GPU-resident W1 hits.
    uint64_t RunCpuW2ColDirect(int moe_idx,
                               const bf16* h_rank_host,
                               const int32_t* hit_eids,
                               const int32_t* hit_ranks,
                               int hit_count,
                               int top_k,
                               float* out_rank_host);

    // -------------------------------------------------------------------------
    // Adaptive hotset tracking & intra-layer replacement
    // -------------------------------------------------------------------------
    void SetAdaptiveEnabled(bool enabled) noexcept { adaptive_enabled_ = enabled; }
    bool AdaptiveEnabled() const noexcept { return adaptive_enabled_; }
    void ObserveRouting(int moe_idx, const int32_t* expert_ids, int count, float weight = 1.0f);
    void Decay(float factor = -1.0f);
    std::vector<MistralLarge5SwapPlan> PlanSwaps(int max_per_layer, int max_total) const;
    void BeginSwapsAsync(int max_per_layer, int max_total, const sycl::event* compute_dep = nullptr);
    void CompletePendingSwaps();
    void AdaptiveSwapIfDue(int current_seq_len, const sycl::event* compute_dep = nullptr);
    void SyncSlotTableToDevice(Context& ctx);
    void RecordDirectRouteStats(uint64_t queries, uint64_t hits) noexcept {
        stats_.route_queries += queries;
        stats_.cache_hits += hits;
    }

    void Release() noexcept;

    int NumGpuSlots() const noexcept { return num_gpu_slots_; }
    int TotalExperts() const noexcept { return total_experts_; }
    int CpuThreads() const noexcept { return cpu_threads_active_; }
    bool UsingLargePages() const noexcept { return using_large_pages_; }
    size_t GpuPoolBytes() const noexcept { return gpu_pool_bytes_; }
    size_t StagingVramBytes() const noexcept { return staging_vram_bytes_; }
    size_t HostArenaBytes() const noexcept { return host_arena_bytes_; }
    int32_t GetSlot(int moe_idx, int expert_id) const noexcept;
    const int32_t* SlotTableDevicePtr() const noexcept { return slot_table_dev_; }
    const int32_t* SlotTableHostPtr() const noexcept { return slot_table_.data(); }
    size_t SlotTableBytes() const noexcept { return slot_table_.size() * sizeof(int32_t); }
    uint64_t SlotTableGen() const noexcept { return slot_table_gen_; }
    const aurex::MoeMxfp4SlotDesc* ResidentDescsDevicePtr() const noexcept { return resident_descs_dev_; }
    bf16* DispatchHDevicePtr() const noexcept { return disp_h_dev_; }
    const Mxfp4SlotGeometry& Geometry() const noexcept { return geom_; }
    const MistralLarge5CacheStats& Stats() const noexcept { return stats_; }
    void ResetStats() noexcept { stats_ = {}; }

    static bool ValidateNoE8m0NaN(const uint8_t* scales, size_t bytes);

private:
    struct ResidentEntry {
        int32_t moe_idx = -1;
        int32_t expert_id = -1;
    };

    bool AllocatePools(Context& ctx, int num_gpu_slots, std::string* error_message);
    void StartCpuCoordinator();
    void StopCpuCoordinator() noexcept;
    void CpuCoordinatorLoop();
    void WaitPrefillBankCompute(int bank);
    void WaitPrefillW1Idx(int slot);
    void EnsureDispatchScratch(Context& ctx, int max_dispatches);
    void EnsureGroupedScratch(Context& ctx, int max_rows);
    void EnsurePrefillPinned(Context& ctx, int max_tokens, int max_rows);
    void StartPrefillWorker();
    void StopPrefillWorker() noexcept;
    void PrefillWorkerLoop();
    void StopPrefillAsync() noexcept;
    void RunPrefillAsyncBucketAndCpu();
    void FinishPrefillImpl(Context& ctx,
                           int moe_idx,
                           const bf16* latent_in_bf16,
                           float* rank_acc_f32,
                           int tokens,
                           bool from_async);
    aurex::MoeMxfp4SlotDesc MakeDesc(uint8_t* slot_base) const noexcept;
    aurex::MoeMxfp4SlotDesc MakeW1Desc(uint8_t* w1_base) const noexcept;
    aurex::MoeMxfp4SlotDesc MakeW2Desc(uint8_t* w2_base) const noexcept;
    uint8_t* HostW1Ptr(int moe_idx, int expert_id) const noexcept;
    uint8_t* HostW2Ptr(int moe_idx, int expert_id) const noexcept;
    void ExchangeHostW1Owner(int moe_idx, int incoming_expert, int outgoing_expert) noexcept;
    void PackHostExpertToRowMajor(uint8_t* dst_full_slot, const uint8_t* src_w1, const uint8_t* src_w2_col) const;
    void PackHostExpertToColMajorStaging(uint8_t* dst_full_slot, const uint8_t* src_w1, const uint8_t* src_w2_col) const;

    Context* ctx_ = nullptr;
    MistralLarge5CacheConfig cfg_{};
    Mxfp4SlotGeometry geom_{};
    int total_experts_ = 0;
    int num_gpu_slots_ = 0;
    size_t gpu_pool_bytes_ = 0;
    size_t staging_vram_bytes_ = 0;
    size_t host_arena_bytes_ = 0;
    bool using_large_pages_ = false;
    bool adaptive_enabled_ = true;
    bool cpu_overlap_active_ = false;
    int cpu_threads_active_ = 0;

    // Flat table [num_moe_layers * num_experts_per_layer]: >= 0 GPU slot, -1 host arena
    std::vector<int32_t> slot_table_;
    int32_t* slot_table_dev_ = nullptr;
    uint64_t slot_table_gen_ = 1;
    std::vector<ResidentEntry> slot_to_expert_;
    std::vector<int> layer_slot_begin_;
    std::vector<int> layer_slot_end_;
    std::vector<float> usage_;
    std::vector<uint64_t> access_count_;
    int swap_step_counter_ = 0;

    // GPU resident pool (chunked allocations <= 64 slots)
    std::vector<uint8_t*> gpu_chunks_;
    std::vector<uint8_t*> gpu_slot_ptrs_;
    std::vector<aurex::MoeMxfp4SlotDesc> resident_descs_h_;
    aurex::MoeMxfp4SlotDesc* resident_descs_dev_ = nullptr;

    // Complementary Host RAM arena (2MB large pages preferred, fallback _aligned_malloc)
    // w1_host_ptrs_: nullptr for GPU-resident W1 slots; w2_host_ptrs_: always valid col-major W2_col.
    std::vector<uint8_t*> host_chunks_;
    std::vector<bool> host_chunk_large_;
    std::vector<uint8_t*> w1_host_ptrs_;
    std::vector<uint8_t*> w2_host_ptrs_;

    // Double-buffered staging (2 banks) + dedicated in-order copy queue + L0 Copy Engine events
    std::unique_ptr<sycl::queue> copy_q_;
    std::unique_ptr<aurex::EventPool> prefill_ce_events_;
    int staging_w2_slots_ = 0;
    uint8_t* staging_dev_[2] = {nullptr, nullptr};
    uint8_t* pinned_host_[2] = {nullptr, nullptr};
    aurex::MoeMxfp4SlotDesc* staging_descs_dev_[2] = {nullptr, nullptr};
    std::vector<aurex::MoeMxfp4SlotDesc> staging_descs_h_[2];
    aurex::MoeMxfp4SlotDesc* staging_w2_descs_dev_[2] = {nullptr, nullptr};
    std::vector<aurex::MoeMxfp4SlotDesc> staging_w2_descs_h_[2];
    sycl::event bank_compute_ev_[2]{};
    bool bank_compute_pending_[2] = {false, false};

    // Pending async adaptive swap state
    bool swap_in_flight_ = false;
    sycl::event swap_d2h_ev_{};
    std::vector<MistralLarge5SwapPlan> pending_swaps_;

    // Async CPU cold-expert coordinator state (hot-path zero-alloc for tokens <= 4, top_k <= 16)
    static constexpr int kMaxAsyncPairs = 64;
    std::unique_ptr<ops::cpu::CpuTilePool> cpu_pool_;
    std::thread coord_thread_;
    std::mutex coord_mutex_;
    std::condition_variable coord_cv_;
    bool coord_stop_ = false;
    bool job_pending_ = false;
    bool route_parsed_ = false;
    bool job_done_ = false;
    bool job_in_flight_ = false;
    int job_moe_idx_ = 0;
    int job_tokens_ = 0;
    int job_bank_ = 0;
    sycl::event job_route_ev_{};

    int active_out_bank_ = 0;
    int32_t* pinned_ids_h_ = nullptr;
    bf16* pinned_z_h_ = nullptr;
    bf16* pinned_hit_h_ = nullptr; // [kMaxAsyncPairs * intermediate_size]
    sycl::event hit_w1_ev_{};
    bool hit_w1_pending_ = false;
    float* pinned_cpu_out_h_[2] = {nullptr, nullptr};
    sycl::event cpu_out_reader_ev_[2]{};
    bool cpu_out_reader_pending_[2] = {false, false};

    int* pinned_disp_sel_h_ = nullptr;   // [num_moe_layers * kMaxAsyncPairs]
    int* pinned_disp_ranks_h_ = nullptr;
    int* pinned_disp_toks_h_ = nullptr;

    std::vector<int> hit_slots_h_;
    std::vector<int> hit_eids_h_;
    std::vector<int> hit_ranks_h_;
    std::vector<int> hit_toks_h_;
    std::vector<int> hit_flat_h_;
    std::vector<int> miss_flat_h_;
    std::vector<ops::cpu::Mxfp4CpuTask> miss_tasks_h_;
    std::vector<ops::cpu::Mxfp4CpuW2OnlyTask> async_w2_tasks_h_;
    std::vector<float> cpu_tmp_out_h_;
    std::vector<ops::cpu::Mxfp4CpuTask> direct_tasks_h_;
    std::vector<ops::cpu::Mxfp4CpuW2OnlyTask> direct_w2_tasks_h_;
    std::vector<float> direct_tmp_out_h_;
    uint64_t cpu_rank_mask_ = 0;

    // Reusable sync/fallback host vectors
    std::vector<int32_t> sync_ids_h_;
    std::vector<int> sync_hit_slots_, sync_hit_eids_, sync_hit_ranks_, sync_hit_toks_;
    std::vector<int> sync_miss_eids_, sync_miss_ranks_, sync_miss_toks_;
    std::vector<bf16> prefill_hit_h_h_;
    std::vector<ops::cpu::Mxfp4CpuGroupedExpert> prefill_cpu_grp_experts_;
    std::vector<int32_t> prefill_cpu_toks_;
    std::vector<int32_t> prefill_cpu_ranks_;
    std::vector<ops::cpu::Mxfp4CpuGroupedW2Expert> prefill_cpu_w2_grp_experts_;
    std::vector<int32_t> prefill_cpu_w2_toks_;
    std::vector<int32_t> prefill_cpu_w2_ranks_;

    // Pinned host staging buffers for zero-stall prefill D2H/H2D (double-buffered scatter banks)
    int prefill_pin_tok_cap_ = 0;
    int prefill_pin_row_cap_ = 0;
    int prefill_scatter_bank_ = 0;
    int32_t* prefill_ids_pinned_ = nullptr;
    bf16* prefill_lat_pinned_ = nullptr;
    bf16* prefill_hit_h_pinned_ = nullptr;
    float* prefill_cpu_out_pinned_[2] = {nullptr, nullptr};
    float* prefill_cpu_w2_out_pinned_[2] = {nullptr, nullptr};
    int32_t* prefill_cpu_toks_pinned_[2] = {nullptr, nullptr};
    int32_t* prefill_cpu_ranks_pinned_[2] = {nullptr, nullptr};
    sycl::event prefill_scatter_ev_[2]{};
    bool prefill_scatter_pending_[2] = {false, false};
    void WaitPrefillScatterBank(int bank);

    // Persistent async prefill worker (overlaps cpu_cold AND cpu_w2 with GPU backbone + PCIe/XMX;
    // stays alive across layers so thread_local BatchScratch / GroupedW2Scratch suffer zero page faults)
    std::thread prefill_cpu_th_;
    std::mutex prefill_mu_;
    std::condition_variable prefill_cv_;
    std::exception_ptr prefill_cpu_err_;
    bool prefill_worker_stop_ = false;
    bool prefill_job_pending_ = false;
    bool prefill_job_done_ = true;
    bool prefill_async_active_ = false;
    bool prefill_route_ready_ = false;
    bool prefill_w2_ready_ = false;
    bool prefill_w2_has_work_ = false;
    int prefill_async_moe_idx_ = 0;
    int prefill_async_tokens_ = 0;
    int prefill_async_scatter_bank_ = 0;
    sycl::event prefill_route_ev_{};
    sycl::event prefill_lat_ev_{};
    sycl::event prefill_small_hit_w1_ev_{};
    std::vector<std::vector<std::pair<int, int>>> prefill_hit_buckets_;
    std::vector<std::vector<std::pair<int, int>>> prefill_miss_buckets_;
    std::vector<int> prefill_touched_miss_eids_;
    std::vector<int> prefill_small_hit_locals_;
    std::vector<int> prefill_large_hit_locals_;
    std::vector<int> prefill_cold_eids_;
    std::vector<int> prefill_small_cpu_eids_;

    // Reusable execution scratch
    int disp_cap_ = 0;
    bf16* disp_h_dev_ = nullptr;
    int* disp_sel_dev_ = nullptr;
    int* disp_ranks_dev_ = nullptr;
    int* disp_toks_dev_ = nullptr;

    int grp_cap_ = 0;
    bf16* grp_a_dev_ = nullptr;
    bf16* grp_h_dev_ = nullptr;
    float* grp_o_dev_ = nullptr;
    int32_t* grp_off_dev_ = nullptr;
    int32_t* grp_tok_dev_ = nullptr;
    int32_t* grp_rank_dev_ = nullptr;
    int32_t* grp_off_pinned_[2] = {nullptr, nullptr};
    int32_t* grp_tok_pinned_[2] = {nullptr, nullptr};
    int32_t* grp_rank_pinned_[2] = {nullptr, nullptr};
    int32_t* grp_w1_off_pinned_[2] = {nullptr, nullptr};
    int32_t* grp_w1_tok_pinned_[2] = {nullptr, nullptr};
    sycl::event grp_w1_idx_ev_[2]{};
    bool grp_w1_idx_pending_[2] = {false, false};
    aurex::MoeMxfp4SlotDesc* grp_active_descs_dev_ = nullptr;
    aurex::MoeMxfp4SlotDesc* grp_active_descs_pinned_ = nullptr;

    // Optional prefill profile counters (AILA_ML5_PROFILE=1 or 2)
    bool profile_enabled_ = false;
    int profile_level_ = 0;
    uint64_t pf_layers_ = 0;
    double pf_route_wait_ms_ = 0.0;
    double pf_gpu_w1_ms_ = 0.0;
    double pf_pcie_xmx_ms_ = 0.0;
    double pf_cpu_wait_ms_ = 0.0;
    double pf_cpu_w2_ms_ = 0.0;
    double pf_cpu_cold_exec_ms_ = 0.0;
    double pf_small_w1_sync_ms_ = 0.0;
    double pf_large_w1_sync_ms_ = 0.0;
    double pf_lh_pack_ms_ = 0.0;
    double pf_lh_dma_xmx_ms_ = 0.0;
    double pf_cold_pack_ms_ = 0.0;
    double pf_cold_dma_xmx_ms_ = 0.0;
    uint64_t pf_cpu_cold_exp_ = 0;
    uint64_t pf_gpu_cold_exp_ = 0;
    uint64_t pf_cpu_w2_exp_ = 0;
    uint64_t pf_gpu_w2_exp_ = 0;

    MistralLarge5CacheStats stats_{};
};

} // namespace aila
