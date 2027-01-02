#pragma once

#include "core/Context.hpp"
#include "memory/moe_cache/DeviceSlotPool.hpp"
#include "memory/moe_cache/ResidencyTable.hpp"
#include "models/qwen4_exp/Qwen4ExpHostArena.hpp"
#include "models/qwen4_exp/Qwen4ExpHotExperts.hpp"
#include "ops/moe/MoeExpertOps.hpp"
#include <aurex/ops_mlx_quant.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>

namespace aila {

class Qwen4ExpExpertExecutor;

/// Marker value for a non-resident expert
inline constexpr int32_t kAdaptiveNotResident = memory::moe_cache::kNotResident;

/// Configuration for Qwen4ExpAdaptiveCache
struct AdaptiveCacheConfig {
    static constexpr int kMaxStagingSlots = 64;
    static constexpr int kMaxStagingBanks = 4;
    int num_layers = 48;
    int num_experts_per_layer = 512;
    int layer_begin = 0;
    int layer_end = -1;
    int eff_layer_begin() const noexcept { return std::clamp(layer_begin, 0, num_layers); }
    int eff_layer_end() const noexcept { return layer_end < 0 ? num_layers : std::clamp(layer_end, eff_layer_begin(), num_layers); }
    int num_gpu_slots = 2800;
    int staging_slots_per_buffer = 16;
    int staging_banks = 2;
    int hidden_size = 2560;
    int moe_intermediate_size = 640;
    int blocksize = 64;
    bool compact_nested = true;
    bool is_mlx_affine = false;
    bool is_awq_g128 = false;
    float hysteresis_threshold = 1.5f;
    float candidate_min_usage = 2.0f;
    float decay_factor = 0.7f;
};

/// Record of which expert is currently assigned to a resident GPU slot
using ResidentSlotEntry = memory::moe_cache::ResidentSlot;

/// A planned swap of a cold resident victim for a hotter candidate
using AdaptiveSwapPlan = memory::moe_cache::SwapPlan;

/// Result of staging cold experts via ping-pong buffer
struct StagingBatch {
    int ping_pong_index = 0;
    int layer = -1;
    int count = 0;
    std::array<int, AdaptiveCacheConfig::kMaxStagingSlots> expert_ids{};
    std::array<int, AdaptiveCacheConfig::kMaxStagingSlots> staging_slots{};
    sycl::event ready_event{};
};

/// Breakdown of route resolution for a layer
struct RouteResolution {
    int num_hits = 0;
    int num_misses = 0;
    std::vector<int> hit_expert_ids;
    std::vector<int> hit_slots;
    std::vector<int> miss_expert_ids;
};

/// Telemetry and statistics
struct AdaptiveCacheStats {
    uint64_t route_queries = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t warm_bytes_transferred = 0;
    uint64_t cold_bytes_transferred = 0;
    uint64_t swap_bytes_transferred = 0;
    uint64_t cold_experts_staged = 0;
    uint64_t staging_copies_merged = 0;
    uint64_t swaps_executed = 0;
    uint64_t staging_fill_ns = 0;
    uint64_t staging_wait_ns = 0;
    uint64_t swap_host_ns = 0;

    double hit_rate() const noexcept {
        uint64_t total = cache_hits + cache_misses;
        return total > 0 ? static_cast<double>(cache_hits) / static_cast<double>(total) : 0.0;
    }
};

// Fixed GPU slots with an indexed hotset and bounded transfer banks, backed by
// memory::moe_cache::ResidencyTable and memory::moe_cache::DeviceSlotPool.
class Qwen4ExpAdaptiveCache {
public:
    Qwen4ExpAdaptiveCache() = default;
    ~Qwen4ExpAdaptiveCache();

    Qwen4ExpAdaptiveCache(const Qwen4ExpAdaptiveCache&) = delete;
    Qwen4ExpAdaptiveCache& operator=(const Qwen4ExpAdaptiveCache&) = delete;

    Qwen4ExpAdaptiveCache(Qwen4ExpAdaptiveCache&& other) noexcept;
    Qwen4ExpAdaptiveCache& operator=(Qwen4ExpAdaptiveCache&& other) noexcept;

    bool Allocate(
        Context& ctx,
        const AdaptiveCacheConfig& cfg = AdaptiveCacheConfig{},
        std::string* error_message = nullptr);

    bool Allocate(
        sycl::queue& q,
        const AdaptiveCacheConfig& cfg = AdaptiveCacheConfig{},
        std::string* error_message = nullptr);

    void Release() noexcept;

    bool IsAllocated() const noexcept { return dev_pool_.IsAllocated() && num_slots_ > 0; }

    int NumLayers() const noexcept { return config_.num_layers; }
    int NumExpertsPerLayer() const noexcept { return config_.num_experts_per_layer; }
    int NumGpuSlots() const noexcept { return num_slots_; }
    std::uint64_t ResidencyGeneration() const noexcept { return residency_.ResidencyGeneration(); }
    std::uint64_t DescriptorGeneration() const noexcept { return residency_.DescriptorGeneration(); }
    int StagingSlotsPerBuffer() const noexcept { return config_.staging_slots_per_buffer; }
    int StagingBanks() const noexcept { return config_.staging_banks; }
    size_t SlotBytes() const noexcept { return geom_.slot_bytes; }
    const ExpertSlotGeometry& Geometry() const noexcept { return geom_; }

    size_t TotalResidentBytes() const noexcept { return static_cast<size_t>(num_slots_) * geom_.slot_bytes; }
    size_t TotalStagingBytes() const noexcept {
        return static_cast<size_t>(config_.staging_slots_per_buffer) *
               static_cast<size_t>(config_.staging_banks) * geom_.slot_bytes;
    }
    size_t TotalVramAllocatedBytes() const noexcept { return TotalResidentBytes() + TotalStagingBytes(); }

    inline int32_t GetSlot(int layer, int expert_id) const noexcept {
        return residency_.GetSlot(layer, expert_id);
    }

    inline bool IsResident(int layer, int expert_id) const noexcept {
        return residency_.IsResident(layer, expert_id);
    }

    inline ResidentSlotEntry GetResidentEntry(int slot_id) const noexcept {
        return residency_.GetResidentEntry(slot_id);
    }

    const int32_t* HostSlotTable() const noexcept { return residency_.HostSlotTable(); }
    const int32_t* DeviceSlotTable() const noexcept { return dev_pool_.DeviceSlotTable(); }

    inline uint8_t* GetSlotDevicePtr(int slot_id) const noexcept {
        return dev_pool_.GetSlotPtr(slot_id);
    }

    inline uint8_t* GetStagingSlotDevicePtr(int ping_pong_index, int staging_slot_idx) const noexcept {
        const int pp = (ping_pong_index % config_.staging_banks + config_.staging_banks) % config_.staging_banks;
        if (staging_slot_idx < 0 || staging_slot_idx >= config_.staging_slots_per_buffer) return nullptr;
        return staging_dev_[pp] + static_cast<size_t>(staging_slot_idx) * geom_.slot_bytes;
    }

    ops::MoeExpertSlotDev GetResidentSlotDev(
        int slot_id,
        const LayerNestedMetadata* nested = nullptr) const;

    ops::MoeExpertSlotDev GetStagingSlotDev(
        int ping_pong_index,
        int staging_slot_idx,
        const LayerNestedMetadata* nested = nullptr) const;

    aurex::MoeMlx4SlotDesc GetResidentMlx4SlotDesc(int slot_id) const noexcept;
    aurex::MoeMlx4SlotDesc GetStagingMlx4SlotDesc(int ping_pong_index, int staging_slot_idx) const noexcept;
    aurex::MoeAwqG128SlotDesc GetResidentAwqSlotDesc(int slot_id) const noexcept;
    aurex::MoeAwqG128SlotDesc GetStagingAwqSlotDesc(int ping_pong_index, int staging_slot_idx) const noexcept;

    std::vector<uint8_t*> InitializeResidency(
        const std::vector<std::pair<int, int>>* ranked_profile = nullptr);
    void FinishInitialLoad(sycl::queue& q);
    const sycl::event* ResidentReady() const noexcept { return resident_pending_ ? &resident_ready_ : nullptr; }
    void RecordResidentConsumer(const sycl::event& e) { resident_reader_ = e; resident_read_ = true; }
    void RecordStagingConsumer(int index, const sycl::event& e) {
        const int bank = (index % config_.staging_banks + config_.staging_banks) % config_.staging_banks;
        staging_reader_[bank] = e;
        staging_read_[bank] = true;
    }

    bool Warmup(
        const Qwen4ExpHostArena& arena,
        sycl::queue& copy_q,
        const std::vector<std::pair<int, int>>* ranked_profile = nullptr,
        std::string* error_message = nullptr);

    sycl::event SyncSlotTableToDevice(sycl::queue& q);

    RouteResolution ResolveRoute(int layer, const int* expert_ids, int count) const;
    void ObserveRouting(int layer, const int* expert_ids, int count, float weight = 1.0f);
    void RecordAccess(int layer, int expert_id, float weight = 1.0f);
    void Decay(float factor = -1.0f);
    float GetUsage(int layer, int expert_id) const;

    std::vector<AdaptiveSwapPlan> PlanSwaps(
        int max_swaps_per_layer = 1,
        int max_total_swaps = 16) const;

    sycl::event ExecuteSwapsAsync(
        Qwen4ExpHostArena& arena,
        sycl::queue& copy_q,
        const std::vector<AdaptiveSwapPlan>& plans,
        bool direct_arena = false);

    void BeginSwapsAsync(
        Qwen4ExpHostArena& arena,
        sycl::queue& copy_q,
        const std::vector<AdaptiveSwapPlan>& plans,
        bool direct_arena = true);
    void CompletePendingSwaps();
    bool HasPendingSwaps() const noexcept { return swap_in_flight_ || resident_pending_; }

    StagingBatch StageColdExpertsAsync(
        const Qwen4ExpHostArena& arena,
        sycl::queue& copy_q,
        int layer,
        const int* cold_expert_ids,
        int count,
        int ping_pong_index,
        Qwen4ExpExpertExecutor* copy_executor = nullptr,
        bool direct_arena = false);

    const AdaptiveCacheStats& Stats() const noexcept { return stats_; }
    void ResetStats() noexcept { stats_ = AdaptiveCacheStats{}; }

private:
    bool AllocateImpl(Context* ctx, sycl::queue* standalone_q,
                      const AdaptiveCacheConfig& cfg, std::string* error_message);
    void InitGeometry();

    AdaptiveCacheConfig config_{};
    ExpertSlotGeometry geom_{};
    int num_slots_ = 0;
    size_t total_experts_ = 0;

    Context* ctx_ = nullptr;
    std::unique_ptr<sycl::queue> standalone_queue_;

    memory::moe_cache::DeviceSlotPool dev_pool_;
    memory::moe_cache::ResidencyTable residency_;

    uint8_t* staging_dev_[AdaptiveCacheConfig::kMaxStagingBanks] = {};
    uint8_t* staging_host_[AdaptiveCacheConfig::kMaxStagingBanks] = {};
    std::array<std::array<int, AdaptiveCacheConfig::kMaxStagingSlots>,
        AdaptiveCacheConfig::kMaxStagingBanks> staging_experts_{};
    sycl::event staging_copy_[AdaptiveCacheConfig::kMaxStagingBanks]{};
    sycl::event staging_reader_[AdaptiveCacheConfig::kMaxStagingBanks]{};
    bool staging_pending_[AdaptiveCacheConfig::kMaxStagingBanks]{};
    bool staging_read_[AdaptiveCacheConfig::kMaxStagingBanks]{};
    sycl::event resident_ready_{}, resident_reader_{};
    bool resident_pending_ = false, resident_read_ = false;
    bool swap_in_flight_ = false;
    int swap_d2h_count_ = 0;
    sycl::event swap_d2h_ev_{};
    std::array<uint8_t*, AdaptiveCacheConfig::kMaxStagingSlots> swap_d2h_dsts_{};
    Qwen4ExpHostArena* swap_pending_arena_ = nullptr;
    std::vector<AdaptiveSwapPlan> swap_pending_plans_;

    mutable AdaptiveCacheStats stats_{};
};

} // namespace aila
