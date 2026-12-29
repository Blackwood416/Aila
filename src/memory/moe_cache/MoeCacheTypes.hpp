#pragma once

#include <cstddef>
#include <cstdint>

namespace aila::memory::moe_cache {

inline constexpr int32_t kNotResident = -1;

struct ResidentSlot {
    int32_t layer = -1;
    int32_t expert_id = -1;
};

struct SwapPlan {
    int layer = -1;
    int candidate_expert = -1; // incoming host expert
    int victim_expert = -1;    // outgoing GPU expert
    int victim_slot = -1;      // GPU slot index to exchange
    float gain = 0.0f;         // usage[candidate] - usage[victim]
};

struct SwapPolicyConfig {
    float hysteresis_threshold = 1.5f;
    float candidate_min_usage = 2.0f;
    float decay_factor = 0.85f;
};

struct MoeCacheStats {
    uint64_t route_queries = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t warm_bytes_transferred = 0;
    uint64_t cold_bytes_transferred = 0;
    uint64_t swap_bytes_transferred = 0;
    uint64_t cold_experts_staged = 0;
    uint64_t staging_copies_merged = 0;
    uint64_t swaps_executed = 0;
    uint64_t cpu_cold_experts = 0;
    uint64_t staging_fill_ns = 0;
    uint64_t staging_wait_ns = 0;
    uint64_t swap_host_ns = 0;

    double hit_rate() const noexcept {
        const uint64_t total = cache_hits + cache_misses;
        return total > 0 ? static_cast<double>(cache_hits) / static_cast<double>(total) : 0.0;
    }
};

} // namespace aila::memory::moe_cache
