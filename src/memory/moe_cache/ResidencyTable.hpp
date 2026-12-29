#pragma once

#include "MoeCacheTypes.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace aila::memory::moe_cache {

// Deep module owning the host-side expert <-> GPU slot bijection, per-layer
// contiguous slot spans (optional), dual residency/descriptor generations,
// usage/access tracking, and hysteresis swap planning (with O(E) fastpath).
// Zero SYCL dependencies; hot-path lookups are inline O(1) array accesses.
class ResidencyTable {
public:
    struct Config {
        int num_layers = 0;
        int num_experts_per_layer = 0;
        int layer_begin = 0;
        int layer_end = -1; // -1 => num_layers
        int num_gpu_slots = 0;
        SwapPolicyConfig policy{};

        int EffLayerBegin() const noexcept {
            return std::clamp(layer_begin, 0, num_layers);
        }
        int EffLayerEnd() const noexcept {
            const int b = EffLayerBegin();
            return layer_end < 0 ? num_layers : std::clamp(layer_end, b, num_layers);
        }
    };

    struct RankedKey {
        int layer = -1;
        int expert_id = -1;
        float initial_usage = 0.0f;
    };

    ResidencyTable() = default;
    ResidencyTable(const ResidencyTable&) = default;
    ResidencyTable& operator=(const ResidencyTable&) = default;
    ResidencyTable(ResidencyTable&& other) noexcept
        : cfg_(other.cfg_),
          slot_table_(std::move(other.slot_table_)),
          slot_to_expert_(std::move(other.slot_to_expert_)),
          layer_slot_begin_(std::move(other.layer_slot_begin_)),
          layer_slot_end_(std::move(other.layer_slot_end_)),
          usage_(std::move(other.usage_)),
          access_count_(std::move(other.access_count_)),
          residency_generation_(other.residency_generation_),
          descriptor_generation_(other.descriptor_generation_) {
        other.cfg_ = Config{};
    }
    ResidencyTable& operator=(ResidencyTable&& other) noexcept {
        if (this != &other) {
            const uint64_t next_res = std::max(residency_generation_, other.residency_generation_ + 1);
            const uint64_t next_desc = std::max(descriptor_generation_, other.descriptor_generation_ + 1);
            cfg_ = other.cfg_;
            slot_table_ = std::move(other.slot_table_);
            slot_to_expert_ = std::move(other.slot_to_expert_);
            layer_slot_begin_ = std::move(other.layer_slot_begin_);
            layer_slot_end_ = std::move(other.layer_slot_end_);
            usage_ = std::move(other.usage_);
            access_count_ = std::move(other.access_count_);
            residency_generation_ = next_res;
            descriptor_generation_ = next_desc;
            other.cfg_ = Config{};
        }
        return *this;
    }

    void Reset(const Config& cfg) {
        cfg_ = cfg;
        const size_t total = static_cast<size_t>(std::max(0, cfg_.num_layers)) *
                             static_cast<size_t>(std::max(0, cfg_.num_experts_per_layer));
        const size_t slots = static_cast<size_t>(std::max(0, cfg_.num_gpu_slots));
        slot_table_.assign(total, kNotResident);
        slot_to_expert_.assign(slots, ResidentSlot{-1, -1});
        layer_slot_begin_.assign(static_cast<size_t>(std::max(0, cfg_.num_layers)), 0);
        layer_slot_end_.assign(static_cast<size_t>(std::max(0, cfg_.num_layers)), 0);
        usage_.assign(total, 0.0f);
        access_count_.assign(total, 0);
        BumpGenerations();
    }

    void Clear() noexcept {
        cfg_ = Config{};
        slot_table_.clear();
        slot_to_expert_.clear();
        layer_slot_begin_.clear();
        layer_slot_end_.clear();
        usage_.clear();
        access_count_.clear();
        BumpGenerations();
    }

    // Mode A (Qwen4Exp): populate GPU slots in global ranked order with optional
    // initial usage priors, then fill remaining slots in expert-major order
    // (for e in [0, E): for l in [l_begin, l_end)) to balance layers evenly.
    void InitializeRanked(const RankedKey* keys, size_t count,
                          bool strict_unique = false, bool fill_remaining = true) {
        // Invalidate generations up front so callers never observe stale residency
        // even if strict validation throws partway through.
        BumpGenerations();
        std::fill(slot_table_.begin(), slot_table_.end(), kNotResident);
        std::fill(slot_to_expert_.begin(), slot_to_expert_.end(), ResidentSlot{-1, -1});
        std::fill(usage_.begin(), usage_.end(), 0.0f);
        std::fill(access_count_.begin(), access_count_.end(), 0);
        std::fill(layer_slot_begin_.begin(), layer_slot_begin_.end(), 0);
        std::fill(layer_slot_end_.begin(), layer_slot_end_.end(), 0);

        const int l_begin = cfg_.EffLayerBegin();
        const int l_end = cfg_.EffLayerEnd();
        const int E = cfg_.num_experts_per_layer;
        int next_slot = 0;

        if (keys && count > 0) {
            for (size_t i = 0; i < count; ++i) {
                const int l = keys[i].layer;
                const int e = keys[i].expert_id;
                if (l < 0 || l >= cfg_.num_layers || e < 0 || e >= E) {
                    if (strict_unique) {
                        throw std::invalid_argument("ResidencyTable::InitializeRanked: out-of-range expert key");
                    }
                    continue;
                }
                if (l < l_begin || l >= l_end) {
                    continue;
                }
                const size_t flat = static_cast<size_t>(l) * static_cast<size_t>(E) + static_cast<size_t>(e);
                if (slot_table_[flat] != kNotResident) {
                    if (strict_unique) {
                        throw std::invalid_argument("ResidencyTable::InitializeRanked: duplicate expert key");
                    }
                    continue;
                }
                if (next_slot >= cfg_.num_gpu_slots) {
                    if (!strict_unique) break;
                    continue;
                }
                slot_table_[flat] = next_slot;
                slot_to_expert_[static_cast<size_t>(next_slot)] = ResidentSlot{l, e};
                usage_[flat] = keys[i].initial_usage;
                ++next_slot;
            }
        }

        if (fill_remaining) {
            for (int e = 0; e < E && next_slot < cfg_.num_gpu_slots; ++e) {
                for (int l = l_begin; l < l_end && next_slot < cfg_.num_gpu_slots; ++l) {
                    const size_t flat = static_cast<size_t>(l) * static_cast<size_t>(E) + static_cast<size_t>(e);
                    if (slot_table_[flat] == kNotResident) {
                        slot_table_[flat] = next_slot;
                        slot_to_expert_[static_cast<size_t>(next_slot)] = ResidentSlot{l, e};
                        ++next_slot;
                    }
                }
            }
        }
    }

    // Mode B (MistralLarge5): partition GPU slots evenly into contiguous per-layer spans
    // [layer_slot_begin_[l], layer_slot_end_[l]), assigning experts by optional per-layer priority.
    void InitializeBalancedPerLayer(const std::vector<std::vector<int>>& per_layer_order = {}) {
        BumpGenerations();
        std::fill(slot_table_.begin(), slot_table_.end(), kNotResident);
        std::fill(slot_to_expert_.begin(), slot_to_expert_.end(), ResidentSlot{-1, -1});
        std::fill(usage_.begin(), usage_.end(), 0.0f);
        std::fill(access_count_.begin(), access_count_.end(), 0);
        std::fill(layer_slot_begin_.begin(), layer_slot_begin_.end(), 0);
        std::fill(layer_slot_end_.begin(), layer_slot_end_.end(), 0);

        const int l_begin = cfg_.EffLayerBegin();
        const int l_end = cfg_.EffLayerEnd();
        const int active_layers = std::max(0, l_end - l_begin);
        const int E = cfg_.num_experts_per_layer;
        if (active_layers == 0 || cfg_.num_gpu_slots <= 0) {
            slot_to_expert_.clear();
            cfg_.num_gpu_slots = 0;
            return;
        }

        const int base_per_layer = cfg_.num_gpu_slots / active_layers;
        const int extra = cfg_.num_gpu_slots % active_layers;
        int cursor = 0;
        for (int idx = 0; idx < active_layers; ++idx) {
            const int l = l_begin + idx;
            const int take = std::min(E, base_per_layer + (idx < extra ? 1 : 0));
            layer_slot_begin_[static_cast<size_t>(l)] = cursor;
            layer_slot_end_[static_cast<size_t>(l)] = cursor + take;

            const size_t base = static_cast<size_t>(l) * static_cast<size_t>(E);
            const bool has_order = static_cast<size_t>(l) < per_layer_order.size() &&
                                   static_cast<int>(per_layer_order[static_cast<size_t>(l)].size()) == E;
            int placed = 0;
            for (int k = 0; k < E && placed < take; ++k) {
                const int e = has_order ? per_layer_order[static_cast<size_t>(l)][static_cast<size_t>(k)] : k;
                if (e < 0 || e >= E) continue;
                if (slot_table_[base + static_cast<size_t>(e)] != kNotResident) continue;
                const int slot = cursor + placed;
                slot_table_[base + static_cast<size_t>(e)] = slot;
                slot_to_expert_[static_cast<size_t>(slot)] = ResidentSlot{l, e};
                ++placed;
            }
            cursor += placed;
            layer_slot_end_[static_cast<size_t>(l)] = cursor;
        }
        if (cursor < static_cast<int>(slot_to_expert_.size())) {
            slot_to_expert_.resize(static_cast<size_t>(cursor));
            cfg_.num_gpu_slots = cursor;
        }
    }

    // ---- O(1) hot-path lookups ----
    inline int32_t GetSlot(int layer, int expert_id) const noexcept {
        if (layer < 0 || layer >= cfg_.num_layers ||
            expert_id < 0 || expert_id >= cfg_.num_experts_per_layer) {
            return kNotResident;
        }
        return slot_table_[static_cast<size_t>(layer) * static_cast<size_t>(cfg_.num_experts_per_layer) +
                           static_cast<size_t>(expert_id)];
    }

    inline bool IsResident(int layer, int expert_id) const noexcept {
        return GetSlot(layer, expert_id) >= 0;
    }

    inline ResidentSlot GetResidentEntry(int slot_id) const noexcept {
        if (slot_id < 0 || slot_id >= static_cast<int>(slot_to_expert_.size())) {
            return ResidentSlot{-1, -1};
        }
        return slot_to_expert_[static_cast<size_t>(slot_id)];
    }

    inline std::pair<int, int> LayerSlotSpan(int layer) const noexcept {
        if (layer < 0 || layer >= static_cast<int>(layer_slot_begin_.size())) {
            return {0, 0};
        }
        return {layer_slot_begin_[static_cast<size_t>(layer)],
                layer_slot_end_[static_cast<size_t>(layer)]};
    }

    // ---- Accessors & generations ----
    const Config& GetConfig() const noexcept { return cfg_; }
    SwapPolicyConfig& MutablePolicy() noexcept { return cfg_.policy; }
    const int32_t* HostSlotTable() const noexcept { return slot_table_.data(); }
    int32_t* MutableHostSlotTable() noexcept { return slot_table_.data(); }
    size_t TotalExperts() const noexcept { return slot_table_.size(); }
    int NumGpuSlots() const noexcept { return static_cast<int>(slot_to_expert_.size()); }
    uint64_t ResidencyGeneration() const noexcept { return residency_generation_; }
    uint64_t DescriptorGeneration() const noexcept { return descriptor_generation_; }

    void BumpGenerations() noexcept {
        ++residency_generation_;
        ++descriptor_generation_;
    }
    void BumpDescriptorGeneration() noexcept { ++descriptor_generation_; }

    // Build GPU-resident mask [total_experts] (1 = on GPU, 0 = host arena).
    std::vector<uint8_t> BuildResidentMask() const {
        std::vector<uint8_t> mask(slot_table_.size(), 0);
        for (size_t i = 0; i < slot_table_.size(); ++i) {
            mask[i] = (slot_table_[i] >= 0) ? 1 : 0;
        }
        return mask;
    }

    // ---- Usage tracking & hysteresis policy ----
    void RecordAccess(int layer, int expert_id, float weight = 1.0f,
                      MoeCacheStats* stats = nullptr) noexcept {
        if (layer < 0 || layer >= cfg_.num_layers ||
            expert_id < 0 || expert_id >= cfg_.num_experts_per_layer) {
            return;
        }
        const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(cfg_.num_experts_per_layer) +
                           static_cast<size_t>(expert_id);
        usage_[idx] += weight;
        ++access_count_[idx];
        if (stats) {
            ++stats->route_queries;
            if (slot_table_[idx] >= 0) ++stats->cache_hits;
            else ++stats->cache_misses;
        }
    }

    void ObserveRouting(int layer, const int32_t* expert_ids, int count,
                        float weight = 1.0f, MoeCacheStats* stats = nullptr) noexcept {
        if (!expert_ids || count <= 0 || layer < 0 || layer >= cfg_.num_layers) return;
        const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(cfg_.num_experts_per_layer);
        const int E = cfg_.num_experts_per_layer;
        for (int i = 0; i < count; ++i) {
            const int e = expert_ids[i];
            if (e < 0 || e >= E) continue;
            const size_t idx = base + static_cast<size_t>(e);
            usage_[idx] += weight;
            ++access_count_[idx];
            if (stats) {
                ++stats->route_queries;
                if (slot_table_[idx] >= 0) ++stats->cache_hits;
                else ++stats->cache_misses;
            }
        }
    }

    void Decay(float factor = -1.0f) noexcept {
        const float f = (factor > 0.0f) ? factor : cfg_.policy.decay_factor;
        for (float& u : usage_) u *= f;
    }

    float GetUsage(int layer, int expert_id) const noexcept {
        if (layer < 0 || layer >= cfg_.num_layers ||
            expert_id < 0 || expert_id >= cfg_.num_experts_per_layer) {
            return 0.0f;
        }
        return usage_[static_cast<size_t>(layer) * static_cast<size_t>(cfg_.num_experts_per_layer) +
                      static_cast<size_t>(expert_id)];
    }

    // Unified hysteresis swap planner with O(E) zero-allocation fastpath for max_per_layer == 1.
    std::vector<SwapPlan> PlanSwaps(int max_swaps_per_layer, int max_total_swaps) const {
        std::vector<SwapPlan> plans;
        if (slot_to_expert_.empty() || cfg_.num_layers <= 0 || cfg_.num_experts_per_layer <= 0) {
            return plans;
        }
        const int l_begin = cfg_.EffLayerBegin();
        const int l_end = cfg_.EffLayerEnd();
        const int E = cfg_.num_experts_per_layer;

        if (max_swaps_per_layer == 1) {
            for (int l = l_begin; l < l_end; ++l) {
                const size_t base = static_cast<size_t>(l) * static_cast<size_t>(E);
                int min_vic = -1;
                int max_cand = -1;
                float u_vic = 0.0f;
                float u_cand = 0.0f;
                int min_vic_slot = -1;
                for (int e = 0; e < E; ++e) {
                    const size_t idx = base + static_cast<size_t>(e);
                    const float u = usage_[idx];
                    const int32_t slot = slot_table_[idx];
                    if (slot >= 0) {
                        if (min_vic < 0 || u < u_vic || (u == u_vic && slot > min_vic_slot)) {
                            min_vic = e;
                            u_vic = u;
                            min_vic_slot = slot;
                        }
                    } else if (u >= cfg_.policy.candidate_min_usage) {
                        if (max_cand < 0 || u > u_cand) {
                            max_cand = e;
                            u_cand = u;
                        }
                    }
                }
                if (min_vic < 0 || max_cand < 0) continue;
                const float gain = u_cand - u_vic;
                if (gain <= cfg_.policy.hysteresis_threshold) continue;
                plans.push_back(SwapPlan{l, max_cand, min_vic, min_vic_slot, gain});
            }
        } else {
            std::vector<int> victims;
            std::vector<int> candidates;
            for (int l = l_begin; l < l_end; ++l) {
                victims.clear();
                candidates.clear();
                const size_t base = static_cast<size_t>(l) * static_cast<size_t>(E);
                for (int e = 0; e < E; ++e) {
                    const size_t idx = base + static_cast<size_t>(e);
                    if (slot_table_[idx] >= 0) {
                        victims.push_back(e);
                    } else if (usage_[idx] >= cfg_.policy.candidate_min_usage) {
                        candidates.push_back(e);
                    }
                }
                if (victims.empty() || candidates.empty()) continue;

                std::sort(victims.begin(), victims.end(), [&](int a, int b) {
                    const float ua = usage_[base + static_cast<size_t>(a)];
                    const float ub = usage_[base + static_cast<size_t>(b)];
                    if (ua != ub) return ua < ub;
                    return slot_table_[base + static_cast<size_t>(a)] >
                           slot_table_[base + static_cast<size_t>(b)];
                });
                std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
                    const float ua = usage_[base + static_cast<size_t>(a)];
                    const float ub = usage_[base + static_cast<size_t>(b)];
                    if (ua != ub) return ua > ub;
                    return a < b;
                });

                const size_t limit = std::min(victims.size(), candidates.size());
                int layer_swaps = 0;
                for (size_t i = 0; i < limit; ++i) {
                    const int cand = candidates[i];
                    const int vic = victims[i];
                    const float gain = usage_[base + static_cast<size_t>(cand)] -
                                       usage_[base + static_cast<size_t>(vic)];
                    if (gain <= cfg_.policy.hysteresis_threshold) break;
                    plans.push_back(SwapPlan{
                        l, cand, vic, slot_table_[base + static_cast<size_t>(vic)], gain
                    });
                    if (max_swaps_per_layer > 0 && ++layer_swaps >= max_swaps_per_layer) break;
                }
            }
        }

        std::sort(plans.begin(), plans.end(), [](const SwapPlan& a, const SwapPlan& b) {
            if (a.gain != b.gain) return a.gain > b.gain;
            return a.layer < b.layer;
        });
        if (max_total_swaps > 0 && plans.size() > static_cast<size_t>(max_total_swaps)) {
            plans.resize(static_cast<size_t>(max_total_swaps));
        }
        return plans;
    }

    bool ValidateSwapPlan(const SwapPlan& p) const noexcept {
        return GetSlot(p.layer, p.victim_expert) == p.victim_slot &&
               p.victim_slot >= 0 &&
               p.victim_slot < static_cast<int>(slot_to_expert_.size()) &&
               GetSlot(p.layer, p.candidate_expert) == kNotResident &&
               p.candidate_expert >= 0 &&
               p.candidate_expert < cfg_.num_experts_per_layer;
    }

    // Atomically updates host slot_table_ and slot_to_expert_ for a completed/staged swap.
    void ApplySwap(const SwapPlan& p, bool bump_generations = true) {
        if (!ValidateSwapPlan(p)) {
            throw std::logic_error("ResidencyTable::ApplySwap: stale or invalid swap plan");
        }
        const size_t base = static_cast<size_t>(p.layer) * static_cast<size_t>(cfg_.num_experts_per_layer);
        slot_table_[base + static_cast<size_t>(p.victim_expert)] = kNotResident;
        slot_table_[base + static_cast<size_t>(p.candidate_expert)] = p.victim_slot;
        slot_to_expert_[static_cast<size_t>(p.victim_slot)] = ResidentSlot{p.layer, p.candidate_expert};
        if (bump_generations) {
            BumpGenerations();
        }
    }

private:
    Config cfg_{};
    std::vector<int32_t> slot_table_;
    std::vector<ResidentSlot> slot_to_expert_;
    std::vector<int> layer_slot_begin_;
    std::vector<int> layer_slot_end_;
    std::vector<float> usage_;
    std::vector<uint64_t> access_count_;
    uint64_t residency_generation_ = 1;
    uint64_t descriptor_generation_ = 1;
};

} // namespace aila::memory::moe_cache
