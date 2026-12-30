#include "memory/moe_cache/HostMemoryOps.hpp"
#include "memory/moe_cache/ResidencyTable.hpp"
#include "memory/moe_cache/VramBudget.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace aila::memory::moe_cache;

void expect(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("MoeCachePolicyTests FAILED: " + msg);
}

void test_ranked_initialization_and_pp_slice() {
    ResidencyTable table;
    ResidencyTable::Config cfg{};
    cfg.num_layers = 4;
    cfg.num_experts_per_layer = 8;
    cfg.layer_begin = 1;
    cfg.layer_end = 3; // PP stage owning layers 1 & 2 only
    cfg.num_gpu_slots = 5;
    table.Reset(cfg);

    const ResidencyTable::RankedKey keys[] = {
        {0, 0, 5.0f}, // outside PP stage -> ignored
        {2, 7, 3.5f},
        {1, 3, 2.0f},
        {2, 7, 1.0f}, // duplicate -> ignored when strict_unique=false
    };
    table.InitializeRanked(keys, 4, /*strict_unique=*/false, /*fill_remaining=*/true);

    expect(table.GetSlot(0, 0) == kNotResident, "Layer 0 outside PP stage must stay non-resident");
    expect(table.GetSlot(2, 7) == 0, "First ranked key must map to slot 0");
    expect(table.GetSlot(1, 3) == 1, "Second ranked key must map to slot 1");
    expect(std::abs(table.GetUsage(2, 7) - 3.5f) < 1e-6f, "Initial usage prior must be preserved");
    // Expert-major remaining fill across PP stage layers [1, 3): (1,0)->2, (2,0)->3, (1,1)->4.
    expect(table.GetSlot(1, 0) == 2 && table.GetSlot(2, 0) == 3 && table.GetSlot(1, 1) == 4,
           "Remaining slots must fill expert-major across PP stage layers");
    expect(table.GetResidentEntry(0).layer == 2 && table.GetResidentEntry(0).expert_id == 7,
           "Reverse mapping mismatch");
    // Strict duplicate check throws even after filling
    bool threw_dup = false;
    try {
        table.InitializeRanked(keys, 4, /*strict_unique=*/true, /*fill_remaining=*/true);
    } catch (const std::invalid_argument&) {
        threw_dup = true;
    }
    expect(threw_dup, "strict_unique=true must reject duplicate ranked keys");
    // Move assignment keeps residency/descriptor generations strictly monotonic
    ResidencyTable dst;
    const uint64_t g_before = dst.ResidencyGeneration();
    const uint64_t src_gen = table.ResidencyGeneration();
    dst = std::move(table);
    expect(dst.ResidencyGeneration() > g_before && dst.ResidencyGeneration() > src_gen,
           "Move assignment must monotonically advance residency generation");
}

void test_balanced_per_layer_and_plan_swaps_fastpath_parity() {
    ResidencyTable table;
    ResidencyTable::Config cfg{};
    cfg.num_layers = 3;
    cfg.num_experts_per_layer = 6;
    cfg.num_gpu_slots = 7; // 3, 2, 2 per layer
    cfg.policy.candidate_min_usage = 2.0f;
    cfg.policy.hysteresis_threshold = 1.5f;
    cfg.policy.decay_factor = 0.5f;
    table.Reset(cfg);

    const std::vector<std::vector<int>> order = {
        {5, 4, 3, 2, 1, 0},
        {2, 3, 4, 5, 0, 1},
        {0, 1, 2, 3, 4, 5},
    };
    table.InitializeBalancedPerLayer(order);
    expect(table.LayerSlotSpan(0) == std::make_pair(0, 3), "Layer 0 span must be [0,3)");
    expect(table.LayerSlotSpan(1) == std::make_pair(3, 5), "Layer 1 span must be [3,5)");
    expect(table.LayerSlotSpan(2) == std::make_pair(5, 7), "Layer 2 span must be [5,7)");
    expect(table.GetSlot(0, 5) == 0 && table.GetSlot(0, 4) == 1 && table.GetSlot(0, 3) == 2,
           "Layer 0 bias-ordered placement mismatch");

    MoeCacheStats stats{};
    // Make cold expert 0 in layer 0 hot (usage=5.0), cold expert 5 in layer 1 hot (usage=4.0),
    // and cold expert 4 in layer 2 barely hot (usage=2.0, resident min=0.0 -> gain=2.0 > 1.5).
    const int32_t l0_ids[] = {0, 0, 0, 0, 0, 5};
    table.ObserveRouting(0, l0_ids, 6, 1.0f, &stats);
    const int32_t l1_ids[] = {5, 5, 5, 5};
    table.ObserveRouting(1, l1_ids, 4, 1.0f, &stats);
    const int32_t l2_ids[] = {4, 4};
    table.ObserveRouting(2, l2_ids, 2, 1.0f, &stats);
    expect(stats.route_queries == 12 && stats.cache_hits == 1 && stats.cache_misses == 11,
           "Stats hit/miss accounting mismatch");

    // Verify O(E) fastpath (max_per_layer==1) matches general path (max_per_layer==2, top 1 per layer)
    const auto fast_plans = table.PlanSwaps(1, 2);
    expect(fast_plans.size() == 2, "Expected top-2 global swaps");
    expect(fast_plans[0].layer == 0 && fast_plans[0].candidate_expert == 0 && fast_plans[0].victim_expert == 3,
           "Layer 0 swap tie-break must pick highest victim slot (expert 3, slot 2)");
    expect(fast_plans[1].layer == 1 && fast_plans[1].candidate_expert == 5 && fast_plans[1].victim_expert == 3,
           "Layer 1 swap tie-break must pick highest victim slot (expert 3, slot 4)");

    const uint64_t gen_before = table.ResidencyGeneration();
    table.ApplySwap(fast_plans[0]);
    expect(table.ResidencyGeneration() == gen_before + 1, "ApplySwap must bump residency generation");
    expect(table.GetSlot(0, 0) == fast_plans[0].victim_slot, "Candidate must inherit victim slot");
    expect(table.GetSlot(0, 3) == kNotResident, "Victim must become non-resident");
    expect(!table.ValidateSwapPlan(fast_plans[0]), "Re-applying stale plan must fail validation");

    table.Decay(); // * 0.5
    expect(std::abs(table.GetUsage(1, 5) - 2.0f) < 1e-6f, "Decay factor mismatch");
}

void test_vram_budget_pure_function() {
    VramSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_available_bytes = 12ULL << 30; // 12 GiB

    MoeSlotBudgetRequest req{};
    req.slot_bytes = 2ULL << 20;           // 2 MiB
    req.staging_bytes = 128ULL << 20;      // 128 MiB
    req.reserve_bytes = 1ULL << 30;        // 1 GiB
    req.vram_share_divisor = 1;
    req.max_slots = 5000;
    req.use_dxgi_available_directly = true;

    const auto r1 = ComputeMoeSlotBudget(snap, req);
    expect(r1.num_gpu_slots == 5000, "Budget should clamp to max_slots");

    req.vram_share_divisor = 2; // 6 GiB effective
    req.max_slots = 10000;
    const auto r2 = ComputeMoeSlotBudget(snap, req);
    const size_t expected_budget = (6ULL << 30) - (1ULL << 30) - (128ULL << 20);
    expect(r2.expert_budget_bytes == expected_budget, "Divisor budget mismatch");
    expect(r2.num_gpu_slots == static_cast<int>(expected_budget / (2ULL << 20)), "Slot count mismatch");

    // Underflow safety: reserve > available => 0 slots (never wraps)
    req.reserve_bytes = 20ULL << 30;
    const auto r3 = ComputeMoeSlotBudget(snap, req);
    expect(r3.num_gpu_slots == 0 && r3.expert_budget_bytes == 0, "Underflow must clamp cleanly to 0");
}

void test_host_memory_ops() {
    void* buf = PlatformAlignedAlloc(64, 1024);
    expect(buf != nullptr && (reinterpret_cast<uintptr_t>(buf) & 63u) == 0,
           "PlatformAlignedAlloc must return 64-byte aligned pointer");
    std::vector<uint8_t> src(1024);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFu);
    StreamCopyToPinned(static_cast<uint8_t*>(buf), src.data(), src.size());
    StreamCopyFence();
    expect(std::memcmp(buf, src.data(), src.size()) == 0, "StreamCopyToPinned data mismatch");
    PrefetchSourceRange(src.data(), src.size());
    PlatformAlignedFree(buf);
}

std::vector<SwapPlan> reference_plan_swaps(const ResidencyTable& table,
                                           int max_swaps_per_layer,
                                           int max_total_swaps) {
    const auto& cfg = table.GetConfig();
    std::vector<SwapPlan> plans;
    const int l_begin = cfg.EffLayerBegin();
    const int l_end = cfg.EffLayerEnd();
    const int E = cfg.num_experts_per_layer;
    for (int l = l_begin; l < l_end; ++l) {
        std::vector<int> victims;
        std::vector<int> candidates;
        for (int e = 0; e < E; ++e) {
            if (table.GetSlot(l, e) >= 0) {
                victims.push_back(e);
            } else if (table.GetUsage(l, e) >= cfg.policy.candidate_min_usage) {
                candidates.push_back(e);
            }
        }
        if (victims.empty() || candidates.empty()) continue;
        std::sort(victims.begin(), victims.end(), [&](int a, int b) {
            const float ua = table.GetUsage(l, a);
            const float ub = table.GetUsage(l, b);
            if (ua != ub) return ua < ub;
            return table.GetSlot(l, a) > table.GetSlot(l, b);
        });
        std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
            const float ua = table.GetUsage(l, a);
            const float ub = table.GetUsage(l, b);
            if (ua != ub) return ua > ub;
            return a < b;
        });
        const size_t limit = std::min(victims.size(), candidates.size());
        int layer_swaps = 0;
        for (size_t i = 0; i < limit; ++i) {
            const int cand = candidates[i];
            const int vic = victims[i];
            const float gain = table.GetUsage(l, cand) - table.GetUsage(l, vic);
            if (gain <= cfg.policy.hysteresis_threshold) break;
            plans.push_back(SwapPlan{l, cand, vic, table.GetSlot(l, vic), gain});
            if (max_swaps_per_layer > 0 && ++layer_swaps >= max_swaps_per_layer) break;
        }
    }
    std::sort(plans.begin(), plans.end(), [](const SwapPlan& a, const SwapPlan& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.candidate_expert != b.candidate_expert) return a.candidate_expert < b.candidate_expert;
        return a.victim_slot > b.victim_slot;
    });
    if (max_total_swaps > 0 && plans.size() > static_cast<size_t>(max_total_swaps)) {
        plans.resize(static_cast<size_t>(max_total_swaps));
    }
    return plans;
}

void test_plan_swaps_topk_and_reference_parity() {
    ResidencyTable table;
    ResidencyTable::Config cfg{};
    cfg.num_layers = 6;
    cfg.num_experts_per_layer = 32;
    cfg.num_gpu_slots = 6 * 14; // 14 resident, 18 non-resident per layer
    cfg.policy.candidate_min_usage = 2.0f;
    cfg.policy.hysteresis_threshold = 0.5f;
    table.Reset(cfg);

    std::vector<std::vector<int>> order(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        for (int e = 0; e < cfg.num_experts_per_layer; ++e) {
            order[l].push_back((e * 7 + l * 3) % cfg.num_experts_per_layer);
        }
    }
    table.InitializeBalancedPerLayer(order);

    // Populate deterministic usages with intentional ties on victims (slot desc)
    // and candidates (expert asc), plus cross-layer equal gains (layer asc).
    for (int l = 0; l < cfg.num_layers; ++l) {
        for (int e = 0; e < cfg.num_experts_per_layer; ++e) {
            const bool resident = (table.GetSlot(l, e) >= 0);
            int hits = 0;
            if (resident) {
                // Create ties at usage 0, 1, 2, 3
                hits = (e % 4);
            } else {
                // Create ties across candidates with distinct values above min_usage
                hits = 2 + ((e * 5 + l * 2) % 13);
            }
            if (hits > 0) {
                const int32_t id = e;
                table.ObserveRouting(l, &id, 1, static_cast<float>(hits), nullptr);
            }
        }
    }

    // Verify exact parity across k=1, small-k (2..8), large-k (9,12), and unbounded (0,-1).
    const int k_cases[] = {1, 2, 3, 8, 9, 12, 0, -1};
    const int total_cases[] = {0, 1, 4, 11, 25, 100};
    std::vector<SwapPlan> reused_buf;
    for (int k : k_cases) {
        for (int max_total : total_cases) {
            const auto ref = reference_plan_swaps(table, k, max_total);
            const auto got = table.PlanSwaps(k, max_total);
            table.PlanSwapsInto(k, max_total, reused_buf);

            expect(got.size() == ref.size(),
                   "PlanSwaps size mismatch for k=" + std::to_string(k) +
                   " max_total=" + std::to_string(max_total));
            expect(reused_buf.size() == ref.size(),
                   "PlanSwapsInto size mismatch for k=" + std::to_string(k));

            // Compare exact tuples (within identical (gain, layer) bucket order is preserved
            // deterministically because layer swaps emit strictly non-increasing gains).
            for (size_t i = 0; i < ref.size(); ++i) {
                expect(got[i].layer == ref[i].layer &&
                       got[i].gain == ref[i].gain &&
                       got[i].candidate_expert == ref[i].candidate_expert &&
                       got[i].victim_expert == ref[i].victim_expert &&
                       got[i].victim_slot == ref[i].victim_slot,
                       "PlanSwaps parity mismatch at k=" + std::to_string(k) +
                       " total=" + std::to_string(max_total) + " idx=" + std::to_string(i));
                expect(reused_buf[i].layer == got[i].layer &&
                       reused_buf[i].candidate_expert == got[i].candidate_expert &&
                       reused_buf[i].victim_expert == got[i].victim_expert &&
                       reused_buf[i].victim_slot == got[i].victim_slot &&
                       reused_buf[i].gain == got[i].gain,
                       "PlanSwapsInto must match PlanSwaps bit-for-bit");
            }
        }
    }

    // Verify layer with fewer eligible candidates than k (e.g. k=8 with only 2 candidates).
    ResidencyTable small_table;
    ResidencyTable::Config small_cfg{};
    small_cfg.num_layers = 2;
    small_cfg.num_experts_per_layer = 5;
    small_cfg.num_gpu_slots = 4; // 2 per layer
    small_cfg.policy.candidate_min_usage = 3.0f;
    small_cfg.policy.hysteresis_threshold = 1.0f;
    small_table.Reset(small_cfg);
    small_table.InitializeBalancedPerLayer({{0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}});
    const int32_t c_id = 3;
    small_table.ObserveRouting(0, &c_id, 1, 5.0f, nullptr);
    const int32_t c_id2 = 4;
    small_table.ObserveRouting(1, &c_id2, 1, 5.0f, nullptr);
    const auto small_plans = small_table.PlanSwaps(8, 0);
    expect(small_plans.size() == 2 && small_plans[0].layer == 0 && small_plans[1].layer == 1,
           "Equal-gain tie-break must order by layer ascending even when cand_n < k");
}

} // namespace

int main() {
    try {
        test_ranked_initialization_and_pp_slice();
        test_balanced_per_layer_and_plan_swaps_fastpath_parity();
        test_plan_swaps_topk_and_reference_parity();
        test_vram_budget_pure_function();
        test_host_memory_ops();
        std::cout << "AilaMoeCachePolicyTests: passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
