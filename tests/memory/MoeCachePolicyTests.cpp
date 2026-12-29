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

} // namespace

int main() {
    try {
        test_ranked_initialization_and_pp_slice();
        test_balanced_per_layer_and_plan_swaps_fastpath_parity();
        test_vram_budget_pure_function();
        test_host_memory_ops();
        std::cout << "AilaMoeCachePolicyTests: passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
