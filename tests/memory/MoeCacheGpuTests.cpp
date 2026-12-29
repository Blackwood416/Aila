#include "core/Context.hpp"
#include "memory/moe_cache/DeviceSlotPool.hpp"
#include "memory/moe_cache/HostSlotArena.hpp"
#include "memory/moe_cache/MoeCopyQueue.hpp"
#include "memory/moe_cache/ResidencyTable.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace aila::memory::moe_cache;

void expect(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("MoeCacheGpuTests FAILED: " + msg);
}

void test_host_arena_policies_and_dma_and_device_pool() {
    Context ctx;
    {
        auto copy_q = CreateInOrderCopyQueue(ctx);
        ResidencyTable table;
        ResidencyTable::Config tcfg{};
        tcfg.num_layers = 2;
        tcfg.num_experts_per_layer = 4;
        tcfg.num_gpu_slots = 3;
        table.Reset(tcfg);
        table.InitializeBalancedPerLayer();

        const auto mask = table.BuildResidentMask();
        constexpr size_t kSlotBytes = 4096;

        // 1. Complementary HostSlotArena (PinnedHostUsm + load staging)
        HostSlotArena comp_arena;
        HostSlotArena::Config hcfg{};
        hcfg.num_layers = 2;
        hcfg.num_experts_per_layer = 4;
        hcfg.slot_bytes = kSlotBytes;
        hcfg.max_slots_per_chunk = 2;
        hcfg.alloc_policy = HostAllocPolicy::PinnedHostUsm;
        hcfg.allocate_load_staging = true;
        std::string err;
        expect(comp_arena.Allocate(ctx, hcfg, mask, &err), "PinnedHostUsm alloc failed: " + err);
        expect(comp_arena.ResidentSlots() == 5, "Complementary arena must hold 8 - 3 = 5 slots");
        expect(comp_arena.ChunkCount() == 3, "5 slots at 2/chunk must produce 3 chunks");

        // 2. Full HostSlotArena (LargePagesWithAlignedFallback, empty mask => all 8 slots)
        HostSlotArena full_arena;
        HostSlotArena::Config fcfg = hcfg;
        fcfg.alloc_policy = HostAllocPolicy::LargePagesWithAlignedFallback;
        fcfg.allocate_load_staging = false;
        expect(full_arena.Allocate(ctx, fcfg, {}, &err), "Fallback full arena alloc failed: " + err);
        expect(full_arena.ResidentSlots() == 8, "Full arena must hold all 8 slots");

        // 3. DeviceSlotPool + SyncSlotTableAsync + DmaTransferToGpu roundtrip
        DeviceSlotPool dev_pool;
        DeviceSlotPool::Config dcfg{};
        dcfg.num_slots = 3;
        dcfg.slot_bytes = kSlotBytes;
        dcfg.total_experts = table.TotalExperts();
        dcfg.max_slots_per_chunk = 2;
        expect(dev_pool.Allocate(ctx, dcfg, &err), "DeviceSlotPool alloc failed: " + err);
        expect(dev_pool.ChunkCount() == 2 && dev_pool.NumSlots() == 3, "DeviceSlotPool chunking mismatch");

        dev_pool.SyncSlotTableAsync(*copy_q, table.HostSlotTable(), table.TotalExperts()).wait_and_throw();
        std::vector<int32_t> dev_table(table.TotalExperts(), -99);
        ctx.memcpy_d2h(dev_table.data(), dev_pool.DeviceSlotTable(), dev_table.size() * sizeof(int32_t));
        for (size_t i = 0; i < dev_table.size(); ++i) {
            expect(dev_table[i] == table.HostSlotTable()[i], "Device slot_table sync mismatch");
        }

        // Write pattern into a host-resident expert (layer 0, expert 3), DMA to GPU slot 0, read back.
        uint8_t* h_ptr = comp_arena.GetSlotPtr(0, 3);
        expect(h_ptr != nullptr && comp_arena.GetSlotPtr(0, 0) == nullptr,
               "Complementary mask ownership mismatch");
        std::vector<uint8_t> pattern(kSlotBytes);
        for (size_t i = 0; i < kSlotBytes; ++i) pattern[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFFu);
        std::memcpy(h_ptr, pattern.data(), kSlotBytes);

        comp_arena.DmaTransferToGpu(*copy_q, dev_pool.GetSlotPtr(0), 0, 3).wait_and_throw();

        // 4. AlignedHostOnly policy (no large-page attempt)
        HostSlotArena aligned_arena;
        HostSlotArena::Config acfg = hcfg;
        acfg.alloc_policy = HostAllocPolicy::AlignedHostOnly;
        acfg.allocate_load_staging = false;
        expect(aligned_arena.Allocate(ctx, acfg, {}, &err), "AlignedHostOnly alloc failed: " + err);
        expect(!aligned_arena.UsingLargePages() && aligned_arena.PageableChunkCount() == aligned_arena.ChunkCount(),
               "AlignedHostOnly must use pageable aligned chunks");
        std::vector<uint8_t> roundtrip(kSlotBytes, 0);
        ctx.memcpy_d2h(roundtrip.data(), dev_pool.GetSlotPtr(0), kSlotBytes);
        expect(roundtrip == pattern, "DmaTransferToGpu roundtrip mismatch");

        // ExchangeOwner moves pointer from (0, 3) to (0, 0)
        comp_arena.ExchangeOwner(0, 3, 0);
        expect(comp_arena.GetSlotPtr(0, 3) == nullptr && comp_arena.GetSlotPtr(0, 0) == h_ptr,
               "ExchangeOwner pointer transfer mismatch");
    }
    ctx.synchronize();
    ctx.release_execution_resources();
    expect(ctx.current_allocated_bytes() == 0 && ctx.device_allocation_count() == 0,
           "Device allocations leaked after MoeCache teardown");
}

} // namespace

int main() {
    try {
        test_host_arena_policies_and_dma_and_device_pool();
        std::cout << "AilaMoeCacheGpuTests: passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
