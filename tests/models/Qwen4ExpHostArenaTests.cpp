#include "models/qwen4_exp/Qwen4ExpHostArena.hpp"
#include "base/EnvUtils.hpp"
#include "base/LargePages.hpp"
#include <cstring>
#include <iostream>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#pragma comment(lib,"Psapi.lib")
#endif

static void require(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }
int main() {
    try {
        using bf16 = sycl::ext::oneapi::bfloat16;
        Context ctx;
        const size_t initial_host=ctx.current_pinned_host_bytes(), initial_device=ctx.current_allocated_bytes();
        aila::HostArenaConfig cfg;
        cfg.num_layers=2; cfg.num_experts_per_layer=4; cfg.hidden_size=256; cfg.moe_intermediate_size=64;
        aila::Qwen4ExpHostArena arena;
        std::string error;
        require(arena.Allocate(ctx,cfg,&error),error.c_str());
        require(arena.ResidentExperts()==8,"RAM expert count");
#ifdef __linux__
        constexpr bool default_pinned = true;
#else
        constexpr bool default_pinned = false;
#endif
        const bool pinned_arena = aila::env::read_flag("AILA_Q4E_HOST_ARENA_PINNED", default_pinned);
        const size_t expected_alloc_bytes = pinned_arena
            ? (8 * arena.SlotBytes())
            : aila::memory::LargePageAllocationSize(8 * arena.SlotBytes());
        require(arena.TotalAllocatedBytes()==expected_alloc_bytes,"rounded native accounting");
        require(ctx.current_pinned_host_bytes()==initial_host+arena.TotalAllocatedBytes()+arena.SlotBytes(),"Context accounting");
        auto* source=arena.GetExpertPointer(1,3);
        const auto expected_usm_kind = (pinned_arena || ctx.is_large_host_registered(source))
            ? sycl::usm::alloc::host
            : sycl::usm::alloc::unknown;
        require(sycl::get_pointer_type(source,ctx.queue().get_context())==expected_usm_kind,"arena USM registration state mismatch");
#ifdef _WIN32
        PSAPI_WORKING_SET_EX_INFORMATION info{}; info.VirtualAddress=source;
        require(QueryWorkingSetEx(GetCurrentProcess(),&info,sizeof(info)) && info.VirtualAttributes.Valid &&
                info.VirtualAttributes.LargePage,"native LargePage bit");
#endif
        for (size_t i=0;i<arena.SlotBytes();++i) source[i]=uint8_t(i*17+91);
        auto* device=ctx.alloc_device(arena.SlotBytes()+16);
        ctx.queue().memset(device,0xCA,arena.SlotBytes()+16).wait_and_throw();
        sycl::queue copy(ctx.queue().get_context(),ctx.queue().get_device(),sycl::property::queue::in_order{});
        auto dma=arena.DmaTransferToGpu(copy,device,1,3);
        // The source is CPU-only; DMA must own an immutable small staging copy.
        std::memset(source,0xEE,arena.SlotBytes());
        dma.wait_and_throw();
        std::vector<uint8_t> result(arena.SlotBytes()+16);
        ctx.memcpy_d2h(result.data(),device,result.size());
        for (size_t i=0;i<arena.SlotBytes();++i) require(result[i]==uint8_t(i*17+91),"full DMA payload");
        for (size_t i=arena.SlotBytes();i<result.size();++i) require(result[i]==0xCA,"DMA guard");
        bool rejected=false;
        try { arena.LoadLayerDirect(0,Bnb4BitHostWeightRef{},Bnb4BitHostWeightRef{}); }
        catch (const std::invalid_argument&) { rejected=true; }
        require(rejected,"missing nested weights must not become zero weights");
        aila::Qwen4ExpHostArena moved(std::move(arena));
        require(!arena.IsAllocated() && moved.GetExpertPointer(1,3)==source,"move ownership");
        moved.Release(); ctx.free_device(device);
        require(ctx.current_pinned_host_bytes()==initial_host && ctx.current_allocated_bytes()==initial_device,"cleanup accounting");

        // Native compressed-tensors AWQ W4A16 g128 geometry: raw packed nibbles and one BF16
        // scale per 128 inputs, with no g64 scale duplication or bias storage.
        {
            aila::HostArenaConfig awq_cfg;
            awq_cfg.num_layers = 1;
            awq_cfg.num_experts_per_layer = 1;
            awq_cfg.hidden_size = 256;
            awq_cfg.moe_intermediate_size = 128;
            awq_cfg.is_mlx_affine = true;
            awq_cfg.compact_nested = false;
            awq_cfg.is_ct_int4_awq = true;
            aila::Qwen4ExpHostArena awq_arena;
            std::string awq_error;
            require(awq_arena.Allocate(ctx, awq_cfg, &awq_error), awq_error.c_str());
            const auto& geom = awq_arena.Geometry();
            const size_t gu_packed = size_t(2) * 128 * (256 / 2);
            const size_t gu_scales = size_t(2) * 128 * (256 / 128);
            const size_t dn_packed = size_t(256) * (128 / 2);
            const size_t dn_scales = size_t(256) * (128 / 128);
            require(geom.is_awq_g128 && !geom.compact_nested, "AWQ geometry flags");
            require(geom.gu_biases_bytes == 0 && geom.dn_biases_bytes == 0, "AWQ must store no biases");
            require(awq_arena.SlotBytes() ==
                        gu_packed + gu_scales * sizeof(bf16) + dn_packed + dn_scales * sizeof(bf16),
                    "AWQ native slot bytes");
            require(geom.gu_packed_offset == 0 &&
                        geom.gu_absmax_offset == gu_packed &&
                        geom.dn_packed_offset == gu_packed + gu_scales * sizeof(bf16) &&
                        geom.dn_absmax_offset == geom.dn_packed_offset + dn_packed,
                    "AWQ native layout offsets");
            auto* base = awq_arena.GetExpertPointer(0, 0);
            const auto slot = awq_arena.GetExpertSlotHost(0, 0);
            require(slot.is_awq_g128() && !slot.is_mlx4(), "AWQ slot sentinel");
            require(slot.gate_up_packed == base &&
                        slot.down_packed == base + geom.dn_packed_offset &&
                        slot.awq_gu_scales() == reinterpret_cast<const bf16*>(base + geom.gu_absmax_offset) &&
                        slot.awq_dn_scales() == reinterpret_cast<const bf16*>(base + geom.dn_absmax_offset),
                    "AWQ native slot accessors");
            require(ctx.current_pinned_host_bytes() == initial_host + awq_arena.TotalAllocatedBytes() + awq_arena.SlotBytes(),
                    "AWQ arena accounting");
            awq_arena.Release();
            require(ctx.current_pinned_host_bytes() == initial_host, "AWQ arena cleanup accounting");
        }
        std::cout << "PASS: native large pages, rounded accounting, DMA ownership/guard, invalid weights, move/release, native AWQ g128 geometry\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
