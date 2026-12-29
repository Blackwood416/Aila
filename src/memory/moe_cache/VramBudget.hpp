#pragma once

#include <algorithm>
#include <cstddef>

namespace aila::memory::moe_cache {

struct VramSnapshot {
    bool dxgi_valid = false;
    size_t hw_vram_bytes = 0;
    size_t own_allocated_bytes = 0;
    size_t dxgi_budget_bytes = 0;
    size_t dxgi_current_usage_bytes = 0;
    size_t dxgi_available_bytes = 0;
};

struct MoeSlotBudgetRequest {
    size_t slot_bytes = 0;
    size_t staging_bytes = 0;
    size_t reserve_bytes = 0;            // OS/driver reserve + session/scratch overhead
    size_t fallback_available_bytes = 0; // used when !dxgi_valid && hw_vram_bytes == 0
    size_t dxgi_safety_margin = 0;       // optional margin deducted from DXGI budget
    int vram_share_divisor = 1;          // PP multi-stage sharing one physical card
    int max_slots = 0;                   // upper clamp (e.g. total physical experts)
    bool use_dxgi_available_directly = true; // ML5 style vs Q4E ceiling style
};

struct MoeSlotBudgetResult {
    size_t effective_available_bytes = 0;
    size_t expert_budget_bytes = 0;
    int num_gpu_slots = 0;
};

inline MoeSlotBudgetResult ComputeMoeSlotBudget(const VramSnapshot& snap,
                                                const MoeSlotBudgetRequest& req) noexcept {
    MoeSlotBudgetResult res{};
    if (req.slot_bytes == 0) return res;

    size_t avail = 0;
    if (req.use_dxgi_available_directly) {
        avail = snap.dxgi_valid
            ? snap.dxgi_available_bytes
            : (snap.hw_vram_bytes > 0 ? snap.hw_vram_bytes : req.fallback_available_bytes);
    } else {
        size_t hw_avail = snap.hw_vram_bytes > snap.own_allocated_bytes
            ? (snap.hw_vram_bytes - snap.own_allocated_bytes)
            : 0;
        if (snap.dxgi_valid) {
            const size_t other_used = snap.dxgi_current_usage_bytes > snap.own_allocated_bytes
                ? (snap.dxgi_current_usage_bytes - snap.own_allocated_bytes)
                : 0;
            size_t dxgi_headroom = snap.dxgi_budget_bytes > other_used
                ? (snap.dxgi_budget_bytes - other_used)
                : 0;
            dxgi_headroom = dxgi_headroom > req.dxgi_safety_margin
                ? (dxgi_headroom - req.dxgi_safety_margin)
                : 0;
            dxgi_headroom = dxgi_headroom > snap.own_allocated_bytes
                ? (dxgi_headroom - snap.own_allocated_bytes)
                : 0;
            avail = (hw_avail > 0) ? std::min(hw_avail, dxgi_headroom) : dxgi_headroom;
        } else {
            avail = (hw_avail > 0) ? hw_avail : req.fallback_available_bytes;
        }
    }

    const int divisor = std::max(1, req.vram_share_divisor);
    avail /= static_cast<size_t>(divisor);
    res.effective_available_bytes = avail;

    const size_t total_deduct = req.reserve_bytes + req.staging_bytes;
    res.expert_budget_bytes = (avail > total_deduct) ? (avail - total_deduct) : 0;

    const size_t raw_slots = res.expert_budget_bytes / req.slot_bytes;
    int slots = static_cast<int>(std::min<size_t>(raw_slots, static_cast<size_t>(0x7FFFFFFF)));
    if (req.max_slots > 0) {
        slots = std::min(slots, req.max_slots);
    }
    res.num_gpu_slots = std::max(0, slots);
    return res;
}

} // namespace aila::memory::moe_cache
