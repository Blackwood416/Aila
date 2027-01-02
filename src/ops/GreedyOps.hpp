#pragma once
#include "core/Context.hpp"
#include <aurex/ops_llm_ext.hpp>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ops {
struct alignas(16) GreedyResult {
    float value;
    int index;
    uint32_t nonfinite;
    uint32_t reserved;
};
static_assert(sizeof(GreedyResult) == sizeof(aurex::GreedyStatsResult),
              "GreedyResult layout must match aurex::GreedyStatsResult");
constexpr int GreedyGroups = aurex::kGreedyStatsGroups;

// reserved carries the top-2 logit margin (best value minus runner-up) as raw
// f32 bits, so the greedy scan stays allocation- and bandwidth-neutral.
inline float greedy_margin(const GreedyResult& r) {
    float margin = 0.0f;
    std::memcpy(&margin, &r.reserved, sizeof(margin));
    return margin;
}

// Delegated to Aurex 2-pass ESIMD greedy_stats_bf16.
inline sycl::event greedy_bf16(Context& ctx, const sycl::ext::oneapi::bfloat16* logits, int vocab,
                               GreedyResult* partials, GreedyResult* result, int rows = 1) {
    if (vocab <= 0 || rows < 1 || rows > 128 || !logits || !partials || !result) {
        throw std::invalid_argument("Invalid BF16 greedy buffers");
    }
    return aurex::greedy_stats_bf16(
        ctx.aurex(), logits, vocab,
        reinterpret_cast<aurex::GreedyStatsResult*>(partials),
        reinterpret_cast<aurex::GreedyStatsResult*>(result),
        rows);
}
} // namespace ops
